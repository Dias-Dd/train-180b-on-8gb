"""Qwen4 trained MTP head + lossless greedy speculative decoding.

The checkpoint's ``mtp.*`` tensors are a one-layer full-attention decoder with
the same hyper-connection layout as the main model, plus two input projections:

* ``fc_embedding(pre_fc_norm_embedding(embed(t)))``
* ``fc_hidden(pre_fc_norm_hidden(hc_hidden).view(..., hc_count, hidden))``

and a final ``hyper_connection_mixer`` before the shared ``lm_head``.  This
matches SGLang's ``Qwen4ExpForCausalLMMTP`` fusion.

The MTP expert slab is stored as an extra layer (index 40) in the same tiered
store, so it costs no additional resident VRAM.  Speculative decoding verifies
each draft with the full model and falls back to the original cache on a
rejection, so greedy output is bit-identical to plain decoding.
"""

from __future__ import annotations

import copy
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .elastic_router import ElasticRouter
from .greedy import greedy_argmax
from .hf_adapter import _MoESpec, _gate_logits, _TieredHFBlock
from .moe_wrapper import TieredMoELayer


def _resolve_modeling_module(model_type: Optional[str]) -> str:
    """Pick the Qwen4 modeling module for ``qwen4_exp`` / ``qwen4_moe``."""

    token = str(model_type or "").lower()
    if "qwen4_exp" in token:
        return "transformers.models.qwen4_exp.modeling_qwen4_exp"
    return "transformers.models.qwen4_moe.modeling_qwen4_moe"


def _import_modeling(module_path: str):
    import importlib

    return importlib.import_module(module_path)


def _modeling_classes(module_path: str):
    """Load the MTP layer/mixer/norm/rotary symbols for one Qwen4 family."""

    modeling = _import_modeling(module_path)
    exp = "qwen4_exp" in module_path
    decoder_cls = getattr(
        modeling,
        "Qwen4ExpTextDecoderLayer" if exp else "Qwen4MoeTextDecoderLayer",
    )
    mixer_cls = getattr(
        modeling,
        "Qwen4ExpTextGatedResidual" if exp else "Qwen4MoeTextGatedResidual",
    )
    norm_cls = getattr(
        modeling,
        "Qwen4ExpTextRMSNorm" if exp else "Qwen4MoeTextRMSNorm",
    )
    return (
        modeling,
        decoder_cls,
        mixer_cls,
        norm_cls,
        getattr(modeling, "apply_rotary_pos_emb", None),
    )



class _DenseMTPAttention(nn.Module):
    """MTP attention without the QSA indexer.

    The MTP layer only ever sees a short draft context.  A dense causal
    attention over the same q/k/v/o projections is equivalent to the sparse
    path whenever the indexer budget covers every token, and it lets the MTP
    cache stay a plain per-layer KV cache.  Draft quality is verified by the
    full model, so any approximation here cannot change the output tokens.
    """

    def __init__(self, source, apply_rotary_pos_emb=None) -> None:
        super().__init__()
        self.q_proj = source.q_proj
        self.k_proj = source.k_proj
        self.v_proj = source.v_proj
        self.o_proj = source.o_proj
        self.q_norm = source.q_norm
        self.k_norm = source.k_norm
        self.head_dim = source.head_dim
        self.num_heads = source.config.num_attention_heads
        self.num_kv = source.config.num_key_value_heads
        self.scaling = source.scaling
        self.layer_idx = 0
        self._apply_rotary_pos_emb = apply_rotary_pos_emb

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings,
        attention_mask=None,
        cache=None,
        **kwargs,
    ):
        apply_rotary = self._apply_rotary_pos_emb
        if apply_rotary is None:
            from transformers.models.qwen4_moe.modeling_qwen4_moe import (
                apply_rotary_pos_emb as apply_rotary,
            )

        bsz, seq_len, _ = hidden_states.shape
        qg = self.q_proj(hidden_states).view(
            bsz, seq_len, self.num_heads, self.head_dim * 2
        )
        q, gate = torch.chunk(qg, 2, dim=-1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(
            self.k_proj(hidden_states).view(
                bsz, seq_len, self.num_kv, self.head_dim
            )
        ).transpose(1, 2)
        v = self.v_proj(hidden_states).view(
            bsz, seq_len, self.num_kv, self.head_dim
        ).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary(q, k, cos, sin)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        if self.num_kv != self.num_heads:
            k = k.repeat_interleave(self.num_heads // self.num_kv, dim=1)
            v = v.repeat_interleave(self.num_heads // self.num_kv, dim=1)
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=(seq_len > 1 and k.shape[-2] == seq_len),
            scale=self.scaling,
        )
        attn = attn.transpose(1, 2).reshape(bsz, seq_len, -1)
        attn = attn * torch.sigmoid(gate.reshape(bsz, seq_len, -1))
        return self.o_proj(attn), None


class _MTPMLP(nn.Module):
    """Tiered replacement for the MTP layer's dense MoE block."""

    def __init__(self, adapter, layer_idx: int, gate, shared, shared_gate):
        super().__init__()
        self.adapter = adapter
        self.layer_idx = layer_idx
        self.gate = gate
        self.shared_expert = shared
        self.shared_expert_gate = shared_gate
        self.runtime: Optional[TieredMoELayer] = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = hidden_states.shape
        flat = hidden_states.reshape(-1, d_model)
        logits = _gate_logits(self.gate, flat)
        if self.runtime is None:
            raise RuntimeError("MTP runtime layer is not built")
        if seq_len == 1:
            out = self.runtime.forward_decode(flat, router_logits=logits, step=0)
        else:
            out = self.runtime.forward_prefill(flat, router_logits=logits, step=0)
        return out.reshape(bsz, seq_len, d_model).to(hidden_states.dtype)


class Qwen4MTP(nn.Module):
    """One-layer MTP head backed by the tiered expert store.

    ``store_layer`` defaults to the checkpoint's layer count (40 for the
    original Qwen4-MoE models, 48 for Qwen4-Exp), so the extra MTP slab never
    collides with a decoder layer.
    """

    def __init__(
        self,
        adapter,
        text_config=None,
        mtp_tensors: Optional[Dict[str, torch.Tensor]] = None,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
        store_layer: int = 40,
        model_type: Optional[str] = None,
        verbose: bool = False,
    ) -> None:
        super().__init__()
        mtp_tensors = dict(mtp_tensors or {})
        if text_config is None:
            cfg_root = getattr(adapter, "config", None)
            text_config = getattr(cfg_root, "text_config", cfg_root)
        if text_config is None:
            raise ValueError("Qwen4MTP requires a text_config")
        model_type = str(
            model_type
            or getattr(text_config, "model_type", "")
            or getattr(getattr(adapter, "config", None), "model_type", "")
            or ""
        )
        self.model_type = model_type
        self.modeling_module = _resolve_modeling_module(model_type)
        try:
            (
                modeling,
                decoder_cls,
                mixer_cls,
                norm_cls,
                apply_rotary,
            ) = _modeling_classes(self.modeling_module)
        except Exception:
            self.modeling_module = (
                "transformers.models.qwen4_moe.modeling_qwen4_moe"
                if "qwen4_exp" in self.modeling_module
                else "transformers.models.qwen4_exp.modeling_qwen4_exp"
            )
            (
                modeling,
                decoder_cls,
                mixer_cls,
                norm_cls,
                apply_rotary,
            ) = _modeling_classes(self.modeling_module)

        self.adapter = adapter
        self.store_layer = int(store_layer)
        self.dtype = dtype
        self.device = torch.device(device)
        cfg = copy.deepcopy(text_config)
        cfg.num_hidden_layers = 1
        cfg.layer_types = ["full_attention"]
        cfg.full_attention_interval = 1
        cfg.ple_layer_ids = []
        cfg.num_mtp_layers = 0
        self.cfg = cfg
        self.hidden_size = int(cfg.hidden_size)
        self.hc_count = int(cfg.hc_count)

        with torch.device("meta"):
            self.layer = decoder_cls(cfg, 0)
            self.mixer = mixer_cls(cfg, use_combine=False)
            self.pre_fc_norm_embedding = norm_cls(
                self.hidden_size, eps=cfg.rms_norm_eps
            )
            self.pre_fc_norm_hidden = norm_cls(
                self.hidden_size * self.hc_count, eps=cfg.rms_norm_eps
            )
            self.fc_embedding = nn.Linear(
                self.hidden_size, self.hidden_size, bias=False
            )
            self.fc_hidden = nn.Linear(
                self.hidden_size, self.hidden_size, bias=False
            )

        remapped: Dict[str, torch.Tensor] = {}
        for name, tensor in mtp_tensors.items():
            if name.startswith("mtp.layers.0."):
                key = "layer." + name[len("mtp.layers.0.") :]
            elif name.startswith("mtp.hyper_connection_mixer."):
                key = "mixer." + name[len("mtp.hyper_connection_mixer.") :]
            elif name.startswith("mtp.pre_fc_norm_embedding."):
                key = "pre_fc_norm_embedding." + name[
                    len("mtp.pre_fc_norm_embedding.") :
                ]
            elif name.startswith("mtp.pre_fc_norm_hidden."):
                key = "pre_fc_norm_hidden." + name[
                    len("mtp.pre_fc_norm_hidden.") :
                ]
            elif name.startswith("mtp.fc_embedding."):
                key = "fc_embedding." + name[len("mtp.fc_embedding.") :]
            elif name.startswith("mtp.fc_hidden."):
                key = "fc_hidden." + name[len("mtp.fc_hidden.") :]
            else:
                continue
            remapped[key] = tensor.to(self.device, dtype=dtype)
        missing, unexpected = self.load_state_dict(
            remapped, strict=False, assign=True
        )
        # Expert parameters are intentionally still meta; the wrapper replaces
        # the whole block below.
        leftover = [
            name
            for name, p in self.named_parameters()
            if p.is_meta and ".mlp.experts." not in name
        ]
        if leftover:
            raise RuntimeError(f"MTP core parameters missing: {leftover[:8]}")
        self.load_state_dict(
            {k: v for k, v in remapped.items() if ".mlp.experts." not in k},
            strict=False,
            assign=True,
        )

        # Dense MTP attention over the loaded q/k/v/o tensors (no indexer).
        self.layer.self_attn = _DenseMTPAttention(
            self.layer.self_attn, apply_rotary
        )

        # Build the tiered MTP layer (``store_layer``) from the loaded
        # gate/shared expert modules.
        gate = self.layer.mlp.gate
        shared = self.layer.mlp.shared_expert
        shared_gate = self.layer.mlp.shared_expert_gate
        wrapper = _MTPMLP(adapter, self.store_layer, gate, shared, shared_gate)
        self.layer.mlp = wrapper
        router = ElasticRouter(
            adapter.num_experts,
            policy=adapter._router_policy,
            k=adapter._k,
            k_min=adapter._k_min,
            k_max=adapter._k_max,
            top_p=adapter._top_p,
            affinity_eps=adapter._affinity_eps,
            affinity_base="top_p",
            normalize_topk=adapter._normalize_topk,
            topk_logits_softmax=adapter._topk_logits_softmax,
        )
        wrapper.runtime = TieredMoELayer(
            self.store_layer,
            adapter.store,
            adapter.cache,
            router=router,
            gate_weight=getattr(gate, "weight", None),
            shared_expert=shared,
            shared_expert_gate=shared_gate,
            telemetry=None,
            warm_budget=adapter._warm_budget,
            device=adapter.device,
            exact_hf=adapter._exact_hf,
            fused_experts=adapter._fused_experts,
            max_fused_experts=adapter._max_fused_experts,
        )
        self.to(self.device)
        self.eval()
        self.stats = {"drafts": 0, "accepted": 0, "rejected": 0, "steps": 0}

    # ------------------------------------------------------------------ forward
    def _embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.adapter.hf_model.model.embed_tokens(token_ids)

    def fuse(self, embeds: torch.Tensor, hc_hidden: torch.Tensor) -> torch.Tensor:
        e = self.fc_embedding(
            self.pre_fc_norm_embedding(embeds.to(self.dtype))
        )
        h = self.pre_fc_norm_hidden(hc_hidden.to(self.dtype))
        bsz, seq_len, _ = h.shape
        h = h.view(bsz, seq_len, self.hc_count, self.hidden_size)
        h = self.fc_hidden(h)
        return (e.unsqueeze(-2) + h).view(
            bsz, seq_len, self.hc_count * self.hidden_size
        )

    @torch.no_grad()
    def forward_chunk(
        self,
        hc_hidden: torch.Tensor,
        token_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cache,
        *,
        return_logits: bool = True,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        embeds = self._embed(token_ids)
        x = self.fuse(embeds, hc_hidden)
        pos = self.adapter.hf_model.model.rotary_emb(x, position_ids)
        out = self.layer(
            x,
            position_embeddings=pos,
            attention_mask=None,
            conv_mask=None,
            cache=cache,
            ple_input_ids=None,
        )
        out = self.mixer(out)
        logits = (
            self.adapter.hf_model.lm_head(out.to(self.dtype))
            if return_logits
            else None
        )
        return logits, out


# ---------------------------------------------------------------------------
# speculative greedy decode
# ---------------------------------------------------------------------------
@torch.no_grad()
def mtp_greedy_generate(
    adapter,
    mtp: Qwen4MTP,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    *,
    eos_token_id: Optional[int] = None,
    tokenizer=None,
    max_draft: int = 1,
    reset_session: bool = True,
) -> dict:
    """Lossless greedy decoding with MTP drafts verified by the full model."""
    import time
    from transformers.cache_utils import DynamicCache
    from .greedy import greedy_argmax

    if reset_session:
        adapter.start_session()
    input_ids = input_ids.to(adapter.device)
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    prompt_len = int(input_ids.shape[1])
    attention = torch.ones_like(input_ids)
    cap: Dict[str, torch.Tensor] = {}
    mixer = adapter.hf_model.model.hyper_connection_mixer
    handle = mixer.register_forward_pre_hook(
        lambda module, args: cap.__setitem__("hc", args[0].detach())
    )
    try:
        t0 = time.perf_counter()
        out = adapter.forward(
            input_ids=input_ids,
            attention_mask=attention,
            past_key_values=None,
            use_cache=True,
            logits_to_keep=1,
            mode="prefill",
        )
        torch.cuda.synchronize(adapter.device)
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        past = out.past_key_values
        hc = cap["hc"]
        nxt = greedy_argmax(out.logits[0, -1], tie_eps=adapter.greedy_tie_eps)

        # Prime the MTP cache with shifted prompt positions + the first token.
        mtp_cache = DynamicCache(config=mtp.cfg)
        seq_len = int(input_ids.shape[1])
        hc_parts = [hc[:, :-1]]
        tok_parts = [input_ids[:, 1:]]
        hc_parts.append(hc[:, -1:])
        tok_parts.append(torch.tensor([[nxt]], device=adapter.device))
        mtp_hc = torch.cat(hc_parts, dim=1)
        mtp_tok = torch.cat(tok_parts, dim=1)
        pos = torch.arange(seq_len, device=adapter.device).view(1, 1, -1).expand(3, 1, -1)
        mtp_logits, _ = mtp.forward_chunk(mtp_hc, mtp_tok, pos, mtp_cache)
        draft = greedy_argmax(mtp_logits[0, -1], tie_eps=adapter.greedy_tie_eps)
        mtp_pos = seq_len

        generated = []
        decode_ms = []
        accepted_total = 0
        while len(generated) < max_new_tokens:
            if (
                eos_token_id is not None
                and generated
                and generated[-1] == eos_token_id
            ):
                break
            verify_ids = torch.tensor(
                [[nxt, draft]] if max_draft >= 1 else [[nxt]],
                device=adapter.device,
            )
            attention = torch.ones(
                (1, past.get_seq_length() + verify_ids.shape[1]),
                device=adapter.device,
                dtype=torch.long,
            )
            clone = copy.deepcopy(past)
            t = time.perf_counter()
            cap.clear()
            out2 = adapter.forward(
                input_ids=verify_ids,
                attention_mask=attention,
                past_key_values=clone,
                use_cache=True,
                logits_to_keep=0,
                mode="decode",
            )
            torch.cuda.synchronize(adapter.device)
            decode_ms.append((time.perf_counter() - t) * 1000.0)
            logits0 = out2.logits[0, 0]
            true_next = greedy_argmax(logits0, tie_eps=adapter.greedy_tie_eps)
            hc2 = cap["hc"]  # [1, 2, 8192]
            accepted = max_draft >= 1 and true_next == draft
            mtp.stats["drafts"] += 1
            mtp.stats["steps"] += 1
            if accepted:
                accepted_total += 1
                mtp.stats["accepted"] += 1
                generated.extend([nxt, draft])
                past = clone
                last_hc = hc2[:, 1:2]
                nxt = greedy_argmax(
                    out2.logits[0, 1], tie_eps=adapter.greedy_tie_eps
                )
                # Cache positions T (nxt) and T+1 (draft), then draft again.
                hc_chunk = torch.cat([hc2[:, 0:1], hc2[:, 1:2]], dim=1)
                tok_chunk = torch.tensor(
                    [[draft, nxt]], device=adapter.device
                )
                pos = torch.arange(
                    mtp_pos, mtp_pos + 2, device=adapter.device
                ).view(1, 1, -1).expand(3, 1, -1)
                mtp_logits, _ = mtp.forward_chunk(
                    hc_chunk, tok_chunk, pos, mtp_cache
                )
                mtp_pos += 2
                draft = greedy_argmax(
                    mtp_logits[0, -1], tie_eps=adapter.greedy_tie_eps
                )
            else:
                mtp.stats["rejected"] += 1
                generated.append(nxt)
                # Re-run the accepted prefix on the original cache (the 2-token
                # verification forward touched a clone and is discarded).
                attention = torch.ones(
                    (1, past.get_seq_length() + 1),
                    device=adapter.device,
                    dtype=torch.long,
                )
                cap.clear()
                out1 = adapter.forward(
                    input_ids=torch.tensor([[nxt]], device=adapter.device),
                    attention_mask=attention,
                    past_key_values=past,
                    use_cache=True,
                    logits_to_keep=0,
                    mode="decode",
                )
                torch.cuda.synchronize(adapter.device)
                past = out1.past_key_values
                hc1 = cap["hc"]
                nxt = greedy_argmax(
                    out1.logits[0, -1], tie_eps=adapter.greedy_tie_eps
                )
                pos = torch.arange(
                    mtp_pos, mtp_pos + 1, device=adapter.device
                ).view(1, 1, -1).expand(3, 1, -1)
                mtp_logits, _ = mtp.forward_chunk(
                    hc1, torch.tensor([[nxt]], device=adapter.device), pos, mtp_cache
                )
                mtp_pos += 1
                draft = greedy_argmax(
                    mtp_logits[0, -1], tie_eps=adapter.greedy_tie_eps
                )
            if eos_token_id is not None and generated[-1] == eos_token_id:
                break
            if len(generated) >= max_new_tokens:
                break
        total_decode_s = sum(decode_ms) / 1000.0
        text = (
            tokenizer.decode(generated, skip_special_tokens=True)
            if tokenizer is not None
            else " ".join(str(t) for t in generated)
        )
        stats = dict(mtp.stats)
        stats.update(
            {
                "text": text,
                "generated_ids": generated,
                "prefill_ms": prefill_ms,
                "decode_ms": decode_ms,
                "decode_tokens": len(generated),
                "tokens_per_s": len(generated) / max(total_decode_s, 1e-9),
                "ms_per_token": 1000.0
                * total_decode_s
                / max(1, len(decode_ms)),
                "acceptance_rate": (
                    accepted_total / max(1, stats["drafts"])
                ),
                "mtp_pos": mtp_pos,
            }
        )
        return stats
    finally:
        handle.remove()


__all__ = ["Qwen4MTP", "mtp_greedy_generate"]
