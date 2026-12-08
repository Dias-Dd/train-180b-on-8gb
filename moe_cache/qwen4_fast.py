"""Lossless short-context fast path for the Qwen4 QSA indexer.

During single-token decode, the QSA indexer scores compressed key groups and
selects the top ``indexer_budget`` tokens.  While the whole KV history is
shorter than that budget, *every* causal token is selected: the top-k call sees
fewer candidates than its budget, all complete groups survive, and the tail is
appended.  The resulting attention mask is therefore all-true.

The indexer still costs ~3.5 ms per full-attention layer on this laptop (35 ms
per token over 10 layers), so this module offers an exact shortcut for runs
whose final context length provably stays below the budget:

* the attention projections / RoPE / KV-cache / SDPA / output gate all run
  through the untouched reference implementation;
* only the indexer call is replaced by an ``arange(kv_len)`` tensor, which
  makes ``build_selection_mask`` produce the identical all-true boolean mask;
* the compressed-KV cache is not updated, which is harmless because the run is
  guaranteed to end before the indexer would ever read it.

The flag is set by ``HFMoEAdapter.greedy_generate`` from
``prompt_len + max_new_tokens <= indexer_budget`` and cleared afterwards, so
long generations and all prefill calls use the full indexer.
"""

from __future__ import annotations

import types
from typing import Optional

import torch


class ShortContextQSAPatch:
    def __init__(self, adapter, budget: int) -> None:
        self.adapter = adapter
        self.budget = int(budget)
        self.patched = 0

    def attach(self) -> int:
        for module in self.adapter.hf_model.modules():
            if module.__class__.__name__ not in (
                "Qwen4MoeTextAttention",
                "Qwen4ExpTextAttention",
            ):
                continue
            if getattr(module, "_qsa_short_patched", False):
                continue
            orig = module.forward

            def forward(
                _self,
                hidden_states,
                position_embeddings,
                attention_mask=None,
                cache=None,
                _orig=orig,
                **kwargs,
            ):
                adapter = self.adapter
                if (
                    not getattr(adapter, "_qsa_fast", False)
                    or hidden_states.shape[1] != 1
                    or cache is None
                ):
                    return _orig(
                        hidden_states,
                        position_embeddings,
                        attention_mask=attention_mask,
                        cache=cache,
                        **kwargs,
                    )
                try:
                    # The cache still holds the *past* length here (the
                    # attention call appends the current key/value itself).
                    kv_len = int(cache.get_seq_length(_self.layer_idx)) + int(
                        hidden_states.shape[1]
                    )
                except Exception:  # pragma: no cover - unusual cache type
                    return _orig(
                        hidden_states,
                        position_embeddings,
                        attention_mask=attention_mask,
                        cache=cache,
                        **kwargs,
                    )
                if kv_len <= 0 or kv_len > self.budget:
                    return _orig(
                        hidden_states,
                        position_embeddings,
                        attention_mask=attention_mask,
                        cache=cache,
                        **kwargs,
                    )

                indexer = _self.indexer
                had_instance_forward = "forward" in indexer.__dict__
                previous = indexer.__dict__.get("forward")

                def fast_indexer(
                    hidden_states=None,
                    position_embeddings=None,
                    attention_mask=None,
                    cache=None,
                    **kw,
                ):
                    device = (
                        hidden_states.device
                        if hidden_states is not None
                        else torch.device("cuda")
                    )
                    return torch.arange(
                        kv_len, device=device, dtype=torch.long
                    ).view(1, 1, kv_len)

                indexer.forward = fast_indexer
                try:
                    return _orig(
                        hidden_states,
                        position_embeddings,
                        attention_mask=attention_mask,
                        cache=cache,
                        **kwargs,
                    )
                finally:
                    if had_instance_forward:
                        indexer.forward = previous
                    else:
                        del indexer.forward

            module.forward = types.MethodType(forward, module)
            module._qsa_short_patched = True
            self.patched += 1
        return self.patched


def patch_fast_qsa(model, adapter) -> int:
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    budget = int(getattr(text_cfg, "indexer_budget", 0) or 0)
    if budget <= 0:
        return 0
    return ShortContextQSAPatch(adapter, budget).attach()


__all__ = ["ShortContextQSAPatch", "patch_fast_qsa"]
