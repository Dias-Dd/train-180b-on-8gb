"""HuggingFace MoE adapter example + a self-contained offline validation.

Real OLMoE / Granite / Qwen checkpoints expose one of two expert layouts:

* fused tensors, e.g. Granite's
  ``model.layers.{L}.block_sparse_moe.input_linear.weight`` ``[E, 2*d_ff, d]``
  and ``output_linear.weight`` ``[E, d, d_ff]``;
* module lists, e.g. ``model.layers.{L}.mlp.experts.{E}.gate_proj.weight``.

``moe_cache.HFMoEAdapter`` supports both, plus normalized (Granite/Qwen) and
non-normalized (OLMoE ``norm_topk_prob=False``) top-k routing.  This module
keeps a tiny, dependency-free mock model so the adapter can be exercised
without a download:

    python examples/hf_moe_adapter.py --mock-hf

For real weights use ``examples/run_real_moe.py``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Allow `python examples/hf_moe_adapter.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moe_cache import HFMoEAdapter, export_atlas_html  # noqa: E402


# --------------------------------------------------------------------------- #
# Mock HuggingFace-style modules (naming-compatible, tiny, no downloads)
# --------------------------------------------------------------------------- #
class MockHFExpert(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dtype=None) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MockHFMoELayer(nn.Module):
    def __init__(
        self, d_model: int, d_ff: int, num_experts: int, k: int, shared: bool, dtype=None
    ) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, num_experts, bias=False, dtype=dtype)
        self.experts = nn.ModuleList(
            [MockHFExpert(d_model, d_ff, dtype=dtype) for _ in range(num_experts)]
        )
        self.shared_expert = (
            MockHFExpert(d_model, d_ff, dtype=dtype) if shared else None
        )
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.gate(x.to(self.gate.weight.dtype)).float()
        probs = torch.softmax(logits, dim=-1)
        top_p, top_i = torch.topk(probs, self.k, dim=-1)
        top_p = top_p / top_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        out = torch.zeros(x.shape[0], x.shape[-1], dtype=torch.float32, device=x.device)
        if self.shared_expert is not None:
            out += self.shared_expert(x).float()
        for b in range(x.shape[0]):
            for j in range(self.k):
                e = int(top_i[b, j])
                out[b] += top_p[b, j] * self.experts[e](x[b : b + 1]).float()[0]
        return out.to(x.dtype)


class _MockInnerModel(nn.Module):
    def __init__(self, layers: List[MockHFMoELayer]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)


class MockHFMoEModel(nn.Module):
    """state_dict keys mimic ``model.layers....experts...``."""

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        d_ff: int,
        num_experts: int,
        k: int = 2,
        shared: bool = True,
        dtype=None,
        std: float = 0.02,
    ) -> None:
        super().__init__()
        layers = [
            MockHFMoELayer(d_model, d_ff, num_experts, k, shared, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.model = _MockInnerModel(layers)
        self.d_model = d_model
        self.num_experts = num_experts
        self.k = k
        with torch.no_grad():
            for p in self.parameters():
                p.normal_(0.0, std)

    @property
    def moe_layers(self) -> List[MockHFMoELayer]:
        return list(self.model.layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.model.layers:
            h = layer(h)
        return h


# --------------------------------------------------------------------------- #
# Mock validation
# --------------------------------------------------------------------------- #
def run_mock(args: argparse.Namespace) -> int:
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.dtype]
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    mock = MockHFMoEModel(
        num_layers=args.layers,
        d_model=args.d_model,
        d_ff=args.d_ff,
        num_experts=args.experts,
        k=args.k,
        shared=not args.no_shared,
        dtype=dtype,
    ).to(device)
    mock.eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    k = max(1, min(args.k, args.experts))
    k_max = max(1, min(args.k_max, args.experts))
    k_min = max(1, min(args.k_min, k_max))
    adapter = HFMoEAdapter(
        mock,
        dtype=dtype,
        device=str(device),
        l3_path=out_dir / "mock_hf_l3_pack.bin",
        l1_slots=args.l1_slots or max(2, (args.layers * args.experts) // 2),
        policy=args.policy,
        router_policy=args.router,
        k=k,
        k_min=k_min,
        k_max=k_max,
        top_p=args.top_p,
        affinity_eps=args.affinity_eps,
        warm_budget=2,
        attach=False,
    )
    print(
        f"[mock-hf] layers={args.layers} experts={args.experts} "
        f"d_model={args.d_model} d_ff={args.d_ff} k={args.k} "
        f"device={device} dtype={dtype} L1_slots={adapter.cache.n_l1_slots}"
    )

    x = torch.randn(args.tokens, args.d_model, device=device, dtype=dtype) * 0.2
    with torch.no_grad():
        reference = mock(x)
        actual = adapter.model.forward_prefill(
            x,
            router_logits=adapter.logits_for_all_layers(x),
            step=0,
            warm_start=False,
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    diff = (actual.float() - reference.float()).abs().max().item()
    tol = 1e-5 if dtype == torch.float32 else (1e-2 if dtype == torch.bfloat16 else 1e-3)
    equivalence = diff <= tol
    print(
        f"[equivalence] max_abs_diff={diff:.3e} atol={tol:.0e} "
        f"{'PASS' if equivalence else 'FAIL'}"
    )

    # Short decode session on a fixed hidden state to exercise the cache.
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
    t0 = time.perf_counter()
    tokens = 0
    last = x[:1].clone()
    with torch.no_grad():
        for step in range(args.steps):
            logits = adapter.logits_for_all_layers(last)
            last = adapter.model.forward_decode(
                last, router_logits=logits, step=step + 1
            )
            tokens += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    after = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
    peak = (
        torch.cuda.max_memory_allocated(device) / 1024**2
        if device.type == "cuda"
        else 0.0
    )
    stats = adapter.cache.snapshot()
    print(
        f"[inference] steps={args.steps} tokens={tokens} "
        f"hit_rate={100 * stats['hit_rate']:.1f}% "
        f"{tokens / max(elapsed, 1e-9):.1f} tok/s "
        f"alloc_delta={(after - before) / 1024**2:.2f} MB peak={peak:.1f} MB"
    )
    atlas = export_atlas_html(
        adapter.telemetry,
        out_dir / "mock_hf_atlas.html",
        title="Mock HF MoE — Tiered Cache Atlas",
        metadata={"workload": "mock_hf_decode", "policy": args.policy},
    )
    print(f"[atlas] {atlas}")
    ok = equivalence and tokens == args.steps and torch.isfinite(last).all().item()
    print("MOCK-HF OK" if ok else "MOCK-HF FAILED")
    adapter.close()
    return 0 if ok else 1


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mock-hf", action="store_true", help="run the built-in mock HF check")
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--experts", type=int, default=6)
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--d-ff", type=int, default=64)
    p.add_argument("--tokens", type=int, default=5)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--k-min", type=int, default=1)
    p.add_argument("--k-max", type=int, default=6)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--affinity-eps", type=float, default=0.25)
    p.add_argument("--l1-slots", type=int, default=None)
    p.add_argument("--policy", choices=["2q", "lru"], default="2q")
    p.add_argument("--router", choices=["topk", "top_p", "cache_affinity"], default="topk")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--no-shared", action="store_true")
    p.add_argument("--out-dir", default="outputs")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    if not args.mock_hf:
        print(
            "This example contains the offline mock validation. For real weights "
            "run:\n  python examples/run_real_moe.py --help\n"
            "or re-run this file with --mock-hf."
        )
        return 0
    return run_mock(args)


if __name__ == "__main__":
    raise SystemExit(main())
