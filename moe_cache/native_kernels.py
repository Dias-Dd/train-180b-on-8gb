"""ctypes wrappers for the native W4A16 kernels.

The DLLs are built by :mod:`moe_cache.native_build` into
``moe_cache/_native`` and loaded instantly here; no compilation happens on the
import path.  Both wrappers accept plain :class:`torch.Tensor` payloads, which
keeps the Python integration identical to the existing PyTorch path.

The CUDA payload supports ``group_size=32`` inference and a tiled fused
backward for any ``group_size`` (the 8-nibble fast path requires multiples of
8; other sizes use the scalar fallback).  A second fused entry point handles
many pre-gathered tokens in one call (``forward_batch_w4a16``); backward and
forward segment lists larger than 64 are chunked inside the C++ host wrapper.
Per-segment expert LoRA is folded into the same kernels through
``forward_batch_w4a16_lora`` / ``run_backward_lora``: the low-rank projection
is staged in shared memory on the fast path, so no extra ``d_ff``-sized buffer
is ever materialised.
"""

from __future__ import annotations

import ctypes
import threading
from collections import deque
import os
from typing import List, Optional, Sequence

import torch

from .native_build import load

# The MSVC OpenMP runtime busy-waits ~200 ms after every parallel region by
# default.  Decode calls the CPU kernel 40x/token with GPU work in between, so
# the 24 worker threads would otherwise spin for the whole token and steal
# cycles from the Python/CUDA driver threads.  These must be set before the
# runtime is initialised (i.e. before the DLL is loaded).
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")

MAX_EXPERTS = 16


def _tensor_list(payloads: Sequence[torch.Tensor]) -> List[torch.Tensor]:
    out = []
    for p in payloads:
        if not torch.is_tensor(p):
            raise TypeError("payloads must be torch.Tensor")
        out.append(p)
    return out


def _lora_ptr_array(
    entries: Optional[Sequence[Optional[torch.Tensor]]],
    n: int,
    device: torch.device,
) -> tuple:
    """Build a host ``float* [n]`` array, casting only when unavoidable.

    ``None`` for the whole sequence passes a NULL array; ``None`` entries pass
    a NULL pointer for that segment (frozen expert / projection).  Float32
    contiguous tensors are used zero-copy; anything else goes through a small
    temporary that is kept alive until the native call returns.
    """

    if entries is None:
        return None, []
    if len(entries) != n:
        raise ValueError("LoRA pointer lists must have one entry per segment")
    temps: List[torch.Tensor] = []
    addresses: List[int] = []
    for item in entries:
        if item is None:
            addresses.append(0)
            continue
        if not torch.is_tensor(item):
            raise TypeError("LoRA pointers must be torch.Tensor or None")
        tensor = item.detach()
        if tensor.device != device:
            tensor = tensor.to(device)
        if tensor.dtype != torch.float32:
            tensor = tensor.to(torch.float32)
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        temps.append(tensor)
        addresses.append(int(tensor.data_ptr()))
    ptr_type = ctypes.c_void_p * max(1, n)
    return ptr_type(*addresses), temps


def _lora_grad_array(
    entries: Optional[Sequence[Optional[torch.Tensor]]],
    n: int,
    device: torch.device,
) -> tuple:
    """Host array for an in-place ``grad_A`` / ``grad_B`` accumulator.

    The native kernel accumulates with ``atomicAdd`` into pre-zeroed buffers.
    Non-float32 or non-contiguous targets get a zeroed float32 temporary; the
    caller folds it back with ``pending`` after the kernel has been enqueued.
    """

    if entries is None:
        return None, []
    if len(entries) != n:
        raise ValueError("LoRA grad lists must have one entry per segment")
    temps: List[torch.Tensor] = []
    pending: List[tuple] = []
    addresses: List[int] = []
    for item in entries:
        if item is None:
            addresses.append(0)
            continue
        if not torch.is_tensor(item):
            raise TypeError("LoRA gradient slots must be torch.Tensor or None")
        tensor = item.detach()
        if tensor.device != device:
            tensor = tensor.to(device)
        direct = (
            tensor.dtype == torch.float32
            and tensor.is_contiguous()
            and tensor.device == device
        )
        if direct:
            temps.append(tensor)
            addresses.append(int(tensor.data_ptr()))
        else:
            temp = torch.zeros(
                tensor.shape, dtype=torch.float32, device=device
            )
            temps.append(temp)
            pending.append((temp, tensor))
            addresses.append(int(temp.data_ptr()))
    ptr_type = ctypes.c_void_p * max(1, n)
    return ptr_type(*addresses), pending


def _required_lora_count(entries, n: int) -> None:
    if entries is not None and len(entries) != n:
        raise ValueError("LoRA pointer lists must have one entry per segment")


class CPUMoeKernel:
    """AVX2 + OpenMP W4A16 SwiGLU over host-resident packed payloads."""

    def __init__(self) -> None:
        self.lib = load("cpu_w4a16")
        if self.lib is None:
            raise RuntimeError(
                "cpu_w4a16.dll is not built; run "
                "`python -m moe_cache.native_build --cpu`"
            )
        self.fn = self.lib.moe_w4a16_swiglu_cpu
        self.fn.restype = ctypes.c_int
        self.fn.argtypes = [
            ctypes.c_void_p,  # x
            ctypes.c_int,  # d_model
            ctypes.c_void_p,  # packed ptrs
            ctypes.c_void_p,  # scale ptrs
            ctypes.c_void_p,  # router weights
            ctypes.c_int,  # n_experts
            ctypes.c_int,  # d_ff
            ctypes.c_int,  # group_size
            ctypes.c_void_p,  # out
            ctypes.c_int,  # threads
            ctypes.c_void_p,  # act workspace
        ]
        self._act = {}
        self._out = {}
        self.threads = int(self.lib.moe_native_omp_max_threads())
        self.features = int(self.lib.moe_native_cpu_features())
        # PLE fast gather (mmap shard lookup + row copy + FP8/BF16 convert).
        self.ple_fn = getattr(self.lib, "moe_ple_gather_cpu", None)
        if self.ple_fn is not None:
            self.ple_fn.restype = ctypes.c_int
            self.ple_fn.argtypes = [
                ctypes.c_void_p,  # int64 ids
                ctypes.c_int,  # n_ids
                ctypes.c_void_p,  # shard base pointers
                ctypes.c_void_p,  # shard start rows (int64)
                ctypes.c_void_p,  # shard row counts (int32)
                ctypes.c_int,  # n_shards
                ctypes.c_int,  # row_bytes
                ctypes.c_int,  # cols
                ctypes.c_int,  # in_dtype
                ctypes.c_int,  # out_dtype
                ctypes.c_float,  # scale
                ctypes.c_void_p,  # out staging
                ctypes.c_int,  # threads
            ]

    def ple_gather(
        self,
        ids_cpu: torch.Tensor,
        shard_ptrs: Sequence[int],
        shard_starts: torch.Tensor,
        shard_rows: torch.Tensor,
        *,
        row_bytes: int,
        cols: int,
        in_dtype: int,
        out_dtype: int,
        scale: float,
        out: torch.Tensor,
        threads: int = 0,
    ) -> int:
        """Native PLE gather into the caller's reusable host staging buffer."""
        if self.ple_fn is None:
            return -1
        n_ids = int(ids_cpu.numel())
        n_shards = len(shard_ptrs)
        if n_ids == 0:
            return 0
        ids_cpu = ids_cpu.detach().to(device="cpu", dtype=torch.int64).contiguous()
        starts = shard_starts.detach().to(device="cpu", dtype=torch.int64).contiguous()
        rows = shard_rows.detach().to(device="cpu", dtype=torch.int32).contiguous()
        ptr_type = ctypes.c_void_p * n_shards
        bases = ptr_type(*[int(p) for p in shard_ptrs])
        return int(
            self.ple_fn(
                int(ids_cpu.data_ptr()),
                n_ids,
                ctypes.cast(bases, ctypes.c_void_p),
                int(starts.data_ptr()),
                int(rows.data_ptr()),
                n_shards,
                int(row_bytes),
                int(cols),
                int(in_dtype),
                int(out_dtype),
                float(scale),
                int(out.data_ptr()),
                int(threads),
            )
        )

    def run(
        self,
        x: torch.Tensor,
        payloads: Sequence[torch.Tensor],
        weights: Sequence[float] | torch.Tensor,
        d_ff: int,
        d_model: int,
        group_size: int = 32,
        *,
        out: Optional[torch.Tensor] = None,
        threads: int = 0,
    ) -> torch.Tensor:
        n = len(payloads)
        if n == 0:
            return torch.zeros(d_model, dtype=torch.float32)
        if n > MAX_EXPERTS:
            raise ValueError(f"at most {MAX_EXPERTS} native experts are supported")
        if x.dtype != torch.float32 or x.device.type != "cpu":
            x = x.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if not x.is_contiguous():
            x = x.contiguous()
        packed_per = (d_ff * d_model) // 2
        key = (n, d_ff, d_model)
        act = self._act.get(key)
        if act is None:
            act = torch.empty(n * d_ff, dtype=torch.float32)
            self._act[key] = act
        if out is None:
            out = torch.empty(d_model, dtype=torch.float32)
        if not torch.is_tensor(weights):
            weights = torch.tensor(weights, dtype=torch.float32)
        else:
            weights = weights.detach().to(device="cpu", dtype=torch.float32).contiguous()

        packed = _tensor_list(payloads)
        ptr_type = ctypes.c_void_p * n
        pp = ptr_type(*[int(p.data_ptr()) for p in packed])
        sp = ptr_type(*[int(p.data_ptr()) + 3 * packed_per for p in packed])
        rc = self.fn(
            int(x.data_ptr()),
            int(d_model),
            pp,
            sp,
            int(weights.data_ptr()),
            int(n),
            int(d_ff),
            int(group_size),
            int(out.data_ptr()),
            int(threads),
            int(act.data_ptr()),
        )
        if rc != 0:
            raise RuntimeError(f"moe_w4a16_swiglu_cpu failed with code {rc}")
        return out


class CUDAMoeKernel:
    """Fused int4 GEMV SwiGLU over VRAM-resident packed payloads."""

    def dequantize_ptrs(self, sources, out, proj, group):
        """Unpack aligned slabs on the caller's stream, or decline for staging."""
        fn = getattr(self.lib, "dequant_w4a16_ptrs_to_bf16", None)
        n = len(sources)
        if (fn is None or not n or not out.is_cuda or out.requires_grad
                or not 0 < group < 2**31 or group % 32 or proj <= 0 or proj % group
                or out.shape != (n, 3 * proj) or not out.is_contiguous()
                or out.dtype not in (torch.bfloat16, torch.float16) or out.data_ptr() % 16):
            return False
        needed = 3 * proj // 2 + 6 * (proj // group)
        with torch.cuda.device(out.device):
            if torch.cuda.is_current_stream_capturing():
                return False
            stream = torch.cuda.current_stream()
            key = (out.device, stream.cuda_stream)
            rings = self._ptr_tls.__dict__.setdefault("rings", {})
            ring = rings.get(key)
            if ring is None or ring[0][0].numel() < n:
                ring = rings[key] = deque()
                with torch.inference_mode(False):
                    for _ in range(16):
                        host = torch.empty(max(256, n), dtype=torch.int64,
                                           device="cpu", pin_memory=True)
                        dev = torch.empty_like(host, device=out.device)
                        ring.append((host, dev, host.numpy().view("uint64"), torch.cuda.Event()))
            host, dev, addresses, copied = ring[0]
            # The CPU must wait for DMA. Device reuse is ordered by this stream.
            if not copied.query():
                copied.synchronize()
            for i, src in enumerate(sources):
                if (src.device != out.device or src.dtype != torch.uint8
                        or not src.is_contiguous() or src.numel() < needed):
                    return False
                addr = src.data_ptr()
                if addr % 16:
                    return False
                addresses[i] = addr
                src.record_stream(stream)
            out.record_stream(stream)
            dev[:n].copy_(host[:n], non_blocking=True)
            copied.record(stream)
            ring.rotate(-1)
            rc = fn(dev.data_ptr(), out.data_ptr(), n, proj, group,
                    out.dtype == torch.float16, stream.cuda_stream)
            if rc:
                raise RuntimeError(f"W4A16 pointer unpack launch failed ({rc})")
        return True

    def dequantize_batch(self, payloads, out, proj, group):
        fn = getattr(self.lib, "dequant_w4a16_to_bf16", None)
        if (fn is None or group <= 0 or group % 32 or proj <= 0 or proj % group
                or not payloads.is_cuda or out.device != payloads.device
                or payloads.ndim != 2 or payloads.dtype != torch.uint8
                or not len(payloads) or payloads.size(1) < 3 * proj // 2 + 6 * (proj // group)
                or out.shape != (len(payloads), 3 * proj)
                or out.dtype not in (torch.bfloat16, torch.float16)
                or out.requires_grad or not out.is_contiguous()
                or payloads.stride(1) != 1 or payloads.stride(0) < payloads.size(1)
                or (payloads.data_ptr() | payloads.stride(0) | out.data_ptr()) % 16):
            return False
        with torch.cuda.device(out.device):
            rc = fn(payloads.data_ptr(), out.data_ptr(), payloads.stride(0),
                    len(payloads), proj, group, out.dtype == torch.float16,
                    torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"W4A16 unpack launch failed ({rc})")
        return True

    def copy_h2d(self, destinations, sources, stream, *, prefer_overlap=False,
                 individual=False):
        """Return True for batch, False for individual, None for caller fallback.

        Caller keeps both sets of tensors alive until stream completion.
        """
        fn = getattr(self.lib, "cuda_memcpy_batch_h2d_async", None)
        n = len(sources)
        if fn is None or not n or n != len(destinations):
            return None
        for dst, src in zip(destinations, sources):
            if (dst.device != stream.device or src.device.type != "cpu"
                    or not src.is_pinned() or not src.is_contiguous()
                    or not dst.is_contiguous() or dst.dtype != src.dtype
                    or dst.numel() != src.numel() or not src.numel()):
                return None
        addresses = [d.data_ptr() for d in destinations]
        sizes = [d.nbytes for d in destinations]
        spans = sorted(zip(addresses, sizes))
        if any(a + size > b for (a, size), (b, _) in zip(spans, spans[1:])):
            return None
        return self._submit_h2d(fn, addresses, [s.data_ptr() for s in sources],
                                sizes, stream, -1 if individual else int(prefer_overlap))

    def copy_h2d_rows(self, dst, slots, src, rows, stream):
        """Validate two persistent arenas once instead of making 2N tensor views."""
        fn = getattr(self.lib, "cuda_memcpy_batch_h2d_async", None)
        n = len(slots)
        if (fn is None or not 2 <= n <= 128 or len(rows) != n
                or dst.device != stream.device or src.device.type != "cpu"
                or not src.is_pinned() or not src.is_contiguous() or not dst.is_contiguous()
                or src.ndim != 2 or dst.ndim != 2 or src.dtype != dst.dtype
                or src.size(1) != dst.size(1) or not src.size(1)
                or len(set(slots)) != n or min(slots) < 0 or max(slots) >= len(dst)
                or min(rows) < 0 or max(rows) >= len(src)):
            return None
        size = src.size(1) * src.element_size()
        d, s = dst.data_ptr(), src.data_ptr()
        return self._submit_h2d(fn, [d + i * size for i in slots],
                                [s + i * size for i in rows], [size] * n, stream, 1)

    @staticmethod
    def _submit_h2d(fn, addresses, sources, sizes, stream, mode):
        n = len(addresses)
        ptrs = ctypes.c_void_p * n
        with torch.cuda.device(stream.device):
            rc = fn(ptrs(*addresses), ptrs(*sources),
                    (ctypes.c_size_t * n)(*sizes), n, stream.cuda_stream, mode)
        if rc < 0:
            raise RuntimeError(f"H2D submission failed ({-rc})")
        return bool(rc)

    def __init__(self) -> None:
        self.lib = load("cuda_w4a16")
        if self.lib is None:
            raise RuntimeError(
                "cuda_w4a16.dll is not built; run "
                "`python -m moe_cache.native_build --cuda`"
            )
        ptr, size, integer = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
        self._ptr_tls = threading.local()
        if hasattr(self.lib, "dequant_w4a16_ptrs_to_bf16"):
            fn = self.lib.dequant_w4a16_ptrs_to_bf16
            fn.restype = integer
            fn.argtypes = [ptr, ptr, size, size, integer, integer, ptr]
        if hasattr(self.lib, "dequant_w4a16_to_bf16"):
            self.lib.dequant_w4a16_to_bf16.argtypes = [
                ptr, ptr, size, size, size, integer, integer, ptr]
        if hasattr(self.lib, "cuda_memcpy_batch_h2d_async"):
            self.lib.cuda_memcpy_batch_h2d_async.argtypes = [
                ptr, ptr, ptr, integer, ptr, integer]
        self.fn = self.lib.moe_w4a16_swiglu_cuda
        self.fn.restype = ctypes.c_int
        self.fn.argtypes = [
            ctypes.c_void_p,  # x bf16
            ctypes.c_int,  # d_model
            ctypes.c_void_p,  # packed ptrs
            ctypes.c_void_p,  # scale ptrs
            ctypes.c_void_p,  # router weights (host)
            ctypes.c_int,  # n_experts
            ctypes.c_int,  # d_ff
            ctypes.c_void_p,  # out f32
            ctypes.c_void_p,  # act bf16
            ctypes.c_void_p,  # stream
        ]
        self.bwd = getattr(self.lib, "moe_w4a16_swiglu_backward_cuda", None)
        if self.bwd is not None:
            self.bwd.restype = ctypes.c_int
            self.bwd.argtypes = [
                ctypes.c_void_p,  # x f32 [P, d_model]
                ctypes.c_void_p,  # grad f32 [P, d_model]
                ctypes.c_int,  # n_tokens
                ctypes.c_int,  # d_model
                ctypes.c_void_p,  # packed ptrs
                ctypes.c_void_p,  # scale ptrs
                ctypes.c_void_p,  # token starts
                ctypes.c_void_p,  # token counts
                ctypes.c_int,  # n_segments
                ctypes.c_int,  # d_ff
                ctypes.c_int,  # group_size
                ctypes.c_void_p,  # out dx f32
                ctypes.c_void_p,  # workspace f32
                ctypes.c_void_p,  # stream
            ]
        self._act = {}
        self._out = {}
        self._fwd_workspace = {}
        # Batched W4A16 SwiGLU forward over pre-gathered expert segments.
        self.fwd_batch = getattr(
            self.lib, "moe_w4a16_swiglu_forward_batch_cuda", None
        )
        if self.fwd_batch is not None:
            self.fwd_batch.restype = ctypes.c_int
            self.fwd_batch.argtypes = [
                ctypes.c_void_p,  # x f32 [P, d_model]
                ctypes.c_int,  # n_tokens
                ctypes.c_int,  # d_model
                ctypes.c_void_p,  # host array of packed pointers
                ctypes.c_void_p,  # host array of bf16 scale pointers
                ctypes.c_void_p,  # host token starts [n_segments]
                ctypes.c_void_p,  # host token counts [n_segments]
                ctypes.c_int,  # n_segments
                ctypes.c_int,  # d_ff
                ctypes.c_int,  # group_size
                ctypes.c_void_p,  # out f32 [P, d_model]
                ctypes.c_void_p,  # workspace f32 [P, d_ff]
                ctypes.c_void_p,  # stream
            ]
        # Fused W4A16 + expert-LoRA forward over pre-gathered segments.  Every
        # A/B pointer list may be ``None`` (projection frozen for all segments)
        # or contain ``None`` entries (frozen expert inside a mixed wave).
        self.fwd_batch_lora = getattr(
            self.lib, "moe_w4a16_swiglu_forward_lora_cuda", None
        )
        if self.fwd_batch_lora is not None:
            self.fwd_batch_lora.restype = ctypes.c_int
            self.fwd_batch_lora.argtypes = [
                ctypes.c_void_p,  # x f32 [P, d_model]
                ctypes.c_int,  # n_tokens
                ctypes.c_int,  # d_model
                ctypes.c_void_p,  # host array of packed pointers
                ctypes.c_void_p,  # host array of bf16 scale pointers
                ctypes.c_void_p,  # host token starts [n_segments]
                ctypes.c_void_p,  # host token counts [n_segments]
                ctypes.c_int,  # n_segments
                ctypes.c_int,  # d_ff
                ctypes.c_int,  # group_size
                ctypes.c_void_p,  # out f32 [P, d_model]
                ctypes.c_void_p,  # workspace f32 [P, d_ff]
                ctypes.c_void_p,  # stream
                ctypes.c_int,  # rank
                ctypes.c_float,  # scaling
                ctypes.c_void_p,  # a_gate per segment
                ctypes.c_void_p,  # b_gate per segment
                ctypes.c_void_p,  # a_up per segment
                ctypes.c_void_p,  # b_up per segment
                ctypes.c_void_p,  # a_down per segment
                ctypes.c_void_p,  # b_down per segment
            ]
        # Fused W4A16 + expert-LoRA VJP.  ``workspace`` stays 3*P*d_ff floats;
        # the small [P, rank] projections are allocated internally.
        self.bwd_lora = getattr(
            self.lib, "moe_w4a16_swiglu_backward_lora_cuda", None
        )
        if self.bwd_lora is not None:
            self.bwd_lora.restype = ctypes.c_int
            self.bwd_lora.argtypes = [
                ctypes.c_void_p,  # x f32 [P, d_model]
                ctypes.c_void_p,  # grad f32 [P, d_model]
                ctypes.c_int,  # n_tokens
                ctypes.c_int,  # d_model
                ctypes.c_void_p,  # packed pointers
                ctypes.c_void_p,  # scale pointers
                ctypes.c_void_p,  # token starts
                ctypes.c_void_p,  # token counts
                ctypes.c_int,  # n_segments
                ctypes.c_int,  # d_ff
                ctypes.c_int,  # group_size
                ctypes.c_void_p,  # out dx f32
                ctypes.c_void_p,  # workspace f32
                ctypes.c_void_p,  # stream
                ctypes.c_int,  # rank
                ctypes.c_float,  # scaling
                ctypes.c_void_p,  # a_gate
                ctypes.c_void_p,  # b_gate
                ctypes.c_void_p,  # a_up
                ctypes.c_void_p,  # b_up
                ctypes.c_void_p,  # a_down
                ctypes.c_void_p,  # b_down
                ctypes.c_void_p,  # grad_a_gate
                ctypes.c_void_p,  # grad_b_gate
                ctypes.c_void_p,  # grad_a_up
                ctypes.c_void_p,  # grad_b_up
                ctypes.c_void_p,  # grad_a_down
                ctypes.c_void_p,  # grad_b_down
            ]
        major, minor, sms = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        rc = self.lib.moe_cuda_device_info(            ctypes.byref(major), ctypes.byref(minor), ctypes.byref(sms)
        )
        self.device_info = {
            "rc": int(rc),
            "major": int(major.value),
            "minor": int(minor.value),
            "sms": int(sms.value),
        }
        # Fused INT8 weight-only GEMV for M<=4 (lm_head / dense L0 decode).
        self.int8_fn = getattr(self.lib, "moe_int8_linear_cuda", None)
        if self.int8_fn is not None:
            self.int8_fn.restype = ctypes.c_int
            self.int8_fn.argtypes = [
                ctypes.c_void_p,  # x bf16 [M, K]
                ctypes.c_void_p,  # int8 weight [N, K]
                ctypes.c_void_p,  # f32 scale [N] (or [1])
                ctypes.c_void_p,  # optional bias
                ctypes.c_int,  # M
                ctypes.c_int,  # N
                ctypes.c_int,  # K
                ctypes.c_int,  # per_channel
                ctypes.c_int,  # bias is float32
                ctypes.c_void_p,  # out bf16 [M, N]
                ctypes.c_void_p,  # stream
            ]

    def int8_linear(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        per_channel: bool = True,
    ) -> Optional[torch.Tensor]:
        """Fused single/few-token INT8 GEMV (bf16 activations, bf16 output)."""
        if self.int8_fn is None:
            return None
        if not (x.is_cuda and x.dtype == torch.bfloat16 and weight.dtype == torch.int8):
            return None
        if x.dim() < 2 or weight.dim() != 2:
            return None
        in_features = int(weight.shape[1])
        out_features = int(weight.shape[0])
        if x.shape[-1] != in_features or in_features % 4 != 0:
            return None
        flat = x.reshape(-1, in_features)
        m = int(flat.shape[0])
        if m < 1 or m > 4:
            return None
        flat = flat.contiguous()
        weight = weight.contiguous()
        scale = scale.detach().to(device=x.device, dtype=torch.float32).contiguous()
        out = torch.empty(
            (*x.shape[:-1], out_features), dtype=torch.bfloat16, device=x.device
        )
        bias_ptr = 0
        bias_f32 = 1
        if bias is not None:
            b = bias.detach().to(device=x.device).contiguous()
            bias_ptr = int(b.data_ptr())
            bias_f32 = 1 if b.dtype == torch.float32 else 0
            if b.dtype not in (torch.float32, torch.bfloat16):
                bias_ptr = 0
        stream = torch.cuda.current_stream(x.device).cuda_stream
        rc = self.int8_fn(
            int(flat.data_ptr()),
            int(weight.data_ptr()),
            int(scale.data_ptr()),
            bias_ptr,
            m,
            out_features,
            in_features,
            1 if per_channel else 0,
            bias_f32,
            int(out.data_ptr()),
            int(stream),
        )
        if rc != 0:
            raise RuntimeError(f"moe_int8_linear_cuda failed with code {rc}")
        return out

    def run(
        self,
        x: torch.Tensor,
        payloads: Sequence[torch.Tensor],
        weights: Sequence[float] | torch.Tensor,
        d_ff: int,
        d_model: int,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n = len(payloads)
        if n == 0:
            return torch.zeros(d_model, dtype=torch.float32, device=x.device)
        if n > MAX_EXPERTS:
            raise ValueError(f"at most {MAX_EXPERTS} native experts are supported")
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        if x.dim() != 1:
            x = x.reshape(-1)
        if not x.is_contiguous():
            x = x.contiguous()
        packed_per = (d_ff * d_model) // 2
        key = (n, d_ff, d_model, x.device)
        act = self._act.get(key)
        if act is None:
            act = torch.empty(
                n * d_ff, dtype=torch.bfloat16, device=x.device
            )
            self._act[key] = act
        if out is None:
            out = self._out.get(key)
            if out is None:
                out = torch.empty(d_model, dtype=torch.float32, device=x.device)
                self._out[key] = out
        if not torch.is_tensor(weights):
            weights = torch.tensor(weights, dtype=torch.float32)
        else:
            weights = weights.detach().to(device="cpu", dtype=torch.float32).contiguous()

        ptr_type = ctypes.c_void_p * n
        pp = ptr_type(*[int(p.data_ptr()) for p in payloads])
        sp = ptr_type(*[int(p.data_ptr()) + 3 * packed_per for p in payloads])
        stream = torch.cuda.current_stream(x.device).cuda_stream
        rc = self.fn(
            int(x.data_ptr()),
            int(d_model),
            pp,
            sp,
            int(weights.data_ptr()),
            int(n),
            int(d_ff),
            int(out.data_ptr()),
            int(act.data_ptr()),
            int(stream),
        )
        if rc != 0:
            raise RuntimeError(f"moe_w4a16_swiglu_cuda failed with code {rc}")
        return out

    def run_backward(
        self,
        x: torch.Tensor,
        grad_out: torch.Tensor,
        payloads: Sequence[torch.Tensor],
        token_offsets: Sequence[int],
        token_counts: Sequence[int],
        d_ff: int,
        d_model: int,
        group_size: int = 32,
        *,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fused W4A16 SwiGLU VJP over packed expert slabs.

        ``x``/``grad_out`` are float32 ``[P, d_model]`` rows sorted into
        contiguous per-expert segments.  No BF16 ``[E, 3, d_ff, d_model]``
        weight slab is materialised; only a small ``3*P*d_ff`` float32
        workspace holds gate/up/pre-activation values.
        """

        if self.bwd is None:
            raise RuntimeError("the loaded CUDA DLL has no fused backward kernel")
        n = len(payloads)
        if n == 0:
            return torch.zeros(
                (0, d_model), dtype=torch.float32, device=x.device
            )
        # The CUDA host wrapper chunks >64 segment lists internally; the
        # Python side only guards against absurd sizes.
        if n > 4096:
            raise ValueError("at most 4096 native backward segments are supported")
        if x.dim() != 2 or grad_out.shape != (x.shape[0], d_model):
            raise ValueError("x/grad_out must be [P, d_model]")
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        if grad_out.dtype != torch.float32:
            grad_out = grad_out.to(torch.float32)
        x = x.contiguous()
        grad_out = grad_out.contiguous()
        if out is None:
            out = torch.empty(
                (x.shape[0], d_model), dtype=torch.float32, device=x.device
            )
        if workspace is None:
            workspace = torch.empty(
                3 * x.shape[0] * d_ff,
                dtype=torch.float32,
                device=x.device,
            )
        packed_per = (d_ff * d_model) // 2
        ptr_type = ctypes.c_void_p * n
        pp = ptr_type(*[int(p.data_ptr()) for p in payloads])
        sp = ptr_type(*[int(p.data_ptr()) + 3 * packed_per for p in payloads])
        off_type = ctypes.c_int * n
        offsets = off_type(*[int(v) for v in token_offsets])
        counts = off_type(*[int(v) for v in token_counts])
        stream = torch.cuda.current_stream(x.device).cuda_stream
        rc = self.bwd(
            int(x.data_ptr()),
            int(grad_out.data_ptr()),
            int(x.shape[0]),
            int(d_model),
            pp,
            sp,
            offsets,
            counts,
            int(n),
            int(d_ff),
            int(group_size),
            int(out.data_ptr()),
            int(workspace.data_ptr()),
            int(stream),
        )
        if rc != 0:
            raise RuntimeError(
                f"moe_w4a16_swiglu_backward_cuda failed with code {rc}"
            )
        return out


    def forward_batch_w4a16(
        self,
        x_sorted: torch.Tensor,
        payloads: Sequence[torch.Tensor],
        starts: Sequence[int],
        counts: Sequence[int],
        d_ff: int,
        group_size: int = 32,
    ) -> torch.Tensor:
        """Fused W4A16 SwiGLU forward for pre-gathered expert segments.

        ``x_sorted`` is a float32 ``[P, d_model]`` tensor whose rows are laid
        out in segment order.  ``starts[i]``/``counts[i]`` delimit the rows of
        expert ``i`` inside that tensor; the payloads are the raw packed
        ``[gate|up|down]`` + bf16-scale slabs (zero-copy views are fine).
        Returns a fresh float32 ``[P, d_model]`` tensor.  The ``[P, d_ff]``
        activation workspace is cached by shape/device to avoid per-call
        allocations; the output is deliberately allocated per call so callers
        may hold it indefinitely.
        """

        if self.fwd_batch is None:
            raise RuntimeError(
                "the loaded CUDA library has no batched W4A16 forward kernel"
            )
        if not torch.is_tensor(x_sorted) or x_sorted.dim() != 2:
            raise ValueError("x_sorted must be a 2-D tensor")
        if not x_sorted.is_cuda:
            raise ValueError("x_sorted must be a CUDA tensor")
        x = x_sorted.detach()
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        if not x.is_contiguous():
            x = x.contiguous()
        n_tokens, d_model = int(x.shape[0]), int(x.shape[1])
        d_ff = int(d_ff)
        group_size = int(group_size)
        if torch.is_tensor(starts):
            starts = starts.detach().to("cpu").tolist()
        if torch.is_tensor(counts):
            counts = counts.detach().to("cpu").tolist()
        n = len(payloads)
        if d_ff <= 0 or d_model <= 0:
            raise ValueError("d_ff and d_model must be positive")
        if group_size <= 0 or d_model % group_size or d_ff % group_size:
            raise ValueError(
                "d_model and d_ff must be divisible by group_size "
                f"({d_model}, {d_ff}, {group_size})"
            )
        if n > 4096:
            raise ValueError("at most 4096 native forward segments are supported")
        if len(starts) != n or len(counts) != n:
            raise ValueError("starts/counts must have one entry per payload")
        if n == 0:
            if n_tokens != 0:
                raise ValueError("non-empty x_sorted needs at least one segment")
            return torch.empty(
                (0, d_model), dtype=torch.float32, device=x.device
            )
        offset = 0
        start_values: List[int] = []
        count_values: List[int] = []
        for start, count in zip(starts, counts):
            start_i, count_i = int(start), int(count)
            if start_i != offset or count_i < 0:
                raise ValueError(
                    "starts/counts must partition [0, P) in order"
                )
            start_values.append(start_i)
            count_values.append(count_i)
            offset += count_i
        if offset != n_tokens:
            raise ValueError(
                f"segments cover {offset} rows but x_sorted has {n_tokens}"
            )

        proj_elems = d_ff * d_model
        packed_per = proj_elems // 2
        scales_per = proj_elems // group_size
        expected = 3 * packed_per + 6 * scales_per
        tensor_payloads: List[torch.Tensor] = []
        for payload in payloads:
            if not torch.is_tensor(payload):
                raise TypeError("payloads must be torch.Tensor")
            if payload.device != x.device:
                raise ValueError("every payload must live on x_sorted.device")
            if payload.numel() != expected:
                raise ValueError(
                    f"w4a16 payload has {payload.numel()} elements, expected "
                    f"{expected}"
                )
            if int(payload.data_ptr()) % 4:
                raise ValueError("payload pointers must be 4-byte aligned")
            tensor_payloads.append(payload.contiguous())

        key = (n_tokens, d_ff, x.device)
        workspace = self._fwd_workspace.get(key)
        if workspace is None:
            workspace = torch.empty(
                (n_tokens, d_ff), dtype=torch.float32, device=x.device
            )
            self._fwd_workspace[key] = workspace
            if len(self._fwd_workspace) > 8:
                self._fwd_workspace.pop(next(iter(self._fwd_workspace)))
        out = torch.empty(
            (n_tokens, d_model), dtype=torch.float32, device=x.device
        )

        ptr_type = ctypes.c_void_p * n
        pp = ptr_type(*[int(p.data_ptr()) for p in tensor_payloads])
        sp = ptr_type(
            *[int(p.data_ptr()) + 3 * packed_per for p in tensor_payloads]
        )
        int_type = ctypes.c_int * n
        start_arr = int_type(*start_values)
        count_arr = int_type(*count_values)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        rc = self.fwd_batch(
            int(x.data_ptr()),
            n_tokens,
            d_model,
            pp,
            sp,
            start_arr,
            count_arr,
            n,
            d_ff,
            group_size,
            int(out.data_ptr()),
            int(workspace.data_ptr()),
            int(stream),
        )
        if rc != 0:
            raise RuntimeError(
                f"moe_w4a16_swiglu_forward_batch_cuda failed with code {rc}"
            )
        return out

    def forward_batch_w4a16_lora(
        self,
        x_sorted: torch.Tensor,
        payloads: Sequence[torch.Tensor],
        starts: Sequence[int],
        counts: Sequence[int],
        d_ff: int,
        group_size: int = 32,
        *,
        rank: int,
        scaling: float,
        a_gate=None,
        b_gate=None,
        a_up=None,
        b_up=None,
        a_down=None,
        b_down=None,
    ) -> torch.Tensor:
        """Fused W4A16 SwiGLU forward with per-segment expert LoRA.

        Each ``a_*``/``b_*`` entry is a float32 ``[rank, in]`` / ``[out, rank]``
        tensor for that segment, or ``None`` for a frozen expert/projection.
        A ``None`` list (not just a ``None`` entry) disables that projection for
        the whole wave.  The kernel reproduces
        ``ExpertLoRABank.apply_swiglu`` in float32 and never materialises a
        d_ff-sized LoRA delta buffer.
        """

        if self.fwd_batch_lora is None:
            raise RuntimeError(
                "the loaded CUDA library has no LoRA batched W4A16 forward"
            )
        if not torch.is_tensor(x_sorted) or x_sorted.dim() != 2:
            raise ValueError("x_sorted must be a 2-D tensor")
        if not x_sorted.is_cuda:
            raise ValueError("x_sorted must be a CUDA tensor")
        x = x_sorted.detach()
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        if not x.is_contiguous():
            x = x.contiguous()
        n_tokens, d_model = int(x.shape[0]), int(x.shape[1])
        d_ff = int(d_ff)
        group_size = int(group_size)
        rank = int(rank)
        if rank <= 0:
            raise ValueError("rank must be positive")
        if torch.is_tensor(starts):
            starts = starts.detach().to("cpu").tolist()
        if torch.is_tensor(counts):
            counts = counts.detach().to("cpu").tolist()
        n = len(payloads)
        if d_ff <= 0 or d_model <= 0:
            raise ValueError("d_ff and d_model must be positive")
        if group_size <= 0 or d_model % group_size or d_ff % group_size:
            raise ValueError(
                "d_model and d_ff must be divisible by group_size "
                f"({d_model}, {d_ff}, {group_size})"
            )
        if n > 4096:
            raise ValueError("at most 4096 native forward segments are supported")
        if len(starts) != n or len(counts) != n:
            raise ValueError("starts/counts must have one entry per payload")
        for entries in (a_gate, b_gate, a_up, b_up, a_down, b_down):
            _required_lora_count(entries, n)
        if n == 0:
            if n_tokens != 0:
                raise ValueError("non-empty x_sorted needs at least one segment")
            return torch.empty(
                (0, d_model), dtype=torch.float32, device=x.device
            )
        offset = 0
        start_values: List[int] = []
        count_values: List[int] = []
        for start, count in zip(starts, counts):
            start_i, count_i = int(start), int(count)
            if start_i != offset or count_i < 0:
                raise ValueError("starts/counts must partition [0, P) in order")
            start_values.append(start_i)
            count_values.append(count_i)
            offset += count_i
        if offset != n_tokens:
            raise ValueError(
                f"segments cover {offset} rows but x_sorted has {n_tokens}"
            )

        proj_elems = d_ff * d_model
        packed_per = proj_elems // 2
        scales_per = proj_elems // group_size
        expected = 3 * packed_per + 6 * scales_per
        tensor_payloads: List[torch.Tensor] = []
        for payload in payloads:
            if not torch.is_tensor(payload):
                raise TypeError("payloads must be torch.Tensor")
            if payload.device != x.device:
                raise ValueError("every payload must live on x_sorted.device")
            if payload.numel() != expected:
                raise ValueError(
                    f"w4a16 payload has {payload.numel()} elements, expected "
                    f"{expected}"
                )
            if int(payload.data_ptr()) % 4:
                raise ValueError("payload pointers must be 4-byte aligned")
            tensor_payloads.append(payload.contiguous())

        key = (n_tokens, d_ff, x.device)
        workspace = self._fwd_workspace.get(key)
        if workspace is None:
            workspace = torch.empty(
                (n_tokens, d_ff), dtype=torch.float32, device=x.device
            )
            self._fwd_workspace[key] = workspace
            if len(self._fwd_workspace) > 8:
                self._fwd_workspace.pop(next(iter(self._fwd_workspace)))
        out = torch.empty(
            (n_tokens, d_model), dtype=torch.float32, device=x.device
        )

        ptr_type = ctypes.c_void_p * n
        pp = ptr_type(*[int(p.data_ptr()) for p in tensor_payloads])
        sp = ptr_type(
            *[int(p.data_ptr()) + 3 * packed_per for p in tensor_payloads]
        )
        int_type = ctypes.c_int * n
        start_arr = int_type(*start_values)
        count_arr = int_type(*count_values)
        lora_arrays = []
        keepalive: List[torch.Tensor] = []
        for entries in (a_gate, b_gate, a_up, b_up, a_down, b_down):
            arr, temps = _lora_ptr_array(entries, n, x.device)
            lora_arrays.append(arr)
            keepalive.extend(temps)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        rc = self.fwd_batch_lora(
            int(x.data_ptr()),
            n_tokens,
            d_model,
            pp,
            sp,
            start_arr,
            count_arr,
            n,
            d_ff,
            group_size,
            int(out.data_ptr()),
            int(workspace.data_ptr()),
            int(stream),
            rank,
            float(scaling),
            *lora_arrays,
        )
        del keepalive
        if rc != 0:
            raise RuntimeError(
                f"moe_w4a16_swiglu_forward_lora_cuda failed with code {rc}"
            )
        return out

    def run_backward_lora(
        self,
        x: torch.Tensor,
        grad_out: torch.Tensor,
        payloads: Sequence[torch.Tensor],
        token_offsets: Sequence[int],
        token_counts: Sequence[int],
        d_ff: int,
        d_model: int,
        group_size: int = 32,
        *,
        rank: int,
        scaling: float,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        a_gate=None,
        b_gate=None,
        a_up=None,
        b_up=None,
        a_down=None,
        b_down=None,
        grad_a_gate=None,
        grad_b_gate=None,
        grad_a_up=None,
        grad_b_up=None,
        grad_a_down=None,
        grad_b_down=None,
    ) -> torch.Tensor:
        """Fused W4A16 SwiGLU VJP with expert LoRA and parameter gradients.

        ``workspace`` keeps the frozen-kernel contract of ``3*P*d_ff`` floats;
        the small ``[P, rank]`` projections are internal.  Every ``grad_*``
        entry is a pre-zeroed per-segment view accumulated with ``atomicAdd``
        (or ``None`` to skip that segment/projection).
        """

        if self.bwd_lora is None:
            raise RuntimeError(
                "the loaded CUDA library has no LoRA fused backward kernel"
            )
        n = len(payloads)
        if n == 0:
            return torch.zeros(
                (0, d_model), dtype=torch.float32, device=x.device
            )
        if n > 4096:
            raise ValueError("at most 4096 native backward segments are supported")
        if x.dim() != 2 or grad_out.shape != (x.shape[0], d_model):
            raise ValueError("x/grad_out must be [P, d_model]")
        rank = int(rank)
        if rank <= 0:
            raise ValueError("rank must be positive")
        for entries in (
            a_gate, b_gate, a_up, b_up, a_down, b_down,
            grad_a_gate, grad_b_gate, grad_a_up, grad_b_up,
            grad_a_down, grad_b_down,
        ):
            _required_lora_count(entries, n)
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        if grad_out.dtype != torch.float32:
            grad_out = grad_out.to(torch.float32)
        x = x.contiguous()
        grad_out = grad_out.contiguous()
        if out is None:
            out = torch.empty(
                (x.shape[0], d_model), dtype=torch.float32, device=x.device
            )
        if workspace is None:
            workspace = torch.empty(
                3 * x.shape[0] * d_ff,
                dtype=torch.float32,
                device=x.device,
            )
        packed_per = (d_ff * d_model) // 2
        ptr_type = ctypes.c_void_p * n
        pp = ptr_type(*[int(p.data_ptr()) for p in payloads])
        sp = ptr_type(*[int(p.data_ptr()) + 3 * packed_per for p in payloads])
        off_type = ctypes.c_int * n
        offsets = off_type(*[int(v) for v in token_offsets])
        counts = off_type(*[int(v) for v in token_counts])
        lora_arrays = []
        keepalive: List[torch.Tensor] = []
        for entries in (a_gate, b_gate, a_up, b_up, a_down, b_down):
            arr, temps = _lora_ptr_array(entries, n, x.device)
            lora_arrays.append(arr)
            keepalive.extend(temps)
        grad_arrays = []
        pending: List[tuple] = []
        for entries in (
            grad_a_gate, grad_b_gate, grad_a_up, grad_b_up,
            grad_a_down, grad_b_down,
        ):
            arr, fold = _lora_grad_array(entries, n, x.device)
            grad_arrays.append(arr)
            pending.extend(fold)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        rc = self.bwd_lora(
            int(x.data_ptr()),
            int(grad_out.data_ptr()),
            int(x.shape[0]),
            int(d_model),
            pp,
            sp,
            offsets,
            counts,
            n,
            int(d_ff),
            int(group_size),
            int(out.data_ptr()),
            int(workspace.data_ptr()),
            int(stream),
            rank,
            float(scaling),
            *lora_arrays,
            *grad_arrays,
        )
        for temp, target in pending:
            target.add_(temp)
        del keepalive
        if rc != 0:
            raise RuntimeError(
                f"moe_w4a16_swiglu_backward_lora_cuda failed with code {rc}"
            )
        return out


class NativeDecodePlanner:
    """ctypes handle over the C++ 2Q/LRU decode planner + H2D scheduler.

    The planner owns the flat residency table, the fixed 2Q queues and the
    free-slot stack.  :meth:`plan_and_copy` commits a plan, stages the miss
    payloads into one pinned block and enqueues the L2->L1 copies;
    :meth:`launch_fused` dispatches the fused W4A16 kernel.  The combined
    :meth:`plan_and_launch` is the single-call variant.

    The Python manager remains authoritative for reporting: the caller adds
    the returned counters to ``TieredCacheManager.stats`` and can export the
    full slot/queue state at any time with :meth:`export_state`.
    """

    STATS_FIELDS = 6

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        n_slots: int,
        *,
        policy: str = "2q",
        probation_ratio: float = 0.2,
        balanced: bool = False,
        target_per_layer: int = 0,
        n_scratch: int = 0,
        stream_promote_after: int = 4,
    ) -> None:
        import numpy as np

        self.np = np
        self.lib = load("cuda_w4a16")
        if self.lib is None:
            raise RuntimeError("cuda_w4a16.dll is not built")
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.n_slots = int(n_slots)
        self.policy = str(policy)
        self.balanced = bool(balanced)
        self.target_per_layer = int(target_per_layer)
        self.n_scratch = max(0, int(n_scratch))
        self.stream_promote_after = max(1, int(stream_promote_after))
        create = getattr(self.lib, "moe_planner_create", None)
        if create is None:
            raise RuntimeError("cuda_w4a16.dll has no native decode planner")
        create.restype = ctypes.c_void_p
        create.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._destroy = self.lib.moe_planner_destroy
        self._destroy.argtypes = [ctypes.c_void_p]
        self._reset = self.lib.moe_planner_reset
        self._reset.argtypes = [ctypes.c_void_p]
        self._sync = self.lib.moe_planner_sync
        self._sync.restype = ctypes.c_int
        self._sync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        self._export = self.lib.moe_planner_export
        self._export.restype = ctypes.c_int
        self._export.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._set_l2 = self.lib.moe_planner_set_l2
        self._set_l2.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self._set_pinned = self.lib.moe_planner_set_pinned
        self._set_pinned.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._copy_loc = self.lib.moe_planner_copy_loc
        self._copy_loc.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        self._info = self.lib.moe_planner_info
        self._info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        self._classify = self.lib.moe_planner_classify
        self._classify.restype = ctypes.c_int
        self._classify.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._plan = self.lib.moe_planner_plan
        self._plan.restype = ctypes.c_int
        self._plan.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._plan_copy = self.lib.moe_cache_plan_and_copy_cuda
        self._plan_copy.restype = ctypes.c_int
        self._plan_copy.argtypes = [
            ctypes.c_void_p,  # planner
            ctypes.c_int,  # layer
            ctypes.c_void_p,  # experts
            ctypes.c_int,  # n
            ctypes.c_void_p,  # host rows
            ctypes.c_int,  # row bytes
            ctypes.c_void_p,  # arena
            ctypes.c_longlong,  # slot stride
            ctypes.c_void_p,  # scratch arena
            ctypes.c_longlong,  # scratch stride
            ctypes.c_void_p,  # pinned stage
            ctypes.c_void_p,  # device stage
            ctypes.c_void_p,  # copy stream
            ctypes.c_void_p,  # compute stream
            ctypes.c_void_p,  # out slot
            ctypes.c_void_p,  # out hit
            ctypes.c_void_p,  # out tier
            ctypes.c_void_p,  # out scratch
            ctypes.c_void_p,  # evicted layer
            ctypes.c_void_p,  # evicted expert
            ctypes.c_void_p,  # stats
        ]
        self._launch = self.lib.moe_cache_launch_fused_cuda
        self._launch.restype = ctypes.c_int
        self._launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,  # is-scratch mask
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_longlong,
            ctypes.c_void_p,  # scratch arena
            ctypes.c_longlong,  # scratch stride
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._plan_launch = self.lib.moe_cache_plan_and_launch_cuda
        self._plan_launch.restype = ctypes.c_int
        self._plan_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_longlong,
            ctypes.c_void_p,  # scratch arena
            ctypes.c_longlong,  # scratch stride
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.handle = create(
            self.num_layers,
            self.num_experts,
            self.n_slots,
            1 if self.policy == "2q" else 0,
            float(probation_ratio),
            1 if self.balanced else 0,
            int(self.target_per_layer),
            int(self.n_scratch),
            int(self.stream_promote_after),
        )
        if not self.handle:
            raise RuntimeError("moe_planner_create returned NULL")
        self._closed = False

    # ------------------------------------------------------------- lifecycle
    @property
    def closed(self) -> bool:
        return bool(getattr(self, "_closed", True)) or self.handle is None

    def _require_open(self) -> None:
        if self.closed:
            raise RuntimeError("native decode planner is closed")

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        try:
            self._destroy(self.handle)
        except Exception:  # pragma: no cover - process teardown
            pass
        self.handle = None

    def __del__(self):  # pragma: no cover - best effort
        self.close()

    def reset(self) -> None:
        self._reset(self.handle)

    def set_l2(self, layer: int, expert: int, in_l2: bool) -> None:
        self._set_l2(self.handle, int(layer), int(expert), 1 if in_l2 else 0)

    def set_pinned(self, layer: int, expert: int, pinned: bool) -> None:
        self._set_pinned(self.handle, int(layer), int(expert), 1 if pinned else 0)

    def copy_loc(self, loc) -> None:
        """Copy the planner's flat residency table into ``loc`` in place."""
        np = self.np
        out = np.ascontiguousarray(loc, dtype=np.int8).reshape(-1)
        self._copy_loc(self.handle, out.ctypes.data, int(out.size))

    def info(self) -> dict:
        used = ctypes.c_int()
        probation = ctypes.c_int()
        protected = ctypes.c_int()
        free = ctypes.c_int()
        pinned = ctypes.c_int()
        self._info(
            self.handle,
            ctypes.byref(used),
            ctypes.byref(probation),
            ctypes.byref(protected),
            ctypes.byref(free),
            ctypes.byref(pinned),
        )
        return {
            "l1_used": int(used.value),
            "probation": int(probation.value),
            "protected": int(protected.value),
            "free": int(free.value),
            "pinned": int(pinned.value),
        }

    def sync_from_python(
        self,
        loc,
        slot_layer,
        slot_expert,
        slot_state,
        slot_pinned,
        order,
        queue_id,
    ) -> None:
        np = self.np
        loc = np.ascontiguousarray(loc, dtype=np.int8)
        slot_layer = np.ascontiguousarray(slot_layer, dtype=np.int32)
        slot_expert = np.ascontiguousarray(slot_expert, dtype=np.int32)
        slot_state = np.ascontiguousarray(slot_state, dtype=np.int8)
        slot_pinned = np.ascontiguousarray(slot_pinned, dtype=np.int8)
        order = np.ascontiguousarray(order, dtype=np.int32)
        queue_id = np.ascontiguousarray(queue_id, dtype=np.int8)
        rc = self._sync(
            self.handle,
            loc.ctypes.data,
            slot_layer.ctypes.data,
            slot_expert.ctypes.data,
            slot_state.ctypes.data,
            slot_pinned.ctypes.data,
            order.ctypes.data if order.size else None,
            queue_id.ctypes.data if queue_id.size else None,
            int(order.size),
        )
        if rc != 0:
            raise RuntimeError(f"moe_planner_sync failed with code {rc}")

    def export_state(self) -> dict:
        np = self.np
        loc = np.empty(self.num_layers * self.num_experts, dtype=np.int8)
        slot_layer = np.empty(self.n_slots, dtype=np.int32)
        slot_expert = np.empty(self.n_slots, dtype=np.int32)
        slot_state = np.empty(self.n_slots, dtype=np.int8)
        slot_pinned = np.empty(self.n_slots, dtype=np.int8)
        queue_id = np.empty(self.n_slots, dtype=np.int8)
        queue_pos = np.empty(self.n_slots, dtype=np.int32)
        free_ids = np.empty(self.n_slots, dtype=np.int32)
        free_count = ctypes.c_int()
        rc = self._export(
            self.handle,
            loc.ctypes.data,
            slot_layer.ctypes.data,
            slot_expert.ctypes.data,
            slot_state.ctypes.data,
            slot_pinned.ctypes.data,
            queue_id.ctypes.data,
            queue_pos.ctypes.data,
            free_ids.ctypes.data,
            ctypes.byref(free_count),
        )
        if rc != 0:
            raise RuntimeError(f"moe_planner_export failed with code {rc}")
        return {
            "loc": loc.reshape(self.num_layers, self.num_experts),
            "slot_layer": slot_layer,
            "slot_expert": slot_expert,
            "slot_state": slot_state,
            "slot_pinned": slot_pinned,
            "queue_id": queue_id,
            "queue_pos": queue_pos,
            "free_ids": free_ids[: int(free_count.value)],
        }

    # ---------------------------------------------------------------- planning
    def classify(self, layer: int, experts) -> tuple:
        self._require_open()
        np = self.np
        experts = np.ascontiguousarray(experts, dtype=np.int32)
        slots = np.empty(experts.size, dtype=np.int32)
        hits = np.empty(experts.size, dtype=np.int8)
        rc = self._classify(
            self.handle,
            int(layer),
            experts.ctypes.data,
            int(experts.size),
            slots.ctypes.data,
            hits.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"moe_planner_classify failed with code {rc}")
        return slots, hits

    def plan(
        self, layer: int, experts
    ) -> tuple:
        self._require_open()
        np = self.np
        experts = np.ascontiguousarray(experts, dtype=np.int32)
        n = int(experts.size)
        slots = np.empty(n, dtype=np.int32)
        hits = np.empty(n, dtype=np.int8)
        tiers = np.empty(n, dtype=np.int8)
        scratch = np.empty(n, dtype=np.int8)
        ev_layer = np.empty(n, dtype=np.int32)
        ev_expert = np.empty(n, dtype=np.int32)
        stats = np.zeros(self.STATS_FIELDS, dtype=np.int64)
        rc = self._plan(
            self.handle,
            int(layer),
            experts.ctypes.data,
            n,
            slots.ctypes.data,
            hits.ctypes.data,
            tiers.ctypes.data,
            scratch.ctypes.data,
            ev_layer.ctypes.data,
            ev_expert.ctypes.data,
            stats.ctypes.data,
        )
        return rc, slots, hits, tiers, scratch, ev_layer, ev_expert, stats

    def plan_and_copy(
        self,
        layer: int,
        experts,
        host_rows: Sequence[int],
        *,
        row_bytes: int,
        arena_ptr: int,
        slot_stride: int,
        pinned_stage_ptr: int,
        device_stage_ptr: int,
        copy_stream: int,
        compute_stream: int,
        scratch_arena_ptr: int = 0,
        scratch_stride: int = 0,
    ) -> tuple:
        self._require_open()
        np = self.np
        experts = np.ascontiguousarray(experts, dtype=np.int32)
        n = int(experts.size)
        slots = np.empty(n, dtype=np.int32)
        hits = np.empty(n, dtype=np.int8)
        tiers = np.empty(n, dtype=np.int8)
        scratch = np.empty(n, dtype=np.int8)
        ev_layer = np.empty(n, dtype=np.int32)
        ev_expert = np.empty(n, dtype=np.int32)
        stats = np.zeros(self.STATS_FIELDS, dtype=np.int64)
        ptr_type = ctypes.c_void_p * max(1, n)
        bases = ptr_type(*[int(p) if p else 0 for p in host_rows])
        rc = self._plan_copy(
            self.handle,
            int(layer),
            experts.ctypes.data,
            n,
            ctypes.cast(bases, ctypes.c_void_p),
            int(row_bytes),
            int(arena_ptr),
            int(slot_stride),
            int(scratch_arena_ptr),
            int(scratch_stride),
            int(pinned_stage_ptr),
            int(device_stage_ptr),
            int(copy_stream),
            int(compute_stream),
            slots.ctypes.data,
            hits.ctypes.data,
            tiers.ctypes.data,
            scratch.ctypes.data,
            ev_layer.ctypes.data,
            ev_expert.ctypes.data,
            stats.ctypes.data,
        )
        return rc, slots, hits, tiers, scratch, ev_layer, ev_expert, stats

    def launch_fused(
        self,
        slots,
        weights,
        *,
        arena_ptr: int,
        slot_stride: int,
        d_model: int,
        d_ff: int,
        x_ptr: int,
        out_ptr: int,
        act_ptr: int,
        compute_stream: int,
        is_scratch=None,
        scratch_arena_ptr: int = 0,
        scratch_stride: int = 0,
    ) -> int:
        self._require_open()
        np = self.np
        slots = np.ascontiguousarray(slots, dtype=np.int32)
        weights = np.ascontiguousarray(weights, dtype=np.float32)
        if is_scratch is None:
            scratch_ptr = 0
        else:
            mask = np.ascontiguousarray(is_scratch, dtype=np.int8)
            scratch_ptr = int(mask.ctypes.data)
        return int(
            self._launch(
                self.handle,
                slots.ctypes.data,
                scratch_ptr,
                int(slots.size),
                weights.ctypes.data,
                int(arena_ptr),
                int(slot_stride),
                int(scratch_arena_ptr),
                int(scratch_stride),
                int(d_model),
                int(d_ff),
                int(x_ptr),
                int(out_ptr),
                int(act_ptr),
                int(compute_stream),
            )
        )

    def plan_and_launch(
        self,
        layer: int,
        experts,
        host_rows: Sequence[int],
        weights,
        *,
        row_bytes: int,
        arena_ptr: int,
        slot_stride: int,
        pinned_stage_ptr: int,
        device_stage_ptr: int,
        d_model: int,
        d_ff: int,
        x_ptr: int,
        out_ptr: int,
        act_ptr: int,
        copy_stream: int,
        compute_stream: int,
        scratch_arena_ptr: int = 0,
        scratch_stride: int = 0,
    ) -> tuple:
        self._require_open()
        np = self.np
        experts = np.ascontiguousarray(experts, dtype=np.int32)
        n = int(experts.size)
        weights = np.ascontiguousarray(weights, dtype=np.float32)
        slots = np.empty(n, dtype=np.int32)
        hits = np.empty(n, dtype=np.int8)
        tiers = np.empty(n, dtype=np.int8)
        scratch = np.empty(n, dtype=np.int8)
        ev_layer = np.empty(n, dtype=np.int32)
        ev_expert = np.empty(n, dtype=np.int32)
        stats = np.zeros(self.STATS_FIELDS, dtype=np.int64)
        ptr_type = ctypes.c_void_p * max(1, n)
        bases = ptr_type(*[int(p) if p else 0 for p in host_rows])
        rc = self._plan_launch(
            self.handle,
            int(layer),
            experts.ctypes.data,
            n,
            ctypes.cast(bases, ctypes.c_void_p),
            int(row_bytes),
            int(arena_ptr),
            int(slot_stride),
            int(scratch_arena_ptr),
            int(scratch_stride),
            int(pinned_stage_ptr),
            int(device_stage_ptr),
            int(x_ptr),
            weights.ctypes.data,
            int(d_model),
            int(d_ff),
            int(out_ptr),
            int(act_ptr),
            int(copy_stream),
            int(compute_stream),
            slots.ctypes.data,
            hits.ctypes.data,
            tiers.ctypes.data,
            scratch.ctypes.data,
            ev_layer.ctypes.data,
            ev_expert.ctypes.data,
            stats.ctypes.data,
        )
        return rc, slots, hits, tiers, scratch, ev_layer, ev_expert, stats


# ---------------------------------------------------------------------------
# native causal depthwise conv1d (fwd + bwd + fused cache update)
# ---------------------------------------------------------------------------
_CONV_DTYPE_CODES = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}
_CONV: Optional[ctypes.CDLL] = None
_CONV_LOADED = False


def _conv1d_lib() -> Optional[ctypes.CDLL]:
    """Lazily load ``cuda_conv1d`` and register the C-ABI signatures."""

    global _CONV, _CONV_LOADED
    if _CONV_LOADED:
        return _CONV
    _CONV_LOADED = True
    try:
        lib = load("cuda_conv1d")
    except Exception:
        return None
    if lib is None:
        return None
    try:
        fwd = lib.moe_causal_conv1d_fwd_cuda
        fwd.restype = ctypes.c_int
        fwd.argtypes = [
            ctypes.c_void_p,  # x
            ctypes.c_void_p,  # weight f32 [C, K]
            ctypes.c_void_p,  # bias f32 [C] or NULL
            ctypes.c_void_p,  # out
            ctypes.c_int,  # B
            ctypes.c_int,  # C
            ctypes.c_int,  # L
            ctypes.c_int,  # K
            ctypes.c_int,  # dilation
            ctypes.c_longlong,  # x_stride_b
            ctypes.c_longlong,  # x_stride_c
            ctypes.c_longlong,  # x_stride_l
            ctypes.c_longlong,  # out_stride_b
            ctypes.c_longlong,  # out_stride_c
            ctypes.c_longlong,  # out_stride_l
            ctypes.c_int,  # silu_act
            ctypes.c_int,  # dtype_code
            ctypes.c_void_p,  # stream
        ]
        bwd = lib.moe_causal_conv1d_bwd_cuda
        bwd.restype = ctypes.c_int
        bwd.argtypes = [
            ctypes.c_void_p,  # x
            ctypes.c_void_p,  # weight
            ctypes.c_void_p,  # bias or NULL
            ctypes.c_void_p,  # dout
            ctypes.c_void_p,  # dx
            ctypes.c_void_p,  # dweight f32 [C, K]
            ctypes.c_void_p,  # dbias f32 [C]
            ctypes.c_int,  # B
            ctypes.c_int,  # C
            ctypes.c_int,  # L
            ctypes.c_int,  # K
            ctypes.c_int,  # dilation
            ctypes.c_longlong,  # x_stride_b
            ctypes.c_longlong,  # x_stride_c
            ctypes.c_longlong,  # x_stride_l
            ctypes.c_longlong,  # dout_stride_b
            ctypes.c_longlong,  # dout_stride_c
            ctypes.c_longlong,  # dout_stride_l
            ctypes.c_longlong,  # dx_stride_b
            ctypes.c_longlong,  # dx_stride_c
            ctypes.c_longlong,  # dx_stride_l
            ctypes.c_int,  # silu_act
            ctypes.c_int,  # dtype_code
            ctypes.c_void_p,  # stream
        ]
        update = lib.moe_causal_conv1d_update_cuda
        update.restype = ctypes.c_int
        update.argtypes = [
            ctypes.c_void_p,  # x
            ctypes.c_void_p,  # conv_state (in/out)
            ctypes.c_void_p,  # weight f32 [C, K]
            ctypes.c_void_p,  # bias f32 [C] or NULL
            ctypes.c_void_p,  # out
            ctypes.c_int,  # B
            ctypes.c_int,  # C
            ctypes.c_int,  # L
            ctypes.c_int,  # state_len
            ctypes.c_int,  # K
            ctypes.c_int,  # silu_act
            ctypes.c_int,  # dtype_code
            ctypes.c_void_p,  # stream
        ]
    except AttributeError:
        return None
    _CONV = lib
    return lib


def causal_conv1d_available() -> bool:
    """True when CUDA and the native ``cuda_conv1d`` library are usable."""

    return torch.cuda.is_available() and _conv1d_lib() is not None


def conv1d_kernel() -> Optional[ctypes.CDLL]:
    """Return the loaded ``cuda_conv1d`` library (or ``None``)."""

    if not torch.cuda.is_available():
        return None
    return _conv1d_lib()


def _conv_activation_code(activation: Optional[str]) -> Optional[int]:
    if activation is None:
        return 0
    text = str(activation).strip().lower()
    if text in ("", "none", "identity"):
        return 0
    if text in ("silu", "swish"):
        return 1
    return None


def _conv_apply_activation(out: torch.Tensor, activation: Optional[str]) -> torch.Tensor:
    code = _conv_activation_code(activation)
    if code is None:
        raise ValueError(f"unsupported causal_conv1d activation {activation!r}")
    return torch.nn.functional.silu(out) if code else out


def _torch_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
    dilation: int = 1,
) -> torch.Tensor:
    """Transformers' exact causal-conv PyTorch fallback (arbitrary strides)."""

    channels = int(x.shape[1])
    length = int(x.shape[-1])
    padding = (int(weight.shape[-1]) - 1) * int(dilation)
    out = torch.nn.functional.conv1d(
        x.to(weight.dtype),
        weight.unsqueeze(1),
        bias,
        padding=padding,
        groups=channels,
        dilation=int(dilation),
    )[:, :, :length]
    return _conv_apply_activation(out, activation).to(x.dtype)


def _torch_causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
) -> torch.Tensor:
    """Reference ``causal_conv1d_update``: shift the cache, then conv."""

    channels = int(x.shape[1])
    length = int(x.shape[-1])
    state_len = int(conv_state.shape[-1])
    merged = torch.cat([conv_state, x], dim=-1).to(weight.dtype)
    conv_state.copy_(merged[:, :, -state_len:])
    out = torch.nn.functional.conv1d(
        merged, weight.unsqueeze(1), bias, padding=0, groups=channels
    )[:, :, -length:]
    return _conv_apply_activation(out, activation).to(x.dtype)


def _conv_input_ok(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> bool:
    if not torch.is_tensor(x) or not torch.is_tensor(weight):
        return False
    if x.dim() != 3 or weight.dim() != 2:
        return False
    if x.device.type != "cuda" or weight.device.type != "cuda":
        return False
    if x.dtype not in _CONV_DTYPE_CODES:
        return False
    if int(weight.shape[0]) != int(x.shape[1]):
        return False
    if bias is not None and torch.is_tensor(bias) and (
        bias.numel() != int(x.shape[1]) or bias.device != x.device
    ):
        return False
    for stride in (x.stride(0), x.stride(1), x.stride(2)):
        if int(stride) <= 0:
            # Negative/zero (expanded/overlapping) strides are not safe to
            # feed the C kernel; the PyTorch fallback handles them exactly.
            return False
    return True


def _conv_weight_f32(weight: torch.Tensor) -> torch.Tensor:
    if weight.dtype == torch.float32 and weight.is_contiguous():
        return weight
    return weight.detach().to(dtype=torch.float32).contiguous()


def _conv_bias_f32(bias: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if bias is None:
        return None
    if bias.dtype == torch.float32 and bias.is_contiguous():
        return bias
    return bias.detach().to(dtype=torch.float32).contiguous()


class CausalConv1dFunction(torch.autograd.Function):
    """Native causal depthwise conv1d with exact fwd/bwd CUDA kernels."""

    @staticmethod
    def forward(ctx, x, weight, bias, activation, dilation):
        lib = _conv1d_lib()
        code = _conv_activation_code(activation)
        if lib is None or code is None or not _conv_input_ok(x, weight, bias):
            raise RuntimeError("native causal_conv1d is not eligible for this call")
        w32 = _conv_weight_f32(weight)
        b32 = _conv_bias_f32(bias)
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        rc = lib.moe_causal_conv1d_fwd_cuda(
            x.data_ptr(),
            w32.data_ptr(),
            0 if b32 is None else b32.data_ptr(),
            out.data_ptr(),
            int(x.shape[0]),
            int(x.shape[1]),
            int(x.shape[2]),
            int(weight.shape[1]),
            int(dilation),
            int(x.stride(0)),
            int(x.stride(1)),
            int(x.stride(2)),
            int(out.stride(0)),
            int(out.stride(1)),
            int(out.stride(2)),
            int(code),
            _CONV_DTYPE_CODES[x.dtype],
            torch.cuda.current_stream(x.device).cuda_stream,
        )
        if rc != 0:
            raise RuntimeError(f"moe_causal_conv1d_fwd_cuda failed (rc={rc})")
        ctx.save_for_backward(x, w32, b32)
        ctx.activation = code
        ctx.dilation = int(dilation)
        ctx.has_bias = bias is not None
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, w32, b32 = ctx.saved_tensors
        dilation = int(ctx.dilation)
        activation = int(ctx.activation)
        dout = grad_out
        if dout is None:
            return None, None, None, None, None
        dx = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        # The CUDA ABI skips reductions for null gradient pointers.
        dweight = torch.zeros_like(w32) if ctx.needs_input_grad[1] else None
        dbias = (
            torch.zeros(int(w32.shape[0]), dtype=torch.float32, device=x.device)
            if ctx.has_bias and ctx.needs_input_grad[2]
            else None
        )
        lib = _conv1d_lib()
        rc = -1
        if lib is not None and not any(
            int(stride) <= 0 for stride in dout.stride()
        ):
            rc = lib.moe_causal_conv1d_bwd_cuda(
                x.data_ptr(),
                w32.data_ptr(),
                0 if b32 is None else b32.data_ptr(),
                dout.data_ptr(),
                dx.data_ptr(),
                0 if dweight is None else dweight.data_ptr(),
                0 if dbias is None else dbias.data_ptr(),
                int(x.shape[0]),
                int(x.shape[1]),
                int(x.shape[2]),
                int(w32.shape[1]),
                dilation,
                int(x.stride(0)),
                int(x.stride(1)),
                int(x.stride(2)),
                int(dout.stride(0)),
                int(dout.stride(1)),
                int(dout.stride(2)),
                int(dx.stride(0)),
                int(dx.stride(1)),
                int(dx.stride(2)),
                activation,
                _CONV_DTYPE_CODES[x.dtype],
                torch.cuda.current_stream(x.device).cuda_stream,
            )
        if rc != 0:
            # Robust fallback: rebuild the tiny conv graph and let autograd
            # produce the same mathematical gradients.
            with torch.enable_grad():
                xr = x.detach().requires_grad_(True)
                wr = w32.detach().requires_grad_(True)
                br = b32.detach().requires_grad_(True) if b32 is not None else None
                ref = _torch_causal_conv1d(
                    xr,
                    wr,
                    br,
                    "silu" if activation else None,
                    dilation,
                )
                grads = torch.autograd.grad(
                    ref,
                    [xr, wr] + ([br] if br is not None else []),
                    dout.to(ref.dtype),
                    allow_unused=True,
                )
            dx = grads[0].to(x.dtype)
            dweight = grads[1].float()
            dbias = grads[2].float() if br is not None else None
        grad_weight = dweight.to(dtype=ctx.weight_dtype) if ctx.needs_input_grad[1] else None
        grad_bias = (
            dbias.to(dtype=ctx.bias_dtype)
            if (ctx.needs_input_grad[2] and dbias is not None)
            else None
        )
        grad_x = dx if ctx.needs_input_grad[0] else None
        return grad_x, grad_weight, grad_bias, None, None


def native_causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
    dilation: int = 1,
) -> torch.Tensor:
    """Causal depthwise conv1d on CUDA, with a transparent PyTorch fallback.

    Forward supports arbitrary non-negative strides (channels-last tensors run
    zero-copy); backward returns exact fp32 ``dweight`` / ``dbias`` accumulated
    by the native kernel.
    """

    if (
        _conv1d_lib() is not None
        and _conv_activation_code(activation) is not None
        and _conv_input_ok(x, weight, bias)
    ):
        try:
            return CausalConv1dFunction.apply(x, weight, bias, activation, dilation)
        except Exception:
            pass
    return _torch_causal_conv1d(x, weight, bias, activation, dilation)


def native_causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
) -> torch.Tensor:
    """Fused in-place cache update + causal conv (single kernel launch)."""

    state_len = int(conv_state.shape[-1]) if conv_state.dim() == 3 else -1
    kernel_size = int(weight.shape[-1]) if weight.dim() == 2 else -1
    eligible = (
        _conv1d_lib() is not None
        and _conv_activation_code(activation) is not None
        and _conv_input_ok(x, weight, bias)
        and torch.is_tensor(conv_state)
        and conv_state.device == x.device
        and conv_state.dtype == x.dtype
        and conv_state.dim() == 3
        and int(conv_state.shape[0]) == int(x.shape[0])
        and int(conv_state.shape[1]) == int(x.shape[1])
        and state_len >= kernel_size - 1
        and conv_state.is_contiguous()
        and x.is_contiguous()
    )
    if not eligible:
        return _torch_causal_conv1d_update(
            x, conv_state, weight, bias, activation
        )
    lib = _conv1d_lib()
    assert lib is not None
    w32 = _conv_weight_f32(weight)
    b32 = _conv_bias_f32(bias)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    rc = lib.moe_causal_conv1d_update_cuda(
        x.data_ptr(),
        conv_state.data_ptr(),
        w32.data_ptr(),
        0 if b32 is None else b32.data_ptr(),
        out.data_ptr(),
        int(x.shape[0]),
        int(x.shape[1]),
        int(x.shape[2]),
        state_len,
        int(weight.shape[1]),
        int(_conv_activation_code(activation) or 0),
        _CONV_DTYPE_CODES[x.dtype],
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    if rc != 0:
        return _torch_causal_conv1d_update(x, conv_state, weight, bias, activation)
    return out


_CPU: Optional[CPUMoeKernel] = None
_CUDA: Optional[CUDAMoeKernel] = None


def cpu_kernel() -> Optional[CPUMoeKernel]:
    """Return the CPU kernel singleton, or ``None`` when it is not built."""
    global _CPU
    if _CPU is None:
        try:
            _CPU = CPUMoeKernel()
        except Exception:
            return None
    return _CPU


def cuda_kernel() -> Optional[CUDAMoeKernel]:
    """Return the CUDA kernel singleton, or ``None`` when it is not built."""
    global _CUDA
    if _CUDA is None:
        try:
            _CUDA = CUDAMoeKernel()
        except Exception:
            return None
    return _CUDA


def reset_kernels() -> None:
    """Drop the singletons (tests / re-builds)."""
    global _CPU, _CUDA
    _CPU = None
    _CUDA = None


__all__ = [
    "CPUMoeKernel",
    "CUDAMoeKernel",
    "NativeDecodePlanner",
    "CausalConv1dFunction",
    "cpu_kernel",
    "cuda_kernel",
    "causal_conv1d_available",
    "conv1d_kernel",
    "native_causal_conv1d_fn",
    "native_causal_conv1d_update",
    "reset_kernels",
    "MAX_EXPERTS",
]


def _wave_launch(name, tensors, dims, *, max_rows=65535):
    device = tensors[0].device
    if device.type != "cuda" or any(t.device != device for t in tensors):
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return False
    if not (0 < dims[0] <= max_rows and dims[1] > 0):
        return False
    kernel = cuda_kernel()
    fn = getattr(kernel.lib, name, None) if kernel else None
    if fn is None:
        return False
    with torch.cuda.device(device):
        status = fn(*(ctypes.c_void_p(t.data_ptr()) for t in tensors), *dims,
                    ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream))
    if status:
        raise RuntimeError(f"{name} failed with CUDA error {status}")
    return True


class _FrozenRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, cols, eps, add_one):
        rows = x.numel() // cols
        groups = x.size(-1) // cols
        inv = x.new_empty(rows, dtype=torch.float32)
        out = torch.empty_like(x)
        ctx.dims = rows, cols, groups, int(add_one)
        if not _wave_launch("fused_rmsnorm_fwd_bf16", (x, weight, out, inv),
                            (rows, cols, groups, ctypes.c_float(eps), int(add_one)),
                            max_rows=2**31-1):
            return None
        ctx.save_for_backward(x, weight, inv)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, weight, inv = ctx.saved_tensors
        dy = dy.contiguous()
        if dy.data_ptr() % 4:
            dy = dy.clone()
        dx = torch.empty_like(x)
        if not _wave_launch("fused_rmsnorm_bwd_dx_bf16", (dy, x, weight, inv, dx),
                            ctx.dims, max_rows=2**31-1):
            raise RuntimeError("RMSNorm backward unavailable")
        return dx, None, None, None, None


def fused_rmsnorm_bf16(x, weight, group_size, eps, add_one=True):
    """Return None for unsupported layouts, trainable scales or older binaries."""
    if (not x.is_cuda or x.ndim == 0 or weight.requires_grad
            or weight.device != x.device or weight.shape != (x.size(-1),)
            or not 0 < x.numel() < 2**31
            or any(t.dtype != torch.bfloat16 or not t.is_contiguous()
                   or t.data_ptr() % 4 for t in (x, weight))):
        return None
    cols = x.size(-1) if group_size is None else group_size
    if not 0 < cols <= 8192 or cols % 2 or x.size(-1) % cols:
        return None
    kernel = cuda_kernel()
    if not kernel or not hasattr(kernel.lib, "fused_rmsnorm_bwd_dx_bf16"):
        return None
    return _FrozenRMSNorm.apply(x, weight, cols, eps, add_one)


def _wave_activation(name, g, u, out, dh=None):
    args = (g, u, out) if dh is None else (g, u, dh, out)
    if g.ndim != 2 or u.shape != g.shape or any(
        t.dtype != torch.bfloat16 or t.data_ptr() % 4 for t in args
    ):
        return False
    t, f = g.shape
    # Only allow non-contiguous views for adjacent halves of packed [T, 2F].
    packed = (g.stride() == u.stride() == (2*f, 1)
              and u.data_ptr() == g.data_ptr() + 2*f)
    if f % 2 or (not packed and not (g.is_contiguous() and u.is_contiguous())):
        return False
    if dh is not None and (dh.shape != g.shape or not dh.is_contiguous()):
        return False
    if not out.is_contiguous() or out.shape != (t, f if dh is None else 2*f):
        return False
    return _wave_launch(name, args, (t, f, 2*f if packed else f))


def fused_silu_mul_bf16(g, u, out):
    return _wave_activation("fused_silu_mul_bf16", g, u, out)


def fused_swiglu_vjp_act_bf16(g, u, dh, dgu_out):
    return _wave_activation("fused_swiglu_vjp_act_bf16", g, u, dgu_out, dh)


def fused_weighted_scatter_add_bf16_to_f32(out, rows, y, w):
    args = (out, rows, y, w)
    if (y.ndim != 2 or out.ndim != 2 or out.size(1) != y.size(1)
            or rows.shape != w.shape or rows.shape != (len(y),)
            or out.dtype != torch.float32 or rows.dtype != torch.int64
            or y.dtype != torch.bfloat16 or w.dtype not in (torch.float32, torch.bfloat16)
            or any(not t.is_contiguous() for t in args)):
        return False
    return _wave_launch("fused_weighted_scatter_add_bf16_to_f32", args,
                        (*y.shape, int(w.dtype == torch.bfloat16), len(out)))
