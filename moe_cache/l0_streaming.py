"""Strict layer-by-layer L0 streaming.

The tiered trainer can move an entire frozen *prefix* to host RAM before a
training round (``offload_l0_prefix``).  That is enough for a short suffix but
it does not scale to an arbitrary-depth model: all suffix layers still have to
fit in VRAM at once, and every offload/restore round copies the same prefix
slab across PCIe again.

:class:`StrictLayerL0Streamer` implements the stricter contract:

* every targeted decoder layer is resident on the GPU **only while it runs**;
* at most ``max_resident_layers`` full layers (frozen weights + buffers) are
  resident at any instant (prefetched layers are counted too);
* eviction performs **zero device-to-host copies**.  The immutable CPU backing
  tensors are re-pointed onto ``submod._parameters`` / ``submod._buffers`` and
  the streamer's CUDA references are dropped.

The zero-D2H trick relies on swapping the *wrapper object* instead of mutating
``Parameter.data`` while an autograd graph is alive::

    load:   submod._parameters[name] = nn.Parameter(gpu_tensor, requires_grad=False)
    evict:  submod._parameters[name] = cpu_param_wrapper

A non-reentrant checkpoint recomputation that saved the CUDA parameter in
``ctx.saved_tensors`` keeps its own strong reference until that single layer's
backward completes.  Re-pointing the module at the CPU wrapper is therefore
safe and the CUDA tensor is released immediately afterwards.

The module is deliberately dependency-light: it imports only the small
:func:`moe_cache._autograd.in_autograd_backward` helper.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn

from ._autograd import in_autograd_backward

try:  # pragma: no cover - psutil is a declared dependency
    import psutil
except Exception:  # pragma: no cover - optional import
    psutil = None  # type: ignore[assignment]

# A pinned ping-pong ring is only useful when both slots fit comfortably in
# host RAM alongside the rest of the process.  Two Qwen3.8 layers are ~282 MiB;
# 384 MiB leaves headroom without ever pinning the entire multi-GiB L0.
_PIN_STAGING_BUDGET_BYTES = 384 * 1024**2
_PIN_STAGING_MIN_HOST_BYTES = int(1.5 * 1024**3)
_PIN_SLOT_COUNT = 2
_PIN_ALIGNMENT = 16
_SLAB_KEY = -1


def _align_up(value: int, alignment: int = _PIN_ALIGNMENT) -> int:
    return int((int(value) + alignment - 1) // alignment * alignment)


def resolve_pin_staging(
    requested: Any,
    layers: Sequence[nn.Module],
    device: torch.device | str,
    *,
    host_available: Optional[int] = None,
) -> bool:
    """Resolve ``stream_l0_pin_staging`` (``True`` / ``False`` / ``"auto"``).

    ``"auto"`` enables the pinned ping-pong ring only when the target device is
    CUDA, two layers fit inside the bounded 384 MiB staging budget, and the
    host has at least 1.5 GiB of available RAM.  An explicit ``False`` always
    opts out; explicit ``True`` is honoured verbatim.
    """

    if requested is False:
        return False
    if isinstance(requested, str):
        token = requested.strip().lower()
        if token in ("", "auto", "default", "none"):
            requested = "auto"
        elif token in ("false", "off", "no", "0", "disabled"):
            return False
        elif token in ("true", "on", "yes", "1"):
            return True
        else:
            requested = "auto"
    elif requested is True:
        return True
    elif requested is not None:
        return bool(requested)

    target = torch.device(device) if not isinstance(device, torch.device) else device
    if target.type != "cuda" or not torch.cuda.is_available() or not layers:
        return False
    slot_budget = _PIN_STAGING_BUDGET_BYTES // _PIN_SLOT_COUNT
    fitting = [
        size
        for size in (int(_layer_nbytes(layer)) for layer in layers)
        if 0 < size <= slot_budget
    ]
    if not fitting:
        return False
    if host_available is None:
        if psutil is None:  # pragma: no cover - dependency is always present
            return False
        try:
            host_available = int(psutil.virtual_memory().available)
        except Exception:  # pragma: no cover - defensive
            return False
    return int(host_available) >= _PIN_STAGING_MIN_HOST_BYTES


def _iter_tensors(value: Any) -> Iterable[torch.Tensor]:
    """Yield every tensor inside (possibly nested) args/kwargs."""

    if torch.is_tensor(value):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def _layer_nbytes(layer: nn.Module) -> int:
    """Return the unique parameter/buffer storage footprint of one layer.

    Aliased tensors (tied embeddings, shared projections) are counted once so
    the estimate matches the bytes an H2D load actually copies.
    """

    seen: Set[int] = set()
    total = 0
    for module in layer.modules():
        for tensor in list(module._parameters.values()) + list(
            module._buffers.values()
        ):
            if tensor is None or not torch.is_tensor(tensor):
                continue
            key = id(tensor)
            if key in seen:
                continue
            seen.add(key)
            total += _tensor_nbytes(tensor)
    return int(total)


def _output_requires_grad(output: Any) -> bool:
    """Best-effort ``requires_grad`` for a module output (tensor/tuple)."""

    if torch.is_tensor(output):
        return bool(output.requires_grad)
    if isinstance(output, (tuple, list)) and output:
        first = output[0]
        return bool(torch.is_tensor(first) and first.requires_grad)
    return False


class StrictLayerL0Streamer:
    """Stream frozen L0 decoder layers through a bounded CUDA residency window.

    Parameters
    ----------
    layers:
        Decoder layers in execution order.  ``layer_indices`` selects the
        subset that should be streamed.
    device:
        Execution device (normally CUDA).  On CPU, or with an empty layer
        list, the streamer is a tracked no-op.
    max_resident_layers:
        Hard cap on the number of targeted layers whose frozen weights/buffers
        may be resident on the GPU at once.  Must be at least 1.
    prefetch_next:
        Launch an asynchronous H2D copy for the next layer (``idx + 1`` during
        a normal forward, ``idx - 1`` during checkpoint recomputation).  It is
        only active when ``max_resident_layers >= 2`` so that the prefetched
        layer always fits inside the strict residency cap (1 compute +
        1 prefetch).  With ``max_resident_layers == 1`` prefetch is suppressed
        and the synchronous load path is used.
    copy_stream:
        Optional CUDA stream used for asynchronous prefetch.  A private stream
        is created when omitted.
    pin_staging:
        Stage every layer through a bounded two-slot contiguous pinned-CPU
        ping-pong ring before a single H2D copy.  The ring is sized from the
        largest target layer and is released on exit; nothing else is pinned.
    auto_checkpoint:
        Install the standard HF ``use_reentrant=False`` checkpointing flags on
        streamed decoder layers while the context is active (decoder-layer
        ``training=True`` only; child modules keep their eval mode).  The
        exact original flags and checkpoint function are restored on exit.
    layer_indices:
        Optional subset of decoder-layer indices to stream.  ``None`` streams
        every layer.
    stream_cpu_tensors:
        Also stream frozen decoder-layer parameters/buffers that are already
        resident on the host (``cpu_l0``).  CPU originals are *not* cloned: the
        immutable wrapper reuses their storage and restore is a pure CPU
        re-point, so a host-resident layer costs no extra RAM.  Defaults to
        ``False``, preserving the original CUDA-only contract.
    """

    def __init__(
        self,
        layers: Sequence[nn.Module],
        device: torch.device | str = "cuda",
        max_resident_layers: int = 1,
        prefetch_next: bool = True,
        copy_stream: Optional[torch.cuda.Stream] = None,
        pin_staging: bool = False,
        auto_checkpoint: bool = True,
        layer_indices: Optional[Sequence[int]] = None,
        stream_cpu_tensors: bool = False,
    ) -> None:
        self.layers: List[nn.Module] = list(layers or [])
        self.device = torch.device(device)
        self.max_resident_layers = max(1, int(max_resident_layers))
        self.prefetch_next = bool(prefetch_next)
        self.copy_stream = copy_stream
        self._pin_staging_requested = pin_staging
        self.pin_staging = pin_staging is True
        self.auto_checkpoint = bool(auto_checkpoint)
        self.stream_cpu_tensors = bool(stream_cpu_tensors)
        self._requested_indices = (
            None if layer_indices is None else [int(v) for v in layer_indices]
        )
        self._target_indices: List[int] = []
        self._entered = False
        self._exited = False
        self._enabled = False
        self._reason = ""

        # ------------------------------------------------------------- backing
        # group id -> immutable CPU backing metadata.  A group is one unique
        # tensor object; aliases are the (submodule, kind, name) triples that
        # point at it.
        self._groups: Dict[int, dict] = {}
        self._groups_by_layer: Dict[int, List[int]] = {}
        self._next_gid = 0
        # Public, inspectable view of the immutable CPU backing store:
        # ``cpu_backing[idx][(submodule, "param"|"buffer", name)]``.
        self.cpu_backing: Dict[
            int, Dict[Tuple[nn.Module, str, str], torch.Tensor]
        ] = {}

        # ----------------------------------------------------------- residency
        self._resident: "OrderedDict[int, None]" = OrderedDict()
        self._loaded: Dict[int, Dict[int, torch.Tensor]] = {}
        self._prefetched: Dict[int, dict] = {}
        self._pending_backward: Set[int] = set()
        self._running: Set[int] = set()
        self._grad_hooks: Dict[int, List[Any]] = {}
        self._mapped_cpu: Set[int] = set()

        # -------------------------------------------------------------- hooks
        self._handles: List[Any] = []
        self._ckpt_managed: Set[int] = set()
        self._saved_flags: List[dict] = []
        self._owns_copy_stream = False

        # ---------------------------------------------- contiguous pinned ring
        # ``_pin_layout[layer][gid]`` is a 16-byte aligned byte offset inside
        # one packed host slot.  Exactly two slots are ever allocated, so the
        # pinned footprint is ``2 * max_packed_bytes`` regardless of depth.
        self._pin_layout: Dict[int, Dict[int, int]] = {}
        self.layer_packed_bytes: Dict[int, int] = {}
        self.max_packed_bytes = 0
        self._pin_slot_bytes = 0
        self._ping_buffers: List[torch.Tensor] = []
        self._slot_events: List[torch.cuda.Event] = []
        self._slot_used: List[bool] = [False] * _PIN_SLOT_COUNT
        self._ping_slot = 0
        self._ping_pong_active = False
        self._pin_staging_fallback = False
        self._gpu_slabs: Dict[int, torch.Tensor] = {}
        self._gpu_slab_events: Dict[int, List[torch.cuda.Event]] = {}
        self._free_gpu_slabs: List[int] = []
        self._layer_gpu_slab: Dict[int, int] = {}
        self._layer_ready: Dict[int, torch.cuda.Event] = {}
        self._layer_streams: Dict[int, Set[torch.cuda.Stream]] = {}

        self.stats: Dict[str, Any] = {
            "enabled": False,
            "reason": "",
            "device": str(self.device),
            "max_resident_layers": int(self.max_resident_layers),
            "peak_resident_layers": 0,
            "h2d_layer_loads": 0,
            "h2d_bytes": 0,
            "h2d_contiguous_calls": 0,
            "evictions": 0,
            "prefetch_issued": 0,
            "prefetch_hits": 0,
            "prefetch_skipped": 0,
            "prefetch_suppressed": 0,
            "mapping_releases": 0,
            "layers_streamed": 0,
            "restored": False,
            "restore_errors": 0,
            "auto_checkpoint": bool(self.auto_checkpoint),
            "stream_cpu_tensors": bool(self.stream_cpu_tensors),
            "cpu_tensors_streamed": 0,
            "cpu_backing_bytes": 0,
            "pin_staging": bool(self.pin_staging),
            "pin_staging_bytes": 0,
            "pin_staging_peak_bytes": 0,
            "pin_staging_slots": 0,
            "max_packed_bytes": 0,
        }

    # ------------------------------------------------------------------ props
    @property
    def enabled(self) -> bool:
        return bool(self._enabled)

    @property
    def resident_layers(self) -> List[int]:
        return sorted(int(v) for v in self._resident)

    @property
    def resident_set(self) -> Set[int]:
        return set(int(v) for v in self._resident)

    @property
    def target_layers(self) -> List[int]:
        return list(self._target_indices)

    # ------------------------------------------------------------- lifecycle
    def __enter__(self) -> "StrictLayerL0Streamer":
        if self._entered and not self._exited:
            return self
        self._entered = True
        self._exited = False

        indices: List[int] = []
        if self._requested_indices is None:
            indices = list(range(len(self.layers)))
        else:
            seen: Set[int] = set()
            for value in self._requested_indices:
                index = int(value)
                if index < 0 or index >= len(self.layers):
                    raise ValueError(
                        f"layer index {index} is out of range for "
                        f"{len(self.layers)} layers"
                    )
                if index not in seen:
                    seen.add(index)
                    indices.append(index)
        self._target_indices = indices
        self.stats["layers_streamed"] = len(indices)

        if self.device.type != "cuda" or not self.layers or not indices:
            self._enabled = False
            self._reason = (
                "non-CUDA device"
                if self.device.type != "cuda"
                else ("no decoder layers" if not self.layers else "empty layer set")
            )
            self.stats.update(
                {
                    "enabled": False,
                    "reason": self._reason,
                    "restored": True,
                }
            )
            return self

        self._enabled = True
        self._reason = ""
        self.stats["enabled"] = True
        self.pin_staging = resolve_pin_staging(
            self._pin_staging_requested,
            [self.layers[index] for index in indices],
            self.device,
        )
        self.stats["pin_staging"] = bool(self.pin_staging)
        if self.copy_stream is None:
            self.copy_stream = torch.cuda.Stream(device=self.device)
            self._owns_copy_stream = True

        try:
            self._snapshot_frozen_tensors()
            self._setup_ping_pong()
            if self.auto_checkpoint:
                self._enable_checkpointing()
            self._install_hooks()
        except Exception:
            # Never leave a half-installed streamer behind.
            self._remove_hooks()
            self._restore_checkpointing()
            self._release_ping_pong()
            self._restore_originals()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._exited:
            return False
        self._exited = True
        try:
            self._remove_hooks()
            self._restore_checkpointing()
        finally:
            if self.device.type == "cuda" and torch.cuda.is_available():
                # Flush any still-in-flight prefetch copy before dropping its
                # destination tensors.
                try:
                    torch.cuda.synchronize(self.device)
                except Exception:  # pragma: no cover - sticky CUDA error
                    pass
            self._restore_originals()
            self._loaded.clear()
            self._prefetched.clear()
            self._pending_backward.clear()
            self._running.clear()
            self._resident.clear()
            self._release_ping_pong()
            if self._owns_copy_stream:
                # The stream is lazily destroyed by CUDA; just drop our ref.
                self.copy_stream = None
            self._enabled = False
            # Keep ``stats["enabled"]`` reflecting whether streaming was active
            # for the completed context; ``self._enabled`` is the live flag.
            self.stats["restored"] = int(self.stats.get("restore_errors", 0)) == 0
        # Never swallow the caller's exception.
        return False

    # ------------------------------------------------------------- reporting
    def report(self) -> dict:
        payload = dict(self.stats)
        payload["resident_layers"] = self.resident_layers
        payload["target_layers"] = self.target_layers
        payload["peak_resident_layers"] = int(
            self.stats.get("peak_resident_layers", 0)
        )
        payload["max_resident_layers"] = int(self.max_resident_layers)
        return payload

    def release_layer(self, index: int, *, reason: str = "layer_first") -> bool:
        """Drop one streamed layer from the GPU residency window.

        Used by layer-first probe/capture: after every microbatch has run
        through ``layers[index]`` its weights are evicted immediately so the
        next layer sees an empty window (and can prefetch into it).
        Each stream that reads the weights must first call ``_ensure_resident``.
        """

        if not self._enabled:
            return False
        return self._evict(int(index), reason=reason)

    # ------------------------------------------------------ backing snapshots
    def _record_group(
        self,
        index: int,
        aliases: List[Tuple[nn.Module, str, str]],
        original: torch.Tensor,
    ) -> None:
        gid = self._next_gid
        self._next_gid += 1
        original_device = torch.device(original.device)
        if original_device.type == "cpu" and self.stream_cpu_tensors:
            # Host-resident frozen tensor: reuse the storage instead of cloning
            # it.  The wrapper is only re-pointed at CUDA copies while the
            # layer runs, so the CPU backing must stay byte-identical.
            cpu_tensor = original.detach()
            self.stats["cpu_tensors_streamed"] = int(
                self.stats.get("cpu_tensors_streamed", 0)
            ) + 1
        else:
            cpu_tensor = original.detach().to("cpu").clone()
        kind = aliases[0][1]
        if kind == "param":
            # Reuse the original Parameter object as the immutable CPU
            # wrapper.  Its ``.data`` is moved once at enter, before any graph
            # can reference it; during streaming we never mutate ``.data``.
            cpu_wrapper: torch.Tensor = original  # type: ignore[assignment]
            try:
                original.data = cpu_tensor
            except Exception:  # pragma: no cover - exotic tensor subclass
                cpu_wrapper = nn.Parameter(cpu_tensor, requires_grad=False)
        else:
            cpu_wrapper = original
            try:
                original.data = cpu_tensor
            except Exception:  # pragma: no cover - exotic tensor subclass
                cpu_wrapper = cpu_tensor
        for module, attr_kind, name in aliases:
            if attr_kind == "param":
                module._parameters[name] = cpu_wrapper  # type: ignore[assignment]
            else:
                module._buffers[name] = cpu_wrapper  # type: ignore[assignment]
            self.cpu_backing.setdefault(int(index), {})[
                (module, attr_kind, name)
            ] = cpu_tensor
        self._groups[gid] = {
            "index": int(index),
            "kind": kind,
            "aliases": list(aliases),
            "cpu": cpu_tensor,
            "cpu_wrapper": cpu_wrapper,
            "original": original,
            "device": original_device,
            "nbytes": _tensor_nbytes(cpu_tensor),
        }
        if original_device.type == "cpu" and self.stream_cpu_tensors:
            self.stats["cpu_backing_bytes"] = int(
                self.stats.get("cpu_backing_bytes", 0)
            ) + int(_tensor_nbytes(cpu_tensor))
        self._groups_by_layer.setdefault(int(index), []).append(gid)

    def _snapshot_frozen_tensors(self) -> None:
        for index in self._target_indices:
            layer = self.layers[index]
            by_object: Dict[Tuple[int, str], List[Tuple[nn.Module, str, str]]] = {}
            original: Dict[Tuple[int, str], torch.Tensor] = {}
            for module in layer.modules():
                for name, param in list(module._parameters.items()):
                    if param is None or bool(param.requires_grad):
                        continue
                    if not param.is_cuda and not (
                        self.stream_cpu_tensors
                        and param.device.type == "cpu"
                    ):
                        # A deliberately host-resident frozen tensor is left
                        # where it is; streaming it would change its contract.
                        # cpu_l0 opts in explicitly via stream_cpu_tensors.
                        continue
                    key = (id(param), "param")
                    by_object.setdefault(key, []).append(
                        (module, "param", name)
                    )
                    original[key] = param
                for name, buffer in list(module._buffers.items()):
                    if buffer is None or not torch.is_tensor(buffer):
                        continue
                    if not buffer.is_cuda and not (
                        self.stream_cpu_tensors
                        and buffer.device.type == "cpu"
                    ):
                        continue
                    key = (id(buffer), "buffer")
                    by_object.setdefault(key, []).append(
                        (module, "buffer", name)
                    )
                    original[key] = buffer
            for key, aliases in by_object.items():
                self._record_group(index, aliases, original[key])

    # ------------------------------------------------------------- GPU mapping
    @staticmethod
    def _set_module_tensor(
        aliases: Sequence[Tuple[nn.Module, str, str]], wrapper: torch.Tensor
    ) -> None:
        for module, kind, name in aliases:
            if kind == "param":
                module._parameters[name] = wrapper  # type: ignore[assignment]
            else:
                module._buffers[name] = wrapper  # type: ignore[assignment]

    def _gpu_wrapper(self, gid: int, gpu_tensor: torch.Tensor) -> torch.Tensor:
        group = self._groups[gid]
        if group["kind"] == "param":
            return nn.Parameter(gpu_tensor, requires_grad=False)
        return gpu_tensor

    def _install_loaded(self, index: int, tensors: Dict[int, torch.Tensor]) -> None:
        for gid, tensor in tensors.items():
            wrapper = self._gpu_wrapper(gid, tensor)
            self._set_module_tensor(self._groups[gid]["aliases"], wrapper)

    def _compute_pin_layout(self) -> None:
        """Pack every target layer into 16-byte aligned byte offsets.

        The layout is computed once over ``_groups_by_layer`` at enter time, so
        the copy path is a single contiguous host memcpy per layer and never
        re-discovers tensor metadata on the critical path.
        """

        self._pin_layout.clear()
        self.layer_packed_bytes.clear()
        max_bytes = 0
        for index in self._target_indices:
            offsets: Dict[int, int] = {}
            total = 0
            for gid in self._groups_by_layer.get(index, []):
                nbytes = _tensor_nbytes(self._groups[gid]["cpu"])
                start = _align_up(total)
                offsets[gid] = start
                total = start + nbytes
            self._pin_layout[int(index)] = offsets
            self.layer_packed_bytes[int(index)] = int(total)
            max_bytes = max(max_bytes, int(total))
        self.max_packed_bytes = int(max_bytes)
        self.stats["layer_packed_bytes"] = dict(self.layer_packed_bytes)
        self.stats["max_packed_bytes"] = int(max_bytes)

    def _setup_ping_pong(self) -> None:
        """Allocate exactly two bounded pinned slots when pinning is active."""

        if (
            not self.pin_staging
            or self.device.type != "cuda"
            or not self._groups
        ):
            return
        self._compute_pin_layout()
        if self.max_packed_bytes <= 0:
            return
        req = self._pin_staging_requested
        explicit_pin = req is True or (
            isinstance(req, str)
            and req.strip().lower() in ("true", "on", "yes", "1")
        )
        slot_cap = int(self.max_packed_bytes)
        if not explicit_pin:
            per_slot_budget = _PIN_STAGING_BUDGET_BYTES // _PIN_SLOT_COUNT
            fitting = [
                int(size)
                for size in self.layer_packed_bytes.values()
                if 0 < int(size) <= per_slot_budget
            ]
            if not fitting:
                self.pin_staging = False
                self.stats["pin_staging"] = False
                return
            slot_cap = max(fitting)
        self._pin_slot_bytes = slot_cap
        buffers: List[torch.Tensor] = []
        try:
            for _ in range(_PIN_SLOT_COUNT):
                buffers.append(
                    torch.empty(
                        slot_cap,
                        dtype=torch.uint8,
                        pin_memory=True,
                    )
                )
            events = [torch.cuda.Event() for _ in range(_PIN_SLOT_COUNT)]
        except (RuntimeError, AssertionError, MemoryError):
            # Tight host RAM / driver refusal: fall back to ordinary pageable
            # staging instead of failing the whole forward.
            buffers.clear()
            self._pin_slot_bytes = 0
            self._ping_staging_fallback = True
            self.stats["pin_staging_bytes"] = 0
            self.stats["pin_staging_slots"] = 0
            return
        self._ping_buffers = buffers
        self._slot_events = events
        self._slot_used = [False] * _PIN_SLOT_COUNT
        self._ping_slot = 0
        self._ping_pong_active = True
        if not self.auto_checkpoint:
            pool_count = max(
                1,
                min(int(self.max_resident_layers), len(self._target_indices)),
            )
            try:
                self._gpu_slabs = {
                    slot: torch.empty(slot_cap, dtype=torch.uint8, device=self.device)
                    for slot in range(pool_count)
                }
                # Even an empty allocation can reuse memory with queued work
                # on its allocation stream.
                ready = torch.cuda.current_stream(self.device).record_event()
                self._gpu_slab_events = {slot: [ready] for slot in self._gpu_slabs}
                self._free_gpu_slabs = list(range(pool_count))
                self._layer_gpu_slab.clear()
            except (RuntimeError, AssertionError, MemoryError):
                self._gpu_slabs.clear()
                self._gpu_slab_events.clear()
                self._free_gpu_slabs.clear()
                self._layer_gpu_slab.clear()
        self.stats["pin_staging_bytes"] = _PIN_SLOT_COUNT * slot_cap
        self.stats["pin_staging_peak_bytes"] = int(
            self.stats["pin_staging_bytes"]
        )
        self.stats["pin_staging_slots"] = _PIN_SLOT_COUNT

    def _release_ping_pong(self) -> None:
        """Drop both pinned host slots and their reuse events."""

        self._ping_buffers.clear()
        self._slot_events.clear()
        self._gpu_slabs.clear()
        self._gpu_slab_events.clear()
        self._free_gpu_slabs.clear()
        self._layer_gpu_slab.clear()
        self._layer_ready.clear()
        self._layer_streams.clear()
        self._slot_used = [False] * _PIN_SLOT_COUNT
        self._ping_slot = 0
        self._ping_pong_active = False
        self._pin_slot_bytes = 0
        self.stats["pin_staging_bytes"] = 0
        self.stats["pin_staging_slots"] = 0

    def _account_h2d(self, total_bytes: int, *, contiguous: bool = False) -> None:
        self.stats["h2d_layer_loads"] = int(
            self.stats["h2d_layer_loads"]
        ) + 1
        self.stats["h2d_bytes"] = int(self.stats["h2d_bytes"]) + int(
            total_bytes
        )
        if contiguous:
            self.stats["h2d_contiguous_calls"] = int(
                self.stats.get("h2d_contiguous_calls", 0)
            ) + 1

    def _acquire_slot(self) -> int:
        """Return the next ping-pong slot, waiting out its previous H2D."""

        slot = int(self._ping_slot) % _PIN_SLOT_COUNT
        self._ping_slot = (slot + 1) % _PIN_SLOT_COUNT
        if self._slot_used[slot] and slot < len(self._slot_events):
            self._slot_events[slot].synchronize()
        return slot

    def _pack_host_slot(self, index: int, slot: int) -> int:
        """Copy one layer's tensors into its packed contiguous host slot."""

        offsets = self._pin_layout[index]
        span = int(self.layer_packed_bytes[index])
        host = self._ping_buffers[slot]
        for gid in self._groups_by_layer.get(index, []):
            source = self._groups[gid]["cpu"].detach()
            if not source.is_contiguous():
                source = source.contiguous()
            raw = source.reshape(-1).view(torch.uint8)
            start = int(offsets[gid])
            host[start : start + int(raw.numel())].copy_(raw)
        return span

    def _slab_views(
        self, index: int, slab: torch.Tensor
    ) -> Dict[int, torch.Tensor]:
        """Build zero-copy typed views directly into one contiguous slab."""

        views: Dict[int, torch.Tensor] = {}
        offsets = self._pin_layout[index]
        for gid in self._groups_by_layer.get(index, []):
            cpu_tensor = self._groups[gid]["cpu"]
            start = int(offsets[gid])
            nbytes = _tensor_nbytes(cpu_tensor)
            views[gid] = (
                slab[start : start + nbytes]
                .view(cpu_tensor.dtype)
                .reshape(tuple(cpu_tensor.shape))
            )
        return views

    def _stage_contiguous(
        self,
        index: int,
        stream: Optional[torch.cuda.Stream],
    ) -> Tuple[Dict[int, torch.Tensor], torch.Tensor, torch.cuda.Event]:
        """Pack one layer into a slot and launch exactly one H2D copy.

        The returned views alias ``slab``; callers must keep the slab alive in
        ``_loaded[index]`` until eviction.
        """

        slot = self._acquire_slot()
        span = self._pack_host_slot(index, slot)
        target_stream = (
            stream
            if stream is not None
            else torch.cuda.current_stream(self.device)
        )
        with torch.cuda.stream(target_stream):
            gslot = self._free_gpu_slabs[0] if self._free_gpu_slabs else None
            if gslot is None:
                slab = torch.empty(span, dtype=torch.uint8, device=self.device)
            else:
                for event in self._gpu_slab_events[gslot]:
                    target_stream.wait_event(event)
                slab = self._gpu_slabs[gslot][:span]
                slab.record_stream(target_stream)
            views = self._slab_views(index, slab)
            copy_event = torch.cuda.Event()
            try:
                slab.copy_(self._ping_buffers[slot][:span], non_blocking=True)
                self._slot_events[slot].record(target_stream)
                self._slot_used[slot] = True
                copy_event.record(target_stream)
            except Exception:
                target_stream.synchronize()
                raise
            if gslot is not None:
                self._free_gpu_slabs.pop(0)
                self._layer_gpu_slab[index] = gslot
        self._account_h2d(span, contiguous=True)
        return views, slab, copy_event

    def _bump_peak(self) -> None:
        peak = len(self._resident)
        if peak > int(self.stats.get("peak_resident_layers", 0)):
            self.stats["peak_resident_layers"] = int(peak)

    def _can_stage_pinned(self, index: int) -> bool:
        return bool(
            self._ping_pong_active
            and 0 < int(self.layer_packed_bytes.get(index, 0)) <= self._pin_slot_bytes
        )

    def _load_sync(self, index: int) -> None:
        self._make_room(index)
        if self._can_stage_pinned(index):
            tensors, slab, event = self._stage_contiguous(index, None)
            self._layer_ready[index] = event
            self._install_loaded(index, tensors)
            tensors[_SLAB_KEY] = slab
            self._loaded[index] = tensors
            self._resident[index] = None
            self._bump_peak()
            return
        tensors: Dict[int, torch.Tensor] = {}
        total_bytes = 0
        for gid in self._groups_by_layer.get(index, []):
            source = self._groups[gid]["cpu"]
            gpu = source.to(
                self.device, non_blocking=bool(source.is_pinned())
            )
            tensors[gid] = gpu
            total_bytes += _tensor_nbytes(gpu)
        self._install_loaded(index, tensors)
        self._loaded[index] = tensors
        self._layer_ready[index] = torch.cuda.current_stream(self.device).record_event()
        self._resident[index] = None
        self._bump_peak()
        self._account_h2d(total_bytes)

    def _maybe_prefetch(self, index: Optional[int]) -> None:
        if not self.prefetch_next:
            return
        if self.max_resident_layers < 2:
            # Strict 1-layer residency: a prefetched layer would be a second
            # full layer on the GPU.  Suppress instead of violating the cap.
            self.stats["prefetch_suppressed"] = int(
                self.stats.get("prefetch_suppressed", 0)
            ) + 1
            return
        if index is None or index < 0 or index >= len(self.layers):
            return
        if index not in self._target_indices:
            return
        if index in self._resident or index in self._loaded:
            return
        if len(self._resident) >= self.max_resident_layers:
            self.stats["prefetch_skipped"] = int(
                self.stats.get("prefetch_skipped", 0)
            ) + 1
            return
        if not self._groups_by_layer.get(index):
            return
        if self.copy_stream is None:  # pragma: no cover - CUDA enter guarantee
            return
        tensors: Dict[int, torch.Tensor] = {}
        slab: Optional[torch.Tensor] = None
        event: Optional[torch.cuda.Event] = None
        try:
            if self._can_stage_pinned(index):
                tensors, slab, event = self._stage_contiguous(
                    index, self.copy_stream
                )
            else:
                with torch.cuda.stream(self.copy_stream):
                    for gid in self._groups_by_layer.get(index, []):
                        source = self._groups[gid]["cpu"]
                        gpu = source.to(
                            self.device,
                            non_blocking=bool(source.is_pinned()),
                        )
                        tensors[gid] = gpu
                    event = torch.cuda.Event()
                    event.record(self.copy_stream)
        except Exception:  # pragma: no cover - allocator/driver hiccup
            tensors.clear()
            self.stats["prefetch_skipped"] = int(
                self.stats.get("prefetch_skipped", 0)
            ) + 1
            return
        payload: Dict[str, Any] = {"tensors": tensors, "event": event}
        if slab is not None:
            payload["slab"] = slab
        self._prefetched[index] = payload
        self._resident[index] = None
        self._bump_peak()
        self.stats["prefetch_issued"] = int(self.stats["prefetch_issued"]) + 1
        if slab is None:
            total_bytes = sum(_tensor_nbytes(tensor) for tensor in tensors.values())
            self._account_h2d(total_bytes)

    def _ensure_resident(self, index: int) -> None:
        if index not in self._loaded:
            prefetched = self._prefetched.pop(index, None)
            if prefetched is None:
                self._load_sync(index)
            else:
                tensors = prefetched["tensors"]
                self._install_loaded(index, tensors)
                slab = prefetched.get("slab")
                if slab is not None:
                    tensors[_SLAB_KEY] = slab
                self._loaded[index] = tensors
                self._layer_ready[index] = prefetched["event"]
                self.stats["prefetch_hits"] += 1
        current = torch.cuda.current_stream(self.device)
        readers = self._layer_streams.setdefault(index, set())
        if current not in readers:
            current.wait_event(self._layer_ready[index])
            tensors = self._loaded[index]
            storages = (tensors[_SLAB_KEY],) if _SLAB_KEY in tensors else tensors.values()
            for tensor in storages:
                tensor.record_stream(current)
            readers.add(current)

    def _choose_victim(self, index: int) -> Optional[int]:
        candidates = [
            key for key in self._resident if key != index and key not in self._running
        ]
        if not candidates:
            return None
        # Prefer a layer that is not currently executing and whose backward has
        # already completed.  Fall back to the oldest resident layer.
        for key in candidates:
            if key not in self._pending_backward:
                return key
        return candidates[0]

    def _make_room(self, index: int) -> None:
        while len(self._resident) >= self.max_resident_layers:
            victim = self._choose_victim(index)
            if victim is None:
                raise RuntimeError("all L0 residency slots are in use")
            self._evict(victim, reason="reserve")

    def _evict(self, index: int, *, reason: str = "release") -> bool:
        if index in self._running:
            return False
        pending_backward = index in self._pending_backward
        gslot = self._layer_gpu_slab.get(index)
        ready = self._layer_ready.get(index)
        readers = self._layer_streams.get(index, set())
        prefetched = self._prefetched.get(index)
        if gslot is not None:
            if pending_backward:
                # Autograd may still hold a view and launch future reads.
                # Let those views own the allocation for the rest of the graph.
                self._gpu_slabs.pop(gslot)
                self._gpu_slab_events.pop(gslot)
            else:
                events = [stream.record_event() for stream in readers]
                if prefetched is not None:
                    events.append(prefetched["event"])
                elif ready is not None:
                    events.append(ready)
                self._gpu_slab_events[gslot] = events
        self._layer_gpu_slab.pop(index, None)
        self._layer_ready.pop(index, None)
        self._layer_streams.pop(index, None)
        had_any = False
        loaded = self._loaded.pop(index, None)
        if loaded is not None:
            had_any = True
            for gid in list(loaded):
                group = self._groups.get(gid)
                if group is not None:
                    self._set_module_tensor(
                        group["aliases"], group["cpu_wrapper"]
                    )
            loaded.clear()
        prefetched = self._prefetched.pop(index, None)
        if prefetched is not None:
            had_any = True
            prefetched["tensors"].clear()
        if index in self._resident:
            self._resident.pop(index, None)
            had_any = True
        self._pending_backward.discard(index)
        self._running.discard(index)
        self._mapped_cpu.discard(index)
        if gslot is not None and not pending_backward:
            self._free_gpu_slabs.append(gslot)
        if had_any:
            self.stats["evictions"] = int(self.stats.get("evictions", 0)) + 1
            self.stats.setdefault("eviction_reasons", {})
            reasons = self.stats["eviction_reasons"]
            reasons[str(reason)] = int(reasons.get(str(reason), 0)) + 1
        return had_any

    def _swap_mapping_to_cpu(self, index: int) -> None:
        """Drop the streamer's CUDA refs without counting an eviction yet.

        Used during checkpoint recomputation: the recomputed graph still holds
        the CUDA parameter in ``ctx.saved_tensors`` until this single layer's
        backward completes.  The resident slot stays reserved until the
        post-backward hook fires.
        """

        loaded = self._loaded.pop(index, None)
        if loaded is None:
            return
        for gid in list(loaded):
            group = self._groups.get(gid)
            if group is not None:
                self._set_module_tensor(group["aliases"], group["cpu_wrapper"])
        loaded.clear()
        self._mapped_cpu.add(index)
        self.stats["mapping_releases"] = int(
            self.stats.get("mapping_releases", 0)
        ) + 1

    # ------------------------------------------------------- backward cleanup
    def _release_after_backward(self, index: int) -> None:
        for handle in self._grad_hooks.pop(index, []):
            try:
                handle.remove()
            except Exception:  # pragma: no cover - already removed
                pass
        self._pending_backward.discard(index)
        if index in self._resident or index in self._loaded:
            if index in self._layer_gpu_slab:
                self._layer_streams.setdefault(index, set()).add(
                    torch.cuda.current_stream(self.device)
                )
            self._evict(index, reason="backward")

    def _attach_release_hook(
        self, index: int, tensors: Sequence[torch.Tensor]
    ) -> None:
        inputs = [
            tensor
            for tensor in tensors
            if torch.is_tensor(tensor) and tensor.requires_grad
        ]
        if not inputs:
            return
        try:
            handle = torch.autograd.graph.register_multi_grad_hook(
                inputs,
                lambda _grads, _idx=index: self._release_after_backward(_idx),
                mode="all",
            )
        except Exception:  # pragma: no cover - defensive
            return
        self._grad_hooks.setdefault(index, []).append(handle)

    def _release_older_pending(self, index: int) -> None:
        # Backward order is deep -> shallow.  Any pending deeper layer must
        # already have finished before this layer's recomputation starts.
        for key in sorted(
            (k for k in self._pending_backward if k > index), reverse=True
        ):
            self._release_after_backward(key)

    # -------------------------------------------------------- checkpointing
    def _enable_checkpointing(self) -> None:
        for index in self._target_indices:
            layer = self.layers[index]
            if not hasattr(layer, "gradient_checkpointing"):
                continue
            saved = {
                "layer": layer,
                "index": index,
                "has_attr": True,
                "gradient_checkpointing": getattr(
                    layer, "gradient_checkpointing", False
                ),
                "training": bool(getattr(layer, "training", False)),
                "func": layer.__dict__.get("_gradient_checkpointing_func"),
                "has_func": "_gradient_checkpointing_func" in layer.__dict__,
            }
            self._saved_flags.append(saved)
            layer.gradient_checkpointing = True
            layer.training = True
            layer._gradient_checkpointing_func = self._make_checkpoint_func(index)
            self._ckpt_managed.add(index)

    def _restore_checkpointing(self) -> None:
        for saved in reversed(self._saved_flags):
            layer = saved["layer"]
            try:
                layer.gradient_checkpointing = saved["gradient_checkpointing"]
                layer.training = saved["training"]
                if saved["has_func"]:
                    layer._gradient_checkpointing_func = saved["func"]
                elif "_gradient_checkpointing_func" in layer.__dict__:
                    try:
                        delattr(layer, "_gradient_checkpointing_func")
                    except AttributeError:  # pragma: no cover
                        pass
            except Exception:  # pragma: no cover - exotic module
                self.stats["restore_errors"] = int(
                    self.stats.get("restore_errors", 0)
                ) + 1
        self._saved_flags.clear()
        self._ckpt_managed.clear()

    def _make_checkpoint_func(self, index: int):
        """Wrap HF's checkpoint callable with streaming hooks.

        The installed callable is semantically the standard
        ``partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)`` but
        wraps the checkpointed function so the layer is made resident just
        before it runs.  This is required by transformers versions that
        checkpoint ``forward`` (module hooks stay outside the checkpoint).
        """

        from torch.utils.checkpoint import checkpoint as checkpoint_call

        def _streamed_checkpoint(fn, *args, **kwargs):
            def _wrapped(*inner_args, **inner_kwargs):
                recompute = in_autograd_backward()
                if recompute:
                    self._release_older_pending(index)
                self._ensure_resident(index)
                inputs = list(_iter_tensors(inner_args))
                try:
                    output = fn(*inner_args, **inner_kwargs)
                except BaseException:
                    # A failed initial forward must not leave the layer
                    # pinned; a failed recompute is also safe to evict.
                    self._evict(index, reason="exception")
                    raise
                if recompute:
                    # Keep the layer's frozen weights/buffers on device until
                    # this layer's entire backward (including custom autograd
                    # functions such as TieredMoE + shared_expert) completes.
                    self._pending_backward.add(index)
                    self._attach_release_hook(index, inputs)
                    self._maybe_prefetch(index - 1)
                else:
                    # Register the cleanup hook on the *initial* inputs: it
                    # fires immediately after this layer's recomputed
                    # backward, before the next (shallower) layer replays.
                    self._attach_release_hook(index, inputs)
                    self._maybe_prefetch(index + 1)
                    self._evict(index, reason="checkpoint_forward")
                return output

            return checkpoint_call(
                _wrapped, *args, use_reentrant=False, **kwargs
            )

        # Keep a recognisable marker for introspection/tests.
        _streamed_checkpoint._strict_l0_streamer = self  # type: ignore[attr-defined]
        return _streamed_checkpoint

    def _checkpoint_handles(self, layer: nn.Module, index: int) -> bool:
        return (
            index in self._ckpt_managed
            and not in_autograd_backward()
            and torch.is_grad_enabled()
            and bool(getattr(layer, "gradient_checkpointing", False))
            and bool(getattr(layer, "training", False))
        )

    # ------------------------------------------------------------------ hooks
    def _make_pre_hook(self, index: int):
        def _pre_hook(module, args, kwargs):
            if self._checkpoint_handles(module, index):
                return None
            backward = in_autograd_backward()
            if backward:
                self._release_older_pending(index)
            self._ensure_resident(index)
            self._running.add(index)
            self._maybe_prefetch(index - 1 if backward else index + 1)
            return None

        return _pre_hook

    def _make_post_hook(self, index: int):
        def _post_hook(module, args, kwargs, output):
            if self._checkpoint_handles(module, index):
                return output
            self._running.discard(index)
            if in_autograd_backward():
                self._pending_backward.add(index)
                self._attach_release_hook(
                    index, list(_iter_tensors(args))
                )
                self._maybe_prefetch(index - 1)
            elif torch.is_grad_enabled() and _output_requires_grad(output):
                # Non-checkpointed grad forward: the autograd graph keeps the
                # CUDA parameter alive until this layer's backward.  The full
                # backward hook releases it then.
                self._pending_backward.add(index)
            else:
                # Eval / no-grad frozen-prefix forward (``_frozen_prefix``
                # patches ``forward`` with ``torch.no_grad``): nothing can
                # reference the weights after this call.
                self._maybe_prefetch(index + 1)
                self._evict(index, reason="forward")
            return output

        return _post_hook

    def _make_backward_hook(self, index: int):
        def _backward_hook(module, grad_input, grad_output):
            if index in self._pending_backward and not any(
                grad is not None for grad in grad_input
            ):
                # With no input gradients the full backward hook can fire
                # at the outputs, before autograd reads the saved weights.
                self._evict(index, reason="backward")
            self._release_after_backward(index)

        return _backward_hook

    def _install_hooks(self) -> None:
        for index in self._target_indices:
            layer = self.layers[index]
            self._handles.append(
                layer.register_forward_pre_hook(
                    self._make_pre_hook(index), with_kwargs=True
                )
            )
            self._handles.append(
                layer.register_forward_hook(
                    self._make_post_hook(index), with_kwargs=True
                )
            )
            try:
                self._handles.append(
                    layer.register_full_backward_hook(
                        self._make_backward_hook(index)
                    )
                )
            except Exception:  # pragma: no cover - modules without grad output
                pass

    def _remove_hooks(self) -> None:
        for handle in self._handles:
            try:
                handle.remove()
            except Exception:  # pragma: no cover - already removed
                pass
        self._handles.clear()
        for handles in self._grad_hooks.values():
            for handle in handles:
                try:
                    handle.remove()
                except Exception:  # pragma: no cover
                    pass
        self._grad_hooks.clear()

    # -------------------------------------------------------------- restoring
    def _restore_originals(self) -> None:
        for gid, group in self._groups.items():
            wrapper = group["cpu_wrapper"]
            original = group["original"]
            try:
                device = group["device"]
                cpu = group["cpu"]
                target = cpu if device.type == "cpu" else cpu.to(device)
                # Restore the original wrapper in place.  This runs after all
                # hooks are gone and all active graphs have been released.
                wrapper.data = target
                for module, kind, name in group["aliases"]:
                    if kind == "param":
                        module._parameters[name] = wrapper  # type: ignore[assignment]
                    else:
                        module._buffers[name] = wrapper  # type: ignore[assignment]
                # If we had to fall back to a fresh wrapper, re-point the
                # original object's data as well so identity stays stable.
                if wrapper is not original:
                    original.data = target
            except Exception:  # pragma: no cover - defensive
                self.stats["restore_errors"] = int(
                    self.stats.get("restore_errors", 0)
                ) + 1
                try:
                    group["original"].data = group["cpu"]
                except Exception:
                    pass
        self._groups.clear()
        self._groups_by_layer.clear()
        self.cpu_backing.clear()
        self._mapped_cpu.clear()


__all__ = ["StrictLayerL0Streamer"]
