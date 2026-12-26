"""Cached prefix activations and sequence-packing data structures.

The tiered trainer attaches small adapter modules to frozen MoE layers.  Two independent costs dominate a training step when the shallowest
mounted layer is deep:

* the frozen prefix ``0 .. entry_layer-1`` is recomputed for every step even
  though its weights and inputs never change;
* variable-length prompts are left-padded, wasting attention work on pad
  tokens.

:class:`PrefixActivationCache` stores the exact ``args``/``kwargs`` that enter
``decoder_layers[entry_layer]`` (captured with a ``with_kwargs=True`` pre-hook
under ``no_grad``) together with the supervised labels.  The suffix can then be
executed without touching the prefix, while gradient checkpointing and model
specific context (Qwen4 PLE ids / recurrent masks, shared RoPE tensors) are
preserved verbatim.

:class:`PackedBatch` is the pad-free alternative: several documents share one
sequence, a block-diagonal causal mask forbids cross-document attention, and
position ids restart at zero for every document.  See
:func:`build_packed_batches`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch


def _map_tensors(value: Any, fn):
    """Recursively map tensors inside args/kwargs while preserving structure."""

    if torch.is_tensor(value):
        return fn(value)
    if isinstance(value, dict):
        return {k: _map_tensors(v, fn) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_map_tensors(v, fn) for v in value)
    if isinstance(value, list):
        return [_map_tensors(v, fn) for v in value]
    return value


def _to_device(value: Any, device: torch.device):
    return _map_tensors(value, lambda t: t.to(device))


def _detach(value: Any):
    return _map_tensors(value, lambda t: t.detach())


@dataclass
class PrefixEntry:
    """One micro-batch's exact entry state for ``decoder_layers[entry_layer]``."""

    entry_layer: int
    hidden: torch.Tensor
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: Optional[torch.Tensor] = None
    lengths: List[int] = field(default_factory=list)
    labels: Optional[torch.Tensor] = None
    loss_mask: Optional[torch.Tensor] = None
    layer_args: Tuple[Any, ...] = ()
    layer_kwargs: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def batch_size(self) -> int:
        return int(self.hidden.shape[0])

    @property
    def tokens(self) -> int:
        return int(self.hidden.shape[0] * self.hidden.shape[1])

    @property
    def bytes(self) -> int:
        seen = set()
        total = 0

        def walk(value: Any) -> None:
            nonlocal total
            if torch.is_tensor(value):
                if id(value) not in seen:
                    seen.add(id(value))
                    total += int(value.numel() * value.element_size())
            elif isinstance(value, dict):
                for item in value.values():
                    walk(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    walk(item)

        walk(
            (
                self.hidden,
                self.input_ids,
                self.attention_mask,
                self.position_ids,
                self.labels,
                self.loss_mask,
                self.layer_args,
                self.layer_kwargs,
            )
        )
        return total

    def to(self, device: torch.device | str) -> "PrefixEntry":
        device = torch.device(device)
        self.hidden = self.hidden.to(device)
        self.input_ids = self.input_ids.to(device)
        self.attention_mask = self.attention_mask.to(device)
        if self.position_ids is not None:
            self.position_ids = self.position_ids.to(device)
        if self.labels is not None:
            self.labels = self.labels.to(device)
        if self.loss_mask is not None:
            self.loss_mask = self.loss_mask.to(device)
        self.layer_args = _to_device(self.layer_args, device)
        self.layer_kwargs = _to_device(self.layer_kwargs, device)
        return self

    def cpu(self) -> "PrefixEntry":
        return self.to(torch.device("cpu"))

    def _payload(self) -> dict:
        return {
            "entry_layer": int(self.entry_layer),
            "hidden": self.hidden.detach().to("cpu"),
            "input_ids": self.input_ids.detach().to("cpu"),
            "attention_mask": self.attention_mask.detach().to("cpu"),
            "position_ids": (
                self.position_ids.detach().to("cpu")
                if self.position_ids is not None
                else None
            ),
            "lengths": [int(v) for v in self.lengths],
            "labels": (
                self.labels.detach().to("cpu") if self.labels is not None else None
            ),
            "loss_mask": (
                self.loss_mask.detach().to("cpu")
                if self.loss_mask is not None
                else None
            ),
            "layer_args": _detach(_map_tensors(self.layer_args, lambda t: t.cpu())),
            "layer_kwargs": _detach(
                _map_tensors(self.layer_kwargs, lambda t: t.cpu())
            ),
            "meta": dict(self.meta),
        }

    @classmethod
    def _from_payload(cls, payload: dict) -> "PrefixEntry":
        return cls(
            entry_layer=int(payload["entry_layer"]),
            hidden=payload["hidden"],
            input_ids=payload["input_ids"],
            attention_mask=payload["attention_mask"],
            position_ids=payload.get("position_ids"),
            lengths=[int(v) for v in payload.get("lengths", [])],
            labels=payload.get("labels"),
            loss_mask=payload.get("loss_mask"),
            layer_args=payload.get("layer_args", ()),
            layer_kwargs=payload.get("layer_kwargs", {}),
            meta=payload.get("meta", {}),
        )


class PrefixActivationCache:
    """Reusable collection of :class:`PrefixEntry` objects."""

    def __init__(
        self,
        entry_layer: int,
        entries: Sequence[PrefixEntry] = (),
        *,
        meta: Optional[dict] = None,
    ) -> None:
        self.entry_layer = int(entry_layer)
        self.entries: List[PrefixEntry] = list(entries)
        self.meta: Dict[str, Any] = dict(meta or {})
        self.storage_dir: Optional[str] = None

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterable[PrefixEntry]:
        return iter(self.entries)

    def __getitem__(self, index: int) -> PrefixEntry:
        return self.entries[index]

    @property
    def tokens(self) -> int:
        return sum(entry.tokens for entry in self.entries)

    @property
    def bytes(self) -> int:
        return sum(entry.bytes for entry in self.entries)

    def to(self, device: torch.device | str) -> "PrefixActivationCache":
        for entry in self.entries:
            entry.to(device)
        self.meta["storage_device"] = str(torch.device(device))
        return self

    def cpu(self) -> "PrefixActivationCache":
        return self.to(torch.device("cpu"))

    def summary(self) -> dict:
        return {
            "entry_layer": int(self.entry_layer),
            "entries": len(self.entries),
            "tokens": int(self.tokens),
            "bytes": int(self.bytes),
            "storage_device": self.meta.get("storage_device"),
            "storage_dir": self.storage_dir,
            **{
                key: value
                for key, value in self.meta.items()
                if key != "storage_device"
            },
        }

    def save(self, path: str | Path) -> Path:
        """Save every entry (CPU tensors) plus a small JSON sidecar."""

        path = Path(path)
        if path.suffix != ".pt":
            path = path / "prefix_activations.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": "tiered-prefix-activations",
                "version": 1,
                "entry_layer": int(self.entry_layer),
                "meta": dict(self.meta),
                "entries": [entry._payload() for entry in self.entries],
            },
            path,
        )
        sidecar = path.with_suffix(".json")
        sidecar.write_text(
            json.dumps(self.summary(), indent=2), encoding="utf-8"
        )
        self.storage_dir = str(path.parent)
        return path

    @classmethod
    def load(
        cls, path: str | Path, *, device: Optional[str | torch.device] = None
    ) -> "PrefixActivationCache":
        path = Path(path)
        if path.is_dir():
            path = path / "prefix_activations.pt"
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cache = cls(
            int(payload["entry_layer"]),
            [PrefixEntry._from_payload(item) for item in payload["entries"]],
            meta=payload.get("meta", {}),
        )
        cache.storage_dir = str(path.parent)
        if device is not None:
            cache.to(device)
        return cache


class PrefixSpool:
    """Bounded-RAM disk spool for multi-chunk :class:`PrefixEntry` captures.

    Stores each pre-captured chunk as a single sequential ``torch.save`` file
    so large layer-first activation sweeps do not have to keep every chunk
    resident in host RAM while training runs.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._paths: Dict[str, Path] = {}

    def __enter__(self) -> "PrefixSpool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.clear()

    def _chunk_path(self, name: str) -> Path:
        safe = str(name).replace("\\", "_").replace("/", "_")
        if not safe or safe in (".", ".."):
            raise ValueError(f"invalid spool chunk name: {name!r}")
        return self.directory / f"{safe}.pt"

    def save_chunk(
        self,
        name: str,
        entries: Sequence[PrefixEntry],
        *,
        meta: Optional[dict] = None,
    ) -> Path:
        """Write one chunk's CPU payloads to disk and record its path."""
        path = self._chunk_path(name)
        torch.save(
            {
                "format": "tiered-prefix-spool",
                "version": 1,
                "meta": dict(meta or {}),
                "entries": [entry._payload() for entry in entries],
            },
            path,
        )
        self._paths[name] = path
        return path

    def load_chunk(
        self,
        name: str,
        *,
        device: Optional[str | torch.device] = None,
        remove: bool = False,
    ) -> Tuple[List[PrefixEntry], dict]:
        """Read one spooled chunk back as :class:`PrefixEntry` objects."""
        path = self._paths.get(name) or self._chunk_path(name)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        entries = [
            PrefixEntry._from_payload(item) for item in payload["entries"]
        ]
        if device is not None:
            for entry in entries:
                entry.to(device)
        meta = dict(payload.get("meta") or {})
        if remove:
            path.unlink(missing_ok=True)
            self._paths.pop(name, None)
        return entries, meta

    def remove_chunk(self, name: str) -> None:
        path = self._paths.pop(name, None) or self._chunk_path(name)
        path.unlink(missing_ok=True)

    def clear(self) -> None:
        for path in list(self._paths.values()):
            path.unlink(missing_ok=True)
        self._paths.clear()


# --------------------------------------------------------------------------- #
# Sequence packing
# --------------------------------------------------------------------------- #
@dataclass
class PackedBatch:
    """A pad-free packed sequence plus its block-diagonal causal mask."""

    input_ids: torch.Tensor  # [1, S]
    labels: torch.Tensor  # [1, S], boundary starts are -100
    loss_mask: torch.Tensor  # [1, S] bool
    position_ids: torch.Tensor  # [1, S], reset per document
    attention_mask: torch.Tensor  # [1, 1, S, S] bool (True = allowed)
    segment_ids: torch.Tensor  # [1, S] int64
    lengths: List[int]
    document_offsets: List[int]

    @property
    def tokens(self) -> int:
        return int(self.input_ids.shape[1])

    @property
    def documents(self) -> int:
        return len(self.lengths)

    def to(self, device: torch.device | str) -> "PackedBatch":
        device = torch.device(device)
        self.input_ids = self.input_ids.to(device)
        self.labels = self.labels.to(device)
        self.loss_mask = self.loss_mask.to(device)
        self.position_ids = self.position_ids.to(device)
        self.attention_mask = self.attention_mask.to(device)
        self.segment_ids = self.segment_ids.to(device)
        return self


def _doc_arrays(doc: dict) -> Tuple[List[int], List[int], List[bool]]:
    ids = [int(v) for v in doc["input_ids"]]
    labels_raw = doc.get("labels")
    labels = (
        [int(v) for v in labels_raw]
        if labels_raw is not None
        else list(ids)
    )
    if len(labels) != len(ids):
        raise ValueError("labels must align with input_ids")
    mask_raw = doc.get("loss_mask")
    if mask_raw is not None:
        loss_mask = [bool(v) for v in mask_raw]
    else:
        loss_mask = [lab != -100 for lab in labels]
    if len(loss_mask) != len(ids):
        raise ValueError("loss_mask must align with input_ids")
    labels = [lab if m else -100 for lab, m in zip(labels, loss_mask)]
    return ids, labels, loss_mask


def _make_packed_batch(docs: Sequence[dict]) -> PackedBatch:
    ids: List[int] = []
    labels: List[int] = []
    loss_mask: List[bool] = []
    position_ids: List[int] = []
    segment_ids: List[int] = []
    lengths: List[int] = []
    offsets: List[int] = []
    for seg, doc in enumerate(docs):
        doc_ids, doc_labels, doc_mask = _doc_arrays(doc)
        offset = len(ids)
        offsets.append(offset)
        lengths.append(len(doc_ids))
        ids.extend(doc_ids)
        labels.extend(doc_labels)
        loss_mask.extend(doc_mask)
        position_ids.extend(range(len(doc_ids)))
        segment_ids.extend([seg] * len(doc_ids))
    # The token immediately after a document boundary may never be predicted
    # from the previous document's last hidden state.
    for offset, length in zip(offsets, lengths):
        if offset == 0:
            continue
        labels[offset] = -100
        loss_mask[offset] = False
    total = len(ids)
    attention = torch.zeros((total, total), dtype=torch.bool)
    for offset, length in zip(offsets, lengths):
        block = attention[offset : offset + length, offset : offset + length]
        block.copy_(torch.tril(torch.ones((length, length), dtype=torch.bool)))
    return PackedBatch(
        input_ids=torch.tensor([ids], dtype=torch.long),
        labels=torch.tensor([labels], dtype=torch.long),
        loss_mask=torch.tensor([loss_mask], dtype=torch.bool),
        position_ids=torch.tensor([position_ids], dtype=torch.long),
        attention_mask=attention.view(1, 1, total, total),
        segment_ids=torch.tensor([segment_ids], dtype=torch.long),
        lengths=lengths,
        document_offsets=offsets,
    )


def pack_documents(
    documents: Sequence[dict],
    *,
    pack_max_length: int = 512,
    cluster_by_length: bool = False,
) -> List[PackedBatch]:
    """Pack whole documents into pad-free chunks.

    Each document is kept intact (never split across chunks), so attention and
    labels are exactly the same as an unpacked run.  With
    ``cluster_by_length`` the documents are sorted longest-first and placed by
    first-fit, which minimises the number of partially filled chunks.
    """

    if pack_max_length < 1:
        raise ValueError("pack_max_length must be >= 1")
    docs = list(documents)
    if not docs:
        return []
    if cluster_by_length:
        docs.sort(key=lambda d: len(d["input_ids"]), reverse=True)
    bins: List[Tuple[int, List[dict]]] = []
    for doc in docs:
        length = len(doc["input_ids"])
        if length == 0:
            continue
        placed = False
        for index, (used, items) in enumerate(bins):
            if used + length <= pack_max_length:
                items.append(doc)
                bins[index] = (used + length, items)
                placed = True
                break
        if not placed:
            bins.append((length, [doc]))
    return [_make_packed_batch(items) for _used, items in bins]


def build_packed_batches(
    parsed: Sequence[Tuple[List[int], Optional[List[int]], Optional[List[bool]]]],
    *,
    pack_max_length: int = 512,
    cluster_by_length: bool = False,
) -> List[PackedBatch]:
    """Build packs from ``(ids, labels, loss_mask)`` triples."""

    docs = []
    for ids, labels, loss_mask in parsed:
        docs.append(
            {
                "input_ids": list(ids),
                "labels": list(labels) if labels is not None else None,
                "loss_mask": list(loss_mask) if loss_mask is not None else None,
            }
        )
    return pack_documents(
        docs,
        pack_max_length=pack_max_length,
        cluster_by_length=cluster_by_length,
    )


__all__ = [
    "PrefixEntry",
    "PrefixActivationCache",
    "PackedBatch",
    "pack_documents",
    "build_packed_batches",
]
