"""Fast tokenizer for Qwen4 checkpoints that ship only the compat vocab.

The reference Qwen4 tokenizer needs ``tiktoken.model`` (not always present in a
downloaded snapshot).  The checkpoint's ``tokenizer-compat/`` directory still
contains the full byte-level BPE ``vocab.json`` + ``merges.txt``, from which a
standard fast tokenizer can be rebuilt.  Token ids are identical to the
reference for ordinary text; only literal special-token strings inside user
content can differ (the reference keeps them as plain bytes).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast


def load_qwen4_tokenizer(
    model_dir: str | Path,
    *,
    compat_subdir: str = "tokenizer-compat",
    max_len_for_template: Optional[int] = None,
) -> PreTrainedTokenizerFast:
    model_dir = Path(model_dir)
    compat = model_dir / compat_subdir
    if not (compat / "vocab.json").exists():
        # Newer snapshots contain a ready tokenizer.json next to the model.
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(
            model_dir, trust_remote_code=True, local_files_only=True
        )
    vocab = json.loads((compat / "vocab.json").read_text(encoding="utf-8"))
    merges = [
        tuple(line.split())
        for line in (compat / "merges.txt").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    backend = Tokenizer(
        models.BPE(vocab=vocab, merges=merges, unk_token=None, fuse_unk=False)
    )
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    config = json.loads((compat / "tokenizer_config.json").read_text(encoding="utf-8"))
    specials = []
    for token_id, entry in (config.get("added_tokens_decoder") or {}).items():
        specials.append(
            AddedToken(
                entry["content"],
                single_word=bool(entry.get("single_word", False)),
                lstrip=bool(entry.get("lstrip", False)),
                rstrip=bool(entry.get("rstrip", False)),
                normalized=bool(entry.get("normalized", False)),
                special=bool(entry.get("special", True)),
            )
        )
    if specials:
        backend.add_special_tokens(specials)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token=config.get("eos_token", "<|im_end|>"),
        pad_token=config.get("pad_token", "<|endoftext|>"),
        unk_token=None,
        bos_token=None,
        clean_up_tokenization_spaces=False,
    )
    template_path = compat / "chat_template.jinja"
    if template_path.exists():
        tokenizer.chat_template = template_path.read_text(encoding="utf-8")
    if max_len_for_template:
        tokenizer.model_max_length = int(max_len_for_template)
    return tokenizer


__all__ = ["load_qwen4_tokenizer"]
