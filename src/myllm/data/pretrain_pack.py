from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from myllm.data.tokenizer import BilingualTokenizer


def pack_pretrain_corpus(
    texts: Iterable[str],
    tokenizer: BilingualTokenizer,
    out_dir: str | Path,
    split: str = "train",
    seq_len: int = 1024,
    drop_remainder: bool = True,
) -> Dict[str, int]:
    """
    Tokenize documents with trailing `<|eos|>`, pack sequentially into `(N_blocks, seq_len + 1)`
    `uint16` `.bin` arrays for `tokens` and `doc_ids`, plus JSON metadata.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tokens_bin = out_path / f"pretrain_{split}_tokens.bin"
    docs_bin = out_path / f"pretrain_{split}_doc_ids.bin"
    meta_path = out_path / f"pretrain_{split}_meta.json"

    block_size = seq_len + 1
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    cur_tokens: List[int] = []
    cur_docs: List[int] = []
    local_doc_id = 0
    num_blocks = 0
    total_real_tokens = 0

    def _pack_ids(doc_tokens: List[int], f_tok, f_doc) -> None:
        nonlocal local_doc_id, num_blocks, total_real_tokens
        if not doc_tokens:
            return
        doc_tokens.append(eos_id)
        total_real_tokens += len(doc_tokens)

        pos = 0
        n = len(doc_tokens)
        while pos < n:
            space = block_size - len(cur_tokens)
            take = min(space, n - pos)
            cur_tokens.extend(doc_tokens[pos : pos + take])
            cur_docs.extend([local_doc_id] * take)
            pos += take

            if len(cur_tokens) == block_size:
                np.asarray(cur_tokens, dtype=np.uint16).tofile(f_tok)
                np.asarray(cur_docs, dtype=np.uint16).tofile(f_doc)
                num_blocks += 1
                cur_tokens.clear()
                cur_docs.clear()
                local_doc_id = 0

        if cur_tokens:
            local_doc_id += 1

    batch_buf: List[str] = []
    encode_batch_size = 2048
    hf_tok = getattr(tokenizer, "tokenizer", None)

    with tokens_bin.open("wb") as f_tok, docs_bin.open("wb") as f_doc:
        for text in texts:
            if not text:
                continue
            batch_buf.append(text)
            if len(batch_buf) >= encode_batch_size:
                if hf_tok is not None and hasattr(hf_tok, "encode_batch"):
                    encs = hf_tok.encode_batch(batch_buf, add_special_tokens=False)
                    for enc in encs:
                        _pack_ids(list(enc.ids), f_tok, f_doc)
                else:
                    for item_txt in batch_buf:
                        _pack_ids(tokenizer.encode(item_txt, add_special_tokens=False), f_tok, f_doc)
                batch_buf.clear()

        if batch_buf:
            if hf_tok is not None and hasattr(hf_tok, "encode_batch"):
                encs = hf_tok.encode_batch(batch_buf, add_special_tokens=False)
                for enc in encs:
                    _pack_ids(list(enc.ids), f_tok, f_doc)
            else:
                for item_txt in batch_buf:
                    _pack_ids(tokenizer.encode(item_txt, add_special_tokens=False), f_tok, f_doc)
            batch_buf.clear()

        if cur_tokens and (not drop_remainder or num_blocks == 0):
            rem = block_size - len(cur_tokens)
            pad_doc_id = local_doc_id + 1
            cur_tokens.extend([pad_id] * rem)
            cur_docs.extend([pad_doc_id] * rem)
            np.asarray(cur_tokens, dtype=np.uint16).tofile(f_tok)
            np.asarray(cur_docs, dtype=np.uint16).tofile(f_doc)
            num_blocks += 1

    meta = {
        "split": split,
        "num_blocks": num_blocks,
        "seq_len": seq_len,
        "block_size": block_size,
        "total_tokens": total_real_tokens,
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def build_causal_doc_mask(
    doc_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Construct 4D boolean causal + cross-document attention mask `(B, 1, T, T)`:
    `mask[b, 0, i, j] = (j <= i) & (doc_ids[b, i] == doc_ids[b, j]) & attention_mask[b, j]`.
    """
    bsz, seq_len = doc_ids.shape
    causal = torch.tril(
        torch.ones((seq_len, seq_len), dtype=torch.bool, device=doc_ids.device)
    ).unsqueeze(0)  # (1, T, T)
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # (B, T, T)
    mask = causal & same_doc
    if attention_mask is not None:
        valid_k = attention_mask.bool().unsqueeze(1)  # (B, 1, T)
        mask = mask & valid_k
    return mask.unsqueeze(1)  # (B, 1, T, T)


class PretrainDataset(Dataset):
    """Memory-mapped packed pretraining dataset yielding unified `(input_ids, labels, doc_ids, attention_mask)`."""

    def __init__(self, processed_dir: str | Path, split: str = "train") -> None:
        self.processed_dir = Path(processed_dir)
        self.split = split

        meta_path = self.processed_dir / f"pretrain_{split}_meta.json"
        tokens_path = self.processed_dir / f"pretrain_{split}_tokens.bin"
        docs_path = self.processed_dir / f"pretrain_{split}_doc_ids.bin"

        if not meta_path.exists():
            raise FileNotFoundError(f"Pretrain meta file not found: {meta_path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.num_blocks: int = int(meta["num_blocks"])
        self.seq_len: int = int(meta["seq_len"])
        self.block_size: int = int(meta["block_size"])
        self.pad_token_id: int = int(meta.get("pad_token_id", 0))

        if self.num_blocks > 0:
            self.tokens = np.memmap(
                tokens_path,
                dtype=np.uint16,
                mode="r",
                shape=(self.num_blocks, self.block_size),
            )
            self.doc_ids = np.memmap(
                docs_path,
                dtype=np.uint16,
                mode="r",
                shape=(self.num_blocks, self.block_size),
            )
        else:
            self.tokens = np.zeros((0, self.block_size), dtype=np.uint16)
            self.doc_ids = np.zeros((0, self.block_size), dtype=np.uint16)

    def __len__(self) -> int:
        return self.num_blocks

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if idx < 0 or idx >= self.num_blocks:
            raise IndexError(f"Index {idx} out of range for PretrainDataset of size {self.num_blocks}")

        tok_block = torch.from_numpy(np.array(self.tokens[idx], dtype=np.int64))
        doc_block = torch.from_numpy(np.array(self.doc_ids[idx], dtype=np.int64))

        input_ids = tok_block[:-1]
        target_ids = tok_block[1:]
        doc_in = doc_block[:-1]
        doc_out = doc_block[1:]

        labels = target_ids.clone()
        invalid = (
            (input_ids == self.pad_token_id)
            | (target_ids == self.pad_token_id)
            | (doc_in != doc_out)
        )
        labels[invalid] = -100
        attention_mask = (input_ids != self.pad_token_id).long()

        return {
            "input_ids": input_ids,
            "labels": labels,
            "doc_ids": doc_in,
            "attention_mask": attention_mask,
        }


def pretrain_collate_fn(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch], dim=0),
        "labels": torch.stack([b["labels"] for b in batch], dim=0),
        "doc_ids": torch.stack([b["doc_ids"] for b in batch], dim=0),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch], dim=0),
    }
