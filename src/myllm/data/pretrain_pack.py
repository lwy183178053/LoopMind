from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset

from myllm.data.tokenizer import BilingualTokenizer


def encode_doc_runs(doc_block: Sequence[int] | np.ndarray) -> np.ndarray:
    """Encode a 1D per-token `doc_ids` block into `(k, 2)` `uint32` `(doc_id, run_len)` pairs."""
    arr = np.asarray(doc_block, dtype=np.uint32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D doc_block, got shape {arr.shape}")
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.uint32)
    change_idx = np.flatnonzero(arr[1:] != arr[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [arr.size]))
    run_lens = (ends - starts).astype(np.uint32)
    run_docs = arr[starts].astype(np.uint32)
    return np.column_stack((run_docs, run_lens))


class CompactDocRunsWriter:
    """Streaming writer for compact `(doc_id, run_len)` `uint32` runs and `uint64` block offsets."""

    def __init__(self, runs_path: Path, idx_path: Path) -> None:
        self.runs_path = Path(runs_path)
        self.idx_path = Path(idx_path)
        self.runs_path.parent.mkdir(parents=True, exist_ok=True)
        self.idx_path.parent.mkdir(parents=True, exist_ok=True)
        self._f_runs = self.runs_path.open("wb")
        self._f_idx = self.idx_path.open("wb")
        self._total_runs: int = 0
        self._closed: bool = False
        np.asarray([0], dtype=np.uint64).tofile(self._f_idx)

    def write_block(self, doc_block: Sequence[int] | np.ndarray) -> None:
        if self._closed:
            raise ValueError("Cannot write to a closed CompactDocRunsWriter")
        runs = encode_doc_runs(doc_block)
        if runs.size > 0:
            runs.tofile(self._f_runs)
        self._total_runs += int(runs.shape[0])
        np.asarray([self._total_runs], dtype=np.uint64).tofile(self._f_idx)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._f_runs.flush()
        finally:
            try:
                self._f_runs.close()
            finally:
                try:
                    self._f_idx.flush()
                finally:
                    self._f_idx.close()

    def __enter__(self) -> "CompactDocRunsWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def pack_pretrain_corpus(
    texts: Iterable[str],
    tokenizer: BilingualTokenizer,
    out_dir: str | Path,
    split: str = "train",
    seq_len: int = 1024,
    drop_remainder: bool = True,
    compact_doc_ids: bool = False,
) -> Dict[str, Any]:
    """
    Tokenize documents with trailing `<|eos|>`, pack sequentially into `(N_blocks, seq_len + 1)`
    `uint16` `.bin` arrays for `tokens` and either dense `uint16` `doc_ids` or compact `runs_u32`
    (`doc_runs.bin` + `doc_idx.bin`), plus JSON metadata.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tokens_bin = out_path / f"pretrain_{split}_tokens.bin"
    docs_bin = out_path / f"pretrain_{split}_doc_ids.bin"
    runs_bin = out_path / f"pretrain_{split}_doc_runs.bin"
    idx_bin = out_path / f"pretrain_{split}_doc_idx.bin"
    meta_path = out_path / f"pretrain_{split}_meta.json"

    block_size = seq_len + 1
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    cur_tokens: List[int] = []
    cur_docs: List[int] = []
    local_doc_id = 0
    num_blocks = 0
    total_real_tokens = 0

    def _write_block(f_tok, f_doc, runs_writer: Optional[CompactDocRunsWriter]) -> None:
        nonlocal num_blocks
        np.asarray(cur_tokens, dtype=np.uint16).tofile(f_tok)
        if runs_writer is not None:
            runs_writer.write_block(cur_docs)
        else:
            np.asarray(cur_docs, dtype=np.uint16).tofile(f_doc)
        num_blocks += 1

    def _pack_ids(
        doc_tokens: List[int],
        f_tok,
        f_doc,
        runs_writer: Optional[CompactDocRunsWriter],
    ) -> None:
        nonlocal local_doc_id, total_real_tokens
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
                _write_block(f_tok, f_doc, runs_writer)
                cur_tokens.clear()
                cur_docs.clear()
                local_doc_id = 0

        if cur_tokens:
            local_doc_id += 1

    batch_buf: List[str] = []
    encode_batch_size = 2048
    hf_tok = getattr(tokenizer, "tokenizer", None)

    runs_writer: Optional[CompactDocRunsWriter] = (
        CompactDocRunsWriter(runs_bin, idx_bin) if compact_doc_ids else None
    )
    f_doc_handle = None if compact_doc_ids else docs_bin.open("wb")
    try:
        with tokens_bin.open("wb") as f_tok:
            for text in texts:
                if not text:
                    continue
                batch_buf.append(text)
                if len(batch_buf) >= encode_batch_size:
                    if hf_tok is not None and hasattr(hf_tok, "encode_batch"):
                        encs = hf_tok.encode_batch(batch_buf, add_special_tokens=False)
                        for enc in encs:
                            _pack_ids(list(enc.ids), f_tok, f_doc_handle, runs_writer)
                    else:
                        for item_txt in batch_buf:
                            _pack_ids(
                                tokenizer.encode(item_txt, add_special_tokens=False),
                                f_tok,
                                f_doc_handle,
                                runs_writer,
                            )
                    batch_buf.clear()

            if batch_buf:
                if hf_tok is not None and hasattr(hf_tok, "encode_batch"):
                    encs = hf_tok.encode_batch(batch_buf, add_special_tokens=False)
                    for enc in encs:
                        _pack_ids(list(enc.ids), f_tok, f_doc_handle, runs_writer)
                else:
                    for item_txt in batch_buf:
                        _pack_ids(
                            tokenizer.encode(item_txt, add_special_tokens=False),
                            f_tok,
                            f_doc_handle,
                            runs_writer,
                        )
                batch_buf.clear()

            if cur_tokens and (not drop_remainder or num_blocks == 0):
                rem = block_size - len(cur_tokens)
                pad_doc_id = local_doc_id + 1
                cur_tokens.extend([pad_id] * rem)
                cur_docs.extend([pad_doc_id] * rem)
                _write_block(f_tok, f_doc_handle, runs_writer)
    finally:
        if runs_writer is not None:
            runs_writer.close()
        if f_doc_handle is not None:
            f_doc_handle.close()

    meta: Dict[str, Any] = {
        "split": split,
        "num_blocks": num_blocks,
        "seq_len": seq_len,
        "block_size": block_size,
        "total_tokens": total_real_tokens,
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
        "doc_ids_format": "runs_u32" if compact_doc_ids else "uint16_dense",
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
    _, seq_len = doc_ids.shape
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
        runs_path = self.processed_dir / f"pretrain_{split}_doc_runs.bin"
        idx_path = self.processed_dir / f"pretrain_{split}_doc_idx.bin"

        if not meta_path.exists():
            raise FileNotFoundError(f"Pretrain meta file not found: {meta_path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.num_blocks: int = int(meta["num_blocks"])
        self.seq_len: int = int(meta["seq_len"])
        self.block_size: int = int(meta["block_size"])
        self.pad_token_id: int = int(meta.get("pad_token_id", 0))

        doc_fmt = meta.get("doc_ids_format")
        self._use_runs: bool = (doc_fmt == "runs_u32") or (
            doc_fmt is None
            and not docs_path.exists()
            and runs_path.exists()
            and idx_path.exists()
        )

        if self.num_blocks > 0:
            self.tokens = np.memmap(
                tokens_path,
                dtype=np.uint16,
                mode="r",
                shape=(self.num_blocks, self.block_size),
            )
            if self._use_runs:
                if not idx_path.exists():
                    raise FileNotFoundError(f"Pretrain doc_idx file not found: {idx_path}")
                if not runs_path.exists():
                    raise FileNotFoundError(f"Pretrain doc_runs file not found: {runs_path}")
                self.doc_idx = np.memmap(
                    idx_path,
                    dtype=np.uint64,
                    mode="r",
                    shape=(self.num_blocks + 1,),
                )
                total_runs = int(self.doc_idx[-1])
                if total_runs > 0:
                    self.doc_runs = np.memmap(
                        runs_path,
                        dtype=np.uint32,
                        mode="r",
                        shape=(total_runs, 2),
                    )
                else:
                    self.doc_runs = np.zeros((0, 2), dtype=np.uint32)
                self.doc_ids = None
            else:
                self.doc_ids = np.memmap(
                    docs_path,
                    dtype=np.uint16,
                    mode="r",
                    shape=(self.num_blocks, self.block_size),
                )
                self.doc_idx = None
                self.doc_runs = None
        else:
            self.tokens = np.zeros((0, self.block_size), dtype=np.uint16)
            self.doc_ids = np.zeros((0, self.block_size), dtype=np.uint16)
            self.doc_idx = np.zeros((1,), dtype=np.uint64)
            self.doc_runs = np.zeros((0, 2), dtype=np.uint32)

    def __len__(self) -> int:
        return self.num_blocks

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if idx < 0 or idx >= self.num_blocks:
            raise IndexError(f"Index {idx} out of range for PretrainDataset of size {self.num_blocks}")

        tok_block = torch.from_numpy(np.array(self.tokens[idx], dtype=np.int64))
        if self._use_runs:
            assert self.doc_idx is not None and self.doc_runs is not None
            start = int(self.doc_idx[idx])
            end = int(self.doc_idx[idx + 1])
            seg = np.asarray(self.doc_runs[start:end], dtype=np.int64)
            reconstructed = np.repeat(seg[:, 0], seg[:, 1])
            assert len(reconstructed) == self.block_size, (
                f"Reconstructed doc_block length {len(reconstructed)} != block_size {self.block_size}"
            )
            doc_block = torch.from_numpy(reconstructed)
        else:
            assert self.doc_ids is not None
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


def _open_bucket_list(bucket_dirs: Sequence[Path], split: str) -> Optional[Dataset]:
    datasets: List[Dataset] = []
    for d in bucket_dirs:
        meta_path = d / f"pretrain_{split}_meta.json"
        if not meta_path.exists():
            if split == "val":
                continue
            raise FileNotFoundError(f"Pretrain meta file not found: {meta_path}")
        datasets.append(PretrainDataset(d, split=split))
    if not datasets:
        return None
    if len(datasets) == 1:
        return datasets[0]
    return ConcatDataset(datasets)


def open_pretrain_dataset(
    processed_spec: str | Path | Sequence[str | Path],
    split: str = "train",
) -> Optional[Dataset]:
    """
    Open a single-dir or multi-bucket `PretrainDataset` (wrapped via `ConcatDataset` when >1 bucket).

    Supports:
      (a) a single directory containing `pretrain_{split}_meta.json`;
      (b) a comma/semicolon-separated list of bucket directories (or a Python sequence of paths);
      (c) a `.json` manifest file (`{"buckets": ["bucket_000", ...]}`); or
      (d) a root directory containing `bucket_*/pretrain_{split}_meta.json` (sorted by bucket name).

    Raises `FileNotFoundError` for missing explicit train dir/manifest; returns `None` only when
    `split == "val"` and no validation splits exist.
    """
    if not isinstance(processed_spec, (str, Path)):
        bucket_dirs = [Path(p) for p in processed_spec]
        if not bucket_dirs:
            if split == "val":
                return None
            raise FileNotFoundError("Empty processed_spec sequence for split='train'")
        return _open_bucket_list(bucket_dirs, split=split)

    spec_str = str(processed_spec).strip()
    if "," in spec_str or ";" in spec_str:
        parts = [part.strip() for part in re.split(r"[,;]+", spec_str) if part.strip()]
        if not parts:
            if split == "val":
                return None
            raise FileNotFoundError(f"Empty pretrain dataset specification: {processed_spec!r}")
        return _open_bucket_list([Path(part) for part in parts], split=split)

    spec_path = Path(spec_str)
    if spec_path.suffix.lower() == ".json":
        if not spec_path.exists():
            raise FileNotFoundError(f"Pretrain manifest file not found: {spec_path}")
        manifest = json.loads(spec_path.read_text(encoding="utf-8"))
        raw_buckets = manifest.get("buckets") if isinstance(manifest, dict) else manifest
        if not isinstance(raw_buckets, list) or not raw_buckets:
            raise ValueError(f"Pretrain manifest {spec_path} must contain a non-empty 'buckets' list")
        resolved_dirs: List[Path] = []
        for entry in raw_buckets:
            b_path = Path(str(entry))
            if not b_path.is_absolute():
                rel_to_manifest = spec_path.parent / b_path
                resolved = (
                    rel_to_manifest
                    if rel_to_manifest.exists()
                    else (b_path if b_path.exists() else rel_to_manifest)
                )
            else:
                resolved = b_path
            resolved_dirs.append(resolved)
        return _open_bucket_list(resolved_dirs, split=split)

    single_meta = spec_path / f"pretrain_{split}_meta.json"
    if single_meta.exists():
        return PretrainDataset(spec_path, split=split)

    if spec_path.is_dir():
        bucket_metas = sorted(
            spec_path.glob(f"bucket_*/pretrain_{split}_meta.json"),
            key=lambda p: p.parent.name,
        )
        if bucket_metas:
            datasets: List[Dataset] = [PretrainDataset(m.parent, split=split) for m in bucket_metas]
            return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
        if split == "val":
            return None
    elif split == "val":
        return None

    raise FileNotFoundError(f"Pretrain meta file not found: {single_meta}")


def pretrain_collate_fn(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch], dim=0),
        "labels": torch.stack([b["labels"] for b in batch], dim=0),
        "doc_ids": torch.stack([b["doc_ids"] for b in batch], dim=0),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch], dim=0),
    }
