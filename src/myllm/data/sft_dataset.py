from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from myllm.config import DataConfig
from myllm.data.cleaners import (
    Deduplicator,
    FilterStats,
    balance_bilingual_lists,
    clean_text,
    compute_text_hash64,
    detect_language,
    is_clean_conversation,
    is_val_split,
)
from myllm.data.identity import build_loopmind_identity_conversations
from myllm.data.pretrain_pack import PretrainDataset
from myllm.data.tokenizer import BilingualTokenizer


def _normalize_role(raw_role: str) -> Optional[str]:
    r = raw_role.strip().lower()
    if r in ("system",):
        return "system"
    if r in ("human", "user", "prompter"):
        return "user"
    if r in ("gpt", "assistant", "bot", "model"):
        return "assistant"
    return None


def _parse_infinity_conversations(raw_conv) -> List[Dict[str, str]]:
    if isinstance(raw_conv, str):
        try:
            raw_conv = json.loads(raw_conv)
        except json.JSONDecodeError:
            return []
    if not isinstance(raw_conv, list):
        return []
    msgs: List[Dict[str, str]] = []
    for turn in raw_conv:
        if not isinstance(turn, dict):
            continue
        role_raw = turn.get("from") or turn.get("role") or ""
        role = _normalize_role(str(role_raw))
        if role is None:
            continue
        content = clean_text(str(turn.get("value") or turn.get("content") or ""))
        if not content:
            continue
        msgs.append({"role": role, "content": content})
    return msgs


def _has_valid_user_and_assistant(msgs: Sequence[Dict[str, str]]) -> bool:
    has_user = any(m["role"] == "user" and m["content"] for m in msgs)
    has_asst = any(m["role"] == "assistant" and m["content"] for m in msgs)
    return has_user and has_asst


def _load_alpaca_csv(path: Path) -> List[List[Dict[str, str]]]:
    records: List[List[Dict[str, str]]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            instr = clean_text(str(row.get("instruction") or ""))
            inp = clean_text(str(row.get("input") or ""))
            out = clean_text(str(row.get("output") or ""))
            if not instr or not out:
                continue
            user_text = f"{instr}\n\n{inp}" if inp else instr
            records.append(
                [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": out},
                ]
            )
    return records


def _load_infinity_parquet(
    path: Path,
    max_samples: int = 60000,
    cjk_ratio_threshold: float = 0.15,
    zh_ratio: float = 0.85,
) -> List[List[Dict[str, str]]]:
    if not path.exists():
        return []
    zh_list: List[List[Dict[str, str]]] = []
    en_list: List[List[Dict[str, str]]] = []
    zh_cap = max(1, int(round(max_samples * zh_ratio)))
    en_cap = max(1, max_samples - zh_cap)

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2048):
        d = batch.to_pydict()
        convs = d.get("conversations") or []
        langs = d.get("langdetect") or [None] * len(convs)
        for raw_conv, lang_tag in zip(convs, langs):
            msgs = _parse_infinity_conversations(raw_conv)
            if not _has_valid_user_and_assistant(msgs):
                continue
            joined = " ".join(m["content"] for m in msgs)
            lang = None
            if isinstance(lang_tag, str):
                lt = lang_tag.lower()
                if lt.startswith("zh"):
                    lang = "zh"
                elif lt.startswith("en"):
                    lang = "en"
            if lang is None:
                lang = detect_language(joined, cjk_ratio_threshold=cjk_ratio_threshold)
            if lang == "zh" and len(zh_list) < zh_cap:
                zh_list.append(msgs)
            elif lang == "en" and len(en_list) < en_cap:
                en_list.append(msgs)
            if len(zh_list) >= zh_cap and len(en_list) >= en_cap:
                break
        if len(zh_list) >= zh_cap and len(en_list) >= en_cap:
            break

    return balance_bilingual_lists(zh_list, en_list, zh_ratio=zh_ratio)


def tokenize_sft_messages(
    messages: Sequence[Dict[str, str]],
    tokenizer: BilingualTokenizer,
    max_seq_len: int = 1024,
) -> Optional[Dict[str, List[int]]]:
    """Tokenize ChatML messages into causal-shifted `(input_ids, labels)` with strict assistant-only loss."""
    tok_ids, tok_labels = tokenizer.encode_chat_with_mask(
        messages,
        max_tokens=max_seq_len + 1,
    )
    if len(tok_ids) < 2:
        return None
    input_ids = tok_ids[:-1]
    labels = tok_labels[1:]
    if not any(lbl != -100 for lbl in labels):
        return None
    return {"input_ids": input_ids, "labels": labels}


def prepare_sft_corpus(
    cfg: DataConfig,
    tokenizer: BilingualTokenizer,
    extra_conversations: Optional[Iterable[List[Dict[str, str]]]] = None,
) -> Dict[str, object]:
    """Process clean SFT datasets + optional LoopMind self-identity set into `sft_{train,val}.jsonl`."""
    raw_root = Path(cfg.raw_dir)
    out_dir = Path(cfg.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    zh_convs: List[List[Dict[str, str]]] = []
    en_convs: List[List[Dict[str, str]]] = []

    alpaca_zh = _load_alpaca_csv(raw_root / "sft/alpaca_zh/train.csv")
    alpaca_en = _load_alpaca_csv(raw_root / "sft/alpaca_en/train.csv")
    inf_convs = _load_infinity_parquet(
        raw_root / "sft/infinity_instruct/train-00000-of-00007.parquet",
        max_samples=cfg.infinity_instruct_max_samples,
        cjk_ratio_threshold=cfg.cjk_ratio_threshold,
        zh_ratio=cfg.zh_en_balance_ratio,
    )

    all_raw = alpaca_zh + alpaca_en + inf_convs
    if extra_conversations is not None:
        all_raw.extend(extra_conversations)

    dedup = Deduplicator()
    filter_stats = FilterStats()
    for msgs in all_raw:
        if not _has_valid_user_and_assistant(msgs):
            continue
        if cfg.filter_identity_and_refusals and not is_clean_conversation(
            msgs,
            filter_identity=True,
            filter_refusal=True,
            max_repetition_ratio=cfg.max_repetition_ratio,
            stats=filter_stats,
        ):
            continue
        key = "\n".join(f"{m['role']}:{m['content']}" for m in msgs)
        if dedup.add_if_new(key) is None:
            filter_stats.dropped_exact_dup += 1
            continue
        lang = detect_language(key, cjk_ratio_threshold=cfg.cjk_ratio_threshold)
        filter_stats.kept += 1
        if lang == "zh":
            filter_stats.kept_zh += 1
            zh_convs.append(msgs)
        else:
            filter_stats.kept_en += 1
            en_convs.append(msgs)

    balanced = balance_bilingual_lists(zh_convs, en_convs, zh_ratio=cfg.zh_en_balance_ratio)

    identity_convs: List[List[Dict[str, str]]] = []
    if cfg.include_loopmind_identity:
        identity_convs = build_loopmind_identity_conversations(
            brand_en=cfg.model_brand_name,
            brand_zh=cfg.model_brand_zh,
            repeat=cfg.identity_repeat_count,
        )

    train_path = out_dir / "sft_train.jsonl"
    val_path = out_dir / "sft_val.jsonl"

    n_train = 0
    n_val = 0
    n_dropped = 0
    with train_path.open("w", encoding="utf-8") as f_tr, val_path.open("w", encoding="utf-8") as f_va:
        for msgs in balanced:
            sample = tokenize_sft_messages(
                msgs,
                tokenizer=tokenizer,
                max_seq_len=cfg.sft_max_seq_len,
            )
            if sample is None:
                n_dropped += 1
                continue
            key = "\n".join(f"{m['role']}:{m['content']}" for m in msgs)
            digest = compute_text_hash64(key)
            line = json.dumps(sample, separators=(",", ":")) + "\n"
            if is_val_split(digest, val_ratio=cfg.val_ratio):
                f_va.write(line)
                n_val += 1
            else:
                f_tr.write(line)
                n_train += 1

        # Inject curated LoopMind identity & greeting dialogues cleanly into train split
        for msgs in identity_convs:
            sample = tokenize_sft_messages(
                msgs,
                tokenizer=tokenizer,
                max_seq_len=cfg.sft_max_seq_len,
            )
            if sample is None:
                continue
            f_tr.write(json.dumps(sample, separators=(",", ":")) + "\n")
            n_train += 1

    return {
        "train": n_train,
        "val": n_val,
        "dropped": n_dropped,
        "identity_injected": len(identity_convs),
        "filter_stats": filter_stats.to_dict(),
    }


class SFTDataset(Dataset):
    """
    Deterministic index-accessible SFT dataset yielding `(input_ids, labels, doc_ids, attention_mask)`.
    Supports loading from JSONL (`{"input_ids": ..., "labels": ...}` or `{"messages": ...}`)
    or in-memory records for testing.
    """

    def __init__(
        self,
        data_source: str | Path | Sequence[Dict],
        max_seq_len: int = 1024,
        pad_token_id: int = 0,
        pad_to_max_len: bool = True,
        tokenizer: Optional[BilingualTokenizer] = None,
    ) -> None:
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.pad_to_max_len = pad_to_max_len
        self.samples: List[Dict[str, List[int]]] = []

        if isinstance(data_source, (str, Path)):
            path = Path(data_source)
            if not path.exists():
                raise FileNotFoundError(f"SFT dataset file not found: {path}")
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    self._add_record(json.loads(line), tokenizer)
        else:
            for rec in data_source:
                self._add_record(rec, tokenizer)

    def _add_record(
        self,
        rec: Dict,
        tokenizer: Optional[BilingualTokenizer],
    ) -> None:
        if "input_ids" in rec and "labels" in rec:
            inp = list(rec["input_ids"])[: self.max_seq_len]
            lbl = list(rec["labels"])[: self.max_seq_len]
            if inp and any(x != -100 for x in lbl):
                self.samples.append({"input_ids": inp, "labels": lbl})
        elif "messages" in rec:
            if tokenizer is None:
                raise ValueError("tokenizer is required when SFTDataset receives raw messages")
            tok = tokenize_sft_messages(
                rec["messages"],
                tokenizer=tokenizer,
                max_seq_len=self.max_seq_len,
            )
            if tok is not None:
                self.samples.append(tok)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if idx < 0 or idx >= len(self.samples):
            raise IndexError(f"Index {idx} out of range for SFTDataset of size {len(self.samples)}")
        item = self.samples[idx]
        inp = item["input_ids"]
        lbl = item["labels"]
        seq_len = len(inp)

        if self.pad_to_max_len and seq_len < self.max_seq_len:
            pad_n = self.max_seq_len - seq_len
            input_ids = torch.tensor(inp + [self.pad_token_id] * pad_n, dtype=torch.long)
            labels = torch.tensor(lbl + [-100] * pad_n, dtype=torch.long)
            attention_mask = torch.tensor([1] * seq_len + [0] * pad_n, dtype=torch.long)
            doc_ids = torch.zeros(self.max_seq_len, dtype=torch.long)
        else:
            input_ids = torch.tensor(inp, dtype=torch.long)
            labels = torch.tensor(lbl, dtype=torch.long)
            attention_mask = torch.ones(seq_len, dtype=torch.long)
            doc_ids = torch.zeros(seq_len, dtype=torch.long)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "doc_ids": doc_ids,
            "attention_mask": attention_mask,
        }


class SFTReplayDataset(Dataset):
    """
    Deterministic replay-mixing dataset combining `SFTDataset` with ~`replay_ratio` `PretrainDataset`.
    Uses deterministic Bresenham-style interleaving so `__len__` and `__getitem__(idx)` are
    exact functions of `idx` (safe for `num_workers=0` and exact `dataset_cursor` resume).
    """

    def __init__(
        self,
        sft_dataset: SFTDataset,
        pretrain_dataset: Optional[Dataset] = None,
        replay_ratio: float = 0.10,
        max_seq_len: Optional[int] = None,
    ) -> None:
        self.sft_dataset = sft_dataset
        self.pretrain_dataset = pretrain_dataset
        self.replay_ratio = float(replay_ratio)
        if not 0.0 <= self.replay_ratio < 1.0:
            raise ValueError(f"replay_ratio must be in [0.0, 1.0), got {replay_ratio}")
        if max_seq_len is None:
            ds_max = getattr(sft_dataset, "max_seq_len", None)
            self.max_seq_len: Optional[int] = (
                int(ds_max) if ds_max is not None and int(ds_max) > 0 else None
            )
        else:
            self.max_seq_len = int(max_seq_len) if int(max_seq_len) > 0 else None

        self._scale = 1000
        self._p = int(round(self.replay_ratio * self._scale))
        n_sft = len(self.sft_dataset)

        if self.pretrain_dataset is None or len(self.pretrain_dataset) == 0 or self._p == 0:
            self._p = 0
            self._total_len = n_sft
        else:
            sft_per_scale = self._scale - self._p
            self._total_len = int(math.ceil(n_sft * self._scale / sft_per_scale)) if n_sft > 0 else 0

    def is_pretrain_index(self, idx: int) -> bool:
        if self._p == 0 or self.pretrain_dataset is None or len(self.pretrain_dataset) == 0:
            return False
        cur = ((idx + 1) * self._p) // self._scale
        prev = (idx * self._p) // self._scale
        return cur > prev

    def __len__(self) -> int:
        return self._total_len

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if idx < 0 or idx >= self._total_len:
            raise IndexError(f"Index {idx} out of range for SFTReplayDataset of size {self._total_len}")
        if self.is_pretrain_index(idx):
            assert self.pretrain_dataset is not None
            pre_idx = ((idx * self._p) // self._scale) % len(self.pretrain_dataset)
            item = self.pretrain_dataset[pre_idx]
            if self.max_seq_len is not None and self.max_seq_len > 0:
                trimmed: Dict[str, Any] = {}
                for k, v in item.items():
                    if isinstance(v, torch.Tensor) and v.ndim == 1 and v.shape[0] > self.max_seq_len:
                        trimmed[k] = v[: self.max_seq_len]
                    else:
                        trimmed[k] = v
                return trimmed
            return item
        prev_pre = (idx * self._p) // self._scale
        sft_idx = (idx - prev_pre) % len(self.sft_dataset)
        return self.sft_dataset[sft_idx]


def sft_collate_fn(
    batch: Sequence[Dict[str, torch.Tensor]],
    pad_token_id: int = 0,
) -> Dict[str, torch.Tensor]:
    max_len = max(item["input_ids"].shape[0] for item in batch)
    bsz = len(batch)

    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    doc_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

    for i, item in enumerate(batch):
        length = item["input_ids"].shape[0]
        input_ids[i, :length] = item["input_ids"]
        labels[i, :length] = item["labels"]
        doc_ids[i, :length] = item["doc_ids"]
        attention_mask[i, :length] = item["attention_mask"]

    return {
        "input_ids": input_ids,
        "labels": labels,
        "doc_ids": doc_ids,
        "attention_mask": attention_mask,
    }
