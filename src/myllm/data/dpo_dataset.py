from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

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
from myllm.data.identity import build_loopmind_identity_dpo_pairs
from myllm.data.tokenizer import BilingualTokenizer


def _extract_text_field(val) -> str:
    if isinstance(val, dict):
        return clean_text(str(val.get("text") or val.get("content") or ""))
    if val is None:
        return ""
    return clean_text(str(val))


def _load_hh_rlhf_cn_file(path: Path) -> List[Tuple[List[Dict[str, str]], str, str]]:
    pairs: List[Tuple[List[Dict[str, str]], str, str]] = []
    if not path.exists():
        return pairs
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            raw_ctx = rec.get("context") or []
            context_msgs: List[Dict[str, str]] = []
            if isinstance(raw_ctx, list):
                for turn in raw_ctx:
                    if not isinstance(turn, dict):
                        continue
                    raw_role = str(turn.get("role") or turn.get("from") or "").lower().strip()
                    role = "user" if raw_role in ("human", "user") else (
                        "assistant" if raw_role in ("assistant", "gpt") else (
                            "system" if raw_role == "system" else None
                        )
                    )
                    if role is None:
                        continue
                    txt = _extract_text_field(turn.get("text") or turn.get("content"))
                    if txt:
                        context_msgs.append({"role": role, "content": txt})
            elif isinstance(raw_ctx, str):
                txt = clean_text(raw_ctx)
                if txt:
                    context_msgs.append({"role": "user", "content": txt})

            chosen = _extract_text_field(rec.get("chosen"))
            rejected = _extract_text_field(rec.get("rejected"))
            if not context_msgs or not chosen or not rejected or chosen == rejected:
                continue
            if not any(m["role"] == "user" for m in context_msgs):
                continue
            pairs.append((context_msgs, chosen, rejected))
    return pairs


def _load_orca_dpo_file(path: Path) -> List[Tuple[List[Dict[str, str]], str, str]]:
    pairs: List[Tuple[List[Dict[str, str]], str, str]] = []
    if not path.exists():
        return pairs
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            sys_txt = clean_text(str(rec.get("system") or ""))
            question = clean_text(str(rec.get("question") or rec.get("prompt") or ""))
            chosen = _extract_text_field(rec.get("chosen"))
            rejected = _extract_text_field(rec.get("rejected"))

            if not question or not chosen or not rejected or chosen == rejected:
                continue

            ctx: List[Dict[str, str]] = []
            if sys_txt:
                ctx.append({"role": "system", "content": sys_txt})
            ctx.append({"role": "user", "content": question})
            pairs.append((ctx, chosen, rejected))
    return pairs


def _load_infinity_preference_file(path: Path) -> List[Tuple[List[Dict[str, str]], str, str]]:
    """Load `BAAI/Infinity-Preference` parquet (`chosen`/`rejected` OpenAI-style message lists)."""
    pairs: List[Tuple[List[Dict[str, str]], str, str]] = []
    if not path.exists():
        return pairs
    pf = pq.ParquetFile(path)
    for rb in pf.iter_batches(batch_size=2048):
        for rec in rb.to_pylist():
            raw_c = rec.get("chosen")
            raw_r = rec.get("rejected")
            if not isinstance(raw_c, list) or not isinstance(raw_r, list) or len(raw_c) < 2 or len(raw_r) < 2:
                continue

            def _norm_role(r: object) -> Optional[str]:
                s = str(r or "").lower().strip()
                if s in ("human", "user"):
                    return "user"
                if s in ("assistant", "gpt"):
                    return "assistant"
                if s == "system":
                    return "system"
                return None

            c_last = raw_c[-1]
            r_last = raw_r[-1]
            if not isinstance(c_last, dict) or not isinstance(r_last, dict):
                continue
            if _norm_role(c_last.get("role")) != "assistant" or _norm_role(r_last.get("role")) != "assistant":
                continue

            chosen = _extract_text_field(c_last.get("content"))
            rejected = _extract_text_field(r_last.get("content"))
            if not chosen or not rejected or chosen == rejected:
                continue

            ctx: List[Dict[str, str]] = []
            for turn in raw_c[:-1]:
                if not isinstance(turn, dict):
                    continue
                role = _norm_role(turn.get("role"))
                txt = _extract_text_field(turn.get("content"))
                if role and txt:
                    ctx.append({"role": role, "content": txt})
            if not ctx or not any(m["role"] == "user" for m in ctx):
                prompt_fb = clean_text(str(rec.get("prompt") or ""))
                if not prompt_fb:
                    continue
                ctx = [{"role": "user", "content": prompt_fb}]
            pairs.append((ctx, chosen, rejected))
    return pairs


def _load_zhihu_rlhf_file(path: Path) -> List[Tuple[List[Dict[str, str]], str, str]]:
    """Load `AI-ModelScope/zhihu_rlhf_3k` TSV (`prompt`, `chosen`, `rejected`)."""
    pairs: List[Tuple[List[Dict[str, str]], str, str]] = []
    if not path.exists():
        return pairs
    csv.field_size_limit(10 * 1024 * 1024)
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for rec in reader:
            prompt = clean_text(str(rec.get("prompt") or ""))
            chosen = _extract_text_field(rec.get("chosen"))
            rejected = _extract_text_field(rec.get("rejected"))
            if not prompt or not chosen or not rejected or chosen == rejected:
                continue
            pairs.append(([{"role": "user", "content": prompt}], chosen, rejected))
    return pairs


def _encode_final_assistant_only(
    context_msgs: Sequence[Dict[str, str]],
    response_text: str,
    tokenizer: BilingualTokenizer,
    max_seq_len: int,
) -> Optional[Tuple[List[int], List[int]]]:
    """
    Encode `context_msgs` (all masked to -100) + final `assistant` response (unmasked),
    returning causal-shifted `(input_ids, labels)`.
    """
    # Preserve exact role header in context by tokenizing context headers cleanly
    all_ids: List[int] = []
    all_labels: List[int] = []
    nl_ids = tokenizer.tokenizer.encode("\n", add_special_tokens=False).ids

    for msg in context_msgs:
        role = msg["role"].strip()
        content = msg.get("content", "")
        header_ids = tokenizer.tokenizer.encode(
            f"<|im_start|>{role}\n", add_special_tokens=True
        ).ids
        content_ids = (
            tokenizer.tokenizer.encode(content, add_special_tokens=True).ids
            if content
            else []
        )
        seg_ids = header_ids + content_ids + [tokenizer.im_end_token_id] + nl_ids
        all_ids.extend(seg_ids)
        all_labels.extend([-100] * len(seg_ids))

    # Final assistant turn
    asst_header_ids = tokenizer.tokenizer.encode(
        "<|im_start|>assistant\n", add_special_tokens=True
    ).ids
    asst_content_ids = (
        tokenizer.tokenizer.encode(response_text, add_special_tokens=True).ids
        if response_text
        else []
    )
    asst_body_ids = asst_content_ids + [tokenizer.im_end_token_id]

    all_ids.extend(asst_header_ids)
    all_labels.extend([-100] * len(asst_header_ids))
    all_ids.extend(asst_body_ids)
    all_labels.extend(asst_body_ids)
    if nl_ids:
        all_ids.extend(nl_ids)
        all_labels.extend([-100] * len(nl_ids))

    max_tokens = max_seq_len + 1
    if len(all_ids) > max_tokens:
        all_ids = all_ids[:max_tokens]
        all_labels = all_labels[:max_tokens]

    if len(all_ids) < 2:
        return None
    input_ids = all_ids[:-1]
    labels = all_labels[1:]
    if not any(lbl != -100 for lbl in labels):
        return None
    return input_ids, labels


def tokenize_dpo_pair(
    context_msgs: Sequence[Dict[str, str]],
    chosen: str,
    rejected: str,
    tokenizer: BilingualTokenizer,
    max_seq_len: int = 1024,
) -> Optional[Dict[str, List[int]]]:
    c_enc = _encode_final_assistant_only(context_msgs, chosen, tokenizer, max_seq_len)
    r_enc = _encode_final_assistant_only(context_msgs, rejected, tokenizer, max_seq_len)
    if c_enc is None or r_enc is None:
        return None
    return {
        "chosen_input_ids": c_enc[0],
        "chosen_labels": c_enc[1],
        "rejected_input_ids": r_enc[0],
        "rejected_labels": r_enc[1],
    }


def prepare_dpo_corpus(
    cfg: DataConfig,
    tokenizer: BilingualTokenizer,
    extra_pairs: Optional[Iterable[Tuple[List[Dict[str, str]], str, str]]] = None,
) -> Dict[str, int]:
    """Process HH-RLHF-CN + Orca DPO pairs into `data/processed/dpo_{train,val}.jsonl`."""
    raw_root = Path(cfg.raw_dir)
    out_dir = Path(cfg.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_pairs: List[Tuple[List[Dict[str, str]], str, str]] = []
    if cfg.include_infinity_preference:
        all_pairs.extend(
            _load_infinity_preference_file(raw_root / "dpo/infinity_preference/train-00000-of-00001.parquet")
        )
    if cfg.include_zhihu_rlhf:
        all_pairs.extend(_load_zhihu_rlhf_file(raw_root / "dpo/zhihu_rlhf_3k/zhihu_3k_rlfh.tsv"))
    if cfg.include_hh_rlhf_cn:
        for fname in (
            "helpful_base_cn_train.jsonl",
            "helpful_base_en_train.jsonl",
            "harmless_base_cn_train.jsonl",
            "harmless_base_en_train.jsonl",
        ):
            all_pairs.extend(_load_hh_rlhf_cn_file(raw_root / "dpo/hh_rlhf_cn" / fname))

    all_pairs.extend(_load_orca_dpo_file(raw_root / "dpo/orca_dpo_pairs/orca_rlhf.jsonl"))
    if extra_pairs is not None:
        all_pairs.extend(extra_pairs)

    dedup = Deduplicator()
    filter_stats = FilterStats()
    zh_pairs: List[Tuple[List[Dict[str, str]], str, str]] = []
    en_pairs: List[Tuple[List[Dict[str, str]], str, str]] = []

    for ctx, chosen, rejected in all_pairs:
        if not ctx or not chosen or not rejected or chosen == rejected:
            continue
        if cfg.filter_identity_and_refusals and not is_clean_conversation(
            [{"role": "assistant", "content": chosen}],
            filter_identity=True,
            filter_refusal=True,
            max_repetition_ratio=cfg.max_repetition_ratio,
            stats=filter_stats,
        ):
            continue
        key = "\n".join(f"{m['role']}:{m['content']}" for m in ctx) + f"\n+{chosen}\n-{rejected}"
        if dedup.add_if_new(key) is None:
            filter_stats.dropped_exact_dup += 1
            continue
        lang = detect_language(key, cjk_ratio_threshold=cfg.cjk_ratio_threshold)
        filter_stats.kept += 1
        if lang == "zh":
            filter_stats.kept_zh += 1
            zh_pairs.append((ctx, chosen, rejected))
        else:
            filter_stats.kept_en += 1
            en_pairs.append((ctx, chosen, rejected))

    balanced = balance_bilingual_lists(zh_pairs, en_pairs, zh_ratio=cfg.zh_en_balance_ratio)
    identity_pairs = (
        build_loopmind_identity_dpo_pairs(
            brand_en=cfg.model_brand_name,
            brand_zh=cfg.model_brand_zh,
            repeat=max(1, cfg.identity_repeat_count),
        )
        if cfg.include_loopmind_identity
        else []
    )

    train_path = out_dir / "dpo_train.jsonl"
    val_path = out_dir / "dpo_val.jsonl"

    n_train = 0
    n_val = 0
    n_dropped = 0
    with train_path.open("w", encoding="utf-8") as f_tr, val_path.open("w", encoding="utf-8") as f_va:
        for ctx, chosen, rejected in balanced:
            sample = tokenize_dpo_pair(
                ctx,
                chosen=chosen,
                rejected=rejected,
                tokenizer=tokenizer,
                max_seq_len=cfg.dpo_max_seq_len,
            )
            if sample is None:
                n_dropped += 1
                continue
            key = "\n".join(f"{m['role']}:{m['content']}" for m in ctx) + f"\n+{chosen}\n-{rejected}"
            digest = compute_text_hash64(key)
            line = json.dumps(sample, separators=(",", ":")) + "\n"
            if is_val_split(digest, val_ratio=cfg.val_ratio):
                f_va.write(line)
                n_val += 1
            else:
                f_tr.write(line)
                n_train += 1
        # Keep LoopMind identity preference anchors strictly in train split (mirrors SFT)
        for ctx, chosen, rejected in identity_pairs:
            sample = tokenize_dpo_pair(
                ctx,
                chosen=chosen,
                rejected=rejected,
                tokenizer=tokenizer,
                max_seq_len=cfg.dpo_max_seq_len,
            )
            if sample is not None:
                f_tr.write(json.dumps(sample, separators=(",", ":")) + "\n")
                n_train += 1

    return {
        "train": n_train,
        "val": n_val,
        "dropped": n_dropped,
        "filter_stats": filter_stats.to_dict(),
    }


class DPODataset(Dataset):
    """DPO preference dataset yielding `(chosen_input_ids, chosen_labels, rejected_input_ids, rejected_labels)`."""

    def __init__(
        self,
        data_source: str | Path | Sequence[Dict],
        max_seq_len: int = 1024,
        tokenizer: Optional[BilingualTokenizer] = None,
    ) -> None:
        self.max_seq_len = max_seq_len
        self.samples: List[Dict[str, List[int]]] = []

        if isinstance(data_source, (str, Path)):
            path = Path(data_source)
            if not path.exists():
                raise FileNotFoundError(f"DPO dataset file not found: {path}")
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
        if all(
            k in rec
            for k in (
                "chosen_input_ids",
                "chosen_labels",
                "rejected_input_ids",
                "rejected_labels",
            )
        ):
            c_in = list(rec["chosen_input_ids"])[: self.max_seq_len]
            c_lb = list(rec["chosen_labels"])[: self.max_seq_len]
            r_in = list(rec["rejected_input_ids"])[: self.max_seq_len]
            r_lb = list(rec["rejected_labels"])[: self.max_seq_len]
            if (
                c_in
                and r_in
                and any(x != -100 for x in c_lb)
                and any(x != -100 for x in r_lb)
            ):
                self.samples.append(
                    {
                        "chosen_input_ids": c_in,
                        "chosen_labels": c_lb,
                        "rejected_input_ids": r_in,
                        "rejected_labels": r_lb,
                    }
                )
        elif "context" in rec or "question" in rec or "prompt" in rec:
            if tokenizer is None:
                raise ValueError("tokenizer is required when DPODataset receives raw text pairs")
            raw_msgs = (
                rec["context"]
                if isinstance(rec.get("context"), list)
                else (rec["prompt"] if isinstance(rec.get("prompt"), list) else None)
            )
            ctx: List[Dict[str, str]] = []
            if raw_msgs is not None:
                for turn in raw_msgs:
                    if not isinstance(turn, dict):
                        continue
                    raw_role = str(turn.get("role") or turn.get("from") or "user").strip().lower()
                    content = str(
                        turn.get("content")
                        if turn.get("content") is not None
                        else (turn.get("text") if turn.get("text") is not None else (turn.get("value") or ""))
                    )
                    if raw_role in ("tool", "observation"):
                        role = "user"
                        if "<tool_response>" not in content:
                            content = f"<tool_response>\n{content}\n</tool_response>"
                    elif raw_role in ("human", "prompter", "user"):
                        role = "user"
                    elif raw_role in ("gpt", "bot", "model", "assistant"):
                        role = "assistant"
                    elif raw_role in ("system", "developer"):
                        role = "system"
                    else:
                        role = raw_role or "user"
                    ctx.append({"role": role, "content": content})
                if rec.get("system") and not any(m["role"] == "system" for m in ctx):
                    ctx.insert(0, {"role": "system", "content": str(rec["system"])})
            else:
                if rec.get("system"):
                    ctx.append({"role": "system", "content": str(rec["system"])})
                prompt_text = str(rec.get("question") or rec.get("prompt") or "")
                ctx.append({"role": "user", "content": prompt_text})
            tok = tokenize_dpo_pair(
                ctx,
                chosen=str(rec["chosen"]),
                rejected=str(rec["rejected"]),
                tokenizer=tokenizer,
                max_seq_len=self.max_seq_len,
            )
            if tok is not None:
                self.samples.append(tok)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if idx < 0 or idx >= len(self.samples):
            raise IndexError(f"Index {idx} out of range for DPODataset of size {len(self.samples)}")
        item = self.samples[idx]
        c_in = torch.tensor(item["chosen_input_ids"], dtype=torch.long)
        c_lb = torch.tensor(item["chosen_labels"], dtype=torch.long)
        r_in = torch.tensor(item["rejected_input_ids"], dtype=torch.long)
        r_lb = torch.tensor(item["rejected_labels"], dtype=torch.long)
        return {
            "chosen_input_ids": c_in,
            "chosen_labels": c_lb,
            "chosen_attention_mask": torch.ones_like(c_in),
            "rejected_input_ids": r_in,
            "rejected_labels": r_lb,
            "rejected_attention_mask": torch.ones_like(r_in),
        }


def dpo_collate_fn(
    batch: Sequence[Dict[str, torch.Tensor]],
    pad_token_id: int = 0,
) -> Dict[str, torch.Tensor]:
    bsz = len(batch)
    max_c = max(item["chosen_input_ids"].shape[0] for item in batch)
    max_r = max(item["rejected_input_ids"].shape[0] for item in batch)

    chosen_input_ids = torch.full((bsz, max_c), pad_token_id, dtype=torch.long)
    chosen_labels = torch.full((bsz, max_c), -100, dtype=torch.long)
    chosen_attention_mask = torch.zeros((bsz, max_c), dtype=torch.long)

    rejected_input_ids = torch.full((bsz, max_r), pad_token_id, dtype=torch.long)
    rejected_labels = torch.full((bsz, max_r), -100, dtype=torch.long)
    rejected_attention_mask = torch.zeros((bsz, max_r), dtype=torch.long)

    for i, item in enumerate(batch):
        lc = item["chosen_input_ids"].shape[0]
        lr = item["rejected_input_ids"].shape[0]
        chosen_input_ids[i, :lc] = item["chosen_input_ids"]
        chosen_labels[i, :lc] = item["chosen_labels"]
        chosen_attention_mask[i, :lc] = item["chosen_attention_mask"]

        rejected_input_ids[i, :lr] = item["rejected_input_ids"]
        rejected_labels[i, :lr] = item["rejected_labels"]
        rejected_attention_mask[i, :lr] = item["rejected_attention_mask"]

    return {
        "chosen_input_ids": chosen_input_ids,
        "chosen_labels": chosen_labels,
        "chosen_attention_mask": chosen_attention_mask,
        "rejected_input_ids": rejected_input_ids,
        "rejected_labels": rejected_labels,
        "rejected_attention_mask": rejected_attention_mask,
    }
