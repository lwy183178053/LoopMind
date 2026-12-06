from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer


SPECIAL_TOKENS: List[str] = [
    "<|pad|>",       # 0
    "<|bos|>",       # 1
    "<|eos|>",       # 2
    "<|im_start|>",  # 3
    "<|im_end|>",    # 4
    "<|unk|>",       # 5
    "<think>",       # 6
    "</think>",      # 7
]

# 64 Future-Proof Atomic Special Tokens (appended at IDs 32768..32831 -> vocab_size=32832, 64-aligned)
RESERVED_SPECIAL_TOKENS: List[str] = [
    # Tool / Function Calling & Agent (8)
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<|tool_list_start|>",
    "<|tool_list_end|>",
    "<|agent_plan|>",
    "<|/agent_plan|>",
    # Multimodal: Image / Video / Bounding Box / Audio (10)
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|audio_start|>",
    "<|audio_end|>",
    # Audio pad + Search + Code FIM (10)
    "<|audio_pad|>",
    "<|search_start|>",
    "<|search_end|>",
    "<|search_result|>",
    "<|/search_result|>",
    "<|code_start|>",
    "<|code_end|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    # Document / Citation separators (4)
    "<|file_sep|>",
    "<|doc_sep|>",
    "<|cite_start|>",
    "<|cite_end|>",
    # 32 Generic Future Reserved Slots
    *[f"<|reserved_{i}|>" for i in range(32)],
]

PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
IM_START_TOKEN_ID = 3
IM_END_TOKEN_ID = 4
UNK_TOKEN_ID = 5
THINK_START_TOKEN_ID = 6
THINK_END_TOKEN_ID = 7


class BilingualTokenizer:
    """Wrapper around HuggingFace `tokenizers.Tokenizer` with fixed IDs 0..7 and segment-wise ChatML."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer
        self._verify_special_tokens()

    def _verify_special_tokens(self) -> None:
        for expected_id, tok in enumerate(SPECIAL_TOKENS):
            actual_id = self.tokenizer.token_to_id(tok)
            if actual_id != expected_id:
                raise ValueError(
                    f"Special token {tok!r} expected ID {expected_id}, got {actual_id}"
                )

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    @property
    def pad_token_id(self) -> int:
        return PAD_TOKEN_ID

    @property
    def bos_token_id(self) -> int:
        return BOS_TOKEN_ID

    @property
    def eos_token_id(self) -> int:
        return EOS_TOKEN_ID

    @property
    def im_start_token_id(self) -> int:
        return IM_START_TOKEN_ID

    @property
    def im_end_token_id(self) -> int:
        return IM_END_TOKEN_ID

    @property
    def unk_token_id(self) -> int:
        return UNK_TOKEN_ID

    @property
    def think_start_token_id(self) -> int:
        return THINK_START_TOKEN_ID

    @property
    def think_end_token_id(self) -> int:
        return THINK_END_TOKEN_ID

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        add_special_tokens: bool = True,
    ) -> List[int]:
        enc = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        ids = list(enc.ids)
        if add_bos:
            ids = [self.bos_token_id] + ids
        if add_eos:
            ids = ids + [self.eos_token_id]
        return ids

    def decode(
        self,
        ids: Sequence[int],
        skip_special_tokens: bool = True,
    ) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def apply_chat_template(
        self,
        messages: Sequence[Dict[str, str]],
        add_generation_prompt: bool = False,
    ) -> str:
        parts: List[str] = []
        for msg in messages:
            role = msg["role"].strip()
            content = msg.get("content", "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def encode_chat_with_mask(
        self,
        messages: Sequence[Dict[str, str]],
        max_tokens: Optional[int] = None,
    ) -> Tuple[List[int], List[int]]:
        """
        Segment-wise ChatML tokenization returning `(token_ids, token_labels)` of equal length.

        Each role header (`<|im_start|>{role}\\n`), content+terminator (`{content}<|im_end|>`),
        and trailing newline (`\\n`) is encoded independently so ByteLevel BPE never merges
        `\\n` with the first token of `{content}` across the assistant loss-mask boundary.

        Non-assistant tokens (including `<|im_start|>assistant\\n` and turn-separating `\\n`)
        have label `-100`. Only assistant content tokens and their terminating `<|im_end|>`
        token carry non-`-100` labels.
        """
        all_ids: List[int] = []
        all_labels: List[int] = []

        nl_ids = self.tokenizer.encode("\n", add_special_tokens=False).ids

        for msg in messages:
            role = msg["role"].strip()
            content = msg.get("content", "")

            header_str = f"<|im_start|>{role}\n"
            header_ids = self.tokenizer.encode(
                header_str, add_special_tokens=True
            ).ids

            # Encode content independently from header & terminator
            content_ids = (
                self.tokenizer.encode(content, add_special_tokens=True).ids
                if content
                else []
            )
            body_ids = content_ids + [self.im_end_token_id]

            all_ids.extend(header_ids)
            all_labels.extend([-100] * len(header_ids))

            all_ids.extend(body_ids)
            if role == "assistant":
                all_labels.extend(body_ids)
            else:
                all_labels.extend([-100] * len(body_ids))

            if nl_ids:
                all_ids.extend(nl_ids)
                all_labels.extend([-100] * len(nl_ids))

        if max_tokens is not None and len(all_ids) > max_tokens:
            all_ids = all_ids[:max_tokens]
            all_labels = all_labels[:max_tokens]

        return all_ids, all_labels

    def save(self, save_dir: str | Path) -> Path:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tok_path = out_dir / "tokenizer.json"
        self.tokenizer.save(str(tok_path))

        reserved_ids = {
            t: self.tokenizer.token_to_id(t)
            for t in RESERVED_SPECIAL_TOKENS
            if self.tokenizer.token_to_id(t) is not None
        }
        cfg = {
            "tokenizer_class": "BilingualTokenizer",
            "vocab_size": self.vocab_size,
            "special_tokens": SPECIAL_TOKENS,
            "reserved_special_tokens": reserved_ids,
            "pad_token": "<|pad|>",
            "bos_token": "<|bos|>",
            "eos_token": "<|eos|>",
            "im_start_token": "<|im_start|>",
            "im_end_token": "<|im_end|>",
            "unk_token": "<|unk|>",
            "think_start_token": "<think>",
            "think_end_token": "</think>",
            "pad_token_id": self.pad_token_id,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "im_start_token_id": self.im_start_token_id,
            "im_end_token_id": self.im_end_token_id,
            "unk_token_id": self.unk_token_id,
            "think_start_token_id": self.think_start_token_id,
            "think_end_token_id": self.think_end_token_id,
        }
        (out_dir / "tokenizer_config.json").write_text(
            json.dumps(cfg, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return out_dir

    @classmethod
    def load(cls, path: str | Path) -> "BilingualTokenizer":
        p = Path(path)
        if p.is_dir():
            p = p / "tokenizer.json"
        if not p.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {p}")
        tok = Tokenizer.from_file(str(p))
        return cls(tok)

    @classmethod
    def from_pretrained(cls, path: str | Path) -> "BilingualTokenizer":
        return cls.load(path)


def extend_tokenizer_with_reserved_tokens(
    tok_or_dir: Union[BilingualTokenizer, str, Path],
    save_dir: Optional[str | Path] = None,
) -> BilingualTokenizer:
    """
    Append `RESERVED_SPECIAL_TOKENS` (tool-call, vision/image/audio, FIM, search, reserved_0..31)
    strictly to the end of an existing tokenizer without altering any existing token IDs 0..N-1.
    """
    if isinstance(tok_or_dir, BilingualTokenizer):
        wrapped = tok_or_dir
        out_dir = save_dir
    else:
        wrapped = BilingualTokenizer.load(tok_or_dir)
        out_dir = save_dir if save_dir is not None else (
            Path(tok_or_dir) if Path(tok_or_dir).is_dir() else Path(tok_or_dir).parent
        )

    missing = [t for t in RESERVED_SPECIAL_TOKENS if wrapped.tokenizer.token_to_id(t) is None]
    if missing:
        wrapped.tokenizer.add_special_tokens(missing)
    wrapped._verify_special_tokens()
    if out_dir is not None:
        wrapped.save(out_dir)
    return wrapped


def train_bilingual_tokenizer(
    texts: Iterable[str],
    vocab_size: int = 32832,
    min_frequency: int = 2,
    save_dir: Optional[str | Path] = None,
    include_reserved_specials: Optional[bool] = None,
) -> BilingualTokenizer:
    """
    Train a ByteLevel BPE tokenizer with fixed special tokens 0..7.
    When `include_reserved_specials` is True (default for vocab_size >= 4096), reserves the final
    64 IDs for tool-call, multimodal (vision/image/audio), search, FIM, and future slots.
    """
    add_reserved = (
        include_reserved_specials
        if include_reserved_specials is not None
        else (vocab_size >= 4096)
    )
    base_vocab_size = vocab_size - len(RESERVED_SPECIAL_TOKENS) if add_reserved else vocab_size

    tok = Tokenizer(BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=base_vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    wrapped = BilingualTokenizer(tok)
    if add_reserved:
        wrapped = extend_tokenizer_with_reserved_tokens(wrapped, save_dir=None)
    if save_dir is not None:
        wrapped.save(save_dir)
    return wrapped
