"""Data downloading, cleaning, identity curation, tokenization, packing, and dataset loaders."""

from myllm.data.cleaners import (
    Deduplicator,
    FilterStats,
    SimHashDeduplicator,
    balance_bilingual_lists,
    clean_text,
    compute_repetition_ratio,
    compute_simhash64,
    compute_text_hash64,
    contains_identity_contamination,
    contains_refusal_cliche,
    detect_language,
    is_clean_conversation,
    is_val_split,
    normalize_and_filter_pretrain_doc,
)
from myllm.data.download import (
    DatasetFileSpec,
    build_dataset_specs,
    download_all_datasets,
    download_file,
    resolve_modelscope_url,
)
from myllm.data.dpo_dataset import (
    DPODataset,
    dpo_collate_fn,
    prepare_dpo_corpus,
)
from myllm.data.identity import (
    build_loopmind_identity_conversations,
    build_loopmind_identity_dpo_pairs,
)
from myllm.data.pretrain_pack import (
    PretrainDataset,
    build_causal_doc_mask,
    pack_pretrain_corpus,
    pretrain_collate_fn,
)
from myllm.data.sft_dataset import (
    SFTDataset,
    SFTReplayDataset,
    prepare_sft_corpus,
    sft_collate_fn,
)
from myllm.data.tokenizer import (
    RESERVED_SPECIAL_TOKENS,
    SPECIAL_TOKENS,
    BilingualTokenizer,
    extend_tokenizer_with_reserved_tokens,
    train_bilingual_tokenizer,
)

__all__ = [
    "RESERVED_SPECIAL_TOKENS",
    "SPECIAL_TOKENS",
    "BilingualTokenizer",
    "DPODataset",
    "DatasetFileSpec",
    "Deduplicator",
    "FilterStats",
    "PretrainDataset",
    "SFTDataset",
    "SFTReplayDataset",
    "SimHashDeduplicator",
    "balance_bilingual_lists",
    "build_causal_doc_mask",
    "build_dataset_specs",
    "build_loopmind_identity_conversations",
    "build_loopmind_identity_dpo_pairs",
    "clean_text",
    "compute_repetition_ratio",
    "compute_simhash64",
    "compute_text_hash64",
    "contains_identity_contamination",
    "contains_refusal_cliche",
    "detect_language",
    "download_all_datasets",
    "download_file",
    "dpo_collate_fn",
    "extend_tokenizer_with_reserved_tokens",
    "is_clean_conversation",
    "is_val_split",
    "normalize_and_filter_pretrain_doc",
    "pack_pretrain_corpus",
    "prepare_dpo_corpus",
    "prepare_sft_corpus",
    "pretrain_collate_fn",
    "resolve_modelscope_url",
    "sft_collate_fn",
    "train_bilingual_tokenizer",
]
