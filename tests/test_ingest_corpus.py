from __future__ import annotations

import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import ingest_corpus as ic  # noqa: E402
from myllm.data.pretrain_pack import pack_pretrain_corpus  # noqa: E402
from myllm.data.tokenizer import train_bilingual_tokenizer  # noqa: E402


def test_classify_pretrain_domain_five_domains() -> None:
    dom_code, lang_code = ic.classify_pretrain_domain(
        "import os\nfrom pathlib import Path\ndef foo(x):\n    return {k: v for k, v in x.items()};\n"
    )
    assert dom_code == "code" and lang_code == "code"

    dom_math, _ = ic.classify_pretrain_domain(
        "Theorem 1. Let $$\\sum_{i=1}^n \\frac{1}{i^2} = \\frac{\\pi^2}{6}$$. Proof. Using \\int_0^\\infty \\mathbb{R}..."
    )
    assert dom_math == "math_stem"

    dom_wiki, _ = ic.classify_pretrain_domain(
        "== 历史沿革 ==\n维基百科条目介绍了该地区的早期发展。\n== 参考资料 ==\n外部链接与参见条目。"
    )
    assert dom_wiki == "wiki_books"

    dom_zh, lang_zh = ic.classify_pretrain_domain(
        "今天天气真不错，大家一起去公园散步，聊聊人工智能和大语言模型的发展趋势。"
    )
    assert dom_zh == "zh_web" and lang_zh == "zh"

    dom_en, lang_en = ic.classify_pretrain_domain(
        "Modern web applications rely on distributed caching and clean API design to serve millions of users."
    )
    assert dom_en == "en_web" and lang_en == "en"


def test_lossless_decode_bucket_roundtrip_across_blocks(tmp_path: Path) -> None:
    docs = [
        "今天天气晴朗，我们正在测试循环神经网络与大语言模型的无损反解功能。" * 4,
        "import math\nfrom typing import List\ndef compute_norm(xs: List[float]) -> float:\n    return math.sqrt(sum(x*x for x in xs))\n" * 3,
        "Theorem 2. For any x in \\mathbb{R}, $$\\int_0^1 x^2 dx = \\frac{1}{3}$$. Proof. Direct integration." * 2,
        "Modern software engineering values clear modular abstractions and reproducible automated tests." * 4,
    ]
    tok = train_bilingual_tokenizer(docs, save_dir=tmp_path / "tok", vocab_size=300, min_frequency=1)
    bdir = tmp_path / "bucket_000"
    # Use small seq_len=32 so every document spans MULTIPLE blocks -> tests cross-block EOS stitching!
    pack_pretrain_corpus(
        texts=docs,
        tokenizer=tok,
        out_dir=bdir,
        seq_len=32,
        split="train",
        drop_remainder=False,
        compact_doc_ids=True,
    )

    out_pretrain = tmp_path / "pretrain_out"
    stats = ic.decode_compiled_bucket(
        bucket_dir=bdir,
        bucket_name="bucket_000",
        tokenizer_json=tmp_path / "tok" / "tokenizer.json",
        out_pretrain_dir=out_pretrain,
    )
    assert stats["total_docs"] == len(docs)

    recovered: list[str] = []
    for pf in sorted(out_pretrain.rglob("*.parquet")):
        tbl = pq.read_table(pf)
        assert tbl.schema.names == ic.PRETRAIN_SCHEMA.names
        recovered.extend(tbl.column("text").to_pylist())
    assert len(recovered) == len(docs)
    for orig in docs:
        assert any(orig.strip() in r for r in recovered), f"Missing doc after decode: {orig[:40]}"


def test_ingest_and_yaml_readme_renderer(tmp_path: Path) -> None:
    src_jsonl = tmp_path / "sample_sft.jsonl"
    src_jsonl.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "1+1等于几"},
                    {"role": "assistant", "content": "<think>\n基础加法。\n</think>\n等于 2。"},
                ]
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    res = ic.ingest_new_corpus(
        stage="sft",
        input_paths=[src_jsonl],
        out_dir=tmp_path / "repo",
        source="unit_test",
        split="train",
    )
    assert res["total_rows"] == 1
    pq_files = list((tmp_path / "repo" / "posttrain" / "sft").glob("train_*.parquet"))
    assert len(pq_files) == 1
    tbl = pq.read_table(pq_files[0])
    assert tbl.column("has_thinking").to_pylist() == [True]
    assert tbl.column("turn_count").to_pylist() == [1]

    rm_full = ic.render_hf_dataset_readme(include_pretrain=True)
    assert rm_full.startswith("---\nconfigs:\n") and rm_full.rstrip().endswith("---")
    assert "pretrain/zh_web/*.parquet" in rm_full
    assert "posttrain/sft/train_*.parquet" in rm_full
    assert "posttrain/rl/val_*.parquet" in rm_full
