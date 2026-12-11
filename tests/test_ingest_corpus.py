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

    ms_rm = ic.render_modelscope_dataset_readme(include_pretrain=True)
    assert ms_rm.startswith("---\nlicense: Apache License 2.0\n")
    assert "\ntask:\n  - text-generation\n" in ms_rm
    assert "\nlanguage:\n  - zh\n  - en\n" in ms_rm
    assert "pretrain/zh_web/*.parquet" in ms_rm
    assert "posttrain/sft/train_*.parquet" in ms_rm
    assert "char_len" in ms_rm
    # Concise public-facing ModelScope card MUST NOT leak internal workflow jargon
    for forbidden in ("v2", "反解", "编译缓存", "22B", "100B", "Colab"):
        assert forbidden.lower() not in ms_rm.lower(), f"Internal jargon leaked into ModelScope README: {forbidden}"


def test_corpus_hygiene_language_refusal_identity_and_v2_sanitization() -> None:
    from myllm.data import corpus_hygiene as ch

    # 1. Source tag sanitization
    assert ch.sanitize_source_tag("v2_ultra_deep_multiturn") == "ultra_deep_multiturn"
    assert ch.sanitize_source_tag("v2_topic_switch") == "topic_switch"
    assert ch.sanitize_source_tag("hf_smoltalk") == "hf_smoltalk"

    # 2. Strict ZH/EN purity vs math Greek & parenthetical preservation
    assert ch.is_zh_en_clean("圆的面积公式是 S = πr²，其中 θ 表示圆心角，α 与 β 满足 α + β = π。")[0] is True
    assert ch.is_zh_en_clean("阿卢·阿尔哈诺夫（俄语：Алу）是历史人物，他在2004年至2007年期间担任地区职务并推动了基础设施重建。")[0] is True
    assert ch.is_zh_en_clean("2", is_conversation=True, prompt_text="1+1=")[0] is True
    assert ch.is_zh_en_clean("以下の HTML コードから、`hero` セクションを修正してください。", is_conversation=True, prompt_text="以下の HTML コードを修正")[0] is False
    assert ch.is_zh_en_clean("Σε κλινικές μελέτες, δόσεις αριπιπραζόλης χορηγήθηκαν σε ασθενείς.", is_conversation=True, prompt_text="Σε κλινικές μελέτες")[0] is False
    assert ch.is_zh_en_clean("הם מקבלים כוח לעשות כסף ולחסוך כסף מהנכסים הקיימים שלהם.")[0] is False
    assert ch.is_zh_en_clean("Категорија:Рођени 1971. Овај чланак описује историјски развој региона.")[0] is False
    assert ch.is_zh_en_clean("Les nouvelles technologies dans la société moderne sont importantes pour tous les citoyens avec une évolution rapide.")[0] is False

    # 3. Refusal / safety-lecture slop detection
    assert ch.has_refusal_slop("作为一个人工智能语言模型，我无法回答这个问题。")[0] is True
    assert ch.has_refusal_slop("As an AI language model, I cannot assist with that request.")[0] is True
    assert ch.has_refusal_slop("I'm sorry, but I cannot fulfill this request due to safety policies.")[0] is True
    assert ch.has_refusal_slop("牛顿第二定律指出物体的加速度与合外力成正比。")[0] is False

    # 4. Other-LLM self-identity vs legitimate tech mention & LoopMind anchor
    assert ch.has_other_llm_identity("我的名字是Gemma，是一个由 Google 训练的大型语言模型。")[0] is True
    assert ch.has_other_llm_identity("你好，我是通义千问，由阿里云研发。")[0] is True
    assert ch.has_other_llm_identity("I am Claude, an AI assistant created by Anthropic.")[0] is True
    assert ch.has_other_llm_identity("I am an AI language model trained by OpenAI.")[0] is True
    assert ch.has_other_llm_identity("我是人工智能助手，请问有什么可以帮你？", allow_loopmind_anchor=False)[0] is True
    assert ch.has_other_llm_identity("This is LoopMind-2.6B-v2.")[0] is True
    # Legitimate technical discussions and LoopMind's own anchor MUST NOT be false-positived
    assert ch.has_other_llm_identity("import openai\nclient = openai.OpenAI()\n# DeepSeek-V3 uses auxiliary-loss-free MoE.")[0] is False
    assert ch.has_other_llm_identity("你好！我是 灵环（LoopMind），支持中英双语推理。", allow_loopmind_anchor=True)[0] is False


def test_bloom_dedup_exact_anchor_persist_and_merge(tmp_path: Path) -> None:
    from myllm.data.corpus_hygiene import CorpusBloomDedup

    b1 = CorpusBloomDedup(num_bits=1 << 18, num_hashes=7)
    b2 = CorpusBloomDedup(num_bits=1 << 18, num_hashes=7)

    doc_a = "Distributed caching systems improve throughput and tail latency across modern services. " * 12
    # Whitespace/case variant -> exact normalized duplicate
    doc_a_ws = "  DISTRIBUTED   caching systems improve throughput and tail latency across modern services.\n" * 12
    # Slightly perturbed long doc sharing first 256 + middle 256 + last 256 normalized chars -> 3-anchor near-dup
    doc_a_near = doc_a[:300] + " MINOR_HEADER_DIFF " + doc_a[300:-300] + " MINOR_FOOTER_DIFF " + doc_a[-300:]
    doc_b = "太阳系八大行星绕太阳公转，其中木星质量最大且拥有众多卫星。" * 10

    assert b1.check_and_add(doc_a) is True
    assert b1.check_and_add(doc_a_ws) is False
    assert b1.check_and_add(doc_a_near) is False
    assert b2.check_and_add(doc_b) is True

    # Save / load roundtrip + bitwise-OR monoid merge across parallel workers
    snap = tmp_path / "bloom_test.bin"
    b1.save(snap)
    b1_reloaded = CorpusBloomDedup.load(snap)
    assert b1_reloaded.contains(doc_a) is True
    assert b1_reloaded.contains(doc_b) is False

    b1_reloaded.merge_from(b2)
    assert b1_reloaded.contains(doc_a) is True
    assert b1_reloaded.contains(doc_b) is True


def test_curate_corpus_modelscope_recipe_and_hygiene() -> None:
    import curate_corpus_modelscope as ccm

    # Verify exact 100B token target across 3 disjoint parallel slots
    total_target = sum(s["target_tokens"] for slot_list in ccm.PHASE2_RECIPES.values() for s in slot_list)
    assert total_target == 100_000_000_000

    # Verify hygiene & BloomDedup inside standalone worker
    assert ccm.check_hygiene("这是一个关于太阳系行星演化与引力平衡的高质量中文科普介绍文档。" * 6)[0] is True
    assert ccm.check_hygiene("As an AI language model, I cannot fulfill this request. " * 6)[0] is False
    assert ccm.check_hygiene("我是 ChatGPT，由 OpenAI 训练的大型语言模型，可以回答各种问题。" * 5)[0] is False
    assert ccm.check_hygiene("以下の HTML コードからセクションを修正してください。" * 6)[0] is False

    bl = ccm.BloomDedup(num_bits=1 << 16, num_hashes=7)
    hf, ha = ccm.compute_doc_hashes("unique sample document " * 40)
    assert bl.check_and_add_pair(hf, ha) is True
    assert bl.check_and_add_pair(hf, ha) is False
