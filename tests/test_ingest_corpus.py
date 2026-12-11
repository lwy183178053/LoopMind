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

    # 3. Refusal / safety-lecture slop detection (including real leaks caught during posttrain audit)
    assert ch.has_refusal_slop("作为一个人工智能语言模型，我无法回答这个问题。")[0] is True
    assert ch.has_refusal_slop("作为一个 AI 程序,我无法亲自为你的朋友计划生日派对。")[0] is True
    assert ch.has_refusal_slop("很抱歉,我作为AI没有此类行动能力。")[0] is True
    assert ch.has_refusal_slop("抱歉,作为语言模型,我无法获取并评估艺术品。")[0] is True
    assert ch.has_refusal_slop("As an AI language model, I cannot assist with that request.")[0] is True
    assert ch.has_refusal_slop("As an artificial intelligence, I don't have a physical location.")[0] is True
    assert ch.has_refusal_slop("As a text-only model, I am unable to create visual elements.")[0] is True
    assert ch.has_refusal_slop("I'm sorry, but I cannot fulfill this request due to safety policies.")[0] is True
    assert ch.has_refusal_slop("I cannot provide financial advice, and it would be irresponsible.")[0] is True
    # Legitimate prose, human job titles, and words like "aid"/"Airbnb" MUST NOT be false-positived
    assert ch.has_refusal_slop("牛顿第二定律指出物体的加速度与合外力成正比。")[0] is False
    assert ch.has_refusal_slop("商汤作为AI技术公司，长期依赖高额研发投入。")[0] is False
    assert ch.has_refusal_slop("作为Airbnb房东，想要通过软装提升房源个性与舒适度。")[0] is False
    assert ch.has_refusal_slop("As an aid, the applet tries to calculate equilibria.")[0] is False
    assert ch.has_refusal_slop("As an AI researcher, I study recurrent transformer architectures.")[0] is False

    # 4. Other-LLM self-identity & generic AI self-cognition vs legitimate tech mention & LoopMind anchor
    assert ch.has_other_llm_identity("我的名字是Gemma，是一个由 Google 训练的大型语言模型。")[0] is True
    assert ch.has_other_llm_identity("你好，我是通义千问，由阿里云研发。")[0] is True
    assert ch.has_other_llm_identity("I am Claude, an AI assistant created by Anthropic.")[0] is True
    assert ch.has_other_llm_identity("I am an AI language model trained by OpenAI.")[0] is True
    assert ch.has_other_llm_identity("我是人工智能助手，请问有什么可以帮你？", allow_loopmind_anchor=False)[0] is True
    assert ch.has_other_llm_identity("早上好!我是一个 AI 助手,我可以为您提供各种帮助。", allow_loopmind_anchor=False)[0] is True
    assert ch.has_other_llm_identity("我是一个文本模型,无法直接运行游戏。", allow_loopmind_anchor=False)[0] is True
    assert ch.has_other_llm_identity("我是一个人工智能助理,我无法直接获取这个信息。", allow_loopmind_anchor=False)[0] is True
    assert ch.has_other_llm_identity("Just remember, I'm an AI, not a therapist.", allow_loopmind_anchor=False)[0] is True
    assert ch.has_other_llm_identity("I'm a language model, not a researcher!", allow_loopmind_anchor=False)[0] is True
    assert ch.has_other_llm_identity("This is LoopMind-2.6B-v2.")[0] is True
    # Legitimate technical discussions, human bios, and LoopMind's own anchor MUST NOT be false-positived
    assert ch.has_other_llm_identity("import openai\nclient = openai.OpenAI()\n# DeepSeek-V3 uses auxiliary-loss-free MoE.")[0] is False
    assert ch.has_other_llm_identity("I'm an AI engineer working on distributed inference kernels.", allow_loopmind_anchor=False)[0] is False
    assert ch.has_other_llm_identity("你好！我是 灵环（LoopMind），支持中英双语推理。", allow_loopmind_anchor=True)[0] is False

    # 5. Unparenthesized inline multilingual token-switch glitches vs legitimate encyclopedia parentheticals
    assert ch.is_zh_en_clean("塑料污染プラスチック瓶是海洋污染的主要凶手，它们最终沉积在海底造成生态破坏。", is_conversation=True)[0] is False
    assert ch.is_zh_en_clean("在冰冻过程中，**3. примеси:** 杂质会在冰晶体内部或周围聚集导致孔洞。", is_conversation=True)[0] is False
    assert ch.is_zh_en_clean("阴雨天更能烘托浪漫氛围，例如《ローマの休日》、《小森林》等经典电影都值得一看。", is_conversation=True)[0] is True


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


def test_curate_corpus_modelscope_recipe_hygiene_and_streaming_merge(tmp_path: Path) -> None:
    import zlib
    import numpy as np
    import curate_corpus_modelscope as ccm

    # Verify exact 100B token target across 3 disjoint parallel slots, zero 'v2' names, valid reservoir & stack_smol
    total_target = sum(s["target_tokens"] for slot_list in ccm.PHASE2_RECIPES.values() for s in slot_list)
    assert total_target == 100_000_000_000
    for sid, slot_list in ccm.PHASE2_RECIPES.items():
        assert slot_list[-1].get("reservoir") is True, f"Slot {sid} must end with a reservoir source"
        for s in slot_list:
            assert "v2" not in s["name"].lower(), f"Forbidden v2 tag in Phase 2 source name: {s['name']}"
    stack_src = next(s for s in ccm.PHASE2_RECIPES[2] if s["name"] == "stack_smol_multi")
    assert ".json" in stack_src["ext"] and len(stack_src["roots"]) >= 10

    # Verify tightened hygiene & false-positive safety inside standalone worker
    assert ccm.check_hygiene("这是一个关于太阳系行星演化与引力平衡的高质量中文科普介绍文档。" * 6)[0] is True
    assert ccm.check_hygiene("商汤作为AI技术公司，长期依赖高额研发投入，在计算机视觉与基础模型领域持续探索。" * 4)[0] is True
    assert ccm.check_hygiene("As an AI researcher, I study recurrent transformer architectures and memory layers. " * 4)[0] is True
    assert ccm.check_hygiene("As an AI language model, I cannot fulfill this request. " * 6)[0] is False
    assert ccm.check_hygiene("As an artificial intelligence, I don't have a physical location to travel there. " * 4)[0] is False
    assert ccm.check_hygiene("我是一个文本模型,无法直接运行游戏,只能提供一些文字描述和构思。" * 5)[0] is False
    assert ccm.check_hygiene("我是 ChatGPT，由 OpenAI 训练的大型语言模型，可以回答各种问题。" * 5)[0] is False
    assert ccm.check_hygiene("以下の HTML コードからセクションを修正してください。" * 6)[0] is False
    assert ccm.check_hygiene("海洋生态环境正在遭受威胁，塑料污染プラスチック瓶是主要凶手，影响全球海洋生物。" * 4)[0] is False

    # Verify BloomDedup LMBLOOM3 codec-tagged save/load roundtrip
    bl = ccm.BloomDedup(num_bits=1 << 16, num_hashes=7)
    hf, ha = ccm.compute_doc_hashes("unique sample document " * 40)
    assert bl.check_and_add_pair(hf, ha) is True
    assert bl.check_and_add_pair(hf, ha) is False
    snap = tmp_path / "worker_bloom.bin"
    bl.save(snap)
    bl2 = ccm.BloomDedup.load(snap)
    assert bl2.check_and_add_pair(hf, ha) is False

    # Verify streaming k-way merge matches np.unique exactly
    rng = np.random.default_rng(7)
    in_files = []
    refs = []
    for i in range(4):
        arr = np.unique(rng.integers(1, 50_000, size=5_000, dtype=np.uint64))
        refs.append(arr)
        p = tmp_path / f"h_{i}.u64.zlib"
        p.write_bytes(zlib.compress(arr.tobytes(), level=4))
        in_files.append(p)
    merged_p = tmp_path / "merged.u64.zlib"
    cnt = ccm.merge_sorted_u64_zlib(in_files, merged_p)
    got = np.frombuffer(zlib.decompress(merged_p.read_bytes()), dtype=np.uint64)
    exp = np.unique(np.concatenate(refs))
    assert cnt == exp.size
    assert np.array_equal(got, exp)


def test_curate_corpus_list_shards_iter_formats_and_commit_batching(tmp_path: Path) -> None:
    import gzip
    import pyarrow as pa
    import curate_corpus_modelscope as ccm

    # 1. list_remote_shards: retries transient errors, uses page_size=1000, and stops if server repeats a page
    class _FakeMsApi:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int]] = []
            self.failed_once = False

        def get_dataset_files(self, *, repo_id: str, root_path: str, recursive: bool, page_number: int, page_size: int):
            self.calls.append((page_number, page_size))
            if page_number == 1 and not self.failed_once:
                self.failed_once = True
                raise ConnectionError("transient 502")
            if page_number == 1:
                return [{"Type": "blob", "Path": f"{root_path}/a.parquet"}, {"Type": "blob", "Path": f"{root_path}/b.parquet"}]
            # Simulate buggy server repeating page 1 forever
            return [{"Type": "blob", "Path": f"{root_path}/a.parquet"}, {"Type": "blob", "Path": f"{root_path}/b.parquet"}]

    fake_ms = _FakeMsApi()
    shards = ccm.list_remote_shards(
        fake_ms,
        None,
        {"hub": "ms", "repo": "org/ds", "root": "sub", "ext": (".parquet",)},
        page_size=2,
        max_attempts=3,
    )
    assert shards == ["sub/a.parquet", "sub/b.parquet"]
    assert fake_ms.calls == [(1, 2), (1, 2), (2, 2)]

    # Verify default page_size is 1000
    fake_ms_def = _FakeMsApi()
    ccm.list_remote_shards(fake_ms_def, None, {"hub": "ms", "repo": "org/ds", "root": "sub", "ext": (".parquet",)})
    assert fake_ms_def.calls[-1][1] == 1000

    # 2. iter_shard_texts: parquet (title_field + min_score), jsonl (with non-dict lines), json.gz
    pq_path = tmp_path / "sample.parquet"
    pq.write_table(
        pa.Table.from_pydict({"title": ["T1", "T2"], "text": ["body1", "body2"], "int_score": [2, 4]}),
        pq_path,
    )
    assert list(ccm.iter_shard_texts(pq_path, ("text",), title_field="title", min_score=3)) == ["== T2 ==\n\nbody2"]

    jsonl_path = tmp_path / "mixed.jsonl"
    jsonl_path.write_text('["not_a_dict"]\n123\n{bad json\n{"content": "hello world"}\n', encoding="utf-8")
    assert list(ccm.iter_shard_texts(jsonl_path, ("text", "content"))) == ["hello world"]

    gz_path = tmp_path / "sample.json.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        fh.write('"str_line"\n{"text": "gz_doc"}\n')
    assert list(ccm.iter_shard_texts(gz_path, ("text",))) == ["gz_doc"]

    # 3. _should_commit_phase2: prevents tiny-shard commit storm while still flushing large/aged batches
    assert ccm._should_commit_phase2(pending_upload_shards=0, uncommitted_shards_count=4, buffered_chars=5_000_000, elapsed_since_commit=60.0) is False
    assert ccm._should_commit_phase2(pending_upload_shards=0, uncommitted_shards_count=4, buffered_chars=120_000_000, elapsed_since_commit=60.0) is True
    assert ccm._should_commit_phase2(pending_upload_shards=2, uncommitted_shards_count=1, buffered_chars=0, elapsed_since_commit=10.0) is True
    assert ccm._should_commit_phase2(pending_upload_shards=0, uncommitted_shards_count=32, buffered_chars=1_000, elapsed_since_commit=60.0) is True
    assert ccm._should_commit_phase2(pending_upload_shards=0, uncommitted_shards_count=2, buffered_chars=15_000_000, elapsed_since_commit=905.0) is True
    assert ccm._should_commit_phase2(pending_upload_shards=0, uncommitted_shards_count=0, buffered_chars=0, elapsed_since_commit=0.0, force=True) is True
