from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tarfile
import zlib

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.utils.data import ConcatDataset

from myllm.config import load_config
from myllm.data import PretrainDataset, open_pretrain_dataset, train_bilingual_tokenizer

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import colab_hub_train_ctl as ctl  # noqa: E402
import prepare_v2_rolling_data as prep_v2  # noqa: E402
import push_v2_dataset_hf as push_hf  # noqa: E402


def _train_tiny_v2_tok(save_dir: Path):
    corpus = [
        "太阳系有八大行星，分别是水星、金星、地球、火星、木星、土星、天王星和海王星。\n"
        "机器学习中的注意力机制通过计算查询与键的相似度来动态聚合上下文信息。\n"
    ] * 25 + [
        "Deep learning models with Mixture-of-Experts and Engram memory scale efficiently.\n"
        "def is_prime(n: int) -> bool:\n    return n > 1 and all(n % d for d in range(2, n))\n"
    ] * 25
    return train_bilingual_tokenizer(
        corpus,
        vocab_size=512,
        min_frequency=1,
        save_dir=save_dir,
        include_reserved_specials=True,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_clean_document_web_markup_and_code_preservation() -> None:
    dirty_prose = (
        "太阳系行星系统$P$$P$太阳系是围绕银河系中心运行的恒星系统。$P$P$$P$第二段内容(I_M_G)"
        "[IMG]https://example.com/a.png[/IMG]<p>已知点$P$的坐标为(3, 4)，a&nbsp;b &amp; c。</p>"
    )
    cleaned_prose = prep_v2.clean_document(dirty_prose, min_chars=20, is_code=False)
    assert cleaned_prose is not None
    assert "$P$$P$" not in cleaned_prose
    assert "(I_M_G)" not in cleaned_prose
    assert "[IMG]" not in cleaned_prose
    assert "已知点$P$的坐标为(3, 4)" in cleaned_prose
    assert "a b & c" in cleaned_prose

    # Code documents must NOT strip markup/tags/entities
    code_doc = (
        "def render_html():\n"
        "    # example marker $P$$P$ and &nbsp;\n"
        "    return '<div class=\"card\"><p>Hello &amp; World</p></div>'\n"
    )
    cleaned_code = prep_v2.clean_document(code_doc, min_chars=20, is_code=True)
    assert cleaned_code is not None
    assert "$P$$P$" in cleaned_code
    assert "&nbsp;" in cleaned_code
    assert "&amp;" in cleaned_code
    assert "<p>" in cleaned_code


def test_pack_rolling_bucket_compact_tail_flush_and_skip_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Verify bucket 0 starts at skip_docs=0 (no max(1, ...))
    seen_skips = []

    def fake_open_stream(spec, skip_docs=0):
        seen_skips.append((spec.name, skip_docs))
        return iter([])

    monkeypatch.setattr(prep_v2, "_open_stream", fake_open_stream)
    list(
        prep_v2.stream_mixed_documents(
            prep_v2.DEFAULT_SOURCES[:2],
            skip_multiplier=0,
            min_doc_chars=10,
            seed=42,
        )
    )
    assert seen_skips == [("fineweb_edu_zh_4_5", 0), ("fineweb_edu_zh_3_4", 0)]

    # 2) Tiny stream (<1024 docs AND < 1 full block) must flush tail batch AND remainder block when num_blocks == 0
    out_root = tmp_path / "data_v2"
    tok = _train_tiny_v2_tok(out_root / "tokenizer")

    tiny_docs = [
        ("zh", "太阳系行星系统介绍：地球是距离太阳第三近的行星。"),
        ("en", "Transformers process sequences with causal attention."),
        ("code", "def add(a: int, b: int) -> int:\n    return a + b"),
    ]
    summary = prep_v2.pack_rolling_bucket(
        tokenizer=tok,
        out_root=out_root,
        bucket_idx=0,
        bucket_tokens=512,
        seq_len=64,
        val_ratio=0.0,
        compact_doc_ids=True,
        doc_stream=iter(tiny_docs),
    )

    b0 = out_root / "bucket_000"
    assert (b0 / "BUCKET_READY.json").is_file()
    assert not (b0 / "pretrain_train_doc_ids.bin").exists()
    assert (b0 / "pretrain_train_doc_runs.bin").is_file()
    assert (b0 / "pretrain_train_doc_idx.bin").is_file()
    assert summary["doc_ids_format"] == "runs_u32"
    assert summary["splits"]["train"]["num_blocks"] == 1
    assert summary["splits"]["train"]["total_tokens"] > 0

    # Verify SHA-256 checksums in BUCKET_READY.json
    ready = json.loads((b0 / "BUCKET_READY.json").read_text(encoding="utf-8"))
    for fname, finfo in ready["files"].items():
        fpath = b0 / fname
        assert fpath.stat().st_size == finfo["bytes"]
        assert _sha256(fpath) == finfo["sha256"]

    # Verify open_pretrain_dataset reads compact bucket cleanly
    ds_compact = open_pretrain_dataset(b0, split="train")
    assert isinstance(ds_compact, PretrainDataset)
    assert len(ds_compact) == 1
    sample = ds_compact[0]
    assert sample["input_ids"].shape == (64,)
    assert (sample["labels"] != -100).any()

    # 3) Verify bit-exact parity vs compact_doc_ids=False (--full-doc-ids)
    summary_full = prep_v2.pack_rolling_bucket(
        tokenizer=tok,
        out_root=out_root,
        bucket_idx=1,
        bucket_tokens=512,
        seq_len=64,
        val_ratio=0.0,
        compact_doc_ids=False,
        doc_stream=iter(tiny_docs),
    )
    b1 = out_root / "bucket_001"
    assert (b1 / "pretrain_train_doc_ids.bin").is_file()
    assert not (b1 / "pretrain_train_doc_runs.bin").exists()
    assert summary_full["doc_ids_format"] == "uint16_dense"
    ds_full = open_pretrain_dataset(b1, split="train")
    assert len(ds_full) == len(ds_compact)
    for k in ("input_ids", "labels", "doc_ids", "attention_mask"):
        assert torch.equal(ds_compact[0][k], ds_full[0][k])


def test_local_parquet_glob_and_consecutive_buckets_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out_root = tmp_path / "data_v2"
    _train_tiny_v2_tok(out_root / "tokenizer")

    pq_dir = tmp_path / "raw_pq"
    pq_dir.mkdir(parents=True)
    docs_a = [
        f"UNIQUE_DOC_{i:03d} 太阳系由太阳以及围绕其运行的八大行星组成，包括地球、火星与木星。" * 4
        for i in range(40)
    ]
    docs_b = [
        f"UNIQUE_ENG_{i:03d} Deep neural networks use residual connections and layer normalization." * 4
        for i in range(40)
    ]
    pq.write_table(pa.table({"text": docs_a}), pq_dir / "part_000.parquet")
    pq.write_table(pa.table({"text": docs_b}), pq_dir / "part_001.parquet")

    # Dry-run CLI first
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_v2_rolling_data.py",
            "--out-root",
            str(out_root),
            "--buckets",
            "0-1",
            "--bucket-tokens",
            "1024",
            "--seq-len",
            "32",
            "--source-mode",
            "local",
            "--local-parquet-glob",
            str(pq_dir / "*.parquet"),
            "--dry-run",
        ],
    )
    prep_v2.main()
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["dry_run"] is True
    assert dry_out["buckets"] == [0, 1]
    assert dry_out["doc_ids_format"] == "runs_u32"
    assert not (out_root / "bucket_000").exists()

    # Real local parquet packing across consecutive buckets 0-1 (reusing stream iterator)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_v2_rolling_data.py",
            "--out-root",
            str(out_root),
            "--buckets",
            "0-1",
            "--bucket-tokens",
            "1024",
            "--seq-len",
            "32",
            "--val-ratio",
            "0.1",
            "--min-doc-chars",
            "40",
            "--source-mode",
            "local",
            "--local-parquet-glob",
            str(pq_dir / "*.parquet"),
        ],
    )
    prep_v2.main()
    capsys.readouterr()

    assert (out_root / "bucket_000" / "BUCKET_READY.json").is_file()
    assert (out_root / "bucket_001" / "BUCKET_READY.json").is_file()

    # Multi-bucket open_pretrain_dataset reads both compact buckets cleanly
    ds_all = open_pretrain_dataset(out_root, split="train")
    assert isinstance(ds_all, ConcatDataset)
    assert len(ds_all) >= 2
    assert not torch.equal(ds_all[0]["input_ids"], ds_all[-1]["input_ids"])


def test_push_v2_dataset_hf_dry_run_and_integrity(tmp_path: Path) -> None:
    out_root = tmp_path / "data_v2"
    tok = _train_tiny_v2_tok(out_root / "tokenizer")

    docs = [
        ("zh", f"知识条目 {i}：循环混合专家模型结合了固定物理层循环与稀疏专家路由。" * 3)
        for i in range(16)
    ]
    prep_v2.pack_rolling_bucket(
        tokenizer=tok,
        out_root=out_root,
        bucket_idx=0,
        bucket_tokens=512,
        seq_len=32,
        val_ratio=0.1,
        compact_doc_ids=True,
        doc_stream=iter(docs),
    )

    result = push_hf.run_push_pipeline(
        data_root=out_root,
        repo_id="applewen/loopmind-2.6B-v2-dataset",
        push_tokenizer=True,
        buckets="0",
        dry_run=True,
    )
    assert result["dry_run"] is True
    assert result["tokenizer_verified"] is True
    assert result["buckets_verified"] == ["bucket_000"]
    assert result["bandwidth_mb_s"] == pytest.approx(3.0)
    assert result["estimated_upload_sec"] == pytest.approx(
        result["total_payload_bytes"] / 3_000_000.0, abs=1e-3
    )

    manifest_path = Path(result["manifest_path"])
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["tokenizer"]["vocab_size"] == tok.vocab_size
    assert manifest["buckets"]["bucket_000"]["doc_ids_format"] == "runs_u32"

    # Corrupting a .bin file MUST fail SHA-256 verification offline
    tok_bin = out_root / "bucket_000" / "pretrain_train_tokens.bin"
    raw = bytearray(tok_bin.read_bytes())
    raw[0] ^= 0xFF
    tok_bin.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        push_hf.run_push_pipeline(
            data_root=out_root,
            buckets="0",
            dry_run=True,
        )


def test_colab_hub_train_ctl_helpers_runtime_yaml_and_tarball(tmp_path: Path) -> None:
    # 1) resolve_latest_ckpt_name across rel_path, POSIX/Windows path, legacy latest, and empty
    assert ctl.resolve_latest_ckpt_name({"rel_path": "step_001000", "path": "/tmp/step_001000"}) == "step_001000"
    assert ctl.resolve_latest_ckpt_name({"path": "checkpoints_v2\\stage1\\step_002500"}) == "step_002500"
    assert ctl.resolve_latest_ckpt_name({"latest": "checkpoints/stage1/step_003000"}) == "step_003000"
    assert ctl.resolve_latest_ckpt_name({}) == ""

    # 2) parse_buckets_spec
    assert ctl.parse_buckets_spec("0-4") == [0, 1, 2, 3, 4]
    assert ctl.parse_buckets_spec("0,2-3") == [0, 2, 3]
    assert ctl.parse_buckets_spec(2) == [2]

    # 3) Multi-bucket runtime YAML override & buckets_manifest.json end-to-end with open_pretrain_dataset
    work_dir = tmp_path / "vm"
    (work_dir / "configs").mkdir(parents=True)
    src_cfg = Path(__file__).resolve().parents[1] / "configs" / "loopmind_2b_v2_stage1a.yaml"
    shutil.copy2(src_cfg, work_dir / "configs" / "loopmind_2b_v2_stage1a.yaml")

    rt_single, man_single = ctl.write_runtime_config(
        work_dir=work_dir,
        base_config_rel="configs/loopmind_2b_v2_stage1a.yaml",
        bucket_names=["bucket_000"],
    )
    assert man_single is None
    assert load_config(rt_single).data.processed_dir == "data_v2/bucket_000"

    rt_multi, man_multi = ctl.write_runtime_config(
        work_dir=work_dir,
        base_config_rel="configs/loopmind_2b_v2_stage1a.yaml",
        bucket_names=[f"bucket_{i:03d}" for i in range(5)],
        checkpoints_dir_override="checkpoints_v2_custom",
    )
    assert man_multi is not None and man_multi.is_file()
    loaded_multi = load_config(rt_multi)
    assert loaded_multi.data.processed_dir == "data_v2/buckets_manifest.json"
    assert loaded_multi.train.checkpoints_dir == "checkpoints_v2_custom"
    assert json.loads(man_multi.read_text(encoding="utf-8")) == {
        "buckets": ["bucket_000", "bucket_001", "bucket_002", "bucket_003", "bucket_004"]
    }

    # Populate buckets 0..1 under work_dir/data_v2 and confirm open_pretrain_dataset reads manifest
    tok = _train_tiny_v2_tok(work_dir / "data_v2" / "tokenizer")
    for b_idx in range(5):
        prep_v2.pack_rolling_bucket(
            tokenizer=tok,
            out_root=work_dir / "data_v2",
            bucket_idx=b_idx,
            bucket_tokens=128,
            seq_len=16,
            val_ratio=0.0,
            compact_doc_ids=True,
            doc_stream=iter([("zh", f"多桶测试文档 {b_idx}：太阳系与神经网络。")]),
        )
    ds_from_runtime = open_pretrain_dataset(work_dir / loaded_multi.data.processed_dir, split="train")
    assert isinstance(ds_from_runtime, ConcatDataset)
    assert len(ds_from_runtime.datasets) == 5
    assert len(ds_from_runtime) >= 5

    # 4) Transparent .zlib decompression roundtrip
    raw_bytes = b"LOOPMIND_V2_BINARY_PAYLOAD_" * 1024
    z_src = tmp_path / "pretrain_train_tokens.bin.zlib"
    z_src.write_bytes(zlib.compress(raw_bytes, level=3))
    out_bin = ctl.decompress_zlib_file(z_src)
    assert out_bin.name == "pretrain_train_tokens.bin"
    assert out_bin.read_bytes() == raw_bytes
    assert not z_src.exists()

    # 5) build_repo_tarball_b64() packs code/configs/scripts only (zero data/ or checkpoints/)
    b64 = ctl.build_repo_tarball_b64()
    raw_tar = base64.b64decode(b64)
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:gz") as tf:
        names = tf.getnames()
    assert "pyproject.toml" in names
    assert "src/myllm/config.py" in names
    assert "configs/loopmind_2b_v2_stage1a.yaml" in names
    assert "scripts/train_pretrain.py" in names
    assert not any(n.startswith(("data/", "data_v2/", "checkpoints/", "logs/")) for n in names)


def test_colab_hub_train_ctl_stage1c_prefix_and_ckpt_root_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Stage 1C --prefix bucket_32k bucket naming + fallback command forwarding
    bucket_names = ctl.build_bucket_names("0-1", prefix="bucket_32k")
    assert bucket_names == ["bucket_32k_000", "bucket_32k_001"]

    pull_lines = ctl.build_bucket_pull_lines(
        bucket_indices=[0, 1],
        bucket_names=bucket_names,
        bucket_tokens=1_000_000_000,
        seq_len=32768,
        prefix="bucket_32k",
        require_prepacked=False,
    )
    joined = "\n".join(pull_lines)
    assert 'pull_bucket "bucket_32k_000"' in joined
    assert 'pull_bucket "bucket_32k_001"' in joined
    assert "--prefix bucket_32k" in joined
    assert 'push_bucket "bucket_32k_000"' in joined

    # 2) Trailing / or \ normalization on checkpoints_dir
    assert ctl.normalize_ckpt_root_name("checkpoints_v2_32k/") == "checkpoints_v2_32k"
    assert ctl.normalize_ckpt_root_name("checkpoints_v2_32k\\") == "checkpoints_v2_32k"
    assert ctl.normalize_ckpt_root_name("nested/checkpoints_v2_32k/") == "checkpoints_v2_32k"

    # 3) Stage 1C runtime config & manifest generation with bucket_32k_000, bucket_32k_001
    work_dir = tmp_path / "vm_1c"
    (work_dir / "configs").mkdir(parents=True)
    src_1c = Path(__file__).resolve().parents[1] / "configs" / "loopmind_2b_v2_stage1c_32k.yaml"
    shutil.copy2(src_1c, work_dir / "configs" / "loopmind_2b_v2_stage1c_32k.yaml")

    rt_1c, man_1c = ctl.write_runtime_config(
        work_dir=work_dir,
        base_config_rel="configs/loopmind_2b_v2_stage1c_32k.yaml",
        bucket_names=bucket_names,
        checkpoints_dir_override="checkpoints_v2_32k/",
    )
    assert man_1c is not None and man_1c.is_file()
    loaded_1c = load_config(rt_1c)
    assert loaded_1c.data.processed_dir == "data_v2/buckets_manifest.json"
    assert loaded_1c.train.checkpoints_dir == "checkpoints_v2_32k"
    assert json.loads(man_1c.read_text(encoding="utf-8")) == {
        "buckets": ["bucket_32k_000", "bucket_32k_001"]
    }

    # 4) CLI `launch --prefix bucket_32k` forwards prefix cleanly into cmd_launch
    captured: dict = {}

    def fake_cmd_launch(**kwargs) -> None:
        captured.update(kwargs)

    monkeypatch.setenv("H3_HUB_ADMIN_TOKEN", "dummy-token")
    monkeypatch.setattr(ctl, "cmd_launch", fake_cmd_launch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "colab_hub_train_ctl.py",
            "launch",
            "--config",
            "configs/loopmind_2b_v2_stage1c_32k.yaml",
            "--buckets",
            "0-1",
            "--prefix",
            "bucket_32k",
            "--seq-len",
            "32768",
        ],
    )
    ctl.main()
    assert captured["prefix"] == "bucket_32k"
    assert captured["buckets_spec"] == "0-1"
    assert captured["seq_len"] == 32768

