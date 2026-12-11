from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import audit_datasets as ds_audit  # noqa: E402
import push_dataset_hf as bucket_hf  # noqa: E402
import push_stage_datasets_hf as stage_hf  # noqa: E402


def _make_shifted_sft_row(tokens: List[int], prompt_len: int = 2) -> Dict[str, List[int]]:
    assert len(tokens) >= prompt_len + 2
    full_ids = list(tokens)
    full_lbl = [-100] * prompt_len + list(tokens[prompt_len:])
    return {
        "input_ids": full_ids[:-1],
        "labels": full_lbl[1:],
    }


def _make_unshifted_sft_row(tokens: List[int], prompt_len: int = 2) -> Dict[str, List[int]]:
    full_ids = list(tokens)
    full_lbl = [-100] * prompt_len + list(tokens[prompt_len:])
    return {
        "input_ids": full_ids,
        "labels": full_lbl,
    }


def _make_shifted_dpo_row(chosen: List[int], rejected: List[int], prompt_len: int = 2) -> Dict[str, List[int]]:
    c = _make_shifted_sft_row(chosen, prompt_len=prompt_len)
    r = _make_shifted_sft_row(rejected, prompt_len=prompt_len)
    return {
        "chosen_input_ids": c["input_ids"],
        "chosen_labels": c["labels"],
        "rejected_input_ids": r["input_ids"],
        "rejected_labels": r["labels"],
    }


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _build_synthetic_posttrain_tree(data_root: Path) -> Path:
    _write_json(data_root / "tokenizer" / "tokenizer.json", {"model": {"vocab": {"<|pad|>": 0}}})
    _write_json(data_root / "tokenizer" / "tokenizer_config.json", {"vocab_size": 49152})
    _write_json(data_root / "bucket_000" / "BUCKET_READY.json", {"bucket_idx": 0, "files": {}})

    post_dir = data_root / "posttrain"
    sft_rows = [
        _make_shifted_sft_row([3, 100, 101, 102, 103, 4]),
        _make_shifted_sft_row([3, 200, 201, 202, 203, 4]),
    ]
    dpo_rows = [
        _make_shifted_dpo_row([3, 100, 101, 102, 103, 4], [3, 100, 104, 105, 106, 4]),
    ]
    grpo_rows = [
        {
            "id": "math_001",
            "domain": "math",
            "prompt": [{"role": "user", "content": "Compute 6 * 7."}],
            "verifier": {"type": "math_exact", "answer": "42"},
        }
    ]
    _write_jsonl(post_dir / "sft_train.jsonl", sft_rows)
    _write_jsonl(post_dir / "sft_val.jsonl", sft_rows[:1])
    _write_jsonl(post_dir / "grpo_train.jsonl", grpo_rows)
    _write_jsonl(post_dir / "grpo_val.jsonl", grpo_rows)
    _write_jsonl(post_dir / "dpo_train.jsonl", dpo_rows)
    _write_jsonl(post_dir / "dpo_val.jsonl", dpo_rows)

    raw_sft = [{"messages": [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！"}]}]
    raw_dpo = [{"prompt": "提问", "chosen": "严谨回答", "rejected": "胡编乱造"}]
    _write_jsonl(post_dir / "raw" / "sft_train_raw.jsonl", raw_sft)
    _write_jsonl(post_dir / "raw" / "sft_val_raw.jsonl", raw_sft)
    _write_jsonl(post_dir / "raw" / "dpo_train_raw.jsonl", raw_dpo)
    _write_jsonl(post_dir / "raw" / "dpo_val_raw.jsonl", raw_dpo)
    _write_json(post_dir / "manifest.json", {"vocab_size": 49152, "bad_align": 0})
    return post_dir


class _FakeHfApi:
    """In-memory mock for huggingface_hub.HfApi."""

    def __init__(
        self,
        token: str | None = None,
        remote_files: Dict[str, Dict[str, int]] | None = None,
    ) -> None:
        self.token = token
        self.remote_files: Dict[str, Dict[str, int]] = remote_files or {}
        self.uploaded_files: List[Dict[str, Any]] = []
        self.uploaded_folders: List[Dict[str, Any]] = []

    def create_repo(self, repo_id: str, repo_type: str = "dataset", private: bool = False, exist_ok: bool = True) -> None:
        self.remote_files.setdefault(repo_id, {})

    def list_repo_tree(self, repo_id: str, repo_type: str = "dataset", recursive: bool = True):
        files_map = self.remote_files.get(repo_id, {})
        return [SimpleNamespace(path=p, size=sz) for p, sz in sorted(files_map.items())]

    def list_repo_files(self, repo_id: str, repo_type: str = "dataset") -> List[str]:
        return sorted(self.remote_files.get(repo_id, {}).keys())

    def upload_file(
        self,
        path_or_fileobj: Any,
        path_in_repo: str,
        repo_id: str,
        repo_type: str = "dataset",
        commit_message: str = "",
    ) -> None:
        size = len(path_or_fileobj) if isinstance(path_or_fileobj, (bytes, bytearray)) else Path(path_or_fileobj).stat().st_size
        self.remote_files.setdefault(repo_id, {})[path_in_repo] = size
        self.uploaded_files.append(
            {
                "repo_id": repo_id,
                "path_in_repo": path_in_repo,
                "bytes": size,
                "commit_message": commit_message,
            }
        )

    def upload_folder(
        self,
        repo_id: str,
        repo_type: str = "dataset",
        folder_path: str = "",
        path_in_repo: str = "",
        commit_message: str = "",
    ) -> None:
        folder = Path(folder_path)
        for f in folder.rglob("*"):
            if f.is_file():
                rel = f.relative_to(folder).as_posix()
                rpath = f"{path_in_repo.strip('/')}/{rel}" if path_in_repo.strip("/") else rel
                self.remote_files.setdefault(repo_id, {})[rpath] = f.stat().st_size
        self.uploaded_folders.append(
            {
                "repo_id": repo_id,
                "folder_path": folder_path,
                "path_in_repo": path_in_repo,
                "commit_message": commit_message,
            }
        )


# ---------------------------------------------------------------------------
# 1. NO-README.md Guard in BOTH push_dataset_hf.py & push_stage_datasets_hf.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mod", [bucket_hf, stage_hf])
@pytest.mark.parametrize(
    "bad_path",
    [
        "README.md",
        "readme.md",
        "posttrain/README.md",
        "README.txt",
        "docs/Readme.rst",
        "README",
        "tokenizer/readme_notes.md",
        "posttrain/ README.md",
    ],
)
def test_validate_no_readme_in_paths_rejects_readme_variants(mod: Any, bad_path: str) -> None:
    with pytest.raises(ValueError, match="NO-README"):
        mod.validate_no_readme_in_paths(
            ["posttrain/sft_train.jsonl", bad_path],
            repo_id="applewen/loopmind-datasets",
        )


@pytest.mark.parametrize("mod", [bucket_hf, stage_hf])
def test_validate_no_readme_in_paths_accepts_manifests_and_data(mod: Any) -> None:
    mod.validate_no_readme_in_paths(
        [
            "stage_dataset_manifest.json",
            "dataset_manifest.json",
            "posttrain/sft_train.jsonl",
            "posttrain/grpo_train.jsonl",
            "posttrain/raw/dpo_val_raw.jsonl",
            "posttrain/manifest.json",
        ],
        repo_id="applewen/loopmind-datasets",
    )


@pytest.mark.parametrize("mod", [bucket_hf, stage_hf])
def test_verify_no_remote_readme_fails_when_remote_has_readme(mod: Any) -> None:
    api_bad = _FakeHfApi(
        remote_files={
            "applewen/loopmind-datasets": {
                "posttrain/sft_train.jsonl": 100,
                "posttrain/README.md": 42,
            }
        }
    )
    with pytest.raises(RuntimeError, match="NO-README"):
        mod.verify_no_remote_readme(api_bad, "applewen/loopmind-datasets")

    api_ok = _FakeHfApi(
        remote_files={
            "applewen/loopmind-datasets": {
                "buckets/bucket_000/BUCKET_READY.json": 120,
                "posttrain/sft_train.jsonl": 100,
                "posttrain/grpo_train.jsonl": 80,
                "stage_dataset_manifest.json": 250,
            }
        }
    )
    files = mod.verify_no_remote_readme(api_ok, "applewen/loopmind-datasets")
    assert "stage_dataset_manifest.json" in files


def test_stage_upload_and_bucket_push_refuse_staged_or_remote_readme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data"
    post_dir = _build_synthetic_posttrain_tree(data_root)

    # 1) Staged README.md inside data/posttrain/ blocks push_stage_datasets_hf BEFORE any upload
    readme_staged = post_dir / "README.md"
    readme_staged.write_text("# forbidden", encoding="utf-8")
    with pytest.raises(ValueError, match="NO-README"):
        stage_hf.push_posttrain_stage_dataset(post_dir, dry_run=True)
    readme_staged.unlink()

    # 2) Remote repo already containing readme.md causes post-upload verification failure
    api_remote_bad = _FakeHfApi(
        remote_files={"applewen/loopmind-datasets": {"readme.md": 12}},
    )
    with pytest.raises(RuntimeError, match="Remote NO-README"):
        stage_hf.push_posttrain_stage_dataset(
            post_dir,
            dry_run=False,
            verify_remote=True,
            api=api_remote_bad,
        )

    # 3) push_dataset_hf refuses staged README.md inside tokenizer/ before touching HfApi
    tok_readme = data_root / "tokenizer" / "README.md"
    tok_readme.write_text("forbidden", encoding="utf-8")
    with pytest.raises(ValueError, match="NO-README"):
        bucket_hf.run_push_pipeline(
            data_root=data_root,
            repo_id="applewen/loopmind-datasets",
            push_tokenizer=True,
            dry_run=True,
        )
    tok_readme.unlink()

    # 4) push_dataset_hf refuses if mocked remote repo contains README.md
    fake_api = _FakeHfApi(
        remote_files={"applewen/loopmind-datasets": {"README.md": 99}}
    )
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token=None: fake_api)
    with pytest.raises(RuntimeError, match="Remote NO-README"):
        bucket_hf.run_push_pipeline(
            data_root=data_root,
            repo_id="applewen/loopmind-datasets",
            push_tokenizer=True,
            dry_run=False,
        )


# ---------------------------------------------------------------------------
# 2. Posttrain Upload Plan, Isolation, Causal Audit & Mocked Upload
# ---------------------------------------------------------------------------


def test_posttrain_upload_plan_touches_only_posttrain_and_preserves_live_dirs(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    post_dir = _build_synthetic_posttrain_tree(data_root)

    plan, manifest = stage_hf.build_posttrain_upload_plan(post_dir)
    remote_paths = [item["remote_path"] for item in plan]
    assert remote_paths
    assert all(rp.startswith("posttrain/") for rp in remote_paths)
    assert "posttrain/sft_train.jsonl" in remote_paths
    assert "posttrain/grpo_train.jsonl" in remote_paths
    assert "posttrain/dpo_train.jsonl" in remote_paths
    assert "posttrain/raw/sft_train_raw.jsonl" in remote_paths

    forbidden_prefixes = ("buckets/", "tokenizer/", "search_agent/", "specialty/", "dataset_manifest.json")
    assert not any(rp.startswith(forbidden_prefixes) for rp in remote_paths)

    assert manifest["model"] == "LoopMind-1.3B"
    assert manifest["vocab_size"] == 49152
    assert manifest["no_readme_enforced"] is True
    assert "buckets/*" in manifest["preserved_untouched_paths"]
    assert "tokenizer/" in manifest["preserved_untouched_paths"]


def test_audit_tokenized_jsonl_accepts_shifted_and_rejects_unshifted_and_bools(tmp_path: Path) -> None:
    good_sft = tmp_path / "good_sft.jsonl"
    bad_sft = tmp_path / "bad_sft.jsonl"
    good_dpo = tmp_path / "good_dpo.jsonl"
    bad_dpo = tmp_path / "bad_dpo.jsonl"
    bool_sft = tmp_path / "bool_sft.jsonl"

    _write_jsonl(good_sft, [_make_shifted_sft_row([3, 10, 11, 12, 13, 4])])
    _write_jsonl(bad_sft, [_make_unshifted_sft_row([3, 10, 11, 12, 13, 4])])
    _write_jsonl(good_dpo, [_make_shifted_dpo_row([3, 10, 11, 12, 4], [3, 10, 20, 21, 4])])
    unshifted = _make_unshifted_sft_row([3, 10, 11, 12, 4])
    _write_jsonl(
        bad_dpo,
        [
            {
                "chosen_input_ids": unshifted["input_ids"],
                "chosen_labels": unshifted["labels"],
                "rejected_input_ids": unshifted["input_ids"],
                "rejected_labels": unshifted["labels"],
            }
        ],
    )
    _write_jsonl(bool_sft, [{"input_ids": [True, 20], "labels": [20, -100]}])

    assert ds_audit.audit_tokenized_jsonl(good_sft, kind="sft", vocab_size=49152)["ok"] is True
    assert ds_audit.audit_tokenized_jsonl(bad_sft, kind="sft", vocab_size=49152)["ok"] is False
    assert ds_audit.audit_tokenized_jsonl(good_dpo, kind="dpo", vocab_size=49152)["ok"] is True
    assert ds_audit.audit_tokenized_jsonl(bad_dpo, kind="dpo", vocab_size=49152)["ok"] is False
    assert ds_audit.audit_tokenized_jsonl(bool_sft, kind="sft", vocab_size=49152)["ok"] is False


def test_mocked_push_posttrain_stage_dataset_preserves_buckets_and_verifies_remote(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    post_dir = _build_synthetic_posttrain_tree(data_root)

    dry_res = stage_hf.push_posttrain_stage_dataset(post_dir, dry_run=True)
    assert dry_res["dry_run"] is True
    assert dry_res["planned_files"] == 11
    assert dry_res["manifest"]["no_readme_enforced"] is True

    api = _FakeHfApi(
        remote_files={
            "applewen/loopmind-datasets": {
                "buckets/bucket_000/BUCKET_READY.json": 123,
                "tokenizer/tokenizer.json": 456,
            }
        }
    )
    live_res = stage_hf.push_posttrain_stage_dataset(
        post_dir,
        dry_run=False,
        verify_remote=True,
        api=api,
    )
    uploaded = {u["path_in_repo"] for u in api.uploaded_files}
    assert "stage_dataset_manifest.json" in uploaded
    assert "posttrain/sft_train.jsonl" in uploaded
    assert "posttrain/grpo_train.jsonl" in uploaded
    assert "posttrain/dpo_train.jsonl" in uploaded
    assert "posttrain/raw/sft_train_raw.jsonl" in uploaded
    assert not any("readme" in p.lower() for p in uploaded)
    # Pre-existing buckets/ and tokenizer/ remain untouched
    assert api.remote_files["applewen/loopmind-datasets"]["buckets/bucket_000/BUCKET_READY.json"] == 123
    assert api.remote_files["applewen/loopmind-datasets"]["tokenizer/tokenizer.json"] == 456
    assert live_res["no_readme_verified"] is True


# ---------------------------------------------------------------------------
# 3. Zero Secrets Check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        "scripts/push_stage_datasets_hf.py",
        "scripts/push_dataset_hf.py",
        "scripts/colab_hub_train_ctl.py",
        "scripts/ingest_corpus.py",
        "scripts/curate_corpus_modelscope.py",
        "src/myllm/data/corpus_hygiene.py",
        "data/DATASET_MAP.json",
        "doc/DATA_LAYOUT.md",
        "doc/TRAINING_AND_DATA_WORKFLOW.md",
    ],
)
def test_zero_secrets_in_upload_scripts_and_manifests(rel_path: str) -> None:
    path = _REPO_ROOT / rel_path
    assert path.is_file(), f"Missing expected file: {path}"
    text = path.read_text(encoding="utf-8")

    # Allow documentation placeholder hf_xxxx... / ms-xxxx... only if literally repeated 'x'
    hf_tokens = [t for t in re.findall(r"hf_[A-Za-z0-9]{8,}", text) if set(t[3:]) != {"x"}]
    assert not hf_tokens, f"Found HF token literal in {rel_path}: {hf_tokens}"

    ms_tokens = [
        t for t in re.findall(r"ms-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", text)
    ]
    assert not ms_tokens, f"Found ModelScope token literal in {rel_path}: {ms_tokens}"

    emails = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    assert not emails, f"Found email literal in {rel_path}: {emails}"

    pw_matches = re.findall(r"(?i)(password|passwd|secret_key)\s*[:=]\s*[\"'][^\"']{4,}[\"']", text)
    assert not pw_matches, f"Found hardcoded password/secret in {rel_path}: {pw_matches}"


# ---------------------------------------------------------------------------
# 4. Doc & Config Alignment Checks (Sole Official V1: LoopMind-1.3B, Zero LoRA)
# ---------------------------------------------------------------------------


def test_dataset_map_json_schema_and_stage_alignment() -> None:
    map_path = _REPO_ROOT / "data" / "DATASET_MAP.json"
    assert map_path.is_file()
    data = json.loads(map_path.read_text(encoding="utf-8"))

    assert data["policy"]["pure_full_parameter"] is True
    assert data["policy"]["zero_canned_think_templates"] is True
    v1 = data["v1"]
    assert "v2" not in data
    assert v1["model_name"] == "LoopMind-1.3B"
    assert v1["exact_params"] == 1302395957
    assert v1["vocab_size"] == 49152
    assert v1["hf_repo"] == "applewen/loopmind-datasets"
    assert v1["private"] is False
    assert v1["no_readme_ckpts"] is True
    assert v1["yaml_only_dataset_card"] is True

    assert {"tokenizer", "stage1a", "stage1b", "stage1c", "stage2", "stage3", "stage4"}.issubset(
        set(v1["stages"].keys())
    )


def test_docs_and_readme_alignment_and_zero_lora_policy() -> None:
    workflow_path = _REPO_ROOT / "doc" / "TRAINING_AND_DATA_WORKFLOW.md"
    assert workflow_path.is_file()
    wf_text = workflow_path.read_text(encoding="utf-8")
    assert "LoopMind-1.3B" in wf_text
    assert "prepare_posttrain.py" in wf_text
    assert "train_grpo.py" in wf_text
    assert "loopmind_1.3b_posttrain.yaml" in wf_text

    data_layout_path = _REPO_ROOT / "doc" / "DATA_LAYOUT.md"
    assert data_layout_path.is_file()
    layout_text = data_layout_path.read_text(encoding="utf-8")
    assert "DATASET_MAP.json" in layout_text
    assert "push_stage_datasets_hf.py" in layout_text
    assert "grpo_{train,val}.jsonl" in layout_text

    readme_text = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
    scripts_readme_text = (_REPO_ROOT / "scripts" / "README.md").read_text(encoding="utf-8")

    assert "LoopMind-1.3B" in readme_text
    assert "loopmind_1.3b_posttrain.yaml" in readme_text
    assert "train_grpo.py" in readme_text
    assert "push_stage_datasets_hf.py" in readme_text
    assert "doc/DATA_LAYOUT.md" in readme_text
    assert "data/DATASET_MAP.json" in readme_text
    assert "peft" not in readme_text.lower() or "无 LoRA/PEFT" in readme_text or "零 LoRA/PEFT" in readme_text

    assert "train_grpo.py" in scripts_readme_text
    assert "prepare_posttrain.py" in scripts_readme_text
    assert "prepare_pretrain_buckets.py" in scripts_readme_text
    assert "audit_datasets.py" in scripts_readme_text
    assert "push_stage_datasets_hf.py" in scripts_readme_text
    assert "calibrate_inference_presets.py" in scripts_readme_text
    assert "DATA_LAYOUT.md" in scripts_readme_text

    # Zero README* files under data/posttrain/ if present
    posttrain_dir = _REPO_ROOT / "data" / "posttrain"
    if posttrain_dir.is_dir():
        found_readmes = [
            str(p.relative_to(_REPO_ROOT))
            for p in posttrain_dir.rglob("*")
            if p.is_file() and p.name.lower().startswith("readme")
        ]
        assert not found_readmes, f"Forbidden README* files under data/posttrain/: {found_readmes}"
