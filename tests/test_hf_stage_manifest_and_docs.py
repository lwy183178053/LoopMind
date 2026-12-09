from __future__ import annotations

import json
import os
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

import push_stage_datasets_hf as stage_hf  # noqa: E402
import push_v2_dataset_hf as v2_hf  # noqa: E402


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


def _build_synthetic_v1_tree(data_root: Path) -> None:
    # Stage 1A/1B/1C minimal binaries + metas
    for rel in ("processed", "expansion/pretrain_1k", "expansion/pretrain_4k"):
        d = data_root / rel
        d.mkdir(parents=True, exist_ok=True)
        (d / "pretrain_train_tokens.bin").write_bytes(b"\x01\x00\x02\x00\x03\x00\x04\x00")
        (d / "pretrain_train_doc_ids.bin").write_bytes(b"\x00\x00\x00\x00\x01\x00\x01\x00")
        _write_json(d / "pretrain_train_meta.json", {"seq_len": 1024, "num_blocks": 1})
        (d / "pretrain_val_tokens.bin").write_bytes(b"\x05\x00\x06\x00")
        (d / "pretrain_val_doc_ids.bin").write_bytes(b"\x00\x00\x00\x00")
        _write_json(d / "pretrain_val_meta.json", {"seq_len": 1024, "num_blocks": 1})

    # Tokenizer
    tok_dir = data_root / "tokenizer"
    _write_json(tok_dir / "tokenizer.json", {"model": {"vocab": {"<|pad|>": 0, "<|eos|>": 2}}})
    _write_json(tok_dir / "tokenizer_config.json", {"vocab_size": 32832})

    # Stage 2/3 v1_clean_sft_4k + simulated pretrain_train_* files (plus symlink if allowed)
    v1_clean = data_root / "v1_clean_sft_4k"
    sft_rows = [
        _make_shifted_sft_row([3, 10, 11, 12, 13, 4]),
        _make_shifted_sft_row([3, 20, 21, 22, 23, 4]),
    ]
    dpo_rows = [
        _make_shifted_dpo_row([3, 10, 11, 12, 13, 4], [3, 10, 14, 15, 16, 4]),
    ]
    _write_jsonl(v1_clean / "sft_train.jsonl", sft_rows)
    _write_jsonl(v1_clean / "sft_val.jsonl", sft_rows[:1])
    _write_jsonl(v1_clean / "dpo_train.jsonl", dpo_rows)
    _write_jsonl(v1_clean / "dpo_val.jsonl", dpo_rows)
    _write_json(v1_clean / "manifest.json", {"sft_train": len(sft_rows), "bad_align": 0})

    # Simulate the Windows symlinked pretrain_train_* files inside v1_clean_sft_4k
    for fname in ("pretrain_train_tokens.bin", "pretrain_train_doc_ids.bin", "pretrain_train_meta.json"):
        src = data_root / "expansion" / "pretrain_4k" / fname
        dst = v1_clean / fname
        try:
            os.symlink(src, dst)
        except OSError:
            dst.write_bytes(src.read_bytes())

    # Auxiliary CoT / Tools / Specialty
    _write_jsonl(data_root / "expansion" / "cot" / "sft_cot_4k_train.jsonl", sft_rows)
    _write_jsonl(data_root / "expansion" / "tools" / "sft_tools_4k_train.jsonl", sft_rows)
    _write_jsonl(data_root / "specialty" / "tokenized_32k" / "sft_design_4k_train.jsonl", sft_rows)
    _write_json(data_root / "specialty" / "manifest.json", {"counts": 1})


def _build_synthetic_v2_tree(v2_root: Path) -> None:
    # Live/pre-existing directories that build_v2_upload_plan MUST NOT touch
    _write_json(v2_root / "tokenizer" / "tokenizer.json", {"model": {"vocab": {"<|pad|>": 0}}})
    _write_json(v2_root / "tokenizer" / "tokenizer_config.json", {"vocab_size": 49152})
    _write_json(v2_root / "bucket_000" / "BUCKET_READY.json", {"bucket_idx": 0, "files": {}})
    _write_json(v2_root / "v2_pretrain_recipe.json", {"total_tokens": 22_000_000_000})
    _write_json(v2_root / "dataset_manifest.json", {"repo_id": "applewen/loopmind-2.6B-v2-dataset"})
    _write_jsonl(
        v2_root / "search_agent" / "raw" / "search_agent_sft.jsonl",
        [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}],
    )
    _write_jsonl(
        v2_root / "specialty" / "raw" / "design_ui_sft.jsonl",
        [{"messages": [{"role": "user", "content": "ui"}, {"role": "assistant", "content": "css"}]}],
    )

    post_dir = v2_root / "v2_posttrain_clean"
    sft_rows = [
        _make_shifted_sft_row([3, 100, 101, 102, 103, 4]),
        _make_shifted_sft_row([3, 200, 201, 202, 203, 4]),
    ]
    dpo_rows = [
        _make_shifted_dpo_row([3, 100, 101, 102, 103, 4], [3, 100, 104, 105, 106, 4]),
    ]
    _write_jsonl(post_dir / "sft_train.jsonl", sft_rows)
    _write_jsonl(post_dir / "sft_val.jsonl", sft_rows[:1])
    _write_jsonl(post_dir / "dpo_train.jsonl", dpo_rows)
    _write_jsonl(post_dir / "dpo_val.jsonl", dpo_rows)

    raw_sft = [{"messages": [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！"}]}]
    raw_dpo = [{"prompt": "提问", "chosen": "严谨回答", "rejected": "胡编乱造"}]
    _write_jsonl(post_dir / "raw" / "sft_train_raw.jsonl", raw_sft)
    _write_jsonl(post_dir / "raw" / "sft_val_raw.jsonl", raw_sft)
    _write_jsonl(post_dir / "raw" / "dpo_train_raw.jsonl", raw_dpo)
    _write_jsonl(post_dir / "raw" / "dpo_val_raw.jsonl", raw_dpo)
    _write_json(post_dir / "manifest.json", {"vocab_size": 49152, "bad_align": 0})


class _FakeHfApi:
    """In-memory mock for huggingface_hub.HfApi."""

    instances: List["_FakeHfApi"] = []

    def __init__(
        self,
        token: str | None = None,
        remote_files: Dict[str, Dict[str, int]] | None = None,
        extra_list_files: Dict[str, List[str]] | None = None,
    ) -> None:
        self.token = token
        self.remote_files: Dict[str, Dict[str, int]] = remote_files or {}
        self.extra_list_files: Dict[str, List[str]] = extra_list_files or {}
        self.created_repos: List[Dict[str, Any]] = []
        self.uploaded_files: List[Dict[str, Any]] = []
        self.uploaded_folders: List[Dict[str, Any]] = []
        _FakeHfApi.instances.append(self)

    def create_repo(self, repo_id: str, repo_type: str = "dataset", private: bool = False, exist_ok: bool = True) -> None:
        self.created_repos.append(
            {"repo_id": repo_id, "repo_type": repo_type, "private": private, "exist_ok": exist_ok}
        )
        self.remote_files.setdefault(repo_id, {})

    def list_repo_tree(self, repo_id: str, repo_type: str = "dataset", recursive: bool = True):
        files_map = self.remote_files.get(repo_id, {})
        return [SimpleNamespace(path=p, size=sz) for p, sz in sorted(files_map.items())]

    def list_repo_files(self, repo_id: str, repo_type: str = "dataset") -> List[str]:
        files = set(self.remote_files.get(repo_id, {}).keys())
        files.update(self.extra_list_files.get(repo_id, []))
        return sorted(files)

    def upload_file(
        self,
        path_or_fileobj: str,
        path_in_repo: str,
        repo_id: str,
        repo_type: str = "dataset",
        commit_message: str = "",
    ) -> None:
        size = Path(path_or_fileobj).stat().st_size
        self.remote_files.setdefault(repo_id, {})[path_in_repo] = size
        self.uploaded_files.append(
            {
                "repo_id": repo_id,
                "path_in_repo": path_in_repo,
                "local_path": path_or_fileobj,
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
# 1. NO-README.md Guard in BOTH push_v2_dataset_hf.py & push_stage_datasets_hf.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mod", [v2_hf, stage_hf])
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
            repo_id="applewen/loopmind-2.6B-v2-dataset",
        )


@pytest.mark.parametrize("mod", [v2_hf, stage_hf])
def test_validate_no_readme_in_paths_accepts_manifests_and_data(mod: Any) -> None:
    mod.validate_no_readme_in_paths(
        [
            "stage_dataset_manifest.json",
            "dataset_manifest.json",
            "posttrain/sft_train.jsonl",
            "posttrain/raw/dpo_val_raw.jsonl",
            "posttrain/manifest.json",
        ],
        repo_id="applewen/loopmind-2.6B-v2-dataset",
    )


@pytest.mark.parametrize("mod", [v2_hf, stage_hf])
def test_verify_no_remote_readme_fails_when_remote_has_readme(mod: Any) -> None:
    api_bad = _FakeHfApi(
        remote_files={
            "applewen/loopmind-2.6B-v2-dataset": {
                "posttrain/sft_train.jsonl": 100,
                "posttrain/README.md": 42,
            }
        }
    )
    with pytest.raises(RuntimeError, match="NO-README"):
        mod.verify_no_remote_readme(api_bad, "applewen/loopmind-2.6B-v2-dataset")

    api_ok = _FakeHfApi(
        remote_files={
            "applewen/loopmind-2.6B-v2-dataset": {
                "buckets/bucket_000/BUCKET_READY.json": 120,
                "posttrain/sft_train.jsonl": 100,
                "stage_dataset_manifest.json": 250,
            }
        }
    )
    files = mod.verify_no_remote_readme(api_ok, "applewen/loopmind-2.6B-v2-dataset")
    assert "stage_dataset_manifest.json" in files


def test_stage_upload_and_v2_push_refuse_staged_or_remote_readme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_root = tmp_path / "data"
    v2_root = tmp_path / "data_v2"
    _build_synthetic_v1_tree(v1_root)
    _build_synthetic_v2_tree(v2_root)

    # 1) Staged README.md inside v2_posttrain_clean/ blocks push_stage_datasets_hf BEFORE any upload
    readme_staged = v2_root / "v2_posttrain_clean" / "README.md"
    readme_staged.write_text("# forbidden", encoding="utf-8")
    called = False

    def fail_if_called(token=None):
        nonlocal called
        called = True
        return _FakeHfApi(token=token)

    with pytest.raises(ValueError, match="NO-README"):
        stage_hf.run_stage_upload(
            repo="v2",
            data_root=v1_root,
            v2_data_root=v2_root,
            dry_run=False,
            api_factory=fail_if_called,
        )
    assert called is False
    readme_staged.unlink()

    # 2) Remote repo already containing readme.md causes post-upload verification failure in run_stage_upload
    def api_with_remote_readme(token=None):
        return _FakeHfApi(
            token=token,
            remote_files={"applewen/loopmind-2.6B-v2-dataset": {"readme.md": 12}},
        )

    with pytest.raises(RuntimeError, match="Remote NO-README"):
        stage_hf.run_stage_upload(
            repo="v2",
            data_root=v1_root,
            v2_data_root=v2_root,
            dry_run=False,
            api_factory=api_with_remote_readme,
        )

    # 3) push_v2_dataset_hf refuses staged README.md inside tokenizer/ before touching HfApi
    tok_readme = v2_root / "tokenizer" / "README.md"
    tok_readme.write_text("forbidden", encoding="utf-8")
    with pytest.raises(ValueError, match="NO-README"):
        v2_hf.run_push_pipeline(
            data_root=v2_root,
            repo_id="applewen/loopmind-2.6B-v2-dataset",
            push_tokenizer=True,
            dry_run=True,
        )
    tok_readme.unlink()

    # 4) push_v2_dataset_hf refuses if mocked remote repo contains README.md
    fake_api = _FakeHfApi(
        remote_files={"applewen/loopmind-2.6B-v2-dataset": {"README.md": 99}}
    )
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token=None: fake_api)
    with pytest.raises(RuntimeError, match="Remote NO-README"):
        v2_hf.run_push_pipeline(
            data_root=v2_root,
            repo_id="applewen/loopmind-2.6B-v2-dataset",
            push_tokenizer=True,
            dry_run=False,
        )


# ---------------------------------------------------------------------------
# 2. V1 Symlink Exclusion, V2 Isolation, Skip Logic, Causal Check & Mocked Upload
# ---------------------------------------------------------------------------


def test_v1_upload_plan_excludes_symlinks_and_records_replay_source(tmp_path: Path) -> None:
    v1_root = tmp_path / "data"
    _build_synthetic_v1_tree(v1_root)

    plan = stage_hf.build_v1_upload_plan(data_root=v1_root, stages=["stage2", "stage3"])
    remote_paths = [item["remote_path"] for item in plan]
    assert remote_paths == [
        "stage2_clean_sft_4k/manifest.json",
        "stage2_clean_sft_4k/sft_train.jsonl",
        "stage2_clean_sft_4k/sft_val.jsonl",
        "stage3_clean_dpo_4k/dpo_train.jsonl",
        "stage3_clean_dpo_4k/dpo_val.jsonl",
    ]
    assert not any("pretrain_train_" in rp for rp in remote_paths)

    manifest = stage_hf.build_stage_dataset_manifest(
        repo_kind="v1",
        repo_id="applewen/loopmind-325M-v1-dataset",
        plan=plan,
    )
    assert manifest["private"] is True
    assert manifest["vocab_size"] == 32832
    assert manifest["replay_4k_source"] == "stage1c_4k/"
    assert set(stage_hf.V1_SYMLINK_EXCLUDED_FILES).issubset(set(manifest["symlinks_excluded"]))
    assert manifest["stage_mapping"]["stage2"] == "stage2_clean_sft_4k/"
    assert manifest["stage_mapping"]["stage3"] == "stage3_clean_dpo_4k/"


def test_v2_upload_plan_touches_only_posttrain_and_preserves_live_dirs(tmp_path: Path) -> None:
    v2_root = tmp_path / "data_v2"
    _build_synthetic_v2_tree(v2_root)

    plan = stage_hf.build_v2_upload_plan(data_v2_root=v2_root)
    remote_paths = [item["remote_path"] for item in plan]
    assert remote_paths
    assert all(rp.startswith("posttrain/") for rp in remote_paths)
    forbidden_prefixes = ("buckets/", "tokenizer/", "search_agent/", "specialty/", "v2_pretrain_recipe.json", "dataset_manifest.json")
    assert not any(rp.startswith(forbidden_prefixes) for rp in remote_paths)

    manifest = stage_hf.build_stage_dataset_manifest(
        repo_kind="v2",
        repo_id="applewen/loopmind-2.6B-v2-dataset",
        plan=plan,
    )
    assert manifest["private"] is False
    assert manifest["vocab_size"] == 49152
    assert manifest["no_readme_policy"] is True
    assert "buckets/*" in manifest["preserved_untouched_paths"]
    assert "tokenizer/" in manifest["preserved_untouched_paths"]
    assert "v2_pretrain_recipe.json" in manifest["preserved_untouched_paths"]


def test_filter_upload_plan_skip_existing_byte_size_logic(tmp_path: Path) -> None:
    f1 = tmp_path / "a.jsonl"
    f2 = tmp_path / "b.jsonl"
    f3 = tmp_path / "c.jsonl"
    f1.write_bytes(b"12345")
    f2.write_bytes(b"12345678")
    f3.write_bytes(b"abc")

    plan = [
        {"stage": "stage2", "local_path": f1, "remote_path": "posttrain/a.jsonl", "bytes": 5, "kind": "tokenized_jsonl"},
        {"stage": "stage2", "local_path": f2, "remote_path": "posttrain/b.jsonl", "bytes": 8, "kind": "tokenized_jsonl"},
        {"stage": "stage2", "local_path": f3, "remote_path": "posttrain/c.jsonl", "bytes": 3, "kind": "tokenized_jsonl"},
    ]
    remote_sizes = {
        "posttrain/a.jsonl": 5,   # exact match -> skip
        "posttrain/b.jsonl": 99,  # mismatch -> re-upload
        # posttrain/c.jsonl missing -> upload
    }
    to_upload, skipped = stage_hf.filter_upload_plan_skip_existing(plan, remote_sizes, skip_existing=True)
    assert [x["remote_path"] for x in skipped] == ["posttrain/a.jsonl"]
    assert [x["remote_path"] for x in to_upload] == ["posttrain/b.jsonl", "posttrain/c.jsonl"]

    all_up, none_skip = stage_hf.filter_upload_plan_skip_existing(plan, remote_sizes, skip_existing=False)
    assert len(all_up) == 3
    assert none_skip == []


def test_verify_causal_alignment_jsonl_accepts_shifted_and_rejects_unshifted(tmp_path: Path) -> None:
    good_sft = tmp_path / "good_sft.jsonl"
    bad_sft = tmp_path / "bad_sft.jsonl"
    good_dpo = tmp_path / "good_dpo.jsonl"
    bad_dpo = tmp_path / "bad_dpo.jsonl"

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

    res_sft = stage_hf.verify_causal_alignment_jsonl(good_sft, vocab_size=32832, max_bad=0)
    assert res_sft["bad_align"] == 0
    assert res_sft["kind"] == "sft"

    res_dpo = stage_hf.verify_causal_alignment_jsonl(good_dpo, vocab_size=49152, max_bad=0)
    assert res_dpo["bad_align"] == 0
    assert res_dpo["kind"] == "dpo"

    with pytest.raises(ValueError, match="Causal alignment check failed"):
        stage_hf.verify_causal_alignment_jsonl(bad_sft, vocab_size=32832, max_bad=0)
    with pytest.raises(ValueError, match="Causal alignment check failed"):
        stage_hf.verify_causal_alignment_jsonl(bad_dpo, vocab_size=49152, max_bad=0)


def test_verify_causal_alignment_rejects_bool_tokens_and_unshifted_tails(tmp_path: Path) -> None:
    # 1) Python bool tokens must be rejected (bool is a subclass of int in Python)
    assert stage_hf._check_causal_pair([True, 20], [-100, 20], vocab_size=32832) == 1
    assert stage_hf._check_causal_pair([False, 20], [20, -100], vocab_size=32832) == 1
    assert stage_hf._check_causal_pair([10, 20], [True, -100], vocab_size=32832) == 1

    bool_jsonl = tmp_path / "bool_tokens.jsonl"
    _write_jsonl(bool_jsonl, [{"input_ids": [True, 20], "labels": [20, -100]}])
    with pytest.raises(ValueError, match="Causal alignment check failed"):
        stage_hf.verify_causal_alignment_jsonl(bool_jsonl, vocab_size=32832, max_bad=0)

    # 2) Degenerate single-token unshifted tail must be rejected
    assert stage_hf._check_causal_pair([10, 11, 12, 13], [-100, -100, -100, 13], vocab_size=32832) == 1

    unshifted_tail_jsonl = tmp_path / "unshifted_tail.jsonl"
    _write_jsonl(unshifted_tail_jsonl, [{"input_ids": [10, 11, 12, 13], "labels": [-100, -100, -100, 13]}])
    with pytest.raises(ValueError, match="Causal alignment check failed"):
        stage_hf.verify_causal_alignment_jsonl(unshifted_tail_jsonl, vocab_size=32832, max_bad=0)

    # Sanity: properly shifted single-token response remains valid
    valid_tail_jsonl = tmp_path / "valid_tail.jsonl"
    _write_jsonl(valid_tail_jsonl, [{"input_ids": [10, 11, 12, 13], "labels": [-100, -100, 13, -100]}])
    res = stage_hf.verify_causal_alignment_jsonl(valid_tail_jsonl, vocab_size=32832, max_bad=0)
    assert res["bad_align"] == 0


def test_mocked_run_stage_upload_privacy_dry_run_and_manifest(tmp_path: Path) -> None:
    v1_root = tmp_path / "data"
    v2_root = tmp_path / "data_v2"
    _build_synthetic_v1_tree(v1_root)
    _build_synthetic_v2_tree(v2_root)

    # 1) --dry-run must NOT call api_factory
    dry_calls = 0

    def counting_factory(token=None):
        nonlocal dry_calls
        dry_calls += 1
        return _FakeHfApi(token=token)

    dry_res = stage_hf.run_stage_upload(
        repo="all",
        stages=["stage2", "stage3", "posttrain"],
        data_root=v1_root,
        v2_data_root=v2_root,
        dry_run=True,
        api_factory=counting_factory,
    )
    assert dry_calls == 0
    assert dry_res["targets"]["v1"]["private"] is True
    assert dry_res["targets"]["v2"]["private"] is False
    assert dry_res["targets"]["v1"]["manifest"]["replay_4k_source"] == "stage1c_4k/"
    assert dry_res["targets"]["v2"]["manifest"]["no_readme_policy"] is True

    # 2) Mocked live upload creates V1 private=True and V2 private=False, uploads stage_dataset_manifest.json
    api = _FakeHfApi(
        remote_files={
            "applewen/loopmind-2.6B-v2-dataset": {
                "buckets/bucket_000/BUCKET_READY.json": 123,
                "tokenizer/tokenizer.json": 456,
                "v2_pretrain_recipe.json": 789,
            }
        }
    )
    live_res = stage_hf.run_stage_upload(
        repo="all",
        stages=["stage2", "stage3", "posttrain"],
        data_root=v1_root,
        v2_data_root=v2_root,
        dry_run=False,
        verify_remote=True,
        skip_existing=True,
        api_factory=lambda token=None: api,
    )
    repo_privacy = {c["repo_id"]: c["private"] for c in api.created_repos}
    assert repo_privacy["applewen/loopmind-325M-v1-dataset"] is True
    assert repo_privacy["applewen/loopmind-2.6B-v2-dataset"] is False

    v1_uploaded = {u["path_in_repo"] for u in api.uploaded_files if u["repo_id"] == "applewen/loopmind-325M-v1-dataset"}
    v2_uploaded = {u["path_in_repo"] for u in api.uploaded_files if u["repo_id"] == "applewen/loopmind-2.6B-v2-dataset"}

    assert "stage_dataset_manifest.json" in v1_uploaded
    assert "stage2_clean_sft_4k/sft_train.jsonl" in v1_uploaded
    assert "stage3_clean_dpo_4k/dpo_train.jsonl" in v1_uploaded
    assert not any("pretrain_train_" in p for p in v1_uploaded)

    assert "stage_dataset_manifest.json" in v2_uploaded
    assert "posttrain/sft_train.jsonl" in v2_uploaded
    assert "posttrain/raw/sft_train_raw.jsonl" in v2_uploaded
    assert not any("readme" in p.lower() for p in v2_uploaded)
    # Pre-existing V2 buckets/tokenizer/recipe remain intact
    assert api.remote_files["applewen/loopmind-2.6B-v2-dataset"]["buckets/bucket_000/BUCKET_READY.json"] == 123
    assert api.remote_files["applewen/loopmind-2.6B-v2-dataset"]["tokenizer/tokenizer.json"] == 456
    assert live_res["targets"]["v1"]["remote_verification"]["verified"] is True
    assert live_res["targets"]["v2"]["remote_verification"]["verified"] is True


# ---------------------------------------------------------------------------
# 3. Zero Secrets Check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        "scripts/push_stage_datasets_hf.py",
        "scripts/push_v2_dataset_hf.py",
        "data/DATASET_MAP.json",
        "doc/DATA_LAYOUT.md",
    ],
)
def test_zero_secrets_in_upload_scripts_and_manifests(rel_path: str) -> None:
    path = _REPO_ROOT / rel_path
    assert path.is_file(), f"Missing expected file: {path}"
    text = path.read_text(encoding="utf-8")

    # No HF token literals (hf_...)
    hf_tokens = re.findall(r"hf_[A-Za-z0-9]{8,}", text)
    assert not hf_tokens, f"Found HF token literal in {rel_path}: {hf_tokens}"

    # No private email literals
    emails = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    assert not emails, f"Found email literal in {rel_path}: {emails}"

    # No hardcoded password assignments
    pw_matches = re.findall(r"(?i)(password|passwd|secret_key)\s*[:=]\s*[\"'][^\"']{4,}[\"']", text)
    assert not pw_matches, f"Found hardcoded password/secret in {rel_path}: {pw_matches}"


# ---------------------------------------------------------------------------
# 4. Doc & Config Alignment Checks
# ---------------------------------------------------------------------------


def test_dataset_map_json_schema_and_stage_alignment() -> None:
    map_path = _REPO_ROOT / "data" / "DATASET_MAP.json"
    assert map_path.is_file()
    data = json.loads(map_path.read_text(encoding="utf-8"))

    v1 = data["v1"]
    v2 = data["v2"]
    assert v1["vocab_size"] == 32832
    assert v2["vocab_size"] == 49152
    assert v1["hf_repo"] == "applewen/loopmind-325M-v1-dataset"
    assert v2["hf_repo"] == "applewen/loopmind-2.6B-v2-dataset"
    assert v1["private"] is True
    assert v2["private"] is False
    assert v2["no_readme"] is True

    assert {"tokenizer", "stage1a", "stage1b", "stage1c", "stage2", "stage3", "auxiliary"}.issubset(
        set(v1["stages"].keys())
    )
    assert {"tokenizer", "stage1a", "stage1b", "stage1c", "stage2", "stage3"}.issubset(
        set(v2["stages"].keys())
    )
    assert v1["stages"]["stage2"]["replay_4k_source"] == "stage1c_4k/"
    assert "pretrain_train_tokens.bin" not in v1["stages"]["stage2"]["explicit_files"]


def test_docs_and_readme_alignment_and_no_readme_in_data_v2() -> None:
    workflow_path = _REPO_ROOT / "doc" / "V2_LOCAL_PREP_WORKFLOW.md"
    assert workflow_path.is_file()
    wf_text = workflow_path.read_text(encoding="utf-8")
    # Must NOT claim applewen/loopmind-2.6B-v2-dataset is Private
    for line in wf_text.splitlines():
        if "applewen/loopmind-2.6B-v2-dataset" in line:
            assert "(Private)" not in line and "Private）" not in line, f"Wrong privacy label on line: {line}"
    assert "prepare_v2_posttrain.py" in wf_text
    assert "loopmind_2b_v2_posttrain.yaml" in wf_text

    data_layout_path = _REPO_ROOT / "doc" / "DATA_LAYOUT.md"
    assert data_layout_path.is_file()
    layout_text = data_layout_path.read_text(encoding="utf-8")
    assert "DATASET_MAP.json" in layout_text
    assert "push_stage_datasets_hf.py" in layout_text

    readme_text = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
    scripts_readme_text = (_REPO_ROOT / "scripts" / "README.md").read_text(encoding="utf-8")

    # README.md alignment (SPEC.md 3.3.1)
    assert "loopmind_2b_v2_posttrain.yaml" in readme_text
    assert "sft_use_lora: false" in readme_text
    assert "data/v1_clean_sft_4k" in readme_text
    assert "push_stage_datasets_hf.py" in readme_text
    assert "doc/DATA_LAYOUT.md" in readme_text
    assert "data/DATASET_MAP.json" in readme_text

    # scripts/README.md alignment (SPEC.md 3.3.2)
    assert "Full-Parameter SFT" in scripts_readme_text
    assert "sft_use_lora: false" in scripts_readme_text
    assert "audit_datasets.py" in scripts_readme_text
    assert "push_stage_datasets_hf.py" in scripts_readme_text
    assert "prepare_v1_clean_fullsft.py" in scripts_readme_text
    assert "prepare_v1_posttrain_4k.py" in scripts_readme_text
    assert "prepare_v2_posttrain.py" in scripts_readme_text
    assert "calibrate_inference_presets.py" in scripts_readme_text
    assert "DATA_LAYOUT.md" in scripts_readme_text

    # Zero README* files under data_v2/ if data_v2/ exists
    data_v2_dir = _REPO_ROOT / "data_v2"
    if data_v2_dir.is_dir():
        found_readmes = [
            str(p.relative_to(_REPO_ROOT))
            for p in data_v2_dir.rglob("*")
            if p.is_file() and p.name.lower().startswith("readme")
        ]
        assert not found_readmes, f"Forbidden README* files under data_v2/: {found_readmes}"
