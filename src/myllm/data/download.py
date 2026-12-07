from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Callable, Dict, Iterable, List, Optional

import requests

from myllm.config import DataConfig


@dataclass(frozen=True)
class DatasetFileSpec:
    stage: str
    lang: str
    dataset_id: str
    remote_path: str
    local_rel_path: str

    @property
    def namespace(self) -> str:
        return self.dataset_id.split("/", 1)[0]

    @property
    def dataset_name(self) -> str:
        return self.dataset_id.split("/", 1)[1]


def build_dataset_specs(cfg: DataConfig) -> List[DatasetFileSpec]:
    specs: List[DatasetFileSpec] = []

    # Pretrain ZH: opencsg/Fineweb-Edu-Chinese-V2.1 (first N shards)
    for i in range(cfg.fineweb_zh_shards):
        remote = f"4_5/{i:06d}.parquet"
        specs.append(
            DatasetFileSpec(
                stage="pretrain",
                lang="zh",
                dataset_id="opencsg/Fineweb-Edu-Chinese-V2.1",
                remote_path=remote,
                local_rel_path=f"pretrain/fineweb_zh/{i:06d}.parquet",
            )
        )

    # Pretrain EN: HuggingFaceTB/cosmopedia-100k
    for shard in (
        "data/train-00000-of-00002.parquet",
        "data/train-00001-of-00002.parquet",
    ):
        name = Path(shard).name
        specs.append(
            DatasetFileSpec(
                stage="pretrain",
                lang="en",
                dataset_id="HuggingFaceTB/cosmopedia-100k",
                remote_path=shard,
                local_rel_path=f"pretrain/cosmopedia_100k/{name}",
            )
        )

    # Pretrain EN: HuggingFaceTB/cosmopedia (khanacademy)
    specs.append(
        DatasetFileSpec(
            stage="pretrain",
            lang="en",
            dataset_id="HuggingFaceTB/cosmopedia",
            remote_path="data/khanacademy/train-00000-of-00001.parquet",
            local_rel_path="pretrain/cosmopedia_khanacademy/train-00000-of-00001.parquet",
        )
    )

    # Optional Pretrain EN: HuggingFaceTB/cosmopedia (openstax textbooks)
    if cfg.include_cosmopedia_openstax:
        for shard in (
            "data/openstax/train-00000-of-00002.parquet",
            "data/openstax/train-00001-of-00002.parquet",
        ):
            name = Path(shard).name
            specs.append(
                DatasetFileSpec(
                    stage="pretrain",
                    lang="en",
                    dataset_id="HuggingFaceTB/cosmopedia",
                    remote_path=shard,
                    local_rel_path=f"pretrain/cosmopedia_openstax/{name}",
                )
            )

    # Optional Pretrain EN: HuggingFaceTB/cosmopedia (wikihow practical guides)
    if cfg.include_cosmopedia_wikihow:
        for shard in (
            "data/wikihow/train-00000-of-00002.parquet",
            "data/wikihow/train-00001-of-00002.parquet",
        ):
            name = Path(shard).name
            specs.append(
                DatasetFileSpec(
                    stage="pretrain",
                    lang="en",
                    dataset_id="HuggingFaceTB/cosmopedia",
                    remote_path=shard,
                    local_rel_path=f"pretrain/cosmopedia_wikihow/{name}",
                )
            )

    # Optional Pretrain EN: Salesforce/wikitext
    if cfg.include_wikitext:
        specs.append(
            DatasetFileSpec(
                stage="pretrain",
                lang="en",
                dataset_id="Salesforce/wikitext",
                remote_path="wikitext-103-raw-v1/train-00000-of-00002.parquet",
                local_rel_path="pretrain/wikitext/train-00000-of-00002.parquet",
            )
        )

    # SFT ZH: AI-ModelScope/alpaca-gpt4-data-zh
    specs.append(
        DatasetFileSpec(
            stage="sft",
            lang="zh",
            dataset_id="AI-ModelScope/alpaca-gpt4-data-zh",
            remote_path="train.csv",
            local_rel_path="sft/alpaca_zh/train.csv",
        )
    )

    # SFT EN: AI-ModelScope/alpaca-gpt4-data-en
    specs.append(
        DatasetFileSpec(
            stage="sft",
            lang="en",
            dataset_id="AI-ModelScope/alpaca-gpt4-data-en",
            remote_path="train.csv",
            local_rel_path="sft/alpaca_en/train.csv",
        )
    )

    # SFT ZH/EN: BAAI/Infinity-Instruct (first shard)
    specs.append(
        DatasetFileSpec(
            stage="sft",
            lang="bilingual",
            dataset_id="BAAI/Infinity-Instruct",
            remote_path="0625/train-00000-of-00007.parquet",
            local_rel_path="sft/infinity_instruct/train-00000-of-00007.parquet",
        )
    )

    # Optional DPO ZH/EN: AI-ModelScope/hh_rlhf_cn (disabled by default due to refusal noise)
    if cfg.include_hh_rlhf_cn:
        for fname, lang in (
            ("helpful_base_cn_train.jsonl", "zh"),
            ("helpful_base_en_train.jsonl", "en"),
            ("harmless_base_cn_train.jsonl", "zh"),
            ("harmless_base_en_train.jsonl", "en"),
        ):
            specs.append(
                DatasetFileSpec(
                    stage="dpo",
                    lang=lang,
                    dataset_id="AI-ModelScope/hh_rlhf_cn",
                    remote_path=fname,
                    local_rel_path=f"dpo/hh_rlhf_cn/{fname}",
                )
            )

    # DPO ZH/EN: BAAI/Infinity-Preference (high-quality modern preference pairs)
    if cfg.include_infinity_preference:
        specs.append(
            DatasetFileSpec(
                stage="dpo",
                lang="bilingual",
                dataset_id="BAAI/Infinity-Preference",
                remote_path="train-00000-of-00001.parquet",
                local_rel_path="dpo/infinity_preference/train-00000-of-00001.parquet",
            )
        )

    # DPO ZH: AI-ModelScope/zhihu_rlhf_3k (native Chinese Zhihu Q&A preference pairs)
    if cfg.include_zhihu_rlhf:
        specs.append(
            DatasetFileSpec(
                stage="dpo",
                lang="zh",
                dataset_id="AI-ModelScope/zhihu_rlhf_3k",
                remote_path="zhihu_3k_rlfh.tsv",
                local_rel_path="dpo/zhihu_rlhf_3k/zhihu_3k_rlfh.tsv",
            )
        )

    # DPO EN: AI-ModelScope/orca_dpo_pairs
    specs.append(
        DatasetFileSpec(
            stage="dpo",
            lang="en",
            dataset_id="AI-ModelScope/orca_dpo_pairs",
            remote_path="orca_rlhf.jsonl",
            local_rel_path="dpo/orca_dpo_pairs/orca_rlhf.jsonl",
        )
    )

    return specs


def resolve_modelscope_url(
    file_path: str,
    dataset_name: str,
    namespace: str,
    revision: str = "master",
    api: Optional[object] = None,
) -> str:
    if api is None:
        from modelscope.hub.api import HubApi

        api = HubApi()
    return api.get_dataset_file_url(
        file_name=file_path,
        dataset_name=dataset_name,
        namespace=namespace,
        revision=revision,
    )


def _parse_total_from_content_range(header_val: Optional[str]) -> Optional[int]:
    if not header_val or "/" not in header_val:
        return None
    total_str = header_val.rsplit("/", 1)[-1].strip()
    if total_str == "*" or not total_str.isdigit():
        return None
    return int(total_str)


def _head_remote_size(
    session: requests.Session,
    url: str,
    timeout: int,
) -> Optional[int]:
    try:
        resp = session.head(url, allow_redirects=True, timeout=timeout)
        if resp.status_code < 400:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit():
                return int(cl)
    except requests.RequestException:
        return None
    return None


def download_file(
    url: str,
    dest_path: str | Path,
    timeout: int = 30,
    max_retries: int = 5,
    chunk_size: int = 1024 * 1024,
    expected_size: Optional[int] = None,
    verify_existing: bool = True,
    session: Optional[requests.Session] = None,
    backoff_base: float = 1.0,
) -> Path:
    """Download a file with HTTP Range resume via `*.part` and atomic `os.replace()`."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    done_marker = dest.with_name(dest.name + ".done")

    own_session = session is None
    sess = session or requests.Session()

    try:
        # Check if verified destination already exists
        if dest.exists() and dest.stat().st_size > 0:
            local_size = dest.stat().st_size
            if expected_size is not None:
                if local_size == expected_size:
                    return dest
            elif not verify_existing:
                return dest
            else:
                remote_size = _head_remote_size(sess, url, timeout=timeout)
                if remote_size is not None:
                    if local_size == remote_size:
                        done_marker.write_text(str(local_size), encoding="utf-8")
                        return dest
                elif done_marker.exists():
                    return dest

        last_err: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                existing_bytes = part.stat().st_size if part.exists() else 0
                headers: Dict[str, str] = {}
                if existing_bytes > 0:
                    headers["Range"] = f"bytes={existing_bytes}-"

                with sess.get(
                    url,
                    headers=headers,
                    stream=True,
                    timeout=timeout,
                    allow_redirects=True,
                ) as resp:
                    if resp.status_code == 416:
                        total = _parse_total_from_content_range(
                            resp.headers.get("Content-Range")
                        )
                        if total is not None and existing_bytes == total and total > 0:
                            os.replace(part, dest)
                            done_marker.write_text(str(total), encoding="utf-8")
                            return dest
                        if part.exists():
                            part.unlink()
                        existing_bytes = 0
                        continue

                    resp.raise_for_status()

                    if resp.status_code == 206 and existing_bytes > 0:
                        mode = "ab"
                        total_size = _parse_total_from_content_range(
                            resp.headers.get("Content-Range")
                        )
                        if total_size is None:
                            cl = resp.headers.get("Content-Length")
                            if cl and cl.isdigit():
                                total_size = existing_bytes + int(cl)
                    else:
                        # Full 200 response (either fresh start or server ignored Range)
                        mode = "wb"
                        existing_bytes = 0
                        cl = resp.headers.get("Content-Length")
                        total_size = int(cl) if (cl and cl.isdigit()) else expected_size

                    written = existing_bytes
                    with part.open(mode) as f:
                        for chunk in resp.iter_content(chunk_size=chunk_size):
                            if chunk:
                                f.write(chunk)
                                written += len(chunk)

                if total_size is not None and written != total_size:
                    raise IOError(
                        f"Incomplete download for {dest.name}: got {written} != expected {total_size}"
                    )
                if expected_size is not None and written != expected_size:
                    raise IOError(
                        f"Size mismatch for {dest.name}: got {written} != expected {expected_size}"
                    )

                os.replace(part, dest)
                done_marker.write_text(str(dest.stat().st_size), encoding="utf-8")
                return dest
            except (requests.RequestException, IOError, OSError) as exc:
                last_err = exc
                if attempt + 1 < max_retries:
                    time.sleep(backoff_base * (2 ** attempt))

        raise RuntimeError(
            f"Failed to download {url} -> {dest} after {max_retries} attempts: {last_err}"
        )
    finally:
        if own_session:
            sess.close()


def download_dataset_files(
    specs: Iterable[DatasetFileSpec],
    raw_dir: str | Path,
    max_workers: int = 4,
    timeout: int = 30,
    max_retries: int = 5,
    url_resolver: Optional[Callable[[str, str, str], str]] = None,
) -> List[Path]:
    raw_root = Path(raw_dir)
    raw_root.mkdir(parents=True, exist_ok=True)
    spec_list = list(specs)
    if not spec_list:
        return []

    if url_resolver is None:
        from modelscope.hub.api import HubApi

        api = HubApi()

        def _resolve(file_path: str, dataset_name: str, namespace: str) -> str:
            return resolve_modelscope_url(
                file_path=file_path,
                dataset_name=dataset_name,
                namespace=namespace,
                api=api,
            )

        url_resolver = _resolve

    def _download_one(spec: DatasetFileSpec) -> Path:
        dest = raw_root / spec.local_rel_path
        done_marker = dest.with_name(dest.name + ".done")
        if dest.exists() and dest.stat().st_size > 0 and done_marker.exists():
            return dest
        url = url_resolver(spec.remote_path, spec.dataset_name, spec.namespace)
        return download_file(
            url=url,
            dest_path=dest,
            timeout=timeout,
            max_retries=max_retries,
        )

    results: List[Optional[Path]] = [None] * len(spec_list)
    workers = max(1, min(max_workers, len(spec_list)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_idx = {
            pool.submit(_download_one, spec): idx for idx, spec in enumerate(spec_list)
        }
        for fut in as_completed(future_to_idx):
            idx = future_to_idx[fut]
            results[idx] = fut.result()

    return [p for p in results if p is not None]


def download_all_datasets(
    cfg: DataConfig,
    stages: Optional[Iterable[str]] = None,
) -> Dict[str, List[Path]]:
    specs = build_dataset_specs(cfg)
    if stages is not None:
        allowed = set(stages)
        specs = [s for s in specs if s.stage in allowed]

    by_stage: Dict[str, List[DatasetFileSpec]] = {}
    for s in specs:
        by_stage.setdefault(s.stage, []).append(s)

    downloaded: Dict[str, List[Path]] = {}
    for stage, stage_specs in by_stage.items():
        downloaded[stage] = download_dataset_files(
            specs=stage_specs,
            raw_dir=cfg.raw_dir,
            max_workers=cfg.download_workers,
            timeout=cfg.download_timeout,
            max_retries=cfg.download_retries,
        )
    return downloaded
