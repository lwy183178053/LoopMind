from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pytest
import torch

from myllm.config import ModelConfig, load_config
from myllm.data.dpo_dataset import DPODataset
from myllm.data.pretrain_pack import PretrainDataset
from myllm.data.sft_dataset import SFTDataset
from myllm.data.tokenizer import BilingualTokenizer
from myllm.model.architecture import MyLLMLoopMoE
from myllm.model.core import ExitGate
from myllm.serve.model_manager import ModelManager
from myllm.train.lora_utils import load_base_safetensors
from myllm.train.optim import zeropower_via_newtonschulz5

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def test_real_artifacts_stage0_and_checkpoints_integrity() -> None:
    tok_path = ROOT / "data" / "tokenizer" / "tokenizer.json"
    proc_dir = ROOT / "data" / "processed"
    ckpt_root = ROOT / load_config(ROOT / "configs" / "default.yaml").train.checkpoints_dir
    if not tok_path.exists() or not (proc_dir / "pretrain_train_meta.json").exists():
        pytest.skip("Stage 0 processed artifacts not present")

    tok = BilingualTokenizer.load(ROOT / "data" / "tokenizer")
    assert tok.vocab_size in (16384, 32768, 32832)
    assert tok.pad_token_id == 0
    assert tok.bos_token_id == 1
    assert tok.eos_token_id == 2
    assert tok.im_start_token_id == 3
    assert tok.im_end_token_id == 4

    for split in ("train", "val"):
        ds = PretrainDataset(proc_dir, split=split)
        assert len(ds) > 0
        found_multi = False
        for i in range(min(len(ds), 100)):
            item = ds[i]
            d = item["doc_ids"]
            if len(torch.unique(d)) >= 2:
                found_multi = True
                diff_pos = torch.nonzero(d[:-1] != d[1:], as_tuple=False).flatten()
                for pos in diff_pos.tolist():
                    assert item["labels"][pos].item() == -100
                break
        assert found_multi, f"No multi-doc block found in pretrain {split}"

        sft = SFTDataset(proc_dir / f"sft_{split}.jsonl", max_seq_len=1024, pad_token_id=0)
        assert len(sft) > 0
        for i in range(min(len(sft), 50)):
            lbl = sft[i]["labels"]
            assert (lbl != -100).any()
            first_valid = int(torch.nonzero(lbl != -100, as_tuple=False)[0].item())
            assert first_valid > 0 and (lbl[:first_valid] == -100).all()

        dpo = DPODataset(proc_dir / f"dpo_{split}.jsonl", max_seq_len=1024)
        assert len(dpo) > 0
        for i in range(min(len(dpo), 50)):
            rec = dpo[i]
            assert (rec["chosen_labels"] != -100).any()
            assert (rec["rejected_labels"] != -100).any()

    if not (ckpt_root / "stage3" / "final").is_dir():
        pytest.skip("Stage 1-3 checkpoints not present")

    s1_final = ckpt_root / "stage1" / "final" / "model.safetensors"
    s1_latest_json = ckpt_root / "stage1" / "latest.json"
    if s1_latest_json.is_file():
        s1_latest_rel = json.loads(s1_latest_json.read_text(encoding="utf-8")).get("rel_path", "final")
        s1_step = ckpt_root / "stage1" / s1_latest_rel / "model.safetensors"
    else:
        # Slim cloud-pulled Stage 1 base only stores `stage1/final`
        s1_step = s1_final
    s2_full = ckpt_root / "stage2" / "final" / "model.safetensors"
    s2_adapter = ckpt_root / "stage2" / "final" / "adapter" / "adapter_model.safetensors"
    s3_merged = ckpt_root / "stage3" / "merged_sft_base" / "model.safetensors"
    s3_adapter = ckpt_root / "stage3" / "final" / "adapter" / "adapter_model.safetensors"

    if s2_full.is_file():
        # Full-Parameter Stage 2 SFT + Stage 3 all-linear LoRA DPO directly on stage2/final
        for p in (s1_final, s1_step, s2_full, s3_adapter):
            assert p.is_file(), f"Missing checkpoint artifact: {p}"
        assert _sha256(s1_final) == _sha256(s1_step)
        assert _sha256(s1_final) != _sha256(s2_full)
        assert s1_final.stat().st_mtime < s2_full.stat().st_mtime < s3_adapter.stat().st_mtime
    else:
        for p in (s1_final, s1_step, s2_adapter, s3_merged, s3_adapter):
            assert p.is_file(), f"Missing checkpoint artifact: {p}"
        assert _sha256(s1_final) == _sha256(s1_step)
        assert _sha256(s1_final) != _sha256(s3_merged)
        assert s1_final.stat().st_mtime < s2_adapter.stat().st_mtime < s3_adapter.stat().st_mtime


def test_no_ablation_or_temp_artifacts_present() -> None:
    for ckpt_root in (ROOT / "checkpoints", ROOT / "checkpoints_4k"):
        if ckpt_root.is_dir():
            tmp_old = [p for p in ckpt_root.rglob("*") if p.name.endswith(".tmp") or p.name.endswith(".old")]
            assert tmp_old == [], f"Leftover temp checkpoint dirs: {tmp_old}"
            top_names = {p.name for p in ckpt_root.iterdir() if p.is_dir()}
            assert top_names.issubset({"stage1", "stage2", "stage3"}), f"Unexpected checkpoint dirs: {top_names}"

    logs_dir = ROOT / "logs"
    if logs_dir.is_dir():
        for p in logs_dir.rglob("*"):
            assert "ablat" not in p.name.lower(), f"Unexpected ablation log: {p}"


def test_muon_newton_schulz_and_exit_gate_numerical_boundaries() -> None:
    edge_mats = [
        torch.zeros(64, 128),
        torch.ones(64, 128),
        torch.randn(64, 128) * 1e-20,
        torch.randn(64, 128) * 1e12,
        torch.randn(64, 128) * 1e35,
        torch.randn(256, 64),
        torch.randn(128, 128),
    ]
    for mat in edge_mats:
        out = zeropower_via_newtonschulz5(mat)
        assert out.shape == mat.shape
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    gate = ExitGate(128).to(device=device, dtype=dtype).eval()
    with torch.no_grad():
        for val in (0.0, 1e4, -1e4):
            x = torch.full((2, 8, 128), val, device=device, dtype=dtype)
            lambdas = [gate(x) for _ in range(4)]
            probs = ExitGate.compute_exit_probs(lambdas)
            assert not torch.isnan(probs).any()
            assert (probs >= 0.0).all()
            assert (probs.sum(dim=0) - 1.0).abs().max().item() < 1e-6


def test_cross_doc_isolation_packed_block() -> None:
    proc_dir = ROOT / "data" / "processed"
    s1_weights = ROOT / "checkpoints" / "stage1" / "final" / "model.safetensors"
    if (proc_dir / "pretrain_train_meta.json").exists() and s1_weights.is_file():
        cfg = load_config(ROOT / "configs" / "default.yaml")
        # Use the model config saved inside the on-disk checkpoint so older 100M checkpoints stay testable
        ts_path = s1_weights.parent / "trainer_state.json"
        if ts_path.is_file():
            ts = json.loads(ts_path.read_text(encoding="utf-8"))
            saved_m = (ts.get("config") or {}).get("model")
            if isinstance(saved_m, dict):
                valid_keys = ModelConfig.__dataclass_fields__.keys()
                cfg.model = ModelConfig(**{k: v for k, v in saved_m.items() if k in valid_keys})
        ds = PretrainDataset(proc_dir, split="train")
        item = None
        for idx in range(min(len(ds), 100)):
            cand = ds[idx]
            if len(torch.unique(cand["doc_ids"])) >= 2:
                item = cand
                break
        assert item is not None
        input_ids = item["input_ids"].unsqueeze(0)
        doc_ids = item["doc_ids"].unsqueeze(0)
        attention_mask = item["attention_mask"].unsqueeze(0)

        model = MyLLMLoopMoE(cfg.model)
        load_base_safetensors(model, s1_weights, target_device="cpu", target_dtype=torch.float32)
        model = model.eval()
    else:
        tiny_cfg = ModelConfig(
            vocab_size=256,
            d_model=64,
            max_seq_len=64,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=16,
            n_prelude=2,
            n_coda=1,
            n_core_layers=2,
            n_loops=4,
            d_ff_dense=128,
            d_ff_expert=64,
            engram_buckets=128,
            engram_dim=32,
        )
        model = MyLLMLoopMoE(tiny_cfg).eval()
        input_ids = torch.randint(10, 200, (1, 32))
        doc_ids = torch.cat([torch.zeros((1, 16), dtype=torch.long), torch.ones((1, 16), dtype=torch.long)], dim=1)
        attention_mask = torch.ones_like(input_ids)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    input_ids = input_ids.to(device)
    doc_ids = doc_ids.to(device)
    attention_mask = attention_mask.to(device)

    d0 = int(doc_ids[0, 0].item())
    doc0_mask = doc_ids[0] == d0
    doc1_mask = doc_ids[0] != d0

    inp_pert_b = input_ids.clone()
    inp_pert_b[0, doc1_mask] = (inp_pert_b[0, doc1_mask] + 37) % (model.config.vocab_size - 10) + 10

    with torch.no_grad():
        cos, sin = model.rotary_emb(model.tok_embeddings.weight, seq_len=input_ids.shape[1])
        am = model.build_attention_mask(
            input_ids.shape[1], input_ids.shape[1], device, doc_ids=doc_ids, attention_mask=attention_mask
        )
        # Prelude + MiniEngram + Core Layer 0 Attention must be bit-identical (0.0)
        h_a = model._encode_prelude(input_ids, cos, sin, am, doc_ids)
        h_b = model._encode_prelude(inp_pert_b, cos, sin, am, doc_ids)
        assert (h_a[0, doc0_mask] - h_b[0, doc0_mask]).abs().max().item() == 0.0

        u_a, _ = model.core.layers[0].attn(h_a, cos, sin, am)
        u_b, _ = model.core.layers[0].attn(h_b, cos, sin, am)
        assert (u_a[0, doc0_mask] - u_b[0, doc0_mask]).abs().max().item() == 0.0

        out_a = model(input_ids=input_ids, doc_ids=doc_ids, attention_mask=attention_mask, return_logits=True)
        out_b = model(input_ids=inp_pert_b, doc_ids=doc_ids, attention_mask=attention_mask, return_logits=True)
        assert (out_a.logits[0, doc0_mask] - out_b.logits[0, doc0_mask]).abs().max().item() < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16 Stage 3 inference probe")
def test_stage3_early_exit_threshold_sensitivity() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    s3_final = ROOT / cfg.train.checkpoints_dir / "stage3" / "final"
    if not s3_final.is_dir():
        pytest.skip(f"{s3_final} not present")

    mm = ModelManager(cfg)
    try:
        info = mm.load_model(s3_final, device="cuda")
        assert info["device"] == "cuda"
        assert info["dtype"] == "bfloat16"

        for prompt in (
            "请用通俗易懂的语言解释什么是量子纠缠。",
            "Explain why the sky appears blue in simple terms.",
        ):
            low = mm.chat(
                [{"role": "user", "content": prompt}],
                early_exit_threshold=0.40,
                max_new_tokens=32,
                temperature=0.0,
            )
            high = mm.chat(
                [{"role": "user", "content": prompt}],
                early_exit_threshold=0.95,
                max_new_tokens=32,
                temperature=0.0,
            )
            assert low["completion_tokens"] > 0 and high["completion_tokens"] > 0
            assert low["avg_exit_steps"] <= high["avg_exit_steps"] + 1e-6
    finally:
        mm.unload_model()


def test_live_uvicorn_playwright_ui_e2e() -> None:
    playwright_sync = pytest.importorskip("playwright.sync_api")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "scripts/serve_web.py", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.time() + 25.0
        ready = False
        while time.time() < deadline:
            try:
                if httpx.get(f"{base_url}/api/health", timeout=2.0).status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.25)
        assert ready, f"Uvicorn failed to become ready at {base_url}"

        with playwright_sync.sync_playwright() as p:
            browser = None
            for kwargs in (
                {"headless": True},
                {"headless": True, "channel": "chrome"},
                {"headless": True, "channel": "msedge"},
            ):
                try:
                    browser = p.chromium.launch(**kwargs)
                    break
                except Exception:
                    continue
            if browser is None:
                pytest.skip("No Playwright Chromium/Chrome/Edge browser executable available")

            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page_errors: list[str] = []
            external_reqs: list[str] = []
            failed_reqs: list[str] = []
            http_errors: list[str] = []

            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on(
                "request",
                lambda req: external_reqs.append(req.url)
                if urlparse(req.url).scheme in ("http", "https", "ws", "wss")
                and urlparse(req.url).hostname not in ("127.0.0.1", "localhost")
                else None,
            )
            page.on("requestfailed", lambda req: failed_reqs.append(f"{req.url}: {req.failure}"))
            page.on(
                "response",
                lambda res: http_errors.append(f"{res.status} {res.url}")
                if res.status >= 400 and not res.url.endswith("/favicon.ico")
                else None,
            )

            resp = page.goto(base_url, wait_until="networkidle")
            assert resp is not None and resp.status == 200
            # Verify training monitor UI has been completely removed
            assert page.locator("#tab-monitor").count() == 0
            assert page.locator("#welcome-hero").is_visible()
            assert page.locator("#sidebar").is_visible()

            # Open model & checkpoint picker modal
            page.locator("#hdr-model-badge").click()
            page.wait_for_selector("#model-modal:not(.hidden)")
            page.locator("#btn-refresh-ckpts").click()
            page.wait_for_timeout(400)

            s3_card = page.locator("#ckpt-list .ckpt-card", has_text="stage3/final").first
            if s3_card.count() > 0 and torch.cuda.is_available():
                s3_card.locator(".btn-load-ckpt").click()
                page.wait_for_function(
                    "() => document.getElementById('hdr-model-badge').classList.contains('loaded')",
                    timeout=30000,
                )
                page.wait_for_selector("#model-modal", state="hidden", timeout=10000)

                # Verify custom parameter popover is removed, context indicator is live, and 3-tier presets work
                assert page.locator("#btn-params-popover").count() == 0
                assert page.locator("#params-popover").count() == 0
                assert page.locator("#effort-segmented [data-effort='custom']").count() == 0
                page.wait_for_selector("#context-pill:not(.hidden)", timeout=5000)
                assert "/ 8K" in page.locator("#context-pill-text").inner_text()
                # Toggle built-in Agent Tools button and verify context indicator reacts cleanly
                page.locator("#btn-tools").click()
                assert "active" in (page.locator("#btn-tools").get_attribute("class") or "")
                page.wait_for_timeout(350)
                page.locator("#btn-tools").click()
                assert "active" not in (page.locator("#btn-tools").get_attribute("class") or "")
                page.locator("#effort-segmented [data-effort='low']").click()
                assert "active" in (page.locator("#effort-segmented [data-effort='low']").get_attribute("class") or "")

                # Enable per-token loop depth badges and send a prompt
                page.locator("#btn-loop-badges").click()
                page.locator("#chat-input").fill("你好，请简要回复。")
                page.locator("#btn-send").click()
                page.wait_for_selector(
                    "#chat-messages .msg-assistant .tok-badge",
                    timeout=30000,
                )
                assert page.locator("#chat-messages .msg-assistant .tok-badge").count() > 0
                assert not page.locator("#welcome-hero").is_visible()
                assert page.locator("#history-list .history-item").count() >= 1

                # Re-open model modal and unload VRAM
                page.locator("#hdr-model-badge").click()
                page.wait_for_selector("#model-modal:not(.hidden)")
                page.locator("#btn-unload-model").click()
                page.wait_for_function(
                    "() => document.getElementById('hdr-model-badge').classList.contains('unloaded')",
                    timeout=15000,
                )

            assert page_errors == []
            assert external_reqs == []
            assert failed_reqs == []
            assert http_errors == []
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
