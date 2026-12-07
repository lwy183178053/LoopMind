from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Dict

import pytest
import torch
from fastapi.testclient import TestClient
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file, save_model

from myllm.config import AppConfig, DataConfig, ModelConfig, ServeConfig, TrainConfig
from myllm.data.tokenizer import train_bilingual_tokenizer
from myllm.model.architecture import MyLLMLoopMoE
from myllm.serve.app import create_app
from myllm.serve.model_manager import ModelManager


def _make_tiny_config(tmp_path: Path) -> AppConfig:
    web_dir = Path(__file__).resolve().parents[1] / "web"
    return AppConfig(
        model=ModelConfig(
            vocab_size=512,
            d_model=64,
            max_seq_len=64,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=16,
            n_prelude=1,
            n_coda=1,
            n_core_layers=1,
            n_loops=4,
            d_ff_dense=128,
            n_shared_experts=1,
            n_routed_experts=8,
            top_k=2,
            d_ff_expert=64,
            engram_buckets=256,
            engram_dim=16,
            engram_conv_kernel=4,
            grad_checkpoint=False,
        ),
        data=DataConfig(
            tokenizer_dir=str(tmp_path / "tokenizer"),
            vocab_size=512,
            max_seq_len=64,
        ),
        train=TrainConfig(
            checkpoints_dir=str(tmp_path / "checkpoints"),
            logs_dir=str(tmp_path / "logs"),
            pretrain_total_steps=10,
            sft_total_steps=10,
            dpo_total_steps=10,
        ),
        serve=ServeConfig(
            web_dir=str(web_dir),
            default_device="cuda" if torch.cuda.is_available() else "cpu",
            default_max_new_tokens=12,
        ),
    )


def _create_tiny_tokenizer(save_dir: Path) -> None:
    corpus = [
        "Hello world! Machine learning models process Chinese and English text cleanly.",
        "你好世界！LoopMind 灵环循环混合专家模型能够流畅地理解和生成中英文回答。",
        "Recurrent depth loops allow adaptive early exit per token.",
        "深度学习中的注意力机制和混合专家网络可以提升推理效率。",
    ] * 20
    train_bilingual_tokenizer(corpus, vocab_size=512, min_frequency=1, save_dir=save_dir)


def _create_stage1_and_stage2_checkpoints(cfg: AppConfig) -> Dict[str, Path]:
    ckpt_root = Path(cfg.train.checkpoints_dir)
    s1_dir = ckpt_root / "stage1" / "step_000010"
    s1_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    base_model = MyLLMLoopMoE(cfg.model).to(dtype=torch.bfloat16)
    base_model.core.layers[0].moe.load_bias = base_model.core.layers[0].moe.load_bias.float()
    base_model.core.layers[0].moe.load_bias.fill_(0.25)

    save_model(base_model, str(s1_dir / "model.safetensors"))
    torch.save(
        {"core.layers.0.moe.load_bias": base_model.core.layers[0].moe.load_bias.clone()},
        str(s1_dir / "moe_biases.pt"),
    )
    (s1_dir / "trainer_state.json").write_text(
        json.dumps(
            {
                "stage": "stage1",
                "global_step": 10,
                "phase": "A",
                "best_val_loss": 4.21,
                "config": cfg.to_dict(),
            }
        ),
        encoding="utf-8",
    )

    # Internal stage3 merged base (should be hidden from user checkpoint browser by default)
    internal_dir = ckpt_root / "stage3" / "merged_sft_base"
    internal_dir.mkdir(parents=True, exist_ok=True)
    save_model(base_model, str(internal_dir / "model.safetensors"))

    # Stage 2 LoRA checkpoint referencing Stage 1
    s2_dir = ckpt_root / "stage2" / "final"
    s2_dir.mkdir(parents=True, exist_ok=True)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=cfg.train.lora_target_modules,
        exclude_modules=cfg.train.lora_exclude_modules,
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.save_pretrained(str(s2_dir / "adapter"))

    loop_controls: Dict[str, torch.Tensor] = {}
    for name, param in peft_model.named_parameters():
        if any(
            tok in name
            for tok in (
                "pre_attn_norms",
                "post_attn_norms",
                "pre_moe_norms",
                "post_moe_norms",
                "gate_a",
                "gate_m",
                "depth_queries",
                "depth_norm",
                "exit_gate",
                "routers",
            )
        ):
            loop_controls[name] = param.detach().cpu().contiguous()
    for name, buf in peft_model.named_buffers():
        if name.endswith("load_bias"):
            loop_controls[name] = torch.full_like(buf, 0.75).cpu()
    save_file(loop_controls, str(s2_dir / "loop_controls.safetensors"))
    (s2_dir / "base_ref.json").write_text(
        json.dumps({"base_checkpoint": str(s1_dir)}),
        encoding="utf-8",
    )
    (s2_dir / "trainer_state.json").write_text(
        json.dumps(
            {
                "stage": "stage2",
                "global_step": 20,
                "best_val_loss": 3.55,
                "config": cfg.to_dict(),
            }
        ),
        encoding="utf-8",
    )

    return {"stage1": s1_dir, "stage2": s2_dir, "internal": internal_dir}


def test_zero_cdn_static_serving_and_loopmind_brand(tmp_path: Path) -> None:
    cfg = _make_tiny_config(tmp_path)
    web_dir = Path(cfg.serve.web_dir)

    for fname in ("index.html", "styles.css", "app.js"):
        content = (web_dir / fname).read_text(encoding="utf-8")
        assert not re.search(r"https?://", content, re.IGNORECASE), (
            f"External URL found in {fname}"
        )

    app = create_app(config=cfg)
    with TestClient(app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "LoopMind" in r_html.text
        assert '<link rel="icon" href="data:,"' in r_html.text
        assert not re.search(r"https?://", r_html.text, re.IGNORECASE)

        assert client.get("/styles.css").status_code == 200
        assert client.get("/app.js").status_code == 200

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"
        assert r_health.json()["model_name"] == cfg.model.model_name

        # Training web routes were cleanly removed
        assert client.get("/api/train/status").status_code == 404

        r_vram = client.get("/api/system/vram")
        assert r_vram.status_code == 200
        vram = r_vram.json()
        for k in ("cuda_available", "allocated_mb", "reserved_mb", "free_mb", "total_mb"):
            assert k in vram


def test_checkpoints_load_infer_and_unload_vram(tmp_path: Path) -> None:
    cfg = _make_tiny_config(tmp_path)
    _create_tiny_tokenizer(Path(cfg.data.tokenizer_dir))
    paths = _create_stage1_and_stage2_checkpoints(cfg)

    app = create_app(config=cfg)
    with TestClient(app) as client:
        # 1. Checkpoints list hides internal stage3/merged_sft_base
        r_ckpts = client.get("/api/checkpoints")
        assert r_ckpts.status_code == 200
        ckpts = r_ckpts.json()["checkpoints"]
        ids = {c["id"] for c in ckpts}
        assert "stage1/step_000010" in ids
        assert "stage2/final" in ids
        assert "stage3/merged_sft_base" not in ids

        r_ckpts_all = client.get("/api/checkpoints?include_internal=true")
        assert "stage3/merged_sft_base" in {c["id"] for c in r_ckpts_all.json()["checkpoints"]}

        # 2. Load Stage 1 checkpoint
        r_load = client.post(
            "/api/model/load",
            json={"checkpoint_path": str(paths["stage1"])},
        )
        assert r_load.status_code == 200, r_load.text
        load_data = r_load.json()
        assert load_data["loaded"] is True
        assert load_data["has_lora"] is False

        if torch.cuda.is_available():
            assert load_data["vram"]["allocated_mb"] > 0.0

        # 3. Generate (raw completion)
        r_gen = client.post(
            "/api/infer/generate",
            json={
                "prompt": "Hello world",
                "early_exit_threshold": 0.75,
                "max_new_tokens": 6,
                "temperature": 0.0,
            },
        )
        assert r_gen.status_code == 200, r_gen.text
        gen = r_gen.json()
        assert isinstance(gen["text"], str)
        assert len(gen["tokens"]) == len(gen["token_exit_steps"])
        assert all(1 <= s <= 4 for s in gen["token_exit_steps"])
        if gen["completion_tokens"] > 0:
            assert sum(gen["exit_distribution"]) == pytest.approx(1.0, abs=1e-2)
        assert gen["latency_ms"] > 0

        # 4. ChatML bilingual inference
        r_chat = client.post(
            "/api/infer/chat",
            json={
                "messages": [{"role": "user", "content": "你好，你是谁？"}],
                "early_exit_threshold": 0.85,
                "max_new_tokens": 6,
                "temperature": 0.7,
            },
        )
        assert r_chat.status_code == 200, r_chat.text
        chat_res = r_chat.json()
        assert isinstance(chat_res["text"], str)
        assert "avg_exit_steps" in chat_res

        # 5. Unload and verify VRAM release
        r_unload = client.post("/api/model/unload")
        assert r_unload.status_code == 200
        unload_data = r_unload.json()
        assert unload_data["unloaded"] is True
        assert client.get("/api/model/status").json()["loaded"] is False
        if torch.cuda.is_available():
            assert unload_data["vram_after"]["allocated_mb"] < unload_data["vram_before"]["allocated_mb"]

        # 6. Load Stage 2 LoRA checkpoint via auto-resolved base_ref.json
        r_load2 = client.post(
            "/api/model/load",
            json={"checkpoint_path": str(paths["stage2"])},
        )
        assert r_load2.status_code == 200, r_load2.text
        load2 = r_load2.json()
        assert load2["has_lora"] is True
        mm: ModelManager = app.state.model_manager
        bufs = dict(mm.model.named_buffers())
        lb_key = [k for k in bufs if k.endswith("load_bias")][0]
        assert torch.allclose(bufs[lb_key].cpu(), torch.full_like(bufs[lb_key].cpu(), 0.75))

        r_chat2 = client.post(
            "/api/infer/chat",
            json={"messages": [{"role": "user", "content": "Explain attention"}], "max_new_tokens": 4},
        )
        assert r_chat2.status_code == 200
        assert client.post("/api/model/unload").status_code == 200


def test_cross_platform_linux_base_ref_resolution(tmp_path: Path) -> None:
    """Verify Linux AutoDL paths in base_ref.json resolve cleanly on Windows/other hosts."""
    from myllm.serve.model_manager import _resolve_existing_path

    ckpts = tmp_path / "checkpoints"
    s1_final = ckpts / "stage1" / "final"
    s2_final = ckpts / "stage2" / "final"
    s3_merged = ckpts / "stage3" / "merged_sft_base"
    s3_final = ckpts / "stage3" / "final"
    for d in (s1_final, s2_final, s3_merged, s3_final):
        d.mkdir(parents=True)

    resolved_s1 = _resolve_existing_path("/root/autodl-tmp/MyLLM/checkpoints/stage1/final", s2_final)
    assert resolved_s1 == s1_final.resolve()

    resolved_s3 = _resolve_existing_path("/root/autodl-tmp/MyLLM/checkpoints/stage3/merged_sft_base", s3_final)
    assert resolved_s3 == s3_merged.resolve()
