from __future__ import annotations

import copy
import gc
import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import save_file, save_model

from myllm.config import AppConfig, DataConfig, ModelConfig, ServeConfig, TrainConfig
from myllm.data.tokenizer import BilingualTokenizer, train_bilingual_tokenizer
from myllm.model.architecture import MyLLMLoopMoE
from myllm.model.layers import RotaryEmbedding
from myllm.serve.model_manager import ModelManager, _ensure_fp32_moe_biases

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGE3_FINAL_DIR = PROJECT_ROOT / "checkpoints_4k" / "stage3" / "final"


def _make_model_cfg(
    *,
    use_gated_attn: bool = False,
    n_loops: int = 4,
    active_loops: Optional[int] = None,
    engram_conv_kernel: int = 4,
    use_engram: bool = True,
    use_moe: bool = True,
    loop_kv_mode: str = "reuse_loop0",
    n_prelude: int = 2,
    n_coda: int = 2,
    n_core_layers: int = 2,
    n_shared_experts: int = 1,
    d_ff_shared_expert: Optional[int] = None,
    residual_mode: str = "attnres",
    vocab_size: int = 256,
    max_seq_len: int = 64,
    yarn_factor: float = 1.0,
) -> ModelConfig:
    return ModelConfig(
        model_name="LoopMind-Test",
        vocab_size=vocab_size,
        d_model=64,
        max_seq_len=max_seq_len,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        use_qk_norm=True,
        use_gated_attn=use_gated_attn,
        rope_theta=50000.0,
        yarn_factor=yarn_factor,
        yarn_original_max_position_embeddings=32,
        n_prelude=n_prelude,
        n_coda=n_coda,
        n_core_layers=n_core_layers,
        n_loops=n_loops,
        active_loops=active_loops,
        early_exit_threshold=0.6,
        loop_kv_mode=loop_kv_mode,
        d_ff_dense=96,
        n_shared_experts=n_shared_experts,
        d_ff_shared_expert=d_ff_shared_expert,
        n_routed_experts=6,
        top_k=2,
        d_ff_expert=48,
        engram_buckets=128,
        engram_dim=16,
        engram_conv_kernel=engram_conv_kernel,
        use_engram=use_engram,
        use_moe=use_moe,
        use_early_exit=True,
        use_memory_guided_halting=use_engram,
        mgah_fast_prior=[0.65, 0.23, 0.08, 0.04][:n_loops],
        mgah_deep_prior=[0.15, 0.20, 0.30, 0.35][:n_loops],
        loop_independent_norm=True,
        loop_independent_router=True,
        loop_gated_update=True,
        residual_mode=residual_mode,
        grad_checkpoint=False,
    )


def _clone_reference_model(cfg: ModelConfig, seed: int = 123) -> MyLLMLoopMoE:
    torch.manual_seed(seed)
    ref = MyLLMLoopMoE(cfg).eval()
    with torch.no_grad():
        ref.core.exit_gate.exit_proj.weight.normal_(0.0, 0.6)
        ref.core.exit_gate.exit_proj.bias.fill_(-0.15)
        ref.core.exit_gate.exit_mem_proj.weight.normal_(0.0, 0.4)
        ref.core.depth_queries.normal_(0.0, 0.25)
        if ref.engram is not None:
            ref.engram.conv.weight.normal_(0.0, 0.1)
    return ref


def _run_prefill_and_decode(
    model: MyLLMLoopMoE,
    turn1_ids: torch.Tensor,
    turn2_ids: torch.Tensor,
    decode_ids: torch.Tensor,
    *,
    thresholds: List[float],
    use_cache: bool = True,
) -> tuple[List[torch.Tensor], List[torch.Tensor]]:
    logits_list: List[torch.Tensor] = []
    exits_list: List[torch.Tensor] = []
    with torch.no_grad():
        if use_cache:
            out1 = model.forward_inference(
                turn1_ids,
                kv_cache=None,
                early_exit_threshold=thresholds[0],
                use_cache=True,
            )
            logits_list.append(out1["logits"])
            exits_list.append(out1["exit_steps"])

            out2 = model.forward_inference(
                turn2_ids,
                kv_cache=out1["kv_cache"],
                early_exit_threshold=thresholds[1],
                use_cache=True,
            )
            logits_list.append(out2["logits"])
            exits_list.append(out2["exit_steps"])

            kv = out2["kv_cache"]
            for step in range(decode_ids.shape[1]):
                thr = thresholds[(step + 2) % len(thresholds)]
                out_s = model.forward_inference(
                    decode_ids[:, step : step + 1],
                    kv_cache=kv,
                    early_exit_threshold=thr,
                    use_cache=True,
                )
                kv = out_s["kv_cache"]
                logits_list.append(out_s["logits"])
                exits_list.append(out_s["exit_steps"])
        else:
            full_ids = torch.cat((turn1_ids, turn2_ids, decode_ids), dim=1)
            out_nc = model.forward_inference(
                full_ids,
                kv_cache=None,
                early_exit_threshold=thresholds[0],
                use_cache=False,
            )
            assert out_nc["kv_cache"] is None
            logits_list.append(out_nc["logits"])
            exits_list.append(out_nc["exit_steps"])
    return logits_list, exits_list


@pytest.mark.parametrize(
    "case_name,cfg_kwargs",
    [
        ("v1_kernel4", dict(use_gated_attn=False, engram_conv_kernel=4, n_loops=4)),
        ("v1_kernel1", dict(use_gated_attn=False, engram_conv_kernel=1, n_loops=4)),
        (
            "v2_gated_active_loops",
            dict(
                use_gated_attn=True,
                n_loops=4,
                active_loops=2,
                engram_conv_kernel=4,
                n_shared_experts=2,
                d_ff_shared_expert=96,
            ),
        ),
        (
            "all_loops_kv_mode",
            dict(use_gated_attn=True, n_loops=3, loop_kv_mode="all_loops", engram_conv_kernel=1),
        ),
        (
            "dense_no_moe_no_engram_last_res",
            dict(
                use_gated_attn=False,
                use_moe=False,
                use_engram=False,
                residual_mode="last",
                n_prelude=0,
                n_coda=0,
                n_loops=3,
            ),
        ),
    ],
)
def test_prepare_for_inference_numerical_parity_all_geometries(
    case_name: str,
    cfg_kwargs: Dict[str, Any],
) -> None:
    cfg = _make_model_cfg(**cfg_kwargs)
    ref_model = _clone_reference_model(cfg, seed=100 + len(case_name))
    opt_model = copy.deepcopy(ref_model).eval()
    opt_model.prepare_for_inference(enable_cuda_graph=False)

    torch.manual_seed(77)
    turn1_ids = torch.randint(8, cfg.vocab_size, (1, 5))
    turn2_ids = torch.randint(8, cfg.vocab_size, (1, 4))
    decode_ids = torch.randint(8, cfg.vocab_size, (1, 6))
    thresholds = [0.45, 0.85, 0.55, 0.95]

    # 1. Multi-turn prefill (past_len > 0) + step decode parity
    ref_logits, ref_exits = _run_prefill_and_decode(
        ref_model, turn1_ids, turn2_ids, decode_ids, thresholds=thresholds, use_cache=True
    )
    opt_logits, opt_exits = _run_prefill_and_decode(
        opt_model, turn1_ids, turn2_ids, decode_ids, thresholds=thresholds, use_cache=True
    )
    for r_l, o_l, r_e, o_e in zip(ref_logits, opt_logits, ref_exits, opt_exits):
        assert torch.equal(r_e, o_e), f"[{case_name}] exit_steps mismatch"
        torch.testing.assert_close(o_l, r_l, atol=1e-5, rtol=1e-4)

    # 2. use_cache=False parity
    ref_nc_l, ref_nc_e = _run_prefill_and_decode(
        ref_model, turn1_ids, turn2_ids, decode_ids, thresholds=[0.55], use_cache=False
    )
    opt_nc_l, opt_nc_e = _run_prefill_and_decode(
        opt_model, turn1_ids, turn2_ids, decode_ids, thresholds=[0.55], use_cache=False
    )
    assert torch.equal(ref_nc_e[0], opt_nc_e[0])
    torch.testing.assert_close(opt_nc_l[0], ref_nc_l[0], atol=1e-5, rtol=1e-4)


def test_interleaved_and_branched_kv_cache_parity() -> None:
    """Interleaved and branched kv_cache histories must stay isolated under static KV workspace."""
    cfg = _make_model_cfg(use_gated_attn=True, n_loops=4, active_loops=3, engram_conv_kernel=4)
    ref_model = _clone_reference_model(cfg, seed=202)
    opt_model = copy.deepcopy(ref_model).eval()
    opt_model.prepare_for_inference(enable_cuda_graph=False)

    torch.manual_seed(203)
    prefix = torch.randint(8, cfg.vocab_size, (1, 6))
    branch_a1 = torch.randint(8, cfg.vocab_size, (1, 1))
    branch_b1 = torch.randint(8, cfg.vocab_size, (1, 1))
    branch_a2 = torch.randint(8, cfg.vocab_size, (1, 1))
    branch_b2 = torch.randint(8, cfg.vocab_size, (1, 1))
    other_seq = torch.randint(8, cfg.vocab_size, (1, 4))

    with torch.no_grad():
        # Reference branches
        r_pre = ref_model.forward_inference(prefix, early_exit_threshold=0.65, use_cache=True)
        r_a1 = ref_model.forward_inference(
            branch_a1, kv_cache=r_pre["kv_cache"], early_exit_threshold=0.65, use_cache=True
        )
        r_b1 = ref_model.forward_inference(
            branch_b1, kv_cache=r_pre["kv_cache"], early_exit_threshold=0.65, use_cache=True
        )
        r_a2 = ref_model.forward_inference(
            branch_a2, kv_cache=r_a1["kv_cache"], early_exit_threshold=0.65, use_cache=True
        )
        r_b2 = ref_model.forward_inference(
            branch_b2, kv_cache=r_b1["kv_cache"], early_exit_threshold=0.65, use_cache=True
        )

        # Prepared model with interleaved session and branched caches
        o_pre = opt_model.forward_inference(prefix, early_exit_threshold=0.65, use_cache=True)
        o_a1 = opt_model.forward_inference(
            branch_a1, kv_cache=o_pre["kv_cache"], early_exit_threshold=0.65, use_cache=True
        )
        # Interleave an unrelated sequence in the middle
        _ = opt_model.forward_inference(other_seq, early_exit_threshold=0.65, use_cache=True)
        # Continue branch B from original prefix cache, then branch A from o_a1, then branch B from o_b1
        o_b1 = opt_model.forward_inference(
            branch_b1, kv_cache=o_pre["kv_cache"], early_exit_threshold=0.65, use_cache=True
        )
        o_a2 = opt_model.forward_inference(
            branch_a2, kv_cache=o_a1["kv_cache"], early_exit_threshold=0.65, use_cache=True
        )
        o_b2 = opt_model.forward_inference(
            branch_b2, kv_cache=o_b1["kv_cache"], early_exit_threshold=0.65, use_cache=True
        )

    for r_step, o_step in ((r_a1, o_a1), (r_b1, o_b1), (r_a2, o_a2), (r_b2, o_b2)):
        assert torch.equal(r_step["exit_steps"], o_step["exit_steps"])
        torch.testing.assert_close(o_step["logits"], r_step["logits"], atol=1e-5, rtol=1e-4)


def test_finegrained_moe_zero_duplication_and_metadata_preservation() -> None:
    cfg = _make_model_cfg(use_moe=True, n_core_layers=2, n_loops=4)
    model = MyLLMLoopMoE(cfg).eval()

    params_before = sum(p.numel() for p in model.parameters())
    sd_keys_before = set(model.state_dict().keys())

    # Capture original outputs before prepare_for_inference
    moe0 = model.core.layers[0].moe
    x = torch.randn(1, 2, cfg.d_model)
    with torch.no_grad():
        out_before, stats_before = moe0(x, loop_idx=1, return_stats=True)
        assert "aux_loss" in stats_before

    model.prepare_for_inference(enable_cuda_graph=False)
    # Idempotent second call
    model.prepare_for_inference(enable_cuda_graph=False)

    params_after = sum(p.numel() for p in model.parameters())
    sd_keys_after = set(model.state_dict().keys())
    assert params_after == params_before
    assert sd_keys_after == sd_keys_before

    for layer in model.core.layers:
        moe = layer.moe
        buf_names = dict(moe.named_buffers())
        param_names = dict(moe.named_parameters())
        for w_name in ("_w_gate", "_w_up", "_w_down"):
            assert w_name in buf_names
            assert w_name not in param_names
            assert not any(k.endswith(w_name) for k in sd_keys_after)

        for e_idx, expert in enumerate(moe.routed_experts):
            assert expert.gate_proj.weight.data_ptr() == moe._w_gate[e_idx].data_ptr()
            assert expert.up_proj.weight.data_ptr() == moe._w_up[e_idx].data_ptr()
            assert expert.down_proj.weight.data_ptr() == moe._w_down[e_idx].data_ptr()
            assert expert.gate_proj.weight.requires_grad is False
            assert expert.up_proj.weight.requires_grad is False
            assert expert.down_proj.weight.requires_grad is False

    with torch.no_grad():
        out_after, empty_stats = moe0(x, loop_idx=1, return_stats=False)
        assert empty_stats == {}
        torch.testing.assert_close(out_after, out_before, atol=1e-5, rtol=1e-4)

    # Also verify prepare_for_inference() safely guards use_moe=False models
    dense_cfg = _make_model_cfg(use_moe=False, n_core_layers=1, n_loops=2)
    dense_model = MyLLMLoopMoE(dense_cfg).eval()
    dense_model.prepare_for_inference(enable_cuda_graph=False)
    assert dense_model._inference_prepared is True


def test_meta_to_empty_reset_cache_and_non_persistent_buffers() -> None:
    cfg = _make_model_cfg(yarn_factor=2.0, max_seq_len=64, use_engram=True, use_moe=True)
    ref_rope = RotaryEmbedding(
        dim=cfg.head_dim,
        max_position_embeddings=cfg.max_seq_len,
        base=cfg.rope_theta,
        yarn_factor=cfg.yarn_factor,
        yarn_original_max_position_embeddings=cfg.yarn_original_max_position_embeddings,
    )

    with torch.device("meta"):
        meta_model = MyLLMLoopMoE(cfg)
    meta_model.to(dtype=torch.bfloat16)
    _ensure_fp32_moe_biases(meta_model)

    target_device = torch.device("cpu")
    mat_model = meta_model.to_empty(device=target_device)
    mat_model.rotary_emb.reset_cache(target_device)
    mat_model.reset_non_persistent_buffers(target_device)

    rope = mat_model.rotary_emb
    assert rope.inv_freq.dtype == torch.float32
    assert rope.cos_cached.dtype == torch.float32
    assert rope.sin_cached.dtype == torch.float32
    assert torch.isfinite(rope.inv_freq).all()
    assert torch.isfinite(rope.cos_cached).all()
    assert torch.isfinite(rope.sin_cached).all()
    torch.testing.assert_close(rope.inv_freq, ref_rope.inv_freq, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(rope.cos_cached, ref_rope.cos_cached, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(rope.sin_cached, ref_rope.sin_cached, atol=1e-6, rtol=1e-6)

    for layer in mat_model.core.layers:
        assert layer.moe._accum_counts.dtype == torch.float32
        assert layer.moe._accum_tokens.dtype == torch.float32
        assert torch.all(layer.moe._accum_counts == 0.0)
        assert torch.all(layer.moe._accum_tokens == 0.0)
    for buf_name in ("_mgah_accum_sum", "_mgah_accum_sq_sum", "_mgah_accum_count"):
        buf = getattr(mat_model, buf_name)
        assert buf.dtype == torch.float32
        assert torch.isfinite(buf).all()
        assert float(buf.item()) == 0.0


def _build_synthetic_lora_fixture(
    tmp_path: Path,
    *,
    lora_kwargs: Optional[Dict[str, Any]] = None,
    tie_word_embeddings: bool = True,
    dedup_tied_key: Optional[str] = None,
    save_dtype: torch.dtype = torch.float32,
) -> Dict[str, Any]:
    cfg = AppConfig(
        model=ModelConfig(
            model_name="LoopMind-FastLoadTest",
            vocab_size=512,
            d_model=64,
            max_seq_len=64,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=16,
            n_prelude=1,
            n_coda=1,
            n_core_layers=1,
            n_loops=3,
            d_ff_dense=128,
            n_shared_experts=1,
            n_routed_experts=4,
            top_k=2,
            d_ff_expert=64,
            engram_buckets=128,
            engram_dim=16,
            engram_conv_kernel=4,
            tie_word_embeddings=tie_word_embeddings,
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
        ),
        serve=ServeConfig(default_device="cpu", default_max_new_tokens=8),
    )
    corpus = [
        "Hello world! LoopMind fast loading parity test. 你好世界！",
        "Testing LoRA merge and tied embeddings deduplication.",
    ] * 15
    train_bilingual_tokenizer(corpus, vocab_size=512, min_frequency=1, save_dir=Path(cfg.data.tokenizer_dir))

    torch.manual_seed(301)
    base_model = MyLLMLoopMoE(cfg.model).to(dtype=save_dtype)
    _ensure_fp32_moe_biases(base_model)
    with torch.no_grad():
        base_model.core.layers[0].moe.load_bias.fill_(0.25)
        base_model.mgah_score_mean.fill_(0.31)
        base_model.mgah_score_var.fill_(0.09)
        base_model.mgah_ema_initialized.fill_(1.0)

    s1_dir = Path(cfg.train.checkpoints_dir) / "stage1" / "final"
    s1_dir.mkdir(parents=True, exist_ok=True)
    if dedup_tied_key is not None:
        sd = {k: v.detach().cpu().contiguous() for k, v in base_model.state_dict().items()}
        sd.pop(dedup_tied_key, None)
        save_file(sd, str(s1_dir / "model.safetensors"))
    else:
        save_model(base_model, str(s1_dir / "model.safetensors"))

    torch.save(
        {"core.layers.0.moe.load_bias": base_model.core.layers[0].moe.load_bias.clone()},
        str(s1_dir / "moe_biases.pt"),
    )
    (s1_dir / "trainer_state.json").write_text(
        json.dumps({"stage": "stage1", "global_step": 10, "config": cfg.to_dict()}),
        encoding="utf-8",
    )

    s2_dir = Path(cfg.train.checkpoints_dir) / "stage2" / "final"
    s2_dir.mkdir(parents=True, exist_ok=True)
    l_args = dict(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=cfg.train.lora_target_modules,
        exclude_modules=cfg.train.lora_exclude_modules,
    )
    if lora_kwargs:
        l_args.update(lora_kwargs)
    lora_cfg = LoraConfig(**l_args)

    base_for_peft = copy.deepcopy(base_model)
    peft_model = get_peft_model(base_for_peft, lora_cfg)
    torch.manual_seed(302)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_" in name or "bias" in name:
                param.normal_(0.0, 0.08)
    peft_model.save_pretrained(str(s2_dir / "adapter"))

    loop_controls: Dict[str, torch.Tensor] = {}
    for name, param in peft_model.named_parameters():
        if "exit_gate" in name or "depth_queries" in name:
            loop_controls[name] = param.detach().cpu().contiguous()
    for name, buf in peft_model.named_buffers():
        if name.endswith("load_bias"):
            loop_controls[name] = torch.full_like(buf, 0.625).cpu()
    save_file(loop_controls, str(s2_dir / "loop_controls.safetensors"))
    torch.save(
        {"core.layers.0.moe.load_bias": torch.full_like(base_model.core.layers[0].moe.load_bias, 0.625).cpu()},
        str(s2_dir / "moe_biases.pt"),
    )
    (s2_dir / "base_ref.json").write_text(json.dumps({"base_checkpoint": str(s1_dir)}), encoding="utf-8")
    (s2_dir / "trainer_state.json").write_text(
        json.dumps({"stage": "stage2", "global_step": 20, "config": cfg.to_dict()}),
        encoding="utf-8",
    )

    return {"cfg": cfg, "s1_dir": s1_dir, "s2_dir": s2_dir}


@pytest.mark.parametrize("dedup_key", ["tok_embeddings.weight", "lm_head.weight"])
def test_tie_word_embeddings_dedup_safetensors_strict_load(tmp_path: Path, dedup_key: str) -> None:
    fx = _build_synthetic_lora_fixture(tmp_path, tie_word_embeddings=True, dedup_tied_key=dedup_key)
    mm = ModelManager(fx["cfg"])
    info = mm.load_model(fx["s1_dir"], device="cpu")
    try:
        assert info["loaded"] is True
        assert info["has_lora"] is False
        assert mm.model is not None
        assert mm.model.lm_head.weight is mm.model.tok_embeddings.weight
        out = mm.generate("Hello world", max_new_tokens=3, temperature=0.0)
        assert len(out["token_ids"]) <= 3
    finally:
        mm.unload_model()


def test_fast_lora_merge_parity_and_guardrail_fallback(tmp_path: Path) -> None:
    # 1. Standard LoRA fast merge (never invokes PeftModel.from_pretrained)
    fx_std = _build_synthetic_lora_fixture(tmp_path / "std")
    mm_fast = ModelManager(fx_std["cfg"])
    with patch("peft.PeftModel.from_pretrained", side_effect=AssertionError("Fast merge should not call PeftModel!")):
        info_fast = mm_fast.load_model(fx_std["s2_dir"], device="cpu")

    try:
        assert info_fast["has_lora"] is True
        assert mm_fast.model is not None
        bufs = dict(mm_fast.model.named_buffers())
        assert bufs["core.layers.0.moe.load_bias"].dtype == torch.float32
        torch.testing.assert_close(
            bufs["core.layers.0.moe.load_bias"],
            torch.full_like(bufs["core.layers.0.moe.load_bias"], 0.625),
        )
        for mgah_key in ("mgah_score_mean", "mgah_score_var", "mgah_ema_initialized"):
            assert bufs[mgah_key].dtype == torch.float32

        # Reference via PeftModel.from_pretrained(...).merge_and_unload()
        ref_base = MyLLMLoopMoE(fx_std["cfg"].model)
        from safetensors.torch import load_file as st_load_file

        ref_base.load_state_dict(st_load_file(str(fx_std["s1_dir"] / "model.safetensors")), strict=False)
        ref_base.tie_weights()
        ref_peft = PeftModel.from_pretrained(ref_base, str(fx_std["s2_dir"] / "adapter"))
        ref_merged = ref_peft.merge_and_unload()
        ref_merged.tie_weights()
        ModelManager._apply_loop_controls(ref_merged, fx_std["s2_dir"] / "loop_controls.safetensors")
        ModelManager._apply_moe_biases(ref_merged, fx_std["s2_dir"] / "moe_biases.pt")
        _ensure_fp32_moe_biases(ref_merged)
        ref_merged.eval()

        inp = torch.randint(8, 256, (1, 8))
        with torch.no_grad():
            fast_out = mm_fast.model.forward_inference(inp, early_exit_threshold=0.65, use_cache=True)
            ref_out = ref_merged.forward_inference(inp, early_exit_threshold=0.65, use_cache=True)
        assert torch.equal(fast_out["exit_steps"], ref_out["exit_steps"])
        torch.testing.assert_close(fast_out["logits"], ref_out["logits"], atol=1e-5, rtol=1e-4)
    finally:
        mm_fast.unload_model()

    # 1b. If CUDA is available, also verify BF16 fast merge parity (atol=1e-2) and FP32 buffers on GPU
    if torch.cuda.is_available():
        fx_bf = _build_synthetic_lora_fixture(tmp_path / "std_bf16", save_dtype=torch.bfloat16)
        mm_bf = ModelManager(fx_bf["cfg"])
        with patch("peft.PeftModel.from_pretrained", side_effect=AssertionError("Fast merge should not call PeftModel!")):
            info_bf = mm_bf.load_model(fx_bf["s2_dir"], device="cuda")
        try:
            assert info_bf["has_lora"] is True
            assert mm_bf.model is not None
            bufs_bf = dict(mm_bf.model.named_buffers())
            assert bufs_bf["core.layers.0.moe.load_bias"].dtype == torch.float32
            assert bufs_bf["mgah_score_mean"].dtype == torch.float32

            from safetensors.torch import load_file as st_load_file

            ref_base_bf = MyLLMLoopMoE(fx_bf["cfg"].model).to(dtype=torch.bfloat16)
            ref_base_bf.load_state_dict(
                st_load_file(str(fx_bf["s1_dir"] / "model.safetensors")), strict=False
            )
            ref_base_bf.tie_weights()
            ref_merged_bf = (
                PeftModel.from_pretrained(ref_base_bf, str(fx_bf["s2_dir"] / "adapter"))
                .to(device="cuda", dtype=torch.bfloat16)
                .merge_and_unload()
            )
            ref_merged_bf.tie_weights()
            ModelManager._apply_loop_controls(ref_merged_bf, fx_bf["s2_dir"] / "loop_controls.safetensors")
            ModelManager._apply_moe_biases(ref_merged_bf, fx_bf["s2_dir"] / "moe_biases.pt")
            _ensure_fp32_moe_biases(ref_merged_bf)
            ref_merged_bf.eval()

            inp_cuda = torch.randint(8, 256, (1, 8), device="cuda")
            sd_fast_bf = mm_bf.model.state_dict()
            sd_ref_bf = ref_merged_bf.state_dict()
            for k in sd_ref_bf:
                torch.testing.assert_close(
                    sd_fast_bf[k].float(),
                    sd_ref_bf[k].float(),
                    atol=1e-2,
                    rtol=1e-2,
                )
            with torch.no_grad():
                bf_out = mm_bf.model.forward_inference(inp_cuda, early_exit_threshold=0.65, use_cache=True)
                ref_bf_out = ref_merged_bf.forward_inference(inp_cuda, early_exit_threshold=0.65, use_cache=True)
            assert torch.equal(bf_out["exit_steps"], ref_bf_out["exit_steps"])
            torch.testing.assert_close(bf_out["logits"].float(), ref_bf_out["logits"].float(), atol=5e-2, rtol=5e-2)
        finally:
            mm_bf.unload_model()

    # 2. Guardrail fallback: use_rslora=True and bias="lora_only"
    for case_name, extra_lora in (
        ("rslora", {"use_rslora": True}),
        ("bias_lora", {"bias": "lora_only"}),
    ):
        fx_fb = _build_synthetic_lora_fixture(tmp_path / case_name, lora_kwargs=extra_lora)
        mm_fb = ModelManager(fx_fb["cfg"])
        info_fb = mm_fb.load_model(fx_fb["s2_dir"], device="cpu")
        try:
            assert info_fb["has_lora"] is True
            assert mm_fb.model is not None
            assert ModelManager._plan_fast_lora_merge(
                mm_fb.model, fx_fb["cfg"].model, fx_fb["s2_dir"] / "adapter"
            ) is None
            bufs_fb = dict(mm_fb.model.named_buffers())
            assert bufs_fb["core.layers.0.moe.load_bias"].dtype == torch.float32
            assert bufs_fb["mgah_score_mean"].dtype == torch.float32

            from safetensors.torch import load_file as st_load_file

            ref_base_fb = MyLLMLoopMoE(fx_fb["cfg"].model)
            ref_base_fb.load_state_dict(
                st_load_file(str(fx_fb["s1_dir"] / "model.safetensors")), strict=False
            )
            ref_base_fb.tie_weights()
            ref_merged_fb = PeftModel.from_pretrained(
                ref_base_fb, str(fx_fb["s2_dir"] / "adapter")
            ).merge_and_unload()
            ref_merged_fb.tie_weights()
            ModelManager._apply_loop_controls(ref_merged_fb, fx_fb["s2_dir"] / "loop_controls.safetensors")
            ModelManager._apply_moe_biases(ref_merged_fb, fx_fb["s2_dir"] / "moe_biases.pt")
            _ensure_fp32_moe_biases(ref_merged_fb)
            ref_merged_fb.eval()

            inp_fb = torch.randint(8, 256, (1, 6))
            with torch.no_grad():
                fb_out = mm_fb.model.forward_inference(inp_fb, early_exit_threshold=0.65, use_cache=True)
                ref_fb_out = ref_merged_fb.forward_inference(inp_fb, early_exit_threshold=0.65, use_cache=True)
            assert torch.equal(fb_out["exit_steps"], ref_fb_out["exit_steps"])
            torch.testing.assert_close(fb_out["logits"], ref_fb_out["logits"], atol=1e-5, rtol=1e-4)
        finally:
            mm_fb.unload_model()


def test_stream_generate_vs_generate_utf8_and_stop_sequence_parity(tmp_path: Path) -> None:
    # Build a ByteLevel BPE tokenizer where multi-byte emojis / CJK characters split into >=2 byte tokens
    corpus = [
        "Hello world! 你好世界！🚀🎉✨🔥 <STOP_NOW> end.",
        "ABCDEFGHIJKLMN abcdefghijklmn 0123456789",
    ]
    tok_dir = tmp_path / "utf8_tok"
    # Small vocab_size forces multi-byte UTF-8 emojis/CJK to split across single-byte BPE tokens
    tok = train_bilingual_tokenizer(
        corpus,
        vocab_size=300,
        min_frequency=1,
        save_dir=tok_dir,
        include_reserved_specials=False,
    )

    sample_text = "你好世界🚀🎉<think>思考中</think>结果🔥<STOP_HERE>ignored_tail"
    all_ids = tok.encode(sample_text, add_bos=False, add_eos=False)
    # Confirm multi-byte UTF-8 tokens actually produce intermediate '\ufffd' when decoded individually
    has_split_utf8 = any(
        "\ufffd" in tok.decode([tid], skip_special_tokens=False) for tid in all_ids
    )
    assert has_split_utf8, "Expected multi-byte UTF-8 characters to split across ByteLevel BPE tokens"

    cfg = AppConfig(
        model=_make_model_cfg(vocab_size=tok.vocab_size, n_loops=2, n_core_layers=1),
        data=DataConfig(tokenizer_dir=str(tok_dir), vocab_size=tok.vocab_size, max_seq_len=128),
        serve=ServeConfig(default_device="cpu", default_max_new_tokens=128),
    )
    mm = ModelManager(cfg)
    mm.tokenizer = tok
    mm.device = torch.device("cpu")
    mm.dtype = torch.float32
    mm.model = MyLLMLoopMoE(cfg.model).eval()
    mm._loaded_info = {
        "loaded": True,
        "model_name": cfg.model.model_name,
        "n_loops": cfg.model.n_loops,
        "max_seq_len": 128,
        "max_context_length": 128,
    }

    def fake_generate_stream(*args: Any, **kwargs: Any):
        for idx, tid in enumerate(all_ids):
            yield int(tid), (idx % 2) + 1
        yield tok.im_end_token_id, 1

    with patch.object(mm.model, "generate_stream", side_effect=fake_generate_stream):
        gen_stop = mm.generate("hi", max_new_tokens=128, stop=["<STOP_HERE>"])
        events_stop = list(mm.stream_generate("hi", max_new_tokens=128, stop=["<STOP_HERE>"]))

    deltas_stop = [ev["delta"] for ev in events_stop if ev["type"] == "delta"]
    done_stop = [ev for ev in events_stop if ev["type"] == "done"][-1]
    assert not any("\ufffd" in d for d in deltas_stop)
    assert "".join(deltas_stop) == done_stop["raw_text"]
    assert done_stop["raw_text"] == gen_stop["raw_text"]
    assert done_stop["text"] == gen_stop["text"]
    assert "<STOP_HERE>" not in done_stop["raw_text"]
    assert "ignored_tail" not in done_stop["raw_text"]
    assert done_stop["finish_reason"] == "stop"
    assert "你好世界🚀🎉" in done_stop["raw_text"]

    # Also test stop sequence adjacent to UTF-8 multi-byte boundary and full stream without stop
    with patch.object(mm.model, "generate_stream", side_effect=fake_generate_stream):
        gen_emoji_stop = mm.generate("hi", max_new_tokens=128, stop=["🎉<think>"])
        events_emoji_stop = list(mm.stream_generate("hi", max_new_tokens=128, stop=["🎉<think>"]))
    done_es = [ev for ev in events_emoji_stop if ev["type"] == "done"][-1]
    deltas_es = [ev["delta"] for ev in events_emoji_stop if ev["type"] == "delta"]
    assert not any("\ufffd" in d for d in deltas_es)
    assert "".join(deltas_es) == done_es["raw_text"] == gen_emoji_stop["raw_text"] == "你好世界🚀"
    assert done_es["text"] == gen_emoji_stop["text"]

    with patch.object(mm.model, "generate_stream", side_effect=fake_generate_stream):
        gen_full = mm.generate("hi", max_new_tokens=128)
        events_full = list(mm.stream_generate("hi", max_new_tokens=128))
    done_full = [ev for ev in events_full if ev["type"] == "done"][-1]
    deltas_full = [ev["delta"] for ev in events_full if ev["type"] == "delta"]
    assert not any("\ufffd" in d for d in deltas_full)
    assert "".join(deltas_full) == done_full["raw_text"] == gen_full["raw_text"] == sample_text
    assert done_full["text"] == gen_full["text"]


def test_sample_next_token_top_k_and_edge_fallbacks() -> None:
    torch.manual_seed(42)

    # 1. Greedy temperature == 0 with 0 < top_k < vocab_size
    logits = torch.tensor([[1.0, 5.5, 4.0, -2.0, -5.0, -8.0]])
    tok_greedy = MyLLMLoopMoE._sample_next_token(
        logits,
        generated_history=[],
        temperature=0.0,
        top_p=0.9,
        repetition_penalty=1.0,
        top_k=3,
    )
    assert tok_greedy == 1

    # 2. kth_val == -inf fallback (fewer finite logits than top_k)
    sparse_logits = torch.tensor([[float("-inf"), 2.0, float("-inf"), 3.0, float("-inf"), float("-inf")]])
    picks = {
        MyLLMLoopMoE._sample_next_token(
            sparse_logits,
            generated_history=[],
            temperature=0.8,
            top_p=0.9,
            repetition_penalty=1.0,
            top_k=4,
        )
        for _ in range(25)
    }
    assert picks.issubset({1, 3})

    # 3. All -inf fallback (e.g., everything banned/masked) -> argmax fallback without crash
    all_inf_logits = torch.full((1, 8), float("-inf"))
    tok_all_inf = MyLLMLoopMoE._sample_next_token(
        all_inf_logits,
        generated_history=[],
        temperature=0.8,
        top_p=0.9,
        repetition_penalty=1.0,
        top_k=3,
    )
    assert 0 <= tok_all_inf < 8

    # 4. 0 < top_k < vocab_size with top_p < 1.0 respects protected_token_ids & top_k bound
    logits_prot = torch.tensor([[10.0, 9.0, 8.0, -5.0, -6.0, -7.0]])
    sampled = {
        MyLLMLoopMoE._sample_next_token(
            logits_prot,
            generated_history=[0, 0, 0, 1],
            temperature=0.7,
            top_p=0.85,
            repetition_penalty=1.5,
            frequency_penalty=0.5,
            top_k=3,
            protected_token_ids={0},
        )
        for _ in range(30)
    }
    assert sampled.issubset({0, 1, 2})
    assert 0 in sampled


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph decode tests")
def test_cuda_graph_dynamic_thresholds_bucket_growth_and_eager_fallback() -> None:
    device = torch.device("cuda")
    cfg = _make_model_cfg(
        use_gated_attn=True,
        n_loops=4,
        active_loops=3,
        engram_conv_kernel=4,
        max_seq_len=600,
    )
    ref_model = _clone_reference_model(cfg, seed=505).to(device)
    graph_model = copy.deepcopy(ref_model).eval()
    graph_model.prepare_for_inference(enable_cuda_graph=True, max_graph_kv_cap=512)

    try:
        torch.manual_seed(506)
        # Prefill 125 tokens -> decode across bucket boundaries:
        # 126..128 (bucket 128), 129..256 (bucket 256), 257..262 (ws.grow -> bucket 512 & stale graph invalidation)
        prefill_ids = torch.randint(8, cfg.vocab_size, (1, 125), device=device)
        decode_ids = torch.randint(8, cfg.vocab_size, (1, 137), device=device)

        with torch.no_grad():
            ref_pre = ref_model.forward_inference(prefill_ids, early_exit_threshold=0.7, use_cache=True)
            grp_pre = graph_model.forward_inference(prefill_ids, early_exit_threshold=0.7, use_cache=True)
            assert torch.equal(ref_pre["exit_steps"], grp_pre["exit_steps"])
            torch.testing.assert_close(grp_pre["logits"], ref_pre["logits"], atol=1e-5, rtol=1e-4)

            ref_kv = ref_pre["kv_cache"]
            grp_kv = grp_pre["kv_cache"]
            seen_buckets_before_grow: set[int] = set()
            gen_before_grow = graph_model._static_ws.storage_gen

            for step in range(decode_ids.shape[1]):
                tok = decode_ids[:, step : step + 1]
                # Dynamically switch threshold between 0.40 and 0.95 at every step
                thr = 0.40 if (step % 2 == 0) else 0.95

                ref_out = ref_model.forward_inference(
                    tok, kv_cache=ref_kv, early_exit_threshold=thr, use_cache=True
                )
                grp_out = graph_model.forward_inference(
                    tok, kv_cache=grp_kv, early_exit_threshold=thr, use_cache=True
                )
                ref_kv = ref_out["kv_cache"]
                grp_kv = grp_out["kv_cache"]

                assert torch.isfinite(grp_out["logits"]).all()
                assert torch.equal(ref_out["exit_steps"], grp_out["exit_steps"])
                torch.testing.assert_close(grp_out["logits"], ref_out["logits"], atol=1e-5, rtol=1e-4)

                cur_kv_len = 125 + step + 1
                if cur_kv_len <= 256:
                    seen_buckets_before_grow.update(cap for cap, _ in graph_model._graph_buckets.keys())
                if cur_kv_len == 256:
                    assert 128 in seen_buckets_before_grow
                    assert 256 in seen_buckets_before_grow
                if cur_kv_len == 257:
                    # ws.grow(512) must bump storage_gen and clear stale 128/256 graphs
                    assert graph_model._static_ws.storage_gen > gen_before_grow
                    assert set(graph_model._graph_buckets.keys()) == {(512, 3)}
                    for k_buf, v_buf in graph_model._static_ws.core_kv:
                        assert torch.isfinite(k_buf).all() and torch.isfinite(v_buf).all()
                        assert torch.all(k_buf[:, :, cur_kv_len:, :] == 0)
                        assert torch.all(v_buf[:, :, cur_kv_len:, :] == 0)

        # Verify kv_len > max_graph_kv_cap cleanly falls back to eager static KV without error
        fallback_model = copy.deepcopy(ref_model).eval()
        fallback_model.prepare_for_inference(enable_cuda_graph=True, max_graph_kv_cap=128)
        with torch.no_grad():
            fb_pre = fallback_model.forward_inference(prefill_ids, early_exit_threshold=0.7, use_cache=True)
            rf_pre = ref_model.forward_inference(prefill_ids, early_exit_threshold=0.7, use_cache=True)
            fb_kv = fb_pre["kv_cache"]
            rf_kv = rf_pre["kv_cache"]
            for step in range(8):  # kv_len 126..133 crosses max_graph_kv_cap=128
                tok = decode_ids[:, step : step + 1]
                fb_out = fallback_model.forward_inference(
                    tok, kv_cache=fb_kv, early_exit_threshold=0.55, use_cache=True
                )
                rf_out = ref_model.forward_inference(
                    tok, kv_cache=rf_kv, early_exit_threshold=0.55, use_cache=True
                )
                fb_kv = fb_out["kv_cache"]
                rf_kv = rf_out["kv_cache"]
                assert torch.equal(fb_out["exit_steps"], rf_out["exit_steps"])
                torch.testing.assert_close(fb_out["logits"], rf_out["logits"], atol=1e-5, rtol=1e-4)
        fallback_model.clear_inference_cache()
    finally:
        graph_model.clear_inference_cache()
        del ref_model, graph_model
        torch.cuda.empty_cache()


@pytest.mark.skipif(
    (not torch.cuda.is_available()) or (not STAGE3_FINAL_DIR.is_dir()),
    reason="CUDA and checkpoints_4k/stage3/final are required for integration test",
)
def test_stage3_final_load_chat_stream_and_unload_vram() -> None:
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    vram_baseline_mb = torch.cuda.memory_allocated() / (1024.0 * 1024.0)

    mm = ModelManager(AppConfig())
    try:
        info = mm.load_model(STAGE3_FINAL_DIR, device="cuda")
        assert info["loaded"] is True
        assert info["has_lora"] is True
        assert info["device"] == "cuda"
        assert mm.model is not None

        buf_dtypes = {k: v.dtype for k, v in mm.model.named_buffers()}
        assert buf_dtypes["mgah_score_mean"] == torch.float32
        assert any(k.endswith("load_bias") and dt == torch.float32 for k, dt in buf_dtypes.items())

        resolved_low, _ = mm.resolve_inference_params(
            reasoning_effort="low",
            max_new_tokens=24,
            temperature=0.0,
        )
        res_chat = mm.chat(
            [{"role": "user", "content": "太阳系有哪些行星"}],
            seed=42,
            **resolved_low,
        )
        assert res_chat["completion_tokens"] > 0
        assert len(res_chat["text"]) > 0
        assert 1.0 <= res_chat["avg_exit_steps"] <= 4.0

        prompt = mm.build_chat_prompt([{"role": "user", "content": "太阳系有哪些行星"}])
        events = list(
            mm.stream_generate(
                prompt,
                early_exit_threshold=0.55,
                max_new_tokens=24,
                temperature=0.0,
                seed=42,
            )
        )
        deltas = [ev["delta"] for ev in events if ev["type"] == "delta"]
        done = [ev for ev in events if ev["type"] == "done"][-1]
        assert "".join(deltas) == done["raw_text"]
        assert not any("\ufffd" in d for d in deltas)
        assert done["completion_tokens"] > 0
    finally:
        unload_res = mm.unload_model()

    assert unload_res["unloaded"] is True
    assert mm.model is None
    assert unload_res["vram_after"]["allocated_mb"] < unload_res["vram_before"]["allocated_mb"]
    assert unload_res["vram_after"]["allocated_mb"] <= vram_baseline_mb + 32.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16 PEFT fallback precision check")
@pytest.mark.parametrize("case_name,extra_lora", [("rslora", {"use_rslora": True}), ("bias_lora", {"bias": "lora_only"})])
def test_peft_fallback_cuda_bf16_preserves_exact_fp32_buffers(
    tmp_path: Path,
    case_name: str,
    extra_lora: Dict[str, Any],
) -> None:
    """PEFT fallback (`lora_plan is None`) on CUDA BF16 must not truncate FP32 load_bias or mgah_* buffers to BF16."""
    fx = _build_synthetic_lora_fixture(tmp_path / case_name, lora_kwargs=extra_lora, save_dtype=torch.bfloat16)

    # Inject non-BF16-representable FP32 values into base mgah_* and checkpoint moe_biases.pt
    from safetensors.torch import load_file as st_load_file

    exact_mean = 0.31415927
    exact_var = 0.04123456
    exact_bias = 0.61803399

    s1_path = fx["s1_dir"] / "model.safetensors"
    s1_sd = {k: v.clone() for k, v in st_load_file(str(s1_path)).items()}
    s1_sd["mgah_score_mean"] = torch.tensor(exact_mean, dtype=torch.float32)
    s1_sd["mgah_score_var"] = torch.tensor(exact_var, dtype=torch.float32)
    s1_sd["mgah_ema_initialized"] = torch.tensor(1.0, dtype=torch.float32)
    save_file(s1_sd, str(s1_path))

    bias_t = torch.full((3, 4), exact_bias, dtype=torch.float32)
    torch.save({"core.layers.0.moe.load_bias": bias_t}, str(fx["s2_dir"] / "moe_biases.pt"))
    lc_path = fx["s2_dir"] / "loop_controls.safetensors"
    lc_sd = {k: v.clone() for k, v in st_load_file(str(lc_path)).items()}
    lc_sd["base_model.model.core.layers.0.moe.load_bias"] = bias_t.clone()
    save_file(lc_sd, str(lc_path))

    mm = ModelManager(fx["cfg"])
    info = mm.load_model(fx["s2_dir"], device="cuda")
    try:
        assert info["has_lora"] is True
        assert mm.model is not None
        bufs = dict(mm.model.named_buffers())
        assert bufs["core.layers.0.moe.load_bias"].dtype == torch.float32
        assert bufs["mgah_score_mean"].dtype == torch.float32
        assert bufs["mgah_score_var"].dtype == torch.float32
        torch.testing.assert_close(
            bufs["core.layers.0.moe.load_bias"].cpu(),
            bias_t,
            atol=1e-6,
            rtol=1e-6,
        )
        assert abs(float(bufs["mgah_score_mean"].item()) - exact_mean) < 1e-6
        assert abs(float(bufs["mgah_score_var"].item()) - exact_var) < 1e-6
    finally:
        mm.unload_model()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph VRAM leak regression check")
def test_cuda_graph_repeated_capture_and_clear_no_vram_leak() -> None:
    """Repeated CUDA Graph bucket capture + clear cycles must not leak cuBLAS stream workspace VRAM."""
    device = torch.device("cuda")
    cfg = _make_model_cfg(use_gated_attn=True, n_loops=4, engram_conv_kernel=4, max_seq_len=256)

    def _run_one_cycle() -> float:
        m = _clone_reference_model(cfg, seed=808).to(device=device, dtype=torch.bfloat16)
        _ensure_fp32_moe_biases(m)
        m.prepare_for_inference(enable_cuda_graph=True, max_graph_kv_cap=256)
        try:
            prefill = torch.randint(8, cfg.vocab_size, (1, 16), device=device)
            tok = torch.randint(8, cfg.vocab_size, (1, 1), device=device)
            with torch.no_grad():
                kv = m.forward_inference(prefill, early_exit_threshold=0.7, use_cache=True)["kv_cache"]
                for _ in range(4):
                    kv = m.forward_inference(tok, kv_cache=kv, early_exit_threshold=0.7, use_cache=True)["kv_cache"]
        finally:
            m.clear_inference_cache()
            del m
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return torch.cuda.memory_allocated() / (1024.0 * 1024.0)

    after_cycle1 = _run_one_cycle()
    after_cycle2 = _run_one_cycle()
    after_cycle3 = _run_one_cycle()
    assert after_cycle3 <= after_cycle1 + 1.0, (
        f"VRAM leaked across CUDA Graph capture/clear cycles: "
        f"cycle1={after_cycle1:.3f}MB, cycle2={after_cycle2:.3f}MB, cycle3={after_cycle3:.3f}MB"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for interleaved CUDA Graph & cancel test")
def test_cuda_graph_interleaved_caches_and_stream_cancel_lock_release(tmp_path: Path) -> None:
    """Interleaved/branched CUDA Graph sessions stay exact, and stream_generate cancel_event releases _lock cleanly."""
    device = torch.device("cuda")
    cfg = _make_model_cfg(use_gated_attn=True, n_loops=4, active_loops=3, max_seq_len=512)
    ref_model = _clone_reference_model(cfg, seed=901).to(device=device, dtype=torch.bfloat16)
    _ensure_fp32_moe_biases(ref_model)
    opt_model = copy.deepcopy(ref_model).eval()
    opt_model.prepare_for_inference(enable_cuda_graph=True, max_graph_kv_cap=512)

    try:
        torch.manual_seed(902)
        seq_a = torch.randint(8, cfg.vocab_size, (1, 10), device=device)
        seq_b = torch.randint(8, cfg.vocab_size, (1, 140), device=device)
        toks = [torch.randint(8, cfg.vocab_size, (1, 1), device=device) for _ in range(4)]

        with torch.no_grad():
            r_a0 = ref_model.forward_inference(seq_a, early_exit_threshold=0.65, use_cache=True)
            r_a1 = ref_model.forward_inference(toks[0], kv_cache=r_a0["kv_cache"], early_exit_threshold=0.65, use_cache=True)
            r_a2 = ref_model.forward_inference(toks[1], kv_cache=r_a1["kv_cache"], early_exit_threshold=0.65, use_cache=True)
            r_a1_br = ref_model.forward_inference(toks[2], kv_cache=r_a1["kv_cache"], early_exit_threshold=0.65, use_cache=True)

            o_a0 = opt_model.forward_inference(seq_a, early_exit_threshold=0.65, use_cache=True)
            o_a1 = opt_model.forward_inference(toks[0], kv_cache=o_a0["kv_cache"], early_exit_threshold=0.65, use_cache=True)
            # Interleave a longer session hitting bucket 256
            o_b0 = opt_model.forward_inference(seq_b, early_exit_threshold=0.65, use_cache=True)
            _ = opt_model.forward_inference(toks[3], kv_cache=o_b0["kv_cache"], early_exit_threshold=0.65, use_cache=True)
            # Resume session A and branch from o_a1
            o_a2 = opt_model.forward_inference(toks[1], kv_cache=o_a1["kv_cache"], early_exit_threshold=0.65, use_cache=True)
            o_a1_br = opt_model.forward_inference(toks[2], kv_cache=o_a1["kv_cache"], early_exit_threshold=0.65, use_cache=True)

        for r_s, o_s in ((r_a1, o_a1), (r_a2, o_a2), (r_a1_br, o_a1_br)):
            assert torch.equal(r_s["exit_steps"], o_s["exit_steps"])
            torch.testing.assert_close(o_s["logits"].float(), r_s["logits"].float(), atol=1e-2, rtol=1e-2)
    finally:
        opt_model.clear_inference_cache()
        del opt_model, ref_model
        torch.cuda.empty_cache()

    # Verify stream_generate cancel_event releases ModelManager._lock and preserves deterministic state
    fx = _build_synthetic_lora_fixture(tmp_path / "cancel_fx")
    mm = ModelManager(fx["cfg"])
    mm.load_model(fx["s1_dir"], device="cuda")
    try:
        cancel_ev = threading.Event()
        seen = 0
        for ev in mm.stream_generate("Hello world", max_new_tokens=16, temperature=0.0, cancel_event=cancel_ev):
            if ev["type"] == "delta":
                seen += 1
                if seen >= 2:
                    cancel_ev.set()
        acquired = mm._lock.acquire(blocking=False)
        assert acquired, "ModelManager._lock was not released after cancel_event"
        mm._lock.release()

        out_a = mm.generate("Hello world", max_new_tokens=8, temperature=0.0)
        out_b = mm.generate("Hello world", max_new_tokens=8, temperature=0.0)
        assert out_a["token_ids"] == out_b["token_ids"]
    finally:
        mm.unload_model()
