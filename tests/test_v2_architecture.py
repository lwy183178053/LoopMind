from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch

from myllm.config import ModelConfig, load_config
from myllm.model import MyLLMLoopMoE
from myllm.model.layers import RotaryEmbedding
from myllm.train.optim import MuonAdamW, is_engram_table_parameter, is_muon_parameter

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _tiny_v2_config(**overrides) -> ModelConfig:
    base = dict(
        model_name="LoopMind-2B-v2-Tiny",
        vocab_size=256,
        d_model=64,
        max_seq_len=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        use_qk_norm=True,
        use_gated_attn=True,
        rope_theta=100000.0,
        yarn_factor=1.0,
        n_prelude=1,
        n_core_layers=2,
        n_coda=1,
        n_loops=3,
        active_loops=None,
        d_ff_dense=128,
        n_shared_experts=1,
        d_ff_shared_expert=96,
        n_routed_experts=6,
        top_k=2,
        d_ff_expert=48,
        engram_buckets=128,
        engram_dim=32,
        engram_conv_kernel=4,
        tie_word_embeddings=True,
        use_engram=True,
        use_moe=True,
        use_early_exit=True,
        use_memory_guided_halting=True,
        mgah_fast_prior=[0.70, 0.22, 0.08],
        mgah_deep_prior=[0.15, 0.30, 0.55],
        loop_independent_norm=True,
        loop_independent_router=True,
        loop_gated_update=True,
        residual_mode="attnres",
        init_mode="mup_depth_scaled",
        grad_checkpoint=False,
        coda_grad_checkpoint=False,
        use_chunked_ce=False,
        ce_chunk_size=16,
    )
    base.update(overrides)
    return ModelConfig(**base)


def test_v1_default_backward_compatibility() -> None:
    cfg = ModelConfig()
    assert cfg.use_qk_norm is True
    assert cfg.use_gated_attn is False
    assert cfg.d_ff_shared_expert is None
    assert cfg.active_loops is None
    assert cfg.yarn_factor == 1.0
    assert cfg.init_mode == "fixed"
    assert cfg.use_chunked_ce is False

    tiny_v1 = ModelConfig(
        vocab_size=128,
        d_model=32,
        max_seq_len=16,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=8,
        n_prelude=1,
        n_core_layers=1,
        n_coda=1,
        n_loops=2,
        d_ff_dense=64,
        n_routed_experts=4,
        top_k=2,
        d_ff_expert=32,
        engram_buckets=64,
        engram_dim=16,
    )
    model = MyLLMLoopMoE(tiny_v1)
    sd_keys = set(model.state_dict().keys())
    assert not any("g_proj" in k for k in sd_keys)
    assert any("q_norm.weight" in k for k in sd_keys)
    assert any("k_norm.weight" in k for k in sd_keys)


def test_v2_2b_meta_param_counts_and_optim_partition() -> None:
    for cfg_name in (
        "loopmind_2b_v2_stage1a.yaml",
        "loopmind_2b_v2_stage1b.yaml",
        "loopmind_2b_v2_stage1c_64k.yaml",
    ):
        cfg = load_config(PROJECT_ROOT / "configs" / cfg_name)
        assert cfg.model.vocab_size == 49152
        assert cfg.model.use_gated_attn is True
        assert cfg.model.use_qk_norm is True
        assert cfg.model.init_mode == "mup_depth_scaled"

    cfg_1c = load_config(PROJECT_ROOT / "configs" / "loopmind_2b_v2_stage1c_64k.yaml")
    assert cfg_1c.model.max_seq_len == 65536
    assert cfg_1c.model.use_flash_causal_only is True
    assert cfg_1c.model.use_chunked_ce is True
    assert cfg_1c.model.yarn_original_max_position_embeddings == 65536

    cfg_1a = load_config(PROJECT_ROOT / "configs" / "loopmind_2b_v2_stage1a.yaml")
    with torch.device("meta"):
        model = MyLLMLoopMoE(cfg_1a.model)

    seen: set[int] = set()
    total_params = 0
    engram_table_params = 0
    g_proj_count = 0
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        total_params += p.numel()
        if is_engram_table_parameter(name, p):
            engram_table_params += p.numel()
        if name.endswith("attn.g_proj.weight"):
            g_proj_count += 1
            assert is_muon_parameter(name, p), f"{name} should be routed to Muon"

    assert g_proj_count == 4 + 10 + 4  # all 18 physical layers
    assert engram_table_params == 2 * 524288 * 384  # 402,653,184
    assert 2_550_000_000 <= total_params <= 2_700_000_000, f"Unexpected v2 total params: {total_params:,}"


def test_v2_gated_attn_and_shared_expert_dim() -> None:
    torch.manual_seed(7)
    cfg = _tiny_v2_config()
    model = MyLLMLoopMoE(cfg)
    moe0 = model.core.layers[0].moe
    assert moe0.shared_expert.gate_proj.out_features == 96
    assert moe0.routed_experts[0].gate_proj.out_features == 48

    x = torch.randint(8, cfg.vocab_size, (2, 12))
    labels = x.clone()
    out = model(x, labels=labels, phase="B", early_exit_beta=0.02)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()

    for name, p in model.named_parameters():
        if name.endswith("attn.g_proj.weight"):
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert float(p.grad.abs().sum().item()) > 0.0

    model.eval()
    gen = model.generate(x[:1, :6], max_new_tokens=4, temperature=0.0)
    assert len(gen["tokens"]) <= 4


def test_v2_mup_depth_scaled_init() -> None:
    torch.manual_seed(11)
    cfg = _tiny_v2_config(
        d_model=128,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=32,
        n_prelude=2,
        n_core_layers=4,
        n_coda=2,
        n_loops=3,
        d_ff_dense=256,
        d_ff_expert=128,
        d_ff_shared_expert=128,
        init_mode="mup_depth_scaled",
    )
    model = MyLLMLoopMoE(cfg)

    q_std = float(model.prelude[0].attn.q_proj.weight.std().item())
    o_std = float(model.prelude[0].attn.o_proj.weight.std().item())
    down_std = float(model.prelude[0].ffn.down_proj.weight.std().item())
    # n_eff = 2 + 4*3 + 2 = 16 -> depth_scale = 1/sqrt(32) ~= 0.1768
    expected_q = 1.0 / math.sqrt(128.0)
    expected_o = expected_q / math.sqrt(32.0)
    expected_down = (1.0 / math.sqrt(256.0)) / math.sqrt(32.0)

    assert abs(q_std - expected_q) / expected_q < 0.15
    assert abs(o_std - expected_o) / expected_o < 0.15
    assert abs(down_std - expected_down) / expected_down < 0.15

    # Special controls must remain preserved after mup_depth_scaled init
    assert torch.allclose(model.core.depth_queries, torch.zeros_like(model.core.depth_queries))
    assert torch.allclose(model.core.gate_a[0][0].bias, torch.full_like(model.core.gate_a[0][0].bias, -1.0))
    assert torch.allclose(model.core.exit_gate.exit_mem_proj.weight, torch.zeros_like(model.core.exit_gate.exit_mem_proj.weight))
    assert model.engram is not None
    assert torch.allclose(model.engram.conv.weight, torch.zeros_like(model.engram.conv.weight))


def test_v2_active_loops_1_to_3_seamless_resume() -> None:
    torch.manual_seed(13)
    cfg_1a = _tiny_v2_config(active_loops=1)
    model_1a = MyLLMLoopMoE(cfg_1a)
    opt_1a = MuonAdamW(model_1a, muon_lr=3e-3, adamw_lr=6e-4, engram_lr_mult=4.0)

    x = torch.randint(8, cfg_1a.vocab_size, (2, 10))
    labels = x.clone()
    out_1a = model_1a(x, labels=labels, phase="A", early_exit_beta=0.002)
    assert out_1a.loss is not None and torch.isfinite(out_1a.loss)
    assert float(out_1a.expected_loops.item()) == pytest.approx(1.0)
    assert float(out_1a.kl_loss.item()) == pytest.approx(0.0)
    assert out_1a.per_loop_ce is not None and tuple(out_1a.per_loop_ce.shape) == (1,)
    out_1a.loss.backward()
    opt_1a.step()
    model_1a.update_load_bias()
    model_1a.update_mgah_ema()

    model_1a.eval()
    inf_1a = model_1a.forward_inference(x[:1, :6], use_cache=True)
    assert int(inf_1a["exit_steps"].max().item()) == 1

    # Stage 1B unlocks all 3 loops with 100% identical state_dict & optimizer structure
    cfg_1b = _tiny_v2_config(active_loops=None)
    model_1b = MyLLMLoopMoE(cfg_1b)
    assert set(model_1a.state_dict().keys()) == set(model_1b.state_dict().keys())
    model_1b.load_state_dict(model_1a.state_dict(), strict=True)
    opt_1b = MuonAdamW(model_1b, muon_lr=3e-3, adamw_lr=6e-4, engram_lr_mult=4.0)
    opt_1b.load_state_dict(opt_1a.state_dict())

    out_1b = model_1b(x, labels=labels, phase="B", early_exit_beta=0.02)
    assert out_1b.loss is not None and torch.isfinite(out_1b.loss)
    assert out_1b.per_loop_ce is not None and tuple(out_1b.per_loop_ce.shape) == (3,)
    assert float(out_1b.exit_probs.sum().item()) == pytest.approx(1.0, abs=1e-5)
    out_1b.loss.backward()
    opt_1b.step()


def test_v2_yarn_rope_128k_and_bf16_preservation() -> None:
    rope_std = RotaryEmbedding(dim=128, max_position_embeddings=256, base=1_000_000.0, yarn_factor=1.0)
    rope_yarn = RotaryEmbedding(
        dim=128,
        max_position_embeddings=256,
        base=1_000_000.0,
        yarn_factor=4.0,
        yarn_original_max_position_embeddings=32768,
    )

    expected_mscale = 0.1 * math.log(4.0) + 1.0
    assert rope_yarn.mscale == pytest.approx(expected_mscale, rel=1e-6)
    # High frequency preserved; low frequency interpolated by 1 / yarn_factor
    assert float(rope_yarn.inv_freq[0].item()) == pytest.approx(float(rope_std.inv_freq[0].item()), rel=1e-5)
    assert float(rope_yarn.inv_freq[-1].item()) == pytest.approx(
        float(rope_std.inv_freq[-1].item()) / 4.0, rel=1e-4
    )

    # Preserve FP32 frequencies & mscale even after .to(dtype=torch.bfloat16)
    rope_yarn.to(dtype=torch.bfloat16)
    assert rope_yarn.inv_freq.dtype == torch.float32
    assert rope_yarn.cos_cached.dtype == torch.float32

    # Position IDs all the way to 128K (131,071)
    dummy = torch.zeros(1, 4, 128, dtype=torch.bfloat16)
    pos_ids = torch.tensor([[0, 32767, 65535, 131071]], dtype=torch.long)
    cos, sin = rope_yarn(dummy, position_ids=pos_ids)
    assert cos.shape == (1, 1, 4, 128)
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()
    sq_norm = (cos.pow(2) + sin.pow(2)).mean().item()
    assert sq_norm == pytest.approx(expected_mscale ** 2, rel=1e-4)


@pytest.mark.parametrize("coda_ckpt", [False, True])
def test_v2_chunked_ce_exact_value_and_grad_parity(coda_ckpt: bool) -> None:
    torch.manual_seed(29)
    cfg_ref = _tiny_v2_config(
        use_chunked_ce=False,
        ce_chunk_size=1024,
        coda_grad_checkpoint=coda_ckpt,
        active_loops=1,
    )
    cfg_chunk = copy.deepcopy(cfg_ref)
    cfg_chunk.use_chunked_ce = True
    cfg_chunk.ce_chunk_size = 7  # 2 * 16 = 32 tokens -> 5 uneven chunks (7,7,7,7,4)

    m_ref = MyLLMLoopMoE(cfg_ref)
    m_chunk = MyLLMLoopMoE(cfg_chunk)
    m_chunk.load_state_dict(m_ref.state_dict(), strict=True)

    x = torch.randint(8, cfg_ref.vocab_size, (2, 16))
    labels = x.clone()
    labels[0, 0] = -100
    labels[1, 15] = -100

    out_ref = m_ref(x, labels=labels, phase="A", early_exit_beta=0.0)
    out_chunk = m_chunk(x, labels=labels, phase="A", early_exit_beta=0.0)
    assert out_ref.loss is not None and out_chunk.loss is not None
    assert torch.allclose(out_ref.loss, out_chunk.loss, atol=1e-5, rtol=1e-5)

    out_ref.loss.backward()
    out_chunk.loss.backward()

    assert m_ref.tok_embeddings.weight.grad is not None
    assert m_chunk.tok_embeddings.weight.grad is not None
    assert torch.allclose(
        m_ref.tok_embeddings.weight.grad,
        m_chunk.tok_embeddings.weight.grad,
        atol=1e-4,
        rtol=1e-4,
    )


def test_v2_64k_flash_causal_only_and_yarn_2x_128k() -> None:
    torch.manual_seed(31)
    cfg = _tiny_v2_config(
        use_flash_causal_only=True,
        use_chunked_ce=True,
        ce_chunk_size=8,
        active_loops=None,
    )
    model = MyLLMLoopMoE(cfg)
    x = torch.randint(8, cfg.vocab_size, (2, 16))
    y = x.clone()
    doc_ids = torch.zeros_like(x)
    out = model(x, labels=y, doc_ids=doc_ids, attention_mask=torch.ones_like(x), phase="B", early_exit_beta=0.02)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()

    # Fixed 64K -> 128K YaRN 2x extrapolation check
    rope_64k_to_128k = RotaryEmbedding(
        dim=128,
        max_position_embeddings=256,
        base=2_000_000.0,
        yarn_factor=2.0,
        yarn_original_max_position_embeddings=65536,
    )
    dummy = torch.zeros(1, 3, 128, dtype=torch.bfloat16)
    pos_ids = torch.tensor([[0, 65535, 131071]], dtype=torch.long)
    cos, sin = rope_64k_to_128k(dummy, position_ids=pos_ids)
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()
    expected_mscale = 0.1 * math.log(2.0) + 1.0
    assert (cos.pow(2) + sin.pow(2)).mean().item() == pytest.approx(expected_mscale ** 2, rel=1e-4)
