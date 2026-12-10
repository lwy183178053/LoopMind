from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch

from myllm.config import ModelConfig, load_config
from myllm.model import MyLLMLoopMoE
from myllm.model.layers import RotaryEmbedding
from myllm.model.moe import FineGrainedMoE
from myllm.train.optim import MuonAdamW, is_engram_table_parameter, is_muon_parameter

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _tiny_config(**overrides) -> ModelConfig:
    base = dict(
        model_name="LoopMind-1.3B-Tiny",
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


def test_loopmind_1_3b_default_config_and_optional_gated_attn_off() -> None:
    cfg = ModelConfig()
    assert cfg.model_name == "LoopMind-1.3B"
    assert cfg.vocab_size == 49152
    assert cfg.d_model == 1536
    assert cfg.n_q_heads == 12
    assert cfg.n_kv_heads == 4
    assert cfg.head_dim == 128
    assert cfg.n_prelude == 2
    assert cfg.n_core_layers == 8
    assert cfg.n_coda == 2
    assert cfg.n_loops == 3
    assert cfg.use_qk_norm is True
    assert cfg.use_gated_attn is True
    assert cfg.d_ff_shared_expert == 1024
    assert cfg.n_routed_experts == 16
    assert cfg.top_k == 2
    assert cfg.d_ff_expert == 1024
    assert cfg.engram_buckets == 524288
    assert cfg.engram_dim == 384
    assert cfg.active_loops is None
    assert cfg.yarn_factor == 1.0
    assert cfg.init_mode == "mup_depth_scaled"

    tiny_nogate = ModelConfig(
        vocab_size=128,
        d_model=32,
        max_seq_len=16,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=8,
        use_gated_attn=False,
        n_prelude=1,
        n_core_layers=1,
        n_coda=1,
        n_loops=2,
        d_ff_dense=64,
        d_ff_shared_expert=32,
        n_routed_experts=4,
        top_k=2,
        d_ff_expert=32,
        engram_buckets=64,
        engram_dim=16,
    )
    model = MyLLMLoopMoE(tiny_nogate)
    sd_keys = set(model.state_dict().keys())
    assert not any("g_proj" in k for k in sd_keys)
    assert any("q_norm.weight" in k for k in sd_keys)
    assert any("k_norm.weight" in k for k in sd_keys)


def test_loopmind_1_3b_meta_param_counts_and_optim_partition() -> None:
    for cfg_name in (
        "default.yaml",
        "loopmind_1.3b_stage1a.yaml",
        "loopmind_1.3b_stage1b.yaml",
        "loopmind_1.3b_stage1c_64k.yaml",
        "loopmind_1.3b_posttrain.yaml",
    ):
        cfg = load_config(PROJECT_ROOT / "configs" / cfg_name)
        assert cfg.model.model_name == "LoopMind-1.3B"
        assert cfg.model.vocab_size == 49152
        assert cfg.model.use_gated_attn is True
        assert cfg.model.use_qk_norm is True
        assert cfg.model.init_mode == "mup_depth_scaled"

    cfg_1c = load_config(PROJECT_ROOT / "configs" / "loopmind_1.3b_stage1c_64k.yaml")
    assert cfg_1c.model.max_seq_len == 65536
    assert cfg_1c.model.use_flash_causal_only is True
    assert cfg_1c.model.use_chunked_ce is True
    assert cfg_1c.model.yarn_original_max_position_embeddings == 65536

    cfg_1a = load_config(PROJECT_ROOT / "configs" / "loopmind_1.3b_stage1a.yaml")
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

    assert g_proj_count == 2 + 8 + 2  # all 12 physical layers
    assert engram_table_params == 2 * 524288 * 384  # 402,653,184
    assert total_params == 1_302_395_957, f"Unexpected LoopMind-1.3B total params: {total_params:,}"


def test_gated_attn_and_shared_expert_dim() -> None:
    torch.manual_seed(7)
    cfg = _tiny_config()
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


def test_mup_depth_scaled_init() -> None:
    torch.manual_seed(11)
    cfg = _tiny_config(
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


def test_active_loops_1_to_3_seamless_resume() -> None:
    torch.manual_seed(13)
    cfg_1a = _tiny_config(active_loops=1)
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
    cfg_1b = _tiny_config(active_loops=None)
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


def test_yarn_rope_128k_and_bf16_preservation() -> None:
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
def test_chunked_ce_exact_value_and_grad_parity(coda_ckpt: bool) -> None:
    torch.manual_seed(29)
    cfg_ref = _tiny_config(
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


def test_64k_flash_causal_only_and_yarn_2x_128k() -> None:
    torch.manual_seed(31)
    cfg = _tiny_config(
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


def test_colab_hub_train_ctl_stable_end_key_stability(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ast
    import inspect
    import sys
    import types

    scripts_dir = str(PROJECT_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import colab_hub_train_ctl as ctl

    # 1) Direct unit check on module helpers
    s1_dir = tmp_path / "checkpoints_1.3b_stage1b" / "stage1"
    stable_dir = s1_dir / "stable_end"
    final_dir = s1_dir / "final"
    nostep_dir = s1_dir / "stable_end_nostep"
    stable_dir.mkdir(parents=True)
    final_dir.mkdir(parents=True)
    nostep_dir.mkdir(parents=True)
    (stable_dir / "trainer_state.json").write_text('{"global_step": 68647}', encoding="utf-8")
    (final_dir / "trainer_state.json").write_text('{"global_step": 83920}', encoding="utf-8")

    assert ctl.read_snapshot_global_step(stable_dir) == 68647
    assert ctl.read_snapshot_global_step(final_dir) == 83920
    assert ctl.read_snapshot_global_step(nostep_dir) is None

    k_stable_a = ctl.build_snapshot_sync_key("checkpoints_1.3b_stage1b", "stable_end", snap_step=68647)
    k_stable_b = ctl.build_snapshot_sync_key("checkpoints_1.3b_stage1b", "stable_end", snap_step=68647)
    assert k_stable_a == "checkpoints_1.3b_stage1b/stage1/stable_end:step_68647"
    assert k_stable_a == k_stable_b
    assert ctl.build_snapshot_sync_key("checkpoints_1.3b_stage1b", "stable_end", snap_step=None) == "checkpoints_1.3b_stage1b/stage1/stable_end"

    # 2) Extract embedded `hf_sync_helper` from `cmd_launch` and verify `latest_name` advancing
    #    never mutates `stable_end`'s sync key or triggers redundant uploads.
    tree = ast.parse(inspect.getsource(ctl.cmd_launch))
    helper_src = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "hf_sync_helper":
                    helper_src = ast.literal_eval(node.value)
                    break
        if helper_src is not None:
            break
    assert isinstance(helper_src, str) and "def push_latest_ckpt" in helper_src

    uploaded_folders: list[tuple[str, str]] = []
    upload_events: list[tuple[str, str]] = []

    class _FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def upload_file(self, **kwargs):
            upload_events.append(("file", kwargs["path_in_repo"]))
            return None

        def upload_folder(self, **kwargs):
            uploaded_folders.append((kwargs["path_in_repo"], kwargs["commit_message"]))
            upload_events.append(("folder", kwargs["path_in_repo"]))

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = _FakeHfApi
    fake_hub.snapshot_download = lambda **kwargs: None
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setenv("HF_TOKEN", "hf_test_dummy")
    monkeypatch.setenv("HF_CKPT_REPO", "dummy/repo")

    ns: dict = {}
    exec(compile(helper_src, "<hf_sync_helper>", "exec"), ns)
    work_dir = tmp_path / "colab_work"
    ns["WORK"] = work_dir
    ns["STATE_PATH"] = work_dir / "logs" / "hf_sync_state.json"

    s1_work = work_dir / "checkpoints_1.3b_stage1b" / "stage1"
    (s1_work / "stable_end").mkdir(parents=True)
    (s1_work / "stable_end" / "trainer_state.json").write_text('{"global_step": 68647}', encoding="utf-8")

    state = None
    for step_name in ("step_070000", "step_072000", "step_074000"):
        (s1_work / step_name).mkdir(parents=True, exist_ok=True)
        (s1_work / "latest.json").write_text(f'{{"rel_path": "{step_name}"}}', encoding="utf-8")
        state = ns["push_latest_ckpt"]("checkpoints_1.3b_stage1b", state=state)

    assert state is not None
    assert state["pushed_snapshots"] == ["checkpoints_1.3b_stage1b/stage1/stable_end:step_68647"]
    stable_uploads = [p for p, _ in uploaded_folders if p.endswith("/stable_end")]
    assert len(stable_uploads) == 1
    assert len([p for p, _ in uploaded_folders if "step_07" in p]) == 3

    # Atomic HF ordering: each step folder must be uploaded strictly BEFORE latest.json
    for step_name in ("step_070000", "step_072000", "step_074000"):
        folder_idx = upload_events.index(("folder", f"checkpoints_1.3b_stage1b/stage1/{step_name}"))
        next_latest_idx = next(
            i for i, ev in enumerate(upload_events)
            if i > folder_idx and ev == ("file", "checkpoints_1.3b_stage1b/stage1/latest.json")
        )
        assert folder_idx < next_latest_idx
        # Ensure no latest.json upload happened immediately before this step folder within the same push call
        assert upload_events[folder_idx + 1] == ("file", "checkpoints_1.3b_stage1b/stage1/latest.json")


def test_generate_restores_training_mode_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _tiny_config()
    model = MyLLMLoopMoE(cfg)
    prompt = torch.randint(8, cfg.vocab_size, (1, 4))

    def _boom(*args, **kwargs):
        raise RuntimeError("injected generation error")

    monkeypatch.setattr(model, "forward_inference", _boom)

    model.train()
    assert model.training is True
    with pytest.raises(RuntimeError, match="injected generation error"):
        model.generate(prompt, max_new_tokens=3)
    assert model.training is True

    model.eval()
    assert model.training is False
    with pytest.raises(RuntimeError, match="injected generation error"):
        model.generate(prompt, max_new_tokens=3)
    assert model.training is False


def test_sft_dpo_flash_causal_only_guard_and_stage1c_yarn_config(tmp_path: Path) -> None:
    from safetensors.torch import save_model
    from torch.utils.data import Dataset

    from myllm.config import AppConfig, DataConfig, ServeConfig, TrainConfig
    from myllm.train import DPOTrainer, SFTTrainer, unwrap_model
    from myllm.train.dpo import _guard_flash_causal_only as dpo_guard
    from myllm.train.sft import _guard_flash_causal_only as sft_guard

    # 1) Verify LoopMind-1.3B Stage 1C 64K & Posttrain configs
    cfg_1c = load_config(PROJECT_ROOT / "configs" / "loopmind_1.3b_stage1c_64k.yaml")
    assert cfg_1c.model.max_seq_len == 65536
    assert cfg_1c.model.rope_theta == pytest.approx(2000000.0)
    assert cfg_1c.model.yarn_original_max_position_embeddings == 65536
    assert cfg_1c.model.yarn_factor == pytest.approx(1.0)
    assert cfg_1c.model.use_flash_causal_only is True

    cfg_post = load_config(PROJECT_ROOT / "configs" / "loopmind_1.3b_posttrain.yaml")
    assert cfg_post.model.use_flash_causal_only is False

    # 2) Direct guard helper checks
    for guard_fn in (sft_guard, dpo_guard):
        mcfg = _tiny_config(use_flash_causal_only=True)
        m = MyLLMLoopMoE(copy.deepcopy(mcfg))
        with pytest.warns(UserWarning, match="use_flash_causal_only"):
            guard_fn(mcfg, m)
        assert mcfg.use_flash_causal_only is False
        assert m.config.use_flash_causal_only is False

    # 3) Full-parameter SFTTrainer & DPOTrainer init on CPU with use_flash_causal_only=True inherited
    tiny_mcfg = _tiny_config(use_flash_causal_only=True)
    base_dir = tmp_path / "stage1_base"
    base_dir.mkdir(parents=True)
    base_model = MyLLMLoopMoE(tiny_mcfg)
    save_model(base_model, str(base_dir / "model.safetensors"))

    class _DummySFT(Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int):
            x = torch.randint(8, tiny_mcfg.vocab_size, (8,))
            return {"input_ids": x, "labels": x.clone(), "doc_ids": torch.zeros_like(x), "attention_mask": torch.ones_like(x)}

    class _DummyDPO(Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int):
            x = torch.randint(8, tiny_mcfg.vocab_size, (8,))
            return {
                "chosen_input_ids": x,
                "chosen_labels": x.clone(),
                "chosen_attention_mask": torch.ones_like(x),
                "rejected_input_ids": x,
                "rejected_labels": x.clone(),
                "rejected_attention_mask": torch.ones_like(x),
            }

    app_cfg = AppConfig(
        model=tiny_mcfg,
        data=DataConfig(processed_dir=str(tmp_path / "proc"), sft_max_seq_len=16, dpo_max_seq_len=16),
        train=TrainConfig(
            device="cpu",
            dtype="float32",
            checkpoints_dir=str(tmp_path / "ckpts"),
            logs_dir=str(tmp_path / "logs"),
        ),
        serve=ServeConfig(),
    )

    with pytest.warns(UserWarning, match="use_flash_causal_only"):
        sft_trainer = SFTTrainer(
            copy.deepcopy(app_cfg),
            base_checkpoint=str(base_dir),
            train_dataset=_DummySFT(),
            val_dataset=_DummySFT(),
        )
    assert sft_trainer.mcfg.use_flash_causal_only is False
    assert unwrap_model(sft_trainer.model).config.use_flash_causal_only is False

    # Save a Stage 2 checkpoint and verify DPOTrainer also disables inherited use_flash_causal_only=True
    s2_dir = sft_trainer.ckpt_mgr.save_checkpoint(
        model=sft_trainer.model,
        optimizer=sft_trainer.optimizer,
        scheduler=sft_trainer.scheduler,
        global_step=1,
        epoch=0,
        dataset_cursor=0,
        config=sft_trainer.config,
        is_final=True,
    )
    with pytest.warns(UserWarning, match="use_flash_causal_only"):
        dpo_trainer = DPOTrainer(
            copy.deepcopy(app_cfg),
            stage2_checkpoint=str(s2_dir),
            train_dataset=_DummyDPO(),
            val_dataset=_DummyDPO(),
        )
    assert dpo_trainer.mcfg.use_flash_causal_only is False
    assert unwrap_model(dpo_trainer.model).config.use_flash_causal_only is False


def test_doc_links_removed_stale_docs_and_meta_param_counts() -> None:
    import re

    # 1) Removed stale docs must not exist
    for stale_rel in (
        "doc/PROJECT_MAP.md",
        "doc/loopmind_v2_2b_plan.md",
        "doc/ROOT_CAUSE_STAGE1_CONTINUATION.md",
        "doc/V2_LOCAL_PREP_WORKFLOW.md",
    ):
        assert not (PROJECT_ROOT / stale_rel).exists(), f"Stale doc should remain deleted: {stale_rel}"

    # 2) All local markdown links in the active docs must resolve to existing files
    active_docs = (
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "scripts" / "README.md",
        PROJECT_ROOT / "doc" / "DATA_LAYOUT.md",
        PROJECT_ROOT / "doc" / "TRAINING_AND_DATA_WORKFLOW.md",
        PROJECT_ROOT / "doc" / "research_plan_and_ablations.md",
    )
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    for doc_path in active_docs:
        assert doc_path.is_file(), f"Missing doc: {doc_path}"
        in_fence = False
        for line in doc_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for match in link_re.finditer(line):
                target = match.group(1).strip().split()[0]
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                target_path_str = target.split("#", 1)[0]
                if not target_path_str:
                    continue
                resolved = (doc_path.parent / target_path_str).resolve()
                assert resolved.exists(), f"Broken link {target!r} in {doc_path}"

    # 3) Exact meta-device deduplicated param count for LoopMind-1.3B (1,302,395,957) across all official configs
    expected_counts = {
        "configs/default.yaml": 1_302_395_957,
        "configs/loopmind_1.3b_stage1a.yaml": 1_302_395_957,
        "configs/loopmind_1.3b_stage1b.yaml": 1_302_395_957,
        "configs/loopmind_1.3b_stage1c_64k.yaml": 1_302_395_957,
        "configs/loopmind_1.3b_posttrain.yaml": 1_302_395_957,
    }
    for rel_cfg, expected_params in expected_counts.items():
        cfg = load_config(PROJECT_ROOT / rel_cfg)
        with torch.device("meta"):
            model = MyLLMLoopMoE(cfg.model)
        seen: set[int] = set()
        total = 0
        for _, p in model.named_parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        assert total == expected_params, f"{rel_cfg}: expected {expected_params:,}, got {total:,}"


def test_moe_batched_bmm_parity_and_imbalance_fallback() -> None:
    """Verify fused batched BMM MoE dispatch matches sparse loop (fwd + bwd) and guards single-expert collapse."""
    mcfg = ModelConfig(
        vocab_size=256,
        d_model=64,
        max_seq_len=64,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        n_prelude=1,
        n_coda=1,
        n_core_layers=1,
        n_loops=2,
        d_ff_dense=128,
        n_shared_experts=1,
        d_ff_shared_expert=64,
        n_routed_experts=8,
        top_k=2,
        d_ff_expert=64,
        use_engram=False,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    torch.manual_seed(123)
    moe = FineGrainedMoE(mcfg).to(device=device, dtype=dtype)
    assert moe._can_use_batched_experts() is True

    n_tok = 256
    x_loop = torch.randn(n_tok, mcfg.d_model, device=device, dtype=dtype, requires_grad=True)
    x_bmm = x_loop.detach().clone().requires_grad_(True)
    logits = torch.randn(n_tok, mcfg.n_routed_experts, device=device) * 0.2
    probs = torch.sigmoid(logits)
    topk_idx = torch.topk(probs, k=mcfg.top_k, dim=-1).indices
    raw_w = torch.gather(probs, -1, topk_idx)
    weights = (raw_w / (raw_w.sum(-1, keepdim=True) + 1e-6)).to(dtype)

    flat_e = topk_idx.reshape(-1)
    counts = torch.bincount(flat_e, minlength=mcfg.n_routed_experts)
    order = torch.argsort(flat_e)
    sorted_e = flat_e[order]
    tok_idx = order // mcfg.top_k
    sw = weights.reshape(-1)[order].unsqueeze(-1)

    y_loop = moe._dispatch_routed_loop(x_loop[tok_idx], tok_idx, sw, counts, x_loop)
    y_loop.float().sum().backward()
    gx_loop = x_loop.grad.detach().clone()
    gw_loop = moe.routed_experts[0].gate_proj.weight.grad.detach().clone()
    moe.zero_grad(set_to_none=True)

    y_bmm = moe._dispatch_routed_bmm(x_bmm[tok_idx], sorted_e, tok_idx, sw, counts, x_bmm)
    y_bmm.float().sum().backward()
    gx_bmm = x_bmm.grad.detach().clone()
    gw_bmm = moe.routed_experts[0].gate_proj.weight.grad.detach().clone()
    moe.zero_grad(set_to_none=True)

    atol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(y_bmm, y_loop, atol=atol, rtol=1e-2)
    torch.testing.assert_close(gx_bmm, gx_loop, atol=atol, rtol=1e-2)
    torch.testing.assert_close(gw_bmm, gw_loop, atol=0.1 if dtype == torch.bfloat16 else 1e-4, rtol=2e-2)

    # Degenerate 100% single-expert collapse must trigger fallback cleanly without OOM or error
    collapsed_idx = torch.zeros((n_tok, mcfg.top_k), dtype=torch.long, device=device)
    collapsed_counts = torch.bincount(collapsed_idx.reshape(-1), minlength=mcfg.n_routed_experts)
    c_order = torch.argsort(collapsed_idx.reshape(-1))
    y_coll = moe._dispatch_routed_bmm(
        x_bmm.detach()[c_order // mcfg.top_k],
        collapsed_idx.reshape(-1)[c_order],
        c_order // mcfg.top_k,
        weights.reshape(-1)[c_order].unsqueeze(-1),
        collapsed_counts,
        x_bmm.detach(),
    )
    assert y_coll.shape == x_bmm.shape and torch.isfinite(y_coll).all()


def test_stage1b_stable_end_exact_step_alignment(tmp_path: Path) -> None:
    """Regression guard: Stage 1B target step must match exact `int(round(total * decay_start_ratio))` (68,647)
    with zero wasted decay steps at 4K, and Stage 1C resumes from `stable_end` at full plateau LR."""
    import json
    from torch.utils.data import Dataset
    from myllm.config import AppConfig, DataConfig, ServeConfig, TrainConfig
    from myllm.train.pretrain import PretrainTrainer

    cfg_1b = load_config(PROJECT_ROOT / "configs" / "loopmind_1.3b_stage1b.yaml")
    cfg_1c = load_config(PROJECT_ROOT / "configs" / "loopmind_1.3b_stage1c_64k.yaml")

    assert cfg_1b.train.pretrain_total_steps == 83920
    assert cfg_1c.train.pretrain_total_steps == 83920
    assert cfg_1b.train.pretrain_decay_start_ratio == pytest.approx(0.818)
    assert cfg_1c.train.pretrain_decay_start_ratio == pytest.approx(0.818)
    assert cfg_1b.train.pretrain_save_stable_snapshot is True
    assert cfg_1c.train.pretrain_save_stable_snapshot is False

    exact_stable_step = int(round(cfg_1b.train.pretrain_total_steps * float(cfg_1b.train.pretrain_decay_start_ratio)))
    assert exact_stable_step == 68647

    # Configs and canonical docs must reflect exact 68,647 and contain zero stale 68,670 drift
    checked_files = (
        PROJECT_ROOT / "configs" / "loopmind_1.3b_stage1b.yaml",
        PROJECT_ROOT / "configs" / "loopmind_1.3b_stage1c_64k.yaml",
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "doc" / "TRAINING_AND_DATA_WORKFLOW.md",
        PROJECT_ROOT / "doc" / "research_plan_and_ablations.md",
    )
    for fpath in checked_files:
        text = fpath.read_text(encoding="utf-8")
        assert "68,670" not in text and "68670" not in text, f"Stale 68,670 found in {fpath}"
        assert "68,647" in text, f"Expected exact stable_end step 68,647 in {fpath}"

    wf_text = (PROJECT_ROOT / "doc" / "TRAINING_AND_DATA_WORKFLOW.md").read_text(encoding="utf-8")
    assert "--max-steps 38150" in wf_text
    assert "--max-steps 68647" in wf_text

    # Sole-V1 tokenizer training default must match 49,152 (no legacy 32832 default)
    import inspect
    from myllm.data.tokenizer import train_bilingual_tokenizer

    assert inspect.signature(train_bilingual_tokenizer).parameters["vocab_size"].default == 49152

    # Behavioral check on tiny PretrainTrainer: stopping at exact `decay_start_steps` writes `stable_end`
    # at full plateau LR (1.0x) with zero decay steps, and Stage 1C resumes smoothly into cosine decay.
    class _TinyPretrainDS(Dataset):
        def __init__(self, n: int = 16, seq_len: int = 16, vocab_size: int = 256) -> None:
            g = torch.Generator().manual_seed(11)
            self.tok = torch.randint(8, vocab_size, (n, seq_len + 1), generator=g)
            self.doc = torch.zeros((n, seq_len), dtype=torch.long)

        def __len__(self) -> int:
            return self.tok.shape[0]

        def __getitem__(self, i: int):
            return {
                "input_ids": self.tok[i, :-1],
                "labels": self.tok[i, 1:],
                "doc_ids": self.doc[i],
                "attention_mask": torch.ones(self.tok.shape[1] - 1, dtype=torch.long),
            }

    ds = _TinyPretrainDS()
    app_1b = AppConfig(
        model=_tiny_config(max_seq_len=16, use_engram=False),
        data=DataConfig(tokenizer_dir=str(tmp_path / "no_tok"), processed_dir=str(tmp_path / "no_proc"), vocab_size=256, max_seq_len=16),
        train=TrainConfig(
            seed=7,
            dtype="float32",
            device="cpu",
            use_compile=False,
            checkpoints_dir=str(tmp_path / "ckpt_1b"),
            logs_dir=str(tmp_path / "logs_1b"),
            pretrain_micro_batch_size=2,
            pretrain_grad_accum_steps=1,
            pretrain_total_steps=11,
            pretrain_warmup_steps=2,
            pretrain_phase_a_ratio=0.591,
            pretrain_decay_start_ratio=0.818,
            pretrain_save_stable_snapshot=True,
            pretrain_eval_interval=100,
            pretrain_save_interval=100,
            pretrain_probe_interval=100,
            phase_b_prior=[0.45, 0.33, 0.22],
        ),
        serve=ServeConfig(),
    )
    expected_tiny_stable = int(round(11 * 0.818))
    assert expected_tiny_stable == 9

    trainer_1b = PretrainTrainer(app_1b, max_steps=expected_tiny_stable, train_dataset=ds, val_dataset=ds)
    assert trainer_1b.decay_start_steps == expected_tiny_stable
    res_1b = trainer_1b.train()
    assert res_1b["global_step"] == expected_tiny_stable
    assert trainer_1b.scheduler.lr_multiplier(expected_tiny_stable) == pytest.approx(1.0)

    stable_dir = tmp_path / "ckpt_1b" / "stage1" / "stable_end"
    assert (stable_dir / "trainer_state.json").is_file()
    state_1b = json.loads((stable_dir / "trainer_state.json").read_text(encoding="utf-8"))
    assert state_1b["global_step"] == expected_tiny_stable

    # Stage 1C resumes from `stable_end` with `--reset-cursor` and finishes remaining decay steps -> 11
    app_1c = copy.deepcopy(app_1b)
    app_1c.train.checkpoints_dir = str(tmp_path / "ckpt_1c")
    app_1c.train.logs_dir = str(tmp_path / "logs_1c")
    app_1c.train.pretrain_save_stable_snapshot = False
    trainer_1c = PretrainTrainer(
        app_1c,
        resume=str(stable_dir),
        reset_cursor=True,
        max_steps=11,
        train_dataset=ds,
        val_dataset=ds,
    )
    assert trainer_1c.global_step == expected_tiny_stable
    assert trainer_1c.scheduler.lr_multiplier(trainer_1c.global_step) == pytest.approx(1.0)
    res_1c = trainer_1c.train()
    assert res_1c["global_step"] == 11
    assert trainer_1c.scheduler.lr_multiplier(11) == pytest.approx(app_1c.train.pretrain_min_lr_ratio)


def test_per_block_grad_checkpoint_parity_and_moe_load_frac_invariance() -> None:
    torch.manual_seed(77)
    cfg_no_ckpt = _tiny_config(
        n_prelude=2,
        n_core_layers=3,
        n_coda=2,
        n_loops=3,
        residual_mode="attnres",
        loop_kv_mode="reuse_loop0",
        use_moe=True,
        use_engram=True,
        use_gated_attn=True,
        grad_checkpoint=False,
        coda_grad_checkpoint=False,
    )
    cfg_ckpt = copy.deepcopy(cfg_no_ckpt)
    cfg_ckpt.grad_checkpoint = True

    m_ref = MyLLMLoopMoE(cfg_no_ckpt).train()
    m_ckpt = MyLLMLoopMoE(cfg_ckpt).train()
    m_ckpt.load_state_dict(m_ref.state_dict(), strict=True)

    x = torch.randint(8, cfg_no_ckpt.vocab_size, (2, 16))
    labels = x.clone()
    doc_ids = torch.zeros_like(x)
    doc_ids[0, 8:] = 1
    attn_mask = torch.ones_like(x)

    out_ref = m_ref(
        x,
        labels=labels,
        doc_ids=doc_ids,
        attention_mask=attn_mask,
        phase="B",
        early_exit_beta=0.02,
        update_mgah_ema=False,
    )
    out_ckpt = m_ckpt(
        x,
        labels=labels,
        doc_ids=doc_ids,
        attention_mask=attn_mask,
        phase="B",
        early_exit_beta=0.02,
        update_mgah_ema=False,
    )

    assert out_ref.loss is not None and out_ckpt.loss is not None
    torch.testing.assert_close(out_ckpt.loss, out_ref.loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_ckpt.ce_loss, out_ref.ce_loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_ckpt.aux_loss, out_ref.aux_loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_ckpt.z_loss, out_ref.z_loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_ckpt.kl_loss, out_ref.kl_loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_ckpt.moe_loads, out_ref.moe_loads, atol=1e-5, rtol=1e-5)

    out_ref.loss.backward()
    out_ckpt.loss.backward()

    # Exact parameter gradient parity across Prelude, Engram, Core (3-loop attnres + reuse_loop0 + MoE), and Coda
    for (n_r, p_r), (n_c, p_c) in zip(m_ref.named_parameters(), m_ckpt.named_parameters()):
        assert n_r == n_c
        if p_r.grad is None:
            assert p_c.grad is None, f"Unexpected grad on {n_c}"
        else:
            assert p_c.grad is not None, f"Missing grad on {n_c}"
            torch.testing.assert_close(
                p_c.grad,
                p_r.grad,
                atol=1e-4,
                rtol=1e-4,
                msg=lambda m, name=n_c: f"Grad mismatch for {name}: {m}",
            )

    # MoE load_frac & update_load_bias invariance under per-block use_reentrant=False recomputation
    for l_idx, (l_r, l_c) in enumerate(zip(m_ref.core.layers, m_ckpt.core.layers)):
        frac_r = l_r.moe._accum_counts / l_r.moe._accum_tokens.unsqueeze(-1).clamp_min(1.0)
        frac_c = l_c.moe._accum_counts / l_c.moe._accum_tokens.unsqueeze(-1).clamp_min(1.0)
        torch.testing.assert_close(frac_c, frac_r, atol=1e-6, rtol=1e-6)

    m_ref.update_load_bias()
    m_ckpt.update_load_bias()
    for l_idx, (l_r, l_c) in enumerate(zip(m_ref.core.layers, m_ckpt.core.layers)):
        torch.testing.assert_close(l_c.moe.load_bias, l_r.moe.load_bias, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for per-block grad_checkpoint VRAM benchmark")
def test_cuda_bf16_per_block_grad_checkpoint_reduces_peak_vram() -> None:
    def _measure_peak(grad_ckpt: bool) -> int:
        torch.manual_seed(91)
        cfg = _tiny_config(
            d_model=256,
            max_seq_len=2048,
            n_q_heads=8,
            n_kv_heads=4,
            head_dim=32,
            n_prelude=2,
            n_core_layers=6,
            n_coda=2,
            n_loops=3,
            d_ff_dense=512,
            n_shared_experts=1,
            d_ff_shared_expert=256,
            n_routed_experts=8,
            top_k=2,
            d_ff_expert=256,
            engram_buckets=256,
            engram_dim=32,
            grad_checkpoint=grad_ckpt,
            coda_grad_checkpoint=True,
            use_flash_causal_only=True,
            use_chunked_ce=True,
            ce_chunk_size=256,
        )
        model = MyLLMLoopMoE(cfg).to(device="cuda", dtype=torch.bfloat16).train()
        x = torch.randint(8, cfg.vocab_size, (2, 2048), device="cuda")
        labels = x.clone()
        doc_ids = torch.zeros_like(x)
        attn_mask = torch.ones_like(x)

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()

        out = model(
            x,
            labels=labels,
            doc_ids=doc_ids,
            attention_mask=attn_mask,
            phase="B",
            early_exit_beta=0.02,
        )
        assert out.loss is not None and torch.isfinite(out.loss)
        out.loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)
        torch.cuda.synchronize()
        peak_delta = int(torch.cuda.max_memory_allocated() - base_mem)

        del model, out, grads, x, labels, doc_ids, attn_mask
        torch.cuda.empty_cache()
        return peak_delta

    try:
        peak_no_ckpt = _measure_peak(grad_ckpt=False)
        peak_per_block_ckpt = _measure_peak(grad_ckpt=True)
        assert peak_per_block_ckpt < peak_no_ckpt * 0.75, (
            f"Expected per-block grad_checkpoint=True to reduce peak VRAM delta significantly: "
            f"no_ckpt={peak_no_ckpt / (1024**2):.1f} MiB vs ckpt={peak_per_block_ckpt / (1024**2):.1f} MiB"
        )
    finally:
        torch.cuda.empty_cache()
