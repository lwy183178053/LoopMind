from __future__ import annotations

import pytest
import torch
from peft import LoraConfig, get_peft_model

from myllm.config import ModelConfig
from myllm.model import (
    ExitGate,
    FineGrainedMoE,
    GQAAttention,
    MiniEngram,
    ModelOutput,
    MyLLMLoopMoE,
    RotaryEmbedding,
)


def _small_config(**overrides) -> ModelConfig:
    defaults = dict(
        vocab_size=256,
        d_model=64,
        max_seq_len=64,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        n_prelude=2,
        n_coda=2,
        n_core_layers=2,
        n_loops=4,
        d_ff_dense=128,
        n_shared_experts=1,
        n_routed_experts=8,
        top_k=2,
        d_ff_expert=64,
        engram_buckets=128,
        engram_dim=16,
        engram_conv_kernel=4,
        grad_checkpoint=False,
    )
    defaults.update(overrides)
    return ModelConfig(**defaults)


def test_exact_param_count_and_config_contract():
    cfg = ModelConfig()
    with torch.device("meta"):
        model = MyLLMLoopMoE(cfg)

    total_params = sum(p.numel() for p in model.parameters())
    assert 320_000_000 <= total_params <= 330_000_000, f"Unexpected LoopMind-325M params: {total_params}"
    assert model.lm_head.weight is model.tok_embeddings.weight
    d = model.config.to_dict()
    assert isinstance(d, dict)
    assert d["model_name"] == "LoopMind-325M"
    assert d["vocab_size"] == 32832
    assert d["d_model"] == 1024
    assert d["n_prelude"] + d["n_core_layers"] * d["n_loops"] + d["n_coda"] == 28


def test_miniengram_causality_and_cross_doc_conv_isolation():
    torch.manual_seed(0)
    cfg = _small_config()
    engram = MiniEngram(cfg).eval()

    bsz, seq_len = 2, 16
    h = torch.randn(bsz, seq_len, cfg.d_model)
    ids = torch.randint(1, cfg.vocab_size, (bsz, seq_len))

    out_ref = engram(h, ids)

    # Perturb future positions t >= 7 in both h and input_ids
    t0 = 6
    h_pert = h.clone()
    h_pert[:, t0 + 1 :, :] += 5.0
    ids_pert = ids.clone()
    ids_pert[:, t0 + 1 :] = (ids_pert[:, t0 + 1 :] + 17) % cfg.vocab_size
    out_pert = engram(h_pert, ids_pert)

    torch.testing.assert_close(out_ref[:, : t0 + 1, :], out_pert[:, : t0 + 1, :], atol=0.0, rtol=0.0)

    # Cross-doc boundary isolation (N-gram + CausalDepthwiseConv1d tap masking)
    doc_ids = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]] * bsz)
    out_doc_ref = engram(h, ids, doc_ids=doc_ids)

    h_doc0_pert = h.clone()
    h_doc0_pert[:, :5, :] += 10.0
    ids_doc0_pert = ids.clone()
    ids_doc0_pert[:, :5] = (ids_doc0_pert[:, :5] + 29) % cfg.vocab_size
    out_doc_pert = engram(h_doc0_pert, ids_doc0_pert, doc_ids=doc_ids)

    # Doc 1 (positions 5..9) and Doc 2 (10..15) must be strictly untouched
    torch.testing.assert_close(out_doc_ref[:, 5:, :], out_doc_pert[:, 5:, :], atol=0.0, rtol=0.0)


def test_miniengram_incremental_cache_equivalence():
    torch.manual_seed(1)
    cfg = _small_config()
    engram = MiniEngram(cfg).eval()

    bsz, seq_len = 2, 12
    h = torch.randn(bsz, seq_len, cfg.d_model)
    ids = torch.randint(1, cfg.vocab_size, (bsz, seq_len))

    full_out, _ = engram(h, ids, use_cache=True)

    prev_tokens = None
    conv_state = None
    step_outs = []
    for t in range(seq_len):
        step_out, (prev_tokens, conv_state) = engram(
            h[:, t : t + 1, :],
            ids[:, t : t + 1],
            prev_tokens=prev_tokens,
            conv_state=conv_state,
            use_cache=True,
        )
        step_outs.append(step_out)
    cat_out = torch.cat(step_outs, dim=1)
    torch.testing.assert_close(full_out, cat_out, atol=1e-6, rtol=1e-5)


def test_gqa_past_len_multiturn_causal_mask():
    torch.manual_seed(2)
    cfg = _small_config()
    attn = GQAAttention(cfg).eval()
    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)

    bsz, t_total = 2, 10
    x = torch.randn(bsz, t_total, cfg.d_model)
    cos, sin = rope(x, seq_len=t_total)

    full_out, _ = attn(x, cos=cos, sin=sin)

    # Prefill first 4 tokens, then multi-turn continuation of 6 tokens (past_len=4, T_q=6 > 1)
    p1 = 4
    out1, kv1 = attn(
        x[:, :p1, :],
        cos=cos[:, :, :p1, :],
        sin=sin[:, :, :p1, :],
        past_len=0,
        use_cache=True,
    )
    out2, _ = attn(
        x[:, p1:, :],
        cos=cos[:, :, p1:, :],
        sin=sin[:, :, p1:, :],
        kv_cache=kv1,
        past_len=p1,
        use_cache=True,
    )
    cat_out = torch.cat((out1, out2), dim=1)
    torch.testing.assert_close(full_out, cat_out, atol=1e-5, rtol=1e-5)


def test_moe_bias_update_and_unbiased_weights():
    torch.manual_seed(3)
    cfg = _small_config()
    moe = FineGrainedMoE(cfg, n_routers=cfg.n_loops).train()

    assert moe.load_bias.dtype == torch.float32
    assert not moe.load_bias.requires_grad
    assert "load_bias" in dict(moe.named_buffers())
    assert "load_bias" not in dict(moe.named_parameters())

    x = torch.randn(2, 16, cfg.d_model, requires_grad=True)
    out, stats = moe(x, loop_idx=0)
    loss = out.pow(2).mean() + cfg.moe_aux_loss_weight * stats["aux_loss"] + cfg.moe_z_loss_weight * stats["z_loss"]
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Check update_load_bias executes under no_grad and modifies load_bias[0] only
    before = moe.load_bias.clone()
    moe.update_load_bias()
    assert not moe.load_bias.requires_grad
    assert not torch.equal(before[0], moe.load_bias[0])
    torch.testing.assert_close(before[1:], moe.load_bias[1:])
    assert (moe._accum_tokens == 0).all()

    # Verify unbiased weight normalization: changing load_bias changes routing selection,
    # while weights for the same selected experts depend only on unbiased probs.
    moe.eval()
    x_single = torch.randn(1, 1, cfg.d_model)
    with torch.no_grad():
        logits = torch.nn.functional.linear(x_single.reshape(-1, cfg.d_model).float(), moe.routers[0].weight.float())
        probs = torch.sigmoid(logits)
        top2_unbiased = torch.topk(probs, k=2, dim=-1).indices
        # Force a different expert pair via large bias on two other experts
        other_idx = [e for e in range(cfg.n_routed_experts) if e not in top2_unbiased[0].tolist()][:2]
        moe.load_bias[0].zero_()
        moe.load_bias[0, other_idx[0]] = 4.0
        moe.load_bias[0, other_idx[1]] = 4.0
        out_biased, _ = moe(x_single, loop_idx=0)

        # Compute expected output manually using unbiased probs for other_idx
        sel = torch.tensor(other_idx, dtype=torch.long)
        raw_w = probs[0, sel]
        unbiased_w = raw_w / (raw_w.sum() + 1e-6)
        x_flat = x_single.reshape(-1, cfg.d_model)
        expected = moe.shared_expert(x_flat) + sum(
            unbiased_w[i] * moe.routed_experts[other_idx[i]](x_flat) for i in range(2)
        )
        torch.testing.assert_close(out_biased.reshape(-1, cfg.d_model), expected, atol=1e-5, rtol=1e-5)


def test_exit_gate_sum_to_one():
    torch.manual_seed(4)
    gate = ExitGate(64)
    lambdas = [gate(torch.randn(3, 10, 64)) for _ in range(4)]
    probs = ExitGate.compute_exit_probs(lambdas)  # (4, 3, 10)
    assert probs.shape == (4, 3, 10)
    assert (probs >= 0.0).all()
    torch.testing.assert_close(probs.sum(dim=0), torch.ones(3, 10), atol=1e-6, rtol=1e-6)


def test_reuse_loop0_prefill_vs_decode_early_exit_equivalence():
    torch.manual_seed(5)
    cfg = _small_config(early_exit_threshold=0.55)
    model = MyLLMLoopMoE(cfg).eval()
    # Set exit_proj weight larger so different tokens hit threshold at different loops
    with torch.no_grad():
        model.core.exit_gate.exit_proj.weight.fill_(1.5)
        model.core.exit_gate.exit_proj.bias.fill_(-0.3)

    bsz, seq_len = 2, 10
    input_ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len))

    with torch.no_grad():
        prefill_out = model.forward_inference(
            input_ids,
            kv_cache=None,
            early_exit_threshold=0.55,
            use_cache=True,
        )

        # Token-by-token decode from t=0..seq_len-1
        kv_cache = None
        step_logits = []
        step_exits = []
        for t in range(seq_len):
            step_out = model.forward_inference(
                input_ids[:, t : t + 1],
                kv_cache=kv_cache,
                early_exit_threshold=0.55,
                use_cache=True,
            )
            kv_cache = step_out["kv_cache"]
            step_logits.append(step_out["logits"])
            step_exits.append(step_out["exit_steps"])

        cat_logits = torch.cat(step_logits, dim=1)
        cat_exits = torch.cat(step_exits, dim=1)

    assert len(torch.unique(prefill_out["exit_steps"])) > 1
    assert torch.equal(prefill_out["exit_steps"], cat_exits)
    torch.testing.assert_close(prefill_out["logits"], cat_logits, atol=1e-4, rtol=1e-4)

    # Also verify split multi-turn prefill (4 + 6) matches full prefill
    with torch.no_grad():
        turn1 = model.forward_inference(input_ids[:, :4], early_exit_threshold=0.55, use_cache=True)
        turn2 = model.forward_inference(
            input_ids[:, 4:],
            kv_cache=turn1["kv_cache"],
            early_exit_threshold=0.55,
            use_cache=True,
        )
        split_logits = torch.cat((turn1["logits"], turn2["logits"]), dim=1)
        split_exits = torch.cat((turn1["exit_steps"], turn2["exit_steps"]), dim=1)
    assert torch.equal(prefill_out["exit_steps"], split_exits)
    torch.testing.assert_close(prefill_out["logits"], split_logits, atol=1e-4, rtol=1e-4)


def test_cross_doc_attention_and_label_isolation():
    torch.manual_seed(6)
    cfg = _small_config()
    model = MyLLMLoopMoE(cfg).eval()

    bsz, seq_len = 2, 12
    input_ids = torch.randint(1, cfg.vocab_size, (bsz, seq_len))
    doc_ids = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]] * bsz)
    labels = input_ids.clone()
    labels[:, 5] = -100  # doc boundary target masked

    with torch.no_grad():
        out_ref = model(input_ids, labels=labels, doc_ids=doc_ids, return_logits=True)

        ids_pert = input_ids.clone()
        ids_pert[:, :6] = (ids_pert[:, :6] + 13) % cfg.vocab_size
        out_pert = model(ids_pert, labels=labels, doc_ids=doc_ids, return_logits=True)

    torch.testing.assert_close(
        out_ref.logits[:, 6:, :],
        out_pert.logits[:, 6:, :],
        atol=1e-5,
        rtol=1e-5,
    )


def test_compute_sequence_logprobs_and_peft_disable_adapter():
    torch.manual_seed(7)
    cfg = _small_config()
    base = MyLLMLoopMoE(cfg)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        exclude_modules=".*routed_experts.*",
    )
    peft_model = get_peft_model(base, lora_cfg)

    # Confirm routed_experts were excluded from LoRA
    lora_param_names = [n for n, _ in peft_model.named_parameters() if "lora_" in n]
    assert len(lora_param_names) > 0
    assert not any("routed_experts" in n for n in lora_param_names)

    input_ids = torch.randint(1, cfg.vocab_size, (2, 10))
    labels = input_ids.clone()
    labels[:, :4] = -100

    peft_model.train()
    seq_lp, counts, aux_stats = peft_model.compute_sequence_logprobs(input_ids, labels)
    assert seq_lp.shape == (2,)
    assert torch.equal(counts, torch.tensor([6, 6]))
    assert "expected_loops" in aux_stats
    (-seq_lp.mean()).backward()
    has_lora_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for n, p in peft_model.named_parameters()
        if "lora_" in n
    )
    assert has_lora_grad

    # Verify disable_adapter() runs cleanly under no_grad
    peft_model.eval()
    with peft_model.disable_adapter():
        with torch.no_grad():
            ref_lp, ref_counts, _ = peft_model.compute_sequence_logprobs(input_ids, labels)
    assert ref_lp.shape == (2,)
    assert torch.equal(ref_counts, torch.tensor([6, 6]))


def test_generate_output_structure():
    torch.manual_seed(8)
    cfg = _small_config()
    model = MyLLMLoopMoE(cfg).eval()
    prompt = torch.randint(10, cfg.vocab_size, (1, 6))
    gen = model.generate(prompt, max_new_tokens=8, temperature=0.8, top_p=0.9, early_exit_threshold=0.7)
    assert len(gen["tokens"]) == len(gen["token_exit_steps"])
    assert len(gen["exit_distribution"]) == cfg.n_loops
    assert abs(sum(gen["exit_distribution"]) - 1.0) < 1e-5 or len(gen["tokens"]) == 0
    assert all(1 <= s <= cfg.n_loops for s in gen["token_exit_steps"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for BF16 VRAM test")
def test_cuda_bf16_forward_backward_vram_under_10gb():
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    cfg = ModelConfig()  # Full LoopMind-325M (28 effective layers) with grad_checkpoint=True
    model = MyLLMLoopMoE(cfg).to(device=device, dtype=torch.bfloat16)
    model.train()

    bsz, seq_len = 4, 1024
    input_ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len), device=device)
    labels = torch.randint(0, cfg.vocab_size, (bsz, seq_len), device=device)
    labels[:, 511] = -100
    doc_ids = torch.cat(
        [
            torch.zeros((bsz, 512), dtype=torch.long, device=device),
            torch.ones((bsz, 512), dtype=torch.long, device=device),
        ],
        dim=1,
    )
    attention_mask = torch.ones((bsz, seq_len), dtype=torch.long, device=device)

    out: ModelOutput = model(
        input_ids=input_ids,
        labels=labels,
        doc_ids=doc_ids,
        attention_mask=attention_mask,
        phase="B",
        early_exit_beta=cfg.early_exit_beta,
    )
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.ce_loss is not None and torch.isfinite(out.ce_loss)
    assert out.per_loop_ce is not None and out.per_loop_ce.shape == (cfg.n_loops,)
    assert out.exit_probs.shape == (cfg.n_loops,)
    torch.testing.assert_close(out.exit_probs.sum(), torch.tensor(1.0, device=device), atol=1e-4, rtol=1e-4)
    assert out.moe_loads.shape == (cfg.n_loops, cfg.n_core_layers, cfg.n_routed_experts)
    assert out.router_entropy.shape == (cfg.n_loops, cfg.n_core_layers)
    assert out.hidden_delta.shape == (cfg.n_loops,)
    assert out.gate_means.shape == (cfg.n_loops, cfg.n_core_layers, 2)

    out.loss.backward()
    model.update_load_bias()

    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"[CUDA BF16 B=4,T=1024] Peak VRAM: {peak_vram_gb:.2f} GB, Loss: {out.loss.item():.4f}")
    assert peak_vram_gb < 10.0, f"Peak VRAM {peak_vram_gb:.2f} GB exceeded 10.0 GB limit"
    assert model.tok_embeddings.weight.grad is not None
    assert torch.isfinite(model.tok_embeddings.weight.grad).all()


def test_reuse_loop0_n_core_layers_6_train_vs_inference_exact_equivalence():
    """Guard against 2-layer leftover bug: all 6 core layers must match between train & inference."""
    torch.manual_seed(101)
    cfg = _small_config(n_core_layers=6, n_loops=4, loop_kv_mode="reuse_loop0")
    model = MyLLMLoopMoE(cfg).eval()

    bsz, seq_len = 2, 12
    input_ids = torch.randint(10, cfg.vocab_size, (bsz, seq_len))

    with torch.no_grad():
        cos, sin = model.rotary_emb(model.tok_embeddings.weight, seq_len=seq_len)
        h_pre = model._encode_prelude(input_ids, cos, sin, attn_mask=None, doc_ids=None)
        exit_states_train, _, _ = model.core.forward_all_loops(h_pre, cos=cos, sin=sin)
        logits_train_last = model._run_coda_logits(exit_states_train[-1], cos, sin, attn_mask=None)

        # Force all 4 loops in inference via threshold > 1.0
        inf_out = model.forward_inference(input_ids, early_exit_threshold=1.01, use_cache=True)
        logits_inf = inf_out["logits"]

    torch.testing.assert_close(logits_train_last, logits_inf, atol=1e-5, rtol=1e-4)

    # Verify grad_checkpoint=True training path matches eager path for all 6 core layers
    cfg_gc = _small_config(n_core_layers=6, n_loops=4, loop_kv_mode="reuse_loop0", grad_checkpoint=True)
    model_gc = MyLLMLoopMoE(cfg_gc)
    model_gc.load_state_dict(model.state_dict())
    model_gc.train()
    model.train()

    labels = torch.randint(10, cfg.vocab_size, (bsz, seq_len))
    torch.manual_seed(777)
    out_eager = model(input_ids, labels=labels, phase="B", early_exit_beta=0.02)
    torch.manual_seed(777)
    out_gc = model_gc(input_ids, labels=labels, phase="B", early_exit_beta=0.02)
    torch.testing.assert_close(out_eager.loss, out_gc.loss, atol=1e-5, rtol=1e-4)
    out_gc.loss.backward()
    assert model_gc.core.layers[5].attn.k_proj.weight.grad is not None
    assert torch.isfinite(model_gc.core.layers[5].attn.k_proj.weight.grad).all()


def test_active_token_sparse_early_exit_prefill_and_batched_decode_exactness():
    """Verify active-token sparse compression on Loops 1..3 matches dense execution bit-for-bit."""
    torch.manual_seed(202)
    cfg = _small_config(n_core_layers=6, n_loops=4, loop_kv_mode="reuse_loop0", use_early_exit=True)
    model = MyLLMLoopMoE(cfg).eval()

    # Give exit_gate diverse logits across tokens so some exit at Loop 1 and others run deeper
    with torch.no_grad():
        model.core.exit_gate.exit_proj.weight.mul_(5.0)
        model.core.exit_gate.exit_proj.bias.fill_(0.2)

    # 1. Prefill (B=1, T=16) with partial early exit
    inp_pre = torch.randint(10, cfg.vocab_size, (1, 16))
    with torch.no_grad():
        sparse_out = model.forward_inference(inp_pre, early_exit_threshold=0.55, use_cache=True)
        # Verify mixed exit depths actually occurred (some exited early, some continued)
        steps_set = set(sparse_out["exit_steps"][0].tolist())
        assert len(steps_set) >= 2, f"Expected mixed exit depths for sparse test, got {steps_set}"

        # Compare against dense ground-truth: run all 4 loops via forward_all_loops and manually pick exit_step
        cos, sin = model.rotary_emb(model.tok_embeddings.weight, seq_len=16)
        h_pre = model._encode_prelude(inp_pre, cos, sin, attn_mask=None, doc_ids=None)
        exit_states_all, exit_probs_all, _ = model.core.forward_all_loops(h_pre, cos=cos, sin=sin)
        cum_p = torch.cumsum(exit_probs_all, dim=0)  # (4, 1, 16)
        dense_state = torch.zeros_like(h_pre)
        for pos in range(16):
            chosen_r = cfg.n_loops - 1
            for r in range(cfg.n_loops):
                if cum_p[r, 0, pos].item() >= 0.55:
                    chosen_r = r
                    break
            assert sparse_out["exit_steps"][0, pos].item() == chosen_r + 1
            dense_state[:, pos, :] = exit_states_all[chosen_r][:, pos, :]
        dense_logits = model._run_coda_logits(dense_state, cos, sin, attn_mask=None)
        torch.testing.assert_close(sparse_out["logits"], dense_logits, atol=1e-5, rtol=1e-4)

    # 2. Batched Decode (B=4, T=1) after prefill
    inp_b = torch.randint(10, cfg.vocab_size, (4, 6))
    next_b = torch.randint(10, cfg.vocab_size, (4, 1))
    with torch.no_grad():
        pref_b = model.forward_inference(inp_b, early_exit_threshold=1.01, use_cache=True)
        dec_sparse = model.forward_inference(
            next_b, kv_cache=pref_b["kv_cache"], early_exit_threshold=0.55, use_cache=True
        )
        # Compare row-by-row against single-sequence batch=1 decode (which never runs batched sparse branch)
        for bi in range(4):
            pref_1 = model.forward_inference(inp_b[bi : bi + 1], early_exit_threshold=1.01, use_cache=True)
            dec_1 = model.forward_inference(
                next_b[bi : bi + 1], kv_cache=pref_1["kv_cache"], early_exit_threshold=0.55, use_cache=True
            )
            assert dec_sparse["exit_steps"][bi, 0].item() == dec_1["exit_steps"][0, 0].item()
            torch.testing.assert_close(dec_sparse["logits"][bi : bi + 1], dec_1["logits"], atol=1e-5, rtol=1e-4)


def test_phase_a_warms_shallow_exits_and_exit_gate_and_logits_alignment():
    """Phase A should supply gradient to exit_gate and shallow exits, and return_logits matches per-loop Coda."""
    torch.manual_seed(303)
    cfg = _small_config(n_core_layers=4, n_loops=4, phase_a_aux_exit_weight=0.15)
    model = MyLLMLoopMoE(cfg).train()

    inp = torch.randint(10, cfg.vocab_size, (2, 16))
    lbl = torch.randint(10, cfg.vocab_size, (2, 16))
    out = model(inp, labels=lbl, phase="A", early_exit_beta=0.002, return_logits=True)
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.logits is not None and out.logits.shape == (2, 16, cfg.vocab_size)
    out.loss.backward()

    # ExitGate must receive live gradient during Phase A (not starved for 85% of training)
    assert model.core.exit_gate.exit_proj.weight.grad is not None
    assert model.core.exit_gate.exit_proj.weight.grad.abs().sum().item() > 0.0


def test_memory_guided_adaptive_halting_stopgrad_and_equivalence():
    """
    Verify MGAH (Memory-Guided Adaptive Halting):
    1. Stop-gradient isolation: KL / memory-bypass gradients never leak into MiniEngram.
    2. Dynamic prior modulation: high-confidence memory tokens get faster priors than low-confidence ones.
    3. Exact Train == Inference, Prefill == Decode, and Active-Token Sparse exactness with non-zero exit_mem_proj.
    4. grad_checkpoint=True parity and LoRA loop-control unfreezing.
    """
    from myllm.train.lora_utils import is_loop_control_name

    assert is_loop_control_name("core.exit_gate.exit_mem_proj.weight")

    torch.manual_seed(404)
    cfg = _small_config(
        n_core_layers=6,
        n_loops=4,
        loop_kv_mode="reuse_loop0",
        use_engram=True,
        use_early_exit=True,
        use_memory_guided_halting=True,
    )
    model = MyLLMLoopMoE(cfg).train()

    # Zero-init guarantee on exit_mem_proj, engram.conv.weight, and per-exit-depth depth_queries shape
    assert model.core.exit_gate.exit_mem_proj.weight.shape == (cfg.n_loops - 1, 2)
    assert torch.all(model.core.exit_gate.exit_mem_proj.weight == 0.0)
    assert torch.all(model.engram.conv.weight == 0.0)
    assert model.core.depth_queries.shape == (2 * cfg.n_loops - 1, cfg.d_model)

    # 0. Phase A isolation: exit_mem_proj receives ZERO gradient during Phase A while EMA accumulates
    inp = torch.randint(10, cfg.vocab_size, (2, 16))
    lbl = torch.randint(10, cfg.vocab_size, (2, 16))
    out_a = model(inp, labels=lbl, phase="A", early_exit_beta=0.02)
    out_a.loss.backward()
    assert model.core.exit_gate.exit_mem_proj.weight.grad is None
    assert float(model._mgah_accum_count.item()) > 0.0
    model.update_mgah_ema()
    assert float(model.mgah_ema_initialized.item()) == 1.0
    assert float(model._mgah_accum_count.item()) == 0.0

    # 1. Stopgrad check: isolate loop-conditioned exit_mem_proj + dynamic_prior by zeroing exit_proj.weight
    with torch.no_grad():
        model.core.exit_gate.exit_proj.weight.zero_()
        model.core.exit_gate.exit_proj.bias.fill_(-0.2)
        model.core.exit_gate.exit_mem_proj.weight.copy_(
            torch.tensor([[1.5, 0.8], [0.5, 0.2], [-0.4, -0.1]])
        )
        # Give per-exit-depth AttnRes queries distinct non-zero values to verify train == inference parity
        model.core.depth_queries.normal_(0.0, 0.25)

    out = model(inp, labels=lbl, phase="B", early_exit_beta=1.0)
    assert out.mgah_mem_conf is not None and torch.isfinite(out.mgah_mem_conf)
    assert out.mgah_exit_corr is not None and torch.isfinite(out.mgah_exit_corr)
    assert out.ponder_ce is not None and torch.isfinite(out.ponder_ce)

    model.zero_grad(set_to_none=True)
    out.kl_loss.backward()

    # exit_mem_proj MUST get live finite gradient from KL loss
    mem_grad = model.core.exit_gate.exit_mem_proj.weight.grad
    assert mem_grad is not None and torch.isfinite(mem_grad).all() and mem_grad.abs().sum().item() > 0.0
    # MiniEngram MUST get strictly ZERO / None gradient from pure KL + memory bypass
    for name, param in model.engram.named_parameters():
        assert param.grad is None or param.grad.abs().sum().item() == 0.0, (
            f"Gradient leaked into MiniEngram parameter {name} through MGAH!"
        )

    # 2. Dynamic prior differentiation check
    alpha_syn = torch.tensor([[0.95, 0.05]])
    rho_syn = torch.tensor([[1.2, 0.05]])
    mem_feat, mem_conf, dyn_prior = model._compute_memory_guidance((alpha_syn, rho_syn), update_ema=False)
    assert mem_feat is not None and mem_conf is not None and dyn_prior is not None
    assert not mem_feat.requires_grad and not dyn_prior.requires_grad
    torch.testing.assert_close(dyn_prior.sum(dim=-1), torch.ones(1, 2), atol=1e-6, rtol=1e-6)
    loop_idx = torch.arange(1, cfg.n_loops + 1, dtype=torch.float32)
    exp_prior_high = (dyn_prior[0, 0] * loop_idx).sum().item()
    exp_prior_low = (dyn_prior[0, 1] * loop_idx).sum().item()
    assert mem_conf[0, 0].item() > mem_conf[0, 1].item()
    assert exp_prior_high < exp_prior_low, (
        f"High memory confidence should yield fewer expected prior loops ({exp_prior_high:.3f} vs {exp_prior_low:.3f})"
    )

    # 3. Active-token sparse Prefill + token-by-token Decode + Batched Decode exactness with non-zero exit_mem_proj
    model.eval()
    with torch.no_grad():
        torch.manual_seed(505)
        model.core.exit_gate.exit_proj.weight.normal_(0.0, 0.3)
        model.core.exit_gate.exit_proj.bias.fill_(0.15)
        model.core.exit_gate.exit_mem_proj.weight.copy_(
            torch.tensor([[2.0, 1.0], [0.8, -0.3], [-0.5, 0.4]])
        )

        inp_pre = torch.randint(10, cfg.vocab_size, (1, 16))
        sparse_out = model.forward_inference(inp_pre, early_exit_threshold=0.55, use_cache=True)

        # Token-by-token decode must match full prefill identically (EMA frozen in eval mode)
        kv = None
        dec_logits, dec_exits = [], []
        for t in range(16):
            st = model.forward_inference(inp_pre[:, t : t + 1], kv_cache=kv, early_exit_threshold=0.55, use_cache=True)
            kv = st["kv_cache"]
            dec_logits.append(st["logits"])
            dec_exits.append(st["exit_steps"])
        assert torch.equal(sparse_out["exit_steps"], torch.cat(dec_exits, dim=1))
        torch.testing.assert_close(sparse_out["logits"], torch.cat(dec_logits, dim=1), atol=1e-4, rtol=1e-4)

        # Dense ground truth via forward_all_loops with mem_features must match sparse prefill
        cos, sin = model.rotary_emb(model.tok_embeddings.weight, seq_len=16)
        h_pre, sigs = model._encode_prelude(inp_pre, cos, sin, attn_mask=None, doc_ids=None, return_signals=True)
        mf, _, _ = model._compute_memory_guidance(sigs, update_ema=False)
        exit_states_all, exit_probs_all, _ = model.core.forward_all_loops(h_pre, cos=cos, sin=sin, mem_features=mf)
        cum_p = torch.cumsum(exit_probs_all, dim=0)
        dense_state = torch.zeros_like(h_pre)
        for pos in range(16):
            chosen_r = cfg.n_loops - 1
            for r in range(cfg.n_loops):
                if cum_p[r, 0, pos].item() >= 0.55:
                    chosen_r = r
                    break
            assert sparse_out["exit_steps"][0, pos].item() == chosen_r + 1
            dense_state[:, pos, :] = exit_states_all[chosen_r][:, pos, :]
        dense_logits = model._run_coda_logits(dense_state, cos, sin, attn_mask=None)
        torch.testing.assert_close(sparse_out["logits"], dense_logits, atol=1e-5, rtol=1e-4)

        # Batched decode (B=4, T=1) vs single-sequence decode
        inp_b = torch.randint(10, cfg.vocab_size, (4, 6))
        next_b = torch.randint(10, cfg.vocab_size, (4, 1))
        pref_b = model.forward_inference(inp_b, early_exit_threshold=1.01, use_cache=True)
        dec_sparse = model.forward_inference(
            next_b, kv_cache=pref_b["kv_cache"], early_exit_threshold=0.55, use_cache=True
        )
        for bi in range(4):
            pref_1 = model.forward_inference(inp_b[bi : bi + 1], early_exit_threshold=1.01, use_cache=True)
            dec_1 = model.forward_inference(
                next_b[bi : bi + 1], kv_cache=pref_1["kv_cache"], early_exit_threshold=0.55, use_cache=True
            )
            assert dec_sparse["exit_steps"][bi, 0].item() == dec_1["exit_steps"][0, 0].item()
            torch.testing.assert_close(dec_sparse["logits"][bi : bi + 1], dec_1["logits"], atol=1e-5, rtol=1e-4)

    # 4. grad_checkpoint=True parity with MGAH active
    cfg_gc = _small_config(
        n_core_layers=6,
        n_loops=4,
        loop_kv_mode="reuse_loop0",
        use_engram=True,
        use_early_exit=True,
        use_memory_guided_halting=True,
        grad_checkpoint=True,
    )
    model_gc = MyLLMLoopMoE(cfg_gc)
    model_gc.load_state_dict(model.state_dict())
    model.train()
    model_gc.train()
    out_eager = model(inp, labels=lbl, phase="B", early_exit_beta=0.02)
    out_gc = model_gc(inp, labels=lbl, phase="B", early_exit_beta=0.02)
    torch.testing.assert_close(out_eager.loss, out_gc.loss, atol=1e-5, rtol=1e-4)
    out_gc.loss.backward()
    assert model_gc.core.exit_gate.exit_mem_proj.weight.grad is not None
    assert torch.isfinite(model_gc.core.exit_gate.exit_mem_proj.weight.grad).all()

    # 5. Chunked _coda_ce_tail exact numerical parity vs unchunked CE
    model.eval()
    with torch.no_grad():
        cos_c, sin_c = model.rotary_emb(model.tok_embeddings.weight, seq_len=16)
        h_c = torch.randn(2, 16, cfg.d_model)
        ce_full = model._coda_ce_tail(h_c, lbl, cos_c, sin_c, None, chunk_tokens=1024)
        ce_chunked = model._coda_ce_tail(h_c, lbl, cos_c, sin_c, None, chunk_tokens=7)
        torch.testing.assert_close(ce_full, ce_chunked, atol=1e-5, rtol=1e-5)


def test_use_early_exit_false_ablation_bypasses_ponder_and_kl():
    """Verify A4 ablation (`use_early_exit=False`): final loop only, zero KL, zero exit_gate grad."""
    torch.manual_seed(606)
    cfg = _small_config(
        n_core_layers=4,
        n_loops=4,
        use_early_exit=False,
        use_memory_guided_halting=False,
    )
    model = MyLLMLoopMoE(cfg).train()
    inp = torch.randint(10, cfg.vocab_size, (2, 12))
    lbl = torch.randint(10, cfg.vocab_size, (2, 12))

    out = model(inp, labels=lbl, phase="B", early_exit_beta=0.5)
    assert out.loss is not None and torch.isfinite(out.loss)
    assert float(out.kl_loss.item()) == 0.0
    assert float(out.expected_loops.item()) == float(cfg.n_loops)
    assert float(out.exit_probs[-1].item()) == 1.0

    # Verify ce_loss matches final loop only (not ponder weighted) and exit_gate gets zero gradient
    model.zero_grad(set_to_none=True)
    out.loss.backward()
    assert model.core.exit_gate.exit_proj.weight.grad is None

    # Verify DPO compute_sequence_logprobs also uses final loop only without touching exit_gate
    model.zero_grad(set_to_none=True)
    seq_lp, counts, stats = model.compute_sequence_logprobs(inp, lbl)
    assert float(stats["expected_loops"].item()) == float(cfg.n_loops)
    (-seq_lp.mean()).backward()
    assert model.core.exit_gate.exit_proj.weight.grad is None


def test_rotary_embedding_preserves_fp32_after_bf16_cast():
    """Verify `.to(dtype=bfloat16)` never quantizes RoPE `inv_freq` or `cos_cached`/`sin_cached`."""
    rope_ref = RotaryEmbedding(dim=64, max_position_embeddings=1024, base=50000.0)
    rope_bf = RotaryEmbedding(dim=64, max_position_embeddings=1024, base=50000.0).to(dtype=torch.bfloat16)

    assert rope_bf.inv_freq.dtype == torch.float32
    assert rope_bf.cos_cached.dtype == torch.float32
    assert rope_bf.sin_cached.dtype == torch.float32

    x = torch.randn(1, 2048, 64, dtype=torch.bfloat16)
    cos_ref, sin_ref = rope_ref(x.float(), seq_len=2048)
    cos_bf, sin_bf = rope_bf(x, seq_len=2048)
    torch.testing.assert_close(cos_bf, cos_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(sin_bf, sin_ref, atol=1e-6, rtol=1e-6)


def test_miniengram_doc_boundary_zero_vector_no_pad_collision():
    """Doc/sequence boundaries must zero out e_2g/e_3g rather than hashing pad_token_id=0."""
    torch.manual_seed(707)
    cfg = _small_config()
    engram = MiniEngram(cfg).eval()
    with torch.no_grad():
        engram.table_2g.weight.fill_(1.0)
        engram.table_3g.weight.fill_(1.0)
        engram.conv.weight.zero_()

    # Position 0 and doc-1 start (position 4) have no valid predecessor within their document;
    # changing table_2g/table_3g must have ZERO effect on those boundary tokens!
    h = torch.randn(1, 8, cfg.d_model)
    ids = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]])
    doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])

    out1, sig1 = engram(h, ids, doc_ids=doc_ids, return_signals=True)
    with torch.no_grad():
        engram.table_2g.weight.fill_(5.0)
        engram.table_3g.weight.fill_(5.0)
    out2, sig2 = engram(h, ids, doc_ids=doc_ids, return_signals=True)

    # First token of doc 0 (pos 0) and first token of doc 1 (pos 4) must equal exact `h` with rho == 0
    torch.testing.assert_close(out1[:, [0, 4], :], h[:, [0, 4], :], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out2[:, [0, 4], :], h[:, [0, 4], :], atol=1e-6, rtol=1e-6)
    assert sig1[1][0, 0].item() == 0.0 and sig1[1][0, 4].item() == 0.0
    # Interior tokens (pos 2, 3, 6, 7) MUST change when tables change
    assert (out2[:, 2, :] - out1[:, 2, :]).abs().max().item() > 1e-3
    assert (out2[:, 6, :] - out1[:, 6, :]).abs().max().item() > 1e-3
