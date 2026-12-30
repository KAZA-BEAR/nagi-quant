"""Thorough local ($0.00, CPU) test suite for E26 Qwen4-35B-A3B Phase-1 Canary stack.

Covers:
  1. `test_ple_hash_and_q8_gather_exact`
  2. `test_wy_delta_net_exact_and_modulo_heads`
  3. `test_hc_mix_combine_and_ple_block`
  4. `test_qsa_partial_neox_rope_and_moe_dispatch`
  5. `test_d512_gauge_and_wnormsort_invariance`
  6. `test_row_coupled_cdq_lyapunov_and_ggml_parity`
  7. `test_modal_dry_run_and_cal_smoke`
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import gguf
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from nagi_quant.apex_ldlq import pack_q8_0_bytes, quantize_tensor_ldlq_ggml
from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    TYPE_IQ2_S,
    TYPE_IQ2_XS,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_XS,
    TYPE_Q4_K,
    TYPE_Q5_K,
    TYPE_Q6_K,
    TYPE_Q8_0,
    dequantize_blocks_torch,
)
from nagi_quant.qwen4_cal_builder import run_offline_smoke_test
from nagi_quant.qwen4_moe_canary import (
    CANONICAL_DOMAINS,
    PackedExpertPatch,
    Qwen4Config,
    Qwen4ForwardEngine,
    Qwen4LayerWeights,
    Qwen4ModelWeights,
    Qwen4MultiShardGGUF,
    _compute_ple_row_ids_scalar_ref,
    apply_partial_neox_rope,
    apply_swiglu_d512_gauge,
    apply_wnormsort_perm,
    compute_ple_row_ids,
    compute_swiglu_d512_gauge,
    compute_wnormsort_perm,
    gated_delta_net_chunked,
    gated_delta_net_recurrent_ref,
    load_canary_dataset,
    measure_k3_hc_jacobian_capture,
    pregather_ple_q8,
    quantize_diag_imatrix_baseline,
    quantize_expert_bank_batched_ggml,
    row_coupled_cdq_down_exps,
    run_e26_canary,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers for compact synthetic engines & naive reference loops
# ---------------------------------------------------------------------------


def _make_dummy_model_weights(cfg: Qwen4Config, layers: List[Qwen4LayerWeights]) -> Qwen4ModelWeights:
    d_m = cfg.d_model
    hc = cfg.hc_count
    return Qwen4ModelWeights(
        cfg=cfg,
        token_embd=torch.zeros((cfg.vocab_size, d_m), dtype=torch.float32),
        output=torch.zeros((cfg.vocab_size, d_m), dtype=torch.float32),
        output_hc_norm=torch.ones((hc, d_m), dtype=torch.float32),
        output_hc_down=torch.zeros((cfg.hc_lowrank, hc * d_m), dtype=torch.float32),
        output_hc_up=torch.zeros((hc * d_m, cfg.hc_lowrank), dtype=torch.float32),
        layers=layers,
    )


def _cpp_qwen4exp_ple_hash_ref(
    tokens_2d: np.ndarray,
    ngram_size: int,
    heads_per_ngram: int,
    eos_token_id: int,
    layer_multipliers: Sequence[int],
    head_offsets: Sequence[int],
    head_vocab_sizes: Sequence[int],
) -> np.ndarray:
    """Independent scalar C++ `qwen4exp.cpp` uint64 hash reference."""
    mask64 = (1 << 64) - 1
    n_seq, seq_len = tokens_2d.shape
    n_heads = (ngram_size - 1) * heads_per_ngram
    out = np.zeros((n_seq, seq_len, n_heads), dtype=np.int64)
    mult = [int(m) & mask64 for m in layer_multipliers]
    eos_u = int(eos_token_id) & mask64

    for b in range(n_seq):
        for i in range(seq_len):
            ctx = [0] * ngram_size
            ctx[0] = int(tokens_2d[b, i]) & mask64
            cut = False
            for s in range(1, ngram_size):
                if cut or i - s < 0:
                    cut = True
                    ctx[s] = eos_u
                else:
                    prev = int(tokens_2d[b, i - s])
                    if prev < 0 or prev == eos_token_id:
                        cut = True
                        ctx[s] = eos_u
                    else:
                        ctx[s] = prev & mask64
            for n in range(2, ngram_size + 1):
                acc = (ctx[0] * mult[0]) & mask64
                for j in range(1, n):
                    acc = acc ^ ((ctx[j] * mult[j]) & mask64)
                base = (n - 2) * heads_per_ngram
                for g in range(heads_per_ngram):
                    hi = base + g
                    out[b, i, hi] = int((acc % int(head_vocab_sizes[hi])) + int(head_offsets[hi]))
    return out


def _write_synthetic_ple_q8_gguf(
    path: Path,
    raw_q8: np.ndarray,
    n_rows: int,
    head_dim: int,
    scale: float | None = None,
) -> None:
    """Write a real GGUF v3 file with a `Q8_0` `per_layer_token_embd.weight` tensor (+ optional F32 scale)."""
    assert head_dim % 32 == 0
    row_bytes = (head_dim // 32) * 34
    q8_2d = np.ascontiguousarray(raw_q8, dtype=np.uint8).reshape(n_rows, row_bytes)
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    w.add_name("synthetic-qwen4-ple-q8")
    w.add_tensor(
        "per_layer_token_embd.weight",
        q8_2d,
        raw_dtype=gguf.GGMLQuantizationType.Q8_0,
    )
    if scale is not None:
        w.add_tensor(
            "per_layer_token_embd.scale",
            np.array([scale], dtype=np.float32),
        )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _rms_norm_vec(v: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    vf = v.float()
    return (vf * torch.rsqrt(vf.pow(2).mean() + eps)) * w.float()


# ---------------------------------------------------------------------------
# 1. PLE Hash & On-Disk mmap Q8_0 Pre-Gather Exactness
# ---------------------------------------------------------------------------


def test_ple_hash_and_q8_gather_exact(tmp_path: Path) -> None:
    eos = 248044
    # Multipliers with high bit (>= 2^63) set to force full 64-bit unsigned wraparound
    mults_3 = (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB)
    heads_per_ng = 4
    n_heads_3 = (3 - 1) * heads_per_ng
    head_vocab_sizes = tuple(37 + 11 * i for i in range(n_heads_3))
    head_offsets = tuple(int(sum(head_vocab_sizes[:i])) for i in range(n_heads_3))

    # Tricky sequences: BOS (i=0), consecutive EOS, token i == eos after normal tokens,
    # token right after EOS, large token IDs near vocab ceiling, and large 64-bit values
    tricky_tokens = np.array(
        [
            [eos, eos, 42, 99, eos, 248319, 0, 1, eos, eos, eos, 123456],
            [17, 248318, eos, 5, 6, 7, eos, eos, 8, 9, 248043, eos],
            [248319, 248319, 248319, 1 << 30, (1 << 50) + 777, eos, (1 << 62) + 999, 13, 14, 15, 16, 17],
        ],
        dtype=np.int64,
    )

    got = compute_ple_row_ids(
        tricky_tokens,
        ngram_size=3,
        heads_per_ngram=heads_per_ng,
        eos_token_id=eos,
        layer_multipliers=mults_3,
        head_offsets=head_offsets,
        head_vocab_sizes=head_vocab_sizes,
    )
    ref_cpp = _cpp_qwen4exp_ple_hash_ref(
        tricky_tokens,
        ngram_size=3,
        heads_per_ngram=heads_per_ng,
        eos_token_id=eos,
        layer_multipliers=mults_3,
        head_offsets=head_offsets,
        head_vocab_sizes=head_vocab_sizes,
    )
    ref_mod = _compute_ple_row_ids_scalar_ref(
        tricky_tokens,
        ngram_size=3,
        heads_per_ngram=heads_per_ng,
        eos_token_id=eos,
        layer_multipliers=mults_3,
        head_offsets=head_offsets,
        head_vocab_sizes=head_vocab_sizes,
    )
    assert np.array_equal(got, ref_cpp), "compute_ple_row_ids diverged from scalar C++ uint64 reference!"
    assert np.array_equal(got, ref_mod), "compute_ple_row_ids diverged from module scalar reference!"

    # Also test 1D tensor input
    got_1d = compute_ple_row_ids(
        torch.from_numpy(tricky_tokens[0]),
        ngram_size=3,
        heads_per_ngram=heads_per_ng,
        eos_token_id=eos,
        layer_multipliers=mults_3,
        head_offsets=head_offsets,
        head_vocab_sizes=head_vocab_sizes,
    )
    assert got_1d.shape == (1, tricky_tokens.shape[1], n_heads_3)
    assert np.array_equal(got_1d[0], ref_cpp[0])

    # Test ngram_size=4 to explicitly exercise multi-step cut propagation past an earlier EOS:
    # at i=3 in [100, eos, 200, 300], s=1->200, s=2->eos (sets cut=True), s=3 MUST be eos (NOT 100!)
    mults_4 = (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0xD6E8FEB86659FD93)
    h_vsz_4 = tuple(29 + 7 * i for i in range(3 * 2))
    h_off_4 = tuple(int(sum(h_vsz_4[:i])) for i in range(3 * 2))
    cut_seq = np.array([[100, eos, 200, 300, 400, eos, eos, 500]], dtype=np.int64)
    got_4 = compute_ple_row_ids(cut_seq, 4, 2, eos, mults_4, h_off_4, h_vsz_4)
    ref_4 = _cpp_qwen4exp_ple_hash_ref(cut_seq, 4, 2, eos, mults_4, h_off_4, h_vsz_4)
    assert np.array_equal(got_4, ref_4)

    # Synthetic on-disk Q8_0 GGUF mmap gather parity (exact 0.0 diff vs in-memory Q8_0 dequant)
    n_rows = int(sum(head_vocab_sizes))
    head_dim = 128
    blocks_per_row = head_dim // 32
    rng = np.random.default_rng(2026)
    d_vals = rng.uniform(0.005, 0.25, size=(n_rows * blocks_per_row,)).astype(np.float16).astype(np.float32)
    # Mix positive, negative, and zero int8 quants (and zero-scale blocks)
    d_vals[::53] = 0.0
    q_vals = rng.integers(-127, 128, size=(n_rows * blocks_per_row, 32), dtype=np.int16)
    raw_q8 = pack_q8_0_bytes(d_vals, q_vals)  # [n_rows * 4, 34]

    # Reference in-memory Q8_0 dequantization via post_rco_codecs.dequantize_blocks_torch
    deq_mem_f32 = dequantize_blocks_torch(
        raw_q8, TYPE_Q8_0, device=torch.device("cpu"), out_dtype=torch.float32
    ).reshape(n_rows, head_dim)

    cfg = Qwen4Config(
        n_layer=2,
        d_model=64,
        ple_layers=(1,),
        ple_ngram_size=3,
        ple_heads_per_ngram=heads_per_ng,
        ple_eos_token_id=eos,
        ple_head_dim=head_dim,
        ple_layer_multipliers=mults_3,
        ple_head_offsets=head_offsets,
        ple_head_vocab_sizes=head_vocab_sizes,
    )

    for scale_val in (None, 0.375):
        gguf_path = tmp_path / f"ple_q8_{'unit' if scale_val is None else 'scaled'}.gguf"
        _write_synthetic_ple_q8_gguf(gguf_path, raw_q8, n_rows, head_dim, scale=scale_val)

        # Force multi-slab sequential reads (tiny slab_bytes covering 17 rows + chunk_rows=13)
        row_bytes = blocks_per_row * 34
        gathered = pregather_ple_q8(
            tricky_tokens,
            gguf_path,
            cfg,
            dequant_device=torch.device("cpu"),
            chunk_rows=13,
            slab_bytes=17 * row_bytes,
        )
        assert gathered is not None
        assert gathered.dtype == torch.bfloat16
        assert gathered.shape == (tricky_tokens.shape[0], tricky_tokens.shape[1], n_heads_3 * head_dim)

        eff_scale = 1.0 if scale_val is None else float(scale_val)
        idx_flat = torch.from_numpy(ref_cpp.reshape(-1)).long()
        ref_gathered = (
            (deq_mem_f32[idx_flat] * eff_scale)
            .to(torch.bfloat16)
            .reshape(tricky_tokens.shape[0], tricky_tokens.shape[1], n_heads_3 * head_dim)
        )
        max_abs_diff = float((gathered.float() - ref_gathered.float()).abs().max().item())
        assert max_abs_diff == 0.0, f"sequential-slab Q8_0 gather diff={max_abs_diff} (scale={scale_val})"

        # Also test sparse empty-slab skipping (only 1 short token hitting widely separated rows across small slabs)
        sparse_toks = np.array([[42, eos]], dtype=np.int64)
        sparse_ref_ids = _cpp_qwen4exp_ple_hash_ref(
            sparse_toks, 3, heads_per_ng, eos, mults_3, head_offsets, head_vocab_sizes
        )
        sparse_got = pregather_ple_q8(
            sparse_toks,
            gguf_path,
            cfg,
            dequant_device=torch.device("cpu"),
            slab_bytes=5 * row_bytes,
        )
        assert sparse_got is not None
        sparse_ref = (
            (deq_mem_f32[torch.from_numpy(sparse_ref_ids.reshape(-1)).long()] * eff_scale)
            .to(torch.bfloat16)
            .reshape(1, 2, n_heads_3 * head_dim)
        )
        assert float((sparse_got.float() - sparse_ref.float()).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 2. WY Chunked Gated DeltaNet Exactness, Modulo Head Mapping & Backward Parity
# ---------------------------------------------------------------------------


def test_wy_delta_net_exact_and_modulo_heads() -> None:
    torch.manual_seed(1234)
    B, H, D = 2, 4, 16

    # (a) Exact forward parity for T in {1, 15, 64, 65, 130} with negative g, varying beta, & init_state
    for T in (1, 15, 64, 65, 130):
        q = F.normalize(torch.randn(B, T, H, D, dtype=torch.float32), dim=-1)
        k = F.normalize(torch.randn(B, T, H, D, dtype=torch.float32), dim=-1)
        v = torch.randn(B, T, H, D, dtype=torch.float32) * 0.7
        # Negative g spanning mild decay (-0.01) to strong decay (-1.5)
        g = -F.softplus(torch.randn(B, T, H, dtype=torch.float32) - 0.5)
        beta = torch.sigmoid(torch.randn(B, T, H, dtype=torch.float32) * 1.5)
        init_state = torch.randn(B, H, D, D, dtype=torch.float32) * 0.25 if (T % 2 == 1) else None

        out_ch, s_ch = gated_delta_net_chunked(q, k, v, g, beta, chunk_size=64, init_state=init_state)
        out_ref, s_ref = gated_delta_net_recurrent_ref(q, k, v, g, beta, init_state=init_state)

        out_diff = float((out_ch - out_ref).abs().max().item())
        s_diff = float((s_ch - s_ref).abs().max().item())
        assert out_diff < 1e-4, f"WY chunked out mismatch at T={T}: max_abs_diff={out_diff}"
        assert s_diff < 1e-4, f"WY chunked final state mismatch at T={T}: max_abs_diff={s_diff}"

    # (b) Explicit modulo head mapping verification (`head 16 == head 0`, NOT `head 1 == head 0`)
    n_kh, n_vh, d_st = 16, 32, 8
    key_dim = n_kh * d_st  # 128
    val_dim = n_vh * d_st  # 256
    conv_dim = 2 * key_dim + val_dim  # 512
    d_model = val_dim  # 256 so ssm_out can be identity [256, 256]

    cfg = Qwen4Config(
        n_layer=1,
        d_model=d_model,
        is_recr=(True,),
        ssm_conv_kernel=4,
        ssm_d_inner=val_dim,
        ssm_d_state=d_st,
        ssm_n_k_heads=n_kh,
        ssm_n_v_heads=n_vh,
        ple_layers=(),
    )

    gen = torch.Generator().manual_seed(777)
    w_q = torch.randn(key_dim, d_model, generator=gen) * 0.2
    w_k = torch.randn(key_dim, d_model, generator=gen) * 0.2
    # Identical v, z, beta, alpha, dt_bias, ssm_a across all 32 v-heads -> ONLY (q, k) differentiates v-heads!
    w_v_one = torch.randn(d_st, d_model, generator=gen) * 0.2
    w_v = w_v_one.repeat(n_vh, 1)
    w_z_one = torch.randn(d_st, d_model, generator=gen) * 0.2
    w_z = w_z_one.repeat(n_vh, 1)

    w_qkv_gate = torch.cat([w_q, w_k, w_v, w_z], dim=0)
    w_beta_one = torch.randn(1, d_model, generator=gen) * 0.2
    w_alpha_one = torch.randn(1, d_model, generator=gen) * 0.2
    w_ba = torch.cat([w_beta_one.repeat(n_vh, 1), w_alpha_one.repeat(n_vh, 1)], dim=0)

    conv_w = torch.zeros(conv_dim, 1, 4)
    conv_w[:, 0, 3] = 1.0  # identity causal tap at t
    dt_bias = torch.full((n_vh,), -0.3)
    ssm_a = torch.full((n_vh,), -0.5)
    ssm_norm = torch.ones((d_st,))
    ssm_out = torch.eye(val_dim)

    layer = Qwen4LayerWeights(
        layer_idx=0,
        is_recr=True,
        hc_attn_norm=torch.ones(4, d_model),
        hc_attn_up=torch.zeros(4 * d_model, cfg.hc_lowrank),
        attn_qkv_gate=w_qkv_gate,
        ssm_beta_alpha=w_ba,
        ssm_conv1d=conv_w,
        ssm_dt_bias=dt_bias,
        ssm_a=ssm_a,
        ssm_norm=ssm_norm,
        ssm_out=ssm_out,
    )
    engine = Qwen4ForwardEngine(_make_dummy_model_weights(cfg, [layer]), device=torch.device("cpu"))
    cur = torch.randn(2, 12, d_model, generator=gen)
    out_lin = engine.forward_linear_attn(cur, layer).view(2, 12, n_vh, d_st)

    # Under ops.cpp:11417 modulo mapping (iv % 16): head (h + 16) MUST equal head h!
    for h in range(n_kh):
        diff_mod = float((out_lin[:, :, h + n_kh, :] - out_lin[:, :, h, :]).abs().max().item())
        assert diff_mod == 0.0, f"Modulo head mismatch: head {h + n_kh} != head {h} (diff={diff_mod})"

    # Under wrong repeat_interleave mapping, head 1 would equal head 0; assert head 1 != head 0!
    diff_adj = float((out_lin[:, :, 1, :] - out_lin[:, :, 0, :]).abs().max().item())
    assert diff_adj > 1e-2, f"Expected head 1 != head 0 (modulo mapping), got diff={diff_adj}"

    # Verify full forward_linear_attn with fully random distinct v-heads against explicit modulo recurrent ref
    layer_rand = Qwen4LayerWeights(
        layer_idx=0,
        is_recr=True,
        hc_attn_norm=torch.ones(4, d_model),
        hc_attn_up=torch.zeros(4 * d_model, cfg.hc_lowrank),
        attn_qkv=torch.randn(conv_dim, d_model, generator=gen) * 0.1,
        attn_gate=torch.randn(val_dim, d_model, generator=gen) * 0.1,
        ssm_beta=torch.randn(n_vh, d_model, generator=gen) * 0.1,
        ssm_alpha=torch.randn(n_vh, d_model, generator=gen) * 0.1,
        ssm_conv1d=torch.randn(conv_dim, 1, 4, generator=gen) * 0.25,
        ssm_dt_bias=torch.randn(n_vh, generator=gen) * 0.2,
        ssm_a=-torch.rand(n_vh, generator=gen) - 0.1,
        ssm_norm=torch.randn(d_st, generator=gen) * 0.2 + 1.0,
        ssm_out=torch.randn(d_model, val_dim, generator=gen) * 0.1,
    )
    out_split = engine.forward_linear_attn(cur, layer_rand)
    # Explicit reference using recurrent DeltaNet + explicit `iv % n_kh` indexing
    qkv_m = F.linear(cur, layer_rand.attn_qkv)
    z_m = F.linear(cur, layer_rand.attn_gate)
    beta_m = torch.sigmoid(F.linear(cur, layer_rand.ssm_beta))
    g_m = F.softplus(F.linear(cur, layer_rand.ssm_alpha) + layer_rand.ssm_dt_bias) * layer_rand.ssm_a
    x_pad = F.pad(qkv_m.transpose(1, 2), (3, 0))
    qkv_c = F.silu(F.conv1d(x_pad, layer_rand.ssm_conv1d, groups=conv_dim)).transpose(1, 2)
    q_r = qkv_c[..., :key_dim].view(2, 12, n_kh, d_st)
    k_r = qkv_c[..., key_dim : 2 * key_dim].view(2, 12, n_kh, d_st)
    v_r = qkv_c[..., 2 * key_dim :].view(2, 12, n_vh, d_st)
    q_r = q_r * torch.rsqrt(q_r.pow(2).sum(dim=-1, keepdim=True) + cfg.rms_eps)
    k_r = k_r * torch.rsqrt(k_r.pow(2).sum(dim=-1, keepdim=True) + cfg.rms_eps)
    q_mod = torch.stack([q_r[:, :, iv % n_kh, :] for iv in range(n_vh)], dim=2)
    k_mod = torch.stack([k_r[:, :, iv % n_kh, :] for iv in range(n_vh)], dim=2)
    o_ref, _ = gated_delta_net_recurrent_ref(q_mod, k_mod, v_r, g_m, beta_m)
    o_norm = (o_ref * torch.rsqrt(o_ref.pow(2).mean(dim=-1, keepdim=True) + cfg.rms_eps)) * layer_rand.ssm_norm.view(1, 1, 1, d_st)
    out_ref_full = F.linear((o_norm * torch.sigmoid(z_m.view(2, 12, n_vh, d_st))).reshape(2, 12, val_dim), layer_rand.ssm_out)
    assert float((out_split - out_ref_full).abs().max().item()) < 1e-4

    # (c) Autograd backward gradient parity (< 1e-3) for single-chunk (T=15) & padded multi-chunk (T=70)
    for T_grad in (15, 70):
        q0 = F.normalize(torch.randn(B, T_grad, H, D), dim=-1)
        k0 = F.normalize(torch.randn(B, T_grad, H, D), dim=-1)
        v0 = torch.randn(B, T_grad, H, D) * 0.5
        g0 = -F.softplus(torch.randn(B, T_grad, H) - 0.5)
        b0 = torch.sigmoid(torch.randn(B, T_grad, H))
        s0 = torch.randn(B, H, D, D) * 0.2
        go = torch.randn(B, T_grad, H, D)
        gs = torch.randn(B, H, D, D)

        vars_ch = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, g0, b0, s0)]
        vars_rf = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, g0, b0, s0)]

        oc, sc = gated_delta_net_chunked(*vars_ch[:5], chunk_size=64, init_state=vars_ch[5])
        ((oc * go).sum() + (sc * gs).sum()).backward()

        or_, sr = gated_delta_net_recurrent_ref(*vars_rf[:5], init_state=vars_rf[5])
        ((or_ * go).sum() + (sr * gs).sum()).backward()

        for name, vc, vr in zip(("q", "k", "v", "g", "beta", "init_state"), vars_ch, vars_rf):
            assert vc.grad is not None and vr.grad is not None
            assert torch.isfinite(vc.grad).all() and float(vc.grad.abs().sum().item()) > 0.0
            gdiff = float((vc.grad - vr.grad).abs().max().item())
            assert gdiff < 1e-3, f"Backward grad mismatch on {name} at T={T_grad}: max_abs_diff={gdiff}"


# ---------------------------------------------------------------------------
# 3. Hyper-Connections (`hc_mix`, `hc_combine`) & PLE Block Exactness
# ---------------------------------------------------------------------------


def test_hc_mix_combine_and_ple_block() -> None:
    torch.manual_seed(202603)
    B, T, hc, D, low = 2, 16, 4, 32, 16
    eps = 1e-6
    ple_dim = 4 * 16  # e.g. 4 PLE heads * 16 dim

    cfg = Qwen4Config(
        n_layer=1,
        d_model=D,
        hc_count=hc,
        hc_lowrank=low,
        rms_eps=eps,
        ple_layers=(0,),
        ple_ngram_size=3,
        ple_heads_per_ngram=2,
        ple_conv_kernel=4,
        ple_head_dim=16,
    )

    w_norm = torch.randn(hc, D) * 0.25 + 1.0
    w_down = torch.randn(low, hc * D) * 0.15
    w_inject = torch.randn(hc, hc * D) * 0.15
    w_down_inject = torch.cat([w_down, w_inject], dim=0)
    w_up = torch.randn(hc * D, low) * 0.15

    ple_key = torch.randn(hc * D, ple_dim) * 0.2
    ple_val = torch.randn(D, ple_dim) * 0.2
    ple_norm_k = torch.randn(hc, D) * 0.2 + 1.0
    ple_norm_q = torch.randn(hc, D) * 0.2 + 1.0
    ple_norm_c = torch.randn(hc, D) * 0.2 + 1.0
    ple_conv1d = torch.randn(hc * D, 1, 4) * 0.3

    layer = Qwen4LayerWeights(
        layer_idx=0,
        is_recr=False,
        hc_attn_norm=w_norm,
        hc_attn_up=w_up,
        hc_attn_down_inject=w_down_inject,
        ple_key=ple_key,
        ple_value=ple_val,
        ple_norm_key=ple_norm_k,
        ple_norm_query=ple_norm_q,
        ple_norm_conv=ple_norm_c,
        ple_conv1d=ple_conv1d,
    )
    engine = Qwen4ForwardEngine(_make_dummy_model_weights(cfg, [layer]), device=torch.device("cpu"))

    res_hc = torch.randn(B, T, hc, D)
    mixed_fused, inj_fused, eff_g_fused = engine.hc_mix(
        res_hc, w_norm, w_down_inject=w_down_inject, w_up=w_up, return_effective_gain=True
    )
    mixed_split, inj_split, eff_g_split = engine.hc_mix(
        res_hc, w_norm, w_down=w_down, w_inject=w_inject, w_up=w_up, return_effective_gain=True
    )
    mixed_noinj, inj_none, _ = engine.hc_mix(res_hc, w_norm, w_down=w_down, w_up=w_up)
    assert inj_fused is not None and inj_split is not None and inj_none is None
    assert eff_g_fused is not None and eff_g_split is not None

    # Independent naive per-(b, t, s) reference loop for hc_mix
    ref_mixed = torch.empty(B, T, D)
    ref_inj = torch.empty(B, T, hc)
    ref_eff_g = torch.empty(B, T, hc, D)
    ref_mixed_no_quarter = torch.empty(B, T, D)
    for b in range(B):
        for t in range(T):
            xn_streams = []
            inv_rms_streams = []
            for s in range(hc):
                xs = res_hc[b, t, s]
                ir = torch.rsqrt(xs.pow(2).mean() + eps)
                inv_rms_streams.append(ir)
                xn_streams.append((xs * ir) * w_norm[s])
            xn_cat = torch.cat(xn_streams, dim=0)
            # Explicit 1/4 factor on BOTH lo and inject
            lo = (xn_cat @ w_down.T) * (1.0 / hc)
            inj = (xn_cat @ w_inject.T) * (1.0 / hc)
            gate = torch.sigmoid(F.silu(lo) @ w_up.T).view(hc, D)
            acc = torch.zeros(D)
            for s in range(hc):
                acc = acc + xn_streams[s] * gate[s]
                ref_eff_g[b, t, s] = inv_rms_streams[s] * w_norm[s] * gate[s]
            ref_mixed[b, t] = acc / hc
            ref_inj[b, t] = inj

            # Non-vacuity check: dropping the 1/4 factor on lo produces materially different output
            gate_noq = torch.sigmoid(F.silu(xn_cat @ w_down.T) @ w_up.T).view(hc, D)
            ref_mixed_no_quarter[b, t] = sum(xn_streams[s] * gate_noq[s] for s in range(hc)) / hc

    assert float((mixed_fused - ref_mixed).abs().max().item()) < 1e-5
    assert float((mixed_split - ref_mixed).abs().max().item()) < 1e-5
    assert float((mixed_noinj - ref_mixed).abs().max().item()) < 1e-5
    assert float((inj_fused - ref_inj).abs().max().item()) < 1e-5
    assert float((inj_split - ref_inj).abs().max().item()) < 1e-5
    assert float((eff_g_fused - ref_eff_g).abs().max().item()) < 1e-5
    assert float((eff_g_split - ref_eff_g).abs().max().item()) < 1e-5
    assert float((mixed_fused - ref_mixed_no_quarter).abs().max().item()) > 1e-2

    # hc_combine (`2 * sigmoid(inject)`)
    block_out = torch.randn(B, T, D)
    comb = engine.hc_combine(res_hc, block_out, inj_fused)
    ref_comb = torch.empty_like(res_hc)
    for b in range(B):
        for t in range(T):
            for s in range(hc):
                ref_comb[b, t, s] = res_hc[b, t, s] + (2.0 * torch.sigmoid(inj_fused[b, t, s])) * block_out[b, t]
    assert float((comb - ref_comb).abs().max().item()) < 1e-5
    # Exact check at inject == 0 -> weight is 2 * 0.5 == 1.0
    comb_zero = engine.hc_combine(res_hc, block_out, torch.zeros_like(inj_fused))
    assert float((comb_zero - (res_hc + block_out.unsqueeze(2))).abs().max().item()) < 1e-6

    # forward_ple (signed-sqrt sigmoid gate + dilated causal depthwise conv1d k=4, d=3)
    ple_emb = torch.randn(B, T, ple_dim)
    # Zero out one position so |s| == 0 exercises clamp(min=1e-6) as well as positive & negative s
    ple_emb[0, 3].zero_()
    ple_out = engine.forward_ple(res_hc, ple_emb, layer)

    # Independent naive Python loop reference
    gated_ref = torch.empty(B, T, hc, D)
    normed_ref = torch.empty(B, T, hc * D)
    s_vals: List[float] = []
    for b in range(B):
        for t in range(T):
            k_vec = (ple_emb[b, t] @ ple_key.T).view(hc, D)
            v_vec = ple_emb[b, t] @ ple_val.T
            norm_chunks = []
            for s in range(hc):
                kn = _rms_norm_vec(k_vec[s], ple_norm_k[s], eps)
                qn = _rms_norm_vec(res_hc[b, t, s], ple_norm_q[s], eps)
                sc = float((kn * qn).sum().item()) / math.sqrt(float(D))
                s_vals.append(sc)
                sgn = 1.0 if sc > 0.0 else (-1.0 if sc < 0.0 else 0.0)
                g_val = 1.0 / (1.0 + math.exp(-(sgn * math.sqrt(max(abs(sc), 1e-6)))))
                g_stream = v_vec * g_val
                gated_ref[b, t, s] = g_stream
                norm_chunks.append(_rms_norm_vec(g_stream, ple_norm_c[s], eps))
            normed_ref[b, t] = torch.cat(norm_chunks, dim=0)

    # Confirm our inputs actually exercised negative, zero, and positive s values!
    assert min(s_vals) < -0.1 and max(s_vals) > 0.1 and any(abs(v) < 1e-9 for v in s_vals)

    # Causal dilated conv1d with k=4, d=3 -> taps at t-9, t-6, t-3, t
    kern, dil = 4, 3
    w_c = ple_conv1d.view(hc * D, kern)
    conv_ref = torch.zeros(B, T, hc * D)
    for b in range(B):
        for t in range(T):
            acc = torch.zeros(hc * D)
            for j in range(kern):
                src_t = t - (kern - 1 - j) * dil
                if src_t >= 0:
                    acc = acc + w_c[:, j] * normed_ref[b, src_t]
            conv_ref[b, t] = F.silu(acc)

    ref_ple_out = res_hc + gated_ref + conv_ref.view(B, T, hc, D)
    ple_diff = float((ple_out - ref_ple_out).abs().max().item())
    assert ple_diff < 1e-5, f"forward_ple diverged from naive reference: max_abs_diff={ple_diff}"


# ---------------------------------------------------------------------------
# 4. QSA Partial NeoX Split-Half RoPE & MoE FFN Dispatch Parity
# ---------------------------------------------------------------------------


def test_qsa_partial_neox_rope_and_moe_dispatch() -> None:
    torch.manual_seed(202604)

    # (a) Partial NeoX split-half RoPE on exact Qwen4 head geometry (head_dim=256, rope_dim=64, theta=1e7)
    B, T, n_h, n_kv, hd, rdim = 2, 17, 4, 2, 256, 64
    theta = 1e7
    cfg_qsa = Qwen4Config(
        n_layer=1,
        d_model=64,
        is_recr=(False,),
        n_head=n_h,
        n_head_kv=n_kv,
        head_dim=hd,
        rope_dim=rdim,
        rope_theta=theta,
        ple_layers=(),
    )
    layer_qsa = Qwen4LayerWeights(
        layer_idx=0,
        is_recr=False,
        hc_attn_norm=torch.ones(4, 64),
        hc_attn_up=torch.zeros(4 * 64, cfg_qsa.hc_lowrank),
        attn_q=torch.randn(n_h * 2 * hd, 64) * 0.08,
        attn_k=torch.randn(n_kv * hd, 64) * 0.08,
        attn_v=torch.randn(n_kv * hd, 64) * 0.08,
        attn_output=torch.randn(64, n_h * hd) * 0.08,
        attn_q_norm=torch.randn(hd) * 0.2 + 1.0,
        attn_k_norm=torch.randn(hd) * 0.2 + 1.0,
    )
    eng_qsa = Qwen4ForwardEngine(_make_dummy_model_weights(cfg_qsa, [layer_qsa]), device=torch.device("cpu"))

    x = torch.randn(B, T, n_h, hd, dtype=torch.float32)
    cos, sin = eng_qsa._get_rope_cos_sin(T)
    y = apply_partial_neox_rope(x, cos, sin, rope_dim=rdim)

    # Dims 64..255 MUST be untouched (exact 0.0 diff)
    pass_through_diff = float((y[..., rdim:] - x[..., rdim:]).abs().max().item())
    assert pass_through_diff == 0.0, f"Partial RoPE mutated dims 64..255: max_abs_diff={pass_through_diff}"

    # Explicit (x[j], x[j+32]) split-half rotation on dims 0..63
    y_ref = x.clone()
    half = rdim // 2
    for pos in range(T):
        for j in range(half):
            ang = float(pos) / (theta ** (2.0 * j / float(rdim)))
            c = math.cos(ang)
            s = math.sin(ang)
            xj = x[:, pos, :, j]
            xj2 = x[:, pos, :, j + half]
            y_ref[:, pos, :, j] = xj * c - xj2 * s
            y_ref[:, pos, :, j + half] = xj * s + xj2 * c
    rope_diff = float((y - y_ref).abs().max().item())
    assert rope_diff < 1e-5, f"Partial NeoX split-half RoPE mismatch: max_abs_diff={rope_diff}"

    # Full QSA attention forward parity against naive causal GQA + gated-Q reference
    cur_a = torch.randn(B, T, 64, dtype=torch.float32)
    out_qsa = eng_qsa.forward_full_attn(cur_a, layer_qsa)

    qf_raw = F.linear(cur_a, layer_qsa.attn_q).view(B, T, n_h, 2, hd)
    q_r = (qf_raw[..., 0, :] * torch.rsqrt(qf_raw[..., 0, :].pow(2).mean(-1, keepdim=True) + cfg_qsa.rms_eps)) * layer_qsa.attn_q_norm
    gate_r = qf_raw[..., 1, :]
    k_raw = F.linear(cur_a, layer_qsa.attn_k).view(B, T, n_kv, hd)
    k_r = (k_raw * torch.rsqrt(k_raw.pow(2).mean(-1, keepdim=True) + cfg_qsa.rms_eps)) * layer_qsa.attn_k_norm
    v_r = F.linear(cur_a, layer_qsa.attn_v).view(B, T, n_kv, hd)
    q_r = apply_partial_neox_rope(q_r, cos, sin, rdim)
    k_r = apply_partial_neox_rope(k_r, cos, sin, rdim)

    rep_kv = n_h // n_kv
    k_rep = k_r.repeat_interleave(rep_kv, dim=2)
    v_rep = v_r.repeat_interleave(rep_kv, dim=2)
    scores = torch.einsum("bthd,bshd->bhts", q_r, k_rep) / math.sqrt(float(hd))
    causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal_mask[None, None, :, :], float("-inf"))
    attn_p = torch.softmax(scores, dim=-1)
    ctx_r = torch.einsum("bhts,bshd->bthd", attn_p, v_rep)
    out_qsa_ref = F.linear((ctx_r * torch.sigmoid(gate_r)).reshape(B, T, n_h * hd), layer_qsa.attn_output)
    assert float((out_qsa - out_qsa_ref).abs().max().item()) < 1e-4

    # (b) MoE FFN dispatch (softmax-then-topk-renormalize + sigmoid shared expert) vs naive per-token loop
    E, top_k, d_m, d_ff = 24, 8, 48, 24
    for exp_scale in (1.0, 1.3):
        cfg_moe = Qwen4Config(
            n_layer=1,
            d_model=d_m,
            n_expert=E,
            top_k=top_k,
            d_ff_exp=d_ff,
            d_ff_shexp=d_ff,
            expert_weights_scale=exp_scale,
            ple_layers=(),
        )
        # Bias router logits slightly so some experts get 0 tokens (testing cold/dead cnt==0 branch)
        w_router = torch.randn(E, d_m) * 0.25
        w_router[-4:] *= 0.01  # keep last 4 experts near 0
        layer_moe = Qwen4LayerWeights(
            layer_idx=0,
            is_recr=False,
            hc_attn_norm=torch.ones(4, d_m),
            hc_attn_up=torch.zeros(4 * d_m, cfg_moe.hc_lowrank),
            ffn_gate_inp=w_router,
            ffn_gate_exps=torch.randn(E, d_ff, d_m) * 0.15,
            ffn_up_exps=torch.randn(E, d_ff, d_m) * 0.15,
            ffn_down_exps=torch.randn(E, d_m, d_ff) * 0.15,
            ffn_gate_inp_shexp=torch.randn(d_m) * 0.2,
            ffn_gate_shexp=torch.randn(d_ff, d_m) * 0.15,
            ffn_up_shexp=torch.randn(d_ff, d_m) * 0.15,
            ffn_down_shexp=torch.randn(d_m, d_ff) * 0.15,
        )
        eng_moe = Qwen4ForwardEngine(_make_dummy_model_weights(cfg_moe, [layer_moe]), device=torch.device("cpu"))
        cur_m = torch.randn(2, 6, d_m, dtype=torch.float32)

        cb_counts: Dict[int, int] = {}

        def _on_act(e: int, xe: torch.Tensor, he: torch.Tensor) -> None:
            cb_counts[e] = cb_counts.get(e, 0) + int(xe.shape[0])
            assert he.shape == (xe.shape[0], d_ff)

        out_moe, rinfo = eng_moe.forward_moe_ffn(
            cur_m, layer_moe, on_expert_activations=_on_act, return_router_info=True
        )
        assert rinfo is not None
        assert int(rinfo["counts"].sum().item()) == 2 * 6 * top_k
        assert sum(cb_counts.values()) == 2 * 6 * top_k

        # Naive per-token Python loop
        x_flat = cur_m.reshape(-1, d_m)
        ref_out = torch.zeros_like(x_flat)
        for n in range(x_flat.shape[0]):
            xn = x_flat[n]
            probs = torch.softmax(layer_moe.ffn_gate_inp @ xn, dim=0)
            tw, ti = torch.topk(probs, k=top_k)
            tw = (tw / tw.sum().clamp(min=1e-12)) * exp_scale
            yn = torch.zeros(d_m)
            for r in range(top_k):
                e = int(ti[r].item())
                h_e = F.silu(layer_moe.ffn_gate_exps[e] @ xn) * (layer_moe.ffn_up_exps[e] @ xn)
                yn = yn + tw[r] * (layer_moe.ffn_down_exps[e] @ h_e)
            sh_h = F.silu(layer_moe.ffn_gate_shexp @ xn) * (layer_moe.ffn_up_shexp @ xn)
            sh_y = layer_moe.ffn_down_shexp @ sh_h
            sh_g = torch.sigmoid(torch.dot(xn, layer_moe.ffn_gate_inp_shexp))
            ref_out[n] = yn + sh_y * sh_g

        moe_diff = float((out_moe.reshape(-1, d_m) - ref_out).abs().max().item())
        assert moe_diff < 1e-4, f"MoE FFN mismatch (scale={exp_scale}): max_abs_diff={moe_diff}"


# ---------------------------------------------------------------------------
# 5. D^+_512 Gauge & WNormSort S_512 Invariance + Pillar XXIII T23e(4) MSE Cut
# ---------------------------------------------------------------------------


def test_d512_gauge_and_wnormsort_invariance() -> None:
    torch.manual_seed(202605)
    E, d_model, d_ff = 3, 256, 512

    # Construct heterogeneous column norms and heterogeneous activation variances (realistic O(1) SwiGLU scale)
    col_scales = torch.exp(torch.randn(E, 1, d_ff) * 0.85)
    col_scales = col_scales / col_scales.mean(dim=-1, keepdim=True)
    W_gate_bf = (torch.randn(E, d_ff, d_model) * (1.0 / math.sqrt(d_model)) * 0.5).to(torch.bfloat16)
    W_up_bf = (torch.randn(E, d_ff, d_model) * (1.0 / math.sqrt(d_model)) * 0.5).to(torch.bfloat16)
    W_down_bf = (torch.randn(E, d_model, d_ff) * (1.0 / math.sqrt(d_ff)) * 0.5 * col_scales).to(torch.bfloat16)

    W_gate = W_gate_bf.float()
    W_up = W_up_bf.float()
    W_down = W_down_bf.float()

    # Correlated SPD H_down [E, 512, 512] with wide diagonal variance
    act_scales = torch.exp(torch.randn(E, d_ff) * 0.7)
    A = torch.randn(E, d_ff, 64) * 0.1
    H_down = torch.bmm(A, A.transpose(1, 2)) + torch.diag_embed(act_scales.square())

    # 1. Compute D^+_512 gauge & apply + WNormSort S_512
    s_e = compute_swiglu_d512_gauge(W_down, H_down.diagonal(dim1=-2, dim2=-1))
    assert float(s_e.min().item()) >= 0.75 - 1e-6 and float(s_e.max().item()) <= 1.33 + 1e-6
    assert float((s_e.max() - s_e.min()).item()) > 0.25, "Gauge should be non-trivial on heterogeneous data"

    W_up_g, W_down_g, H_down_g = apply_swiglu_d512_gauge(W_up, W_down, H_down, s_e)
    perm = compute_wnormsort_perm(W_down_g)
    W_gate_p, W_up_p, W_down_p, H_down_p = apply_wnormsort_perm(W_gate, W_up_g, W_down_g, H_down_g, perm)
    assert H_down_p is not None

    # Column norms after WNormSort must be monotonically non-increasing
    sorted_norms = W_down_p.norm(dim=1)
    assert bool((sorted_norms[:, :-1] >= sorted_norms[:, 1:] - 1e-6).all().item())

    # SwiGLU exact invariance (both from BF16-origin weights promoted to FP32 and pure FP32 weights)
    X_bf = torch.randn(E, 16, d_model).to(torch.bfloat16)
    X_f = X_bf.float()

    def _swiglu(x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor) -> torch.Tensor:
        g = torch.bmm(x, wg.transpose(1, 2))
        u = torch.bmm(x, wu.transpose(1, 2))
        h = F.silu(g) * u
        return torch.bmm(h, wd.transpose(1, 2))

    y_orig_fp32 = _swiglu(X_f, W_gate, W_up, W_down)
    y_trans_fp32 = _swiglu(X_f, W_gate_p, W_up_p, W_down_p)
    max_diff_fp32 = float((y_orig_fp32 - y_trans_fp32).abs().max().item())
    assert max_diff_fp32 < 1e-5, f"D^+_512 + WNormSort violated FP32 SwiGLU invariance: {max_diff_fp32}"

    # Pure BF16 permutation invariance (exact same BF16 multiply operands, only summation order changes)
    perm_bf = compute_wnormsort_perm(W_down_bf)
    Wg_bf_p, Wu_bf_p, Wd_bf_p, _ = apply_wnormsort_perm(W_gate_bf, W_up_bf, W_down_bf, None, perm_bf)
    y_orig_bf = _swiglu(X_bf.float(), W_gate_bf.float(), W_up_bf.float(), W_down_bf.float())
    y_perm_bf = _swiglu(X_bf.float(), Wg_bf_p.float(), Wu_bf_p.float(), Wd_bf_p.float())
    max_diff_bf_perm = float((y_orig_bf - y_perm_bf).abs().max().item())
    assert max_diff_bf_perm < 1e-5, f"WNormSort violated BF16 SwiGLU invariance: {max_diff_bf_perm}"

    # Quadratic form tr(W H W^T) invariance under D^+_512 + WNormSort
    tr_orig = (torch.bmm(W_down, H_down) * W_down).sum(dim=(1, 2))
    tr_trans = (torch.bmm(W_down_p, H_down_p) * W_down_p).sum(dim=(1, 2))
    tr_rel_diff = float(((tr_orig - tr_trans).abs() / tr_orig.abs().clamp_min(1e-12)).max().item())
    assert tr_rel_diff < 1e-5, f"Quadratic Hessian trace invariance broken: rel_diff={tr_rel_diff}"

    # 2. Pillar XXIII T23e(4): WNormSort S_512 strictly lowers IQ2_XXS & IQ2_XS MSE on heterogeneous [2048, 512] W_down
    # Random permutation of heavy-tailed column norms creates severe dynamic-range spread inside 32/16-col sub-blocks.
    gen_w = torch.Generator().manual_seed(9876)
    col_mag = torch.exp(torch.randn(512, generator=gen_w) * 1.1)
    W_het = (torch.randn(2048, 512, generator=gen_w) * 0.03) * col_mag[None, :]
    H_id = torch.eye(512, dtype=torch.float32)

    perm_het = compute_wnormsort_perm(W_het.unsqueeze(0))[0]
    W_het_sorted = W_het[:, perm_het].contiguous()

    for qtype in (TYPE_IQ2_XXS, TYPE_IQ2_XS):
        _, Q_unsorted = quantize_tensor_ldlq_ggml(W_het, H_id, qtype, damp_frac=1e-4, subblock_ldlq=True)
        _, Q_sorted = quantize_tensor_ldlq_ggml(W_het_sorted, H_id, qtype, damp_frac=1e-4, subblock_ldlq=True)
        mse_unsorted = float((Q_unsorted - W_het).square().mean().item())
        mse_sorted = float((Q_sorted - W_het_sorted).square().mean().item())
        assert mse_sorted < mse_unsorted, (
            f"WNormSort failed to lower MSE for qtype={qtype}: sorted={mse_sorted:.6e} vs unsorted={mse_unsorted:.6e}"
        )
        # Expect meaningful (>10%) MSE reduction on heterogeneous [2048, 512]
        assert mse_sorted < 0.90 * mse_unsorted, (
            f"WNormSort reduction unexpectedly tiny for qtype={qtype}: ratio={mse_sorted / mse_unsorted:.4f}"
        )


# ---------------------------------------------------------------------------
# 6. Row-Coupled Router-Nullspace CDQ: Lyapunov, L_G, Router Cut, Z Exactness & GGML Parity
# ---------------------------------------------------------------------------


def test_row_coupled_cdq_lyapunov_and_ggml_parity() -> None:
    torch.manual_seed(202606)
    E, D_out, D_in, r = 4, 32, 512, 8  # D_in=512 exercises 2 superblocks (inter-block Schur feedback)
    lam = 2.0

    W = torch.randn(E, D_out, D_in, dtype=torch.float32) * 0.06
    # Correlated SPD per-expert Hessians
    F_mat = torch.randn(E, D_in, 48, dtype=torch.float32) * 0.12
    H = torch.bmm(F_mat, F_mat.transpose(1, 2)) + 0.5 * torch.eye(D_in).unsqueeze(0)
    H = 0.5 * (H + H.transpose(1, 2))

    # Orthonormal router subspace U_eff [D_out, r] and mean-1 positive eigenvalues eig_lam [r]
    U_eff, _ = torch.linalg.qr(torch.randn(D_out, r, dtype=torch.float32), mode="reduced")
    eig_lam = torch.linspace(2.0, 0.5, steps=r, dtype=torch.float32)
    eig_lam = eig_lam / eig_lam.mean()

    def _direct_obj(Q_t: torch.Tensor) -> Tuple[float, float, float, torch.Tensor]:
        Err = Q_t - W
        Z_dir = torch.einsum("ir,ein->ern", U_eff, Err)
        iso_v = float((torch.bmm(Err, H).double() * Err.double()).sum().item())
        rtr_v = float(
            (torch.bmm(Z_dir, H).double() * Z_dir.double() * eig_lam.double()[None, :, None]).sum().item()
        )
        return iso_v + lam * rtr_v, iso_v, rtr_v, Z_dir

    # Verify rank-1 baddbmm Z update & zero-allocation algebraic coupling identity across sequential rows
    Q_sim = W + torch.randn_like(W) * 0.01
    Z_inc = torch.einsum("ir,ein->ern", U_eff, Q_sim - W)
    u_norm2_w = (U_eff.square() * eig_lam[None, :]).sum(dim=-1)
    g_vec = 1.0 + lam * u_norm2_w
    w_coeffs = lam * (U_eff * eig_lam[None, :])
    max_coupling_err = 0.0
    for i in range(D_out):
        u_i = U_eff[i]
        g_i = g_vec[i]
        w_c = w_coeffs[i]
        delta_i = Q_sim[:, i, :] - W[:, i, :]
        # Zero-allocation formula used in row_coupled_cdq_down_exps
        coup_fast = torch.matmul(w_c, Z_inc) - (g_i - 1.0) * delta_i
        # Direct explicit sum_r w_c[r] * (Z[:, r, :] - u_i[r] * delta_i)
        Z_minus_i = Z_inc - u_i.view(1, r, 1) * delta_i.unsqueeze(1)
        coup_ref = torch.einsum("r,ern->en", w_c, Z_minus_i)
        max_coupling_err = max(max_coupling_err, float((coup_fast - coup_ref).abs().max().item()))

        dq = torch.randn(E, D_in, dtype=torch.float32) * 0.005
        Q_sim[:, i, :] = Q_sim[:, i, :] + dq
        Z_inc.baddbmm_(u_i.view(1, r, 1).expand(E, r, 1), dq.unsqueeze(1))
    Z_direct_sim = torch.einsum("ir,ein->ern", U_eff, Q_sim - W)
    assert max_coupling_err < 1e-5, f"Algebraic coupling mismatch: {max_coupling_err}"
    assert float((Z_inc - Z_direct_sim).abs().max().item()) < 1e-4, "Incremental Z drifted from direct einsum!"

    for qtype in (TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS):
        _, bbytes = BLOCK_SPECS_ALL[qtype]
        raw_list: List[np.ndarray] = []
        q_init_list: List[torch.Tensor] = []
        for e in range(E):
            raw_e, q_e = quantize_tensor_ldlq_ggml(W[e], H[e], qtype, damp_frac=1e-4, subblock_ldlq=True)
            raw_list.append(raw_e)
            q_init_list.append(q_e)
        raw_init = np.concatenate(raw_list, axis=0)
        Q_init = torch.stack(q_init_list, dim=0)

        Q_rc, packed_bytes, metrics = row_coupled_cdq_down_exps(
            W,
            Q_init,
            H,
            U_eff,
            eig_lam,
            qtype,
            lam=lam,
            homotopy_fracs=(0.5, 1.0),
            raw_init=raw_init,
            return_packed=True,
            row_polish=True,
        )

        # 1. Zero Lyapunov violations
        assert metrics["lyapunov_violations"] == 0, f"Lyapunov violations on qtype={qtype}: {metrics}"
        assert metrics["n_accepted"] > 0, f"Expected accepted row updates on qtype={qtype}"

        # 2. Strictly lowers L_G & cuts router-subspace error at lam=2.0
        assert metrics["loss_G_final"] < metrics["loss_G_init"], (
            f"L_G did not strictly decrease on qtype={qtype}: {metrics['loss_G_init']} -> {metrics['loss_G_final']}"
        )
        assert metrics["router_ratio"] < 1.0, (
            f"Router-subspace error was not cut at lam=2.0 on qtype={qtype}: ratio={metrics['router_ratio']}"
        )

        # 3. Direct einsum objective & Z exactness check
        L_dir, iso_dir, rtr_dir, Z_final_dir = _direct_obj(Q_rc)
        assert abs(L_dir - metrics["loss_G_final"]) / max(L_dir, 1e-12) < 1e-5
        assert abs(iso_dir - metrics["iso_final"]) / max(iso_dir, 1e-12) < 1e-5
        assert abs(rtr_dir - metrics["router_final"]) / max(rtr_dir, 1e-12) < 1e-5

        # Replay incremental rank-1 Z update from Q_init -> Q_rc row-by-row and check < 1e-4 vs direct einsum
        Z_replay = torch.einsum("ir,ein->ern", U_eff, Q_init - W)
        for i in range(D_out):
            dq_i = Q_rc[:, i, :] - Q_init[:, i, :]
            Z_replay.baddbmm_(U_eff[i].view(1, r, 1).expand(E, r, 1), dq_i.unsqueeze(1))
        z_diff = float((Z_replay - Z_final_dir).abs().max().item())
        assert z_diff < 1e-4, f"Z exactness mismatch on qtype={qtype}: max_abs_diff={z_diff}"

        # 4. Bit-exact GGML block packing parity (`0.0` diff vs dequantize_blocks_torch)
        assert packed_bytes is not None
        expected_nbytes = E * D_out * (D_in // 256) * bbytes
        assert packed_bytes.nbytes == expected_nbytes
        Q_deq = dequantize_blocks_torch(
            packed_bytes.reshape(-1, bbytes),
            qtype,
            device=torch.device("cpu"),
            out_dtype=torch.float32,
        ).reshape(E, D_out, D_in)
        pack_diff = float((Q_deq - Q_rc).abs().max().item())
        assert pack_diff == 0.0, f"Bit-exact GGML packing failed on qtype={qtype}: max_abs_diff={pack_diff}"

    # Also test return_packed=True with raw_init=None on IQ2_XXS (and verify ZERO post-loop Q mutation!)
    _, bbytes_xxs = BLOCK_SPECS_ALL[TYPE_IQ2_XXS]
    Q_init_xxs = torch.stack(
        [quantize_tensor_ldlq_ggml(W[e], H[e], TYPE_IQ2_XXS, damp_frac=1e-4, subblock_ldlq=True)[1] for e in range(E)],
        dim=0,
    )
    Q_rc_noraw, packed_noraw, m_noraw = row_coupled_cdq_down_exps(
        W, Q_init_xxs, H, U_eff, eig_lam, TYPE_IQ2_XXS, lam=lam, raw_init=None, return_packed=True
    )
    assert m_noraw["lyapunov_violations"] == 0
    assert m_noraw["loss_G_final"] <= m_noraw["loss_G_init"]
    L_dir_noraw, _, _, _ = _direct_obj(Q_rc_noraw)
    assert abs(L_dir_noraw - m_noraw["loss_G_final"]) / max(L_dir_noraw, 1e-12) < 1e-5
    assert packed_noraw is not None
    Q_deq_noraw = dequantize_blocks_torch(
        packed_noraw.reshape(-1, bbytes_xxs), TYPE_IQ2_XXS, device=torch.device("cpu"), out_dtype=torch.float32
    ).reshape(E, D_out, D_in)
    assert float((Q_deq_noraw - Q_rc_noraw).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 7. Modal Launcher Dry-Run & Offline Calibration Builder Smoke Test
# ---------------------------------------------------------------------------


def _extract_trailing_json(stdout: str) -> dict:
    """Parse the final JSON object emitted to stdout (tolerant of leading log lines)."""
    idx = stdout.find("\n{")
    if idx != -1:
        cand = stdout[idx + 1 :].strip()
    else:
        first = stdout.find("{")
        assert first != -1, f"No JSON object found in stdout:\n{stdout}"
        cand = stdout[first:].strip()
    return json.loads(cand)


def test_modal_dry_run_and_cal_smoke(tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}

    # 1. modal_e26_qwen4_canary.py --mode c0-cache --dry-run
    res_c0 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/modal_e26_qwen4_canary.py"), "--mode", "c0-cache", "--dry-run"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_c0.returncode == 0, f"c0-cache dry-run failed (rc={res_c0.returncode}):\n{res_c0.stderr}\n{res_c0.stdout}"
    rep_c0 = json.loads(res_c0.stdout)
    assert rep_c0["bundle_valid"] is True
    assert rep_c0["status"] == "dry_run_ok"
    assert rep_c0["mode"] == "c0-cache"
    assert rep_c0["missing_bundle_items"] == []
    assert rep_c0["bundle_gz_bytes"] > 0
    assert rep_c0["server_bounds"]["active"]["retries"] == 0
    assert rep_c0["server_bounds"]["active"]["max_containers"] == 1
    assert rep_c0["server_bounds"]["active"]["single_use_containers"] is True

    # 2. modal_e26_qwen4_canary.py --mode c12-canary --dry-run
    res_c12 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/modal_e26_qwen4_canary.py"), "--mode", "c12-canary", "--dry-run"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_c12.returncode == 0, f"c12-canary dry-run failed (rc={res_c12.returncode}):\n{res_c12.stderr}\n{res_c12.stdout}"
    rep_c12 = json.loads(res_c12.stdout)
    assert rep_c12["bundle_valid"] is True
    assert rep_c12["status"] == "dry_run_ok"
    assert rep_c12["mode"] == "c12-canary"
    assert rep_c12["missing_bundle_items"] == []
    assert rep_c12["server_bounds"]["active"]["gpu"] == "H200"
    assert rep_c12["vram_projection"]["fits_h200_cleanly"] is True
    assert rep_c12["vram_projection"]["fits_cpu_ram_cleanly"] is True

    # 3. qwen4_cal_builder.py --smoke-test
    res_cal = subprocess.run(
        [sys.executable, str(REPO_ROOT / "src/nagi_quant/qwen4_cal_builder.py"), "--smoke-test"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_cal.returncode == 0, f"qwen4_cal_builder --smoke-test failed (rc={res_cal.returncode}):\n{res_cal.stderr}\n{res_cal.stdout}"
    rep_cal = _extract_trailing_json(res_cal.stdout)
    assert rep_cal["status"] == "smoke_test_ok"
    assert rep_cal["network_calls"] == 0
    assert rep_cal["trap_detection_verified"] is True
    assert rep_cal["eos_token_id"] == 248044
    audit = rep_cal["zero_leak_audit"]
    assert audit["zero_leak_verified"] is True
    assert audit["cal_val_8gram_overlaps"] == 0
    assert audit["cal_eval_8gram_overlaps"] == 0
    assert audit["val_eval_8gram_overlaps"] == 0

    # 4. Cross-module contract: load_canary_dataset parses e26_cal_v1.pt produced by qwen4_cal_builder
    smoke_pt = tmp_path / "e26_cal_smoke.pt"
    run_offline_smoke_test(out_path=smoke_pt)
    ds = load_canary_dataset(smoke_pt)
    assert ds["overlap_count"] == 0
    assert tuple(ds["cal_ids"].shape) == (256, 1024)
    assert tuple(ds["holdout_ids"].shape) == (80, 1024)
    assert set(ds["domain_slices"].keys()) == set(CANONICAL_DOMAINS)
    assert sum(len(v) for v in ds["domain_slices"].values()) == 80


# ---------------------------------------------------------------------------
# 8. P0-1 MTP Subtraction (`block_count=41, nextn=1 -> n_layer=40`, skips `blk.40`)
# ---------------------------------------------------------------------------


def test_mtp_n_layer_subtraction_and_blk40_skip(tmp_path: Path) -> None:
    """Synthetic 41-block + `blk.40` MTP GGUF: `n_layer=40`, `is_recr` sliced to 40, `blk.40` skipped."""
    gguf_path = tmp_path / "qwen4_41blk_mtp.gguf"
    d_m = 8
    hc = 4
    low = 4
    n_h = 2
    n_kv = 1
    hd = 4
    n_kh = 2
    n_vh = 4
    d_st = 4
    d_in_ssm = n_vh * d_st
    conv_dim = 2 * n_kh * d_st + d_in_ssm
    E = 2
    d_ff = 4
    V = 12
    n_all = 41
    n_nextn = 1
    n_trunk = n_all - n_nextn

    w = gguf.GGUFWriter(str(gguf_path), arch="qwen4exp")
    w.add_name("synthetic-qwen4-41blk-mtp")
    w.add_block_count(n_all)
    w.add_nextn_predict_layers(n_nextn)
    w.add_embedding_length(d_m)
    w.add_uint32("qwen4exp.hyper_connection.count", hc)
    w.add_uint32("qwen4exp.hyper_connection.low_rank", low)
    w.add_expert_count(E)
    w.add_expert_used_count(1)
    w.add_expert_feed_forward_length(d_ff)
    w.add_head_count(n_h)
    w.add_head_count_kv(n_kv)
    w.add_key_length(hd)
    w.add_indexer_top_k(2048)
    w.add_uint32("qwen4exp.rope.dimension_count", 4)
    w.add_rope_freq_base(1e7)
    w.add_uint32("qwen4exp.full_attention_interval", 4)
    # 41-entry recurrent_layers list (40 trunk + 1 MTP trailing entry)
    recr_41 = [((i + 1) % 4 != 0) for i in range(n_trunk)] + [False]
    w.add_array("qwen4exp.attention.recurrent_layers", recr_41)
    w.add_uint32("qwen4exp.ssm.conv_kernel", 4)
    w.add_uint32("qwen4exp.ssm.inner_size", d_in_ssm)
    w.add_uint32("qwen4exp.ssm.state_size", d_st)
    w.add_uint32("qwen4exp.ssm.time_step_rank", n_vh)
    w.add_uint32("qwen4exp.ssm.group_count", n_kh)

    def _add(name: str, shape: Tuple[int, ...]) -> None:
        w.add_tensor(name, np.zeros(shape, dtype=np.float32))

    _add("token_embd.weight", (V, d_m))
    _add("output.weight", (V, d_m))
    _add("output_hc_norm.weight", (hc, d_m))
    _add("output_hc_down.weight", (low, hc * d_m))
    _add("output_hc_up.weight", (hc * d_m, low))

    for il in range(n_trunk):
        _add(f"blk.{il}.hc_attn_norm.weight", (hc, d_m))
        _add(f"blk.{il}.hc_attn_down_inject.weight", (low + hc, hc * d_m))
        _add(f"blk.{il}.hc_attn_up.weight", (hc * d_m, low))
        _add(f"blk.{il}.hc_ffn_norm.weight", (hc, d_m))
        _add(f"blk.{il}.hc_ffn_down_inject.weight", (low + hc, hc * d_m))
        _add(f"blk.{il}.hc_ffn_up.weight", (hc * d_m, low))
        if recr_41[il]:
            _add(f"blk.{il}.attn_qkv_gate.weight", (conv_dim + d_in_ssm, d_m))
            _add(f"blk.{il}.ssm_beta_alpha.weight", (2 * n_vh, d_m))
            _add(f"blk.{il}.ssm_conv1d.weight", (conv_dim, 4))
            _add(f"blk.{il}.ssm_dt.bias", (n_vh,))
            _add(f"blk.{il}.ssm_a", (n_vh,))
            _add(f"blk.{il}.ssm_norm.weight", (d_st,))
            _add(f"blk.{il}.ssm_out.weight", (d_m, d_in_ssm))
        else:
            _add(f"blk.{il}.attn_q.weight", (n_h * 2 * hd, d_m))
            _add(f"blk.{il}.attn_k.weight", (n_kv * hd, d_m))
            _add(f"blk.{il}.attn_v.weight", (n_kv * hd, d_m))
            _add(f"blk.{il}.attn_output.weight", (d_m, n_h * hd))
            _add(f"blk.{il}.attn_q_norm.weight", (hd,))
            _add(f"blk.{il}.attn_k_norm.weight", (hd,))
        _add(f"blk.{il}.ffn_gate_inp.weight", (E, d_m))
        _add(f"blk.{il}.ffn_gate_exps.weight", (E, d_ff, d_m))
        _add(f"blk.{il}.ffn_up_exps.weight", (E, d_ff, d_m))
        _add(f"blk.{il}.ffn_down_exps.weight", (E, d_m, d_ff))

    # Partial MTP blk.40 tensors (deliberately missing hc_attn_norm etc. so loading blk.40 would crash!)
    _add("blk.40.ffn_gate_inp.weight", (E, d_m))
    _add("blk.40.mtp_eh_proj.weight", (d_m, 2 * d_m))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    loader = Qwen4MultiShardGGUF([gguf_path])
    assert loader.cfg.n_layer_all == 41
    assert loader.cfg.n_layer_nextn == 1
    assert loader.cfg.n_layer == 40
    assert len(loader.cfg.is_recr) == 40
    assert loader.cfg.is_recr == tuple(recr_41[:40])
    assert loader.cfg.indexer_top_k == 2048
    assert loader.has_tensor("blk.40.mtp_eh_proj.weight")

    weights = loader.load_model_weights(torch.device("cpu"))
    assert len(weights.layers) == 40
    assert all(lw.layer_idx == idx for idx, lw in enumerate(weights.layers))


# ---------------------------------------------------------------------------
# 9. P2-1 QSA `T <= indexer_top_k` (2048) Guard
# ---------------------------------------------------------------------------


def test_qsa_forward_full_attn_rejects_seq_gt_indexer_top_k() -> None:
    d_m, n_h, n_kv, hd, rdim = 16, 2, 1, 16, 8
    cfg = Qwen4Config(
        n_layer=1,
        d_model=d_m,
        is_recr=(False,),
        n_head=n_h,
        n_head_kv=n_kv,
        head_dim=hd,
        rope_dim=rdim,
        indexer_top_k=2048,
        ple_layers=(),
    )
    layer = Qwen4LayerWeights(
        layer_idx=0,
        is_recr=False,
        hc_attn_norm=torch.ones(4, d_m),
        hc_attn_up=torch.zeros(4 * d_m, cfg.hc_lowrank),
        attn_q=torch.randn(n_h * 2 * hd, d_m) * 0.05,
        attn_k=torch.randn(n_kv * hd, d_m) * 0.05,
        attn_v=torch.randn(n_kv * hd, d_m) * 0.05,
        attn_output=torch.randn(d_m, n_h * hd) * 0.05,
        attn_q_norm=torch.ones(hd),
        attn_k_norm=torch.ones(hd),
    )
    eng = Qwen4ForwardEngine(_make_dummy_model_weights(cfg, [layer]), device=torch.device("cpu"))

    # T = 2049 > 2048 MUST raise AssertionError immediately before SDPA!
    with pytest.raises(AssertionError, match="indexer_top_k"):
        eng.forward_full_attn(torch.zeros(1, 2049, d_m), layer)

    # Also test custom indexer_top_k=8 accepts T=8 and rejects T=9
    cfg_small = Qwen4Config(
        n_layer=1,
        d_model=d_m,
        is_recr=(False,),
        n_head=n_h,
        n_head_kv=n_kv,
        head_dim=hd,
        rope_dim=rdim,
        indexer_top_k=8,
        ple_layers=(),
    )
    eng_small = Qwen4ForwardEngine(_make_dummy_model_weights(cfg_small, [layer]), device=torch.device("cpu"))
    out_ok = eng_small.forward_full_attn(torch.randn(1, 8, d_m), layer)
    assert out_ok.shape == (1, 8, d_m)
    with pytest.raises(AssertionError, match="indexer_top_k"):
        eng_small.forward_full_attn(torch.zeros(1, 9, d_m), layer)


# ---------------------------------------------------------------------------
# 10. Batched Multi-Expert GGML Roundtrip (`0.0` diff) & Exact WNormSort Row-Perm Equivalence
# ---------------------------------------------------------------------------


def test_batched_expert_ggml_roundtrip_and_wnormsort_row_perm_equiv() -> None:
    torch.manual_seed(202610)
    E, d_ff, d_model = 4, 24, 512  # 2 superblocks (512 = 2 * 256)
    W_gate = torch.randn(E, d_ff, d_model, dtype=torch.float32) * 0.05
    W_down = torch.randn(E, 32, d_ff, dtype=torch.float32) * torch.exp(torch.randn(E, 1, d_ff) * 0.6)
    F_in = torch.randn(E, d_model, 32, dtype=torch.float32) * 0.1
    H_in = torch.bmm(F_in, F_in.transpose(1, 2)) + 0.5 * torch.eye(d_model).unsqueeze(0)
    H_in = 0.5 * (H_in + H_in.transpose(1, 2))

    # (a) Exact 0.0 GGML roundtrip across ALL 9 CDQUANT_SUPPORTED_QTYPES (batched LDLQ + 1-pass Block-Newton CDQ)
    all_qtypes = (
        TYPE_IQ2_XXS,
        TYPE_IQ2_XS,
        TYPE_IQ2_S,
        TYPE_IQ3_XXS,
        TYPE_IQ3_S,
        TYPE_IQ4_XS,
        TYPE_Q4_K,
        TYPE_Q5_K,
        TYPE_Q6_K,
    )
    for qt in all_qtypes:
        _, bbytes = BLOCK_SPECS_ALL[qt]
        Q_ldlq, _ = quantize_expert_bank_batched_ggml(
            W_gate, H_in, qt, cdq_passes=0, expert_chunk=2, return_packed=False
        )
        Q_cdq, raw_cdq = quantize_expert_bank_batched_ggml(
            W_gate, H_in, qt, cdq_passes=1, expert_chunk=2, return_packed=True
        )
        assert raw_cdq is not None
        assert raw_cdq.nbytes == E * d_ff * (d_model // 256) * bbytes
        Q_deq = dequantize_blocks_torch(
            raw_cdq.reshape(-1, bbytes), qt, device=torch.device("cpu"), out_dtype=torch.float32
        ).reshape(E, d_ff, d_model)
        diff = float((Q_deq - Q_cdq).abs().max().item())
        assert diff == 0.0, f"Batched GGML roundtrip diff={diff} on qtype={qt}"

        # Verify CDQ pass monotonically lowers or maintains H-weighted quadratic error
        err0 = Q_ldlq - W_gate
        err1 = Q_cdq - W_gate
        loss0 = float((torch.bmm(err0, H_in).double() * err0.double()).sum().item())
        loss1 = float((torch.bmm(err1, H_in).double() * err1.double()).sum().item())
        assert loss1 <= loss0 * (1.0 + 1e-6), f"Batched CDQ regressed loss on qtype={qt}: {loss0} -> {loss1}"

    # (b) Exact row-permutation equivalence for WNormSort on gate/up (quantize(W[perm]) == quantize(W)[perm]!)
    perm = compute_wnormsort_perm(W_down)  # [E, d_ff]
    e_idx = torch.arange(E)[:, None]
    W_gate_perm = W_gate[e_idx, perm, :].contiguous()
    e_np = np.arange(E)[:, None]
    perm_np = perm.numpy()

    for qt in (TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_Q4_K):
        _, bbytes = BLOCK_SPECS_ALL[qt]
        Q_orig, raw_orig = quantize_expert_bank_batched_ggml(
            W_gate, H_in, qt, cdq_passes=1, expert_chunk=2, return_packed=True
        )
        Q_from_perm, raw_from_perm = quantize_expert_bank_batched_ggml(
            W_gate_perm, H_in, qt, cdq_passes=1, expert_chunk=2, return_packed=True
        )
        assert raw_orig is not None and raw_from_perm is not None
        Q_orig_permuted = Q_orig[e_idx, perm, :].contiguous()
        raw_orig_permuted = np.ascontiguousarray(
            raw_orig.reshape(E, d_ff, d_model // 256, bbytes)[e_np, perm_np]
        ).reshape(-1)

        q_diff = float((Q_from_perm - Q_orig_permuted).abs().max().item())
        assert q_diff == 0.0, f"WNormSort row-perm equivalence broken on qtype={qt}: max_abs_diff={q_diff}"
        assert np.array_equal(raw_from_perm, raw_orig_permuted), (
            f"WNormSort packed-byte row-perm equivalence broken on qtype={qt}"
        )

    # (c) Analytic-diagonal Arm 1 control (`diagonal_only=True`) exact GGML roundtrip
    h_in_diag = H_in.diagonal(dim1=-2, dim2=-1)
    Q_diag, raw_diag = quantize_expert_bank_batched_ggml(
        W_gate, h_in_diag, TYPE_IQ2_XXS, cdq_passes=0, diagonal_only=True, return_packed=True
    )
    assert raw_diag is not None
    _, bbytes_xxs = BLOCK_SPECS_ALL[TYPE_IQ2_XXS]
    Q_diag_deq = dequantize_blocks_torch(
        raw_diag.reshape(-1, bbytes_xxs), TYPE_IQ2_XXS, device=torch.device("cpu"), out_dtype=torch.float32
    ).reshape(E, d_ff, d_model)
    assert float((Q_diag_deq - Q_diag).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 11. End-to-End Synthetic Canary: Arm 1 Analytic-Diagonal Control, K2 (m=1 & m=4),
#     Packed Patches, Deduped nxt_ids, Res-Post D_hc CV^2 & Sequence Count Logging
# ---------------------------------------------------------------------------


def _make_synthetic_4l_engine(seed: int = 202611) -> Qwen4ForwardEngine:
    gen = torch.Generator().manual_seed(seed)
    d_m = 256
    d_ff = 256
    E = 8
    top_k = 2
    hc = 4
    low = 32
    n_h = 4
    n_kv = 2
    hd = 64
    rdim = 16
    n_kh = 4
    n_vh = 8
    d_st = 32
    val_dim = n_vh * d_st
    conv_dim = 2 * n_kh * d_st + val_dim
    V = 64

    cfg = Qwen4Config(
        n_layer=4,
        d_model=d_m,
        vocab_size=V,
        hc_count=hc,
        hc_lowrank=low,
        n_expert=E,
        top_k=top_k,
        d_ff_exp=d_ff,
        d_ff_shexp=d_ff,
        n_head=n_h,
        n_head_kv=n_kv,
        head_dim=hd,
        rope_dim=rdim,
        full_attn_interval=4,
        is_recr=(True, True, True, False),
        ssm_conv_kernel=4,
        ssm_d_inner=val_dim,
        ssm_d_state=d_st,
        ssm_n_k_heads=n_kh,
        ssm_n_v_heads=n_vh,
        ple_layers=(),
    )

    layers: List[Qwen4LayerWeights] = []
    for il in range(cfg.n_layer):
        is_recr = cfg.is_recr[il]
        lw = Qwen4LayerWeights(
            layer_idx=il,
            is_recr=is_recr,
            hc_attn_norm=torch.ones(hc, d_m) + 0.1 * torch.randn(hc, d_m, generator=gen),
            hc_attn_down_inject=torch.randn(low + hc, hc * d_m, generator=gen) * 0.05,
            hc_attn_up=torch.randn(hc * d_m, low, generator=gen) * 0.05,
            hc_ffn_norm=torch.ones(hc, d_m) + 0.1 * torch.randn(hc, d_m, generator=gen),
            hc_ffn_down_inject=torch.randn(low + hc, hc * d_m, generator=gen) * 0.05,
            hc_ffn_up=torch.randn(hc * d_m, low, generator=gen) * 0.05,
            ffn_gate_inp=torch.randn(E, d_m, generator=gen) * 0.15,
            ffn_gate_exps=torch.randn(E, d_ff, d_m, generator=gen) * 0.06,
            ffn_up_exps=torch.randn(E, d_ff, d_m, generator=gen) * 0.06,
            ffn_down_exps=torch.randn(E, d_m, d_ff, generator=gen) * 0.06,
            ffn_gate_inp_shexp=torch.randn(d_m, generator=gen) * 0.1,
            ffn_gate_shexp=torch.randn(d_ff, d_m, generator=gen) * 0.05,
            ffn_up_shexp=torch.randn(d_ff, d_m, generator=gen) * 0.05,
            ffn_down_shexp=torch.randn(d_m, d_ff, generator=gen) * 0.05,
        )
        if is_recr:
            lw.attn_qkv_gate = torch.randn(conv_dim + val_dim, d_m, generator=gen) * 0.06
            lw.ssm_beta_alpha = torch.randn(2 * n_vh, d_m, generator=gen) * 0.06
            lw.ssm_conv1d = torch.randn(conv_dim, 1, 4, generator=gen) * 0.2
            lw.ssm_dt_bias = torch.randn(n_vh, generator=gen) * 0.1
            lw.ssm_a = -torch.rand(n_vh, generator=gen) - 0.2
            lw.ssm_norm = torch.ones(d_st) + 0.1 * torch.randn(d_st, generator=gen)
            lw.ssm_out = torch.randn(d_m, val_dim, generator=gen) * 0.06
        else:
            lw.attn_q = torch.randn(n_h * 2 * hd, d_m, generator=gen) * 0.06
            lw.attn_k = torch.randn(n_kv * hd, d_m, generator=gen) * 0.06
            lw.attn_v = torch.randn(n_kv * hd, d_m, generator=gen) * 0.06
            lw.attn_output = torch.randn(d_m, n_h * hd, generator=gen) * 0.06
            lw.attn_q_norm = torch.ones(hd)
            lw.attn_k_norm = torch.ones(hd)
        layers.append(lw)

    weights = Qwen4ModelWeights(
        cfg=cfg,
        token_embd=torch.randn(V, d_m, generator=gen) * 0.2,
        output=torch.randn(V, d_m, generator=gen) * 0.1,
        output_hc_norm=torch.ones(hc, d_m),
        output_hc_down=torch.randn(low, hc * d_m, generator=gen) * 0.05,
        output_hc_up=torch.randn(hc * d_m, low, generator=gen) * 0.05,
        layers=layers,
    )
    return Qwen4ForwardEngine(weights, device=torch.device("cpu"))


def test_canary_arm1_diag_control_k2_m1_m4_and_p2_invariants(tmp_path: Path) -> None:
    engine = _make_synthetic_4l_engine(seed=202611)
    gen = torch.Generator().manual_seed(999)
    # 8 cal seqs + 10 disjoint holdout seqs (2 per canonical domain), length 16
    cal_ids = torch.randint(0, 32, (8, 16), generator=gen, dtype=torch.long)
    holdout_ids = torch.randint(32, 64, (10, 16), generator=gen, dtype=torch.long)
    val_dom = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=torch.long)
    cal_pt = tmp_path / "synth_cal.pt"
    torch.save(
        {
            "cal_ids": cal_ids,
            "val_ids": holdout_ids,
            "val_dom": val_dom,
            "domains": list(CANONICAL_DOMAINS),
        },
        cal_pt,
    )
    out_json = tmp_path / "canary_receipt.json"

    summary = run_e26_canary(
        bf16_shards=[],
        cal_pt=cal_pt,
        out_json=out_json,
        canary_layers=(0, 2),
        cdq_passes=1,
        holdout_count=10,
        device=torch.device("cpu"),
        engine_override=engine,
    )

    assert out_json.exists()
    receipt = json.loads(out_json.read_text(encoding="utf-8"))
    assert receipt["status"] == "COMPLETED"
    assert receipt["batch_size"] == 4
    assert receipt["eval_batch_size"] == 4
    assert receipt["C1"]["n_swiglu_seqs"] == 10
    assert receipt["C1"]["n_wdown_ood_seqs"] == 10
    assert receipt["C2"]["n_swiglu_seqs"] == 10
    assert receipt["C2"]["n_wdown_ood_seqs"] == 10

    # Verify Arm 1 analytic-diagonal control + Arm 2..5 reports exist on both layers
    for il_str in ("0", "2"):
        lr = receipt["C2"]["layers"][il_str]
        for arm_key in (
            "arm0_unsloth",
            "arm1_diag_imatrix",
            "arm2_eb_schur_cdq",
            "arm3_eb_schur_d512",
            "arm4_eb_schur_d512_wnormsort",
            "arm5_row_coupled_sweep",
        ):
            assert arm_key in lr, f"Missing {arm_key} on layer {il_str}"
        assert lr["arm1_diag_imatrix"]["n_swiglu_seqs"] == 10
        assert lr["arm1_diag_imatrix"]["n_wdown_ood_seqs"] == 10
        assert "ood_mse_ratio_vs_arm1_diag" in lr["arm4_eb_schur_d512_wnormsort"]
        assert "ood_mse_ratio_vs_arm0_unsloth" in lr["arm4_eb_schur_d512_wnormsort"]

    # Verify Arm 5 homotopy_fracs policy & deduplication on blk.2 (where m=1 and m=4 share nxt_ids=[3])
    sw0 = receipt["C2"]["layers"]["0"]["arm5_row_coupled_sweep"]
    assert sw0["m1_lam1"]["homotopy_fracs"] == [1.0]
    assert sw0["m1_lam2"]["homotopy_fracs"] == [0.5, 1.0]
    assert sw0["m4_lam0.5"]["homotopy_fracs"] == [1.0]
    assert sw0["m4_lam4"]["homotopy_fracs"] == [0.5, 1.0]
    sw2 = receipt["C2"]["layers"]["2"]["arm5_row_coupled_sweep"]
    assert sw2["m4_lam1"].get("deduplicated_nxt_ids") == [3]
    assert sw2["m4_lam2"].get("deduplicated_nxt_ids") == [3]

    # Verify 40L KL eval includes Arm 1 (`diag_imatrix_6L`) AND BOTH `nagi_moe_rc_m1_6L` and `nagi_moe_rc_m4_6L`!
    ev40 = receipt["C2"]["eval_40l"]
    for req_arm in (
        "unsloth_ud35_6L",
        "diag_imatrix_6L",
        "nagi_moe_core_6L",
        "nagi_moe_rc_m1_6L",
        "nagi_moe_rc_m4_6L",
        "nagi_moe_rc_6L",
    ):
        assert req_arm in ev40, f"Missing 40L eval arm: {req_arm}"
        assert math.isfinite(ev40[req_arm]["overall_kl"])

    # Verify K2 evaluated BOTH m=1 and m=4 fairly
    k2_cands = receipt["C2"]["k2_candidates"]
    assert "nagi_moe_rc_m1_6L" in k2_cands
    assert "nagi_moe_rc_m4_6L" in k2_cands
    assert "K1_PASS_vs_arm1_diag" in receipt["kill_gates"]
    assert "K1_PASS_vs_arm0_unsloth" in receipt["kill_gates"]
    assert "overall_kl_ratio_vs_arm1_diag" in receipt["C2"]["k4_details"]

    # Verify K3 D_hc_cv_sq was computed on `res_post` (after next-layer mixer, NOT pre-mixer!)
    k3_rep = measure_k3_hc_jacobian_capture(
        engine, holdout_ids, None, canary_layers=(0,), gamma_effs={}, n_vjp=4, max_seq_len=16, n_probe_pos=4
    )
    reported_cv_sq = k3_rep["per_layer"]["0"]["D_hc_cv_sq"]
    # Independently recompute D_hc_cv_sq on true `res_post` for layer 0 -> layer 1
    probe = holdout_ids[:2, :16]
    with torch.no_grad():
        x0 = F.embedding(probe, engine.w.token_embd)
        res_hc = x0.unsqueeze(2).expand(2, 16, 4, 256).clone()
        res_hc, aux0 = engine.forward_layer(res_hc, 0, return_layer_aux=True)
        assert aux0 is not None
        nxt_l = engine.w.layers[1]
        c_a, inj_a, _ = engine.hc_mix(
            res_hc, nxt_l.hc_attn_norm, w_down_inject=nxt_l.hc_attn_down_inject, w_up=nxt_l.hc_attn_up
        )
        assert inj_a is not None
        a_out = engine.forward_linear_attn(c_a, nxt_l)
        res_post = engine.hc_combine(res_hc, a_out, inj_a)
        _, _, eff_post = engine.hc_mix(
            res_post, nxt_l.hc_ffn_norm, w_down_inject=nxt_l.hc_ffn_down_inject, w_up=nxt_l.hc_ffn_up,
            return_effective_gain=True,
        )
        _, _, eff_pre = engine.hc_mix(
            res_hc, nxt_l.hc_ffn_norm, w_down_inject=nxt_l.hc_ffn_down_inject, w_up=nxt_l.hc_ffn_up,
            return_effective_gain=True,
        )
        assert eff_post is not None and eff_pre is not None
        w_inj = (2.0 * torch.sigmoid(aux0["ffn_inject"].float())).unsqueeze(-1)
        d_post = (w_inj * eff_post).mean(dim=2)
        d_pre = (w_inj * eff_pre).mean(dim=2)
        cv_post = float((d_post.var(dim=(0, 1)) / d_post.mean(dim=(0, 1)).square().clamp_min(1e-12)).mean().item())
        cv_pre = float((d_pre.var(dim=(0, 1)) / d_pre.mean(dim=(0, 1)).square().clamp_min(1e-12)).mean().item())
    assert abs(reported_cv_sq - cv_post) < 1e-5, f"D_hc_cv_sq mismatch vs res_post: {reported_cv_sq} vs {cv_post}"
    assert abs(cv_post - cv_pre) > 1e-4, "Test should distinguish res_post from pre-mixer res_after_ffn"
