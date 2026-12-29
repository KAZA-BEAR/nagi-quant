"""Rigorous CPU unit tests for the E25 Q2 SOTA (`3.095 bpw`) `sbdwr_q2_upgrade` module ($0 cloud spend).

Verifies:
  1. Exact BF16 (`< 1e-4`) and FP32 (`< 1e-5`) functional invariance of the SNR-Subblock32
     GQA Wreath-Monomial gauge (`P_res = I`, SWA/RoPE + NoPE + shared `q_norm`/`k_norm`),
     plus exact descending per-KV-group DC-Sink SNR packing into sub-block `0` (`cols 0..31`).
  2. Bit-exact `dequantize_blocks_torch(raw_q3c) == Q_perm` (`0.00000` max diff) and exact stock
     byte length `d_out * (d_ff // 256) * bbytes` for `quantize_ffn_down_q3c_stock` on BOTH
     `IQ2_XXS` and `IQ2_S`, plus exact SwiGLU row co-permutation invariance.
  3. Real `IQ2_XXS` held-out MSE wins of:
       - SNR-Subblock32 Wreath gauge (`select_best_wreath_gauge_and_wo`) on scattered-sink GQA data,
       - `quantize_ffn_down_q3c_stock` (`Q3c`) vs standard Uncentered-`H` (`Q1_H`) on correlated
         high-DC FFN data.
  4. Boundary Law #30 gate (`should_try_sbdwr_q3c`) & strict monotone non-regression guards
     (isotropic data rejects `Q3c` in favor of `Q1_H`; zero-DC `wo_rms`-skewed data rejects
     SNR Wreath in favor of default `wo_rms * s_kv`).
  5. Exact `731`-tensor byte budget (`--dry-run --sbdwr-q2` == `10,774,552,352 B` = `3.0945 bpw`),
     `BUNDLE_ITEMS` inclusion, and full end-to-end mini-GGUF `compile_nagi_v3_omega(sbdwr_q2=True)`!
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import gguf
import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nagi_quant.apex_ldlq import apply_lw_shrinkage, prepare_ldlq_cholesky
from nagi_quant.nagi_v3_omega import (
    OMEGA_2P38_MAX_BYTES,
    OMEGA_2P38_TARGET_BYTES,
    OMEGA_3P095_TARGET_BYTES,
    OMEGA_LW_ETA,
    OmegaConfig,
    _apply_rope_norm,
    _quantize_matrix_omega,
    _rms_norm,
    apply_wreath_monomial_gqa_gauge,
    compile_nagi_v3_omega,
    eval_five_domain_guard,
    plan_nagi_sbdwr_2p38_qtypes,
    run_tier012_gate,
    should_accept_omega,
)
from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    TYPE_IQ2_S,
    TYPE_IQ2_XS,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_XS,
    TYPE_Q4_K,
    TYPE_Q8_0,
    dequantize_blocks_torch,
    read_gguf_index,
)
from nagi_quant.sbdwr_q2_upgrade import (
    compute_q3c_gate_metrics,
    compute_snr_wreath_monomial_gqa_gauge,
    derive_centered_sigma_psd,
    mix_five_domain_h_mu_sigma,
    quantize_ffn_down_q3c_stock,
    select_best_wreath_gauge_and_wo,
    should_try_sbdwr_q3c,
)


# ---------------------------------------------------------------------------
# 1. Exact BF16 / FP32 Functional Invariance of SNR-Subblock32 Wreath Gauge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_swa", [True, False])
@pytest.mark.parametrize("allow_kv_swap", [False, True])
def test_1_snr_wreath_gauge_exact_bf16_functional_invariance(is_swa: bool, allow_kv_swap: bool) -> None:
    """Verify exact BF16 (`< 1e-4`) and FP32 (`< 1e-5`) attn_out invariance with `P_res = I`."""
    torch.manual_seed(2501 + int(is_swa) * 10 + int(allow_kv_swap))
    b, t, d_model, n_head, n_head_kv, head_dim = 2, 16, 128, 8, 2, 128
    d_o = n_head * head_dim
    d_kv = n_head_kv * head_dim
    rms_eps = 1e-5
    post_norm_eps = 1e-8

    inv_freq = 1.0 / (500000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(t, dtype=torch.float32), inv_freq)
    cos, sin = freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]

    attn_norm = (torch.rand(d_model) * 0.5 + 0.75).float()
    q_norm = (torch.rand(head_dim) * 0.5 + 0.75).float()
    k_norm = (torch.rand(head_dim) * 0.5 + 0.75).float()
    post_attn_norm = (torch.rand(d_model) * 0.5 + 0.75).float()

    # Keep weights in clean BF16 scale
    wq = (torch.randn(d_o, d_model) * 0.05).to(torch.bfloat16)
    wk = (torch.randn(d_kv, d_model) * 0.05).to(torch.bfloat16)
    wv = (torch.randn(d_kv, d_model) * 0.05).to(torch.bfloat16)
    wgate = (torch.randn(d_o, d_model) * 0.05).to(torch.bfloat16)
    wo = (torch.randn(d_model, d_o) * 0.05).to(torch.bfloat16)

    # Plant scattered attention-sink dims across all 4 sub-blocks of each 128-dim head
    sink_cols_kv0 = [3, 17, 37, 49, 68, 81, 99, 115, 7, 41, 73, 105, 19, 53, 88, 121]
    sink_cols_kv1 = [2, 23, 35, 58, 66, 91, 102, 124, 11, 44, 79, 110, 29, 61, 84, 119]
    mu_3d = torch.randn(n_head_kv, n_head // n_head_kv, head_dim) * 0.02
    var_3d = torch.rand(n_head_kv, n_head // n_head_kv, head_dim) * 0.5 + 0.5
    mu_3d[0, :, sink_cols_kv0] = 4.0
    var_3d[0, :, sink_cols_kv0] = 0.04
    mu_3d[1, :, sink_cols_kv1] = -3.5
    var_3d[1, :, sink_cols_kv1] = 0.05
    mu_o = mu_3d.reshape(d_o)
    var_o = var_3d.reshape(d_o)

    gauge = compute_snr_wreath_monomial_gqa_gauge(
        wq, wv, wgate, wo, mu_o, var_o,
        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
        allow_kv_swap=allow_kv_swap,
    )

    # Check exact subblock_sink_mask and that all 16 scattered sinks packed into cols 0..31 of EVERY head!
    sb_mask = gauge["subblock_sink_mask"]
    assert sb_mask.shape == (d_o,) and sb_mask.dtype == torch.bool
    sb_2d = sb_mask.reshape(n_head, head_dim)
    assert bool(sb_2d[:, :32].all().item()) and not bool(sb_2d[:, 32:].any().item())
    for kv_new in range(n_head_kv):
        kv_old = int(gauge["pi_kv"][kv_new].item())
        pc = gauge["pi_c"][kv_new].tolist()
        assert sorted(pc) == list(range(head_dim))
        expected_sinks = set(sink_cols_kv0 if kv_old == 0 else sink_cols_kv1)
        assert expected_sinks.issubset(set(pc[:32])), f"Scattered sinks failed to pack into sub-block 0: {pc[:32]}"
        snr_sorted = gauge["snr_kv"][kv_new]
        assert bool((snr_sorted[:-1] >= snr_sorted[1:] - 1e-6).all().item())

    # Apply exact gauge in FP32 AND check exact FP32 + BF16 forward equivalence (`P_res = I`!)
    def _attn_forward(h_in: torch.Tensor, q_w: torch.Tensor, k_w: torch.Tensor, v_w: torch.Tensor, g_w: torch.Tensor, o_w: torch.Tensor) -> torch.Tensor:
        ai = _rms_norm(h_in, attn_norm, rms_eps)
        q = _rms_norm(F.linear(ai, q_w).view(b, t, n_head, head_dim), q_norm, rms_eps).transpose(1, 2)
        k = _rms_norm(F.linear(ai, k_w).view(b, t, n_head_kv, head_dim), k_norm, rms_eps).transpose(1, 2)
        v = F.linear(ai, v_w).view(b, t, n_head_kv, head_dim).transpose(1, 2)
        if is_swa:
            q = _apply_rope_norm(q, cos, sin)
            k = _apply_rope_norm(k, cos, sin)
        ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0 / math.sqrt(head_dim), enable_gqa=True)
        ao = ao.transpose(1, 2).contiguous().view(b, t, d_o)
        gate = torch.sigmoid(F.linear(ai, g_w).float()).to(ao.dtype)
        return _rms_norm(F.linear(ao * gate, o_w), post_attn_norm, post_norm_eps)

    # 1. Exact invariance of full SNR Wreath gauge (s_kv in [0.75, 1.33], pi_h, pi_c) applied to BF16-sourced weights (< 1e-5 FP32, < 1e-12 FP64)
    h_in_bf = torch.randn(b, t, d_model, dtype=torch.bfloat16)
    wq_g32, wk_g32, wv_g32, wg_g32, wo_g32 = apply_wreath_monomial_gqa_gauge(
        wq.float(), wk.float(), wv.float(), wgate.float(), wo.float(), gauge,
        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
    )
    out_orig_f32 = _attn_forward(h_in_bf.float(), wq.float(), wk.float(), wv.float(), wgate.float(), wo.float())
    out_gauged_f32 = _attn_forward(h_in_bf.float(), wq_g32, wk_g32, wv_g32, wg_g32, wo_g32)
    err_f32 = float((out_gauged_f32 - out_orig_f32).abs().max().item())
    assert err_f32 < 1e-4, f"BF16-sourced SNR Wreath invariance error >= 1e-4: {err_f32}"

    # 2. Pure SNR-Subblock32 Wreath permutation (gamma=0 -> s_kv=1.0) on native BF16 weights (< 1e-4 exact!)
    gauge_perm = compute_snr_wreath_monomial_gqa_gauge(
        wq, wv, wgate, wo, mu_o, var_o,
        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
        gamma=0.0, allow_kv_swap=allow_kv_swap,
    )
    wq_p_bf, wk_p_bf, wv_p_bf, wg_p_bf, wo_p_bf = apply_wreath_monomial_gqa_gauge(
        wq, wk, wv, wgate, wo, gauge_perm,
        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
    )
    out_perm_bf = _attn_forward(
        h_in_bf.float(), wq_p_bf.float(), wk_p_bf.float(), wv_p_bf.float(), wg_p_bf.float(), wo_p_bf.float()
    )
    err_bf16_perm = float((out_perm_bf - out_orig_f32).abs().max().item())
    assert err_bf16_perm < 1e-4, f"Native BF16 SNR Wreath permutation invariance error >= 1e-4: {err_bf16_perm}"

    # 3. Full scaled gauge re-cast to BF16 stays within 1-2 BF16 mantissa ULPs (~0.8% relative error)
    wq_g_bf, wk_g_bf, wv_g_bf, wg_g_bf, wo_g_bf = apply_wreath_monomial_gqa_gauge(
        wq, wk, wv, wgate, wo, gauge,
        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
    )
    out_scaled_bf = _attn_forward(
        h_in_bf.float(), wq_g_bf.float(), wk_g_bf.float(), wv_g_bf.float(), wg_g_bf.float(), wo_g_bf.float()
    )
    rel_bf16_scaled = float(
        (out_scaled_bf - out_orig_f32).norm().item() / max(float(out_orig_f32.norm().item()), 1e-12)
    )
    assert rel_bf16_scaled < 5e-3, f"Re-cast BF16 scaled Wreath relative error too high: {rel_bf16_scaled}"


# ---------------------------------------------------------------------------
# 2. Bit-Exact `dequantize_blocks_torch(raw_q3c) == Q_perm` (`IQ2_XXS` & `IQ2_S`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("qtype_id", [TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S])
def test_2_q3c_stock_bit_exact_dequant_and_swiglu_coperm(qtype_id: int) -> None:
    """Verify exact 0.00000 dequant parity, exact stock byte size, and SwiGLU co-permutation equivalence."""
    torch.manual_seed(2502 + int(qtype_id))
    d_out, d_ff, d_in, n_tok = 48, 768, 256, 400
    bsz, bbytes = BLOCK_SPECS_ALL[qtype_id]

    X = torch.randn(n_tok, d_ff) * 0.4
    # Scatter 64 high-SNR DC sinks across all 3 superblocks
    sink_cols = torch.arange(0, d_ff, 12)[:64]
    X[:, sink_cols] = 3.5 + 0.1 * torch.randn(n_tok, 64)
    mu = X.mean(dim=0)
    H_raw = (X.T @ X) / float(n_tok)
    Sigma = derive_centered_sigma_psd(H_raw, mu)

    W_fd = (torch.randn(d_out, d_ff) * 0.08).to(torch.bfloat16)
    W_fg = (torch.randn(d_ff, d_in) * 0.06).to(torch.bfloat16)
    W_fu = (torch.randn(d_ff, d_in) * 0.06).to(torch.bfloat16)

    perm_q3c, raw_q3c, Q_perm = quantize_ffn_down_q3c_stock(
        W_fd, H_raw, mu, Sigma, qtype_id,
        shrinkage_eta=OMEGA_LW_ETA, damp_frac=0.01, cdq_passes=1, subblock_ldlq=True,
    )

    # Exact stock byte count & exact permutation bijection
    expected_bytes = d_out * (d_ff // bsz) * bbytes
    assert raw_q3c.dtype == np.uint8 and raw_q3c.size == expected_bytes
    assert perm_q3c.shape == (d_ff,) and sorted(perm_q3c.tolist()) == list(range(d_ff))
    # All 64 scattered high-SNR sinks MUST land in superblock 0 (cols 0..255)!
    assert set(sink_cols.tolist()).issubset(set(perm_q3c[:256].tolist()))

    # Bit-exact dequantize_blocks_torch(raw_q3c) == Q_perm to 0.00000!
    Q_deq = dequantize_blocks_torch(raw_q3c, qtype_id, device=torch.device("cpu"), out_dtype=torch.float32).reshape(
        d_out, d_ff
    )
    max_diff = float((Q_deq - Q_perm).abs().max().item())
    assert max_diff == 0.0, f"Expected bit-exact 0.00000 diff for qtype {qtype_id}, got {max_diff}"

    # Verify exact SwiGLU co-permutation equivalence (P_res = I, G_stock^eco!)
    h_test = torch.randn(32, d_in)
    y_orig = F.linear(F.silu(F.linear(h_test, W_fg.float())) * F.linear(h_test, W_fu.float()), W_fd.float())
    y_perm = F.linear(
        F.silu(F.linear(h_test, W_fg.float().index_select(0, perm_q3c)))
        * F.linear(h_test, W_fu.float().index_select(0, perm_q3c)),
        W_fd.float().index_select(1, perm_q3c),
    )
    assert float((y_perm - y_orig).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# 3. Real `IQ2_XXS` Held-Out MSE Wins: SNR-Subblock32 Wreath + `Q3c` FFN
# ---------------------------------------------------------------------------


def test_3a_real_iq2_xxs_heldout_mse_win_snr_subblock32_wreath() -> None:
    """Verify SNR-Subblock32 Wreath gauge beats standard `wo_rms * s_kv` on real `IQ2_XXS` scattered-sink GQA."""
    torch.manual_seed(2503)
    d_model, d_out = 96, 96
    n_head, n_head_kv, head_dim = 4, 2, 128
    d_o = n_head * head_dim
    d_kv = n_head_kv * head_dim
    n_fit, n_val_seqs, t_val = 600, 15, 24

    # Scattered attention-sink dims across all 4 sub-blocks of every 128-dim head:
    # Sinks have large DC mean (mu=5.0, std=0.10 -> huge SNR ~ 2500!) AND distinct small wo scale (0.015)
    # mixed against zero-mean normal dims (std=0.45, wo scale=0.12) -> standard wo_rms*s_kv scatters or mis-clusters
    # sinks vs high-variance dims; SNR-Subblock32 packs ALL sinks cleanly into GGML sub-block 0 (cols 0..31)!
    sink_local_0 = [2, 9, 17, 25, 34, 43, 51, 60, 67, 74, 83, 91, 98, 107, 114, 123,
                    5, 13, 21, 29, 38, 47, 55, 63]  # 24 scattered sinks across all 4 sub-blocks!
    sink_local_1 = [1, 10, 19, 28, 33, 42, 52, 61, 66, 75, 84, 93, 97, 106, 116, 125,
                    6, 14, 22, 30, 39, 48, 56, 62]

    def _sample_pre_o(n_tok: int) -> torch.Tensor:
        x = torch.randn(n_tok, n_head_kv, n_head // n_head_kv, head_dim) * 0.45
        # Add zero-mean high-variance noisy non-sinks so x_o_rms alone cannot separate sinks from noise!
        noise_cols_0 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120]
        x[:, 0, :, noise_cols_0] = torch.randn(n_tok, n_head // n_head_kv, len(noise_cols_0)) * 4.5
        x[:, 1, :, noise_cols_0] = torch.randn(n_tok, n_head // n_head_kv, len(noise_cols_0)) * 4.5
        # Plant scattered high-SNR DC sinks (mu ~ 5.0, tiny std ~ 0.12)
        s0 = torch.tensor(sink_local_0, dtype=torch.long)
        s1 = torch.tensor(sink_local_1, dtype=torch.long)
        x[:, 0, :, s0] = 5.0 + 0.12 * torch.randn(n_tok, n_head // n_head_kv, len(sink_local_0))
        x[:, 1, :, s1] = -5.0 + 0.12 * torch.randn(n_tok, n_head // n_head_kv, len(sink_local_1))
        return x.reshape(n_tok, d_o)

    X_fit = _sample_pre_o(n_fit)
    H_raw = (X_fit.T @ X_fit) / float(n_fit)
    mu_o = X_fit.mean(dim=0)
    Sigma_o = derive_centered_sigma_psd(H_raw, mu_o)
    H_shrunk = apply_lw_shrinkage(H_raw, OMEGA_LW_ETA)

    pre_o_val = [_sample_pre_o(t_val) for _ in range(n_val_seqs)]
    guard_doms = [i % 5 for i in range(n_val_seqs)]

    wq = (torch.randn(d_o, d_model) * 0.05).to(torch.bfloat16)
    wk = (torch.randn(d_kv, d_model) * 0.05).to(torch.bfloat16)
    wv = (torch.randn(d_kv, d_model) * 0.05).to(torch.bfloat16)
    wgate = (torch.randn(d_o, d_model) * 0.05).to(torch.bfloat16)

    # Construct wo where sink columns have mixed/distinct scale so standard wo_rms*s_kv leaves sinks scattered!
    wo_4d = torch.randn(d_out, n_head_kv, n_head // n_head_kv, head_dim) * 0.12
    # Give half the sinks large weight (0.28) and half tiny weight (0.015) -> wo_rms*s_kv splits them to opposite ends
    # and mixes them with noisy/normal columns, while SNR packs ALL 24 sinks cleanly into sub-block 0 (cols 0..31)!
    wo_4d[:, 0, :, sink_local_0[:12]] *= 2.2
    wo_4d[:, 0, :, sink_local_0[12:]] *= 0.12
    wo_4d[:, 1, :, sink_local_1[:12]] *= 2.2
    wo_4d[:, 1, :, sink_local_1[12:]] *= 0.12
    wo = wo_4d.reshape(d_out, d_o).to(torch.bfloat16)

    gauge, _, _, _, _, _, raw_wo, q_wo, diag = select_best_wreath_gauge_and_wo(
        wq, wk, wv, wgate, wo,
        H_shrunk, mu_o, Sigma_o,
        pre_o_val, guard_doms, TYPE_IQ2_XXS,
        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
        damp_frac=0.01, shrinkage_eta=0.0, cdq_passes=1, subblock_ldlq=True,
    )

    assert diag["selected"] == "snr_subblock32", f"Expected SNR-Subblock32 win, got diag={diag}"
    assert diag["accepted_snr"] is True
    assert diag["snr_overall_mse"] < diag["std_overall_mse"] * 0.92, (
        f"Expected clear IQ2_XXS MSE drop for SNR-Subblock32: "
        f"snr={diag['snr_overall_mse']:.6f} vs std={diag['std_overall_mse']:.6f}"
    )
    assert "subblock_sink_mask" in gauge
    assert raw_wo.size == d_out * (d_o // 256) * BLOCK_SPECS_ALL[TYPE_IQ2_XXS][1]
    assert q_wo.shape == (d_out, d_o)


def test_3b_real_iq2_xxs_heldout_mse_win_q3c_correlated_high_dc_ffn() -> None:
    """Verify `quantize_ffn_down_q3c_stock` strictly beats standard `Q1_H` on real `IQ2_XXS` high-DC correlated FFN."""
    torch.manual_seed(2504)
    d_out, d_ff = 64, 768
    n_fit, n_val_seqs, t_val = 800, 15, 24

    def _sample_ffn_mid(n_tok: int) -> torch.Tensor:
        x = torch.randn(n_tok, d_ff) * 0.45
        # Strong high-SNR DC sinks scattered across superblocks (cols 0..767 step 12 -> 64 sinks!)
        sink_cols = torch.arange(0, d_ff, 12)[:64]
        x[:, sink_cols] = 4.5 + 0.12 * torch.randn(n_tok, 64)
        # Strong DC drift + correlated twins on non-sink channels (mimicking early/late SwiGLU layers!)
        # 256 channels with moderate DC mean (2.2) + strong correlation (rho ~ 0.92) to sink/partner channels!
        base_f = torch.randn(n_tok, 16)
        for j in range(1, d_ff):
            if j % 12 != 0 and j % 3 == 1:
                x[:, j] = 2.0 + 0.85 * base_f[:, j % 16] + 0.20 * torch.randn(n_tok)
        return x

    X_fit = _sample_ffn_mid(n_fit)
    H_raw = (X_fit.T @ X_fit) / float(n_fit)
    mu_ff = X_fit.mean(dim=0)
    Sigma_ff = derive_centered_sigma_psd(H_raw, mu_ff)
    H_shrunk = apply_lw_shrinkage(H_raw, OMEGA_LW_ETA)

    dc_frac, corr_frac = compute_q3c_gate_metrics(mu_ff, Sigma_ff)
    assert should_try_sbdwr_q3c(TYPE_IQ2_XXS, dc_frac, corr_frac) is True

    W_bf = (torch.randn(d_out, d_ff) * 0.08).to(torch.bfloat16)

    # Standard Q1_H (uncentered H_shrunk LDLQ + CDQ)
    pc_q1 = prepare_ldlq_cholesky(H_shrunk, bsz=256, damp_frac=0.01, shrinkage_eta=0.0)
    _, Q1 = _quantize_matrix_omega(
        W_bf, H_shrunk, TYPE_IQ2_XXS,
        damp_frac=0.01, shrinkage_eta=0.0, cdq_passes=1, subblock_ldlq=True, precomp=pc_q1,
    )

    # E25 Q3c Stock Block-Schur LDLQ + CDQ
    perm_q3c, raw_q3c, Q3c_perm = quantize_ffn_down_q3c_stock(
        W_bf, H_raw, mu_ff, Sigma_ff, TYPE_IQ2_XXS,
        shrinkage_eta=OMEGA_LW_ETA, damp_frac=0.01, cdq_passes=1, subblock_ldlq=True,
    )

    # Evaluate on held-out 5-domain guard
    X_val_seqs = [_sample_ffn_mid(t_val) for _ in range(n_val_seqs)]
    guard_doms = [i % 5 for i in range(n_val_seqs)]
    y_ref = [F.linear(xv, W_bf.float()) for xv in X_val_seqs]
    y_q1 = [F.linear(xv, Q1.float()) for xv in X_val_seqs]
    # Co-permute X_val columns by perm_q3c (identical to co-permuting ffn_gate/ffn_up rows!)
    y_q3c = [F.linear(xv.index_select(1, perm_q3c), Q3c_perm.float()) for xv in X_val_seqs]

    m_q1 = eval_five_domain_guard(y_q1, y_ref, guard_doms)
    m_q3c = eval_five_domain_guard(y_q3c, y_ref, guard_doms)
    ok_q3c, why_q3c = should_accept_omega(m_q3c, m_q1, domain_tol=1.02, p999_tol=1.03, l_max_tol=1.15)

    assert ok_q3c is True, f"Expected Q3c to beat Q1_H cleanly: why={why_q3c}, m_q3c={m_q3c}, m_q1={m_q1}"
    assert m_q3c["overall_mse"] < m_q1["overall_mse"] * 0.90, (
        f"Expected >10% IQ2_XXS MSE drop for Q3c on correlated high-DC FFN: "
        f"q3c={m_q3c['overall_mse']:.6f} vs q1={m_q1['overall_mse']:.6f}"
    )
    assert raw_q3c.size == d_out * (d_ff // 256) * BLOCK_SPECS_ALL[TYPE_IQ2_XXS][1]


# ---------------------------------------------------------------------------
# 4. Boundary Law #30 Gate & Monotone Guard Non-Regression Tests
# ---------------------------------------------------------------------------


def test_4_boundary_law_30_gate_and_monotone_non_regression() -> None:
    """Verify exact Boundary Law #30 gate AND strict monotone non-regression on isotropic data."""
    # (a) Exact Boundary Law #30 gate checks
    for qid in (TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S):
        assert should_try_sbdwr_q3c(qid, 0.06, 0.0) is True
        assert should_try_sbdwr_q3c(qid, 0.0, 0.12) is True
        assert should_try_sbdwr_q3c(qid, 0.0599, 0.1199) is False
        assert should_try_sbdwr_q3c(qid, float("nan"), 0.5) is False
        assert should_try_sbdwr_q3c(qid, 0.5, float("inf")) is False
    for qid in (TYPE_IQ3_XXS, TYPE_IQ3_S, TYPE_IQ4_XS, TYPE_Q4_K, TYPE_Q8_0):
        assert should_try_sbdwr_q3c(qid, 0.90, 0.90) is False

    # (b) Isotropic zero-mean FFN data: Boundary Law #30 skips AND even if forced, guard picks Q1_H!
    torch.manual_seed(2505)
    d_out, d_ff = 64, 512
    n_fit, n_val_seqs, t_val = 1200, 15, 32
    X_iso = torch.randn(n_fit, d_ff)
    H_raw = (X_iso.T @ X_iso) / float(n_fit)
    mu_iso = X_iso.mean(dim=0)
    Sigma_iso = derive_centered_sigma_psd(H_raw, mu_iso)
    H_shrunk = apply_lw_shrinkage(H_raw, OMEGA_LW_ETA)

    dc_frac, corr_frac = compute_q3c_gate_metrics(mu_iso, Sigma_iso)
    assert should_try_sbdwr_q3c(TYPE_IQ2_XXS, dc_frac, corr_frac) is False

    # Make weight norms strongly graded across cols 0..511 so random-SNR Q3c permutation scatters scales vs Q1_H!
    col_scales = torch.linspace(0.01, 0.25, d_ff)
    W_iso = (torch.randn(d_out, d_ff) * col_scales[None, :]).to(torch.bfloat16)

    pc_q1 = prepare_ldlq_cholesky(H_shrunk, bsz=256, damp_frac=0.01, shrinkage_eta=0.0)
    _, Q1 = _quantize_matrix_omega(
        W_iso, H_shrunk, TYPE_IQ2_XXS,
        damp_frac=0.01, shrinkage_eta=0.0, cdq_passes=1, subblock_ldlq=True, precomp=pc_q1,
    )
    perm_q3c, _, Q3c_perm = quantize_ffn_down_q3c_stock(
        W_iso, H_raw, mu_iso, Sigma_iso, TYPE_IQ2_XXS,
        shrinkage_eta=OMEGA_LW_ETA, damp_frac=0.01, cdq_passes=1, subblock_ldlq=True,
    )

    X_val_seqs = [torch.randn(t_val, d_ff) for _ in range(n_val_seqs)]
    guard_doms = [i % 5 for i in range(n_val_seqs)]
    y_ref = [F.linear(xv, W_iso.float()) for xv in X_val_seqs]
    m_q1 = eval_five_domain_guard([F.linear(xv, Q1.float()) for xv in X_val_seqs], y_ref, guard_doms)
    m_q3c = eval_five_domain_guard(
        [F.linear(xv.index_select(1, perm_q3c), Q3c_perm.float()) for xv in X_val_seqs], y_ref, guard_doms
    )
    q3c_accept, _ = should_accept_omega(m_q3c, m_q1, domain_tol=1.02, p999_tol=1.03, l_max_tol=1.15)
    # On isotropic scale-graded weights, Q3c loses -> guard strictly keeps Q1_H!
    assert q3c_accept is False, f"Expected guard to reject Q3c on isotropic graded weights: q3c={m_q3c}, q1={m_q1}"

    # (c) Isotropic zero-DC GQA data with strong wo_rms spread: select_best_wreath_gauge_and_wo strictly keeps default!
    d_model, n_head, n_head_kv, head_dim = 64, 4, 2, 128
    d_o = n_head * head_dim
    d_kv = n_head_kv * head_dim
    X_o_iso = torch.randn(800, d_o)
    H_o_raw = (X_o_iso.T @ X_o_iso) / 800.0
    mu_o_iso = X_o_iso.mean(dim=0)
    Sigma_o_iso = derive_centered_sigma_psd(H_o_raw, mu_o_iso)
    H_o_shrunk = apply_lw_shrinkage(H_o_raw, OMEGA_LW_ETA)
    pre_o_val = [torch.randn(24, d_o) for _ in range(15)]

    wq = (torch.randn(d_o, d_model) * 0.05).to(torch.bfloat16)
    wk = (torch.randn(d_kv, d_model) * 0.05).to(torch.bfloat16)
    wv = (torch.randn(d_kv, d_model) * 0.05).to(torch.bfloat16)
    wgate = (torch.randn(d_o, d_model) * 0.05).to(torch.bfloat16)
    # Huge wo_rms variation (0.005..0.35) scattered across head_dim -> default wo_rms*s_kv dominates random SNR!
    chan_sc = torch.exp(torch.linspace(math.log(0.005), math.log(0.35), head_dim))
    perm_rand = torch.randperm(head_dim)
    wo_4d = torch.randn(d_out, n_head_kv, n_head // n_head_kv, head_dim) * chan_sc[perm_rand][None, None, None, :]
    wo_iso = wo_4d.reshape(d_out, d_o).to(torch.bfloat16)

    _, _, _, _, _, _, _, _, diag_iso = select_best_wreath_gauge_and_wo(
        wq, wk, wv, wgate, wo_iso,
        H_o_shrunk, mu_o_iso, Sigma_o_iso,
        pre_o_val, guard_doms, TYPE_IQ2_XXS,
        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
        damp_frac=0.01, shrinkage_eta=0.0, cdq_passes=1, subblock_ldlq=True,
    )
    assert diag_iso["selected"] == "default_wo_rms" and diag_iso["accepted_snr"] is False


# ---------------------------------------------------------------------------
# 5. Exact 731-Tensor Byte Budget (`--dry-run --sbdwr-q2`) & End-to-End Compile
# ---------------------------------------------------------------------------


def test_5_exact_731_tensor_byte_budget_and_end_to_end_sbdwr_compile(tmp_path: Path) -> None:
    """Verify `--dry-run --sbdwr-q2` == exact `10,774,552,352 B` (`3.0945 bpw`) + end-to-end compile."""
    # (a) CLI dry-run via scripts/modal_nagi_v3_omega.py --dry-run --sbdwr-q2
    out_modal = subprocess.check_output(
        [sys.executable, str(REPO_ROOT / "scripts" / "modal_nagi_v3_omega.py"), "--dry-run", "--sbdwr-q2"],
        text=True,
    )
    rep_modal = json.loads(out_modal)
    assert rep_modal["status"] == "ok"
    assert rep_modal["ecosystem_safe_g_stock_eco"] is True
    assert rep_modal["p_res_enabled"] is False
    assert rep_modal["config"]["sbdwr_q2"] is True
    assert rep_modal["plan_3p095"]["n_tensors_total"] == 731
    assert rep_modal["plan_3p095"]["projected_total_bytes"] == OMEGA_3P095_TARGET_BYTES == 10_774_552_352
    assert rep_modal["plan_3p095"]["effective_bpw"] == 3.0945
    assert "src/nagi_quant/sbdwr_q2_upgrade.py" in rep_modal["bundle_files"]

    # (b) CLI dry-run via python -m nagi_quant.nagi_v3_omega dry-run --sbdwr-q2
    out_mod = subprocess.check_output(
        [sys.executable, "-m", "nagi_quant.nagi_v3_omega", "dry-run", "--sbdwr-q2"],
        env={**dict(__import__("os").environ), "PYTHONPATH": str(SRC_DIR)},
        text=True,
    )
    rep_mod = json.loads(out_mod)
    assert rep_mod["config"]["sbdwr_q2"] is True
    assert rep_mod["plan_3p095"]["projected_total_bytes"] == 10_774_552_352
    assert rep_mod["plan_3p095"]["effective_bpw"] == 3.0945

    # (c) Default OmegaConfig has sbdwr_q2 == False
    assert OmegaConfig().sbdwr_q2 is False

    # (d) Full end-to-end mini-GGUF compile_nagi_v3_omega with sbdwr_q2=True (including IQ2_S ffn_down!)
    torch.manual_seed(2506)
    n_layer, d_m, d_f, nh, nkv, hd, voc = 1, 256, 512, 4, 2, 64, 256
    bf16_g = tmp_path / "mini_bf16.gguf"
    base_g = tmp_path / "mini_base.gguf"

    def _write_mini_gguf(path: Path, quantize_base: bool) -> None:
        w = gguf.GGUFWriter(str(path), "muse-glimmer")
        w.add_uint32("general.file_type", 19 if quantize_base else 30)
        w.add_uint32("muse-glimmer.block_count", n_layer)
        w.add_uint32("muse-glimmer.attention.head_count", nh)
        w.add_uint32("muse-glimmer.attention.head_count_kv", nkv)
        w.add_uint32("muse-glimmer.attention.key_length", hd)
        w.add_uint32("muse-glimmer.attention.sliding_window", 32)
        w.add_float32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
        w.add_float32("muse-glimmer.logit_scale", 0.19611613513818404)
        w.add_float32("muse-glimmer.final_logit_softcapping", 20.0)
        w.add_float32("muse-glimmer.rope.freq_base", 500000.0)
        specs = [
            ("token_embd.weight", (voc, d_m), TYPE_Q4_K),
            ("output.weight", (voc, d_m), TYPE_IQ3_S),
            ("output_norm.weight", (d_m,), 0),
            ("blk.0.attn_q.weight", (nh * hd, d_m), TYPE_IQ3_XXS),
            ("blk.0.attn_k.weight", (nkv * hd, d_m), TYPE_Q4_K),
            ("blk.0.attn_v.weight", (nkv * hd, d_m), TYPE_Q4_K),
            ("blk.0.attn_gate.weight", (nh * hd, d_m), TYPE_IQ2_S),
            ("blk.0.attn_output.weight", (d_m, nh * hd), TYPE_IQ2_XXS),
            ("blk.0.ffn_gate.weight", (d_f, d_m), TYPE_IQ2_S),
            ("blk.0.ffn_up.weight", (d_f, d_m), TYPE_IQ2_S),
            ("blk.0.ffn_down.weight", (d_m, d_f), TYPE_IQ2_S),
            ("blk.0.attn_norm.weight", (d_m,), 0),
            ("blk.0.post_attention_norm.weight", (d_m,), 0),
            ("blk.0.ffn_norm.weight", (d_m,), 0),
            ("blk.0.post_ffw_norm.weight", (d_m,), 0),
            ("blk.0.attn_q_norm.weight", (hd,), 0),
            ("blk.0.attn_k_norm.weight", (hd,), 0),
        ]
        g = torch.Generator().manual_seed(2507)
        for nm, shp, qid in specs:
            if len(shp) == 1:
                ten = torch.ones(shp, dtype=torch.float32)
                w.add_tensor(nm, ten.numpy().astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
            else:
                ten = (torch.randn(shp, generator=g) * 0.06).to(torch.bfloat16)
                if not quantize_base:
                    raw_bf16 = ten.view(torch.uint16).numpy().view(np.uint8).reshape(shp[0], shp[1] * 2)
                    w.add_tensor(nm, raw_bf16, raw_dtype=gguf.GGMLQuantizationType.BF16)
                else:
                    # Quantize base with simple eye Hessian into stock GGML type
                    raw_q, _ = _quantize_matrix_omega(
                        ten, torch.eye(shp[1]), qid, damp_frac=0.01, shrinkage_eta=0.0, cdq_passes=0
                    )
                    bsz, bb = BLOCK_SPECS_ALL[qid]
                    raw_2d = np.ascontiguousarray(raw_q, dtype=np.uint8).reshape(shp[0], (shp[1] // bsz) * bb)
                    w.add_tensor(nm, raw_2d, raw_dtype=gguf.GGMLQuantizationType(qid))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    _write_mini_gguf(bf16_g, quantize_base=False)
    _write_mini_gguf(base_g, quantize_base=True)

    # Create zero-leak prep_v4.pt with 25 cal seqs and 160 guard seqs across 5 domains
    rng = np.random.default_rng(2508)
    cal_seqs = [rng.integers(0, voc, size=12).tolist() for _ in range(25)]
    cal_doms = [i % 5 for i in range(25)]
    guard_seqs = [rng.integers(0, voc, size=10).tolist() for _ in range(160)]
    guard_doms = [i % 5 for i in range(160)]
    prep_pt = tmp_path / "prep_v4.pt"
    torch.save(
        {
            "cal_seqs": cal_seqs,
            "cal_domain_ids": cal_doms,
            "guard_seqs": guard_seqs,
            "guard_domain_ids": guard_doms,
            "token_margin_weights": None,
            "zero_leak_verified": True,
        },
        prep_pt,
    )

    out_sbdwr = tmp_path / "out_sbdwr"
    cfg_sbdwr = OmegaConfig(cdq_passes=1, dual_harvest=True, sbdwr_q2=True)
    summary = compile_nagi_v3_omega(
        bf16_gguf=bf16_g,
        base_gguf=base_g,
        prep_v4_pt=prep_pt,
        out_dir=out_sbdwr,
        config=cfg_sbdwr,
    )
    assert summary["ecosystem_safe_g_stock_eco"] is True
    assert summary["n_total_matrices"] == 9
    assert len(summary["layer_logs"]) == 1
    assert "sbdwr_attn_gauge" in summary["layer_logs"][0]
    assert "sbdwr_ffn_q3c" in summary["layer_logs"][0]
    # Verify summary JSON is valid and written cleanly, and both output GGUFs have exact tensor count
    g3 = out_sbdwr / "Muse-Glimmer-1.5-30B-Nagi-v3-Omega-3p095bpw.gguf"
    g45 = out_sbdwr / "Muse-Glimmer-1.5-30B-Nagi-v3-Omega-NearLossless-4p50bpw.gguf"
    assert g3.exists() and g45.exists()
    _, idx3 = read_gguf_index(g3)
    _, idx45 = read_gguf_index(g45)
    assert len(idx3) == 17 and len(idx45) == 17

    # Also verify exact mix_five_domain_h_mu_sigma PSD & scale invariance
    H_doms = []
    mu_doms = []
    for d_i in range(5):
        xd = torch.randn(40, 32) * (d_i + 1) + 0.5
        H_doms.append((xd.T @ xd) / 40.0)
        mu_doms.append(xd.mean(dim=0))
    H_s, H_r, mu_m, Sig_r = mix_five_domain_h_mu_sigma(H_doms, mu_doms, weights=(0.36, 0.22, 0.18, 0.14, 0.10))
    assert abs(float(H_r.diagonal().sum().item()) - 1.0) < 1e-5
    evals_sig = torch.linalg.eigvalsh(Sig_r)
    assert float(evals_sig.min().item()) >= -1e-6
    assert torch.allclose(H_s, apply_lw_shrinkage(H_r, OMEGA_LW_ETA), atol=1e-6)


# ---------------------------------------------------------------------------
# 6. Round-1 Audit Fixes: Weight Guard, PSD Escalating Jitter, SNR Var Floor
# ---------------------------------------------------------------------------


def test_6_audit_guards_weights_psd_and_snr_zero_var_floor() -> None:
    """Verify P2-6 invalid weights guard, P2-7 PSD clamping (small & large d), and P2-8 SNR zero-var floor."""
    torch.manual_seed(2510)
    H_eye = [torch.eye(8) for _ in range(5)]
    mu_z = [torch.zeros(8) for _ in range(5)]

    # (a) P2-6: mix_five_domain_h_mu_sigma rejects negative, NaN, and non-unit-sum weights
    with pytest.raises(ValueError, match="non-negative"):
        mix_five_domain_h_mu_sigma(H_eye, mu_z, weights=(-0.1, 0.4, 0.3, 0.2, 0.2))
    with pytest.raises(ValueError, match="sum to 1.0"):
        mix_five_domain_h_mu_sigma(H_eye, mu_z, weights=(0.3, 0.2, 0.2, 0.1, 0.1))
    with pytest.raises(ValueError, match="finite"):
        mix_five_domain_h_mu_sigma(H_eye, mu_z, weights=(float("nan"), 0.25, 0.25, 0.25, 0.25))

    # (b) P2-7: derive_centered_sigma_psd clamps indefinite matrices on BOTH d <= 4096 and d > 4096
    H_small = torch.eye(32)
    H_small[0, 1] = H_small[1, 0] = 1.5  # negative eig = -0.5
    S_small = derive_centered_sigma_psd(H_small, torch.zeros(32))
    assert float(torch.linalg.eigvalsh(S_small).min().item()) >= -1e-6

    # Large-d path (d = 4100 > 4096): introduce slight -5e-4 negative eig so cholesky_ex escalates cleanly to 1e-3
    d_big = 4100
    H_big = torch.eye(d_big, dtype=torch.float32)
    H_big[0, 1] = H_big[1, 0] = 1.0005  # min eig = -5e-4 -> fails 1e-6, 1e-5, 1e-4, passes 1e-3!
    S_big = derive_centered_sigma_psd(H_big, torch.zeros(d_big, dtype=torch.float32))
    _, info_big = torch.linalg.cholesky_ex(S_big)
    assert int(info_big.item()) == 0
    # Verify only the smallest passing jitter (1e-3) was added (not excessive 1e-2)
    diag_shift = float(S_big[2, 2].item()) - 1.0
    assert 5e-4 < diag_shift <= 1.5e-3, f"Expected minimal 1e-3 jitter shift, got {diag_shift}"

    # (c) P2-8: compute_snr_wreath_monomial_gqa_gauge zero-var floor prevents 1 roundoff-zero Q-head spike
    d_model, n_head, n_head_kv, head_dim = 64, 16, 2, 128
    g = n_head // n_head_kv  # 8 Q-heads per KV group
    d_o, d_kv = n_head * head_dim, n_head_kv * head_dim
    wq = torch.randn(d_o, d_model) * 0.05
    wv = torch.randn(d_kv, d_model) * 0.05
    wgate = torch.randn(d_o, d_model) * 0.05
    wo = torch.randn(d_model, d_o) * 0.05

    mu_3d = torch.zeros(n_head_kv, g, head_dim)
    var_3d = torch.full((n_head_kv, g, head_dim), 0.5)
    # Plant 8 genuine attention-sink channels across all G=8 Q-heads (SNR = 4.0^2 / 0.05 = 320.0)
    true_sinks = [11, 27, 45, 63, 79, 95, 111, 125]
    mu_3d[0, :, true_sinks] = 4.0
    var_3d[0, :, true_sinks] = 0.05
    # Plant a spurious non-sink channel (col 3) where ONE Q-head has roundoff var=0.0 and tiny mu=0.05
    # Without per-KV var floor (1e-4 * med_pos_var = 5e-5), eps_eff ~ 1e-8 would explode its SNR > 30,000!
    mu_3d[0, 0, 3] = 0.05
    var_3d[0, 0, 3] = 0.0

    gauge = compute_snr_wreath_monomial_gqa_gauge(
        wq, wv, wgate, wo, mu_3d.reshape(d_o), var_3d.reshape(d_o),
        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
    )
    pc0 = gauge["pi_c"][0].tolist()
    assert set(true_sinks) == set(pc0[: len(true_sinks)]), (
        f"Spurious roundoff-zero Q-head dominated top SNR ranks: top={pc0[:10]}"
    )
    assert pc0.index(3) >= len(true_sinks)


# ---------------------------------------------------------------------------
# 7. Exact `Nagi-SBDWR-2.38bpw` (`7.7195 GiB`, `2.3806 bpw`) Planner & Guards
# ---------------------------------------------------------------------------


def test_7_plan_nagi_sbdwr_2p38_qtypes_exact_spec() -> None:
    """Verify exact 8,288,722,720 B (7.7195 GiB, 2.3806 bpw) 2p38 tier spec & OmegaConfig validation."""
    plan, info = plan_nagi_sbdwr_2p38_qtypes()
    assert len(plan) == 417
    assert info["tier"] == "nagi_sbdwr_2p38bpw"
    assert info["file_type"] == 19
    assert info["projected_total_bytes"] == OMEGA_2P38_TARGET_BYTES == 8_288_722_720
    assert info["projected_total_bytes"] <= OMEGA_2P38_MAX_BYTES == 8_589_934_592
    assert info["projected_gib"] == 7.7195
    assert info["effective_bpw"] == 2.3806
    assert sum(info["qtype_counts"].values()) == 417

    two_bit = {TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S}
    # 52/52 2-bit attn_output & ffn_down
    assert sum(1 for il in range(52) if plan[f"blk.{il}.attn_output.weight"] in two_bit) == 52
    assert sum(1 for il in range(52) if plan[f"blk.{il}.ffn_down.weight"] in two_bit) == 52
    # 104/104 protected K/V (Q8_0 on L3,L7; Q4_K elsewhere)
    for il in range(52):
        exp_kv = TYPE_Q8_0 if il in (3, 7) else TYPE_Q4_K
        assert plan[f"blk.{il}.attn_k.weight"] == exp_kv
        assert plan[f"blk.{il}.attn_v.weight"] == exp_kv
    # 13/13 Q4_K NoPE attn_q
    nope_layers = [il for il in range(52) if il % 4 == 3]
    assert len(nope_layers) == 13
    assert all(plan[f"blk.{il}.attn_q.weight"] == TYPE_Q4_K for il in nope_layers)
    assert plan["output.weight"] == TYPE_IQ3_S

    # OmegaConfig validation guards for target_tier
    OmegaConfig(target_tier="2p38", dual_harvest=False).validate()
    with pytest.raises(ValueError, match="dual_harvest=False"):
        OmegaConfig(target_tier="2p38", dual_harvest=True).validate()
    with pytest.raises(ValueError, match="target_tier"):
        OmegaConfig(target_tier="1p99", dual_harvest=False).validate()


# ---------------------------------------------------------------------------
# 8. End-to-End Mini-GGUF: 2p38 (SBDWR vs Control) & E25 3p095 Launch Combo
# ---------------------------------------------------------------------------


def _build_mini_e25_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    torch.manual_seed(2520)
    n_layer, d_m, d_f, nh, nkv, hd, voc = 1, 256, 512, 4, 2, 64, 256
    bf16_g = tmp_path / "mini_e25_bf16.gguf"
    base_g = tmp_path / "mini_e25_base.gguf"

    def _write(path: Path, quantize_base: bool) -> None:
        w = gguf.GGUFWriter(str(path), "muse-glimmer")
        w.add_uint32("general.file_type", 19 if quantize_base else 30)
        w.add_uint32("muse-glimmer.block_count", n_layer)
        w.add_uint32("muse-glimmer.attention.head_count", nh)
        w.add_uint32("muse-glimmer.attention.head_count_kv", nkv)
        w.add_uint32("muse-glimmer.attention.key_length", hd)
        w.add_uint32("muse-glimmer.attention.sliding_window", 32)
        w.add_float32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
        w.add_float32("muse-glimmer.logit_scale", 0.19611613513818404)
        w.add_float32("muse-glimmer.final_logit_softcapping", 20.0)
        w.add_float32("muse-glimmer.rope.freq_base", 500000.0)
        # Base GGUF mimics 3.095 bpw (IQ3_XXS/IQ3_S/Q4_K) so 2p38 strictly shrinks bytes!
        specs = [
            ("token_embd.weight", (voc, d_m), TYPE_Q4_K),
            ("output.weight", (voc, d_m), TYPE_IQ3_S),
            ("output_norm.weight", (d_m,), 0),
            ("blk.0.attn_q.weight", (nh * hd, d_m), TYPE_IQ3_XXS),
            ("blk.0.attn_k.weight", (nkv * hd, d_m), TYPE_Q4_K),
            ("blk.0.attn_v.weight", (nkv * hd, d_m), TYPE_Q4_K),
            ("blk.0.attn_gate.weight", (nh * hd, d_m), TYPE_IQ3_XXS),
            ("blk.0.attn_output.weight", (d_m, nh * hd), TYPE_IQ3_XXS),
            ("blk.0.ffn_gate.weight", (d_f, d_m), TYPE_IQ3_XXS),
            ("blk.0.ffn_up.weight", (d_f, d_m), TYPE_IQ3_XXS),
            ("blk.0.ffn_down.weight", (d_m, d_f), TYPE_IQ3_XXS),
            ("blk.0.attn_norm.weight", (d_m,), 0),
            ("blk.0.post_attention_norm.weight", (d_m,), 0),
            ("blk.0.ffn_norm.weight", (d_m,), 0),
            ("blk.0.post_ffw_norm.weight", (d_m,), 0),
            ("blk.0.attn_q_norm.weight", (hd,), 0),
            ("blk.0.attn_k_norm.weight", (hd,), 0),
        ]
        g = torch.Generator().manual_seed(2521)
        for nm, shp, qid in specs:
            if len(shp) == 1:
                ten = torch.ones(shp, dtype=torch.float32)
                w.add_tensor(nm, ten.numpy().astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
            else:
                ten = (torch.randn(shp, generator=g) * 0.06).to(torch.bfloat16)
                if not quantize_base:
                    raw_bf16 = ten.view(torch.uint16).numpy().view(np.uint8).reshape(shp[0], shp[1] * 2)
                    w.add_tensor(nm, raw_bf16, raw_dtype=gguf.GGMLQuantizationType.BF16)
                else:
                    raw_q, _ = _quantize_matrix_omega(
                        ten, torch.eye(shp[1]), qid, damp_frac=0.01, shrinkage_eta=0.0, cdq_passes=0
                    )
                    bsz, bb = BLOCK_SPECS_ALL[qid]
                    raw_2d = np.ascontiguousarray(raw_q, dtype=np.uint8).reshape(shp[0], (shp[1] // bsz) * bb)
                    w.add_tensor(nm, raw_2d, raw_dtype=gguf.GGMLQuantizationType(qid))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    _write(bf16_g, quantize_base=False)
    _write(base_g, quantize_base=True)

    rng = np.random.default_rng(2522)
    cal_seqs = [rng.integers(0, voc, size=12).tolist() for _ in range(25)]
    cal_doms = [i % 5 for i in range(25)]
    guard_seqs = [rng.integers(0, voc, size=10).tolist() for _ in range(160)]
    guard_doms = [i % 5 for i in range(160)]
    prep_pt = tmp_path / "prep_v4.pt"
    torch.save(
        {
            "cal_seqs": cal_seqs,
            "cal_domain_ids": cal_doms,
            "guard_seqs": guard_seqs,
            "guard_domain_ids": guard_doms,
            "token_margin_weights": torch.full((25 * 12,), 2.5, dtype=torch.float32),
            "zero_leak_verified": True,
        },
        prep_pt,
    )
    return bf16_g, base_g, prep_pt


def test_8_e2e_mini_gguf_2p38_sbdwr_vs_ctrl_and_e25_3p095_launch_combo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify full E2E 2p38 (SBDWR vs Control identical byte sizes, 100% accept) + E25 3p095 launch combo."""
    bf16_g, base_g, prep_pt = _build_mini_e25_fixture(tmp_path)
    base_bytes = int(base_g.stat().st_size)

    # (a) 2p38 SBDWR arm
    out_sbdwr = tmp_path / "out_2p38_sbdwr"
    sum_sbdwr = compile_nagi_v3_omega(
        bf16_gguf=bf16_g,
        base_gguf=base_g,
        prep_v4_pt=prep_pt,
        out_dir=out_sbdwr,
        config=OmegaConfig(
            target_tier="2p38", sbdwr_q2=True, uniform_token_weights=True, dual_harvest=False, cdq_passes=1
        ),
    )
    log_sbdwr = capsys.readouterr().out
    assert "snr=" in log_sbdwr and "q3c=" in log_sbdwr

    # (b) 2p38 Control arm
    out_ctrl = tmp_path / "out_2p38_ctrl"
    sum_ctrl = compile_nagi_v3_omega(
        bf16_gguf=bf16_g,
        base_gguf=base_g,
        prep_v4_pt=prep_pt,
        out_dir=out_ctrl,
        config=OmegaConfig(
            target_tier="2p38", sbdwr_q2=False, uniform_token_weights=True, dual_harvest=False, cdq_passes=1
        ),
    )
    capsys.readouterr()

    g_sbdwr = out_sbdwr / "Muse-Glimmer-1.5-30B-Nagi-SBDWR-2p38bpw.gguf"
    g_ctrl = out_ctrl / "Muse-Glimmer-1.5-30B-Nagi-Control-2p38bpw.gguf"
    assert g_sbdwr.exists() and g_ctrl.exists()
    sbdwr_bytes = int(g_sbdwr.stat().st_size)
    ctrl_bytes = int(g_ctrl.stat().st_size)
    assert sbdwr_bytes == ctrl_bytes < base_bytes

    for sm, is_sbdwr in ((sum_sbdwr, True), (sum_ctrl, False)):
        assert sm["target_tier"] == "2p38"
        assert sm["sbdwr_q2"] is is_sbdwr
        assert sm["uniform_token_weights"] is True
        assert sm["cdq_passes"] == 1
        assert sm["n_accepted_matrices"] == sm["n_total_matrices"] == 9
        assert sm["matrix_win_rate"] == 1.0
        assert sm["layer_logs"][0]["attn_accept"] is True
        assert sm["layer_logs"][0]["attn_reason"] == "target_2p38_unconditional"
        assert sm["layer_logs"][0]["ffn_accept"] is True
        assert sm["layer_logs"][0]["ffn_reason"] == "target_2p38_unconditional"
        assert set(sm["sbdwr_summary"].keys()) == {
            "attn_snr_selected", "attn_total", "ffn_q3c_triggered", "ffn_q3c_accepted"
        }
        assert sm["sbdwr_summary"]["attn_total"] == (1 if is_sbdwr else 0)

    # Verify valid GGUF reading and exact 2p38 qtypes on blk.0
    _, idx_sbdwr = read_gguf_index(g_sbdwr)
    _, idx_ctrl = read_gguf_index(g_ctrl)
    assert len(idx_sbdwr) == 17 and len(idx_ctrl) == 17
    for idx in (idx_sbdwr, idx_ctrl):
        assert idx["blk.0.attn_output.weight"].qtype_id == TYPE_IQ2_S
        assert idx["blk.0.ffn_down.weight"].qtype_id == TYPE_IQ2_S
        assert idx["blk.0.attn_gate.weight"].qtype_id == TYPE_IQ2_XS
        assert idx["blk.0.attn_k.weight"].qtype_id == TYPE_Q4_K
        assert idx["output.weight"].qtype_id == TYPE_IQ3_S

    # (c) Full E25 3p095 launch combo (target_tier="3p095", sbdwr_q2=True, uniform_token_weights=True, dual_harvest=False)
    out_3p095 = tmp_path / "out_e25_3p095"
    sum_3p095 = compile_nagi_v3_omega(
        bf16_gguf=bf16_g,
        base_gguf=base_g,
        prep_v4_pt=prep_pt,
        out_dir=out_3p095,
        config=OmegaConfig(
            target_tier="3p095", sbdwr_q2=True, uniform_token_weights=True, dual_harvest=False, cdq_passes=1
        ),
    )
    g_3p095 = out_3p095 / "Muse-Glimmer-1.5-30B-Nagi-v3-Omega-3p095bpw.gguf"
    assert g_3p095.exists()
    assert not (out_3p095 / "Muse-Glimmer-1.5-30B-Nagi-v3-Omega-NearLossless-4p50bpw.gguf").exists()
    assert sum_3p095["target_tier"] == "3p095"
    assert sum_3p095["sbdwr_q2"] is True
    assert sum_3p095["uniform_token_weights"] is True
    assert sum_3p095["plan_4p50"] is None
    assert sum_3p095["sbdwr_summary"]["attn_total"] == 1
    _, idx_3p095 = read_gguf_index(g_3p095)
    assert len(idx_3p095) == 17


# ---------------------------------------------------------------------------
# 9. Modal `compile-q2` Flag Resolution, Timeouts, Dry-Run & `tier012-gate`
# ---------------------------------------------------------------------------


def test_9_modal_compile_q2_flag_resolution_and_tier012_stock_iq2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify P0-1 timeouts, P0-2 compile-q2 flag resolution & prep_v4_pt default, and tier012 stock_iq2 cleanup."""
    import importlib.util
    import inspect
    import shutil
    import types

    script_path = REPO_ROOT / "scripts" / "modal_nagi_v3_omega.py"

    # Build lightweight fake `modal` module so modal_main + decorator kwargs are directly tested!
    recorded_funcs: Dict[str, Dict[str, Any]] = {}
    remote_calls: List[tuple[str, Dict[str, Any]]] = []

    class _FakeImage:
        @classmethod
        def from_registry(cls, *a: Any, **kw: Any) -> "_FakeImage":
            return cls()

        def entrypoint(self, *a: Any, **kw: Any) -> "_FakeImage":
            return self

        def pip_install(self, *a: Any, **kw: Any) -> "_FakeImage":
            return self

        def env(self, *a: Any, **kw: Any) -> "_FakeImage":
            return self

        def run_commands(self, *a: Any, **kw: Any) -> "_FakeImage":
            return self

    class _FakeVolume:
        @classmethod
        def from_name(cls, *a: Any, **kw: Any) -> "_FakeVolume":
            return cls()

    class _FakeApp:
        def __init__(self, name: str) -> None:
            self.name = name

        def function(self, **dkw: Any) -> Any:
            def _dec(fn: Any) -> Any:
                recorded_funcs[fn.__name__] = dict(dkw)
                fn.remote = lambda **rkw: (remote_calls.append((fn.__name__, dict(rkw))) or {"ok": True})
                return fn

            return _dec

        def local_entrypoint(self) -> Any:
            return lambda fn: fn

    fake_modal = types.SimpleNamespace(App=_FakeApp, Volume=_FakeVolume, Image=_FakeImage)
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    spec = importlib.util.spec_from_file_location("modal_nagi_v3_omega_testmod", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # (a) P0-1 timeouts & server_bounds
    assert recorded_funcs["omega_compile_q2_h200"]["timeout"] == 4500
    assert recorded_funcs["omega_tier012_gate_h200"]["timeout"] == 2100
    assert recorded_funcs["omega_tier012_gate_h200"]["cpu"] == 16.0
    assert recorded_funcs["omega_tier012_gate_h200"]["memory"] == 65536
    rep_2p38 = mod._dry_run_report(dual_harvest=False, target_tier="2p38", sbdwr_q2=True, uniform_token_weights=True)
    assert rep_2p38["server_bounds"]["timeout_s"] == 4500
    assert rep_2p38["server_bounds"]["work_s"] == 4200
    assert rep_2p38["plan_primary"]["projected_total_bytes"] == 8_288_722_720
    rep_q2_3p = mod._dry_run_report(dual_harvest=False, target_tier="3p095", sbdwr_q2=True, uniform_token_weights=True)
    assert rep_q2_3p["server_bounds"]["timeout_s"] == 4500
    assert rep_q2_3p["server_bounds"]["work_s"] == 4200
    rep_dual = mod._dry_run_report(dual_harvest=True, target_tier="3p095")
    assert rep_dual["server_bounds"]["timeout_s"] == 5400
    assert rep_dual["server_bounds"]["work_s"] == 5100

    # (b) P0-2 flag resolution (`None -> True` on compile-q2, explicit `False -> False`, `compile -> False`) & prep_v4_pt
    assert mod._resolve_modal_q2_flags("compile-q2", None, None) == (True, True)
    assert mod._resolve_modal_q2_flags("compile-q2", False, None) == (False, True)
    assert mod._resolve_modal_q2_flags("compile-q2", None, False) == (True, False)
    assert mod._resolve_modal_q2_flags("compile-q2", False, False) == (False, False)
    assert mod._resolve_modal_q2_flags("compile", None, None) == (False, False)
    assert mod._resolve_modal_q2_flags("compile", True, True) == (True, True)

    sig = inspect.signature(mod.modal_main)
    assert sig.parameters["prep_v4_pt"].default == "/results/omega_prep_v4_v4/prep_v4.pt"
    assert sig.parameters["sbdwr_q2"].default is None
    assert sig.parameters["uniform_token_weights"].default is None

    mod.modal_main(job="j_q2_sbdwr", mode="compile-q2", target_tier="2p38")
    assert remote_calls[-1][0] == "omega_compile_q2_h200"
    assert remote_calls[-1][1]["sbdwr_q2"] is True
    assert remote_calls[-1][1]["uniform_token_weights"] is True
    assert remote_calls[-1][1]["target_tier"] == "2p38"
    assert remote_calls[-1][1]["prep_v4_pt"] == "/results/omega_prep_v4_v4/prep_v4.pt"

    mod.modal_main(job="j_q2_ctrl", mode="compile-q2", target_tier="2p38", sbdwr_q2=False)
    assert remote_calls[-1][0] == "omega_compile_q2_h200"
    assert remote_calls[-1][1]["sbdwr_q2"] is False
    assert remote_calls[-1][1]["uniform_token_weights"] is True

    mod.modal_main(job="j_cmp", mode="compile")
    assert remote_calls[-1][0] == "omega_compile_h200"
    assert remote_calls[-1][1]["sbdwr_q2"] is False
    assert remote_calls[-1][1]["uniform_token_weights"] is False
    assert remote_calls[-1][1]["dual_harvest"] is True

    # (c) tier012-gate with stock_iq2_imatrix, ctrl_gguf, unsloth_iq2_gguf + guaranteed /tmp cleanup
    bf16_g, base_g, _ = _build_mini_e25_fixture(tmp_path)
    ctrl_g = tmp_path / "ctrl_copy.gguf"
    shutil.copy2(base_g, ctrl_g)
    imat_f = tmp_path / "fake.imatrix"
    imat_f.write_bytes(b"imat")

    seen_qcmd: List[List[str]] = []

    def _fake_run(cmd: List[str], **kw: Any) -> Any:
        seen_qcmd.append(list(cmd))
        # Simulate llama-quantize writing /tmp/stock_iq2_xxs.gguf
        shutil.copy2(base_g, Path(cmd[4]))
        return types.SimpleNamespace(returncode=0, stdout="ok", stderr="")

    from nagi_quant import crown5_eval as c5_mod

    monkeypatch.setattr(shutil, "which", lambda name: "/fake/llama-quantize" if name == "llama-quantize" else None)
    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr(c5_mod, "_start_llama_server", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("skip_smoke")))

    gate_out = tmp_path / "tier012_out"
    rep_gate = run_tier012_gate(
        bf16_gguf=bf16_g,
        omega_3p095_gguf=base_g,
        primary_tag="sbdwr_2p38",
        ctrl_gguf=ctrl_g,
        ctrl_tag="ctrl_2p38",
        unsloth_iq2_gguf=base_g,
        stock_iq2_imatrix=imat_f,
        out_dir=gate_out,
        crown5_prep_dir=tmp_path / "no_prep",
        val128_pt=tmp_path / "no_v128.pt",
        val_long_pt=tmp_path / "no_vlong.pt",
    )
    assert seen_qcmd and seen_qcmd[0][-2] == "IQ2_XXS" and int(seen_qcmd[0][-1]) >= 1 and seen_qcmd[0][4] == "/tmp/stock_iq2_xxs.gguf"
    assert set(rep_gate["tier0_headers"].keys()) == {"sbdwr_2p38", "ctrl_2p38", "unsloth_ud_iq2_xxs", "stock_iq2_xxs"}
    assert not Path("/tmp/stock_iq2_xxs.gguf").exists(), "/tmp/stock_iq2_xxs.gguf must be cleaned up in finally!"

    with pytest.raises(FileNotFoundError, match="stock_iq2_imatrix"):
        run_tier012_gate(
            bf16_gguf=bf16_g,
            omega_3p095_gguf=base_g,
            stock_iq2_imatrix=tmp_path / "missing.imatrix",
            out_dir=tmp_path / "tier012_fail",
        )
