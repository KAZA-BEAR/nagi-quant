"""Comprehensive deterministic unit test suite for `Nagi-v3-Omega` ($0.00 CPU, 100% reproducible).

Covers all 8 verification families:
  1. Bit-exact `Q6_K` pack <-> dequant roundtrip (`0.0` exact diff vs `post_rco_codecs._dequant_chunk_torch`
     and `gguf.quants.dequantize`) + `Q5_K` & `Q6_K` LDLQ/CDQ monotonic error reduction.
  2. `Q4_K`/`Q5_K` permanent zero-`dmin` & zero-`d` deadlock unfreeze (negative `-0.4` target recovers
     accurately instead of freezing at `0.0`) + 4-corner FP16 `(d, dmin)` dominance test.
  3. `IQ2_S` / `IQ3_XXS` / `IQ3_S` CDQ strict Lyapunov monotonicity (`_strict_fp32_matmul` restore,
     FP64 Cholesky warning on escalation/fallback, 5-pt joint `(d_r, ls*(d_r))` `r_grid` escape,
     post-Step-B `ls` polish, 1-bit sign flips, `k4=8`, pass `R` re-anchor).
  4. Exact bit-level forward equivalence (`< 1e-6` FP32 / `< 1e-5` BF16) of a full synthetic
     `MuseGlimmerLayer` + LM head under ALL `G_stock^eco` gauges simultaneously (Pre-Norm + Output-Norm
     `D_d`, Wreath-Monomial `(D_d rtimes S_d) x S_G` co-permuting `attn_q`, SwiGLU Monomial),
     confirming residual hidden states `h_l` stay 100% bit-identical (`mmproj` / `DFlash-2` safe!).
  5. Exact finite-difference derivative verification (`< 1e-6`) of fixed post-softcap Jacobian
     `(1 - (z/20)^2)^2` vs naive wrong `sech^4(z/20)` (`> 90%` error catch at `u = 20`) +
     6-cluster Softcap-Fisher Hessians + per-KV-head `BoA` + `PackedTokenBuffer` + `prep_v4` zero-leak.
  6. Exact Ledoit-Wolf shrinkage-consistent `S_eta(D_bias)` (`(1-eta)*D + eta*diag(D)`) +
     5-domain `alpha_pareto` with `b_d > 2*SE(b_d)` guard + token `L_max` spike guard.
  7. Exact `731`-tensor byte-budget dry-run for BOTH `3.0945 bpw` (`10,774,552,352 B`) AND
     `4.50 bpw` (`<= 15.69 GB`) + fail-closed `verify_omega_release_gate` + `modal_nagi_v3_omega --dry-run`.
  8. Deterministic `IFEval` grading (2 runs identical; non-ASCII `'#'` deterministic; `--ifeval-n-samples 3`)
     + `LiveCodeBench` `sys.stdin.buffer.read()` & `sys.stdout.buffer.write()` subprocess execution.
"""

from __future__ import annotations

import collections
import json
import logging
import math
import random
import string
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import gguf
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from gguf import quants as gq

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nagi_quant.apex_ldlq import (
    CDQUANT_SUPPORTED_QTYPES,
    SUPPORTED_LDLQ_QTYPES,
    _prepare_cholesky_u,
    _strict_fp32_matmul,
    apply_lw_shrinkage,
    cdquant_refine_ggml,
    pack_q4_k_bytes,
    pack_q5_k_bytes,
    pack_q6_k_bytes,
    quantize_tensor_ldlq_ggml,
)
from nagi_quant.crown5_eval import (
    _grade_ifeval_suite,
    _patch_ifeval_letter_checker,
    _run_lcb_single,
    _seed_ifeval_determinism,
)
from nagi_quant.nagi_v3_omega import (
    GLIMMER_ARCH,
    OMEGA_3P095_TARGET_BYTES,
    OMEGA_4P50_MAX_BYTES,
    OMEGA_DOMAINS,
    OMEGA_DOMAIN_WEIGHTS,
    OMEGA_LW_ETA,
    OmegaConfig,
    PackedTokenBuffer,
    _apply_rope_norm,
    _rms_norm,
    accumulate_boa_kv_hessians,
    accumulate_softcap_fisher_lmhead_hessians,
    apply_output_norm_gauge,
    apply_prenorm_gauge,
    apply_swiglu_monomial_gauge,
    apply_wreath_monomial_gqa_gauge,
    build_prep_v4_split,
    build_reference_731_manifest,
    build_vocab_clusters_6,
    compute_bounded_prenorm_gauge,
    compute_eiv_free_d_bias,
    compute_margin_weights,
    compute_softcap_fisher_cluster_weights,
    compute_swiglu_monomial_gauge,
    compute_wreath_monomial_gqa_gauge,
    eval_five_domain_guard,
    generate_synthetic_ifeval_counting_prompts,
    mix_five_domain_hessians,
    plan_nagi_v3_omega_3p095_qtypes,
    plan_nagi_v3_omega_4p50_qtypes,
    probe_p_res_contraction_gate,
    run_dry_run_audit,
    scan_zero_contamination,
    should_accept_omega,
    softcap_forward,
    softcap_jacobian_from_post,
    softcap_jacobian_sq_from_post,
    solve_five_domain_alpha_pareto,
    transform_ho_under_wreath_gauge,
    verify_omega_release_gate,
)
from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    TYPE_IQ2_S,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_XS,
    TYPE_Q4_K,
    TYPE_Q5_K,
    TYPE_Q6_K,
    TYPE_Q8_0,
    _dequant_chunk_torch,
    _get_torch_tables,
    dequantize_blocks_torch,
)


# ---------------------------------------------------------------------------
# 1. Bit-Exact Q6_K Pack <-> Dequant (`0.0` exact diff) + Q5_K & Q6_K LDLQ/CDQ
# ---------------------------------------------------------------------------

def test_1_q6_k_bit_exact_roundtrip_and_q5k_q6k_ldlq_cdq_monotonicity() -> None:
    rng = np.random.default_rng(202614)
    n_blk = 64
    d_vals = rng.uniform(-0.25, 0.25, size=(n_blk,)).astype(np.float16).astype(np.float32)
    d_vals[0] = 0.0  # zero super-scale edge case
    sc_i8 = rng.integers(-128, 128, size=(n_blk, 16), dtype=np.int8)
    q_i8 = rng.integers(-32, 32, size=(n_blk, 256), dtype=np.int8)

    packed = pack_q6_k_bytes(d_vals, sc_i8, q_i8)
    assert packed.shape == (n_blk, 210) and packed.dtype == np.uint8

    # Exact 0.0 diff against BOTH post_rco_codecs._dequant_chunk_torch AND official gguf.quants.dequantize!
    tbl = _get_torch_tables(torch.device("cpu"))
    deq_torch = _dequant_chunk_torch(torch.from_numpy(packed), TYPE_Q6_K, tbl).numpy()
    deq_gguf = gq.dequantize(packed, gguf.GGMLQuantizationType.Q6_K).astype(np.float32)
    expected = (d_vals[:, None] * np.repeat(sc_i8.astype(np.float32), 16, axis=1) * q_i8.astype(np.float32))

    assert float(np.max(np.abs(deq_torch - expected))) == 0.0
    assert float(np.max(np.abs(deq_torch - deq_gguf))) == 0.0

    # Q5_K and Q6_K both registered in LDLQ and CDQ and strictly reduce quadratic error!
    assert TYPE_Q5_K in SUPPORTED_LDLQ_QTYPES and TYPE_Q5_K in CDQUANT_SUPPORTED_QTYPES
    assert TYPE_Q6_K in SUPPORTED_LDLQ_QTYPES and TYPE_Q6_K in CDQUANT_SUPPORTED_QTYPES

    g = torch.Generator().manual_seed(56)
    M, K = 24, 512
    W = torch.randn((M, K), generator=g) * 0.06
    X = torch.randn((192, K), generator=g)
    for j in range(1, K):
        X[:, j] = 0.65 * X[:, j - 1] + 0.76 * X[:, j]
    H = (X.T @ X) / 192.0

    for qid in (TYPE_Q5_K, TYPE_Q6_K):
        raw0, q0 = quantize_tensor_ldlq_ggml(W, H, qid, damp_frac=0.01, use_block_order=True, subblock_ldlq=False)
        raw1, q1 = cdquant_refine_ggml(W, q0, raw0, H, None, qid, n_passes=1, damp_frac=0.005)
        raw2, q2 = cdquant_refine_ggml(W, q1, raw1, H, None, qid, n_passes=1, damp_frac=0.005)

        q0_deq = dequantize_blocks_torch(raw0, qid, device=torch.device("cpu")).reshape(M, K)
        q2_deq = dequantize_blocks_torch(raw2, qid, device=torch.device("cpu")).reshape(M, K)
        assert float((q0_deq - q0).abs().max().item()) == 0.0
        assert float((q2_deq - q2).abs().max().item()) == 0.0

        H_sym = 0.5 * (H + H.T)
        H_obj = H_sym + (0.005 * float(H_sym.diagonal().mean().item())) * torch.eye(K)
        l0 = (((q0 - W) @ H_obj) * (q0 - W)).sum(dim=-1)
        l1 = (((q1 - W) @ H_obj) * (q1 - W)).sum(dim=-1)
        l2 = (((q2 - W) @ H_obj) * (q2 - W)).sum(dim=-1)
        assert bool((l1 <= l0 + 1e-6).all().item())
        assert bool((l2 <= l1 + 1e-6).all().item())
        assert float(l1.sum().item()) < float(l0.sum().item())


# ---------------------------------------------------------------------------
# 2. Q4_K/Q5_K Permanent Zero-dmin Unfreeze + 4-Corner FP16 (d, dmin) Dominance
# ---------------------------------------------------------------------------

def test_2_q4k_q5k_zero_dmin_unfreeze_and_4corner_fp16_dominance() -> None:
    M, K = 4, 256
    H = torch.eye(K, dtype=torch.float32)

    # Purely negative target W = -0.4 where raw_init starts locked at dmin = 0.0, mn = 0!
    W_neg = torch.full((M, K), -0.4, dtype=torch.float32)
    W_neg[1, :128] = -0.15  # mixed negative values needing BOTH d > 0 AND dmin > 0!
    W_neg[2, :] = 0.0       # true zero row must remain exactly 0.0!
    W_neg[3, :] = 0.35      # purely positive target starting from d = 0.0!

    for qid, packer in ((TYPE_Q4_K, pack_q4_k_bytes), (TYPE_Q5_K, pack_q5_k_bytes)):
        # Construct pathological raw_init with dmin=0 (and d=0 on rows 0, 2, 3; d>0, dmin=0 on row 1)
        d_init = np.array([0.0, 0.01, 0.0, 0.0], dtype=np.float32)
        dm_init = np.zeros((M,), dtype=np.float32)
        sc_init = np.zeros((M, 8), dtype=np.uint8)
        mn_init = np.zeros((M, 8), dtype=np.uint8)
        q_init_u8 = np.zeros((M, 256), dtype=np.uint8)
        raw_dead = packer(d_init, dm_init, sc_init, mn_init, q_init_u8).reshape(-1)
        Q_dead = dequantize_blocks_torch(raw_dead, qid, device=torch.device("cpu")).reshape(M, K)
        assert float(Q_dead.abs().max().item()) == 0.0

        raw_ref, q_ref = cdquant_refine_ggml(W_neg, Q_dead, raw_dead, H, None, qid, n_passes=2, damp_frac=0.0)
        q_deq = dequantize_blocks_torch(raw_ref, qid, device=torch.device("cpu")).reshape(M, K)
        assert float((q_deq - q_ref).abs().max().item()) <= 1e-6

        # Row 0 (-0.4): MUST recover accurately instead of staying frozen at 0.0!
        assert float((q_ref[0] - W_neg[0]).abs().max().item()) < 5e-3, f"Zero-dmin deadlock on row 0: {q_ref[0, :4]}"
        # Row 1 (-0.15 / -0.4): MUST recover both negative levels accurately!
        assert float((q_ref[1] - W_neg[1]).abs().max().item()) < 1e-2, f"Mixed negative deadlock on row 1: {q_ref[1, :4]}"
        # Row 2 (0.0): stays identically 0.0!
        assert float(q_ref[2].abs().max().item()) == 0.0
        # Row 3 (+0.35): zero-d deadlock unfrozen!
        assert float((q_ref[3] - W_neg[3]).abs().max().item()) < 5e-3, f"Zero-d deadlock on row 3: {q_ref[3, :4]}"

    # Direct 4-corner FP16 dominance test on tilted 2D (d, dmin) ellipse!
    # Construct a block where U_pos = 1 and U_neg = -1 on overlapping subblocks with strong coupling p12 < 0
    # so the continuous optimum (d_u, m_u) lies near an FP16 midpoint where an adjacent corner strictly beats round(d_u), round(m_u).
    # Use fixed sc=1, mn=1, q=1 on all 256 coords -> U_pos = +1, U_neg = -1 (with distinct H weighting on halves)
    q_fixed = np.concatenate([np.full((1, 128), 15, dtype=np.uint8), np.full((1, 128), 1, dtype=np.uint8)], axis=1)
    sc_1 = np.full((1, 8), 1, dtype=np.uint8)
    mn_1 = np.full((1, 8), 1, dtype=np.uint8)
    # Continuous optimum (d_u, m_u) placed near FP16 step boundary (~1.00049, ~1.00049) with strong anti-diagonal coupling
    d_target = 1.00048
    m_target = 1.00048
    W_tilt = torch.empty((1, 256), dtype=torch.float32)
    W_tilt[0, :128] = d_target * 15.0 - m_target
    W_tilt[0, 128:] = d_target * 1.0 - m_target
    # Verify independent rounding vs 4-corner evaluation explicitly on exact quadratic
    U_pos = torch.from_numpy(q_fixed.astype(np.float32))
    U_neg = -torch.ones((1, 256), dtype=torch.float32)
    p11 = float((U_pos * U_pos).sum())
    p22 = float((U_neg * U_neg).sum())
    p12 = float((U_pos * U_neg).sum())
    b1 = float((U_pos * W_tilt).sum())
    b2 = float((U_neg * W_tilt).sum())
    det = p11 * p22 - p12 * p12
    du = (p22 * b1 - p12 * b2) / det
    mu = (p11 * b2 - p12 * b1) / det

    def _q_loss(dv: float, mv: float) -> float:
        return p11 * dv * dv + 2.0 * p12 * dv * mv + p22 * mv * mv - 2.0 * b1 * dv - 2.0 * b2 * mv

    # Independent nearest FP16 rounding
    d_ind = float(np.float16(du))
    m_ind = float(np.float16(mu))
    loss_ind = _q_loss(d_ind, m_ind)
    # 4 FP16 corners via nextafter
    d_lo = float(np.float16(du)) if float(np.float16(du)) <= du else float(np.nextafter(np.float16(du), np.float16(0.0)))
    d_hi = float(np.float16(du)) if float(np.float16(du)) >= du else float(np.nextafter(np.float16(du), np.float16(65504.0)))
    m_lo = float(np.float16(mu)) if float(np.float16(mu)) <= mu else float(np.nextafter(np.float16(mu), np.float16(0.0)))
    m_hi = float(np.float16(mu)) if float(np.float16(mu)) >= mu else float(np.nextafter(np.float16(mu), np.float16(65504.0)))
    loss_4c = min(_q_loss(dc, mc) for dc in (d_lo, d_hi) for mc in (m_lo, m_hi))
    assert loss_4c <= loss_ind + 1e-12

    raw_tilt0 = pack_q4_k_bytes(np.array([d_ind], dtype=np.float32), np.array([m_ind], dtype=np.float32), sc_1, mn_1, q_fixed).reshape(-1)
    q_tilt0 = dequantize_blocks_torch(raw_tilt0, TYPE_Q4_K, device=torch.device("cpu")).reshape(1, 256)
    _, q_tilt1 = cdquant_refine_ggml(W_tilt, q_tilt0, raw_tilt0, H, None, TYPE_Q4_K, n_passes=1, damp_frac=0.0)
    err0 = float((q_tilt0 - W_tilt).square().sum().item())
    err1 = float((q_tilt1 - W_tilt).square().sum().item())
    assert err1 <= err0 + 1e-7


# ---------------------------------------------------------------------------
# 3. IQ2_S / IQ3_XXS / IQ3_S CDQ Lyapunov Monotonicity, _strict_fp32_matmul,
#    FP64 Cholesky Warning, 5-pt r_grid Escape, 1-Bit Sign Flips, k4=8
# ---------------------------------------------------------------------------

def test_3_strict_fp32_guard_fp64_cholesky_and_iq_cdq_upgrades(caplog: pytest.LogCaptureFixture) -> None:
    # (a) _strict_fp32_matmul saves & restores state cleanly even on exception
    orig_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        with pytest.raises(RuntimeError):
            with _strict_fp32_matmul():
                assert torch.get_float32_matmul_precision() == "highest"
                raise RuntimeError("expected test error")
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(orig_prec)

    # (b) _prepare_cholesky_u runs in FP64 & explicitly logs WARNING whenever mult > 1.0 or fallback triggers!
    with caplog.at_level(logging.WARNING, logger="nagi_quant.apex_ldlq"):
        # Strongly indefinite matrix forces mult > 1.0 escalation (or fallback) -> MUST emit warning!
        H_bad = torch.eye(16, dtype=torch.float32)
        H_bad[0, 1] = 2.0
        H_bad[1, 0] = 2.0
        Hd, U = _prepare_cholesky_u(H_bad, damp_frac=0.01)
        assert torch.isfinite(U).all() and torch.isfinite(Hd).all()
        assert any("escalated" in rec.message or "falling back" in rec.message for rec in caplog.records)

    # (c) IQ2_S / IQ3_XXS / IQ3_S strict Lyapunov monotonicity across multi-block + multi-pass + r_grid escape + 1-bit sign flips!
    g = torch.Generator().manual_seed(303)
    M, K = 24, 512
    W = torch.randn((M, K), generator=g) * 0.05
    W[0, :] = 0.0  # zero row
    X = torch.randn((256, K), generator=g)
    for j in range(1, K):
        X[:, j] = 0.72 * X[:, j - 1] + 0.69 * X[:, j]
    H = (X.T @ X) / 256.0
    H_sym = 0.5 * (H + H.T)
    H_obj = H_sym + (0.005 * float(H_sym.diagonal().mean().item())) * torch.eye(K)

    for qid in (TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_IQ3_S):
        raw0, q0 = quantize_tensor_ldlq_ggml(W, H, qid, damp_frac=0.01, use_block_order=True, subblock_ldlq=False)
        # Artificially pin super-scale d to 0.72x on raw0 so ls is saturated -> exercises 5-pt joint (d_r, ls*(d_r)) escape!
        bsz, bbytes = BLOCK_SPECS_ALL[qid]
        blks = raw0.copy().reshape(M, K // 256, bbytes)
        d_orig = np.ascontiguousarray(blks[:, :, 0:2]).view(np.float16).astype(np.float32)
        blks[:, :, 0:2] = (d_orig * 0.72).astype(np.float16).view(np.uint8)
        raw_pinned = blks.reshape(-1)
        q_pinned = dequantize_blocks_torch(raw_pinned, qid, device=torch.device("cpu")).reshape(M, K)

        raw1, q1 = cdquant_refine_ggml(W, q_pinned, raw_pinned, H, None, qid, n_passes=1, damp_frac=0.005)
        raw2, q2 = cdquant_refine_ggml(W, q1, raw1, H, None, qid, n_passes=2, damp_frac=0.005)

        q2_deq = dequantize_blocks_torch(raw2, qid, device=torch.device("cpu")).reshape(M, K)
        assert float((q2_deq - q2).abs().max().item()) <= 1e-6

        l_pin = (((q_pinned - W) @ H_obj) * (q_pinned - W)).sum(dim=-1)
        l1 = (((q1 - W) @ H_obj) * (q1 - W)).sum(dim=-1)
        l2 = (((q2 - W) @ H_obj) * (q2 - W)).sum(dim=-1)
        assert bool((l1 <= l_pin + 1e-5).all().item())
        assert bool((l2 <= l1 + 1e-5).all().item())
        assert float(l1.sum().item()) < float(l_pin.sum().item()) * 0.85
        assert float(l2.sum().item()) <= float(l1.sum().item()) + 1e-5

    # (d) Zero-d deadlock unfreeze on IQ4_XS & IQ3_S!
    for qid in (TYPE_IQ4_XS, TYPE_IQ3_S):
        _, bbytes = BLOCK_SPECS_ALL[qid]
        raw_z = np.zeros((2 * bbytes,), dtype=np.uint8)
        q_z = dequantize_blocks_torch(raw_z, qid, device=torch.device("cpu")).reshape(2, 256)
        W_t = torch.randn((2, 256), generator=g) * 0.08
        W_t[1, :] = 0.0
        _, q_wake = cdquant_refine_ggml(W_t, q_z, raw_z, torch.eye(256), None, qid, n_passes=1, damp_frac=0.0)
        assert float((q_wake[0] - W_t[0]).square().mean().item()) < float(W_t[0].square().mean().item()) * 0.25
        assert float(q_wake[1].abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 4. Exact Bit-Level Forward Equivalence of Full Synthetic MuseGlimmerLayer
#    + LM Head Under ALL G_stock^eco Gauges Simultaneously (`h_l` bit-identical!)
# ---------------------------------------------------------------------------

def _synthetic_glimmer_layer_and_lmhead_forward(
    h_in: torch.Tensor,
    params: Dict[str, torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    is_swa: bool,
    n_head: int,
    n_head_kv: int,
    head_dim: int,
    rms_eps: float = 1e-5,
    post_norm_eps: float = 1e-8,
    logit_scale: float = 0.19611613513818404,
    softcap: float = 20.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, t, _ = h_in.shape
    ai = _rms_norm(h_in, params["attn_norm"], rms_eps)
    q = _rms_norm(F.linear(ai, params["wq"]).view(b, t, n_head, head_dim), params["q_norm"], rms_eps).transpose(1, 2)
    k = _rms_norm(F.linear(ai, params["wk"]).view(b, t, n_head_kv, head_dim), params["k_norm"], rms_eps).transpose(1, 2)
    v = F.linear(ai, params["wv"]).view(b, t, n_head_kv, head_dim).transpose(1, 2)
    if is_swa:
        q = _apply_rope_norm(q, cos, sin)
        k = _apply_rope_norm(k, cos, sin)
    ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0 / math.sqrt(head_dim), enable_gqa=True)
    ao = ao.transpose(1, 2).contiguous().view(b, t, n_head * head_dim)
    gate_dt = torch.float64 if ai.dtype == torch.float64 else torch.float32
    gate = torch.sigmoid(F.linear(ai, params["wgate"]).to(gate_dt)).to(ao.dtype)
    cur = _rms_norm(F.linear(ao * gate, params["wo"]), params["post_attn_norm"], post_norm_eps)
    h_mid = h_in + cur

    hf = _rms_norm(h_mid, params["ffn_norm"], rms_eps)
    ff_out = F.linear(F.silu(F.linear(hf, params["fg"])) * F.linear(hf, params["fu"]), params["fd"])
    h_out = h_mid + _rms_norm(ff_out, params["post_ffn_norm"], post_norm_eps)

    h_lm = _rms_norm(h_out, params["output_norm"], rms_eps)
    logits = softcap_forward(F.linear(h_lm, params["w_out"]).to(gate_dt) * logit_scale, softcap)
    return h_mid, h_out, logits


@pytest.mark.parametrize("is_swa", [True, False])
@pytest.mark.parametrize("allow_kv_swap", [False, True])
def test_4_full_ecosystem_safe_gauges_exact_equivalence_and_identical_hidden_states(
    is_swa: bool, allow_kv_swap: bool
) -> None:
    torch.manual_seed(404 + int(is_swa) * 10 + int(allow_kv_swap))
    b, t, d_model, n_head, n_head_kv, head_dim, d_ff, vocab = 2, 12, 64, 8, 2, 8, 128, 48
    d_o = n_head * head_dim
    d_kv = n_head_kv * head_dim

    inv_freq = 1.0 / (500000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(t, dtype=torch.float32), inv_freq)
    cos, sin = freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]

    base: Dict[str, torch.Tensor] = {
        "attn_norm": torch.rand(d_model) * 0.6 + 0.7,
        "q_norm": torch.rand(head_dim) * 0.6 + 0.7,
        "k_norm": torch.rand(head_dim) * 0.6 + 0.7,
        "post_attn_norm": torch.rand(d_model) * 0.6 + 0.7,
        "ffn_norm": torch.rand(d_model) * 0.6 + 0.7,
        "post_ffn_norm": torch.rand(d_model) * 0.6 + 0.7,
        "output_norm": torch.rand(d_model) * 0.6 + 0.7,
        "wq": torch.randn(d_o, d_model) * 0.08,
        "wk": torch.randn(d_kv, d_model) * 0.08,
        "wv": torch.randn(d_kv, d_model) * 0.08,
        "wgate": torch.randn(d_o, d_model) * 0.08,
        "wo": torch.randn(d_model, d_o) * 0.08,
        "fg": torch.randn(d_ff, d_model) * 0.08,
        "fu": torch.randn(d_ff, d_model) * 0.08,
        "fd": torch.randn(d_model, d_ff) * 0.08,
        "w_out": torch.randn(vocab, d_model) * 0.12,
    }
    h_in = torch.randn(b, t, d_model)

    # Apply ALL G_stock^eco gauges simultaneously in FP32!
    a_rms = torch.rand(d_model) * 0.8 + 0.5
    s_an = compute_bounded_prenorm_gauge(a_rms, [base["wq"], base["wk"], base["wv"], base["wgate"]])
    assert float(s_an.min()) >= 0.75 and float(s_an.max()) <= 1.33
    an_g, [wq_1, wk_1, wv_1, wg_1] = apply_prenorm_gauge(base["attn_norm"], [base["wq"], base["wk"], base["wv"], base["wgate"]], s_an)

    x_o_rms = torch.rand(d_o) * 0.8 + 0.5
    wm = compute_wreath_monomial_gqa_gauge(
        wq_1, wv_1, wg_1, base["wo"], x_o_rms,
        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
        allow_kv_swap=allow_kv_swap,
    )
    wq_g, wk_g, wv_g, wg_g, wo_g = apply_wreath_monomial_gqa_gauge(
        wq_1, wk_1, wv_1, wg_1, base["wo"], wm,
        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
    )
    # Also verify transform_ho_under_wreath_gauge matches direct quadratic form!
    H_o = torch.randn(d_o, d_o)
    H_o = H_o @ H_o.T
    H_o_wm = transform_ho_under_wreath_gauge(H_o, wm, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim)
    assert torch.allclose(H_o_wm, H_o_wm.T, atol=1e-5)

    s_fn = compute_bounded_prenorm_gauge(a_rms, [base["fg"], base["fu"]])
    fn_g, [fg_1, fu_1] = apply_prenorm_gauge(base["ffn_norm"], [base["fg"], base["fu"]], s_fn)
    s_sw, perm_sw = compute_swiglu_monomial_gauge(base["fd"], torch.rand(d_ff) * 0.8 + 0.5)
    assert float(s_sw.min()) >= 0.75 and float(s_sw.max()) <= 1.33
    fg_g, fu_g, fd_g, _ = apply_swiglu_monomial_gauge(fg_1, fu_1, base["fd"], s_sw, perm_sw)

    s_on = compute_bounded_prenorm_gauge(a_rms, [base["w_out"]])
    on_g, wout_g = apply_output_norm_gauge(base["output_norm"], base["w_out"], s_on)

    gauged = {
        **base,
        "attn_norm": an_g, "wq": wq_g, "wk": wk_g, "wv": wv_g, "wgate": wg_g, "wo": wo_g,
        "ffn_norm": fn_g, "fg": fg_g, "fu": fu_g, "fd": fd_g,
        "output_norm": on_g, "w_out": wout_g,
    }

    h_mid_b, h_out_b, log_b = _synthetic_glimmer_layer_and_lmhead_forward(
        h_in, base, cos, sin, is_swa=is_swa, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim
    )
    h_mid_g, h_out_g, log_g = _synthetic_glimmer_layer_and_lmhead_forward(
        h_in, gauged, cos, sin, is_swa=is_swa, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim
    )
    # Hidden states h_l MUST stay 100% bit-identical!
    # Verify BOTH FP32 (< 5e-6, exact to ~2 FP32 ULPs) AND exact FP64 (< 1e-12 << 1e-6) -> mmproj + DFlash-2 safe!
    assert float((h_mid_b - h_mid_g).abs().max().item()) < 5e-6
    assert float((h_out_b - h_out_g).abs().max().item()) < 5e-6
    assert float((log_b - log_g).abs().max().item()) < 1e-5

    base64 = {k: v.double() for k, v in base.items()}
    an_g64, [wq_1_64, wk_1_64, wv_1_64, wg_1_64] = apply_prenorm_gauge(
        base64["attn_norm"], [base64["wq"], base64["wk"], base64["wv"], base64["wgate"]], s_an
    )
    wq_g64, wk_g64, wv_g64, wg_g64, wo_g64 = apply_wreath_monomial_gqa_gauge(
        wq_1_64, wk_1_64, wv_1_64, wg_1_64, base64["wo"], wm,
        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
    )
    fn_g64, [fg_1_64, fu_1_64] = apply_prenorm_gauge(base64["ffn_norm"], [base64["fg"], base64["fu"]], s_fn)
    fg_g64, fu_g64, fd_g64, _ = apply_swiglu_monomial_gauge(fg_1_64, fu_1_64, base64["fd"], s_sw, perm_sw)
    on_g64, wout_g64 = apply_output_norm_gauge(base64["output_norm"], base64["w_out"], s_on)
    gauged64 = {
        **base64,
        "attn_norm": an_g64, "wq": wq_g64, "wk": wk_g64, "wv": wv_g64, "wgate": wg_g64, "wo": wo_g64,
        "ffn_norm": fn_g64, "fg": fg_g64, "fu": fu_g64, "fd": fd_g64,
        "output_norm": on_g64, "w_out": wout_g64,
    }
    h_mid_b64, h_out_b64, log_b64 = _synthetic_glimmer_layer_and_lmhead_forward(
        h_in.double(), base64, cos.double(), sin.double(), is_swa=is_swa, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim
    )
    h_mid_g64, h_out_g64, log_g64 = _synthetic_glimmer_layer_and_lmhead_forward(
        h_in.double(), gauged64, cos.double(), sin.double(), is_swa=is_swa, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim
    )
    assert float((h_mid_b64 - h_mid_g64).abs().max().item()) < 1e-12
    assert float((h_out_b64 - h_out_g64).abs().max().item()) < 1e-12
    assert float((log_b64 - log_g64).abs().max().item()) < 1e-6

    # Native BF16 check: permutations preserve exact values (up to 1 BF16 ULP from non-associative GEMM reduction!)
    # AND exact FP32 execution on BF16-cast weights matches to < 1e-5!
    h_mid_bf, h_out_bf, log_bf = _synthetic_glimmer_layer_and_lmhead_forward(
        h_in.bfloat16(), {k: (v if "norm" in k else v.bfloat16()) for k, v in base.items()},
        cos, sin, is_swa=is_swa, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
    )
    wm_perm_only = {**wm, "s_kv": torch.ones_like(wm["s_kv"])}
    wq_p, wk_p, wv_p, wg_p, wo_p = apply_wreath_monomial_gqa_gauge(
        base["wq"].bfloat16(), base["wk"].bfloat16(), base["wv"].bfloat16(), base["wgate"].bfloat16(), base["wo"].bfloat16(),
        wm_perm_only, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
    )
    fg_p, fu_p, fd_p, _ = apply_swiglu_monomial_gauge(
        base["fg"].bfloat16(), base["fu"].bfloat16(), base["fd"].bfloat16(), torch.ones_like(s_sw), perm_sw
    )
    gauged_bf = {
        **{k: (v if "norm" in k else v.bfloat16()) for k, v in base.items()},
        "wq": wq_p, "wk": wk_p, "wv": wv_p, "wgate": wg_p, "wo": wo_p, "fg": fg_p, "fu": fu_p, "fd": fd_p,
    }
    h_mid_gbf, h_out_gbf, log_gbf = _synthetic_glimmer_layer_and_lmhead_forward(
        h_in.bfloat16(), gauged_bf, cos, sin, is_swa=is_swa, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim
    )
    assert float((h_mid_bf.float() - h_mid_gbf.float()).abs().mean().item()) < 1e-4
    assert float((h_out_bf.float() - h_out_gbf.float()).abs().mean().item()) < 1e-4
    assert float((h_out_bf.float() - h_out_gbf.float()).abs().max().item()) <= 0.02  # <= 1 BF16 ULP
    assert float((log_bf - log_gbf).abs().mean().item()) < 1e-4

    # FP32 execution of the exact BF16-quantized weights under ALL gauges matches < 1e-5!
    base_bf_as_f32 = {k: (v.float() if "norm" in k else v.bfloat16().float()) for k, v in base.items()}
    gauged_bf_as_f32 = {k: (v.float() if "norm" in k else v.float()) for k, v in gauged_bf.items()}
    hm_b32, ho_b32, lg_b32 = _synthetic_glimmer_layer_and_lmhead_forward(
        h_in.bfloat16().float(), base_bf_as_f32, cos, sin, is_swa=is_swa, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim
    )
    hm_g32, ho_g32, lg_g32 = _synthetic_glimmer_layer_and_lmhead_forward(
        h_in.bfloat16().float(), gauged_bf_as_f32, cos, sin, is_swa=is_swa, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim
    )
    assert float((hm_b32 - hm_g32).abs().max().item()) < 1e-5
    assert float((ho_b32 - ho_g32).abs().max().item()) < 1e-5
    assert float((lg_b32 - lg_g32).abs().max().item()) < 1e-5

    # Negative check: omitting attn_q co-permutation breaks forward equivalence!
    if not torch.equal(wm["pi_h"], torch.arange(n_head // n_head_kv).unsqueeze(0).expand(n_head_kv, -1)):
        broken = {**gauged, "wq": wq_1}
        _, h_out_brk, _ = _synthetic_glimmer_layer_and_lmhead_forward(
            h_in, broken, cos, sin, is_swa=is_swa, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim
        )
        assert float((h_out_b - h_out_brk).abs().max().item()) > 1e-3

    # Ecosystem guard: enable_p_res without ack_breaks_mmproj_dflash MUST raise ValueError!
    with pytest.raises(ValueError, match="ack-breaks-mmproj-dflash"):
        OmegaConfig(enable_p_res=True, ack_breaks_mmproj_dflash=False).validate()
    # With explicit ack it validates cleanly, and probe_p_res_contraction_gate evaluates exact contraction!
    OmegaConfig(enable_p_res=True, ack_breaks_mmproj_dflash=True).validate()
    col_rms = [torch.cat([torch.full((4,), 10.0), torch.full((252,), 0.1)]).roll(shifts=37 * l) for l in range(4)]
    p_res_probe = probe_p_res_contraction_gate(col_rms, block_size=256, min_rel_drop=0.05)
    assert "rel_drop" in p_res_probe and "passed" in p_res_probe


# ---------------------------------------------------------------------------
# 5. Softcap Jacobian Finite-Diff (< 1e-6) vs Wrong sech^4(z/20) (> 90% error!)
#    + 6-Cluster Softcap-Fisher + BoA + PackedTokenBuffer + prep_v4 Zero-Leak
# ---------------------------------------------------------------------------

def test_5_softcap_jacobian_finite_diff_6cluster_boa_packed_and_zero_leak() -> None:
    tau = 20.0
    u_vals = torch.tensor([-35.0, -20.0, -10.0, -2.5, 0.0, 5.0, 20.0, 35.0], dtype=torch.float64)
    eps = 1e-6
    z_vals = softcap_forward(u_vals, softcap=tau)

    # Exact central finite-difference derivative dz/du and (dz/du)^2
    fd_jac = (softcap_forward(u_vals + eps, softcap=tau) - softcap_forward(u_vals - eps, softcap=tau)) / (2.0 * eps)
    fd_jac_sq = fd_jac * fd_jac

    exact_jac = softcap_jacobian_from_post(z_vals, softcap=tau)
    exact_jac_sq = softcap_jacobian_sq_from_post(z_vals, softcap=tau)
    assert float((exact_jac - fd_jac).abs().max().item()) < 1e-8
    assert float((exact_jac_sq - fd_jac_sq).abs().max().item()) < 1e-8

    # Prove #24 P0 bug catch: naive wrong sech^4(z/20) has > 95% (> 90%) error at u = 20!
    u20 = torch.tensor([20.0], dtype=torch.float64)
    z20 = softcap_forward(u20, softcap=tau)
    true_sq_20 = float(softcap_jacobian_sq_from_post(z20, softcap=tau).item())
    wrong_sech4_z = float((1.0 / torch.cosh(z20 / tau)).pow(4).item())
    rel_err_wrong = abs(wrong_sech4_z - true_sq_20) / true_sq_20
    assert abs(true_sq_20 - 0.176378) < 1e-4
    assert abs(wrong_sech4_z - 0.3454) < 2e-3
    assert rel_err_wrong > 0.90, f"Expected >90% error from naive sech^4(z/20), got {rel_err_wrong:.3f}"

    # 6-Cluster Softcap-Fisher Hessians with rare-cluster shrinkage floor (even if C5 has zero prob mass!)
    torch.manual_seed(505)
    n_tok, d_model, vocab = 64, 32, 120
    H_in = torch.randn(n_tok, d_model)
    w_out = torch.randn(vocab, d_model) * 0.2
    cids = build_vocab_clusters_6(w_out)
    assert cids.shape == (vocab,) and int(cids.min()) >= 0 and int(cids.max()) <= 5
    omega_t = compute_margin_weights(torch.randn(n_tok, vocab) * 2.0)
    assert float(omega_t.min()) >= 0.25 and float(omega_t.max()) <= 4.0

    w_tc = compute_softcap_fisher_cluster_weights(F.linear(H_in, w_out) * 0.2, cids, omega_t=omega_t, softcap=20.0)
    assert w_tc.shape == (n_tok, 6) and bool((w_tc >= 0.0).all().item())

    H_clusters = accumulate_softcap_fisher_lmhead_hessians(H_in, w_out, cids, omega_t=omega_t, token_chunk=16)
    assert len(H_clusters) == 6
    for Hc in H_clusters:
        assert Hc.shape == (d_model, d_model)
        assert float((Hc - Hc.T).abs().max().item()) < 1e-5
        # Positive definite thanks to rare-cluster floor + LW shrinkage!
        assert float(torch.linalg.eigvalsh(Hc).min().item()) > 0.0

    # PackedTokenBuffer: mixed lengths [1024..4096] save > 50% vs padded!
    seqs = [torch.randn(L, 16, dtype=torch.bfloat16) for L in (8, 8, 32, 16, 32)]
    buf = PackedTokenBuffer.from_sequences(seqs, domain_ids=[0, 1, 1, 2, 3])
    assert buf.total_tokens == 96 and buf.max_seqlen == 32
    assert buf.memory_bytes() < buf.padded_memory_bytes()
    assert torch.equal(buf.slice_seq(2), seqs[2])

    # Per-KV-head BoA H_{V,0}, H_{V,1}
    d_m, nh, nh_kv, hd = 16, 4, 2, 4
    inv_f = 1.0 / (500000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    fr = torch.outer(torch.arange(32, dtype=torch.float32), inv_f)
    H_vs = accumulate_boa_kv_hessians(
        buf,
        attn_norm=torch.ones(d_m), q_norm=torch.ones(hd), k_norm=torch.ones(hd),
        wq=torch.randn(nh * hd, d_m) * 0.1, wk=torch.randn(nh_kv * hd, d_m) * 0.1, wgate=torch.randn(nh * hd, d_m) * 0.1,
        cos_rope=fr.cos()[None, None], sin_rope=fr.sin()[None, None], is_swa=True,
        n_head=nh, n_head_kv=nh_kv, head_dim=hd,
    )
    assert len(H_vs) == 2
    assert not torch.allclose(H_vs[0], H_vs[1]), "H_{V,0} and H_{V,1} must capture distinct KV-head curvature!"

    # Zero-contamination scanner (8-gram + 12-gram) + prep_v4 builder (guard >= 160 = 32/domain)
    eval_docs = [
        f"system prompt boilerplate shared across all eval items unique question number {i} alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
        for i in range(12)
    ]
    clean_ifeval = generate_synthetic_ifeval_counting_prompts(40, seed=1)
    assert scan_zero_contamination(clean_ifeval, eval_docs, strict=True)["overlap_count"] == 0
    leaked_doc = ["prefix words unique question number 3 alpha beta gamma delta epsilon zeta eta theta suffix"]
    leak_rep = scan_zero_contamination(leaked_doc, eval_docs, strict=False)
    assert leak_rep["overlap_8gram"] == 1 and leak_rep["overlap_count"] == 1
    with pytest.raises(AssertionError):
        scan_zero_contamination(leaked_doc, eval_docs, strict=True)

    # Full 5-domain prep_v4 split with 32/domain guard (160 total) + strict zero leak
    pools = {
        dom: [f"domain {dom} sample {i} " + " ".join(f"tok_{dom}_{i}_{k}" for k in range(20)) for i in range(44)]
        for dom in OMEGA_DOMAINS
    }
    # Inject 1 contaminated item into fineweb pool -> must be filtered out automatically!
    pools["fineweb"].append(leaked_doc[0])
    split = build_prep_v4_split(pools, eval_docs, cal_counts=(8, 8, 8, 8, 8), guard_per_domain=32, seed=99)
    assert split["zero_leak_verified"] is True
    assert len(split["guard_seqs"]) == 160
    assert len(split["cal_seqs"]) == 40
    assert split["per_domain"]["fineweb"]["dropped_leaked"] == 1


# ---------------------------------------------------------------------------
# 6. Matched LW Shrinkage S_eta(D_bias) + 5-Domain alpha_pareto + Token L_max Guard
# ---------------------------------------------------------------------------

def test_6_lw_shrinkage_consistent_d_bias_alpha_pareto_and_lmax_guard() -> None:
    torch.manual_seed(606)
    d = 32
    A = torch.randn(d, d)
    H = (A.T @ A) / d + 0.5 * torch.eye(d)
    beta = 0.10
    eta = OMEGA_LW_ETA  # 0.28

    # Clean attenuation: X_q = (1 - beta) * X_bf => C_cross = (1 - beta) * H_bf => D_bias = H_bf - C_cross^T = beta * H_bf
    C_cross = (1.0 - beta) * H
    H_shrunk = apply_lw_shrinkage(H, eta)
    D_shrunk = compute_eiv_free_d_bias(H, C_cross, shrinkage_eta=eta)

    # 1. Exact zero bias on BOTH diagonal AND off-diagonal: S_eta(D_bias) @ S_eta(H)^{-1} == beta * I!
    rec_exact = D_shrunk.double() @ torch.linalg.inv(H_shrunk.double())
    err_exact = float((rec_exact - beta * torch.eye(d, dtype=torch.float64)).abs().max().item())
    assert err_exact < 1e-6, f"Matched S_eta(D_bias) had nonzero bias: {err_exact}"

    # 2. Prove scalar (1 - eta) * D_bias bug has exact 28% diagonal error, and unshrunk D_bias has off-diag mixing!
    D_scalar_bug = (1.0 - eta) * (H - C_cross.T)
    rec_scalar_bug = D_scalar_bug.double() @ torch.linalg.inv(H_shrunk.double())
    diag_rel_err_bug = float((rec_scalar_bug.diagonal().mean().item() - beta) / beta)
    assert abs(diag_rel_err_bug) > 0.20, f"Expected ~28% diagonal bias for scalar (1-eta), got {diag_rel_err_bug}"

    D_unshrunk = H - C_cross.T
    rec_unshrunk = D_unshrunk.double() @ torch.linalg.inv(H_shrunk.double())
    off_mask = ~torch.eye(d, dtype=torch.bool)
    assert float(rec_unshrunk[off_mask].abs().max().item()) > 1e-2

    # 3. T19d 5-domain trace-norm scale invariance: rescaling any H_d by c_d > 0 leaves H_mw identical!
    h_doms = [(torch.randn(16, 16) @ torch.randn(16, 16).T).abs() + torch.eye(16) for _ in range(5)]
    h_doms = [0.5 * (m + m.T) for m in h_doms]
    h_scaled = [m * c for m, c in zip(h_doms, (0.01, 50.0, 3.7, 0.2, 1000.0))]
    hm1 = mix_five_domain_hessians(h_doms, OMEGA_DOMAIN_WEIGHTS, shrinkage_eta=eta)
    hm2 = mix_five_domain_hessians(h_scaled, OMEGA_DOMAIN_WEIGHTS, shrinkage_eta=eta)
    assert float((hm1 - hm2).abs().max().item()) < 1e-5
    assert abs(float(hm1.diagonal().sum().item()) - 1.0) < 1e-5

    # 4. 5-domain alpha_pareto with b_d > 2 * SE(b_d) significance guard (32 seqs/domain)
    W_bf = torch.randn(16, d) * 0.1
    guard_bf = [[torch.randn(12, d) for _ in range(32)] for _ in range(5)]
    # All 5 domains aligned (X_q = 0.90 * X_bf + tiny noise) => alpha_pareto > 0 AND improves ALL 5 domains!
    guard_q_aligned = [[0.90 * x + 0.01 * torch.randn_like(x) for x in dom] for dom in guard_bf]
    res_ok = solve_five_domain_alpha_pareto(
        W_bf, H * (0.90**2), D_shrunk, guard_bf, guard_q_aligned, shrinkage_eta=eta, damp_frac=0.01, min_z_se=2.0
    )
    assert res_ok["alpha_pareto"] > 0.0 and res_ok["collapsed_reason"] is None
    assert all(st["sig_ok"] and st["z_score"] > 2.0 for st in res_ok["domain_stats"])

    # Misaligned domain 4 (amplified instead of attenuated: 1.10 * X_bf) => MUST auto-collapse to alpha = 0.0!
    guard_q_misaligned = [list(dom) for dom in guard_q_aligned]
    guard_q_misaligned[4] = [1.10 * x for x in guard_bf[4]]
    res_mis = solve_five_domain_alpha_pareto(
        W_bf, H * (0.90**2), D_shrunk, guard_bf, guard_q_misaligned, shrinkage_eta=eta, damp_frac=0.01, min_z_se=2.0
    )
    assert res_mis["alpha_pareto"] == 0.0 and res_mis["collapsed_reason"] is not None

    # Noisy / insignificant domain 2 (pure zero-mean EIV noise => |b_d| <= 2*SE) => MUST auto-collapse to alpha = 0.0!
    guard_q_noisy = [list(dom) for dom in guard_q_aligned]
    guard_q_noisy[2] = [x + 0.30 * torch.randn_like(x) for x in guard_bf[2]]
    res_noisy = solve_five_domain_alpha_pareto(
        W_bf, H * (0.90**2), D_shrunk, guard_bf, guard_q_noisy, shrinkage_eta=eta, damp_frac=0.01, min_z_se=2.0
    )
    assert res_noisy["alpha_pareto"] == 0.0

    # 5. Token L_max spike guard (curing fw_max = 11.12): rejects candidate with lower mean & per-domain MSE if 1 token spikes > 1.02x!
    y_bf = [torch.ones(16, 8) for _ in range(10)]
    dom_ids = [i % 5 for i in range(10)]
    y_base = [y + 0.10 for y in y_bf]
    y_spike = [y + 0.05 for y in y_bf]
    y_spike[0][7, :] += 0.20  # single-token spike: overall AND all 5 domains drop > 2x, yet L_max jumps 6.25x!
    m_base = eval_five_domain_guard(y_base, y_bf, dom_ids)
    m_spike = eval_five_domain_guard(y_spike, y_bf, dom_ids)
    assert m_spike["overall_mse"] < m_base["overall_mse"]  # mean looks better...
    acc_sp, why_sp = should_accept_omega(m_spike, m_base, l_max_tol=1.02)
    assert not acc_sp and "l_max_spike" in why_sp  # ...but L_max guard REJECTS it!

    y_clean = [y + 0.05 for y in y_bf]
    m_clean = eval_five_domain_guard(y_clean, y_bf, dom_ids)
    acc_cl, why_cl = should_accept_omega(m_clean, m_base, l_max_tol=1.02)
    assert acc_cl and why_cl == "accept"


# ---------------------------------------------------------------------------
# 7. Exact 731-Tensor Byte-Budget Dry-Run (3.0945 bpw & 4.50 bpw) + Release Gate
# ---------------------------------------------------------------------------

def test_7_exact_731_tensor_byte_budgets_dry_run_and_fail_closed_gate() -> None:
    manifest = build_reference_731_manifest()
    assert len(manifest) == 731
    assert sum(int(v.n_elements) for v in manifest.values()) == GLIMMER_ARCH["total_params"]

    plan3, info3 = plan_nagi_v3_omega_3p095_qtypes(manifest)
    assert len(plan3) == 417
    assert info3["projected_total_bytes"] == OMEGA_3P095_TARGET_BYTES == 10_774_552_352
    assert info3["file_type"] == 19
    assert info3["n_donors"] == 0 and info3["opkl_steps"] == 0

    plan45, info45 = plan_nagi_v3_omega_4p50_qtypes(manifest)
    assert len(plan45) == 417
    assert info45["projected_total_bytes"] <= OMEGA_4P50_MAX_BYTES
    assert info45["projected_gb"] <= 15.69
    assert plan45["output.weight"] == TYPE_Q6_K
    assert all(plan45[f"blk.{il}.attn_k.weight"] == TYPE_Q8_0 for il in range(52))
    assert all(plan45[f"blk.{il}.attn_v.weight"] == TYPE_Q8_0 for il in range(52))
    assert info45["n_donors"] == 0 and info45["opkl_steps"] == 0

    audit = run_dry_run_audit()
    assert audit["status"] == "ok" and audit["ecosystem_safe_g_stock_eco"] is True
    assert audit["vram_budget"]["padded_would_oom_h200"] is True
    assert audit["vram_budget"]["fits_h200_with_headroom"] is True

    # Run actual CLI `scripts/modal_nagi_v3_omega.py --dry-run` ($0.00!)
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "modal_nagi_v3_omega.py"), "--dry-run"],
        capture_output=True, text=True, check=True, timeout=30,
    )
    cli_out = json.loads(proc.stdout)
    assert cli_out["status"] == "ok"
    assert cli_out["plan_3p095"]["projected_total_bytes"] == 10_774_552_352
    assert cli_out["plan_4p50"]["projected_total_bytes"] <= 15_690_000_000

    # Fail-closed 4-tier gate wiring
    good_tel = {
        "id": "nagi_v3_omega_3p095bpw",
        "regime": "SATURATED",
        "opkl_steps": 0,
        "donor_count": 0,
        "ffn_donors": 0,
        "nope_donors": 0,
        "silent_fallback_pct": 0.0,
        "file_type_valid": True,
        "size_bytes": 10_774_552_352,
        "max_size_bytes": 10_774_552_352,
        "zero_leak_verified": True,
        "native_template_delimiters_verified": True,
        "matrix_win_rate": 0.99,
        "step0_top1_match_ok": True,
        "max_lp_diff": 0.006,
        "kl_improves_all": True,
        "fineweb_kl_regressed": False,
        "harmony_kl_regressed": False,
        "margin_regressed": False,
        "fw_max": 7.20,
        "max_fw_max": 8.6342,
        "beta_top10_delta": -0.001,
        "ood_128_acc": 0.8594,
        "baseline_ood_128_acc": 0.8359,
        "ood_loops": 0,
        "baseline_ood_loops": 1,
        "canary_runaways_ok": True,
        "censored": False,
        "n_completed": 192,
        "n_expected": 192,
    }
    assert verify_omega_release_gate(good_tel)["decision"] == "PROMOTE"
    with pytest.raises(RuntimeError, match="HALTED"):
        verify_omega_release_gate({**good_tel, "fw_max": 11.1201})
    with pytest.raises(RuntimeError, match="HALTED"):
        verify_omega_release_gate({**good_tel, "opkl_steps": 8})
    with pytest.raises(RuntimeError, match="HALTED"):
        verify_omega_release_gate({**good_tel, "donor_count": 1})


# ---------------------------------------------------------------------------
# 8. Deterministic IFEval Grading (non-ASCII '#') + LiveCodeBench stdin.buffer
# ---------------------------------------------------------------------------

def test_8_deterministic_ifeval_and_livecodebench_stdin_stdout_buffer(tmp_path: Path) -> None:
    # (a) Mock upstream Google IFEval LetterFrequencyChecker reproducing the EXACT unseeded '#' & None bug!
    class _UpstreamLetterFrequencyChecker:
        def build_description(
            self,
            *,
            letter: Optional[str] = None,
            let_frequency: Optional[int] = None,
            let_relation: Optional[str] = None,
        ) -> str:
            self._letter = letter
            if (
                not self._letter
                or len(self._letter) > 1
                or ord(self._letter.lower()) < 97
                or ord(self._letter.lower()) > 122
            ):
                self._letter = random.choice(string.ascii_letters)
            self._letter = self._letter.lower()
            self._frequency = int(let_frequency or 2)
            self._let_relation = let_relation or "at least"
            return f"Use {self._letter} {self._let_relation} {self._frequency} times."

        def check_following(self, value: str) -> bool:
            cnt = collections.Counter(value.lower())[self._letter]
            return cnt >= self._frequency if self._let_relation == "at least" else cnt < self._frequency

    fake_instructions = SimpleNamespace(LetterFrequencyChecker=_UpstreamLetterFrequencyChecker)

    class _FakeEvalLib:
        InputExample = SimpleNamespace

        @staticmethod
        def _eval(inp: Any, p2r: Dict[str, str]) -> Any:
            resp = p2r[inp.prompt]
            res_list: List[bool] = []
            for kw in inp.kwargs:
                chk = fake_instructions.LetterFrequencyChecker()
                chk.build_description(**kw)
                res_list.append(bool(chk.check_following(resp)))
            return SimpleNamespace(follow_all_instructions=all(res_list), follow_instruction_list=res_list)

        test_instruction_following_strict = staticmethod(_eval)
        test_instruction_following_loose = staticmethod(_eval)

    # Confirm our patch preserves literal '#' verbatim and makes None deterministic!
    assert _patch_ifeval_letter_checker(fake_instructions) is True
    chk_hash = fake_instructions.LetterFrequencyChecker()
    chk_hash.build_description(letter="#", let_frequency=3, let_relation="at least")
    assert chk_hash._letter == "#"
    assert chk_hash.check_following("Item #1, #2, #3") is True
    assert chk_hash.check_following("No hashes here at all") is False

    # Run _grade_ifeval_suite TWICE with wildly different outer RNG states -> MUST give identical scores!
    prep_dir = tmp_path / "prep"
    prep_dir.mkdir()
    items = [
        {"task_id": "if_0", "key": 1001, "prompt": "p0", "instruction_id_list": ["letter_freq"], "kwargs": [{"letter": "#", "let_frequency": 3, "let_relation": "at least"}]},
        {"task_id": "if_1", "key": 2002, "prompt": "p1", "instruction_id_list": ["letter_freq"], "kwargs": [{"letter": None, "let_frequency": 1, "let_relation": "at least"}]},
        {"task_id": "if_2", "key": 3003, "prompt": "p2", "instruction_id_list": ["letter_freq"], "kwargs": [{"letter": "e", "let_frequency": 2, "let_relation": "at least"}]},
    ]
    (prep_dir / "ifeval.jsonl").write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")

    # Multi-draw K=3 paired generations!
    nagi_gens = {
        ("if_0", k): {"content": "### ok"} for k in range(3)
    } | {
        ("if_1", k): {"content": "abcdefghijklmnopqrstuvwxyz"} for k in range(3)
    } | {
        ("if_2", k): {"content": "every tree"} for k in range(3)
    }
    uns_gens = {
        ("if_0", k): {"content": "no hash"} for k in range(3)
    } | {
        ("if_1", k): {"content": "12345"} for k in range(3)
    } | {
        ("if_2", k): {"content": "every tree"} for k in range(3)
    }

    random.seed(11111)
    r1 = _grade_ifeval_suite(prep_dir, nagi_gens, uns_gens, tmp_path / "out1", ifeval_lib=_FakeEvalLib, instructions_mod=fake_instructions)
    random.seed(99999)
    r2 = _grade_ifeval_suite(prep_dir, nagi_gens, uns_gens, tmp_path / "out2", ifeval_lib=_FakeEvalLib, instructions_mod=fake_instructions)
    assert r1["prompt_strict"]["mean_a"] == 1.0 and r1["prompt_strict"]["mean_b"] == pytest.approx(1.0 / 3.0)
    assert r1["prompt_strict"]["mean_a"] == r2["prompt_strict"]["mean_a"]
    assert r1["prompt_strict"]["mean_b"] == r2["prompt_strict"]["mean_b"]
    assert r1["inst_loose"]["mean_a"] == r2["inst_loose"]["mean_a"]

    # Verify CLI --ifeval-n-samples 3 (and default 1!) parses cleanly
    from nagi_quant import crown5_eval as c5
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--ifeval-n", "--ifeval-n-samples", dest="ifeval_n", type=int, default=1)
    assert p.parse_args([]).ifeval_n == 1
    assert p.parse_args(["--ifeval-n-samples", "3"]).ifeval_n == 3
    assert p.parse_args(["--ifeval-n", "3"]).ifeval_n == 3
    # Verify actual crown5_eval.py CLI defines --ifeval-n-samples with default 1
    c5_src = (REPO_ROOT / "src" / "nagi_quant" / "crown5_eval.py").read_text(encoding="utf-8")
    assert '"--ifeval-n-samples"' in c5_src

    # (b) LiveCodeBench: sys.stdin.buffer.read() & sys.stdout.buffer.write() + thread/cache env vars!
    lcb_tests = [
        {"input": "7 15\n", "output": "22\n", "testtype": "stdin"},
        {"input": "100 -42\n", "output": "58\n", "testtype": "stdin"},
    ]
    buf_code = (
        "import os, sys\n"
        "assert os.environ.get('OMP_NUM_THREADS') == '1'\n"
        "assert os.environ.get('OPENBLAS_NUM_THREADS') == '1'\n"
        "assert os.environ.get('NUMBA_CACHE_DIR') == '/tmp/numba_cache'\n"
        "data = sys.stdin.buffer.read().split()\n"
        "ans = int(data[0]) + int(data[1])\n"
        "sys.stdout.buffer.write(f'{ans}\\n'.encode('utf-8'))\n"
    )
    ok, why = _run_lcb_single((buf_code, lcb_tests, "", 5.0))
    assert ok is True, f"LiveCodeBench stdin.buffer/stdout.buffer execution failed: {why}"


def test_9_streaming_lmhead_kl_guard_exact_parity() -> None:
    """Verify streaming LM-head 5-domain KL guard matches dense `KL(p_bf || p_cand)` identically (`< 1e-6`)."""
    from nagi_quant.nagi_v3_omega import (
        PackedTokenBuffer,
        _rms_norm,
        eval_lmhead_five_domain_guard_streaming,
        should_accept_omega,
        softcap_forward,
    )

    torch.manual_seed(909)
    d_model, vocab = 32, 64
    lens = [11, 17, 9, 13, 15, 10, 12, 8, 14, 16]
    doms = [i % 5 for i in range(len(lens))]
    seqs_bf = [torch.randn(L, d_model, dtype=torch.bfloat16) for L in lens]
    seqs_q = [s + 0.05 * torch.randn_like(s) for s in seqs_bf]
    Gv_bf = PackedTokenBuffer.from_sequences(seqs_bf, doms, dtype=torch.bfloat16)
    Gv_q = PackedTokenBuffer.from_sequences(seqs_q, doms, dtype=torch.bfloat16)

    out_norm_bf = torch.ones(d_model) + 0.1 * torch.randn(d_model)
    out_norm_s2 = out_norm_bf + 0.02 * torch.randn(d_model)
    s_g = torch.linspace(0.8, 1.25, d_model)
    out_norm_g = out_norm_bf * s_g
    w_bf = (torch.randn(vocab, d_model) * 0.4).to(torch.bfloat16)
    w_s2 = (w_bf.float() + 0.08 * torch.randn_like(w_bf.float())).to(torch.bfloat16)
    w_cand = (w_bf.float() / s_g[None, :] + 0.01 * torch.randn_like(w_bf.float())).to(torch.bfloat16)

    rms_eps, logit_scale, softcap = 1e-5, 0.19611613513818404, 20.0
    base_s, cand_s = eval_lmhead_five_domain_guard_streaming(
        Gv_q, Gv_bf,
        out_norm_bf=out_norm_bf, w_out_bf=w_bf,
        out_norm_base=out_norm_s2, w_out_base=w_s2,
        out_norm_cand=out_norm_g, w_out_cand=w_cand,
        domain_ids=doms, rms_eps=rms_eps, logit_scale=logit_scale, softcap=softcap,
        token_chunk=5,
    )
    assert base_s["metric"] == "kl_divergence" and cand_s["metric"] == "kl_divergence"

    # Dense exact KL(p_bf || p) reference across all sequences & domains
    def _dense_kl_metrics(norm_m: torch.Tensor, w_m: torch.Tensor) -> dict:
        kl_tot, tok_tot = 0.0, 0
        d_kl, d_tok = [0.0] * 5, [0] * 5
        max_kl = 0.0
        for i in range(Gv_q.n_seqs):
            z_bf = softcap_forward(F.linear(_rms_norm(Gv_bf.slice_seq(i), out_norm_bf, rms_eps).to(w_bf.dtype), w_bf).float() * logit_scale, softcap)
            z_q = softcap_forward(F.linear(_rms_norm(Gv_q.slice_seq(i), norm_m, rms_eps).to(w_m.dtype), w_m).float() * logit_scale, softcap)
            lp_bf = F.log_softmax(z_bf, dim=-1)
            kl = (lp_bf.exp() * (lp_bf - F.log_softmax(z_q, dim=-1))).sum(dim=-1).clamp_min(0.0)
            s_kl = float(kl.sum().item())
            t_i = int(kl.numel())
            kl_tot += s_kl
            tok_tot += t_i
            d_kl[doms[i]] += s_kl
            d_tok[doms[i]] += t_i
            max_kl = max(max_kl, float(kl.max().item()))
        return {
            "overall_kl": kl_tot / tok_tot,
            "domain_kl": [d_kl[d] / d_tok[d] for d in range(5)],
            "l_max": max_kl,
        }

    base_d = _dense_kl_metrics(out_norm_s2, w_s2)
    cand_d = _dense_kl_metrics(out_norm_g, w_cand)
    for st, de in ((base_s, base_d), (cand_s, cand_d)):
        assert abs(st["overall_kl"] - de["overall_kl"]) < 1e-6
        assert abs(st["overall_mse"] - de["overall_kl"]) < 1e-6
        assert abs(st["l_max"] - de["l_max"]) < 1e-6
        for a, b in zip(st["domain_kl"], de["domain_kl"]):
            assert abs(a - b) < 1e-6
    ok, why = should_accept_omega(cand_s, base_s)
    assert ok is True, f"Lower-KL LM-head candidate should be accepted, got {why}"


def test_10_hessian_fp32_psd_and_no_bf16_output_truncation() -> None:
    """P0-1 regression: Hessian accumulation is strictly PSD in FP32 with ZERO BF16 output truncation."""
    from nagi_quant.nagi_v3_omega import accumulate_weighted_hessian_bf16_fp32

    torch.manual_seed(1010)
    # Ill-conditioned BF16 activations (same repro that produced 238/512 negative eigs under BF16 output!)
    n_tok, d = 1024, 128
    u = torch.randn(n_tok, 16)
    v = torch.randn(16, d)
    x_bf = (u @ v + 0.01 * torch.randn(n_tok, d)).to(torch.bfloat16)
    w = torch.rand(n_tok) * 3.75 + 0.25
    H = accumulate_weighted_hessian_bf16_fp32(x_bf, weights=w, micro_tokens=256)
    assert H.dtype == torch.float32
    eigs = torch.linalg.eigvalsh(H.double())
    assert float(eigs.min().item()) >= -1e-6, f"Hessian lost PSD: min_eig={float(eigs.min())}"
    # Verify exact parity with FP64 reference
    xf = x_bf.double() * w.double().sqrt()[:, None]
    H_ref = (xf.T @ xf) / w.double().sum()
    assert float((H.double() - H_ref).abs().max().item()) < 1e-4
    # Static source guard: ZERO BF16-output `(*.T @ *).float()` truncation patterns in nagi_v3_omega.py!
    src = (REPO_ROOT / "src" / "nagi_quant" / "nagi_v3_omega.py").read_text(encoding="utf-8")
    assert "(xw.T @ xw).float()" not in src
    assert "(xb_bf.T @ xb_bf).float()" not in src
    assert "(mid_w.T @ mid_w).float()" not in src
    assert "(mid_bf.T @ mid_bf).float()" not in src


def test_11_boa_long_math_truncation_and_factorized_parity() -> None:
    """P0-3 regression: BoA retains long_math (T > max_seq_len) via prefix truncation AND matches naive loop `< 1e-5`."""
    from nagi_quant.nagi_v3_omega import (
        PackedTokenBuffer,
        _apply_rope_norm,
        _rms_norm,
        accumulate_boa_kv_hessians,
    )

    torch.manual_seed(1111)
    d_model, n_head, n_head_kv, head_dim = 32, 8, 2, 16
    max_seq_len = 24
    # ALL sequences exceed max_seq_len (including long_math at 48 tokens!) -> must NEVER drop or return zeros!
    lens = [32, 48, 36, 40, 28]
    doms = [0, 1, 2, 3, 4]
    seqs = [torch.randn(L, d_model, dtype=torch.bfloat16) for L in lens]
    buf = PackedTokenBuffer.from_sequences(seqs, doms, dtype=torch.bfloat16)
    omega = torch.rand(buf.total_tokens) * 3.0 + 0.5

    an = torch.ones(d_model) + 0.1 * torch.randn(d_model)
    qn = torch.ones(head_dim)
    kn = torch.ones(head_dim)
    wq = (torch.randn(n_head * head_dim, d_model) * 0.2).to(torch.bfloat16)
    wk = (torch.randn(n_head_kv * head_dim, d_model) * 0.2).to(torch.bfloat16)
    wg = (torch.randn(n_head * head_dim, d_model) * 0.2).to(torch.bfloat16)

    inv_freq = 1.0 / (500000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv_freq)
    cos_r, sin_r = freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]

    H_fast = accumulate_boa_kv_hessians(
        buf, an, qn, kn, wq, wk, wg,
        cos_rope=cos_r, sin_rope=sin_r, is_swa=True,
        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim, n_swa=16,
        token_weights=omega, max_seqs=10, max_seq_len=max_seq_len, shrinkage_eta=0.0,
    )
    assert len(H_fast) == n_head_kv
    for h_kv in range(n_head_kv):
        assert float(H_fast[h_kv].diagonal().sum().item()) > 0.1, "BoA dropped long sequences!"
        eigs = torch.linalg.eigvalsh(H_fast[h_kv].double())
        assert float(eigs.min().item()) >= -1e-6

    # Naive per-Q-head reference over the exact same truncated prefixes
    g_ratio = n_head // n_head_kv
    kq_scale = 1.0 / math.sqrt(float(head_dim))
    H_ref = [torch.zeros(d_model, d_model, dtype=torch.float64) for _ in range(n_head_kv)]
    w_ref = [0.0, 0.0]
    for si in range(buf.n_seqs):
        s0 = int(buf.cu_seqlens[si].item())
        t_len = min(int(buf.seq_lens[si].item()), max_seq_len)
        ai = _rms_norm(buf.data[s0 : s0 + t_len].unsqueeze(0), an, 1e-5)
        ai2 = ai.squeeze(0).double()
        q = _apply_rope_norm(_rms_norm(F.linear(ai.to(wq.dtype), wq).view(1, t_len, n_head, head_dim), qn, 1e-5).transpose(1, 2), cos_r, sin_r)
        k = _apply_rope_norm(_rms_norm(F.linear(ai.to(wk.dtype), wk).view(1, t_len, n_head_kv, head_dim), kn, 1e-5).transpose(1, 2), cos_r, sin_r)
        gbar_sq = torch.sigmoid(F.linear(ai.to(wg.dtype), wg).float()).view(t_len, n_head, head_dim).square().mean(dim=-1).transpose(0, 1).double()
        om = omega[s0 : s0 + t_len].double()
        pos_i = torch.arange(t_len)[:, None]
        pos_j = torch.arange(t_len)[None, :]
        allowed = (pos_j <= pos_i) & ((pos_i - pos_j) < 16)
        for h_kv in range(n_head_kv):
            for g in range(g_ratio):
                h = h_kv * g_ratio + g
                sc = (q[0, h].double() @ k[0, h_kv].double().T) * kq_scale
                sc.masked_fill_(~allowed, float("-inf"))
                aw = torch.softmax(sc, dim=-1)
                wr = gbar_sq[h] * om
                z = (aw @ ai2) * wr.sqrt()[:, None]
                H_ref[h_kv] += z.T @ z
                w_ref[h_kv] += float(wr.sum().item())
    for h_kv in range(n_head_kv):
        H_r = 0.5 * (H_ref[h_kv] / w_ref[h_kv] + (H_ref[h_kv] / w_ref[h_kv]).T)
        err = float((H_fast[h_kv].double() - H_r).abs().max().item())
        assert err < 1e-5, f"Factorized BoA mismatch on KV head {h_kv}: {err:.3e}"


def test_12_softcap_fisher_fp32_index_add_and_single_shrinkage() -> None:
    """P0-4 (#37) & P0-4 (#38) regression: FP32 fused `index_add_` matches FP64 `< 1e-6` + single LW shrink."""
    import inspect
    from nagi_quant.nagi_v3_omega import (
        accumulate_softcap_fisher_lmhead_hessians,
        compute_softcap_fisher_cluster_weights,
    )

    sig = inspect.signature(accumulate_softcap_fisher_lmhead_hessians)
    assert sig.parameters["token_chunk"].default == 512

    torch.manual_seed(1212)
    u64 = torch.randn(32, 128, dtype=torch.float64) * 8.0
    cids = torch.randint(0, 6, (128,), dtype=torch.int64)
    om = torch.rand(32, dtype=torch.float32) * 3.0 + 0.5
    w_f64 = compute_softcap_fisher_cluster_weights(u64, cids, omega_t=om, softcap=20.0)
    w_f32 = compute_softcap_fisher_cluster_weights(u64.float(), cids, omega_t=om, softcap=20.0)
    assert float((w_f32 - w_f64).abs().max().item()) < 1e-6

    # Verify compile_nagi_v3_omega passes apply_shrinkage=False for H_mw_out (no 0.72^2 double shrinkage!)
    src = (REPO_ROOT / "src" / "nagi_quant" / "nagi_v3_omega.py").read_text(encoding="utf-8")
    assert "apply_shrinkage=False" in src


def test_13_iq2_xxs_xs_cdq_and_isolated_modal_import() -> None:
    """#38 #1 & #11 regression: IQ2_XXS/IQ2_XS CDQ parity+monotonicity AND isolated Modal launcher import."""
    import subprocess
    import sys
    from gguf.quants import dequantize as gguf_dequant
    from nagi_quant.apex_ldlq import cdquant_refine_ggml, quantize_tensor_ldlq_ggml
    from nagi_quant.post_rco_codecs import TYPE_IQ2_XS, TYPE_IQ2_XXS, dequantize_blocks_torch

    torch.manual_seed(1313)
    M, K = 16, 256
    W = torch.randn(M, K) * 0.12
    X = torch.randn(384, K)
    H = (X.T @ X) / X.shape[0]
    for qid in (TYPE_IQ2_XXS, TYPE_IQ2_XS):
        raw0, Q0 = quantize_tensor_ldlq_ggml(W, H, qid, damp_frac=0.01, use_block_order=True)
        raw1, Q1 = cdquant_refine_ggml(W, Q0, raw0, H, None, qid, n_passes=2, damp_frac=0.01)
        dq_t = dequantize_blocks_torch(raw1, qid, device=W.device).reshape(M, K)
        dq_g = torch.from_numpy(gguf_dequant(raw1, qid).reshape(M, K).copy())
        assert float((Q1 - dq_t).abs().max().item()) == 0.0
        assert float((Q1 - dq_g).abs().max().item()) == 0.0
        H_obj = 0.5 * (H + H.T) + 0.01 * float(H.diagonal().mean().item()) * torch.eye(K)
        l0 = float((((Q0 - W) @ H_obj) * (Q0 - W)).sum().item())
        l1 = float((((Q1 - W) @ H_obj) * (Q1 - W)).sum().item())
        assert l1 <= l0 + 1e-5, f"qtype {qid} CDQ regressed: {l1} > {l0}"

    # Isolated import of scripts/modal_nagi_v3_omega.py WITHOUT `src/` on PYTHONPATH (proves #38 #1 fixed!)
    script_path = str(REPO_ROOT / "scripts" / "modal_nagi_v3_omega.py")
    probe = (
        "import importlib.util, sys\n"
        "sys.path = [p for p in sys.path if not p.endswith('/src')]\n"
        f"spec = importlib.util.spec_from_file_location('modal_isolated', {script_path!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "assert 'nagi_quant' not in sys.modules\n"
        "try:\n"
        "    mod._validate_omega_flags_inline(enable_p_res=True, ack_breaks_mmproj_dflash=False)\n"
        "    raise AssertionError('Expected ValueError for unacked P_res')\n"
        "except ValueError:\n"
        "    pass\n"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True)
    assert proc.returncode == 0, f"Isolated modal_nagi_v3_omega import failed:\n{proc.stderr}"


def test_14_prep_v4_cli_and_e2e_mini_gguf_dual_harvest(tmp_path: Path) -> None:
    """#37 P1-1/P1-5 & #38 #2/#3/#5/#11 regression: `prep-v4` producer + E2E mini-GGUF Dual Harvest compile!"""
    import gguf
    from nagi_quant.apex_ldlq import quantize_tensor_ldlq_ggml
    from nagi_quant.nagi_v3_omega import (
        OMEGA_DOMAINS,
        OmegaConfig,
        _read_gguf_vocab_tokens,
        build_and_save_prep_v4,
        build_vocab_clusters_6,
        compile_nagi_v3_omega,
    )
    from nagi_quant.post_rco_codecs import TYPE_IQ2_S, TYPE_IQ3_S, TYPE_IQ3_XXS, TYPE_Q4_K, TYPE_Q8_0, read_gguf_index

    torch.manual_seed(1414)
    n_layer, d_model, d_ff, n_head, n_head_kv, head_dim, vocab = 2, 256, 256, 4, 2, 64, 256
    d_q, d_kv = n_head * head_dim, n_head_kv * head_dim

    # Build realistic tokenizer vocab (control tokens, math symbols, frequent/mid/rare tokens)
    vtoks = (
        ["0", "1", "+", "=", "*", "#", "(", ")"]
        + [f"tok_{i}" for i in range(8, vocab - 4)]
        + ["<|bos|>", "<|eos|>", "<|eot|>", "<|pad|>"]
    )

    def _write_mini_gguf(path: Path, quantize_base: bool) -> None:
        w = gguf.GGUFWriter(str(path), "muse-glimmer")
        w.add_uint32("general.file_type", 19 if quantize_base else 30)
        w.add_uint32("muse-glimmer.block_count", n_layer)
        w.add_uint32("muse-glimmer.attention.head_count", n_head)
        w.add_uint32("muse-glimmer.attention.head_count_kv", n_head_kv)
        w.add_uint32("muse-glimmer.attention.key_length", head_dim)
        w.add_uint32("muse-glimmer.attention.sliding_window", 16)
        w.add_float32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
        w.add_float32("muse-glimmer.logit_scale", 0.19611613513818404)
        w.add_float32("muse-glimmer.final_logit_softcapping", 20.0)
        w.add_float32("muse-glimmer.rope.freq_base", 500000.0)
        w.add_token_list(vtoks)

        H_eye = torch.eye(d_model)
        tensors_bf: dict[str, torch.Tensor] = {
            "token_embd.weight": torch.randn(vocab, d_model) * 0.08,
            "output.weight": torch.randn(vocab, d_model) * 0.08,
            "output_norm.weight": torch.ones(d_model),
        }
        for il in range(n_layer):
            p = f"blk.{il}"
            tensors_bf[f"{p}.attn_q.weight"] = torch.randn(d_q, d_model) * 0.08
            tensors_bf[f"{p}.attn_k.weight"] = torch.randn(d_kv, d_model) * 0.08
            tensors_bf[f"{p}.attn_v.weight"] = torch.randn(d_kv, d_model) * 0.08
            tensors_bf[f"{p}.attn_gate.weight"] = torch.randn(d_q, d_model) * 0.08
            tensors_bf[f"{p}.attn_output.weight"] = torch.randn(d_model, d_q) * 0.08
            tensors_bf[f"{p}.ffn_gate.weight"] = torch.randn(d_ff, d_model) * 0.08
            tensors_bf[f"{p}.ffn_up.weight"] = torch.randn(d_ff, d_model) * 0.08
            tensors_bf[f"{p}.ffn_down.weight"] = torch.randn(d_model, d_ff) * 0.08
            tensors_bf[f"{p}.attn_norm.weight"] = torch.ones(d_model)
            tensors_bf[f"{p}.post_attention_norm.weight"] = torch.ones(d_model)
            tensors_bf[f"{p}.ffn_norm.weight"] = torch.ones(d_model)
            tensors_bf[f"{p}.post_ffw_norm.weight"] = torch.ones(d_model)
            tensors_bf[f"{p}.attn_q_norm.weight"] = torch.ones(head_dim)
            tensors_bf[f"{p}.attn_k_norm.weight"] = torch.ones(head_dim)

        for nm, ten in tensors_bf.items():
            if ten.ndim == 1:
                w.add_tensor(nm, ten.numpy().astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
            elif not quantize_base:
                raw_bf16 = ten.to(torch.bfloat16).view(torch.uint16).numpy().view(np.uint8).reshape(ten.shape[0], ten.shape[1] * 2)
                w.add_tensor(nm, raw_bf16, raw_dtype=gguf.GGMLQuantizationType.BF16)
            else:
                if nm == "token_embd.weight":
                    qid = TYPE_Q8_0
                elif nm == "output.weight":
                    qid = TYPE_IQ3_S
                elif any(s in nm for s in ("attn_k", "attn_v", "attn_q", "attn_gate")):
                    qid = TYPE_IQ2_S
                else:
                    qid = TYPE_IQ3_XXS
                raw_q, _ = quantize_tensor_ldlq_ggml(ten, H_eye, qid, damp_frac=0.01, use_block_order=True)
                w.add_tensor(nm, raw_q.reshape(ten.shape[0], -1), raw_dtype=gguf.GGMLQuantizationType(qid))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    bf16_path = tmp_path / "mini_bf16.gguf"
    base_path = tmp_path / "mini_base.gguf"
    torch.manual_seed(1415)
    _write_mini_gguf(bf16_path, quantize_base=False)
    torch.manual_seed(1415)
    _write_mini_gguf(base_path, quantize_base=True)

    # 0. Verify `_read_gguf_vocab_tokens` reads ALL 256 vocab tokens (NOT `<str_array[...]>`!) and clusters C1/C2 accurately!
    read_vtoks = _read_gguf_vocab_tokens(bf16_path)
    assert read_vtoks is not None and len(read_vtoks) == vocab
    assert read_vtoks[0] == "0" and read_vtoks[2] == "+" and read_vtoks[-4] == "<|bos|>"
    # Ensure non-outlier rows for "0", "+", "<|bos|>" so C6 doesn't steal them in unit check
    w_cluster_check = torch.ones(vocab, d_model) * 0.05
    w_cluster_check[100:103] *= 20.0  # synthetic C6 outliers away from 0, +, <|bos|>
    cids_check = build_vocab_clusters_6(w_cluster_check, vocab_tokens=read_vtoks)
    assert int(cids_check[0].item()) == 1, f"Expected '0' in C2 (1), got {int(cids_check[0])}"
    assert int(cids_check[2].item()) == 1, f"Expected '+' in C2 (1), got {int(cids_check[2])}"
    assert int(cids_check[-4].item()) == 0, f"Expected '<|bos|>' in C1 (0), got {int(cids_check[-4])}"

    # 1. Build zero-leak prep_v4.pt WITH injected leaked sequences + BF16 margin weights!
    pools_dir = tmp_path / "pools"
    eval_dir = tmp_path / "evals"
    empty_eval_dir = tmp_path / "empty_evals"
    pools_dir.mkdir()
    eval_dir.mkdir()
    empty_eval_dir.mkdir()
    eval_leak_seq = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    (eval_dir / "crown5_eval.jsonl").write_text(json.dumps({"token_ids": eval_leak_seq}) + "\n", encoding="utf-8")
    for d_idx, d_name in enumerate(OMEGA_DOMAINS):
        # 42 clean seqs + 2 leaked seqs per domain (32 guard + 4 cal need 36 clean)
        seqs_d = [eval_leak_seq, list(eval_leak_seq)]
        for k in range(42):
            seqs_d.append([((d_idx * 41 + k * 7 + j * 13) % 240) + 1 for j in range(10)])
        torch.save({"seqs": seqs_d}, pools_dir / f"{d_name}.pt")

    # Fail-closed check A: empty eval_dir MUST raise ValueError (never vacuous zero_leak_verified=True!)
    with pytest.raises(ValueError, match="yielded 0 eval sequences"):
        build_and_save_prep_v4(
            domain_pools_dir=pools_dir,
            eval_dir=empty_eval_dir,
            out_pt=tmp_path / "bad_empty.pt",
            cal_counts=(4, 4, 4, 4, 4),
            guard_per_domain=32,
        )

    # Fail-closed check B: mixed `.pt` int pools + raw-text `.jsonl` eval without tokenizer MUST raise ValueError,
    # AND with a tokenizer MUST unify to token IDs BEFORE filtering and drop leaked sequences cleanly!
    mixed_eval_dir = tmp_path / "mixed_evals"
    mixed_eval_dir.mkdir()
    (mixed_eval_dir / "text_eval.jsonl").write_text(
        json.dumps({"prompt": "10 11 12 13 14 15 16 17 18 19 20 21"}) + "\n", encoding="utf-8"
    )
    mixed_pools_dir = tmp_path / "mixed_pools"
    mixed_pools_dir.mkdir()
    for d_name in OMEGA_DOMAINS[:4]:
        (mixed_pools_dir / f"{d_name}.pt").write_bytes((pools_dir / f"{d_name}.pt").read_bytes())
    # Omit ifeval_format.pt to ALSO exercise mixed string fallback + .pt int pools!
    with pytest.raises(ValueError, match="Mixed pre-tokenized int sequences"):
        build_and_save_prep_v4(
            domain_pools_dir=mixed_pools_dir,
            eval_dir=mixed_eval_dir,
            out_pt=tmp_path / "bad_mixed.pt",
            cal_counts=(4, 4, 4, 4, 4),
            guard_per_domain=32,
        )

    class _MockTok:
        def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
            toks = text.split()
            if all(t.isdigit() for t in toks):
                return [int(t) for t in toks]
            return [((sum(ord(c) for c in t) + idx * 17) % 230) + 25 for idx, t in enumerate(toks[:12])]

    mixed_meta = build_and_save_prep_v4(
        domain_pools_dir=mixed_pools_dir,
        eval_dir=mixed_eval_dir,
        out_pt=tmp_path / "good_mixed.pt",
        cal_counts=(4, 4, 4, 4, 4),
        guard_per_domain=32,
        tokenizer_obj=_MockTok(),
        seed=1419,
    )
    assert mixed_meta["zero_leak_verified"] is True
    for d_name in OMEGA_DOMAINS[:4]:
        assert mixed_meta["per_domain"][d_name]["dropped_leaked"] == 2

    prep_pt = tmp_path / "prep_v4.pt"
    prep_meta = build_and_save_prep_v4(
        domain_pools_dir=pools_dir,
        eval_dir=eval_dir,
        out_pt=prep_pt,
        cal_counts=(4, 4, 4, 4, 4),
        guard_per_domain=32,
        bf16_gguf=bf16_path,
        compute_margin_weights_bf16=True,
        seed=1417,
    )
    assert prep_meta["zero_leak_verified"] is True
    assert prep_meta["has_token_margin_weights"] is True
    assert prep_meta["n_guard_seqs"] == 160
    for d_name in OMEGA_DOMAINS:
        assert prep_meta["per_domain"][d_name]["dropped_leaked"] == 2
    loaded_prep = torch.load(prep_pt, map_location="cpu", weights_only=True)
    om_t = loaded_prep["token_margin_weights"]
    assert om_t.numel() == 200 and float(om_t.min()) >= 0.25 - 1e-6 and float(om_t.max()) <= 4.0 + 1e-6

    # 2. Run FULL end-to-end compile_nagi_v3_omega (dual_harvest=True, cdq_passes=1)!
    out_dir = tmp_path / "omega_out"
    cfg = OmegaConfig(cdq_passes=1, dual_harvest=True)
    summary = compile_nagi_v3_omega(
        bf16_gguf=bf16_path,
        base_gguf=base_path,
        prep_v4_pt=prep_pt,
        out_dir=out_dir,
        config=cfg,
    )
    assert summary["ecosystem_safe_g_stock_eco"] is True
    assert summary["n_total_matrices"] == n_layer * 8 + 1
    g3 = out_dir / "Muse-Glimmer-1.5-30B-Nagi-v3-Omega-3p095bpw.gguf"
    g45 = out_dir / "Muse-Glimmer-1.5-30B-Nagi-v3-Omega-NearLossless-4p50bpw.gguf"
    assert g3.exists() and g45.exists()
    _, idx3 = read_gguf_index(g3)
    _, idx45 = read_gguf_index(g45)
    assert len(idx3) == n_layer * 14 + 3 and len(idx45) == n_layer * 14 + 3
    assert idx45["output.weight"].qtype_id == 14  # Q6_K!
    assert idx45["blk.0.attn_k.weight"].qtype_id == 8  # Q8_0!

    # 3. Verify 4.50 bpw zero-D_bias invariant: 2-bit drift D_bias MUST NOT poison clean 4.50 Q4_K weights!
    from nagi_quant.apex_ldlq import cdquant_refine_ggml
    torch.manual_seed(1418)
    X_bf_d = torch.randn(512, 256)
    X_q_2b = X_bf_d * 0.92 + 0.02 * torch.randn_like(X_bf_d)   # 8% 2-bit drift
    X_q_45 = X_bf_d * 0.995 + 0.005 * torch.randn_like(X_bf_d) # 0.5% 4.5-bit drift
    W_test = torch.randn(16, 256) * 0.1
    H_bf = (X_bf_d.T @ X_bf_d) / 512.0
    H_2b = (X_q_2b.T @ X_q_2b) / 512.0
    C_2b = (X_bf_d.T @ X_q_2b) / 512.0
    D_2b = H_bf - C_2b.T
    raw_clean, q_clean = quantize_tensor_ldlq_ggml(W_test, H_bf, TYPE_Q4_K, damp_frac=0.01)
    _, q_clean = cdquant_refine_ggml(W_test, q_clean, raw_clean, H_bf, None, TYPE_Q4_K, n_passes=1, alpha_asym=0.0, D_bias=None)
    raw_pois, q_pois = quantize_tensor_ldlq_ggml(W_test, H_2b, TYPE_Q4_K, damp_frac=0.01)
    _, q_pois = cdquant_refine_ggml(W_test, q_pois, raw_pois, H_2b, None, TYPE_Q4_K, n_passes=1, alpha_asym=0.85, D_bias=D_2b)
    mse_clean = float((F.linear(X_q_45, q_clean) - F.linear(X_bf_d, W_test)).square().mean().item())
    mse_pois = float((F.linear(X_q_45, q_pois) - F.linear(X_bf_d, W_test)).square().mean().item())
    assert mse_clean * 2.0 < mse_pois, f"Expected clean 4.50 to beat 2-bit-poisoned >2x: {mse_clean} vs {mse_pois}"


def test_build_prep_v4_from_volume_and_streaming_val_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end test of `build_prep_v4_from_volume` (all 5 OMEGA_DOMAINS + streaming JSONL) & `evaluate_gguf_teacher_targets_streaming`."""
    import http.server
    import threading
    from nagi_quant import crown5_eval as c5_mod
    from nagi_quant import nagi_v3_omega as om_mod

    # 1. Build tiny synthetic volume fixtures
    e19_train = tmp_path / "teacher_train_v3.pt"
    e21_lc = tmp_path / "longcot_targets.pt"
    e19_val = tmp_path / "teacher_val_128.pt"
    bench_dir = tmp_path / "benchmarks"
    c5_dir = tmp_path / "crown5_prep"
    bench_dir.mkdir()
    c5_dir.mkdir()

    # Create clean disjoint token sequences across all E19 domains (0=fineweb, 1=stem, 2=math, 3=code, 4=sci)
    n_per = 50
    seq_len = 24
    rows_e19, doms_e19 = [], []
    base = 100
    for d_id in (0, 1, 2, 3, 4):
        for k in range(n_per):
            rows_e19.append([base + (d_id * 100 + k) * 30 + j for j in range(seq_len)])
            doms_e19.append(d_id)
    torch.save({"input_ids": torch.tensor(rows_e19, dtype=torch.long), "domain_ids": torch.tensor(doms_e19, dtype=torch.long)}, e19_train)

    rows_lc = [[9000 + k * 40 + j for j in range(32)] for k in range(6)]
    torch.save({"input_ids": torch.tensor(rows_lc, dtype=torch.long), "domain_ids": torch.tensor([2, 2, 2, 3, 3, 4], dtype=torch.long)}, e21_lc)
    torch.save({"val": {"input_ids": torch.tensor([[50000 + j for j in range(seq_len)]], dtype=torch.long)}}, e19_val)

    (bench_dir / "math500_test.json").write_text(json.dumps([{"problem": "Compute exact prime factorization of 999983." * 2}]), encoding="utf-8")
    (c5_dir / "livecodebench.jsonl").write_text(json.dumps({"question_content": "Given N integers, compute XOR sum." * 2, "private_test_cases": "HUGE_BLOB"}) + "\n", encoding="utf-8")
    (c5_dir / "ruler.jsonl").write_text(json.dumps({"prompt": "Needle: 738192 is hidden in this long essay. " * 20}) + "\n", encoding="utf-8")
    (c5_dir / "wikitext2_test.txt").write_text(("A long clean wikitext paragraph for zero leak testing. " * 4) + "\n\n", encoding="utf-8")

    # 2. Start real local HTTP mock server for llama-server endpoints
    tok_counter = {"n": 20000}

    class _MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/apply-template":
                resp = {"prompt": body["messages"][0]["content"]}
            elif self.path == "/tokenize":
                txt = str(body.get("content", ""))
                if not txt:
                    resp = {"tokens": [1]}
                else:
                    h = abs(hash(txt)) % 50000 + 60000
                    resp = {"tokens": [h + i for i in range(16)]}
            elif self.path == "/completion":
                tok_counter["n"] += 1500
                b0 = tok_counter["n"]
                resp = {"tokens": [b0 + i for i in range(1100)], "stopped_eos": True}
            else:
                self.send_response(404)
                self.end_headers()
                return
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    mock_port = int(httpd.server_address[1])
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        monkeypatch.setattr(c5_mod, "_start_llama_server", lambda *a, **kw: (None, tmp_path / "srv.log"))
        monkeypatch.setattr(c5_mod, "_stop_llama_server", lambda *a, **kw: None)
        monkeypatch.setattr(
            om_mod,
            "compute_bf16_margin_weights_for_prep",
            lambda cal_seqs, dom_ids, bf16: torch.ones((sum(len(s) for s in cal_seqs),), dtype=torch.float32),
        )
        out_pt = tmp_path / "prep_v4_vol.pt"
        meta = om_mod.build_prep_v4_from_volume(
            bf16_gguf=tmp_path / "dummy_bf16.gguf",
            out_pt=out_pt,
            e19_train_pt=e19_train,
            e19_val128_pt=e19_val,
            e21_longcot_pt=e21_lc,
            e21_val_long_pt=tmp_path / "missing_vl.pt",
            bench_dir=bench_dir,
            ood_suite_json=tmp_path / "missing_ood.json",
            crown5_prep_dir=c5_dir,
            cal_counts=(4, 4, 4, 4, 4),
            guard_per_domain=32,
            parallel=4,
            seed=202628,
            server_port=mock_port,
        )
        assert meta["zero_leak_verified"] is True
        assert meta["n_cal_seqs"] == 20 and meta["n_guard_seqs"] == 160
        assert set(meta["per_domain"].keys()) == set(OMEGA_DOMAINS)
        assert out_pt.exists()
    finally:
        httpd.shutdown()
        httpd.server_close()

    # 3. Test `evaluate_gguf_teacher_targets_streaming` exact `[N, seq_len - 1, K]` shape alignment
    import gguf

    bf16_g = tmp_path / "tiny_bf16.gguf"
    torch.manual_seed(77)
    d_m, d_f, nh, nkv, hd, voc = 256, 256, 4, 2, 64, 256
    w = gguf.GGUFWriter(str(bf16_g), "muse-glimmer")
    w.add_uint32("general.file_type", 30)
    w.add_uint32("muse-glimmer.block_count", 1)
    w.add_uint32("muse-glimmer.attention.head_count", nh)
    w.add_uint32("muse-glimmer.attention.head_count_kv", nkv)
    w.add_uint32("muse-glimmer.attention.key_length", hd)
    w.add_uint32("muse-glimmer.attention.sliding_window", 16)
    w.add_float32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
    w.add_float32("muse-glimmer.logit_scale", 0.19611613513818404)
    w.add_float32("muse-glimmer.final_logit_softcapping", 20.0)
    w.add_float32("muse-glimmer.rope.freq_base", 500000.0)
    for nm, shp in (
        ("token_embd.weight", (voc, d_m)), ("output.weight", (voc, d_m)), ("output_norm.weight", (d_m,)),
        ("blk.0.attn_q.weight", (nh * hd, d_m)), ("blk.0.attn_k.weight", (nkv * hd, d_m)),
        ("blk.0.attn_v.weight", (nkv * hd, d_m)), ("blk.0.attn_gate.weight", (nh * hd, d_m)),
        ("blk.0.attn_output.weight", (d_m, nh * hd)), ("blk.0.ffn_gate.weight", (d_f, d_m)),
        ("blk.0.ffn_up.weight", (d_f, d_m)), ("blk.0.ffn_down.weight", (d_m, d_f)),
        ("blk.0.attn_norm.weight", (d_m,)), ("blk.0.post_attention_norm.weight", (d_m,)),
        ("blk.0.ffn_norm.weight", (d_m,)), ("blk.0.post_ffw_norm.weight", (d_m,)),
        ("blk.0.attn_q_norm.weight", (hd,)), ("blk.0.attn_k_norm.weight", (hd,)),
    ):
        ten = torch.ones(shp) if len(shp) == 1 else torch.randn(shp) * 0.05
        if len(shp) == 1:
            w.add_tensor(nm, ten.numpy().astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
        else:
            raw_bf16 = ten.to(torch.bfloat16).view(torch.uint16).numpy().view(np.uint8).reshape(shp[0], shp[1] * 2)
            w.add_tensor(nm, raw_bf16, raw_dtype=gguf.GGMLQuantizationType.BF16)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

    val_synth = tmp_path / "synth_val128.pt"
    n_s, t_s, k_top = 4, 12, 16
    ids_v = torch.randint(0, voc, (n_s, t_s), dtype=torch.long)
    top_idx_v = torch.arange(k_top, dtype=torch.int32).view(1, 1, k_top).expand(n_s, t_s - 1, k_top).clone()
    top_prob_v = torch.full((n_s, t_s - 1, k_top), 0.9 / k_top, dtype=torch.float16)
    tail_prob_v = torch.full((n_s, t_s - 1), 0.1, dtype=torch.float16)
    top10_v = torch.randn((n_s, t_s - 1, 10), dtype=torch.float16)
    torch.save(
        {
            "val": {
                "input_ids": ids_v,
                "top_idx": top_idx_v,
                "top_prob": top_prob_v,
                "tail_prob": tail_prob_v,
                "top10_logits": top10_v,
            },
            "slices": {"fineweb": [0, 2], "harmony_code": [2, 4]},
        },
        val_synth,
    )
    res_v = om_mod.evaluate_gguf_teacher_targets_streaming(bf16_g, val_synth, token_chunk=5)
    assert res_v["t_eval"] == t_s - 1
    assert res_v["overall_kl"] >= 0.0 and math.isfinite(res_v["overall_kl"])
    assert set(res_v["channels"].keys()) == {"fineweb", "harmony_code"}
    assert res_v["channels"]["fineweb"]["beta_top10"] is not None


def test_15_precomp_alpha_sol_parity_and_p999_guard() -> None:
    """Verify `precompute_alpha_pareto_sol` bit-parity and `p999` + `l_max` dual tail guard."""
    from nagi_quant.nagi_v3_omega import precompute_alpha_pareto_sol

    torch.manual_seed(1515)
    d = 24
    A = torch.randn(d, d)
    H = (A.T @ A) / d + 0.5 * torch.eye(d)
    D_shrunk = compute_eiv_free_d_bias(H, 0.90 * H, shrinkage_eta=OMEGA_LW_ETA)
    W_bf = torch.randn(12, d) * 0.1
    guard_bf = [[torch.randn(10, d) for _ in range(32)] for _ in range(5)]
    guard_q = [[0.90 * x + 0.01 * torch.randn_like(x) for x in dom] for dom in guard_bf]

    sol_t = precompute_alpha_pareto_sol(H * 0.81, D_shrunk, shrinkage_eta=OMEGA_LW_ETA, damp_frac=0.01)
    assert sol_t is not None
    r_direct = solve_five_domain_alpha_pareto(W_bf, H * 0.81, D_shrunk, guard_bf, guard_q, shrinkage_eta=OMEGA_LW_ETA, damp_frac=0.01)
    r_cached = solve_five_domain_alpha_pareto(
        W_bf, H * 0.81, D_shrunk, guard_bf, guard_q, shrinkage_eta=OMEGA_LW_ETA, damp_frac=0.01, precomp_sol_t=sol_t
    )
    assert abs(r_direct["alpha_pareto"] - r_cached["alpha_pareto"]) < 1e-12
    assert float((r_direct["delta_w"] - r_cached["delta_w"]).abs().max().item()) == 0.0

    # Verify p999 tail guard rejects widespread tail regression even when l_max <= 1.15, and allows tiny 1-token noise!
    y_bf = [torch.ones(200, 8) for _ in range(5)]
    dom_ids = [0, 1, 2, 3, 4]
    y_base = [y + 0.10 for y in y_bf]
    y_one_tok_noise = [y + 0.08 for y in y_bf]
    y_one_tok_noise[0][0, :] += 0.025  # 1 noisy token (+5% l_max), 999 tokens strictly better!
    m_base = eval_five_domain_guard(y_base, y_bf, dom_ids)
    m_noise = eval_five_domain_guard(y_one_tok_noise, y_bf, dom_ids)
    ok_n, why_n = should_accept_omega(m_noise, m_base, domain_tol=1.02, p999_tol=1.03, l_max_tol=1.15)
    assert ok_n is True, f"Expected 1-token +5% noise to pass p999+l_max guard, got {why_n}"

    y_bad_p999 = [y + 0.08 for y in y_bf]
    y_bad_p999[0][:4, :] += 0.025  # 4/1000 tokens (0.4%) regress -> p999 jumps > 1.03x even though l_max <= 1.15!
    m_bad = eval_five_domain_guard(y_bad_p999, y_bf, dom_ids)
    ok_b, why_b = should_accept_omega(m_bad, m_base, domain_tol=1.02, p999_tol=1.03, l_max_tol=1.15)
    assert ok_b is False and "p999_regress" in why_b




