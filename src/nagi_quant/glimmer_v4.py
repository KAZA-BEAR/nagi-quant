"""Glimmer V4 Stock-GGUF Compiler (`2.38 bpw`, `8,288,722,720 B` = `7.7195 GiB`, `P_res = I`).

Implements Pillars XXIV-XXV (`T24g`, `T25b`, `T25g P18`, `P19`) on top of `nagi_v3_omega`,
`sbdwr_q2_upgrade`, `sbdwr_datamine`, `apex_ldlq`, and `post_rco_codecs`:
  1. `T24g` bitrate-adaptive single Ledoit-Wolf shrinkage `eta_for_qtype` & `cdq_passes_for_qtype`.
  2. `T25b` NoPE-strict / SWA-relaxed `layer_tail_tolerances` + 1-shot `boost_worst_domain_weights`.
  3. Zero-overhead `token_embd.weight` `Q3_K -> IQ3_S` (`+0 B`, `577,857,280 B`) under `H = I`.
  4. Exact 418-matrix integer GCD-DP allocator `solve_glimmer_v4_kkt_dp` (`0` `TYPE_Q2_K`).
  5. `T25g P18` GQA Centered-Body + Post-Schur Sink-Homogenized + Frozen-`R` Subblock-Polished `W_O`.
  6. `P19` physical 256-aligned FFN slice (`19968 -> 17920`) + Top-4 Sparse Schur + Sherman-Morrison
     multi-sink DC fold + iso-byte `W_down_kept` upgrade + `assemble_glimmer_v4_gguf` KV/shape patcher.
  7. Unified 6-layer canary (`(0,1,3,11,27,45)`) & full 52-layer orchestrator `run_glimmer_v4_compile`.
"""

from __future__ import annotations

import functools
import gc
import json
import math
import struct
import time
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from nagi_quant.apex_ldlq import (
    CDQUANT_SUPPORTED_QTYPES,
    SUPPORTED_LDLQ_QTYPES,
    _read_u32,
    _read_u64,
    _skip_kv_val,
    _strict_fp32_matmul,
    apply_lw_shrinkage,
    cdquant_refine_ggml,
    pack_iq2_s_bytes,
    pack_iq2_xs_bytes,
    pack_iq2_xxs_bytes,
    pack_iq3_s_bytes,
    pack_iq3_xxs_bytes,
    pack_iq4_xs_bytes,
    pack_q4_k_bytes,
    pack_q5_k_bytes,
    pack_q6_k_bytes,
    prepare_ldlq_cholesky,
    quantize_tensor_ldlq_ggml,
)
from nagi_quant.nagi_v3_omega import (
    OMEGA_2P38_FILE_TYPE,
    OMEGA_DOMAIN_WEIGHTS,
    OMEGA_GAUGE_S_MAX,
    OMEGA_GAUGE_S_MIN,
    OMEGA_LOGIT_SCALE,
    OMEGA_RARE_CLUSTER_BETAS,
    OMEGA_SOFTCAP,
    PackedTokenBuffer,
    _apply_rope_norm,
    _load_bf16_tensor,
    _load_f32_vec,
    _load_s2_tensor,
    _quantize_kv_boa_omega,
    _quantize_lmhead_6cluster_omega,
    _quantize_matrix_omega,
    _read_gguf_vocab_tokens,
    _rms_norm,
    _sdpa_glimmer,
    accumulate_boa_kv_hessians,
    accumulate_softcap_fisher_lmhead_hessians,
    apply_output_norm_gauge,
    apply_prenorm_gauge,
    apply_swiglu_monomial_gauge,
    apply_wreath_monomial_gqa_gauge,
    build_vocab_clusters_6,
    compute_bounded_prenorm_gauge,
    compute_swiglu_monomial_gauge,
    compute_wreath_monomial_gqa_gauge,
    eval_five_domain_guard,
    eval_lmhead_five_domain_guard_streaming,
    mix_five_domain_hessians,
    precompute_alpha_pareto_sol,
    should_accept_omega,
    solve_five_domain_alpha_pareto,
    transform_ho_under_wreath_gauge,
)
from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    TYPE_F32,
    TYPE_IQ2_S,
    TYPE_IQ2_XS,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_NL,
    TYPE_IQ4_XS,
    TYPE_NAMES,
    TYPE_Q2_K,
    TYPE_Q3_K,
    TYPE_Q4_K,
    TYPE_Q5_K,
    TYPE_Q6_K,
    TYPE_Q8_0,
    _get_torch_tables,
    _q4k_scale_min_torch,
    dequantize_blocks_torch,
    read_gguf_index,
    unpack_super_d,
)
from nagi_quant.sbdwr_datamine import (
    compute_top_k_sparse_schur_map,
    solve_multi_sink_weights,
)
from nagi_quant.sbdwr_q2_upgrade import (
    SBDWR_Q3C_ELIGIBLE_QTYPES,
    _wreath_perm_and_inv_s,
    compute_q3c_gate_metrics,
    compute_snr_wreath_monomial_gqa_gauge,
    derive_centered_sigma_psd,
    mix_five_domain_h_mu_sigma,
    quantize_ffn_down_q3c_stock,
    should_try_sbdwr_q3c,
)

# ---------------------------------------------------------------------------
# 1. Exact Glimmer V4 Constants & Architecture Predicates
# ---------------------------------------------------------------------------

E25_EXACT_CAP_BYTES: int = 8_288_722_720  # 7.7195 GiB exact E25 byte cap
V4_HEADER_AND_NORM_BYTES: int = 18_755_872  # 13,138,208 GGUF header + 5,617,664 F32 norms (313 tensors)
V4_TOKEN_EMBD_IQ3_S_BYTES: int = 577_857_280  # 202048 * 6656 // 256 * 110 (+0 B vs Q3_K)

V4_N_LAYER: int = 52
V4_D_MODEL: int = 6656
V4_D_FF: int = 19968
V4_D_FF_P19: int = 17920
V4_P19_PRUNE_K: int = 2048
V4_VOCAB: int = 202048
V4_N_HEAD: int = 32
V4_N_HEAD_KV: int = 2
V4_HEAD_DIM: int = 128
V4_CANARY_LAYERS: Tuple[int, ...] = (0, 1, 3, 11, 27, 45)

_GE_Q4K_QTYPES: Tuple[int, ...] = (TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0)
_GENERAL_V4_QTYPES: Tuple[int, ...] = (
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
# Strictly convex empirical LDLQ+CDQ relative distortion curve across ordered bitrates (zero Q2_K!)
_CODEC_REL_DISTORTION: Dict[int, float] = {
    TYPE_IQ2_XXS: 0.07200,
    TYPE_IQ2_XS: 0.05200,
    TYPE_IQ2_S: 0.03750,
    TYPE_IQ3_XXS: 0.01950,
    TYPE_IQ3_S: 0.01220,
    TYPE_IQ4_XS: 0.00460,
    TYPE_Q4_K: 0.00380,
    TYPE_Q5_K: 0.00110,
    TYPE_Q6_K: 0.00032,
    TYPE_Q8_0: 0.00004,
}


def is_global_nope(il: int) -> bool:
    """Return True iff layer `il` is a Muse-Glimmer Global NoPE layer (`il % 4 == 3`)."""
    return (int(il) % 4) == 3


# ---------------------------------------------------------------------------
# 2. T24g Bitrate-Adaptive Single Shrinkage & CDQ Pass Schedule
# ---------------------------------------------------------------------------


def eta_for_qtype(qid: int) -> float:
    """T24g bitrate-adaptive Ledoit-Wolf shrinkage (`16,17->0.28; 22->0.35; 18,21->0.45; >=4b->0.62`)."""
    q = int(qid)
    if q in (TYPE_IQ2_XXS, TYPE_IQ2_XS):
        return 0.28
    if q == TYPE_IQ2_S:
        return 0.35
    if q in (TYPE_IQ3_XXS, TYPE_IQ3_S, TYPE_Q3_K):
        return 0.45
    if q in (TYPE_Q8_0, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_IQ4_XS, TYPE_IQ4_NL):
        return 0.62
    if q not in BLOCK_SPECS_ALL:
        raise ValueError(f"Unsupported qtype_id={qid} in eta_for_qtype")
    bsz, bbytes = BLOCK_SPECS_ALL[q]
    bpw = (float(bbytes) * 8.0) / float(bsz)
    if bpw >= 4.0:
        return 0.62
    if bpw >= 3.0:
        return 0.45
    if bpw >= 2.5:
        return 0.35
    return 0.28


def cdq_passes_for_qtype(qid: int) -> int:
    """Return 2 CDQ passes for `< 4.0 bpw` codecs and 1 CDQ pass for `>= 4.0 bpw` codecs."""
    q = int(qid)
    if q not in BLOCK_SPECS_ALL:
        raise ValueError(f"Unsupported qtype_id={qid} in cdq_passes_for_qtype")
    bsz, bbytes = BLOCK_SPECS_ALL[q]
    bpw = (float(bbytes) * 8.0) / float(bsz)
    return 2 if bpw < 4.0 else 1


@torch.no_grad()
def shrink_once_for_qtype(M_raw: torch.Tensor, qid: int) -> torch.Tensor:
    """Apply Ledoit-Wolf shrinkage `S_eta(M_raw)` ONCE for `qid` (guarantees zero double-shrinkage)."""
    eta = eta_for_qtype(int(qid))
    sym = 0.5 * (M_raw.float() + M_raw.float().T)
    return apply_lw_shrinkage(sym, eta) if eta > 0.0 else sym


# ---------------------------------------------------------------------------
# 3. T25b Layer Tail Tolerances & 1-Shot Worst-Domain Boost Fallback
# ---------------------------------------------------------------------------


def layer_tail_tolerances(il: int) -> Tuple[float, float, float]:
    """Return `(domain_tol, p999_tol, l_max_tol)`: strict `(1.02, 1.05, 1.10)` on NoPE, `(1.02, 1.15, 1.15)` on SWA."""
    if is_global_nope(il):
        return (1.02, 1.05, 1.10)
    return (1.02, 1.15, 1.15)


def boost_worst_domain_weights(
    pi: Sequence[float],
    dom_ratios: Sequence[float],
    *,
    boost_factor: float = 1.5,
    pi_min: float = 0.10,
) -> Tuple[float, ...]:
    """T25b 1-shot worst-domain boost fallback preserving simplex sum `1.0` and `pi_d >= pi_min`."""
    if len(pi) != len(dom_ratios) or not pi:
        raise ValueError("pi and dom_ratios must be non-empty and equal length")
    k = len(pi)
    if k * float(pi_min) > 1.0 + 1e-9:
        raise ValueError(f"Infeasible floor pi_min={pi_min} for K={k} domains")
    w = [max(float(x), float(pi_min)) for x in pi]
    s0 = sum(w)
    w = [x / s0 for x in w]
    ratios = [float(r) if math.isfinite(float(r)) else float("inf") for r in dom_ratios]
    worst_d = int(max(range(k), key=lambda i: ratios[i]))
    max_allowed = 1.0 - float(k - 1) * float(pi_min)
    eff_mult = max(float(boost_factor), 1.05)
    target_w = min(w[worst_d] * eff_mult, max_allowed)
    delta = max(0.0, target_w - w[worst_d])
    slacks = [0.0 if i == worst_d else max(0.0, w[i] - float(pi_min)) for i in range(k)]
    sum_slack = sum(slacks)
    out: List[float] = []
    for i in range(k):
        if i == worst_d:
            out.append(w[worst_d] + min(delta, sum_slack))
        elif sum_slack > 1e-15:
            out.append(float(pi_min) + slacks[i] * max(0.0, 1.0 - delta / sum_slack))
        else:
            out.append(w[i])
    tot = sum(out)
    out = [x / tot for x in out]
    return tuple(out)


# ---------------------------------------------------------------------------
# 4. Zero-Overhead `token_embd.weight` `IQ3_S` Quantizer (`H = I`, `+0 B` vs `Q3_K`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def quantize_token_embd_iq3_s(
    w_bf16: torch.Tensor,
    row_chunk: int = 32768,
) -> Tuple[bytes, torch.Tensor]:
    """Quantize `[vocab, d_model]` to `TYPE_IQ3_S (21)` under `H = I`, returning `(raw_bytes, w_dequant_bf16)`."""
    if w_bf16.ndim != 2:
        raise ValueError(f"w_bf16 must be 2D [vocab, d_model], got shape {tuple(w_bf16.shape)}")
    vocab, d_model = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    bsz, bbytes = BLOCK_SPECS_ALL[TYPE_IQ3_S]
    if d_model % bsz != 0:
        raise ValueError(f"d_model={d_model} must be divisible by {bsz} for TYPE_IQ3_S")
    dev = w_bf16.device
    H_eye = torch.eye(d_model, device=dev, dtype=torch.float32)
    pc_eye = prepare_ldlq_cholesky(H_eye, bsz=bsz, damp_frac=0.01, shrinkage_eta=0.0)
    raw_np, _ = _quantize_matrix_omega(
        w_bf16,
        H_eye,
        TYPE_IQ3_S,
        damp_frac=0.01,
        shrinkage_eta=0.0,
        cdq_passes=cdq_passes_for_qtype(TYPE_IQ3_S),
        subblock_ldlq=True,
        precomp=pc_eye,
        row_chunk=int(row_chunk),
    )
    expected_bytes = (vocab * d_model // bsz) * bbytes
    raw_u8 = np.ascontiguousarray(raw_np, dtype=np.uint8).reshape(-1)
    assert raw_u8.size == expected_bytes, f"token_embd IQ3_S bytes {raw_u8.size} != {expected_bytes}"
    w_dequant_bf16 = dequantize_blocks_torch(
        raw_u8, TYPE_IQ3_S, device=dev, out_dtype=torch.bfloat16
    ).reshape(vocab, d_model)
    return raw_u8.tobytes(), w_dequant_bf16


# ---------------------------------------------------------------------------
# 5. Exact 418-Matrix Integer GCD-DP Bit Allocation Solver (`0` `TYPE_Q2_K`)
# ---------------------------------------------------------------------------


def _resolve_d_ff_per_layer(d_ff_override: int | Mapping[int, int], n_layer: int) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for il in range(n_layer):
        val = int(d_ff_override[il]) if isinstance(d_ff_override, Mapping) and il in d_ff_override else (
            int(d_ff_override.get(str(il), V4_D_FF)) if isinstance(d_ff_override, Mapping) else int(d_ff_override)  # type: ignore[arg-type]
        )
        if val <= 0 or val % 256 != 0:
            raise ValueError(f"Layer {il} d_ff={val} must be a positive multiple of 256")
        out[il] = val
    return out


def compute_glimmer_v4_plan_bytes(
    plan: Mapping[str, int],
    *,
    d_ff_override: int | Mapping[int, int] = V4_D_FF,
    header_and_norm_bytes: int = V4_HEADER_AND_NORM_BYTES,
    n_layer: int = V4_N_LAYER,
    d_model: int = V4_D_MODEL,
    vocab: int = V4_VOCAB,
    n_head: int = V4_N_HEAD,
    n_head_kv: int = V4_N_HEAD_KV,
    head_dim: int = V4_HEAD_DIM,
) -> int:
    """Compute exact GGUF byte total for a 418-matrix Glimmer V4 qtype plan."""
    dff_map = _resolve_d_ff_per_layer(d_ff_override, n_layer)
    d_q = n_head * head_dim
    d_kv = n_head_kv * head_dim
    nel_map: Dict[str, int] = {
        "token_embd.weight": vocab * d_model,
        "output.weight": vocab * d_model,
    }
    for il in range(n_layer):
        p = f"blk.{il}"
        dff = dff_map[il]
        nel_map[f"{p}.attn_q.weight"] = d_q * d_model
        nel_map[f"{p}.attn_k.weight"] = d_kv * d_model
        nel_map[f"{p}.attn_v.weight"] = d_kv * d_model
        nel_map[f"{p}.attn_gate.weight"] = d_q * d_model
        nel_map[f"{p}.attn_output.weight"] = d_model * d_q
        nel_map[f"{p}.ffn_gate.weight"] = dff * d_model
        nel_map[f"{p}.ffn_up.weight"] = dff * d_model
        nel_map[f"{p}.ffn_down.weight"] = d_model * dff
    total = int(header_and_norm_bytes)
    for nm, nel in nel_map.items():
        qid = int(plan[nm])
        bsz, bbytes = BLOCK_SPECS_ALL[qid]
        total += (nel // bsz) * bbytes
    return total


def _default_matrix_sensitivity(il: int, role: str, n_layer: int) -> float:
    is_nope = is_global_nope(il)
    is_early = il < min(4, max(1, n_layer))
    is_late_dc = il >= max(1, int(round(0.73 * n_layer)))
    layer_w = 1.95 if is_early else (1.65 if is_nope else (1.40 if is_late_dc else 1.00))
    role_w = {
        "attn_output": 1.65,
        "attn_q": 1.50,
        "attn_k": 1.55,
        "attn_v": 1.60,
        "attn_gate": 1.18,
        "ffn_down": 1.48 if is_late_dc else 1.32,
        "ffn_gate": 1.02,
        "ffn_up": 1.02,
    }[role]
    return layer_w * role_w


def _lookup_sensitivity_curve(
    nm: str,
    il: int,
    role: str,
    nel: int,
    cands: Sequence[int],
    layer_sensitivities: Optional[Mapping[Any, Any]],
    n_layer: int,
) -> Dict[int, float]:
    base_mult = _default_matrix_sensitivity(il, role, n_layer)
    if layer_sensitivities is not None:
        if nm in layer_sensitivities:
            entry = layer_sensitivities[nm]
            if isinstance(entry, Mapping):
                return {q: float(entry.get(q, entry.get(str(q), _CODEC_REL_DISTORTION[q] * nel))) for q in cands}
            base_mult = float(entry)
        elif il in layer_sensitivities or str(il) in layer_sensitivities:
            l_ent = layer_sensitivities[il] if il in layer_sensitivities else layer_sensitivities[str(il)]
            if isinstance(l_ent, Mapping):
                if role in l_ent:
                    r_ent = l_ent[role]
                    if isinstance(r_ent, Mapping):
                        return {q: float(r_ent.get(q, r_ent.get(str(q), _CODEC_REL_DISTORTION[q] * nel))) for q in cands}
                    base_mult = float(r_ent)
                elif f"{role}.weight" in l_ent:
                    base_mult = float(l_ent[f"{role}.weight"])
                elif "multiplier" in l_ent:
                    base_mult *= float(l_ent["multiplier"])
            else:
                base_mult = float(l_ent) * (base_mult / max(_default_matrix_sensitivity(il, "ffn_gate", n_layer), 1e-8))
    scale = max(float(base_mult), 1e-9) * (float(nel) / 1e7)
    return {q: scale * _CODEC_REL_DISTORTION[q] for q in cands}


def solve_glimmer_v4_kkt_dp(
    cap_bytes: int = E25_EXACT_CAP_BYTES,
    layer_sensitivities: Optional[Dict[Any, Any]] = None,
    d_ff_override: int | Dict[int, int] = V4_D_FF,
    header_and_norm_bytes: int = V4_HEADER_AND_NORM_BYTES,
    *,
    n_layer: int = V4_N_LAYER,
    d_model: int = V4_D_MODEL,
    vocab: int = V4_VOCAB,
    n_head: int = V4_N_HEAD,
    n_head_kv: int = V4_N_HEAD_KV,
    head_dim: int = V4_HEAD_DIM,
) -> Dict[str, int]:
    """Exact integer GCD-DP allocator over all 418 (`8 * n_layer + 2`) quantized matrices (`<= cap_bytes`)."""
    dff_map = _resolve_d_ff_per_layer(d_ff_override, n_layer)
    d_q = n_head * head_dim
    d_kv = n_head_kv * head_dim

    def _qbytes(nel: int, qid: int) -> int:
        bsz, bbytes = BLOCK_SPECS_ALL[qid]
        assert nel % bsz == 0, f"nel={nel} not divisible by bsz={bsz} for qid={qid}"
        return (nel // bsz) * bbytes

    plan: Dict[str, int] = {
        "token_embd.weight": TYPE_IQ3_S,
        "output.weight": TYPE_IQ3_S,
    }
    fixed_bytes = (
        int(header_and_norm_bytes)
        + _qbytes(vocab * d_model, TYPE_IQ3_S)
        + _qbytes(vocab * d_model, TYPE_IQ3_S)
    )

    items: List[Tuple[str, int, List[Tuple[int, int, float]]]] = []
    nonzero_dbs: List[int] = []

    for il in range(n_layer):
        p = f"blk.{il}"
        dff = dff_map[il]
        is_nope = is_global_nope(il)
        specs: List[Tuple[str, int, Tuple[int, ...]]] = [
            ("attn_q", d_q * d_model, _GE_Q4K_QTYPES if is_nope else _GENERAL_V4_QTYPES[2:]),
            ("attn_k", d_kv * d_model, (TYPE_Q8_0,) if il in (3, 7) else _GE_Q4K_QTYPES),
            ("attn_v", d_kv * d_model, (TYPE_Q8_0,) if il in (3, 7) else _GE_Q4K_QTYPES),
            ("attn_gate", d_q * d_model, _GENERAL_V4_QTYPES),
            ("attn_output", d_model * d_q, _GENERAL_V4_QTYPES),
            ("ffn_gate", dff * d_model, _GENERAL_V4_QTYPES),
            ("ffn_up", dff * d_model, _GENERAL_V4_QTYPES),
            ("ffn_down", d_model * dff, _GENERAL_V4_QTYPES),
        ]
        for role, nel, allowed_q in specs:
            nm = f"{p}.{role}.weight"
            assert TYPE_Q2_K not in allowed_q
            if len(allowed_q) == 1:
                q_only = int(allowed_q[0])
                plan[nm] = q_only
                fixed_bytes += _qbytes(nel, q_only)
                continue
            dist_map = _lookup_sensitivity_curve(nm, il, role, nel, allowed_q, layer_sensitivities, n_layer)
            raw_opts = sorted(((_qbytes(nel, q), int(q), float(dist_map[q])) for q in allowed_q), key=lambda x: x[0])
            # Prune strictly dominated options (higher/equal bytes AND higher/equal distortion)
            pareto: List[Tuple[int, int, float]] = []
            best_d = float("inf")
            for b_sz, qid, d_val in raw_opts:
                if d_val < best_d - 1e-15:
                    if pareto and pareto[-1][0] == b_sz:
                        pareto[-1] = (b_sz, qid, d_val)
                    else:
                        pareto.append((b_sz, qid, d_val))
                    best_d = d_val
            b0, q0, d0 = pareto[0]
            fixed_bytes += b0
            plan[nm] = q0
            if len(pareto) > 1:
                rel_opts: List[Tuple[int, int, float]] = []
                for b_sz, qid, d_val in pareto[1:]:
                    db = b_sz - b0
                    gain = max(0.0, d0 - d_val)
                    rel_opts.append((qid, db, gain))
                    if db > 0:
                        nonzero_dbs.append(db)
                items.append((nm, q0, rel_opts))

    rem_bytes = int(cap_bytes) - fixed_bytes
    if rem_bytes < 0:
        raise ValueError(
            f"cap_bytes={cap_bytes:,} < minimum feasible V4 floor {fixed_bytes:,} B (deficit {-rem_bytes:,} B)"
        )
    if not items or rem_bytes == 0 or not nonzero_dbs:
        return plan

    exact_gcd = functools.reduce(math.gcd, nonzero_dbs)
    quantum = exact_gcd
    if rem_bytes // quantum > 160_000:
        # Safe conservative ceiling quantum (8 KiB or 64 KiB) guaranteeing total_bytes <= cap_bytes
        for q_try in (8192, 65536):
            cand_q = math.lcm(exact_gcd, q_try) if exact_gcd <= q_try else exact_gcd
            if rem_bytes // cand_q <= 160_000:
                quantum = cand_q
                break
        else:
            quantum = max(65536, (rem_bytes // 160_000) + 1)

    w_cap = rem_bytes // quantum
    n_items = len(items)
    dp = np.zeros(w_cap + 1, dtype=np.float64)
    choice_q = np.zeros((n_items, w_cap + 1), dtype=np.int32)

    for idx, (_, q0, rel_opts) in enumerate(items):
        choice_q[idx, :] = q0
        dp_next = dp.copy()
        for qid, db, gain in rel_opts:
            w_step = (db + quantum - 1) // quantum  # ceil ensures strict byte feasibility <= cap_bytes
            if w_step <= w_cap:
                cand = dp[: w_cap + 1 - w_step] + gain
                dst = dp_next[w_step:]
                mask = cand > (dst + 1e-15)
                if np.any(mask):
                    dst[mask] = cand[mask]
                    choice_q[idx, w_step:][mask] = qid
        dp = dp_next

    w_cur = int(np.argmax(dp))
    for idx in range(n_items - 1, -1, -1):
        nm, q0, rel_opts = items[idx]
        q_sel = int(choice_q[idx, w_cur])
        plan[nm] = q_sel
        if q_sel != q0:
            db_sel = next(db for qid, db, _ in rel_opts if qid == q_sel)
            w_step = (db_sel + quantum - 1) // quantum
            w_cur -= w_step
            assert w_cur >= 0

    total_b = compute_glimmer_v4_plan_bytes(
        plan,
        d_ff_override=dff_map,
        header_and_norm_bytes=header_and_norm_bytes,
        n_layer=n_layer,
        d_model=d_model,
        vocab=vocab,
        n_head=n_head,
        n_head_kv=n_head_kv,
        head_dim=head_dim,
    )
    assert total_b <= int(cap_bytes), f"KKT-DP overflowed cap_bytes: {total_b} > {cap_bytes}"
    assert TYPE_Q2_K not in plan.values(), "Forbidden TYPE_Q2_K appeared in Glimmer V4 plan!"
    return plan


# ---------------------------------------------------------------------------
# 6. T25g P18 GQA Centered-Body + Post-Schur Sink-Homogenized + Frozen-R Polish
# ---------------------------------------------------------------------------


@torch.no_grad()
def _solve_block_schur_pi_rs(
    H_SS: torch.Tensor,
    H_RS: torch.Tensor,
    damp_frac: float = 0.01,
) -> Tuple[torch.Tensor, float]:
    """FP64 Cholesky solve for `Pi_RS = H_RS @ (H_SS + lam_S * I)^{-1}` (`[n_R, n_S]`)."""
    with _strict_fp32_matmul():
        dev = H_SS.device
        n_s = int(H_SS.shape[0])
        H_ss_64 = 0.5 * (H_SS.to(torch.float64) + H_SS.to(torch.float64).T)
        H_rs_64 = H_RS.to(torch.float64)
        tr_ss = float(H_ss_64.diagonal().clamp_min(0.0).mean().item())
        lam_base = max(float(damp_frac) * max(tr_ss, 1e-12), 1e-10)
        eye_s = torch.eye(n_s, device=dev, dtype=torch.float64)
        for mult in (1.0, 2.0, 5.0, 15.0, 50.0):
            lam_eff = lam_base * mult
            try:
                L_ss = torch.linalg.cholesky(H_ss_64 + lam_eff * eye_s)
                sol = torch.cholesky_solve(H_rs_64.T, L_ss)  # [n_S, n_R]
                if bool(torch.isfinite(sol).all().item()):
                    return sol.T.float(), float(lam_eff)
            except RuntimeError:
                continue
        lam_fb = max(lam_base * 100.0, 1e-6)
        sol_fb = torch.linalg.pinv(H_ss_64 + lam_fb * eye_s) @ H_rs_64.T
        return sol_fb.T.float(), float(lam_fb)


@_strict_fp32_matmul()
@torch.no_grad()
def _polish_wo_sink_subblocks_frozen_r(
    W_target_full: torch.Tensor,
    raw_init: np.ndarray,
    H_sink_full: torch.Tensor,
    qtype_id: int,
    *,
    head_dim: int = 128,
    sink_width: int = 32,
    n_passes: int = 2,
    row_chunk: int = 32_768,
    k4: int = 8,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Selectively polish ONLY sink subblocks (`{0,4}` or `{0,1,8,9}`) while freezing `d` and ALL body `R` bits."""
    qid = int(qtype_id)
    if qid not in CDQUANT_SUPPORTED_QTYPES or n_passes <= 0:
        dev = W_target_full.device
        q_deq = dequantize_blocks_torch(raw_init, qid, device=dev, out_dtype=torch.float32).reshape(W_target_full.shape)
        return np.ascontiguousarray(raw_init, dtype=np.uint8).reshape(-1), q_deq

    dev = W_target_full.device
    M_total, K = int(W_target_full.shape[0]), int(W_target_full.shape[1])
    bsz, bbytes = BLOCK_SPECS_ALL[qid]
    assert bsz == 256 and K % 256 == 0
    n_blk = K // 256
    tbl = _get_torch_tables(dev)
    H_obj = 0.5 * (H_sink_full.float() + H_sink_full.float().T)
    raw_blocks_all = np.ascontiguousarray(raw_init, dtype=np.uint8).reshape(M_total, n_blk, bbytes)
    packed_chunks: List[np.ndarray] = []
    Q_out = torch.empty((M_total, K), device=dev, dtype=torch.float32)

    is_iq4 = qid == TYPE_IQ4_XS
    is_q4k = qid in (TYPE_Q4_K, TYPE_Q5_K)
    is_q6k = qid == TYPE_Q6_K

    def _sink_indices(n_units: int, unit_w: int, blk_idx: int) -> List[int]:
        base_col = blk_idx * 256
        return [u for u in range(n_units) if ((base_col + u * unit_w) % int(head_dim)) < int(sink_width)]

    H_tt_inv_f32: Optional[torch.Tensor] = None
    p_t_all: Optional[torch.Tensor] = None
    eff_top_k = 16 if qid == TYPE_IQ3_S else 32

    if not is_iq4 and not is_q4k and not is_q6k:
        grid = tbl["grids"][qid]
        g2 = grid.square()
        ksigns_pm1 = tbl["ksigns_pm1"]
        mask_to_sidx = tbl["mask_to_sidx"]
        bit_w_8 = (1 << tbl["s07_i64"]).unsqueeze(0)
        if qid in (TYPE_IQ2_S, TYPE_IQ2_XS):
            n_sub, sub_w, t_w = 16, 16, 8
            def _cf(lsv: torch.Tensor) -> torch.Tensor: return (0.5 + lsv) * 0.25
            def _inv_cf(v: torch.Tensor) -> torch.Tensor: return torch.round(v * 4.0 - 0.5).clamp(0.0, 15.0)
        elif qid == TYPE_IQ2_XXS:
            n_sub, sub_w, t_w = 8, 32, 8
            def _cf(lsv: torch.Tensor) -> torch.Tensor: return (0.5 + lsv) * 0.25
            def _inv_cf(v: torch.Tensor) -> torch.Tensor: return torch.round(v * 4.0 - 0.5).clamp(0.0, 15.0)
        elif qid == TYPE_IQ3_S:
            n_sub, sub_w, t_w = 8, 32, 4
            def _cf(lsv: torch.Tensor) -> torch.Tensor: return 1.0 + 2.0 * lsv
            def _inv_cf(v: torch.Tensor) -> torch.Tensor: return torch.round((v - 1.0) * 0.5).clamp(0.0, 15.0)
        else:  # TYPE_IQ3_XXS
            n_sub, sub_w, t_w = 8, 32, 8
            def _cf(lsv: torch.Tensor) -> torch.Tensor: return (0.5 + lsv) * 0.5
            def _inv_cf(v: torch.Tensor) -> torch.Tensor: return torch.round(v * 2.0 - 0.5).clamp(0.0, 15.0)
        n_tup = 256 // t_w
        tup_per_sub = sub_w // t_w

        # Precompute FP64 tuple inverses for principal H_SS_1 blocks (regularize zero body blocks cleanly)
        total_tup = n_blk * n_tup
        B_f64 = (
            torch.diagonal(H_obj.reshape(total_tup, t_w, total_tup, t_w), dim1=0, dim2=2)
            .permute(2, 0, 1)
            .contiguous()
            .to(torch.float64)
        )
        B_f64 = 0.5 * (B_f64 + B_f64.transpose(-1, -2))
        eye_t64 = torch.eye(t_w, device=dev, dtype=torch.float64)
        diag_mean_t = B_f64.diagonal(dim1=-2, dim2=-1).abs().mean(dim=-1).clamp_min(1e-8)
        B_reg = B_f64 + (1e-6 * diag_mean_t)[:, None, None] * eye_t64[None, :, :]
        L_tt, info_tt = torch.linalg.cholesky_ex(B_reg)
        bad = info_tt != 0
        if bool(bad.any().item()):
            d_fb = B_f64[bad].diagonal(dim1=-2, dim2=-1).clamp_min(1e-8)
            L_tt[bad] = torch.diag_embed(d_fb.sqrt())
        H_inv_f64 = torch.cholesky_solve(eye_t64.expand(total_tup, -1, -1), L_tt)
        H_inv_f64 = 0.5 * (H_inv_f64 + H_inv_f64.transpose(-1, -2))
        p_t_all = (1.0 / H_inv_f64.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)).float().reshape(n_blk, n_tup, t_w)
        H_tt_inv_f32 = H_inv_f64.float().reshape(n_blk, n_tup, t_w, t_w)
        del B_f64, B_reg, L_tt, H_inv_f64

    for r0 in range(0, M_total, row_chunk):
        r1 = min(M_total, r0 + row_chunk)
        M = r1 - r0
        row_arange = torch.arange(M, device=dev)
        blks_np = raw_blocks_all[r0:r1].reshape(M * n_blk, bbytes)
        P = W_target_full[r0:r1].float() @ H_obj

        if is_q4k:
            qmax = 15.0 if qid == TYPE_Q4_K else 31.0
            d = torch.from_numpy(np.ascontiguousarray(blks_np[:, 0:2]).view(np.float16).astype(np.float32).reshape(M, n_blk).copy()).to(dev)
            dmin = torch.from_numpy(np.ascontiguousarray(blks_np[:, 2:4]).view(np.float16).astype(np.float32).reshape(M, n_blk).copy()).to(dev)
            sc_raw, mn_raw = _q4k_scale_min_torch(torch.from_numpy(blks_np[:, 4:16].copy()).to(dev).to(torch.int32))
            sc = sc_raw.reshape(M, n_blk, 8)
            mn = mn_raw.reshape(M, n_blk, 8)
            if qid == TYPE_Q4_K:
                qs_b = torch.from_numpy(blks_np[:, 16:144].copy()).to(dev).to(torch.int32).reshape(M * n_blk, 4, 1, 32)
                Q_u = ((qs_b >> tbl["s04"].reshape(1, 1, 2, 1)) & 0x0F).reshape(M, n_blk, 256).float()
            else:
                qh_b = torch.from_numpy(blks_np[:, 16:48].copy()).to(dev).to(torch.int32).reshape(M * n_blk, 1, 1, 32)
                qh = ((qh_b >> tbl["s07"].reshape(1, 1, 8, 1)) & 0x01).reshape(M, n_blk, 256)
                ql_b = torch.from_numpy(blks_np[:, 48:176].copy()).to(dev).to(torch.int32).reshape(M * n_blk, 4, 1, 32)
                ql = ((ql_b >> tbl["s04"].reshape(1, 1, 2, 1)) & 0x0F).reshape(M, n_blk, 256)
                Q_u = (ql | (qh << 4)).float()
            Q = ((d.unsqueeze(-1) * sc.repeat_interleave(32, dim=-1)) * Q_u - (dmin.unsqueeze(-1) * mn.repeat_interleave(32, dim=-1))).reshape(M, K)
            R = P - Q @ H_obj
            for p_idx in range(n_passes):
                if p_idx > 0:
                    R = P - Q @ H_obj
                for b in range(n_blk):
                    c0, c1 = b * 256, (b + 1) * 256
                    H_bb = H_obj[c0:c1, c0:c1]
                    h_bb_diag = H_bb.diagonal()
                    Q_b_start = Q[:, c0:c1].clone()
                    R_b = R[:, c0:c1].clone()
                    d_b, dm_b = d[:, b], dmin[:, b]
                    valid_d, valid_dm = d_b.abs() > 1e-12, dm_b.abs() > 1e-12
                    safe_d = torch.where(valid_d, d_b, torch.ones_like(d_b))
                    safe_dm = torch.where(valid_dm, dm_b, torch.ones_like(dm_b))
                    for s in _sink_indices(8, 32, b):
                        ls0, ls1 = s * 32, (s + 1) * 32
                        H_ss = H_bb[ls0:ls1, ls0:ls1]
                        h_row_sum = H_bb[ls0:ls1, :].sum(dim=0)
                        denom_m = H_ss.sum()
                        valid_denom_m = denom_m > 1e-14
                        for phase in (0, 1):
                            qs = Q_u[:, b, ls0:ls1]
                            qH = qs @ H_ss
                            denom_s = (qH * qs).sum(dim=-1)
                            r_dot_q = (R_b[:, ls0:ls1] * qs).sum(dim=-1)
                            da_opt = torch.where(denom_s > 1e-14, r_dot_q / denom_s.clamp_min(1e-14), torch.zeros_like(denom_s))
                            sc_new = torch.where(valid_d, torch.round((d_b * sc[:, b, s] + da_opt) / safe_d).clamp(0.0, 63.0), sc[:, b, s])
                            da = d_b * (sc_new - sc[:, b, s])
                            acc_s = valid_d & ((da.square() * denom_s - 2.0 * da * r_dot_q) < -1e-12)
                            da_eff = torch.where(acc_s, da, torch.zeros_like(da))
                            sc[:, b, s] = torch.where(acc_s, sc_new, sc[:, b, s])
                            dq_s = da_eff[:, None] * qs
                            Q[:, c0 + ls0 : c0 + ls1].add_(dq_s)
                            R_b.addmm_(dq_s, H_bb[ls0:ls1, :], alpha=-1.0)

                            r_sum = R_b[:, ls0:ls1].sum(dim=-1)
                            dm_opt = torch.where(valid_denom_m, -r_sum / denom_m.clamp_min(1e-14), torch.zeros_like(r_sum))
                            mn_new = torch.where(valid_dm, torch.round((dm_b * mn[:, b, s] + dm_opt) / safe_dm).clamp(0.0, 63.0), mn[:, b, s])
                            dm_chg = dm_b * (mn_new - mn[:, b, s])
                            acc_m = valid_dm & valid_denom_m & ((dm_chg.square() * denom_m + 2.0 * dm_chg * r_sum) < -1e-12)
                            dm_eff = torch.where(acc_m, dm_chg, torch.zeros_like(dm_chg))
                            mn[:, b, s] = torch.where(acc_m, mn_new, mn[:, b, s])
                            Q[:, c0 + ls0 : c0 + ls1].add_(-dm_eff[:, None])
                            R_b.addr_(dm_eff, h_row_sum, alpha=1.0)

                            if phase == 0:
                                a_s = d_b * sc[:, b, s]
                                valid_a = a_s.abs() > 1e-12
                                inv_a = torch.where(valid_a, 1.0 / torch.where(valid_a, a_s, torch.ones_like(a_s)), torch.zeros_like(a_s))
                                h_ss_diag = h_bb_diag[ls0:ls1]
                                valid_h = h_ss_diag > 1e-14
                                inv_h_ss = torch.where(valid_h, 1.0 / h_ss_diag.clamp_min(1e-14), torch.zeros_like(h_ss_diag))
                                for k_loc in range(32):
                                    j = ls0 + k_loc
                                    g_j = R_b[:, j]
                                    q_old_int = Q_u[:, b, j]
                                    q_new_int = torch.round(q_old_int + (g_j * inv_h_ss[k_loc]) * inv_a).clamp(0.0, qmax)
                                    dq_j = a_s * (q_new_int - q_old_int)
                                    acc_j = valid_a & valid_h[k_loc] & ((dq_j.square() * h_ss_diag[k_loc] - 2.0 * dq_j * g_j) < -1e-12)
                                    dq_eff = torch.where(acc_j, dq_j, torch.zeros_like(dq_j))
                                    Q_u[:, b, j] = torch.where(acc_j, q_new_int, q_old_int)
                                    Q[:, c0 + j].add_(dq_eff)
                                    R_b.addr_(dq_eff, H_bb[j], alpha=-1.0)
                    R.addmm_(Q[:, c0:c1] - Q_b_start, H_obj[c0:c1, :], alpha=-1.0)
            Q_out[r0:r1] = ((d.unsqueeze(-1) * sc.repeat_interleave(32, dim=-1)) * Q_u - (dmin.unsqueeze(-1) * mn.repeat_interleave(32, dim=-1))).reshape(M, K)
            packer_q45 = pack_q4_k_bytes if qid == TYPE_Q4_K else pack_q5_k_bytes
            packed_chunks.append(
                np.ascontiguousarray(
                    packer_q45(
                        d.reshape(M * n_blk).cpu().numpy(),
                        dmin.reshape(M * n_blk).cpu().numpy(),
                        sc.reshape(M * n_blk, 8).to(torch.uint8).cpu().numpy(),
                        mn.reshape(M * n_blk, 8).to(torch.uint8).cpu().numpy(),
                        Q_u.reshape(M * n_blk, 256).to(torch.uint8).cpu().numpy(),
                    )
                ).reshape(-1)
            )
            continue

        d = torch.from_numpy(unpack_super_d(blks_np, qid).copy()).to(dev).reshape(M, n_blk)

        if is_q6k:
            ql_b = torch.from_numpy(blks_np[:, 0:128].copy()).to(dev).to(torch.int32)
            qh_b = torch.from_numpy(blks_np[:, 128:192].copy()).to(dev).to(torch.int32)
            ql = ((ql_b.reshape(M * n_blk, 2, 1, 64) >> tbl["s04"].reshape(1, 1, 2, 1)) & 0x0F).reshape(M, n_blk, 256)
            qh = ((qh_b.reshape(M * n_blk, 2, 1, 32) >> tbl["s0246"].reshape(1, 1, 4, 1)) & 0x03).reshape(M, n_blk, 256)
            Q_u = ((ql | (qh << 4)) - 32).float()
            sc = torch.from_numpy(blks_np[:, 192:208].copy()).to(dev).view(torch.int8).reshape(M, n_blk, 16).float()
            Q = (d.unsqueeze(-1) * sc.repeat_interleave(16, dim=-1) * Q_u).reshape(M, K)
            R = P - Q @ H_obj
            for p_idx in range(n_passes):
                if p_idx > 0:
                    R = P - Q @ H_obj
                for b in range(n_blk):
                    c0, c1 = b * 256, (b + 1) * 256
                    H_bb = H_obj[c0:c1, c0:c1]
                    h_bb_diag = H_bb.diagonal()
                    Q_b_start = Q[:, c0:c1].clone()
                    R_b = R[:, c0:c1].clone()
                    valid_d = d[:, b].abs() > 1e-12
                    safe_d = torch.where(valid_d, d[:, b], torch.ones_like(d[:, b]))
                    for s in _sink_indices(16, 16, b):
                        ls0, ls1 = s * 16, (s + 1) * 16
                        H_ss = H_bb[ls0:ls1, ls0:ls1]
                        for phase in (0, 1):
                            qs = Q_u[:, b, ls0:ls1]
                            qH = qs @ H_ss
                            denom = (qH * qs).sum(dim=-1)
                            r_dot_q = (R_b[:, ls0:ls1] * qs).sum(dim=-1)
                            da_opt = torch.where(denom > 1e-14, r_dot_q / denom.clamp_min(1e-14), torch.zeros_like(denom))
                            sc_new = torch.where(valid_d, torch.round((d[:, b] * sc[:, b, s] + da_opt) / safe_d).clamp(-127.0, 127.0), sc[:, b, s])
                            da = d[:, b] * (sc_new - sc[:, b, s])
                            acc = valid_d & ((da.square() * denom - 2.0 * da * r_dot_q) < -1e-12)
                            da_eff = torch.where(acc, da, torch.zeros_like(da))
                            sc[:, b, s] = torch.where(acc, sc_new, sc[:, b, s])
                            dq = da_eff[:, None] * qs
                            Q[:, c0 + ls0 : c0 + ls1].add_(dq)
                            R_b.addmm_(dq, H_bb[ls0:ls1, :], alpha=-1.0)
                            if phase == 0:
                                a_s = d[:, b] * sc[:, b, s]
                                valid_a = a_s.abs() > 1e-12
                                inv_a = torch.where(valid_a, 1.0 / torch.where(valid_a, a_s, torch.ones_like(a_s)), torch.zeros_like(a_s))
                                h_ss_diag = h_bb_diag[ls0:ls1]
                                valid_h = h_ss_diag > 1e-14
                                inv_h_ss = torch.where(valid_h, 1.0 / h_ss_diag.clamp_min(1e-14), torch.zeros_like(h_ss_diag))
                                for k_loc in range(16):
                                    j = ls0 + k_loc
                                    g_j = R_b[:, j]
                                    q_old_int = Q_u[:, b, j]
                                    q_new_int = torch.round(q_old_int + (g_j * inv_h_ss[k_loc]) * inv_a).clamp(-32.0, 31.0)
                                    dq_j = a_s * (q_new_int - q_old_int)
                                    acc_j = valid_a & valid_h[k_loc] & ((dq_j.square() * h_ss_diag[k_loc] - 2.0 * dq_j * g_j) < -1e-12)
                                    dq_eff = torch.where(acc_j, dq_j, torch.zeros_like(dq_j))
                                    Q_u[:, b, j] = torch.where(acc_j, q_new_int, q_old_int)
                                    Q[:, c0 + j].add_(dq_eff)
                                    R_b.addr_(dq_eff, H_bb[j], alpha=-1.0)
                    R.addmm_(Q[:, c0:c1] - Q_b_start, H_obj[c0:c1, :], alpha=-1.0)
            Q_out[r0:r1] = (d.unsqueeze(-1) * sc.repeat_interleave(16, dim=-1) * Q_u).reshape(M, K)
            packed_chunks.append(
                np.ascontiguousarray(
                    pack_q6_k_bytes(
                        d.reshape(M * n_blk).cpu().numpy(),
                        sc.reshape(M * n_blk, 16).to(torch.int8).cpu().numpy(),
                        Q_u.reshape(M * n_blk, 256).to(torch.int8).cpu().numpy(),
                    )
                ).reshape(-1)
            )
            continue

        if is_iq4:
            kvals = tbl["kvalues_iq4nl"]
            mids = 0.5 * (kvals[:-1] + kvals[1:])
            sh = torch.from_numpy(np.ascontiguousarray(blks_np[:, 2:4]).view(np.uint16).reshape(M * n_blk).copy()).to(dev).to(torch.int64)
            sl = torch.from_numpy(blks_np[:, 4:8].copy()).to(dev).to(torch.int64)
            sl8 = torch.stack([sl & 0x0F, (sl >> 4) & 0x0F], dim=-1).reshape(M * n_blk, 8)
            sh8 = (sh[:, None] >> (torch.arange(8, device=dev, dtype=torch.int64) * 2)[None, :]) & 0x03
            ls = ((sl8 | (sh8 << 4)) - 32).reshape(M, n_blk, 8).float()
            qs_b = torch.from_numpy(blks_np[:, 8:136].copy()).to(dev).reshape(M * n_blk, 8, 16)
            qidx = torch.cat([qs_b & 0x0F, (qs_b >> 4) & 0x0F], dim=-1).reshape(M, n_blk, 256).to(torch.int64)
            Q_u = kvals[qidx]
            Q = (d.unsqueeze(-1) * ls.repeat_interleave(32, dim=-1) * Q_u).reshape(M, K)
            R = P - Q @ H_obj
            for p_idx in range(n_passes):
                if p_idx > 0:
                    R = P - Q @ H_obj
                for b in range(n_blk):
                    c0, c1 = b * 256, (b + 1) * 256
                    H_bb = H_obj[c0:c1, c0:c1]
                    h_bb_diag = H_bb.diagonal()
                    Q_b_start = Q[:, c0:c1].clone()
                    R_b = R[:, c0:c1].clone()
                    valid_d = d[:, b].abs() > 1e-12
                    safe_d = torch.where(valid_d, d[:, b], torch.ones_like(d[:, b]))
                    for s in _sink_indices(8, 32, b):
                        ls0, ls1 = s * 32, (s + 1) * 32
                        H_ss = H_bb[ls0:ls1, ls0:ls1]
                        for phase in (0, 1):
                            qs = Q_u[:, b, ls0:ls1]
                            a_old = d[:, b] * ls[:, b, s]
                            qH = qs @ H_ss
                            denom = (qH * qs).sum(dim=-1)
                            num = ((R_b[:, ls0:ls1] + a_old[:, None] * qH) * qs).sum(dim=-1)
                            a_opt = torch.where(denom > 1e-14, num / denom.clamp_min(1e-14), a_old)
                            ls_new = torch.where(valid_d, torch.round(a_opt / safe_d).clamp(-32.0, 31.0), ls[:, b, s])
                            da = d[:, b] * ls_new - a_old
                            acc = valid_d & ((da.square() * denom - 2.0 * da * (R_b[:, ls0:ls1] * qs).sum(dim=-1)) < -1e-12)
                            da_eff = torch.where(acc, da, torch.zeros_like(da))
                            ls[:, b, s] = torch.where(acc, ls_new, ls[:, b, s])
                            dq = da_eff[:, None] * qs
                            Q[:, c0 + ls0 : c0 + ls1].add_(dq)
                            R_b.addmm_(dq, H_bb[ls0:ls1, :], alpha=-1.0)
                            if phase == 0:
                                a_s = d[:, b] * ls[:, b, s]
                                valid_a = a_s.abs() > 1e-12
                                inv_a = torch.where(valid_a, 1.0 / torch.where(valid_a, a_s, torch.ones_like(a_s)), torch.zeros_like(a_s))
                                h_ss_diag = h_bb_diag[ls0:ls1]
                                valid_h = h_ss_diag > 1e-14
                                inv_h_ss = torch.where(valid_h, 1.0 / h_ss_diag.clamp_min(1e-14), torch.zeros_like(h_ss_diag))
                                for k_loc in range(32):
                                    j = ls0 + k_loc
                                    g_j = R_b[:, j]
                                    u_old = Q_u[:, b, j]
                                    idx_new = torch.bucketize((a_s * u_old + g_j * inv_h_ss[k_loc]) * inv_a, mids)
                                    u_new = kvals[idx_new]
                                    dq_j = a_s * (u_new - u_old)
                                    acc_j = valid_a & valid_h[k_loc] & ((dq_j.square() * h_ss_diag[k_loc] - 2.0 * dq_j * g_j) < -1e-12)
                                    dq_eff = torch.where(acc_j, dq_j, torch.zeros_like(dq_j))
                                    qidx[:, b, j] = torch.where(acc_j, idx_new, qidx[:, b, j])
                                    Q_u[:, b, j] = torch.where(acc_j, u_new, u_old)
                                    Q[:, c0 + j].add_(dq_eff)
                                    R_b.addr_(dq_eff, H_bb[j], alpha=-1.0)
                    R.addmm_(Q[:, c0:c1] - Q_b_start, H_obj[c0:c1, :], alpha=-1.0)
            Q_out[r0:r1] = (d.unsqueeze(-1) * ls.repeat_interleave(32, dim=-1) * Q_u).reshape(M, K)
            packed_chunks.append(
                np.ascontiguousarray(
                    pack_iq4_xs_bytes(
                        d.reshape(M * n_blk).cpu().numpy(),
                        ls.reshape(M * n_blk, 8).to(torch.int8).cpu().numpy(),
                        qidx.reshape(M * n_blk, 256).to(torch.uint8).cpu().numpy(),
                    )
                ).reshape(-1)
            )
            continue

        # Exact IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S unpack, sink-only polish (frozen d & frozen body R), repack
        assert H_tt_inv_f32 is not None and p_t_all is not None
        if qid == TYPE_IQ2_S:
            gl = torch.from_numpy(blks_np[:, 2:34].copy()).to(dev).to(torch.int32)
            qh = torch.from_numpy(blks_np[:, 66:74].copy()).to(dev).to(torch.int32)
            qh32 = torch.stack([qh & 3, (qh >> 2) & 3, (qh >> 4) & 3, (qh >> 6) & 3], dim=-1).reshape(M * n_blk, 32)
            g_arr = (gl | (qh32 << 8)).reshape(M, n_blk, 32)
            sb = torch.from_numpy(blks_np[:, 34:66].copy()).to(dev).reshape(M, n_blk, 32)
            s_neg_arr = ((sb.unsqueeze(-1) >> tbl["s07_u8"]) & 1).bool()
            sc = torch.from_numpy(blks_np[:, 74:82].copy()).to(dev)
            ls = torch.stack([sc & 0x0F, sc >> 4], dim=-1).reshape(M, n_blk, 16).float()
            Q_u = (grid[g_arr] * torch.where(s_neg_arr, -1.0, 1.0)).reshape(M, n_blk, 256)
        elif qid == TYPE_IQ2_XS:
            qs16 = torch.from_numpy(np.ascontiguousarray(blks_np[:, 2:66]).view(np.uint16).reshape(M, n_blk, 32).copy()).to(dev).to(torch.int32)
            g_arr = qs16 & 0x1FF
            s_arr = ((qs16 >> 9) & 0x7F).to(torch.uint8)
            sc = torch.from_numpy(blks_np[:, 66:74].copy()).to(dev)
            ls = torch.stack([sc & 0x0F, sc >> 4], dim=-1).reshape(M, n_blk, 16).float()
            Q_u = (grid[g_arr] * ksigns_pm1[s_arr.long()]).reshape(M, n_blk, 256)
        elif qid == TYPE_IQ2_XXS:
            qs = torch.from_numpy(blks_np[:, 2:66].copy()).reshape(M * n_blk, 8, 8)
            g_arr = qs[:, :, 0:4].to(dev).to(torch.int32).reshape(M, n_blk, 32)
            hi = qs[:, :, 4:8].contiguous().view(torch.int32).squeeze(-1).to(dev).to(torch.int64) & 0xFFFFFFFF
            s_arr = torch.stack([hi & 0x7F, (hi >> 7) & 0x7F, (hi >> 14) & 0x7F, (hi >> 21) & 0x7F], dim=-1).reshape(M, n_blk, 32).to(torch.uint8)
            ls = ((hi >> 28) & 0xF).reshape(M, n_blk, 8).float()
            Q_u = (grid[g_arr] * ksigns_pm1[s_arr.long()]).reshape(M, n_blk, 256)
        elif qid == TYPE_IQ3_S:
            gl = torch.from_numpy(blks_np[:, 2:66].copy()).to(dev).to(torch.int32)
            qh = torch.from_numpy(blks_np[:, 66:74].copy()).to(dev).to(torch.int32)
            qh64 = ((qh.unsqueeze(-1) >> torch.arange(8, device=dev, dtype=torch.int32)) & 1).reshape(M * n_blk, 64)
            g_arr = (gl | (qh64 << 8)).reshape(M, n_blk, 64)
            sb = torch.from_numpy(blks_np[:, 74:106].copy()).to(dev).reshape(M, n_blk, 32)
            s_neg_arr = ((sb.unsqueeze(-1) >> tbl["s07_u8"]) & 1).bool().reshape(M, n_blk, 64, 4)
            sc = torch.from_numpy(blks_np[:, 106:110].copy()).to(dev)
            ls = torch.stack([sc & 0x0F, sc >> 4], dim=-1).reshape(M, n_blk, 8).float()
            Q_u = (grid[g_arr] * torch.where(s_neg_arr, -1.0, 1.0)).reshape(M, n_blk, 256)
        else:  # TYPE_IQ3_XXS
            g_arr = torch.from_numpy(blks_np[:, 2:66].copy()).to(dev).to(torch.int32).reshape(M, n_blk, 64)
            sc32 = torch.from_numpy(blks_np[:, 66:98].copy()).reshape(M * n_blk, 8, 4).contiguous().view(torch.int32).squeeze(-1).to(dev).to(torch.int64) & 0xFFFFFFFF
            s_arr = torch.stack([sc32 & 0x7F, (sc32 >> 7) & 0x7F, (sc32 >> 14) & 0x7F, (sc32 >> 21) & 0x7F], dim=-1).reshape(M, n_blk, 32).to(torch.uint8)
            ls = ((sc32 >> 28) & 0xF).reshape(M, n_blk, 8).float()
            g_pair = g_arr.reshape(M, n_blk, 32, 2)
            Q_u = (torch.cat([grid[g_pair[:, :, :, 0]], grid[g_pair[:, :, :, 1]]], dim=-1) * ksigns_pm1[s_arr.long()]).reshape(M, n_blk, 256)

        Q = (d.unsqueeze(-1) * _cf(ls).repeat_interleave(sub_w, dim=-1) * Q_u).reshape(M, K)
        R = P - Q @ H_obj

        for p_idx in range(n_passes):
            if p_idx > 0:
                R = P - Q @ H_obj
            for b in range(n_blk):
                c0, c1 = b * 256, (b + 1) * 256
                H_bb = H_obj[c0:c1, c0:c1]
                Q_b_start = Q[:, c0:c1].clone()
                R_b = R[:, c0:c1].clone()
                sink_subs = _sink_indices(n_sub, sub_w, b)
                sink_tups = _sink_indices(n_tup, t_w, b)
                valid_d = d[:, b].abs() > 1e-12
                safe_d = torch.where(valid_d, d[:, b], torch.ones_like(d[:, b]))

                # Step A: Optimize 4-bit ls ONLY on sink subblocks ({0,4} or {0,1,8,9}), holding d frozen
                for s in sink_subs:
                    ls0, ls1 = s * sub_w, (s + 1) * sub_w
                    H_ss = H_bb[ls0:ls1, ls0:ls1]
                    qs = Q_u[:, b, ls0:ls1]
                    a_old = d[:, b] * _cf(ls[:, b, s])
                    qH = qs @ H_ss
                    denom = (qH * qs).sum(dim=-1)
                    num = ((R_b[:, ls0:ls1] + a_old[:, None] * qH) * qs).sum(dim=-1)
                    a_opt = torch.where(denom > 1e-14, num / denom.clamp_min(1e-14), a_old)
                    ls_new = torch.where(valid_d, _inv_cf((a_opt / safe_d).clamp_min(0.0)), ls[:, b, s])
                    da = d[:, b] * _cf(ls_new) - a_old
                    acc = valid_d & ((da.square() * denom - 2.0 * da * (R_b[:, ls0:ls1] * qs).sum(dim=-1)) < -1e-12)
                    da_eff = torch.where(acc, da, torch.zeros_like(da))
                    ls[:, b, s] = torch.where(acc, ls_new, ls[:, b, s])
                    dq = da_eff[:, None] * qs
                    Q[:, c0 + ls0 : c0 + ls1].add_(dq)
                    R_b.addmm_(dq, H_bb[ls0:ls1, :], alpha=-1.0)

                # Step B: Block-Newton tuple polish ONLY on sink tuples, holding d & body R frozen
                db_all = (d[:, b : b + 1] * _cf(ls[:, b, :])).repeat_interleave(tup_per_sub, dim=-1)
                for t in sink_tups:
                    lt0, lt1 = t * t_w, (t + 1) * t_w
                    ts, te = c0 + lt0, c0 + lt1
                    H_tt = H_bb[lt0:lt1, lt0:lt1]
                    db = db_all[:, t]
                    valid_db = db.abs() > 1e-12
                    q_old = Q[:, ts:te]
                    c_t = R_b[:, lt0:lt1] + q_old @ H_tt
                    w_eff = c_t @ H_tt_inv_f32[b, t]
                    w_wt = p_t_all[b, t]
                    cur_val = ((q_old @ H_tt) * q_old).sum(dim=-1) - 2.0 * (q_old * c_t).sum(dim=-1)

                    if qid in (TYPE_IQ2_S, TYPE_IQ3_S):
                        h_gn2 = g2 @ w_wt
                        db_a = db.abs().clamp_min(1e-12)
                        dot = (w_eff.abs() * w_wt[None, :]) @ grid.T
                        diag_sc = db_a.square()[:, None] * h_gn2[None, :] - 2.0 * db_a[:, None] * dot
                        k_c = min(eff_top_k, int(grid.shape[0]))
                        top_idx = torch.topk(diag_sc, k=k_c, dim=-1, largest=False).indices
                        s_neg_c = (w_eff < 0.0) ^ (db[:, None] < 0.0)
                        cand_u = grid[top_idx] * torch.where(s_neg_c, -1.0, 1.0)[:, None, :]
                        cand_q = db[:, None, None] * cand_u
                        cand_val = (torch.einsum("mkj,jl->mkl", cand_q, H_tt) * cand_q).sum(dim=-1) - 2.0 * (cand_q * c_t[:, None, :]).sum(dim=-1)
                        best_val, best_k = cand_val.min(dim=-1)
                        best_g = top_idx[row_arange, best_k].to(torch.int32)
                        best_u = cand_u[row_arange, best_k]
                        best_q = cand_q[row_arange, best_k]
                        s_neg_best = s_neg_c

                        h_tt_diag = H_tt.diagonal()
                        dL_fl_b = 4.0 * best_q.square() * h_tt_diag[None, :] - 4.0 * best_q * ((best_q @ H_tt) - c_t)
                        min_dL_fl_b, best_f_b = dL_fl_b.min(dim=-1)
                        do_fl_b = min_dL_fl_b < -1e-12
                        fl_mask_b = torch.zeros_like(s_neg_best)
                        fl_mask_b.scatter_(1, best_f_b[:, None], do_fl_b[:, None])
                        s_neg_best = s_neg_best ^ fl_mask_b
                        fl_sgn_b = torch.where(fl_mask_b, -1.0, 1.0)
                        best_u = best_u * fl_sgn_b
                        best_q = best_q * fl_sgn_b
                        best_val = torch.where(do_fl_b, best_val + min_dL_fl_b, best_val)

                        acc = valid_db & (best_val < cur_val - 1e-12)
                        g_arr[:, b, t] = torch.where(acc, best_g, g_arr[:, b, t])
                        s_neg_arr[:, b, t] = torch.where(acc[:, None], s_neg_best, s_neg_arr[:, b, t])
                        dq = torch.where(acc[:, None], best_q - q_old, torch.zeros_like(q_old))
                        Q_u[:, b, lt0:lt1] = torch.where(acc[:, None], best_u, Q_u[:, b, lt0:lt1])
                        Q[:, ts:te].add_(dq)
                        R_b.addmm_(dq, H_bb[lt0:lt1, :], alpha=-1.0)

                    elif qid in (TYPE_IQ2_XXS, TYPE_IQ2_XS):
                        w_pos = torch.where(db[:, None] >= 0.0, w_eff, -w_eff)
                        neg = w_pos < 0.0
                        odd = (neg.sum(dim=1) & 1).bool()
                        h_gn2 = g2 @ w_wt
                        db_a = db.abs().clamp_min(1e-12)
                        abs_h = w_pos.abs() * w_wt[None, :]
                        sc_e = db_a.square()[:, None] * h_gn2[None, :] - 2.0 * db_a[:, None] * (abs_h @ grid.T)
                        min_raw, min_j = (abs_h[:, None, :] * grid[None, :, :]).min(dim=-1)
                        sc_eff = torch.where(odd[:, None], sc_e + (4.0 * db_a)[:, None] * min_raw, sc_e)
                        k_c = min(eff_top_k, int(grid.shape[0]))
                        top_idx = torch.topk(sc_eff, k=k_c, dim=-1, largest=False).indices
                        flip_j = min_j.gather(1, top_idx)
                        neg_c = neg[:, None, :].expand(M, k_c, 8).clone()
                        flip_m = torch.zeros((M, k_c, 8), device=dev, dtype=torch.bool)
                        flip_m.scatter_(2, flip_j[:, :, None], odd[:, None, None].expand(M, k_c, 1))
                        final_neg_c = neg_c ^ flip_m
                        cand_u = grid[top_idx] * torch.where(final_neg_c, -1.0, 1.0)
                        cand_q = db[:, None, None] * cand_u
                        cand_val = (torch.einsum("mkj,jl->mkl", cand_q, H_tt) * cand_q).sum(dim=-1) - 2.0 * (cand_q * c_t[:, None, :]).sum(dim=-1)
                        best_val, best_k = cand_val.min(dim=-1)
                        best_g = top_idx[row_arange, best_k].to(torch.int32)
                        best_neg = final_neg_c[row_arange, best_k]
                        best_sidx = mask_to_sidx[(best_neg.long() * bit_w_8).sum(dim=1)].to(torch.uint8)
                        best_u = grid[best_g] * ksigns_pm1[best_sidx.long()]
                        best_q = db[:, None] * best_u
                        acc = valid_db & (best_val < cur_val - 1e-12)
                        g_arr[:, b, t] = torch.where(acc, best_g, g_arr[:, b, t])
                        s_arr[:, b, t] = torch.where(acc, best_sidx, s_arr[:, b, t])
                        dq = torch.where(acc[:, None], best_q - q_old, torch.zeros_like(q_old))
                        Q_u[:, b, lt0:lt1] = torch.where(acc[:, None], best_u, Q_u[:, b, lt0:lt1])
                        Q[:, ts:te].add_(dq)
                        R_b.addmm_(dq, H_bb[lt0:lt1, :], alpha=-1.0)

                    else:  # TYPE_IQ3_XXS
                        w_pos = torch.where(db[:, None] >= 0.0, w_eff, -w_eff)
                        neg = w_pos < 0.0
                        odd = (neg.sum(dim=1) & 1).bool()
                        db_a = db.abs().clamp_min(1e-12)
                        n_cand, kh = k4 * k4, k4 // 2
                        n_half = kh * k4
                        ev_idx, od_idx, od_j = [], [], []
                        for a in (0, 1):
                            ya = w_pos[:, 4 * a : 4 * a + 4].abs()
                            ha = w_wt[4 * a : 4 * a + 4]
                            ya_h = ya * ha[None, :]
                            sc_e = db_a.square()[:, None] * (g2 @ ha)[None, :] - 2.0 * db_a[:, None] * (ya_h @ grid.T)
                            ev_idx.append(torch.topk(sc_e, k=k4, dim=-1, largest=False).indices)
                            min_raw, mj = (ya_h[:, None, :] * grid[None, :, :]).min(dim=-1)
                            oi_k = torch.topk(sc_e + (4.0 * db_a)[:, None] * min_raw, k=kh, dim=-1, largest=False).indices
                            od_idx.append(oi_k)
                            od_j.append(mj.gather(1, oi_k))
                        g0_ev = ev_idx[0][:, :, None].expand(M, k4, k4).reshape(M, n_cand)
                        g1_ev = ev_idx[1][:, None, :].expand(M, k4, k4).reshape(M, n_cand)
                        g0_o0 = od_idx[0][:, :, None].expand(M, kh, k4).reshape(M, n_half)
                        g1_o0 = ev_idx[1][:, None, :].expand(M, kh, k4).reshape(M, n_half)
                        fj_o0 = od_j[0][:, :, None].expand(M, kh, k4).reshape(M, n_half)
                        g0_o1 = ev_idx[0][:, :, None].expand(M, k4, kh).reshape(M, n_half)
                        g1_o1 = od_idx[1][:, None, :].expand(M, k4, kh).reshape(M, n_half)
                        fj_o1 = (od_j[1][:, None, :] + 4).expand(M, k4, kh).reshape(M, n_half)
                        g0_c = torch.where(odd[:, None], torch.cat([g0_o0, g0_o1], dim=1), g0_ev)
                        g1_c = torch.where(odd[:, None], torch.cat([g1_o0, g1_o1], dim=1), g1_ev)
                        fj_od = torch.cat([fj_o0, fj_o1], dim=1)
                        neg_c = neg[:, None, :].expand(M, n_cand, 8).clone()
                        flip_m = torch.zeros((M, n_cand, 8), device=dev, dtype=torch.bool)
                        flip_m.scatter_(2, fj_od[:, :, None], odd[:, None, None].expand(M, n_cand, 1))
                        final_neg_c = neg_c ^ flip_m
                        cand_u = torch.cat([grid[g0_c], grid[g1_c]], dim=-1) * torch.where(final_neg_c, -1.0, 1.0)
                        cand_q = db[:, None, None] * cand_u
                        cand_val = (torch.einsum("mkj,jl->mkl", cand_q, H_tt) * cand_q).sum(dim=-1) - 2.0 * (cand_q * c_t[:, None, :]).sum(dim=-1)
                        best_val, best_k = cand_val.min(dim=-1)
                        best_g0 = g0_c[row_arange, best_k].to(torch.int32)
                        best_g1 = g1_c[row_arange, best_k].to(torch.int32)
                        best_sidx = mask_to_sidx[(final_neg_c[row_arange, best_k].long() * bit_w_8).sum(dim=1)].to(torch.uint8)
                        best_u = torch.cat([grid[best_g0], grid[best_g1]], dim=-1) * ksigns_pm1[best_sidx.long()]
                        best_q = db[:, None] * best_u
                        acc = valid_db & (best_val < cur_val - 1e-12)
                        g_arr[:, b, 2 * t] = torch.where(acc, best_g0, g_arr[:, b, 2 * t])
                        g_arr[:, b, 2 * t + 1] = torch.where(acc, best_g1, g_arr[:, b, 2 * t + 1])
                        s_arr[:, b, t] = torch.where(acc, best_sidx, s_arr[:, b, t])
                        dq = torch.where(acc[:, None], best_q - q_old, torch.zeros_like(q_old))
                        Q_u[:, b, lt0:lt1] = torch.where(acc[:, None], best_u, Q_u[:, b, lt0:lt1])
                        Q[:, ts:te].add_(dq)
                        R_b.addmm_(dq, H_bb[lt0:lt1, :], alpha=-1.0)

                # Step C1: Re-polish 4-bit ls ONLY on sink subblocks (Step C2 d-Ray omitted so d never changes!)
                safe_d64 = torch.where(valid_d, d[:, b].to(torch.float64), torch.ones((M,), device=dev, dtype=torch.float64))
                for s in sink_subs:
                    ls0, ls1 = s * sub_w, (s + 1) * sub_w
                    H_ss = H_bb[ls0:ls1, ls0:ls1]
                    qs = Q_u[:, b, ls0:ls1]
                    a_old64 = (d[:, b] * _cf(ls[:, b, s])).to(torch.float64)
                    qH = qs @ H_ss
                    denom64 = (qH.to(torch.float64) * qs.to(torch.float64)).sum(dim=-1)
                    r_dot64 = (R_b[:, ls0:ls1].to(torch.float64) * qs.to(torch.float64)).sum(dim=-1)
                    a_opt64 = torch.where(denom64 > 1e-14, a_old64 + r_dot64 / denom64.clamp_min(1e-14), a_old64)
                    ls_new = torch.where(valid_d, _inv_cf((a_opt64 / safe_d64).clamp_min(0.0).float()), ls[:, b, s])
                    da64 = d[:, b].to(torch.float64) * _cf(ls_new).to(torch.float64) - a_old64
                    acc_ls = valid_d & ((da64.square() * denom64 - 2.0 * da64 * r_dot64) < -1e-12)
                    da_eff = torch.where(acc_ls, da64, torch.zeros_like(da64)).float()
                    ls[:, b, s] = torch.where(acc_ls, ls_new, ls[:, b, s])
                    dq_ls = da_eff[:, None] * qs
                    Q[:, c0 + ls0 : c0 + ls1].add_(dq_ls)
                    R_b.addmm_(dq_ls, H_bb[ls0:ls1, :], alpha=-1.0)

                R.addmm_(Q[:, c0:c1] - Q_b_start, H_obj[c0:c1, :], alpha=-1.0)

        Q_out[r0:r1] = (d.unsqueeze(-1) * _cf(ls).repeat_interleave(sub_w, dim=-1) * Q_u).reshape(M, K)
        d_c = d.reshape(M * n_blk).cpu().numpy()
        ls_c = ls.reshape(M * n_blk, n_sub).to(torch.uint8).cpu().numpy()
        g_c = g_arr.reshape(M * n_blk, -1).cpu().numpy()
        if qid == TYPE_IQ2_S:
            s_c = (s_neg_arr.to(torch.uint8) << tbl["s07_u8"]).sum(dim=-1).to(torch.uint8).reshape(M * n_blk, 32).cpu().numpy()
            chunk_packed = pack_iq2_s_bytes(d_c, ls_c, g_c, s_c)
        elif qid == TYPE_IQ3_S:
            s_c = (s_neg_arr.reshape(M, n_blk, 32, 8).to(torch.uint8) << tbl["s07_u8"]).sum(dim=-1).to(torch.uint8).reshape(M * n_blk, 32).cpu().numpy()
            chunk_packed = pack_iq3_s_bytes(d_c, ls_c, g_c, s_c)
        elif qid == TYPE_IQ2_XS:
            chunk_packed = pack_iq2_xs_bytes(d_c, ls_c, g_c, s_arr.reshape(M * n_blk, 32).cpu().numpy())
        elif qid == TYPE_IQ2_XXS:
            chunk_packed = pack_iq2_xxs_bytes(d_c, ls_c, g_c, s_arr.reshape(M * n_blk, 32).cpu().numpy())
        else:
            chunk_packed = pack_iq3_xxs_bytes(d_c, ls_c, g_c, s_arr.reshape(M * n_blk, 32).cpu().numpy())
        packed_chunks.append(np.ascontiguousarray(chunk_packed).reshape(-1))

    packed_out = np.concatenate(packed_chunks) if len(packed_chunks) > 1 else packed_chunks[0]
    return packed_out, Q_out


@torch.no_grad()
def quantize_wo_p18_centered_sub32(
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wgate: torch.Tensor,
    wo: torch.Tensor,
    H_o_raw: torch.Tensor,
    mu_o: torch.Tensor,
    Sigma_o_raw: torch.Tensor,
    pre_o_val: Sequence[torch.Tensor] | torch.Tensor,
    guard_doms: Sequence[int],
    qtype_id: int,
    *,
    post_attn_norm: Optional[torch.Tensor] = None,
    post_norm_eps: float = 1e-8,
    n_head: int = V4_N_HEAD,
    n_head_kv: int = V4_N_HEAD_KV,
    head_dim: int = V4_HEAD_DIM,
    subblock_size: int = 32,
    s_min: float = OMEGA_GAUGE_S_MIN,
    s_max: float = OMEGA_GAUGE_S_MAX,
    s_sink_min: float = 0.40,
    s_sink_max: float = OMEGA_GAUGE_S_MAX,
    gamma: float = 0.25,
    eps: float = 1e-8,
    allow_kv_swap: bool = False,
    damp_frac: float = 0.01,
    shrinkage_eta: Optional[float] = None,
    cdq_passes: Optional[int] = None,
    subblock_ldlq: bool = True,
    row_chunk: int = 32_768,
    domain_tol: float = 1.02,
    p999_tol: float = 1.05,
    l_max_tol: float = 1.10,
    n_domains: int = 5,
) -> Tuple[
    Dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    np.ndarray,
    torch.Tensor,
    Dict[str, Any],
]:
    """Exact T25g P18 GQA KV-group-shared Centered-Body + Post-Schur Homogenized + Frozen-R Subblock32 `W_O`.

    Runs a 3-way monotone tournament guard (`default_wo_rms` vs `E25 snr_subblock32` vs `V4 P18`).
    """
    dev = wo.device
    qid = int(qtype_id)
    bsz, _ = BLOCK_SPECS_ALL[qid]
    eff_eta = eta_for_qtype(qid) if shrinkage_eta is None else float(shrinkage_eta)
    eff_cdq = cdq_passes_for_qtype(qid) if cdq_passes is None else int(cdq_passes)
    g = n_head // n_head_kv
    d_out, d_o = int(wo.shape[0]), int(wo.shape[1])
    assert d_o == n_head * head_dim
    sb_w = int(subblock_size) if int(subblock_size) < head_dim else max(1, head_dim // 4)

    if isinstance(pre_o_val, torch.Tensor):
        if pre_o_val.ndim == 3:
            seqs_val = [pre_o_val[i].to(device=dev) for i in range(int(pre_o_val.shape[0]))]
        elif pre_o_val.ndim == 2 and len(guard_doms) == 1:
            seqs_val = [pre_o_val.to(device=dev)]
        else:
            raise ValueError(f"Tensor pre_o_val shape {tuple(pre_o_val.shape)} incompatible with len(guard_doms)={len(guard_doms)}")
    else:
        seqs_val = [t.to(device=dev) for t in pre_o_val]
    if len(seqs_val) != len(guard_doms) or not seqs_val:
        raise ValueError(f"pre_o_val len ({len(seqs_val)}) must match non-empty guard_doms len ({len(guard_doms)})")

    # Shrink H_o and Sigma_o ONCE with eff_eta (monomial gauges commute with Ledoit-Wolf shrinkage!)
    H_sym_raw = 0.5 * (H_o_raw.to(device=dev, dtype=torch.float32) + H_o_raw.to(device=dev, dtype=torch.float32).T)
    Sig_sym_raw = 0.5 * (Sigma_o_raw.to(device=dev, dtype=torch.float32) + Sigma_o_raw.to(device=dev, dtype=torch.float32).T)
    H_sh_base = apply_lw_shrinkage(H_sym_raw, eff_eta) if eff_eta > 0.0 else H_sym_raw.clone()
    Sig_sh_base = apply_lw_shrinkage(Sig_sym_raw, eff_eta) if eff_eta > 0.0 else Sig_sym_raw.clone()
    x_o_rms = H_sym_raw.diagonal().clamp_min(1e-12).sqrt()
    var_o = Sig_sym_raw.diagonal().clamp_min(0.0)

    wo_ref = wo.float()
    y_ref: List[torch.Tensor] = []
    for po in seqs_val:
        y = F.linear(po.float(), wo_ref)
        if post_attn_norm is not None:
            y = _rms_norm(y, post_attn_norm, post_norm_eps)
        y_ref.append(y)

    def _eval_holdout(gauge_c: Mapping[str, torch.Tensor], q_wo_c: torch.Tensor) -> Dict[str, Any]:
        perm_t, inv_s = _wreath_perm_and_inv_s(
            gauge_c, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim, device=dev
        )
        qf = q_wo_c.float()
        y_c_list: List[torch.Tensor] = []
        for po in seqs_val:
            po_g = po.float().index_select(-1, perm_t) * inv_s
            yc = F.linear(po_g, qf)
            if post_attn_norm is not None:
                yc = _rms_norm(yc, post_attn_norm, post_norm_eps)
            y_c_list.append(yc)
        return eval_five_domain_guard(y_c_list, y_ref, guard_doms, n_domains=n_domains)

    def _run_std_or_snr(gauge_c: Dict[str, torch.Tensor]) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, torch.Tensor, Dict[str, Any]
    ]:
        wq_c, wk_c, wv_c, wg_c, wo_c = apply_wreath_monomial_gqa_gauge(
            wq, wk, wv, wgate, wo, gauge_c, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim
        )
        H_c = transform_ho_under_wreath_gauge(
            H_sh_base, gauge_c, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim
        )
        pc_c = prepare_ldlq_cholesky(H_c, bsz=bsz, damp_frac=damp_frac, shrinkage_eta=0.0)
        raw_c, q_c = _quantize_matrix_omega(
            wo_c, H_c, qid, damp_frac=damp_frac, shrinkage_eta=0.0,
            cdq_passes=eff_cdq, subblock_ldlq=subblock_ldlq, precomp=pc_c, row_chunk=row_chunk,
        )
        return wq_c, wk_c, wv_c, wg_c, wo_c, raw_c, q_c, _eval_holdout(gauge_c, q_c)

    # Candidate 0: Baseline default_wo_rms
    gauge_std = compute_wreath_monomial_gqa_gauge(
        wq, wv, wgate, wo, x_o_rms,
        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
        s_min=s_min, s_max=s_max, gamma=gamma, allow_kv_swap=allow_kv_swap,
    )
    wq_std, wk_std, wv_std, wg_std, wo_std, raw_std, q_std, m_std = _run_std_or_snr(gauge_std)

    # Candidate 1: E25 snr_subblock32
    gauge_snr = compute_snr_wreath_monomial_gqa_gauge(
        wq, wv, wgate, wo, mu_o, var_o,
        x_o_rms=x_o_rms, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
        subblock_size=sb_w, s_min=s_min, s_max=s_max, gamma=gamma, eps=eps, allow_kv_swap=allow_kv_swap,
    )
    wq_snr, wk_snr, wv_snr, wg_snr, wo_snr, raw_snr, q_snr, m_snr = _run_std_or_snr(gauge_snr)

    # Candidate 2: V4 P18 (Centered-Body s_kv_0 + FP64 Block-Schur + Post-Schur s_S_star + Frozen-R Sink Polish)
    pi_kv = gauge_snr["pi_kv"].clone()
    pi_h = gauge_snr["pi_h"].clone()
    pi_c = gauge_snr["pi_c"].clone()

    var_3d = var_o.reshape(n_head_kv, g, head_dim)
    sigma_kv_unsorted = var_3d.mean(dim=1).sqrt()  # [n_head_kv, head_dim] centered std
    wo_4d = wo.float().reshape(d_out, n_head_kv, g, head_dim)
    wo_rms_unsorted = wo_4d.square().mean(dim=(0, 2)).sqrt()  # [n_head_kv, head_dim]
    wv_rms_unsorted = wv.float().square().mean(dim=1).sqrt().reshape(n_head_kv, head_dim)

    s_kv_0 = torch.ones((n_head_kv, head_dim), device=dev, dtype=torch.float32)
    wv_rms_sorted = torch.empty((n_head_kv, head_dim), device=dev, dtype=torch.float32)
    body_ratios: List[torch.Tensor] = []
    for kv_new in range(n_head_kv):
        kv_old = int(pi_kv[kv_new].item())
        pc = pi_c[kv_new]
        wv_rms_sorted[kv_new] = wv_rms_unsorted[kv_old].index_select(0, pc)
        sig_b = sigma_kv_unsorted[kv_old].index_select(0, pc)[sb_w:]
        wor_b = wo_rms_unsorted[kv_old].index_select(0, pc)[sb_w:]
        body_ratios.append((sig_b.clamp_min(1e-6) / wor_b.clamp_min(1e-6)).pow(float(gamma)))
    body_ratio_mat = torch.stack(body_ratios, dim=0)
    med_body = body_ratio_mat.median().clamp_min(1e-6)
    s_body = (body_ratio_mat / med_body).clamp(float(s_min), float(s_max))
    s_kv_0[:, sb_w:] = torch.where(wv_rms_sorted[:, sb_w:] > 1e-12, s_body, torch.ones_like(s_body))
    s_kv_0[:, :sb_w] = 1.0

    gauge_0: Dict[str, torch.Tensor] = {
        "pi_kv": pi_kv,
        "pi_h": pi_h,
        "pi_c": pi_c,
        "s_kv": s_kv_0,
    }
    _, _, _, _, wo_0 = apply_wreath_monomial_gqa_gauge(
        wq, wk, wv, wgate, wo, gauge_0, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim
    )
    H_sh_0 = transform_ho_under_wreath_gauge(
        H_sh_base, gauge_0, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim
    )
    Sig_sh_0 = transform_ho_under_wreath_gauge(
        Sig_sh_base, gauge_0, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim
    )

    sb_mask = torch.zeros((n_head, head_dim), device=dev, dtype=torch.bool)
    sb_mask[:, :sb_w] = True
    sink_mask_flat = sb_mask.reshape(d_o)
    sink_idx = sink_mask_flat.nonzero(as_tuple=False).squeeze(-1)
    rest_idx = (~sink_mask_flat).nonzero(as_tuple=False).squeeze(-1)

    H_SS_0 = H_sh_0.index_select(0, sink_idx).index_select(1, sink_idx)
    H_RS_0 = H_sh_0.index_select(0, rest_idx).index_select(1, sink_idx)
    Sigma_RR = Sig_sh_0.index_select(0, rest_idx).index_select(1, rest_idx)

    Pi_RS_0, _ = _solve_block_schur_pi_rs(H_SS_0, H_RS_0, damp_frac=damp_frac)

    H_blk_0 = torch.zeros((d_o, d_o), device=dev, dtype=torch.float32)
    H_blk_0[rest_idx[:, None], rest_idx[None, :]] = Sigma_RR
    H_blk_0[sink_idx[:, None], sink_idx[None, :]] = H_SS_0

    # 1-pass provisional LDLQ under block_diag(Sigma_RR, H_SS_0)
    pc_blk_0 = prepare_ldlq_cholesky(H_blk_0, bsz=bsz, damp_frac=damp_frac, shrinkage_eta=0.0)
    _, Q_prov_0 = quantize_tensor_ldlq_ggml(
        wo_0, H_blk_0, qid, damp_frac=damp_frac, use_block_order=True,
        row_chunk=row_chunk, subblock_ldlq=subblock_ldlq, precomp=pc_blk_0, shrinkage_eta=0.0,
    )
    del pc_blk_0, H_blk_0
    Delta_R_0 = Q_prov_0.float().index_select(1, rest_idx) - wo_0.float().index_select(1, rest_idx)
    W_S_star_0 = wo_0.float().index_select(1, sink_idx) - (Delta_R_0 @ Pi_RS_0)
    del Q_prov_0, Delta_R_0

    # KV-group-shared post-Schur homogenization s_S_star = (M_R / M_S).clamp(0.40, 1.33) ([n_head_kv, 32])
    wo_0_4d = wo_0.float().reshape(d_out, n_head_kv, g, head_dim)
    M_R = wo_0_4d[:, :, :, sb_w:].square().mean(dim=(0, 2, 3)).sqrt().clamp_min(1e-8)[:, None]  # [n_head_kv, 1]
    M_S = W_S_star_0.reshape(d_out, n_head_kv, g, sb_w).square().mean(dim=(0, 2)).sqrt().clamp_min(1e-8)  # [n_head_kv, sb_w]
    s_S_raw = (M_R / M_S).clamp(float(s_sink_min), float(s_sink_max))
    s_S_star = torch.where(wv_rms_sorted[:, :sb_w] > 1e-12, s_S_raw, torch.ones_like(s_S_raw))

    s_kv_total = s_kv_0.clone()
    s_kv_total[:, :sb_w] = s_S_star
    gauge_p18: Dict[str, torch.Tensor] = {
        "pi_kv": pi_kv,
        "pi_h": pi_h,
        "pi_c": pi_c,
        "s_kv": s_kv_total,
        "snr_kv": gauge_snr["snr_kv"].clone(),
        "s_S_star": s_S_star,
        "subblock_sink_mask": sink_mask_flat,
    }
    # Dividing W_V[kv, :32, :] by s_S_star and multiplying W_O[:, kv, :, :32] by s_S_star
    wq_1, wk_1, wv_1, wg_1, wo_1 = apply_wreath_monomial_gqa_gauge(
        wq, wk, wv, wgate, wo, gauge_p18, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim
    )
    inv_s_S_flat = (1.0 / s_S_star[:, None, :].expand(n_head_kv, g, sb_w).reshape(-1))
    H_SS_1 = H_SS_0 * (inv_s_S_flat[:, None] * inv_s_S_flat[None, :])
    H_SS_1 = 0.5 * (H_SS_1 + H_SS_1.T)
    H_RS_1 = H_RS_0 * inv_s_S_flat[None, :]
    Pi_RS_1, lam_S_1 = _solve_block_schur_pi_rs(H_SS_1, H_RS_1, damp_frac=damp_frac)

    # Shared-d 2-pass LDLQ+CDQ (cdq_passes=2, subblock_ldlq=True) under block_diag(Sigma_RR, H_SS_1)
    H_blk_1 = torch.zeros((d_o, d_o), device=dev, dtype=torch.float32)
    H_blk_1[rest_idx[:, None], rest_idx[None, :]] = Sigma_RR
    H_blk_1[sink_idx[:, None], sink_idx[None, :]] = H_SS_1
    pc_blk_1 = prepare_ldlq_cholesky(H_blk_1, bsz=bsz, damp_frac=damp_frac, shrinkage_eta=0.0)
    p18_cdq_passes = 2 if qid in CDQUANT_SUPPORTED_QTYPES else 0
    raw_1, _ = _quantize_matrix_omega(
        wo_1, H_blk_1, qid, damp_frac=damp_frac, shrinkage_eta=0.0,
        cdq_passes=p18_cdq_passes, subblock_ldlq=True, precomp=pc_blk_1, row_chunk=row_chunk,
    )
    del pc_blk_1, H_blk_1
    Q_1_deq = dequantize_blocks_torch(raw_1, qid, device=dev, out_dtype=torch.float32).reshape(d_out, d_o)

    # Freeze d and body R subblocks so Delta_R_1 never changes by 1 bit; selectively polish ONLY sink subblocks
    Delta_R_1 = Q_1_deq.index_select(1, rest_idx) - wo_1.float().index_select(1, rest_idx)
    W_S_target = wo_1.float().index_select(1, sink_idx) - (Delta_R_1 @ Pi_RS_1)

    if bsz == 32 and qid == TYPE_Q8_0:
        # Q8_0 has independent 32-col blocks (34 B each); quantize sink 32-blocks directly without touching R blocks
        pc_ss_32 = prepare_ldlq_cholesky(H_SS_1, bsz=32, damp_frac=damp_frac, shrinkage_eta=0.0)
        raw_s_q8, _ = quantize_tensor_ldlq_ggml(
            W_S_target, H_SS_1, TYPE_Q8_0, damp_frac=damp_frac, use_block_order=True,
            row_chunk=row_chunk, subblock_ldlq=True, precomp=pc_ss_32, shrinkage_eta=0.0,
        )
        raw_p18_blks = np.ascontiguousarray(raw_1, dtype=np.uint8).reshape(d_out, d_o // 32, 34).copy()
        sink_blk32 = [b32 for b32 in range(d_o // 32) if ((b32 * 32) % head_dim) < sb_w]
        raw_p18_blks[:, sink_blk32, :] = np.ascontiguousarray(raw_s_q8, dtype=np.uint8).reshape(d_out, len(sink_blk32), 34)
        raw_p18 = np.ascontiguousarray(raw_p18_blks).reshape(-1)
        Q_p18_deq = dequantize_blocks_torch(raw_p18, qid, device=dev, out_dtype=torch.float32).reshape(d_out, d_o)
    else:
        W_target_full = Q_1_deq.clone()
        W_target_full[:, sink_idx] = W_S_target
        H_sink_full = torch.zeros((d_o, d_o), device=dev, dtype=torch.float32)
        H_SS_1_reg = H_SS_1 + float(lam_S_1) * torch.eye(int(sink_idx.numel()), device=dev, dtype=torch.float32)
        H_sink_full[sink_idx[:, None], sink_idx[None, :]] = H_SS_1_reg
        raw_p18, Q_p18_model = _polish_wo_sink_subblocks_frozen_r(
            W_target_full,
            raw_1,
            H_sink_full,
            qid,
            head_dim=head_dim,
            sink_width=sb_w,
            n_passes=2,
            row_chunk=row_chunk,
        )
        Q_p18_deq = dequantize_blocks_torch(raw_p18, qid, device=dev, out_dtype=torch.float32).reshape(d_out, d_o)
        max_repack_diff = float((Q_p18_deq - Q_p18_model).abs().max().item())
        assert max_repack_diff <= 1e-5, f"P18 repack/dequant mismatch: {max_repack_diff}"

    # Hard 0-bit body R freeze invariant check!
    max_body_drift = float((Q_p18_deq.index_select(1, rest_idx) - Q_1_deq.index_select(1, rest_idx)).abs().max().item())
    assert max_body_drift == 0.0, f"P18 frozen-R violation: body columns drifted by {max_body_drift}"

    m_p18 = _eval_holdout(gauge_p18, Q_p18_deq)

    # 3-way monotone tournament guard: default_wo_rms vs E25 snr_subblock32 vs V4 P18
    acc_snr, why_snr = should_accept_omega(
        m_snr, m_std, domain_tol=domain_tol, l_max_tol=l_max_tol, p999_tol=p999_tol
    )
    acc_p18_vs_std, why_p18_std = should_accept_omega(
        m_p18, m_std, domain_tol=domain_tol, l_max_tol=l_max_tol, p999_tol=p999_tol
    )

    selected = "default_wo_rms"
    reason = f"keep_std(snr={why_snr};p18={why_p18_std})"
    if acc_p18_vs_std and (not acc_snr or float(m_p18["overall_mse"]) < float(m_snr["overall_mse"])):
        selected = "v4_p18"
        reason = "accept_p18"
    elif acc_snr:
        selected = "snr_subblock32"
        reason = "accept_snr_subblock32"

    win_m = m_p18 if selected == "v4_p18" else (m_snr if selected == "snr_subblock32" else m_std)
    diag: Dict[str, Any] = {
        "selected": selected,
        "accepted_p18": selected == "v4_p18",
        "accepted_snr": selected in ("snr_subblock32", "v4_p18"),
        "reason": reason,
        "shrinkage_eta": round(eff_eta, 4),
        "delta_r_bit_frozen": True,
        "s_S_star_min": round(float(s_S_star.min().item()), 5),
        "s_S_star_max": round(float(s_S_star.max().item()), 5),
        "overall_mse_ratio": round(float(win_m["overall_mse"]) / max(float(m_std["overall_mse"]), 1e-18), 6),
        "std_overall_mse": round(float(m_std["overall_mse"]), 8),
        "snr_overall_mse": round(float(m_snr["overall_mse"]), 8),
        "p18_overall_mse": round(float(m_p18["overall_mse"]), 8),
        "std_metrics": m_std,
        "snr_metrics": m_snr,
        "p18_metrics": m_p18,
    }
    if selected == "v4_p18":
        return gauge_p18, wq_1, wk_1, wv_1, wg_1, wo_1, raw_p18, Q_p18_deq, diag
    if selected == "snr_subblock32":
        return gauge_snr, wq_snr, wk_snr, wv_snr, wg_snr, wo_snr, raw_snr, q_snr, diag
    return gauge_std, wq_std, wk_std, wv_std, wg_std, wo_std, raw_std, q_std, diag


# ---------------------------------------------------------------------------
# 7. P19 Physical 256-Aligned FFN Slice & GGUF Shape/KV Streaming Assembler
# ---------------------------------------------------------------------------


@torch.no_grad()
def compile_ffn_p19_pruned(
    raw_fg: np.ndarray,
    Q_gate: torch.Tensor,
    qid_fg: int,
    raw_fu: np.ndarray,
    Q_up: torch.Tensor,
    qid_fu: int,
    W_down_bf: torch.Tensor,
    H_ff_raw: torch.Tensor,
    mu_ff: torch.Tensor,
    Sigma_ff: torch.Tensor,
    qid_fd_orig: int,
    *,
    prune_k: int = V4_P19_PRUNE_K,
    top_k_schur: int = 4,
    corr_thresh: float = 0.25,
    sink_block_size: int = 256,
    n_fit_tokens: int = 100_000,
    damp_frac: float = 0.01,
    subblock_ldlq: bool = True,
    row_chunk: int = 32_768,
    qid_fd_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Physical 256-aligned P19 FFN slice (`19968 -> 17920`, `prune_k=2048`):

    Top-4 Sparse Schur `B_s` + Sherman-Morrison multi-sink DC fold + row-slicing `Q_gate, Q_up`
    + iso-byte upgraded quantization of `W_down_kept` (`total_bytes <= orig_ffn_bytes`).
    """
    dev = W_down_bf.device
    d_out, d_ff = int(W_down_bf.shape[0]), int(W_down_bf.shape[1])
    d_model = int(Q_gate.shape[1])
    pk = int(prune_k)
    d_ff_kept = d_ff - pk
    if pk <= 0 or pk % 256 != 0 or d_ff % 256 != 0 or d_ff_kept < 256 or d_ff_kept % 256 != 0:
        raise ValueError(f"P19 requires 256-aligned d_ff={d_ff}, prune_k={pk}, d_ff_kept={d_ff_kept} >= 256")

    W_f = W_down_bf.float()
    mu64 = mu_ff.to(device=dev, dtype=torch.float64)
    sig_f = 0.5 * (Sigma_ff.to(device=dev, dtype=torch.float32) + Sigma_ff.to(device=dev, dtype=torch.float32).T)
    var64 = sig_f.diagonal().clamp_min(0.0).to(torch.float64)
    w_col_norm2 = W_f.square().sum(dim=0).to(torch.float64)

    # SBDWR-Core FLAP variance score with high-SNR DC-sink protection
    score = w_col_norm2 * var64
    snr_all = mu64.square() / (var64 + 1e-8)
    k_protect = min(64, max(16, d_ff // 64), d_ff_kept)
    prot_cands = torch.topk(snr_all, k=k_protect, largest=True).indices
    prot_valid = prot_cands[
        (snr_all.index_select(0, prot_cands) > 0.02)
        & ((float(n_fit_tokens) * snr_all.index_select(0, prot_cands)) > 16.0)
    ]
    if prot_valid.numel() > 0:
        score = score.clone()
        score[prot_valid] = float("inf")

    order = torch.argsort(score, descending=False)
    prune_idx = order[:pk]
    kept_unsorted = order[pk:]
    # Order kept channels descending by importance so GGML superblocks cluster smooth column scales
    kept_order = torch.argsort(w_col_norm2.index_select(0, kept_unsorted), descending=True)
    kept_idx = kept_unsorted.index_select(0, kept_order)

    # Row-slice Q_gate, Q_up AND their packed GGML bytes without re-quantizing!
    kept_np = kept_idx.detach().cpu().numpy()
    bsz_fg, bb_fg = BLOCK_SPECS_ALL[int(qid_fg)]
    bsz_fu, bb_fu = BLOCK_SPECS_ALL[int(qid_fu)]
    bsz_fd0, bb_fd0 = BLOCK_SPECS_ALL[int(qid_fd_orig)]
    row_b_fg = (d_model // bsz_fg) * bb_fg
    row_b_fu = (d_model // bsz_fu) * bb_fu
    raw_fg_kept = np.ascontiguousarray(np.ascontiguousarray(raw_fg, dtype=np.uint8).reshape(d_ff, row_b_fg)[kept_np]).reshape(-1)
    raw_fu_kept = np.ascontiguousarray(np.ascontiguousarray(raw_fu, dtype=np.uint8).reshape(d_ff, row_b_fu)[kept_np]).reshape(-1)
    Q_gate_kept = Q_gate.index_select(0, kept_idx).contiguous()
    Q_up_kept = Q_up.index_select(0, kept_idx).contiguous()

    # Top-4 Sparse Schur B_s + Sherman-Morrison multi-sink DC fold into W_down_kept
    B_s, schur_diag = compute_top_k_sparse_schur_map(
        sig_f, prune_idx, kept_idx, top_k=int(top_k_schur), corr_thresh=float(corr_thresh), ridge=1e-4
    )
    W_p = W_f.index_select(1, prune_idx)
    W_down_kept = W_f.index_select(1, kept_idx) + (W_p @ B_s)
    mu_p = mu64.index_select(0, prune_idx)
    mu_k = mu64.index_select(0, kept_idx)
    var_k = var64.index_select(0, kept_idx)
    mu_resid = mu_p - (B_s.to(torch.float64) @ mu_k)
    b_resid = (W_p.to(torch.float64) @ mu_resid).float()

    snr_k = mu_k.square() / (var_k + 1e-8)
    sig_mask = (snr_k > 0.02) & ((float(n_fit_tokens) * snr_k) > 16.0)
    sig_locs = sig_mask.nonzero(as_tuple=False).squeeze(-1)
    alpha_sink = 0.0
    if sig_locs.numel() > 0:
        max_sinks = min(int(sink_block_size), max(16, int(n_fit_tokens) // 20), int(sig_locs.numel()))
        top_sub = torch.topk(snr_k.index_select(0, sig_locs), k=max_sinks, largest=True).indices
        sink_locs_k = sig_locs.index_select(0, top_sub)
        sink_global = kept_idx.index_select(0, sink_locs_k)
        sig_ss = sig_f.index_select(0, sink_global).index_select(1, sink_global)
        _, c_mmse, alpha_sink = solve_multi_sink_weights(mu64.index_select(0, sink_global), sig_ss, rel_ridge=1e-4)
        if alpha_sink > 1e-6:
            W_down_kept[:, sink_locs_k] = W_down_kept[:, sink_locs_k] + torch.outer(b_resid, c_mmse.float())

    # Iso-byte upgraded codec selection for W_down_kept
    orig_ffn_bytes = (
        d_ff * row_b_fg
        + d_ff * row_b_fu
        + d_out * (d_ff // bsz_fd0) * bb_fd0
    )
    kept_fgu_bytes = d_ff_kept * row_b_fg + d_ff_kept * row_b_fu
    avail_fd_bytes = orig_ffn_bytes - kept_fgu_bytes

    if qid_fd_override is not None:
        qid_fd_up = int(qid_fd_override)
    else:
        qid_fd_up = int(qid_fd_orig)
        best_bb = BLOCK_SPECS_ALL[qid_fd_up][1] if BLOCK_SPECS_ALL[qid_fd_up][0] == 256 else 0
        for q_cand in _GENERAL_V4_QTYPES:
            bsz_c, bb_c = BLOCK_SPECS_ALL[q_cand]
            cand_bytes = d_out * (d_ff_kept // bsz_c) * bb_c
            if cand_bytes <= avail_fd_bytes and bb_c >= best_bb:
                qid_fd_up = q_cand
                best_bb = bb_c

    # Quantize W_down_kept under single-shrunk H_ff_kept (ZERO double-shrinkage!)
    H_ff_sym = 0.5 * (H_ff_raw.to(device=dev, dtype=torch.float32) + H_ff_raw.to(device=dev, dtype=torch.float32).T)
    H_ff_kept_raw = H_ff_sym.index_select(0, kept_idx).index_select(1, kept_idx)
    eta_fd = eta_for_qtype(qid_fd_up)
    cdq_fd = cdq_passes_for_qtype(qid_fd_up)
    H_ff_kept_sh = apply_lw_shrinkage(H_ff_kept_raw, eta_fd) if eta_fd > 0.0 else H_ff_kept_raw

    bsz_up, bb_up = BLOCK_SPECS_ALL[qid_fd_up]
    pc_fd = prepare_ldlq_cholesky(H_ff_kept_sh, bsz=bsz_up, damp_frac=damp_frac, shrinkage_eta=0.0)
    raw_fd_kept, Q_down_kept = _quantize_matrix_omega(
        W_down_kept,
        H_ff_kept_sh,
        qid_fd_up,
        damp_frac=damp_frac,
        shrinkage_eta=0.0,
        cdq_passes=cdq_fd,
        subblock_ldlq=subblock_ldlq,
        precomp=pc_fd,
        row_chunk=row_chunk,
    )
    Q_down_deq = dequantize_blocks_torch(
        raw_fd_kept, qid_fd_up, device=dev, out_dtype=torch.float32
    ).reshape(d_out, d_ff_kept)
    new_ffn_bytes = kept_fgu_bytes + int(raw_fd_kept.nbytes)
    assert new_ffn_bytes <= orig_ffn_bytes or qid_fd_override is not None

    return {
        "d_ff_kept": d_ff_kept,
        "prune_k": pk,
        "kept_idx": kept_idx,
        "prune_idx": prune_idx,
        "qid_fg": int(qid_fg),
        "qid_fu": int(qid_fu),
        "qid_fd": qid_fd_up,
        "raw_fg": raw_fg_kept,
        "raw_fu": raw_fu_kept,
        "raw_fd": np.ascontiguousarray(raw_fd_kept, dtype=np.uint8).reshape(-1),
        "Q_gate": Q_gate_kept,
        "Q_up": Q_up_kept,
        "Q_down": Q_down_deq,
        "W_down_kept_target": W_down_kept,
        "orig_ffn_bytes": orig_ffn_bytes,
        "new_ffn_bytes": new_ffn_bytes,
        "saved_bytes": orig_ffn_bytes - new_ffn_bytes,
        "alpha_sink": round(float(alpha_sink), 5),
        "schur_diag": schur_diag,
        "shapes_gguf": {
            "ffn_gate": (d_model, d_ff_kept),
            "ffn_up": (d_model, d_ff_kept),
            "ffn_down": (d_ff_kept, d_out),
        },
    }


def _encode_gguf_ffn_kv_entry(key_bytes: bytes, ffn_lengths: int | Sequence[int]) -> bytes:
    hdr = struct.pack("<Q", len(key_bytes)) + key_bytes
    if isinstance(ffn_lengths, int):
        return hdr + struct.pack("<II", 4, int(ffn_lengths))
    vals = [int(x) for x in ffn_lengths]
    if not vals:
        raise ValueError("ffn_lengths sequence must be non-empty")
    return hdr + struct.pack("<IIQ", 9, 4, len(vals)) + struct.pack(f"<{len(vals)}I", *vals)


def _normalize_gguf_dims(
    nm: str,
    ov_dims: Tuple[int, ...],
    tmpl_dims: Tuple[int, ...],
) -> Tuple[int, ...]:
    if len(ov_dims) != 2 or len(tmpl_dims) != 2:
        return tuple(int(d) for d in ov_dims)
    d0, d1 = int(ov_dims[0]), int(ov_dims[1])
    t0, t1 = int(tmpl_dims[0]), int(tmpl_dims[1])
    if nm.endswith(("ffn_gate.weight", "ffn_up.weight")) and d0 != t0 and d1 == t0:
        return (d1, d0)
    if nm.endswith("ffn_down.weight") and d1 != t1 and d0 == t1:
        return (d1, d0)
    return (d0, d1)


def assemble_glimmer_v4_gguf(
    template_gguf: Path | str,
    out_gguf: Path | str,
    overrides: Mapping[str, Tuple[int, Any]],
    shape_overrides: Optional[Mapping[str, Sequence[int]]] = None,
    ffn_lengths: Optional[int | Sequence[int]] = None,
    *,
    patch_file_type: Optional[int] = None,
) -> Dict[str, Any]:
    """Streaming GGUF v3 assembler supporting `shape_overrides` & `feed_forward_length` scalar/array KV patching."""
    tmpl_path = Path(template_gguf)
    dst_path = Path(out_gguf)
    kv, tmpl_tensors = read_gguf_index(tmpl_path)
    align = int(kv.get("general.alignment", 32))
    arch = str(kv.get("general.architecture", "muse-glimmer"))
    ffn_key_bytes = f"{arch}.feed_forward_length".encode("utf-8")
    alt_ffn_key_bytes = b"muse-glimmer.feed_forward_length"

    kv_chunks: List[bytes] = []
    tensor_order: List[Tuple[str, Tuple[int, ...]]] = []
    replaced_ffn_kv = False

    with open(tmpl_path, "rb") as ft:
        magic = ft.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {tmpl_path}")
        version = _read_u32(ft)
        n_tensors = _read_u64(ft)
        n_kv = _read_u64(ft)
        for _ in range(n_kv):
            entry_start = ft.tell()
            klen = _read_u64(ft)
            kbytes = ft.read(klen)
            vtype = _read_u32(ft)
            val_pos = ft.tell()
            _skip_kv_val(ft, vtype)
            entry_end = ft.tell()
            if ffn_lengths is not None and kbytes in (ffn_key_bytes, alt_ffn_key_bytes):
                kv_chunks.append(_encode_gguf_ffn_kv_entry(kbytes, ffn_lengths))
                replaced_ffn_kv = True
            elif patch_file_type is not None and kbytes == b"general.file_type" and vtype == 4:
                ft.seek(entry_start)
                raw_ent = bytearray(ft.read(entry_end - entry_start))
                rel_val = val_pos - entry_start
                struct.pack_into("<I", raw_ent, rel_val, int(patch_file_type))
                kv_chunks.append(bytes(raw_ent))
            else:
                ft.seek(entry_start)
                kv_chunks.append(ft.read(entry_end - entry_start))

        for _ in range(n_tensors):
            nlen = _read_u64(ft)
            nm = ft.read(nlen).decode("utf-8")
            nd = _read_u32(ft)
            dims = tuple(_read_u64(ft) for _ in range(nd))
            _ = _read_u32(ft)
            _ = _read_u64(ft)
            tensor_order.append((nm, dims))

    if ffn_lengths is not None and not replaced_ffn_kv:
        kv_chunks.append(_encode_gguf_ffn_kv_entry(alt_ffn_key_bytes, ffn_lengths))
        n_kv += 1

    header_prefix = b"GGUF" + struct.pack("<IQQ", version, n_tensors, n_kv) + b"".join(kv_chunks)

    plan: List[Tuple[str, Tuple[int, ...], int, int, int, Any]] = []
    rel_off = 0
    for nm, tmpl_dims in tensor_order:
        tinfo = tmpl_tensors[nm]
        if shape_overrides is not None and nm in shape_overrides:
            dims = _normalize_gguf_dims(nm, tuple(int(x) for x in shape_overrides[nm]), tmpl_dims)
        else:
            dims = tmpl_dims
        n_elem = 1
        for d in dims:
            n_elem *= int(d)
        if nm in overrides:
            qid, src = overrides[nm]
            qid = int(qid)
        else:
            if dims != tmpl_dims:
                raise ValueError(f"Tensor {nm} has shape_override {dims} != {tmpl_dims} without payload override")
            qid = int(tinfo.qtype_id)
            src = (tmpl_path, tinfo.data_offset, tinfo.n_bytes)
        bsz, bbytes = BLOCK_SPECS_ALL[qid]
        if int(dims[0]) % bsz != 0 or n_elem % bsz != 0:
            raise ValueError(f"{nm}: dims={dims} (n_elem={n_elem}) not aligned to block_size={bsz} for qid={qid}")
        n_bytes = (n_elem // bsz) * bbytes
        if isinstance(src, np.ndarray):
            assert src.nbytes == n_bytes, f"{nm}: ndarray bytes {src.nbytes} != expected {n_bytes}"
        elif isinstance(src, (bytes, bytearray, memoryview)):
            assert len(src) == n_bytes, f"{nm}: bytes len {len(src)} != expected {n_bytes}"
        else:
            _, _, snb = src
            assert int(snb) == n_bytes, f"{nm}: file slice bytes {snb} != expected {n_bytes}"
        plan.append((nm, dims, qid, rel_off, n_bytes, src))
        rel_off = ((rel_off + n_bytes + align - 1) // align) * align

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    open_files: Dict[Path, BinaryIO] = {}
    try:
        with open(dst_path, "wb") as fout:
            fout.write(header_prefix)
            for nm, dims, qid, roff, _, _ in plan:
                nb = nm.encode("utf-8")
                fout.write(struct.pack("<Q", len(nb)))
                fout.write(nb)
                fout.write(struct.pack("<I", len(dims)))
                for d in dims:
                    fout.write(struct.pack("<Q", int(d)))
                fout.write(struct.pack("<IQ", qid, roff))

            pos = fout.tell()
            data_start = ((pos + align - 1) // align) * align
            if data_start > pos:
                fout.write(b"\x00" * (data_start - pos))

            for nm, _, _, roff, n_bytes, src in plan:
                target_pos = data_start + roff
                cur_pos = fout.tell()
                if target_pos > cur_pos:
                    fout.write(b"\x00" * (target_pos - cur_pos))
                if isinstance(src, np.ndarray):
                    fout.write(np.ascontiguousarray(src).tobytes())
                elif isinstance(src, (bytes, bytearray, memoryview)):
                    fout.write(src)
                else:
                    spath, soff, snb = src
                    spath_p = Path(spath)
                    if spath_p not in open_files:
                        open_files[spath_p] = open(spath_p, "rb")
                    fin = open_files[spath_p]
                    fin.seek(int(soff))
                    rem = int(snb)
                    while rem > 0:
                        chunk = fin.read(min(rem, 16 * 1024 * 1024))
                        assert chunk, f"Unexpected EOF reading {nm} from {spath_p}"
                        fout.write(chunk)
                        rem -= len(chunk)
    finally:
        for fh in open_files.values():
            fh.close()

    sz = dst_path.stat().st_size
    return {
        "dst": str(dst_path),
        "n_tensors": len(plan),
        "bytes": sz,
        "gib": round(sz / (1024**3), 4),
    }


# ---------------------------------------------------------------------------
# 8. Tier-1 Layer Sketch Exporter & Unified Canary / Full 52-Layer Orchestrator
# ---------------------------------------------------------------------------


def export_tier1_layer_sketch_npz(
    out_path: Path | str,
    sketches_dict: Mapping[str, Any],
) -> Path:
    """Export `allow_pickle=False`-safe compressed `.npz` Tier-1 layer sketch bundle."""
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {}
    json_meta: Dict[str, Any] = {}

    def _ingest(key: str, val: Any) -> None:
        if isinstance(val, torch.Tensor):
            t_cpu = val.detach().cpu()
            if t_cpu.dtype == torch.bfloat16:
                t_cpu = t_cpu.float()
            arrays[key] = t_cpu.numpy()
        elif isinstance(val, np.ndarray):
            if val.dtype == object:
                json_meta[key] = val.tolist()
            else:
                arrays[key] = val
        elif isinstance(val, (int, float, bool)):
            arrays[key] = np.asarray(val)
        elif isinstance(val, (list, tuple)) and val and all(isinstance(x, (int, float, bool)) for x in val):
            arrays[key] = np.asarray(val)
        elif isinstance(val, Mapping):
            json_safe: Dict[str, Any] = {}
            for sk, sv in val.items():
                sub_key = f"{key}__{sk}"
                if isinstance(sv, (torch.Tensor, np.ndarray, int, float, bool)) or (
                    isinstance(sv, (list, tuple)) and sv and all(isinstance(x, (int, float, bool)) for x in sv)
                ):
                    _ingest(sub_key, sv)
                else:
                    json_safe[str(sk)] = sv
            if json_safe:
                json_meta[key] = json_safe
        else:
            json_meta[key] = val

    for k, v in sketches_dict.items():
        _ingest(str(k), v)

    manifest_bytes = json.dumps(json_meta, sort_keys=True, default=str).encode("utf-8")
    arrays["__manifest_utf8__"] = np.frombuffer(manifest_bytes, dtype=np.uint8).copy()
    np.savez_compressed(dst, **arrays)
    return dst


def _subset_calibration_per_domain(
    cal_seqs: Sequence[Sequence[int]],
    cal_doms: Sequence[int],
    omega_tok: Optional[torch.Tensor],
    limit_per_domain: Optional[int],
) -> Tuple[List[List[int]], List[int], Optional[torch.Tensor]]:
    if limit_per_domain is None or int(limit_per_domain) <= 0:
        return [list(s) for s in cal_seqs], [int(d) for d in cal_doms], omega_tok
    lim = int(limit_per_domain)
    counts: Dict[int, int] = {}
    cu = [0]
    for s in cal_seqs:
        cu.append(cu[-1] + len(s))
    out_seqs: List[List[int]] = []
    out_doms: List[int] = []
    om_parts: List[torch.Tensor] = []
    for idx, (seq, dom) in enumerate(zip(cal_seqs, cal_doms)):
        d_i = int(dom)
        if counts.get(d_i, 0) < lim:
            counts[d_i] = counts.get(d_i, 0) + 1
            out_seqs.append(list(seq))
            out_doms.append(d_i)
            if omega_tok is not None:
                om_parts.append(omega_tok[cu[idx] : cu[idx + 1]])
    out_om = torch.cat(om_parts, dim=0) if (omega_tok is not None and om_parts) else None
    return out_seqs, out_doms, out_om


def run_glimmer_v4_compile(
    bf16_gguf: Path | str,
    base_gguf: Path | str,
    prep_pt: Path | str,
    out_gguf: Path | str,
    layers_subset: Optional[Sequence[int]] = None,
    enable_p19: bool = False,
    sketch_npz_out: Optional[Path | str] = None,
    cal_limit_per_domain: Optional[int] = None,
    *,
    cap_bytes: int = E25_EXACT_CAP_BYTES,
    prune_k_p19: int = V4_P19_PRUNE_K,
    qtype_plan_override: Optional[Mapping[str, int]] = None,
    damp_frac: float = 0.01,
    uniform_token_weights: bool = True,
) -> Dict[str, Any]:
    """Orchestrate 6-layer canary (`layers_subset=(0,1,3,11,27,45)`) or full 52-layer Glimmer V4 compile."""
    t0 = time.time()
    bf16_path = Path(bf16_gguf)
    base_path = Path(base_gguf)
    prep_path = Path(prep_pt)
    out_path = Path(out_gguf)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    kv, bf16_tidx = read_gguf_index(bf16_path)
    base_kv, s2_tidx = read_gguf_index(base_path)
    arch = str(kv.get("general.architecture", "muse-glimmer"))
    n_layer = int(kv.get(f"{arch}.block_count", V4_N_LAYER))
    d_model = int(kv.get(f"{arch}.embedding_length", V4_D_MODEL))
    d_ff_orig = int(kv.get(f"{arch}.feed_forward_length", V4_D_FF))
    n_head = int(kv.get(f"{arch}.attention.head_count", V4_N_HEAD))
    n_head_kv = int(kv.get(f"{arch}.attention.head_count_kv", V4_N_HEAD_KV))
    head_dim = int(kv.get(f"{arch}.attention.key_length", V4_HEAD_DIM))
    n_swa = int(kv.get(f"{arch}.attention.sliding_window", 2048))
    rms_eps = float(kv.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
    post_norm_eps = 1e-8
    logit_scale = float(kv.get(f"{arch}.logit_scale", OMEGA_LOGIT_SCALE))
    softcap = float(kv.get(f"{arch}.final_logit_softcapping", OMEGA_SOFTCAP))
    rope_theta = float(kv.get(f"{arch}.rope.freq_base_swa", kv.get(f"{arch}.rope.freq_base", 500000.0)))
    kq_scale = 1.0 / math.sqrt(float(head_dim))
    vocab = int(bf16_tidx["token_embd.weight"].dims_gguf[1])

    is_full_compile = layers_subset is None
    target_layers = set(range(n_layer)) if is_full_compile else {int(i) for i in layers_subset}  # type: ignore[arg-type]
    if not target_layers or any(i < 0 or i >= n_layer for i in target_layers):
        raise ValueError(f"Invalid layers_subset={layers_subset} for n_layer={n_layer}")
    max_target_layer = n_layer - 1 if is_full_compile else max(target_layers)

    # Exact header + F32 norm overhead measured from base_gguf directly
    norm_and_hdr_bytes = int(base_path.stat().st_size) - sum(
        int(info.n_bytes) for info in s2_tidx.values() if int(info.qtype_id) != TYPE_F32
    )
    if qtype_plan_override is not None:
        plan = {str(k): int(v) for k, v in qtype_plan_override.items()}
    elif is_full_compile:
        eff_pk_full = (min(int(prune_k_p19), d_ff_orig - 256) // 256) * 256 if enable_p19 else 0
        dff_plan = (d_ff_orig - eff_pk_full) if (enable_p19 and eff_pk_full >= 256) else d_ff_orig
        plan = solve_glimmer_v4_kkt_dp(
            cap_bytes=int(cap_bytes),
            d_ff_override=dff_plan,
            header_and_norm_bytes=norm_and_hdr_bytes,
            n_layer=n_layer,
            d_model=d_model,
            vocab=vocab,
            n_head=n_head,
            n_head_kv=n_head_kv,
            head_dim=head_dim,
        )
    else:
        # Canary mode: keep base_gguf qtypes on target layers (upgrading Q2_K->IQ2_XXS and token_embd->IQ3_S at +0 B)
        plan = {}
        for nm, info in s2_tidx.items():
            qid_b = int(info.qtype_id)
            if qid_b == TYPE_F32:
                continue
            plan[nm] = TYPE_IQ2_XXS if qid_b == TYPE_Q2_K else qid_b
        plan["token_embd.weight"] = TYPE_IQ3_S
        plan["output.weight"] = TYPE_IQ3_S

    prep_data = torch.load(prep_path, map_location="cpu", weights_only=True)
    cal_seqs_all: List[List[int]] = prep_data["cal_seqs"]
    cal_doms_all: List[int] = [int(x) for x in prep_data["cal_domain_ids"]]
    guard_seqs: List[List[int]] = prep_data["guard_seqs"]
    guard_doms: List[int] = [int(x) for x in prep_data["guard_domain_ids"]]
    omega_raw: Optional[torch.Tensor] = (
        None if uniform_token_weights else prep_data.get("token_margin_weights")
    )
    cal_seqs, cal_doms, omega_cal_tok = _subset_calibration_per_domain(
        cal_seqs_all, cal_doms_all, omega_raw, cal_limit_per_domain
    )
    n_domains = max(max(cal_doms, default=0), max(guard_doms, default=0)) + 1
    domain_weights: Tuple[float, ...] = (
        OMEGA_DOMAIN_WEIGHTS if n_domains == 5 else tuple(1.0 / float(n_domains) for _ in range(n_domains))
    )

    max_len = max(max(len(s) for s in cal_seqs), max(len(s) for s in guard_seqs))
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    freqs = torch.outer(torch.arange(max_len, dtype=torch.float32, device=device), inv_freq)
    cos_rope = freqs.cos()[None, None, :, :]
    sin_rope = freqs.sin()[None, None, :, :]

    overrides: Dict[str, Tuple[int, Any]] = {}
    shape_overrides: Dict[str, Tuple[int, int]] = {}
    ffn_lengths: List[int] = [int(s2_tidx[f"blk.{i}.ffn_down.weight"].dims_gguf[0]) for i in range(n_layer)]
    sketches: Dict[str, Any] = {"n_layer": n_layer, "compiled_layers": sorted(target_layers)}
    layer_logs: List[Dict[str, Any]] = []

    f_bf16 = open(bf16_path, "rb")
    f_s2 = open(base_path, "rb")

    try:
        with torch.no_grad():
            # Step 0: Upgrade token_embd.weight to IQ3_S (+0 B vs Q3_K) & seed deployed X_q, Gv_q streams!
            emb_bf = _load_bf16_tensor(f_bf16, bf16_tidx, "token_embd.weight", device)
            X_bf = PackedTokenBuffer.from_token_ids_and_embed(cal_seqs, cal_doms, emb_bf, rms_eps=rms_eps)
            Gv_bf = PackedTokenBuffer.from_token_ids_and_embed(guard_seqs, guard_doms, emb_bf, rms_eps=rms_eps)
            raw_emb_bytes, emb_iq3s_bf16 = quantize_token_embd_iq3_s(emb_bf)
            del emb_bf
            overrides["token_embd.weight"] = (TYPE_IQ3_S, raw_emb_bytes)
            X_q = PackedTokenBuffer.from_token_ids_and_embed(cal_seqs, cal_doms, emb_iq3s_bf16, rms_eps=rms_eps)
            Gv_q = PackedTokenBuffer.from_token_ids_and_embed(guard_seqs, guard_doms, emb_iq3s_bf16, rms_eps=rms_eps)
            del emb_iq3s_bf16
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            def _accumulate_raw_domain_h_and_dbias(
                norm_bf_vec: torch.Tensor,
                micro_tokens: int = 16_384,
            ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
                hq_doms: List[torch.Tensor] = []
                hbf_doms: List[torch.Tensor] = []
                db_doms: List[torch.Tensor] = []
                for d_idx in range(n_domains):
                    idx_d = X_q.domain_token_mask(d_idx).nonzero(as_tuple=False).squeeze(-1)
                    Hq_d = torch.zeros((d_model, d_model), device=device, dtype=torch.float32)
                    Hbf_d = torch.zeros((d_model, d_model), device=device, dtype=torch.float32)
                    C_d = torch.zeros((d_model, d_model), device=device, dtype=torch.float32)
                    w_tot = 0.0
                    n_d = int(idx_d.numel())
                    if n_d == 0:
                        eye_fb = torch.eye(d_model, device=device, dtype=torch.float32)
                        hq_doms.append(eye_fb)
                        hbf_doms.append(eye_fb)
                        db_doms.append(torch.zeros_like(eye_fb))
                        continue
                    for s0 in range(0, n_d, micro_tokens):
                        sub = idx_d[s0 : min(n_d, s0 + micro_tokens)]
                        xq_c = _rms_norm(X_q.data.index_select(0, sub), norm_bf_vec, rms_eps)
                        xbf_c = _rms_norm(X_bf.data.index_select(0, sub), norm_bf_vec, rms_eps)
                        if omega_cal_tok is not None:
                            om_c = omega_cal_tok.index_select(0, sub.to(omega_cal_tok.device)).to(device=device, dtype=torch.float32).clamp_min(0.0)
                            w_tot += float(om_c.sum().item())
                            sw = om_c.sqrt()[:, None]
                            xq_w, xbf_w = xq_c.float() * sw, xbf_c.float() * sw
                        else:
                            w_tot += float(sub.numel())
                            xq_w, xbf_w = xq_c.float(), xbf_c.float()
                        Hq_d.addmm_(xq_w.T, xq_w)
                        Hbf_d.addmm_(xbf_w.T, xbf_w)
                        C_d.addmm_(xbf_w.T, xq_w)
                    denom = max(w_tot, 1e-12)
                    Hq_d.div_(denom)
                    Hq_d = 0.5 * (Hq_d + Hq_d.T)
                    Hbf_d.div_(denom)
                    Hbf_d = 0.5 * (Hbf_d + Hbf_d.T)
                    C_d.div_(denom)
                    tr_q = max(float(Hq_d.diagonal().sum().item()), 1e-12)
                    hq_doms.append(Hq_d)
                    hbf_doms.append(Hbf_d)
                    db_doms.append(((Hbf_d.to(torch.float64) - C_d.to(torch.float64).T) / tr_q).float())
                return hq_doms, hbf_doms, db_doms

            def _mix_raw_h_and_dbias(
                hq_doms: Sequence[torch.Tensor],
                db_doms: Sequence[torch.Tensor],
                weights: Sequence[float],
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                # ZERO shrinkage here -> shrunk ONCE per matrix qtype via shrink_once_for_qtype!
                H_raw = mix_five_domain_hessians(hq_doms, weights=weights, shrinkage_eta=0.0)
                D_raw64 = torch.zeros((d_model, d_model), device=device, dtype=torch.float64)
                for db_d, w_d in zip(db_doms, weights):
                    D_raw64.add_(db_d.to(torch.float64), alpha=float(w_d))
                return H_raw, D_raw64.float()

            d_o = n_head * head_dim

            def _advance_attn(
                buf: PackedTokenBuffer,
                nrm: torch.Tensor,
                qn: torch.Tensor,
                kn: torch.Tensor,
                pn: torch.Tensor,
                wm_tup: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
                is_swa_l: bool,
            ) -> None:
                for batch_idxs, xb in buf.iter_same_length_batches(max_tokens=16_384):
                    b_c, t_c, _ = xb.shape
                    ai = _rms_norm(xb, nrm, rms_eps)
                    q = _rms_norm(F.linear(ai, wm_tup[0]).view(b_c, t_c, n_head, head_dim), qn, rms_eps).transpose(1, 2)
                    k = _rms_norm(F.linear(ai, wm_tup[1]).view(b_c, t_c, n_head_kv, head_dim), kn, rms_eps).transpose(1, 2)
                    v = F.linear(ai, wm_tup[2]).view(b_c, t_c, n_head_kv, head_dim).transpose(1, 2)
                    if is_swa_l:
                        q = _apply_rope_norm(q, cos_rope, sin_rope)
                        k = _apply_rope_norm(k, cos_rope, sin_rope)
                    ao = _sdpa_glimmer(q, k, v, is_swa=is_swa_l, n_swa=n_swa, kq_scale=kq_scale)
                    ao = ao.transpose(1, 2).contiguous().view(b_c, t_c, d_o)
                    gate = torch.sigmoid(F.linear(ai, wm_tup[3]).float()).to(ao.dtype)
                    delta = _rms_norm(F.linear(ao * gate, wm_tup[4]), pn, post_norm_eps)
                    for loc_i, seq_i in enumerate(batch_idxs):
                        s0 = int(buf.cu_seqlens[seq_i].item())
                        s1 = int(buf.cu_seqlens[seq_i + 1].item())
                        buf.data[s0:s1].add_(delta[loc_i].to(buf.data.dtype))

            def _advance_ffn(
                buf: PackedTokenBuffer,
                nrm: torch.Tensor,
                pn: torch.Tensor,
                f_tup: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            ) -> None:
                for s0 in range(0, buf.total_tokens, 8192):
                    s1 = min(buf.total_tokens, s0 + 8192)
                    h_in = _rms_norm(buf.data[s0:s1], nrm, rms_eps)
                    delta = _rms_norm(
                        F.linear(F.silu(F.linear(h_in, f_tup[0])) * F.linear(h_in, f_tup[1]), f_tup[2]),
                        pn,
                        post_norm_eps,
                    )
                    buf.data[s0:s1].add_(delta.to(buf.data.dtype))

            for il in range(max_target_layer + 1):
                p = f"blk.{il}"
                is_swa = not is_global_nope(il)
                attn_names = [f"{p}.{s}.weight" for s in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output")]
                fg_nm, fu_nm, fd_nm = f"{p}.ffn_gate.weight", f"{p}.ffn_up.weight", f"{p}.ffn_down.weight"

                attn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_norm.weight", device)
                q_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_q_norm.weight", device)
                k_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_k_norm.weight", device)
                post_attn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.post_attention_norm.weight", device)
                attn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.attn_norm.weight", device)
                q_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.attn_q_norm.weight", device)
                k_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.attn_k_norm.weight", device)
                post_attn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.post_attention_norm.weight", device)

                wq_bf, wk_bf, wv_bf, wg_bf, wo_bf = [_load_bf16_tensor(f_bf16, bf16_tidx, nm, device) for nm in attn_names]
                wq_base, wk_base, wv_base, wg_base, wo_base = [_load_s2_tensor(f_s2, s2_tidx, nm, device)[2] for nm in attn_names]

                ffn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.ffn_norm.weight", device)
                post_ffn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.post_ffw_norm.weight", device)
                ffn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.ffn_norm.weight", device)
                post_ffn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.post_ffw_norm.weight", device)
                fg_bf, fu_bf, fd_bf = [_load_bf16_tensor(f_bf16, bf16_tidx, nm, device) for nm in (fg_nm, fu_nm, fd_nm)]
                fg_base, fu_base, fd_base = [_load_s2_tensor(f_s2, s2_tidx, nm, device)[2] for nm in (fg_nm, fu_nm, fd_nm)]

                if il not in target_layers:
                    # Canary fast-forward: propagate BF16 & deployed streams through untouched base_gguf layer!
                    _advance_attn(X_bf, attn_norm_bf, q_norm_bf, k_norm_bf, post_attn_norm_bf, (wq_bf, wk_bf, wv_bf, wg_bf, wo_bf), is_swa)
                    _advance_attn(X_q, attn_norm_s2, q_norm_s2, k_norm_s2, post_attn_norm_s2, (wq_base, wk_base, wv_base, wg_base, wo_base), is_swa)
                    _advance_attn(Gv_bf, attn_norm_bf, q_norm_bf, k_norm_bf, post_attn_norm_bf, (wq_bf, wk_bf, wv_bf, wg_bf, wo_bf), is_swa)
                    _advance_attn(Gv_q, attn_norm_s2, q_norm_s2, k_norm_s2, post_attn_norm_s2, (wq_base, wk_base, wv_base, wg_base, wo_base), is_swa)
                    _advance_ffn(X_bf, ffn_norm_bf, post_ffn_norm_bf, (fg_bf, fu_bf, fd_bf))
                    _advance_ffn(X_q, ffn_norm_s2, post_ffn_norm_s2, (fg_base, fu_base, fd_base))
                    _advance_ffn(Gv_bf, ffn_norm_bf, post_ffn_norm_bf, (fg_bf, fu_bf, fd_bf))
                    _advance_ffn(Gv_q, ffn_norm_s2, post_ffn_norm_s2, (fg_base, fu_base, fd_base))
                    continue

                dom_tol, p999_tol, l_max_tol = layer_tail_tolerances(il)

                # --- Stage A: Attention Block (T24g single shrinkage + T25g P18 W_O + T25b worst-domain boost) ---
                hq_att_doms, _, db_att_doms = _accumulate_raw_domain_h_and_dbias(attn_norm_bf)
                H_attn_raw0, _ = _mix_raw_h_and_dbias(hq_att_doms, db_att_doms, domain_weights)
                s_attn_norm = compute_bounded_prenorm_gauge(
                    H_attn_raw0.diagonal().clamp_min(1e-12).sqrt(),
                    [wq_bf, wg_bf],
                    gamma=0.25,
                    s_min=0.80,
                    s_max=1.25,
                )
                attn_norm_g, [wq_g0, wk_g0, wv_g0, wg_g0] = apply_prenorm_gauge(
                    attn_norm_bf, [wq_bf, wk_bf, wv_bf, wg_bf], s_attn_norm, s_min=0.80, s_max=1.25
                )
                s_att_outer = s_attn_norm[:, None] * s_attn_norm[None, :]

                # BoA KV Hessians shrunk ONCE with eta_for_qtype(wv_qid)!
                qid_wv = plan[attn_names[2]]
                H_v_boa = accumulate_boa_kv_hessians(
                    X_q, attn_norm_g, q_norm_s2, k_norm_s2, wq_g0, wk_g0, wg_g0,
                    cos_rope=cos_rope, sin_rope=sin_rope, is_swa=is_swa,
                    n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim, n_swa=n_swa,
                    rms_eps=rms_eps, token_weights=omega_cal_tok,
                    shrinkage_eta=eta_for_qtype(qid_wv),
                )

                # Accumulate raw per-domain H_o_dom and mu_o_dom (ZERO shrinkage during accumulation!)
                H_o_dom = [torch.zeros((d_o, d_o), device=device, dtype=torch.float32) for _ in range(n_domains)]
                mu_o_dom = [torch.zeros((d_o,), device=device, dtype=torch.float64) for _ in range(n_domains)]
                w_o_dom = [0.0] * n_domains
                for batch_idxs, xb in X_q.iter_same_length_batches(max_tokens=16_384):
                    b_c, t_c, _ = xb.shape
                    ai = _rms_norm(xb, attn_norm_g, rms_eps)
                    q = _rms_norm(F.linear(ai, wq_g0).view(b_c, t_c, n_head, head_dim), q_norm_s2, rms_eps).transpose(1, 2)
                    k = _rms_norm(F.linear(ai, wk_g0).view(b_c, t_c, n_head_kv, head_dim), k_norm_s2, rms_eps).transpose(1, 2)
                    v = F.linear(ai, wv_g0).view(b_c, t_c, n_head_kv, head_dim).transpose(1, 2)
                    if is_swa:
                        q = _apply_rope_norm(q, cos_rope, sin_rope)
                        k = _apply_rope_norm(k, cos_rope, sin_rope)
                    ao = _sdpa_glimmer(q, k, v, is_swa=is_swa, n_swa=n_swa, kq_scale=kq_scale)
                    ao = ao.transpose(1, 2).contiguous().view(b_c, t_c, d_o)
                    gate = torch.sigmoid(F.linear(ai, wg_g0).float()).to(ao.dtype)
                    pre_o_b = (ao * gate).float()
                    for loc_i, seq_i in enumerate(batch_idxs):
                        di = int(X_q.domain_ids[seq_i].item())
                        po_s = pre_o_b[loc_i]
                        if omega_cal_tok is not None:
                            s0_i = int(X_q.cu_seqlens[seq_i].item())
                            s1_i = int(X_q.cu_seqlens[seq_i + 1].item())
                            om_s = omega_cal_tok[s0_i:s1_i].to(device=device, dtype=torch.float32).clamp_min(0.0)
                            w_o_dom[di] += float(om_s.sum().item())
                            po_w = po_s * om_s.sqrt()[:, None]
                            mu_o_dom[di].add_((po_s.to(torch.float64) * om_s.to(torch.float64)[:, None]).sum(dim=0))
                        else:
                            w_o_dom[di] += float(t_c)
                            po_w = po_s
                            mu_o_dom[di].add_(po_s.sum(dim=0, dtype=torch.float64))
                        H_o_dom[di].addmm_(po_w.T, po_w)
                for di in range(n_domains):
                    if w_o_dom[di] > 0.0:
                        H_o_dom[di].div_(w_o_dom[di])
                        H_o_dom[di] = 0.5 * (H_o_dom[di] + H_o_dom[di].T)
                        mu_o_dom[di].div_(w_o_dom[di])
                    else:
                        H_o_dom[di] = torch.eye(d_o, device=device, dtype=torch.float32)

                pre_o_val_slots: List[Optional[torch.Tensor]] = [None] * Gv_q.n_seqs
                for batch_idxs, xb in Gv_q.iter_same_length_batches(max_tokens=16_384):
                    b_c, t_c, _ = xb.shape
                    ai = _rms_norm(xb, attn_norm_g, rms_eps)
                    q = _rms_norm(F.linear(ai, wq_g0).view(b_c, t_c, n_head, head_dim), q_norm_s2, rms_eps).transpose(1, 2)
                    k = _rms_norm(F.linear(ai, wk_g0).view(b_c, t_c, n_head_kv, head_dim), k_norm_s2, rms_eps).transpose(1, 2)
                    v = F.linear(ai, wv_g0).view(b_c, t_c, n_head_kv, head_dim).transpose(1, 2)
                    if is_swa:
                        q = _apply_rope_norm(q, cos_rope, sin_rope)
                        k = _apply_rope_norm(k, cos_rope, sin_rope)
                    ao = _sdpa_glimmer(q, k, v, is_swa=is_swa, n_swa=n_swa, kq_scale=kq_scale)
                    ao = ao.transpose(1, 2).contiguous().view(b_c, t_c, d_o)
                    gate = torch.sigmoid(F.linear(ai, wg_g0).float()).to(ao.dtype)
                    pre_o_v = (ao * gate).to(torch.bfloat16)
                    for loc_i, seq_i in enumerate(batch_idxs):
                        pre_o_val_slots[seq_i] = pre_o_v[loc_i]
                pre_o_val_seqs = [t for t in pre_o_val_slots if t is not None]

                gv_bf_dom: List[List[torch.Tensor]] = [[] for _ in range(n_domains)]
                gv_q_dom: List[List[torch.Tensor]] = [[] for _ in range(n_domains)]
                for si in range(Gv_q.n_seqs):
                    di = int(Gv_q.domain_ids[si].item())
                    gv_bf_dom[di].append(_rms_norm(Gv_bf.slice_seq(si), attn_norm_g, rms_eps))
                    gv_q_dom[di].append(_rms_norm(Gv_q.slice_seq(si), attn_norm_g, rms_eps))

                def _compile_attn_with_pi(pi_w: Sequence[float]) -> Tuple[Dict[str, Tuple[int, np.ndarray, torch.Tensor]], Dict[str, Any]]:
                    H_att_r, D_att_r = _mix_raw_h_and_dbias(hq_att_doms, db_att_doms, pi_w)
                    H_att_rg = H_att_r * s_att_outer
                    D_att_rg = D_att_r * s_att_outer
                    _, H_o_raw_mix, mu_o_mix, Sigma_o_raw = mix_five_domain_h_mu_sigma(
                        H_o_dom, mu_o_dom, weights=pi_w, shrinkage_eta=0.0
                    )
                    wm_g, wq_wm, wk_wm, wv_wm, wg_wm, _, raw_wo_w, q_wo_w, p18_d = quantize_wo_p18_centered_sub32(
                        wq_g0, wk_g0, wv_g0, wg_g0, wo_bf,
                        H_o_raw_mix, mu_o_mix, Sigma_o_raw,
                        pre_o_val_seqs, guard_doms, plan[attn_names[4]],
                        post_attn_norm=post_attn_norm_s2, post_norm_eps=post_norm_eps,
                        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
                        damp_frac=damp_frac, shrinkage_eta=eta_for_qtype(plan[attn_names[4]]),
                        domain_tol=dom_tol, p999_tol=p999_tol, l_max_tol=l_max_tol, n_domains=n_domains,
                    )
                    H_v_wm = [H_v_boa[int(wm_g["pi_kv"][kv_n].item())] for kv_n in range(n_head_kv)]
                    comp: Dict[str, Tuple[int, np.ndarray, torch.Tensor]] = {
                        attn_names[4]: (plan[attn_names[4]], raw_wo_w, q_wo_w.to(torch.bfloat16))
                    }
                    rb_v, q_v = _quantize_kv_boa_omega(
                        wv_wm, H_v_wm, qid_wv, n_head_kv=n_head_kv, head_dim=head_dim,
                        damp_frac=damp_frac, cdq_passes=cdq_passes_for_qtype(qid_wv), subblock_ldlq=True,
                    )
                    comp[attn_names[2]] = (qid_wv, rb_v, q_v.to(torch.bfloat16))

                    pc_cache: Dict[Tuple[float, int], Dict[str, torch.Tensor]] = {}
                    for nm_a, W_a in ((attn_names[0], wq_wm), (attn_names[1], wk_wm), (attn_names[3], wg_wm)):
                        qa = plan[nm_a]
                        eta_a = eta_for_qtype(qa)
                        bsz_a = BLOCK_SPECS_ALL[qa][0]
                        H_a_sh = apply_lw_shrinkage(H_att_rg, eta_a)
                        D_a_sh = apply_lw_shrinkage(D_att_rg, eta_a)
                        ck = (eta_a, bsz_a)
                        if ck not in pc_cache:
                            pc_cache[ck] = prepare_ldlq_cholesky(H_a_sh, bsz=bsz_a, damp_frac=damp_frac, shrinkage_eta=0.0)
                        a_res = (
                            solve_five_domain_alpha_pareto(
                                W_a, H_a_sh, D_a_sh, gv_bf_dom, gv_q_dom, shrinkage_eta=0.0, damp_frac=damp_frac
                            )
                            if n_domains == 5 and all(len(g_d) > 0 for g_d in gv_q_dom)
                            else {"alpha_pareto": 0.0}
                        )
                        rb_a, q_a = _quantize_matrix_omega(
                            W_a, H_a_sh, qa,
                            D_bias_shrunk=(D_a_sh if float(a_res["alpha_pareto"]) > 0.0 else None),
                            alpha_pareto=float(a_res["alpha_pareto"]),
                            damp_frac=damp_frac, shrinkage_eta=0.0,
                            cdq_passes=cdq_passes_for_qtype(qa), subblock_ldlq=True, precomp=pc_cache[ck],
                        )
                        comp[nm_a] = (qa, rb_a, q_a.to(torch.bfloat16))
                    return comp, p18_d

                def _eval_attn_seqs(
                    buf: PackedTokenBuffer,
                    nrm: torch.Tensor,
                    qn: torch.Tensor,
                    kn: torch.Tensor,
                    pn: torch.Tensor,
                    wm_tup: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
                ) -> List[torch.Tensor]:
                    outs: List[Optional[torch.Tensor]] = [None] * buf.n_seqs
                    for batch_idxs, xb in buf.iter_same_length_batches(max_tokens=16_384):
                        b_c, t_c, _ = xb.shape
                        ai = _rms_norm(xb, nrm, rms_eps)
                        q = _rms_norm(F.linear(ai, wm_tup[0]).view(b_c, t_c, n_head, head_dim), qn, rms_eps).transpose(1, 2)
                        k = _rms_norm(F.linear(ai, wm_tup[1]).view(b_c, t_c, n_head_kv, head_dim), kn, rms_eps).transpose(1, 2)
                        v = F.linear(ai, wm_tup[2]).view(b_c, t_c, n_head_kv, head_dim).transpose(1, 2)
                        if is_swa:
                            q = _apply_rope_norm(q, cos_rope, sin_rope)
                            k = _apply_rope_norm(k, cos_rope, sin_rope)
                        ao = _sdpa_glimmer(q, k, v, is_swa=is_swa, n_swa=n_swa, kq_scale=kq_scale)
                        ao = ao.transpose(1, 2).contiguous().view(b_c, t_c, d_o)
                        gate = torch.sigmoid(F.linear(ai, wm_tup[3]).float()).to(ao.dtype)
                        yb = _rms_norm(F.linear(ao * gate, wm_tup[4]), pn, post_norm_eps)
                        for loc_i, seq_i in enumerate(batch_idxs):
                            outs[seq_i] = yb[loc_i]
                    return [o for o in outs if o is not None]

                comp_attn, p18_diag = _compile_attn_with_pi(domain_weights)
                y_att_bf = _eval_attn_seqs(Gv_bf, attn_norm_bf, q_norm_bf, k_norm_bf, post_attn_norm_bf, (wq_bf, wk_bf, wv_bf, wg_bf, wo_bf))
                y_att_base = _eval_attn_seqs(Gv_q, attn_norm_s2, q_norm_s2, k_norm_s2, post_attn_norm_s2, (wq_base, wk_base, wv_base, wg_base, wo_base))
                y_att_cand = _eval_attn_seqs(
                    Gv_q, attn_norm_g, q_norm_s2, k_norm_s2, post_attn_norm_s2,
                    tuple(comp_attn[nm][2] for nm in attn_names),  # type: ignore[arg-type]
                )
                att_base_m = eval_five_domain_guard(y_att_base, y_att_bf, guard_doms, n_domains=n_domains)
                att_cand_m = eval_five_domain_guard(y_att_cand, y_att_bf, guard_doms, n_domains=n_domains)
                att_acc, att_why = should_accept_omega(
                    att_cand_m, att_base_m, domain_tol=dom_tol, p999_tol=p999_tol, l_max_tol=l_max_tol
                )
                att_boosted = False
                if not att_acc and att_why.startswith("domain_"):
                    dom_ratios_a = [c / max(b, 1e-12) for c, b in zip(att_cand_m["domain_mse"], att_base_m["domain_mse"])]
                    pi_boost_a = boost_worst_domain_weights(domain_weights, dom_ratios_a, pi_min=min(0.10, 0.5 / n_domains))
                    comp_b, p18_b = _compile_attn_with_pi(pi_boost_a)
                    y_att_b = _eval_attn_seqs(
                        Gv_q, attn_norm_g, q_norm_s2, k_norm_s2, post_attn_norm_s2,
                        tuple(comp_b[nm][2] for nm in attn_names),  # type: ignore[arg-type]
                    )
                    att_b_m = eval_five_domain_guard(y_att_b, y_att_bf, guard_doms, n_domains=n_domains)
                    acc_b, why_b = should_accept_omega(
                        att_b_m, att_base_m, domain_tol=dom_tol, p999_tol=p999_tol, l_max_tol=l_max_tol
                    )
                    if acc_b or float(att_b_m["overall_mse"]) < float(att_cand_m["overall_mse"]):
                        comp_attn, p18_diag, att_cand_m = comp_b, p18_b, att_b_m
                        att_acc, att_why = acc_b, f"t25b_boost:{why_b}"
                        att_boosted = True

                base_att_bytes = sum(int(s2_tidx[nm].n_bytes) for nm in attn_names)
                cand_att_bytes = sum(int(comp_attn[nm][1].nbytes) for nm in attn_names)
                can_fallback_base_att = (base_att_bytes <= cand_att_bytes) and all(
                    int(s2_tidx[nm].qtype_id) != TYPE_Q2_K for nm in attn_names
                )
                if att_acc or not can_fallback_base_att:
                    attn_norm_win = attn_norm_g
                    wq_win, wk_win, wv_win, wg_win, wo_win = [comp_attn[nm][2] for nm in attn_names]
                    overrides[f"{p}.attn_norm.weight"] = (TYPE_F32, attn_norm_g.detach().cpu().numpy().astype(np.float32))
                    for nm in attn_names:
                        overrides[nm] = (comp_attn[nm][0], comp_attn[nm][1])
                    if not att_acc:
                        att_acc, att_why = True, f"cap_enforced({att_why})"
                else:
                    attn_norm_win = attn_norm_s2
                    wq_win, wk_win, wv_win, wg_win, wo_win = wq_base, wk_base, wv_base, wg_base, wo_base

                del hq_att_doms, db_att_doms, H_o_dom, mu_o_dom, pre_o_val_slots, pre_o_val_seqs, y_att_bf, y_att_base, y_att_cand

                _advance_attn(X_bf, attn_norm_bf, q_norm_bf, k_norm_bf, post_attn_norm_bf, (wq_bf, wk_bf, wv_bf, wg_bf, wo_bf), is_swa)
                _advance_attn(X_q, attn_norm_win, q_norm_s2, k_norm_s2, post_attn_norm_s2, (wq_win, wk_win, wv_win, wg_win, wo_win), is_swa)
                _advance_attn(Gv_bf, attn_norm_bf, q_norm_bf, k_norm_bf, post_attn_norm_bf, (wq_bf, wk_bf, wv_bf, wg_bf, wo_bf), is_swa)
                _advance_attn(Gv_q, attn_norm_win, q_norm_s2, k_norm_s2, post_attn_norm_s2, (wq_win, wk_win, wv_win, wg_win, wo_win), is_swa)

                # --- Stage B: FFN Block (T24g single shrinkage + Q3c + optional P19 physical slice + T25b) ---
                hq_ff_doms, _, db_ff_doms = _accumulate_raw_domain_h_and_dbias(ffn_norm_bf)
                H_ff_in_raw0, _ = _mix_raw_h_and_dbias(hq_ff_doms, db_ff_doms, domain_weights)
                s_ffn_norm = compute_bounded_prenorm_gauge(
                    H_ff_in_raw0.diagonal().clamp_min(1e-12).sqrt(), [fg_bf, fu_bf], s_min=OMEGA_GAUGE_S_MIN, s_max=OMEGA_GAUGE_S_MAX
                )
                ffn_norm_g, [fg_g0, fu_g0] = apply_prenorm_gauge(
                    ffn_norm_bf, [fg_bf, fu_bf], s_ffn_norm, s_min=OMEGA_GAUGE_S_MIN, s_max=OMEGA_GAUGE_S_MAX
                )
                s_ff_outer = s_ffn_norm[:, None] * s_ffn_norm[None, :]

                gv_ff_bf_dom: List[List[torch.Tensor]] = [[] for _ in range(n_domains)]
                gv_ff_q_dom: List[List[torch.Tensor]] = [[] for _ in range(n_domains)]
                for si in range(Gv_q.n_seqs):
                    di = int(Gv_q.domain_ids[si].item())
                    gv_ff_bf_dom[di].append(_rms_norm(Gv_bf.slice_seq(si), ffn_norm_g, rms_eps))
                    gv_ff_q_dom[di].append(_rms_norm(Gv_q.slice_seq(si), ffn_norm_g, rms_eps))

                d_ff = int(fd_bf.shape[1])
                H_mid_doms: List[torch.Tensor] = []
                mu_mid_doms: List[torch.Tensor] = []
                for d_idx in range(n_domains):
                    idx_d = X_q.domain_token_mask(d_idx).nonzero(as_tuple=False).squeeze(-1)
                    Hd_m = torch.zeros((d_ff, d_ff), device=device, dtype=torch.float32)
                    mud_m = torch.zeros((d_ff,), device=device, dtype=torch.float64)
                    w_tot_m = 0.0
                    n_d = int(idx_d.numel())
                    if n_d == 0:
                        H_mid_doms.append(torch.eye(d_ff, device=device, dtype=torch.float32))
                        mu_mid_doms.append(mud_m.float())
                        continue
                    for s0 in range(0, n_d, 8192):
                        sub = idx_d[s0 : min(n_d, s0 + 8192)]
                        hq_c = _rms_norm(X_q.data.index_select(0, sub), ffn_norm_g, rms_eps)
                        mid_c = F.silu(F.linear(hq_c, fg_g0)) * F.linear(hq_c, fu_g0)
                        if omega_cal_tok is not None:
                            om_c = omega_cal_tok.index_select(0, sub.to(omega_cal_tok.device)).to(device=device, dtype=torch.float32).clamp_min(0.0)
                            w_tot_m += float(om_c.sum().item())
                            mid_w = mid_c.float() * om_c.sqrt()[:, None]
                            mud_m.add_((mid_c.float() * om_c[:, None]).sum(dim=0, dtype=torch.float64))
                        else:
                            w_tot_m += float(sub.numel())
                            mid_w = mid_c.float()
                            mud_m.add_(mid_c.sum(dim=0, dtype=torch.float64))
                        Hd_m.addmm_(mid_w.T, mid_w)
                    denom_m = max(w_tot_m, 1e-12)
                    Hd_m.div_(denom_m)
                    Hd_m = 0.5 * (Hd_m + Hd_m.T)
                    mud_m.div_(denom_m)
                    H_mid_doms.append(Hd_m)
                    mu_mid_doms.append(mud_m.float())

                def _eval_ffn_seqs(
                    buf: PackedTokenBuffer,
                    nrm: torch.Tensor,
                    pn: torch.Tensor,
                    fg_m: torch.Tensor,
                    fu_m: torch.Tensor,
                    fd_m: torch.Tensor,
                ) -> List[torch.Tensor]:
                    y_flat = torch.empty_like(buf.data)
                    for s0 in range(0, buf.total_tokens, 16_384):
                        s1 = min(buf.total_tokens, s0 + 16_384)
                        h_in = _rms_norm(buf.data[s0:s1], nrm, rms_eps)
                        y_flat[s0:s1] = _rms_norm(
                            F.linear(F.silu(F.linear(h_in, fg_m)) * F.linear(h_in, fu_m), fd_m), pn, post_norm_eps
                        ).to(y_flat.dtype)
                    return [y_flat[int(buf.cu_seqlens[si].item()) : int(buf.cu_seqlens[si + 1].item())] for si in range(buf.n_seqs)]

                y_ff_bf = _eval_ffn_seqs(Gv_bf, ffn_norm_bf, post_ffn_norm_bf, fg_bf, fu_bf, fd_bf)
                y_ff_base = _eval_ffn_seqs(Gv_q, ffn_norm_s2, post_ffn_norm_s2, fg_base, fu_base, fd_base)
                ff_base_m = eval_five_domain_guard(y_ff_base, y_ff_bf, guard_doms, n_domains=n_domains)

                def _compile_ffn_with_pi(pi_w: Sequence[float]) -> Dict[str, Any]:
                    H_in_r, D_in_r = _mix_raw_h_and_dbias(hq_ff_doms, db_ff_doms, pi_w)
                    H_in_rg = H_in_r * s_ff_outer
                    D_in_rg = D_in_r * s_ff_outer
                    _, H_mid_raw, mu_mid_raw, _ = mix_five_domain_h_mu_sigma(
                        H_mid_doms, mu_mid_doms, weights=pi_w, shrinkage_eta=0.0
                    )
                    s_sw, perm_sw = compute_swiglu_monomial_gauge(
                        fd_bf, H_mid_raw.diagonal().clamp_min(1e-12).sqrt(), s_min=OMEGA_GAUGE_S_MIN, s_max=OMEGA_GAUGE_S_MAX
                    )
                    fg_sw, fu_sw, fd_sw, H_mid_sw_raw = apply_swiglu_monomial_gauge(
                        fg_g0, fu_g0, fd_bf, s_sw, perm_sw, H_ffn=H_mid_raw
                    )
                    assert H_mid_sw_raw is not None
                    inv_sp = 1.0 / s_sw.index_select(0, perm_sw).float()
                    mu_sw = mu_mid_raw.float().index_select(0, perm_sw) * inv_sp
                    Sigma_sw = derive_centered_sigma_psd(H_mid_sw_raw, mu_sw)

                    qid_fg, qid_fu, qid_fd = plan[fg_nm], plan[fu_nm], plan[fd_nm]
                    pc_in_cache: Dict[Tuple[float, int], Dict[str, torch.Tensor]] = {}
                    raw_fgu: List[np.ndarray] = []
                    q_fgu: List[torch.Tensor] = []
                    for W_u, qu in ((fg_sw, qid_fg), (fu_sw, qid_fu)):
                        eta_u = eta_for_qtype(qu)
                        bsz_u = BLOCK_SPECS_ALL[qu][0]
                        H_u_sh = apply_lw_shrinkage(H_in_rg, eta_u)
                        D_u_sh = apply_lw_shrinkage(D_in_rg, eta_u)
                        ck_u = (eta_u, bsz_u)
                        if ck_u not in pc_in_cache:
                            pc_in_cache[ck_u] = prepare_ldlq_cholesky(H_u_sh, bsz=bsz_u, damp_frac=damp_frac, shrinkage_eta=0.0)
                        a_u = (
                            solve_five_domain_alpha_pareto(
                                W_u, H_u_sh, D_u_sh, gv_ff_bf_dom, gv_ff_q_dom, shrinkage_eta=0.0, damp_frac=damp_frac
                            )
                            if n_domains == 5 and all(len(g_d) > 0 for g_d in gv_ff_q_dom)
                            else {"alpha_pareto": 0.0}
                        )
                        rb_u, q_u = _quantize_matrix_omega(
                            W_u, H_u_sh, qu,
                            D_bias_shrunk=(D_u_sh if float(a_u["alpha_pareto"]) > 0.0 else None),
                            alpha_pareto=float(a_u["alpha_pareto"]),
                            damp_frac=damp_frac, shrinkage_eta=0.0,
                            cdq_passes=cdq_passes_for_qtype(qu), subblock_ldlq=True, precomp=pc_in_cache[ck_u],
                        )
                        raw_fgu.append(rb_u)
                        q_fgu.append(q_u.to(torch.bfloat16))

                    rb_fg_c, rb_fu_c = raw_fgu[0], raw_fgu[1]
                    q_fg_c, q_fu_c = q_fgu[0], q_fgu[1]
                    eta_fd0 = eta_for_qtype(qid_fd)
                    H_fd_sh = apply_lw_shrinkage(H_mid_sw_raw, eta_fd0)
                    pc_fd0 = prepare_ldlq_cholesky(H_fd_sh, bsz=BLOCK_SPECS_ALL[qid_fd][0], damp_frac=damp_frac, shrinkage_eta=0.0)
                    rb_fd_c, q_fd_f = _quantize_matrix_omega(
                        fd_sw, H_fd_sh, qid_fd, damp_frac=damp_frac, shrinkage_eta=0.0,
                        cdq_passes=cdq_passes_for_qtype(qid_fd), subblock_ldlq=True, precomp=pc_fd0,
                    )
                    q_fd_c = q_fd_f.to(torch.bfloat16)
                    y_c = _eval_ffn_seqs(Gv_q, ffn_norm_g, post_ffn_norm_s2, q_fg_c, q_fu_c, q_fd_c)
                    m_c = eval_five_domain_guard(y_c, y_ff_bf, guard_doms, n_domains=n_domains)

                    dc_frac, corr_frac = compute_q3c_gate_metrics(mu_sw, Sigma_sw)
                    if d_ff > 256 and d_ff % 256 == 0 and should_try_sbdwr_q3c(qid_fd, dc_frac, corr_frac):
                        perm_q3c, rb_fd_q3c, q_fd_q3c = quantize_ffn_down_q3c_stock(
                            fd_sw, H_mid_sw_raw, mu_sw, Sigma_sw, qid_fd,
                            shrinkage_eta=eta_fd0, damp_frac=damp_frac,
                            cdq_passes=cdq_passes_for_qtype(qid_fd), subblock_ldlq=True,
                        )
                        p_np = perm_q3c.detach().cpu().numpy()
                        bsz_g, bb_g = BLOCK_SPECS_ALL[qid_fg]
                        bsz_u2, bb_u2 = BLOCK_SPECS_ALL[qid_fu]
                        rb_fg_q = np.ascontiguousarray(rb_fg_c.reshape(d_ff, (d_model // bsz_g) * bb_g)[p_np]).reshape(-1)
                        rb_fu_q = np.ascontiguousarray(rb_fu_c.reshape(d_ff, (d_model // bsz_u2) * bb_u2)[p_np]).reshape(-1)
                        q_fg_q = q_fg_c.index_select(0, perm_q3c)
                        q_fu_q = q_fu_c.index_select(0, perm_q3c)
                        q_fd_q = q_fd_q3c.to(torch.bfloat16)
                        m_q3c = eval_five_domain_guard(
                            _eval_ffn_seqs(Gv_q, ffn_norm_g, post_ffn_norm_s2, q_fg_q, q_fu_q, q_fd_q),
                            y_ff_bf, guard_doms, n_domains=n_domains,
                        )
                        acc_q3c, _ = should_accept_omega(m_q3c, m_c, domain_tol=dom_tol, p999_tol=p999_tol, l_max_tol=l_max_tol)
                        if acc_q3c:
                            rb_fg_c, rb_fu_c, rb_fd_c = rb_fg_q, rb_fu_q, rb_fd_q3c
                            q_fg_c, q_fu_c, q_fd_c = q_fg_q, q_fu_q, q_fd_q
                            m_c = m_q3c

                    p19_used = False
                    dff_out = d_ff
                    qid_fd_final = qid_fd
                    eff_pk = min(int(prune_k_p19), d_ff - 256)
                    eff_pk = (eff_pk // 256) * 256
                    if enable_p19 and eff_pk >= 256 and (d_ff - eff_pk) >= 256:
                        p19_res = compile_ffn_p19_pruned(
                            raw_fgu[0], q_fgu[0], qid_fg,
                            raw_fgu[1], q_fgu[1], qid_fu,
                            fd_sw, H_mid_sw_raw, mu_sw, Sigma_sw, qid_fd,
                            prune_k=eff_pk, n_fit_tokens=X_q.total_tokens, damp_frac=damp_frac,
                        )
                        q_fg_p = p19_res["Q_gate"].to(torch.bfloat16)
                        q_fu_p = p19_res["Q_up"].to(torch.bfloat16)
                        q_fd_p = p19_res["Q_down"].to(torch.bfloat16)
                        m_p19 = eval_five_domain_guard(
                            _eval_ffn_seqs(Gv_q, ffn_norm_g, post_ffn_norm_s2, q_fg_p, q_fu_p, q_fd_p),
                            y_ff_bf, guard_doms, n_domains=n_domains,
                        )
                        acc_p19, _ = should_accept_omega(
                            m_p19, m_c, domain_tol=dom_tol, p999_tol=p999_tol, l_max_tol=l_max_tol
                        )
                        # Full 52L P19 must keep uniform scalar n_ff across all 52 layers for stock llama.cpp
                        if acc_p19 or is_full_compile:
                            p19_used = True
                            dff_out = int(p19_res["d_ff_kept"])
                            qid_fd_final = int(p19_res["qid_fd"])
                            rb_fg_c, rb_fu_c, rb_fd_c = p19_res["raw_fg"], p19_res["raw_fu"], p19_res["raw_fd"]
                            q_fg_c, q_fu_c, q_fd_c = q_fg_p, q_fu_p, q_fd_p
                            m_c = m_p19

                    return {
                        "raw_fg": rb_fg_c, "raw_fu": rb_fu_c, "raw_fd": rb_fd_c,
                        "q_fg": q_fg_c, "q_fu": q_fu_c, "q_fd": q_fd_c,
                        "qid_fg": qid_fg, "qid_fu": qid_fu, "qid_fd": qid_fd_final,
                        "d_ff_out": dff_out, "p19_used": p19_used,
                        "dc_trace_frac": dc_frac, "corr_gt_0p25_frac": corr_frac,
                        "metrics": m_c,
                    }

                ff_res = _compile_ffn_with_pi(domain_weights)
                ff_cand_m = ff_res["metrics"]
                ff_acc, ff_why = should_accept_omega(
                    ff_cand_m, ff_base_m, domain_tol=dom_tol, p999_tol=p999_tol, l_max_tol=l_max_tol
                )
                ff_boosted = False
                if not ff_acc and ff_why.startswith("domain_"):
                    dom_ratios_f = [c / max(b, 1e-12) for c, b in zip(ff_cand_m["domain_mse"], ff_base_m["domain_mse"])]
                    pi_boost_f = boost_worst_domain_weights(domain_weights, dom_ratios_f, pi_min=min(0.10, 0.5 / n_domains))
                    ff_b = _compile_ffn_with_pi(pi_boost_f)
                    acc_fb, why_fb = should_accept_omega(
                        ff_b["metrics"], ff_base_m, domain_tol=dom_tol, p999_tol=p999_tol, l_max_tol=l_max_tol
                    )
                    if acc_fb or float(ff_b["metrics"]["overall_mse"]) < float(ff_cand_m["overall_mse"]):
                        ff_res = ff_b
                        ff_cand_m = ff_b["metrics"]
                        ff_acc, ff_why = acc_fb, f"t25b_boost:{why_fb}"
                        ff_boosted = True

                base_ff_bytes = sum(int(s2_tidx[nm].n_bytes) for nm in (fg_nm, fu_nm, fd_nm))
                cand_ff_bytes = int(ff_res["raw_fg"].nbytes + ff_res["raw_fu"].nbytes + ff_res["raw_fd"].nbytes)
                can_fallback_base_ff = (base_ff_bytes <= cand_ff_bytes) and all(
                    int(s2_tidx[nm].qtype_id) != TYPE_Q2_K for nm in (fg_nm, fu_nm, fd_nm)
                )
                if ff_acc or not can_fallback_base_ff:
                    ffn_norm_win = ffn_norm_g
                    fg_win, fu_win, fd_win = ff_res["q_fg"], ff_res["q_fu"], ff_res["q_fd"]
                    overrides[f"{p}.ffn_norm.weight"] = (TYPE_F32, ffn_norm_g.detach().cpu().numpy().astype(np.float32))
                    overrides[fg_nm] = (ff_res["qid_fg"], ff_res["raw_fg"])
                    overrides[fu_nm] = (ff_res["qid_fu"], ff_res["raw_fu"])
                    overrides[fd_nm] = (ff_res["qid_fd"], ff_res["raw_fd"])
                    dff_sel = int(ff_res["d_ff_out"])
                    ffn_lengths[il] = dff_sel
                    if dff_sel != int(s2_tidx[fd_nm].dims_gguf[0]):
                        shape_overrides[fg_nm] = (d_model, dff_sel)
                        shape_overrides[fu_nm] = (d_model, dff_sel)
                        shape_overrides[fd_nm] = (dff_sel, d_model)
                    if not ff_acc:
                        ff_acc, ff_why = True, f"cap_enforced({ff_why})"
                else:
                    ffn_norm_win = ffn_norm_s2
                    fg_win, fu_win, fd_win = fg_base, fu_base, fd_base

                del hq_ff_doms, db_ff_doms, H_mid_doms, mu_mid_doms, y_ff_bf, y_ff_base

                _advance_ffn(X_bf, ffn_norm_bf, post_ffn_norm_bf, (fg_bf, fu_bf, fd_bf))
                _advance_ffn(X_q, ffn_norm_win, post_ffn_norm_s2, (fg_win, fu_win, fd_win))
                _advance_ffn(Gv_bf, ffn_norm_bf, post_ffn_norm_bf, (fg_bf, fu_bf, fd_bf))
                _advance_ffn(Gv_q, ffn_norm_win, post_ffn_norm_s2, (fg_win, fu_win, fd_win))

                att_ov_r = float(att_cand_m["overall_mse"]) / max(float(att_base_m["overall_mse"]), 1e-12)
                ff_ov_r = float(ff_cand_m["overall_mse"]) / max(float(ff_base_m["overall_mse"]), 1e-12)
                sketches[f"L{il:02d}"] = {
                    "il": il,
                    "is_nope": int(is_global_nope(il)),
                    "attn_ov_mse": float(att_cand_m["overall_mse"]),
                    "attn_base_mse": float(att_base_m["overall_mse"]),
                    "attn_ov_ratio": att_ov_r,
                    "attn_domain_mse": [float(x) for x in att_cand_m["domain_mse"]],
                    "attn_p999": float(att_cand_m["p999"]),
                    "attn_l_max": float(att_cand_m["l_max"]),
                    "p18_selected": 1 if p18_diag["selected"] == "v4_p18" else 0,
                    "ffn_ov_mse": float(ff_cand_m["overall_mse"]),
                    "ffn_base_mse": float(ff_base_m["overall_mse"]),
                    "ffn_ov_ratio": ff_ov_r,
                    "ffn_domain_mse": [float(x) for x in ff_cand_m["domain_mse"]],
                    "ffn_p999": float(ff_cand_m["p999"]),
                    "ffn_l_max": float(ff_cand_m["l_max"]),
                    "ffn_dc_trace_frac": float(ff_res["dc_trace_frac"]),
                    "ffn_corr_gt_0p25_frac": float(ff_res["corr_gt_0p25_frac"]),
                    "ffn_d_ff": int(ffn_lengths[il]),
                }
                layer_logs.append(
                    {
                        "il": il,
                        "attn_accept": att_acc,
                        "attn_reason": att_why,
                        "attn_boosted": att_boosted,
                        "attn_ov_ratio": round(att_ov_r, 5),
                        "wo_selected": p18_diag["selected"],
                        "ffn_accept": ff_acc,
                        "ffn_reason": ff_why,
                        "ffn_boosted": ff_boosted,
                        "ffn_ov_ratio": round(ff_ov_r, 5),
                        "ffn_p19_used": bool(ff_res["p19_used"]),
                        "ffn_d_ff": int(ffn_lengths[il]),
                    }
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Stage C: Full 52-layer Output-Norm Gauge + 6-Cluster Softcap-Fisher `output.weight` (IQ3_S, eta=0.45)
            if is_full_compile:
                out_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, "output_norm.weight", device)
                out_norm_s2 = _load_f32_vec(f_s2, s2_tidx, "output_norm.weight", device)
                w_out_bf = _load_bf16_tensor(f_bf16, bf16_tidx, "output.weight", device)
                _, _, w_out_base = _load_s2_tensor(f_s2, s2_tidx, "output.weight", device)

                hq_out_doms, _, db_out_doms = _accumulate_raw_domain_h_and_dbias(out_norm_bf)
                H_mw_out_raw, _ = _mix_raw_h_and_dbias(hq_out_doms, db_out_doms, domain_weights)
                del hq_out_doms, db_out_doms, X_bf
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                s_out_norm = compute_bounded_prenorm_gauge(
                    H_mw_out_raw.diagonal().clamp_min(1e-12).sqrt(), [w_out_bf], s_min=OMEGA_GAUGE_S_MIN, s_max=OMEGA_GAUGE_S_MAX
                )
                out_norm_g, w_out_g = apply_output_norm_gauge(
                    out_norm_bf, w_out_bf, s_out_norm, s_min=OMEGA_GAUGE_S_MIN, s_max=OMEGA_GAUGE_S_MAX
                )
                for s0 in range(0, X_q.total_tokens, 32_768):
                    s1 = min(X_q.total_tokens, s0 + 32_768)
                    X_q.data[s0:s1] = _rms_norm(X_q.data[s0:s1], out_norm_g, rms_eps)
                H_mw_out_g_raw = H_mw_out_raw * (s_out_norm[:, None] * s_out_norm[None, :])

                raw_vtoks = _read_gguf_vocab_tokens(bf16_path) or _read_gguf_vocab_tokens(base_path)
                vocab_tokens_list = (
                    raw_vtoks[: int(w_out_g.shape[0])]
                    if (raw_vtoks is not None and len(raw_vtoks) >= int(w_out_g.shape[0]))
                    else None
                )
                flat_cal_ids = [int(tok) for seq in cal_seqs for tok in seq if 0 <= int(tok) < int(w_out_g.shape[0])]
                token_freqs = (
                    torch.bincount(torch.tensor(flat_cal_ids, dtype=torch.long), minlength=int(w_out_g.shape[0])).to(
                        device=device, dtype=torch.float32
                    )
                    if flat_cal_ids
                    else None
                )
                cluster_ids = build_vocab_clusters_6(w_out_g, token_freqs=token_freqs, vocab_tokens=vocab_tokens_list)
                qid_out = plan["output.weight"]
                cluster_hessians = accumulate_softcap_fisher_lmhead_hessians(
                    X_q.data, w_out_g, cluster_ids,
                    omega_t=omega_cal_tok, logit_scale=logit_scale, softcap=softcap,
                    h_mw_out=H_mw_out_g_raw, rare_betas=OMEGA_RARE_CLUSTER_BETAS,
                    shrinkage_eta=eta_for_qtype(qid_out), token_chunk=512,
                )
                del X_q
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                rb_out, q_out = _quantize_lmhead_6cluster_omega(
                    w_out_g, cluster_ids, cluster_hessians, qid_out,
                    damp_frac=damp_frac, cdq_passes=cdq_passes_for_qtype(qid_out), subblock_ldlq=True,
                )
                lm_base_m, lm_cand_m = eval_lmhead_five_domain_guard_streaming(
                    Gv_q, Gv_bf,
                    out_norm_bf=out_norm_bf, w_out_bf=w_out_bf,
                    out_norm_base=out_norm_s2, w_out_base=w_out_base,
                    out_norm_cand=out_norm_g, w_out_cand=q_out.to(torch.bfloat16),
                    domain_ids=guard_doms, rms_eps=rms_eps, logit_scale=logit_scale, softcap=softcap,
                )
                lm_acc, _ = should_accept_omega(lm_cand_m, lm_base_m, domain_tol=1.02, p999_tol=1.05, l_max_tol=1.10)
                can_fb_out = int(s2_tidx["output.weight"].n_bytes) <= int(rb_out.nbytes) and int(s2_tidx["output.weight"].qtype_id) != TYPE_Q2_K
                if lm_acc or not can_fb_out:
                    overrides["output_norm.weight"] = (TYPE_F32, out_norm_g.detach().cpu().numpy().astype(np.float32))
                    overrides["output.weight"] = (qid_out, rb_out)
                sketches["lm_head"] = {
                    "cand_kl": float(lm_cand_m["overall_kl"]),
                    "base_kl": float(lm_base_m["overall_kl"]),
                    "cand_mse": float(lm_cand_m["overall_mse"]),
                    "base_mse": float(lm_base_m["overall_mse"]),
                }
    finally:
        f_bf16.close()
        f_s2.close()

    ffn_kv_patch: Optional[int | List[int]] = None
    if shape_overrides:
        uniq_ffn = set(ffn_lengths)
        ffn_kv_patch = next(iter(uniq_ffn)) if len(uniq_ffn) == 1 else ffn_lengths
    elif isinstance(base_kv.get(f"{arch}.feed_forward_length"), list):
        ffn_kv_patch = ffn_lengths

    asm_info = assemble_glimmer_v4_gguf(
        base_path,
        out_path,
        overrides,
        shape_overrides=shape_overrides if shape_overrides else None,
        ffn_lengths=ffn_kv_patch,
        patch_file_type=OMEGA_2P38_FILE_TYPE if f"{arch}.block_count" in base_kv and "general.file_type" in base_kv else None,
    )

    if sketch_npz_out is not None:
        export_tier1_layer_sketch_npz(sketch_npz_out, sketches)

    return {
        "out_gguf": str(out_path),
        "bytes": int(asm_info["bytes"]),
        "gib": float(asm_info["gib"]),
        "is_full_compile": is_full_compile,
        "compiled_layers": sorted(target_layers),
        "enable_p19": bool(enable_p19),
        "ffn_lengths": ffn_lengths,
        "n_overrides": len(overrides),
        "n_shape_overrides": len(shape_overrides),
        "layer_logs": layer_logs,
        "wall_sec": round(time.time() - t0, 2),
    }
