"""E25 Q2 SOTA (`3.095 bpw`) Ecosystem-Safe (`G_stock^eco`, `P_res = I`) Upgrade Engine.

Implements two zero-overhead, 100% stock-GGUF (`mmproj` / `DFlash-2` / LoRA safe) upgrades
derived from Pillar XXI / E24 real-model datamining (Boundary Law #30):

  1. SNR-Subblock32 GQA Wreath-Monomial Gauge (`(D_128 rtimes S_128) x S_16`):
     Sorts intra-head channels `pi_c[kv]` (shared across each KV group's `G` Q-heads) by
     per-KV-group DC-Sink SNR `mean_g(mu^2 / (var + eps))` descending, packing scattered
     attention-sink dimensions into GGML sub-block `0` (`cols 0..31`) of every 128-dim head.
     Guarded by `select_best_wreath_gauge_and_wo` on the exact 5-domain holdout guard for
     guaranteed monotone non-regression vs the default `wo_rms * s_kv` Wreath gauge.

  2. Stock `S_{d_ff}` Sink-Isolated 256-Col Block-Schur LDLQ+CDQ (`Q3c`) on `ffn_down`:
     Triggered via Boundary Law #30 (`should_try_sbdwr_q3c`) strictly on 2-bit codecs
     (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`) when `dc_trace_frac >= 0.06` or `corr_gt_0p25_frac >= 0.12`.
     Permutes top-256 highest-SNR channels into superblock `0` (co-permuting `ffn_gate` and
     `ffn_up` rows identically), quantizes the remaining `d_ff - 256` cols under LW-shrunk
     centered `Sigma_RR`, absorbs the exact Block-Schur residual `-Delta_R H_RS H_SS_reg^-1`
     into superblock `0`, and re-quantizes superblock `0` under `H_SS` back into bit-exact
     stock GGML bytes of identical size `d_out * (d_ff // bsz) * bbytes`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from nagi_quant.apex_ldlq import (
    CDQUANT_SUPPORTED_QTYPES,
    _strict_fp32_matmul,
    apply_lw_shrinkage,
    cdquant_refine_ggml,
    prepare_ldlq_cholesky,
    quantize_tensor_ldlq_ggml,
)
from nagi_quant.nagi_v3_omega import (
    OMEGA_GAUGE_S_MAX,
    OMEGA_GAUGE_S_MIN,
    OMEGA_LW_ETA,
    _quantize_matrix_omega,
    _rms_norm,
    apply_wreath_monomial_gqa_gauge,
    compute_wreath_monomial_gqa_gauge,
    eval_five_domain_guard,
    should_accept_omega,
    transform_ho_under_wreath_gauge,
)
from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    TYPE_IQ2_S,
    TYPE_IQ2_XS,
    TYPE_IQ2_XXS,
    dequantize_blocks_torch,
)

SBDWR_Q3C_ELIGIBLE_QTYPES: Tuple[int, ...] = (TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S)
SBDWR_Q3C_DC_TRACE_THRESH: float = 0.06
SBDWR_Q3C_CORR_0P25_THRESH: float = 0.12


# ---------------------------------------------------------------------------
# 1. Exact PSD Centered Covariance & Boundary Law #30 Gate
# ---------------------------------------------------------------------------


@torch.no_grad()
def derive_centered_sigma_psd(
    H_raw: torch.Tensor,
    mu: torch.Tensor,
) -> torch.Tensor:
    """Derive symmetric centered covariance `Sigma = H_raw - mu mu^T`, clamped PSD."""
    dev = H_raw.device
    d = int(H_raw.shape[0])
    if H_raw.ndim != 2 or H_raw.shape[1] != d:
        raise ValueError(f"H_raw must be square [d, d], got {tuple(H_raw.shape)}")
    if mu.ndim != 1 or int(mu.shape[0]) != d:
        raise ValueError(f"mu must be 1D [d={d}], got {tuple(mu.shape)}")

    mu64 = mu.to(device=dev, dtype=torch.float64)
    S = H_raw.to(device=dev, dtype=torch.float64)
    S = 0.5 * (S + S.T)
    S.addr_(mu64, mu64, alpha=-1.0)
    S = 0.5 * (S + S.T)

    diag = S.diagonal().clone()
    neg_diag = diag < 0.0
    if bool(neg_diag.any().item()):
        S.diagonal().copy_(diag.clamp_min(0.0))
        zero_idx = neg_diag.nonzero(as_tuple=False).squeeze(-1)
        S.index_fill_(0, zero_idx, 0.0)
        S.index_fill_(1, zero_idx, 0.0)

    mean_d = float(S.diagonal().mean().item())
    if mean_d <= 0.0 or not math.isfinite(mean_d):
        return torch.zeros((d, d), device=dev, dtype=torch.float32)

    jitter = max(1e-10 * mean_d, 1e-12)
    if d <= 4096:
        S_test = S.clone()
        S_test.diagonal().add_(jitter)
        _, info = torch.linalg.cholesky_ex(S_test)
        del S_test
        if int(info.item()) == 0:
            return S.float()
        evals, evecs = torch.linalg.eigh(S)
        evals_c = evals.clamp_min(0.0)
        S_psd = (evecs * evals_c[None, :]) @ evecs.T
        S_psd = 0.5 * (S_psd + S_psd.T)
        return S_psd.float()

    # Large-d path (e.g. d_ff = 19968): exact escalating cholesky_ex jitter in FP32 (caps extra VRAM < 3.2 GB)
    S32 = S.float()
    del S
    S_test32 = S32.clone()
    S_test32.diagonal().add_(float(max(1e-6 * mean_d, 1e-10)))
    _, info32 = torch.linalg.cholesky_ex(S_test32)
    del S_test32
    if int(info32.item()) == 0:
        return S32

    for rel_j in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
        j_val = float(max(rel_j * mean_d, 1e-10))
        S_test32 = S32.clone()
        S_test32.diagonal().add_(j_val)
        _, info_j = torch.linalg.cholesky_ex(S_test32)
        del S_test32
        if int(info_j.item()) == 0:
            S32.diagonal().add_(j_val)
            return S32

    # Last-resort Gershgorin diagonal dominance guarantee (strictly PSD even on extreme indefinite inputs)
    row_off = S32.abs().sum(dim=1) - S32.diagonal().abs()
    need = (row_off - S32.diagonal()).clamp_min(0.0)
    S32.diagonal().add_(need + float(max(1e-6 * mean_d, 1e-10)))
    return S32


@torch.no_grad()
def mix_five_domain_h_mu_sigma(
    domain_hessians: Sequence[torch.Tensor],
    domain_means: Sequence[torch.Tensor],
    *,
    weights: Sequence[float],
    shrinkage_eta: float = OMEGA_LW_ETA,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Trace-normalized 5-domain mix returning `(H_shrunk, H_raw, mu_mix, Sigma_raw_psd)`.

    Rescales each domain by `1 / sqrt(tr(H_d))` consistently on both `H_d` and `mu_d` so that
    `Sigma_raw = H_raw - mu_mix mu_mix^T` is exact PSD by the Law of Total Variance.
    """
    if len(domain_hessians) != len(domain_means) or len(domain_hessians) != len(weights) or not domain_hessians:
        raise ValueError("domain_hessians, domain_means, and weights must be non-empty and equal length")
    if not all(math.isfinite(float(w)) and float(w) >= 0.0 for w in weights):
        raise ValueError(f"weights must be finite and non-negative, got {list(weights)}")
    w_sum = sum(float(w) for w in weights)
    if abs(w_sum - 1.0) > 1e-6:
        raise ValueError(f"weights must sum to 1.0 (tol 1e-6), got sum={w_sum}")
    dev = domain_hessians[0].device
    d = int(domain_hessians[0].shape[0])
    H_raw64 = torch.zeros((d, d), device=dev, dtype=torch.float64)
    mu_mix64 = torch.zeros((d,), device=dev, dtype=torch.float64)
    for H_d, mu_d, pi_d in zip(domain_hessians, domain_means, weights):
        Hd64 = 0.5 * (H_d.to(device=dev, dtype=torch.float64) + H_d.to(device=dev, dtype=torch.float64).T)
        tr_d = max(float(Hd64.diagonal().sum().item()), 1e-18)
        H_raw64.add_(Hd64, alpha=float(pi_d) / tr_d)
        mu_mix64.add_(mu_d.to(device=dev, dtype=torch.float64), alpha=float(pi_d) / math.sqrt(tr_d))
    H_raw = 0.5 * (H_raw64.float() + H_raw64.float().T)
    mu_mix = mu_mix64.float()
    Sigma_raw = derive_centered_sigma_psd(H_raw, mu_mix)
    H_shrunk = apply_lw_shrinkage(H_raw, shrinkage_eta) if shrinkage_eta > 0.0 else H_raw.clone()
    H_shrunk = 0.5 * (H_shrunk + H_shrunk.T)
    return H_shrunk, H_raw, mu_mix, Sigma_raw


@torch.no_grad()
def compute_q3c_gate_metrics(
    mu: torch.Tensor,
    Sigma: torch.Tensor,
    *,
    corr_thresh: float = 0.25,
    row_blk: int = 2048,
) -> Tuple[float, float]:
    """Compute `(dc_trace_frac, corr_gt_0p25_frac)` for Boundary Law #30 gating (`< 1 GiB` chunked)."""
    dev = Sigma.device
    dim = int(Sigma.shape[0])
    sig_f = 0.5 * (Sigma.float() + Sigma.float().T)
    var = sig_f.diagonal().clamp_min(0.0)
    tr_sig = float(var.to(torch.float64).sum().item())
    mu_n2 = float(mu.to(device=dev, dtype=torch.float64).square().sum().item())
    dc_trace_frac = mu_n2 / max(tr_sig + mu_n2, 1e-30)

    std = var.sqrt()
    inv_std = torch.where(var > 1e-20, 1.0 / std.clamp_min(1e-10), torch.zeros_like(std))
    gt_cnt = 0
    for r0 in range(0, dim, row_blk):
        r1 = min(dim, r0 + row_blk)
        R_blk = (sig_f[r0:r1] * inv_std[r0:r1, None] * inv_std[None, :]).abs()
        ar = torch.arange(r1 - r0, device=dev)
        R_blk[ar, ar + r0] = 0.0
        gt_cnt += int((R_blk.amax(dim=1) > float(corr_thresh)).sum().item())
    corr_gt_0p25_frac = float(gt_cnt) / float(max(dim, 1))
    return dc_trace_frac, corr_gt_0p25_frac


def should_try_sbdwr_q3c(
    qtype_id: int,
    dc_trace_frac: float,
    corr_gt_0p25_frac: float,
) -> bool:
    """Exact Boundary Law #30 gate: 2-bit codecs (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`) + high DC or correlation."""
    if int(qtype_id) not in SBDWR_Q3C_ELIGIBLE_QTYPES:
        return False
    dc_v = float(dc_trace_frac)
    cr_v = float(corr_gt_0p25_frac)
    if not (math.isfinite(dc_v) and math.isfinite(cr_v)):
        return False
    return (dc_v >= SBDWR_Q3C_DC_TRACE_THRESH) or (cr_v >= SBDWR_Q3C_CORR_0P25_THRESH)


# ---------------------------------------------------------------------------
# 2. SNR-Subblock32 GQA Wreath-Monomial Gauge (`(D_128 rtimes S_128) x S_16`)
# ---------------------------------------------------------------------------


def _wreath_perm_and_inv_s(
    gauge: Mapping[str, torch.Tensor],
    *,
    n_head: int,
    n_head_kv: int,
    head_dim: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    g = n_head // n_head_kv
    pi_kv = gauge["pi_kv"].to(device=device, dtype=torch.long)
    pi_h = gauge["pi_h"].to(device=device, dtype=torch.long)
    pi_c = gauge["pi_c"].to(device=device, dtype=torch.long)
    s_kv = gauge["s_kv"].to(device=device, dtype=torch.float32)

    perm_flat: List[int] = []
    s_flat: List[torch.Tensor] = []
    for kv_new in range(n_head_kv):
        kv_old = int(pi_kv[kv_new].item())
        for g_new in range(g):
            g_old = int(pi_h[kv_new, g_new].item())
            base = (kv_old * g + g_old) * head_dim
            perm_flat.extend((base + pi_c[kv_new]).tolist())
            s_flat.append(s_kv[kv_new])
    perm_t = torch.tensor(perm_flat, device=device, dtype=torch.long)
    inv_s = 1.0 / torch.cat(s_flat, dim=0)
    return perm_t, inv_s


@torch.no_grad()
def compute_snr_wreath_monomial_gqa_gauge(
    wq: torch.Tensor,
    wv: torch.Tensor,
    wgate: torch.Tensor,
    wo: torch.Tensor,
    mu_o: torch.Tensor,
    var_o: torch.Tensor,
    *,
    x_o_rms: Optional[torch.Tensor] = None,
    n_head: int = 32,
    n_head_kv: int = 2,
    head_dim: int = 128,
    subblock_size: int = 32,
    s_min: float = OMEGA_GAUGE_S_MIN,
    s_max: float = OMEGA_GAUGE_S_MAX,
    gamma: float = 0.25,
    eps: float = 1e-8,
    allow_kv_swap: bool = False,
) -> Dict[str, torch.Tensor]:
    """Compute exact `G_stock^eco` SNR-Subblock32 Wreath-Monomial gauge `(D_128 rtimes S_128) x S_16`.

    Sorts intra-head permutation `pi_c[kv]` (shared across each KV group's `G` Q-heads) by
    per-KV-group DC-Sink SNR `mean_g(mu^2 / (var + eps_eff))` descending, packing scattered
    attention-sink dims into GGML sub-block `0` (`cols 0..31`) of EVERY 128-dim head.

    Returns dict compatible with `apply_wreath_monomial_gqa_gauge` & `transform_ho_under_wreath_gauge`:
      - `pi_kv`: `[n_head_kv]`
      - `pi_h`: `[n_head_kv, G]`
      - `pi_c`: `[n_head_kv, head_dim]`
      - `s_kv`: `[n_head_kv, head_dim]` (indexed by `(kv_new, j_new)`)
      - `snr_kv`: `[n_head_kv, head_dim]` (sorted per-KV-group DC-Sink SNR)
      - `subblock_sink_mask`: `[d_o]` bool (`True` on `cols 0..sb-1` of every head in post-gauge basis)
    """
    dev = wo.device
    g = n_head // n_head_kv
    d_o = n_head * head_dim
    assert wv.shape[0] == n_head_kv * head_dim
    assert wq.shape[0] == d_o and wgate.shape[0] == d_o and wo.shape[1] == d_o
    assert int(mu_o.numel()) == d_o and int(var_o.numel()) == d_o

    mu_3d = mu_o.to(device=dev, dtype=torch.float32).reshape(n_head_kv, g, head_dim)
    var_3d = var_o.to(device=dev, dtype=torch.float32).clamp_min(0.0).reshape(n_head_kv, g, head_dim)
    if x_o_rms is not None:
        xo = x_o_rms.to(device=dev, dtype=torch.float32).reshape(n_head_kv, g, head_dim)
    else:
        xo = (mu_3d.square() + var_3d).clamp_min(1e-12).sqrt()

    # Per-KV-group variance floor prevents a single roundoff-zero Q-head from dominating .mean(dim=1)
    var_snr_3d = var_3d.clone()
    for kv_i in range(n_head_kv):
        v_kv = var_3d[kv_i]
        pos_v = v_kv[v_kv > 0.0]
        med_pos_var = float(pos_v.median().item()) if int(pos_v.numel()) > 0 else 0.0
        var_snr_3d[kv_i] = torch.clamp_min(v_kv, max(1e-4 * med_pos_var, 1e-10))

    # Scale-invariant eps so trace-normalized Hessians (tr=1) and unnormalized Hessians produce identical SNR order
    mean_h = max(float((mu_3d.square() + var_3d).mean().item()), 1e-30)
    eps_eff = float(eps) * mean_h
    snr_kv = (mu_3d.square() / (var_snr_3d + eps_eff)).mean(dim=1)  # (n_head_kv, head_dim)

    a_kv = xo.square().mean(dim=1).sqrt()  # (n_head_kv, head_dim)
    wo_4d = wo.float().reshape(wo.shape[0], n_head_kv, g, head_dim)
    wo_rms_kv = wo_4d.square().mean(dim=(0, 2)).sqrt()  # (n_head_kv, head_dim)
    wv_rms = wv.float().square().mean(dim=1).sqrt().reshape(n_head_kv, head_dim)

    ratio = (a_kv.clamp_min(1e-6) / wo_rms_kv.clamp_min(1e-6)).pow(float(gamma))
    med = ratio.median().clamp_min(1e-6)
    s_kv = (ratio / med).clamp(float(s_min), float(s_max))
    s_kv = torch.where(wv_rms > 1e-12, s_kv, torch.ones_like(s_kv))

    if allow_kv_swap and n_head_kv > 1:
        kv_score = wo_4d.square().mean(dim=(0, 2, 3))
        pi_kv = torch.argsort(kv_score, descending=True)
    else:
        pi_kv = torch.arange(n_head_kv, device=dev, dtype=torch.long)

    pi_h = torch.empty((n_head_kv, g), device=dev, dtype=torch.long)
    pi_c = torch.empty((n_head_kv, head_dim), device=dev, dtype=torch.long)
    s_kv_new = torch.empty((n_head_kv, head_dim), device=dev, dtype=torch.float32)
    snr_kv_new = torch.empty((n_head_kv, head_dim), device=dev, dtype=torch.float32)

    for kv_new in range(n_head_kv):
        kv_old = int(pi_kv[kv_new].item())
        head_energy = (wo_4d[:, kv_old].square().mean(dim=(0, 2)) * xo[kv_old].square().mean(dim=1)).sqrt()
        pi_h[kv_new] = torch.argsort(head_energy, descending=True)
        pc = torch.argsort(snr_kv[kv_old], descending=True, stable=True)
        pi_c[kv_new] = pc
        s_kv_new[kv_new] = s_kv[kv_old][pc]
        snr_kv_new[kv_new] = snr_kv[kv_old][pc]

    sb_w = int(subblock_size) if int(subblock_size) < head_dim else max(1, head_dim // 4)
    sb_mask = torch.zeros((n_head, head_dim), device=dev, dtype=torch.bool)
    sb_mask[:, :sb_w] = True
    subblock_sink_mask = sb_mask.reshape(d_o)

    return {
        "pi_kv": pi_kv,
        "pi_h": pi_h,
        "pi_c": pi_c,
        "s_kv": s_kv_new,
        "snr_kv": snr_kv_new,
        "subblock_sink_mask": subblock_sink_mask,
    }


@torch.no_grad()
def select_best_wreath_gauge_and_wo(
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wgate: torch.Tensor,
    wo: torch.Tensor,
    H_o: torch.Tensor,
    mu_o: torch.Tensor,
    Sigma_o: torch.Tensor,
    pre_o_val: Sequence[torch.Tensor] | torch.Tensor,
    guard_doms: Sequence[int],
    qtype_id: int,
    *,
    post_attn_norm: Optional[torch.Tensor] = None,
    post_norm_eps: float = 1e-8,
    n_head: int = 32,
    n_head_kv: int = 2,
    head_dim: int = 128,
    subblock_size: int = 32,
    s_min: float = OMEGA_GAUGE_S_MIN,
    s_max: float = OMEGA_GAUGE_S_MAX,
    gamma: float = 0.25,
    eps: float = 1e-8,
    allow_kv_swap: bool = False,
    damp_frac: float = 0.01,
    shrinkage_eta: float = 0.0,
    cdq_passes: int = 2,
    subblock_ldlq: bool = True,
    row_chunk: int = 32_768,
    domain_tol: float = 1.02,
    p999_tol: float = 1.03,
    l_max_tol: float = 1.15,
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
    """Compare default `wo_rms * s_kv` Wreath gauge vs SNR-Subblock32 Wreath gauge on 5-domain guard.

    Pass `shrinkage_eta=0.0` when `H_o` is already LW-shrunk (as in `compile_nagi_v3_omega`),
    or `shrinkage_eta=OMEGA_LW_ETA` when `H_o` is raw unshrunk.

    Returns the strictly winning `(gauge, wq_wm, wk_wm, wv_wm, wg_wm, wo_wm, raw_wo, q_wo, diag)`.
    Guaranteed monotone non-regression via `should_accept_omega`!
    """
    dev = wo.device
    if isinstance(pre_o_val, torch.Tensor):
        if pre_o_val.ndim == 3:
            seqs_val = [pre_o_val[i].to(device=dev) for i in range(int(pre_o_val.shape[0]))]
        elif pre_o_val.ndim == 2 and len(guard_doms) == 1:
            seqs_val = [pre_o_val.to(device=dev)]
        else:
            raise ValueError(
                f"Tensor pre_o_val must be 3D [N_seq, T, d_o] matching len(guard_doms)={len(guard_doms)}, "
                f"got shape {tuple(pre_o_val.shape)}"
            )
    else:
        seqs_val = [t.to(device=dev) for t in pre_o_val]
    if len(seqs_val) != len(guard_doms) or not seqs_val:
        raise ValueError(f"pre_o_val len ({len(seqs_val)}) must match non-empty guard_doms len ({len(guard_doms)})")

    bsz = BLOCK_SPECS_ALL[int(qtype_id)][0]
    x_o_rms = H_o.diagonal().clamp_min(1e-12).sqrt()
    var_o = Sigma_o.diagonal().clamp_min(0.0)

    wo_ref = wo.float()
    y_ref: List[torch.Tensor] = []
    for po in seqs_val:
        y = F.linear(po.float(), wo_ref)
        if post_attn_norm is not None:
            y = _rms_norm(y, post_attn_norm, post_norm_eps)
        y_ref.append(y)

    def _eval_candidate(
        gauge: Dict[str, torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        np.ndarray,
        torch.Tensor,
        Dict[str, Any],
    ]:
        wq_c, wk_c, wv_c, wg_c, wo_c = apply_wreath_monomial_gqa_gauge(
            wq, wk, wv, wgate, wo, gauge,
            n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
        )
        H_o_c = transform_ho_under_wreath_gauge(
            H_o, gauge, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
        )
        pc_c = prepare_ldlq_cholesky(H_o_c, bsz=bsz, damp_frac=damp_frac, shrinkage_eta=shrinkage_eta)
        raw_c, q_c = _quantize_matrix_omega(
            wo_c,
            H_o_c,
            int(qtype_id),
            damp_frac=damp_frac,
            shrinkage_eta=shrinkage_eta,
            cdq_passes=cdq_passes,
            subblock_ldlq=subblock_ldlq,
            precomp=pc_c,
            row_chunk=row_chunk,
        )
        perm_t, inv_s = _wreath_perm_and_inv_s(
            gauge, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim, device=dev,
        )
        q_cf = q_c.float()
        y_c_list: List[torch.Tensor] = []
        for po in seqs_val:
            po_g = po.float().index_select(-1, perm_t) * inv_s
            y_c = F.linear(po_g, q_cf)
            if post_attn_norm is not None:
                y_c = _rms_norm(y_c, post_attn_norm, post_norm_eps)
            y_c_list.append(y_c)
        metrics_c = eval_five_domain_guard(y_c_list, y_ref, guard_doms, n_domains=n_domains)
        return wq_c, wk_c, wv_c, wg_c, wo_c, raw_c, q_c, metrics_c

    gauge_std = compute_wreath_monomial_gqa_gauge(
        wq, wv, wgate, wo, x_o_rms,
        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
        s_min=s_min, s_max=s_max, gamma=gamma, allow_kv_swap=allow_kv_swap,
    )
    wq_std, wk_std, wv_std, wg_std, wo_std, raw_std, q_std, m_std = _eval_candidate(gauge_std)

    gauge_snr = compute_snr_wreath_monomial_gqa_gauge(
        wq, wv, wgate, wo, mu_o, var_o,
        x_o_rms=x_o_rms,
        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
        subblock_size=subblock_size,
        s_min=s_min, s_max=s_max, gamma=gamma, eps=eps, allow_kv_swap=allow_kv_swap,
    )
    wq_snr, wk_snr, wv_snr, wg_snr, wo_snr, raw_snr, q_snr, m_snr = _eval_candidate(gauge_snr)

    acc_snr, why_snr = should_accept_omega(
        m_snr, m_std, domain_tol=domain_tol, l_max_tol=l_max_tol, p999_tol=p999_tol,
    )
    ov_ratio = float(m_snr["overall_mse"]) / max(float(m_std["overall_mse"]), 1e-18)
    diag: Dict[str, Any] = {
        "selected": "snr_subblock32" if acc_snr else "default_wo_rms",
        "accepted_snr": bool(acc_snr),
        "reason": str(why_snr),
        "overall_mse_ratio": round(ov_ratio, 6),
        "std_overall_mse": round(float(m_std["overall_mse"]), 8),
        "snr_overall_mse": round(float(m_snr["overall_mse"]), 8),
        "std_metrics": m_std,
        "snr_metrics": m_snr,
    }

    if acc_snr:
        return gauge_snr, wq_snr, wk_snr, wv_snr, wg_snr, wo_snr, raw_snr, q_snr, diag
    return gauge_std, wq_std, wk_std, wv_std, wg_std, wo_std, raw_std, q_std, diag


# ---------------------------------------------------------------------------
# 3. Stock `S_{d_ff}` Sink-Isolated 256-Col Block-Schur LDLQ+CDQ (`Q3c`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def quantize_ffn_down_q3c_stock(
    W_bf: torch.Tensor,
    H_ff: Optional[torch.Tensor],
    mu_ff: torch.Tensor,
    Sigma_ff: torch.Tensor,
    qtype_id: int,
    *,
    sink_block_size: int = 256,
    shrinkage_eta: float = OMEGA_LW_ETA,
    damp_frac: float = 0.01,
    cdq_passes: int = 2,
    subblock_ldlq: bool = True,
    row_chunk: int = 32_768,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, np.ndarray, torch.Tensor]:
    """100% stock `S_{d_ff}` Sink-Isolated 256-Col Block-Schur LDLQ+CDQ (`Q3c`) on `ffn_down`.

    1. Permutes top-`sink_block_size` (256) highest-SNR channels into superblock `0` (`perm_q3c`).
       Caller co-permutes `ffn_gate` and `ffn_up` rows identically (`G_stock^eco`, `P_res = I`).
    2. Quantizes remaining `d_ff - 256` columns under LW-shrunk Centered `Sigma_RR` (FP64 Cholesky LDLQ+CDQ).
    3. Absorbs exact Block-Schur residual target `W_sink_star = W_sink - Delta_R @ H_RS @ H_SS_reg^-1`
       and quantizes superblock `0` under `H_SS` back into the exact same stock GGML `qtype_id`.
    4. Interleaves `raw_full[i] = concat(raw_sink[i], raw_rest[i])` row-by-row matching `W_perm = [W_sink, W_rest]`.

    Returns `(perm_q3c, raw_full, Q_perm)` where `dequantize_blocks_torch(raw_full, qtype_id).reshape(d_out, d_ff)`
    matches `Q_perm` to exact `0.00000` and `raw_full.size == d_out * (d_ff // bsz) * bbytes`.
    """
    dev = W_bf.device
    d_out, d_ff = int(W_bf.shape[0]), int(W_bf.shape[1])
    qid = int(qtype_id)
    if qid not in BLOCK_SPECS_ALL:
        raise ValueError(f"Unsupported qtype_id={qid}")
    bsz, bbytes = BLOCK_SPECS_ALL[qid]
    k_sink = int(sink_block_size)
    if bsz != 256:
        raise ValueError(f"Q3c requires QK_K=256 superblock qtype, got bsz={bsz} for qtype_id={qid}")
    if k_sink <= 0 or k_sink % bsz != 0:
        raise ValueError(f"sink_block_size must be a positive multiple of {bsz}, got {k_sink}")
    if d_ff % bsz != 0 or d_ff <= k_sink:
        raise ValueError(f"d_ff={d_ff} must be divisible by {bsz} and strictly > sink_block_size={k_sink}")

    mu_f = mu_ff.to(device=dev, dtype=torch.float32)
    sig_f = 0.5 * (Sigma_ff.to(device=dev, dtype=torch.float32) + Sigma_ff.to(device=dev, dtype=torch.float32).T)
    if H_ff is not None:
        H_f = 0.5 * (H_ff.to(device=dev, dtype=torch.float32) + H_ff.to(device=dev, dtype=torch.float32).T)
    else:
        H_f = sig_f + torch.outer(mu_f, mu_f)
        H_f = 0.5 * (H_f + H_f.T)

    # Top-256 highest-SNR channels -> superblock 0 (scale-invariant eps_eff!)
    var_diag = sig_f.diagonal().clamp_min(0.0)
    mean_h = max(float((mu_f.square() + var_diag).mean().item()), 1e-30)
    eps_eff = float(eps) * mean_h
    snr = mu_f.square() / (var_diag + eps_eff)
    order_snr = torch.argsort(snr, descending=True, stable=True)
    sink_idx = order_snr[:k_sink]
    rest_idx = order_snr[k_sink:]
    perm_q3c = torch.cat([sink_idx, rest_idx], dim=0)
    d_rest = int(rest_idx.numel())

    W_sink_bf = W_bf.index_select(1, sink_idx).contiguous()
    W_rest_bf = W_bf.index_select(1, rest_idx).contiguous()
    sig_rr = sig_f.index_select(0, rest_idx).index_select(1, rest_idx)
    H_ss = H_f.index_select(0, sink_idx).index_select(1, sink_idx)
    H_rs = H_f.index_select(0, rest_idx).index_select(1, sink_idx)
    del sig_f, H_f

    # Step 1: Quantize remaining d_ff - 256 cols under Centered Sigma_RR (LW-shrunk FP64 Cholesky LDLQ + CDQ)
    pc_sig_rr = prepare_ldlq_cholesky(
        sig_rr, bsz=bsz, damp_frac=damp_frac, use_block_order=True, shrinkage_eta=shrinkage_eta
    )
    raw_rest, Q_rest = quantize_tensor_ldlq_ggml(
        W_rest_bf,
        sig_rr,
        qid,
        damp_frac=damp_frac,
        use_block_order=True,
        row_chunk=row_chunk,
        subblock_ldlq=subblock_ldlq,
        precomp=pc_sig_rr,
        shrinkage_eta=0.0,
    )
    if cdq_passes > 0 and qid in CDQUANT_SUPPORTED_QTYPES:
        raw_rest, Q_rest = cdquant_refine_ggml(
            W_rest_bf,
            Q_rest,
            raw_rest,
            sig_rr,
            None,
            qid,
            n_passes=cdq_passes,
            alpha_asym=0.0,
            damp_frac=damp_frac,
            row_chunk=row_chunk,
            shrinkage_eta=shrinkage_eta,
        )
    del pc_sig_rr, sig_rr

    # Step 2: Exact FP64 Block-Schur residual target W_sink^* = W_sink - Delta_R @ H_RS @ H_SS_reg^-1
    with _strict_fp32_matmul():
        H_ss_64 = 0.5 * (H_ss.to(torch.float64) + H_ss.to(torch.float64).T)
        H_rs_64 = H_rs.to(torch.float64)
        tr_ss = float(H_ss_64.diagonal().clamp_min(0.0).mean().item())
        lam_base = max(float(damp_frac) * max(tr_ss, 1e-12), 1e-10)
        eye_s = torch.eye(k_sink, device=dev, dtype=torch.float64)
        schur_proj_rs: Optional[torch.Tensor] = None
        for mult in (1.0, 2.0, 5.0, 15.0, 50.0):
            try:
                H_ss_reg = H_ss_64 + (lam_base * mult) * eye_s
                L_ss = torch.linalg.cholesky(H_ss_reg)
                sol = torch.cholesky_solve(H_rs_64.T, L_ss)  # [k_sink, d_rest]
                if bool(torch.isfinite(sol).all().item()):
                    schur_proj_rs = sol.T.float()  # [d_rest, k_sink]
                    break
            except RuntimeError:
                continue
        if schur_proj_rs is None:
            H_ss_reg = H_ss_64 + max(lam_base * 100.0, 1e-6) * eye_s
            schur_proj_rs = (torch.linalg.pinv(H_ss_reg) @ H_rs_64.T).T.float()

        delta_rest = Q_rest.float() - W_rest_bf.float()  # [d_out, d_rest]
        W_sink_star = (W_sink_bf.float() - (delta_rest @ schur_proj_rs)).contiguous()
        del delta_rest, schur_proj_rs

    # Step 3: Quantize superblock 0 under H_SS back to the EXACT same GGML qtype
    pc_H_ss = prepare_ldlq_cholesky(
        H_ss, bsz=bsz, damp_frac=damp_frac, use_block_order=False, shrinkage_eta=shrinkage_eta
    )
    raw_sink, Q_sink = quantize_tensor_ldlq_ggml(
        W_sink_star,
        H_ss,
        qid,
        damp_frac=damp_frac,
        use_block_order=False,
        row_chunk=row_chunk,
        subblock_ldlq=subblock_ldlq,
        precomp=pc_H_ss,
        shrinkage_eta=0.0,
    )
    if cdq_passes > 0 and qid in CDQUANT_SUPPORTED_QTYPES:
        raw_sink, Q_sink = cdquant_refine_ggml(
            W_sink_star,
            Q_sink,
            raw_sink,
            H_ss,
            None,
            qid,
            n_passes=cdq_passes,
            alpha_asym=0.0,
            damp_frac=damp_frac,
            row_chunk=row_chunk,
            shrinkage_eta=shrinkage_eta,
        )
    del pc_H_ss, H_ss, H_rs, W_sink_star

    # Step 4: Exact row-by-row byte interleaving: raw_full[i] = concat(raw_sink[i], raw_rest[i])
    row_bytes_s = (k_sink // bsz) * bbytes
    row_bytes_r = (d_rest // bsz) * bbytes
    expected_full_bytes = d_out * (d_ff // bsz) * bbytes
    raw_sink_u8 = np.ascontiguousarray(raw_sink, dtype=np.uint8)
    raw_rest_u8 = np.ascontiguousarray(raw_rest, dtype=np.uint8)
    assert raw_sink_u8.size == d_out * row_bytes_s, f"raw_sink size {raw_sink_u8.size} != {d_out * row_bytes_s}"
    assert raw_rest_u8.size == d_out * row_bytes_r, f"raw_rest size {raw_rest_u8.size} != {d_out * row_bytes_r}"

    raw_full = np.ascontiguousarray(
        np.concatenate(
            [raw_sink_u8.reshape(d_out, row_bytes_s), raw_rest_u8.reshape(d_out, row_bytes_r)],
            axis=1,
        )
    ).reshape(-1)
    assert raw_full.size == expected_full_bytes, f"raw_full size {raw_full.size} != {expected_full_bytes}"

    # Verify bit-exact row-byte interleaving against dequantize_blocks_torch
    Q_cat = torch.cat([Q_sink.float(), Q_rest.float()], dim=1).contiguous()
    Q_perm = dequantize_blocks_torch(raw_full, qid, device=dev, out_dtype=torch.float32).reshape(d_out, d_ff)
    max_interleave_diff = float((Q_perm - Q_cat).abs().max().item())
    assert max_interleave_diff <= 1e-5, (
        f"Row-byte interleaving mismatch: max(|dequant(raw_full) - [Q_sink, Q_rest]|)={max_interleave_diff}"
    )
    del Q_cat
    return perm_q3c, raw_full, Q_perm
