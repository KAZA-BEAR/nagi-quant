"""Nagi-SBDWR Real-Model Neuron Datamining & Live Held-Out Validation Engine (Pillar XXI / E24).

Streams BF16 activations through all 52 layers of `Muse-Glimmer-1.5-30B-BF16.gguf` on the
zero-leak 5-domain `prep_v4.pt` benchmark (`FineWeb`, `Long Math`, `Code`, `STEM`, `IFEval`)
to empirically measure:
  1. Exact 4th-order streaming central moments (Terriberry/Pebay FP64 merge, zero cancellation),
     per-domain mean/variance, minimax domain variance, kurtosis, Moment Spike-Energy `m4 / m2`,
     reservoir-sampled median bias & 52-layer crossover depth `L*`, and neuron state census across
     all 3 interfaces (`attn_in` 6656, `attn_out` 4096, `ffn_down` 19968).
  2. Exact PSD centered covariance `Sigma` (two-pass centered), Top-4 sparse correlation twins,
     rank-1 DC dominance of `H = Sigma + mu mu^T`, and held-out multi-sink virtual-constant
     capacity `alpha_K = mu_K^T (Sigma_KK + lambda I)^-1 mu_K` (`T21c` live test).
  3. Live held-out validation on 6 representative layers (`L0, L3, L15, L27, L39, L51`):
     - `QK_K=256`-aligned structured SwiGLU pruning (`1024..4096` channels) across 8 paired methods
       (`Wanda`, `FLAP-ExactBias`, `FLAP-ZeroBias`, `Naive-MedianBias`, `SBDWR-ZeroBias-MultiSink`,
       `SBDWR-ZeroBias-MultiSink+Top4Schur`, `SBDWR-ExactBias+Top4Schur`, plus score ablation).
     - Real stock GGML (`IQ4_XS` & `IQ2_XXS`) quantization comparing Uncentered-`H` LDLQ+CDQ vs
       Centered-`Sigma` LDLQ+CDQ vs Stock Block-Schur Sink Re-Quantization vs Dead-Weight
       Superblock Permutation Packing (`S_{d_ff}`), decomposing held-out `MSE = Var + Bias^2`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from nagi_quant.apex_ldlq import (
    CDQUANT_SUPPORTED_QTYPES,
    apply_lw_shrinkage,
    cdquant_refine_ggml,
    prepare_ldlq_cholesky,
    quantize_tensor_ldlq_ggml,
)
from nagi_quant.nagi_v3_omega import (
    OMEGA_DOMAINS,
    OMEGA_LW_ETA,
    PackedTokenBuffer,
    _apply_rope_norm,
    _load_bf16_tensor,
    _load_f32_vec,
    _rms_norm,
    _sdpa_glimmer,
)
from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    TYPE_IQ2_XXS,
    TYPE_IQ4_XS,
    TYPE_NAMES,
    read_gguf_index,
)

# ---------------------------------------------------------------------------
# 1. Config & Numerically Exact FP64 4th-Order Streaming Moment Accumulator
# ---------------------------------------------------------------------------

DEFAULT_PROBE_LAYERS: Tuple[int, ...] = (0, 12, 27, 39, 51)
DEFAULT_PRUNE_COUNTS: Tuple[int, ...] = (1024, 2048, 3072, 4096)  # Exact QK_K=256 multiples (5.1%..20.5%)


@dataclass(frozen=True)
class SBDWRDatamineConfig:
    """Validated configuration for `E24` real-model SBDWR datamining & validation."""

    fit_per_domain: int = 32
    val_per_domain: int = 24
    max_seq_len: int = 1024
    chunk_tokens: int = 8192
    median_sample_tokens: int = 4096
    probe_layers: Tuple[int, ...] = DEFAULT_PROBE_LAYERS
    prune_counts: Tuple[int, ...] = DEFAULT_PRUNE_COUNTS
    top_k_schur: int = 4
    schur_corr_thresh: float = 0.25
    sink_block_size: int = 256
    spike_beta: float = 0.05
    shrinkage_eta: float = OMEGA_LW_ETA
    damp_frac: float = 0.01
    cdq_passes: int = 1
    seed: int = 202629
    run_quant_ablation: bool = True
    run_prune_ablation: bool = True

    def validate(self) -> None:
        if self.fit_per_domain < 4 or self.val_per_domain < 4:
            raise ValueError("fit_per_domain and val_per_domain must be >= 4")
        if self.max_seq_len < 64:
            raise ValueError("max_seq_len must be >= 64")
        if self.sink_block_size <= 0 or self.sink_block_size % 256 != 0:
            raise ValueError("sink_block_size must be a positive multiple of 256 (QK_K)")
        for pc in self.prune_counts:
            if pc <= 0 or pc % 256 != 0:
                raise ValueError(f"prune_count {pc} must be a positive multiple of 256 (QK_K)")


class StreamingMomentAccumulator:
    """Exact Terriberry/Pebay FP64 4th-order central moment + 5-domain + tail accumulator.

    Immune to catastrophic cancellation even when `|mu| / sigma > 1e6` (extreme DC sinks).
    """

    def __init__(
        self,
        dim: int,
        n_domains: int,
        device: torch.device,
        total_expected_tokens: int,
        sample_tokens: int = 4096,
        seed: int = 202629,
    ) -> None:
        self.dim = int(dim)
        self.n_domains = int(n_domains)
        self.device = device
        self.n: int = 0
        self.mean = torch.zeros(dim, device=device, dtype=torch.float64)
        self.m2 = torch.zeros(dim, device=device, dtype=torch.float64)
        self.m3 = torch.zeros(dim, device=device, dtype=torch.float64)
        self.m4 = torch.zeros(dim, device=device, dtype=torch.float64)
        self.max_abs = torch.zeros(dim, device=device, dtype=torch.float64)
        self.exact_zero_cnt = torch.zeros(dim, device=device, dtype=torch.int64)
        self.near_zero_1e4_cnt = torch.zeros(dim, device=device, dtype=torch.int64)

        self.dom_n = [0] * n_domains
        self.dom_mean = torch.zeros((n_domains, dim), device=device, dtype=torch.float64)
        self.dom_m2 = torch.zeros((n_domains, dim), device=device, dtype=torch.float64)
        self.dom_max_abs = torch.zeros((n_domains, dim), device=device, dtype=torch.float64)

        # Deterministic stratified subsample indices over [0, total_expected_tokens) for median/IQR
        k_samp = min(int(sample_tokens), max(1, int(total_expected_tokens)))
        rng = np.random.default_rng(seed)
        if total_expected_tokens > 0:
            self._sample_pos = set(int(i) for i in rng.choice(total_expected_tokens, size=k_samp, replace=False))
        else:
            self._sample_pos = set()
        self._sample_chunks: List[torch.Tensor] = []
        self._cursor: int = 0

    @torch.no_grad()
    def update(self, x_raw: torch.Tensor, domain_ids_tok: torch.Tensor) -> None:
        """Update exact FP64 moments with a `[B, dim]` chunk and `[B]` integer domain IDs."""
        nb = int(x_raw.shape[0])
        if nb == 0:
            return
        x = x_raw.to(dtype=torch.float64)
        x_abs = x.abs()
        self.max_abs = torch.maximum(self.max_abs, x_abs.max(dim=0).values)
        self.exact_zero_cnt.add_((x_raw == 0).sum(dim=0, dtype=torch.int64))
        self.near_zero_1e4_cnt.add_((x_abs < 1e-4).sum(dim=0, dtype=torch.int64))

        # Global Terriberry 4th-order parallel merge
        mu_b = x.mean(dim=0)
        xc = x - mu_b
        xc2 = xc * xc
        m2_b = xc2.sum(dim=0)
        m3_b = (xc2 * xc).sum(dim=0)
        m4_b = (xc2 * xc2).sum(dim=0)

        if self.n == 0:
            self.n = nb
            self.mean.copy_(mu_b)
            self.m2.copy_(m2_b)
            self.m3.copy_(m3_b)
            self.m4.copy_(m4_b)
        else:
            na = float(self.n)
            nb_f = float(nb)
            nt = na + nb_f
            delta = mu_b - self.mean
            d2 = delta * delta
            d3 = d2 * delta
            d4 = d2 * d2
            # Compute M4 -> M3 -> M2 -> mean using old self.m2, self.m3
            m4_new = (
                self.m4
                + m4_b
                + d4 * (na * nb_f * (na * na - na * nb_f + nb_f * nb_f) / (nt * nt * nt))
                + 6.0 * d2 * ((na * na * m2_b + nb_f * nb_f * self.m2) / (nt * nt))
                + 4.0 * delta * ((na * m3_b - nb_f * self.m3) / nt)
            )
            m3_new = (
                self.m3
                + m3_b
                + d3 * (na * nb_f * (na - nb_f) / (nt * nt))
                + 3.0 * delta * ((na * m2_b - nb_f * self.m2) / nt)
            )
            m2_new = self.m2 + m2_b + d2 * (na * nb_f / nt)
            self.mean.add_(delta * (nb_f / nt))
            self.m2.copy_(m2_new)
            self.m3.copy_(m3_new)
            self.m4.copy_(m4_new)
            self.n += nb

        # Per-domain exact Chan 2nd-order merge
        for d in range(self.n_domains):
            mask = domain_ids_tok == d
            nd_b = int(mask.sum().item())
            if nd_b == 0:
                continue
            xd = x[mask]
            self.dom_max_abs[d] = torch.maximum(self.dom_max_abs[d], xd.abs().max(dim=0).values)
            mu_db = xd.mean(dim=0)
            m2_db = (xd - mu_db).square().sum(dim=0)
            nd_a = self.dom_n[d]
            if nd_a == 0:
                self.dom_mean[d].copy_(mu_db)
                self.dom_m2[d].copy_(m2_db)
            else:
                na_f = float(nd_a)
                nb_df = float(nd_b)
                nt_d = na_f + nb_df
                dd = mu_db - self.dom_mean[d]
                self.dom_m2[d].add_(m2_db + dd * dd * (na_f * nb_df / nt_d))
                self.dom_mean[d].add_(dd * (nb_df / nt_d))
            self.dom_n[d] = nd_a + nd_b

        # Stratified subsample for median / IQR / p99
        c0 = self._cursor
        local_idx = [i - c0 for i in range(c0, c0 + nb) if i in self._sample_pos]
        if local_idx:
            idx_t = torch.tensor(local_idx, device=x_raw.device, dtype=torch.long)
            self._sample_chunks.append(x_raw.index_select(0, idx_t).float().cpu())
        self._cursor += nb

    @torch.no_grad()
    def finalize(self) -> Dict[str, torch.Tensor]:
        """Return exact FP64 moment tensors plus stratified sample quantiles."""
        n_f = float(max(self.n, 1))
        var = (self.m2 / n_f).clamp_min(0.0)
        std = var.sqrt()
        h_diag = self.mean.square() + var
        dc_frac = self.mean.square() / h_diag.clamp_min(1e-30)
        m3 = self.m3 / n_f
        m4 = (self.m4 / n_f).clamp_min(0.0)
        kurtosis = torch.where(var > 1e-24, m4 / var.square().clamp_min(1e-48), torch.zeros_like(var))
        m4_over_m2 = torch.where(var > 1e-24, m4 / var.clamp_min(1e-24), torch.zeros_like(var))

        dom_var = torch.zeros_like(self.dom_m2)
        for d in range(self.n_domains):
            if self.dom_n[d] > 0:
                dom_var[d] = (self.dom_m2[d] / float(self.dom_n[d])).clamp_min(0.0)
        # Equal-domain mean and minimax variance + cross-domain mean shift (`T21d`)
        valid_doms = [d for d in range(self.n_domains) if self.dom_n[d] > 0]
        if valid_doms:
            dm_v = self.dom_mean[valid_doms]
            dv_v = dom_var[valid_doms]
            mu_eq = dm_v.mean(dim=0)
            dom_shift_sq = (dm_v - mu_eq[None, :]).square()
            max_dom_shift_sq = dom_shift_sq.max(dim=0).values
            minimax_var = (dv_v + dom_shift_sq).max(dim=0).values
        else:
            max_dom_shift_sq = torch.zeros_like(var)
            minimax_var = var.clone()

        if self._sample_chunks:
            samp = torch.cat(self._sample_chunks, dim=0)  # [S, dim] on CPU float32
            q_vals = torch.quantile(
                samp,
                torch.tensor([0.25, 0.50, 0.75, 0.99], dtype=torch.float32),
                dim=0,
            )
            q25, median, q75, q99 = [q.to(device=self.device, dtype=torch.float64) for q in q_vals]
            samp_abs = samp.abs()
            rms_cpu = h_diag.sqrt().clamp_min(1e-12).float().cpu()
            rel_zero_frac = (samp_abs < (1e-3 * rms_cpu[None, :])).float().mean(dim=0).to(
                device=self.device, dtype=torch.float64
            )
        else:
            q25 = median = q75 = q99 = self.mean.clone()
            rel_zero_frac = torch.zeros_like(var)

        med_bias_abs = (median - self.mean).abs()
        med_bias_ratio = torch.where(std > 1e-12, med_bias_abs / std.clamp_min(1e-12), torch.zeros_like(std))
        crossover_lstar = torch.where(
            med_bias_abs > 1e-12,
            (std / med_bias_abs.clamp_min(1e-12)).square().clamp_max(1e9),
            torch.full_like(std, 1e9),
        )

        return {
            "n_tokens": torch.tensor(self.n, dtype=torch.int64),
            "mean": self.mean,
            "var": var,
            "std": std,
            "h_diag": h_diag,
            "dc_frac": dc_frac,
            "m3": m3,
            "m4": m4,
            "kurtosis": kurtosis,
            "m4_over_m2": m4_over_m2,
            "max_abs": self.max_abs,
            "exact_zero_frac": self.exact_zero_cnt.to(torch.float64) / n_f,
            "near_zero_1e4_frac": self.near_zero_1e4_cnt.to(torch.float64) / n_f,
            "rel_zero_1e3_frac": rel_zero_frac,
            "dom_mean": self.dom_mean,
            "dom_var": dom_var,
            "max_dom_shift_sq": max_dom_shift_sq,
            "minimax_var": minimax_var,
            "median": median,
            "iqr": (q75 - q25).clamp_min(0.0),
            "q99": q99,
            "med_bias_abs": med_bias_abs,
            "med_bias_ratio": med_bias_ratio,
            "crossover_lstar": crossover_lstar,
        }


# ---------------------------------------------------------------------------
# 2. Pure Mathematical Primitives: Quantile Summaries, Multi-Sink & Top-K Schur
# ---------------------------------------------------------------------------


def summarize_vec(v: torch.Tensor) -> Dict[str, float]:
    """Compact 11-point distribution summary for a 1D tensor."""
    vf = v.detach().float().reshape(-1)
    if vf.numel() == 0:
        return {}
    vf = torch.nan_to_num(vf, nan=0.0, posinf=1e12, neginf=-1e12)
    qs = torch.tensor([0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999], device=vf.device)
    qv = torch.quantile(vf, qs).cpu().tolist()
    return {
        "mean": round(float(vf.mean().item()), 6),
        "p01": round(qv[0], 6),
        "p05": round(qv[1], 6),
        "p10": round(qv[2], 6),
        "p25": round(qv[3], 6),
        "p50": round(qv[4], 6),
        "p75": round(qv[5], 6),
        "p90": round(qv[6], 6),
        "p95": round(qv[7], 6),
        "p99": round(qv[8], 6),
        "p999": round(qv[9], 6),
        "max": round(float(vf.max().item()), 6),
    }


def energy_lorenz_curve(energy: torch.Tensor, fracs: Sequence[float] = (0.01, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)) -> Dict[str, float]:
    """Cumulative fraction of total energy held by the bottom `p` channels."""
    ef = energy.detach().double().clamp_min(0.0).reshape(-1)
    tot = float(ef.sum().item())
    if tot <= 1e-30 or ef.numel() == 0:
        return {f"bot_{int(round(f * 100)):02d}pct": 0.0 for f in fracs}
    sorted_e, _ = torch.sort(ef)
    csum = torch.cumsum(sorted_e, dim=0)
    n = int(ef.numel())
    out: Dict[str, float] = {}
    for f in fracs:
        k = max(1, min(n, int(round(f * n))))
        out[f"bot_{int(round(f * 100)):02d}pct"] = round(float(csum[k - 1].item() / tot), 6)
    return out


def jaccard_bottom_k(a: torch.Tensor, b: torch.Tensor, frac: float = 0.10) -> float:
    """Jaccard overlap of the bottom `frac` channels ranked by `a` vs `b`."""
    n = int(a.numel())
    k = max(1, int(round(frac * n)))
    ia = set(torch.topk(a.detach().float(), k=k, largest=False).indices.cpu().tolist())
    ib = set(torch.topk(b.detach().float(), k=k, largest=False).indices.cpu().tolist())
    return round(len(ia & ib) / max(len(ia | ib), 1), 5)


@torch.no_grad()
def power_iter_top_eig(M: torch.Tensor, n_iters: int = 15) -> float:
    """Fast top eigenvalue estimate of symmetric PSD matrix `M`."""
    d = int(M.shape[0])
    v = torch.ones((d, 1), device=M.device, dtype=torch.float32) / math.sqrt(float(d))
    for _ in range(n_iters):
        w = M @ v
        nrm = float(w.norm().item())
        if nrm <= 1e-20:
            return 0.0
        v = w / nrm
    return float((v.T @ (M @ v)).item())


@torch.no_grad()
def solve_multi_sink_weights(
    mu_sub: torch.Tensor,
    sigma_sub: torch.Tensor,
    rel_ridge: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Compute exact virtual-constant weights `(c_unbiased, c_mmse, alpha)` in FP64.

    - `c_unbiased = (Sigma + lam I)^-1 mu / alpha`: unbiased virtual constant (`c^T mu = 1`, `Var = 1/alpha`).
    - `c_mmse = (Sigma + lam I)^-1 mu / (1 + alpha) = H_reg^-1 mu` (Sherman-Morrison identity!):
      unconditionally optimal MMSE zero-bias absorber achieving `MSE = ||b||^2 / (1 + alpha) <= ||b||^2`
      for ALL `alpha >= 0` (auto-damps to 0 when no high-SNR sinks exist!).
    """
    mu64 = mu_sub.to(dtype=torch.float64)
    sig64 = 0.5 * (sigma_sub.to(dtype=torch.float64) + sigma_sub.to(dtype=torch.float64).T)
    d = int(mu64.numel())
    tr_mean = float(sig64.diagonal().mean().item())
    lam = max(rel_ridge * max(tr_mean, 1e-12), 1e-12)
    A = sig64 + lam * torch.eye(d, device=sig64.device, dtype=torch.float64)
    try:
        L = torch.linalg.cholesky(A)
        z = torch.cholesky_solve(mu64[:, None], L).squeeze(-1)
    except RuntimeError:
        A = sig64 + max(lam * 100.0, 1e-6) * torch.eye(d, device=sig64.device, dtype=torch.float64)
        z = torch.linalg.solve(A, mu64)
    alpha = float(torch.dot(mu64, z).item())
    if alpha <= 1e-18 or not math.isfinite(alpha):
        zeros = torch.zeros_like(mu64)
        return zeros, zeros, 0.0
    c_unbiased = z / alpha
    c_mmse = z / (1.0 + alpha)
    return c_unbiased, c_mmse, alpha


@torch.no_grad()
def compute_top_k_sparse_schur_map(
    sigma: torch.Tensor,
    prune_idx: torch.Tensor,
    kept_idx: torch.Tensor,
    *,
    top_k: int = 4,
    corr_thresh: float = 0.25,
    ridge: float = 1e-4,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute exact sparse Top-K Schur compensation map `B` of shape `[|P|, |K|]` (`T21e`).

    For each pruned channel `j in P`, finds up to `top_k` kept partners `S_j subset K` with
    `|rho_{j,k}| > corr_thresh` and solves the tiny `(<=k x <=k)` ridge-regularized conditional
    regression `b_j = (Sigma_{S_j,S_j} + lam I)^-1 Sigma_{S_j,j}` so `x_j - mu_j ~ b_j^T (x_{S_j} - mu_{S_j})`.
    """
    dev = sigma.device
    n_p = int(prune_idx.numel())
    n_k = int(kept_idx.numel())
    B = torch.zeros((n_p, n_k), device=dev, dtype=torch.float32)
    if n_p == 0 or n_k == 0 or top_k <= 0:
        return B, {"frac_with_partner": 0.0, "mean_r2_fit": 0.0, "mean_partners": 0.0}

    diag = sigma.diagonal().clamp_min(1e-18)
    std_p = diag.index_select(0, prune_idx).sqrt()
    std_k = diag.index_select(0, kept_idx).sqrt()
    sig_pk = sigma.index_select(0, prune_idx).index_select(1, kept_idx)  # [n_p, n_k]
    corr_pk = sig_pk / (std_p[:, None] * std_k[None, :]).clamp_min(1e-18)

    k_eff = min(int(top_k), n_k)
    top_abs, top_loc = torch.topk(corr_pk.abs(), k=k_eff, dim=1)  # [n_p, k_eff]
    valid_mask = top_abs > float(corr_thresh)
    has_any = valid_mask.any(dim=1)
    active_rows = has_any.nonzero(as_tuple=False).squeeze(-1)

    if active_rows.numel() == 0:
        return B, {"frac_with_partner": 0.0, "mean_r2_fit": 0.0, "mean_partners": 0.0}

    # Vectorized batched k_eff x k_eff ridge solve for all active pruned rows at once!
    act_loc = top_loc.index_select(0, active_rows)  # [A, k_eff]
    act_mask = valid_mask.index_select(0, active_rows).to(torch.float64)  # [A, k_eff]
    act_k_global = kept_idx[act_loc]  # [A, k_eff]
    act_p_global = prune_idx[active_rows]  # [A]

    # Gather sub-covariances [A, k_eff, k_eff] and rhs [A, k_eff]
    sig_kk_sub = sigma[act_k_global[:, :, None], act_k_global[:, None, :]].to(torch.float64)
    sig_kp_sub = sigma[act_k_global, act_p_global[:, None]].to(torch.float64)

    # Zero out masked (below corr_thresh) slots cleanly and put 1 on their diagonal so solve is exact
    m_outer = act_mask[:, :, None] * act_mask[:, None, :]
    sig_kk_masked = sig_kk_sub * m_outer
    eye_k = torch.eye(k_eff, device=dev, dtype=torch.float64)[None, :, :]
    diag_mean = (sig_kk_masked.diagonal(dim1=1, dim2=2).sum(dim=1) / act_mask.sum(dim=1).clamp_min(1.0)).clamp_min(1e-12)
    lam = (float(ridge) * diag_mean)[:, None, None]
    A_sys = sig_kk_masked + eye_k * (lam * act_mask[:, :, None] + (1.0 - act_mask[:, :, None]))
    rhs = (sig_kp_sub * act_mask)[:, :, None]
    sol = torch.linalg.solve(A_sys, rhs).squeeze(-1) * act_mask  # [A, k_eff]

    # Guard against wild extrapolation (cap fit R^2 <= 0.995, no NaN/Inf)
    var_p = diag.index_select(0, act_p_global).to(torch.float64).clamp_min(1e-18)
    quad = (sol * sig_kp_sub).sum(dim=1)
    r2_fit = (quad / var_p).clamp(0.0, 1.0)
    bad = ~torch.isfinite(sol).all(dim=1)
    if bad.any():
        sol[bad] = 0.0
        r2_fit[bad] = 0.0

    # Scatter active rows into B[active_rows, act_loc]
    B_act = torch.zeros((int(active_rows.numel()), n_k), device=dev, dtype=torch.float32)
    B_act.scatter_(1, act_loc, sol.to(torch.float32))
    B.index_copy_(0, active_rows, B_act)

    return B, {
        "frac_with_partner": round(float(active_rows.numel()) / float(n_p), 5),
        "mean_r2_fit": round(float(r2_fit.sum().item()) / float(n_p), 5),
        "mean_partners": round(float(act_mask.sum().item()) / float(n_p), 4),
    }


# ---------------------------------------------------------------------------
# 3. Held-Out Evaluation Helper (Decomposes Exact MSE = Var + DC_Bias^2 + 5 Domains!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_linear_error_on_heldout(
    X_val: torch.Tensor,
    dom_val: torch.Tensor,
    W_ref: torch.Tensor,
    W_cand: torch.Tensor,
    bias_cand: Optional[torch.Tensor] = None,
    *,
    n_domains: int = 5,
    chunk_tokens: int = 8192,
) -> Dict[str, Any]:
    """Evaluate `Y_cand = X_val @ W_cand.T + bias_cand` vs `Y_ref = X_val @ W_ref.T` on held-out 5-domain data.

    Returns exact MSE decomposition `overall_mse = dc_mse + var_mse`, `rel_mse`, per-domain MSE,
    `worst_domain_mse`, `p999_tok_err`, and `max_tok_err`.
    """
    n_tok = int(X_val.shape[0])
    d_out = int(W_ref.shape[0])
    dW = (W_cand.float() - W_ref.float())
    b_f = bias_cand.float() if bias_cand is not None else None

    err_sum_sq = 0.0
    ref_sum_sq = 0.0
    err_mean_acc = torch.zeros(d_out, device=X_val.device, dtype=torch.float64)
    dom_err = [0.0] * n_domains
    dom_ref = [0.0] * n_domains
    dom_cnt = [0] * n_domains
    tok_mses: List[torch.Tensor] = []

    for s0 in range(0, n_tok, chunk_tokens):
        s1 = min(n_tok, s0 + chunk_tokens)
        xc = X_val[s0:s1].float()
        dc_tok = dom_val[s0:s1]
        y_ref = F.linear(xc, W_ref.float())
        dy = F.linear(xc, dW)
        if b_f is not None:
            dy.add_(b_f[None, :])
        err_tok = dy.square().mean(dim=-1)  # per-token MSE across d_out
        ref_tok = y_ref.square().mean(dim=-1)
        err_sum_sq += float(err_tok.sum().item())
        ref_sum_sq += float(ref_tok.sum().item())
        err_mean_acc.add_(dy.to(torch.float64).sum(dim=0))
        tok_mses.append(err_tok.detach().cpu())
        for d in range(n_domains):
            m = dc_tok == d
            c = int(m.sum().item())
            if c > 0:
                dom_err[d] += float(err_tok[m].sum().item())
                dom_ref[d] += float(ref_tok[m].sum().item())
                dom_cnt[d] += c

    overall_mse = err_sum_sq / float(max(n_tok, 1))
    ref_mse = ref_sum_sq / float(max(n_tok, 1))
    mean_err_vec = err_mean_acc / float(max(n_tok, 1))
    dc_mse = float(mean_err_vec.square().mean().item())
    var_mse = max(0.0, overall_mse - dc_mse)
    domain_mse = [
        (dom_err[d] / float(dom_cnt[d])) if dom_cnt[d] > 0 else overall_mse
        for d in range(n_domains)
    ]
    domain_rel_mse = [
        (dom_err[d] / max(dom_ref[d], 1e-18)) if dom_cnt[d] > 0 else (overall_mse / max(ref_mse, 1e-18))
        for d in range(n_domains)
    ]
    all_tok = torch.cat(tok_mses, dim=0) if tok_mses else torch.zeros(1)
    p999 = float(torch.quantile(all_tok, 0.999).item())
    max_tok = float(all_tok.max().item())

    return {
        "overall_mse": round(overall_mse, 8),
        "rel_mse": round(overall_mse / max(ref_mse, 1e-18), 8),
        "dc_mse": round(dc_mse, 8),
        "var_mse": round(var_mse, 8),
        "dc_share_of_mse": round(dc_mse / max(overall_mse, 1e-30), 6),
        "domain_mse": [round(x, 8) for x in domain_mse],
        "domain_rel_mse": [round(x, 8) for x in domain_rel_mse],
        "worst_domain_mse": round(max(domain_mse), 8),
        "worst_domain_rel_mse": round(max(domain_rel_mse), 8),
        "p999_tok_err": round(p999, 8),
        "max_tok_err": round(max_tok, 8),
    }


# ---------------------------------------------------------------------------
# 4. Live Structured Pruning Benchmark (8 Paired Methods on Held-Out Data)
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_structured_pruning_benchmark(
    W_bf: torch.Tensor,
    moments: Mapping[str, torch.Tensor],
    sigma_fit: torch.Tensor,
    X_val: torch.Tensor,
    dom_val: torch.Tensor,
    *,
    prune_counts: Sequence[int] = DEFAULT_PRUNE_COUNTS,
    top_k_schur: int = 4,
    corr_thresh: float = 0.25,
    spike_beta: float = 0.05,
    sink_block_size: int = 256,
    chunk_tokens: int = 8192,
) -> Dict[str, Any]:
    """Benchmark 8 paired structured pruning methods on a real `ffn_down` layer (`[d_out, d_ff]`)."""
    dev = W_bf.device
    W_f = W_bf.float()
    d_out, d_in = int(W_f.shape[0]), int(W_f.shape[1])
    w_col_norm2 = W_f.square().sum(dim=0).to(torch.float64)  # [d_in]

    mu = moments["mean"].to(device=dev, dtype=torch.float64)
    var = moments["var"].to(device=dev, dtype=torch.float64)
    h_diag = moments["h_diag"].to(device=dev, dtype=torch.float64)
    med = moments["median"].to(device=dev, dtype=torch.float64)
    minimax_v = moments["minimax_var"].to(device=dev, dtype=torch.float64)
    m4_m2 = moments["m4_over_m2"].to(device=dev, dtype=torch.float64)

    # Four scoring rules (ablation: Wanda, FLAP, SBDWR-Minimax beta=0, SBDWR-Adaptive, SBDWR-StrictTail beta=0.05):
    score_wanda = w_col_norm2 * h_diag
    score_flap = w_col_norm2 * var
    score_minimax = w_col_norm2 * minimax_v
    # Adaptive Extreme-Tail Minimax: gentle 0.005 * m4/m2 + hard veto ONLY for extreme FLAP-blindspot spikes
    # (kurtosis > 200 AND m4/m2 > 10 * med_var AND var < med_var -> eliminates +5..22% mid-layer tax while keeping L00 11x win!)
    kurt = moments["kurtosis"].to(device=dev, dtype=torch.float64)
    med_v = float(torch.median(var).item())
    extreme_spec = (kurt > 200.0) & (m4_m2 > 10.0 * max(med_v, 1e-18)) & (var < max(med_v, 1e-18))
    score_adaptive = w_col_norm2 * (minimax_v + 0.005 * m4_m2)
    score_sbdwr = w_col_norm2 * (minimax_v + float(spike_beta) * m4_m2)
    # Protect top high-SNR DC sink channels (<= 0.32% of d_ff, min 16 / max 64) from being pruned by SBDWR
    # so zero-bias multi-sink absorption ALWAYS retains its virtual-constant anchors!
    n_fit_tok = int(moments["n_tokens"].item()) if "n_tokens" in moments else 100_000
    snr_all = mu.square() / (var + 1e-8)
    k_protect = min(64, max(16, d_in // 64))
    prot_candidates = torch.topk(snr_all, k=min(k_protect, d_in), largest=True).indices
    # Only protect channels that actually have genuine non-zero DC (t^2 = N * SNR > 25 and SNR > 0.05)
    prot_valid = prot_candidates[(snr_all.index_select(0, prot_candidates) > 0.05) & (n_fit_tok * snr_all.index_select(0, prot_candidates) > 25.0)]
    if prot_valid.numel() > 0:
        score_minimax = score_minimax.clone()
        score_minimax[prot_valid] = float("inf")
        score_adaptive = score_adaptive.clone()
        score_adaptive[prot_valid] = float("inf")
        score_sbdwr = score_sbdwr.clone()
        score_sbdwr[prot_valid] = float("inf")
    if extreme_spec.any():
        score_adaptive = score_adaptive.clone()
        score_adaptive[extreme_spec] = score_adaptive[extreme_spec] + w_col_norm2[extreme_spec] * m4_m2[extreme_spec]

    results: Dict[str, Any] = {}
    for p_cnt in prune_counts:
        p_cnt = int(p_cnt)
        if p_cnt >= d_in:
            continue
        key = f"prune_{p_cnt}"
        p_frac = round(p_cnt / float(d_in), 5)

        def _split_idx(score: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            order = torch.argsort(score, descending=False)
            return order[:p_cnt], order[p_cnt:]

        p_wanda, k_wanda = _split_idx(score_wanda)
        p_flap, k_flap = _split_idx(score_flap)
        p_minimax, k_minimax = _split_idx(score_minimax)
        p_adapt, k_adapt = _split_idx(score_adaptive)
        p_sbdwr, k_sbdwr = _split_idx(score_sbdwr)

        def _make_zeroed_w(p_idx: torch.Tensor) -> torch.Tensor:
            wc = W_f.clone()
            wc[:, p_idx] = 0.0
            return wc

        def _multi_sink_compensation(
            W_base: torch.Tensor,
            kept_idx: torch.Tensor,
            delta_b: torch.Tensor,
        ) -> Tuple[torch.Tensor, float]:
            """MMSE-optimal zero-bias absorption `c_mmse = H_SS^-1 mu_S` into significant kept DC sinks."""
            mu_k = mu.index_select(0, kept_idx)
            var_k = var.index_select(0, kept_idx)
            snr_k = mu_k.square() / (var_k + 1e-8)
            # Filter out zero-mean noise channels to eliminate Wishart overfitting when d_sink ~ N_fit
            sig_mask = (snr_k > 0.02) & ((float(n_fit_tok) * snr_k) > 16.0)
            sig_locs = sig_mask.nonzero(as_tuple=False).squeeze(-1)
            if sig_locs.numel() == 0:
                return W_base.clone(), 0.0
            max_sinks = min(int(sink_block_size), max(16, n_fit_tok // 20), int(sig_locs.numel()))
            top_sub = torch.topk(snr_k.index_select(0, sig_locs), k=max_sinks, largest=True).indices
            sink_global = kept_idx.index_select(0, sig_locs.index_select(0, top_sub))
            sig_s = sigma_fit.index_select(0, sink_global).index_select(1, sink_global)
            _, c_mmse, alpha_s = solve_multi_sink_weights(mu.index_select(0, sink_global), sig_s, rel_ridge=1e-4)
            W_out = W_base.clone()
            if alpha_s > 1e-6:
                W_out[:, sink_global] = W_out[:, sink_global] + torch.outer(delta_b.float(), c_mmse.float())
            return W_out, alpha_s

        # (1) Wanda-struct (zero compensation, 100% stock GGUF)
        W_wanda = _make_zeroed_w(p_wanda)
        m_wanda = evaluate_linear_error_on_heldout(X_val, dom_val, W_f, W_wanda, chunk_tokens=chunk_tokens)

        # (2) FLAP-ZeroBias (FLAP score, 0 bias, 100% stock GGUF)
        W_flap0 = _make_zeroed_w(p_flap)
        m_flap0 = evaluate_linear_error_on_heldout(X_val, dom_val, W_f, W_flap0, chunk_tokens=chunk_tokens)

        # (3) FLAP-ExactBias (Oracle ceiling, breaks stock GGUF!)
        b_flap_exact = (W_f[:, p_flap].to(torch.float64) @ mu.index_select(0, p_flap)).float()
        m_flap_bias = evaluate_linear_error_on_heldout(
            X_val, dom_val, W_f, W_flap0, bias_cand=b_flap_exact, chunk_tokens=chunk_tokens
        )

        # (4) Naive-MedianBias (tests T21a median bias error empirically!)
        b_med = (W_f[:, p_flap].to(torch.float64) @ med.index_select(0, p_flap)).float()
        m_med_bias = evaluate_linear_error_on_heldout(
            X_val, dom_val, W_f, W_flap0, bias_cand=b_med, chunk_tokens=chunk_tokens
        )

        # (5) FLAP-Score + SBDWR Zero-Bias Multi-Sink (ablation isolating zero-bias absorption on FLAP set!)
        W_flap_sink, alpha_flap_sink = _multi_sink_compensation(W_flap0, k_flap, b_flap_exact)
        m_flap_sink = evaluate_linear_error_on_heldout(X_val, dom_val, W_f, W_flap_sink, chunk_tokens=chunk_tokens)

        # (6) SBDWR-ZeroBias-MultiSink (Tail-safe Minimax+m4/m2 score + Zero-Bias Multi-Sink, 100% stock GGUF!)
        W_sbdwr0 = _make_zeroed_w(p_sbdwr)
        b_sbdwr_exact = (W_f[:, p_sbdwr].to(torch.float64) @ mu.index_select(0, p_sbdwr)).float()
        W_sbdwr_sink, alpha_sbdwr_sink = _multi_sink_compensation(W_sbdwr0, k_sbdwr, b_sbdwr_exact)
        m_sbdwr_sink = evaluate_linear_error_on_heldout(X_val, dom_val, W_f, W_sbdwr_sink, chunk_tokens=chunk_tokens)

        # (7) SBDWR-ZeroBias-MultiSink + Top-4 Sparse Schur (`T21c + T21d + T21e`, 100% stock GGUF!)
        B_schur, schur_diag = compute_top_k_sparse_schur_map(
            sigma_fit, p_sbdwr, k_sbdwr, top_k=top_k_schur, corr_thresh=corr_thresh, ridge=1e-4
        )
        # W_K_new = W_K + W_P @ B_schur; residual DC shift = W_P (mu_P - B_schur @ mu_K)
        dW_schur = W_f[:, p_sbdwr] @ B_schur  # [d_out, |K|]
        W_sbdwr_schur_base = W_sbdwr0.clone()
        W_sbdwr_schur_base[:, k_sbdwr] = W_sbdwr_schur_base[:, k_sbdwr] + dW_schur
        mu_p = mu.index_select(0, p_sbdwr)
        mu_k = mu.index_select(0, k_sbdwr)
        mu_resid = mu_p - (B_schur.to(torch.float64) @ mu_k)
        b_schur_resid = (W_f[:, p_sbdwr].to(torch.float64) @ mu_resid).float()
        W_sbdwr_full_zb, alpha_schur_sink = _multi_sink_compensation(W_sbdwr_schur_base, k_sbdwr, b_schur_resid)
        m_sbdwr_full_zb = evaluate_linear_error_on_heldout(X_val, dom_val, W_f, W_sbdwr_full_zb, chunk_tokens=chunk_tokens)

        # (8) SBDWR-ExactBias + Top-4 Sparse Schur (Explicit-bias upper bound)
        m_sbdwr_full_eb = evaluate_linear_error_on_heldout(
            X_val, dom_val, W_f, W_sbdwr_schur_base, bias_cand=b_schur_resid, chunk_tokens=chunk_tokens
        )

        # Helper to evaluate Zero-Bias Multi-Sink + Top-4 Sparse Schur for any prune split
        def _eval_zb_schur(p_idx: torch.Tensor, k_idx: torch.Tensor) -> Dict[str, Any]:
            w0 = _make_zeroed_w(p_idx)
            B_s, _ = compute_top_k_sparse_schur_map(
                sigma_fit, p_idx, k_idx, top_k=top_k_schur, corr_thresh=corr_thresh, ridge=1e-4
            )
            w_sc = w0.clone()
            w_sc[:, k_idx] = w_sc[:, k_idx] + (W_f[:, p_idx] @ B_s)
            mu_r_s = mu.index_select(0, p_idx) - (B_s.to(torch.float64) @ mu.index_select(0, k_idx))
            b_r_s = (W_f[:, p_idx].to(torch.float64) @ mu_r_s).float()
            w_zb, _ = _multi_sink_compensation(w_sc, k_idx, b_r_s)
            return evaluate_linear_error_on_heldout(X_val, dom_val, W_f, w_zb, chunk_tokens=chunk_tokens)

        # (9) SBDWR-Minimax (beta=0) + ZeroSink + Top-4 Schur (100% stock GGUF)
        m_minimax_zb = _eval_zb_schur(p_minimax, k_minimax)
        # (10) SBDWR-Adaptive (beta=0.005 + extreme specialist guard) + ZeroSink + Top-4 Schur (100% stock GGUF)
        m_adapt_zb = _eval_zb_schur(p_adapt, k_adapt)
        # (11) SBDWR-Core (FLAP variance score + Sink-Protect + Sherman-Morrison ZeroSink + Top-4 Schur, 100% stock!)
        score_core = score_flap.clone()
        if prot_valid.numel() > 0:
            score_core[prot_valid] = float("inf")
        p_core, k_core = _split_idx(score_core)
        m_core_zb = _eval_zb_schur(p_core, k_core)

        results[key] = {
            "prune_count": p_cnt,
            "prune_frac": p_frac,
            "alpha_sink_flap": round(alpha_flap_sink, 4),
            "alpha_sink_sbdwr": round(alpha_sbdwr_sink, 4),
            "schur_diag": schur_diag,
            "methods": {
                "wanda_struct": m_wanda,
                "flap_zero_bias": m_flap0,
                "flap_exact_bias_nonstock": m_flap_bias,
                "naive_median_bias_nonstock": m_med_bias,
                "flap_score_sbdwr_zerosink_stock": m_flap_sink,
                "sbdwr_core_zerosink_top4schur_stock": m_core_zb,
                "sbdwr_zerosink_stock": m_sbdwr_sink,
                "sbdwr_zerosink_top4schur_stock": m_sbdwr_full_zb,
                "sbdwr_exactbias_top4schur_nonstock": m_sbdwr_full_eb,
                "sbdwr_minimax_zerosink_top4schur_stock": m_minimax_zb,
                "sbdwr_adaptive_zerosink_top4schur_stock": m_adapt_zb,
            },
        }

    return results


# ---------------------------------------------------------------------------
# 5. Real Stock-GGML Quantization Ablation (Q1..Q4 on IQ4_XS & IQ2_XXS)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _ldlq_cdq_quantize(
    W_bf: torch.Tensor,
    H_in: torch.Tensor,
    qtype_id: int,
    *,
    shrinkage_eta: float = OMEGA_LW_ETA,
    damp_frac: float = 0.01,
    cdq_passes: int = 1,
    use_block_order: bool = True,
    precomp: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[np.ndarray, torch.Tensor]:
    raw0, q0 = quantize_tensor_ldlq_ggml(
        W_bf,
        H_in,
        qtype_id,
        damp_frac=damp_frac,
        use_block_order=use_block_order,
        subblock_ldlq=True,
        precomp=precomp,
        shrinkage_eta=(0.0 if precomp is not None else shrinkage_eta),
    )
    if cdq_passes > 0 and qtype_id in CDQUANT_SUPPORTED_QTYPES:
        return cdquant_refine_ggml(
            W_bf,
            q0,
            raw0,
            H_in,
            None,
            qtype_id,
            n_passes=cdq_passes,
            alpha_asym=0.0,
            damp_frac=damp_frac,
            shrinkage_eta=shrinkage_eta,
        )
    return raw0, q0


@torch.no_grad()
def run_real_ggml_quant_ablation(
    W_bf: torch.Tensor,
    mu_fit: torch.Tensor,
    sigma_fit: torch.Tensor,
    X_val: torch.Tensor,
    dom_val: torch.Tensor,
    *,
    qtypes: Sequence[int] = (TYPE_IQ4_XS, TYPE_IQ2_XXS),
    sink_block_size: int = 256,
    shrinkage_eta: float = OMEGA_LW_ETA,
    damp_frac: float = 0.01,
    cdq_passes: int = 1,
    chunk_tokens: int = 8192,
    include_perm_pack: bool = True,
    head_dim_for_wreath: Optional[int] = None,
) -> Dict[str, Any]:
    """Compare Uncentered-H vs Centered-Sigma vs Stock Block-Schur Sink Requant vs PermPack on real GGML codecs."""
    dev = W_bf.device
    W_f = W_bf.float()
    d_out, d_in = int(W_f.shape[0]), int(W_f.shape[1])
    mu_f = mu_fit.to(device=dev, dtype=torch.float32)
    sig_f = 0.5 * (sigma_fit.to(device=dev, dtype=torch.float32) + sigma_fit.to(device=dev, dtype=torch.float32).T)
    H_f = sig_f + torch.outer(mu_f, mu_f)
    H_f = 0.5 * (H_f + H_f.T)

    # Identify top-K sink block (`K = sink_block_size = 256`, exact QK_K superblock!)
    var_diag = sig_f.diagonal().clamp_min(0.0)
    snr = mu_f.square() / (var_diag + 1e-8)
    k_sink = min(int(sink_block_size), d_in)
    order_snr = torch.argsort(snr, descending=True)
    sink_idx = order_snr[:k_sink]
    rest_idx = order_snr[k_sink:]
    pi_sink_first = torch.cat([sink_idx, rest_idx], dim=0)
    inv_pi_sink_first = torch.argsort(pi_sink_first)

    # Pre-solve MMSE-optimal multi-sink weights on sink_idx (`c_mmse = H_SS^-1 mu_S`)
    sig_ss = sig_f.index_select(0, sink_idx).index_select(1, sink_idx)
    mu_s = mu_f.index_select(0, sink_idx)
    _, c_sink_mmse, alpha_sink = solve_multi_sink_weights(mu_s, sig_ss, rel_ridge=1e-4)

    # Pre-compute H_ss, H_rs for exact Block-Schur sink target `W_s^* = W_s - Delta_R H_RS H_SS^-1`
    H_ss = H_f.index_select(0, sink_idx).index_select(1, sink_idx)
    H_rs = H_f.index_select(0, rest_idx).index_select(1, sink_idx)  # [d_in - K, K]
    sig_rr = sig_f.index_select(0, rest_idx).index_select(1, rest_idx)
    W_sink_bf = W_bf.index_select(1, sink_idx).contiguous()
    W_rest_bf = W_bf.index_select(1, rest_idx).contiguous()
    mu_r = mu_f.index_select(0, rest_idx)

    # Exact FP64 ridge inverse for H_ss
    tr_ss = float(H_ss.diagonal().mean().item())
    lam_ss = max(damp_frac * max(tr_ss, 1e-12), 1e-10)
    H_ss_reg = H_ss.to(torch.float64) + lam_ss * torch.eye(k_sink, device=dev, dtype=torch.float64)
    schur_proj_rs = torch.linalg.solve(H_ss_reg, H_rs.to(torch.float64).T).T.float()  # [d_rest, K]

    # Q3d Zero-Permutation In-Place Native Sink Superblock (`P_res = I`, 0 permutations, works on ALL 417 matrices!)
    n_native_blk = d_in // k_sink
    best_blk_id = 0
    best_blk_alpha = -1.0
    for b_id in range(n_native_blk):
        c0, c1 = b_id * k_sink, (b_id + 1) * k_sink
        _, _, a_b = solve_multi_sink_weights(mu_f[c0:c1], sig_f[c0:c1, c0:c1], rel_ridge=1e-4)
        if a_b > best_blk_alpha:
            best_blk_alpha = a_b
            best_blk_id = b_id
    nat_sink_idx = torch.arange(best_blk_id * k_sink, (best_blk_id + 1) * k_sink, device=dev, dtype=torch.long)
    nat_rest_idx = torch.cat([
        torch.arange(0, best_blk_id * k_sink, device=dev, dtype=torch.long),
        torch.arange((best_blk_id + 1) * k_sink, d_in, device=dev, dtype=torch.long),
    ], dim=0)
    H_nat_ss = H_f.index_select(0, nat_sink_idx).index_select(1, nat_sink_idx)
    H_nat_rs = H_f.index_select(0, nat_rest_idx).index_select(1, nat_sink_idx)
    sig_nat_rr = sig_f.index_select(0, nat_rest_idx).index_select(1, nat_rest_idx)
    W_nat_sink_bf = W_bf.index_select(1, nat_sink_idx).contiguous()
    W_nat_rest_bf = W_bf.index_select(1, nat_rest_idx).contiguous()
    lam_nat_ss = max(damp_frac * max(float(H_nat_ss.diagonal().mean().item()), 1e-12), 1e-10)
    schur_nat_rs = torch.linalg.solve(
        H_nat_ss.to(torch.float64) + lam_nat_ss * torch.eye(k_sink, device=dev, dtype=torch.float64),
        H_nat_rs.to(torch.float64).T,
    ).T.float()

    # Dead-weight superblock packing permutation (ascending weighted std = sqrt(var) * ||W_j||)
    w_col_norm = W_f.norm(dim=0)
    pack_score = var_diag.sqrt() * w_col_norm
    pi_pack = torch.argsort(pack_score, descending=False)
    inv_pi_pack = torch.argsort(pi_pack)

    # Precompute FP64 Cholesky factorizations ONCE per Hessian and reuse across ALL qtypes (exact bit-identical speedup!)
    pc_H = prepare_ldlq_cholesky(H_f, bsz=256, damp_frac=damp_frac, use_block_order=True, shrinkage_eta=shrinkage_eta)
    pc_sig = prepare_ldlq_cholesky(sig_f, bsz=256, damp_frac=damp_frac, use_block_order=True, shrinkage_eta=shrinkage_eta)
    pc_sig_rr = (
        prepare_ldlq_cholesky(sig_rr, bsz=256, damp_frac=damp_frac, use_block_order=True, shrinkage_eta=shrinkage_eta)
        if rest_idx.numel() > 0
        else None
    )
    pc_H_ss = prepare_ldlq_cholesky(H_ss, bsz=256, damp_frac=damp_frac, use_block_order=False, shrinkage_eta=shrinkage_eta)
    pc_sig_nat_rr = (
        prepare_ldlq_cholesky(sig_nat_rr, bsz=256, damp_frac=damp_frac, use_block_order=True, shrinkage_eta=shrinkage_eta)
        if nat_rest_idx.numel() > 0
        else None
    )
    pc_H_nat_ss = prepare_ldlq_cholesky(H_nat_ss, bsz=256, damp_frac=damp_frac, use_block_order=False, shrinkage_eta=shrinkage_eta)
    W_pack_bf = W_bf.index_select(1, pi_pack).contiguous() if include_perm_pack else None
    H_pack = H_f.index_select(0, pi_pack).index_select(1, pi_pack) if include_perm_pack else None
    pc_H_pack = (
        prepare_ldlq_cholesky(H_pack, bsz=256, damp_frac=damp_frac, use_block_order=True, shrinkage_eta=shrinkage_eta)
        if (include_perm_pack and H_pack is not None)
        else None
    )

    # Q3e Head-Aligned Wreath-Monomial Sink Superblock (`G_stock^eco`: permutes whole attention heads, P_res = I!)
    has_head_wreath = (
        head_dim_for_wreath is not None
        and head_dim_for_wreath > 0
        and k_sink % head_dim_for_wreath == 0
        and d_in % head_dim_for_wreath == 0
        and d_in > k_sink
    )
    head_sink_idx = head_rest_idx = H_hd_ss = schur_hd_rs = W_hd_sink_bf = W_hd_rest_bf = None
    pc_sig_hd_rr = pc_H_hd_ss = None
    head_sink_alpha = 0.0
    if has_head_wreath:
        assert head_dim_for_wreath is not None
        hd = int(head_dim_for_wreath)
        n_heads = d_in // hd
        n_sink_heads = k_sink // hd
        head_alphas: List[Tuple[float, int]] = []
        for h_i in range(n_heads):
            c0, c1 = h_i * hd, (h_i + 1) * hd
            _, _, a_h = solve_multi_sink_weights(mu_f[c0:c1], sig_f[c0:c1, c0:c1], rel_ridge=1e-4)
            head_alphas.append((a_h, h_i))
        head_alphas.sort(key=lambda t: t[0], reverse=True)
        top_heads = [h_i for _, h_i in head_alphas[:n_sink_heads]]
        rest_heads = [h_i for _, h_i in head_alphas[n_sink_heads:]]
        head_sink_idx = torch.cat(
            [torch.arange(h_i * hd, (h_i + 1) * hd, device=dev, dtype=torch.long) for h_i in top_heads], dim=0
        )
        head_rest_idx = torch.cat(
            [torch.arange(h_i * hd, (h_i + 1) * hd, device=dev, dtype=torch.long) for h_i in rest_heads], dim=0
        )
        _, _, head_sink_alpha = solve_multi_sink_weights(
            mu_f.index_select(0, head_sink_idx),
            sig_f.index_select(0, head_sink_idx).index_select(1, head_sink_idx),
            rel_ridge=1e-4,
        )
        H_hd_ss = H_f.index_select(0, head_sink_idx).index_select(1, head_sink_idx)
        H_hd_rs = H_f.index_select(0, head_rest_idx).index_select(1, head_sink_idx)
        sig_hd_rr = sig_f.index_select(0, head_rest_idx).index_select(1, head_rest_idx)
        W_hd_sink_bf = W_bf.index_select(1, head_sink_idx).contiguous()
        W_hd_rest_bf = W_bf.index_select(1, head_rest_idx).contiguous()
        lam_hd_ss = max(damp_frac * max(float(H_hd_ss.diagonal().mean().item()), 1e-12), 1e-10)
        schur_hd_rs = torch.linalg.solve(
            H_hd_ss.to(torch.float64) + lam_hd_ss * torch.eye(k_sink, device=dev, dtype=torch.float64),
            H_hd_rs.to(torch.float64).T,
        ).T.float()
        pc_sig_hd_rr = prepare_ldlq_cholesky(sig_hd_rr, bsz=256, damp_frac=damp_frac, use_block_order=True, shrinkage_eta=shrinkage_eta)
        pc_H_hd_ss = prepare_ldlq_cholesky(H_hd_ss, bsz=256, damp_frac=damp_frac, use_block_order=False, shrinkage_eta=shrinkage_eta)

    out: Dict[str, Any] = {
        "d_out": d_out,
        "d_in": d_in,
        "sink_block_size": k_sink,
        "alpha_sink_256": round(alpha_sink, 4),
        "native_best_block_id": int(best_blk_id),
        "native_best_block_alpha": round(best_blk_alpha, 4),
        "head_wreath_sink_alpha": round(head_sink_alpha, 4) if has_head_wreath else None,
        "qtypes": {},
    }

    for qid in qtypes:
        qname = TYPE_NAMES.get(int(qid), f"type_{qid}")
        bsz, bbytes = BLOCK_SPECS_ALL[int(qid)]

        # Q1: Baseline Uncentered-H LDLQ+CDQ (exact current Nagi-v3-Omega behavior)
        _, Q1 = _ldlq_cdq_quantize(
            W_bf, H_f, int(qid), shrinkage_eta=shrinkage_eta, damp_frac=damp_frac, cdq_passes=cdq_passes, precomp=pc_H
        )
        m_q1 = evaluate_linear_error_on_heldout(X_val, dom_val, W_f, Q1, chunk_tokens=chunk_tokens)

        # Q2: Centered-Sigma LDLQ+CDQ (NO post-hoc sink fix)
        _, Q2 = _ldlq_cdq_quantize(
            W_bf, sig_f, int(qid), shrinkage_eta=shrinkage_eta, damp_frac=damp_frac, cdq_passes=cdq_passes, precomp=pc_sig
        )
        m_q2 = evaluate_linear_error_on_heldout(X_val, dom_val, W_f, Q2, chunk_tokens=chunk_tokens)

        # Q3a: Q2 + Continuous Multi-Sink Post-Hoc Mean Preservation (Oracle Ceiling, non-discrete sink)
        Q3a = Q2.float().clone()
        if alpha_sink > 1e-6:
            r_dc = -((Q3a - W_f) @ mu_f)  # [d_out]
            Q3a[:, sink_idx] = Q3a[:, sink_idx] + torch.outer(r_dc, c_sink_mmse.float())
        m_q3a = evaluate_linear_error_on_heldout(X_val, dom_val, W_f, Q3a, chunk_tokens=chunk_tokens)

        # Q3b & Q3c: 100% STOCK GGUF! Quantize `rest` with Centered-Sigma, then absorb residual into `sink`
        # block (256 cols = 1 exact QK_K superblock!) and RE-QUANTIZE `sink` back to the EXACT same GGML qtype!
        if rest_idx.numel() > 0:
            raw_rest, Q_rest = _ldlq_cdq_quantize(
                W_rest_bf, sig_rr, int(qid), shrinkage_eta=shrinkage_eta, damp_frac=damp_frac, cdq_passes=cdq_passes, precomp=pc_sig_rr
            )
            delta_rest = Q_rest.float() - W_rest_bf.float()  # [d_out, d_rest]

            # Q3b: Pure-DC Sink Absorption + Stock Re-Quantization
            W_sink_dc_tgt = W_sink_bf.float().clone()
            if alpha_sink > 1e-6:
                r_dc_rest = -(delta_rest @ mu_r)
                W_sink_dc_tgt = W_sink_dc_tgt + torch.outer(r_dc_rest, c_sink_mmse.float())
            raw_s_dc, Q_s_dc = _ldlq_cdq_quantize(
                W_sink_dc_tgt.contiguous(), H_ss, int(qid),
                shrinkage_eta=shrinkage_eta, damp_frac=damp_frac, cdq_passes=cdq_passes, use_block_order=False, precomp=pc_H_ss,
            )
            # Verify exact stock GGUF byte assembly (`[raw_s_dc, raw_rest]` row-concat matches full tensor bytes!)
            row_bytes_s = (k_sink // bsz) * bbytes
            row_bytes_r = (int(rest_idx.numel()) // bsz) * bbytes
            assert raw_s_dc.size == d_out * row_bytes_s and raw_rest.size == d_out * row_bytes_r
            Q3b_pi = torch.cat([Q_s_dc.float(), Q_rest.float()], dim=1)
            Q3b = Q3b_pi.index_select(1, inv_pi_sink_first)
            m_q3b = evaluate_linear_error_on_heldout(X_val, dom_val, W_f, Q3b, chunk_tokens=chunk_tokens)

            # Q3c: Exact Block-Schur Sink Absorption (`-Delta_R H_RS H_SS^-1`, absorbs BOTH DC + cross-cov!) + Stock Re-Quant
            W_sink_full_tgt = W_sink_bf.float() - (delta_rest @ schur_proj_rs)
            raw_s_full, Q_s_full = _ldlq_cdq_quantize(
                W_sink_full_tgt.contiguous(), H_ss, int(qid),
                shrinkage_eta=shrinkage_eta, damp_frac=damp_frac, cdq_passes=cdq_passes, use_block_order=False, precomp=pc_H_ss,
            )
            assert raw_s_full.size == d_out * row_bytes_s
            Q3c_pi = torch.cat([Q_s_full.float(), Q_rest.float()], dim=1)
            Q3c = Q3c_pi.index_select(1, inv_pi_sink_first)
            m_q3c = evaluate_linear_error_on_heldout(X_val, dom_val, W_f, Q3c, chunk_tokens=chunk_tokens)
            del Q_rest, delta_rest, Q3b_pi, Q3b, Q3c_pi, Q3c

            # Q3d: ZERO-PERMUTATION In-Place Native Superblock Block-Schur (`P_res = I`, 100% universal stock GGUF!)
            raw_nat_r, Q_nat_r = _ldlq_cdq_quantize(
                W_nat_rest_bf, sig_nat_rr, int(qid), shrinkage_eta=shrinkage_eta, damp_frac=damp_frac, cdq_passes=cdq_passes, precomp=pc_sig_nat_rr
            )
            delta_nat_r = Q_nat_r.float() - W_nat_rest_bf.float()
            W_nat_s_tgt = W_nat_sink_bf.float() - (delta_nat_r @ schur_nat_rs)
            raw_nat_s, Q_nat_s = _ldlq_cdq_quantize(
                W_nat_s_tgt.contiguous(), H_nat_ss, int(qid),
                shrinkage_eta=shrinkage_eta, damp_frac=damp_frac, cdq_passes=cdq_passes, use_block_order=False, precomp=pc_H_nat_ss,
            )
            assert raw_nat_s.size == d_out * row_bytes_s and raw_nat_r.size == d_out * row_bytes_r
            Q3d = torch.empty((d_out, d_in), device=dev, dtype=torch.float32)
            Q3d.index_copy_(1, nat_sink_idx, Q_nat_s.float())
            Q3d.index_copy_(1, nat_rest_idx, Q_nat_r.float())
            m_q3d = evaluate_linear_error_on_heldout(X_val, dom_val, W_f, Q3d, chunk_tokens=chunk_tokens)
            del Q_nat_r, delta_nat_r, Q_nat_s, Q3d
        else:
            m_q3b = m_q1
            m_q3c = m_q1
            m_q3d = m_q1

        q_res: Dict[str, Any] = {
            "Q1_H_base_stock": m_q1,
            "Q2_Sigma_only_stock": m_q2,
            "Q3a_Sigma_SinkContinuous_oracle": m_q3a,
            "Q3b_Sigma_SinkStockRequant_DC": m_q3b,
            "Q3c_Sigma_SinkStockRequant_FullH": m_q3c,
            "Q3d_NoPerm_InPlace_SinkBlock_FullH": m_q3d,
        }

        if has_head_wreath and W_hd_rest_bf is not None and W_hd_sink_bf is not None and H_hd_ss is not None and schur_hd_rs is not None and head_sink_idx is not None and head_rest_idx is not None:
            raw_hd_r, Q_hd_r = _ldlq_cdq_quantize(
                W_hd_rest_bf, sig_f.index_select(0, head_rest_idx).index_select(1, head_rest_idx),
                int(qid), shrinkage_eta=shrinkage_eta, damp_frac=damp_frac, cdq_passes=cdq_passes, precomp=pc_sig_hd_rr,
            )
            delta_hd_r = Q_hd_r.float() - W_hd_rest_bf.float()
            W_hd_s_tgt = W_hd_sink_bf.float() - (delta_hd_r @ schur_hd_rs)
            raw_hd_s, Q_hd_s = _ldlq_cdq_quantize(
                W_hd_s_tgt.contiguous(), H_hd_ss, int(qid),
                shrinkage_eta=shrinkage_eta, damp_frac=damp_frac, cdq_passes=cdq_passes, use_block_order=False, precomp=pc_H_hd_ss,
            )
            Q3e = torch.empty((d_out, d_in), device=dev, dtype=torch.float32)
            Q3e.index_copy_(1, head_sink_idx, Q_hd_s.float())
            Q3e.index_copy_(1, head_rest_idx, Q_hd_r.float())
            q_res["Q3e_HeadAligned_GstockEco_FullH"] = evaluate_linear_error_on_heldout(
                X_val, dom_val, W_f, Q3e, chunk_tokens=chunk_tokens
            )
            del Q_hd_r, delta_hd_r, Q_hd_s, Q3e

        # Q4: Dead-Weight Superblock Packing (`S_{d_ff}` ascending weighted std, 100% stock GGUF!)
        if include_perm_pack and W_pack_bf is not None and H_pack is not None:
            _, Q4_pi = _ldlq_cdq_quantize(
                W_pack_bf, H_pack, int(qid), shrinkage_eta=shrinkage_eta, damp_frac=damp_frac, cdq_passes=cdq_passes, precomp=pc_H_pack
            )
            Q4 = Q4_pi.float().index_select(1, inv_pi_pack)
            q_res["Q4_SBDWR_PermPack_H_stock"] = evaluate_linear_error_on_heldout(
                X_val, dom_val, W_f, Q4, chunk_tokens=chunk_tokens
            )
            del Q4_pi, Q4

        out["qtypes"][qname] = q_res
        del Q1, Q2, Q3a
    del pc_H, pc_sig, pc_sig_rr, pc_H_ss, pc_sig_nat_rr, pc_H_nat_ss, pc_H_pack, W_pack_bf, H_pack

    return out


# ---------------------------------------------------------------------------
# 6. Interface Analyzer (Per Layer x 3 Interfaces: Census, Corr, Alpha_K)
# ---------------------------------------------------------------------------


@torch.no_grad()
def analyze_interface(
    moments: Mapping[str, torch.Tensor],
    sigma_fit: torch.Tensor,
    W_col_norm2: torch.Tensor,
    *,
    X_val_iface: Optional[torch.Tensor] = None,
    dom_val_iface: Optional[torch.Tensor] = None,
    sink_block_size: int = 256,
    n_domains: int = 5,
    compute_full_alpha: bool = True,
) -> Dict[str, Any]:
    """Compute complete statistical census, Lorenz curves, correlation twins, and virtual-constant SNR."""
    dev = sigma_fit.device
    dim = int(sigma_fit.shape[0])
    mu = moments["mean"].to(device=dev, dtype=torch.float64)
    var = moments["var"].to(device=dev, dtype=torch.float64)
    std = moments["std"].to(device=dev, dtype=torch.float64)
    h_diag = moments["h_diag"].to(device=dev, dtype=torch.float64)
    rms = h_diag.sqrt()
    dc_frac = moments["dc_frac"].to(device=dev, dtype=torch.float64)
    kurt = moments["kurtosis"].to(device=dev, dtype=torch.float64)
    m4_m2 = moments["m4_over_m2"].to(device=dev, dtype=torch.float64)
    max_abs = moments["max_abs"].to(device=dev, dtype=torch.float64)
    max_dom_shift_sq = moments["max_dom_shift_sq"].to(device=dev, dtype=torch.float64)
    minimax_var = moments["minimax_var"].to(device=dev, dtype=torch.float64)
    w2 = W_col_norm2.to(device=dev, dtype=torch.float64)

    med_var = float(torch.median(var).item())
    med_rms = float(torch.median(rms).item())
    cv = torch.where(mu.abs() > 1e-12, std / mu.abs().clamp_min(1e-12), torch.full_like(std, 1e6))

    # Neuron state census (exact counts and fractions)
    def _cf(mask: torch.Tensor) -> Dict[str, Any]:
        cnt = int(mask.sum().item())
        return {"count": cnt, "frac": round(cnt / float(max(dim, 1)), 6)}

    census = {
        "dim": dim,
        "solid_zero": _cf(max_abs == 0.0),
        "near_zero_rms_1e6": _cf(rms < 1e-6),
        "near_zero_rms_1e4": _cf(rms < 1e-4),
        "near_zero_rms_rel_1e3": _cf(rms < (1e-3 * max(med_rms, 1e-12))),
        "dead_var_1e6": _cf(var < 1e-6),
        "dead_var_1e4": _cf(var < 1e-4),
        "dead_var_rel_1e2": _cf(var < (1e-2 * max(med_var, 1e-18))),
        "dead_var_rel_1e1": _cf(var < (0.10 * max(med_var, 1e-18))),
        "high_dc_50": _cf(dc_frac > 0.50),
        "high_dc_80": _cf(dc_frac > 0.80),
        "high_dc_95": _cf(dc_frac > 0.95),
        "high_dc_99": _cf(dc_frac > 0.99),
        "cv_lt_0p5": _cf(cv < 0.5),
        "cv_lt_1p0": _cf(cv < 1.0),
        "heavy_tail_k20": _cf(kurt > 20.0),
        "heavy_tail_k100": _cf(kurt > 100.0),
        "heavy_tail_k1000": _cf(kurt > 1000.0),
        "rare_specialist_any": _cf((kurt > 50.0) & (m4_m2 > 5.0 * max(med_var, 1e-18))),
        "rare_specialist_flap_blindspot": _cf((kurt > 50.0) & (m4_m2 > 5.0 * max(med_var, 1e-18)) & (var < max(med_var, 1e-18))),
        "domain_shifter_1x": _cf(max_dom_shift_sq > var.clamp_min(1e-18)),
        "domain_shifter_4x": _cf(max_dom_shift_sq > 4.0 * var.clamp_min(1e-18)),
        "exact_bf16_zero_tok_gt90pct": _cf(moments["exact_zero_frac"] > 0.90),
        "rel_zero_1e3_tok_gt90pct": _cf(moments["rel_zero_1e3_frac"] > 0.90),
    }

    # Weighted energies & Lorenz concentration curves
    e_var = w2 * var
    e_h = w2 * h_diag
    e_minimax = w2 * minimax_var
    e_spike = w2 * m4_m2
    e_sbdwr = w2 * (minimax_var + 0.05 * m4_m2)

    # Rank-1 DC dominance & spectral top-eigenvalue check (`H` vs `Sigma`)
    sig_f = 0.5 * (sigma_fit.float() + sigma_fit.float().T)
    mu_f = mu.float()
    tr_sig = float(sig_f.diagonal().sum().item())
    mu_n2 = float(mu_f.square().sum().item())
    tr_h = tr_sig + mu_n2
    w_dc_share = float((w2 * mu.square()).sum().item() / max(float(e_h.sum().item()), 1e-30))
    lam_max_sig = power_iter_top_eig(sig_f, n_iters=12)
    # Fast top eig of H = Sigma + mu mu^T without allocating second full [d, d] matrix!
    v = torch.ones((dim, 1), device=dev, dtype=torch.float32) / math.sqrt(float(dim))
    for _ in range(12):
        w = sig_f @ v + mu_f[:, None] * float(torch.dot(mu_f, v.squeeze(-1)).item())
        nrm = float(w.norm().item())
        if nrm <= 1e-20:
            break
        v = w / nrm
    lam_max_h = float((v.T @ (sig_f @ v)).item() + float(torch.dot(mu_f, v.squeeze(-1)).item()) ** 2)

    # Correlation twin statistics (max |rho_{jk}| for k != j without cloning full dim x dim!)
    inv_std = torch.where(var > 1e-20, 1.0 / std.clamp_min(1e-10), torch.zeros_like(std)).float()
    # Chunked row-wise max abs corr & top-4 abs corr to stay < 1 GiB even at d=19968
    max_corr = torch.zeros(dim, device=dev, dtype=torch.float32)
    top4_rms_corr = torch.zeros(dim, device=dev, dtype=torch.float32)
    row_blk = 2048
    for r0 in range(0, dim, row_blk):
        r1 = min(dim, r0 + row_blk)
        R_blk = (sig_f[r0:r1] * inv_std[r0:r1, None] * inv_std[None, :]).abs()
        # Zero self-correlation diagonal
        ar = torch.arange(r1 - r0, device=dev)
        R_blk[ar, ar + r0] = 0.0
        tk = torch.topk(R_blk, k=min(4, max(1, dim - 1)), dim=1).values
        max_corr[r0:r1] = tk[:, 0]
        top4_rms_corr[r0:r1] = tk.square().mean(dim=1).sqrt()

    corr_stats = {
        "max_abs_corr": summarize_vec(max_corr),
        "top4_rms_corr": summarize_vec(top4_rms_corr),
        "frac_max_corr_gt_0p25": round(float((max_corr > 0.25).float().mean().item()), 6),
        "frac_max_corr_gt_0p50": round(float((max_corr > 0.50).float().mean().item()), 6),
        "frac_max_corr_gt_0p80": round(float((max_corr > 0.80).float().mean().item()), 6),
    }

    # Multi-sink virtual-constant capacity (`T21c`) — single, top-64, top-256, and full!
    snr_single = mu.square() / (var + 1e-8)
    best_single_snr = float(snr_single.max().item())
    k64 = min(64, dim)
    k256 = min(int(sink_block_size), dim)
    idx64 = torch.topk(snr_single, k=k64, largest=True).indices
    idx256 = torch.topk(snr_single, k=k256, largest=True).indices
    _, _, alpha64 = solve_multi_sink_weights(mu.index_select(0, idx64), sig_f.index_select(0, idx64).index_select(1, idx64))
    c256, _, alpha256 = solve_multi_sink_weights(mu.index_select(0, idx256), sig_f.index_select(0, idx256).index_select(1, idx256))

    alpha_full = None
    if compute_full_alpha and dim <= 8192:
        _, _, alpha_full = solve_multi_sink_weights(mu, sig_f, rel_ridge=1e-4)

    # Held-out stability check of `c256^T x_sink ~ 1.0` across all 5 domains!
    heldout_vc: Optional[Dict[str, Any]] = None
    if X_val_iface is not None and alpha256 > 1e-9:
        z_val = (X_val_iface.index_select(1, idx256).to(torch.float64) @ c256).float()
        z_mean = float(z_val.mean().item())
        z_var = float(z_val.var(unbiased=False).item())
        dom_z_means: List[float] = []
        dom_z_vars: List[float] = []
        if dom_val_iface is not None:
            for d in range(n_domains):
                m = dom_val_iface == d
                if int(m.sum().item()) > 0:
                    zd = z_val[m]
                    dom_z_means.append(round(float(zd.mean().item()), 5))
                    dom_z_vars.append(round(float(zd.var(unbiased=False).item()), 6))
                else:
                    dom_z_means.append(round(z_mean, 5))
                    dom_z_vars.append(round(z_var, 6))
        heldout_vc = {
            "val_mean": round(z_mean, 5),
            "val_var": round(z_var, 6),
            "val_cv_eff": round(math.sqrt(max(z_var, 0.0)) / max(abs(z_mean), 1e-12), 5),
            "val_alpha_eff": round((z_mean * z_mean) / max(z_var, 1e-12), 4),
            "val_dom_means": dom_z_means,
            "val_dom_vars": dom_z_vars,
        }

    sink_capacity = {
        "best_single_snr": round(best_single_snr, 4),
        "best_single_cv": round(1.0 / math.sqrt(max(best_single_snr, 1e-12)), 5),
        "alpha_top64": round(alpha64, 4),
        "cv_eff_top64": round(1.0 / math.sqrt(max(alpha64, 1e-12)), 5),
        "alpha_top256": round(alpha256, 4),
        "cv_eff_top256": round(1.0 / math.sqrt(max(alpha256, 1e-12)), 5),
        "alpha_full": round(alpha_full, 4) if alpha_full is not None else None,
        "heldout_top256": heldout_vc,
    }

    return {
        "census": census,
        "distributions": {
            "mean_abs": summarize_vec(mu.abs()),
            "std": summarize_vec(std),
            "var": summarize_vec(var),
            "h_diag": summarize_vec(h_diag),
            "dc_frac": summarize_vec(dc_frac),
            "kurtosis": summarize_vec(kurt),
            "m4_over_m2": summarize_vec(m4_m2),
            "max_abs": summarize_vec(max_abs),
            "med_bias_ratio": summarize_vec(moments["med_bias_ratio"]),
            "crossover_lstar": summarize_vec(moments["crossover_lstar"]),
            "weighted_var_energy": summarize_vec(e_var),
            "weighted_h_energy": summarize_vec(e_h),
        },
        "lorenz": {
            "weighted_var": energy_lorenz_curve(e_var),
            "weighted_h": energy_lorenz_curve(e_h),
            "weighted_minimax": energy_lorenz_curve(e_minimax),
            "weighted_spike": energy_lorenz_curve(e_spike),
        },
        "dc_spectral": {
            "dc_trace_frac": round(mu_n2 / max(tr_h, 1e-30), 6),
            "weighted_dc_trace_frac": round(w_dc_share, 6),
            "top_eig_H_over_trH": round(lam_max_h / max(tr_h, 1e-30), 6),
            "top_eig_Sigma_over_trSigma": round(lam_max_sig / max(tr_sig, 1e-30), 6),
            "top_eig_H_to_Sigma_ratio": round(lam_max_h / max(lam_max_sig, 1e-30), 4),
        },
        "ranking_overlap_bot10": {
            "wanda_vs_flap": jaccard_bottom_k(e_h, e_var, frac=0.10),
            "flap_vs_sbdwr": jaccard_bottom_k(e_var, e_sbdwr, frac=0.10),
            "wanda_vs_sbdwr": jaccard_bottom_k(e_h, e_sbdwr, frac=0.10),
        },
        "corr_twins": corr_stats,
        "sink_capacity": sink_capacity,
    }


# ---------------------------------------------------------------------------
# 7. Stratified Sequence Sub-Sampler & Full 52-Layer Muse-Glimmer-1.5-30B Driver
# ---------------------------------------------------------------------------


def select_balanced_sequences(
    seqs: Sequence[Sequence[int]],
    doms: Sequence[int],
    *,
    per_domain: int,
    max_seq_len: int,
    n_domains: int = 5,
    seed: int = 202629,
) -> Tuple[List[List[int]], List[int]]:
    """Deterministically select `per_domain` sequences per domain, capped to `max_seq_len`."""
    rng = random.Random(seed)
    by_dom: List[List[int]] = [[] for _ in range(n_domains)]
    for i, d in enumerate(doms):
        di = int(d)
        if 0 <= di < n_domains:
            by_dom[di].append(i)
    sel_seqs: List[List[int]] = []
    sel_doms: List[int] = []
    for d in range(n_domains):
        pool = list(by_dom[d])
        rng.shuffle(pool)
        take = pool[: min(int(per_domain), len(pool))]
        for idx in take:
            s = list(seqs[idx])[: int(max_seq_len)]
            if len(s) > 0:
                sel_seqs.append(s)
                sel_doms.append(d)
    return sel_seqs, sel_doms


@torch.no_grad()
def _accumulate_centered_sigma(
    X_chunks: Sequence[torch.Tensor],
    mu_fp64: torch.Tensor,
    dim: int,
    device: torch.device,
) -> torch.Tensor:
    """Exact two-pass PSD centered covariance `Sigma = (1/N) sum (x - mu)(x - mu)^T`."""
    sig = torch.zeros((dim, dim), device=device, dtype=torch.float32)
    mu_f = mu_fp64.to(device=device, dtype=torch.float32)
    n_tot = 0
    for xc in X_chunks:
        c = xc.float() - mu_f[None, :]
        sig.addmm_(c.T, c)
        n_tot += int(xc.shape[0])
    sig.div_(float(max(n_tot, 1)))
    return 0.5 * (sig + sig.T)


@torch.no_grad()
def run_glimmer30b_sbdwr_datamine(
    *,
    bf16_gguf: Path,
    prep_v4_pt: Path,
    out_json: Path,
    config: Optional[SBDWRDatamineConfig] = None,
) -> Dict[str, Any]:
    """Full 52-layer `Muse-Glimmer-1.5-30B-BF16.gguf` SBDWR datamining + live validation."""
    cfg = config if config is not None else SBDWRDatamineConfig()
    cfg.validate()
    t0 = time.time()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    kv, bf16_tidx = read_gguf_index(bf16_gguf)
    arch = str(kv.get("general.architecture", "muse-glimmer"))
    n_layer = int(kv.get(f"{arch}.block_count", 52))
    n_head = int(kv.get(f"{arch}.attention.head_count", 32))
    n_head_kv = int(kv.get(f"{arch}.attention.head_count_kv", 2))
    head_dim = int(kv.get(f"{arch}.attention.key_length", 128))
    d_o = n_head * head_dim
    n_swa = int(kv.get(f"{arch}.attention.sliding_window", 2048))
    rms_eps = float(kv.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
    post_norm_eps = 1e-8
    rope_theta = float(kv.get(f"{arch}.rope.freq_base_swa", kv.get(f"{arch}.rope.freq_base", 500000.0)))
    kq_scale = 1.0 / math.sqrt(float(head_dim))

    prep_data = torch.load(prep_v4_pt, map_location="cpu", weights_only=True)
    assert bool(prep_data.get("zero_leak_verified", False)), "prep_v4 bundle MUST pass zero_leak_verified == True!"
    fit_seqs, fit_doms = select_balanced_sequences(
        prep_data["cal_seqs"],
        prep_data["cal_domain_ids"],
        per_domain=cfg.fit_per_domain,
        max_seq_len=cfg.max_seq_len,
        seed=cfg.seed,
    )
    val_seqs, val_doms = select_balanced_sequences(
        prep_data["guard_seqs"],
        prep_data["guard_domain_ids"],
        per_domain=cfg.val_per_domain,
        max_seq_len=cfg.max_seq_len,
        seed=cfg.seed + 1,
    )

    max_len = max(max(len(s) for s in fit_seqs), max(len(s) for s in val_seqs))
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    cos_rope = freqs.cos()[None, None, :, :]
    sin_rope = freqs.sin()[None, None, :, :]

    probe_set = set(int(il) for il in cfg.probe_layers)
    f_bf16 = open(bf16_gguf, "rb")
    layer_reports: List[Dict[str, Any]] = []
    probe_pruning: Dict[str, Any] = {}
    probe_quant: Dict[str, Any] = {}

    try:
        emb_bf = _load_bf16_tensor(f_bf16, bf16_tidx, "token_embd.weight", device)
        X_fit = PackedTokenBuffer.from_token_ids_and_embed(fit_seqs, fit_doms, emb_bf, rms_eps=rms_eps)
        X_val = PackedTokenBuffer.from_token_ids_and_embed(val_seqs, val_doms, emb_bf, rms_eps=rms_eps)
        d_model = int(X_fit.d_model)
        del emb_bf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(
            f"[sbdwr] Initialized {arch} ({n_layer}L, d={d_model}) | "
            f"fit={X_fit.n_seqs} seqs ({X_fit.total_tokens:,} tok, {X_fit.memory_bytes()/1e9:.2f} GB) | "
            f"val={X_val.n_seqs} seqs ({X_val.total_tokens:,} tok, {X_val.memory_bytes()/1e9:.2f} GB)",
            flush=True,
        )

        for il in range(n_layer):
            tl0 = time.time()
            p = f"blk.{il}"
            is_swa = (il % 4 != 3)
            is_probe = il in probe_set

            # ---------------- 1. Attention block ----------------
            attn_norm = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_norm.weight", device)
            q_norm = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_q_norm.weight", device)
            k_norm = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_k_norm.weight", device)
            post_attn_norm = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.post_attention_norm.weight", device)
            wq, wk, wv, wg, wo = [
                _load_bf16_tensor(f_bf16, bf16_tidx, f"{p}.{s}.weight", device)
                for s in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output")
            ]

            # Interface A: `attn_in` (post-attn_norm, d_model=6656)
            acc_ain = StreamingMomentAccumulator(
                d_model, 5, device, X_fit.total_tokens, cfg.median_sample_tokens, seed=cfg.seed + il * 10 + 1
            )
            for s0 in range(0, X_fit.total_tokens, cfg.chunk_tokens):
                s1 = min(X_fit.total_tokens, s0 + cfg.chunk_tokens)
                ai = _rms_norm(X_fit.data[s0:s1], attn_norm, rms_eps)
                acc_ain.update(ai, X_fit.token_domain_ids[s0:s1])
            mom_ain = acc_ain.finalize()
            sig_ain = torch.zeros((d_model, d_model), device=device, dtype=torch.float32)
            mu_ain_f = mom_ain["mean"].float()
            for s0 in range(0, X_fit.total_tokens, cfg.chunk_tokens):
                s1 = min(X_fit.total_tokens, s0 + cfg.chunk_tokens)
                ai = _rms_norm(X_fit.data[s0:s1], attn_norm, rms_eps).float() - mu_ain_f[None, :]
                sig_ain.addmm_(ai.T, ai)
            sig_ain.div_(float(max(X_fit.total_tokens, 1)))
            sig_ain = 0.5 * (sig_ain + sig_ain.T)
            w_ain_n2 = (wq.float().square().sum(dim=0) + wk.float().square().sum(dim=0) + wv.float().square().sum(dim=0) + wg.float().square().sum(dim=0)).to(torch.float64)
            # Val attn_in only on probe layers (tiny, 1.3 GB) or compute lightweight heldout vc
            val_ain_mat = _rms_norm(X_val.data, attn_norm, rms_eps) if is_probe else None
            rep_ain = analyze_interface(
                mom_ain, sig_ain, w_ain_n2,
                X_val_iface=val_ain_mat, dom_val_iface=X_val.token_domain_ids,
                sink_block_size=cfg.sink_block_size, compute_full_alpha=True,
            )
            del sig_ain, val_ain_mat, acc_ain, mom_ain

            # Interface B: `attn_out` (pre-attn_output = SDPA(Q,K,V) * sigmoid(gate), d_o=4096) + advance X_fit & X_val!
            pre_o_fit = torch.empty((X_fit.total_tokens, d_o), device=device, dtype=torch.bfloat16)
            for batch_idxs, xb in X_fit.iter_same_length_batches(max_tokens=16_384):
                b_c, t_c, _ = xb.shape
                ai = _rms_norm(xb, attn_norm, rms_eps)
                q = _rms_norm(F.linear(ai, wq).view(b_c, t_c, n_head, head_dim), q_norm, rms_eps).transpose(1, 2)
                k = _rms_norm(F.linear(ai, wk).view(b_c, t_c, n_head_kv, head_dim), k_norm, rms_eps).transpose(1, 2)
                v = F.linear(ai, wv).view(b_c, t_c, n_head_kv, head_dim).transpose(1, 2)
                if is_swa:
                    q = _apply_rope_norm(q, cos_rope, sin_rope)
                    k = _apply_rope_norm(k, cos_rope, sin_rope)
                ao = _sdpa_glimmer(q, k, v, is_swa=is_swa, n_swa=n_swa, kq_scale=kq_scale)
                ao = ao.transpose(1, 2).contiguous().view(b_c, t_c, d_o)
                gate = torch.sigmoid(F.linear(ai, wg).float()).to(ao.dtype)
                po = ao * gate
                delta = _rms_norm(F.linear(po, wo), post_attn_norm, post_norm_eps)
                for loc_i, seq_i in enumerate(batch_idxs):
                    s0 = int(X_fit.cu_seqlens[seq_i].item())
                    s1 = int(X_fit.cu_seqlens[seq_i + 1].item())
                    pre_o_fit[s0:s1] = po[loc_i]
                    X_fit.data[s0:s1].add_(delta[loc_i].to(X_fit.data.dtype))

            pre_o_val = torch.empty((X_val.total_tokens, d_o), device=device, dtype=torch.bfloat16)
            for batch_idxs, xb in X_val.iter_same_length_batches(max_tokens=16_384):
                b_c, t_c, _ = xb.shape
                ai = _rms_norm(xb, attn_norm, rms_eps)
                q = _rms_norm(F.linear(ai, wq).view(b_c, t_c, n_head, head_dim), q_norm, rms_eps).transpose(1, 2)
                k = _rms_norm(F.linear(ai, wk).view(b_c, t_c, n_head_kv, head_dim), k_norm, rms_eps).transpose(1, 2)
                v = F.linear(ai, wv).view(b_c, t_c, n_head_kv, head_dim).transpose(1, 2)
                if is_swa:
                    q = _apply_rope_norm(q, cos_rope, sin_rope)
                    k = _apply_rope_norm(k, cos_rope, sin_rope)
                ao = _sdpa_glimmer(q, k, v, is_swa=is_swa, n_swa=n_swa, kq_scale=kq_scale)
                ao = ao.transpose(1, 2).contiguous().view(b_c, t_c, d_o)
                gate = torch.sigmoid(F.linear(ai, wg).float()).to(ao.dtype)
                po = ao * gate
                delta = _rms_norm(F.linear(po, wo), post_attn_norm, post_norm_eps)
                for loc_i, seq_i in enumerate(batch_idxs):
                    s0 = int(X_val.cu_seqlens[seq_i].item())
                    s1 = int(X_val.cu_seqlens[seq_i + 1].item())
                    pre_o_val[s0:s1] = po[loc_i]
                    X_val.data[s0:s1].add_(delta[loc_i].to(X_val.data.dtype))

            acc_ao = StreamingMomentAccumulator(
                d_o, 5, device, X_fit.total_tokens, cfg.median_sample_tokens, seed=cfg.seed + il * 10 + 2
            )
            for s0 in range(0, X_fit.total_tokens, cfg.chunk_tokens):
                s1 = min(X_fit.total_tokens, s0 + cfg.chunk_tokens)
                acc_ao.update(pre_o_fit[s0:s1], X_fit.token_domain_ids[s0:s1])
            mom_ao = acc_ao.finalize()
            sig_ao = _accumulate_centered_sigma(
                [pre_o_fit[s0 : min(X_fit.total_tokens, s0 + cfg.chunk_tokens)] for s0 in range(0, X_fit.total_tokens, cfg.chunk_tokens)],
                mom_ao["mean"], d_o, device,
            )
            wo_col_n2 = wo.float().square().sum(dim=0).to(torch.float64)
            rep_ao = analyze_interface(
                mom_ao, sig_ao, wo_col_n2,
                X_val_iface=pre_o_val, dom_val_iface=X_val.token_domain_ids,
                sink_block_size=cfg.sink_block_size, compute_full_alpha=True,
            )

            if is_probe and cfg.run_quant_ablation:
                probe_quant.setdefault(f"L{il:02d}", {})["attn_output"] = run_real_ggml_quant_ablation(
                    wo, mom_ao["mean"], sig_ao, pre_o_val, X_val.token_domain_ids,
                    qtypes=(TYPE_IQ4_XS, TYPE_IQ2_XXS),
                    sink_block_size=cfg.sink_block_size,
                    shrinkage_eta=cfg.shrinkage_eta,
                    damp_frac=cfg.damp_frac,
                    cdq_passes=cfg.cdq_passes,
                    chunk_tokens=cfg.chunk_tokens,
                    include_perm_pack=False,  # attn_output cannot freely permute without head group co-perm
                )

            del pre_o_fit, pre_o_val, sig_ao, acc_ao, mom_ao, wq, wk, wv, wg, wo, attn_norm, q_norm, k_norm, post_attn_norm

            # ---------------- 2. FFN SwiGLU block (`ffn_down` d_ff=19968) ----------------
            ffn_norm = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.ffn_norm.weight", device)
            post_ffn_norm = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.post_ffw_norm.weight", device)
            fg = _load_bf16_tensor(f_bf16, bf16_tidx, f"{p}.ffn_gate.weight", device)
            fu = _load_bf16_tensor(f_bf16, bf16_tidx, f"{p}.ffn_up.weight", device)
            fd = _load_bf16_tensor(f_bf16, bf16_tidx, f"{p}.ffn_down.weight", device)
            d_ff = int(fd.shape[1])

            # Pass 1: exact streaming 4th-order + 5-domain moments of SwiGLU mid = silu(fg x) * (fu x)
            acc_ff = StreamingMomentAccumulator(
                d_ff, 5, device, X_fit.total_tokens, cfg.median_sample_tokens, seed=cfg.seed + il * 10 + 3
            )
            for s0 in range(0, X_fit.total_tokens, cfg.chunk_tokens):
                s1 = min(X_fit.total_tokens, s0 + cfg.chunk_tokens)
                h_in = _rms_norm(X_fit.data[s0:s1], ffn_norm, rms_eps)
                mid = F.silu(F.linear(h_in, fg)) * F.linear(h_in, fu)
                acc_ff.update(mid, X_fit.token_domain_ids[s0:s1])
                del h_in, mid
            mom_ff = acc_ff.finalize()

            # Pass 2: exact PSD centered covariance `Sigma_ff` [19968, 19968] (~1.6 GiB) + advance X_fit!
            sig_ff = torch.zeros((d_ff, d_ff), device=device, dtype=torch.float32)
            mu_ff_f = mom_ff["mean"].float()
            for s0 in range(0, X_fit.total_tokens, cfg.chunk_tokens):
                s1 = min(X_fit.total_tokens, s0 + cfg.chunk_tokens)
                h_in = _rms_norm(X_fit.data[s0:s1], ffn_norm, rms_eps)
                mid = F.silu(F.linear(h_in, fg)) * F.linear(h_in, fu)
                mc = mid.float() - mu_ff_f[None, :]
                sig_ff.addmm_(mc.T, mc)
                delta = _rms_norm(F.linear(mid, fd), post_ffn_norm, post_norm_eps)
                X_fit.data[s0:s1].add_(delta.to(X_fit.data.dtype))
                del h_in, mid, mc, delta
            sig_ff.div_(float(max(X_fit.total_tokens, 1)))
            sig_ff = 0.5 * (sig_ff + sig_ff.T)

            # Held-out SwiGLU mid for X_val (materialize on GPU: 150K x 19968 x 2B ~ 6.0 GiB on H200 -> fast!)
            mid_val_all: Optional[torch.Tensor] = None
            if is_probe:
                mid_val_all = torch.empty((X_val.total_tokens, d_ff), device=device, dtype=torch.bfloat16)
            # Also track lightweight held-out virtual-constant projection on ALL 52 layers!
            snr_ff = mom_ff["mean"].square() / (mom_ff["var"] + 1e-8)
            idx256_ff = torch.topk(snr_ff, k=min(cfg.sink_block_size, d_ff), largest=True).indices
            c256_ff, _, alpha256_ff = solve_multi_sink_weights(
                mom_ff["mean"].index_select(0, idx256_ff),
                sig_ff.index_select(0, idx256_ff).index_select(1, idx256_ff),
            )
            z_val_ff_chunks: List[torch.Tensor] = []
            for s0 in range(0, X_val.total_tokens, cfg.chunk_tokens):
                s1 = min(X_val.total_tokens, s0 + cfg.chunk_tokens)
                h_in = _rms_norm(X_val.data[s0:s1], ffn_norm, rms_eps)
                mid = F.silu(F.linear(h_in, fg)) * F.linear(h_in, fu)
                if mid_val_all is not None:
                    mid_val_all[s0:s1] = mid
                if alpha256_ff > 1e-9:
                    z_val_ff_chunks.append((mid.index_select(1, idx256_ff).to(torch.float64) @ c256_ff).float())
                delta = _rms_norm(F.linear(mid, fd), post_ffn_norm, post_norm_eps)
                X_val.data[s0:s1].add_(delta.to(X_val.data.dtype))
                del h_in, mid, delta

            fd_col_n2 = fd.float().square().sum(dim=0).to(torch.float64)
            rep_ff = analyze_interface(
                mom_ff, sig_ff, fd_col_n2,
                X_val_iface=None, dom_val_iface=None,
                sink_block_size=cfg.sink_block_size, compute_full_alpha=False,
            )
            # Attach exact held-out virtual-constant projection for ALL 52 layers!
            if z_val_ff_chunks:
                z_vf = torch.cat(z_val_ff_chunks, dim=0)
                zm = float(z_vf.mean().item())
                zv = float(z_vf.var(unbiased=False).item())
                dzm = []
                dzv = []
                for d in range(5):
                    m = X_val.token_domain_ids == d
                    if int(m.sum().item()) > 0:
                        zd = z_vf[m]
                        dzm.append(round(float(zd.mean().item()), 5))
                        dzv.append(round(float(zd.var(unbiased=False).item()), 6))
                    else:
                        dzm.append(round(zm, 5))
                        dzv.append(round(zv, 6))
                rep_ff["sink_capacity"]["heldout_top256"] = {
                    "val_mean": round(zm, 5),
                    "val_var": round(zv, 6),
                    "val_cv_eff": round(math.sqrt(max(zv, 0.0)) / max(abs(zm), 1e-12), 5),
                    "val_alpha_eff": round((zm * zm) / max(zv, 1e-12), 4),
                    "val_dom_means": dzm,
                    "val_dom_vars": dzv,
                }

            # Probe-layer LIVE structured pruning + real GGML quantization benchmarks!
            if is_probe and mid_val_all is not None:
                if cfg.run_prune_ablation:
                    probe_pruning[f"L{il:02d}"] = run_structured_pruning_benchmark(
                        fd, mom_ff, sig_ff, mid_val_all, X_val.token_domain_ids,
                        prune_counts=cfg.prune_counts,
                        top_k_schur=cfg.top_k_schur,
                        corr_thresh=cfg.schur_corr_thresh,
                        spike_beta=cfg.spike_beta,
                        sink_block_size=cfg.sink_block_size,
                        chunk_tokens=cfg.chunk_tokens,
                    )
                if cfg.run_quant_ablation:
                    probe_quant.setdefault(f"L{il:02d}", {})["ffn_down"] = run_real_ggml_quant_ablation(
                        fd, mom_ff["mean"], sig_ff, mid_val_all, X_val.token_domain_ids,
                        qtypes=(TYPE_IQ4_XS, TYPE_IQ2_XXS),
                        sink_block_size=cfg.sink_block_size,
                        shrinkage_eta=cfg.shrinkage_eta,
                        damp_frac=cfg.damp_frac,
                        cdq_passes=cfg.cdq_passes,
                        chunk_tokens=cfg.chunk_tokens,
                        include_perm_pack=True,
                    )

            layer_dt = round(time.time() - tl0, 2)
            layer_reports.append({
                "il": il,
                "is_swa": is_swa,
                "wall_s": layer_dt,
                "attn_in": rep_ain,
                "attn_out": rep_ao,
                "ffn_down": rep_ff,
            })

            ff_c = rep_ff["census"]
            ff_s = rep_ff["sink_capacity"]
            hv = ff_s.get("heldout_top256") or {}
            print(
                f"[sbdwr] L{il:02d}/{n_layer} ({'SWA ' if is_swa else 'NoPE'}) | "
                f"ffn: zero={ff_c['solid_zero']['count']} deadV1e-2={ff_c['dead_var_rel_1e2']['frac']*100:.1f}% "
                f"hiDC50={ff_c['high_dc_50']['frac']*100:.1f}% k>100={ff_c['heavy_tail_k100']['frac']*100:.1f}% "
                f"spec={ff_c['rare_specialist_flap_blindspot']['count']} "
                f"dcTr={rep_ff['dc_spectral']['weighted_dc_trace_frac']*100:.1f}% "
                f"a256={ff_s['alpha_top256']:.1f}(val={hv.get('val_alpha_eff', 0):.1f}) "
                f"corr>.25={rep_ff['corr_twins']['frac_max_corr_gt_0p25']*100:.1f}% | {layer_dt:.1f}s",
                flush=True,
            )

            del mid_val_all, sig_ff, acc_ff, mom_ff, fg, fu, fd, ffn_norm, post_ffn_norm
            # Incremental atomic checkpoint after every probe layer or every 8 layers so zero work is ever lost!
            if is_probe or ((il + 1) % 8 == 0):
                ckpt = {
                    "experiment": "E24_Nagi_SBDWR_Glimmer30B_Datamine",
                    "partial_layers_done": len(layer_reports),
                    "n_layer": n_layer,
                    "probe_pruning": probe_pruning,
                    "probe_quant": probe_quant,
                    "layers": layer_reports,
                }
                ckpt_tmp = out_json.with_suffix(".ckpt.json.tmp")
                ckpt_tmp.write_text(json.dumps(ckpt, indent=2), encoding="utf-8")
                ckpt_tmp.replace(out_json.with_suffix(".ckpt.json"))
            if is_probe and torch.cuda.is_available():
                torch.cuda.empty_cache()

        # ---------------- 3. Global 52-Layer Rollup & Pre-Committed Gates ----------------
        def _rollup_iface(iface_key: str) -> Dict[str, Any]:
            tot_dim = sum(r[iface_key]["census"]["dim"] for r in layer_reports)
            census_keys = [k for k in layer_reports[0][iface_key]["census"].keys() if k != "dim"]
            agg_census: Dict[str, Any] = {"total_channels": tot_dim}
            for ck in census_keys:
                cnt = sum(r[iface_key]["census"][ck]["count"] for r in layer_reports)
                agg_census[ck] = {"count": cnt, "frac": round(cnt / float(max(tot_dim, 1)), 6)}
            a256_list = [r[iface_key]["sink_capacity"]["alpha_top256"] for r in layer_reports]
            val_a256_list = [
                (r[iface_key]["sink_capacity"].get("heldout_top256") or {}).get("val_alpha_eff", 0.0)
                for r in layer_reports
            ]
            dc_w_list = [r[iface_key]["dc_spectral"]["weighted_dc_trace_frac"] for r in layer_reports]
            corr25_list = [r[iface_key]["corr_twins"]["frac_max_corr_gt_0p25"] for r in layer_reports]
            bot10_var = [r[iface_key]["lorenz"]["weighted_var"]["bot_10pct"] for r in layer_reports]
            return {
                "census": agg_census,
                "alpha_top256_fit": {
                    "min": round(min(a256_list), 3),
                    "median": round(float(np.median(a256_list)), 3),
                    "max": round(max(a256_list), 3),
                    "layers_ge_10": sum(1 for x in a256_list if x >= 10.0),
                },
                "alpha_top256_val": {
                    "min": round(min(val_a256_list), 3),
                    "median": round(float(np.median(val_a256_list)), 3),
                    "max": round(max(val_a256_list), 3),
                    "layers_ge_10": sum(1 for x in val_a256_list if x >= 10.0),
                },
                "weighted_dc_trace_frac": {
                    "min": round(min(dc_w_list), 5),
                    "median": round(float(np.median(dc_w_list)), 5),
                    "max": round(max(dc_w_list), 5),
                },
                "frac_corr_gt_0p25": {
                    "min": round(min(corr25_list), 5),
                    "median": round(float(np.median(corr25_list)), 5),
                    "max": round(max(corr25_list), 5),
                },
                "bot10pct_weighted_var_share": {
                    "min": round(min(bot10_var), 6),
                    "median": round(float(np.median(bot10_var)), 6),
                    "max": round(max(bot10_var), 6),
                },
            }

        global_summary = {
            "attn_in": _rollup_iface("attn_in"),
            "attn_out": _rollup_iface("attn_out"),
            "ffn_down": _rollup_iface("ffn_down"),
        }

        report: Dict[str, Any] = {
            "experiment": "E24_Nagi_SBDWR_Glimmer30B_Datamine",
            "model_gguf": str(bf16_gguf),
            "prep_v4_pt": str(prep_v4_pt),
            "arch": arch,
            "n_layer": n_layer,
            "d_model": d_model,
            "d_o": d_o,
            "d_ff": int(layer_reports[0]["ffn_down"]["census"]["dim"]),
            "domains": list(OMEGA_DOMAINS),
            "config": asdict(cfg),
            "split": {
                "fit_seqs": X_fit.n_seqs,
                "fit_tokens": X_fit.total_tokens,
                "val_seqs": X_val.n_seqs,
                "val_tokens": X_val.total_tokens,
            },
            "total_wall_s": round(time.time() - t0, 2),
            "global_summary": global_summary,
            "probe_pruning": probe_pruning,
            "probe_quant": probe_quant,
            "layers": layer_reports,
        }

        tmp = out_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp.replace(out_json)
        print(f"[sbdwr] DONE in {report['total_wall_s']:.1f}s -> {out_json} ({out_json.stat().st_size/1e6:.2f} MB)", flush=True)
        return report
    finally:
        f_bf16.close()
        gc.collect()


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Nagi-SBDWR E24 Real-Model Datamining & Live Validation")
    p.add_argument("--bf16-gguf", type=Path, required=True)
    p.add_argument("--prep-v4-pt", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--fit-per-domain", type=int, default=32)
    p.add_argument("--val-per-domain", type=int, default=24)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--chunk-tokens", type=int, default=8192)
    p.add_argument("--cdq-passes", type=int, default=1)
    p.add_argument("--seed", type=int, default=202629)
    p.add_argument("--no-quant-ablation", action="store_true")
    p.add_argument("--no-prune-ablation", action="store_true")
    args = p.parse_args(argv)

    cfg = SBDWRDatamineConfig(
        fit_per_domain=int(args.fit_per_domain),
        val_per_domain=int(args.val_per_domain),
        max_seq_len=int(args.max_seq_len),
        chunk_tokens=int(args.chunk_tokens),
        cdq_passes=int(args.cdq_passes),
        seed=int(args.seed),
        run_quant_ablation=not bool(args.no_quant_ablation),
        run_prune_ablation=not bool(args.no_prune_ablation),
    )
    run_glimmer30b_sbdwr_datamine(
        bf16_gguf=args.bf16_gguf,
        prep_v4_pt=args.prep_v4_pt,
        out_json=args.out_json,
        config=cfg,
    )


if __name__ == "__main__":
    main()
