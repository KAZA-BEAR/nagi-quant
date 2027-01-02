"""Tier-1 Cached-Sketch Real-Codec CPU Simulator (`nagi_sim`)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from nagi_quant.apex_ldlq import (
    CDQUANT_SUPPORTED_QTYPES,
    apply_lw_shrinkage,
    cdquant_refine_ggml,
    quantize_tensor_ldlq_ggml,
)
from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    TYPE_IQ1_S,
    TYPE_IQ2_XXS,
    TYPE_NAMES,
    TYPE_Q2_K,
    TYPE_Q3_K,
    dequantize_blocks_torch,
)
from nagi_quant.qwen4_e27_compiler import quantize_e27_expert_banks_shared_h
from nagi_quant.sbdwr_q2_upgrade import derive_centered_sigma_psd
from nagi_sim.tier0_structural import get_codec_spec

FIVE_DOMAIN_NAMES: Tuple[str, ...] = (
    "fineweb",
    "harmony_math",
    "harmony_code",
    "stem",
    "agentic",
)


# ---------------------------------------------------------------------------
# 1. Compact .npz 5-Domain Layer Sketch Schema (allow_pickle=False, FP16 X_guard)
# ---------------------------------------------------------------------------


@dataclass
class LayerSketch:
    layer_idx: int
    matrix_name: str
    full_shape: Tuple[int, int]
    is_global_nope: bool
    diag_H: np.ndarray
    mu: np.ndarray
    kurtosis: np.ndarray
    corr_factors: np.ndarray
    weight_slice: np.ndarray
    row_indices: np.ndarray
    x_guard: np.ndarray
    x_guard_domains: np.ndarray
    domain_names: Tuple[str, ...] = FIVE_DOMAIN_NAMES
    sensitivity: float = 1.0

    def __post_init__(self) -> None:
        self.diag_H = np.ascontiguousarray(self.diag_H, dtype=np.float32)
        self.mu = np.ascontiguousarray(self.mu, dtype=np.float32)
        self.kurtosis = np.ascontiguousarray(self.kurtosis, dtype=np.float32)
        self.corr_factors = np.ascontiguousarray(self.corr_factors, dtype=np.float32)
        self.weight_slice = np.ascontiguousarray(self.weight_slice, dtype=np.float32)
        self.row_indices = np.ascontiguousarray(self.row_indices, dtype=np.int64)
        self.x_guard = np.ascontiguousarray(self.x_guard, dtype=np.float16)
        self.x_guard_domains = np.ascontiguousarray(self.x_guard_domains, dtype=np.int32)

        n_dom = len(self.domain_names)
        d_in = int(self.full_shape[1])
        if self.diag_H.shape != (n_dom, d_in):
            raise ValueError(f"diag_H must have shape ({n_dom}, {d_in}), got {self.diag_H.shape}")
        if self.mu.shape != (n_dom, d_in):
            raise ValueError(f"mu must have shape ({n_dom}, {d_in}), got {self.mu.shape}")
        if self.kurtosis.shape not in ((n_dom, d_in), (d_in,)):
            raise ValueError(f"kurtosis must have shape ({n_dom}, {d_in}) or ({d_in},), got {self.kurtosis.shape}")
        if self.corr_factors.ndim != 3 or self.corr_factors.shape[0] != n_dom or self.corr_factors.shape[2] != d_in:
            raise ValueError(f"corr_factors must have shape ({n_dom}, rank, {d_in}), got {self.corr_factors.shape}")
        if self.weight_slice.ndim != 2 or self.weight_slice.shape[1] != d_in:
            raise ValueError(f"weight_slice must have shape (n_rows, {d_in}), got {self.weight_slice.shape}")
        if self.row_indices.shape != (self.weight_slice.shape[0],):
            raise ValueError("row_indices length must match weight_slice rows")
        if self.x_guard.ndim != 2 or self.x_guard.shape[1] != d_in or self.x_guard.dtype != np.float16:
            raise ValueError(f"x_guard must be FP16 (n_tokens, {d_in}), got {self.x_guard.shape} {self.x_guard.dtype}")
        if self.x_guard_domains.shape != (self.x_guard.shape[0],):
            raise ValueError("x_guard_domains length must match x_guard n_tokens")

    def reconstruct_domain_hessians(self, device: Optional[torch.device] = None) -> List[torch.Tensor]:
        """Reconstruct guaranteed-PSD per-domain second-moment Hessians `H_d = Sigma_d + mu_d mu_d^T`."""
        dev = device or torch.device("cpu")
        n_dom, _, d_in = self.corr_factors.shape
        out: List[torch.Tensor] = []
        for d in range(n_dom):
            mu_d = torch.from_numpy(self.mu[d]).to(device=dev, dtype=torch.float64)
            dh_d = torch.from_numpy(self.diag_H[d]).to(device=dev, dtype=torch.float64)
            var_d = (dh_d - mu_d.square()).clamp_min(0.0)
            std_d = var_d.sqrt()

            # V has shape [d_in, rank]
            V = torch.from_numpy(self.corr_factors[d].T).to(device=dev, dtype=torch.float64)
            row_n2 = V.square().sum(dim=1)
            scale_down = torch.where(row_n2 > 1.0, 1.0 / row_n2.clamp_min(1.0).sqrt(), torch.ones_like(row_n2))
            Vn = V * scale_down[:, None]
            rem_diag = (1.0 - Vn.square().sum(dim=1)).clamp_min(0.0)
            R_d = (Vn @ Vn.T) + torch.diag(rem_diag)

            Sigma_d = (std_d[:, None] * R_d) * std_d[None, :]
            H_d = Sigma_d + torch.outer(mu_d, mu_d)
            H_d = 0.5 * (H_d + H_d.T)
            out.append(H_d.float())
        return out


def build_layer_sketch(
    *,
    layer_idx: int,
    matrix_name: str,
    W: Union[np.ndarray, torch.Tensor],
    domain_activations: Sequence[Union[np.ndarray, torch.Tensor]],
    is_global_nope: Optional[bool] = None,
    nope_stride: int = 4,
    rank: int = 8,
    max_weight_rows: int = 96,
    n_guard_tokens: int = 2048,
    domain_names: Tuple[str, ...] = FIVE_DOMAIN_NAMES,
    sensitivity: float = 1.0,
) -> LayerSketch:
    """Build a compact 5-domain LayerSketch directly from weight matrix W and 5-domain activations."""
    W_np = W.detach().cpu().float().numpy() if isinstance(W, torch.Tensor) else np.asarray(W, dtype=np.float32)
    d_out, d_in = int(W_np.shape[0]), int(W_np.shape[1])
    n_dom = len(domain_names)
    if len(domain_activations) != n_dom:
        raise ValueError(f"Expected {n_dom} domain activation tensors, got {len(domain_activations)}")

    eff_nope = bool(is_global_nope) if is_global_nope is not None else (layer_idx % nope_stride == nope_stride - 1)
    eff_rank = min(int(rank), d_in)

    diag_H = np.empty((n_dom, d_in), dtype=np.float32)
    mu = np.empty((n_dom, d_in), dtype=np.float32)
    kurt = np.empty((n_dom, d_in), dtype=np.float32)
    factors = np.zeros((n_dom, eff_rank, d_in), dtype=np.float32)

    guard_chunks: List[np.ndarray] = []
    guard_doms: List[np.ndarray] = []
    per_dom_guard = max(1, n_guard_tokens // n_dom)

    for d, x_raw in enumerate(domain_activations):
        X = x_raw.detach().cpu().float().numpy() if isinstance(x_raw, torch.Tensor) else np.asarray(x_raw, dtype=np.float32)
        X64 = X.astype(np.float64)
        mu_d = X64.mean(axis=0)
        dh_d = (X64 * X64).mean(axis=0)
        xc = X64 - mu_d[None, :]
        var_d = np.maximum(dh_d - mu_d * mu_d, 1e-12)
        m4_d = (xc ** 4).mean(axis=0)
        kurt_d = m4_d / (var_d * var_d)

        diag_H[d] = dh_d.astype(np.float32)
        mu[d] = mu_d.astype(np.float32)
        kurt[d] = kurt_d.astype(np.float32)

        # Top-rank correlation eigen-factors via thin SVD of standardized centered activations
        xz = xc / np.sqrt(var_d)[None, :]
        _, svals, vt = np.linalg.svd(xz / math.sqrt(max(X64.shape[0], 1)), full_matrices=False)
        k_use = min(eff_rank, vt.shape[0])
        s_clamp = np.minimum(svals[:k_use], 1.0)
        factors[d, :k_use, :] = (s_clamp[:, None] * vt[:k_use, :]).astype(np.float32)

        # High-leverage + stratified token selection for FP16 X_guard
        lev = np.sum(xz * xz, axis=1)
        k_take = min(X.shape[0], per_dom_guard if d < n_dom - 1 else max(1, n_guard_tokens - sum(len(c) for c in guard_chunks)))
        k_hi = k_take // 2
        order = np.argsort(lev)[::-1]
        hi_idx = order[:k_hi]
        rem_idx = order[k_hi:]
        if len(rem_idx) > 0 and (k_take - k_hi) > 0:
            strat_pos = np.linspace(0, len(rem_idx) - 1, num=min(len(rem_idx), k_take - k_hi), dtype=np.int64)
            sel_idx = np.concatenate([hi_idx, rem_idx[strat_pos]])
        else:
            sel_idx = hi_idx
        guard_chunks.append(X[sel_idx].astype(np.float16))
        guard_doms.append(np.full(len(sel_idx), d, dtype=np.int32))

    if d_out <= max_weight_rows:
        row_idx = np.arange(d_out, dtype=np.int64)
    else:
        row_norms = np.linalg.norm(W_np, axis=1)
        order_r = np.argsort(row_norms)
        pos = np.linspace(0, d_out - 1, num=max_weight_rows, dtype=np.int64)
        row_idx = np.sort(order_r[pos]).astype(np.int64)

    return LayerSketch(
        layer_idx=int(layer_idx),
        matrix_name=str(matrix_name),
        full_shape=(d_out, d_in),
        is_global_nope=eff_nope,
        diag_H=diag_H,
        mu=mu,
        kurtosis=kurt,
        corr_factors=factors,
        weight_slice=W_np[row_idx],
        row_indices=row_idx,
        x_guard=np.concatenate(guard_chunks, axis=0).astype(np.float16),
        x_guard_domains=np.concatenate(guard_doms, axis=0).astype(np.int32),
        domain_names=tuple(domain_names),
        sensitivity=float(sensitivity),
    )


def save_tier1_sketch(
    path: Union[str, Path],
    sketches: Union[LayerSketch, Sequence[LayerSketch]],
) -> Path:
    """Save one or more LayerSketch entries into a pickle-free compressed `.npz` archive."""
    sketch_list = [sketches] if isinstance(sketches, LayerSketch) else list(sketches)
    if not sketch_list:
        raise ValueError("sketches must be non-empty")

    manifest: List[Dict[str, Any]] = []
    arrays: Dict[str, np.ndarray] = {}
    for idx, sk in enumerate(sketch_list):
        prefix = f"s{idx}_"
        manifest.append({
            "idx": idx,
            "layer_idx": int(sk.layer_idx),
            "matrix_name": sk.matrix_name,
            "full_shape": list(sk.full_shape),
            "is_global_nope": bool(sk.is_global_nope),
            "domain_names": list(sk.domain_names),
            "sensitivity": float(sk.sensitivity),
        })
        arrays[prefix + "diag_H"] = np.ascontiguousarray(sk.diag_H, dtype=np.float32)
        arrays[prefix + "mu"] = np.ascontiguousarray(sk.mu, dtype=np.float32)
        arrays[prefix + "kurtosis"] = np.ascontiguousarray(sk.kurtosis, dtype=np.float32)
        arrays[prefix + "corr_factors"] = np.ascontiguousarray(sk.corr_factors, dtype=np.float32)
        arrays[prefix + "weight_slice"] = np.ascontiguousarray(sk.weight_slice, dtype=np.float32)
        arrays[prefix + "row_indices"] = np.ascontiguousarray(sk.row_indices, dtype=np.int64)
        arrays[prefix + "x_guard"] = np.ascontiguousarray(sk.x_guard, dtype=np.float16)
        arrays[prefix + "x_guard_domains"] = np.ascontiguousarray(sk.x_guard_domains, dtype=np.int32)

    manifest_bytes = json.dumps({"schema": "nagi_sim_tier1_v4", "entries": manifest}).encode("utf-8")
    arrays["manifest_utf8"] = np.frombuffer(manifest_bytes, dtype=np.uint8).copy()

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    return out_path


def load_tier1_sketch(path: Union[str, Path]) -> List[LayerSketch]:
    """Load LayerSketch archive with `allow_pickle=False`, preserving exact FP16 `x_guard`."""
    p = Path(path)
    with np.load(p, allow_pickle=False) as archive:
        if "manifest_utf8" not in archive:
            raise ValueError(f"Missing manifest_utf8 in Tier-1 sketch archive {p}")
        meta = json.loads(bytes(archive["manifest_utf8"]).decode("utf-8"))
        if meta.get("schema") != "nagi_sim_tier1_v4":
            raise ValueError(f"Unsupported Tier-1 sketch schema: {meta.get('schema')!r}")
        out: List[LayerSketch] = []
        for entry in meta["entries"]:
            idx = int(entry["idx"])
            prefix = f"s{idx}_"
            xg = archive[prefix + "x_guard"]
            if xg.dtype != np.float16:
                raise ValueError(f"Expected FP16 x_guard in archive, got {xg.dtype}")
            out.append(
                LayerSketch(
                    layer_idx=int(entry["layer_idx"]),
                    matrix_name=str(entry["matrix_name"]),
                    full_shape=(int(entry["full_shape"][0]), int(entry["full_shape"][1])),
                    is_global_nope=bool(entry["is_global_nope"]),
                    diag_H=archive[prefix + "diag_H"],
                    mu=archive[prefix + "mu"],
                    kurtosis=archive[prefix + "kurtosis"],
                    corr_factors=archive[prefix + "corr_factors"],
                    weight_slice=archive[prefix + "weight_slice"],
                    row_indices=archive[prefix + "row_indices"],
                    x_guard=xg,
                    x_guard_domains=archive[prefix + "x_guard_domains"],
                    domain_names=tuple(str(x) for x in entry["domain_names"]),
                    sensitivity=float(entry.get("sensitivity", 1.0)),
                )
            )
    return out


# ---------------------------------------------------------------------------
# 2. Bit-Exact Real-Codec GGML Quantize-Dequantize Wrapper (Unclamped, Honest)
# ---------------------------------------------------------------------------


@torch.no_grad()
def quantize_dequantize_ggml(
    W: torch.Tensor,
    H: Optional[torch.Tensor],
    qtype: Union[int, str],
    *,
    shrinkage_eta: float = 0.28,
    cdq_passes: int = 2,
    damp_frac: float = 0.01,
    diagonal_only: bool = False,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Quantize W into bit-exact stock GGML bytes and verify exact dequantization parity."""
    if W.ndim != 2:
        raise ValueError(f"W must be 2D [d_out, d_in], got {tuple(W.shape)}")
    spec = get_codec_spec(qtype)
    qid = spec.qtype_id
    bsz, bbytes = BLOCK_SPECS_ALL[qid]
    d_out, d_in = int(W.shape[0]), int(W.shape[1])
    if d_in % bsz != 0:
        raise ValueError(f"W d_in={d_in} not divisible by {spec.name} block_size={bsz}")

    dev = W.device
    Wf = W.float()
    if H is None:
        H_use = torch.eye(d_in, device=dev, dtype=torch.float32)
        eff_diag = True
    else:
        if H.shape != (d_in, d_in):
            raise ValueError(f"H must have shape ({d_in}, {d_in}), got {tuple(H.shape)}")
        H_use = torch.diag(H.float().diagonal().clamp_min(1e-10)) if diagonal_only else 0.5 * (H.float() + H.float().T)
        eff_diag = bool(diagonal_only)

    eff_eta = 1.0 if eff_diag else float(shrinkage_eta)
    if not (0.0 <= eff_eta <= 1.0):
        raise ValueError(f"shrinkage_eta must lie in [0, 1], got {shrinkage_eta}")

    if qid in (TYPE_IQ1_S, TYPE_Q2_K, TYPE_Q3_K):
        H_sh = H_use if (eff_diag or eff_eta <= 0.0) else apply_lw_shrinkage(H_use, eff_eta)
        res = quantize_e27_expert_banks_shared_h(
            [(Wf.unsqueeze(0), qid, True)],
            H_sh.unsqueeze(0),
            cdq_passes=int(cdq_passes),
            damp_frac=float(damp_frac),
            diagonal_only=eff_diag,
        )
        wq_3d, raw_4d = res[0]
        if raw_4d is None:
            raise RuntimeError(f"Packer returned None raw bytes for {spec.name}")
        wq = wq_3d.squeeze(0)
        raw_u8 = np.ascontiguousarray(raw_4d, dtype=np.uint8).reshape(-1, bbytes)
    else:
        raw_flat, wq = quantize_tensor_ldlq_ggml(
            Wf,
            H_use,
            qid,
            damp_frac=float(damp_frac),
            use_block_order=True,
            subblock_ldlq=(bsz == 256),
            shrinkage_eta=eff_eta,
        )
        if cdq_passes > 0 and qid in CDQUANT_SUPPORTED_QTYPES:
            raw_flat, wq = cdquant_refine_ggml(
                Wf,
                wq.float(),
                raw_flat,
                H_use,
                None,
                qid,
                n_passes=int(cdq_passes),
                alpha_asym=0.0,
                damp_frac=float(damp_frac),
                shrinkage_eta=eff_eta,
            )
        raw_u8 = np.ascontiguousarray(raw_flat, dtype=np.uint8).reshape(-1, bbytes)

    expected_blocks = d_out * (d_in // bsz)
    if raw_u8.shape != (expected_blocks, bbytes):
        raise RuntimeError(f"Packed block shape {raw_u8.shape} != expected ({expected_blocks}, {bbytes})")

    wq_deq = dequantize_blocks_torch(raw_u8, qid, device=dev, out_dtype=torch.float32).reshape(d_out, d_in)
    max_diff = float((wq.float() - wq_deq).abs().max().item())
    if max_diff > 1e-4:
        raise RuntimeError(f"GGML dequant parity mismatch on {TYPE_NAMES[qid]}: max_diff={max_diff}")
    return raw_u8.reshape(-1), wq_deq


@torch.no_grad()
def quadratic_rel_mse(W_ref: torch.Tensor, W_cand: torch.Tensor, H: torch.Tensor) -> float:
    """Exact FP64 relative Hessian-weighted quadratic distortion `tr(dW H dW^T) / tr(W H W^T)`."""
    dW = (W_cand.to(torch.float64) - W_ref.to(torch.float64))
    W64 = W_ref.to(torch.float64)
    H64 = 0.5 * (H.to(torch.float64) + H.to(torch.float64).T)
    num = float(((dW @ H64) * dW).sum().item())
    den = max(float(((W64 @ H64) * W64).sum().item()), 1e-18)
    return num / den


# ---------------------------------------------------------------------------
# 3. T25g P18: Centered V<->O Range Homogenization + Intra-Head Subblock-32 Schur
# ---------------------------------------------------------------------------


@torch.no_grad()
def simulate_p18_vo_sub32(
    W_o: torch.Tensor,
    H_cal: torch.Tensor,
    mu_cal: torch.Tensor,
    *,
    H_eval: Optional[torch.Tensor] = None,
    qtype: Union[int, str] = TYPE_IQ2_XXS,
    n_head: Optional[int] = None,
    n_head_kv: Optional[int] = None,
    head_dim: int = 128,
    sink_subblock_cols: int = 32,
    s_min: float = 0.50,
    s_body_min: float = 0.75,
    s_max: float = 1.33,
    gamma: float = 0.25,
    shrinkage_eta: float = 0.30,
    schur_damp: float = 0.02,
    cdq_passes: int = 2,
) -> Dict[str, Any]:
    """Simulate T25g P18 (`s_S* = clip(M_R / M_S, s_min, s_max)` + Centered-Sigma Subblock-32 Block-Schur).

    Compares bit-exact real-codec `P18` directly against uncentered `E25` Wreath+SNR32 and stock `Q1`
    with zero ratio clamps and zero fudge factors.
    """
    if W_o.ndim != 2:
        raise ValueError(f"W_o must be 2D, got {tuple(W_o.shape)}")
    d_out, d_in = int(W_o.shape[0]), int(W_o.shape[1])
    if d_in % 256 != 0 or d_in % head_dim != 0:
        raise ValueError(f"d_in={d_in} must be divisible by both 256 and head_dim={head_dim}")
    if sink_subblock_cols <= 0 or sink_subblock_cols >= head_dim or sink_subblock_cols % 32 != 0:
        raise ValueError(f"sink_subblock_cols must be a multiple of 32 in (0, {head_dim}), got {sink_subblock_cols}")

    nh = int(n_head) if n_head is not None else (d_in // head_dim)
    if nh * head_dim != d_in:
        raise ValueError(f"n_head={nh} * head_dim={head_dim} != d_in={d_in}")
    nkv = int(n_head_kv) if n_head_kv is not None else nh
    if nh % nkv != 0:
        raise ValueError(f"n_head={nh} must be divisible by n_head_kv={nkv}")
    g_rep = nh // nkv

    dev = W_o.device
    Wf = W_o.float()
    Hc = 0.5 * (H_cal.to(device=dev, dtype=torch.float32) + H_cal.to(device=dev, dtype=torch.float32).T)
    muc = mu_cal.to(device=dev, dtype=torch.float32)
    Hev = H_eval.to(device=dev, dtype=torch.float32) if H_eval is not None else Hc
    Sigma_c = derive_centered_sigma_psd(Hc, muc)

    # 1. Baseline Q1 (unpermuted, uncentered H_cal)
    raw_q1, wq_q1 = quantize_dequantize_ggml(Wf, Hc, qtype, shrinkage_eta=shrinkage_eta, cdq_passes=cdq_passes)
    mse_q1 = quadratic_rel_mse(Wf, wq_q1, Hev)

    # Intra-head KV-group-shared DC-Sink SNR permutation packing top-32 sinks into cols 0..31 of each head
    var_3d = Sigma_c.diagonal().clamp_min(0.0).reshape(nkv, g_rep, head_dim)
    mu_3d = muc.reshape(nkv, g_rep, head_dim)
    mean_h = max(float((mu_3d.square() + var_3d).mean().item()), 1e-30)
    snr_kv = (mu_3d.square() / (var_3d + 1e-6 * mean_h)).mean(dim=1)  # [nkv, head_dim]

    perm_parts: List[torch.Tensor] = []
    sink_mask_perm = torch.zeros(d_in, device=dev, dtype=torch.bool)
    for kv_i in range(nkv):
        sub_order = torch.argsort(snr_kv[kv_i], descending=True, stable=True)
        for g_i in range(g_rep):
            h_idx = kv_i * g_rep + g_i
            c0 = h_idx * head_dim
            perm_parts.append(c0 + sub_order)
            sink_mask_perm[c0 : c0 + sink_subblock_cols] = True
    perm = torch.cat(perm_parts, dim=0)
    inv_perm = torch.argsort(perm)

    # 2. Uncentered E25 baseline: KV-group-shared uncentered x_rms = sqrt(diag(H_cal)), no Centered-Sigma, no Block-Schur
    wo_4d = Wf.reshape(d_out, nkv, g_rep, head_dim)
    wo_rms_kv = wo_4d.square().mean(dim=(0, 2)).clamp_min(1e-12).sqrt()  # [nkv, head_dim]
    x_uncent_kv = Hc.diagonal().clamp_min(1e-12).reshape(nkv, g_rep, head_dim).mean(dim=1).sqrt()
    ratio_e25_kv = (x_uncent_kv / wo_rms_kv).pow(float(gamma))
    s_e25_kv = (ratio_e25_kv / ratio_e25_kv.median().clamp_min(1e-12)).clamp(float(s_body_min), float(s_max))
    s_e25_full = s_e25_kv[:, None, :].expand(nkv, g_rep, head_dim).reshape(d_in)

    W_e25_p = (Wf * s_e25_full[None, :])[:, perm]
    inv_s_e25_p = (1.0 / s_e25_full)[perm]
    H_e25_p = Hc[perm][:, perm] * inv_s_e25_p[:, None] * inv_s_e25_p[None, :]
    raw_e25, wq_e25_p = quantize_dequantize_ggml(W_e25_p, H_e25_p, qtype, shrinkage_eta=0.28, cdq_passes=1)
    wq_e25 = (wq_e25_p[:, inv_perm]) / s_e25_full[None, :]
    mse_e25 = quadratic_rel_mse(Wf, wq_e25, Hev)

    # 3. T25g P18:
    # Step 3a: Centered-Sigma body scale s_R & unpolluted body quantization (sink subblocks zeroed during body pass)
    sig_std_kv = var_3d.mean(dim=1).clamp_min(1e-12).sqrt()
    ratio_body_kv = (sig_std_kv / wo_rms_kv).pow(float(gamma))
    s_body_kv = (ratio_body_kv / ratio_body_kv.median().clamp_min(1e-12)).clamp(float(s_body_min), float(s_max))
    s_init_full = s_body_kv[:, None, :].expand(nkv, g_rep, head_dim).reshape(d_in)

    s_idx = torch.nonzero(sink_mask_perm, as_tuple=False).squeeze(-1)
    r_idx = torch.nonzero(~sink_mask_perm, as_tuple=False).squeeze(-1)

    W_p0 = Wf[:, perm]
    H_p0 = Hc[perm][:, perm]
    mu_p0 = muc[perm]
    Sig_p0 = derive_centered_sigma_psd(H_p0, mu_p0)

    s_body_p = s_init_full[perm]
    inv_sb_p = 1.0 / s_body_p
    W_body_only = torch.zeros_like(W_p0)
    W_body_only[:, r_idx] = W_p0[:, r_idx] * s_body_p[None, r_idx]
    Sig_body_scaled = Sig_p0 * inv_sb_p[:, None] * inv_sb_p[None, :]
    _, wq_body_scaled = quantize_dequantize_ggml(
        W_body_only,
        Sig_body_scaled,
        qtype,
        shrinkage_eta=shrinkage_eta,
        cdq_passes=cdq_passes,
    )
    wq_R_unscaled = wq_body_scaled[:, r_idx] * inv_sb_p[None, r_idx]

    # Step 3b: Exact FP64 Block-Schur residual absorption W_S* = W_S - dW_R H_RS (H_SS + lambda I)^{-1}
    dW_R = (wq_R_unscaled - W_p0[:, r_idx]).to(torch.float64)
    H_SS = H_p0[s_idx][:, s_idx].to(torch.float64)
    H_RS = H_p0[r_idx][:, s_idx].to(torch.float64)
    lam = max(float(schur_damp) * float(H_SS.diagonal().clamp_min(0.0).mean().item()), 1e-10)
    eye_s = torch.eye(int(s_idx.numel()), device=dev, dtype=torch.float64)
    L_ss = torch.linalg.cholesky(0.5 * (H_SS + H_SS.T) + lam * eye_s)
    schur_shift = torch.cholesky_solve((dW_R @ H_RS).T, L_ss).T.float()
    W_S_star = W_p0[:, s_idx] - schur_shift

    # Step 3c: Closed-form T25g Range Homogenization s_S* = clip(M_R / M_S, s_min, s_max) shared per KV group!
    W_R_scaled = W_p0[:, r_idx] * s_body_p[None, r_idx]
    W_R_by_kv = W_R_scaled.reshape(d_out, nkv, g_rep, head_dim - sink_subblock_cols)
    W_S_star_by_kv = W_S_star.reshape(d_out, nkv, g_rep, sink_subblock_cols)

    s_p18_perm = s_body_p.clone()
    s_sink_stars: List[float] = []
    for kv_i in range(nkv):
        body_col_peaks = W_R_by_kv[:, kv_i].abs().amax(dim=(0, 1)).clamp_min(1e-8)
        m_r = float(torch.quantile(body_col_peaks, 0.75).item())
        sink_col_peaks = W_S_star_by_kv[:, kv_i].abs().amax(dim=(0, 1)).clamp_min(1e-8)
        s_s_star = (m_r / sink_col_peaks).clamp(float(s_min), float(s_max))
        s_sink_stars.extend(s_s_star.tolist())
        for g_i in range(g_rep):
            h_idx = kv_i * g_rep + g_i
            c0 = h_idx * head_dim
            s_p18_perm[c0 : c0 + sink_subblock_cols] = s_s_star

    # Step 3d: Final bit-exact GGML superblock quantization on range-homogenized post-Schur target
    inv_s_p18_perm = 1.0 / s_p18_perm
    W_homog_target = torch.empty_like(W_p0)
    W_homog_target[:, r_idx] = wq_R_unscaled * s_p18_perm[None, r_idx]
    W_homog_target[:, s_idx] = W_S_star * s_p18_perm[None, s_idx]
    H_homog = H_p0 * inv_s_p18_perm[:, None] * inv_s_p18_perm[None, :]

    raw_p18, wq_p18_p = quantize_dequantize_ggml(
        W_homog_target,
        H_homog,
        qtype,
        shrinkage_eta=shrinkage_eta,
        cdq_passes=cdq_passes,
    )
    wq_p18_unscaled_perm = wq_p18_p * inv_s_p18_perm[None, :]
    wq_p18 = wq_p18_unscaled_perm[:, inv_perm]
    mse_p18 = quadratic_rel_mse(Wf, wq_p18, Hev)

    return {
        "q1_rel_mse": mse_q1,
        "e25_uncentered_rel_mse": mse_e25,
        "p18_rel_mse": mse_p18,
        "p18_over_q1_ratio": mse_p18 / max(mse_q1, 1e-18),
        "p18_over_e25_ratio": mse_p18 / max(mse_e25, 1e-18),
        "e25_over_q1_ratio": mse_e25 / max(mse_q1, 1e-18),
        "p18_beats_q1": bool(mse_p18 < mse_q1),
        "p18_beats_e25": bool(mse_p18 < mse_e25),
        "mean_sink_scale_e25": float(s_e25_full[perm][s_idx].mean().item()),
        "mean_sink_scale_p18": float(np.mean(s_sink_stars)),
        "min_sink_scale_p18": float(np.min(s_sink_stars)),
        "max_sink_scale_p18": float(np.max(s_sink_stars)),
        "raw_q1": raw_q1,
        "raw_e25": raw_e25,
        "raw_p18": raw_p18,
        "wq_q1": wq_q1,
        "wq_e25": wq_e25,
        "wq_p18": wq_p18,
    }


# ---------------------------------------------------------------------------
# 4. T25b: 5-Domain Vector Minimax Feasibility & Waterbed Guard
# ---------------------------------------------------------------------------


def compute_dual_domain_midpoint_feasibility(
    e0_min: float,
    e1_min: float,
    s0: float,
    s1: float,
    b0: float,
    b1: float,
    *,
    u_candidate: Optional[float] = None,
) -> Dict[str, Any]:
    """Exact T25b constructive dual-domain simultaneous dominance `s0*s1 < s1*g0 + s0*g1` & midpoint `u_mid`."""
    for nm, val in (("e0_min", e0_min), ("e1_min", e1_min), ("s0", s0), ("s1", s1), ("b0", b0), ("b1", b1)):
        if not math.isfinite(val):
            raise ValueError(f"{nm} must be finite, got {val}")
    if s0 <= 0.0 or s1 <= 0.0:
        raise ValueError(f"Slopes s0 and s1 must be > 0, got s0={s0}, s1={s1}")

    g0 = float(b0) - float(e0_min)
    g1 = float(b1) - float(e1_min)
    lhs = float(s0) * float(s1)
    rhs = float(s1) * g0 + float(s0) * g1
    feasible = bool(lhs < rhs)

    u_lo = 1.0 - (g1 / float(s1))
    u_hi = g0 / float(s0)
    u_mid = 0.5 * (u_lo + u_hi)
    e0_mid = float(e0_min) + float(s0) * u_mid
    e1_mid = float(e1_min) + float(s1) * (1.0 - u_mid)

    over_tilted_false_rejection = False
    e0_cand: Optional[float] = None
    e1_cand: Optional[float] = None
    if u_candidate is not None:
        u_c = float(u_candidate)
        e0_cand = float(e0_min) + float(s0) * u_c
        e1_cand = float(e1_min) + float(s1) * (1.0 - u_c)
        over_tilted_false_rejection = bool(feasible and (e1_cand < b1) and (e0_cand >= b0))

    return {
        "g0": g0,
        "g1": g1,
        "s0_mul_s1": lhs,
        "s1_g0_plus_s0_g1": rhs,
        "simultaneous_win_feasible": feasible,
        "true_pareto_waterbed_wall": not feasible,
        "u_lower": u_lo,
        "u_upper": u_hi,
        "u_mid": u_mid,
        "e0_at_u_mid": e0_mid,
        "e1_at_u_mid": e1_mid,
        "u_mid_wins_both": bool((e0_mid < b0) and (e1_mid < b1)),
        "u_candidate": u_candidate,
        "e0_at_u_candidate": e0_cand,
        "e1_at_u_candidate": e1_cand,
        "over_tilted_false_rejection": over_tilted_false_rejection,
    }


def evaluate_multidomain_minimax(
    cand_domain_losses: Sequence[float],
    base_domain_losses: Sequence[float],
    *,
    max_ratio_tol: float = 1.00,
    domain_names: Sequence[str] = FIVE_DOMAIN_NAMES,
    dual_domain_params: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """T25b 5-domain vector minimax guard (`max_d S_d(cand) / S_d(base) <= 1.00`) + dual-domain midpoint check."""
    if not cand_domain_losses or len(cand_domain_losses) != len(base_domain_losses):
        raise ValueError("cand_domain_losses and base_domain_losses must be non-empty and equal length")
    if max_ratio_tol <= 0.0 or not math.isfinite(max_ratio_tol):
        raise ValueError(f"max_ratio_tol must be finite and > 0, got {max_ratio_tol}")

    ratios: List[float] = []
    for i, (c_val, b_val) in enumerate(zip(cand_domain_losses, base_domain_losses)):
        if not (math.isfinite(c_val) and math.isfinite(b_val)) or c_val < 0.0 or b_val <= 0.0:
            raise ValueError(f"Invalid domain loss pair at index {i}: cand={c_val}, base={b_val}")
        ratios.append(float(c_val) / float(b_val))

    max_ratio = max(ratios)
    worst_idx = int(np.argmax(ratios))
    worst_name = str(domain_names[worst_idx]) if worst_idx < len(domain_names) else f"domain_{worst_idx}"
    regressed_indices = [i for i, r in enumerate(ratios) if r > max_ratio_tol]
    scalar_sum_ratio = sum(float(x) for x in cand_domain_losses) / sum(float(x) for x in base_domain_losses)
    passed = bool(max_ratio <= max_ratio_tol)
    waterbed_detected = bool((scalar_sum_ratio < 1.0) and (not passed))

    dual_feas: Optional[Dict[str, Any]] = None
    if dual_domain_params is not None:
        dual_feas = compute_dual_domain_midpoint_feasibility(
            e0_min=float(dual_domain_params["e0_min"]),
            e1_min=float(dual_domain_params["e1_min"]),
            s0=float(dual_domain_params["s0"]),
            s1=float(dual_domain_params["s1"]),
            b0=float(dual_domain_params["b0"]),
            b1=float(dual_domain_params["b1"]),
            u_candidate=dual_domain_params.get("u_candidate"),
        )

    return {
        "passed": passed,
        "max_domain_ratio": max_ratio,
        "max_ratio_tol": float(max_ratio_tol),
        "worst_domain_idx": worst_idx,
        "worst_domain_name": worst_name,
        "domain_ratios": ratios,
        "regressed_domain_indices": regressed_indices,
        "scalar_pooled_ratio": scalar_sum_ratio,
        "waterbed_detected": waterbed_detected,
        "dual_domain_feasibility": dual_feas,
    }


# ---------------------------------------------------------------------------
# 5. T21d: Single-Layer X_guard Tokenwise p99.9 & L_max Split NoPE-Safe Screen
# ---------------------------------------------------------------------------


@torch.no_grad()
def screen_x_guard_tails(
    W_ref: Optional[torch.Tensor] = None,
    W_cand: Optional[torch.Tensor] = None,
    W_base: Optional[torch.Tensor] = None,
    x_guard: Optional[Union[np.ndarray, torch.Tensor]] = None,
    *,
    is_global_nope: Optional[bool] = None,
    layer_idx: Optional[int] = None,
    nope_stride: int = 4,
    p999_tol_nope: float = 1.05,
    p999_tol_swa: float = 1.15,
    l_max_tol: float = 1.15,
    mean_tol: float = 1.00,
    cand_token_errors: Optional[Union[np.ndarray, torch.Tensor]] = None,
    base_token_errors: Optional[Union[np.ndarray, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """T21d tokenwise `p99.9` & `L_max` screen with split Global-NoPE (`<= 1.05`) vs SWA (`<= 1.15`) guard."""
    if p999_tol_nope <= 0.0 or p999_tol_nope > 1.05:
        raise ValueError(f"Global NoPE p999_tol must satisfy 0 < tol <= 1.05, got {p999_tol_nope}")
    if p999_tol_swa <= 0.0 or p999_tol_swa > 1.15:
        raise ValueError(f"SWA p999_tol must satisfy 0 < tol <= 1.15, got {p999_tol_swa}")
    if l_max_tol <= 0.0 or mean_tol <= 0.0:
        raise ValueError("l_max_tol and mean_tol must be > 0")

    if is_global_nope is not None:
        eff_nope = bool(is_global_nope)
    elif layer_idx is not None:
        eff_nope = (int(layer_idx) % int(nope_stride) == int(nope_stride) - 1)
    else:
        raise ValueError("Must provide either is_global_nope or layer_idx")

    eff_p999_tol = float(p999_tol_nope) if eff_nope else float(p999_tol_swa)

    if cand_token_errors is not None and base_token_errors is not None:
        err_c = (
            cand_token_errors.detach().cpu().to(torch.float64).numpy()
            if isinstance(cand_token_errors, torch.Tensor)
            else np.asarray(cand_token_errors, dtype=np.float64)
        ).reshape(-1)
        err_b = (
            base_token_errors.detach().cpu().to(torch.float64).numpy()
            if isinstance(base_token_errors, torch.Tensor)
            else np.asarray(base_token_errors, dtype=np.float64)
        ).reshape(-1)
    else:
        if W_ref is None or W_cand is None or W_base is None or x_guard is None:
            raise ValueError("Provide either (W_ref, W_cand, W_base, x_guard) or (cand_token_errors, base_token_errors)")
        xg_t = (
            x_guard.to(device=W_ref.device, dtype=torch.float32)
            if isinstance(x_guard, torch.Tensor)
            else torch.from_numpy(np.asarray(x_guard)).to(device=W_ref.device, dtype=torch.float32)
        )
        y_ref = xg_t @ W_ref.float().T
        err_c = (xg_t @ W_cand.float().T - y_ref).to(torch.float64).square().sum(dim=-1).cpu().numpy()
        err_b = (xg_t @ W_base.float().T - y_ref).to(torch.float64).square().sum(dim=-1).cpu().numpy()

    if err_c.size == 0 or err_c.shape != err_b.shape:
        raise ValueError(f"Token error arrays must be non-empty and equal shape, got {err_c.shape} vs {err_b.shape}")

    mean_c, mean_b = float(np.mean(err_c)), max(float(np.mean(err_b)), 1e-30)
    p999_c, p999_b = float(np.quantile(err_c, 0.999)), max(float(np.quantile(err_b, 0.999)), 1e-30)
    lmax_c, lmax_b = float(np.max(err_c)), max(float(np.max(err_b)), 1e-30)

    mean_ratio = mean_c / mean_b
    p999_ratio = p999_c / p999_b
    l_max_ratio = lmax_c / lmax_b

    reasons: List[str] = []
    if mean_ratio > mean_tol:
        reasons.append(f"mean_ratio={mean_ratio:.4f}>{mean_tol:.4f}")
    if p999_ratio > eff_p999_tol:
        layer_tag = "global_nope" if eff_nope else "swa"
        reasons.append(f"{layer_tag}_p999_spike={p999_ratio:.4f}>{eff_p999_tol:.4f}")
    if l_max_ratio > l_max_tol:
        reasons.append(f"l_max_spike={l_max_ratio:.4f}>{l_max_tol:.4f}")

    return {
        "accepted": len(reasons) == 0,
        "is_global_nope": eff_nope,
        "layer_idx": layer_idx,
        "n_tokens": int(err_c.size),
        "p999_tol_applied": eff_p999_tol,
        "l_max_tol_applied": float(l_max_tol),
        "mean_ratio": mean_ratio,
        "p999_ratio": p999_ratio,
        "l_max_ratio": l_max_ratio,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# 6. T25c: Certified Rank-Preservation Gate & Adversarial Inversion Witness
# ---------------------------------------------------------------------------


def evaluate_rank_certificate(
    s_cand_a: float,
    s_base_b: float,
    eps_surr: Optional[float] = None,
    *,
    eps_ood: float = 0.0,
    eps_cross: float = 0.0,
    eps_nonlin: float = 0.0,
) -> Dict[str, Any]:
    """T25c certified rank-preservation gate (`|S_B - S_A| > 2 * eps_surr`).

    Lower surrogate loss `S` is better (`S_A < S_B` means candidate A improves over baseline B).
    Returns `CERTIFIED_WIN`, `CERTIFIED_LOSS`, or `REQUIRES_TIER2_CANARY`.
    """
    if not (math.isfinite(s_cand_a) and math.isfinite(s_base_b)):
        raise ValueError("s_cand_a and s_base_b must be finite")

    if eps_surr is None:
        for nm, val in (("eps_ood", eps_ood), ("eps_cross", eps_cross), ("eps_nonlin", eps_nonlin)):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{nm} must be finite and >= 0, got {val}")
        eff_eps = float(eps_ood) + float(eps_cross) + float(eps_nonlin)
    else:
        if not math.isfinite(eps_surr) or eps_surr < 0.0:
            raise ValueError(f"eps_surr must be finite and >= 0, got {eps_surr}")
        eff_eps = float(eps_surr)

    delta_b_minus_a = float(s_base_b) - float(s_cand_a)
    two_eps = 2.0 * eff_eps

    if delta_b_minus_a > two_eps:
        return {
            "status": "CERTIFIED_WIN",
            "s_cand_a": float(s_cand_a),
            "s_base_b": float(s_base_b),
            "delta_b_minus_a": delta_b_minus_a,
            "eps_surr": eff_eps,
            "two_eps_surr": two_eps,
            "certified_margin": delta_b_minus_a - two_eps,
            "adversarial_inversion": None,
        }
    if -delta_b_minus_a > two_eps:
        return {
            "status": "CERTIFIED_LOSS",
            "s_cand_a": float(s_cand_a),
            "s_base_b": float(s_base_b),
            "delta_b_minus_a": delta_b_minus_a,
            "eps_surr": eff_eps,
            "two_eps_surr": two_eps,
            "certified_margin": (-delta_b_minus_a) - two_eps,
            "adversarial_inversion": None,
        }

    # Inside |S_B - S_A| <= 2 * eps_surr: construct explicit T25c(2) admissible rank-inverting witness!
    if delta_b_minus_a >= 0.0:
        xi_a, xi_b = +eff_eps, -eff_eps
    else:
        xi_a, xi_b = -eff_eps, +eff_eps
    l_a_adv = float(s_cand_a) + xi_a
    l_b_adv = float(s_base_b) + xi_b
    strict_inversion = bool(
        (delta_b_minus_a > 0.0 and l_b_adv < l_a_adv) or (delta_b_minus_a < 0.0 and l_a_adv < l_b_adv)
    )

    return {
        "status": "REQUIRES_TIER2_CANARY",
        "s_cand_a": float(s_cand_a),
        "s_base_b": float(s_base_b),
        "delta_b_minus_a": delta_b_minus_a,
        "eps_surr": eff_eps,
        "two_eps_surr": two_eps,
        "certified_margin": 0.0,
        "adversarial_inversion": {
            "xi_a": xi_a,
            "xi_b": xi_b,
            "l_true_a_adv": l_a_adv,
            "l_true_b_adv": l_b_adv,
            "strict_rank_inverted": strict_inversion,
        },
    }
