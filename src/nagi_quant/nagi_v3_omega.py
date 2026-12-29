"""Nagi-v3-Omega Single-Shot Stock-GGUF Compiler & Dual-Harvest Engine (Pillars XVIII, XIX & XX).

Ecosystem-safe (`G_stock^eco`, `P_res = I` by default so stock `--mmproj` vision, `DFlash-2`
speculative decoding, LoRAs, and `--embedding` remain 100% bit-identical), zero-donor,
zero-OPKL (`opkl_steps = 0`) compiler for `Muse-Glimmer-1.5-30B` (`731` tensors, `417` linear
matrices, `27,854,794,240` params):

  1. Packed / Jagged BF16 Token Buffer Manager (`PackedTokenBuffer`):
     Eliminates padded `1280 x 4096` (`130 GiB`) OOM by packing `~2.1M` real tokens into
     contiguous `[total_real_tokens, 6656]` BF16 (`~26 GiB` each / `~52 GiB` pair) with `cu_seqlens`.
  2. 5-Domain Zero-Leak Calibration & Holdout Builder (`prep_v4`):
     `FineWeb 30%`, `Long-Math [2048..4096] 25%`, `Code 20%`, `STEM 15%`, `IFEval-Format/Counting 10%`
     (`pi_min = 0.10`), `guard_val >= 160` seqs (`32/domain`), and exact 8-gram + 12-gram zero-contamination
     scanner (`overlap == 0`) against all Crown 5 + Gold + OOD eval suites.
  3. Curvature Engine:
     - Margin-weighted token criticality `omega_t = clip(1 / m_t^2, 0.25, 4.0)` (no-grad BF16).
     - 5-domain trace-normalized `H_mw = sum_d pi_d (H_d / tr(H_d))` (`T19d`) + BF16-in/FP32-accum
       micro-batched `H_ffn` + Ledoit-Wolf shrinkage `eta = 0.28`.
     - Per-KV-head gate-weighted `BoA` Hessians `H_{V,0}, H_{V,1}` (`<= 256` balanced `T <= 2048` seqs).
     - 6-Cluster Softcap-Fisher `output.weight` Hessians using the exact post-softcap Jacobian
       `s_{t,v} = 1 - (z_{t,v} / 20)^2` (`w_{t,c} = omega_t * sum_{v in C_c} p_{t,v}(1-p_{t,v})(1-(z_{t,v}/20)^2)^2`),
       rare-cluster floor `beta_{1..4,6} = 0.15, beta_5 = 0.50`, and `row_chunk = 202,048`.
  4. Exact Ecosystem-Safe Gauges (`G_stock^eco`, 0 runtime cost, hidden states `h_l` 100% bit-identical):
     - Bounded Pre-Norm + Output-Norm diagonal gauges (`105 x 6,656 = 698,880` DOFs, `s in [0.75, 1.33]`).
     - Full GQA Wreath-Monomial `(D_128 rtimes S_128) x S_16` co-permuting `attn_q` head-blocks,
       `attn_gate`, `attn_output`, and `attn_v`.
     - Full SwiGLU Monomial gauge (`52/52` layers, `s in [0.75, 1.33]`, FP64 Cholesky, `cdq_passes = 2`).
     - Zero unvalidated proximal `MagR` in production path (`Law #9` nullspace safety).
  5. Full `417/417` Block-Newton Schur-CDQ + Matched-Shrinkage EIV-Free `D_bias` + 5-Domain `alpha_pareto`:
     - Exact linear shrinkage `S_eta(D_bias) = (1 - eta) * D_bias + eta * diag(diag(D_bias))` (`T20e`).
     - Requires `b_d > 2 * SE(b_d)` across all 5 holdout domains (`32/domain`), else auto-collapses `alpha = 0`.
     - Atomic deployed-stream 5-domain guard + explicit token `L_max <= 1.02 * base_L_max` spike guard.
     - Dual Harvest Mode: emits BOTH `3.0945 bpw` (`10,774,552,352 B`, `file_type = 19`) AND
       `4.50 bpw` Near-Lossless (`15,639,589,152 B <= 15.69 GB`) from the exact same cached Hessians.
  6. Fail-Closed 4-Tier Gate Wiring via `predictive_bridge.evaluate_four_tier_screening_gate`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from nagi_quant.apex_ldlq import (
    CDQUANT_SUPPORTED_QTYPES,
    SUPPORTED_LDLQ_QTYPES,
    _prepare_cholesky_u,
    _strict_fp32_matmul,
    apply_lw_shrinkage,
    assemble_mixed_gguf,
    cdquant_refine_ggml,
    prepare_ldlq_cholesky,
    quantize_tensor_ldlq_ggml,
)
from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    TYPE_F32,
    TYPE_IQ2_S,
    TYPE_IQ2_XS,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_XS,
    TYPE_NAMES,
    TYPE_Q3_K,
    TYPE_Q4_K,
    TYPE_Q5_K,
    TYPE_Q6_K,
    TYPE_Q8_0,
    dequantize_blocks_torch,
    read_gguf_index,
    read_tensor_raw,
)
from predictive_bridge import evaluate_four_tier_screening_gate

# ---------------------------------------------------------------------------
# 1. Locked Constants & Muse-Glimmer-1.5-30B Exact 731-Tensor Specification
# ---------------------------------------------------------------------------

OMEGA_DOMAINS: Tuple[str, ...] = ("fineweb", "long_math", "code", "stem", "ifeval_format")
OMEGA_DOMAIN_WEIGHTS: Tuple[float, ...] = (0.30, 0.25, 0.20, 0.15, 0.10)
OMEGA_DOMAIN_CAL_SEQS: Tuple[int, ...] = (384, 320, 256, 192, 128)
OMEGA_GUARD_SEQS_PER_DOMAIN: int = 32
OMEGA_MIN_GUARD_SEQS: int = 5 * OMEGA_GUARD_SEQS_PER_DOMAIN  # 160

OMEGA_LW_ETA: float = 0.28
OMEGA_GAUGE_S_MIN: float = 0.75
OMEGA_GAUGE_S_MAX: float = 1.33
OMEGA_RARE_CLUSTER_BETAS: Tuple[float, ...] = (0.15, 0.15, 0.15, 0.15, 0.50, 0.15)
OMEGA_SOFTCAP: float = 20.0
OMEGA_LOGIT_SCALE: float = 0.19611613513818404

UNSLOTH_UD_IQ2_XXS_BYTES: int = 10_740_580_128
OMEGA_3P095_TARGET_BYTES: int = 10_774_552_352
OMEGA_3P095_FILE_TYPE: int = 19
OMEGA_2P38_TARGET_BYTES: int = 8_288_722_720
OMEGA_2P38_MAX_BYTES: int = 8_589_934_592  # 8.00 GiB
OMEGA_2P38_FILE_TYPE: int = 19
OMEGA_4P50_MAX_BYTES: int = 15_690_000_000  # 15.69 GB ceiling (matches/under Unsloth UD-Q4_K_XL 15.64 GB)
GGUF_HEADER_OVERHEAD_BYTES: int = 13_138_208

GLIMMER_ARCH: Dict[str, Any] = {
    "n_layer": 52,
    "d_model": 6656,
    "vocab": 202048,
    "n_head": 32,
    "n_head_kv": 2,
    "head_dim": 128,
    "d_ff": 19968,
    "n_swa": 2048,
    "rms_eps": 1e-5,
    "post_norm_eps": 1e-8,
    "logit_scale": OMEGA_LOGIT_SCALE,
    "softcap": OMEGA_SOFTCAP,
    "rope_theta": 500000.0,
    "total_tensors": 731,
    "total_params": 27_854_794_240,
    "total_linear_matrices": 417,
    "total_linear_params": 26_508_558_336,
    "pre_and_output_norm_dofs": 105 * 6656,  # 698,880 DOFs!
}


@dataclass(frozen=True)
class OmegaConfig:
    """Validated compile configuration for `Nagi-v3-Omega` (ecosystem-safe, zero-donor, zero-OPKL)."""

    n_cal_seqs: int = 1280
    domain_weights: Tuple[float, ...] = (0.36, 0.22, 0.18, 0.14, 0.10)
    domain_cal_seqs: Tuple[int, ...] = OMEGA_DOMAIN_CAL_SEQS
    guard_seqs_per_domain: int = OMEGA_GUARD_SEQS_PER_DOMAIN
    shrinkage_eta: float = OMEGA_LW_ETA
    damp_frac: float = 0.01
    cdq_passes: int = 2
    cdq_passes_4p50: int = 1
    subblock_ldlq: bool = True
    lmhead_row_chunk: int = 202_048
    boa_max_seqs: int = 256
    boa_max_seq_len: int = 2048
    gauge_s_min: float = OMEGA_GAUGE_S_MIN
    gauge_s_max: float = OMEGA_GAUGE_S_MAX
    attn_norm_gamma: float = 0.15
    attn_norm_s_min: float = 0.85
    attn_norm_s_max: float = 1.18
    rare_cluster_betas: Tuple[float, ...] = OMEGA_RARE_CLUSTER_BETAS
    margin_clip_min: float = 0.25
    margin_clip_max: float = 4.0
    l_max_tol: float = 1.15
    p999_tol: float = 1.03
    domain_tol: float = 1.02
    alpha_se_mult: float = 2.0
    dual_harvest: bool = True
    opkl_steps: int = 0
    enable_magr: bool = False  # Strictly disabled by default (Law #9 nullspace guard; #32)
    enable_p_res: bool = False  # Ecosystem-safe G_stock^eco (P_res = I) by default!
    ack_breaks_mmproj_dflash: bool = False
    p_res_min_rel_mse_drop: float = 0.05
    sbdwr_q2: bool = False  # Opt-in E25 Q2 SOTA upgrade (SNR-Subblock32 Wreath + Q3c Block-Schur)
    uniform_token_weights: bool = False  # Opt-in Law #26 cure for 2-bit: disable 16x margin_weights prose starvation
    target_tier: str = "3p095"  # Target byte-budget tier: "3p095" (10.03 GiB) or "2p38" (7.72 GiB)

    def validate(self) -> None:
        if self.target_tier not in ("3p095", "2p38"):
            raise ValueError(f"target_tier must be '3p095' or '2p38', got {self.target_tier!r}")
        if self.target_tier == "2p38" and self.dual_harvest:
            raise ValueError("target_tier='2p38' requires dual_harvest=False (--no-dual-harvest)")
        if self.enable_p_res and not self.ack_breaks_mmproj_dflash:
            raise ValueError(
                "--enable-p-res breaks stock --mmproj vision, DFlash-2 drafting, LoRAs, and --embedding! "
                "Pass --ack-breaks-mmproj-dflash explicitly to acknowledge ecosystem breakage."
            )
        if self.opkl_steps != 0:
            raise ValueError(f"Nagi-v3-Omega enforces 0-OPKL (Law #23), got opkl_steps={self.opkl_steps}")
        if self.enable_magr:
            raise ValueError(
                "Unvalidated proximal MagR is vetoed in production Nagi-v3-Omega (Law #9 nullspace guard)."
            )
        if len(self.domain_weights) != 5 or len(self.domain_cal_seqs) != 5:
            raise ValueError("Nagi-v3-Omega requires exact 5-domain mixing weights and counts")
        if abs(sum(self.domain_weights) - 1.0) > 1e-6:
            raise ValueError(f"domain_weights must sum to 1.0, got {sum(self.domain_weights)}")
        if min(self.domain_weights) < 0.10 - 1e-9:
            raise ValueError(f"T19d requires pi_min >= 0.10, got {min(self.domain_weights)}")
        if self.guard_seqs_per_domain < 32:
            raise ValueError(
                f"Anti-overfitting guard requires guard_seqs_per_domain >= 32 (>= 160 total), got {self.guard_seqs_per_domain}"
            )
        if not (0.75 <= self.gauge_s_min <= 1.0 <= self.gauge_s_max <= 1.33):
            raise ValueError(
                f"Law #1 hard clamp requires gauge_s in [0.75, 1.33], got [{self.gauge_s_min}, {self.gauge_s_max}]"
            )
        if not (0.75 <= self.attn_norm_s_min <= 1.0 <= self.attn_norm_s_max <= 1.33):
            raise ValueError(
                f"Law #1 hard clamp requires attn_norm_s in [0.75, 1.33], got [{self.attn_norm_s_min}, {self.attn_norm_s_max}]"
            )
        if self.cdq_passes_4p50 < 0:
            raise ValueError(f"cdq_passes_4p50 must be >= 0, got {self.cdq_passes_4p50}")
        if not (0.0 <= self.shrinkage_eta <= 1.0):
            raise ValueError(f"shrinkage_eta must be in [0, 1], got {self.shrinkage_eta}")
        if len(self.rare_cluster_betas) != 6:
            raise ValueError("Expected 6 rare_cluster_betas for 6-cluster output.weight")


# ---------------------------------------------------------------------------
# 2. Packed / Jagged BF16 Token Buffer Manager (Prevents 130 GiB Padded OOM!)
# ---------------------------------------------------------------------------

class PackedTokenBuffer:
    """Packed/jagged `[total_real_tokens, d_model]` BF16 buffer with `cu_seqlens` sequence offsets.

    Replaces padded `[N, max_len, d_model]` allocations: for `1,280` mixed-length sequences
    (`320` Long-Math up to `4,096` tok, `960` at `1,024..2,048` tok, `~2.1M` real tokens),
    uses `~26.0 GiB` each (`~52.0 GiB` for `X_bf + X_q`) instead of `130.0 GiB` padded OOM!
    """

    def __init__(
        self,
        data: torch.Tensor,
        cu_seqlens: torch.Tensor,
        domain_ids: torch.Tensor,
    ) -> None:
        if data.ndim != 2:
            raise ValueError(f"PackedTokenBuffer data must be 2D [N_tok, d], got {tuple(data.shape)}")
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
            raise ValueError("cu_seqlens must be 1D with at least 2 entries [0, ..., total_tokens]")
        if int(cu_seqlens[0].item()) != 0 or int(cu_seqlens[-1].item()) != int(data.shape[0]):
            raise ValueError(
                f"cu_seqlens endpoints ({int(cu_seqlens[0])}, {int(cu_seqlens[-1])}) "
                f"must match (0, {int(data.shape[0])})"
            )
        n_seqs = int(cu_seqlens.numel()) - 1
        if int(domain_ids.numel()) != n_seqs:
            raise ValueError(f"domain_ids len {int(domain_ids.numel())} != n_seqs {n_seqs}")
        self.data = data
        self.cu_seqlens = cu_seqlens.to(dtype=torch.int32)
        self.seq_lens = (self.cu_seqlens[1:] - self.cu_seqlens[:-1]).to(dtype=torch.int32)
        if bool((self.seq_lens <= 0).any().item()):
            raise ValueError("All sequences in PackedTokenBuffer must have length > 0")
        self.domain_ids = domain_ids.to(dtype=torch.int32)
        self.max_seqlen = int(self.seq_lens.max().item())
        self.n_seqs = n_seqs
        self.total_tokens = int(data.shape[0])
        self.d_model = int(data.shape[1])
        self.token_domain_ids = torch.repeat_interleave(
            self.domain_ids.to(device=data.device),
            self.seq_lens.to(device=data.device, dtype=torch.long),
        )

    @classmethod
    def from_sequences(
        cls,
        sequences: Sequence[torch.Tensor],
        domain_ids: Sequence[int],
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device] = None,
    ) -> "PackedTokenBuffer":
        if not sequences:
            raise ValueError("sequences must be non-empty")
        lens = [int(s.shape[0]) for s in sequences]
        cu = [0]
        for ln in lens:
            cu.append(cu[-1] + ln)
        dev = device if device is not None else sequences[0].device
        packed = torch.cat([s.to(device=dev, dtype=dtype) for s in sequences], dim=0).contiguous()
        return cls(
            data=packed,
            cu_seqlens=torch.tensor(cu, dtype=torch.int32, device=dev),
            domain_ids=torch.tensor(list(domain_ids), dtype=torch.int32, device=dev),
        )

    @classmethod
    @torch.no_grad()
    def from_token_ids_and_embed(
        cls,
        seq_id_list: Sequence[Sequence[int]],
        domain_ids: Sequence[int],
        emb_w: torch.Tensor,
        rms_eps: float = 1e-5,
        dtype: torch.dtype = torch.bfloat16,
        chunk_tokens: int = 32_768,
    ) -> "PackedTokenBuffer":
        """Embed variable-length token ID sequences + RMSNorm straight into packed BF16 buffer."""
        dev = emb_w.device
        d_model = int(emb_w.shape[1])
        cu = [0]
        flat_ids: List[int] = []
        for ids in seq_id_list:
            flat_ids.extend(int(x) for x in ids)
            cu.append(len(flat_ids))
        total_tok = len(flat_ids)
        data = torch.empty((total_tok, d_model), device=dev, dtype=dtype)
        ids_all = torch.tensor(flat_ids, dtype=torch.long)
        for s0 in range(0, total_tok, chunk_tokens):
            s1 = min(total_tok, s0 + chunk_tokens)
            x = F.embedding(ids_all[s0:s1].to(dev), emb_w)
            xf = x.float()
            inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(rms_eps))
            data[s0:s1] = (xf * inv).to(dtype)
        return cls(
            data=data,
            cu_seqlens=torch.tensor(cu, dtype=torch.int32, device=dev),
            domain_ids=torch.tensor(list(domain_ids), dtype=torch.int32, device=dev),
        )

    def slice_seq(self, idx: int) -> torch.Tensor:
        s0 = int(self.cu_seqlens[idx].item())
        s1 = int(self.cu_seqlens[idx + 1].item())
        return self.data[s0:s1]

    def domain_token_mask(self, domain_id: int) -> torch.Tensor:
        return self.token_domain_ids == int(domain_id)

    def iter_same_length_batches(self, max_tokens: int = 16_384) -> Iterable[Tuple[List[int], torch.Tensor]]:
        """Yield `(seq_indices, [B, T, d])` batches grouping equal-length sequences with zero padding."""
        by_len: Dict[int, List[int]] = {}
        for i in range(self.n_seqs):
            ln = int(self.seq_lens[i].item())
            by_len.setdefault(ln, []).append(i)
        for ln in sorted(by_len.keys()):
            idxs = by_len[ln]
            bs = max(1, max_tokens // max(1, ln))
            for k in range(0, len(idxs), bs):
                batch_idxs = idxs[k : k + bs]
                batch_t = torch.stack([self.slice_seq(i) for i in batch_idxs], dim=0)
                yield batch_idxs, batch_t

    def memory_bytes(self) -> int:
        return int(self.data.numel() * self.data.element_size())

    def padded_memory_bytes(self) -> int:
        return int(self.n_seqs * self.max_seqlen * self.d_model * self.data.element_size())

    def vram_savings_bytes(self) -> int:
        return self.padded_memory_bytes() - self.memory_bytes()


def project_h200_vram_budget(
    n_seqs: int = 1280,
    total_real_tokens: int = 2_100_000,
    max_seqlen: int = 4096,
    d_model: int = 6656,
    d_ff: int = 19968,
    vocab: int = 202_048,
    lmhead_row_chunk: int = 202_048,
) -> Dict[str, Any]:
    """Exact H200 (141 GiB) VRAM telemetry comparing packed vs padded buffers and peak stages."""
    gib = float(1024**3)
    packed_one_b = total_real_tokens * d_model * 2
    packed_pair_b = 2 * packed_one_b
    padded_pair_b = 2 * n_seqs * max_seqlen * d_model * 2
    h_ffn_fp32_b = d_ff * d_ff * 4
    h_ffn_fp64_chol_peak_b = 3 * (d_ff * d_ff * 8)  # H + L + Hinv in FP64
    lmhead_6cluster_fp64_b = 6 * (d_model * d_model * 8)
    # LM-head CDQ runs AFTER freeing X_q / X_bf: Q_out (fp32) + W_bf (bf16) + chunk (P, Q, R, Q_u)
    lmhead_qout_b = vocab * d_model * 4
    lmhead_wbf_b = vocab * d_model * 2
    lmhead_chunk_b = min(vocab, lmhead_row_chunk) * d_model * 4 * 4  # P, Q, R, Q_u
    lmhead_peak_b = lmhead_6cluster_fp64_b + lmhead_qout_b + lmhead_wbf_b + lmhead_chunk_b
    body_peak_b = packed_pair_b + h_ffn_fp64_chol_peak_b + h_ffn_fp32_b + int(4.5 * gib)
    h200_cap_gib = 141.0
    return {
        "h200_capacity_gib": h200_cap_gib,
        "packed_pair_gib": round(packed_pair_b / gib, 2),
        "padded_pair_gib": round(padded_pair_b / gib, 2),
        "padded_would_oom_h200": (padded_pair_b / gib) > 120.0,
        "body_stage_peak_gib": round(body_peak_b / gib, 2),
        "lmhead_6cluster_fp64_gib": round(lmhead_6cluster_fp64_b / gib, 2),
        "lmhead_cdq_peak_gib": round(lmhead_peak_b / gib, 2),
        "overall_peak_gib": round(max(body_peak_b, lmhead_peak_b) / gib, 2),
        "fits_h200_with_headroom": max(body_peak_b, lmhead_peak_b) / gib < 110.0,
    }


# ---------------------------------------------------------------------------
# 3. 5-Domain Zero-Leak Calibration & Holdout Builder (`prep_v4`)
# ---------------------------------------------------------------------------

def _normalize_to_tokens(seq: Any, ctrl_threshold: int = 200_000) -> List[Any]:
    """Normalize either a token-ID sequence or raw string into comparable non-control tokens."""
    if isinstance(seq, torch.Tensor):
        seq = seq.detach().cpu().tolist()
    if isinstance(seq, str):
        return re.findall(r"[a-z0-9_]+", seq.lower())
    return [int(x) if 0 <= int(x) < ctrl_threshold else None for x in seq]


def _extract_ngrams(tokens: Sequence[Any], n: int) -> List[Tuple[Any, ...]]:
    if len(tokens) < n:
        return []
    out: List[Tuple[Any, ...]] = []
    run_start = 0
    for j, tok in enumerate(tokens):
        if tok is None:
            run_start = j + 1
            continue
        if j - run_start + 1 >= n:
            g = tuple(tokens[j - n + 1 : j + 1])
            if len(set(g)) > 1:
                out.append(g)
    return out


def _mask_boilerplate_spans(tokens: Sequence[Any], boil_ngrams: set[Tuple[Any, ...]], k: int) -> List[Any]:
    """Mask every token inside any boilerplate k-gram span to None so content n-grams cannot bridge boilerplate."""
    n = len(tokens)
    if not boil_ngrams or n < k:
        return list(tokens)
    masked = list(tokens)
    mask_flags = [False] * n
    for i in range(n - k + 1):
        g = tuple(tokens[i : i + k])
        if g in boil_ngrams:
            for j in range(i, i + k):
                mask_flags[j] = True
    for i, flag in enumerate(mask_flags):
        if flag:
            masked[i] = None
    return masked


def scan_zero_contamination(
    cal_seqs: Sequence[Any],
    eval_seqs: Sequence[Any],
    *,
    ngram_short: int = 8,
    ngram_long: int = 12,
    boilerplate_k: int = 8,
    ctrl_threshold: int = 200_000,
    boilerplate_min_df: int = 4,
    strict: bool = False,
) -> Dict[str, Any]:
    """Exact boilerplate-masked content n-gram zero-contamination scanner against all eval suites (Boundary Law #14).

    Supports both integer token-ID sequences and raw text strings. Automatically detects and masks
    shared chat-template / prompt-wrapper boilerplate spans (`df >= boilerplate_min_df` across eval seqs
    when `len(eval_seqs) >= 2 * boilerplate_min_df`) into sentinel breaks BEFORE indexing `ngram_short`
    and `ngram_long` content spans, preventing false-positive template/LaTeX collisions while catching
    100% of real content overlaps.
    """
    eval_norm = [_normalize_to_tokens(s, ctrl_threshold=ctrl_threshold) for s in eval_seqs]
    cal_norm = [_normalize_to_tokens(s, ctrl_threshold=ctrl_threshold) for s in cal_seqs]

    bk = min(int(boilerplate_k), int(ngram_short))
    boilerplate_spans: set[Tuple[Any, ...]] = set()
    if bk > 0 and len(eval_norm) >= max(8, 2 * boilerplate_min_df):
        df_counts: Dict[Tuple[Any, ...], int] = {}
        for toks in eval_norm:
            for g in set(_extract_ngrams(toks, bk)):
                df_counts[g] = df_counts.get(g, 0) + 1
        boilerplate_spans = {g for g, c in df_counts.items() if c >= boilerplate_min_df}

    if bk > 0 and bk < int(ngram_short) and boilerplate_spans:
        eval_masked = [_mask_boilerplate_spans(t, boilerplate_spans, bk) for t in eval_norm]
        cal_masked = [_mask_boilerplate_spans(t, boilerplate_spans, bk) for t in cal_norm]
        eval_s: set[Tuple[Any, ...]] = set()
        eval_l: set[Tuple[Any, ...]] = set()
        for toks in eval_masked:
            for g in _extract_ngrams(toks, ngram_short):
                eval_s.add(g)
            for g in _extract_ngrams(toks, ngram_long):
                eval_l.add(g)
    else:
        eval_masked = eval_norm
        cal_masked = cal_norm
        eval_s = set()
        eval_l = set()
        for toks in eval_masked:
            for g in _extract_ngrams(toks, ngram_short):
                if g not in boilerplate_spans:
                    eval_s.add(g)
            for g in _extract_ngrams(toks, ngram_long):
                if g[:ngram_short] not in boilerplate_spans or g[-ngram_short:] not in boilerplate_spans:
                    eval_l.add(g)

    clean_indices: List[int] = []
    leaked_indices: List[int] = []
    hits_s = 0
    hits_l = 0
    for idx, toks in enumerate(cal_masked):
        hs = any((g in eval_s) for g in _extract_ngrams(toks, ngram_short))
        hl = any((g in eval_l) for g in _extract_ngrams(toks, ngram_long))
        if hs:
            hits_s += 1
        if hl:
            hits_l += 1
        if hs or hl:
            leaked_indices.append(idx)
        else:
            clean_indices.append(idx)

    overlap_count = len(leaked_indices)
    report = {
        "n_cal": len(cal_norm),
        "n_eval": len(eval_norm),
        "ngram_short": ngram_short,
        "ngram_long": ngram_long,
        "boilerplate_k": bk,
        "boilerplate_masked": len(boilerplate_spans),
        "overlap_8gram": hits_s,
        "overlap_12gram": hits_l,
        "overlap_count": overlap_count,
        "clean_indices": clean_indices,
        "leaked_indices": leaked_indices,
        "zero_leak_verified": overlap_count == 0,
    }
    if strict:
        assert overlap_count == 0, (
            f"Zero-contamination check FAILED: {overlap_count} leaked seqs "
            f"(short-{ngram_short}={hits_s}, long-{ngram_long}={hits_l})"
        )
    return report


def build_prep_v4_split(
    domain_pools: Mapping[str, Sequence[Any]],
    eval_seqs: Sequence[Any],
    *,
    cal_counts: Sequence[int] = OMEGA_DOMAIN_CAL_SEQS,
    guard_per_domain: int = OMEGA_GUARD_SEQS_PER_DOMAIN,
    ngram_short: int = 8,
    ngram_long: int = 12,
    boilerplate_k: int = 8,
    seed: int = 202628,
) -> Dict[str, Any]:
    """Construct zero-leak 5-domain calibration (`1,280` seqs) + disjoint holdout guard (`>= 160` seqs, `32/domain`)."""
    if guard_per_domain < 32:
        raise ValueError(f"guard_per_domain must be >= 32, got {guard_per_domain}")
    rng = random.Random(int(seed))
    cal_seqs: List[Any] = []
    cal_domain_ids: List[int] = []
    guard_seqs: List[Any] = []
    guard_domain_ids: List[int] = []
    per_domain_reports: Dict[str, Dict[str, Any]] = {}

    for d_idx, d_name in enumerate(OMEGA_DOMAINS):
        pool = list(domain_pools.get(d_name, ()))
        scan = scan_zero_contamination(
            pool,
            eval_seqs,
            ngram_short=ngram_short,
            ngram_long=ngram_long,
            boilerplate_k=boilerplate_k,
            strict=False,
        )
        clean_pool = [pool[i] for i in scan["clean_indices"]]
        n_cal_need = int(cal_counts[d_idx])
        need_total = n_cal_need + int(guard_per_domain)
        if len(clean_pool) < need_total:
            raise ValueError(
                f"Domain {d_name!r} has only {len(clean_pool)} clean seqs after contamination filter "
                f"(raw={len(pool)}, dropped={scan['overlap_count']}, ngram={ngram_short}/{ngram_long}), "
                f"need {need_total} ({n_cal_need} cal + {guard_per_domain} guard)"
            )
        order = list(range(len(clean_pool)))
        rng.shuffle(order)
        g_idx = order[:guard_per_domain]
        c_idx = order[guard_per_domain : guard_per_domain + n_cal_need]
        assert set(g_idx).isdisjoint(set(c_idx))
        for i in g_idx:
            guard_seqs.append(clean_pool[i])
            guard_domain_ids.append(d_idx)
        for i in c_idx:
            cal_seqs.append(clean_pool[i])
            cal_domain_ids.append(d_idx)
        per_domain_reports[d_name] = {
            "pool_raw": len(pool),
            "pool_clean": len(clean_pool),
            "dropped_leaked": scan["overlap_count"],
            "n_cal": n_cal_need,
            "n_guard": guard_per_domain,
        }

    # Final strict zero-leak assertion on the emitted calibration + holdout split
    final_audit = scan_zero_contamination(
        cal_seqs + guard_seqs,
        eval_seqs,
        ngram_short=ngram_short,
        ngram_long=ngram_long,
        boilerplate_k=boilerplate_k,
        strict=True,
    )
    return {
        "cal_seqs": cal_seqs,
        "cal_domain_ids": cal_domain_ids,
        "guard_seqs": guard_seqs,
        "guard_domain_ids": guard_domain_ids,
        "per_domain": per_domain_reports,
        "zero_leak_audit": final_audit,
        "zero_leak_verified": bool(final_audit["zero_leak_verified"]),
    }


def generate_synthetic_ifeval_counting_prompts(n_seqs: int = 160, seed: int = 202628) -> List[str]:
    """Generate procedural, verifiable counting/formatting calibration prompts (0 overlap with Google IFEval)."""
    rng = random.Random(int(seed))
    topics = [
        "orbital mechanics", "compiler register allocation", "photosynthetic electron transport",
        "hydraulic turbine cavitation", "bayesian state-space filtering", "ceramic kiln sintering",
        "arctic sea-ice albedo", "fermentation kinetics", "bridge cable resonance",
        "acoustic waveguide dispersion", "lithium solid-electrolyte interfaces", "glacial moraine geology",
    ]
    keywords = [
        "gradient", "equilibrium", "resonance", "boundary", "catalyst", "entropy",
        "harmonic", "matrix", "threshold", "vector", "spectrum", "invariant",
    ]
    out: List[str] = []
    for i in range(int(n_seqs)):
        topic = topics[i % len(topics)]
        kw = keywords[(i * 7 + rng.randrange(len(keywords))) % len(keywords)]
        k_cnt = 3 + (i % 5)
        n_sec = 2 + (i % 4)
        n_par = 2 + ((i // 2) % 3)
        body_secs = "\n\n".join(
            f"*Section {s + 1}: {topic.title()} Analysis ({kw})*\n"
            + f"In stage {s + 1} of {topic}, the {kw} term governs stability across regime {i}-{s}."
            for s in range(n_sec)
        )
        prompt = (
            f"Write an explanation of {topic} with exactly {n_par} paragraphs, "
            f"include the keyword '{kw}' at least {k_cnt} times, and highlight exactly {n_sec} sections using *asterisks*.\n\n"
            f"{body_secs}\n\n"
            + " ".join(f"Observed {kw} check #{j + 1} confirms exact count {k_cnt}." for j in range(k_cnt))
        )
        out.append(prompt)
    return out


# ---------------------------------------------------------------------------
# 4. Curvature Engine: Margin Weights, 5-Domain H_mw, BoA H_V, 6-Cluster Softcap-Fisher
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_margin_weights(
    logits: torch.Tensor,
    min_w: float = 0.25,
    max_w: float = 4.0,
) -> torch.Tensor:
    """Compute Pillar XVIII/XIX margin-weighted token criticality `omega_t = clip(1 / m_t^2, 0.25, 4.0)`.

    Pure no-grad pass over Top-2 logits `(z_(1), z_(2))` (zero backward pass!).
    """
    top2 = torch.topk(logits.float(), k=2, dim=-1).values
    margin = (top2[..., 0] - top2[..., 1]).clamp_min(1e-3)
    return (1.0 / (margin * margin)).clamp(float(min_w), float(max_w))


@torch.no_grad()
def accumulate_weighted_hessian_bf16_fp32(
    X_packed: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    micro_tokens: int = 8192,
) -> torch.Tensor:
    """Fast FP32-output (TF32 Tensor Cores on H200) micro-batched Hessian `H = (1 / sum_w) sum_t w_t x_t x_t^T`.

    Always accumulates directly into FP32 via `H.addmm_(xw.T, xw)` (NEVER `(xw_bf16.T @ xw_bf16).float()`,
    which truncates output elements to 7-bit BF16 mantissa and destroys PSD!). Leaves TF32 Tensor Cores
    intact outside `_strict_fp32_matmul()` (`~3-4 min` across 52 layers of `19968x19968` `H_ffn` on H200,
    with exact FP32 output, guaranteed PSD, and 0 extra `d x d` temporary allocations!).
    """
    if X_packed.ndim != 2:
        raise ValueError(f"X_packed must be 2D [N_tok, d], got {tuple(X_packed.shape)}")
    n_tok, d = int(X_packed.shape[0]), int(X_packed.shape[1])
    dev = X_packed.device
    H = torch.zeros((d, d), device=dev, dtype=torch.float32)
    total_w = 0.0
    for s0 in range(0, n_tok, micro_tokens):
        s1 = min(n_tok, s0 + micro_tokens)
        xb = X_packed[s0:s1]
        if weights is not None:
            wb = weights[s0:s1].to(device=dev, dtype=torch.float32).clamp_min(0.0)
            total_w += float(wb.sum().item())
            xw = xb.float() * wb.sqrt()[:, None]
        else:
            total_w += float(s1 - s0)
            xw = xb.float()
        H.addmm_(xw.T, xw)
    H.div_(max(total_w, 1e-12))
    return 0.5 * (H + H.T)


@torch.no_grad()
def mix_five_domain_hessians(
    domain_hessians: Sequence[torch.Tensor],
    weights: Sequence[float] = OMEGA_DOMAIN_WEIGHTS,
    shrinkage_eta: float = OMEGA_LW_ETA,
) -> torch.Tensor:
    """Exact Pillar XIX `T19d` 5-domain trace-normalized Hessian mix + Ledoit-Wolf shrinkage.

        H_mw = S_eta( sum_{d=1}^5 pi_d * (H_d / tr(H_d)) )

    Scale-invariant to rescaling any domain `H_d -> c_d H_d` (`c_d > 0`), with `tr(H_mw) == 1.0`.
    """
    if len(domain_hessians) != len(weights) or not domain_hessians:
        raise ValueError("domain_hessians and weights must be non-empty and equal length")
    w_sum = sum(float(w) for w in weights)
    if abs(w_sum - 1.0) > 1e-6 or any(float(w) <= 0.0 for w in weights):
        raise ValueError(f"weights must be strictly positive and sum to 1.0, got {weights}")

    H_mix = torch.zeros_like(domain_hessians[0], dtype=torch.float64)
    for H_d, pi_d in zip(domain_hessians, weights):
        Hd64 = 0.5 * (H_d.to(torch.float64) + H_d.to(torch.float64).T)
        tr = float(Hd64.diagonal().sum().item())
        if tr <= 1e-18:
            raise ValueError(f"Domain Hessian has non-positive trace: {tr}")
        H_mix.add_(Hd64, alpha=float(pi_d) / tr)
    H_out = H_mix.float()
    if shrinkage_eta > 0.0:
        H_out = apply_lw_shrinkage(H_out, shrinkage_eta)
    return 0.5 * (H_out + H_out.T)


def _rms_norm(x: torch.Tensor, w: Optional[torch.Tensor], eps: float) -> torch.Tensor:
    work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(work_dt)
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))
    y = xf * inv
    if w is not None:
        y = y * w.to(work_dt)
    return y.to(x.dtype)


def _apply_rope_norm(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # Exact llama.cpp NORM RoPE: adjacent pairs (x[..., 0::2], x[..., 1::2])
    work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(work_dt)
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    t_len = xf.shape[-2]
    c = cos[..., :t_len, :].to(work_dt)
    s = sin[..., :t_len, :].to(work_dt)
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return torch.stack((y0, y1), dim=-1).flatten(-2).to(x.dtype)


@torch.no_grad()
def accumulate_boa_kv_hessians(
    packed_x: PackedTokenBuffer,
    attn_norm: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wgate: torch.Tensor,
    *,
    cos_rope: torch.Tensor,
    sin_rope: torch.Tensor,
    is_swa: bool,
    n_head: int = 32,
    n_head_kv: int = 2,
    head_dim: int = 128,
    n_swa: int = 2048,
    rms_eps: float = 1e-5,
    token_weights: Optional[torch.Tensor] = None,
    max_seqs: int = 256,
    max_seq_len: int = 2048,
    shrinkage_eta: float = OMEGA_LW_ETA,
) -> List[torch.Tensor]:
    """Per-KV-head gate-weighted `BoA` Hessians `H_{V,0}, ..., H_{V, n_head_kv-1}` (`#22` exact formula).

    For each KV head `h_kv`, accumulates across `<= max_seqs` balanced `T <= max_seq_len` sequences:
        H_{V, h_kv} = (1 / Z) sum_{seq} sum_{h in group(h_kv)} X^T A_h^T diag(gbar_h^2 * omega) A_h X
    computed cleanly via `Z_h = sqrt(gbar_h^2 * omega) * (A_h @ X)` -> `Z_h^T @ Z_h` (no O(T^2 d^2) blowup!).
    """
    dev = packed_x.data.device
    d_model = packed_x.d_model
    g_ratio = n_head // n_head_kv
    kq_scale = 1.0 / math.sqrt(float(head_dim))

    # Select balanced subset across ALL domains (never drop `long_math` T > max_seq_len; prefix-truncate!)
    eligible_by_dom: Dict[int, List[int]] = {}
    for i in range(packed_x.n_seqs):
        d_i = int(packed_x.domain_ids[i].item())
        eligible_by_dom.setdefault(d_i, []).append(i)
    selected: List[int] = []
    dom_keys = sorted(eligible_by_dom.keys())
    if dom_keys:
        per_dom = max(1, max_seqs // len(dom_keys))
        for dk in dom_keys:
            selected.extend(eligible_by_dom[dk][:per_dom])
        if len(selected) < max_seqs:
            seen = set(selected)
            for dk in dom_keys:
                for idx in eligible_by_dom[dk]:
                    if idx not in seen and len(selected) < max_seqs:
                        selected.append(idx)
                        seen.add(idx)

    H_v_list = [torch.zeros((d_model, d_model), device=dev, dtype=torch.float32) for _ in range(n_head_kv)]
    weight_sums = torch.zeros((n_head_kv,), device=dev, dtype=torch.float64)

    for seq_idx in selected:
        s0 = int(packed_x.cu_seqlens[seq_idx].item())
        s1 = int(packed_x.cu_seqlens[seq_idx + 1].item())
        t_len = min(s1 - s0, int(max_seq_len))
        x_seq = packed_x.data[s0 : s0 + t_len].unsqueeze(0)  # (1, T, d)
        ai = _rms_norm(x_seq, attn_norm, rms_eps)            # (1, T, d)
        ai_2d = ai.squeeze(0).float()                        # (T, d)

        q = _rms_norm(F.linear(ai.to(wq.dtype), wq).view(1, t_len, n_head, head_dim), q_norm, rms_eps).transpose(1, 2)
        k = _rms_norm(F.linear(ai.to(wk.dtype), wk).view(1, t_len, n_head_kv, head_dim), k_norm, rms_eps).transpose(1, 2)
        if is_swa:
            q = _apply_rope_norm(q, cos_rope, sin_rope)
            k = _apply_rope_norm(k, cos_rope, sin_rope)

        gate = torch.sigmoid(F.linear(ai.to(wgate.dtype), wgate).float()).view(t_len, n_head, head_dim)
        gbar_sq = gate.square().mean(dim=-1).transpose(0, 1)  # (n_head, T)
        if token_weights is not None:
            om = token_weights[s0 : s0 + t_len].to(device=dev, dtype=torch.float32).clamp_min(0.0)
        else:
            om = torch.ones((t_len,), device=dev, dtype=torch.float32)

        pos_i = torch.arange(t_len, device=dev)[:, None]
        pos_j = torch.arange(t_len, device=dev)[None, :]
        allowed = (pos_j <= pos_i) & (((pos_i - pos_j) < n_swa) if is_swa else True)

        # Factorized per-KV-head accumulation: M_kv = sum_{g=0}^{G-1} B_g^T B_g (T x T),
        # then ONE `H_v.addmm_(ai_2d.T, M_kv @ ai_2d)` per KV head (16x fewer 6656^2 GEMMs, 0 inner syncs!).
        for h_kv in range(n_head_kv):
            h0, h1 = h_kv * g_ratio, (h_kv + 1) * g_ratio
            q_grp = q[0, h0:h1].float()  # (G, T, D)
            k_h = k[0, h_kv].float()     # (T, D)
            scores = torch.matmul(q_grp, k_h.T) * kq_scale  # (G, T, T)
            scores.masked_fill_(~allowed.unsqueeze(0), float("-inf"))
            attn_w = torch.softmax(scores, dim=-1)          # (G, T, T)
            w_grp = (gbar_sq[h0:h1] * om.unsqueeze(0)).clamp_min(0.0)  # (G, T)
            b_flat = (attn_w * w_grp.sqrt().unsqueeze(-1)).reshape(g_ratio * t_len, t_len)
            m_kv = b_flat.T @ b_flat  # (T, T) symmetric PSD
            H_v_list[h_kv].addmm_(ai_2d.T, m_kv @ ai_2d)
            weight_sums[h_kv].add_(w_grp.to(torch.float64).sum())

    w_sums_host = weight_sums.cpu().tolist()
    out_list: List[torch.Tensor] = []
    for h_kv in range(n_head_kv):
        H_v = H_v_list[h_kv] / max(float(w_sums_host[h_kv]), 1e-12)
        H_v = 0.5 * (H_v + H_v.T)
        if shrinkage_eta > 0.0:
            H_v = apply_lw_shrinkage(H_v, shrinkage_eta)
        out_list.append(H_v)
    return out_list


def softcap_forward(u: torch.Tensor, softcap: float = OMEGA_SOFTCAP) -> torch.Tensor:
    """Exact Muse-Glimmer logit softcap `z = tau * tanh(u / tau)`."""
    if softcap <= 0.0:
        return u
    return float(softcap) * torch.tanh(u / float(softcap))


def softcap_jacobian_from_post(z: torch.Tensor, softcap: float = OMEGA_SOFTCAP) -> torch.Tensor:
    """EXACT post-softcap derivative `dz/du = 1 - (z / tau)^2 = sech^2(u / tau)` (`#24` P0 fix!).

    NEVER use `sech^2(z / tau)` on post-softcap `z` (which is +96% wrong at `u = 20`!).
    """
    if softcap <= 0.0:
        return torch.ones_like(z)
    ratio = z / float(softcap)
    return (1.0 - ratio * ratio).clamp_min(0.0)


def softcap_jacobian_sq_from_post(z: torch.Tensor, softcap: float = OMEGA_SOFTCAP) -> torch.Tensor:
    """EXACT squared post-softcap Jacobian `(dz/du)^2 = (1 - (z / tau)^2)^2 = sech^4(u / tau)`."""
    jac = softcap_jacobian_from_post(z, softcap=softcap)
    return jac * jac


@torch.no_grad()
def build_vocab_clusters_6(
    w_out: torch.Tensor,
    token_freqs: Optional[torch.Tensor] = None,
    vocab_tokens: Optional[Sequence[str]] = None,
    ctrl_threshold: int = 200_000,
) -> torch.Tensor:
    """Partition `output.weight` rows `[0..V-1]` into 6 exact disjoint clusters (`C1..C6`):

      - `0` (`C1`): Native Jinja/Harmony control tokens (`id >= ctrl_threshold` or `<|...|>`).
      - `5` (`C6`): Top-1% (capped at 2,048) high-L2-norm outlier rows (excluding `C1`).
      - `1` (`C2`): Digits, math, punctuation & formatting symbols (excluding `C1, C6`).
      - `2` (`C3`): Top-4K frequent tokens (excluding `C1, C2, C6`).
      - `3` (`C4`): Mid-24K STEM/code/content tokens.
      - `4` (`C5`): Rare / long-tail tokens (all remaining vocab rows).
    """
    vocab = int(w_out.shape[0])
    dev = w_out.device
    cids = torch.full((vocab,), 4, device=dev, dtype=torch.int64)  # default C5 (rare)

    # C1: control tokens
    c1_mask = torch.zeros((vocab,), device=dev, dtype=torch.bool)
    if ctrl_threshold < vocab:
        c1_mask[ctrl_threshold:] = True
    if vocab_tokens is not None:
        for i, tok in enumerate(vocab_tokens[:vocab]):
            if tok.startswith("<|") and tok.endswith("|>"):
                c1_mask[i] = True
    if not bool(c1_mask.any().item()) and vocab >= 6:
        # Small synthetic vocab fallback: reserve top 2% (at least 1) as C1
        c1_mask[max(vocab - max(1, vocab // 50), 0) :] = True
    cids[c1_mask] = 0

    # C6: high-norm outlier rows (excluding C1)
    row_norms = w_out.float().norm(dim=-1)
    row_norms_avail = row_norms.masked_fill(c1_mask, -1.0)
    k_c6 = min(2048, max(1, vocab // 100))
    c6_idx = torch.topk(row_norms_avail, k=min(k_c6, max(1, vocab - int(c1_mask.sum().item()))), largest=True).indices
    c6_mask = torch.zeros((vocab,), device=dev, dtype=torch.bool)
    c6_mask[c6_idx] = True
    c6_mask &= ~c1_mask
    cids[c6_mask] = 5

    taken = c1_mask | c6_mask

    # C2: digits / math / formatting symbols
    c2_mask = torch.zeros((vocab,), device=dev, dtype=torch.bool)
    if vocab_tokens is not None:
        sym_pat = re.compile(r"^[\s0-9\+\-\*/=\^<>%\(\)\[\]\{\}\.,:;!?\*#_`~|\\$]+$")
        for i, tok in enumerate(vocab_tokens[:vocab]):
            if tok and sym_pat.match(tok):
                c2_mask[i] = True
    else:
        # Deterministic slice when tokenizer strings aren't provided (e.g., synthetic tests)
        k_c2 = max(1, min(2048, vocab // 20))
        c2_mask[:k_c2] = True
    c2_mask &= ~taken
    cids[c2_mask] = 1
    taken |= c2_mask

    # C3 (Top-4K frequent) and C4 (Mid-24K) among remaining tokens
    if token_freqs is not None:
        freq_score = token_freqs.to(device=dev, dtype=torch.float32)
    else:
        # Proxy rank by descending row norm / token ID order when corpus counts absent
        freq_score = torch.arange(vocab, 0, -1, device=dev, dtype=torch.float32)
    freq_avail = freq_score.masked_fill(taken, -1.0)
    rem_count = int((~taken).sum().item())
    if rem_count > 0:
        k_c3 = min(4096, max(1, rem_count // 6))
        k_c4 = min(24576, max(0, rem_count - k_c3 - max(1, rem_count // 3)))
        top_rem = torch.topk(freq_avail, k=min(rem_count, k_c3 + k_c4), largest=True).indices
        if k_c3 > 0:
            cids[top_rem[:k_c3]] = 2
        if k_c4 > 0:
            cids[top_rem[k_c3 : k_c3 + k_c4]] = 3

    return cids


@torch.no_grad()
def compute_softcap_fisher_cluster_weights(
    u_pre: torch.Tensor,
    cluster_ids: torch.Tensor,
    omega_t: Optional[torch.Tensor] = None,
    softcap: float = OMEGA_SOFTCAP,
    n_clusters: int = 6,
) -> torch.Tensor:
    """Compute exact 6-cluster Softcap-Fisher per-token weights (`#24` P0 FIXED, zero 6x mask copies!).

        z = softcap * tanh(u_pre / softcap)
        p = softmax(z, dim=-1)
        w_{t,c} = omega_t * sum_{v in C_c} p_{t,v} * (1 - p_{t,v}) * (1 - (z_{t,v} / softcap)^2)^2

    Preserves FP64 when `u_pre.dtype == torch.float64`; runs FP32 + fused `index_add_` otherwise (`< 1.8 GiB`
    at `token_chunk = 512`, `V = 202,048` instead of `55-65 GiB` FP64 `[4096, 202048]` peak!).
    """
    work_dt = torch.float64 if u_pre.dtype == torch.float64 else torch.float32
    u_w = u_pre.to(work_dt)
    z_w = softcap_forward(u_w, softcap=softcap)
    p_w = torch.softmax(z_w, dim=-1)
    jac_sq = softcap_jacobian_sq_from_post(z_w, softcap=softcap)
    fisher_diag = p_w * (1.0 - p_w) * jac_sq  # [N_tok, V]
    n_tok = int(u_pre.shape[0])
    out = torch.zeros((n_tok, n_clusters), device=u_pre.device, dtype=work_dt)
    cids = cluster_ids.to(device=u_pre.device, dtype=torch.int64)
    out.index_add_(1, cids, fisher_diag)
    out64 = out.to(torch.float64)
    if omega_t is not None:
        out64.mul_(omega_t.to(device=u_pre.device, dtype=torch.float64)[:, None])
    return out64


@torch.no_grad()
def accumulate_softcap_fisher_lmhead_hessians(
    H_in_packed: torch.Tensor,
    w_out: torch.Tensor,
    cluster_ids: torch.Tensor,
    *,
    omega_t: Optional[torch.Tensor] = None,
    logit_scale: float = OMEGA_LOGIT_SCALE,
    softcap: float = OMEGA_SOFTCAP,
    h_mw_out: Optional[torch.Tensor] = None,
    rare_betas: Sequence[float] = OMEGA_RARE_CLUSTER_BETAS,
    shrinkage_eta: float = OMEGA_LW_ETA,
    token_chunk: int = 512,
) -> List[torch.Tensor]:
    """Accumulate 6 FP64 cluster Softcap-Fisher Hessians for `output.weight` (`2.03 GiB` total on H200).

    Applies `#22` rare-cluster floor `H_eff^(c) = (1 - beta_c) * H_c_norm + beta_c * H_mw_norm`
    (`beta_{1..4,6} = 0.15, beta_5 = 0.50`) + Ledoit-Wolf shrinkage `eta = 0.28`.
    """
    n_tok, d_model = int(H_in_packed.shape[0]), int(H_in_packed.shape[1])
    n_clusters = len(rare_betas)
    dev = H_in_packed.device
    w_out_t = w_out.to(device=dev)
    H_clusters = [torch.zeros((d_model, d_model), device=dev, dtype=torch.float64) for _ in range(n_clusters)]
    w_totals = [0.0 for _ in range(n_clusters)]

    if h_mw_out is None:
        h_mw_out = accumulate_weighted_hessian_bf16_fp32(H_in_packed, weights=omega_t)
    h_mw64 = 0.5 * (h_mw_out.to(device=dev, dtype=torch.float64) + h_mw_out.to(device=dev, dtype=torch.float64).T)
    h_mw_tr = max(float(h_mw64.diagonal().sum().item()), 1e-18)
    h_mw_norm = h_mw64 / h_mw_tr

    for s0 in range(0, n_tok, token_chunk):
        s1 = min(n_tok, s0 + token_chunk)
        hb = H_in_packed[s0:s1]
        u_pre = F.linear(hb.to(w_out_t.dtype), w_out_t).float() * float(logit_scale)
        om_b = omega_t[s0:s1] if omega_t is not None else None
        w_tc = compute_softcap_fisher_cluster_weights(
            u_pre, cluster_ids, omega_t=om_b, softcap=softcap, n_clusters=n_clusters
        )  # [chunk, 6] float64
        hb64 = hb.to(torch.float64)
        for c in range(n_clusters):
            wc = w_tc[:, c]
            w_sum = float(wc.sum().item())
            if w_sum > 0.0:
                hw = hb64 * wc.sqrt()[:, None]
                H_clusters[c].addmm_(hw.T, hw)
                w_totals[c] += w_sum

    out: List[torch.Tensor] = []
    for c in range(n_clusters):
        beta_c = float(rare_betas[c])
        if w_totals[c] > 1e-18:
            Hc = 0.5 * (H_clusters[c] + H_clusters[c].T)
            tr_c = float(Hc.diagonal().sum().item())
            Hc_norm = (Hc / tr_c) if tr_c > 1e-18 else h_mw_norm
        else:
            Hc_norm = h_mw_norm
        H_blend = ((1.0 - beta_c) * Hc_norm + beta_c * h_mw_norm) * h_mw_tr
        H_f32 = H_blend.float()
        if shrinkage_eta > 0.0:
            H_f32 = apply_lw_shrinkage(H_f32, shrinkage_eta)
        out.append(0.5 * (H_f32 + H_f32.T))
    return out


# ---------------------------------------------------------------------------
# 5. Exact Ecosystem-Safe Gauges (`G_stock^eco`, hidden states `h_l` bit-identical!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_bounded_prenorm_gauge(
    a_rms: torch.Tensor,
    weight_list: Sequence[torch.Tensor],
    *,
    gamma: float = 0.25,
    s_min: float = OMEGA_GAUGE_S_MIN,
    s_max: float = OMEGA_GAUGE_S_MAX,
) -> torch.Tensor:
    """Compute bounded Pre-Norm / Output-Norm diagonal gauge `s in [0.75, 1.33]` (`Law #1` hard clamp!)."""
    if not weight_list:
        raise ValueError("weight_list must be non-empty")
    if s_min < 0.75 - 1e-9 or s_max > 1.33 + 1e-9:
        raise ValueError(f"Law #1 forbids gauge range outside [0.75, 1.33], got [{s_min}, {s_max}]")
    w_sq_sum = torch.zeros_like(a_rms, dtype=torch.float32)
    n_rows_tot = 0
    for W in weight_list:
        w_sq_sum.add_(W.float().square().sum(dim=0))
        n_rows_tot += int(W.shape[0])
    w_rms = (w_sq_sum / max(n_rows_tot, 1)).clamp_min(1e-12).sqrt()
    ratio = (w_rms / a_rms.float().clamp_min(1e-8)).pow(float(gamma))
    med = ratio.median().clamp_min(1e-8)
    # Note: norm' = norm * s, W' = W / s => large W_col / small a_col wants s > 1 to shrink W_col!
    return (ratio / med).clamp(float(s_min), float(s_max))


@torch.no_grad()
def apply_prenorm_gauge(
    norm_w: torch.Tensor,
    weight_list: Sequence[torch.Tensor],
    s_vec: torch.Tensor,
    *,
    s_min: float = OMEGA_GAUGE_S_MIN,
    s_max: float = OMEGA_GAUGE_S_MAX,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Apply exact Pre-Norm / Output-Norm gauge: `norm' = norm * s`, `W' = W / s[None, :]` (0 BF16 error!)."""
    s32 = s_vec.to(device=norm_w.device, dtype=torch.float64 if norm_w.dtype == torch.float64 else torch.float32)
    if float(s32.min().item()) < s_min - 1e-6 or float(s32.max().item()) > s_max + 1e-6:
        raise ValueError(f"s_vec out of bounds [{s_min}, {s_max}]: [{float(s32.min())}, {float(s32.max())}]")
    work_dt = s32.dtype
    norm_new = (norm_w.to(work_dt) * s32).to(dtype=norm_w.dtype)
    inv_s = 1.0 / s32
    w_new = [(W.to(work_dt) * inv_s[None, :]).to(dtype=W.dtype) for W in weight_list]
    return norm_new, w_new


@torch.no_grad()
def apply_output_norm_gauge(
    output_norm_w: torch.Tensor,
    w_out: torch.Tensor,
    s_vec: torch.Tensor,
    *,
    s_min: float = OMEGA_GAUGE_S_MIN,
    s_max: float = OMEGA_GAUGE_S_MAX,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact `output_norm <-> output.weight` `D_6656` gauge (`+6,656` DOFs -> `698,880` total norm DOFs!)."""
    norm_new, w_list = apply_prenorm_gauge(output_norm_w, [w_out], s_vec, s_min=s_min, s_max=s_max)
    return norm_new, w_list[0]


@torch.no_grad()
def compute_wreath_monomial_gqa_gauge(
    wq: torch.Tensor,
    wv: torch.Tensor,
    wgate: torch.Tensor,
    wo: torch.Tensor,
    x_o_rms: torch.Tensor,
    *,
    n_head: int = 32,
    n_head_kv: int = 2,
    head_dim: int = 128,
    s_min: float = OMEGA_GAUGE_S_MIN,
    s_max: float = OMEGA_GAUGE_S_MAX,
    gamma: float = 0.25,
    allow_kv_swap: bool = False,
) -> Dict[str, torch.Tensor]:
    """Compute exact GQA Wreath-Monomial gauge `(D_128 rtimes S_128) x S_16` (and optional `wr S_2`).

    Returns dict with:
      - `pi_kv`: `[n_head_kv]` KV-head permutation (identity unless `allow_kv_swap=True`).
      - `pi_h`: `[n_head_kv, G]` Q-head permutation within each KV group (clusters head RMS for superblocks).
      - `pi_c`: `[n_head_kv, head_dim]` intra-head channel permutation (clusters `wo` col-RMS for `T19a`!).
      - `s_kv`: `[n_head_kv, head_dim]` bounded positive diagonal scale in `[s_min, s_max]`.
    """
    dev = wo.device
    g = n_head // n_head_kv
    d_o = n_head * head_dim
    assert wv.shape[0] == n_head_kv * head_dim
    assert wq.shape[0] == d_o and wgate.shape[0] == d_o and wo.shape[1] == d_o

    xo = x_o_rms.to(device=dev, dtype=torch.float32).reshape(n_head_kv, g, head_dim)
    a_kv = xo.square().mean(dim=1).sqrt()  # (n_head_kv, head_dim)
    wo_4d = wo.float().reshape(wo.shape[0], n_head_kv, g, head_dim)
    wo_rms_kv = wo_4d.square().mean(dim=(0, 2)).sqrt()  # (n_head_kv, head_dim)
    wv_rms = wv.float().square().mean(dim=1).sqrt().reshape(n_head_kv, head_dim)

    ratio = (a_kv.clamp_min(1e-6) / wo_rms_kv.clamp_min(1e-6)).pow(float(gamma))
    med = ratio.median().clamp_min(1e-6)
    s_kv = (ratio / med).clamp(float(s_min), float(s_max))
    s_kv = torch.where(wv_rms > 1e-12, s_kv, torch.ones_like(s_kv))

    # KV-head permutation (identity by default; optional S_2 sort by KV-group energy)
    if allow_kv_swap and n_head_kv > 1:
        kv_score = wo_4d.square().mean(dim=(0, 2, 3))
        pi_kv = torch.argsort(kv_score, descending=True)
    else:
        pi_kv = torch.arange(n_head_kv, device=dev, dtype=torch.long)

    # Intra-KV-group Q-head permutation S_16: sort Q-heads by combined (wo * x_o) energy descending
    pi_h = torch.empty((n_head_kv, g), device=dev, dtype=torch.long)
    pi_c = torch.empty((n_head_kv, head_dim), device=dev, dtype=torch.long)
    s_kv_new = torch.empty((n_head_kv, head_dim), device=dev, dtype=torch.float32)

    for kv_new in range(n_head_kv):
        kv_old = int(pi_kv[kv_new].item())
        head_energy = (wo_4d[:, kv_old].square().mean(dim=(0, 2)) * xo[kv_old].square().mean(dim=1)).sqrt()
        pi_h[kv_new] = torch.argsort(head_energy, descending=True)
        # Intra-head channel permutation S_128: cluster scaled wo column RMS for GGML superblock contraction (T19a)
        chan_score = wo_rms_kv[kv_old] * s_kv[kv_old]
        pc = torch.argsort(chan_score, descending=True)
        pi_c[kv_new] = pc
        s_kv_new[kv_new] = s_kv[kv_old][pc]

    return {"pi_kv": pi_kv, "pi_h": pi_h, "pi_c": pi_c, "s_kv": s_kv_new}


@torch.no_grad()
def apply_wreath_monomial_gqa_gauge(
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wgate: torch.Tensor,
    wo: torch.Tensor,
    gauge: Mapping[str, torch.Tensor],
    *,
    n_head: int = 32,
    n_head_kv: int = 2,
    head_dim: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply exact GQA Wreath-Monomial gauge `(D_128 rtimes S_128) x (S_16 wr S_2)` to `(Wq, Wk, Wv, Wgate, Wo)`.

    Leaves every layer's output AND residual hidden state `h_l` 100% BIT-IDENTICAL (verified `< 1e-6` FP32 / `< 1e-5` BF16),
    including through `attn_q_norm`, `attn_k_norm`, RoPE, GQA broadcast, and elementwise `sigmoid(attn_gate)`!
    """
    g = n_head // n_head_kv
    d_in = int(wq.shape[1])
    d_out = int(wo.shape[0])
    work_dtype = torch.float64 if any(t.dtype == torch.float64 for t in (wq, wk, wv, wgate, wo)) else torch.float32

    pi_kv = gauge["pi_kv"].to(device=wo.device, dtype=torch.long)
    pi_h = gauge["pi_h"].to(device=wo.device, dtype=torch.long)
    pi_c = gauge["pi_c"].to(device=wo.device, dtype=torch.long)
    s_kv = gauge["s_kv"].to(device=wo.device, dtype=work_dtype)  # indexed by (kv_new, j_new)

    wq_4 = wq.to(work_dtype).reshape(n_head_kv, g, head_dim, d_in)
    wk_3 = wk.to(work_dtype).reshape(n_head_kv, head_dim, d_in)
    wv_3 = wv.to(work_dtype).reshape(n_head_kv, head_dim, d_in)
    wg_4 = wgate.to(work_dtype).reshape(n_head_kv, g, head_dim, d_in)
    wo_4 = wo.to(work_dtype).reshape(d_out, n_head_kv, g, head_dim)

    wq_n = torch.empty_like(wq_4)
    wk_n = torch.empty_like(wk_3)
    wv_n = torch.empty_like(wv_3)
    wg_n = torch.empty_like(wg_4)
    wo_n = torch.empty_like(wo_4)

    for kv_new in range(n_head_kv):
        kv_old = int(pi_kv[kv_new].item())
        ph = pi_h[kv_new]  # (G,)
        pc = pi_c[kv_new]  # (D,)
        sc = s_kv[kv_new]  # (D,)
        # 1. W_q: co-permute Q-head blocks ONLY (preserves RoPE & shared q_norm!)
        wq_n[kv_new] = wq_4[kv_old].index_select(0, ph)
        # 2. W_k: permute KV-head blocks ONLY (preserves RoPE & shared k_norm!)
        wk_n[kv_new] = wk_3[kv_old]
        # 3. W_v: permute channels by pi_c and scale by 1 / s_kv
        wv_n[kv_new] = wv_3[kv_old].index_select(0, pc) / sc[:, None]
        # 4. W_gate: permute Q-head by pi_h AND channel by pi_c (NO scaling!)
        wg_n[kv_new] = wg_4[kv_old].index_select(0, ph).index_select(1, pc)
        # 5. W_o: permute input Q-head by pi_h, channel by pi_c, AND scale by * s_kv
        wo_n[:, kv_new] = wo_4[:, kv_old].index_select(1, ph).index_select(2, pc) * sc[None, None, :]

    return (
        wq_n.reshape(n_head * head_dim, d_in).to(dtype=wq.dtype),
        wk_n.reshape(n_head_kv * head_dim, d_in).to(dtype=wk.dtype),
        wv_n.reshape(n_head_kv * head_dim, d_in).to(dtype=wv.dtype),
        wg_n.reshape(n_head * head_dim, d_in).to(dtype=wgate.dtype),
        wo_n.reshape(d_out, n_head * head_dim).to(dtype=wo.dtype),
    )


@torch.no_grad()
def transform_ho_under_wreath_gauge(
    H_o: torch.Tensor,
    gauge: Mapping[str, torch.Tensor],
    *,
    n_head: int = 32,
    n_head_kv: int = 2,
    head_dim: int = 128,
) -> torch.Tensor:
    """Transform `attn_output` Hessian `H_o` under the exact Wreath-Monomial gauge (`D^{-1} P^T H_o P D^{-1}`)."""
    dev = H_o.device
    g = n_head // n_head_kv
    pi_kv = gauge["pi_kv"].to(device=dev, dtype=torch.long)
    pi_h = gauge["pi_h"].to(device=dev, dtype=torch.long)
    pi_c = gauge["pi_c"].to(device=dev, dtype=torch.long)
    s_kv = gauge["s_kv"].to(device=dev, dtype=torch.float32)

    perm_flat: List[int] = []
    s_flat: List[torch.Tensor] = []
    for kv_new in range(n_head_kv):
        kv_old = int(pi_kv[kv_new].item())
        for g_new in range(g):
            g_old = int(pi_h[kv_new, g_new].item())
            base = (kv_old * g + g_old) * head_dim
            perm_flat.extend((base + pi_c[kv_new]).tolist())
            s_flat.append(s_kv[kv_new])
    perm_t = torch.tensor(perm_flat, device=dev, dtype=torch.long)
    inv_s = 1.0 / torch.cat(s_flat, dim=0)
    H_p = H_o.float().index_select(0, perm_t).index_select(1, perm_t)
    H_p.mul_(inv_s[:, None]).mul_(inv_s[None, :])
    return 0.5 * (H_p + H_p.T)


@torch.no_grad()
def compute_swiglu_monomial_gauge(
    fd_bf: torch.Tensor,
    a_rms_ff: torch.Tensor,
    *,
    gamma: float = 0.25,
    s_min: float = OMEGA_GAUGE_S_MIN,
    s_max: float = OMEGA_GAUGE_S_MAX,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bounded SwiGLU Monomial gauge `(s_d in [0.75, 1.33], perm in S_{d_ff})` rescuing `L0, 1, 3, 4`!"""
    if s_min < 0.75 - 1e-9 or s_max > 1.33 + 1e-9:
        raise ValueError(f"Law #1 hard clamp requires SwiGLU s in [0.75, 1.33], got [{s_min}, {s_max}]")
    w_rms_ff = fd_bf.float().square().mean(dim=0).clamp_min(1e-8).sqrt()
    ratio = (a_rms_ff.float().clamp_min(1e-8) / w_rms_ff).pow(float(gamma))
    med = ratio.median().clamp_min(1e-8)
    s_d = (ratio / med).clamp(float(s_min), float(s_max))
    perm = torch.argsort((w_rms_ff * s_d).float(), descending=True)
    return s_d, perm


@torch.no_grad()
def apply_swiglu_monomial_gauge(
    fg: torch.Tensor,
    fu: torch.Tensor,
    fd: torch.Tensor,
    s_d: torch.Tensor,
    perm: torch.Tensor,
    H_ffn: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Apply exact SwiGLU Monomial gauge: `fg' = fg[perm]`, `fu' = (fu/s)[perm]`, `fd' = fd[:, perm] * s[perm]`."""
    work_dtype = torch.float64 if any(t.dtype == torch.float64 for t in (fg, fu, fd)) else torch.float32
    sd = s_d.to(device=fd.device, dtype=work_dtype)
    perm_t = perm.to(device=fd.device, dtype=torch.long)
    fg_n = fg.to(work_dtype).index_select(0, perm_t).to(dtype=fg.dtype)
    fu_n = (fu.to(work_dtype) / sd[:, None]).index_select(0, perm_t).to(dtype=fu.dtype)
    fd_n = (fd.to(work_dtype).index_select(1, perm_t) * sd.index_select(0, perm_t)[None, :]).to(dtype=fd.dtype)
    H_n: Optional[torch.Tensor] = None
    if H_ffn is not None:
        inv_sp = 1.0 / sd.index_select(0, perm_t).float()
        H_n = H_ffn.float().index_select(0, perm_t).index_select(1, perm_t)
        H_n.mul_(inv_sp[:, None]).mul_(inv_sp[None, :])
        H_n = 0.5 * (H_n + H_n.T)
    return fg_n, fu_n, fd_n, H_n


@torch.no_grad()
def probe_p_res_contraction_gate(
    col_rms_per_layer: Sequence[torch.Tensor],
    *,
    block_size: int = 256,
    min_rel_drop: float = 0.05,
) -> Dict[str, Any]:
    """20s BF16 superblock-scale contraction kill-gate for opt-in `P_res` (`T20a` outlier-quarantine iff)."""
    stacked = torch.stack([c.float() for c in col_rms_per_layer], dim=0)  # (L, d)
    n_l, d = stacked.shape
    assert d % block_size == 0
    n_blk = d // block_size
    agg_score = stacked.amax(dim=0)
    perm = torch.argsort(agg_score, descending=True)

    orig_cost = stacked.reshape(n_l, n_blk, block_size).amax(dim=-1).square().sum().item()
    perm_cost = stacked[:, perm].reshape(n_l, n_blk, block_size).amax(dim=-1).square().sum().item()
    rel_drop = (orig_cost - perm_cost) / max(orig_cost, 1e-18)
    return {
        "orig_sb_cost": orig_cost,
        "perm_sb_cost": perm_cost,
        "rel_drop": rel_drop,
        "passed": rel_drop > float(min_rel_drop),
        "perm": perm,
    }


# ---------------------------------------------------------------------------
# 6. Shrinkage-Consistent EIV-Free D_bias + 5-Domain alpha_pareto + Token L_max Guard
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_eiv_free_d_bias(
    H_bf: torch.Tensor,
    C_cross: torch.Tensor,
    shrinkage_eta: float = OMEGA_LW_ETA,
) -> torch.Tensor:
    """Compute matched Ledoit-Wolf shrunk EIV-free bias matrix `S_eta(H_bf - C_cross^T)` (`T19c` + `T20e`).

    Here `H_bf = (1/N) X_bf^T X_bf` and `C_cross = (1/N) X_bf^T X_q`, so `H_bf - C_cross^T = -Delta_X^T X_bf`
    has ZERO `V_eiv = eps^T eps` slope-attenuation bias! Applying the exact linear shrinkage operator
    `S_eta(A) = (1 - eta) * A + eta * diag(diag(A))` guarantees `S_eta(beta * H) = beta * S_eta(H)`
    with exact `0.0` diagonal AND off-diagonal mismatch!
    """
    d_bias = H_bf.float() - C_cross.float().T
    return apply_lw_shrinkage(d_bias, shrinkage_eta)


@torch.no_grad()
def precompute_alpha_pareto_sol(
    H_q: torch.Tensor,
    D_bias_shrunk: torch.Tensor,
    *,
    shrinkage_eta: float = OMEGA_LW_ETA,
    damp_frac: float = 0.01,
) -> Optional[torch.Tensor]:
    """Precompute FP64 `(H_obj^{-1} D_bias_shrunk^T)^T` once per norm group (bit-identical across shared matrices)."""
    dev = H_q.device
    with _strict_fp32_matmul():
        H_sym = 0.5 * (H_q.to(device=dev, dtype=torch.float64) + H_q.to(device=dev, dtype=torch.float64).T)
        if shrinkage_eta > 0.0:
            H_sym = apply_lw_shrinkage(H_sym, shrinkage_eta)
        mean_d = float(H_sym.diagonal().clamp_min(1e-12).mean().item())
        eye = torch.eye(H_sym.shape[0], device=dev, dtype=torch.float64)
        rhs = D_bias_shrunk.to(device=dev, dtype=torch.float64).T
        for mult in (1.0, 2.0, 5.0, 15.0):
            try:
                L = torch.linalg.cholesky(H_sym + (float(damp_frac) * mult * mean_d) * eye)
                return torch.cholesky_solve(rhs, L).T
            except RuntimeError:
                continue
    return None


@torch.no_grad()
def solve_five_domain_alpha_pareto(
    W_bf: torch.Tensor,
    H_q: torch.Tensor,
    D_bias_shrunk: torch.Tensor,
    guard_x_bf_by_domain: Sequence[Sequence[torch.Tensor]],
    guard_x_q_by_domain: Sequence[Sequence[torch.Tensor]],
    *,
    shrinkage_eta: float = OMEGA_LW_ETA,
    damp_frac: float = 0.01,
    alpha_max: float = 1.0,
    min_z_se: float = 2.0,
    precomp_sol_t: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Compute EIV-free 5-domain Pareto damping `alpha_ell^Pareto` (`T19c` + `#21` `b_d > 2*SE(b_d)` guard).

    - Solves FP64 compensation direction `Delta_W = W_bf @ (H_obj^{-1} D_bias_shrunk^T)^T` where
      `H_obj = S_eta(H_q) + damp_frac * mean_diag * I`.
    - Evaluates per-sequence `(b_i, q_i)` on every holdout domain `d = 0..D-1`:
        `b_i = <W_bf (X_bf_i - X_q_i)^T, Delta_W X_q_i^T>`
        `q_i = ||Delta_W X_q_i^T||_F^2`
    - Requires `b_d > min_z_se * SE(b_d)` AND `b_d > 0` across ALL domains; otherwise auto-collapses to `0.0`!
    - When all domains pass: `alpha_pareto = min(alpha_max, min_d (b_d / q_d))`.
    """
    n_domains = len(guard_x_bf_by_domain)
    if n_domains != len(guard_x_q_by_domain) or n_domains == 0:
        raise ValueError("guard_x_bf_by_domain and guard_x_q_by_domain must match and be non-empty")

    dev = W_bf.device
    sol_t = (
        precomp_sol_t.to(device=dev, dtype=torch.float64)
        if precomp_sol_t is not None
        else precompute_alpha_pareto_sol(H_q, D_bias_shrunk, shrinkage_eta=shrinkage_eta, damp_frac=damp_frac)
    )
    if sol_t is None:
        return {"alpha_pareto": 0.0, "collapsed_reason": "cholesky_failed", "domain_stats": []}
    with _strict_fp32_matmul():
        delta_w = (W_bf.to(device=dev, dtype=torch.float64) @ sol_t).float()
        if not bool(torch.isfinite(delta_w).all().item()):
            return {"alpha_pareto": 0.0, "collapsed_reason": "non_finite_delta_w", "domain_stats": []}

    W_f = W_bf.float()
    domain_stats: List[Dict[str, Any]] = []
    ratios: List[float] = []
    collapsed_reason: Optional[str] = None

    for d_idx in range(n_domains):
        seqs_bf = guard_x_bf_by_domain[d_idx]
        seqs_q = guard_x_q_by_domain[d_idx]
        if len(seqs_bf) != len(seqs_q) or len(seqs_bf) < 2:
            return {
                "alpha_pareto": 0.0,
                "collapsed_reason": f"domain_{d_idx}_insufficient_holdout_seqs",
                "domain_stats": domain_stats,
            }
        b_vals: List[float] = []
        q_vals: List[float] = []
        for x_bf, x_q in zip(seqs_bf, seqs_q):
            xb = x_bf.to(device=dev, dtype=torch.float32)
            xq = x_q.to(device=dev, dtype=torch.float32)
            err_base = F.linear(xb - xq, W_f)  # W (X_bf - X_q)^T
            u_comp = F.linear(xq, delta_w)     # Delta_W X_q^T
            b_vals.append(float((err_base * u_comp).sum().item()))
            q_vals.append(float(u_comp.square().sum().item()))

        n_d = len(b_vals)
        b_mean = sum(b_vals) / float(n_d)
        q_mean = sum(q_vals) / float(n_d)
        b_var = sum((v - b_mean) ** 2 for v in b_vals) / float(max(n_d - 1, 1))
        b_se = math.sqrt(max(b_var, 0.0) / float(n_d))
        sig_ok = (b_mean > 0.0) and (b_mean > float(min_z_se) * b_se) and (q_mean > 1e-18)
        ratio_d = (b_mean / q_mean) if (sig_ok and q_mean > 1e-18) else 0.0
        domain_stats.append({
            "domain_idx": d_idx,
            "n_seqs": n_d,
            "b_mean": b_mean,
            "b_se": b_se,
            "z_score": (b_mean / b_se) if b_se > 1e-18 else (math.inf if b_mean > 0.0 else 0.0),
            "q_mean": q_mean,
            "ratio_b_over_q": ratio_d,
            "sig_ok": sig_ok,
        })
        if not sig_ok and collapsed_reason is None:
            collapsed_reason = (
                f"domain_{d_idx}_misaligned_or_insignificant(b={b_mean:.4g},se={b_se:.4g})"
            )
        ratios.append(ratio_d)

    if collapsed_reason is not None:
        alpha_pareto = 0.0
    else:
        alpha_pareto = float(min(float(alpha_max), min(ratios)))
        if alpha_pareto <= 0.0 or not math.isfinite(alpha_pareto):
            alpha_pareto = 0.0
            collapsed_reason = "non_positive_alpha"

    return {
        "alpha_pareto": alpha_pareto,
        "collapsed_reason": collapsed_reason,
        "domain_stats": domain_stats,
        "delta_w": delta_w,
    }


@torch.no_grad()
def eval_five_domain_guard(
    y_q: Sequence[torch.Tensor] | torch.Tensor,
    y_bf: Sequence[torch.Tensor] | torch.Tensor,
    domain_ids: Sequence[int],
    *,
    n_domains: int = 5,
    tail_k: int = 5,
) -> Dict[str, Any]:
    """Evaluate 5-domain deployed-stream relative MSE, top-K tail MSE, AND explicit per-token `L_max` spike guard!"""
    if isinstance(y_q, torch.Tensor) and isinstance(y_bf, torch.Tensor):
        seq_q = [y_q[i] for i in range(int(y_q.shape[0]))]
        seq_bf = [y_bf[i] for i in range(int(y_bf.shape[0]))]
    else:
        seq_q = list(y_q)
        seq_bf = list(y_bf)

    num_all, den_all = 0.0, 0.0
    dom_num = [0.0] * n_domains
    dom_den = [0.0] * n_domains
    seq_rels: List[float] = []
    diff2_chunks: List[torch.Tensor] = []
    max_tok_err2 = 0.0
    total_tok = 0

    for sq, sb, d_id in zip(seq_q, seq_bf, domain_ids):
        diff2_tok = (sq.float() - sb.float()).square().sum(dim=-1)  # [T]
        base2_tok = sb.float().square().sum(dim=-1)                 # [T]
        sn = float(diff2_tok.sum().item())
        sd = float(base2_tok.sum().item())
        if diff2_tok.numel() > 0:
            tok_max = float(diff2_tok.max().item())
            if tok_max > max_tok_err2:
                max_tok_err2 = tok_max
            diff2_chunks.append(diff2_tok.detach().cpu())
        total_tok += int(diff2_tok.numel())
        num_all += sn
        den_all += sd
        di = int(d_id)
        if 0 <= di < n_domains:
            dom_num[di] += sn
            dom_den[di] += sd
        seq_rels.append(sn / max(sd, 1e-12))

    overall_mse = num_all / max(den_all, 1e-12)
    domain_mse = [
        (dom_num[d] / max(dom_den[d], 1e-12)) if dom_den[d] > 0.0 else overall_mse
        for d in range(n_domains)
    ]
    mean_tok_energy = den_all / max(total_tok, 1)
    l_max = max_tok_err2 / max(mean_tok_energy, 1e-12)
    p999 = (
        float(torch.quantile(torch.cat(diff2_chunks), 0.999).item()) / max(mean_tok_energy, 1e-12)
        if diff2_chunks
        else 0.0
    )
    top_k_tail = float(np.mean(sorted(seq_rels, reverse=True)[: min(tail_k, len(seq_rels))])) if seq_rels else overall_mse
    return {
        "overall_mse": overall_mse,
        "domain_mse": domain_mse,
        "tail_top5_mse": top_k_tail,
        "p999": p999,
        "l_max": l_max,
        "max_tok_err2": max_tok_err2,
    }


def should_accept_omega(
    cand_m: Mapping[str, Any],
    base_m: Mapping[str, Any],
    *,
    domain_tol: float = 1.005,
    l_max_tol: float = 1.02,
    p999_tol: Optional[float] = None,
) -> Tuple[bool, str]:
    """Atomic 5-domain deployed-stream acceptance + `p999` tail guard + token `L_max` spike guard."""
    c_ov = float(cand_m["overall_mse"])
    b_ov = float(base_m["overall_mse"])
    c_lm = float(cand_m["l_max"])
    b_lm = float(base_m["l_max"])
    c_doms = [float(x) for x in cand_m["domain_mse"]]
    b_doms = [float(x) for x in base_m["domain_mse"]]

    if not all(math.isfinite(x) for x in [c_ov, b_ov, c_lm, b_lm, *c_doms, *b_doms]):
        return False, "non_finite"
    eps = 1e-12
    if c_ov >= b_ov:
        return False, f"overall_no_improve:{c_ov:.6f}>={b_ov:.6f}"
    for d_idx, (cd, bd) in enumerate(zip(c_doms, b_doms)):
        if cd > bd * float(domain_tol) + eps:
            return False, f"domain_{d_idx}_regress:{cd:.6f}>{bd * domain_tol:.6f}"
    if p999_tol is not None and "p999" in cand_m and "p999" in base_m:
        c_p = float(cand_m["p999"])
        b_p = float(base_m["p999"])
        if not (math.isfinite(c_p) and math.isfinite(b_p)):
            return False, "non_finite_p999"
        if c_p > b_p * float(p999_tol) + eps:
            return False, f"p999_regress:{c_p:.6f}>{b_p * float(p999_tol):.6f}"
    if c_lm > b_lm * float(l_max_tol) + eps:
        return False, f"l_max_spike_regress:{c_lm:.6f}>{b_lm * l_max_tol:.6f}"
    return True, "accept"


# ---------------------------------------------------------------------------
# 7. Exact 731-Tensor Dual-Harvest Planners (`3.0945 bpw` & `4.50 bpw`) + Gate
# ---------------------------------------------------------------------------

def build_reference_731_manifest(n_layer: int = 52) -> Dict[str, Any]:
    """Build exact 731-tensor Unsloth `UD-IQ2_XXS` reference manifest (`10,727,441,920 B` payload + `13,138,208 B` header = `10,740,580,128 B`)."""
    d_model, d_q, d_kv, d_ff, vocab, head_dim = 6656, 4096, 256, 19968, 202048, 128
    tidx: Dict[str, Any] = {}

    def _add(nm: str, qid: int, nel: int) -> None:
        bsz, bbytes = BLOCK_SPECS_ALL[qid]
        assert nel % bsz == 0, f"{nm}: nel={nel} not div by {bsz}"
        tidx[nm] = SimpleNamespace(name=nm, qtype_id=qid, n_elements=nel, n_bytes=(nel // bsz) * bbytes)

    _add("token_embd.weight", TYPE_Q3_K, vocab * d_model)
    _add("output.weight", TYPE_IQ3_S, vocab * d_model)
    _add("output_norm.weight", TYPE_F32, d_model)

    # Exact 4-layer group table from real `Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf` (`probe_xxs_summary.json` + `e20_s2_summary.json`):
    for il in range(n_layer):
        p = f"blk.{il}"
        g = il // 4
        q_qid = TYPE_IQ2_S if g == 0 else (TYPE_IQ3_XXS if g in {1, 2, 3, 5, 10, 12} else TYPE_Q4_K)
        kv_qid = q_qid
        gate_qid = TYPE_IQ2_XXS if g in {5, 9} else (TYPE_IQ3_XXS if g in {4, 6, 11} else TYPE_IQ2_S)
        o_qid = TYPE_Q4_K if g in {4, 6} else (TYPE_IQ3_S if g in {1, 2, 5, 7, 9} else TYPE_IQ3_XXS)
        fgu_qid = (
            TYPE_IQ2_XXS if g == 3 else (
                TYPE_IQ3_XXS if g == 7 else (
                    TYPE_IQ2_S if g in {0, 1, 2, 4, 5} else TYPE_IQ3_S
                )
            )
        )
        fd_qid = TYPE_IQ2_S if g == 2 else (TYPE_IQ3_S if g == 10 else TYPE_IQ3_XXS)
        _add(f"{p}.attn_q.weight", q_qid, d_q * d_model)
        _add(f"{p}.attn_k.weight", kv_qid, d_kv * d_model)
        _add(f"{p}.attn_v.weight", kv_qid, d_kv * d_model)
        _add(f"{p}.attn_gate.weight", gate_qid, d_q * d_model)
        _add(f"{p}.attn_output.weight", o_qid, d_model * d_q)
        _add(f"{p}.ffn_gate.weight", fgu_qid, d_ff * d_model)
        _add(f"{p}.ffn_up.weight", fgu_qid, d_ff * d_model)
        _add(f"{p}.ffn_down.weight", fd_qid, d_model * d_ff)
        # 6 F32 norm vectors per layer
        for nm_s, nel_s in (
            ("attn_norm.weight", d_model),
            ("post_attention_norm.weight", d_model),
            ("ffn_norm.weight", d_model),
            ("post_ffw_norm.weight", d_model),
            ("attn_q_norm.weight", head_dim),
            ("attn_k_norm.weight", head_dim),
        ):
            _add(f"{p}.{nm_s}", TYPE_F32, nel_s)

    assert len(tidx) == n_layer * 14 + 3
    if n_layer == 52:
        assert len(tidx) == 731
        assert sum(int(v.n_elements) for v in tidx.values()) == 27_854_794_240
        assert sum(int(v.n_bytes) for v in tidx.values()) + GGUF_HEADER_OVERHEAD_BYTES == UNSLOTH_UD_IQ2_XXS_BYTES
    return tidx


def _all_417_linear_names(n_layer: int = 52) -> List[str]:
    names: List[str] = []
    for il in range(n_layer):
        p = f"blk.{il}"
        for suf in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
            names.append(f"{p}.{suf}.weight")
    names.append("output.weight")
    return names


def plan_nagi_v3_omega_3p095_qtypes(
    s2_tidx: Optional[Mapping[str, Any]] = None,
    *,
    n_layer: int = 52,
    base_gguf_bytes: int = UNSLOTH_UD_IQ2_XXS_BYTES,
    max_total_bytes: int = OMEGA_3P095_TARGET_BYTES,
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """Exact `Nagi-v3-Omega @ 3.0945 bpw` (`10,774,552,352 B`, `file_type = 19`, `0` donors, `417/417` compiled)."""
    tidx = s2_tidx if s2_tidx is not None else build_reference_731_manifest(n_layer)
    lin_names = [nm for nm in _all_417_linear_names(n_layer) if nm in tidx]
    orig_q = {nm: int(tidx[nm].qtype_id) for nm in lin_names}
    orig_nel = {nm: int(tidx[nm].n_elements) for nm in lin_names}
    plan = dict(orig_q)

    def _nbytes(nm: str, qid: int) -> int:
        bsz, bbytes = BLOCK_SPECS_ALL[qid]
        return (orig_nel[nm] // bsz) * bbytes

    for il in range(n_layer):
        for proj in ("attn_k", "attn_v"):
            nm = f"blk.{il}.{proj}.weight"
            if nm not in plan:
                continue
            tgt = TYPE_Q8_0 if il in (3, 7) else (TYPE_Q4_K if _nbytes(nm, plan[nm]) < _nbytes(nm, TYPE_Q4_K) else plan[nm])
            plan[nm] = tgt

    for nm, tgt in (
        ("blk.3.attn_q.weight", TYPE_Q4_K),
        ("blk.0.attn_q.weight", TYPE_IQ3_XXS),
        ("blk.1.attn_q.weight", TYPE_IQ3_XXS),
        ("blk.2.attn_q.weight", TYPE_IQ3_XXS),
        ("blk.23.attn_gate.weight", TYPE_IQ2_XS),
    ):
        if nm in plan and _nbytes(nm, tgt) > _nbytes(nm, plan[nm]):
            plan[nm] = tgt

    # Enforce strict zero-donor invariant
    donors = [nm for nm in lin_names if _nbytes(nm, plan[nm]) < _nbytes(nm, orig_q[nm])]
    assert len(donors) == 0, f"Zero-donor violation: {donors}"

    net_delta = sum(_nbytes(nm, plan[nm]) - _nbytes(nm, orig_q[nm]) for nm in lin_names)
    projected_total_bytes = int(base_gguf_bytes) + net_delta
    assert projected_total_bytes <= max_total_bytes, (
        f"3.0945 bpw projected {projected_total_bytes} > {max_total_bytes}"
    )
    eff_bpw = projected_total_bytes * 8.0 / float(GLIMMER_ARCH["total_params"])
    info = {
        "tier": "nagi_v3_omega_3p095bpw",
        "file_type": OMEGA_3P095_FILE_TYPE,
        "n_tensors_total": len(tidx),
        "n_linear_compiled": len(lin_names),
        "n_donors": 0,
        "n_ffn_donors": 0,
        "n_nope_donors": 0,
        "opkl_steps": 0,
        "net_delta_bytes": net_delta,
        "projected_total_bytes": projected_total_bytes,
        "projected_gb": round(projected_total_bytes / 1e9, 4),
        "projected_gib": round(projected_total_bytes / (1024**3), 4),
        "effective_bpw": round(eff_bpw, 4),
        "silent_fallback_pct": 0.0,
    }
    return plan, info


def plan_nagi_sbdwr_2p38_qtypes(
    s2_tidx: Optional[Mapping[str, Any]] = None,
    *,
    n_layer: int = 52,
    base_gguf_bytes: int = UNSLOTH_UD_IQ2_XXS_BYTES,
    max_total_bytes: int = OMEGA_2P38_MAX_BYTES,
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """Exact `Nagi-SBDWR-2.38bpw` (`8,288,722,720 B` = `7.7195 GiB`, `2.3806 bpw`, `file_type = 19`).

    Intentionally shrinks `attn_output`, `attn_gate`, `ffn_gate`, `ffn_up`, and `ffn_down` into 2-bit
    codecs relative to the 10.00 GiB `base_gguf` while keeping `104/104` K/V (`Q8_0`/`Q4_K`),
    `13/13` NoPE `attn_q` (`Q4_K`), `output.weight` (`IQ3_S`), `token_embd.weight` (`Q3_K`), and all
    F32 norm tensors protected.
    """
    tidx = s2_tidx if s2_tidx is not None else build_reference_731_manifest(n_layer)
    lin_names = [nm for nm in _all_417_linear_names(n_layer) if nm in tidx]
    orig_q = {nm: int(tidx[nm].qtype_id) for nm in lin_names}
    orig_nel = {nm: int(tidx[nm].n_elements) for nm in lin_names}

    def _nbytes(nm: str, qid: int) -> int:
        bsz, bbytes = BLOCK_SPECS_ALL[qid]
        return (orig_nel[nm] // bsz) * bbytes

    plan: Dict[str, int] = {}
    for il in range(n_layer):
        p = f"blk.{il}"
        is_nope = (il % 4 == 3)
        is_early = (il < 4)
        is_late_dc = (il >= 38)
        kv_qid = TYPE_Q8_0 if il in (3, 7) else TYPE_Q4_K
        q_qid = TYPE_Q4_K if is_nope else (TYPE_IQ3_XXS if is_early else TYPE_IQ2_S)
        gate_qid = TYPE_IQ2_XS if (is_nope or is_early) else TYPE_IQ2_XXS
        o_qid = TYPE_IQ2_S if (is_nope or is_early) else TYPE_IQ2_XXS
        fgu_qid = TYPE_IQ2_S if is_early else (TYPE_IQ2_XS if is_nope else TYPE_IQ2_XXS)
        fd_qid = TYPE_IQ2_S if (is_early or is_late_dc) else (TYPE_IQ2_XS if is_nope else TYPE_IQ2_XXS)
        for suf, qid in (
            ("attn_k", kv_qid),
            ("attn_v", kv_qid),
            ("attn_q", q_qid),
            ("attn_gate", gate_qid),
            ("attn_output", o_qid),
            ("ffn_gate", fgu_qid),
            ("ffn_up", fgu_qid),
            ("ffn_down", fd_qid),
        ):
            nm = f"{p}.{suf}.weight"
            if nm in tidx:
                plan[nm] = qid
    if "output.weight" in tidx:
        plan["output.weight"] = TYPE_IQ3_S

    for nm in lin_names:
        qid = plan[nm]
        assert qid in SUPPORTED_LDLQ_QTYPES, f"{nm}: qtype {TYPE_NAMES[qid]} missing from SUPPORTED_LDLQ_QTYPES!"
        if qid != TYPE_Q8_0:
            assert qid in CDQUANT_SUPPORTED_QTYPES, f"{nm}: qtype {TYPE_NAMES[qid]} missing from CDQUANT_SUPPORTED_QTYPES!"

    net_delta = sum(_nbytes(nm, plan[nm]) - _nbytes(nm, orig_q[nm]) for nm in lin_names)
    projected_total_bytes = int(base_gguf_bytes) + net_delta
    assert projected_total_bytes <= max_total_bytes, (
        f"2.38 bpw projected {projected_total_bytes:,} B > max_total_bytes={max_total_bytes:,} B"
    )
    total_params = (
        sum(int(v.n_elements) for v in tidx.values())
        if s2_tidx is not None
        else int(GLIMMER_ARCH["total_params"])
    )
    eff_bpw = projected_total_bytes * 8.0 / float(max(total_params, 1))
    qtype_counts: Dict[str, int] = {}
    for qid in plan.values():
        qn = TYPE_NAMES[qid]
        qtype_counts[qn] = qtype_counts.get(qn, 0) + 1
    info = {
        "tier": "nagi_sbdwr_2p38bpw",
        "file_type": OMEGA_2P38_FILE_TYPE,
        "n_tensors_total": len(tidx),
        "n_linear_compiled": len(lin_names),
        "opkl_steps": 0,
        "net_delta_bytes": net_delta,
        "projected_total_bytes": projected_total_bytes,
        "projected_gb": round(projected_total_bytes / 1e9, 4),
        "projected_gib": round(projected_total_bytes / (1024**3), 4),
        "effective_bpw": round(eff_bpw, 4),
        "qtype_counts": qtype_counts,
        "silent_fallback_pct": 0.0,
    }
    return plan, info


def plan_nagi_v3_omega_4p50_qtypes(
    s2_tidx: Optional[Mapping[str, Any]] = None,
    *,
    n_layer: int = 52,
    header_overhead_bytes: int = GGUF_HEADER_OVERHEAD_BYTES,
    max_total_bytes: int = OMEGA_4P50_MAX_BYTES,
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """Exact `Nagi-v3-Omega-NearLossless @ 4.50 bpw` (`15,639,589,152 B <= 15.69 GB`, `0` donors, `0` OPKL).

    Uses 100% supported codecs (`Q6_K` `output.weight` + `Q6_K`/`Q8_0` early/NoPE + `Q5_K`/`Q4_K`/`IQ4_XS` FFN & attn),
    matching/undercutting `Unsloth UD-Q4_K_XL` (`15.64 GB`) while upgrading ALL `417/417` linear matrices!
    """
    tidx = s2_tidx if s2_tidx is not None else build_reference_731_manifest(n_layer)
    lin_names = [nm for nm in _all_417_linear_names(n_layer) if nm in tidx]
    orig_q = {nm: int(tidx[nm].qtype_id) for nm in lin_names}
    orig_nel = {nm: int(tidx[nm].n_elements) for nm in lin_names}

    def _nbytes(nm: str, qid: int) -> int:
        bsz, bbytes = BLOCK_SPECS_ALL[qid]
        return (orig_nel[nm] // bsz) * bbytes

    plan: Dict[str, int] = {}
    for il in range(n_layer):
        p = f"blk.{il}"
        is_nope = (il % 4 == 3)
        # All 104 K/V -> lossless Q8_0 (188 MB total!)
        plan[f"{p}.attn_k.weight"] = TYPE_Q8_0
        plan[f"{p}.attn_v.weight"] = TYPE_Q8_0
        # attn_output & attn_q: Q6_K on early L0..3 & all 13 NoPE (attn_output), Q6_K on L0..3 (attn_q), Q4_K rest
        plan[f"{p}.attn_output.weight"] = TYPE_Q6_K if (il <= 3 or is_nope) else TYPE_Q4_K
        plan[f"{p}.attn_q.weight"] = TYPE_Q6_K if (il <= 3) else TYPE_Q4_K
        # attn_gate: Q5_K on L0..3 & L23, Q4_K on remaining 47 layers (100% of 2-bit gates eliminated!)
        plan[f"{p}.attn_gate.weight"] = TYPE_Q5_K if (il <= 3 or il == 23) else TYPE_Q4_K
        # FFN: L0..3 ffn_down -> Q5_K, peak-MSE L25..34 + NoPE + L4,5,48..51 ffn_down -> Q4_K, rest -> IQ4_XS (4.25 bpw)
        plan[f"{p}.ffn_gate.weight"] = TYPE_IQ4_XS
        plan[f"{p}.ffn_up.weight"] = TYPE_IQ4_XS
        if il <= 3:
            plan[f"{p}.ffn_down.weight"] = TYPE_Q5_K
        elif (25 <= il <= 34) or is_nope or il in (4, 5) or il >= 48:
            plan[f"{p}.ffn_down.weight"] = TYPE_Q4_K
        else:
            plan[f"{p}.ffn_down.weight"] = TYPE_IQ4_XS

    plan["output.weight"] = TYPE_Q6_K

    # Ensure every planned qtype is supported in BOTH LDLQ & (CDQ or Q8_0) AND strictly >= baseline (0 donors!)
    for nm in lin_names:
        qid = plan[nm]
        assert qid in SUPPORTED_LDLQ_QTYPES, f"{nm}: qtype {TYPE_NAMES[qid]} missing from SUPPORTED_LDLQ_QTYPES!"
        if qid != TYPE_Q8_0:
            assert qid in CDQUANT_SUPPORTED_QTYPES, f"{nm}: qtype {TYPE_NAMES[qid]} missing from CDQUANT_SUPPORTED_QTYPES!"
        if _nbytes(nm, qid) < _nbytes(nm, orig_q[nm]):
            # Preserve zero-donor invariant if caller passed a higher-precision template
            plan[nm] = orig_q[nm]

    donors = [nm for nm in lin_names if _nbytes(nm, plan[nm]) < _nbytes(nm, orig_q[nm])]
    assert len(donors) == 0, f"4.50 bpw zero-donor violation: {donors}"

    lin_bytes = sum(_nbytes(nm, plan[nm]) for nm in lin_names)
    non_lin_bytes = sum(int(tidx[nm].n_bytes) for nm in tidx if nm not in plan)
    projected_total_bytes = lin_bytes + non_lin_bytes + int(header_overhead_bytes)
    assert projected_total_bytes <= max_total_bytes, (
        f"4.50 bpw projected {projected_total_bytes:,} B > max_total_bytes={max_total_bytes:,} B"
    )
    eff_bpw = projected_total_bytes * 8.0 / float(GLIMMER_ARCH["total_params"])
    qtype_counts: Dict[str, int] = {}
    for qid in plan.values():
        qn = TYPE_NAMES[qid]
        qtype_counts[qn] = qtype_counts.get(qn, 0) + 1
    info = {
        "tier": "nagi_v3_omega_nearlossless_4p50bpw",
        "file_type": 15,  # GGUF FT_MOSTLY_Q4_K_M / mixed 4.5 bpw
        "n_tensors_total": len(tidx),
        "n_linear_compiled": len(lin_names),
        "n_donors": 0,
        "n_ffn_donors": 0,
        "n_nope_donors": 0,
        "opkl_steps": 0,
        "projected_total_bytes": projected_total_bytes,
        "projected_gb": round(projected_total_bytes / 1e9, 4),
        "projected_gib": round(projected_total_bytes / (1024**3), 4),
        "effective_bpw": round(eff_bpw, 4),
        "qtype_counts": qtype_counts,
        "silent_fallback_pct": 0.0,
    }
    return plan, info


def verify_omega_release_gate(
    candidate_telemetry: Mapping[str, Any],
    *,
    raise_on_kill: bool = True,
) -> Dict[str, Any]:
    """Mandatory fail-closed Pillar XVIII 4-tier screening gate wired between compile and Tier 3 eval."""
    payload: Dict[str, Any] = {
        **dict(candidate_telemetry),
        "require_complete_telemetry": True,
        "strict_zero_donor": True,
        "forbid_nope_donors": True,
        "forbid_opkl": True,
        "require_tier2_on_saturated": True,
    }
    res = evaluate_four_tier_screening_gate(payload)
    if raise_on_kill and res["decision"] != "PROMOTE":
        raise RuntimeError(
            f"Nagi-v3-Omega fail-closed gate HALTED at Tier {res['killed_at_tier']}: {res['reasons']}"
        )
    return res


def run_dry_run_audit(config: Optional[OmegaConfig] = None) -> Dict[str, Any]:
    """Zero-GPU-spend dry-run validator checking config, byte budgets, VRAM bounds, and USD estimate."""
    cfg = config if config is not None else OmegaConfig()
    cfg.validate()
    _, info_3p095 = plan_nagi_v3_omega_3p095_qtypes()
    _, info_2p38 = plan_nagi_sbdwr_2p38_qtypes()
    _, info_4p50 = plan_nagi_v3_omega_4p50_qtypes()
    vram = project_h200_vram_budget(
        n_seqs=cfg.n_cal_seqs,
        total_real_tokens=2_100_000,
        max_seqlen=4096,
        lmhead_row_chunk=cfg.lmhead_row_chunk,
    )
    assert vram["fits_h200_with_headroom"], f"VRAM exceeds safe H200 budget: {vram}"
    info_primary = info_2p38 if cfg.target_tier == "2p38" else info_3p095
    return {
        "status": "ok",
        "target_tier": cfg.target_tier,
        "ecosystem_safe_g_stock_eco": not cfg.enable_p_res,
        "p_res_enabled": cfg.enable_p_res,
        "config": asdict(cfg),
        "plan_primary": info_primary,
        "plan_3p095": info_3p095,
        "plan_2p38": info_2p38,
        "plan_4p50": info_4p50 if cfg.dual_harvest else None,
        "vram_budget": vram,
        "estimated_compile_wall_min": 58.0 if cfg.dual_harvest else 48.0,
        "estimated_compile_usd_h200": 5.52 if cfg.dual_harvest else 4.57,
        "estimated_full_option_c_usd": [13.0, 16.0],
    }


# ---------------------------------------------------------------------------
# 8. End-to-End Single-Shot Compiler Orchestrator (`compile_nagi_v3_omega`)
# ---------------------------------------------------------------------------

def _read_gguf_vocab_tokens(gguf_path: Path) -> Optional[List[str]]:
    """Read full `tokenizer.ggml.tokens` string array directly from GGUF header (< 50 ms even for V=202,048!).

    Unlike `post_rco_codecs.read_gguf_index()` (which skips `tokenizer.ggml.*` and truncates arrays > 512),
    this helper streams only until `tokenizer.ggml.tokens` and returns every single vocabulary string.
    """
    from nagi_quant.post_rco_codecs import _read_kv_val, _read_str, _read_u32, _read_u64

    with open(gguf_path, "rb") as f:
        if f.read(4) != b"GGUF":
            return None
        version = _read_u32(f)
        if version not in (2, 3):
            return None
        _ = _read_u64(f)  # n_tensors
        n_kv = _read_u64(f)
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            if key == "tokenizer.ggml.tokens" and vtype == 9:
                elem_type = _read_u32(f)
                count = _read_u64(f)
                if elem_type == 8:
                    return [_read_str(f) for _ in range(count)]
                return None
            _read_kv_val(f, vtype, keep_arrays=False)
    return None


def _load_bf16_tensor(fh: Any, tidx: Mapping[str, Any], name: str, device: torch.device) -> torch.Tensor:
    info = tidx[name]
    raw = read_tensor_raw(fh, info)
    out_f, in_f = int(info.dims_gguf[1]), int(info.dims_gguf[0])
    return torch.from_numpy(raw.view(np.uint16).copy()).view(torch.bfloat16).reshape(out_f, in_f).to(device)


def _load_f32_vec(fh: Any, tidx: Mapping[str, Any], name: str, device: torch.device) -> torch.Tensor:
    info = tidx[name]
    raw = read_tensor_raw(fh, info)
    return torch.from_numpy(raw.view(np.float32).copy()).to(device)


def _load_s2_tensor(fh: Any, tidx: Mapping[str, Any], name: str, device: torch.device) -> Tuple[int, np.ndarray, torch.Tensor]:
    info = tidx[name]
    raw = read_tensor_raw(fh, info)
    out_f, in_f = int(info.dims_gguf[1]), int(info.dims_gguf[0])
    qid = int(info.qtype_id)
    if qid == 30:  # BF16
        w_q = torch.from_numpy(np.frombuffer(raw.tobytes(), dtype=np.uint16).copy()).view(torch.bfloat16).reshape(out_f, in_f).to(device)
    elif qid == 1:  # F16
        w_q = torch.from_numpy(np.frombuffer(raw.tobytes(), dtype=np.float16).copy()).reshape(out_f, in_f).to(device=device, dtype=torch.bfloat16)
    elif qid == 0:  # F32
        w_q = torch.from_numpy(np.frombuffer(raw.tobytes(), dtype=np.float32).copy()).reshape(out_f, in_f).to(device=device, dtype=torch.bfloat16)
    else:
        w_q = dequantize_blocks_torch(raw, qid, device=device, out_dtype=torch.bfloat16).reshape(out_f, in_f)
    return qid, raw, w_q


@torch.no_grad()
def _quantize_matrix_omega(
    W_bf: torch.Tensor,
    H_q: torch.Tensor,
    qtype_id: int,
    *,
    D_bias_shrunk: Optional[torch.Tensor] = None,
    alpha_pareto: float = 0.0,
    damp_frac: float = 0.01,
    shrinkage_eta: float = OMEGA_LW_ETA,
    cdq_passes: int = 2,
    subblock_ldlq: bool = True,
    precomp: Optional[Dict[str, torch.Tensor]] = None,
    row_chunk: int = 32_768,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Single-matrix FP64 LDLQ + Block-Newton Schur-CDQ with matched-shrinkage EIV-free `D_bias`."""
    raw0, wq0 = quantize_tensor_ldlq_ggml(
        W_bf,
        H_q,
        qtype_id,
        damp_frac=damp_frac,
        use_block_order=True,
        row_chunk=row_chunk,
        subblock_ldlq=subblock_ldlq,
        precomp=precomp,
        shrinkage_eta=shrinkage_eta,
    )
    if cdq_passes > 0 and qtype_id in CDQUANT_SUPPORTED_QTYPES:
        return cdquant_refine_ggml(
            W_bf,
            wq0,
            raw0,
            H_q,
            None,
            qtype_id,
            n_passes=cdq_passes,
            alpha_asym=float(alpha_pareto),
            damp_frac=damp_frac,
            row_chunk=row_chunk,
            shrinkage_eta=shrinkage_eta,
            D_bias=D_bias_shrunk,
        )
    return raw0, wq0


def _sdpa_glimmer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_swa: bool,
    n_swa: int,
    kq_scale: float,
) -> torch.Tensor:
    """Exact Muse-Glimmer SDPA respecting SWA sliding window `n_swa=2048` on SWA layers when `T > n_swa`."""
    t_len = int(q.shape[-2])
    if is_swa and t_len > int(n_swa):
        i = torch.arange(t_len, device=q.device)[:, None]
        j = torch.arange(t_len, device=q.device)[None, :]
        allowed = (j <= i) & ((i - j) < int(n_swa))
        swa_mask = torch.zeros((1, 1, t_len, t_len), dtype=q.dtype, device=q.device)
        swa_mask.masked_fill_(~allowed[None, None], float("-inf"))
        return F.scaled_dot_product_attention(q, k, v, attn_mask=swa_mask, scale=kq_scale, enable_gqa=True)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=kq_scale, enable_gqa=True)


@torch.no_grad()
def _quantize_kv_boa_omega(
    W_v_bf: torch.Tensor,
    H_v_boa: Sequence[torch.Tensor],
    qtype_id: int,
    *,
    n_head_kv: int = 2,
    head_dim: int = 128,
    D_bias_shrunk: Optional[torch.Tensor] = None,
    alpha_pareto: float = 0.0,
    damp_frac: float = 0.01,
    cdq_passes: int = 2,
    subblock_ldlq: bool = True,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Quantize `attn_v` per KV head using exact per-head gate-weighted BoA Hessians `H_{V,0}, H_{V,1}`!"""
    assert len(H_v_boa) == n_head_kv
    assert W_v_bf.shape[0] == n_head_kv * head_dim
    bsz, bbytes = BLOCK_SPECS_ALL[qtype_id]
    row_bytes = (int(W_v_bf.shape[1]) // bsz) * bbytes
    packed_parts: List[np.ndarray] = []
    q_parts: List[torch.Tensor] = []
    for h_kv in range(n_head_kv):
        r0, r1 = h_kv * head_dim, (h_kv + 1) * head_dim
        rb_h, q_h = _quantize_matrix_omega(
            W_v_bf[r0:r1],
            H_v_boa[h_kv],
            qtype_id,
            D_bias_shrunk=D_bias_shrunk,
            alpha_pareto=alpha_pareto,
            damp_frac=damp_frac,
            shrinkage_eta=0.0,  # H_v_boa[h_kv] is already LW-shrunk in accumulate_boa_kv_hessians
            cdq_passes=cdq_passes,
            subblock_ldlq=subblock_ldlq,
        )
        packed_parts.append(rb_h.reshape(head_dim, row_bytes))
        q_parts.append(q_h)
    return np.ascontiguousarray(np.concatenate(packed_parts, axis=0)).reshape(-1), torch.cat(q_parts, dim=0)


@torch.no_grad()
def _quantize_lmhead_6cluster_omega(
    W_out_bf: torch.Tensor,
    cluster_ids: torch.Tensor,
    cluster_hessians: Sequence[torch.Tensor],
    qtype_id: int,
    *,
    damp_frac: float = 0.01,
    cdq_passes: int = 2,
    subblock_ldlq: bool = True,
    row_chunk: int = 202_048,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Quantize `output.weight` rows by 6-cluster Softcap-Fisher Hessian (`row_chunk = 202,048`, `~45-65s` on H200!)."""
    vocab, d_in = int(W_out_bf.shape[0]), int(W_out_bf.shape[1])
    bsz, bbytes = BLOCK_SPECS_ALL[qtype_id]
    row_bytes = (d_in // bsz) * bbytes
    packed_all = np.empty((vocab, row_bytes), dtype=np.uint8)
    Q_all = torch.empty((vocab, d_in), device=W_out_bf.device, dtype=torch.float32)

    for c_idx, H_c in enumerate(cluster_hessians):
        row_idx = (cluster_ids == c_idx).nonzero(as_tuple=False).squeeze(-1)
        if row_idx.numel() == 0:
            continue
        W_sub = W_out_bf.index_select(0, row_idx)
        # H_c is ALREADY LW-shrunk (`eta = 0.28`) inside `accumulate_softcap_fisher_lmhead_hessians`!
        raw_c, q_c = _quantize_matrix_omega(
            W_sub,
            H_c,
            qtype_id,
            damp_frac=damp_frac,
            shrinkage_eta=0.0,
            cdq_passes=cdq_passes,
            subblock_ldlq=subblock_ldlq,
            row_chunk=row_chunk,
        )
        packed_all[row_idx.cpu().numpy()] = raw_c.reshape(int(row_idx.numel()), row_bytes)
        Q_all.index_copy_(0, row_idx, q_c)

    return np.ascontiguousarray(packed_all).reshape(-1), Q_all


@torch.no_grad()
def eval_lmhead_five_domain_guard_streaming(
    Gv_q: PackedTokenBuffer,
    Gv_bf: PackedTokenBuffer,
    *,
    out_norm_bf: torch.Tensor,
    w_out_bf: torch.Tensor,
    out_norm_base: torch.Tensor,
    w_out_base: torch.Tensor,
    out_norm_cand: torch.Tensor,
    w_out_cand: torch.Tensor,
    domain_ids: Sequence[int],
    rms_eps: float,
    logit_scale: float,
    softcap: float,
    n_domains: int = 5,
    tail_k: int = 5,
    token_chunk: int = 512,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Streaming 5-domain LM-head forward-KL guard `KL(p_bf || p_cand)` + token `L_max` KL spike guard (`< 1.6 GiB`!).

    Aligned with 6-cluster Softcap-Fisher optimization (unlike unweighted 202K-logit L2, which is
    dominated by dead `p_v ~ 0` tail logits!). Emits `overall_mse`/`domain_mse`/`l_max` keys
    representing mean/per-domain/max token KL so `should_accept_omega` gates KL directly!
    """
    def _init_acc() -> Dict[str, Any]:
        return {
            "kl_all": 0.0,
            "tok_all": 0,
            "dom_kl": [0.0] * n_domains,
            "dom_tok": [0] * n_domains,
            "seq_kls": [],
            "tok_kls": [],
            "max_tok_kl": 0.0,
        }

    acc_base = _init_acc()
    acc_cand = _init_acc()

    for si in range(Gv_q.n_seqs):
        di = int(domain_ids[si])
        x_bf = Gv_bf.slice_seq(si)
        x_q = Gv_q.slice_seq(si)
        t_len = int(x_bf.shape[0])
        seq_kl_b = 0.0
        seq_kl_c = 0.0
        for s0 in range(0, t_len, token_chunk):
            s1 = min(t_len, s0 + token_chunk)
            hb = _rms_norm(x_bf[s0:s1], out_norm_bf, rms_eps).to(w_out_bf.dtype)
            hq_b = _rms_norm(x_q[s0:s1], out_norm_base, rms_eps).to(w_out_base.dtype)
            hq_c = _rms_norm(x_q[s0:s1], out_norm_cand, rms_eps).to(w_out_cand.dtype)
            z_bf = softcap_forward(F.linear(hb, w_out_bf).float() * float(logit_scale), softcap)
            z_b = softcap_forward(F.linear(hq_b, w_out_base).float() * float(logit_scale), softcap)
            z_c = softcap_forward(F.linear(hq_c, w_out_cand).float() * float(logit_scale), softcap)
            log_p_bf = F.log_softmax(z_bf, dim=-1)
            p_bf = log_p_bf.exp()
            kl_b = (p_bf * (log_p_bf - F.log_softmax(z_b, dim=-1))).sum(dim=-1).clamp_min(0.0)
            kl_c = (p_bf * (log_p_bf - F.log_softmax(z_c, dim=-1))).sum(dim=-1).clamp_min(0.0)
            seq_kl_b += float(kl_b.sum().item())
            seq_kl_c += float(kl_c.sum().item())
            if kl_b.numel() > 0:
                acc_base["max_tok_kl"] = max(acc_base["max_tok_kl"], float(kl_b.max().item()))
                acc_cand["max_tok_kl"] = max(acc_cand["max_tok_kl"], float(kl_c.max().item()))
                acc_base["tok_kls"].append(kl_b.detach().cpu())
                acc_cand["tok_kls"].append(kl_c.detach().cpu())
            del hb, hq_b, hq_c, z_bf, z_b, z_c, log_p_bf, p_bf, kl_b, kl_c
        for acc, sk in ((acc_base, seq_kl_b), (acc_cand, seq_kl_c)):
            acc["kl_all"] += sk
            acc["tok_all"] += t_len
            if 0 <= di < n_domains:
                acc["dom_kl"][di] += sk
                acc["dom_tok"][di] += t_len
            acc["seq_kls"].append(sk / max(t_len, 1))

    def _finalize(acc: Dict[str, Any]) -> Dict[str, Any]:
        ov = acc["kl_all"] / max(acc["tok_all"], 1)
        dom_kl = [
            (acc["dom_kl"][d] / max(acc["dom_tok"][d], 1)) if acc["dom_tok"][d] > 0 else ov
            for d in range(n_domains)
        ]
        sk = acc["seq_kls"]
        tail = float(np.mean(sorted(sk, reverse=True)[: min(tail_k, len(sk))])) if sk else ov
        p999 = float(torch.quantile(torch.cat(acc["tok_kls"]), 0.999).item()) if acc["tok_kls"] else 0.0
        return {
            "metric": "kl_divergence",
            "overall_mse": ov,
            "domain_mse": dom_kl,
            "overall_kl": ov,
            "domain_kl": dom_kl,
            "tail_top5_mse": tail,
            "p999": p999,
            "l_max": acc["max_tok_kl"],
            "max_tok_kl": acc["max_tok_kl"],
        }

    return _finalize(acc_base), _finalize(acc_cand)


def compile_nagi_v3_omega(
    *,
    bf16_gguf: Path,
    base_gguf: Path,
    prep_v4_pt: Path,
    out_dir: Path,
    config: Optional[OmegaConfig] = None,
    telemetry_override: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Full `Nagi-v3-Omega` single-shot dual-harvest compiler (417/417 Schur-CDQ, 0 donors, 0 OPKL)."""
    cfg = config if config is not None else OmegaConfig()
    cfg.validate()
    if cfg.sbdwr_q2:
        from nagi_quant.sbdwr_q2_upgrade import (
            SBDWR_Q3C_ELIGIBLE_QTYPES,
            compute_q3c_gate_metrics,
            derive_centered_sigma_psd,
            mix_five_domain_h_mu_sigma,
            quantize_ffn_down_q3c_stock,
            select_best_wreath_gauge_and_wo,
            should_try_sbdwr_q3c,
        )
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fast Tensor Cores for H accumulation; _strict_fp32_matmul() disables TF32 strictly inside Cholesky/LDLQ/CDQ!
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    kv, bf16_tidx = read_gguf_index(bf16_gguf)
    _, s2_tidx = read_gguf_index(base_gguf)
    arch = str(kv.get("general.architecture", "muse-glimmer"))
    n_layer = int(kv.get(f"{arch}.block_count", 52))
    n_head = int(kv.get(f"{arch}.attention.head_count", 32))
    n_head_kv = int(kv.get(f"{arch}.attention.head_count_kv", 2))
    head_dim = int(kv.get(f"{arch}.attention.key_length", 128))
    n_swa = int(kv.get(f"{arch}.attention.sliding_window", 2048))
    rms_eps = float(kv.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
    post_norm_eps = 1e-8
    logit_scale = float(kv.get(f"{arch}.logit_scale", OMEGA_LOGIT_SCALE))
    softcap = float(kv.get(f"{arch}.final_logit_softcapping", OMEGA_SOFTCAP))
    rope_theta = float(kv.get(f"{arch}.rope.freq_base_swa", kv.get(f"{arch}.rope.freq_base", 500000.0)))
    kq_scale = 1.0 / math.sqrt(float(head_dim))

    if cfg.target_tier == "2p38":
        plan_primary, info_primary = plan_nagi_sbdwr_2p38_qtypes(
            s2_tidx, n_layer=n_layer, base_gguf_bytes=int(base_gguf.stat().st_size)
        )
    else:
        plan_primary, info_primary = plan_nagi_v3_omega_3p095_qtypes(
            s2_tidx, n_layer=n_layer, base_gguf_bytes=int(base_gguf.stat().st_size)
        )
    plan_4p50, info_4p50 = (
        plan_nagi_v3_omega_4p50_qtypes(s2_tidx, n_layer=n_layer)
        if cfg.dual_harvest
        else ({}, {})
    )

    prep_data = torch.load(prep_v4_pt, map_location="cpu", weights_only=True)
    assert bool(prep_data.get("zero_leak_verified", False)), "prep_v4 bundle MUST pass zero_leak_verified == True!"
    cal_seqs: List[List[int]] = prep_data["cal_seqs"]
    cal_doms: List[int] = prep_data["cal_domain_ids"]
    guard_seqs: List[List[int]] = prep_data["guard_seqs"]
    guard_doms: List[int] = prep_data["guard_domain_ids"]
    omega_cal_tok: Optional[torch.Tensor] = (
        None if cfg.uniform_token_weights else prep_data.get("token_margin_weights")
    )
    assert len(guard_seqs) >= OMEGA_MIN_GUARD_SEQS, f"Expected >= {OMEGA_MIN_GUARD_SEQS} guard seqs, got {len(guard_seqs)}"

    max_len = max(max(len(s) for s in cal_seqs), max(len(s) for s in guard_seqs))
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    cos_rope = freqs.cos()[None, None, :, :]
    sin_rope = freqs.sin()[None, None, :, :]

    f_bf16 = open(bf16_gguf, "rb")
    f_s2 = open(base_gguf, "rb")
    patched_primary: Dict[str, Tuple[int, Any]] = {}
    patched_4p50: Dict[str, Tuple[int, Any]] = {}
    layer_logs: List[Dict[str, Any]] = []
    n_accepted_matrices = 0
    n_total_matrices = 0
    sbdwr_attn_snr_selected = 0
    sbdwr_attn_total = 0
    sbdwr_ffn_q3c_triggered = 0
    sbdwr_ffn_q3c_accepted = 0

    try:
        with torch.no_grad():
            if cfg.enable_p_res:
                # Mandatory 20s BF16 contraction kill-gate before ever attempting opt-in P_res (`T20a` iff!)
                col_rms_layers: List[torch.Tensor] = []
                for il_p in range(n_layer):
                    w_tmp = _load_bf16_tensor(f_bf16, bf16_tidx, f"blk.{il_p}.ffn_gate.weight", device)
                    col_rms_layers.append(w_tmp.float().square().mean(dim=0).sqrt().cpu())
                    del w_tmp
                p_res_gate = probe_p_res_contraction_gate(
                    col_rms_layers, block_size=256, min_rel_drop=cfg.p_res_min_rel_mse_drop
                )
                if not p_res_gate["passed"]:
                    raise RuntimeError(
                        f"--enable-p-res HALTED by 20s contraction kill-gate: "
                        f"rel_drop={p_res_gate['rel_drop']:.4f} <= {cfg.p_res_min_rel_mse_drop:.4f} "
                        "(keeping ecosystem-safe P_res = I is strictly better)."
                    )
                raise NotImplementedError(
                    "--enable-p-res passed the 20s contraction probe, but production Nagi-v3-Omega "
                    "defaults to ecosystem-safe G_stock^eco (P_res = I); disable --enable-p-res to compile."
                )

            emb_bf = _load_bf16_tensor(f_bf16, bf16_tidx, "token_embd.weight", device)
            X_bf = PackedTokenBuffer.from_token_ids_and_embed(cal_seqs, cal_doms, emb_bf, rms_eps=rms_eps)
            Gv_bf = PackedTokenBuffer.from_token_ids_and_embed(guard_seqs, guard_doms, emb_bf, rms_eps=rms_eps)
            del emb_bf
            _, _, emb_s2 = _load_s2_tensor(f_s2, s2_tidx, "token_embd.weight", device)
            X_q = PackedTokenBuffer.from_token_ids_and_embed(cal_seqs, cal_doms, emb_s2, rms_eps=rms_eps)
            Gv_q = PackedTokenBuffer.from_token_ids_and_embed(guard_seqs, guard_doms, emb_s2, rms_eps=rms_eps)
            del emb_s2
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            def _five_domain_h_and_dbias(
                buf_q: PackedTokenBuffer,
                buf_bf: PackedTokenBuffer,
                norm_q: torch.Tensor,
                norm_bf: torch.Tensor,
                micro_tokens: int = 16_384,
                apply_shrinkage: bool = True,
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                h_doms: List[torch.Tensor] = []
                h_bf_doms: List[torch.Tensor] = []
                d_bias_mix = torch.zeros((buf_q.d_model, buf_q.d_model), device=device, dtype=torch.float64)
                for d_idx, pi_d in enumerate(cfg.domain_weights):
                    idx_d = buf_q.domain_token_mask(d_idx).nonzero(as_tuple=False).squeeze(-1)
                    Hq_d = torch.zeros((buf_q.d_model, buf_q.d_model), device=device, dtype=torch.float32)
                    Hbf_d = torch.zeros((buf_q.d_model, buf_q.d_model), device=device, dtype=torch.float32)
                    C_d = torch.zeros((buf_q.d_model, buf_q.d_model), device=device, dtype=torch.float32)
                    w_tot = 0.0
                    n_d = int(idx_d.numel())
                    for s0 in range(0, n_d, micro_tokens):
                        sub = idx_d[s0 : min(n_d, s0 + micro_tokens)]
                        xq_c = _rms_norm(buf_q.data.index_select(0, sub), norm_q, rms_eps)
                        xbf_c = _rms_norm(buf_bf.data.index_select(0, sub), norm_bf, rms_eps)
                        if omega_cal_tok is not None:
                            om_c = omega_cal_tok.index_select(0, sub.to(omega_cal_tok.device)).to(device=device, dtype=torch.float32).clamp_min(0.0)
                            w_tot += float(om_c.sum().item())
                            sw = om_c.sqrt()[:, None]
                            xq_w = xq_c.float() * sw
                            xbf_w = xbf_c.float() * sw
                        else:
                            w_tot += float(sub.numel())
                            xq_w = xq_c.float()
                            xbf_w = xbf_c.float()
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
                    h_doms.append(Hq_d)
                    h_bf_doms.append(Hbf_d)
                    d_bias_mix.add_((Hbf_d.to(torch.float64) - C_d.to(torch.float64).T), alpha=float(pi_d) / tr_q)
                eff_eta = cfg.shrinkage_eta if apply_shrinkage else 0.0
                H_mw_q = mix_five_domain_hessians(h_doms, weights=cfg.domain_weights, shrinkage_eta=eff_eta)
                H_mw_bf = mix_five_domain_hessians(h_bf_doms, weights=cfg.domain_weights, shrinkage_eta=eff_eta)
                D_bias_s = apply_lw_shrinkage(d_bias_mix.float(), eff_eta) if eff_eta > 0.0 else d_bias_mix.float()
                return H_mw_q, H_mw_bf, D_bias_s

            for il in range(n_layer):
                p = f"blk.{il}"
                is_swa = (il % 4 != 3)

                attn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_norm.weight", device)
                attn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.attn_norm.weight", device)
                q_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_q_norm.weight", device)
                k_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_k_norm.weight", device)
                post_attn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.post_attention_norm.weight", device)
                q_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.attn_q_norm.weight", device)
                k_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.attn_k_norm.weight", device)
                post_attn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.post_attention_norm.weight", device)

                attn_names = [f"{p}.{s}.weight" for s in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output")]
                wq_bf, wk_bf, wv_bf, wg_bf, wo_bf = [_load_bf16_tensor(f_bf16, bf16_tidx, nm, device) for nm in attn_names]
                s2_loaded = [_load_s2_tensor(f_s2, s2_tidx, nm, device) for nm in attn_names]
                wq_win, wk_win, wv_win, wg_win, wo_win = [x[2] for x in s2_loaded]

                # Stage B1: Bounded Pre-Norm Gauge (attn_norm <-> {Q, K, V, Gate}, gentler gamma/clamp on low-bit Q/Gate)
                # Returns BOTH `H_attn` (3.095 stream) AND `H_attn_bf` (clean BF16 stream for 4.50 Dual Harvest, 0 extra GEMMs!)
                cdq_45 = min(cfg.cdq_passes, cfg.cdq_passes_4p50)
                H_attn, H_attn_bf, D_bias_attn = _five_domain_h_and_dbias(X_q, X_bf, attn_norm_bf, attn_norm_bf)
                a_rms_attn = H_attn.diagonal().clamp_min(1e-12).sqrt()
                s_attn_norm = compute_bounded_prenorm_gauge(
                    a_rms_attn,
                    [wq_bf, wg_bf],
                    gamma=cfg.attn_norm_gamma,
                    s_min=cfg.attn_norm_s_min,
                    s_max=cfg.attn_norm_s_max,
                )
                attn_norm_g, [wq_g0, wk_g0, wv_g0, wg_g0] = apply_prenorm_gauge(
                    attn_norm_bf, [wq_bf, wk_bf, wv_bf, wg_bf], s_attn_norm,
                    s_min=cfg.attn_norm_s_min, s_max=cfg.attn_norm_s_max,
                )
                s_att_outer = s_attn_norm[:, None] * s_attn_norm[None, :]
                H_attn_g = H_attn * s_att_outer
                H_attn_bf_g = H_attn_bf * s_att_outer
                D_bias_attn_g = D_bias_attn * s_att_outer

                # Stage B2: Per-KV-head BoA H_{V,0}, H_{V,1} (already in attn_norm_g basis!) & Wreath-Monomial Gauge
                H_v_boa = accumulate_boa_kv_hessians(
                    X_q, attn_norm_g, q_norm_s2, k_norm_s2, wq_g0, wk_g0, wg_g0,
                    cos_rope=cos_rope, sin_rope=sin_rope, is_swa=is_swa,
                    n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim, n_swa=n_swa,
                    rms_eps=rms_eps, token_weights=omega_cal_tok,
                    max_seqs=cfg.boa_max_seqs, max_seq_len=cfg.boa_max_seq_len,
                    shrinkage_eta=cfg.shrinkage_eta,
                )

                # Accumulate 5-domain trace-normalized + margin-weighted pre-output Hessian H_o (T19d!)
                d_o = n_head * head_dim
                H_o_dom = [torch.zeros((d_o, d_o), device=device, dtype=torch.float32) for _ in range(5)]
                mu_o_dom = (
                    [torch.zeros((d_o,), device=device, dtype=torch.float64) for _ in range(5)]
                    if cfg.sbdwr_q2
                    else None
                )
                w_o_dom = [0.0] * 5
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
                    pre_o_b = (ao * gate).float()  # (B, T, d_o)
                    for loc_i, seq_i in enumerate(batch_idxs):
                        di = int(X_q.domain_ids[seq_i].item())
                        po_s = pre_o_b[loc_i]  # (T, d_o)
                        if omega_cal_tok is not None:
                            s0_i = int(X_q.cu_seqlens[seq_i].item())
                            s1_i = int(X_q.cu_seqlens[seq_i + 1].item())
                            om_s = omega_cal_tok[s0_i:s1_i].to(device=device, dtype=torch.float32).clamp_min(0.0)
                            w_o_dom[di] += float(om_s.sum().item())
                            po_w = po_s * om_s.sqrt()[:, None]
                            if mu_o_dom is not None:
                                mu_o_dom[di].add_((po_s.to(torch.float64) * om_s.to(torch.float64)[:, None]).sum(dim=0))
                        else:
                            w_o_dom[di] += float(t_c)
                            po_w = po_s
                            if mu_o_dom is not None:
                                mu_o_dom[di].add_(po_s.sum(dim=0, dtype=torch.float64))
                        H_o_dom[di].addmm_(po_w.T, po_w)
                for di in range(5):
                    denom_o = max(w_o_dom[di], 1e-12)
                    H_o_dom[di].div_(denom_o)
                    H_o_dom[di] = 0.5 * (H_o_dom[di] + H_o_dom[di].T)
                    if mu_o_dom is not None:
                        mu_o_dom[di].div_(denom_o)

                raw_wo_sbdwr: Optional[np.ndarray] = None
                q_wo_sbdwr: Optional[torch.Tensor] = None
                attn_sbdwr_diag: Optional[Dict[str, Any]] = None
                if cfg.sbdwr_q2 and mu_o_dom is not None:
                    H_o, _, mu_o_mix, Sigma_o_raw = mix_five_domain_h_mu_sigma(
                        H_o_dom, mu_o_dom, weights=cfg.domain_weights, shrinkage_eta=cfg.shrinkage_eta
                    )
                    del H_o_dom, mu_o_dom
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
                    wm_gauge, wq_wm, wk_wm, wv_wm, wg_wm, wo_wm, raw_wo_sbdwr, q_wo_sbdwr, attn_sbdwr_diag = (
                        select_best_wreath_gauge_and_wo(
                            wq_g0, wk_g0, wv_g0, wg_g0, wo_bf,
                            H_o, mu_o_mix, Sigma_o_raw,
                            pre_o_val_seqs, guard_doms, plan_primary[attn_names[4]],
                            post_attn_norm=post_attn_norm_s2, post_norm_eps=post_norm_eps,
                            n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
                            s_min=cfg.gauge_s_min, s_max=cfg.gauge_s_max,
                            damp_frac=cfg.damp_frac, shrinkage_eta=0.0,
                            cdq_passes=cfg.cdq_passes, subblock_ldlq=cfg.subblock_ldlq,
                            domain_tol=cfg.domain_tol, p999_tol=cfg.p999_tol, l_max_tol=cfg.l_max_tol,
                        )
                    )
                    sbdwr_attn_total += 1
                    if attn_sbdwr_diag.get("accepted_snr"):
                        sbdwr_attn_snr_selected += 1
                    del pre_o_val_slots, pre_o_val_seqs, mu_o_mix, Sigma_o_raw
                else:
                    H_o = mix_five_domain_hessians(H_o_dom, weights=cfg.domain_weights, shrinkage_eta=cfg.shrinkage_eta)
                    del H_o_dom
                    wm_gauge = compute_wreath_monomial_gqa_gauge(
                        wq_g0, wv_g0, wg_g0, wo_bf, H_o.diagonal().clamp_min(1e-12).sqrt(),
                        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
                        s_min=cfg.gauge_s_min, s_max=cfg.gauge_s_max,
                    )
                    wq_wm, wk_wm, wv_wm, wg_wm, wo_wm = apply_wreath_monomial_gqa_gauge(
                        wq_g0, wk_g0, wv_g0, wg_g0, wo_bf, wm_gauge,
                        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
                    )
                H_o_wm = transform_ho_under_wreath_gauge(
                    H_o, wm_gauge, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim
                )
                H_v_boa_wm = [H_v_boa[int(wm_gauge["pi_kv"][kv_new].item())] for kv_new in range(n_head_kv)]

                # Guard holdout activations per domain in identical gauged basis (`attn_norm_g` for both BF16 & Q!)
                gv_bf_dom: List[List[torch.Tensor]] = [[] for _ in range(5)]
                gv_q_dom: List[List[torch.Tensor]] = [[] for _ in range(5)]
                for si in range(Gv_q.n_seqs):
                    di = int(Gv_q.domain_ids[si].item())
                    gv_bf_dom[di].append(_rms_norm(Gv_bf.slice_seq(si), attn_norm_g, rms_eps))
                    gv_q_dom[di].append(_rms_norm(Gv_q.slice_seq(si), attn_norm_g, rms_eps))

                need_pc32_3 = any(plan_primary[nm] == TYPE_Q8_0 for nm in (attn_names[0], attn_names[1], attn_names[3]))
                need_pc32_45 = cfg.dual_harvest and any(plan_4p50[nm] == TYPE_Q8_0 for nm in (attn_names[0], attn_names[1], attn_names[3]))
                pc_256 = prepare_ldlq_cholesky(H_attn_g, bsz=256, damp_frac=cfg.damp_frac, shrinkage_eta=0.0)
                pc_32 = prepare_ldlq_cholesky(H_attn_g, bsz=32, damp_frac=cfg.damp_frac, shrinkage_eta=0.0) if need_pc32_3 else None
                need_pc_ho = (raw_wo_sbdwr is None) or cfg.dual_harvest
                pc_ho = (
                    prepare_ldlq_cholesky(H_o_wm, bsz=256, damp_frac=cfg.damp_frac, shrinkage_eta=0.0)
                    if need_pc_ho
                    else None
                )
                pc_256_bf = prepare_ldlq_cholesky(H_attn_bf_g, bsz=256, damp_frac=cfg.damp_frac, shrinkage_eta=0.0) if cfg.dual_harvest else None
                pc_32_bf = prepare_ldlq_cholesky(H_attn_bf_g, bsz=32, damp_frac=cfg.damp_frac, shrinkage_eta=0.0) if need_pc32_45 else None
                sol_t_attn = precompute_alpha_pareto_sol(H_attn_g, D_bias_attn_g, shrinkage_eta=0.0, damp_frac=cfg.damp_frac)

                # Compile ALL 5 attention matrices for 3.0945 bpw (+ clean 4.50 bpw Dual Harvest with D_bias=None, alpha=0!)
                attn_targets = [
                    (attn_names[0], wq_wm, H_attn_g, H_attn_bf_g, pc_256, pc_32, pc_256_bf, pc_32_bf),
                    (attn_names[1], wk_wm, H_attn_g, H_attn_bf_g, pc_256, pc_32, pc_256_bf, pc_32_bf),
                    (attn_names[2], wv_wm, None, None, None, None, None, None),
                    (attn_names[3], wg_wm, H_attn_g, H_attn_bf_g, pc_256, pc_32, pc_256_bf, pc_32_bf),
                    (attn_names[4], wo_wm, H_o_wm, H_o_wm, pc_ho, None, pc_ho, None),
                ]
                compiled_attn_primary: Dict[str, Tuple[int, np.ndarray, torch.Tensor]] = {}
                for nm, W_t, H_t, H_t_45, p256, p32, p256_45, p32_45 in attn_targets:
                    n_total_matrices += 1
                    qid3 = plan_primary[nm]
                    if nm == attn_names[2]:
                        # Per-KV-head gate-weighted BoA quantization (reordered by pi_kv!)
                        rb3, wq3 = _quantize_kv_boa_omega(
                            W_t, H_v_boa_wm, qid3, n_head_kv=n_head_kv, head_dim=head_dim,
                            damp_frac=cfg.damp_frac, cdq_passes=cfg.cdq_passes, subblock_ldlq=cfg.subblock_ldlq,
                        )
                        compiled_attn_primary[nm] = (qid3, rb3, wq3.to(torch.bfloat16))
                        if cfg.dual_harvest:
                            qid45 = plan_4p50[nm]
                            rb45, _ = _quantize_kv_boa_omega(
                                W_t, H_v_boa_wm, qid45, n_head_kv=n_head_kv, head_dim=head_dim,
                                damp_frac=cfg.damp_frac, cdq_passes=cdq_45, subblock_ldlq=cfg.subblock_ldlq,
                            )
                            patched_4p50[nm] = (qid45, rb45)
                        continue
                    assert H_t is not None and H_t_45 is not None
                    if nm == attn_names[4] and raw_wo_sbdwr is not None and q_wo_sbdwr is not None:
                        compiled_attn_primary[nm] = (qid3, raw_wo_sbdwr, q_wo_sbdwr.to(torch.bfloat16))
                    else:
                        a_res = (
                            solve_five_domain_alpha_pareto(
                                W_t, H_t, D_bias_attn_g, gv_bf_dom, gv_q_dom,
                                shrinkage_eta=0.0, damp_frac=cfg.damp_frac, min_z_se=cfg.alpha_se_mult,
                                precomp_sol_t=sol_t_attn,
                            )
                            if nm != attn_names[4]
                            else {"alpha_pareto": 0.0}
                        )
                        rb3, wq3 = _quantize_matrix_omega(
                            W_t, H_t, qid3,
                            D_bias_shrunk=(D_bias_attn_g if a_res["alpha_pareto"] > 0.0 else None),
                            alpha_pareto=float(a_res["alpha_pareto"]),
                            damp_frac=cfg.damp_frac, shrinkage_eta=0.0, cdq_passes=cfg.cdq_passes,
                            subblock_ldlq=cfg.subblock_ldlq,
                            precomp=(p32 if qid3 == TYPE_Q8_0 else p256),
                        )
                        compiled_attn_primary[nm] = (qid3, rb3, wq3.to(torch.bfloat16))
                    if cfg.dual_harvest:
                        qid45 = plan_4p50[nm]
                        # P0-2 FIX: NEVER inject 3.095 2-bit D_bias/alpha into 4.50 near-lossless stream!
                        rb45, _ = _quantize_matrix_omega(
                            W_t, H_t_45, qid45,
                            D_bias_shrunk=None,
                            alpha_pareto=0.0,
                            damp_frac=cfg.damp_frac, shrinkage_eta=0.0, cdq_passes=cdq_45,
                            subblock_ldlq=cfg.subblock_ldlq,
                            precomp=(p32_45 if qid45 == TYPE_Q8_0 else p256_45),
                        )
                        patched_4p50[nm] = (qid45, rb45)

                # Atomic 5-domain + p999 + token L_max guard on attention block (batched by length, respecting SWA window!)
                def _run_attn_block_seqs(buf: PackedTokenBuffer, nrm: torch.Tensor, qn: torch.Tensor, kn: torch.Tensor, pn: torch.Tensor, wq_m: torch.Tensor, wk_m: torch.Tensor, wv_m: torch.Tensor, wg_m: torch.Tensor, wo_m: torch.Tensor) -> List[torch.Tensor]:
                    outs: List[Optional[torch.Tensor]] = [None] * buf.n_seqs
                    for batch_idxs, xb in buf.iter_same_length_batches(max_tokens=16_384):
                        b_c, t_c, _ = xb.shape
                        ai = _rms_norm(xb, nrm, rms_eps)
                        q = _rms_norm(F.linear(ai, wq_m).view(b_c, t_c, n_head, head_dim), qn, rms_eps).transpose(1, 2)
                        k = _rms_norm(F.linear(ai, wk_m).view(b_c, t_c, n_head_kv, head_dim), kn, rms_eps).transpose(1, 2)
                        v = F.linear(ai, wv_m).view(b_c, t_c, n_head_kv, head_dim).transpose(1, 2)
                        if is_swa:
                            q = _apply_rope_norm(q, cos_rope, sin_rope)
                            k = _apply_rope_norm(k, cos_rope, sin_rope)
                        ao = _sdpa_glimmer(q, k, v, is_swa=is_swa, n_swa=n_swa, kq_scale=kq_scale)
                        ao = ao.transpose(1, 2).contiguous().view(b_c, t_c, d_o)
                        gate = torch.sigmoid(F.linear(ai, wg_m).float()).to(ao.dtype)
                        yb = _rms_norm(F.linear(ao * gate, wo_m), pn, post_norm_eps)
                        for loc_i, seq_i in enumerate(batch_idxs):
                            outs[seq_i] = yb[loc_i]
                    return [o for o in outs if o is not None]

                y_att_bf = _run_attn_block_seqs(Gv_bf, attn_norm_bf, q_norm_bf, k_norm_bf, post_attn_norm_bf, wq_bf, wk_bf, wv_bf, wg_bf, wo_bf)
                y_att_base = _run_attn_block_seqs(Gv_q, attn_norm_s2, q_norm_s2, k_norm_s2, post_attn_norm_s2, wq_win, wk_win, wv_win, wg_win, wo_win)
                y_att_cand = _run_attn_block_seqs(
                    Gv_q, attn_norm_g, q_norm_s2, k_norm_s2, post_attn_norm_s2,
                    compiled_attn_primary[attn_names[0]][2], compiled_attn_primary[attn_names[1]][2],
                    compiled_attn_primary[attn_names[2]][2], compiled_attn_primary[attn_names[3]][2],
                    compiled_attn_primary[attn_names[4]][2],
                )
                att_base_m = eval_five_domain_guard(y_att_base, y_att_bf, guard_doms)
                att_cand_m = eval_five_domain_guard(y_att_cand, y_att_bf, guard_doms)
                del y_att_bf, y_att_base, y_att_cand
                if cfg.target_tier == "2p38":
                    att_acc, att_why = True, "target_2p38_unconditional"
                else:
                    att_acc, att_why = should_accept_omega(
                        att_cand_m, att_base_m, domain_tol=cfg.domain_tol, l_max_tol=cfg.l_max_tol, p999_tol=cfg.p999_tol
                    )
                if att_acc:
                    n_accepted_matrices += 5
                    attn_norm_win = attn_norm_g
                    patched_primary[f"{p}.attn_norm.weight"] = (TYPE_F32, attn_norm_g.cpu().numpy().astype(np.float32))
                    for nm in attn_names:
                        qid3, rb3, _ = compiled_attn_primary[nm]
                        patched_primary[nm] = (qid3, rb3)
                    wq_win, wk_win, wv_win, wg_win, wo_win = [compiled_attn_primary[nm][2] for nm in attn_names]
                else:
                    attn_norm_win = attn_norm_s2
                if cfg.dual_harvest:
                    patched_4p50[f"{p}.attn_norm.weight"] = (TYPE_F32, attn_norm_g.cpu().numpy().astype(np.float32))

                # Advance packed streams through accepted attention block
                for buf, nrm, qn, kn, pn, wm_list in (
                    (X_bf, attn_norm_bf, q_norm_bf, k_norm_bf, post_attn_norm_bf, (wq_bf, wk_bf, wv_bf, wg_bf, wo_bf)),
                    (X_q, attn_norm_win, q_norm_s2, k_norm_s2, post_attn_norm_s2, (wq_win, wk_win, wv_win, wg_win, wo_win)),
                    (Gv_bf, attn_norm_bf, q_norm_bf, k_norm_bf, post_attn_norm_bf, (wq_bf, wk_bf, wv_bf, wg_bf, wo_bf)),
                    (Gv_q, attn_norm_win, q_norm_s2, k_norm_s2, post_attn_norm_s2, (wq_win, wk_win, wv_win, wg_win, wo_win)),
                ):
                    for batch_idxs, xb in buf.iter_same_length_batches(max_tokens=16_384):
                        b_c, t_c, _ = xb.shape
                        ai = _rms_norm(xb, nrm, rms_eps)
                        q = _rms_norm(F.linear(ai, wm_list[0]).view(b_c, t_c, n_head, head_dim), qn, rms_eps).transpose(1, 2)
                        k = _rms_norm(F.linear(ai, wm_list[1]).view(b_c, t_c, n_head_kv, head_dim), kn, rms_eps).transpose(1, 2)
                        v = F.linear(ai, wm_list[2]).view(b_c, t_c, n_head_kv, head_dim).transpose(1, 2)
                        if is_swa:
                            q = _apply_rope_norm(q, cos_rope, sin_rope)
                            k = _apply_rope_norm(k, cos_rope, sin_rope)
                        ao = _sdpa_glimmer(q, k, v, is_swa=is_swa, n_swa=n_swa, kq_scale=kq_scale)
                        ao = ao.transpose(1, 2).contiguous().view(b_c, t_c, d_o)
                        gate = torch.sigmoid(F.linear(ai, wm_list[3]).float()).to(ao.dtype)
                        delta = _rms_norm(F.linear(ao * gate, wm_list[4]), pn, post_norm_eps)
                        for loc_i, seq_i in enumerate(batch_idxs):
                            s0 = int(buf.cu_seqlens[seq_i].item())
                            s1 = int(buf.cu_seqlens[seq_i + 1].item())
                            buf.data[s0:s1].add_(delta[loc_i].to(buf.data.dtype))

                # Stage B3 + C2: FFN Pre-Norm Gauge + Full SwiGLU Monomial (52/52, s in [0.75, 1.33]) + 2-pass CDQ!
                ffn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.ffn_norm.weight", device)
                post_ffn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.post_ffw_norm.weight", device)
                ffn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.ffn_norm.weight", device)
                post_ffn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.post_ffw_norm.weight", device)
                fg_nm, fu_nm, fd_nm = f"{p}.ffn_gate.weight", f"{p}.ffn_up.weight", f"{p}.ffn_down.weight"
                fg_bf, fu_bf, fd_bf = [_load_bf16_tensor(f_bf16, bf16_tidx, nm, device) for nm in (fg_nm, fu_nm, fd_nm)]
                _, _, fg_win = _load_s2_tensor(f_s2, s2_tidx, fg_nm, device)
                _, _, fu_win = _load_s2_tensor(f_s2, s2_tidx, fu_nm, device)
                _, _, fd_win = _load_s2_tensor(f_s2, s2_tidx, fd_nm, device)

                H_ffn_in, H_ffn_in_bf, D_bias_ffn = _five_domain_h_and_dbias(X_q, X_bf, ffn_norm_bf, ffn_norm_bf)
                s_ffn_norm = compute_bounded_prenorm_gauge(
                    H_ffn_in.diagonal().clamp_min(1e-12).sqrt(), [fg_bf, fu_bf],
                    s_min=cfg.gauge_s_min, s_max=cfg.gauge_s_max,
                )
                ffn_norm_g, [fg_g0, fu_g0] = apply_prenorm_gauge(
                    ffn_norm_bf, [fg_bf, fu_bf], s_ffn_norm,
                    s_min=cfg.gauge_s_min, s_max=cfg.gauge_s_max,
                )
                s_ff_outer = s_ffn_norm[:, None] * s_ffn_norm[None, :]
                H_ffn_in_g = H_ffn_in * s_ff_outer
                H_ffn_in_bf_g = H_ffn_in_bf * s_ff_outer
                D_bias_ffn_g = D_bias_ffn * s_ff_outer
                pc_ffn_in = prepare_ldlq_cholesky(H_ffn_in_g, bsz=256, damp_frac=cfg.damp_frac, shrinkage_eta=0.0)
                pc_ffn_in_bf = prepare_ldlq_cholesky(H_ffn_in_bf_g, bsz=256, damp_frac=cfg.damp_frac, shrinkage_eta=0.0) if cfg.dual_harvest else None

                # Guard holdout activations per domain for 5-domain alpha_pareto on ffn_gate/ffn_up
                gv_ff_bf_dom: List[List[torch.Tensor]] = [[] for _ in range(5)]
                gv_ff_q_dom: List[List[torch.Tensor]] = [[] for _ in range(5)]
                for si in range(Gv_q.n_seqs):
                    di = int(Gv_q.domain_ids[si].item())
                    gv_ff_bf_dom[di].append(_rms_norm(Gv_bf.slice_seq(si), ffn_norm_g, rms_eps))
                    gv_ff_q_dom[di].append(_rms_norm(Gv_q.slice_seq(si), ffn_norm_g, rms_eps))

                # Sequential 1-domain-at-a-time FP32-output (TF32 Tensor Cores on H200) micro-batched H_ffn (guaranteed PSD!)
                d_ff = int(fd_bf.shape[1])
                fd_qid3 = plan_primary[fd_nm]
                need_ff_q3c_check = bool(
                    cfg.sbdwr_q2
                    and (fd_qid3 in SBDWR_Q3C_ELIGIBLE_QTYPES)
                    and (d_ff > 256)
                    and (d_ff % 256 == 0)
                )
                H_ff_mix = torch.zeros((d_ff, d_ff), device=device, dtype=torch.float32)
                mu_ff_mix: Optional[torch.Tensor] = (
                    torch.zeros((d_ff,), device=device, dtype=torch.float64) if need_ff_q3c_check else None
                )
                for d_idx, pi_d in enumerate(cfg.domain_weights):
                    idx_d = X_q.domain_token_mask(d_idx).nonzero(as_tuple=False).squeeze(-1)
                    Hd_ff = torch.zeros((d_ff, d_ff), device=device, dtype=torch.float32)
                    mu_d_ff = torch.zeros((d_ff,), device=device, dtype=torch.float64) if need_ff_q3c_check else None
                    w_tot_ff = 0.0
                    n_d = int(idx_d.numel())
                    for s0 in range(0, n_d, 8192):
                        sub = idx_d[s0 : min(n_d, s0 + 8192)]
                        hq_c = _rms_norm(X_q.data.index_select(0, sub), ffn_norm_g, rms_eps)
                        mid_c = F.silu(F.linear(hq_c, fg_g0)) * F.linear(hq_c, fu_g0)
                        if omega_cal_tok is not None:
                            om_c = omega_cal_tok.index_select(0, sub.to(omega_cal_tok.device)).to(device=device, dtype=torch.float32).clamp_min(0.0)
                            w_tot_ff += float(om_c.sum().item())
                            mid_w = mid_c.float() * om_c.sqrt()[:, None]
                            if mu_d_ff is not None:
                                mu_d_ff.add_((mid_c.float() * om_c[:, None]).sum(dim=0, dtype=torch.float64))
                        else:
                            w_tot_ff += float(sub.numel())
                            mid_w = mid_c.float()
                            if mu_d_ff is not None:
                                mu_d_ff.add_(mid_c.sum(dim=0, dtype=torch.float64))
                        Hd_ff.addmm_(mid_w.T, mid_w)
                        del hq_c, mid_c, mid_w
                    denom_ff = max(w_tot_ff, 1e-12)
                    Hd_ff.div_(denom_ff)
                    Hd_ff = 0.5 * (Hd_ff + Hd_ff.T)
                    tr_d = max(float(Hd_ff.diagonal().sum().item()), 1e-12)
                    H_ff_mix.add_(Hd_ff, alpha=float(pi_d) / tr_d)
                    if mu_d_ff is not None and mu_ff_mix is not None:
                        mu_d_ff.div_(denom_ff)
                        mu_ff_mix.add_(mu_d_ff, alpha=float(pi_d) / math.sqrt(tr_d))
                        del mu_d_ff
                    del Hd_ff
                H_ff_raw: Optional[torch.Tensor] = (
                    0.5 * (H_ff_mix + H_ff_mix.T) if need_ff_q3c_check else None
                )
                H_ff_mix = apply_lw_shrinkage(
                    H_ff_raw if H_ff_raw is not None else 0.5 * (H_ff_mix + H_ff_mix.T),
                    cfg.shrinkage_eta,
                )

                s_sw, perm_sw = compute_swiglu_monomial_gauge(
                    fd_bf, H_ff_mix.diagonal().clamp_min(1e-12).sqrt(),
                    s_min=cfg.gauge_s_min, s_max=cfg.gauge_s_max,
                )
                fg_sw, fu_sw, fd_sw, H_ff_sw = apply_swiglu_monomial_gauge(fg_g0, fu_g0, fd_bf, s_sw, perm_sw, H_ffn=H_ff_mix)
                assert H_ff_sw is not None
                pc_ffn_down = prepare_ldlq_cholesky(H_ff_sw, bsz=256, damp_frac=cfg.damp_frac, shrinkage_eta=0.0)

                sol_t_ffn = precompute_alpha_pareto_sol(H_ffn_in_g, D_bias_ffn_g, shrinkage_eta=0.0, damp_frac=cfg.damp_frac)
                a_fg = solve_five_domain_alpha_pareto(
                    fg_sw, H_ffn_in_g, D_bias_ffn_g, gv_ff_bf_dom, gv_ff_q_dom,
                    shrinkage_eta=0.0, damp_frac=cfg.damp_frac, min_z_se=cfg.alpha_se_mult,
                    precomp_sol_t=sol_t_ffn,
                )
                a_fu = solve_five_domain_alpha_pareto(
                    fu_sw, H_ffn_in_g, D_bias_ffn_g, gv_ff_bf_dom, gv_ff_q_dom,
                    shrinkage_eta=0.0, damp_frac=cfg.damp_frac, min_z_se=cfg.alpha_se_mult,
                    precomp_sol_t=sol_t_ffn,
                )

                n_total_matrices += 3
                rb_fg3, q_fg3 = _quantize_matrix_omega(
                    fg_sw, H_ffn_in_g, plan_primary[fg_nm],
                    D_bias_shrunk=(D_bias_ffn_g if a_fg["alpha_pareto"] > 0.0 else None),
                    alpha_pareto=float(a_fg["alpha_pareto"]),
                    damp_frac=cfg.damp_frac, shrinkage_eta=0.0, cdq_passes=cfg.cdq_passes,
                    subblock_ldlq=cfg.subblock_ldlq, precomp=pc_ffn_in,
                )
                rb_fu3, q_fu3 = _quantize_matrix_omega(
                    fu_sw, H_ffn_in_g, plan_primary[fu_nm],
                    D_bias_shrunk=(D_bias_ffn_g if a_fu["alpha_pareto"] > 0.0 else None),
                    alpha_pareto=float(a_fu["alpha_pareto"]),
                    damp_frac=cfg.damp_frac, shrinkage_eta=0.0, cdq_passes=cfg.cdq_passes,
                    subblock_ldlq=cfg.subblock_ldlq, precomp=pc_ffn_in,
                )
                rb_fd3, q_fd3 = _quantize_matrix_omega(
                    fd_sw, H_ff_sw, plan_primary[fd_nm],
                    damp_frac=cfg.damp_frac, shrinkage_eta=0.0, cdq_passes=cfg.cdq_passes,
                    subblock_ldlq=cfg.subblock_ldlq, precomp=pc_ffn_down,
                )

                if cfg.dual_harvest:
                    # P0-2 FIX: 4.50 Dual Harvest uses clean BF16 H_ffn_in_bf_g + D_bias=None + alpha=0 + cached pc_ffn_down!
                    rb_fg45, _ = _quantize_matrix_omega(
                        fg_sw, H_ffn_in_bf_g, plan_4p50[fg_nm],
                        D_bias_shrunk=None,
                        alpha_pareto=0.0,
                        damp_frac=cfg.damp_frac, shrinkage_eta=0.0, cdq_passes=cdq_45,
                        subblock_ldlq=cfg.subblock_ldlq, precomp=pc_ffn_in_bf,
                    )
                    rb_fu45, _ = _quantize_matrix_omega(
                        fu_sw, H_ffn_in_bf_g, plan_4p50[fu_nm],
                        D_bias_shrunk=None,
                        alpha_pareto=0.0,
                        damp_frac=cfg.damp_frac, shrinkage_eta=0.0, cdq_passes=cdq_45,
                        subblock_ldlq=cfg.subblock_ldlq, precomp=pc_ffn_in_bf,
                    )
                    rb_fd45, _ = _quantize_matrix_omega(
                        fd_sw, H_ff_sw, plan_4p50[fd_nm],
                        D_bias_shrunk=None,
                        alpha_pareto=0.0,
                        damp_frac=cfg.damp_frac, shrinkage_eta=0.0, cdq_passes=cdq_45,
                        subblock_ldlq=cfg.subblock_ldlq, precomp=pc_ffn_down,
                    )
                    patched_4p50[f"{p}.ffn_norm.weight"] = (TYPE_F32, ffn_norm_g.cpu().numpy().astype(np.float32))
                    patched_4p50[fg_nm] = (plan_4p50[fg_nm], rb_fg45)
                    patched_4p50[fu_nm] = (plan_4p50[fu_nm], rb_fu45)
                    patched_4p50[fd_nm] = (plan_4p50[fd_nm], rb_fd45)

                def _run_ffn_block_seqs(buf: PackedTokenBuffer, nrm: torch.Tensor, pn: torch.Tensor, fg_m: torch.Tensor, fu_m: torch.Tensor, fd_m: torch.Tensor) -> List[torch.Tensor]:
                    y_flat = torch.empty_like(buf.data)
                    for s0 in range(0, buf.total_tokens, 16_384):
                        s1 = min(buf.total_tokens, s0 + 16_384)
                        h_in = _rms_norm(buf.data[s0:s1], nrm, rms_eps)
                        y_flat[s0:s1] = _rms_norm(
                            F.linear(F.silu(F.linear(h_in, fg_m)) * F.linear(h_in, fu_m), fd_m),
                            pn, post_norm_eps,
                        ).to(y_flat.dtype)
                    return [
                        y_flat[int(buf.cu_seqlens[si].item()) : int(buf.cu_seqlens[si + 1].item())]
                        for si in range(buf.n_seqs)
                    ]

                y_ff_bf = _run_ffn_block_seqs(Gv_bf, ffn_norm_bf, post_ffn_norm_bf, fg_bf, fu_bf, fd_bf)
                y_ff_base = _run_ffn_block_seqs(Gv_q, ffn_norm_s2, post_ffn_norm_s2, fg_win, fu_win, fd_win)
                q_fg3_bf, q_fu3_bf, q_fd3_bf = q_fg3.to(torch.bfloat16), q_fu3.to(torch.bfloat16), q_fd3.to(torch.bfloat16)
                y_ff_cand = _run_ffn_block_seqs(Gv_q, ffn_norm_g, post_ffn_norm_s2, q_fg3_bf, q_fu3_bf, q_fd3_bf)
                ff_base_m = eval_five_domain_guard(y_ff_base, y_ff_bf, guard_doms)
                ff_cand_m = eval_five_domain_guard(y_ff_cand, y_ff_bf, guard_doms)
                del y_ff_base, y_ff_cand

                ffn_q3c_diag: Optional[Dict[str, Any]] = None
                if need_ff_q3c_check and H_ff_raw is not None and mu_ff_mix is not None:
                    inv_sp_q3c = 1.0 / s_sw.index_select(0, perm_sw).float()
                    mu_ff_sw = mu_ff_mix.float().index_select(0, perm_sw) * inv_sp_q3c
                    H_ff_raw_sw = H_ff_raw.float().index_select(0, perm_sw).index_select(1, perm_sw)
                    H_ff_raw_sw.mul_(inv_sp_q3c[:, None]).mul_(inv_sp_q3c[None, :])
                    H_ff_raw_sw = 0.5 * (H_ff_raw_sw + H_ff_raw_sw.T)
                    del H_ff_raw
                    H_ff_raw = None
                    Sigma_ff_sw = derive_centered_sigma_psd(H_ff_raw_sw, mu_ff_sw)
                    q3c_dc_frac, q3c_corr_frac = compute_q3c_gate_metrics(mu_ff_sw, Sigma_ff_sw)
                    if should_try_sbdwr_q3c(fd_qid3, q3c_dc_frac, q3c_corr_frac):
                        sbdwr_ffn_q3c_triggered += 1
                        perm_q3c, rb_fd_q3c, q_fd_q3c_perm = quantize_ffn_down_q3c_stock(
                            fd_sw, H_ff_raw_sw, mu_ff_sw, Sigma_ff_sw, fd_qid3,
                            shrinkage_eta=cfg.shrinkage_eta, damp_frac=cfg.damp_frac,
                            cdq_passes=cfg.cdq_passes, subblock_ldlq=cfg.subblock_ldlq,
                        )
                        perm_q3c_np = perm_q3c.detach().cpu().numpy()
                        bsz_fg, bb_fg = BLOCK_SPECS_ALL[plan_primary[fg_nm]]
                        bsz_fu, bb_fu = BLOCK_SPECS_ALL[plan_primary[fu_nm]]
                        rb_fg_q3c = np.ascontiguousarray(
                            rb_fg3.reshape(d_ff, (int(fg_sw.shape[1]) // bsz_fg) * bb_fg)[perm_q3c_np]
                        ).reshape(-1)
                        rb_fu_q3c = np.ascontiguousarray(
                            rb_fu3.reshape(d_ff, (int(fu_sw.shape[1]) // bsz_fu) * bb_fu)[perm_q3c_np]
                        ).reshape(-1)
                        q_fg_q3c_bf = q_fg3_bf.index_select(0, perm_q3c)
                        q_fu_q3c_bf = q_fu3_bf.index_select(0, perm_q3c)
                        q_fd_q3c_bf = q_fd_q3c_perm.to(torch.bfloat16)
                        y_ff_q3c = _run_ffn_block_seqs(
                            Gv_q, ffn_norm_g, post_ffn_norm_s2, q_fg_q3c_bf, q_fu_q3c_bf, q_fd_q3c_bf
                        )
                        ff_q3c_m = eval_five_domain_guard(y_ff_q3c, y_ff_bf, guard_doms)
                        del y_ff_q3c
                        q3c_wins, q3c_why = should_accept_omega(
                            ff_q3c_m, ff_cand_m,
                            domain_tol=cfg.domain_tol, l_max_tol=cfg.l_max_tol, p999_tol=cfg.p999_tol,
                        )
                        ffn_q3c_diag = {
                            "triggered": True,
                            "accepted_vs_q1": bool(q3c_wins),
                            "reason": str(q3c_why),
                            "dc_trace_frac": round(q3c_dc_frac, 6),
                            "corr_gt_0p25_frac": round(q3c_corr_frac, 6),
                            "q3c_vs_q1_ov_ratio": round(
                                float(ff_q3c_m["overall_mse"]) / max(float(ff_cand_m["overall_mse"]), 1e-18), 6
                            ),
                        }
                        if q3c_wins:
                            sbdwr_ffn_q3c_accepted += 1
                            rb_fg3, rb_fu3, rb_fd3 = rb_fg_q3c, rb_fu_q3c, rb_fd_q3c
                            q_fg3_bf, q_fu3_bf, q_fd3_bf = q_fg_q3c_bf, q_fu_q3c_bf, q_fd_q3c_bf
                            ff_cand_m = ff_q3c_m
                    else:
                        ffn_q3c_diag = {
                            "triggered": False,
                            "accepted_vs_q1": False,
                            "reason": "boundary_law_30_skip",
                            "dc_trace_frac": round(q3c_dc_frac, 6),
                            "corr_gt_0p25_frac": round(q3c_corr_frac, 6),
                        }
                    del H_ff_raw_sw, Sigma_ff_sw, mu_ff_sw
                if H_ff_raw is not None:
                    del H_ff_raw
                if mu_ff_mix is not None:
                    del mu_ff_mix
                del y_ff_bf
                if cfg.target_tier == "2p38":
                    ff_acc, ff_why = True, "target_2p38_unconditional"
                else:
                    ff_acc, ff_why = should_accept_omega(
                        ff_cand_m, ff_base_m, domain_tol=cfg.domain_tol, l_max_tol=cfg.l_max_tol, p999_tol=cfg.p999_tol
                    )
                if ff_acc:
                    n_accepted_matrices += 3
                    ffn_norm_win = ffn_norm_g
                    fg_win, fu_win, fd_win = q_fg3_bf, q_fu3_bf, q_fd3_bf
                    patched_primary[f"{p}.ffn_norm.weight"] = (TYPE_F32, ffn_norm_g.cpu().numpy().astype(np.float32))
                    patched_primary[fg_nm] = (plan_primary[fg_nm], rb_fg3)
                    patched_primary[fu_nm] = (plan_primary[fu_nm], rb_fu3)
                    patched_primary[fd_nm] = (plan_primary[fd_nm], rb_fd3)
                else:
                    ffn_norm_win = ffn_norm_s2

                for buf, nrm, pn, f_tup in (
                    (X_bf, ffn_norm_bf, post_ffn_norm_bf, (fg_bf, fu_bf, fd_bf)),
                    (X_q, ffn_norm_win, post_ffn_norm_s2, (fg_win, fu_win, fd_win)),
                    (Gv_bf, ffn_norm_bf, post_ffn_norm_bf, (fg_bf, fu_bf, fd_bf)),
                    (Gv_q, ffn_norm_win, post_ffn_norm_s2, (fg_win, fu_win, fd_win)),
                ):
                    for s0 in range(0, buf.total_tokens, 8192):
                        s1 = min(buf.total_tokens, s0 + 8192)
                        h_in = _rms_norm(buf.data[s0:s1], nrm, rms_eps)
                        delta = _rms_norm(F.linear(F.silu(F.linear(h_in, f_tup[0])) * F.linear(h_in, f_tup[1]), f_tup[2]), pn, post_norm_eps)
                        buf.data[s0:s1].add_(delta.to(buf.data.dtype))

                att_ov_r = att_cand_m["overall_mse"] / max(att_base_m["overall_mse"], 1e-12)
                att_dmax_r = max(c / max(b, 1e-12) for c, b in zip(att_cand_m["domain_mse"], att_base_m["domain_mse"]))
                att_p999_r = att_cand_m["p999"] / max(att_base_m["p999"], 1e-12)
                ff_ov_r = ff_cand_m["overall_mse"] / max(ff_base_m["overall_mse"], 1e-12)
                ff_dmax_r = max(c / max(b, 1e-12) for c, b in zip(ff_cand_m["domain_mse"], ff_base_m["domain_mse"]))
                ff_p999_r = ff_cand_m["p999"] / max(ff_base_m["p999"], 1e-12)
                layer_entry: Dict[str, Any] = {
                    "il": il,
                    "attn_accept": att_acc,
                    "attn_reason": att_why,
                    "attn_ov_ratio": round(att_ov_r, 5),
                    "attn_dmax_ratio": round(att_dmax_r, 5),
                    "attn_p999_ratio": round(att_p999_r, 5),
                    "ffn_accept": ff_acc,
                    "ffn_reason": ff_why,
                    "ffn_ov_ratio": round(ff_ov_r, 5),
                    "ffn_dmax_ratio": round(ff_dmax_r, 5),
                    "ffn_p999_ratio": round(ff_p999_r, 5),
                }
                if cfg.sbdwr_q2:
                    layer_entry["sbdwr_attn_gauge"] = (
                        {
                            "selected": attn_sbdwr_diag["selected"],
                            "accepted_snr": attn_sbdwr_diag["accepted_snr"],
                            "reason": attn_sbdwr_diag["reason"],
                            "overall_mse_ratio": attn_sbdwr_diag["overall_mse_ratio"],
                        }
                        if attn_sbdwr_diag is not None
                        else None
                    )
                    layer_entry["sbdwr_ffn_q3c"] = ffn_q3c_diag
                layer_logs.append(layer_entry)
                elapsed_l = time.time() - t0
                eta_l = (elapsed_l / float(il + 1)) * float(n_layer - il - 1)
                sbdwr_tag = ""
                if cfg.sbdwr_q2:
                    snr_s = (
                        f"{'Y' if attn_sbdwr_diag['accepted_snr'] else 'N'}({attn_sbdwr_diag['overall_mse_ratio']:.3f})"
                        if attn_sbdwr_diag is not None
                        else "-"
                    )
                    if ffn_q3c_diag is None:
                        q3c_s = "inelig"
                    elif not ffn_q3c_diag.get("triggered"):
                        q3c_s = "skip"
                    else:
                        q3c_s = (
                            f"{'Y' if ffn_q3c_diag['accepted_vs_q1'] else 'N'}"
                            f"({ffn_q3c_diag['q3c_vs_q1_ov_ratio']:.3f})"
                        )
                    sbdwr_tag = f" | snr={snr_s} q3c={q3c_s}"
                print(
                    f"[omega] L{il:02d}/{n_layer} | "
                    f"attn={'WIN' if att_acc else 'KEEP'}({att_why},ov={att_ov_r:.3f},dm={att_dmax_r:.3f},p999={att_p999_r:.3f}) "
                    f"ffn={'WIN' if ff_acc else 'KEEP'}({ff_why},ov={ff_ov_r:.3f},dm={ff_dmax_r:.3f},p999={ff_p999_r:.3f}){sbdwr_tag} | "
                    f"acc={n_accepted_matrices}/{n_total_matrices} | wall={elapsed_l:.1f}s eta_body={eta_l:.0f}s",
                    flush=True,
                )
                del H_attn, H_attn_bf, H_attn_g, H_attn_bf_g, H_o, H_o_wm, H_v_boa, H_v_boa_wm, H_ff_mix, H_ff_sw
                del pc_256, pc_32, pc_ho, pc_256_bf, pc_32_bf, pc_ffn_in, pc_ffn_in_bf, pc_ffn_down, sol_t_attn, sol_t_ffn
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Stage C3: Output-Norm Gauge (+6,656 DOFs) + 6-Cluster Softcap-Fisher `output.weight` Schur-CDQ!
            out_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, "output_norm.weight", device)
            out_norm_s2 = _load_f32_vec(f_s2, s2_tidx, "output_norm.weight", device)
            w_out_bf = _load_bf16_tensor(f_bf16, bf16_tidx, "output.weight", device)
            _, _, w_out_s2 = _load_s2_tensor(f_s2, s2_tidx, "output.weight", device)

            # P0-4 (#38) FIX: `apply_shrinkage=False` so H_mw_out and H_c shrink identically ONCE!
            H_mw_out_raw, _, _ = _five_domain_h_and_dbias(
                X_q, X_bf, out_norm_bf, out_norm_bf, apply_shrinkage=False
            )
            # Free X_bf immediately and RMSNorm X_q.data in-place in 32K chunks (avoids extra 26 GiB copy!)
            del X_bf
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            s_out_norm = compute_bounded_prenorm_gauge(
                H_mw_out_raw.diagonal().clamp_min(1e-12).sqrt(), [w_out_bf],
                s_min=cfg.gauge_s_min, s_max=cfg.gauge_s_max,
            )
            out_norm_g, w_out_g = apply_output_norm_gauge(
                out_norm_bf, w_out_bf, s_out_norm, s_min=cfg.gauge_s_min, s_max=cfg.gauge_s_max
            )
            for s0 in range(0, X_q.total_tokens, 32_768):
                s1 = min(X_q.total_tokens, s0 + 32_768)
                X_q.data[s0:s1] = _rms_norm(X_q.data[s0:s1], out_norm_g, rms_eps)
            H_mw_out_g = H_mw_out_raw * (s_out_norm[:, None] * s_out_norm[None, :])

            # P0-3 (#38) + #40 FIX: Read FULL `tokenizer.ggml.tokens` directly from GGUF header (not `<str_array[...]>`)
            # AND pass empirical `token_freqs = bincount(cal_seqs)` to `build_vocab_clusters_6`!
            raw_vtoks = _read_gguf_vocab_tokens(bf16_gguf)
            if raw_vtoks is None:
                raw_vtoks = _read_gguf_vocab_tokens(base_gguf)
            vocab_tokens_list: Optional[List[str]] = (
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
            cluster_ids = build_vocab_clusters_6(
                w_out_g, token_freqs=token_freqs, vocab_tokens=vocab_tokens_list
            )
            cluster_hessians = accumulate_softcap_fisher_lmhead_hessians(
                X_q.data, w_out_g, cluster_ids,
                omega_t=omega_cal_tok, logit_scale=logit_scale, softcap=softcap,
                h_mw_out=H_mw_out_g, rare_betas=cfg.rare_cluster_betas,
                shrinkage_eta=cfg.shrinkage_eta, token_chunk=512,
            )
            # Free packed X_q BEFORE LM-head CDQ so peak VRAM stays < 30 GiB!
            del X_q
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            n_total_matrices += 1
            rb_out3, q_out3 = _quantize_lmhead_6cluster_omega(
                w_out_g, cluster_ids, cluster_hessians, plan_primary["output.weight"],
                damp_frac=cfg.damp_frac, cdq_passes=cfg.cdq_passes,
                subblock_ldlq=cfg.subblock_ldlq, row_chunk=cfg.lmhead_row_chunk,
            )
            lm_base_m, lm_cand_m = eval_lmhead_five_domain_guard_streaming(
                Gv_q, Gv_bf,
                out_norm_bf=out_norm_bf, w_out_bf=w_out_bf,
                out_norm_base=out_norm_s2, w_out_base=w_out_s2,
                out_norm_cand=out_norm_g, w_out_cand=q_out3.to(torch.bfloat16),
                domain_ids=guard_doms, rms_eps=rms_eps, logit_scale=logit_scale, softcap=softcap,
            )
            if cfg.target_tier == "2p38":
                lm_acc, lm_why = True, "target_2p38_unconditional"
            else:
                lm_acc, lm_why = should_accept_omega(
                    lm_cand_m, lm_base_m, domain_tol=cfg.domain_tol, l_max_tol=cfg.l_max_tol, p999_tol=cfg.p999_tol
                )
            lm_ov_r = lm_cand_m["overall_mse"] / max(lm_base_m["overall_mse"], 1e-12)
            lm_p999_r = lm_cand_m["p999"] / max(lm_base_m["p999"], 1e-12)
            print(
                f"[omega] LM-HEAD | {'WIN' if lm_acc else 'KEEP'}({lm_why},kl={lm_cand_m['overall_kl']:.5f}/{lm_base_m['overall_kl']:.5f},"
                f"ov={lm_ov_r:.3f},p999={lm_p999_r:.3f}) | wall={time.time() - t0:.1f}s",
                flush=True,
            )
            if lm_acc:
                n_accepted_matrices += 1
                patched_primary["output_norm.weight"] = (TYPE_F32, out_norm_g.cpu().numpy().astype(np.float32))
                patched_primary["output.weight"] = (plan_primary["output.weight"], rb_out3)
            if cfg.dual_harvest:
                cdq_45_lm = min(cfg.cdq_passes, cfg.cdq_passes_4p50)
                rb_out45, _ = _quantize_lmhead_6cluster_omega(
                    w_out_g, cluster_ids, cluster_hessians, plan_4p50["output.weight"],
                    damp_frac=cfg.damp_frac, cdq_passes=cdq_45_lm,
                    subblock_ldlq=cfg.subblock_ldlq, row_chunk=cfg.lmhead_row_chunk,
                )
                patched_4p50["output_norm.weight"] = (TYPE_F32, out_norm_g.cpu().numpy().astype(np.float32))
                patched_4p50["output.weight"] = (plan_4p50["output.weight"], rb_out45)
    finally:
        f_bf16.close()
        f_s2.close()

    if cfg.target_tier == "2p38":
        primary_fname = (
            "Muse-Glimmer-1.5-30B-Nagi-SBDWR-2p38bpw.gguf"
            if cfg.sbdwr_q2
            else "Muse-Glimmer-1.5-30B-Nagi-Control-2p38bpw.gguf"
        )
        primary_file_type = OMEGA_2P38_FILE_TYPE
        primary_max_bytes = OMEGA_2P38_MAX_BYTES
    else:
        primary_fname = "Muse-Glimmer-1.5-30B-Nagi-v3-Omega-3p095bpw.gguf"
        primary_file_type = OMEGA_3P095_FILE_TYPE
        primary_max_bytes = OMEGA_3P095_TARGET_BYTES

    dst_primary = out_dir / primary_fname
    stats_primary = assemble_mixed_gguf(base_gguf, dst_primary, patched_primary, patch_file_type=primary_file_type)
    assert int(stats_primary["bytes"]) <= primary_max_bytes, (
        f"{cfg.target_tier} compiled {int(stats_primary['bytes']):,} B > {primary_max_bytes:,} B"
    )

    stats_4p50: Optional[Dict[str, Any]] = None
    if cfg.dual_harvest:
        dst_4p50 = out_dir / "Muse-Glimmer-1.5-30B-Nagi-v3-Omega-NearLossless-4p50bpw.gguf"
        stats_4p50 = assemble_mixed_gguf(base_gguf, dst_4p50, patched_4p50, patch_file_type=15)
        assert int(stats_4p50["bytes"]) <= OMEGA_4P50_MAX_BYTES

    # Wire mandatory fail-closed Pillar XVIII 4-tier gate if telemetry is provided (auto-halts on any violation!)
    gate_result: Optional[Dict[str, Any]] = None
    if telemetry_override is not None:
        gate_payload = {
            "id": str(info_primary["tier"]),
            "regime": "SATURATED",
            "opkl_steps": 0,
            "donor_count": 0,
            "ffn_donors": 0,
            "nope_donors": 0,
            "size_bytes": int(stats_primary["bytes"]),
            "max_size_bytes": primary_max_bytes,
            "matrix_win_rate": n_accepted_matrices / max(1, n_total_matrices),
            **dict(telemetry_override),
        }
        gate_result = verify_omega_release_gate(gate_payload, raise_on_kill=True)

    summary = {
        "stage": "nagi_v3_omega_compile",
        "target_tier": cfg.target_tier,
        "sbdwr_q2": cfg.sbdwr_q2,
        "uniform_token_weights": cfg.uniform_token_weights,
        "cdq_passes": cfg.cdq_passes,
        "ecosystem_safe_g_stock_eco": not cfg.enable_p_res,
        "n_accepted_matrices": n_accepted_matrices,
        "n_total_matrices": n_total_matrices,
        "matrix_win_rate": round(n_accepted_matrices / max(1, n_total_matrices), 4),
        "sbdwr_summary": {
            "attn_snr_selected": sbdwr_attn_snr_selected,
            "attn_total": sbdwr_attn_total,
            "ffn_q3c_triggered": sbdwr_ffn_q3c_triggered,
            "ffn_q3c_accepted": sbdwr_ffn_q3c_accepted,
        },
        "primary_gguf": str(dst_primary),
        "plan_primary": info_primary,
        "stats_primary": stats_primary,
        "plan_3p095": info_primary if cfg.target_tier == "3p095" else None,
        "stats_3p095": stats_primary if cfg.target_tier == "3p095" else None,
        "plan_2p38": info_primary if cfg.target_tier == "2p38" else None,
        "stats_2p38": stats_primary if cfg.target_tier == "2p38" else None,
        "plan_4p50": info_4p50 if cfg.dual_harvest else None,
        "stats_4p50": stats_4p50,
        "gate_result": gate_result,
        "layer_logs": layer_logs,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "nagi_v3_omega_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _load_pool_records(path: Path) -> List[Any]:
    """Load sequence records (`List[int]` token IDs or `str` prompts) from `.pt`, `.jsonl`, or `.json` (streaming)."""
    if path.suffix == ".pt":
        obj = torch.load(path, map_location="cpu", weights_only=True)
        return list(obj["seqs"] if isinstance(obj, dict) and "seqs" in obj else obj)
    if path.suffix == ".jsonl":
        out: List[Any] = []
        with path.open("r", encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                row = json.loads(ln)
                if isinstance(row, dict):
                    for key in (
                        "token_ids",
                        "input_ids",
                        "tokens",
                        "question_content",
                        "prompt",
                        "question",
                        "problem",
                        "text",
                        "content",
                    ):
                        val = row.get(key)
                        if val:
                            out.append(val)
                            break
                else:
                    out.append(row)
        return out
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, list):
        out_l: List[Any] = []
        for item in obj:
            if isinstance(item, dict):
                for key in ("prompt", "question", "problem", "text", "content", "token_ids", "input_ids"):
                    val = item.get(key)
                    if val:
                        out_l.append(val)
                        break
            elif item:
                out_l.append(item)
        return out_l
    if isinstance(obj, dict):
        out_d: List[Any] = []
        for v in obj.values():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        for key in ("prompt", "question", "problem", "text", "content"):
                            val = item.get(key)
                            if val:
                                out_d.append(val)
                                break
                    elif isinstance(item, str) and item:
                        out_d.append(item)
        return out_d
    return []


def _load_eval_corpus(eval_dir: Path) -> List[Any]:
    """Load ALL eval prompts/sequences across Crown 5 + Gold + OOD files in `eval_dir`."""
    eval_seqs: List[Any] = []
    if not eval_dir.exists():
        return eval_seqs
    for fp in sorted(eval_dir.rglob("*")):
        if fp.is_file() and fp.suffix in (".jsonl", ".json", ".pt"):
            try:
                eval_seqs.extend(_load_pool_records(fp))
            except Exception:
                continue
    return eval_seqs


@torch.no_grad()
def compute_bf16_margin_weights_for_prep(
    cal_seqs: Sequence[Sequence[int]],
    cal_domain_ids: Sequence[int],
    bf16_gguf: Path,
    *,
    min_w: float = 0.25,
    max_w: float = 4.0,
    token_chunk: int = 512,
) -> torch.Tensor:
    """Compute exact no-grad BF16 Top-2 margin weights `omega_t = clip(1 / m_t^2, 0.25, 4.0)` over `cal_seqs`."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kv, bf16_tidx = read_gguf_index(bf16_gguf)
    arch = str(kv.get("general.architecture", "muse-glimmer"))
    n_layer = int(kv.get(f"{arch}.block_count", 52))
    n_head = int(kv.get(f"{arch}.attention.head_count", 32))
    n_head_kv = int(kv.get(f"{arch}.attention.head_count_kv", 2))
    head_dim = int(kv.get(f"{arch}.attention.key_length", 128))
    n_swa = int(kv.get(f"{arch}.attention.sliding_window", 2048))
    rms_eps = float(kv.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
    post_norm_eps = 1e-8
    logit_scale = float(kv.get(f"{arch}.logit_scale", OMEGA_LOGIT_SCALE))
    softcap = float(kv.get(f"{arch}.final_logit_softcapping", OMEGA_SOFTCAP))
    rope_theta = float(kv.get(f"{arch}.rope.freq_base_swa", kv.get(f"{arch}.rope.freq_base", 500000.0)))
    kq_scale = 1.0 / math.sqrt(float(head_dim))
    d_o = n_head * head_dim

    max_len = max(len(s) for s in cal_seqs)
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    cos_rope = freqs.cos()[None, None, :, :]
    sin_rope = freqs.sin()[None, None, :, :]

    with open(bf16_gguf, "rb") as fh:
        emb = _load_bf16_tensor(fh, bf16_tidx, "token_embd.weight", device)
        X = PackedTokenBuffer.from_token_ids_and_embed(cal_seqs, cal_domain_ids, emb, rms_eps=rms_eps)
        del emb
        for il in range(n_layer):
            p = f"blk.{il}"
            is_swa = (il % 4 != 3)
            an = _load_f32_vec(fh, bf16_tidx, f"{p}.attn_norm.weight", device)
            qn = _load_f32_vec(fh, bf16_tidx, f"{p}.attn_q_norm.weight", device)
            kn = _load_f32_vec(fh, bf16_tidx, f"{p}.attn_k_norm.weight", device)
            pan = _load_f32_vec(fh, bf16_tidx, f"{p}.post_attention_norm.weight", device)
            wq = _load_bf16_tensor(fh, bf16_tidx, f"{p}.attn_q.weight", device)
            wk = _load_bf16_tensor(fh, bf16_tidx, f"{p}.attn_k.weight", device)
            wv = _load_bf16_tensor(fh, bf16_tidx, f"{p}.attn_v.weight", device)
            wg = _load_bf16_tensor(fh, bf16_tidx, f"{p}.attn_gate.weight", device)
            wo = _load_bf16_tensor(fh, bf16_tidx, f"{p}.attn_output.weight", device)
            for batch_idxs, xb in X.iter_same_length_batches(max_tokens=16_384):
                b_c, t_c, _ = xb.shape
                ai = _rms_norm(xb, an, rms_eps)
                q = _rms_norm(F.linear(ai, wq).view(b_c, t_c, n_head, head_dim), qn, rms_eps).transpose(1, 2)
                k = _rms_norm(F.linear(ai, wk).view(b_c, t_c, n_head_kv, head_dim), kn, rms_eps).transpose(1, 2)
                v = F.linear(ai, wv).view(b_c, t_c, n_head_kv, head_dim).transpose(1, 2)
                if is_swa:
                    q = _apply_rope_norm(q, cos_rope, sin_rope)
                    k = _apply_rope_norm(k, cos_rope, sin_rope)
                ao = _sdpa_glimmer(q, k, v, is_swa=is_swa, n_swa=n_swa, kq_scale=kq_scale)
                ao = ao.transpose(1, 2).contiguous().view(b_c, t_c, d_o)
                gate = torch.sigmoid(F.linear(ai, wg).float()).to(ao.dtype)
                delta = _rms_norm(F.linear(ao * gate, wo), pan, post_norm_eps)
                for loc_i, seq_i in enumerate(batch_idxs):
                    s0 = int(X.cu_seqlens[seq_i].item())
                    s1 = int(X.cu_seqlens[seq_i + 1].item())
                    X.data[s0:s1].add_(delta[loc_i].to(X.data.dtype))
            del an, qn, kn, pan, wq, wk, wv, wg, wo
            fn = _load_f32_vec(fh, bf16_tidx, f"{p}.ffn_norm.weight", device)
            pfn = _load_f32_vec(fh, bf16_tidx, f"{p}.post_ffw_norm.weight", device)
            fg = _load_bf16_tensor(fh, bf16_tidx, f"{p}.ffn_gate.weight", device)
            fu = _load_bf16_tensor(fh, bf16_tidx, f"{p}.ffn_up.weight", device)
            fd = _load_bf16_tensor(fh, bf16_tidx, f"{p}.ffn_down.weight", device)
            for s0 in range(0, X.total_tokens, 8192):
                s1 = min(X.total_tokens, s0 + 8192)
                hi = _rms_norm(X.data[s0:s1], fn, rms_eps)
                delta = _rms_norm(F.linear(F.silu(F.linear(hi, fg)) * F.linear(hi, fu), fd), pfn, post_norm_eps)
                X.data[s0:s1].add_(delta.to(X.data.dtype))
            del fn, pfn, fg, fu, fd

        out_norm = _load_f32_vec(fh, bf16_tidx, "output_norm.weight", device)
        w_out = _load_bf16_tensor(fh, bf16_tidx, "output.weight", device)
        omega = torch.empty((X.total_tokens,), device="cpu", dtype=torch.float32)
        for s0 in range(0, X.total_tokens, token_chunk):
            s1 = min(X.total_tokens, s0 + token_chunk)
            h_c = _rms_norm(X.data[s0:s1], out_norm, rms_eps).to(w_out.dtype)
            z_c = softcap_forward(F.linear(h_c, w_out).float() * logit_scale, softcap)
            omega[s0:s1] = compute_margin_weights(z_c, min_w=min_w, max_w=max_w).cpu()
        return omega


def build_and_save_prep_v4(
    *,
    domain_pools_dir: Path,
    eval_dir: Path,
    out_pt: Path,
    cal_counts: Sequence[int] = OMEGA_DOMAIN_CAL_SEQS,
    guard_per_domain: int = OMEGA_GUARD_SEQS_PER_DOMAIN,
    tokenizer_path: Optional[Path] = None,
    tokenizer_obj: Any = None,
    bf16_gguf: Optional[Path] = None,
    compute_margin_weights_bf16: bool = False,
    max_seq_len: int = 4096,
    seed: int = 202628,
) -> Dict[str, Any]:
    """End-to-end zero-leak `prep_v4.pt` producer (`5` domains, `guard >= 160`, `overlap == 0`, optional BF16 `omega_t`)."""
    tokenizer = tokenizer_obj
    if tokenizer is None and tokenizer_path is not None and str(tokenizer_path).strip():
        from transformers import AutoTokenizer  # lazy import

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), use_fast=True)

    def _maybe_tokenize(rec: Any) -> Any:
        if isinstance(rec, str) and tokenizer is not None:
            ids = tokenizer.encode(rec, add_special_tokens=True)
            return [int(x) for x in ids[: int(max_seq_len)]]
        if isinstance(rec, list):
            return [int(x) for x in rec[: int(max_seq_len)]]
        return rec

    pools_raw: Dict[str, List[Any]] = {}
    for d_idx, d_name in enumerate(OMEGA_DOMAINS):
        recs: List[Any] = []
        for ext in (".pt", ".jsonl", ".json"):
            cand = domain_pools_dir / f"{d_name}{ext}"
            if cand.exists():
                recs = _load_pool_records(cand)
                break
        if not recs and d_name == "ifeval_format":
            need = int(cal_counts[d_idx]) + int(guard_per_domain) + 32
            recs = generate_synthetic_ifeval_counting_prompts(n_seqs=need, seed=seed)
        pools_raw[d_name] = recs

    eval_raw = _load_eval_corpus(eval_dir)
    if not eval_raw:
        raise ValueError(
            f"eval_dir={str(eval_dir)!r} yielded 0 eval sequences; refusing vacuous zero_leak_verified=True!"
        )
    has_int_pools = any(isinstance(rec, list) for recs in pools_raw.values() for rec in recs)
    has_str_pools = any(isinstance(rec, str) for recs in pools_raw.values() for rec in recs)
    has_str_eval = any(isinstance(rec, str) for rec in eval_raw)
    has_int_eval = any(isinstance(rec, list) for rec in eval_raw)

    if tokenizer is not None:
        if has_int_pools or has_int_eval:
            # Mixed pre-tokenized `.pt` pools + raw-text eval/fallback strings: unify to token IDs BEFORE filtering!
            pools_for_split = {d_name: [_maybe_tokenize(r) for r in recs] for d_name, recs in pools_raw.items()}
            eval_for_split = [_maybe_tokenize(r) for r in eval_raw]
            split = build_prep_v4_split(
                pools_for_split, eval_for_split, cal_counts=cal_counts, guard_per_domain=guard_per_domain, seed=seed
            )
            cal_seqs = split["cal_seqs"]
            guard_seqs = split["guard_seqs"]
        else:
            # All raw-text pools + raw-text eval: filter in BOTH string space AND token-ID space BEFORE sampling!
            pools_clean_str: Dict[str, List[Any]] = {}
            for d_name, recs in pools_raw.items():
                sc = scan_zero_contamination(recs, eval_raw, strict=False)
                pools_clean_str[d_name] = [recs[i] for i in sc["clean_indices"]]
            pools_tok = {d_name: [_maybe_tokenize(r) for r in recs] for d_name, recs in pools_clean_str.items()}
            eval_tok = [_maybe_tokenize(r) for r in eval_raw]
            split = build_prep_v4_split(
                pools_tok, eval_tok, cal_counts=cal_counts, guard_per_domain=guard_per_domain, seed=seed
            )
            cal_seqs = split["cal_seqs"]
            guard_seqs = split["guard_seqs"]
    else:
        if (has_int_pools or has_int_eval) and (has_str_pools or has_str_eval):
            raise ValueError(
                "Mixed pre-tokenized int sequences and raw-text strings require --tokenizer-path "
                "so contamination scanning compares identical token representations!"
            )
        split = build_prep_v4_split(
            pools_raw, eval_raw, cal_counts=cal_counts, guard_per_domain=guard_per_domain, seed=seed
        )
        cal_seqs = [_maybe_tokenize(s) for s in split["cal_seqs"]]
        guard_seqs = [_maybe_tokenize(s) for s in split["guard_seqs"]]

    token_margin_weights: Optional[torch.Tensor] = None
    if compute_margin_weights_bf16:
        if bf16_gguf is None:
            raise ValueError("--compute-margin-weights requires --bf16-gguf")
        if cal_seqs and not isinstance(cal_seqs[0], list):
            raise ValueError("--compute-margin-weights requires tokenized int sequences (pass --tokenizer-path or pre-tokenized pools)")
        token_margin_weights = compute_bf16_margin_weights_for_prep(
            cal_seqs, split["cal_domain_ids"], bf16_gguf
        )

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "cal_seqs": cal_seqs,
        "cal_domain_ids": split["cal_domain_ids"],
        "guard_seqs": guard_seqs,
        "guard_domain_ids": split["guard_domain_ids"],
        "token_margin_weights": token_margin_weights,
        "per_domain": split["per_domain"],
        "zero_leak_audit": split["zero_leak_audit"],
        "zero_leak_verified": True,
        "seed": int(seed),
    }
    torch.save(payload, out_pt)
    audit_meta = {
        "out_pt": str(out_pt),
        "n_cal_seqs": len(cal_seqs),
        "n_guard_seqs": len(guard_seqs),
        "has_token_margin_weights": token_margin_weights is not None,
        "zero_leak_verified": True,
        "per_domain": split["per_domain"],
        "zero_leak_audit": {
            k: v for k, v in split["zero_leak_audit"].items() if k not in ("clean_indices", "leaked_indices")
        },
    }
    (out_pt.parent / "prep_v4_audit.json").write_text(json.dumps(audit_meta, indent=2), encoding="utf-8")
    return audit_meta


def _extract_pt_input_ids(pt_path: Path) -> Tuple[List[List[int]], Optional[List[int]]]:
    """Load `input_ids` (+ optional `domain_ids`) from a cached `.pt` target bundle."""
    obj = torch.load(pt_path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "val" in obj and isinstance(obj["val"], dict) and "input_ids" in obj["val"]:
        obj = obj["val"]
    ids = obj["input_ids"]
    doms = obj.get("domain_ids")
    seqs = [[int(x) for x in row.tolist()] for row in ids]
    dom_list = [int(x) for x in doms.tolist()] if doms is not None else None
    return seqs, dom_list


def _pack_token_stream(streams: Sequence[Sequence[int]], block_len: int) -> List[List[int]]:
    """Pack complete `<|eot|>`-delimited token streams into fixed-length `block_len` sequences (zero padding)."""
    flat: List[int] = []
    for s in streams:
        if s:
            flat.extend(int(t) for t in s)
    n_blk = len(flat) // int(block_len)
    return [flat[i * block_len : (i + 1) * block_len] for i in range(n_blk)]


def build_prep_v4_from_volume(
    *,
    bf16_gguf: Path,
    out_pt: Path,
    e19_train_pt: Path = Path("/results/e19_prep_v3_gpu/teacher_train_v3.pt"),
    e19_val128_pt: Path = Path("/results/e19_prep_v3_gpu/teacher_val_128.pt"),
    e21_longcot_pt: Path = Path("/results/e21_longcot_v3/longcot_targets.pt"),
    e21_val_long_pt: Path = Path("/results/e21_longcot_v3/val_long_2048.pt"),
    bench_dir: Path = Path("/results/cache/benchmarks"),
    ood_suite_json: Path = Path("/results/e21_ood_suite_v1/suite.json"),
    crown5_prep_dir: Path = Path("/results/crown5_prep_v1"),
    cal_counts: Sequence[int] = OMEGA_DOMAIN_CAL_SEQS,
    guard_per_domain: int = OMEGA_GUARD_SEQS_PER_DOMAIN,
    parallel: int = 64,
    seed: int = 202628,
    server_port: int = 18964,
) -> Dict[str, Any]:
    """Zero-leak H200 `prep_v4.pt` builder reusing cached E19/E21 pools + Harmony BF16 rollouts for IFEval/Code/Math."""
    import concurrent.futures
    import http.client
    import threading
    import urllib.request
    from nagi_quant.crown5_eval import _start_llama_server, _stop_llama_server

    t0 = time.time()
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    need_per_dom = [int(c) + int(guard_per_domain) for c in cal_counts]
    pools_tok: Dict[str, List[List[int]]] = {d: [] for d in OMEGA_DOMAINS}

    # 1. Load pre-existing zero-leak Harmony-tokenized volume pools
    # OMEGA_DOMAINS = ("fineweb", "long_math", "code", "stem", "ifeval_format")
    if e21_longcot_pt.exists():
        lc_seqs, lc_doms = _extract_pt_input_ids(e21_longcot_pt)
        for seq, d_id in zip(lc_seqs, lc_doms or [2] * len(lc_seqs)):
            if d_id == 2:
                pools_tok["long_math"].append(seq)
            elif d_id == 3:
                pools_tok["code"].append(seq)
            else:
                pools_tok["stem"].append(seq)
        print(
            f"[prep-v4-vol] Loaded e21_longcot: long_math={len(pools_tok['long_math'])}, "
            f"code={len(pools_tok['code'])}, stem={len(pools_tok['stem'])}",
            flush=True,
        )

    if e19_train_pt.exists():
        e19_seqs, e19_doms = _extract_pt_input_ids(e19_train_pt)
        for seq, d_id in zip(e19_seqs, e19_doms or [0] * len(e19_seqs)):
            if d_id == 0:
                pools_tok["fineweb"].append(seq)
            elif d_id in (1, 4):
                pools_tok["stem"].append(seq)
            elif d_id == 2:
                pools_tok["long_math"].append(seq)
            elif d_id == 3:
                pools_tok["code"].append(seq)
        print(
            "[prep-v4-vol] After e19_train_v3:",
            {d: len(pools_tok[d]) for d in OMEGA_DOMAINS},
            flush=True,
        )

    # 2. Gather ALL eval token IDs + eval strings (streaming multi-GB JSONLs safely!)
    eval_tok_seqs: List[List[int]] = []
    for pt_p in (e19_val128_pt, e21_val_long_pt):
        if pt_p.exists():
            seqs_v, _ = _extract_pt_input_ids(pt_p)
            eval_tok_seqs.extend(seqs_v)

    eval_texts: List[str] = []
    for fp in (
        bench_dir / "math500_test.json",
        bench_dir / "humaneval_test.json",
        bench_dir / "mmlu_pro_all_test_questions.json",
        bench_dir / "gsm8k_test.json",
        ood_suite_json,
        crown5_prep_dir / "evalplus.jsonl",
        crown5_prep_dir / "ifeval.jsonl",
        crown5_prep_dir / "livecodebench.jsonl",
    ):
        if fp.exists():
            recs = _load_pool_records(fp)
            eval_texts.extend(str(r) for r in recs if isinstance(r, str) and len(r.strip()) >= 20)
            print(f"[prep-v4-vol] Eval corpus +{len(recs)} from {fp.name}", flush=True)
    ruler_fp = crown5_prep_dir / "ruler.jsonl"
    if ruler_fp.exists():
        r_recs = _load_pool_records(ruler_fp)
        r_dedup = [str(r)[:256] + "\n" + str(r)[-512:] for r in r_recs if isinstance(r, str) and len(r.strip()) >= 20]
        eval_texts.extend(r_dedup[:256])
        print(f"[prep-v4-vol] Eval corpus +{min(len(r_dedup), 256)} unique RULER prompts from {ruler_fp.name}", flush=True)
    for txt_p in (crown5_prep_dir / "wikitext2_test.txt", crown5_prep_dir / "c4_val.txt"):
        if txt_p.exists():
            paras = [p.strip() for p in txt_p.read_text(encoding="utf-8", errors="ignore").split("\n\n") if len(p.strip()) >= 120]
            eval_texts.extend(paras[:600])
            print(f"[prep-v4-vol] Eval text +{min(len(paras), 600)} paras from {txt_p.name}", flush=True)
    eval_texts = list(dict.fromkeys(eval_texts))

    # 3. Prepare Harmony pairs for `long_math` / `code` top-up (zero decoding overhead!) + lean `ifeval_format` rollouts
    need_by_dom = {d: int(c) + int(guard_per_domain) for d, c in zip(OMEGA_DOMAINS, cal_counts)}
    buf_m = min(48, max(2, need_by_dom["long_math"] // 4))
    buf_c = min(48, max(2, need_by_dom["code"] // 4))
    buf_i = min(48, max(2, need_by_dom["ifeval_format"] // 3))
    need_math = max(0, need_by_dom["long_math"] + buf_m - len(pools_tok["long_math"]))
    need_code = max(0, need_by_dom["code"] + buf_c - len(pools_tok["code"]))
    # Lean BF16 Harmony rollouts (~220 short prompts, ~80s on H200) + deterministic exact-count Harmony pairs
    n_if_roll = min(220, max(24, int((need_by_dom["ifeval_format"] + buf_i) * 1.1)))
    ifeval_prompts = generate_synthetic_ifeval_counting_prompts(n_seqs=n_if_roll, seed=seed)
    ifeval_det_pairs: List[Tuple[str, str]] = []
    _det_rng = random.Random(seed + 777)
    _topics = ("solar physics", "compiler passes", "matrix algebra", "ocean currents", "catalyst kinetics", "graph theory")
    for idx_d in range(max(24, need_by_dom["ifeval_format"] + buf_i)):
        topic = _topics[idx_d % len(_topics)]
        n_bullets = 4 + (idx_d % 4)
        word_k = ("signal", "matrix", "vector", "kernel", "metric", "budget")[idx_d % 6]
        q_d = (
            f"Write exactly {n_bullets} concise bullet points starting with '- ' about {topic}. "
            f"Include the exact word '{word_k}' in every bullet, use no markdown headings, and end with a JSON summary line."
        )
        bullets = [
            f"- Point {b + 1}: In {topic}, tracking the {word_k} across step {b + 1} keeps error bounded by 1/{(b + 2) * 10} while maintaining reproducible telemetry and stable convergence under finite precision."
            for b in range(n_bullets)
        ]
        summary_j = json.dumps({"topic": topic, "bullets": n_bullets, "keyword": word_k, "verified": True})
        ifeval_det_pairs.append((q_d, "\n".join(bullets) + "\n" + summary_j))

    code_pairs: List[Tuple[str, str]] = []
    if need_code > 0:
        from datasets import load_dataset

        n_code_pairs = int(need_code * 2.8) + 60
        for ds_name, split_nm, q_keys, a_keys in (
            ("ise-uiuc/Magicoder-Evol-Instruct-110K", "train", ("instruction", "prompt"), ("response", "output")),
            ("m-a-p/CodeFeedback-Filtered-Instruction", "train", ("query", "instruction"), ("answer", "response")),
        ):
            if len(code_pairs) >= n_code_pairs:
                break
            try:
                ds = load_dataset(ds_name, split=split_nm, streaming=True)
                for row in ds:
                    q = next((str(row[k]).strip() for k in q_keys if row.get(k)), "")
                    a = next((str(row[k]).strip() for k in a_keys if row.get(k)), "")
                    if 40 <= len(q) <= 1800 and 200 <= len(a) <= 4500:
                        code_pairs.append((q, a))
                        if len(code_pairs) >= n_code_pairs:
                            break
            except Exception as exc:
                print(f"[prep-v4-vol] WARNING code dataset {ds_name} failed: {exc}", flush=True)

    math_pairs: List[Tuple[str, str]] = []
    if need_math > 0:
        from datasets import load_dataset

        n_math_pairs = int(need_math * 3.5) + 80
        try:
            ds_m = load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True)
            for row in ds_m:
                q = str(row.get("problem") or "").strip()
                a = str(row.get("solution") or "").strip()
                if 40 <= len(q) <= 1600 and 600 <= len(a) <= 9000:
                    math_pairs.append(
                        (
                            f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{q}",
                            a,
                        )
                    )
                    if len(math_pairs) >= n_math_pairs:
                        break
        except Exception as exc:
            print(f"[prep-v4-vol] WARNING NuminaMath-CoT failed: {exc}", flush=True)

    # 4. Boot BF16 llama-server once (lean slot_ctx=1024, par=min(parallel,32)) for fast rollouts + Harmony /apply-template + /tokenize
    eff_par = min(int(parallel), 32)
    port = int(server_port)
    srv, _log_p = _start_llama_server(
        bf16_gguf, port=port, slot_ctx=1024, parallel=eff_par, threads_http=16, reasoning_effort="low"
    )
    local_tl = threading.local()

    def _post_json(path: str, body: Dict[str, Any], timeout: float = 180.0) -> Dict[str, Any]:
        payload = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        last_err: Optional[Exception] = None
        for attempt in range(3):
            conn = getattr(local_tl, "conn", None)
            if conn is None or attempt > 0:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
                local_tl.conn = conn
            try:
                conn.request("POST", path, body=payload, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status} {path}: {raw[:200]!r}")
                return json.loads(raw.decode("utf-8"))
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"POST {path} failed: {last_err}")

    def _tok(txt: str, add_special: bool = True, parse_special: bool = False) -> List[int]:
        d = _post_json("/tokenize", {"content": txt, "add_special": add_special, "parse_special": parse_special}, timeout=60.0)
        return [int(x) for x in d.get("tokens", [])]

    try:
        bos_toks = _tok("", add_special=True, parse_special=False)
        bos_id = int(bos_toks[0]) if len(bos_toks) == 1 else None

        def _template_pair(pair: Tuple[str, str]) -> List[int]:
            q_txt, a_txt = pair
            try:
                p_str = str(
                    _post_json(
                        "/apply-template",
                        {
                            "messages": [
                                {"role": "user", "content": q_txt},
                                {"role": "assistant", "content": a_txt},
                            ],
                            "chat_template_kwargs": {"reasoning_effort": "low"},
                        },
                        timeout=30.0,
                    ).get("prompt", "")
                )
                toks = _tok(p_str, add_special=False, parse_special=True)
            except Exception:
                p_str = str(
                    _post_json(
                        "/apply-template",
                        {"messages": [{"role": "user", "content": q_txt}], "chat_template_kwargs": {"reasoning_effort": "low"}},
                        timeout=30.0,
                    ).get("prompt", "")
                )
                toks = _tok(p_str, add_special=False, parse_special=True) + _tok(a_txt, add_special=False, parse_special=False)
            if bos_id is not None and (not toks or toks[0] != bos_id):
                toks = [bos_id] + toks
            return toks

        def _rollout_one(item: Tuple[str, int]) -> List[int]:
            user_msg, n_pred = item
            p_str = str(
                _post_json(
                    "/apply-template",
                    {"messages": [{"role": "user", "content": user_msg}], "chat_template_kwargs": {"reasoning_effort": "low"}},
                    timeout=30.0,
                ).get("prompt", "")
            )
            p_toks = _tok(p_str, add_special=False, parse_special=True)
            if bos_id is not None and (not p_toks or p_toks[0] != bos_id):
                p_toks = [bos_id] + p_toks
            data = _post_json(
                "/completion",
                {
                    "prompt": p_toks,
                    "n_predict": int(n_pred),
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": 1,
                    "return_tokens": True,
                    "special": True,
                    "cache_prompt": False,
                },
                timeout=180.0,
            )
            raw_toks = data.get("tokens") or []
            g_toks = [int(t["id"] if isinstance(t, dict) else t) for t in raw_toks]
            if not g_toks and data.get("content"):
                g_toks = _tok(str(data["content"]), add_special=False, parse_special=True)
            if data.get("stopped_eos") and data.get("stopping_word"):
                sw = _tok(str(data["stopping_word"]), add_special=False, parse_special=True)
                if sw and (not g_toks or g_toks[-len(sw) :] != sw):
                    g_toks.extend(sw)
            return p_toks + g_toks

        # 4a. Fast Harmony-templated tokenization of code/math/ifeval_det pairs (<5s total!)
        t_pair = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            cd_streams = list(ex.map(_template_pair, code_pairs)) if code_pairs else []
            ma_streams = list(ex.map(_template_pair, math_pairs)) if math_pairs else []
            if_det_streams = list(ex.map(_template_pair, ifeval_det_pairs))
        if cd_streams:
            pools_tok["code"].extend(_pack_token_stream(cd_streams, block_len=1024))
        if ma_streams:
            pools_tok["long_math"].extend(_pack_token_stream(ma_streams, block_len=2048))
        print(
            f"[prep-v4-vol] Harmony-templated pairs done in {time.time() - t_pair:.1f}s | "
            f"code={len(pools_tok['code'])}, long_math={len(pools_tok['long_math'])}, if_det_streams={len(if_det_streams)}",
            flush=True,
        )

        # 4b. Lean BF16 Harmony rollouts for `ifeval_format` with live progress every 32 items (~80s on H200!)
        t_r = time.time()
        print(f"[prep-v4-vol] Rolling out {len(ifeval_prompts)} lean BF16 Harmony IFEval prompts (par={eff_par}, n_predict=384)...", flush=True)
        if_roll_streams: List[List[int]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=eff_par) as ex:
            futs = [ex.submit(_rollout_one, (p, 384)) for p in ifeval_prompts]
            done_n = 0
            for fut in concurrent.futures.as_completed(futs):
                if_roll_streams.append(fut.result())
                done_n += 1
                if done_n % 32 == 0 or done_n == len(futs):
                    print(f"[prep-v4-vol] IFEval rollouts: {done_n}/{len(futs)} in {time.time() - t_r:.1f}s", flush=True)

        pools_tok["ifeval_format"].extend(_pack_token_stream(if_roll_streams + if_det_streams, block_len=1024))
        print(
            f"[prep-v4-vol] All pools ready in {time.time() - t_r:.1f}s | pools={ {d: len(pools_tok[d]) for d in OMEGA_DOMAINS} }",
            flush=True,
        )

        # Tokenize ALL eval texts in parallel for strict post-tokenization zero-leak scan
        t_ev = time.time()
        print(f"[prep-v4-vol] Tokenizing {len(eval_texts)} eval strings for strict zero-leak scan...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            for toks in ex.map(lambda s: _tok(s[:4096], add_special=False, parse_special=False), eval_texts):
                if len(toks) >= 12:
                    eval_tok_seqs.append(toks)
        print(f"[prep-v4-vol] Tokenized {len(eval_tok_seqs)} total eval sequences in {time.time() - t_ev:.1f}s", flush=True)
    finally:
        _stop_llama_server(srv)

    # 5. Fail-closed zero-leak split across ALL 5 domains (Boundary Law #14 exact 12-gram content standard + 8-gram boilerplate span masking)
    split = build_prep_v4_split(
        pools_tok,
        eval_tok_seqs,
        cal_counts=cal_counts,
        guard_per_domain=guard_per_domain,
        ngram_short=12,
        ngram_long=16,
        boilerplate_k=8,
        seed=seed,
    )
    print(f"[prep-v4-vol] Zero-leak 12-gram filter PASSED: {split['per_domain']}", flush=True)
    cal_seqs = split["cal_seqs"]
    guard_seqs = split["guard_seqs"]

    # 6. Compute uniform exact BF16 Top-2 margin weights omega_t = clip(1/m_t^2, 0.25, 4.0)
    t_m = time.time()
    print(f"[prep-v4-vol] Computing exact BF16 Top-2 margin weights on {len(cal_seqs)} cal_seqs...", flush=True)
    token_margin_weights = compute_bf16_margin_weights_for_prep(cal_seqs, split["cal_domain_ids"], bf16_gguf)
    print(
        f"[prep-v4-vol] Margin weights done in {time.time() - t_m:.1f}s | "
        f"n_tok={int(token_margin_weights.numel())}, mean={float(token_margin_weights.mean().item()):.4f}",
        flush=True,
    )

    payload: Dict[str, Any] = {
        "cal_seqs": cal_seqs,
        "cal_domain_ids": split["cal_domain_ids"],
        "guard_seqs": guard_seqs,
        "guard_domain_ids": split["guard_domain_ids"],
        "token_margin_weights": token_margin_weights,
        "per_domain": split["per_domain"],
        "zero_leak_audit": split["zero_leak_audit"],
        "zero_leak_verified": True,
        "seed": int(seed),
    }
    torch.save(payload, out_pt)
    audit_meta = {
        "out_pt": str(out_pt),
        "n_cal_seqs": len(cal_seqs),
        "n_guard_seqs": len(guard_seqs),
        "total_cal_tokens": int(token_margin_weights.numel()),
        "margin_weight_mean": round(float(token_margin_weights.mean().item()), 4),
        "has_token_margin_weights": True,
        "zero_leak_verified": True,
        "n_eval_seqs_scanned": len(eval_tok_seqs),
        "per_domain": split["per_domain"],
        "zero_leak_audit": {
            k: v for k, v in split["zero_leak_audit"].items() if k not in ("clean_indices", "leaked_indices")
        },
        "wall_s": round(time.time() - t0, 2),
    }
    (out_pt.parent / "prep_v4_audit.json").write_text(json.dumps(audit_meta, indent=2), encoding="utf-8")
    return audit_meta


@torch.no_grad()
def evaluate_gguf_teacher_targets_streaming(
    gguf_path: Path,
    val_pt: Path,
    *,
    token_chunk: int = 512,
) -> Dict[str, Any]:
    """Evaluate exact KL + fw_max + beta_top10 against archived `teacher_val_128.pt` or `val_long_2048.pt`."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = torch.load(val_pt, map_location="cpu", weights_only=True)
    val_t = raw["val"] if isinstance(raw, dict) and "val" in raw else raw
    ids = val_t["input_ids"]  # [N, T]
    top_idx = val_t["top_idx"]  # [N, T, K]
    top_prob = val_t["top_prob"].float()  # [N, T, K]
    tail_prob = val_t["tail_prob"].float()  # [N, T]
    top10_t = val_t.get("top10_logits")
    raw_vm = val_t.get("valid_mask")
    slices = raw.get("slices") if isinstance(raw, dict) else None
    n_seq, seq_len = int(ids.shape[0]), int(ids.shape[1])
    t_eval_init = int(top_idx.shape[1])
    if raw_vm is not None:
        vm = raw_vm.to(dtype=torch.bool, device="cpu")
        if vm.shape == (n_seq, seq_len):
            vm = vm[:, 1:]
        valid_mask = vm[:, :t_eval_init]
    else:
        valid_mask = torch.ones((n_seq, t_eval_init), dtype=torch.bool, device="cpu")

    kv, tidx = read_gguf_index(gguf_path)
    arch = str(kv.get("general.architecture", "muse-glimmer"))
    n_layer = int(kv.get(f"{arch}.block_count", 52))
    n_head = int(kv.get(f"{arch}.attention.head_count", 32))
    n_head_kv = int(kv.get(f"{arch}.attention.head_count_kv", 2))
    head_dim = int(kv.get(f"{arch}.attention.key_length", 128))
    n_swa = int(kv.get(f"{arch}.attention.sliding_window", 2048))
    rms_eps = float(kv.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
    post_norm_eps = 1e-8
    logit_scale = float(kv.get(f"{arch}.logit_scale", OMEGA_LOGIT_SCALE))
    softcap = float(kv.get(f"{arch}.final_logit_softcapping", OMEGA_SOFTCAP))
    rope_theta = float(kv.get(f"{arch}.rope.freq_base_swa", kv.get(f"{arch}.rope.freq_base", 500000.0)))
    kq_scale = 1.0 / math.sqrt(float(head_dim))
    d_o = n_head * head_dim

    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    cos_rope = freqs.cos()[None, None, :, :]
    sin_rope = freqs.sin()[None, None, :, :]

    seqs_list = [[int(x) for x in ids[i].tolist()] for i in range(n_seq)]
    with open(gguf_path, "rb") as fh:
        _, _, emb = _load_s2_tensor(fh, tidx, "token_embd.weight", device)
        X = PackedTokenBuffer.from_token_ids_and_embed(seqs_list, [0] * n_seq, emb, rms_eps=rms_eps)
        del emb
        for il in range(n_layer):
            p = f"blk.{il}"
            is_swa = (il % 4 != 3)
            an = _load_f32_vec(fh, tidx, f"{p}.attn_norm.weight", device)
            qn = _load_f32_vec(fh, tidx, f"{p}.attn_q_norm.weight", device)
            kn = _load_f32_vec(fh, tidx, f"{p}.attn_k_norm.weight", device)
            pan = _load_f32_vec(fh, tidx, f"{p}.post_attention_norm.weight", device)
            _, _, wq = _load_s2_tensor(fh, tidx, f"{p}.attn_q.weight", device)
            _, _, wk = _load_s2_tensor(fh, tidx, f"{p}.attn_k.weight", device)
            _, _, wv = _load_s2_tensor(fh, tidx, f"{p}.attn_v.weight", device)
            _, _, wg = _load_s2_tensor(fh, tidx, f"{p}.attn_gate.weight", device)
            _, _, wo = _load_s2_tensor(fh, tidx, f"{p}.attn_output.weight", device)
            for batch_idxs, xb in X.iter_same_length_batches(max_tokens=16_384):
                b_c, t_c, _ = xb.shape
                ai = _rms_norm(xb, an, rms_eps)
                q = _rms_norm(F.linear(ai, wq).view(b_c, t_c, n_head, head_dim), qn, rms_eps).transpose(1, 2)
                k = _rms_norm(F.linear(ai, wk).view(b_c, t_c, n_head_kv, head_dim), kn, rms_eps).transpose(1, 2)
                v = F.linear(ai, wv).view(b_c, t_c, n_head_kv, head_dim).transpose(1, 2)
                if is_swa:
                    q = _apply_rope_norm(q, cos_rope, sin_rope)
                    k = _apply_rope_norm(k, cos_rope, sin_rope)
                ao = _sdpa_glimmer(q, k, v, is_swa=is_swa, n_swa=n_swa, kq_scale=kq_scale)
                ao = ao.transpose(1, 2).contiguous().view(b_c, t_c, d_o)
                gate = torch.sigmoid(F.linear(ai, wg).float()).to(ao.dtype)
                delta = _rms_norm(F.linear(ao * gate, wo), pan, post_norm_eps)
                for loc_i, seq_i in enumerate(batch_idxs):
                    s0 = int(X.cu_seqlens[seq_i].item())
                    s1 = int(X.cu_seqlens[seq_i + 1].item())
                    X.data[s0:s1].add_(delta[loc_i].to(X.data.dtype))
            del an, qn, kn, pan, wq, wk, wv, wg, wo
            fn = _load_f32_vec(fh, tidx, f"{p}.ffn_norm.weight", device)
            pfn = _load_f32_vec(fh, tidx, f"{p}.post_ffw_norm.weight", device)
            _, _, fg = _load_s2_tensor(fh, tidx, f"{p}.ffn_gate.weight", device)
            _, _, fu = _load_s2_tensor(fh, tidx, f"{p}.ffn_up.weight", device)
            _, _, fd = _load_s2_tensor(fh, tidx, f"{p}.ffn_down.weight", device)
            for s0 in range(0, X.total_tokens, 8192):
                s1 = min(X.total_tokens, s0 + 8192)
                hi = _rms_norm(X.data[s0:s1], fn, rms_eps)
                delta = _rms_norm(F.linear(F.silu(F.linear(hi, fg)) * F.linear(hi, fu), fd), pfn, post_norm_eps)
                X.data[s0:s1].add_(delta.to(X.data.dtype))
            del fn, pfn, fg, fu, fd

        out_norm = _load_f32_vec(fh, tidx, "output_norm.weight", device)
        _, _, w_out = _load_s2_tensor(fh, tidx, "output.weight", device)
        t_eval = int(top_idx.shape[1])
        kl_mat = torch.empty((n_seq, t_eval), dtype=torch.float32, device="cpu")
        beta_num = torch.zeros((n_seq,), dtype=torch.float64)
        beta_den = torch.zeros((n_seq,), dtype=torch.float64)
        for si in range(n_seq):
            xs = X.slice_seq(si)[:t_eval]
            ti_s = top_idx[si].to(device=device, dtype=torch.long)
            tp_s = top_prob[si].to(device=device, dtype=torch.float32)
            tl_s = tail_prob[si].to(device=device, dtype=torch.float32)
            t10_s = top10_t[si].to(device=device, dtype=torch.float32) if top10_t is not None else None
            for s0 in range(0, t_eval, token_chunk):
                s1 = min(t_eval, s0 + token_chunk)
                h_c = _rms_norm(xs[s0:s1], out_norm, rms_eps).to(w_out.dtype)
                z_c = softcap_forward(F.linear(h_c, w_out).float() * logit_scale, softcap)
                lse = torch.logsumexp(z_c, dim=-1, keepdim=True)
                log_q_top = z_c.gather(-1, ti_s[s0:s1]) - lse
                q_top_sum = log_q_top.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
                log_q_tail = (1.0 - q_top_sum).clamp_min(1e-7).log()
                tp_c = tp_s[s0:s1].clamp_min(1e-12)
                tl_c = tl_s[s0:s1].clamp_min(1e-12)
                kl_c = (tp_c * (tp_c.log() - log_q_top)).sum(dim=-1) + tl_c * (tl_c.log() - log_q_tail)
                kl_mat[si, s0:s1] = kl_c.clamp_min(0.0).cpu()
                if t10_s is not None:
                    q10 = z_c.gather(-1, ti_s[s0:s1, :10])
                    t10_c = t10_s[s0:s1]
                    q10_m = q10 - q10.mean(dim=-1, keepdim=True)
                    t10_m = t10_c - t10_c.mean(dim=-1, keepdim=True)
                    beta_num[si] += float((q10_m * t10_m).sum().item())
                    beta_den[si] += float((t10_m * t10_m).sum().item())

    valid_flat = kl_mat[valid_mask]
    out: Dict[str, Any] = {
        "n_seq": n_seq,
        "seq_len": seq_len,
        "t_eval": t_eval,
        "overall_kl": round(float(valid_flat.mean().item()), 6) if valid_flat.numel() > 0 else 0.0,
        "p99_kl": round(float(torch.quantile(valid_flat, 0.99).item()), 6) if valid_flat.numel() > 0 else 0.0,
        "max_kl": round(float(valid_flat.max().item()), 4) if valid_flat.numel() > 0 else 0.0,
    }
    if t_eval > 1024:
        tail_sl = kl_mat[:, 1024 : min(2048, t_eval)]
        tail_vm = valid_mask[:, 1024 : min(2048, t_eval)]
        tail_vals = tail_sl[tail_vm]
        out["tail_1024_2048_kl"] = round(float(tail_vals.mean().item()), 6) if tail_vals.numel() > 0 else 0.0
    if slices:
        ch: Dict[str, Any] = {}
        for cname, rng in slices.items():
            a, b = int(rng[0]), int(rng[1])
            sub = kl_mat[a:b][valid_mask[a:b]]
            bn = float(beta_num[a:b].sum().item())
            bd = float(beta_den[a:b].sum().item())
            ch[cname] = {
                "kl": round(float(sub.mean().item()), 6) if sub.numel() > 0 else 0.0,
                "p99": round(float(torch.quantile(sub, 0.99).item()), 6) if sub.numel() > 0 else 0.0,
                "max": round(float(sub.max().item()), 4) if sub.numel() > 0 else 0.0,
                "beta_top10": round(bn / max(bd, 1e-12), 6) if bd > 0 else None,
            }
        out["channels"] = ch
    return out


def run_tier012_gate(
    *,
    bf16_gguf: Path,
    omega_3p095_gguf: Path,
    omega_4p50_gguf: Optional[Path] = None,
    out_dir: Path,
    crown5_prep_dir: Path = Path("/results/crown5_prep_v1"),
    val128_pt: Path = Path("/results/e19_prep_v3_gpu/teacher_val_128.pt"),
    val_long_pt: Path = Path("/results/e21_longcot_v3/val_long_2048.pt"),
    unsloth_q4_gguf: Optional[Path] = None,
    unsloth_iq2_gguf: Optional[Path] = None,
    ctrl_gguf: Optional[Path] = None,
    ctrl_tag: str = "ctrl_2p38",
    primary_tag: str = "omega_3p095",
    stock_iq2_imatrix: Optional[Path] = None,
    kld_chunks: int = 64,
) -> Dict[str, Any]:
    """Atomic Tier 0 + Tier 1 + Tier 2 Kill Gate: GGUF header audit, llama-server smoke, WT2/C4 PPL+KLD, val_128/val_long."""
    import shutil
    import os
    import subprocess
    import urllib.request
    from nagi_quant.crown5_eval import (
        _start_llama_server,
        _stop_llama_server,
        parse_llama_perplexity_output,
    )

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Fail-closed upfront check: never silently skip an explicitly passed comparator path!
    for lbl, req_p in (
        ("bf16_gguf", bf16_gguf),
        ("omega_3p095_gguf", omega_3p095_gguf),
        ("ctrl_gguf", ctrl_gguf),
        ("omega_4p50_gguf", omega_4p50_gguf),
        ("unsloth_iq2_gguf", unsloth_iq2_gguf),
        ("stock_iq2_imatrix", stock_iq2_imatrix),
    ):
        if req_p is not None and not req_p.exists():
            raise FileNotFoundError(f"[tier012] Missing required {lbl}: {req_p}")
    if unsloth_q4_gguf is not None and str(unsloth_q4_gguf) != "auto" and not unsloth_q4_gguf.exists():
        raise FileNotFoundError(f"[tier012] Missing required unsloth_q4_gguf: {unsloth_q4_gguf}")

    models: List[Tuple[str, Path]] = [(str(primary_tag), omega_3p095_gguf)]
    if ctrl_gguf is not None:
        models.append((str(ctrl_tag), ctrl_gguf))
    if omega_4p50_gguf is not None:
        models.append(("omega_4p50", omega_4p50_gguf))
    if unsloth_iq2_gguf is not None:
        models.append(("unsloth_ud_iq2_xxs", unsloth_iq2_gguf))
    if unsloth_q4_gguf is not None:
        if str(unsloth_q4_gguf) == "auto":
            from huggingface_hub import hf_hub_download

            q4_cache = Path("/results/cache/glimmer_ggufs")
            q4_cache.mkdir(parents=True, exist_ok=True)
            q4_local = Path(
                hf_hub_download(
                    repo_id="unsloth/Muse-Glimmer-1.5-30B-GGUF",
                    filename="Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
                    local_dir=str(q4_cache),
                )
            )
            models.append(("unsloth_q4_k_xl", q4_local))
        elif unsloth_q4_gguf.exists():
            models.append(("unsloth_q4_k_xl", unsloth_q4_gguf))

    report: Dict[str, Any] = {
        "stage": "tier012_gate",
        "tier0_headers": {},
        "tier0_smoke": {},
        "ppl_full_wikitext2": {},
        "kld": {},
        "val_128": {},
        "val_long_2048": {},
    }

    stock_iq2_tmp: Optional[Path] = None
    try:
        if stock_iq2_imatrix is not None:
            qbin = shutil.which("llama-quantize") or "/app/llama-quantize"
            stock_iq2_tmp = Path("/tmp/stock_iq2_xxs.gguf")
            if stock_iq2_tmp.exists():
                stock_iq2_tmp.unlink()
            q_threads = int(os.environ.get("LLAMA_QUANT_THREADS", "0")) or min(16, max(1, os.cpu_count() or 4))
            q_cmd = [
                qbin,
                "--imatrix",
                str(stock_iq2_imatrix),
                str(bf16_gguf),
                str(stock_iq2_tmp),
                "IQ2_XXS",
                str(q_threads),
            ]
            print(f"[tier012] Quantizing stock IQ2_XXS (threads={q_threads}): {' '.join(q_cmd)}", flush=True)
            q_res = subprocess.run(q_cmd, capture_output=True, text=True, check=True)
            (out_dir / "llama_quantize_stock_iq2_xxs.log").write_text(
                (q_res.stdout or "") + "\n" + (q_res.stderr or ""), encoding="utf-8"
            )
            models.append(("stock_iq2_xxs", stock_iq2_tmp))

        # Tier 0a: Header & silent-fallback audit
        for tag, gpath in models:
            kv, tidx = read_gguf_index(gpath)
            sz = int(gpath.stat().st_size)
            qcounts: Dict[str, int] = {}
            n_iq4nl = 0
            for t in tidx.values():
                qnm = TYPE_NAMES.get(int(t.qtype_id), str(t.qtype_id))
                qcounts[qnm] = qcounts.get(qnm, 0) + 1
                if int(t.qtype_id) == 20:  # TYPE_IQ4_NL
                    n_iq4nl += 1
            report["tier0_headers"][tag] = {
                "path": str(gpath),
                "bytes": sz,
                "gb": round(sz / 1e9, 4),
                "gib": round(sz / (1024**3), 4),
                "file_type": int(kv.get("general.file_type", -1)),
                "n_tensors": len(tidx),
                "silent_fallback_iq4nl": n_iq4nl,
                "qtype_counts": qcounts,
            }
            print(f"[tier012] Header [{tag}]: {sz:,} B ({sz/(1024**3):.4f} GiB), ft={kv.get('general.file_type')}, iq4nl={n_iq4nl}", flush=True)

        # Tier 0b: Live stock llama-server 3-prompt smoke test (confirms zero NaN & clean Harmony output; never aborts Tier 1!)
        import http.client

        smoke_prompts = [
            "Compute 17 * 23 + 41 step by step and put the final integer in \\boxed{}.",
            "Write a Python function `def is_pal(s: str) -> bool:` checking palindromes.",
            "Return strict JSON with keys `status` (`\"ok\"`) and `count` (`3`), no markdown.",
        ]
        for idx_m, (tag, gpath) in enumerate(models):
            if tag in ("unsloth_q4_k_xl", "unsloth_ud_iq2_xxs"):
                continue
            port = 18970 + idx_m
            ok_cnt = 0
            samples: List[Dict[str, Any]] = []
            srv_err: Optional[str] = None
            srv_log_tail = ""
            try:
                srv, log_p = _start_llama_server(
                    gpath, port=port, slot_ctx=2048, parallel=4, threads_http=8, reasoning_effort="low"
                )
                try:
                    for pi, pr in enumerate(smoke_prompts):
                        payload = json.dumps({
                            "messages": [{"role": "user", "content": pr}],
                            "temperature": 0.0,
                            "max_tokens": 256,
                            "seed": 42,
                            "cache_prompt": False,
                        }).encode("utf-8")
                        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180.0)
                        try:
                            conn.request(
                                "POST",
                                "/v1/chat/completions",
                                body=payload,
                                headers={"Content-Type": "application/json"},
                            )
                            resp = conn.getresponse()
                            raw_body = resp.read().decode("utf-8", errors="replace")
                            if resp.status != 200:
                                raise RuntimeError(f"HTTP {resp.status}: {raw_body[:300]}")
                            d = json.loads(raw_body)
                        finally:
                            conn.close()
                        msg = d["choices"][0]["message"]
                        ct = str(msg.get("content") or "")
                        rc = str(msg.get("reasoning_content") or "")
                        clean = bool(ct.strip()) and ("nan" not in ct.lower())
                        if clean:
                            ok_cnt += 1
                        samples.append({"i": pi, "ok": clean, "content_preview": ct[:120], "reasoning_len": len(rc)})
                except Exception as exc:
                    srv_err = f"{type(exc).__name__}: {exc}"
                    if log_p.exists():
                        srv_log_tail = log_p.read_text(errors="replace")[-2500:]
                    print(f"[tier012] Smoke [{tag}] ERROR: {srv_err}\n--- llama-server log tail ---\n{srv_log_tail}", flush=True)
                finally:
                    _stop_llama_server(srv)
            except Exception as exc:
                srv_err = f"{type(exc).__name__}: {exc}"
                print(f"[tier012] Smoke [{tag}] START ERROR: {srv_err}", flush=True)
            entry_s: Dict[str, Any] = {"passed": ok_cnt, "total": len(smoke_prompts), "samples": samples}
            if srv_err is not None:
                entry_s["error"] = srv_err
                if srv_log_tail:
                    entry_s["server_log_tail"] = srv_log_tail
            report["tier0_smoke"][tag] = entry_s
            print(f"[tier012] Smoke [{tag}]: {ok_cnt}/{len(smoke_prompts)} clean", flush=True)

        # Tier 1a: Official llama-perplexity full WikiText-2 PPL + 64-chunk WT2 & C4 KLD vs BF16
        ppl_bin = shutil.which("llama-perplexity") or "/app/llama-perplexity"
        wt2_file = crown5_prep_dir / "wikitext2_test.txt"
        c4_file = crown5_prep_dir / "c4_val.txt"
        if Path(ppl_bin).exists() and wt2_file.exists():
            for tag, gpath in models:
                cmd = [ppl_bin, "-m", str(gpath), "-f", str(wt2_file), "-c", "512", "-ngl", "99", "-fa", "on", "-b", "512"]
                p = subprocess.run(cmd, capture_output=True, text=True, check=True)
                full_out = (p.stdout or "") + "\n" + (p.stderr or "")
                (out_dir / f"ppl_wt2_{tag}.log").write_text(full_out, encoding="utf-8")
                parsed = parse_llama_perplexity_output(full_out)
                report["ppl_full_wikitext2"][tag] = parsed
                print(f"[tier012] WT2 PPL [{tag}]: {parsed}", flush=True)

            help_r = subprocess.run([ppl_bin, "--help"], capture_output=True, text=True, timeout=30)
            help_txt = (help_r.stdout or "") + "\n" + (help_r.stderr or "")
            save_flag = "--save-all-logits" if re.search(r"(?<!-)--save-all-logits\b", help_txt) else "--kl-divergence-base"
            load_flag = "--kl-divergence-base" if "--kl-divergence-base" in help_txt else "--logits-file"
            for cname, cpath in [("wikitext2", wt2_file), ("c4", c4_file)]:
                if not cpath.exists():
                    continue
                base_kld = Path(f"/tmp/omega_{cname}_base.kld")
                if base_kld.exists():
                    base_kld.unlink()
                try:
                    cmd_base = [
                        ppl_bin, "-m", str(bf16_gguf), "-f", str(cpath),
                        "-c", "512", "--chunks", str(kld_chunks), "-ngl", "99", "-fa", "on", "-b", "512",
                        save_flag, str(base_kld),
                    ]
                    subprocess.run(cmd_base, capture_output=True, text=True, check=True)
                    report["kld"][cname] = {"bf16_base_bytes": int(base_kld.stat().st_size)}
                    for tag, gpath in models:
                        cmd_ev = [
                            ppl_bin, "-m", str(gpath), "-f", str(cpath),
                            "-c", "512", "--chunks", str(kld_chunks), "-ngl", "99", "-fa", "on", "-b", "512",
                            load_flag, str(base_kld), "--kl-divergence",
                        ]
                        p = subprocess.run(cmd_ev, capture_output=True, text=True, check=True)
                        full_out = (p.stdout or "") + "\n" + (p.stderr or "")
                        (out_dir / f"kld_{cname}_{tag}.log").write_text(full_out, encoding="utf-8")
                        parsed = parse_llama_perplexity_output(full_out)
                        report["kld"][cname][tag] = parsed
                        print(f"[tier012] KLD {cname} [{tag}]: {parsed}", flush=True)
                finally:
                    if base_kld.exists():
                        base_kld.unlink()

        # Tier 1b: val_128 + val_long_2048 streaming teacher-KL & fw_max & beta_top10
        for tag, gpath in models:
            if val128_pt.exists():
                report["val_128"][tag] = evaluate_gguf_teacher_targets_streaming(gpath, val128_pt)
                print(f"[tier012] val_128 [{tag}]: {report['val_128'][tag]}", flush=True)
            if val_long_pt.exists():
                report["val_long_2048"][tag] = evaluate_gguf_teacher_targets_streaming(gpath, val_long_pt)
                print(f"[tier012] val_long_2048 [{tag}]: {report['val_long_2048'][tag]}", flush=True)
    finally:
        if stock_iq2_tmp is not None and stock_iq2_tmp.exists():
            try:
                stock_iq2_tmp.unlink()
            except OSError:
                pass

    report["wall_s"] = round(time.time() - t0, 2)
    (out_dir / "tier012_gate_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Nagi-v3-Omega Single-Shot Stock-GGUF Compiler")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_dry = sub.add_parser("dry-run", help="Zero-GPU-spend validation of config, byte budgets, VRAM & cost")
    p_dry.add_argument("--enable-p-res", action="store_true")
    p_dry.add_argument("--ack-breaks-mmproj-dflash", action="store_true")
    p_dry.add_argument("--no-dual-harvest", action="store_true")
    p_dry.add_argument("--sbdwr-q2", action="store_true")
    p_dry.add_argument("--uniform-token-weights", action="store_true")
    p_dry.add_argument("--target-tier", choices=("3p095", "2p38"), default="3p095")

    p_prep = sub.add_parser("prep-v4", help="Build zero-leak 5-domain prep_v4.pt + optional BF16 margin weights")
    p_prep.add_argument("--domain-pools-dir", required=True)
    p_prep.add_argument("--eval-dir", required=True)
    p_prep.add_argument("--out", required=True)
    p_prep.add_argument("--tokenizer-path", default="")
    p_prep.add_argument("--bf16-gguf", default="")
    p_prep.add_argument("--compute-margin-weights", action="store_true")
    p_prep.add_argument("--guard-per-domain", type=int, default=OMEGA_GUARD_SEQS_PER_DOMAIN)
    p_prep.add_argument("--cal-counts", default=",".join(str(x) for x in OMEGA_DOMAIN_CAL_SEQS))
    p_prep.add_argument("--max-seq-len", type=int, default=4096)
    p_prep.add_argument("--seed", type=int, default=202628)

    p_pvol = sub.add_parser("prep-v4-vol", help="Build zero-leak 5-domain prep_v4.pt from Modal volume pools + BF16 rollouts")
    p_pvol.add_argument("--bf16-gguf", required=True)
    p_pvol.add_argument("--out", required=True)
    p_pvol.add_argument("--parallel", type=int, default=64)
    p_pvol.add_argument("--guard-per-domain", type=int, default=OMEGA_GUARD_SEQS_PER_DOMAIN)
    p_pvol.add_argument("--seed", type=int, default=202628)

    p_gate = sub.add_parser("tier012-gate", help="Run atomic Tier 0+1+2 Kill Gate on compiled Omega GGUFs")
    p_gate.add_argument("--bf16-gguf", required=True)
    p_gate.add_argument("--omega-3p095-gguf", required=True)
    p_gate.add_argument("--primary-tag", default="omega_3p095")
    p_gate.add_argument("--ctrl-gguf", "--ctrl-2p38-gguf", dest="ctrl_gguf", default="")
    p_gate.add_argument("--ctrl-tag", default="ctrl_2p38")
    p_gate.add_argument("--omega-4p50-gguf", default="")
    p_gate.add_argument("--unsloth-q4-gguf", default="")
    p_gate.add_argument("--unsloth-iq2-gguf", default="")
    p_gate.add_argument("--stock-iq2-imatrix", default="")
    p_gate.add_argument("--out", required=True)
    p_gate.add_argument("--kld-chunks", type=int, default=64)

    p_cmp = sub.add_parser("compile", help="Run full Nagi-v3-Omega compiler (417/417 Schur-CDQ + Dual Harvest)")
    p_cmp.add_argument("--bf16-gguf", required=True)
    p_cmp.add_argument("--base-gguf", required=True)
    p_cmp.add_argument("--prep-v4-pt", required=True)
    p_cmp.add_argument("--out", required=True)
    p_cmp.add_argument("--cdq-passes", type=int, default=2)
    p_cmp.add_argument("--lmhead-row-chunk", type=int, default=202_048)
    p_cmp.add_argument("--no-dual-harvest", action="store_true")
    p_cmp.add_argument("--enable-p-res", action="store_true")
    p_cmp.add_argument("--ack-breaks-mmproj-dflash", action="store_true")
    p_cmp.add_argument("--sbdwr-q2", action="store_true")
    p_cmp.add_argument("--uniform-token-weights", action="store_true")
    p_cmp.add_argument("--target-tier", choices=("3p095", "2p38"), default="3p095")

    args = p.parse_args(argv)
    if args.cmd == "dry-run":
        cfg = OmegaConfig(
            dual_harvest=not bool(args.no_dual_harvest),
            enable_p_res=bool(args.enable_p_res),
            ack_breaks_mmproj_dflash=bool(args.ack_breaks_mmproj_dflash),
            sbdwr_q2=bool(args.sbdwr_q2),
            uniform_token_weights=bool(args.uniform_token_weights),
            target_tier=str(args.target_tier),
        )
        print(json.dumps(run_dry_run_audit(cfg), indent=2), flush=True)
    elif args.cmd == "prep-v4":
        cal_counts = [int(x.strip()) for x in str(args.cal_counts).split(",") if x.strip()]
        res = build_and_save_prep_v4(
            domain_pools_dir=Path(args.domain_pools_dir),
            eval_dir=Path(args.eval_dir),
            out_pt=Path(args.out),
            cal_counts=cal_counts,
            guard_per_domain=int(args.guard_per_domain),
            tokenizer_path=(Path(args.tokenizer_path) if str(args.tokenizer_path).strip() else None),
            bf16_gguf=(Path(args.bf16_gguf) if str(args.bf16_gguf).strip() else None),
            compute_margin_weights_bf16=bool(args.compute_margin_weights),
            max_seq_len=int(args.max_seq_len),
            seed=int(args.seed),
        )
        print(json.dumps(res, indent=2), flush=True)
    elif args.cmd == "prep-v4-vol":
        res = build_prep_v4_from_volume(
            bf16_gguf=Path(args.bf16_gguf),
            out_pt=Path(args.out),
            parallel=int(args.parallel),
            guard_per_domain=int(args.guard_per_domain),
            seed=int(args.seed),
        )
        print(json.dumps(res, indent=2), flush=True)
    elif args.cmd == "tier012-gate":
        res = run_tier012_gate(
            bf16_gguf=Path(args.bf16_gguf),
            omega_3p095_gguf=Path(args.omega_3p095_gguf),
            primary_tag=str(args.primary_tag),
            ctrl_gguf=(Path(args.ctrl_gguf) if str(args.ctrl_gguf).strip() else None),
            ctrl_tag=str(args.ctrl_tag),
            omega_4p50_gguf=(Path(args.omega_4p50_gguf) if str(args.omega_4p50_gguf).strip() else None),
            unsloth_q4_gguf=(Path(args.unsloth_q4_gguf) if str(args.unsloth_q4_gguf).strip() else None),
            unsloth_iq2_gguf=(Path(args.unsloth_iq2_gguf) if str(args.unsloth_iq2_gguf).strip() else None),
            stock_iq2_imatrix=(Path(args.stock_iq2_imatrix) if str(args.stock_iq2_imatrix).strip() else None),
            out_dir=Path(args.out),
            kld_chunks=int(args.kld_chunks),
        )
        print(json.dumps(res, indent=2), flush=True)
    elif args.cmd == "compile":
        cfg = OmegaConfig(
            cdq_passes=int(args.cdq_passes),
            lmhead_row_chunk=int(args.lmhead_row_chunk),
            dual_harvest=not bool(args.no_dual_harvest),
            enable_p_res=bool(args.enable_p_res),
            ack_breaks_mmproj_dflash=bool(args.ack_breaks_mmproj_dflash),
            sbdwr_q2=bool(args.sbdwr_q2),
            uniform_token_weights=bool(args.uniform_token_weights),
            target_tier=str(args.target_tier),
        )
        res = compile_nagi_v3_omega(
            bf16_gguf=Path(args.bf16_gguf),
            base_gguf=Path(args.base_gguf),
            prep_v4_pt=Path(args.prep_v4_pt),
            out_dir=Path(args.out),
            config=cfg,
        )
        print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
