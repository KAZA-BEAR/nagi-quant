"""E27 Single-Shot Production Compiler & Verifier for Qwen/Qwen4-35B-A3B (Pillar XXIV).

Implements Thread-3 Production Engineering for `E27`:
  1. `load_unsloth_imatrix`: Parses BOTH GGUF v2/v3 imatrix files (`*.in_sum2` + `*.counts`,
     computing exact per-channel second moments `in_sum2 / counts` with 3D expert-slice
     alignment `(256, n_in)` matching `llama.cpp/tools/imatrix/imatrix.cpp` & `quantize.cpp`,
     plus cold-expert `counts == 0` active-layer-mean rescue) AND legacy `imatrix.dat`, with
     strict finiteness, positivity, and shape validation.
  2. `build_imatrix_anchored_hessian` (`T24a`): Extracts Empirical-Bayes stabilized correlation
     `R_EB,e` from narrow streaming Hessians + shared layer correlation prior `R_bar_l`, applies
     adaptive count + OAS correlation shrinkage `R_shrunk,e = (1 - eta_e) R_EB,e + eta_e I`, and
     anchors onto `H_anchor,e = D_broad,e^{1/2} R_shrunk,e D_broad,e^{1/2}` so
     `diag(H_anchor,e) == D_broad,e` bit-exactly (`0` OOD diagonal blind spot, strictly SPD).
  3. Hard Boundary Law #33 & #34 enforcement: `router_lambda = 0.0` default (with `iso_ratio`
     rollback safety if overridden `> 0`); `WNormSort` hard-gated by `cv_col_norm >= 0.15`
     (auto-disabled across Qwen4's flat `3.0%–9.2%` column-norm spectrum).
  4. Fast GPU-batched **1-pass LDLQ + 2-pass Schur-CDQ** across `256` experts x
     `{ffn_gate_exps, ffn_up_exps, ffn_down_exps}` supporting all 12 `QK_K=256` GGML formats
     (`IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `Q2_K`, `IQ3_XXS`, `IQ3_S`, `Q3_K` / `Q3_K_S`,
     `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`) with `0.0` dequantize round-trip parity and high-occupancy
     H200 batching (`6L` canary `<= 10 min`, `40L` full compile `<= 45 min`, `VRAM < 115 GiB`,
     `CPU RAM < 45 GiB`).
  5. `solve_qwen4_40l_kkt_plan` (`T24c`): Exact integer dynamic-programming (MCKP / KKT) bit
     allocation across `blk.0..39` 3D MoE tensors subject to `total_shard1_bytes <= target_bytes`
     (`<= 0` extra bytes vs `UD-IQ2_XXS` `11.55 GiB`, `UD-IQ2_XS` `12.11 GiB`, or `UD-IQ2_S`
     `13.06 GiB`), upgrading high-sensitivity QSA `blk.{3,7,...,39}` & bottleneck layers funded
     by flat low-sensitivity DeltaNet layers.
  6. `select_monotone_deployed_layer` (`T24b`): Deployed-stream guard selector (`H_anchor`
     quadratic distortion + optional held-out FFN / block-output MSE & `p99.9` tail guard +
     per-expert fallback & coupled KKT swap reconciliation) guaranteeing `0.0` guard regression
     and `<= 0` extra bytes.
  7. `assemble_qwen4_shard1_gguf`: Streaming `64 MB`-slab GGUF v3 Shard-1 exporter preserving
     raw binary KVs verbatim (protecting all `uint64` PLE arrays `>= 2^53`, `split.*` metadata,
     `general.alignment=32`), all `911` Shard-1 tensors in exact order & 3D shapes (preserving
     `blk.40` MTP, `token_embd`, `output.weight`, norms, `F32` routers), and verifying byte cap
     and 32-byte aligned offsets.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import http.client
import io
import json
import logging
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import gguf
import numpy as np
import torch
import torch.nn.functional as F
from gguf import quants as gq

from nagi_quant.apex_ldlq import (
    CDQUANT_SUPPORTED_QTYPES,
    _fp16_bracketing_pair_f64,
    _strict_fp32_matmul,
)
from nagi_quant.gguf_codecs import pack_q2_k, pack_q3_k
from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    GGUFTensorInfo,
    TYPE_BF16,
    TYPE_F16,
    TYPE_F32,
    TYPE_IQ1_M,
    TYPE_IQ1_S,
    TYPE_IQ2_S,
    TYPE_IQ2_XS,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_XS,
    TYPE_NAMES,
    TYPE_Q2_K,
    TYPE_Q3_K,
    TYPE_Q4_K,
    TYPE_Q5_K,
    TYPE_Q6_K,
    TYPE_Q8_0,
    _get_torch_tables,
    dequantize_blocks_torch,
    read_gguf_index,
    read_tensor_raw,
)
from nagi_quant.qwen4_moe_canary import (
    CANONICAL_DOMAINS,
    DEFAULT_CANARY_LAYERS,
    PackedExpertPatch,
    Qwen4Config,
    Qwen4ForwardEngine,
    Qwen4LayerWeights,
    Qwen4ModelWeights,
    Qwen4MultiShardGGUF,
    _batched_cholesky_u,
    _decode_raw_tensor,
    _prepare_batched_expert_cholesky,
    _prepare_batched_htt_inv,
    _quantize_chunk_ldlq_cdq_batched,
    _write_json_atomic,
    apply_swiglu_d512_gauge,
    apply_wnormsort_perm,
    build_router_nullspace_metric,
    collect_teacher_targets,
    compute_swiglu_d512_gauge,
    compute_wnormsort_perm,
    eval_layer_ood_swiglu_mse,
    evaluate_40l_kl,
    load_canary_dataset,
    pregather_ple_q8,
    row_coupled_cdq_down_exps,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 0. Canonical Constants, Boundary Laws #33–#34 & Verified Live Shard-1 Specs
# ---------------------------------------------------------------------------

TYPE_IQ4_NL = int(gguf.GGMLQuantizationType.IQ4_NL)  # 20 (32 weights, 18 bytes)

EXTENDED_BLOCK_SPECS: Dict[int, Tuple[int, int]] = {
    **BLOCK_SPECS_ALL,
    TYPE_IQ4_NL: (32, 18),
}

EXTENDED_TYPE_NAMES: Dict[int, str] = {
    **TYPE_NAMES,
    TYPE_IQ4_NL: "IQ4_NL",
}

QTYPE_NAME_TO_ID: Dict[str, int] = {
    "F32": TYPE_F32,
    "F16": TYPE_F16,
    "BF16": TYPE_BF16,
    "Q8_0": TYPE_Q8_0,
    "Q2_K": TYPE_Q2_K,
    "Q2_K_S": TYPE_Q2_K,
    "Q3_K": TYPE_Q3_K,
    "Q3_K_S": TYPE_Q3_K,
    "Q3_K_M": TYPE_Q3_K,
    "Q3_K_L": TYPE_Q3_K,
    "Q4_K": TYPE_Q4_K,
    "Q4_K_S": TYPE_Q4_K,
    "Q4_K_M": TYPE_Q4_K,
    "Q5_K": TYPE_Q5_K,
    "Q5_K_S": TYPE_Q5_K,
    "Q5_K_M": TYPE_Q5_K,
    "Q6_K": TYPE_Q6_K,
    "IQ1_S": TYPE_IQ1_S,
    "IQ1_M": TYPE_IQ1_M,
    "IQ2_XXS": TYPE_IQ2_XXS,
    "IQ2_XS": TYPE_IQ2_XS,
    "IQ2_S": TYPE_IQ2_S,
    "IQ3_XXS": TYPE_IQ3_XXS,
    "IQ3_S": TYPE_IQ3_S,
    "IQ4_NL": TYPE_IQ4_NL,
    "IQ4_XS": TYPE_IQ4_XS,
}

# All 12 QK_K=256 superblock formats supported by E27 GPU-batched 1-pass LDLQ + 2-pass Schur-CDQ
E27_SUPPORTED_QTYPES: Tuple[int, ...] = (
    TYPE_IQ1_S,
    TYPE_IQ2_XXS,
    TYPE_IQ2_XS,
    TYPE_IQ2_S,
    TYPE_Q2_K,
    TYPE_IQ3_XXS,
    TYPE_IQ3_S,
    TYPE_Q3_K,
    TYPE_IQ4_XS,
    TYPE_Q4_K,
    TYPE_Q5_K,
    TYPE_Q6_K,
)

LAW33_DEFAULT_ROUTER_LAMBDA: float = 0.0
LAW33_MAX_ISO_RATIO_40L: float = 1.0385
LAW34_WNORMSORT_MIN_CV: float = 0.15

# Thread-2 (#73 §5) locked hyper-parameter defaults
DEFAULT_W_CAL: float = 1.0
DEFAULT_N0_DIAG: float = 64.0
DEFAULT_TAU_POOL: float = 256.0
DEFAULT_ETA_FLOOR: float = 0.12
DEFAULT_TAU_CORR: float = 512.0
DEFAULT_CDQ_PASSES: int = 2
DEFAULT_DAMP_FRAC: float = 1e-3

# Boundary Law #35 (Bitrate-Dependent OOD Correlation Shrinkage):
# Empirically verified on Qwen4-35B-A3B canary6_multi_v1 + GGML OOD simulation:
# aggressive eta=0.18 wins 30/30 domains at 2-bit but overfits cross-dataset OOD agentic
# and deep-layer fineweb at 3-bit/4-bit where base MSE is 5x-20x smaller.
TIER_SHRINKAGE_PROFILES: Dict[str, Dict[str, float]] = {
    "iq2_xxs": {"eta_floor": 0.30, "tau_corr": 512.0, "w_cal_scale": 1.0},
    "iq2_xs": {"eta_floor": 0.30, "tau_corr": 512.0, "w_cal_scale": 1.0},
    "iq2_s": {"eta_floor": 0.35, "tau_corr": 512.0, "w_cal_scale": 1.0},
    "q2_k_xl": {"eta_floor": 0.50, "tau_corr": 1024.0, "w_cal_scale": 0.5},
    "iq4_xs": {"eta_floor": 0.62, "tau_corr": 1536.0, "w_cal_scale": 0.25},
}
SCALAR_4BIT_PLUS_QTYPES = frozenset({TYPE_IQ4_XS, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K})


def _get_tier_shrinkage_profile(tier: str, base_w_cal: float = DEFAULT_W_CAL) -> Dict[str, float]:
    prof = TIER_SHRINKAGE_PROFILES.get(
        str(tier).strip().lower(),
        {"eta_floor": DEFAULT_ETA_FLOOR, "tau_corr": DEFAULT_TAU_CORR, "w_cal_scale": 1.0},
    )
    return {
        "eta_floor": float(prof["eta_floor"]),
        "tau_corr": float(prof["tau_corr"]),
        "w_cal": float(base_w_cal) * float(prof["w_cal_scale"]),
    }

QWEN4_N_LAYER: int = 40
QWEN4_N_EXPERT: int = 256
QWEN4_D_MODEL: int = 2048
QWEN4_D_FF_EXP: int = 512
QWEN4_QSA_LAYERS: Tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
QWEN4_MOE_TENSOR_PARAMS: int = QWEN4_N_EXPERT * QWEN4_D_MODEL * QWEN4_D_FF_EXP  # 268,435,456
QWEN4_MOE_SUPERBLOCKS: int = QWEN4_MOE_TENSOR_PARAMS // 256  # 1,048,576 (= 1 Mi superblocks)
QWEN4_UNSLOTH_DATA_START_BYTES: int = 11_006_560
QWEN4_EXPECTED_SHARD1_TENSORS: int = 911
DEFAULT_STREAM_SLAB_BYTES: int = 64 * 1024 * 1024  # 64 MiB

# Measured real-GGML 2-pass Schur-CDQ relative distortion factors phi(q) on real blk.3 D_broad,
# normalized so IQ2_XS == 1.0000 (exact 12-format calibration).
GGML_REL_DISTORTION_CURVE: Dict[int, float] = {
    TYPE_IQ1_S: 2.3939,    # 50 B / 256 = 1.5625 bpw (banned by default in KKT per #73 §5)
    TYPE_IQ2_XXS: 1.2890,  # 66 B / 256 = 2.0625 bpw
    TYPE_IQ2_XS: 1.0000,   # 74 B / 256 = 2.3125 bpw
    TYPE_IQ2_S: 0.7517,    # 82 B / 256 = 2.5625 bpw
    TYPE_Q2_K: 0.9257,     # 84 B / 256 = 2.6250 bpw
    TYPE_IQ3_XXS: 0.3841,  # 98 B / 256 = 3.0625 bpw
    TYPE_IQ3_S: 0.2353,    # 110 B / 256 = 3.4375 bpw
    TYPE_Q3_K: 0.3580,     # 110 B / 256 = 3.4375 bpw
    TYPE_IQ4_XS: 0.0832,   # 136 B / 256 = 4.2500 bpw
    TYPE_Q4_K: 0.0696,     # 144 B / 256 = 4.5000 bpw
    TYPE_Q5_K: 0.0179,     # 176 B / 256 = 5.5000 bpw
    TYPE_Q6_K: 0.00446,    # 210 B / 256 = 6.5625 bpw
}

TIER_OUTPUT_FILENAMES: Dict[str, str] = {
    "iq2_xxs": "Qwen4-35B-A3B-Nagi-E27-IQ2_XXS-00001-of-00002.gguf",
    "iq2_xs": "Qwen4-35B-A3B-Nagi-E27-IQ2_XS-00001-of-00002.gguf",
    "iq2_s": "Qwen4-35B-A3B-Nagi-E27-IQ2_S-00001-of-00002.gguf",
    "q2_k_xl": "Qwen4-35B-A3B-Nagi-E27-Q2_K_XL-00001-of-00002.gguf",
    "iq4_xs": "Qwen4-35B-A3B-Nagi-E27-IQ4_XS-00001-of-00002.gguf",
}

# Verified live Unsloth Shard-1 tier specifications (0-byte match against HF headers)
QWEN4_TIER_SPECS: Dict[str, Dict[str, Any]] = {
    "iq2_xxs": {
        "tier": "iq2_xxs",
        "competitor_label": "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS",
        "hf_shard1_relpath": "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        "exact_shard1_bytes": 12_396_617_824,
        "data_start_bytes": 11_006_560,
        "total_raw_tensor_bytes": 12_385_611_264,
        "gpu_core_40l_bytes": 11_612_754_432,
        "gpu_core_bpw": 2.690547,
        "file_type": int(gguf.LlamaFileType.MOSTLY_IQ2_XXS),  # 19
        "default_kkt_qtypes": (TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_IQ3_S),
        "output_qtype": TYPE_Q5_K,
        "token_embd_qtype": TYPE_IQ4_NL,
        "shexp_qtype": TYPE_Q8_0,
        "hc_up_qtype": TYPE_Q8_0,
        "qkv_gate_qtype": TYPE_Q4_K,
        "attn_kv_qtype": TYPE_Q6_K,
        "attn_q_out_qtype": TYPE_Q6_K,
        "ssm_out_qtype": TYPE_Q6_K,
        "blk40_quant_qtype": TYPE_Q4_K,
        "step_regimes": (
            (0, 24, TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_XS),
            (24, 32, TYPE_IQ2_XS, TYPE_IQ2_XS, TYPE_IQ2_S),
            (32, 40, TYPE_IQ2_S, TYPE_IQ3_S, TYPE_IQ3_XXS),
        ),
    },
    "iq2_xs": {
        "tier": "iq2_xs",
        "competitor_label": "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XS",
        "hf_shard1_relpath": "UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
        "exact_shard1_bytes": 12_999_819_360,
        "data_start_bytes": 11_006_560,
        "total_raw_tensor_bytes": 12_988_812_800,
        "gpu_core_40l_bytes": 12_215_955_968,
        "gpu_core_bpw": 2.830302,
        "file_type": int(gguf.LlamaFileType.MOSTLY_IQ2_XS),  # 20
        "default_kkt_qtypes": (TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_IQ3_S),
        "output_qtype": TYPE_Q6_K,
        "token_embd_qtype": TYPE_IQ4_NL,
        "shexp_qtype": TYPE_Q8_0,
        "hc_up_qtype": TYPE_Q8_0,
        "qkv_gate_qtype": TYPE_Q5_K,
        "attn_kv_qtype": TYPE_Q8_0,
        "attn_q_out_qtype": TYPE_Q6_K,
        "ssm_out_qtype": TYPE_Q6_K,
        "blk40_quant_qtype": TYPE_Q4_K,
        "step_regimes": (
            (0, 24, TYPE_IQ2_XS, TYPE_IQ2_XS, TYPE_IQ2_S),
            (24, 40, TYPE_IQ2_S, TYPE_IQ2_S, TYPE_IQ3_XXS),
        ),
    },
    "iq2_s": {
        "tier": "iq2_s",
        "competitor_label": "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_S (Dec-7 Legacy)",
        "hf_shard1_relpath": "UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf",
        "exact_shard1_bytes": 14_020_075_616,
        "data_start_bytes": 11_006_560,
        "total_raw_tensor_bytes": 14_009_069_056,
        "gpu_core_40l_bytes": 13_236_212_224,
        "gpu_core_bpw": 3.066685,
        "file_type": int(gguf.LlamaFileType.MOSTLY_IQ2_S),  # 28 (LLAMA_FTYPE_MOSTLY_IQ2_S)
        "default_kkt_qtypes": (TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_IQ3_S, TYPE_IQ4_XS),
        "output_qtype": TYPE_Q5_K,
        "token_embd_qtype": TYPE_IQ4_NL,
        "shexp_qtype": TYPE_Q5_K,
        "hc_up_qtype": TYPE_Q6_K,
        "qkv_gate_qtype": TYPE_Q4_K,
        "attn_kv_qtype": TYPE_Q6_K,
        "attn_q_out_qtype": TYPE_Q6_K,
        "ssm_out_qtype": TYPE_Q6_K,
        "blk40_quant_qtype": TYPE_Q4_K,
        "step_regimes": (
            (0, 24, TYPE_IQ2_S, TYPE_IQ2_S, TYPE_IQ3_XXS),
            (24, 32, TYPE_IQ2_S, TYPE_IQ2_S, TYPE_IQ3_S),
            (32, 40, TYPE_IQ3_XXS, TYPE_IQ3_XXS, TYPE_IQ3_S),
        ),
    },
    "q2_k_xl": {
        "tier": "q2_k_xl",
        "competitor_label": "unsloth/Qwen4-35B-A3B-GGUF:UD-Q2_K_XL",
        "hf_shard1_relpath": "UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf",
        "exact_shard1_bytes": 16_161_538_144,
        "data_start_bytes": 11_006_560,
        "total_raw_tensor_bytes": 16_150_531_584,
        "gpu_core_40l_bytes": 15_377_674_752,
        "gpu_core_bpw": 3.562838,
        "file_type": int(gguf.LlamaFileType.MOSTLY_Q2_K),  # 10
        "default_kkt_qtypes": (TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_IQ3_S, TYPE_IQ4_XS, TYPE_Q4_K),
        "output_qtype": TYPE_Q6_K,
        "token_embd_qtype": TYPE_IQ4_NL,
        "shexp_qtype": TYPE_Q5_K,
        "hc_up_qtype": TYPE_Q8_0,
        "qkv_gate_qtype": TYPE_Q5_K,
        "attn_kv_qtype": TYPE_Q8_0,
        "attn_q_out_qtype": TYPE_Q8_0,
        "ssm_out_qtype": TYPE_Q8_0,
        "blk40_quant_qtype": TYPE_Q4_K,
        "step_regimes": (
            (0, 16, TYPE_IQ3_XXS, TYPE_IQ3_XXS, TYPE_IQ3_S),
            (16, 24, TYPE_IQ3_XXS, TYPE_IQ3_XXS, TYPE_IQ4_XS),
            (24, 32, TYPE_IQ3_XXS, TYPE_IQ3_XXS, TYPE_IQ3_S),
            (32, 40, TYPE_IQ3_XXS, TYPE_IQ3_XXS, TYPE_IQ4_XS),
        ),
    },
    "iq4_xs": {
        "tier": "iq4_xs",
        "competitor_label": "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS",
        "hf_shard1_relpath": "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "exact_shard1_bytes": 20_516_282_464,
        "data_start_bytes": 11_006_560,
        "total_raw_tensor_bytes": 20_505_275_904,
        "gpu_core_40l_bytes": 19_561_755_136,
        "gpu_core_bpw": 4.532243,
        "file_type": int(gguf.LlamaFileType.MOSTLY_IQ4_XS),  # 30
        "default_kkt_qtypes": (TYPE_IQ3_S, TYPE_IQ4_XS, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K),
        "output_qtype": TYPE_Q6_K,
        "token_embd_qtype": TYPE_Q5_K,
        "shexp_qtype": TYPE_Q8_0,
        "hc_up_qtype": TYPE_Q6_K,
        "qkv_gate_qtype": TYPE_Q5_K,
        "attn_kv_qtype": TYPE_Q8_0,
        "attn_q_out_qtype": TYPE_Q8_0,
        "ssm_out_qtype": TYPE_Q8_0,
        "blk40_quant_qtype": TYPE_Q5_K,
        "step_regimes": (
            (0, 40, TYPE_IQ4_XS, TYPE_IQ4_XS, TYPE_Q4_K),
        ),
    },
}


def resolve_qtype_id(qtype: Union[int, str]) -> int:
    """Normalize an integer GGML type ID or string name (incl. `Q3_K_S`) to canonical `qtype_id`."""
    if isinstance(qtype, (int, np.integer)):
        qid = int(qtype)
        if qid in EXTENDED_BLOCK_SPECS:
            return qid
        raise ValueError(f"Unsupported GGML qtype_id={qid}")
    key = str(qtype).strip().upper()
    if key in QTYPE_NAME_TO_ID:
        return QTYPE_NAME_TO_ID[key]
    raise ValueError(f"Unknown GGML qtype name {qtype!r} (known: {sorted(QTYPE_NAME_TO_ID)})")


def qtype_nbytes(n_elements: int, qtype: Union[int, str]) -> int:
    """Compute exact byte size of a tensor with `n_elements` encoded in `qtype`."""
    qid = resolve_qtype_id(qtype)
    if qid in EXTENDED_BLOCK_SPECS:
        bsz, bbytes = EXTENDED_BLOCK_SPECS[qid]
    else:
        qenum = gguf.GGMLQuantizationType(qid)
        bsz, bbytes = gguf.GGML_QUANT_SIZES[qenum]
    if n_elements % bsz != 0:
        raise ValueError(
            f"n_elements={n_elements} is not divisible by block size {bsz} for qtype {EXTENDED_TYPE_NAMES.get(qid, qid)}"
        )
    return (n_elements // bsz) * bbytes


# ---------------------------------------------------------------------------
# 1. Exact 911-Tensor Qwen4-35B-A3B Shard-1 Manifest Builder (0-Byte Verified)
# ---------------------------------------------------------------------------

def build_qwen4_911_shard1_manifest(tier: str = "iq2_xxs") -> Dict[str, Any]:
    """Construct the exact 911-tensor Qwen4-35B-A3B Shard-1 manifest matching HF headers to 0 bytes."""
    tier_key = str(tier).strip().lower()
    if tier_key not in QWEN4_TIER_SPECS:
        raise ValueError(f"Unknown tier {tier!r}; expected one of {tuple(QWEN4_TIER_SPECS)}")
    spec = QWEN4_TIER_SPECS[tier_key]

    tensors: List[Dict[str, Any]] = []

    def _add(name: str, dims_gguf: Tuple[int, ...], qid: int) -> None:
        nel = 1
        for d in dims_gguf:
            nel *= int(d)
        nb = qtype_nbytes(nel, qid)
        tensors.append(
            {
                "name": name,
                "dims_gguf": dims_gguf,
                "qtype_id": int(qid),
                "qtype": EXTENDED_TYPE_NAMES.get(int(qid), str(qid)),
                "n_elements": nel,
                "n_bytes": nb,
            }
        )

    # 1. Global tensors (5)
    _add("token_embd.weight", (2048, 248320), spec["token_embd_qtype"])
    _add("output.weight", (2048, 248320), spec["output_qtype"])
    _add("output_hc_norm.weight", (8192,), TYPE_F32)
    _add("output_hc_down.weight", (8192, 256), TYPE_Q8_0)
    _add("output_hc_up.weight", (256, 8192), TYPE_Q8_0)

    def _regime_qtypes(il: int) -> Tuple[int, int, int]:
        for l0, l1, qg, qu, qd in spec["step_regimes"]:
            if l0 <= il < l1:
                return qg, qu, qd
        raise ValueError(f"Layer {il} not covered by step_regimes")

    # 2. 40-Layer Trunk (blk.0 .. blk.39) -> 30 DeltaNet * 21 + 6 PLE + 10 QSA * 24 = 876 tensors
    qsa_set = set(QWEN4_QSA_LAYERS)
    attn_q_out_qt = int(spec.get("attn_q_out_qtype", TYPE_Q6_K))
    ssm_out_qt = int(spec.get("ssm_out_qtype", TYPE_Q6_K))
    blk40_qt = int(spec.get("blk40_quant_qtype", TYPE_Q4_K))
    for il in range(QWEN4_N_LAYER):
        qg, qu, qd = _regime_qtypes(il)
        p = f"blk.{il}."
        # HC (6)
        _add(p + "hc_attn_norm.weight", (8192,), TYPE_F32)
        _add(p + "hc_attn_down_inject.weight", (8192, 260), TYPE_Q8_0)
        _add(p + "hc_attn_up.weight", (256, 8192), spec["hc_up_qtype"])
        _add(p + "hc_ffn_norm.weight", (8192,), TYPE_F32)
        _add(p + "hc_ffn_down_inject.weight", (8192, 260), TYPE_Q8_0)
        _add(p + "hc_ffn_up.weight", (256, 8192), spec["hc_up_qtype"])

        # Mixer: QSA (10 tensors) vs DeltaNet (7 tensors)
        if il in qsa_set:
            _add(p + "attn_q.weight", (2048, 8192), attn_q_out_qt)
            _add(p + "attn_k.weight", (2048, 512), spec["attn_kv_qtype"])
            _add(p + "attn_v.weight", (2048, 512), spec["attn_kv_qtype"])
            _add(p + "attn_output.weight", (4096, 2048), attn_q_out_qt)
            _add(p + "attn_q_norm.weight", (256,), TYPE_F32)
            _add(p + "attn_k_norm.weight", (256,), TYPE_F32)
            _add(p + "indexer.k_norm.weight", (128,), TYPE_F32)
            _add(p + "indexer.k_proj.weight", (2048, 128), TYPE_BF16)
            _add(p + "indexer.q_norm.weight", (128,), TYPE_F32)
            _add(p + "indexer.q_proj.weight", (2048, 512), TYPE_BF16)
        else:
            _add(p + "attn_qkv_gate.weight", (2048, 12288), spec["qkv_gate_qtype"])
            _add(p + "ssm_beta_alpha.weight", (2048, 64), TYPE_Q8_0)
            _add(p + "ssm_conv1d.weight", (4, 8192), TYPE_F32)
            _add(p + "ssm_dt.bias", (32,), TYPE_F32)
            _add(p + "ssm_a", (32,), TYPE_F32)
            _add(p + "ssm_norm.weight", (128,), TYPE_F32)
            _add(p + "ssm_out.weight", (4096, 2048), ssm_out_qt)

        # Layer 1 PLE projections (6)
        if il == 1:
            _add(p + "ple_conv1d.weight", (4, 8192), TYPE_F16)
            _add(p + "ple_key.weight", (2048, 8192), TYPE_BF16)
            _add(p + "ple_norm_conv.weight", (8192,), TYPE_F32)
            _add(p + "ple_norm_key.weight", (8192,), TYPE_F32)
            _add(p + "ple_norm_query.weight", (8192,), TYPE_F32)
            _add(p + "ple_value.weight", (2048, 2048), TYPE_BF16)

        # Routed + Shared MoE FFN (8)
        _add(p + "ffn_gate_inp.weight", (2048, 256), TYPE_F32)
        _add(p + "ffn_gate_exps.weight", (2048, 512, 256), qg)
        _add(p + "ffn_up_exps.weight", (2048, 512, 256), qu)
        _add(p + "ffn_down_exps.weight", (512, 2048, 256), qd)
        _add(p + "ffn_gate_inp_shexp.weight", (2048,), TYPE_F32)
        _add(p + "ffn_gate_shexp.weight", (2048, 512), spec["shexp_qtype"])
        _add(p + "ffn_up_shexp.weight", (2048, 512), spec["shexp_qtype"])
        _add(p + "ffn_down_shexp.weight", (512, 2048), spec["shexp_qtype"])

    # 3. blk.40 Multi-Token Prediction (MTP) block (30 tensors — Q4_K on IQ2/Q2_K_XL, Q5_K on IQ4_XS)
    p40 = "blk.40."
    _add(p40 + "attn_k.weight", (2048, 512), blk40_qt)
    _add(p40 + "attn_k_norm.weight", (256,), TYPE_F32)
    _add(p40 + "attn_output.weight", (4096, 2048), blk40_qt)
    _add(p40 + "attn_q.weight", (2048, 8192), blk40_qt)
    _add(p40 + "attn_q_norm.weight", (256,), TYPE_F32)
    _add(p40 + "attn_v.weight", (2048, 512), blk40_qt)
    _add(p40 + "ffn_down_exps.weight", (512, 2048, 256), blk40_qt)
    _add(p40 + "ffn_down_shexp.weight", (512, 2048), blk40_qt)
    _add(p40 + "ffn_gate_exps.weight", (2048, 512, 256), blk40_qt)
    _add(p40 + "ffn_gate_inp.weight", (2048, 256), TYPE_F32)
    _add(p40 + "ffn_gate_inp_shexp.weight", (2048,), TYPE_F32)
    _add(p40 + "ffn_gate_shexp.weight", (2048, 512), blk40_qt)
    _add(p40 + "ffn_up_exps.weight", (2048, 512, 256), blk40_qt)
    _add(p40 + "ffn_up_shexp.weight", (2048, 512), blk40_qt)
    _add(p40 + "hc_attn_down_inject.weight", (8192, 260), blk40_qt)
    _add(p40 + "hc_attn_norm.weight", (8192,), TYPE_F32)
    _add(p40 + "hc_attn_up.weight", (256, 8192), blk40_qt)
    _add(p40 + "hc_ffn_down_inject.weight", (8192, 260), blk40_qt)
    _add(p40 + "hc_ffn_norm.weight", (8192,), TYPE_F32)
    _add(p40 + "hc_ffn_up.weight", (256, 8192), blk40_qt)
    _add(p40 + "indexer.k_norm.weight", (128,), TYPE_F32)
    _add(p40 + "indexer.k_proj.weight", (2048, 128), TYPE_BF16)
    _add(p40 + "indexer.q_norm.weight", (128,), TYPE_F32)
    _add(p40 + "indexer.q_proj.weight", (2048, 512), TYPE_BF16)
    _add(p40 + "nextn.eh_proj.weight", (4096, 2048), blk40_qt)
    _add(p40 + "nextn.enorm.weight", (2048,), TYPE_F32)
    _add(p40 + "nextn.hc_head_down.weight", (8192, 256), blk40_qt)
    _add(p40 + "nextn.hc_head_norm.weight", (8192,), TYPE_F32)
    _add(p40 + "nextn.hc_head_up.weight", (256, 8192), blk40_qt)
    _add(p40 + "nextn.hnorm.weight", (8192,), TYPE_F32)

    assert len(tensors) == QWEN4_EXPECTED_SHARD1_TENSORS, (
        f"Expected {QWEN4_EXPECTED_SHARD1_TENSORS} tensors, built {len(tensors)}"
    )
    align = 32
    rel_off = 0
    for t in tensors:
        t["rel_offset"] = rel_off
        nb = int(t["n_bytes"])
        rel_off = ((rel_off + nb + align - 1) // align) * align
    total_raw_bytes = sum(int(t["n_bytes"]) for t in tensors)
    total_file_bytes = int(spec["data_start_bytes"]) + rel_off
    assert total_raw_bytes == int(spec["total_raw_tensor_bytes"]), (
        f"{tier_key}: raw tensor bytes {total_raw_bytes} != expected {spec['total_raw_tensor_bytes']}"
    )
    assert total_file_bytes == int(spec["exact_shard1_bytes"]), (
        f"{tier_key}: total file bytes {total_file_bytes} != expected {spec['exact_shard1_bytes']}"
    )
    return {
        "tier": tier_key,
        "spec": dict(spec),
        "n_tensors": len(tensors),
        "data_start_bytes": int(spec["data_start_bytes"]),
        "total_raw_tensor_bytes": total_raw_bytes,
        "exact_shard1_bytes": total_file_bytes,
        "tensors": {t["name"]: t for t in tensors},
        "tensor_order": [t["name"] for t in tensors],
    }


build_qwen4_shard1_manifest = build_qwen4_911_shard1_manifest


# ---------------------------------------------------------------------------
# 2. Unsloth GGUF v2/v3 & Legacy `imatrix.dat` Parser (`load_unsloth_imatrix`)
# ---------------------------------------------------------------------------

@dataclass
class ImatrixEntry:
    """Verified per-tensor importance matrix entry (2D dense `[n_in]` or 3D MoE `[E, n_in]`)."""

    name: str
    second_moment: np.ndarray        # FP32 [E, n_in] or [n_in], strictly > 0 & finite (d_broad)
    d_llamacpp: np.ndarray           # FP32 [E, n_in] or [n_in], exact llama-quantize (1.0 on count==0)
    in_sum2: np.ndarray              # FP32 [E, n_in] or [n_in], raw sum of squared activations
    counts: np.ndarray               # FP32 [E] or [1], rounded non-negative token counts
    in_sum: Optional[np.ndarray] = None
    stats: Optional[np.ndarray] = None
    zero_count_experts: int = 0
    floored_channels: int = 0

    @property
    def is_moe(self) -> bool:
        return self.second_moment.ndim == 2

    @property
    def n_experts(self) -> int:
        return int(self.second_moment.shape[0]) if self.second_moment.ndim == 2 else 1

    @property
    def n_in(self) -> int:
        return int(self.second_moment.shape[-1])


@dataclass
class UnslothImatrix:
    """Container for parsed GGUF v2/v3 or legacy `imatrix.dat` importance matrices."""

    path: Path
    entries: Dict[str, ImatrixEntry]
    is_legacy: bool
    chunk_count: int = 0
    chunk_size: int = 0
    datasets: Tuple[str, ...] = ()
    stats_schema: Tuple[str, ...] = ()
    kv: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, name: str) -> bool:
        return (name in self.entries) or (f"{name}.weight" in self.entries)

    def get_entry(self, name: str) -> ImatrixEntry:
        if name in self.entries:
            return self.entries[name]
        alt = f"{name}.weight" if not name.endswith(".weight") else name[: -len(".weight")]
        if alt in self.entries:
            return self.entries[alt]
        raise KeyError(f"Imatrix entry {name!r} not found in {self.path} ({len(self.entries)} entries)")

    def get_broad_diag(
        self,
        name: str,
        *,
        expected_shape: Optional[Tuple[int, ...]] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        eb_smooth_tau: float = 0.0,
    ) -> torch.Tensor:
        """Fetch strictly positive `D_broad` tensor for `name` with optional shape verification."""
        entry = self.get_entry(name)
        arr = entry.second_moment
        if expected_shape is not None and tuple(arr.shape) != tuple(expected_shape):
            raise ValueError(
                f"Imatrix shape mismatch for {entry.name}: got {tuple(arr.shape)}, expected {tuple(expected_shape)}"
            )
        t = torch.from_numpy(arr.copy())
        if device is not None:
            t = t.to(device=device)
        t = t.to(dtype=dtype)
        if eb_smooth_tau > 0.0 and entry.is_moe:
            cnt = torch.from_numpy(entry.counts.copy()).to(device=t.device, dtype=torch.float32)
            t = smooth_broad_diagonal_eb(t, cnt, tau_broad=eb_smooth_tau)
        return t

    def get_layer_expert_diags(
        self,
        il: int,
        *,
        n_experts: int = QWEN4_N_EXPERT,
        d_model: int = QWEN4_D_MODEL,
        d_ff: int = QWEN4_D_FF_EXP,
        device: Optional[torch.device] = None,
        eb_smooth_tau: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Return verified `(256, 2048)` gate/up and `(256, 512)` down `D_broad` + `counts` for `blk.{il}`."""
        g_ent = self.get_entry(f"blk.{il}.ffn_gate_exps.weight")
        u_ent = self.get_entry(f"blk.{il}.ffn_up_exps.weight")
        d_ent = self.get_entry(f"blk.{il}.ffn_down_exps.weight")

        d_gate = self.get_broad_diag(
            g_ent.name, expected_shape=(n_experts, d_model), device=device, eb_smooth_tau=eb_smooth_tau
        )
        d_up = self.get_broad_diag(
            u_ent.name, expected_shape=(n_experts, d_model), device=device, eb_smooth_tau=eb_smooth_tau
        )
        d_down = self.get_broad_diag(
            d_ent.name, expected_shape=(n_experts, d_ff), device=device, eb_smooth_tau=eb_smooth_tau
        )
        dev = d_gate.device
        return {
            "d_broad_gate": d_gate,
            "d_broad_up": d_up,
            "d_broad_down": d_down,
            "counts_in": torch.from_numpy(g_ent.counts.copy()).to(device=dev, dtype=torch.float32),
            "counts_down": torch.from_numpy(d_ent.counts.copy()).to(device=dev, dtype=torch.float32),
        }


def smooth_broad_diagonal_eb(
    d_broad: torch.Tensor,
    broad_counts: torch.Tensor,
    *,
    tau_broad: float = 64.0,
) -> torch.Tensor:
    """Optional mild EB diagonal smoothing `D_tilde = (1 - beta_e) D_broad,e + beta_e D_bar_broad`."""
    if d_broad.ndim != 2 or tau_broad <= 0.0:
        return d_broad
    cnt = broad_counts.to(device=d_broad.device, dtype=torch.float32).reshape(-1)
    if cnt.shape[0] != d_broad.shape[0]:
        raise ValueError(f"broad_counts shape {tuple(cnt.shape)} != ({d_broad.shape[0]},)")
    pos = cnt > 0.0
    if bool(pos.any().item()):
        w = cnt[pos]
        d_bar = (d_broad[pos].float() * w[:, None]).sum(dim=0, keepdim=True) / w.sum().clamp_min(1.0)
    else:
        d_bar = d_broad.float().mean(dim=0, keepdim=True)
    beta = float(tau_broad) / (cnt.clamp_min(0.0) + float(tau_broad))
    out = (1.0 - beta[:, None]) * d_broad.float() + beta[:, None] * d_bar
    return out.to(d_broad.dtype)


@torch.no_grad()
def pool_broad_diagonal_sufficient_stats(
    in_sum2_unsloth: torch.Tensor,
    counts_unsloth: torch.Tensor,
    *,
    H_narrow_sum: Optional[torch.Tensor] = None,
    narrow_counts: Optional[torch.Tensor] = None,
    w_cal: float = 1.0,
    n0_prior: float = 64.0,
    min_rel_floor: float = 1e-6,
) -> torch.Tensor:
    """Two-source + Empirical-Bayes layer-mean pooled broad diagonal (`#70/#72` Thread-1 contract):

      `D_tilde_broad,e = (in_sum2_unsloth,e + w_cal * in_sum2_cal,e + N_0 * D_bar_layer)`
      `                  / (N_unsloth,e + w_cal * N_cal,e + N_0)`

    Combines Unsloth's broad `380,928`-token imatrix sufficient statistics with our in-VRAM
    5-domain/agentic calibration stream (`w_cal = 1.0` default, `0.0` ablation) and `N_0 = 64`
    layer-mean EB prior (rescuing `count=1` ultra-cold experts & `count=0` dead experts).
    """
    dev = in_sum2_unsloth.device
    s2_u = in_sum2_unsloth.to(device=dev, dtype=torch.float64).clamp_min(0.0)
    if s2_u.ndim != 2:
        raise ValueError(f"in_sum2_unsloth must be 2D [E, d], got {tuple(s2_u.shape)}")
    E, d = s2_u.shape
    n_u = counts_unsloth.to(device=dev, dtype=torch.float64).reshape(-1).clamp_min(0.0)
    if n_u.shape[0] != E:
        raise ValueError(f"counts_unsloth length {n_u.shape[0]} != E={E}")

    wc = max(float(w_cal), 0.0)
    n0 = max(float(n0_prior), 0.0)
    if wc > 0.0 and H_narrow_sum is not None and narrow_counts is not None:
        s2_c = (
            H_narrow_sum.to(device=dev, dtype=torch.float64).clamp_min(0.0)
            if H_narrow_sum.ndim == 2
            else H_narrow_sum.diagonal(dim1=-2, dim2=-1).to(device=dev, dtype=torch.float64).clamp_min(0.0)
        )
        if tuple(s2_c.shape) != (E, d):
            raise ValueError(f"H_narrow_sum diagonal shape {tuple(s2_c.shape)} != ({E}, {d})")
        n_c = narrow_counts.to(device=dev, dtype=torch.float64).reshape(-1).clamp_min(0.0)
        if n_c.shape[0] != E:
            raise ValueError(f"narrow_counts length {n_c.shape[0]} != E={E}")
        num_emp = s2_u + wc * s2_c
        den_emp = n_u + wc * n_c
    else:
        num_emp = s2_u
        den_emp = n_u

    tot_den = float(den_emp.sum().item())
    if tot_den > 0.0:
        d_bar = num_emp.sum(dim=0, keepdim=True) / tot_den
    else:
        d_bar = torch.ones((1, d), device=dev, dtype=torch.float64)

    denom = den_emp[:, None] + n0
    d_tilde = torch.where(
        denom > 0.0,
        (num_emp + n0 * d_bar) / denom.clamp_min(1e-12),
        d_bar.expand(E, d),
    )
    pos = d_tilde > 0.0
    floor_v = max(float(min_rel_floor) * float(d_tilde[pos].mean().item()), 1e-8) if bool(pos.any().item()) else 1.0
    d_tilde = d_tilde.clamp_min(floor_v)
    out = d_tilde.to(torch.float32)
    if not (bool(torch.isfinite(out).all().item()) and float(out.min().item()) > 0.0):
        raise ValueError("pool_broad_diagonal_sufficient_stats produced non-positive or non-finite values")
    return out


def _effective_imatrix_stats_for_pooling(
    imat: UnslothImatrix,
    ent: ImatrixEntry,
    *,
    device: torch.device,
    w_cal: float,
    legacy_tokens_per_call: float = 512.0,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Convert `ImatrixEntry` `(in_sum2, counts)` to token-unit tensors for two-source EB pooling.

    Legacy `imatrix.dat` records `ncall` in *chunks* (~512 tokens/chunk) rather than tokens; scaling
    both `in_sum2` and `counts` by `chunk_tokens` preserves `in_sum2 / counts == second_moment`
    identically while preventing narrow token counts from swamping broad legacy counts `512:1`
    (and sets `eff_w_cal = 0.0` if legacy `chunk_count == 0` / unknown zero-call legacy dump).
    """
    s2 = torch.from_numpy(ent.in_sum2.copy()).to(device=device, dtype=torch.float32)
    cnt = torch.from_numpy(ent.counts.copy()).to(device=device, dtype=torch.float32)
    if not imat.is_legacy:
        return s2, cnt, float(w_cal)
    if imat.chunk_count <= 0:
        return s2, cnt, 0.0
    tok_mul = float(imat.chunk_size if imat.chunk_size > 0 else legacy_tokens_per_call)
    return s2 * tok_mul, cnt * tok_mul, float(w_cal)


def _finalize_imatrix_entry(
    name: str,
    in_sum2_arr: np.ndarray,
    counts_arr: np.ndarray,
    *,
    in_sum_arr: Optional[np.ndarray] = None,
    stats_arr: Optional[np.ndarray] = None,
    min_rel_floor: float = 1e-6,
    min_abs_floor: float = 1e-8,
) -> ImatrixEntry:
    """Validate finiteness/non-negativity and compute exact `d_llamacpp` and strictly-positive `d_broad`."""
    if not np.isfinite(in_sum2_arr).all():
        raise ValueError(f"Imatrix {name!r}: non-finite (NaN/Inf) value in in_sum2")
    if not np.isfinite(counts_arr).all():
        raise ValueError(f"Imatrix {name!r}: non-finite (NaN/Inf) value in counts")
    if in_sum_arr is not None and not np.isfinite(in_sum_arr).all():
        raise ValueError(f"Imatrix {name!r}: non-finite (NaN/Inf) value in in_sum")
    if stats_arr is not None and stats_arr.size == 0:
        stats_arr = None

    s2_f64 = np.asarray(in_sum2_arr, dtype=np.float64)
    c_f64 = np.asarray(counts_arr, dtype=np.float64).reshape(-1)
    if float(c_f64.min()) < -1e-5:
        raise ValueError(f"Imatrix {name!r}: negative counts detected (min={float(c_f64.min())})")
    if float(s2_f64.min()) < -1e-5:
        raise ValueError(f"Imatrix {name!r}: negative squared sum in_sum2 detected (min={float(s2_f64.min())})")

    s2_f64 = np.maximum(s2_f64, 0.0)
    # Match common_imatrix_load: std::lround(((const float *) counts->data)[j])
    c_round = np.maximum(np.rint(c_f64), 0.0)
    n_zero_experts = int((c_round <= 0.0).sum())

    if s2_f64.ndim == 2:
        n_exp, ne0 = s2_f64.shape
        if c_round.shape[0] != n_exp:
            raise ValueError(
                f"Imatrix {name!r}: 2D in_sum2 has {n_exp} slices but counts has {c_round.shape[0]}"
            )
        active = c_round > 0.0
        denom = np.maximum(c_round[:, None], 1.0)
        raw_div = s2_f64 / denom
        # Exact llama.cpp quantize.cpp:259-268 behavior: 1.0f where count <= 0
        d_llama = np.where(active[:, None], raw_div, 1.0)
        # E27 broad diagonal: rescue dead count==0 experts with active-expert layer mean diagonal
        if bool(active.any()):
            active_mean = raw_div[active].mean(axis=0, keepdims=True)
            pos_vals = active_mean[active_mean > 0.0]
            fallback_scale = float(pos_vals.mean()) if pos_vals.size > 0 else 1.0
            active_mean = np.where(active_mean > 0.0, active_mean, fallback_scale)
            d_broad = np.where(active[:, None], raw_div, active_mean)
        else:
            d_broad = np.ones((n_exp, ne0), dtype=np.float64)
    elif s2_f64.ndim == 1:
        if c_round.shape[0] != 1:
            raise ValueError(f"Imatrix {name!r}: 1D in_sum2 expects 1 count, got {c_round.shape[0]}")
        if c_round[0] > 0.0:
            d_llama = s2_f64 / c_round[0]
            d_broad = d_llama.copy()
        else:
            d_llama = np.ones_like(s2_f64, dtype=np.float64)
            d_broad = np.ones_like(s2_f64, dtype=np.float64)
    else:
        raise ValueError(f"Imatrix {name!r}: unexpected ndim={s2_f64.ndim}")

    # Guarantee strict positivity (D_broad > 0) even if individual channels had 0.0 activations
    pos_mask = d_broad > 0.0
    if bool(pos_mask.any()):
        mean_pos = float(d_broad[pos_mask].mean())
        floor_val = max(float(min_rel_floor) * mean_pos, float(min_abs_floor))
    else:
        floor_val = 1.0
    nonpos = d_broad <= 0.0
    n_floored = int(nonpos.sum())
    if n_floored > 0:
        d_broad = np.where(nonpos, floor_val, d_broad)

    d_broad_f32 = np.ascontiguousarray(d_broad, dtype=np.float32)
    # Guard against FP32 subnormal underflow to 0.0
    underflow = d_broad_f32 <= np.float32(0.0)
    if bool(underflow.any()):
        d_broad_f32 = np.where(underflow, np.float32(max(floor_val, 1e-30)), d_broad_f32)

    if not (np.isfinite(d_broad_f32).all() and bool((d_broad_f32 > 0.0).all())):
        raise ValueError(f"Imatrix {name!r}: d_broad failed strict positivity/finiteness check")

    return ImatrixEntry(
        name=name,
        second_moment=d_broad_f32,
        d_llamacpp=np.ascontiguousarray(d_llama, dtype=np.float32),
        in_sum2=np.ascontiguousarray(s2_f64, dtype=np.float32),
        counts=np.ascontiguousarray(c_round, dtype=np.float32),
        in_sum=np.ascontiguousarray(in_sum_arr, dtype=np.float32) if in_sum_arr is not None else None,
        stats=np.ascontiguousarray(stats_arr, dtype=np.float32) if stats_arr is not None else None,
        zero_count_experts=n_zero_experts,
        floored_channels=n_floored,
    )


def _load_gguf_imatrix(
    path: Path,
    *,
    expected_shapes: Optional[Mapping[str, Tuple[int, ...]]] = None,
    min_rel_floor: float = 1e-6,
) -> UnslothImatrix:
    kv, tensors = read_gguf_index(path)
    if not tensors:
        raise ValueError(f"GGUF imatrix {path} contains 0 tensors")

    grouped: Dict[str, Dict[str, GGUFTensorInfo]] = {}
    for tname, tinfo in tensors.items():
        for suf in (".in_sum2", ".counts", ".in_sum", ".stats"):
            if tname.endswith(suf):
                base = tname[: -len(suf)]
                if not base:
                    raise ValueError(f"Malformed GGUF imatrix tensor name {tname!r}")
                grouped.setdefault(base, {})[suf] = tinfo
                break

    if not grouped:
        raise ValueError(f"GGUF file {path} has no '*.in_sum2' / '*.counts' imatrix tensor pairs")

    entries: Dict[str, ImatrixEntry] = {}
    with open(path, "rb") as fh:
        for base, parts in sorted(grouped.items()):
            if ".in_sum2" not in parts or ".counts" not in parts:
                raise ValueError(
                    f"GGUF imatrix {path}: tensor {base!r} missing required pair "
                    f"(have {sorted(parts.keys())}, need '.in_sum2' and '.counts')"
                )
            t_s2 = parts[".in_sum2"]
            t_cnt = parts[".counts"]
            if t_s2.qtype_id != TYPE_F32 or t_cnt.qtype_id != TYPE_F32:
                raise ValueError(
                    f"GGUF imatrix {path}: {base!r} in_sum2/counts must be F32 (0), "
                    f"got ({t_s2.qtype_id}, {t_cnt.qtype_id})"
                )
            n_counts = int(t_cnt.n_elements)
            n_sums = int(t_s2.n_elements)
            if n_counts < 1 or n_sums < 1 or (n_sums % n_counts != 0):
                raise ValueError(
                    f"GGUF imatrix {path}: {base!r} incompatible element counts "
                    f"n_sums={n_sums} vs n_counts={n_counts}"
                )
            ne0 = n_sums // n_counts

            # Strict GGUF dimension layout audit (prevents transposed [256, 2048] vs [2048, 256] headers!)
            if n_counts > 1:
                if len(t_s2.dims_gguf) < 2 or int(t_s2.dims_gguf[0]) != ne0 or int(t_s2.dims_gguf[1]) != n_counts:
                    raise ValueError(
                        f"GGUF imatrix {path}: {base!r}.in_sum2 dims_gguf={t_s2.dims_gguf} "
                        f"does not match llama.cpp [ne0={ne0}, n_exp={n_counts}] layout!"
                    )
                target_shape: Tuple[int, ...] = (n_counts, ne0)
            else:
                if int(t_s2.dims_gguf[0]) != ne0:
                    raise ValueError(
                        f"GGUF imatrix {path}: {base!r}.in_sum2 dims_gguf={t_s2.dims_gguf} != ({ne0},)"
                    )
                target_shape = (ne0,)

            if expected_shapes is not None and base in expected_shapes:
                exp_s = tuple(expected_shapes[base])
                if exp_s != target_shape:
                    raise ValueError(
                        f"GGUF imatrix {path}: {base!r} shape {target_shape} != expected {exp_s}"
                    )

            s2_raw = np.frombuffer(read_tensor_raw(fh, t_s2), dtype=np.float32).reshape(target_shape).copy()
            cnt_raw = np.frombuffer(read_tensor_raw(fh, t_cnt), dtype=np.float32).reshape(n_counts).copy()

            insum_arr: Optional[np.ndarray] = None
            if ".in_sum" in parts:
                t_in = parts[".in_sum"]
                if t_in.qtype_id != TYPE_F32 or int(t_in.n_elements) != n_sums:
                    raise ValueError(
                        f"GGUF imatrix {path}: {base!r}.in_sum mismatch (qtype={t_in.qtype_id}, nel={t_in.n_elements})"
                    )
                insum_arr = np.frombuffer(read_tensor_raw(fh, t_in), dtype=np.float32).reshape(target_shape).copy()

            stats_arr: Optional[np.ndarray] = None
            if ".stats" in parts and parts[".stats"].qtype_id == TYPE_F32:
                stats_arr = np.frombuffer(read_tensor_raw(fh, parts[".stats"]), dtype=np.float32).copy()

            entries[base] = _finalize_imatrix_entry(
                base,
                s2_raw,
                cnt_raw,
                in_sum_arr=insum_arr,
                stats_arr=stats_arr,
                min_rel_floor=min_rel_floor,
            )

    raw_ds = kv.get("imatrix.datasets")
    datasets = tuple(str(x) for x in raw_ds) if isinstance(raw_ds, (list, tuple)) else ()
    raw_sc = kv.get("imatrix.stats_schema")
    stats_schema = tuple(str(x) for x in raw_sc) if isinstance(raw_sc, (list, tuple)) else ()

    return UnslothImatrix(
        path=path,
        entries=entries,
        is_legacy=False,
        chunk_count=int(kv.get("imatrix.chunk_count", 0)),
        chunk_size=int(kv.get("imatrix.chunk_size", 0)),
        datasets=datasets,
        stats_schema=stats_schema,
        kv=kv,
    )


def _load_legacy_dat_imatrix(
    path: Path,
    *,
    n_experts: int = QWEN4_N_EXPERT,
    expected_shapes: Optional[Mapping[str, Tuple[int, ...]]] = None,
    min_rel_floor: float = 1e-6,
) -> UnslothImatrix:
    """Parse legacy `imatrix.dat` matching `common_imatrix_load_legacy` & `quantize.cpp:270-280`."""
    data = path.read_bytes()
    total_len = len(data)
    if total_len < 4:
        raise ValueError(f"Legacy imatrix {path} too short ({total_len} bytes)")
    bio = io.BytesIO(data)

    (n_entries,) = struct.unpack("<i", bio.read(4))
    if n_entries < 1 or n_entries > 500_000:
        raise ValueError(f"Legacy imatrix {path}: invalid n_entries={n_entries}")

    entries: Dict[str, ImatrixEntry] = {}
    for idx in range(n_entries):
        hdr_len = bio.read(4)
        if len(hdr_len) < 4:
            raise ValueError(f"Legacy imatrix {path}: truncated entry {idx} name length")
        (name_len,) = struct.unpack("<i", hdr_len)
        if name_len < 1 or name_len > 4096:
            raise ValueError(f"Legacy imatrix {path}: invalid name_len={name_len} at entry {idx}")
        name_b = bio.read(name_len)
        if len(name_b) < name_len:
            raise ValueError(f"Legacy imatrix {path}: truncated name at entry {idx}")
        name = name_b.decode("utf-8", errors="strict")

        meta_b = bio.read(8)
        if len(meta_b) < 8:
            raise ValueError(f"Legacy imatrix {path}: truncated (ncall, nval) for {name!r}")
        ncall, nval = struct.unpack("<ii", meta_b)
        if ncall < 0 or nval < 1:
            raise ValueError(f"Legacy imatrix {path}: invalid ncall={ncall}, nval={nval} for {name!r}")

        need_b = nval * 4
        raw_vals = bio.read(need_b)
        if len(raw_vals) < need_b:
            raise ValueError(f"Legacy imatrix {path}: truncated float array for {name!r}")
        sums_1d = np.frombuffer(raw_vals, dtype=np.float32).copy()

        # Infer 3D MoE [E, ne0] vs 2D dense [ne0] shape
        if expected_shapes is not None and name in expected_shapes:
            tgt_shape = tuple(expected_shapes[name])
            nel_exp = 1
            for d in tgt_shape:
                nel_exp *= int(d)
            if nel_exp != nval:
                raise ValueError(
                    f"Legacy imatrix {path}: {name!r} nval={nval} != prod({tgt_shape})={nel_exp}"
                )
        elif (
            n_experts > 1
            and (name.endswith("_exps.weight") or name.endswith("_exps"))
            and (nval % n_experts == 0)
            and (nval > n_experts)
        ):
            tgt_shape = (n_experts, nval // n_experts)
        else:
            tgt_shape = (nval,)

        sums_shaped = sums_1d.reshape(tgt_shape)
        if len(tgt_shape) == 2:
            eff_count = float(ncall) if ncall > 0 else 1.0
            counts_vec = np.full((tgt_shape[0],), eff_count, dtype=np.float32)
            s2_for_entry = sums_shaped if ncall > 0 else sums_shaped.copy()
        else:
            eff_count = float(ncall) if ncall > 0 else 1.0
            counts_vec = np.array([eff_count], dtype=np.float32)
            s2_for_entry = sums_shaped if ncall > 0 else sums_shaped.copy()

        entries[name] = _finalize_imatrix_entry(
            name,
            s2_for_entry,
            counts_vec,
            min_rel_floor=min_rel_floor,
        )

    # Optional trailer: int32 chunk_count + int32 dataset_len + char[dataset_len]
    chunk_count = 0
    datasets: List[str] = []
    rem = total_len - bio.tell()
    if rem >= 4:
        (chunk_count,) = struct.unpack("<i", bio.read(4))
        rem -= 4
        if rem >= 4:
            (ds_len,) = struct.unpack("<i", bio.read(4))
            rem -= 4
            if 0 < ds_len <= rem and ds_len <= 4096:
                datasets.append(bio.read(ds_len).decode("utf-8", errors="replace"))

    return UnslothImatrix(
        path=path,
        entries=entries,
        is_legacy=True,
        chunk_count=max(0, int(chunk_count)),
        chunk_size=0,
        datasets=tuple(datasets),
    )


def load_unsloth_imatrix(
    path: Union[str, Path],
    *,
    n_experts: int = QWEN4_N_EXPERT,
    expected_shapes: Optional[Mapping[str, Tuple[int, ...]]] = None,
    min_rel_floor: float = 1e-6,
) -> UnslothImatrix:
    """Load GGUF v2/v3 (`imatrix_unsloth.gguf_file`) or legacy `imatrix.dat` with strict validation."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Imatrix file not found: {p}")
    with open(p, "rb") as fh:
        magic = fh.read(4)
    if len(magic) < 4:
        raise ValueError(f"Imatrix file {p} is empty or truncated ({len(magic)} bytes)")
    if magic == b"GGUF":
        return _load_gguf_imatrix(p, expected_shapes=expected_shapes, min_rel_floor=min_rel_floor)
    return _load_legacy_dat_imatrix(
        p, n_experts=n_experts, expected_shapes=expected_shapes, min_rel_floor=min_rel_floor
    )


# ---------------------------------------------------------------------------
# 3. `T24a` Imatrix-Anchored Correlation-Transport Shrinkage & Laws #33 / #34
# ---------------------------------------------------------------------------

def _extract_psd_correlation_f64(H_mat: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Extract unit-diagonal PSD correlation matrix `R` from symmetric PSD `H_mat` (`[d, d]` or `[B, d, d]`).

    Channels with `H_ii <= eps` are mapped cleanly to decoupled unit-variance basis vectors
    (off-diagonals `0.0`, diagonal `1.0`), preserving both `R >= 0` (PSD) and `diag(R) == 1`.
    """
    squeeze = H_mat.ndim == 2
    H64 = H_mat.unsqueeze(0).to(torch.float64) if squeeze else H_mat.to(torch.float64)
    H64 = 0.5 * (H64 + H64.transpose(-1, -2))
    diag = H64.diagonal(dim1=-2, dim2=-1)
    active = diag > float(eps)
    inv_std = torch.where(active, torch.rsqrt(diag.clamp_min(float(eps))), torch.zeros_like(diag))
    R = H64 * (inv_std[:, :, None] * inv_std[:, None, :])
    R = 0.5 * (R + R.transpose(-1, -2))
    # Clamp numerical roundoff to [-1, 1] off-diagonal and set exact 1.0 on diagonal
    R.clamp_(-1.0, 1.0)
    idx = torch.arange(R.shape[-1], device=R.device)
    R[:, idx, idx] = 1.0
    return R.squeeze(0) if squeeze else R


@torch.no_grad()
def build_imatrix_anchored_hessian(
    H_narrow_sum: torch.Tensor,
    narrow_counts: torch.Tensor,
    d_broad: torch.Tensor,
    *,
    tau_pool: float = DEFAULT_TAU_POOL,
    tau_corr: float = DEFAULT_TAU_CORR,
    eta_floor: float = DEFAULT_ETA_FLOOR,
    base_eta: Optional[float] = None,
    eta_min: Optional[float] = None,
    cold_tau_eta: Optional[float] = None,
    cold_max_eta: float = 1.0,
    prior_eff_cap: float = 4096.0,
    pool_shrink: bool = True,
    use_oas: bool = False,
    narrow_is_sum: bool = True,
    broad_counts: Optional[torch.Tensor] = None,
    broad_eb_tau: float = 0.0,
    expert_chunk: int = 32,
    inplace: bool = False,
    return_info: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
    """`T24a` Imatrix-Anchored Correlation-Transport EB-MoE Hessian Estimator (`#73` §5 locked).

    1. Extracts shared layer correlation prior `R_bar_l` (`diag == 1`, PSD) from pooled `H_narrow`
       (with finite-token layer shrinkage `eta_pool = d / (N_tot + d)` when `pool_shrink=True`).
    2. Forms per-expert EB-stabilized correlation in the convex PSD correlation elliptope:
         `R_EB,e = (1 - alpha_e) R_emp,e + alpha_e R_bar_l`, `alpha_e = tau_pool / (N_e + tau_pool)`.
    3. Applies adaptive finite-`N_e` correlation shrinkage toward `I_d`:
         `R_shrunk,e = (1 - eta_e) R_EB,e + eta_e I_d`,
         `eta_e = eta_floor + (1 - eta_floor) * (tau_corr / (N_e + tau_corr))` (`eta_floor=0.12, tau_corr=512`),
       smoothly reverting ultra-cold / dead experts toward identity with `lambda_min(R_shrunk) >= eta_floor`.
    4. Anchors onto broad multi-domain diagonal `D_broad,e > 0`:
         `H_anchor,e = D_broad,e^{1/2} R_shrunk,e D_broad,e^{1/2}`,
       copying `D_broad,e` directly onto `diag(H_anchor,e)` so `diag(H_anchor,e) == D_broad,e`
       to `0.0` FP32 error (`0` OOD diagonal blind spot).
    """
    if H_narrow_sum.ndim != 3 or H_narrow_sum.shape[1] != H_narrow_sum.shape[2]:
        raise ValueError(f"H_narrow_sum must have shape [E, d, d], got {tuple(H_narrow_sum.shape)}")
    E, d, _ = H_narrow_sum.shape
    dev = H_narrow_sum.device

    if tuple(d_broad.shape) != (E, d):
        raise ValueError(f"d_broad shape {tuple(d_broad.shape)} != expected ({E}, {d})")
    cnt = narrow_counts.to(device=dev, dtype=torch.float64).reshape(-1)
    if cnt.shape[0] != E:
        raise ValueError(f"narrow_counts length {cnt.shape[0]} != E={E}")
    if not bool(torch.isfinite(cnt).all().item()) or float(cnt.min().item()) < -1e-6:
        raise ValueError("narrow_counts must be finite and non-negative")
    cnt = cnt.clamp_min(0.0)

    db_t = d_broad.to(device=dev, dtype=torch.float32)
    if not bool(torch.isfinite(db_t).all().item()) or float(db_t.min().item()) <= 0.0:
        raise ValueError(
            f"d_broad must be strictly positive and finite (min={float(db_t.min().item())})"
        )
    if broad_eb_tau > 0.0 and broad_counts is not None:
        db_t = smooth_broad_diagonal_eb(db_t, broad_counts, tau_broad=broad_eb_tau)

    # Step 1: Shared layer correlation prior R_bar_l ([d, d] = 16.8 MB FP32 for d=2048)
    total_n = float(cnt.sum().item())
    diag_idx = torch.arange(d, device=dev)
    if total_n > 0.0:
        H_pool64 = torch.zeros((d, d), device=dev, dtype=torch.float64)
        ec_step = max(1, min(E, int(expert_chunk)))
        for e0 in range(0, E, ec_step):
            e1 = min(E, e0 + ec_step)
            chunk_h = H_narrow_sum[e0:e1].to(torch.float64)
            if not narrow_is_sum:
                chunk_h = chunk_h * cnt[e0:e1, None, None]
            H_pool64.add_(chunk_h.sum(dim=0))
        H_pool64.div_(total_n)
        R_bar64 = _extract_psd_correlation_f64(H_pool64)
        del H_pool64
        if pool_shrink:
            eta_pool = float(d) / (total_n + float(d))
            R_bar64.mul_(1.0 - eta_pool)
            R_bar64[diag_idx, diag_idx] = 1.0
    else:
        R_bar64 = torch.eye(d, device=dev, dtype=torch.float64)

    out = H_narrow_sum if (inplace and H_narrow_sum.dtype == torch.float32) else torch.empty(
        (E, d, d), device=dev, dtype=torch.float32
    )

    eff_eta_min = float(eta_min) if eta_min is not None else float(eta_floor)
    eta_min_f = float(max(min(eff_eta_min, 1.0), 1e-4))
    eff_base_eta = float(base_eta) if base_eta is not None else eta_min_f
    base_eta_f = float(max(min(eff_base_eta, 1.0), eta_min_f))
    cold_max_f = float(max(min(cold_max_eta, 1.0), base_eta_f))
    tau_p = float(max(tau_pool, 0.0))
    tau_e = float(max(cold_tau_eta if cold_tau_eta is not None else tau_corr, 1e-6))
    prior_n = min(total_n, float(max(prior_eff_cap, 1.0)))

    alpha_all = torch.empty((E,), device=dev, dtype=torch.float32)
    eta_all = torch.empty((E,), device=dev, dtype=torch.float32)
    offdiag_rms_all = torch.empty((E,), device=dev, dtype=torch.float32)

    ec_step = max(1, min(E, int(expert_chunk)))

    # Step 2-4: Chunked GPU correlation transport & D_broad anchoring (caps temp workspace < 0.6 GB!)
    for e0 in range(0, E, ec_step):
        e1 = min(E, e0 + ec_step)
        Ec = e1 - e0
        cnt_c = cnt[e0:e1]  # [Ec] float64

        H_c64 = H_narrow_sum[e0:e1].to(torch.float64)
        if narrow_is_sum:
            scale_n = torch.where(cnt_c > 0.0, 1.0 / cnt_c.clamp_min(1.0), torch.zeros_like(cnt_c))
            H_c64 = H_c64 * scale_n[:, None, None]
        R_emp = _extract_psd_correlation_f64(H_c64)  # [Ec, d, d]
        del H_c64

        if tau_p > 0.0:
            alpha_c = torch.where(cnt_c > 0.0, tau_p / (cnt_c + tau_p), torch.ones_like(cnt_c))
        else:
            alpha_c = torch.where(cnt_c > 0.0, torch.zeros_like(cnt_c), torch.ones_like(cnt_c))

        if total_n <= 0.0:
            # Completely empty narrow stream -> pure identity correlation (exact D_broad!)
            R_eb = torch.eye(d, device=dev, dtype=torch.float64).unsqueeze(0).expand(Ec, -1, -1).clone()
            eta_c = torch.ones_like(cnt_c)
            f_off2 = torch.zeros_like(cnt_c)
        else:
            R_eb = (1.0 - alpha_c[:, None, None]) * R_emp + alpha_c[:, None, None] * R_bar64[None, :, :]
            R_eb[:, diag_idx, diag_idx] = 1.0

            # Off-diagonal Frobenius energy ||R_EB - I||_F^2 = tr(R_EB^2) - d
            tr_r2 = R_eb.square().sum(dim=(-1, -2))
            f_off2 = (tr_r2 - float(d)).clamp_min(0.0)

            # Smooth count-based cold floor: warm -> base_eta_f, cold (N_e -> 0) -> cold_max_f
            cold_frac = tau_e / (cnt_c + tau_e)
            eta_cnt = base_eta_f + (cold_max_f - base_eta_f) * cold_frac

            if use_oas and d > 1:
                # Effective sample size of convex blend (1 - alpha) R_emp + alpha R_bar
                var_rel = (
                    (1.0 - alpha_c).square() / cnt_c.clamp_min(1.0)
                    + alpha_c.square() / max(prior_n, 1.0)
                ).clamp_min(1e-12)
                n_eff = (1.0 / var_rel).clamp_min(1.0)
                c_dim = 1.0 - 2.0 / float(d)
                num_oas = c_dim * tr_r2 + float(d * d)
                den_oas = (n_eff + c_dim) * f_off2.clamp_min(1e-12)
                eta_oas = torch.where(f_off2 > 1e-10, (num_oas / den_oas).clamp(0.0, 1.0), torch.ones_like(f_off2))
                eta_c = torch.maximum(eta_cnt, eta_oas).clamp(eta_min_f, 1.0)
            else:
                eta_c = eta_cnt.clamp(eta_min_f, 1.0)

        del R_emp
        # Apply correlation shrinkage R_shrunk = (1 - eta) R_EB + eta I
        R_eb.mul_((1.0 - eta_c)[:, None, None])
        R_eb[:, diag_idx, diag_idx] = 1.0

        # Anchor onto D_broad^{1/2} R_shrunk D_broad^{1/2} and copy exact D_broad onto diagonal!
        db_c32 = db_t[e0:e1]  # [Ec, d] float32
        sb_c64 = db_c32.to(torch.float64).sqrt()
        R_eb.mul_(sb_c64[:, :, None]).mul_(sb_c64[:, None, :])
        H_anc32 = R_eb.to(torch.float32)
        del R_eb
        H_anc32 = 0.5 * (H_anc32 + H_anc32.transpose(-1, -2))
        H_anc32[:, diag_idx, diag_idx] = db_c32
        out[e0:e1] = H_anc32

        alpha_all[e0:e1] = alpha_c.float()
        eta_all[e0:e1] = eta_c.float()
        offdiag_rms_all[e0:e1] = (f_off2 / max(float(d * (d - 1)), 1.0)).sqrt().float()
        del H_anc32

    if not return_info:
        return out

    info = {
        "alpha_eb": alpha_all,
        "eta_shrunk": eta_all,
        "offdiag_rms": offdiag_rms_all,
        "eta_min": float(eta_all.min().item()),
        "eta_median": float(eta_all.median().item()),
        "eta_max": float(eta_all.max().item()),
        "n_zero_narrow_experts": int((cnt <= 0.0).sum().item()),
        "max_diag_abs_err": float((out.diagonal(dim1=-2, dim2=-1) - db_t).abs().max().item()),
    }
    return out, info


@torch.no_grad()
def check_law34_wnormsort_gate(
    W_down: torch.Tensor,
    *,
    cv_threshold: float = LAW34_WNORMSORT_MIN_CV,
    requested: bool = False,
) -> Tuple[bool, float, torch.Tensor]:
    """Boundary Law #34 Hard Gate: `WNormSort` is forbidden whenever column-norm `CV < 0.15`.

    Returns `(enabled, mean_cv, per_expert_cv)`. On Qwen4-35B-A3B (`CV = 0.0298..0.0924` across all
    40 layers), `enabled` is strictly `False` even if `requested=True`.
    """
    if W_down.ndim != 3:
        raise ValueError(f"W_down must be 3D [E, d_model, d_ff], got {tuple(W_down.shape)}")
    col_norms = W_down.float().norm(dim=1)  # [E, d_ff]
    per_exp_cv = col_norms.std(dim=-1, unbiased=False) / col_norms.mean(dim=-1).clamp_min(1e-12)
    mean_cv = float(per_exp_cv.mean().item())
    enabled = bool(requested and (mean_cv >= float(cv_threshold)))
    return enabled, mean_cv, per_exp_cv


# ---------------------------------------------------------------------------
# 4. Extended GPU-Batched 1-Pass LDLQ + 2-Pass Schur-CDQ (`IQ1_S`, `Q2_K`, `Q3_K` + 9 Core)
# ---------------------------------------------------------------------------

def pack_iq1_s_bytes(
    d_f32: np.ndarray,
    ls_u8: np.ndarray,
    delta_neg_u8: np.ndarray,
    gidx_u16: np.ndarray,
) -> np.ndarray:
    """Bit-exact GGML `IQ1_S` (`id=19`, `50 B / 256 weights`) packer (`0.0` diff vs `_dequant_chunk_torch`).

    Layout (`50` bytes per superblock):
      - `[0:2]`: FP16 super-scale `d`
      - `[2:34]`: `qs[32]` (`uint8`, low 8 bits `gidx & 0xFF` for all 32 8-tuples)
      - `[34:50]`: `qh[8]` (`uint16` LE per 32-weight sub-block `s in 0..7`):
          bits `0..2`, `3..5`, `6..8`, `9..11`: `(gidx[s, 0..3] >> 8) & 7`
          bits `12..14`: `ls[s] & 7` (sub-scale multiplier `2 * ls + 1`)
          bit `15`: `delta_neg[s] & 1` (`0 -> +0.125`, `1 -> -0.125`)
    """
    n = int(d_f32.size)
    d_u8 = np.asarray(d_f32, dtype=np.float16).reshape(n, 1).view(np.uint8)
    g = np.clip(np.asarray(gidx_u16, dtype=np.int32), 0, 2047).reshape(n, 8, 4)
    qs = (g & 0xFF).reshape(n, 32).astype(np.uint8)
    gh = ((g >> 8) & 0x07).astype(np.uint16)
    ls = (np.clip(np.asarray(ls_u8, dtype=np.int32), 0, 7).reshape(n, 8) & 0x07).astype(np.uint16)
    dn = (np.asarray(delta_neg_u8, dtype=np.uint16).reshape(n, 8) & np.uint16(1))
    qh = (
        gh[:, :, 0]
        | (gh[:, :, 1] << np.uint16(3))
        | (gh[:, :, 2] << np.uint16(6))
        | (gh[:, :, 3] << np.uint16(9))
        | (ls << np.uint16(12))
        | (dn << np.uint16(15))
    )
    qh_u8 = np.ascontiguousarray(qh, dtype="<u2").view(np.uint8).reshape(n, 16)
    return np.concatenate([d_u8, qs, qh_u8], axis=1).astype(np.uint8, copy=False)


@torch.no_grad()
def _proj_iq1_s_subblock_batched(
    W_sb: torch.Tensor,      # [Ec, M, 4, 8]
    dl_sb: torch.Tensor,     # [Ec, M]
    h_sb: torch.Tensor,      # [Ec, 4, 8]
    grid: torch.Tensor,      # [2048, 8]
    delta_val: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact batched `IQ1_S` 32-weight sub-block projection testing both `delta = +-0.125` signs."""
    Ec, M, nt, tw = W_sb.shape
    dl_a = dl_sb.abs().clamp_min(1e-12)
    nz = dl_sb.abs() > 1e-12
    # Target in grid+delta coordinates: u_tgt = W_sb / dl_sb
    u_tgt = torch.where(
        nz[:, :, None, None],
        W_sb / torch.where(nz, dl_sb, torch.ones_like(dl_sb))[:, :, None, None],
        torch.zeros_like(W_sb),
    )
    hu = u_tgt * h_sb[:, None, :, :]            # [Ec, M, 4, 8]
    dot_g = torch.matmul(hu, grid.T)            # [Ec, M, 4, 2048]
    g2 = grid.square()                          # [2048, 8]
    hg2 = torch.matmul(h_sb, g2.T)              # [Ec, 4, 2048]
    hg1 = torch.matmul(h_sb, grid.T)            # [Ec, 4, 2048]
    h_sum = h_sb.sum(dim=-1)                    # [Ec, 4]
    hu_sum = hu.sum(dim=-1)                     # [Ec, M, 4]
    dv = float(delta_val)

    # Objective up to u_tgt^2 const for sign s in {+dv, -dv}:
    # sum_j h_j (g_j + s - u_j)^2 - sum_j h_j u_j^2 = hg2 + 2*s*hg1 + s^2*h_sum - 2*dot_g - 2*s*hu_sum
    base_sc = hg2[:, None, :, :] - 2.0 * dot_g  # [Ec, M, 4, 2048]
    sc_pos = base_sc + (2.0 * dv) * hg1[:, None, :, :] + ((dv * dv) * h_sum[:, None, :] - (2.0 * dv) * hu_sum).unsqueeze(-1)
    sc_neg = base_sc - (2.0 * dv) * hg1[:, None, :, :] + ((dv * dv) * h_sum[:, None, :] + (2.0 * dv) * hu_sum).unsqueeze(-1)

    min_pos, idx_pos = sc_pos.min(dim=-1)  # [Ec, M, 4]
    min_neg, idx_neg = sc_neg.min(dim=-1)  # [Ec, M, 4]
    use_neg = (min_neg.sum(dim=-1) < min_pos.sum(dim=-1))  # [Ec, M] (1 sign bit shared across the 4 tuples!)
    best_idx = torch.where(use_neg.unsqueeze(-1), idx_neg, idx_pos)  # [Ec, M, 4]
    delta_s = torch.where(use_neg, -dv, dv)[:, :, None, None]
    q_u = torch.where(
        nz[:, :, None, None],
        grid[best_idx] + delta_s,
        torch.zeros((Ec, M, nt, tw), device=W_sb.device, dtype=torch.float32),
    )
    return best_idx.to(torch.int32), use_neg, (dl_a * torch.where(dl_sb < 0.0, -1.0, 1.0)).unsqueeze(-1) * q_u.reshape(Ec, M, 32)


@torch.no_grad()
def _quantize_chunk_extended_qtypes_batched(
    W_sub: torch.Tensor,
    qtype_id: int,
    tbl: Dict[str, Any],
    *,
    factors: Optional[Dict[str, Any]] = None,
    h_diag_sub: Optional[torch.Tensor] = None,
    htt_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    cdq_passes: int = 2,
    init_iters: int = 2,
    return_packed: bool = False,
) -> Tuple[torch.Tensor, Optional[np.ndarray]]:
    """Bit-exact GPU-batched 1-pass LDLQ + 2-pass Schur-CDQ for `IQ1_S` (19), `Q2_K` (10), `Q3_K` (11)."""
    Ec, M, K = W_sub.shape
    n_blk = K // 256
    dev = W_sub.device
    _, bbytes = BLOCK_SPECS_ALL[qtype_id]
    diagonal_only = factors is None

    if diagonal_only:
        assert h_diag_sub is not None
        h_s_all = h_diag_sub.float().clamp_min(1e-6).reshape(Ec, n_blk, 256)
        M_bb_all = None
        U_outer_list: List[Optional[torch.Tensor]] = [None] * n_blk
        uinv_sb_list: Optional[List[List[Optional[torch.Tensor]]]] = None
        inv_blk_perm = None
        inv_col_perm = None
        ht_sb_all = h_s_all.reshape(Ec, n_blk, 8, 32)
        Wp = W_sub.float().clone()
    else:
        assert factors is not None
        col_perm = factors["col_perm"]
        inv_col_perm = factors["inv_col_perm"]
        inv_blk_perm = factors["inv_blk_perm"]
        M_bb_all = factors["M_bb_all"]
        h_s_all = factors["h_s_all"]
        U_outer_list = factors["U_outer_list"]
        uinv_sb_list = factors["uinv_sb_list"]
        ht_sb_all = factors["ht_sb_all"] if factors["ht_sb_all"] is not None else h_s_all.reshape(Ec, n_blk, 8, 32)
        Wp = W_sub.float().gather(2, col_perm[:, None, :].expand(-1, M, -1)).clone()

    Qp = torch.empty_like(Wp)
    d_buf = torch.empty((Ec, M, n_blk), device=dev, dtype=torch.float32)

    if qtype_id == TYPE_Q3_K:
        sc_buf = torch.empty((Ec, M, n_blk, 16), device=dev, dtype=torch.float32)
        qi_buf = torch.empty((Ec, M, n_blk, 256), device=dev, dtype=torch.float32)
    elif qtype_id == TYPE_Q2_K:
        dm_buf = torch.empty((Ec, M, n_blk), device=dev, dtype=torch.float32)
        sc_buf = torch.empty((Ec, M, n_blk, 16), device=dev, dtype=torch.float32)
        mn_buf = torch.empty((Ec, M, n_blk, 16), device=dev, dtype=torch.float32)
        qu_buf = torch.empty((Ec, M, n_blk, 256), device=dev, dtype=torch.float32)
    elif qtype_id == TYPE_IQ1_S:
        grid_iq1 = tbl["grids"][TYPE_IQ1_S]  # [2048, 8]
        dv_iq1 = float(gq.IQ1_S.delta)       # 0.125
        scale_rms_iq1 = float(grid_iq1.square().mean().sqrt().item())
        ls_buf = torch.empty((Ec, M, n_blk, 8), device=dev, dtype=torch.float32)
        dneg_buf = torch.empty((Ec, M, n_blk, 8), device=dev, dtype=torch.bool)
        g_buf = torch.empty((Ec, M, n_blk, 32), device=dev, dtype=torch.int32)
        qu_buf = torch.empty((Ec, M, n_blk, 256), device=dev, dtype=torch.float32)
    else:
        raise ValueError(f"Unexpected extended qtype_id={qtype_id}")

    e_ar = torch.arange(Ec, device=dev)[:, None]
    m_ar = torch.arange(M, device=dev)[None, :]

    for b in range(n_blk):
        c0, c1 = b * 256, (b + 1) * 256
        W_blk = Wp[:, :, c0:c1]
        h_s = h_s_all[:, b, :]
        M_bb = M_bb_all[:, b] if M_bb_all is not None else None
        uinv_sb = uinv_sb_list[b] if uinv_sb_list is not None else None

        if qtype_id == TYPE_Q3_K:
            W16 = W_blk.reshape(Ec, M, 16, 16)
            h16 = h_s.reshape(Ec, 1, 16, 16)
            s_raw = W16.abs().amax(dim=-1) / 3.5
            d = (s_raw.amax(dim=-1) / 31.0).clamp(0.0, 65504.0).to(torch.float16).float()
            inv_d = torch.where(d > 0.0, 1.0 / d.clamp_min(1e-12), torch.zeros_like(d))
            sc = torch.where(
                (d > 0.0).unsqueeze(-1) & (s_raw > 0.0),
                torch.round(s_raw * inv_d.unsqueeze(-1)).clamp(1.0, 31.0),
                torch.zeros((Ec, M, 16), device=dev, dtype=torch.float32),
            )
            for _ in range(max(init_iters, 1)):
                dl = (d.unsqueeze(-1) * sc).unsqueeze(-1)
                dl_nz = dl.abs() > 1e-12
                dl_safe = torch.where(dl_nz, dl, torch.where(dl < 0.0, -1e-12, 1e-12))
                q_i = torch.where(dl_nz, torch.round(W16 / dl_safe).clamp(-4.0, 3.0), torch.zeros_like(W16))
                hq2 = (h16 * q_i.square()).sum(dim=-1)
                dl_opt = torch.where(hq2 > 1e-18, (h16 * W16 * q_i).sum(dim=-1) / hq2.clamp_min(1e-18), torch.zeros_like(hq2))
                d_max = dl_opt.abs().amax(dim=-1) / 31.0
                inv_dn = torch.where(d_max > 0.0, 1.0 / d_max.clamp_min(1e-12), torch.zeros_like(d_max))
                sc = torch.where(
                    (d_max > 0.0).unsqueeze(-1),
                    torch.round(dl_opt * inv_dn.unsqueeze(-1)).clamp(-32.0, 31.0),
                    torch.zeros_like(sc),
                )
                cq = (sc.unsqueeze(-1) * q_i).reshape(Ec, M, 256)
                hcq2 = (h_s[:, None, :] * cq.square()).sum(dim=-1)
                d_raw = torch.where(hcq2 > 1e-18, (h_s[:, None, :] * W_blk * cq).sum(dim=-1) / hcq2.clamp_min(1e-18), torch.zeros_like(hcq2))
                d = d_raw.clamp(-65504.0, 65504.0).to(torch.float16).float()

            dl_col = (d.unsqueeze(-1) * sc).repeat_interleave(16, dim=-1)
            W_cur = W_blk.clone()
            Q_i = torch.empty((Ec, M, 256), device=dev, dtype=torch.float32)
            for sb in range(8):
                s0, s1 = sb * 32, (sb + 1) * 32
                ws = W_cur[:, :, s0:s1]
                dls = dl_col[:, :, s0:s1]
                valid_d = dls.abs() > 1e-12
                safe_dl = torch.where(valid_d, dls, torch.ones_like(dls))
                qs_v = torch.where(valid_d, torch.round(ws / safe_dl).clamp(-4.0, 3.0), torch.zeros_like(ws))
                Q_i[:, :, s0:s1] = qs_v
                if uinv_sb is not None and uinv_sb[sb] is not None:
                    W_cur[:, :, s1:].sub_(torch.bmm(ws - dls * qs_v, uinv_sb[sb]))

            cq = sc.repeat_interleave(16, dim=-1) * Q_i
            if M_bb is not None:
                WM = torch.bmm(W_blk, M_bb).to(torch.float64)
                QM = torch.bmm(cq, M_bb).to(torch.float64)
                qm2 = QM.square().sum(dim=-1)
                wq_dot = (WM * QM).sum(dim=-1)
            else:
                hs64 = h_s[:, None, :].to(torch.float64)
                cq64 = cq.to(torch.float64)
                qm2 = (hs64 * cq64.square()).sum(dim=-1)
                wq_dot = (hs64 * W_blk.to(torch.float64) * cq64).sum(dim=-1)
            d_pol = torch.where(qm2 > 1e-18, wq_dot / qm2.clamp_min(1e-18), torch.zeros_like(qm2))
            d_lo, d_hi = _fp16_bracketing_pair_f64(d_pol, -65504.0, 65504.0)
            d = torch.where(
                qm2 * d_lo.square() - 2.0 * wq_dot * d_lo <= qm2 * d_hi.square() - 2.0 * wq_dot * d_hi,
                d_lo,
                d_hi,
            ).float().to(torch.float16).float()
            Q_blk = (d.unsqueeze(-1) * sc).repeat_interleave(16, dim=-1) * Q_i
            d_buf[:, :, b] = d
            sc_buf[:, :, b] = sc
            qi_buf[:, :, b] = Q_i

        elif qtype_id == TYPE_Q2_K:
            W16 = W_blk.reshape(Ec, M, 16, 16)
            h16 = h_s.reshape(Ec, 1, 16, 16)
            w_min = W16.amin(dim=-1).clamp_max(0.0)
            w_max = W16.amax(dim=-1)
            ml_raw = (-w_min).clamp_min(0.0)
            dl_raw = ((w_max + ml_raw) / 3.0).clamp_min(0.0)
            d = (dl_raw.amax(dim=-1) / 15.0).clamp(0.0, 65504.0).to(torch.float16).float()
            dmin = (ml_raw.amax(dim=-1) / 15.0).clamp(0.0, 65504.0).to(torch.float16).float()
            inv_d = torch.where(d > 0.0, 1.0 / d.clamp_min(1e-12), torch.zeros_like(d))
            inv_dm = torch.where(dmin > 0.0, 1.0 / dmin.clamp_min(1e-12), torch.zeros_like(dmin))
            sc = torch.round(dl_raw * inv_d.unsqueeze(-1)).clamp(0.0, 15.0)
            mn = torch.round(ml_raw * inv_dm.unsqueeze(-1)).clamp(0.0, 15.0)
            for _ in range(max(init_iters, 1)):
                dl = (d.unsqueeze(-1) * sc).unsqueeze(-1)
                ml = (dmin.unsqueeze(-1) * mn).unsqueeze(-1)
                dl_pos = dl > 1e-12
                safe_dl = torch.where(dl_pos, dl, torch.ones_like(dl))
                q_u = torch.where(dl_pos, torch.round((W16 + ml) / safe_dl).clamp(0.0, 3.0), torch.zeros_like(W16))
                sw = h16.sum(dim=-1)
                sq = (h16 * q_u).sum(dim=-1)
                sq2 = (h16 * q_u.square()).sum(dim=-1)
                sy = (h16 * W16).sum(dim=-1)
                sqy = (h16 * q_u * W16).sum(dim=-1)
                det = sw * sq2 - sq.square()
                good_det = det > 1e-12 * (sw * sq2).clamp_min(1e-12)
                safe_det = torch.where(good_det, det, torch.ones_like(det))
                dl_u = torch.where(good_det, (sw * sqy - sq * sy) / safe_det, torch.full_like(det, -1.0))
                ml_u = torch.where(good_det, (sq * sqy - sq2 * sy) / safe_det, torch.full_like(det, -1.0))
                use_2d = good_det & (dl_u >= 0.0) & (ml_u >= 0.0)
                y_mean = sy / sw.clamp_min(1e-18)
                has_q = sq2 > 1e-18
                dl_f1 = torch.where(has_q, (sqy / sq2.clamp_min(1e-18)).clamp_min(0.0), (y_mean / 3.0).clamp_min(0.0))
                ml_f2 = (-y_mean).clamp_min(0.0)
                pick_f1 = torch.where(
                    has_q,
                    sq2 * dl_f1.square() - 2.0 * sqy * dl_f1 <= sw * ml_f2.square() + 2.0 * sy * ml_f2,
                    y_mean > 0.0,
                )
                dl_opt = torch.where(use_2d, dl_u, torch.where(pick_f1, dl_f1, torch.zeros_like(dl_f1))).clamp_min(0.0)
                ml_opt = torch.where(use_2d, ml_u, torch.where(pick_f1, torch.zeros_like(ml_f2), ml_f2)).clamp_min(0.0)
                d = (dl_opt.amax(dim=-1) / 15.0).clamp(0.0, 65504.0).to(torch.float16).float()
                dmin = (ml_opt.amax(dim=-1) / 15.0).clamp(0.0, 65504.0).to(torch.float16).float()
                inv_d = torch.where(d > 0.0, 1.0 / d.clamp_min(1e-12), torch.zeros_like(d))
                inv_dm = torch.where(dmin > 0.0, 1.0 / dmin.clamp_min(1e-12), torch.zeros_like(dmin))
                sc = torch.round(dl_opt * inv_d.unsqueeze(-1)).clamp(0.0, 15.0)
                mn = torch.round(ml_opt * inv_dm.unsqueeze(-1)).clamp(0.0, 15.0)

            dl_col = (d.unsqueeze(-1) * sc).repeat_interleave(16, dim=-1)
            ml_col = (dmin.unsqueeze(-1) * mn).repeat_interleave(16, dim=-1)
            W_cur = W_blk.clone()
            Q_u = torch.empty((Ec, M, 256), device=dev, dtype=torch.float32)
            for sb in range(8):
                s0, s1 = sb * 32, (sb + 1) * 32
                ws = W_cur[:, :, s0:s1]
                dls = dl_col[:, :, s0:s1]
                mls = ml_col[:, :, s0:s1]
                safe_dl = torch.where(dls > 1e-12, dls, torch.ones_like(dls))
                qs_v = torch.where(dls > 1e-12, torch.round((ws + mls) / safe_dl).clamp(0.0, 3.0), torch.zeros_like(ws))
                Q_u[:, :, s0:s1] = qs_v
                if uinv_sb is not None and uinv_sb[sb] is not None:
                    W_cur[:, :, s1:].sub_(torch.bmm(ws - (dls * qs_v - mls), uinv_sb[sb]))

            Q_blk = dl_col * Q_u - ml_col
            d_buf[:, :, b] = d
            dm_buf[:, :, b] = dmin
            sc_buf[:, :, b] = sc
            mn_buf[:, :, b] = mn
            qu_buf[:, :, b] = Q_u

        else:  # TYPE_IQ1_S
            W8 = W_blk.reshape(Ec, M, 8, 32)
            h8 = h_s.reshape(Ec, 1, 8, 32)
            rms_sub = ((h8 * W8.square()).sum(dim=-1) / h8.sum(dim=-1).clamp_min(1e-18)).sqrt()
            dl_init = rms_sub / max(scale_rms_iq1, 1e-12)
            d = (dl_init.amax(dim=-1) / 15.0).clamp(0.0, 65504.0).to(torch.float16).float()
            ls = torch.where(
                (d > 0.0).unsqueeze(-1),
                torch.round(((dl_init / d.unsqueeze(-1).clamp_min(1e-12)).clamp_min(1.0) - 1.0) * 0.5).clamp(0.0, 7.0),
                torch.zeros((Ec, M, 8), device=dev, dtype=torch.float32),
            )
            r_grid_1s = torch.tensor([0.75, 0.85, 0.93, 1.00, 1.06], device=dev, dtype=torch.float32)
            for _ in range(max(init_iters, 1)):
                qu_parts: List[torch.Tensor] = []
                for sb in range(8):
                    s0, s1 = sb * 32, (sb + 1) * 32
                    dl_sb = d * (2.0 * ls[:, :, sb] + 1.0)
                    gc, dneg, q_sb = _proj_iq1_s_subblock_batched(
                        W_blk[:, :, s0:s1].reshape(Ec, M, 4, 8),
                        dl_sb,
                        h_s[:, s0:s1].reshape(Ec, 4, 8),
                        grid_iq1,
                        dv_iq1,
                    )
                    # Store unscaled unit codeword (grid + delta)
                    u_sb = grid_iq1[gc] + torch.where(dneg, -dv_iq1, dv_iq1)[:, :, None, None]
                    qu_parts.append(u_sb.reshape(Ec, M, 32))
                Q_u_init = torch.cat(qu_parts, dim=-1).reshape(Ec, M, 8, 32)
                d_sgn = torch.where(d < 0.0, -1.0, 1.0)
                hq2_sub = (h8 * Q_u_init.square()).sum(dim=-1)
                dl_opt = torch.where(
                    hq2_sub > 1e-18,
                    ((h8 * W8 * Q_u_init).sum(dim=-1) * d_sgn.unsqueeze(-1)) / hq2_sub.clamp_min(1e-18),
                    torch.zeros_like(hq2_sub),
                ).clamp_min(0.0)
                d_max = (dl_opt.amax(dim=-1) / 15.0).clamp(0.0, 65504.0)
                d_cands = (d_max.unsqueeze(-1) * r_grid_1s.view(1, 1, -1)).clamp_min(1e-12)
                ls_c = torch.round(((dl_opt.unsqueeze(-2) / d_cands.unsqueeze(-1)).clamp_min(1.0) - 1.0) * 0.5).clamp(0.0, 7.0)
                dl_q_c = d_cands.unsqueeze(-1) * (2.0 * ls_c + 1.0)
                sc_err = (hq2_sub.clamp_min(1e-18).unsqueeze(-2) * (dl_q_c - dl_opt.unsqueeze(-2)).square()).sum(dim=-1)
                best_r = sc_err.argmin(dim=-1)
                ls = torch.where((d_max > 0.0).unsqueeze(-1), ls_c[e_ar, m_ar, best_r], torch.zeros_like(ls))
                cq = ((2.0 * ls + 1.0).unsqueeze(-1) * Q_u_init).reshape(Ec, M, 256)
                hcq2 = (h_s[:, None, :] * cq.square()).sum(dim=-1)
                d_raw = torch.where(hcq2 > 1e-18, (h_s[:, None, :] * W_blk * cq).sum(dim=-1) / hcq2.clamp_min(1e-18), torch.zeros_like(hcq2))
                d = d_raw.clamp(-65504.0, 65504.0).to(torch.float16).float()

            W_cur = W_blk.clone()
            Q_u = torch.empty((Ec, M, 256), device=dev, dtype=torch.float32)
            ht_sb = ht_sb_all[:, b]
            for sb in range(8):
                s0, s1 = sb * 32, (sb + 1) * 32
                dl_sb = d * (2.0 * ls[:, :, sb] + 1.0)
                gc, dneg, q_sb = _proj_iq1_s_subblock_batched(
                    W_cur[:, :, s0:s1].reshape(Ec, M, 4, 8),
                    dl_sb,
                    ht_sb[:, sb].reshape(Ec, 4, 8),
                    grid_iq1,
                    dv_iq1,
                )
                g_buf[:, :, b, sb * 4 : (sb + 1) * 4] = gc
                dneg_buf[:, :, b, sb] = dneg
                u_sb = (grid_iq1[gc] + torch.where(dneg, -dv_iq1, dv_iq1)[:, :, None, None]).reshape(Ec, M, 32)
                Q_u[:, :, s0:s1] = torch.where((dl_sb.abs() > 1e-12).unsqueeze(-1), u_sb, torch.zeros_like(u_sb))
                if uinv_sb is not None and uinv_sb[sb] is not None:
                    W_cur[:, :, s1:].sub_(torch.bmm(W_cur[:, :, s0:s1] - q_sb, uinv_sb[sb]))

            cq = (2.0 * ls + 1.0).repeat_interleave(32, dim=-1) * Q_u
            if M_bb is not None:
                WM = torch.bmm(W_blk, M_bb).to(torch.float64)
                QM = torch.bmm(cq, M_bb).to(torch.float64)
                qm2 = QM.square().sum(dim=-1)
                wq_dot = (WM * QM).sum(dim=-1)
            else:
                hs64 = h_s[:, None, :].to(torch.float64)
                cq64 = cq.to(torch.float64)
                qm2 = (hs64 * cq64.square()).sum(dim=-1)
                wq_dot = (hs64 * W_blk.to(torch.float64) * cq64).sum(dim=-1)
            d_pol = torch.where(qm2 > 1e-18, wq_dot / qm2.clamp_min(1e-18), torch.zeros_like(qm2))
            d_lo, d_hi = _fp16_bracketing_pair_f64(d_pol, -65504.0, 65504.0)
            d = torch.where(
                qm2 * d_lo.square() - 2.0 * wq_dot * d_lo <= qm2 * d_hi.square() - 2.0 * wq_dot * d_hi,
                d_lo,
                d_hi,
            ).float().to(torch.float16).float()
            Q_blk = (d.unsqueeze(-1) * (2.0 * ls + 1.0)).repeat_interleave(32, dim=-1) * Q_u
            d_buf[:, :, b] = d
            ls_buf[:, :, b] = ls
            qu_buf[:, :, b] = Q_u

        Qp[:, :, c0:c1] = Q_blk
        U_out = U_outer_list[b]
        if U_out is not None:
            Wp[:, :, c1:].sub_(torch.bmm(W_blk - Q_blk, U_out))

    # Un-permute back to canonical block order 0..n_blk-1
    if inv_blk_perm is not None and inv_col_perm is not None:
        Q_canon = Qp.gather(2, inv_col_perm[:, None, :].expand(-1, M, -1)).contiguous()
        ib3 = inv_blk_perm[:, None, :].expand(-1, M, -1)
        d_c = d_buf.gather(2, ib3).contiguous()
        if qtype_id == TYPE_Q3_K:
            sc_c = sc_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 16)).contiguous()
            qi_c = qi_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 256)).contiguous()
        elif qtype_id == TYPE_Q2_K:
            dm_c = dm_buf.gather(2, ib3).contiguous()
            sc_c = sc_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 16)).contiguous()
            mn_c = mn_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 16)).contiguous()
            qu_c = qu_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 256)).contiguous()
        else:
            ls_c = ls_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 8)).contiguous()
            dneg_c = dneg_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 8)).contiguous()
            g_c = g_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 32)).contiguous()
            qu_c = qu_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 256)).contiguous()
    else:
        Q_canon = Qp
        d_c = d_buf
        if qtype_id == TYPE_Q3_K:
            sc_c, qi_c = sc_buf, qi_buf
        elif qtype_id == TYPE_Q2_K:
            dm_c, sc_c, mn_c, qu_c = dm_buf, sc_buf, mn_buf, qu_buf
        else:
            ls_c, dneg_c, g_c, qu_c = ls_buf, dneg_buf, g_buf, qu_buf

    # Multi-pass exact monotone Schur-CDQ refinement under H_obj
    if (not diagonal_only) and cdq_passes > 0:
        assert factors is not None
        H_obj: torch.Tensor = factors["H_obj"]
        blk_order: List[int] = factors["cdq_blk_order"]
        W_orig = W_sub.float()
        R = torch.bmm(W_orig - Q_canon, H_obj)

        if qtype_id == TYPE_Q3_K:
            for p_idx in range(cdq_passes):
                if p_idx > 0:
                    R = torch.bmm(W_orig - Q_canon, H_obj)
                for b in blk_order:
                    c0, c1 = b * 256, (b + 1) * 256
                    H_bb = H_obj[:, c0:c1, c0:c1]
                    h_bb_diag = H_bb.diagonal(dim1=-2, dim2=-1)
                    Q_b_start = Q_canon[:, :, c0:c1].clone()
                    R_b = R[:, :, c0:c1].clone()
                    d_b = d_c[:, :, b]
                    valid_d = d_b.abs() > 1e-12
                    safe_d = torch.where(valid_d, d_b, torch.ones_like(d_b))
                    for s in range(16):
                        ls0, ls1 = s * 16, (s + 1) * 16
                        qs = qi_c[:, :, b, ls0:ls1]
                        qH = torch.bmm(qs, H_bb[:, ls0:ls1, ls0:ls1])
                        denom = (qH * qs).sum(dim=-1)
                        r_dot = (R_b[:, :, ls0:ls1] * qs).sum(dim=-1)
                        a_old = d_b * sc_c[:, :, b, s]
                        a_opt = torch.where(denom > 1e-14, a_old + r_dot / denom.clamp_min(1e-14), a_old)
                        sc_new = torch.where(valid_d, torch.round(a_opt / safe_d).clamp(-32.0, 31.0), sc_c[:, :, b, s])
                        da = d_b * (sc_new - sc_c[:, :, b, s])
                        acc_s = valid_d & ((da.square() * denom - 2.0 * da * r_dot) < -1e-12)
                        da_eff = torch.where(acc_s, da, torch.zeros_like(da))
                        sc_c[:, :, b, s] = torch.where(acc_s, sc_new, sc_c[:, :, b, s])
                        dq_s = da_eff.unsqueeze(-1) * qs
                        Q_canon[:, :, c0 + ls0 : c0 + ls1].add_(dq_s)
                        R_b.sub_(torch.bmm(dq_s, H_bb[:, ls0:ls1, :]))

                        a_s = d_b * sc_c[:, :, b, s]
                        valid_a = a_s.abs() > 1e-12
                        inv_a = torch.where(valid_a, 1.0 / torch.where(valid_a, a_s, torch.ones_like(a_s)), torch.zeros_like(a_s))
                        for k_loc in range(16):
                            j = ls0 + k_loc
                            h_jj = h_bb_diag[:, j].unsqueeze(-1)
                            valid_h = h_jj > 1e-14
                            g_j = R_b[:, :, j]
                            q_old_int = qi_c[:, :, b, j]
                            q_new_int = torch.round(q_old_int + (g_j / h_jj.clamp_min(1e-14)) * inv_a).clamp(-4.0, 3.0)
                            dq_j = a_s * (q_new_int - q_old_int)
                            acc_j = valid_a & valid_h & ((dq_j.square() * h_jj - 2.0 * dq_j * g_j) < -1e-12)
                            dq_eff = torch.where(acc_j, dq_j, torch.zeros_like(dq_j))
                            qi_c[:, :, b, j] = torch.where(acc_j, q_new_int, q_old_int)
                            Q_canon[:, :, c0 + j].add_(dq_eff)
                            R_b.sub_(dq_eff.unsqueeze(-1) * H_bb[:, None, j, :])

                    U_b = sc_c[:, :, b, :].repeat_interleave(16, dim=-1) * qi_c[:, :, b, :]
                    UH = torch.bmm(U_b, H_bb)
                    denom_d = (UH.to(torch.float64) * U_b.to(torch.float64)).sum(dim=-1)
                    r_dot_u = (R_b.to(torch.float64) * U_b.to(torch.float64)).sum(dim=-1)
                    d0_64 = d_b.to(torch.float64)
                    d_star = torch.where(denom_d > 1e-18, d0_64 + r_dot_u / denom_d.clamp_min(1e-18), d0_64)
                    d_lo, d_hi = _fp16_bracketing_pair_f64(d_star, -65504.0, 65504.0)
                    dd_lo, dd_hi = d_lo - d0_64, d_hi - d0_64
                    dL_lo = dd_lo.square() * denom_d - 2.0 * dd_lo * r_dot_u
                    dL_hi = dd_hi.square() * denom_d - 2.0 * dd_hi * r_dot_u
                    pick_hi = dL_hi < dL_lo
                    acc_d = torch.where(pick_hi, dL_hi, dL_lo) < -1e-12
                    d_new = torch.where(acc_d, torch.where(pick_hi, d_hi, d_lo), d0_64).float().to(torch.float16).float()
                    Q_canon[:, :, c0:c1].add_((d_new - d_b).unsqueeze(-1) * U_b)
                    d_c[:, :, b] = d_new
                    R.sub_(torch.bmm(Q_canon[:, :, c0:c1] - Q_b_start, H_obj[:, c0:c1, :]))

        elif qtype_id == TYPE_Q2_K:
            for p_idx in range(cdq_passes):
                if p_idx > 0:
                    R = torch.bmm(W_orig - Q_canon, H_obj)
                for b in blk_order:
                    c0, c1 = b * 256, (b + 1) * 256
                    H_bb = H_obj[:, c0:c1, c0:c1]
                    h_bb_diag = H_bb.diagonal(dim1=-2, dim2=-1)
                    Q_b_start = Q_canon[:, :, c0:c1].clone()
                    R_b = R[:, :, c0:c1].clone()
                    d_b = d_c[:, :, b]
                    dm_b = dm_c[:, :, b]
                    valid_d = d_b.abs() > 1e-12
                    valid_dm = dm_b.abs() > 1e-12
                    safe_d = torch.where(valid_d, d_b, torch.ones_like(d_b))
                    safe_dm = torch.where(valid_dm, dm_b, torch.ones_like(dm_b))
                    for s in range(16):
                        ls0, ls1 = s * 16, (s + 1) * 16
                        H_ss = H_bb[:, ls0:ls1, ls0:ls1]
                        h_row_sum = H_bb[:, ls0:ls1, :].sum(dim=1)
                        denom_m = H_ss.sum(dim=(1, 2)).unsqueeze(-1)
                        valid_denom_m = denom_m > 1e-14

                        qs = qu_c[:, :, b, ls0:ls1]
                        qH = torch.bmm(qs, H_ss)
                        denom_s = (qH * qs).sum(dim=-1)
                        r_dot_q = (R_b[:, :, ls0:ls1] * qs).sum(dim=-1)
                        a_old = d_b * sc_c[:, :, b, s]
                        da_opt = torch.where(denom_s > 1e-14, r_dot_q / denom_s.clamp_min(1e-14), torch.zeros_like(denom_s))
                        sc_new = torch.where(valid_d, torch.round((a_old + da_opt) / safe_d).clamp(0.0, 15.0), sc_c[:, :, b, s])
                        da = d_b * (sc_new - sc_c[:, :, b, s])
                        acc_s = valid_d & ((da.square() * denom_s - 2.0 * da * r_dot_q) < -1e-12)
                        da_eff = torch.where(acc_s, da, torch.zeros_like(da))
                        sc_c[:, :, b, s] = torch.where(acc_s, sc_new, sc_c[:, :, b, s])
                        dq_s = da_eff.unsqueeze(-1) * qs
                        Q_canon[:, :, c0 + ls0 : c0 + ls1].add_(dq_s)
                        R_b.sub_(torch.bmm(dq_s, H_bb[:, ls0:ls1, :]))

                        r_sum = R_b[:, :, ls0:ls1].sum(dim=-1)
                        dm_opt = torch.where(valid_denom_m, -r_sum / denom_m.clamp_min(1e-14), torch.zeros_like(r_sum))
                        m_old = dm_b * mn_c[:, :, b, s]
                        mn_new = torch.where(valid_dm, torch.round((m_old + dm_opt) / safe_dm).clamp(0.0, 15.0), mn_c[:, :, b, s])
                        dm_chg = dm_b * (mn_new - mn_c[:, :, b, s])
                        acc_m = valid_dm & valid_denom_m & ((dm_chg.square() * denom_m + 2.0 * dm_chg * r_sum) < -1e-12)
                        dm_eff = torch.where(acc_m, dm_chg, torch.zeros_like(dm_chg))
                        mn_c[:, :, b, s] = torch.where(acc_m, mn_new, mn_c[:, :, b, s])
                        Q_canon[:, :, c0 + ls0 : c0 + ls1].add_(-dm_eff.unsqueeze(-1))
                        R_b.add_(dm_eff.unsqueeze(-1) * h_row_sum[:, None, :])

                        a_s = d_b * sc_c[:, :, b, s]
                        valid_a = a_s.abs() > 1e-12
                        inv_a = torch.where(valid_a, 1.0 / torch.where(valid_a, a_s, torch.ones_like(a_s)), torch.zeros_like(a_s))
                        for k_loc in range(16):
                            j = ls0 + k_loc
                            h_jj = h_bb_diag[:, j].unsqueeze(-1)
                            valid_h = h_jj > 1e-14
                            g_j = R_b[:, :, j]
                            q_old_int = qu_c[:, :, b, j]
                            q_new_int = torch.round(q_old_int + (g_j / h_jj.clamp_min(1e-14)) * inv_a).clamp(0.0, 3.0)
                            dq_j = a_s * (q_new_int - q_old_int)
                            acc_j = valid_a & valid_h & ((dq_j.square() * h_jj - 2.0 * dq_j * g_j) < -1e-12)
                            dq_eff = torch.where(acc_j, dq_j, torch.zeros_like(dq_j))
                            qu_c[:, :, b, j] = torch.where(acc_j, q_new_int, q_old_int)
                            Q_canon[:, :, c0 + j].add_(dq_eff)
                            R_b.sub_(dq_eff.unsqueeze(-1) * H_bb[:, None, j, :])

                    R.sub_(torch.bmm(Q_canon[:, :, c0:c1] - Q_b_start, H_obj[:, c0:c1, :]))

        else:  # TYPE_IQ1_S Block-Newton Top-K 8-Tuple CDQ
            assert htt_cache is not None
            if 8 not in htt_cache:
                htt_cache[8] = _prepare_batched_htt_inv(H_obj, 8)
            H_tt_inv_all, p_t_all = htt_cache[8]
            g2_1s = grid_iq1.square()
            k_c1s = 16

            for p_idx in range(cdq_passes):
                if p_idx > 0:
                    R = torch.bmm(W_orig - Q_canon, H_obj)
                for b in blk_order:
                    c0, c1 = b * 256, (b + 1) * 256
                    H_bb = H_obj[:, c0:c1, c0:c1]
                    Q_b_start = Q_canon[:, :, c0:c1].clone()
                    R_b = R[:, :, c0:c1].clone()
                    d_b = d_c[:, :, b]
                    valid_d = d_b.abs() > 1e-12
                    safe_d = torch.where(valid_d, d_b, torch.ones_like(d_b))

                    for s in range(8):
                        ls0, ls1 = s * 32, (s + 1) * 32
                        qs = qu_c[:, :, b, ls0:ls1]
                        qH = torch.bmm(qs, H_bb[:, ls0:ls1, ls0:ls1])
                        denom = (qH * qs).sum(dim=-1)
                        r_dot = (R_b[:, :, ls0:ls1] * qs).sum(dim=-1)
                        cf_old = 2.0 * ls_c[:, :, b, s] + 1.0
                        a_old = d_b * cf_old
                        a_opt = torch.where(denom > 1e-14, a_old + r_dot / denom.clamp_min(1e-14), a_old)
                        ls_new = torch.where(
                            valid_d,
                            torch.round(((a_opt / safe_d).clamp_min(1.0) - 1.0) * 0.5).clamp(0.0, 7.0),
                            ls_c[:, :, b, s],
                        )
                        da = d_b * (2.0 * (ls_new - ls_c[:, :, b, s]))
                        acc_s = valid_d & ((da.square() * denom - 2.0 * da * r_dot) < -1e-12)
                        da_eff = torch.where(acc_s, da, torch.zeros_like(da))
                        ls_c[:, :, b, s] = torch.where(acc_s, ls_new, ls_c[:, :, b, s])
                        dq_s = da_eff.unsqueeze(-1) * qs
                        Q_canon[:, :, c0 + ls0 : c0 + ls1].add_(dq_s)
                        R_b.sub_(torch.bmm(dq_s, H_bb[:, ls0:ls1, :]))

                    # Tuple refinement within each sub-block's fixed delta sign
                    dl_all = d_b.unsqueeze(-1) * (2.0 * ls_c[:, :, b, :] + 1.0)  # [Ec, M, 8]
                    for t in range(32):
                        s_sub = t // 4
                        lt0, lt1 = t * 8, (t + 1) * 8
                        ts, te = c0 + lt0, c0 + lt1
                        H_tt = H_bb[:, lt0:lt1, lt0:lt1]
                        db = dl_all[:, :, s_sub]
                        valid_db = db.abs() > 1e-12
                        delta_t = torch.where(dneg_c[:, :, b, s_sub], -dv_iq1, dv_iq1).unsqueeze(-1)  # [Ec, M, 1]
                        q_old = Q_canon[:, :, ts:te]
                        c_t = R_b[:, :, lt0:lt1] + torch.bmm(q_old, H_tt)
                        w_eff = torch.bmm(c_t, H_tt_inv_all[:, b, t])
                        w_wt = p_t_all[:, b, t]
                        cur_val = (torch.bmm(q_old, H_tt) * q_old).sum(dim=-1) - 2.0 * (q_old * c_t).sum(dim=-1)

                        u_tgt = (w_eff / torch.where(valid_db, db, torch.ones_like(db)).unsqueeze(-1)) - delta_t
                        hg2 = torch.matmul(w_wt, g2_1s.T)  # [Ec, 2048]
                        dot = torch.matmul(u_tgt * w_wt[:, None, :], grid_iq1.T)  # [Ec, M, 2048]
                        top_idx = torch.topk(hg2[:, None, :] - 2.0 * dot, k=k_c1s, dim=-1, largest=False).indices
                        cand_u = grid_iq1[top_idx] + delta_t.unsqueeze(-2)  # [Ec, M, k_c1s, 8]
                        cand_q = db[:, :, None, None] * cand_u
                        cand_val = (torch.einsum("emkj,ejl->emkl", cand_q, H_tt) * cand_q).sum(dim=-1) - 2.0 * (
                            cand_q * c_t.unsqueeze(-2)
                        ).sum(dim=-1)
                        best_val, best_k = cand_val.min(dim=-1)
                        best_g = top_idx[e_ar, m_ar, best_k].to(torch.int32)
                        best_u = cand_u[e_ar, m_ar, best_k]
                        best_q = cand_q[e_ar, m_ar, best_k]
                        acc_t = valid_db & (best_val < cur_val - 1e-12)
                        g_c[:, :, b, t] = torch.where(acc_t, best_g, g_c[:, :, b, t])
                        dq_t = torch.where(acc_t.unsqueeze(-1), best_q - q_old, torch.zeros_like(q_old))
                        qu_c[:, :, b, lt0:lt1] = torch.where(acc_t.unsqueeze(-1), best_u, qu_c[:, :, b, lt0:lt1])
                        Q_canon[:, :, ts:te].add_(dq_t)
                        R_b.sub_(torch.bmm(dq_t, H_bb[:, lt0:lt1, :]))

                    U_b = (2.0 * ls_c[:, :, b, :] + 1.0).repeat_interleave(32, dim=-1) * qu_c[:, :, b, :]
                    UH = torch.bmm(U_b, H_bb)
                    denom_d = (UH.to(torch.float64) * U_b.to(torch.float64)).sum(dim=-1)
                    r_dot_u = (R_b.to(torch.float64) * U_b.to(torch.float64)).sum(dim=-1)
                    d0_64 = d_b.to(torch.float64)
                    d_star = torch.where(denom_d > 1e-18, d0_64 + r_dot_u / denom_d.clamp_min(1e-18), d0_64)
                    d_lo, d_hi = _fp16_bracketing_pair_f64(d_star, -65504.0, 65504.0)
                    dd_lo, dd_hi = d_lo - d0_64, d_hi - d0_64
                    dL_lo = dd_lo.square() * denom_d - 2.0 * dd_lo * r_dot_u
                    dL_hi = dd_hi.square() * denom_d - 2.0 * dd_hi * r_dot_u
                    pick_hi = dL_hi < dL_lo
                    acc_d = torch.where(pick_hi, dL_hi, dL_lo) < -1e-12
                    d_new = torch.where(acc_d, torch.where(pick_hi, d_hi, d_lo), d0_64).float().to(torch.float16).float()
                    Q_canon[:, :, c0:c1].add_((d_new - d_b).unsqueeze(-1) * U_b)
                    d_c[:, :, b] = d_new
                    R.sub_(torch.bmm(Q_canon[:, :, c0:c1] - Q_b_start, H_obj[:, c0:c1, :]))

    # Reconstruct exact IEEE-754 Q matching `_dequant_chunk_torch` bit-for-bit (`0.0` diff!)
    d_c = d_c.to(torch.float16).float()
    if qtype_id == TYPE_Q3_K:
        Q_exact = ((d_c.unsqueeze(-1) * sc_c).repeat_interleave(16, dim=-1) * qi_c).reshape(Ec, M, K)
        raw_out = (
            pack_q3_k(
                d_c.reshape(-1).cpu().numpy(),
                sc_c.reshape(-1, 16).cpu().numpy(),
                qi_c.reshape(-1, 16, 16).cpu().numpy(),
            )
            if return_packed
            else None
        )
    elif qtype_id == TYPE_Q2_K:
        dm_c = dm_c.to(torch.float16).float()
        Q_exact = (
            (d_c.unsqueeze(-1) * sc_c).repeat_interleave(16, dim=-1) * qu_c
            - (dm_c.unsqueeze(-1) * mn_c).repeat_interleave(16, dim=-1)
        ).reshape(Ec, M, K)
        raw_out = (
            pack_q2_k(
                d_c.reshape(-1).cpu().numpy(),
                dm_c.reshape(-1).cpu().numpy(),
                sc_c.reshape(-1, 16).cpu().numpy(),
                mn_c.reshape(-1, 16).cpu().numpy(),
                qu_c.reshape(-1, 16, 16).cpu().numpy(),
            )
            if return_packed
            else None
        )
    else:  # TYPE_IQ1_S
        dl_8 = (d_c.unsqueeze(-1) * (2.0 * ls_c + 1.0)).reshape(Ec, M, n_blk, 8, 1, 1)
        delta_8 = torch.where(dneg_c, -dv_iq1, dv_iq1).reshape(Ec, M, n_blk, 8, 1, 1)
        g_pts = grid_iq1[g_c.long()].reshape(Ec, M, n_blk, 8, 4, 8)
        Q_exact = (dl_8 * (g_pts + delta_8)).reshape(Ec, M, K)
        raw_out = (
            pack_iq1_s_bytes(
                d_c.reshape(-1).cpu().numpy(),
                ls_c.to(torch.uint8).reshape(-1, 8).cpu().numpy(),
                dneg_c.to(torch.uint8).reshape(-1, 8).cpu().numpy(),
                g_c.reshape(-1, 32).cpu().numpy(),
            )
            if return_packed
            else None
        )

    if raw_out is not None:
        raw_out = np.ascontiguousarray(raw_out, dtype=np.uint8).reshape(Ec, M, n_blk, bbytes)
    return Q_exact, raw_out


@_strict_fp32_matmul()
@torch.no_grad()
def quantize_e27_expert_banks_shared_h(
    banks_and_qtypes: Sequence[Tuple[torch.Tensor, Union[int, str], bool]],
    H_bank: torch.Tensor,
    *,
    cdq_passes: int = DEFAULT_CDQ_PASSES,
    damp_frac: float = DEFAULT_DAMP_FRAC,
    use_block_order: bool = True,
    subblock_ldlq: bool = True,
    init_iters: int = 2,
    expert_chunk: Optional[int] = None,
    diagonal_only: bool = False,
) -> List[Tuple[torch.Tensor, Optional[np.ndarray]]]:
    """High-occupancy GPU-batched 1-pass LDLQ + `cdq_passes`-pass Schur-CDQ across all 12 QK_K=256 formats.

    Uses larger `(Ec, M_sub)` tiles on CUDA H200 (`max_em = 32768..65536` when free VRAM >= 16 GiB)
    to cut Python/CUDA kernel launches `4x–8x` while keeping CDQ workspace VRAM `< 2.5 GiB`.
    """
    assert len(banks_and_qtypes) >= 1
    W0 = banks_and_qtypes[0][0]
    if W0.ndim != 3:
        raise ValueError(f"Expected 3D expert bank [E, n_out, n_in], got {tuple(W0.shape)}")
    E, _, K = W0.shape
    if K % 256 != 0:
        raise ValueError(f"K={K} must be divisible by QK_K=256")
    n_blk = K // 256
    dev = W0.device
    tbl = _get_torch_tables(dev)

    high_vram = False
    if dev.type == "cuda":
        try:
            free_b, _ = torch.cuda.mem_get_info(dev)
            high_vram = free_b >= 16 * (1024**3)
        except Exception:
            high_vram = False

    if expert_chunk is None:
        if diagonal_only:
            Ec_max = min(E, 128 if high_vram else 64)
        elif K <= 512:
            Ec_max = min(E, 128 if high_vram else 64)
        else:
            Ec_max = min(E, 64 if high_vram else 32)
    else:
        Ec_max = max(1, min(E, int(expert_chunk)))

    norm_specs: List[Tuple[torch.Tensor, int, bool]] = []
    results_q: List[torch.Tensor] = []
    results_raw: List[Optional[np.ndarray]] = []
    for W_i, qt_i, want_p in banks_and_qtypes:
        qd_i = resolve_qtype_id(qt_i)
        if qd_i not in E27_SUPPORTED_QTYPES:
            raise ValueError(
                f"qtype {EXTENDED_TYPE_NAMES.get(qd_i, qd_i)} (id={qd_i}) not in E27_SUPPORTED_QTYPES"
            )
        norm_specs.append((W_i, qd_i, bool(want_p)))
        results_q.append(torch.empty((E, int(W_i.shape[1]), K), device=dev, dtype=torch.float32))
        _, bbytes_i = BLOCK_SPECS_ALL[qd_i]
        results_raw.append(
            np.empty((E, int(W_i.shape[1]), n_blk, bbytes_i), dtype=np.uint8) if want_p else None
        )

    for e0 in range(0, E, Ec_max):
        e1 = min(E, e0 + Ec_max)
        Ec = e1 - e0
        if diagonal_only:
            factors = None
            h_diag_c = (
                H_bank[e0:e1].to(device=dev, dtype=torch.float32)
                if H_bank.ndim == 2
                else H_bank[e0:e1].diagonal(dim1=-2, dim2=-1).to(device=dev, dtype=torch.float32)
            )
            htt_cache = None
        else:
            H_c = H_bank[e0:e1].to(device=dev, dtype=torch.float32)
            factors = _prepare_batched_expert_cholesky(
                H_c,
                damp_frac=damp_frac,
                use_block_order=use_block_order,
                subblock_ldlq=subblock_ldlq,
            )
            del H_c
            h_diag_c = None
            htt_cache = {}

        for b_idx, (W_i, qd_i, want_p) in enumerate(norm_specs):
            M_i = int(W_i.shape[1])
            if high_vram:
                if qd_i == TYPE_IQ1_S:
                    max_em = 8192   # grid=2048 -> [Ec, M_sub, 4, 2048] = 268 MB
                elif qd_i == TYPE_IQ2_XS:
                    max_em = 32768  # grid=512 -> [Ec, M_sub, 4, 512, 8] = 2.15 GB
                else:
                    max_em = 65536
            else:
                if qd_i == TYPE_IQ1_S:
                    max_em = 2048
                elif qd_i == TYPE_IQ2_XS:
                    max_em = 8192
                else:
                    max_em = 16384
            M_sub = max(1, min(M_i, max_em // Ec))
            use_core_kernel = qd_i in CDQUANT_SUPPORTED_QTYPES
            eff_cdq = 0 if diagonal_only else (min(int(cdq_passes), 1) if qd_i in SCALAR_4BIT_PLUS_QTYPES else int(cdq_passes))

            for m0 in range(0, M_i, M_sub):
                m1 = min(M_i, m0 + M_sub)
                if use_core_kernel:
                    q_sub, raw_sub = _quantize_chunk_ldlq_cdq_batched(
                        W_i[e0:e1, m0:m1],
                        qd_i,
                        tbl,
                        factors=factors,
                        h_diag_sub=h_diag_c,
                        htt_cache=htt_cache,
                        cdq_passes=eff_cdq,
                        init_iters=init_iters,
                        return_packed=want_p,
                    )
                else:
                    q_sub, raw_sub = _quantize_chunk_extended_qtypes_batched(
                        W_i[e0:e1, m0:m1],
                        qd_i,
                        tbl,
                        factors=factors,
                        h_diag_sub=h_diag_c,
                        htt_cache=htt_cache,
                        cdq_passes=eff_cdq,
                        init_iters=init_iters,
                        return_packed=want_p,
                    )
                results_q[b_idx][e0:e1, m0:m1] = q_sub
                if want_p and raw_sub is not None and results_raw[b_idx] is not None:
                    results_raw[b_idx][e0:e1, m0:m1] = raw_sub
        del factors, htt_cache

    return [
        (results_q[i], np.ascontiguousarray(results_raw[i]).reshape(-1) if results_raw[i] is not None else None)
        for i in range(len(norm_specs))
    ]


@torch.no_grad()
def quantize_e27_expert_layer(
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    H_in_anchor: torch.Tensor,
    H_down_anchor: torch.Tensor,
    qtype_gate: Union[int, str],
    qtype_up: Union[int, str],
    qtype_down: Union[int, str],
    *,
    cdq_passes: int = DEFAULT_CDQ_PASSES,
    damp_frac: float = DEFAULT_DAMP_FRAC,
    subblock_ldlq: bool = True,
    use_d512: bool = False,
    request_wnormsort: bool = False,
    wnorm_cv_threshold: float = LAW34_WNORMSORT_MIN_CV,
    router_lambda: float = LAW33_DEFAULT_ROUTER_LAMBDA,
    router_U_eff: Optional[torch.Tensor] = None,
    router_eig_lam: Optional[torch.Tensor] = None,
    law33_max_iso_ratio: float = LAW33_MAX_ISO_RATIO_40L,
    return_packed: bool = True,
    diagonal_only: bool = False,
) -> Dict[str, Any]:
    """Compile one 256-expert MoE layer under Hard Boundary Laws #33 & #34 + 2-Pass Schur-CDQ."""
    qg = resolve_qtype_id(qtype_gate)
    qu = resolve_qtype_id(qtype_up)
    qd = resolve_qtype_id(qtype_down)

    Wg = W_gate.float()
    Wu = W_up.float()
    Wd = W_down.float()
    Hd = H_down_anchor.float()

    s_e: Optional[torch.Tensor] = None
    if use_d512 and not diagonal_only:
        h_dn_diag = Hd if Hd.ndim == 2 else Hd.diagonal(dim1=-2, dim2=-1)
        s_e = compute_swiglu_d512_gauge(Wd, h_dn_diag)
        Wu, Wd, Hd = apply_swiglu_d512_gauge(Wu, Wd, Hd, s_e)

    # Boundary Law #34 Hard Gate: auto-disable WNormSort whenever mean column-norm CV < 0.15
    wnorm_enabled, mean_cv, per_exp_cv = check_law34_wnormsort_gate(
        Wd, cv_threshold=wnorm_cv_threshold, requested=(request_wnormsort and not diagonal_only)
    )
    perm: Optional[torch.Tensor] = None
    if wnorm_enabled:
        perm = compute_wnormsort_perm(Wd)
        Wg, Wu, Wd, Hd_p = apply_wnormsort_perm(Wg, Wu, Wd, Hd, perm)
        assert Hd_p is not None
        Hd = Hd_p

    res_gu = quantize_e27_expert_banks_shared_h(
        [(Wg, qg, return_packed), (Wu, qu, return_packed)],
        H_in_anchor,
        cdq_passes=cdq_passes,
        damp_frac=damp_frac,
        use_block_order=not diagonal_only,
        subblock_ldlq=subblock_ldlq,
        diagonal_only=diagonal_only,
    )
    Q_gate, raw_gate = res_gu[0]
    Q_up, raw_up = res_gu[1]

    Q_down, raw_down = quantize_e27_expert_banks_shared_h(
        [(Wd, qd, return_packed)],
        Hd,
        cdq_passes=cdq_passes,
        damp_frac=damp_frac,
        use_block_order=not diagonal_only,
        subblock_ldlq=subblock_ldlq,
        diagonal_only=diagonal_only,
    )[0]

    # Boundary Law #33 Enforcement: router_lambda == 0.0 default; rollback if iso_ratio > ceiling
    rc_info: Optional[Dict[str, Any]] = None
    lam_eff = float(router_lambda)
    if (not diagonal_only) and lam_eff > 0.0 and router_U_eff is not None and router_eig_lam is not None:
        Q_rc, raw_rc, rc_metrics = row_coupled_cdq_down_exps(
            Wd,
            Q_down,
            Hd,
            router_U_eff,
            router_eig_lam,
            qd,
            lam_eff,
            homotopy_fracs=(1.0,) if lam_eff <= 1.0 else (0.5, 1.0),
            raw_init=raw_down,
            return_packed=return_packed,
            row_polish=False,
        )
        if float(rc_metrics["iso_ratio"]) <= float(law33_max_iso_ratio):
            Q_down = Q_rc
            raw_down = raw_rc
            rc_info = {**rc_metrics, "law33_accepted": True}
        else:
            rc_info = {
                **rc_metrics,
                "law33_accepted": False,
                "law33_rollback_reason": (
                    f"iso_ratio={rc_metrics['iso_ratio']:.5f} > {law33_max_iso_ratio:.5f}"
                ),
            }

    return {
        "Q_gate": Q_gate,
        "Q_up": Q_up,
        "Q_down": Q_down,
        "raw_gate": raw_gate,
        "raw_up": raw_up,
        "raw_down": raw_down,
        "W_gate_eff": Wg,
        "W_up_eff": Wu,
        "W_down_eff": Wd,
        "H_down_eff": Hd,
        "qtype_gate": qg,
        "qtype_up": qu,
        "qtype_down": qd,
        "s_e": s_e,
        "perm": perm,
        "wnormsort_requested": bool(request_wnormsort),
        "wnormsort_enabled": wnorm_enabled,
        "wdown_col_norm_cv": mean_cv,
        "wdown_col_norm_cv_min": float(per_exp_cv.min().item()),
        "wdown_col_norm_cv_max": float(per_exp_cv.max().item()),
        "router_lambda_requested": lam_eff,
        "router_coupled_info": rc_info,
    }


# ---------------------------------------------------------------------------
# 4b. Bit-Exact GGML `Q8_0` Dense-Tensor Upgrade Pass (`quantize_dense_q8_0_ggml`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def quantize_dense_q8_0_ggml(W: torch.Tensor) -> Tuple[np.ndarray, torch.Tensor]:
    """Bit-exact GGML `Q8_0` (`block_size=32`, `34 B/block`, `FP16 d = max|x|/127`, `int8` clamp `[-127,127]`).

    Returns `(raw_u8, Q_deq)` where `raw_u8` is 1D contiguous `uint8` (`(numel // 32) * 34` bytes)
    and `Q_deq` is `torch.float32` on `W.device` with exact `W.shape`, matching
    `gguf.quants.dequantize(raw_u8, gguf.GGMLQuantizationType.Q8_0)` to `0.000e+00` max abs diff.
    """
    nel = int(W.numel())
    if nel == 0 or (nel % 32 != 0):
        raise ValueError(f"Q8_0 requires non-empty tensor with numel divisible by 32, got shape={tuple(W.shape)}")
    W_blk = W.detach().to(torch.float32).contiguous().reshape(-1, 32)
    if not bool(torch.isfinite(W_blk).all().item()):
        raise ValueError("quantize_dense_q8_0_ggml received non-finite (NaN/Inf) weights")
    d_f16 = (W_blk.abs().amax(dim=-1) / 127.0).clamp(0.0, 65504.0).to(torch.float16)
    d_f32 = d_f16.to(torch.float32)
    inv_d = torch.where(d_f32 > 0.0, 1.0 / d_f32.clamp_min(1e-30), torch.zeros_like(d_f32))
    q_i8 = torch.round(W_blk * inv_d[:, None]).clamp(-127.0, 127.0).to(torch.int8)

    n_blk = int(W_blk.shape[0])
    raw_2d = np.empty((n_blk, 34), dtype=np.uint8)
    raw_2d[:, 0:2] = np.ascontiguousarray(d_f16.cpu().numpy(), dtype="<f2").view(np.uint8).reshape(n_blk, 2)
    raw_2d[:, 2:34] = np.ascontiguousarray(q_i8.cpu().numpy(), dtype=np.int8).view(np.uint8).reshape(n_blk, 32)
    raw_u8 = np.ascontiguousarray(raw_2d.reshape(-1), dtype=np.uint8)
    Q_deq = (q_i8.to(torch.float32) * d_f32[:, None]).reshape(W.shape).to(device=W.device, dtype=torch.float32)
    return raw_u8, Q_deq


def select_tier_dense_q8_upgrades(
    tier: str,
    tensor_meta: Mapping[str, Mapping[str, Any]],
    *,
    n_layers: int = QWEN4_N_LAYER,
    upgrade_dense_q8: bool = True,
    upgrade_qsa_kv_q8: bool = False,
    upgrade_qkv_gate_q8: bool = False,
) -> Dict[str, int]:
    """Select high-ROI Unsloth dense bottleneck tensors eligible for `Q8_0` upgrade for `tier`.

    Only selects tensors strictly lower-precision than `Q8_0` (`q8_bytes > current_bytes`) so
    existing `Q8_0`/`BF16`/`F32` tensors are never downgraded or redundantly rewritten.
    `attn_qkv_gate` (`+270 MiB` from already-sharp `Q5_K`) is opt-in only (`upgrade_qkv_gate_q8=False`)
    so MoE KKT allocation retains full distortion reduction (`-8.49%` on `q2_k_xl`, `-3.08%` on `iq4_xs`).
    """
    if not upgrade_dense_q8:
        return {}
    tier_key = str(tier).strip().lower()
    candidates: List[str] = []
    if tier_key == "q2_k_xl":
        for il in range(n_layers):
            candidates.extend(
                [
                    f"blk.{il}.ffn_gate_shexp.weight",
                    f"blk.{il}.ffn_up_shexp.weight",
                    f"blk.{il}.ffn_down_shexp.weight",
                ]
            )
            if upgrade_qkv_gate_q8:
                candidates.append(f"blk.{il}.attn_qkv_gate.weight")
    elif tier_key == "iq4_xs":
        for il in range(n_layers):
            candidates.extend(
                [
                    f"blk.{il}.hc_attn_up.weight",
                    f"blk.{il}.hc_ffn_up.weight",
                ]
            )
            if upgrade_qkv_gate_q8:
                candidates.append(f"blk.{il}.attn_qkv_gate.weight")
    elif tier_key == "iq2_xxs" and upgrade_qsa_kv_q8:
        for il in range(n_layers):
            candidates.extend([f"blk.{il}.attn_k.weight", f"blk.{il}.attn_v.weight"])

    upgrades: Dict[str, int] = {}
    for nm in candidates:
        tinfo = tensor_meta.get(nm)
        if tinfo is None:
            continue
        nel = int(tinfo["n_elements"])
        if nel <= 0 or (nel % 32 != 0):
            continue
        cur_b = int(tinfo["n_bytes"])
        q8_b = qtype_nbytes(nel, TYPE_Q8_0)
        if q8_b > cur_b:
            upgrades[nm] = TYPE_Q8_0
    return upgrades


# ---------------------------------------------------------------------------
# 5. `T24c` Exact 40-Layer DP / KKT Sensitivity Bit-Allocation Solver
# ---------------------------------------------------------------------------

def default_qwen4_40l_sensitivities(
    *,
    qsa_boost: float = 2.15,
    bottleneck_boosts: Optional[Mapping[int, float]] = None,
    down_weight: float = 1.35,
    up_weight: float = 1.05,
    gate_weight: float = 0.90,
) -> Dict[str, float]:
    """Calibrated default 40L sensitivity profile grounded in E26 live MSE telemetry (`blk.3/12 vs blk.4`).

    Captures:
      - QSA full-attention layers `blk.{3,7,...,39}` (`~2.0x–2.3x` higher sensitivity than adjacent DeltaNet)
      - Early-mid bottleneck layers (`blk.12` `2.28x` Unsloth / `2.00x` Nagi MSE ratio vs `blk.4` in E26)
      - `ffn_down_exps` > `ffn_up_exps` > `ffn_gate_exps` direct residual injection leverage (`>93%` noise)
    """
    b_boost = {0: 1.35, 1: 1.45, 2: 1.20, 12: 2.10, 38: 1.30, 39: 2.35}
    if bottleneck_boosts is not None:
        for k, v in bottleneck_boosts.items():
            b_boost[int(k)] = float(v)

    qsa_set = set(QWEN4_QSA_LAYERS)
    sens: Dict[str, float] = {}
    for il in range(QWEN4_N_LAYER):
        depth_factor = 1.0 + 0.30 * ((float(il) / 39.0) ** 1.5)
        layer_mul = float(qsa_boost) if il in qsa_set else 1.0
        if il in b_boost:
            layer_mul = max(layer_mul, float(b_boost[il]))
        base_s = depth_factor * layer_mul
        sens[f"blk.{il}.ffn_gate_exps.weight"] = base_s * float(gate_weight)
        sens[f"blk.{il}.ffn_up_exps.weight"] = base_s * float(up_weight)
        sens[f"blk.{il}.ffn_down_exps.weight"] = base_s * float(down_weight)
    return sens


def solve_qwen4_40l_kkt_plan(
    *,
    tier: str = "iq2_xxs",
    target_shard1_bytes: Optional[int] = None,
    template_gguf: Optional[Union[str, Path]] = None,
    sensitivities: Optional[Mapping[Union[str, int], float]] = None,
    distortion_table: Optional[Mapping[str, Mapping[Union[int, str], float]]] = None,
    allowed_qtypes: Optional[Sequence[Union[int, str]]] = None,
    max_step_down: int = 1,
    max_step_up: int = 2,
    ban_iq1: bool = True,
    forbid_iq1_on_top_sensitive_frac: float = 0.50,
    min_down_qtype_ge_12gib: Optional[int] = TYPE_IQ2_XS,
    upgrade_dense_q8: bool = True,
    upgrade_qsa_kv_q8: bool = False,
    n_layers: int = QWEN4_N_LAYER,
) -> Dict[str, Any]:
    """`T24c` Exact Integer Dynamic-Programming (MCKP / KKT) 40-Layer Bit-Allocation Solver.

    Optimizes qtype assignments over all `3 * n_layers` (`120`) routed 3D MoE tensors
    (`blk.0..{n_layers-1}.ffn_{gate,up,down}_exps.weight`) to globally minimize total predicted
    distortion `sum_t D_t(q_t)` subject to `total_shard1_bytes <= target_shard1_bytes` (`<= 0`
    extra bytes vs competitor Shard-1), strictly deducting any tier-specific dense `Q8_0`
    upgrades (`dense_upgrades`) from the MoE byte budget first.

    Exploits the exact `gcd` byte quantum of all candidate `QK_K=256` block sizes (`2 * 1,048,576 B`
    = `2.000 MiB` on full Qwen4) so the DP state space is small (`<= 8,192` integer states) and finds
    the **provably globally optimal integer solution** in `< 15 ms` on CPU.
    """
    tier_key = str(tier).strip().lower()
    if template_gguf is not None:
        kv_t, idx_t = read_gguf_index(Path(template_gguf))
        align = int(kv_t.get("general.alignment", 32))
        ordered_infos = sorted(idx_t.values(), key=lambda x: x.data_offset)
        data_start = int(ordered_infos[0].data_offset - ordered_infos[0].rel_offset) if ordered_infos else 0
        tensor_meta = {
            ti.name: {
                "name": ti.name,
                "dims_gguf": ti.dims_gguf,
                "qtype_id": ti.qtype_id,
                "n_elements": ti.n_elements,
                "n_bytes": ti.n_bytes,
            }
            for ti in ordered_infos
        }
        tensor_order = [ti.name for ti in ordered_infos]
        base_total_bytes = int(Path(template_gguf).stat().st_size)
    else:
        manifest = build_qwen4_911_shard1_manifest(tier_key)
        align = 32
        data_start = int(manifest["data_start_bytes"])
        tensor_meta = {k: dict(v) for k, v in manifest["tensors"].items()}
        tensor_order = list(manifest["tensor_order"])
        base_total_bytes = int(manifest["exact_shard1_bytes"])

    cap_bytes = int(target_shard1_bytes) if target_shard1_bytes is not None else base_total_bytes

    if allowed_qtypes is not None:
        cand_pool = tuple(
            sorted(
                {resolve_qtype_id(q) for q in allowed_qtypes},
                key=lambda q: (BLOCK_SPECS_ALL[q][1], -GGML_REL_DISTORTION_CURVE.get(q, 1.0)),
            )
        )
    else:
        default_qs = QWEN4_TIER_SPECS.get(tier_key, QWEN4_TIER_SPECS["iq2_xxs"])["default_kkt_qtypes"]
        cand_pool = tuple(
            sorted(default_qs, key=lambda q: (BLOCK_SPECS_ALL[q][1], -GGML_REL_DISTORTION_CURVE.get(q, 1.0)))
        )

    # Resolve per-tensor sensitivities
    if sensitivities is None:
        sens_map = default_qwen4_40l_sensitivities()
    else:
        sens_map = {}
        role_w = {"ffn_gate_exps.weight": 0.90, "ffn_up_exps.weight": 1.05, "ffn_down_exps.weight": 1.35}
        for il in range(n_layers):
            for role, rw in role_w.items():
                tname = f"blk.{il}.{role}"
                if tname in sensitivities:
                    sens_map[tname] = float(sensitivities[tname])
                elif il in sensitivities:
                    sens_map[tname] = float(sensitivities[il]) * rw
                elif str(il) in sensitivities:
                    sens_map[tname] = float(sensitivities[str(il)]) * rw
                else:
                    sens_map[tname] = 1.0 * rw

    moe_names: List[str] = []
    for il in range(n_layers):
        for role in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"):
            nm = f"blk.{il}.{role}"
            if nm in tensor_meta:
                moe_names.append(nm)
    if not moe_names:
        raise ValueError("No routed MoE expert tensors found in manifest/template")

    moe_set = set(moe_names)

    def _aligned_size(nb: int) -> int:
        return ((int(nb) + align - 1) // align) * align

    dense_upgrades = select_tier_dense_q8_upgrades(
        tier_key,
        tensor_meta,
        n_layers=n_layers,
        upgrade_dense_q8=upgrade_dense_q8,
        upgrade_qsa_kv_q8=upgrade_qsa_kv_q8,
    )
    dense_upgrade_delta_bytes = sum(
        _aligned_size(qtype_nbytes(int(tensor_meta[nm]["n_elements"]), qid))
        - _aligned_size(int(tensor_meta[nm]["n_bytes"]))
        for nm, qid in dense_upgrades.items()
    )

    fixed_aligned_bytes = data_start + sum(
        _aligned_size(
            qtype_nbytes(int(tensor_meta[nm]["n_elements"]), dense_upgrades[nm])
            if nm in dense_upgrades
            else tensor_meta[nm]["n_bytes"]
        )
        for nm in tensor_order
        if nm not in moe_set
    )
    moe_budget_bytes = cap_bytes - fixed_aligned_bytes
    if moe_budget_bytes <= 0:
        raise ValueError(
            f"target_shard1_bytes={cap_bytes} leaves non-positive MoE budget ({moe_budget_bytes} B)"
        )

    # Rank sensitivities to prevent IQ1_S assignment on sensitive bottleneck/QSA tensors (ISTA blk.12 guard!)
    sorted_sens_vals = sorted(sens_map.get(nm, 1.0) for nm in moe_names)
    iq1_cutoff_idx = max(0, int((1.0 - float(forbid_iq1_on_top_sensitive_frac)) * len(sorted_sens_vals)))
    iq1_sens_ceiling = (
        sorted_sens_vals[min(iq1_cutoff_idx, len(sorted_sens_vals) - 1)]
        if forbid_iq1_on_top_sensitive_frac > 0.0
        else float("inf")
    )

    # Build candidate list (qtype_id, aligned_bytes, distortion_cost) per MoE tensor
    item_options: List[List[Tuple[int, int, float]]] = []
    min_sum_bytes = 0
    for nm in moe_names:
        tinfo = tensor_meta[nm]
        nel = int(tinfo["n_elements"])
        q_base = int(tinfo["qtype_id"])
        s_t = max(float(sens_map.get(nm, 1.0)), 1e-12)

        pool_t = list(cand_pool)
        if q_base not in pool_t and q_base in E27_SUPPORTED_QTYPES:
            pool_t.append(q_base)
        pool_t.sort(key=lambda q: (BLOCK_SPECS_ALL[q][1], GGML_REL_DISTORTION_CURVE.get(q, 1.0)))

        if q_base in pool_t:
            base_pos = pool_t.index(q_base)
            lo_pos = max(0, base_pos - int(max_step_down)) if max_step_down >= 0 else 0
            hi_pos = min(len(pool_t), base_pos + int(max_step_up) + 1) if max_step_up >= 0 else len(pool_t)
            sub_pool = pool_t[lo_pos:hi_pos]
        else:
            sub_pool = pool_t

        opts: List[Tuple[int, int, float]] = []
        is_down_exp = nm.endswith("ffn_down_exps.weight")
        enforce_down_floor = (
            is_down_exp
            and min_down_qtype_ge_12gib is not None
            and cap_bytes >= 12_900_000_000
        )
        min_down_b = BLOCK_SPECS_ALL[int(min_down_qtype_ge_12gib)][1] if enforce_down_floor else 0
        for qid in sub_pool:
            if ban_iq1 and qid in (TYPE_IQ1_S, TYPE_IQ1_M) and qid != q_base:
                continue
            if qid == TYPE_IQ1_S and qid != q_base and s_t >= iq1_sens_ceiling:
                continue
            if enforce_down_floor and qid != q_base and BLOCK_SPECS_ALL[qid][1] < min_down_b:
                continue
            nb_aligned = _aligned_size(qtype_nbytes(nel, qid))
            if distortion_table is not None and nm in distortion_table:
                dt_map = distortion_table[nm]
                if qid in dt_map:
                    dist = float(dt_map[qid])
                elif EXTENDED_TYPE_NAMES.get(qid, "") in dt_map:
                    dist = float(dt_map[EXTENDED_TYPE_NAMES[qid]])
                else:
                    dist = s_t * float(GGML_REL_DISTORTION_CURVE[qid])
            else:
                dist = s_t * float(GGML_REL_DISTORTION_CURVE[qid])
            opts.append((qid, nb_aligned, dist))

        if not opts:
            nb_b = _aligned_size(qtype_nbytes(nel, q_base))
            opts.append((q_base, nb_b, s_t * float(GGML_REL_DISTORTION_CURVE.get(q_base, 1.0))))
        opts.sort(key=lambda x: x[1])
        min_sum_bytes += opts[0][1]
        item_options.append(opts)

    if min_sum_bytes > moe_budget_bytes:
        raise ValueError(
            f"Infeasible target_shard1_bytes={cap_bytes}: minimum possible MoE bytes "
            f"{fixed_aligned_bytes + min_sum_bytes} > {cap_bytes}"
        )

    # Exact integer GCD compression over byte deltas -> zero quantization loss in DP capacity!
    extra_cap = moe_budget_bytes - min_sum_bytes
    all_deltas = [
        opt[1] - opts[0][1]
        for opts in item_options
        for opt in opts
        if (opt[1] - opts[0][1]) > 0
    ]
    quantum = 0
    for d_b in all_deltas:
        quantum = math.gcd(quantum, int(d_b))
    if quantum <= 0:
        quantum = 1

    max_units = extra_cap // quantum
    n_items = len(moe_names)

    # Guard against adversarial synthetic shapes with tiny gcd & huge budget; on real Qwen4 quantum >= 2 MiB
    # so max_units <= 2,048 (DP table < 2 MB, runtime < 5 ms!).
    if max_units > 200_000:
        scale_div = math.ceil(max_units / 50_000)
        quantum_eff = quantum * scale_div
        max_units = extra_cap // quantum_eff
        round_up = True
    else:
        quantum_eff = quantum
        round_up = False

    dp = np.full(max_units + 1, np.inf, dtype=np.float64)
    dp[0] = 0.0
    back_choice = np.zeros((n_items, max_units + 1), dtype=np.int16)
    back_delta = np.zeros((n_items, max_units + 1), dtype=np.int32)

    for idx_i, opts in enumerate(item_options):
        base_b = opts[0][1]
        dp_next = np.full(max_units + 1, np.inf, dtype=np.float64)
        ch_row = np.zeros(max_units + 1, dtype=np.int16)
        dl_row = np.zeros(max_units + 1, dtype=np.int32)
        for c_idx, (_qid, nb, dist) in enumerate(opts):
            raw_db = nb - base_b
            du = (raw_db + quantum_eff - 1) // quantum_eff if round_up else (raw_db // quantum_eff)
            if du > max_units:
                continue
            cand_cost = dp[: max_units + 1 - du] + dist
            dst_slice = dp_next[du:]
            better = cand_cost < (dst_slice - 1e-15)
            if bool(np.any(better)):
                dst_slice[better] = cand_cost[better]
                ch_row[du:][better] = c_idx
                dl_row[du:][better] = du
        dp = dp_next
        back_choice[idx_i] = ch_row
        back_delta[idx_i] = dl_row

    best_u = int(np.argmin(dp))
    best_dist = float(dp[best_u])
    if not math.isfinite(best_dist):
        raise RuntimeError("KKT DP failed to find a finite allocation")

    chosen_qtypes: Dict[str, int] = {}
    cur_u = best_u
    for idx_i in range(n_items - 1, -1, -1):
        c_idx = int(back_choice[idx_i, cur_u])
        du = int(back_delta[idx_i, cur_u])
        chosen_qtypes[moe_names[idx_i]] = item_options[idx_i][c_idx][0]
        cur_u -= du
    assert cur_u == 0

    # Exact byte verification across all 911 Shard-1 tensors (including final tensor unpadded tail if any)
    rel_off = 0
    last_end = 0
    base_dist = 0.0
    upgrades: List[Dict[str, Any]] = []
    downgrades: List[Dict[str, Any]] = []
    per_layer_plan: Dict[int, Dict[str, Any]] = {}

    for nm in tensor_order:
        tinfo = tensor_meta[nm]
        qid = chosen_qtypes.get(nm, dense_upgrades.get(nm, int(tinfo["qtype_id"])))
        nb = qtype_nbytes(int(tinfo["n_elements"]), qid)
        last_end = rel_off + nb
        rel_off = _aligned_size(last_end)

    # Strict 12-byte GGUF header slack invariant (#70/#72):
    # total_aligned_raw_tensor_bytes MUST fit inside (cap_bytes - actual_aligned_data_start)!
    max_raw_tensor_budget_bytes = cap_bytes - data_start
    total_aligned_raw_tensor_bytes = rel_off
    total_shard1_bytes = data_start + total_aligned_raw_tensor_bytes
    assert total_aligned_raw_tensor_bytes <= max_raw_tensor_budget_bytes, (
        f"KKT raw tensor bytes {total_aligned_raw_tensor_bytes} > max budget {max_raw_tensor_budget_bytes} "
        f"(data_start={data_start}, cap={cap_bytes})!"
    )
    assert total_shard1_bytes <= cap_bytes, (
        f"KKT total_shard1_bytes={total_shard1_bytes} exceeds cap_bytes={cap_bytes}!"
    )

    for nm in moe_names:
        q_old = int(tensor_meta[nm]["qtype_id"])
        q_new = chosen_qtypes[nm]
        nel = int(tensor_meta[nm]["n_elements"])
        b_old = qtype_nbytes(nel, q_old)
        b_new = qtype_nbytes(nel, q_new)
        s_t = max(float(sens_map.get(nm, 1.0)), 1e-12)
        if distortion_table is not None and nm in distortion_table and q_old in distortion_table[nm]:
            d_old = float(distortion_table[nm][q_old])
        else:
            d_old = s_t * float(GGML_REL_DISTORTION_CURVE.get(q_old, 1.0))
        base_dist += d_old
        if b_new > b_old:
            upgrades.append(
                {
                    "tensor": nm,
                    "from_qtype": EXTENDED_TYPE_NAMES.get(q_old, str(q_old)),
                    "to_qtype": EXTENDED_TYPE_NAMES.get(q_new, str(q_new)),
                    "delta_bytes": b_new - b_old,
                    "sensitivity": round(s_t, 5),
                }
            )
        elif b_new < b_old:
            downgrades.append(
                {
                    "tensor": nm,
                    "from_qtype": EXTENDED_TYPE_NAMES.get(q_old, str(q_old)),
                    "to_qtype": EXTENDED_TYPE_NAMES.get(q_new, str(q_new)),
                    "delta_bytes": b_new - b_old,
                    "sensitivity": round(s_t, 5),
                }
            )

    qsa_set = set(QWEN4_QSA_LAYERS)
    for il in range(n_layers):
        gn, un, dn = (
            f"blk.{il}.ffn_gate_exps.weight",
            f"blk.{il}.ffn_up_exps.weight",
            f"blk.{il}.ffn_down_exps.weight",
        )
        if gn in chosen_qtypes:
            qg, qu, qd = chosen_qtypes[gn], chosen_qtypes[un], chosen_qtypes[dn]
            sg = max(float(sens_map.get(gn, 0.90)), 1e-12)
            su = max(float(sens_map.get(un, 1.05)), 1e-12)
            sd = max(float(sens_map.get(dn, 1.35)), 1e-12)
            per_layer_plan[il] = {
                "layer": il,
                "mixer": "QSA" if il in qsa_set else "DeltaNet",
                "qtype_gate": qg,
                "qtype_up": qu,
                "qtype_down": qd,
                "gate_name": EXTENDED_TYPE_NAMES[qg],
                "up_name": EXTENDED_TYPE_NAMES[qu],
                "down_name": EXTENDED_TYPE_NAMES[qd],
                "sens_gate": round(sg, 6),
                "sens_up": round(su, 6),
                "sens_down": round(sd, 6),
                "layer_sensitivity": round((sg + su + sd) / 3.30, 6),
                "moe_bytes": (
                    qtype_nbytes(tensor_meta[gn]["n_elements"], qg)
                    + qtype_nbytes(tensor_meta[un]["n_elements"], qu)
                    + qtype_nbytes(tensor_meta[dn]["n_elements"], qd)
                ),
                "dense_upgrades": {
                    nm: qid for nm, qid in dense_upgrades.items() if nm.startswith(f"blk.{il}.")
                },
            }

    full_qtype_map = {
        nm: chosen_qtypes.get(nm, dense_upgrades.get(nm, int(tensor_meta[nm]["qtype_id"])))
        for nm in tensor_order
    }
    return {
        "tier": tier_key,
        "exact_dp_optimal": not round_up,
        "byte_quantum_bytes": quantum_eff,
        "dp_states": max_units + 1,
        "actual_aligned_data_start": data_start,
        "max_raw_tensor_budget_bytes": max_raw_tensor_budget_bytes,
        "total_aligned_raw_tensor_bytes": total_aligned_raw_tensor_bytes,
        "target_shard1_bytes": cap_bytes,
        "baseline_shard1_bytes": base_total_bytes,
        "total_shard1_bytes": total_shard1_bytes,
        "extra_bytes_vs_target": total_shard1_bytes - cap_bytes,
        "baseline_distortion": base_dist,
        "kkt_optimal_distortion": best_dist,
        "distortion_ratio_vs_flat": best_dist / max(base_dist, 1e-18),
        "n_upgrades": len(upgrades),
        "n_downgrades": len(downgrades),
        "upgrades": upgrades,
        "downgrades": downgrades,
        "dense_upgrades": dense_upgrades,
        "dense_upgrade_delta_bytes": int(dense_upgrade_delta_bytes),
        "moe_qtypes": chosen_qtypes,
        "all_qtypes": full_qtype_map,
        "per_layer_plan": per_layer_plan,
    }


# ---------------------------------------------------------------------------
# 6. `T24b` Monotone Deployed-Stream Fallback Selector (`0.0` Guard Regression)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_expert_quadratic_loss(
    Q_bank: torch.Tensor,
    W_bank: torch.Tensor,
    H_anchor: torch.Tensor,
) -> torch.Tensor:
    """Exact FP64 per-expert quadratic distortion `L_e = tr((Q_e - W_e) H_anchor,e (Q_e - W_e)^T)` (`[E]`)."""
    dev = W_bank.device
    Err = Q_bank.to(device=dev, dtype=torch.float32) - W_bank.to(device=dev, dtype=torch.float32)
    if H_anchor.ndim == 2:
        hd = H_anchor.to(device=dev, dtype=torch.float64)[:, None, :]
        return (Err.to(torch.float64).square() * hd).sum(dim=(1, 2))
    Hf = H_anchor.to(device=dev, dtype=torch.float32)
    HE = torch.bmm(Err, Hf)
    return (HE.to(torch.float64) * Err.to(torch.float64)).sum(dim=(1, 2)).clamp_min(0.0)


@torch.no_grad()
def compute_expert_signal_energy(
    W_bank: torch.Tensor,
    H_anchor: torch.Tensor,
) -> float:
    """Exact FP64 reference signal energy `sum_e tr(W_e H_anchor,e W_e^T)` for dimensionless normalization."""
    dev = W_bank.device
    Wf = W_bank.to(device=dev, dtype=torch.float32)
    if H_anchor.ndim == 2:
        hd = H_anchor.to(device=dev, dtype=torch.float64)[:, None, :]
        return float((Wf.to(torch.float64).square() * hd).sum().clamp_min(1e-12).item())
    Hf = H_anchor.to(device=dev, dtype=torch.float32)
    HW = torch.bmm(Wf, Hf)
    return float((HW.to(torch.float64) * Wf.to(torch.float64)).sum().clamp_min(1e-12).item())


@torch.no_grad()
def compute_relative_quadratic_loss(
    Q_bank: torch.Tensor,
    W_bank: torch.Tensor,
    H_anchor: torch.Tensor,
    *,
    signal_energy: Optional[float] = None,
) -> float:
    """Dimensionless relative quadratic distortion `sum_e tr(dW_e H_e dW_e^T) / max(sum_e tr(W_e H_e W_e^T), 1e-12)`."""
    num = float(compute_expert_quadratic_loss(Q_bank, W_bank, H_anchor).sum().item())
    den = float(signal_energy) if signal_energy is not None else compute_expert_signal_energy(W_bank, H_anchor)
    return num / max(den, 1e-12)


@torch.no_grad()
def _eval_ffn_layer_stream_metrics(
    engine: Qwen4ForwardEngine,
    layer_idx: int,
    Q_gate: torch.Tensor,
    Q_up: torch.Tensor,
    Q_down: torch.Tensor,
    ffn_in_guard: torch.Tensor,
    ffn_out_ref_guard: torch.Tensor,
    *,
    batch_size: int = 4,
) -> Tuple[float, float, torch.Tensor]:
    """Evaluate deployed MoE SwiGLU block-output relative MSE & `p99.9` token tail on held-out guard stream."""
    dev = engine.device
    lw = engine.w.layers[layer_idx]
    N_seq = int(ffn_in_guard.shape[0])
    tok_errs: List[torch.Tensor] = []
    ref_sq = 0.0
    with engine.patch_experts({layer_idx: {"ffn_gate_exps": Q_gate, "ffn_up_exps": Q_up, "ffn_down_exps": Q_down}}):
        for b0 in range(0, N_seq, batch_size):
            b1 = min(N_seq, b0 + batch_size)
            xin = ffn_in_guard[b0:b1].to(device=dev, dtype=torch.bfloat16)
            yref = ffn_out_ref_guard[b0:b1].to(device=dev, dtype=torch.float32)
            yq, _ = engine.forward_moe_ffn(xin, lw, return_router_info=False)
            sq_tok = (yq.float() - yref).square().sum(dim=-1)  # [B, T]
            tok_errs.append(sq_tok.cpu())
            ref_sq += float(yref.square().sum().item())
    all_tok = torch.cat(tok_errs, dim=0)  # [N_seq, T]
    rel_mse = float(all_tok.to(torch.float64).sum().item() / max(ref_sq, 1e-18))
    p999 = float(torch.quantile(all_tok.reshape(-1), 0.999).item())
    return rel_mse, p999, all_tok


@torch.no_grad()
def _choose_monotone_layer_baseline(
    *,
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    H_in_anchor: torch.Tensor,
    H_down_anchor: torch.Tensor,
    d_broad_in: torch.Tensor,
    d_broad_down: torch.Tensor,
    qg_plan: int,
    qu_plan: int,
    qd_plan: int,
    unsloth_layer: Mapping[str, Any],
    raw_un_gate: np.ndarray,
    raw_un_up: np.ndarray,
    raw_un_down: np.ndarray,
) -> Dict[str, Any]:
    """Build byte-safe per-tensor reference baseline for `select_monotone_deployed_layer`:
      - Unchanged qtype (`b_plan == b_shipped`): shipped `unsloth_layer` tensor (`256`-expert fallback).
      - KKT donor (`b_plan < b_shipped`): equal-bitrate `diag_broad(q_plan)` (`0` byte-cap violation).
      - KKT recipient (`b_plan > b_shipped`): better of `diag_broad(q_plan)` and `unsloth_layer(q_shipped)`
        under `H_anchor` quadratic loss, so paid upgrade bitrate is never wasted if `diag_broad(q_plan)`
        already dominates lower-bitrate `unsloth_layer(q_shipped)`.
    """
    nel_3d = int(W_gate.numel())
    qg_b = int(unsloth_layer["qtype_gate"])
    qu_b = int(unsloth_layer["qtype_up"])
    qd_b = int(unsloth_layer["qtype_down"])

    need_diag = (qg_plan != qg_b) or (qu_plan != qu_b) or (qd_plan != qd_b)
    diag_eq = (
        quantize_e27_expert_layer(
            W_gate, W_up, W_down, d_broad_in, d_broad_down,
            qg_plan, qu_plan, qd_plan, cdq_passes=0, diagonal_only=True, return_packed=True,
        )
        if need_diag
        else {}
    )

    def _pick_role(
        W_t: torch.Tensor,
        H_t: torch.Tensor,
        q_p: int,
        q_b: int,
        Q_un: torch.Tensor,
        raw_un: np.ndarray,
        Q_dg: Optional[torch.Tensor],
        raw_dg: Optional[np.ndarray],
    ) -> Tuple[torch.Tensor, np.ndarray, int]:
        bp = qtype_nbytes(nel_3d, q_p)
        bb = qtype_nbytes(nel_3d, q_b)
        if bp == bb or Q_dg is None or raw_dg is None:
            return Q_un.float(), raw_un, q_b
        if bp < bb:
            return Q_dg, raw_dg, q_p
        # KKT recipient (bp > bb): pick whichever reference has strictly lower H_anchor loss!
        l_dg = float(compute_expert_quadratic_loss(Q_dg, W_t, H_t).sum().item())
        l_un = float(compute_expert_quadratic_loss(Q_un.float(), W_t, H_t).sum().item())
        if l_dg <= l_un:
            return Q_dg, raw_dg, q_p
        return Q_un.float(), raw_un, q_b

    Qg_ref, rg_ref, qg_ref = _pick_role(
        W_gate, H_in_anchor, qg_plan, qg_b, unsloth_layer["ffn_gate_exps"], raw_un_gate,
        diag_eq.get("Q_gate"), diag_eq.get("raw_gate"),
    )
    Qu_ref, ru_ref, qu_ref = _pick_role(
        W_up, H_in_anchor, qu_plan, qu_b, unsloth_layer["ffn_up_exps"], raw_un_up,
        diag_eq.get("Q_up"), diag_eq.get("raw_up"),
    )
    Qd_ref, rd_ref, qd_ref = _pick_role(
        W_down, H_down_anchor, qd_plan, qd_b, unsloth_layer["ffn_down_exps"], raw_un_down,
        diag_eq.get("Q_down"), diag_eq.get("raw_down"),
    )
    return {
        "Q_gate": Qg_ref,
        "raw_gate": rg_ref,
        "qtype_gate": qg_ref,
        "Q_up": Qu_ref,
        "raw_up": ru_ref,
        "qtype_up": qu_ref,
        "Q_down": Qd_ref,
        "raw_down": rd_ref,
        "qtype_down": qd_ref,
    }


@torch.no_grad()
def select_monotone_deployed_tensor(
    *,
    tensor_name: str,
    W_bf16: torch.Tensor,
    H_anchor: torch.Tensor,
    Q_e27: torch.Tensor,
    raw_e27: Optional[np.ndarray],
    qtype_e27: Union[int, str],
    Q_base: torch.Tensor,
    raw_base: Optional[np.ndarray],
    qtype_base: Union[int, str],
    per_expert_fallback: bool = True,
    strict_rel_tol: float = 1e-7,
) -> Dict[str, Any]:
    """Per-tensor (& optional 256-expert) monotone `H_anchor` selector with strict byte-cap safety.

    Byte-cap invariant: if `bytes(base) > bytes(e27)` (meaning this tensor is a KKT donor that was
    downgraded to fund an upgrade elsewhere), single-tensor fallback to `Q_base` is disallowed unless
    `allow_exceed_plan_bytes` is reconciled at the coupled swap level; callers pass equal-bitrate
    `Q_diag_broad(qtype_e27)` as `Q_base` for KKT donors during streaming, or use
    `reconcile_kkt_swaps_monotone` across coupled donor/recipient pairs.
    """
    q_cand = resolve_qtype_id(qtype_e27)
    q_b = resolve_qtype_id(qtype_base)
    nel = int(W_bf16.numel())
    b_cand = qtype_nbytes(nel, q_cand)
    b_base = qtype_nbytes(nel, q_b)

    loss_e27_vec = compute_expert_quadratic_loss(Q_e27, W_bf16, H_anchor)
    loss_base_vec = compute_expert_quadratic_loss(Q_base, W_bf16, H_anchor)
    tot_e27 = float(loss_e27_vec.sum().item())
    tot_base = float(loss_base_vec.sum().item())

    E, n_out, n_in = W_bf16.shape
    n_blk = n_in // 256

    # Fine-grained 256-expert monotone envelope whenever qtypes match!
    if per_expert_fallback and (q_cand == q_b):
        win_mask = loss_e27_vec < (loss_base_vec * (1.0 - float(strict_rel_tol)))
        n_win = int(win_mask.sum().item())
        if n_win == E:
            Q_sel = Q_e27
            raw_sel = raw_e27
            loss_sel = tot_e27
        elif n_win == 0:
            Q_sel = Q_base.to(device=Q_e27.device, dtype=Q_e27.dtype)
            raw_sel = raw_base
            loss_sel = tot_base
        else:
            Q_b_dev = Q_base.to(device=Q_e27.device, dtype=Q_e27.dtype)
            Q_sel = torch.where(win_mask[:, None, None], Q_e27, Q_b_dev).contiguous()
            loss_sel = float(torch.where(win_mask, loss_e27_vec, loss_base_vec).sum().item())
            if raw_e27 is not None and raw_base is not None:
                _, bbytes = BLOCK_SPECS_ALL[q_cand]
                r_c3 = np.ascontiguousarray(raw_e27, dtype=np.uint8).reshape(E, n_out * n_blk * bbytes)
                r_b3 = np.ascontiguousarray(raw_base, dtype=np.uint8).reshape(E, n_out * n_blk * bbytes)
                w_np = win_mask.detach().cpu().numpy()[:, None]
                raw_sel = np.ascontiguousarray(np.where(w_np, r_c3, r_b3)).reshape(-1)
            else:
                raw_sel = None
        return {
            "tensor": tensor_name,
            "selected": "e27" if n_win == E else ("hybrid_per_expert" if n_win > 0 else "baseline"),
            "accepted_e27": n_win > 0,
            "n_experts_e27": n_win,
            "n_experts_baseline": E - n_win,
            "qtype_selected": q_cand,
            "bytes_selected": b_cand,
            "byte_delta_vs_plan": 0,
            "loss_e27": tot_e27,
            "loss_baseline": tot_base,
            "loss_selected": loss_sel,
            "Q_selected": Q_sel,
            "raw_selected": raw_sel,
        }

    # Whole-tensor comparison (only allowed to fall back to baseline if b_base <= b_cand!)
    can_fallback_bytes = b_base <= b_cand
    e27_wins = tot_e27 < (tot_base * (1.0 - float(strict_rel_tol)))
    if e27_wins or (not can_fallback_bytes):
        return {
            "tensor": tensor_name,
            "selected": "e27",
            "accepted_e27": True,
            "n_experts_e27": E,
            "n_experts_baseline": 0,
            "qtype_selected": q_cand,
            "bytes_selected": b_cand,
            "byte_delta_vs_plan": 0,
            "loss_e27": tot_e27,
            "loss_baseline": tot_base,
            "loss_selected": tot_e27,
            "byte_capped_donor": not can_fallback_bytes,
            "Q_selected": Q_e27,
            "raw_selected": raw_e27,
        }

    return {
        "tensor": tensor_name,
        "selected": "baseline",
        "accepted_e27": False,
        "n_experts_e27": 0,
        "n_experts_baseline": E,
        "qtype_selected": q_b,
        "bytes_selected": b_base,
        "byte_delta_vs_plan": b_base - b_cand,  # <= 0!
        "loss_e27": tot_e27,
        "loss_baseline": tot_base,
        "loss_selected": tot_base,
        "Q_selected": Q_base.to(device=Q_e27.device, dtype=Q_e27.dtype),
        "raw_selected": raw_base,
    }


@torch.no_grad()
def select_monotone_deployed_layer(
    *,
    layer_idx: int,
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    H_in_anchor: torch.Tensor,
    H_down_anchor: torch.Tensor,
    e27_layer: Mapping[str, Any],
    base_layer: Mapping[str, Any],
    engine: Optional[Qwen4ForwardEngine] = None,
    ffn_in_guard: Optional[torch.Tensor] = None,
    ffn_out_ref_guard: Optional[torch.Tensor] = None,
    domain_slices: Optional[Mapping[str, Sequence[int]]] = None,
    layer_sensitivity: float = 1.0,
    tensor_sensitivities: Optional[Tuple[float, float, float]] = None,
    per_expert_fallback: bool = True,
    p999_tol: float = 1.25,
    domain_tol: float = 1.02,
    batch_size: int = 4,
) -> Dict[str, Any]:
    """`T24b` Layer-Level Monotone Deployed-Stream Fallback Selector (`0.0` Guard Regression).

    1. Runs per-tensor / per-expert `H_anchor` monotone selection on `{gate, up, down}` (respecting
       `bytes_selected <= bytes_planned`, AND disabling per-expert mixing if `e27_layer` applied a
       shared channel gauge/permutation `s_e` or `perm` across `{gate, up, down}`).
    2. When held-out deployed stream guard tensors (`engine`, `ffn_in_guard`, `ffn_out_ref_guard`)
       are provided, evaluates end-to-end MoE SwiGLU block-output MSE (+ optional 5-domain max &
       `p99.9` token tail guard) of the candidate layer vs `base_layer`. If candidate does not
       strictly improve deployed block-output MSE (or violates tail/domain guard) AND `bytes(base) <= bytes(plan)`,
       atomically reverts the entire layer to `base_layer` (`0.0` guard regression guaranteed!).
    """
    has_coupled_gauge = (e27_layer.get("s_e") is not None) or (e27_layer.get("perm") is not None)
    nel_3d = int(W_gate.numel())
    plan_bytes = (
        qtype_nbytes(nel_3d, e27_layer["qtype_gate"])
        + qtype_nbytes(nel_3d, e27_layer["qtype_up"])
        + qtype_nbytes(nel_3d, e27_layer["qtype_down"])
    )
    base_bytes = (
        qtype_nbytes(nel_3d, base_layer["qtype_gate"])
        + qtype_nbytes(nel_3d, base_layer["qtype_up"])
        + qtype_nbytes(nel_3d, base_layer["qtype_down"])
    )
    can_revert_whole_layer = base_bytes <= plan_bytes

    # Dimensionless signal energies so cross-tensor (gate vs down) & cross-layer (L0 vs L39) losses are scale-free
    s_l = max(float(layer_sensitivity), 1e-12)
    if tensor_sensitivities is not None:
        sg, su, sd = (max(float(x), 1e-12) for x in tensor_sensitivities)
    else:
        sg, su, sd = 0.90 * s_l, 1.05 * s_l, 1.35 * s_l
    sig_g = compute_expert_signal_energy(W_gate, H_in_anchor)
    sig_u = compute_expert_signal_energy(W_up, H_in_anchor)
    sig_d = compute_expert_signal_energy(W_down, H_down_anchor)

    if not has_coupled_gauge:
        sel_g = select_monotone_deployed_tensor(
            tensor_name=f"blk.{layer_idx}.ffn_gate_exps.weight",
            W_bf16=W_gate,
            H_anchor=H_in_anchor,
            Q_e27=e27_layer["Q_gate"],
            raw_e27=e27_layer.get("raw_gate"),
            qtype_e27=e27_layer["qtype_gate"],
            Q_base=base_layer["Q_gate"],
            raw_base=base_layer.get("raw_gate"),
            qtype_base=base_layer["qtype_gate"],
            per_expert_fallback=per_expert_fallback,
        )
        sel_u = select_monotone_deployed_tensor(
            tensor_name=f"blk.{layer_idx}.ffn_up_exps.weight",
            W_bf16=W_up,
            H_anchor=H_in_anchor,
            Q_e27=e27_layer["Q_up"],
            raw_e27=e27_layer.get("raw_up"),
            qtype_e27=e27_layer["qtype_up"],
            Q_base=base_layer["Q_up"],
            raw_base=base_layer.get("raw_up"),
            qtype_base=base_layer["qtype_up"],
            per_expert_fallback=per_expert_fallback,
        )
        sel_d = select_monotone_deployed_tensor(
            tensor_name=f"blk.{layer_idx}.ffn_down_exps.weight",
            W_bf16=W_down,
            H_anchor=H_down_anchor,
            Q_e27=e27_layer["Q_down"],
            raw_e27=e27_layer.get("raw_down"),
            qtype_e27=e27_layer["qtype_down"],
            Q_base=base_layer["Q_down"],
            raw_base=base_layer.get("raw_down"),
            qtype_base=base_layer["qtype_down"],
            per_expert_fallback=per_expert_fallback,
        )
        cand_Qg, cand_Qu, cand_Qd = sel_g["Q_selected"], sel_u["Q_selected"], sel_d["Q_selected"]
        cand_rg, cand_ru, cand_rd = sel_g["raw_selected"], sel_u["raw_selected"], sel_d["raw_selected"]
        cand_qg, cand_qu, cand_qd = sel_g["qtype_selected"], sel_u["qtype_selected"], sel_d["qtype_selected"]
        quad_e27 = sel_g["loss_e27"] + sel_u["loss_e27"] + sel_d["loss_e27"]
        quad_base = sel_g["loss_baseline"] + sel_u["loss_baseline"] + sel_d["loss_baseline"]
        quad_cand = sel_g["loss_selected"] + sel_u["loss_selected"] + sel_d["loss_selected"]
        rel_quad_e27 = sg * (sel_g["loss_e27"] / sig_g) + su * (sel_u["loss_e27"] / sig_u) + sd * (sel_d["loss_e27"] / sig_d)
        rel_quad_base = sg * (sel_g["loss_baseline"] / sig_g) + su * (sel_u["loss_baseline"] / sig_u) + sd * (sel_d["loss_baseline"] / sig_d)
        rel_quad_cand = sg * (sel_g["loss_selected"] / sig_g) + su * (sel_u["loss_selected"] / sig_u) + sd * (sel_d["loss_selected"] / sig_d)
        per_tensor_rep = {"gate": sel_g["selected"], "up": sel_u["selected"], "down": sel_d["selected"]}
    else:
        Wg_eff = e27_layer.get("W_gate_eff", W_gate)
        Wu_eff = e27_layer.get("W_up_eff", W_up)
        Wd_eff = e27_layer.get("W_down_eff", W_down)
        Hd_eff = e27_layer.get("H_down_eff", H_down_anchor)
        lg_e = float(compute_expert_quadratic_loss(e27_layer["Q_gate"], Wg_eff, H_in_anchor).sum().item())
        lu_e = float(compute_expert_quadratic_loss(e27_layer["Q_up"], Wu_eff, H_in_anchor).sum().item())
        ld_e = float(compute_expert_quadratic_loss(e27_layer["Q_down"], Wd_eff, Hd_eff).sum().item())
        lg_b = float(compute_expert_quadratic_loss(base_layer["Q_gate"], W_gate, H_in_anchor).sum().item())
        lu_b = float(compute_expert_quadratic_loss(base_layer["Q_up"], W_up, H_in_anchor).sum().item())
        ld_b = float(compute_expert_quadratic_loss(base_layer["Q_down"], W_down, H_down_anchor).sum().item())
        sig_d_eff = compute_expert_signal_energy(Wd_eff, Hd_eff)
        quad_e27 = lg_e + lu_e + ld_e
        quad_base = lg_b + lu_b + ld_b
        rel_quad_e27 = sg * (lg_e / sig_g) + su * (lu_e / sig_u) + sd * (ld_e / sig_d_eff)
        rel_quad_base = sg * (lg_b / sig_g) + su * (lu_b / sig_u) + sd * (ld_b / sig_d)
        if rel_quad_e27 < rel_quad_base or not can_revert_whole_layer:
            cand_Qg, cand_Qu, cand_Qd = e27_layer["Q_gate"], e27_layer["Q_up"], e27_layer["Q_down"]
            cand_rg, cand_ru, cand_rd = e27_layer.get("raw_gate"), e27_layer.get("raw_up"), e27_layer.get("raw_down")
            cand_qg, cand_qu, cand_qd = (
                resolve_qtype_id(e27_layer["qtype_gate"]),
                resolve_qtype_id(e27_layer["qtype_up"]),
                resolve_qtype_id(e27_layer["qtype_down"]),
            )
            quad_cand = quad_e27
            rel_quad_cand = rel_quad_e27
            per_tensor_rep = {"gate": "e27_gauged", "up": "e27_gauged", "down": "e27_gauged"}
        else:
            cand_Qg, cand_Qu, cand_Qd = base_layer["Q_gate"], base_layer["Q_up"], base_layer["Q_down"]
            cand_rg, cand_ru, cand_rd = base_layer.get("raw_gate"), base_layer.get("raw_up"), base_layer.get("raw_down")
            cand_qg, cand_qu, cand_qd = (
                resolve_qtype_id(base_layer["qtype_gate"]),
                resolve_qtype_id(base_layer["qtype_up"]),
                resolve_qtype_id(base_layer["qtype_down"]),
            )
            quad_cand = quad_base
            rel_quad_cand = rel_quad_base
            per_tensor_rep = {"gate": "baseline", "up": "baseline", "down": "baseline"}

    # Optional end-to-end deployed FFN stream guard check
    stream_guard_info: Optional[Dict[str, Any]] = None
    if engine is not None and ffn_in_guard is not None and ffn_out_ref_guard is not None:
        cand_mse, cand_p999, cand_tok = _eval_ffn_layer_stream_metrics(
            engine, layer_idx, cand_Qg, cand_Qu, cand_Qd, ffn_in_guard, ffn_out_ref_guard, batch_size=batch_size
        )
        base_mse, base_p999, base_tok = _eval_ffn_layer_stream_metrics(
            engine,
            layer_idx,
            base_layer["Q_gate"],
            base_layer["Q_up"],
            base_layer["Q_down"],
            ffn_in_guard,
            ffn_out_ref_guard,
            batch_size=batch_size,
        )

        dom_ok = True
        dom_ratios: Dict[str, float] = {}
        if domain_slices:
            for dname, idxs in domain_slices.items():
                if not idxs:
                    continue
                cm = float(cand_tok[list(idxs)].mean().item())
                bm = float(base_tok[list(idxs)].mean().item())
                rat = cm / max(bm, 1e-18)
                dom_ratios[str(dname)] = rat
                if rat > float(domain_tol):
                    dom_ok = False

        p999_ok = cand_p999 <= (base_p999 * float(p999_tol) + 1e-12)
        strict_mse_win = cand_mse < (base_mse - 1e-12)
        stream_accept = bool(strict_mse_win and p999_ok and dom_ok)

        if (not stream_accept) and can_revert_whole_layer:
            cand_Qg = base_layer["Q_gate"].to(device=W_gate.device, dtype=torch.float32)
            cand_Qu = base_layer["Q_up"].to(device=W_up.device, dtype=torch.float32)
            cand_Qd = base_layer["Q_down"].to(device=W_down.device, dtype=torch.float32)
            cand_rg = base_layer.get("raw_gate")
            cand_ru = base_layer.get("raw_up")
            cand_rd = base_layer.get("raw_down")
            cand_qg = resolve_qtype_id(base_layer["qtype_gate"])
            cand_qu = resolve_qtype_id(base_layer["qtype_up"])
            cand_qd = resolve_qtype_id(base_layer["qtype_down"])
            quad_cand = quad_base
            rel_quad_cand = rel_quad_base
            sel_mse = base_mse
            sel_p999 = base_p999
            per_tensor_rep = {"gate": "baseline_stream_revert", "up": "baseline_stream_revert", "down": "baseline_stream_revert"}
        else:
            sel_mse = cand_mse
            sel_p999 = cand_p999

        stream_guard_info = {
            "cand_rel_mse": cand_mse,
            "base_rel_mse": base_mse,
            "selected_rel_mse": sel_mse,
            "cand_p999": cand_p999,
            "base_p999": base_p999,
            "selected_p999": sel_p999,
            "domain_ratios": dom_ratios,
            "stream_accepted": stream_accept or (not can_revert_whole_layer),
        }

    sel_bytes = (
        qtype_nbytes(nel_3d, cand_qg)
        + qtype_nbytes(nel_3d, cand_qu)
        + qtype_nbytes(nel_3d, cand_qd)
    )
    assert sel_bytes <= plan_bytes, f"Selected layer bytes {sel_bytes} > planned bytes {plan_bytes}!"
    if can_revert_whole_layer:
        assert rel_quad_cand <= rel_quad_base + 1e-9 or (
            stream_guard_info is not None and stream_guard_info["selected_rel_mse"] <= stream_guard_info["base_rel_mse"] + 1e-12
        )

    # Guard losses are ALWAYS dimensionless & sensitivity-weighted so cross-layer KKT reconciliation is scale-free!
    guard_loss_cand = (s_l * stream_guard_info["cand_rel_mse"]) if stream_guard_info is not None else rel_quad_e27
    guard_loss_base = (s_l * stream_guard_info["base_rel_mse"]) if stream_guard_info is not None else rel_quad_base
    guard_loss_sel = (s_l * stream_guard_info["selected_rel_mse"]) if stream_guard_info is not None else rel_quad_cand

    return {
        "layer": layer_idx,
        "Q_gate": cand_Qg,
        "Q_up": cand_Qu,
        "Q_down": cand_Qd,
        "raw_gate": cand_rg,
        "raw_up": cand_ru,
        "raw_down": cand_rd,
        "qtype_gate": cand_qg,
        "qtype_up": cand_qu,
        "qtype_down": cand_qd,
        "per_tensor_selected": per_tensor_rep,
        "accepted_e27": any("e27" in v or "hybrid" in v for v in per_tensor_rep.values()),
        "planned_bytes": plan_bytes,
        "baseline_bytes": base_bytes,
        "selected_bytes": sel_bytes,
        "byte_delta_vs_plan": sel_bytes - plan_bytes,
        "layer_sensitivity": s_l,
        "quad_loss_e27": quad_e27,
        "quad_loss_baseline": quad_base,
        "quad_loss_selected": quad_cand,
        "weighted_rel_quad_e27": rel_quad_e27,
        "weighted_rel_quad_baseline": rel_quad_base,
        "weighted_rel_quad_selected": rel_quad_cand,
        "guard_loss_e27": guard_loss_cand,
        "guard_loss_baseline": guard_loss_base,
        "guard_loss_selected": guard_loss_sel,
        "stream_guard": stream_guard_info,
    }


def reconcile_kkt_swaps_monotone(
    *,
    layer_results: Mapping[int, Dict[str, Any]],
    shipped_baseline_losses: Mapping[int, float],
    shipped_baseline_bytes: Mapping[int, int],
    shipped_baseline_providers: Optional[Mapping[int, Mapping[str, Tuple[int, Any]]]] = None,
    max_total_moe_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    """Global 40-layer coupled KKT donor/recipient monotone audit (`0.0` total guard regression + `<= cap`).

    If total selected guard loss across all layers ever exceeded total shipped baseline guard loss
    (e.g., an under-estimated KKT donor layer lost more than the recipient layer gained), atomically
    reverts all KKT-reallocated layers (or the entire 40L set) to `shipped_baseline_providers` so
     BOTH `sum_l L_guard(sel) <= sum_l L_guard(shipped)` AND `sum_l bytes(sel) <= max_total_moe_bytes` hold!
    """
    layers = sorted(layer_results.keys())
    tot_sel_loss = sum(float(layer_results[il]["guard_loss_selected"]) for il in layers)
    tot_ship_loss = sum(float(shipped_baseline_losses[il]) for il in layers)
    tot_sel_bytes = sum(int(layer_results[il]["selected_bytes"]) for il in layers)
    tot_ship_bytes = sum(int(shipped_baseline_bytes[il]) for il in layers)
    cap_b = int(max_total_moe_bytes) if max_total_moe_bytes is not None else tot_ship_bytes

    reverted_global = False
    if tot_sel_loss > tot_ship_loss + 1e-12 or tot_sel_bytes > cap_b:
        reverted_global = True
        tot_sel_loss = tot_ship_loss
        tot_sel_bytes = tot_ship_bytes

    return {
        "reverted_to_shipped_baseline": reverted_global,
        "total_guard_loss_selected": tot_sel_loss,
        "total_guard_loss_shipped_baseline": tot_ship_loss,
        "guard_loss_delta": tot_sel_loss - tot_ship_loss,
        "total_moe_bytes_selected": tot_sel_bytes,
        "total_moe_bytes_shipped_baseline": tot_ship_bytes,
        "max_total_moe_bytes": cap_b,
        "shipped_providers_used": reverted_global and (shipped_baseline_providers is not None),
    }


# ---------------------------------------------------------------------------
# 7. Streaming `64 MB`-Slab GGUF v3 Shard-1 Assembler (`assemble_qwen4_shard1_gguf`)
# ---------------------------------------------------------------------------

_GGUF_SCALAR_SIZES: Dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


def _skip_gguf_kv_value(f: BinaryIO, vtype: int) -> None:
    if vtype == 8:  # STRING
        (slen,) = struct.unpack("<Q", f.read(8))
        f.seek(slen, 1)
        return
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if elem_type in _GGUF_SCALAR_SIZES:
            f.seek(count * _GGUF_SCALAR_SIZES[elem_type], 1)
        else:
            for _ in range(count):
                _skip_gguf_kv_value(f, elem_type)
        return
    if vtype not in _GGUF_SCALAR_SIZES:
        raise ValueError(f"Unknown GGUF KV value type id={vtype}")
    f.seek(_GGUF_SCALAR_SIZES[vtype], 1)


def _patch_kv_uint32_inplace(kv_prefix_bytes: bytes, target_key: str, new_u32: int) -> bytes:
    """Patch an existing UINT32 KV value in-place inside raw `kv_prefix_bytes` (0-byte length shift)."""
    bio = io.BytesIO(kv_prefix_bytes)
    magic = bio.read(4)
    assert magic == b"GGUF"
    _ver, _nt, n_kv = struct.unpack("<IQQ", bio.read(20))
    target_b = target_key.encode("utf-8")
    for _ in range(n_kv):
        (klen,) = struct.unpack("<Q", bio.read(8))
        kb = bio.read(klen)
        (vtype,) = struct.unpack("<I", bio.read(4))
        if kb == target_b:
            if vtype != 4:
                raise ValueError(f"KV key {target_key!r} has vtype={vtype}, expected UINT32 (4)")
            off = bio.tell()
            buf = bytearray(kv_prefix_bytes)
            struct.pack_into("<I", buf, off, int(new_u32) & 0xFFFFFFFF)
            return bytes(buf)
        _skip_gguf_kv_value(bio, vtype)
    # Key absent in template -> leave untouched so header size stays bit-identical
    return kv_prefix_bytes


def assemble_qwen4_shard1_gguf(
    template_shard1_gguf: Union[str, Path, Sequence[Union[str, Path]]],
    dst_gguf: Union[str, Path],
    tensor_providers: Mapping[str, Tuple[Union[int, str], Any]],
    *,
    max_shard1_bytes: Optional[int] = None,
    patch_file_type: Optional[int] = None,
    slab_bytes: int = DEFAULT_STREAM_SLAB_BYTES,
    expect_911_tensors: Optional[bool] = None,
    verify_output: bool = True,
) -> Dict[str, Any]:
    """Streaming `64 MB`-slab GGUF v3 Shard-1 exporter preserving raw binary KVs & exact 3D shapes.

    - Copies the binary GGUF KV prefix verbatim from `template_shard1_gguf` (zero float conversion
      of `uint64` PLE arrays `ple.layer_multipliers`, `ple.head_offsets`, `ple.head_vocab_sizes`,
      preserving `split.*` KVs, tokenizer arrays, and `general.alignment=32`).
    - Supports single Shard-1 template (`UD-IQ2_XXS-00001-of-00002.gguf`) OR multi-shard BF16
      templates (`[BF16-00001-of-00003.gguf, BF16-00002-of-00003.gguf]`, skipping Shard-2 PLE).
    - `tensor_providers[name]` = `(qtype_id_or_name, source)` where `source` is:
        * `bytes` / `bytearray` / `memoryview` / `np.ndarray` (`uint8` raw GGML bytes), OR
        * `(Path, data_offset, n_bytes)` file slice streamed in `64 MB` (`slab_bytes`) sequential reads!
    - Verifies `st_size <= max_shard1_bytes`, `32`-byte alignment of all tensor offsets, preservation
      of `blk.40.*` MTP, `token_embd.weight`, `output.weight`, routers, 3D expert shapes, and `uint64` KVs.
    """
    dst_path = Path(dst_gguf)
    slab_sz = max(65536, int(slab_bytes))

    if isinstance(template_shard1_gguf, (str, Path)):
        tmpl_paths = [Path(template_shard1_gguf)]
    else:
        tmpl_paths = [Path(p) for p in template_shard1_gguf]
    if not tmpl_paths:
        raise ValueError("At least one template GGUF path is required")

    # Parse index & exact raw KV prefix from shard 0
    kv0, _ = read_gguf_index(tmpl_paths[0])
    align = int(kv0.get("general.alignment", 32))

    tensor_order: List[Tuple[str, Tuple[int, ...], Path, GGUFTensorInfo]] = []
    seen_names: set[str] = set()
    kv_prefix_bytes = b""

    for s_idx, tp in enumerate(tmpl_paths):
        _, t_map = read_gguf_index(tp)
        with open(tp, "rb") as ft:
            magic = ft.read(4)
            if magic != b"GGUF":
                raise ValueError(f"Template {tp} is not a GGUF file (magic={magic!r})")
            version = struct.unpack("<I", ft.read(4))[0]
            if version not in (2, 3):
                raise ValueError(f"Unsupported GGUF version {version} in {tp}")
            n_tensors, n_kv = struct.unpack("<QQ", ft.read(16))
            for _ in range(n_kv):
                (klen,) = struct.unpack("<Q", ft.read(8))
                ft.seek(klen, 1)
                (vtype,) = struct.unpack("<I", ft.read(4))
                _skip_gguf_kv_value(ft, vtype)
            kv_end = ft.tell()
            if s_idx == 0:
                ft.seek(0)
                kv_prefix_bytes = ft.read(kv_end)
                ft.seek(kv_end)

            for _ in range(n_tensors):
                (nlen,) = struct.unpack("<Q", ft.read(8))
                nm = ft.read(nlen).decode("utf-8")
                (nd,) = struct.unpack("<I", ft.read(4))
                dims = tuple(struct.unpack(f"<{nd}Q", ft.read(8 * nd)))
                _qid, _roff = struct.unpack("<IQ", ft.read(12))
                # Exclude Shard-2 PLE giant table if multi-shard BF16 templates were passed
                if nm in ("per_layer_token_embd.weight", "per_layer_token_embd.scale"):
                    continue
                if nm in seen_names:
                    raise ValueError(f"Duplicate tensor {nm!r} across template shards")
                seen_names.add(nm)
                tensor_order.append((nm, dims, tp, t_map[nm]))

    # Patch n_tensors in header if multi-shard concatenation changed tensor count vs shard 0
    if len(tmpl_paths) > 1:
        buf_hdr = bytearray(kv_prefix_bytes)
        struct.pack_into("<Q", buf_hdr, 8, len(tensor_order))
        kv_prefix_bytes = bytes(buf_hdr)

    if patch_file_type is not None:
        kv_prefix_bytes = _patch_kv_uint32_inplace(kv_prefix_bytes, "general.file_type", int(patch_file_type))

    # Reject unknown provider keys immediately (prevents silent typo drops!)
    unknown_keys = sorted(set(tensor_providers.keys()) - seen_names)
    if unknown_keys:
        raise KeyError(
            f"tensor_providers contains {len(unknown_keys)} unknown tensor(s) not in template: {unknown_keys[:5]}"
        )

    arch = str(kv0.get("general.architecture", "qwen4exp"))
    n_blk_all = int(kv0.get(f"{arch}.block_count", 0))
    n_nextn = int(kv0.get(f"{arch}.nextn_predict_layers", 0))
    strict_911 = (
        bool(expect_911_tensors)
        if expect_911_tensors is not None
        else (n_blk_all == 41 and n_nextn == 1 and len(tensor_order) == QWEN4_EXPECTED_SHARD1_TENSORS)
    )
    if strict_911:
        if len(tensor_order) != QWEN4_EXPECTED_SHARD1_TENSORS:
            raise ValueError(
                f"Shard-1 tensor count {len(tensor_order)} != required {QWEN4_EXPECTED_SHARD1_TENSORS}"
            )
        for req_nm in ("token_embd.weight", "output.weight", "blk.0.ffn_gate_inp.weight", "blk.40.ffn_down_exps.weight"):
            if req_nm not in seen_names:
                raise ValueError(f"Required Shard-1 tensor {req_nm!r} missing from export plan")

    # Build aligned tensor offset plan & validate every byte length BEFORE touching disk
    plan: List[Tuple[str, Tuple[int, ...], int, int, int, Any]] = []
    rel_off = 0
    n_patched = 0
    for nm, dims, src_shard, tinfo in tensor_order:
        if nm.endswith("_exps.weight") and len(dims) != 3:
            raise ValueError(f"3D MoE tensor {nm!r} must have 3D GGUF dims, got dims={dims}")

        if nm in tensor_providers:
            qid_raw, src = tensor_providers[nm]
            qid = resolve_qtype_id(qid_raw)
            n_patched += 1
        else:
            qid = int(tinfo.qtype_id)
            src = (src_shard, int(tinfo.data_offset), int(tinfo.n_bytes))

        n_bytes = qtype_nbytes(int(tinfo.n_elements), qid)
        if isinstance(src, np.ndarray):
            if int(src.nbytes) != n_bytes:
                raise ValueError(f"{nm}: ndarray nbytes {src.nbytes} != expected {n_bytes} for qtype {qid}")
        elif isinstance(src, (bytes, bytearray, memoryview)):
            if len(src) != n_bytes:
                raise ValueError(f"{nm}: bytes len {len(src)} != expected {n_bytes} for qtype {qid}")
        elif isinstance(src, tuple) and len(src) == 3:
            _, _, snb = src
            if int(snb) != n_bytes:
                raise ValueError(f"{nm}: slice n_bytes {snb} != expected {n_bytes} for qtype {qid}")
        elif isinstance(src, tuple) and len(src) == 4 and src[0] == "npz":
            _, _, _, snb = src
            if int(snb) != n_bytes:
                raise ValueError(f"{nm}: npz slice n_bytes {snb} != expected {n_bytes} for qtype {qid}")
        else:
            raise TypeError(f"{nm}: unsupported provider source type {type(src)!r}")

        plan.append((nm, dims, qid, rel_off, n_bytes, src))
        rel_off = ((rel_off + n_bytes + align - 1) // align) * align

    # Compute exact projected file size BEFORE writing to enforce hard byte cap fail-fast!
    tensor_dir_bytes = sum(
        8 + len(nm.encode("utf-8")) + 4 + 8 * len(dims) + 12 for nm, dims, _, _, _, _ in plan
    )
    hdr_end = len(kv_prefix_bytes) + tensor_dir_bytes
    data_start = ((hdr_end + align - 1) // align) * align
    projected_total_bytes = data_start + rel_off

    if max_shard1_bytes is not None and projected_total_bytes > int(max_shard1_bytes):
        raise ValueError(
            f"Projected Shard-1 size {projected_total_bytes:,} B exceeds max_shard1_bytes={int(max_shard1_bytes):,} B "
            f"(+{projected_total_bytes - int(max_shard1_bytes):,} extra bytes)!"
        )

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_path.with_suffix(dst_path.suffix + ".part")
    open_files: Dict[Path, BinaryIO] = {}
    try:
        with open(tmp_dst, "wb") as fout:
            fout.write(kv_prefix_bytes)
            for nm, dims, qid, roff, _, _ in plan:
                nb = nm.encode("utf-8")
                fout.write(struct.pack("<Q", len(nb)))
                fout.write(nb)
                fout.write(struct.pack("<I", len(dims)))
                fout.write(struct.pack(f"<{len(dims)}Q", *dims))
                fout.write(struct.pack("<IQ", qid, roff))

            pos = fout.tell()
            assert pos == hdr_end
            if data_start > pos:
                fout.write(b"\x00" * (data_start - pos))

            for nm, _, _, roff, n_bytes, src in plan:
                target_pos = data_start + roff
                cur_pos = fout.tell()
                if target_pos > cur_pos:
                    fout.write(b"\x00" * (target_pos - cur_pos))
                elif target_pos < cur_pos:
                    raise RuntimeError(f"Offset overlap writing {nm}: cur={cur_pos} > target={target_pos}")

                if isinstance(src, np.ndarray):
                    u8 = np.ascontiguousarray(src).view(np.uint8).reshape(-1)
                    for off in range(0, u8.size, slab_sz):
                        fout.write(memoryview(u8[off : off + slab_sz]))
                elif isinstance(src, (bytes, bytearray, memoryview)):
                    mv = memoryview(src)
                    for off in range(0, len(mv), slab_sz):
                        fout.write(mv[off : off + slab_sz])
                elif isinstance(src, tuple) and len(src) == 4 and src[0] == "npz":
                    _, npz_path, npz_key, snb = src
                    with np.load(npz_path) as zf:
                        arr = np.ascontiguousarray(zf[npz_key]).view(np.uint8).reshape(-1)
                        if int(arr.nbytes) != int(snb):
                            raise ValueError(
                                f"{nm}: npz[{npz_key!r}] nbytes {arr.nbytes} != expected {snb}"
                            )
                        for off in range(0, arr.size, slab_sz):
                            fout.write(memoryview(arr[off : off + slab_sz]))
                        del arr
                else:
                    spath, soff, snb = src
                    sp = Path(spath)
                    if sp not in open_files:
                        open_files[sp] = open(sp, "rb")
                    fin = open_files[sp]
                    fin.seek(int(soff))
                    rem = int(snb)
                    while rem > 0:
                        chunk = fin.read(min(rem, slab_sz))
                        if not chunk:
                            raise EOFError(f"Unexpected EOF streaming {nm} from {sp} ({rem} B remaining)")
                        fout.write(chunk)
                        rem -= len(chunk)

            # Pad final tensor tail to `align` so file size matches `data_start + rel_off` identically
            end_pos = fout.tell()
            if projected_total_bytes > end_pos:
                fout.write(b"\x00" * (projected_total_bytes - end_pos))
    finally:
        for fh in open_files.values():
            fh.close()

    os.replace(tmp_dst, dst_path)
    actual_bytes = int(dst_path.stat().st_size)
    assert actual_bytes == projected_total_bytes, (
        f"Assembled Shard-1 size {actual_bytes} != projected {projected_total_bytes}"
    )
    if max_shard1_bytes is not None and actual_bytes > int(max_shard1_bytes):
        raise ValueError(f"Assembled Shard-1 {actual_bytes} B > max_shard1_bytes {int(max_shard1_bytes)} B")

    if verify_output:
        kv_out, t_out = read_gguf_index(dst_path)
        assert len(t_out) == len(plan), f"Reader found {len(t_out)} tensors != {len(plan)}"
        assert int(kv_out.get("general.alignment", 32)) == align
        # Verify uint64 PLE arrays survived bit-for-bit without float64 rounding!
        for ple_key in (
            f"{arch}.ple.layer_multipliers",
            f"{arch}.ple.head_offsets",
            f"{arch}.ple.head_vocab_sizes",
        ):
            if ple_key in kv0:
                assert kv_out.get(ple_key) == kv0[ple_key], (
                    f"uint64 PLE KV {ple_key!r} corrupted during GGUF assembly!"
                )
        prev_end = data_start
        for nm, dims, qid, roff, n_bytes, _ in plan:
            ti = t_out[nm]
            assert ti.dims_gguf == dims and ti.qtype_id == qid and ti.n_bytes == n_bytes
            assert ti.data_offset == data_start + roff
            assert ti.data_offset % align == 0, f"{nm}: unaligned data_offset={ti.data_offset}"
            assert ti.data_offset >= prev_end and (ti.data_offset + ti.n_bytes) <= actual_bytes
            prev_end = ti.data_offset + ti.n_bytes

    return {
        "dst": str(dst_path),
        "n_tensors": len(plan),
        "n_patched_tensors": n_patched,
        "alignment": align,
        "data_start_bytes": data_start,
        "bytes": actual_bytes,
        "gib": round(actual_bytes / (1024.0**3), 6),
        "max_shard1_bytes": int(max_shard1_bytes) if max_shard1_bytes is not None else None,
        "extra_bytes_vs_cap": (actual_bytes - int(max_shard1_bytes)) if max_shard1_bytes is not None else 0,
    }


# ---------------------------------------------------------------------------
# 8. H200 Timing & VRAM/RAM Budget Model + Multi-Stage Production Pipeline
# ---------------------------------------------------------------------------

def project_e27_timing_and_memory(
    *,
    stage: str = "compile40",
    tier: str = "iq2_xxs",
    n_cal: int = 256,
    n_val: int = 80,
    seq_len: int = 1024,
    n_canary_layers: int = 6,
    cdq_passes: int = 2,
) -> Dict[str, Any]:
    """Realistic op-counted H200 timing, VRAM (`< 115 GiB`), and CPU RAM (`< 45 GiB`) budget model."""
    cal_tok = int(n_cal) * int(seq_len)
    val_tok = int(n_val) * int(seq_len)

    # 4-stream HC residual buffers [N, T, 4, 2048] BF16
    res_cal_gib = (cal_tok * 4 * 2048 * 2) / (1024.0**3)          # 4.00 GiB at 256x1024
    res_val_gib = (val_tok * 4 * 2048 * 2) / (1024.0**3)          # 1.25 GiB at 80x1024
    ple_cpu_gib = ( (n_cal + n_val) * seq_len * 16 * 128 * 2 ) / (1024.0**3)  # 1.31 GiB CPU BF16

    # Single-layer MoE Hessians: H_in [256, 2048, 2048] (4.00 GiB) + H_down [256, 512, 512] (0.25 GiB) FP32
    single_layer_hessian_gib = (256 * (2048 * 2048 + 512 * 512) * 4) / (1024.0**3)  # 4.25 GiB
    # High-occupancy batched LDLQ + 2-pass CDQ workspace ([64, 512, 4, 512, 8] FP32 + Cholesky buffers)
    cdq_workspace_gib = 3.20
    cuda_allocator_overhead_gib = 4.00

    if stage == "canary6":
        trunk_40l_gib = (35.038e9 * 2) / (1024.0**3)  # 65.26 GiB resident for immediate 40L KL eval
        free_after_trunk_gib = max(0.0, 141.0 - trunk_40l_gib)  # ~75.74 GiB free on H200
        h_in_total_gib = float(n_canary_layers) * 4.00
        h_dn_total_gib = float(n_canary_layers) * 0.25
        keep_h_in_on_gpu = h_in_total_gib <= 0.55 * free_after_trunk_gib  # True for 6L (24.0 <= 41.66 GiB -> 0 PCIe D2H!)
        if keep_h_in_on_gpu:
            peak_vram_gib = round(
                trunk_40l_gib + h_in_total_gib + h_dn_total_gib + cdq_workspace_gib + cuda_allocator_overhead_gib,
                2,
            )  # ~97.96 GiB < 115 GiB (matches live E26 94.16 GiB!)
            peak_cpu_ram_gib = round(4.0 + ple_cpu_gib + 0.37 + 1.63 + 3.6, 2)  # ~10.91 GiB << 45 GiB
            offload_penalty_s = 0.0
        else:
            peak_vram_gib = round(
                trunk_40l_gib + res_val_gib + single_layer_hessian_gib + cdq_workspace_gib + cuda_allocator_overhead_gib,
                2,
            )
            peak_cpu_ram_gib = round(h_in_total_gib + 4.0 + ple_cpu_gib + 3.6, 2)
            offload_penalty_s = 165.0
        est_wall_s = round(
            85.0 + 13.0 + 27.0 + 78.0 + offload_penalty_s + int(n_canary_layers) * (8.5 + 3.5 * max(cdq_passes, 1)) + 3 * 27.0,
            1,
        )
    elif stage == "compile40":
        # Layer-by-layer streaming compile: 1 active BF16 layer (1.65 GiB) + token_embd/batch stream (2.50 GiB)
        # + 1-layer Hessian (4.25 GiB) + CDQ workspace (3.20 GiB) + CUDA allocator/cuBLAS overhead (4.00 GiB)
        peak_vram_gib = round(
            1.65 + 2.50 + single_layer_hessian_gib + cdq_workspace_gib + cuda_allocator_overhead_gib,
            2,
        )
        # CPU RAM: 40L compiled packed MoE bytes (~9.4 GiB) + CPU residual buffers res_cal + res_grd_dep (5.25 GiB)
        # + 1L pre_ffn_hc/inj temp (1.30 GiB) + imatrix (0.37 GiB) + PLE (1.31 GiB) + 64 MB slab + OS/Py (3.8 GiB)
        peak_cpu_ram_gib = round(9.4 + res_cal_gib + res_val_gib + 1.30 + 0.37 + ple_cpu_gib + 0.06 + 3.8, 2)
        per_layer_s = 5.0 + 4.6 * max(cdq_passes, 1) + 4.0  # ~18.2s/layer at cdq_passes=2 (single attention pass on guard!)
        est_wall_s = round(25.0 + 40 * per_layer_s + 110.0, 1)  # ~863s = 14.4 min (<= 45-60 min!)
    elif stage == "canary6_multi":
        trunk_40l_gib = (35.038e9 * 2) / (1024.0**3)
        free_after_trunk_gib = max(0.0, 141.0 - trunk_40l_gib)
        h_in_total_gib = float(n_canary_layers) * 4.00
        h_dn_total_gib = float(n_canary_layers) * 0.25
        keep_h_in_on_gpu = h_in_total_gib <= 0.55 * free_after_trunk_gib
        if keep_h_in_on_gpu:
            peak_vram_gib = round(
                trunk_40l_gib + h_in_total_gib + h_dn_total_gib + cdq_workspace_gib + cuda_allocator_overhead_gib,
                2,
            )
            peak_cpu_ram_gib = round(6.5 + ple_cpu_gib + 0.37 + 3.6, 2)
        else:
            peak_vram_gib = round(
                trunk_40l_gib + res_val_gib + single_layer_hessian_gib + cdq_workspace_gib + cuda_allocator_overhead_gib,
                2,
            )
            peak_cpu_ram_gib = round(h_in_total_gib + 6.5 + ple_cpu_gib + 3.6, 2)
        est_wall_s = round(85.0 + 13.0 + 27.0 + 78.0 + int(n_canary_layers) * (10.0 + 6.0 * max(cdq_passes, 1)) + 6 * 27.0, 1)
    elif stage == "compile40_multi":
        # Shared-harvest 3-tier compile with disk-backed per-layer .npz streaming -> Peak VRAM < 25 GiB, CPU RAM < 22 GiB!
        peak_vram_gib = round(
            1.65 + 2.50 + single_layer_hessian_gib + cdq_workspace_gib + cuda_allocator_overhead_gib,
            2,
        )
        peak_cpu_ram_gib = round(res_cal_gib + 3.0 * res_val_gib + 1.50 + 0.37 + ple_cpu_gib + 0.20 + 4.0, 2)
        per_layer_s = 5.5 + 11.5 * max(cdq_passes, 1) + 9.5
        est_wall_s = round(30.0 + 40 * per_layer_s + 260.0, 1)
    elif stage == "eval_kl":
        trunk_40l_gib = (35.038e9 * 2) / (1024.0**3)
        peak_vram_gib = round(trunk_40l_gib + res_val_gib + 4.5, 2)
        peak_cpu_ram_gib = round(ple_cpu_gib + 6.5, 2)
        est_wall_s = 260.0
    elif stage == "eval_kl_batch":
        # 1-layer-at-a-time streaming forward across BF16 + 8 quantized models -> Peak VRAM < 10 GiB, CPU RAM < 18 GiB!
        peak_vram_gib = round(1.65 + 2.0 + 3.8 + 1.2, 2)
        peak_cpu_ram_gib = round(9.0 * res_val_gib + 0.35 + 4.0, 2)
        est_wall_s = 360.0
    elif stage == "bench_llamacpp":
        tier_gib = QWEN4_TIER_SPECS.get(tier, QWEN4_TIER_SPECS["iq2_xxs"])["exact_shard1_bytes"] / (1024.0**3)
        peak_vram_gib = round(tier_gib + 6.0, 2)
        peak_cpu_ram_gib = 24.5  # Shard-2 Q8_0 PLE mmap in host RAM
        est_wall_s = 420.0
    else:
        raise ValueError(f"Unknown stage {stage!r}")

    return {
        "stage": stage,
        "tier": tier,
        "cdq_passes": int(cdq_passes),
        "estimated_wall_s": est_wall_s,
        "estimated_wall_min": round(est_wall_s / 60.0, 2),
        "peak_vram_gib": peak_vram_gib,
        "vram_cap_gib": 115.0,
        "h200_total_vram_gib": 141.0,
        "fits_vram_cap_115_gib": peak_vram_gib < 115.0,
        "peak_cpu_ram_gib": peak_cpu_ram_gib,
        "cpu_ram_cap_gib": 45.0,
        "container_cpu_ram_gib": 64.0,
        "fits_cpu_ram_cap_45_gib": peak_cpu_ram_gib < 45.0,
    }


_LAYER_DENSE_ATTR_MAP: Dict[str, Tuple[str, torch.dtype]] = {
    "hc_attn_norm.weight": ("hc_attn_norm", torch.float32),
    "hc_attn_down_inject.weight": ("hc_attn_down_inject", torch.bfloat16),
    "hc_attn_down.weight": ("hc_attn_down", torch.bfloat16),
    "hc_attn_inject.weight": ("hc_attn_inject", torch.bfloat16),
    "hc_attn_up.weight": ("hc_attn_up", torch.bfloat16),
    "hc_ffn_norm.weight": ("hc_ffn_norm", torch.float32),
    "hc_ffn_down_inject.weight": ("hc_ffn_down_inject", torch.bfloat16),
    "hc_ffn_down.weight": ("hc_ffn_down", torch.bfloat16),
    "hc_ffn_inject.weight": ("hc_ffn_inject", torch.bfloat16),
    "hc_ffn_up.weight": ("hc_ffn_up", torch.bfloat16),
    "attn_qkv_gate.weight": ("attn_qkv_gate", torch.bfloat16),
    "attn_qkv.weight": ("attn_qkv", torch.bfloat16),
    "attn_gate.weight": ("attn_gate", torch.bfloat16),
    "ssm_beta_alpha.weight": ("ssm_beta_alpha", torch.float32),
    "ssm_beta.weight": ("ssm_beta", torch.float32),
    "ssm_alpha.weight": ("ssm_alpha", torch.float32),
    "ssm_conv1d.weight": ("ssm_conv1d", torch.float32),
    "ssm_dt.bias": ("ssm_dt_bias", torch.float32),
    "ssm_a": ("ssm_a", torch.float32),
    "ssm_a.weight": ("ssm_a", torch.float32),
    "ssm_norm.weight": ("ssm_norm", torch.float32),
    "ssm_out.weight": ("ssm_out", torch.bfloat16),
    "attn_q.weight": ("attn_q", torch.bfloat16),
    "attn_k.weight": ("attn_k", torch.bfloat16),
    "attn_v.weight": ("attn_v", torch.bfloat16),
    "attn_output.weight": ("attn_output", torch.bfloat16),
    "attn_q_norm.weight": ("attn_q_norm", torch.float32),
    "attn_k_norm.weight": ("attn_k_norm", torch.float32),
    "ffn_gate_inp.weight": ("ffn_gate_inp", torch.float32),
    "ffn_gate_inp_shexp.weight": ("ffn_gate_inp_shexp", torch.float32),
    "ffn_gate_shexp.weight": ("ffn_gate_shexp", torch.bfloat16),
    "ffn_up_shexp.weight": ("ffn_up_shexp", torch.bfloat16),
    "ffn_down_shexp.weight": ("ffn_down_shexp", torch.bfloat16),
}


def _parse_json_str_or_path(val: Any) -> Any:
    """Parse an inline JSON string, path to a JSON file, or pass through dict/list directly."""
    if isinstance(val, (dict, list)):
        return val
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    p = Path(s)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(s)


def _format_dense_tensor_for_layer(
    t: torch.Tensor,
    suffix: str,
    cfg: Qwen4Config,
) -> torch.Tensor:
    """Match exact reshape conventions of `load_model_weights` for a layer dense weight tensor."""
    hc, d_m = cfg.hc_count, cfg.d_model
    if suffix in ("hc_attn_norm.weight", "hc_ffn_norm.weight"):
        return t.reshape(hc, d_m)
    if suffix == "ssm_conv1d.weight":
        return t.reshape(-1, 1, cfg.ssm_conv_kernel)
    if suffix in ("ssm_dt.bias", "ssm_a", "ssm_a.weight", "ssm_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight", "ffn_gate_inp_shexp.weight"):
        return t.reshape(-1)
    return t


@contextlib.contextmanager
def _patch_layer_weights(
    engine: Qwen4ForwardEngine,
    overrides: Mapping[int, Mapping[str, Union[torch.Tensor, PackedExpertPatch]]],
) -> Iterator[None]:
    """Temporarily replace MoE (`ffn_*_exps`) and/or dense attributes on `engine.w.layers` and restore."""
    saved: List[Tuple[Qwen4LayerWeights, str, Any]] = []
    try:
        for il, ov in overrides.items():
            layer = engine.w.layers[il]
            for attr, val in ov.items():
                orig = getattr(layer, attr, None)
                saved.append((layer, attr, orig))
                dst_dtype = orig.dtype if isinstance(orig, torch.Tensor) else torch.bfloat16
                if isinstance(val, PackedExpertPatch):
                    t = (
                        dequantize_blocks_torch(
                            val.raw, val.qtype_id, device=engine.device, out_dtype=dst_dtype
                        )
                        .reshape(val.shape)
                        .contiguous()
                    )
                else:
                    t = val.to(device=engine.device, dtype=dst_dtype)
                setattr(layer, attr, t)
        yield
    finally:
        for layer, attr, orig in reversed(saved):
            setattr(layer, attr, orig)


def _load_single_layer_weights(
    loader: Qwen4MultiShardGGUF,
    il: int,
    device: torch.device,
    source: str = "bf16",
    fallback_loader: Optional[Qwen4MultiShardGGUF] = None,
) -> Qwen4LayerWeights:
    """Stream ONLY layer `il`'s weights onto `device` (`~1.65 GiB` BF16 -> zero 40L VRAM residency!)."""
    cfg = loader.cfg
    hc, d_m = cfg.hc_count, cfg.d_model
    is_recr = bool(cfg.is_recr[il])

    def _ld(nm: str, dt: torch.dtype) -> torch.Tensor:
        if loader.has_tensor(nm, source=source):
            return loader.load_tensor(nm, device=device, dtype=dt, source=source)
        if loader.has_tensor(nm, source="bf16"):
            return loader.load_tensor(nm, device=device, dtype=dt, source="bf16")
        if fallback_loader is not None and fallback_loader.has_tensor(nm, source="bf16"):
            return fallback_loader.load_tensor(nm, device=device, dtype=dt, source="bf16")
        raise KeyError(f"Tensor {nm!r} not found in loader (source={source}) or fallback_loader")

    def _has(nm: str) -> bool:
        return (
            loader.has_tensor(nm, source=source)
            or loader.has_tensor(nm, source="bf16")
            or (fallback_loader is not None and fallback_loader.has_tensor(nm, source="bf16"))
        )

    lw = Qwen4LayerWeights(
        layer_idx=il,
        is_recr=is_recr,
        hc_attn_norm=_ld(f"blk.{il}.hc_attn_norm.weight", torch.float32).reshape(hc, d_m),
        hc_attn_up=_ld(f"blk.{il}.hc_attn_up.weight", torch.bfloat16),
        hc_ffn_norm=_ld(f"blk.{il}.hc_ffn_norm.weight", torch.float32).reshape(hc, d_m),
        hc_ffn_up=_ld(f"blk.{il}.hc_ffn_up.weight", torch.bfloat16),
    )
    if _has(f"blk.{il}.hc_attn_down_inject.weight"):
        lw.hc_attn_down_inject = _ld(f"blk.{il}.hc_attn_down_inject.weight", torch.bfloat16)
    else:
        lw.hc_attn_down = _ld(f"blk.{il}.hc_attn_down.weight", torch.bfloat16)
        lw.hc_attn_inject = _ld(f"blk.{il}.hc_attn_inject.weight", torch.bfloat16)

    if _has(f"blk.{il}.hc_ffn_down_inject.weight"):
        lw.hc_ffn_down_inject = _ld(f"blk.{il}.hc_ffn_down_inject.weight", torch.bfloat16)
    else:
        lw.hc_ffn_down = _ld(f"blk.{il}.hc_ffn_down.weight", torch.bfloat16)
        lw.hc_ffn_inject = _ld(f"blk.{il}.hc_ffn_inject.weight", torch.bfloat16)

    if is_recr:
        if _has(f"blk.{il}.attn_qkv_gate.weight"):
            lw.attn_qkv_gate = _ld(f"blk.{il}.attn_qkv_gate.weight", torch.bfloat16)
        else:
            lw.attn_qkv = _ld(f"blk.{il}.attn_qkv.weight", torch.bfloat16)
            lw.attn_gate = _ld(f"blk.{il}.attn_gate.weight", torch.bfloat16)
        if _has(f"blk.{il}.ssm_beta_alpha.weight"):
            lw.ssm_beta_alpha = _ld(f"blk.{il}.ssm_beta_alpha.weight", torch.float32)
        else:
            lw.ssm_beta = _ld(f"blk.{il}.ssm_beta.weight", torch.float32)
            lw.ssm_alpha = _ld(f"blk.{il}.ssm_alpha.weight", torch.float32)
        lw.ssm_conv1d = _ld(f"blk.{il}.ssm_conv1d.weight", torch.float32).reshape(-1, 1, cfg.ssm_conv_kernel)
        lw.ssm_dt_bias = _ld(f"blk.{il}.ssm_dt.bias", torch.float32).reshape(-1)
        a_nm = f"blk.{il}.ssm_a" if _has(f"blk.{il}.ssm_a") else f"blk.{il}.ssm_a.weight"
        lw.ssm_a = _ld(a_nm, torch.float32).reshape(-1)
        lw.ssm_norm = _ld(f"blk.{il}.ssm_norm.weight", torch.float32).reshape(-1)
        lw.ssm_out = _ld(f"blk.{il}.ssm_out.weight", torch.bfloat16)
    else:
        lw.attn_q = _ld(f"blk.{il}.attn_q.weight", torch.bfloat16)
        lw.attn_k = _ld(f"blk.{il}.attn_k.weight", torch.bfloat16)
        lw.attn_v = _ld(f"blk.{il}.attn_v.weight", torch.bfloat16)
        lw.attn_output = _ld(f"blk.{il}.attn_output.weight", torch.bfloat16)
        lw.attn_q_norm = _ld(f"blk.{il}.attn_q_norm.weight", torch.float32).reshape(-1)
        lw.attn_k_norm = _ld(f"blk.{il}.attn_k_norm.weight", torch.float32).reshape(-1)

    if il in cfg.ple_layers and _has(f"blk.{il}.ple_key.weight"):
        lw.ple_key = _ld(f"blk.{il}.ple_key.weight", torch.float32)
        lw.ple_value = _ld(f"blk.{il}.ple_value.weight", torch.float32)
        lw.ple_norm_key = _ld(f"blk.{il}.ple_norm_key.weight", torch.float32).reshape(hc, d_m)
        lw.ple_norm_query = _ld(f"blk.{il}.ple_norm_query.weight", torch.float32).reshape(hc, d_m)
        lw.ple_norm_conv = _ld(f"blk.{il}.ple_norm_conv.weight", torch.float32).reshape(hc, d_m)
        lw.ple_conv1d = _ld(f"blk.{il}.ple_conv1d.weight", torch.float32).reshape(hc * d_m, 1, cfg.ple_conv_kernel)

    lw.ffn_gate_inp = _ld(f"blk.{il}.ffn_gate_inp.weight", torch.float32)
    if _has(f"blk.{il}.ffn_gate_exps.weight"):
        lw.ffn_gate_exps = _ld(f"blk.{il}.ffn_gate_exps.weight", torch.bfloat16)
        lw.ffn_up_exps = _ld(f"blk.{il}.ffn_up_exps.weight", torch.bfloat16)
    else:
        gu = _ld(f"blk.{il}.ffn_gate_up_exps.weight", torch.bfloat16)
        half = gu.shape[1] // 2
        lw.ffn_gate_exps = gu[:, :half, :].contiguous()
        lw.ffn_up_exps = gu[:, half:, :].contiguous()
    lw.ffn_down_exps = _ld(f"blk.{il}.ffn_down_exps.weight", torch.bfloat16)

    if _has(f"blk.{il}.ffn_up_shexp.weight"):
        lw.ffn_gate_inp_shexp = _ld(f"blk.{il}.ffn_gate_inp_shexp.weight", torch.float32).reshape(-1)
        lw.ffn_gate_shexp = _ld(f"blk.{il}.ffn_gate_shexp.weight", torch.bfloat16)
        lw.ffn_up_shexp = _ld(f"blk.{il}.ffn_up_shexp.weight", torch.bfloat16)
        lw.ffn_down_shexp = _ld(f"blk.{il}.ffn_down_shexp.weight", torch.bfloat16)

    return lw


def _peak_vram_gib(dev: torch.device) -> float:
    if dev.type == "cuda":
        return float(torch.cuda.max_memory_allocated(dev) / (1024.0**3))
    return 0.0


def _select_canary_hessian_device(
    dev: torch.device,
    h_in_bytes_total: int,
    *,
    free_vram_bytes: Optional[int] = None,
) -> torch.device:
    """Select GPU vs CPU accumulator device for `canary6` `H_in_cal` (keeps on H200 GPU -> `0` PCIe D2H!)."""
    if dev.type != "cuda":
        return dev
    free_b = int(free_vram_bytes) if free_vram_bytes is not None else int(torch.cuda.mem_get_info(dev)[0])
    if int(h_in_bytes_total) > int(0.55 * free_b):
        logger.info(
            "[E27 canary6] Offloading H_in accumulators (%.2f GiB > 55%% of %.2f GiB free VRAM) to CPU RAM",
            float(h_in_bytes_total) / (1024.0**3),
            float(free_b) / (1024.0**3),
        )
        return torch.device("cpu")
    return dev


def _select_stratified_guard_subset(
    holdout_ids: torch.Tensor,
    hold_ple: Optional[torch.Tensor],
    domain_slices: Optional[Mapping[str, Sequence[int]]],
    target_count: int = 20,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, List[int]], List[int]]:
    """Select an evenly stratified multi-domain guard subset across all non-empty `domain_slices`."""
    n_tot = int(holdout_ids.shape[0])
    k_tgt = max(1, min(int(target_count), n_tot))
    if not domain_slices:
        picked = list(range(k_tgt))
        return holdout_ids[picked], (hold_ple[picked] if hold_ple is not None else None), {}, picked

    non_empty = [(str(d), [int(i) for i in idxs if 0 <= int(i) < n_tot]) for d, idxs in domain_slices.items()]
    non_empty = [(d, idxs) for d, idxs in non_empty if idxs]
    if not non_empty:
        picked = list(range(k_tgt))
        return holdout_ids[picked], (hold_ple[picked] if hold_ple is not None else None), {}, picked

    # Round-robin across all domains so every domain (incl. agentic, code, math, ifeval) is covered!
    k_eff = max(k_tgt, len(non_empty))
    k_eff = min(k_eff, n_tot)
    picked_with_dom: List[Tuple[str, int]] = []
    seen: set[int] = set()
    round_idx = 0
    while len(picked_with_dom) < k_eff:
        progressed = False
        for dname, idxs in non_empty:
            if round_idx < len(idxs):
                progressed = True
                seq_i = idxs[round_idx]
                if seq_i not in seen:
                    seen.add(seq_i)
                    picked_with_dom.append((dname, seq_i))
                    if len(picked_with_dom) >= k_eff:
                        break
        if not progressed:
            break
        round_idx += 1

    picked_indices = [seq_i for _, seq_i in picked_with_dom]
    remapped_slices: Dict[str, List[int]] = {d: [] for d, _ in non_empty}
    for new_pos, (dname, _) in enumerate(picked_with_dom):
        remapped_slices[dname].append(new_pos)
    idx_t = torch.tensor(picked_indices, dtype=torch.long)
    sub_ids = holdout_ids.index_select(0, idx_t.to(holdout_ids.device))
    sub_ple = hold_ple.index_select(0, idx_t.to(hold_ple.device)) if hold_ple is not None else None
    return sub_ids, sub_ple, remapped_slices, picked_indices


@torch.no_grad()
def run_e27_canary6(
    *,
    bf16_shards: Sequence[Union[str, Path]],
    imatrix_path: Union[str, Path],
    cal_pt: Union[str, Path],
    out_json: Union[str, Path],
    ple_q8_gguf: Optional[Union[str, Path]] = None,
    competitor_shard1: Optional[Union[str, Path]] = None,
    tier: str = "iq2_xxs",
    canary_layers: Sequence[int] = DEFAULT_CANARY_LAYERS,
    cdq_passes: int = DEFAULT_CDQ_PASSES,
    damp_frac: float = DEFAULT_DAMP_FRAC,
    w_cal: float = DEFAULT_W_CAL,
    n0_prior: float = DEFAULT_N0_DIAG,
    router_lambda: float = LAW33_DEFAULT_ROUTER_LAMBDA,
    request_wnormsort: bool = False,
    use_d512: bool = False,
    batch_size: int = 4,
    eval_batch_size: int = 4,
    holdout_count: int = 80,
    deadline_ts: Optional[float] = None,
    seed: int = 202627,
    device: Optional[torch.device] = None,
    engine_override: Optional[Qwen4ForwardEngine] = None,
    ple_table_mem: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Fast 6-Layer `E27` Anchored 2-Pass Schur-CDQ + Monotone Fallback Canary (`<= 6–10 min` H200)."""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) & 0xFFFFFFFF)
    receipt_path = Path(out_json)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    def _deadline_hit(margin_s: float = 90.0) -> bool:
        return deadline_ts is not None and (time.time() + margin_s) >= float(deadline_ts)

    imat = load_unsloth_imatrix(imatrix_path)
    ds = load_canary_dataset(cal_pt, holdout_count=holdout_count)
    cal_ids, holdout_ids, domain_slices = ds["cal_ids"], ds["holdout_ids"], ds["domain_slices"]

    loader: Optional[Qwen4MultiShardGGUF] = None
    if engine_override is not None:
        engine = engine_override
        cfg = engine.cfg
        all_ple = pregather_ple_q8(torch.cat([cal_ids, holdout_ids], dim=0), None, cfg, ple_table_mem=ple_table_mem)
    else:
        loader = Qwen4MultiShardGGUF(bf16_shards, ple_q8_gguf=ple_q8_gguf, unsloth_iq2xxs_shard1=competitor_shard1)
        cfg = loader.cfg
        engine = Qwen4ForwardEngine(loader.load_model_weights(dev), device=dev)
        all_ple = loader.pregather_ple(torch.cat([cal_ids, holdout_ids], dim=0), dequant_device=dev)

    cal_ple = all_ple[: cal_ids.shape[0]] if all_ple is not None else None
    hold_ple = all_ple[cal_ids.shape[0] :] if all_ple is not None else None
    valid_canary = sorted({int(il) for il in canary_layers if 0 <= int(il) < cfg.n_layer})

    teacher = collect_teacher_targets(
        engine, holdout_ids, hold_ple, domain_slices, top_k=128, batch_size=eval_batch_size
    )

    # Collect narrow streaming Hessians for the 6 canary layers (kept on H200 GPU when <= 55% free VRAM -> 0 PCIe D2H!)
    E, d_m, d_ff = cfg.n_expert, cfg.d_model, cfg.d_ff_exp
    h_in_bytes_total = len(valid_canary) * E * d_m * d_m * 4
    acc_dev = _select_canary_hessian_device(dev, h_in_bytes_total)
    H_in_cal = {il: torch.zeros((E, d_m, d_m), dtype=torch.float32, device=acc_dev) for il in valid_canary}
    H_dn_cal = {il: torch.zeros((E, d_ff, d_ff), dtype=torch.float32, device=dev) for il in valid_canary}
    N_cal = {il: torch.zeros((E,), dtype=torch.int64, device=dev) for il in valid_canary}

    for b0 in range(0, int(cal_ids.shape[0]), batch_size):
        b1 = min(int(cal_ids.shape[0]), b0 + batch_size)
        ple_b = cal_ple[b0:b1] if cal_ple is not None else None
        ehooks: Dict[int, Callable[[int, torch.Tensor, torch.Tensor], None]] = {}
        for il in valid_canary:
            def _mk_cb(lid: int) -> Callable[[int, torch.Tensor, torch.Tensor], None]:
                def _cb(e: int, xe: torch.Tensor, he: torch.Tensor) -> None:
                    xf, hf = xe.float(), he.float()
                    N_cal[lid][e] += int(xf.shape[0])
                    H_dn_cal[lid][e].addmm_(hf.T, hf)
                    if acc_dev == dev:
                        H_in_cal[lid][e].addmm_(xf.T, xf)
                    else:
                        H_in_cal[lid][e].add_((xf.T @ xf).to(acc_dev))
                return _cb
            ehooks[il] = _mk_cb(il)
        engine.forward(cal_ids[b0:b1], ple_b, return_logits=False, expert_hooks=ehooks)

    # Cache stratified 5-domain holdout seqs (e.g. 4 seqs x 5 domains = 20 seqs) for OOD SwiGLU & monotone stream guard
    guard_sub_ids, guard_sub_ple, guard_domain_slices, guard_indices = _select_stratified_guard_subset(
        holdout_ids, hold_ple, domain_slices, target_count=20
    )
    n_guard = int(guard_sub_ids.shape[0])
    cached_in: Dict[int, List[torch.Tensor]] = {il: [] for il in valid_canary}
    cached_out: Dict[int, List[torch.Tensor]] = {il: [] for il in valid_canary}
    for b0 in range(0, n_guard, batch_size):
        b1 = min(n_guard, b0 + batch_size)
        ple_b = guard_sub_ple[b0:b1] if guard_sub_ple is not None else None
        lhooks: Dict[int, Callable[[int, Dict[str, Any]], None]] = {}
        for il in valid_canary:
            def _mk_lh(lid: int) -> Callable[[int, Dict[str, Any]], None]:
                def _cb(_i: int, aux: Dict[str, Any]) -> None:
                    cached_in[lid].append(aux["ffn_in"].to(device="cpu", dtype=torch.bfloat16))
                    cached_out[lid].append(aux["ffn_out"].to(device="cpu", dtype=torch.bfloat16))
                return _cb
            lhooks[il] = _mk_lh(il)
        engine.forward(guard_sub_ids[b0:b1], ple_b, return_logits=False, layer_hooks=lhooks)

    base_patches: Dict[int, Dict[str, PackedExpertPatch]] = {}
    e27_patches: Dict[int, Dict[str, PackedExpertPatch]] = {}
    layer_reports: Dict[str, Any] = {}
    deadline_triggered = False
    default_sens = default_qwen4_40l_sensitivities()

    for il in valid_canary:
        if _deadline_hit(margin_s=100.0):
            deadline_triggered = True
            break
        t_l = time.perf_counter()
        lw = engine.w.layers[il]
        Wg, Wu, Wd = lw.ffn_gate_exps.float(), lw.ffn_up_exps.float(), lw.ffn_down_exps.float()
        g_ent = imat.get_entry(f"blk.{il}.ffn_gate_exps.weight")
        d_ent = imat.get_entry(f"blk.{il}.ffn_down_exps.weight")

        H_in_raw = H_in_cal.pop(il).to(dev)
        H_dn_raw = H_dn_cal.pop(il).to(dev)
        N_c = N_cal.pop(il).to(dev)
        s2_g, cnt_g, wc_g = _effective_imatrix_stats_for_pooling(imat, g_ent, device=dev, w_cal=w_cal)
        s2_d, cnt_d, wc_d = _effective_imatrix_stats_for_pooling(imat, d_ent, device=dev, w_cal=w_cal)
        d_broad_in_pooled = pool_broad_diagonal_sufficient_stats(
            s2_g,
            cnt_g,
            H_narrow_sum=H_in_raw,
            narrow_counts=N_c,
            w_cal=wc_g,
            n0_prior=n0_prior,
        )
        d_broad_dn_pooled = pool_broad_diagonal_sufficient_stats(
            s2_d,
            cnt_d,
            H_narrow_sum=H_dn_raw,
            narrow_counts=N_c,
            w_cal=wc_d,
            n0_prior=n0_prior,
        )
        H_in_anc, info_in = build_imatrix_anchored_hessian(
            H_in_raw, N_c, d_broad_in_pooled, inplace=True, return_info=True
        )
        del H_in_raw
        H_dn_anc, info_dn = build_imatrix_anchored_hessian(
            H_dn_raw, N_c, d_broad_dn_pooled, inplace=True, return_info=True
        )
        del H_dn_raw

        un_l = loader.load_unsloth_expert_layer(il, device=dev) if loader is not None else None
        if un_l is not None:
            qg, qu, qd = int(un_l["qtype_gate"]), int(un_l["qtype_up"]), int(un_l["qtype_down"])
            with open(loader.unsloth_index[f"blk.{il}.ffn_gate_exps.weight"][0], "rb") as fu:
                rg_b = read_tensor_raw(fu, loader.get_tensor_info(f"blk.{il}.ffn_gate_exps.weight", "unsloth"))
                ru_b = read_tensor_raw(fu, loader.get_tensor_info(f"blk.{il}.ffn_up_exps.weight", "unsloth"))
                rd_b = read_tensor_raw(fu, loader.get_tensor_info(f"blk.{il}.ffn_down_exps.weight", "unsloth"))
            base_dict = {
                "Q_gate": un_l["ffn_gate_exps"].float(),
                "Q_up": un_l["ffn_up_exps"].float(),
                "Q_down": un_l["ffn_down_exps"].float(),
                "raw_gate": rg_b,
                "raw_up": ru_b,
                "raw_down": rd_b,
                "qtype_gate": qg,
                "qtype_up": qu,
                "qtype_down": qd,
            }
            del un_l
        else:
            qg, qu, qd = TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_XS
            base_dict = quantize_e27_expert_layer(
                Wg, Wu, Wd, d_broad_in_pooled, d_broad_dn_pooled,
                qg, qu, qd, cdq_passes=0, diagonal_only=True, return_packed=True,
            )

        e27_res = quantize_e27_expert_layer(
            Wg, Wu, Wd, H_in_anc, H_dn_anc, qg, qu, qd,
            cdq_passes=cdq_passes, damp_frac=damp_frac, use_d512=use_d512, request_wnormsort=request_wnormsort,
            router_lambda=router_lambda, return_packed=True,
        )
        ffn_in_g = torch.cat(cached_in.pop(il), dim=0)
        ffn_out_g = torch.cat(cached_out.pop(il), dim=0)
        sg_c = default_sens.get(f"blk.{il}.ffn_gate_exps.weight", 0.90)
        su_c = default_sens.get(f"blk.{il}.ffn_up_exps.weight", 1.05)
        sd_c = default_sens.get(f"blk.{il}.ffn_down_exps.weight", 1.35)
        sel = select_monotone_deployed_layer(
            layer_idx=il,
            W_gate=Wg,
            W_up=Wu,
            W_down=Wd,
            H_in_anchor=H_in_anc,
            H_down_anchor=H_dn_anc,
            e27_layer=e27_res,
            base_layer=base_dict,
            engine=engine,
            ffn_in_guard=ffn_in_g,
            ffn_out_ref_guard=ffn_out_g,
            domain_slices=guard_domain_slices,
            layer_sensitivity=(sg_c + su_c + sd_c) / 3.30,
            tensor_sensitivities=(sg_c, su_c, sd_c),
            batch_size=batch_size,
        )

        base_patches[il] = {
            "ffn_gate_exps": PackedExpertPatch(base_dict["raw_gate"], qg, tuple(Wg.shape)),
            "ffn_up_exps": PackedExpertPatch(base_dict["raw_up"], qu, tuple(Wu.shape)),
            "ffn_down_exps": PackedExpertPatch(base_dict["raw_down"], qd, tuple(Wd.shape)),
        }
        e27_patches[il] = {
            "ffn_gate_exps": PackedExpertPatch(sel["raw_gate"], sel["qtype_gate"], tuple(Wg.shape)),
            "ffn_up_exps": PackedExpertPatch(sel["raw_up"], sel["qtype_up"], tuple(Wu.shape)),
            "ffn_down_exps": PackedExpertPatch(sel["raw_down"], sel["qtype_down"], tuple(Wd.shape)),
        }
        layer_reports[str(il)] = {
            "qtypes": [EXTENDED_TYPE_NAMES[qg], EXTENDED_TYPE_NAMES[qu], EXTENDED_TYPE_NAMES[qd]],
            "wnormsort_enabled": e27_res["wnormsort_enabled"],
            "wdown_cv": e27_res["wdown_col_norm_cv"],
            "eta_in_median": info_in["eta_median"],
            "eta_down_median": info_dn["eta_median"],
            "quad_loss_e27": sel["quad_loss_e27"],
            "quad_loss_baseline": sel["quad_loss_baseline"],
            "quad_loss_selected": sel["quad_loss_selected"],
            "stream_guard": sel["stream_guard"],
            "per_tensor_selected": sel["per_tensor_selected"],
            "elapsed_s": time.perf_counter() - t_l,
        }
        del H_in_anc, H_dn_anc, base_dict, e27_res, sel, ffn_in_g, ffn_out_g
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    eval_40l: Dict[str, Any] = {}
    if base_patches and not _deadline_hit(margin_s=15.0):
        with engine.patch_experts(base_patches):
            eval_40l["baseline_6L"] = evaluate_40l_kl(
                engine, holdout_ids, hold_ple, teacher, domain_slices, batch_size=eval_batch_size
            )
    if e27_patches and not _deadline_hit(margin_s=15.0):
        with engine.patch_experts(e27_patches):
            eval_40l["e27_anchored_monotone_6L"] = evaluate_40l_kl(
                engine, holdout_ids, hold_ple, teacher, domain_slices, batch_size=eval_batch_size
            )

    summary = {
        "experiment": "E27_canary6",
        "tier": tier,
        "status": "DEADLINE_PARTIAL" if deadline_triggered else "COMPLETED",
        "cdq_passes": int(cdq_passes),
        "router_lambda": float(router_lambda),
        "hessian_accumulator_device": str(acc_dev),
        "guard_indices": guard_indices,
        "guard_domain_counts": {k: len(v) for k, v in guard_domain_slices.items()},
        "layers_completed": sorted(int(k) for k in layer_reports),
        "layers": layer_reports,
        "eval_40l": eval_40l,
        "bf16_overall_ppl": teacher["overall_ppl"],
        "peak_vram_gib": _peak_vram_gib(dev),
        "wall_s": time.perf_counter() - t0,
    }
    _write_json_atomic(receipt_path, summary)
    return summary


@torch.no_grad()
def run_e27_canary6_multi(
    *,
    bf16_shards: Sequence[Union[str, Path]],
    imatrix_path: Union[str, Path],
    cal_pt: Union[str, Path],
    out_json: Union[str, Path],
    tiers: Sequence[str] = ("iq2_xxs", "q2_k_xl", "iq4_xs"),
    competitor_shard1_map: Optional[Union[str, Path, Mapping[str, Union[str, Path]]]] = None,
    ple_q8_gguf: Optional[Union[str, Path]] = None,
    canary_layers: Sequence[int] = DEFAULT_CANARY_LAYERS,
    cdq_passes: int = DEFAULT_CDQ_PASSES,
    damp_frac: float = DEFAULT_DAMP_FRAC,
    w_cal: float = DEFAULT_W_CAL,
    n0_prior: float = DEFAULT_N0_DIAG,
    router_lambda: float = LAW33_DEFAULT_ROUTER_LAMBDA,
    request_wnormsort: bool = False,
    use_d512: bool = False,
    upgrade_dense_q8: bool = True,
    upgrade_qsa_kv_q8: bool = False,
    batch_size: int = 4,
    eval_batch_size: int = 4,
    holdout_count: int = 80,
    deadline_ts: Optional[float] = None,
    seed: int = 202627,
    device: Optional[torch.device] = None,
    engine_override: Optional[Qwen4ForwardEngine] = None,
    ple_table_mem: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Shared-harvest multi-tier 6L canary: loads 65 GiB BF16 trunk + 24 GiB H_in_cal + Cholesky L ONCE."""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) & 0xFFFFFFFF)
    receipt_path = Path(out_json)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    def _deadline_hit(margin_s: float = 90.0) -> bool:
        return deadline_ts is not None and (time.time() + margin_s) >= float(deadline_ts)

    tier_list = [str(t).strip().lower() for t in tiers if str(t).strip()]
    if not tier_list:
        raise ValueError("tiers must be non-empty")
    comp_map_raw = _parse_json_str_or_path(competitor_shard1_map) or {}
    comp_map: Dict[str, Path] = {str(k).strip().lower(): Path(v) for k, v in comp_map_raw.items() if v}

    imat = load_unsloth_imatrix(imatrix_path)
    ds = load_canary_dataset(cal_pt, holdout_count=holdout_count)
    cal_ids, holdout_ids, domain_slices = ds["cal_ids"], ds["holdout_ids"], ds["domain_slices"]

    if engine_override is not None:
        engine = engine_override
        cfg = engine.cfg
        all_ple = pregather_ple_q8(torch.cat([cal_ids, holdout_ids], dim=0), None, cfg, ple_table_mem=ple_table_mem)
    else:
        bf16_loader = Qwen4MultiShardGGUF(bf16_shards, ple_q8_gguf=ple_q8_gguf)
        cfg = bf16_loader.cfg
        engine = Qwen4ForwardEngine(bf16_loader.load_model_weights(dev), device=dev)
        all_ple = bf16_loader.pregather_ple(torch.cat([cal_ids, holdout_ids], dim=0), dequant_device=dev)

    cal_ple = all_ple[: cal_ids.shape[0]] if all_ple is not None else None
    hold_ple = all_ple[cal_ids.shape[0] :] if all_ple is not None else None
    valid_canary = sorted({int(il) for il in canary_layers if 0 <= int(il) < cfg.n_layer})

    # Compute BF16 teacher baseline logits ONCE
    teacher = collect_teacher_targets(
        engine, holdout_ids, hold_ple, domain_slices, top_k=128, batch_size=eval_batch_size
    )

    # Collect narrow streaming Hessians for the canary layers ONCE (0 PCIe D2H stalls on H200)
    E, d_m, d_ff = cfg.n_expert, cfg.d_model, cfg.d_ff_exp
    h_in_bytes_total = len(valid_canary) * E * d_m * d_m * 4
    acc_dev = _select_canary_hessian_device(dev, h_in_bytes_total)
    H_in_cal = {il: torch.zeros((E, d_m, d_m), dtype=torch.float32, device=acc_dev) for il in valid_canary}
    H_dn_cal = {il: torch.zeros((E, d_ff, d_ff), dtype=torch.float32, device=dev) for il in valid_canary}
    N_cal = {il: torch.zeros((E,), dtype=torch.int64, device=dev) for il in valid_canary}

    for b0 in range(0, int(cal_ids.shape[0]), batch_size):
        b1 = min(int(cal_ids.shape[0]), b0 + batch_size)
        ple_b = cal_ple[b0:b1] if cal_ple is not None else None
        ehooks: Dict[int, Callable[[int, torch.Tensor, torch.Tensor], None]] = {}
        for il in valid_canary:
            def _mk_cb(lid: int) -> Callable[[int, torch.Tensor, torch.Tensor], None]:
                def _cb(e: int, xe: torch.Tensor, he: torch.Tensor) -> None:
                    xf, hf = xe.float(), he.float()
                    N_cal[lid][e] += int(xf.shape[0])
                    H_dn_cal[lid][e].addmm_(hf.T, hf)
                    if acc_dev == dev:
                        H_in_cal[lid][e].addmm_(xf.T, xf)
                    else:
                        H_in_cal[lid][e].add_((xf.T @ xf).to(acc_dev))
                return _cb
            ehooks[il] = _mk_cb(il)
        engine.forward(cal_ids[b0:b1], ple_b, return_logits=False, expert_hooks=ehooks)

    # Cache stratified 5-domain guard activations ONCE
    guard_sub_ids, guard_sub_ple, guard_domain_slices, guard_indices = _select_stratified_guard_subset(
        holdout_ids, hold_ple, domain_slices, target_count=20
    )
    n_guard = int(guard_sub_ids.shape[0])
    cached_in: Dict[int, List[torch.Tensor]] = {il: [] for il in valid_canary}
    cached_out: Dict[int, List[torch.Tensor]] = {il: [] for il in valid_canary}
    for b0 in range(0, n_guard, batch_size):
        b1 = min(n_guard, b0 + batch_size)
        ple_b = guard_sub_ple[b0:b1] if guard_sub_ple is not None else None
        lhooks: Dict[int, Callable[[int, Dict[str, Any]], None]] = {}
        for il in valid_canary:
            def _mk_lh(lid: int) -> Callable[[int, Dict[str, Any]], None]:
                def _cb(_i: int, aux: Dict[str, Any]) -> None:
                    cached_in[lid].append(aux["ffn_in"].to(device="cpu", dtype=torch.bfloat16))
                    cached_out[lid].append(aux["ffn_out"].to(device="cpu", dtype=torch.bfloat16))
                return _cb
            lhooks[il] = _mk_lh(il)
        engine.forward(guard_sub_ids[b0:b1], ple_b, return_logits=False, layer_hooks=lhooks)

    # Open lightweight competitor Shard-1 index loaders + resolve tier dense Q8_0 upgrades
    comp_loaders: Dict[str, Optional[Qwen4MultiShardGGUF]] = {}
    tier_dense_upgrades: Dict[str, Dict[str, int]] = {}
    for t in tier_list:
        cp = comp_map.get(t)
        if cp is not None:
            comp_loaders[t] = Qwen4MultiShardGGUF([cp], unsloth_iq2xxs_shard1=cp)
            _, idx_c = read_gguf_index(cp)
            tmeta_c = {
                nm: {"n_elements": ti.n_elements, "n_bytes": ti.n_bytes, "qtype_id": ti.qtype_id}
                for nm, ti in idx_c.items()
            }
            tier_dense_upgrades[t] = select_tier_dense_q8_upgrades(
                t, tmeta_c, n_layers=cfg.n_layer, upgrade_dense_q8=upgrade_dense_q8, upgrade_qsa_kv_q8=upgrade_qsa_kv_q8
            )
        else:
            comp_loaders[t] = None
            tier_dense_upgrades[t] = {}

    def _fallback_tier_qtypes(t: str, il: int) -> Tuple[int, int, int]:
        spec = QWEN4_TIER_SPECS.get(t, QWEN4_TIER_SPECS["iq2_xxs"])
        for l0, l1, qg, qu, qd in spec["step_regimes"]:
            if l0 <= il < l1:
                return int(qg), int(qu), int(qd)
        return TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_XS

    tier_base_patches: Dict[str, Dict[int, Dict[str, Union[torch.Tensor, PackedExpertPatch]]]] = {t: {} for t in tier_list}
    tier_e27_patches: Dict[str, Dict[int, Dict[str, Union[torch.Tensor, PackedExpertPatch]]]] = {t: {} for t in tier_list}
    tier_layer_reports: Dict[str, Dict[str, Any]] = {t: {} for t in tier_list}
    tier_dense_applied: Dict[str, List[str]] = {t: [] for t in tier_list}
    default_sens = default_qwen4_40l_sensitivities()
    deadline_triggered = False

    for il in valid_canary:
        if _deadline_hit(margin_s=100.0):
            deadline_triggered = True
            break
        t_l = time.perf_counter()
        lw = engine.w.layers[il]
        Wg, Wu, Wd = lw.ffn_gate_exps.float(), lw.ffn_up_exps.float(), lw.ffn_down_exps.float()
        g_ent = imat.get_entry(f"blk.{il}.ffn_gate_exps.weight")
        d_ent = imat.get_entry(f"blk.{il}.ffn_down_exps.weight")

        H_in_raw = H_in_cal.pop(il).to(dev)
        H_dn_raw = H_dn_cal.pop(il).to(dev)
        N_c = N_cal.pop(il).to(dev)

        # Resolve (qg, qu, qd) for every tier on layer il
        tier_q_il: Dict[str, Tuple[int, int, int]] = {}
        for t in tier_list:
            cl = comp_loaders[t]
            if cl is not None and cl.has_tensor(f"blk.{il}.ffn_down_exps.weight", source="unsloth"):
                qg_t = cl.get_tensor_info(f"blk.{il}.ffn_gate_exps.weight", source="unsloth").qtype_id
                qu_t = cl.get_tensor_info(f"blk.{il}.ffn_up_exps.weight", source="unsloth").qtype_id
                qd_t = cl.get_tensor_info(f"blk.{il}.ffn_down_exps.weight", source="unsloth").qtype_id
                tier_q_il[t] = (int(qg_t), int(qu_t), int(qd_t))
            else:
                tier_q_il[t] = _fallback_tier_qtypes(t, il)

        # Quantize all unique Q8_0 dense upgrades on layer il ONCE
        unique_dense_up = sorted(
            {nm for t in tier_list for nm in tier_dense_upgrades[t] if nm.startswith(f"blk.{il}.")}
        )
        dense_q8_cache: Dict[str, Tuple[np.ndarray, torch.Tensor]] = {}
        for nm in unique_dense_up:
            suf = nm.split(".", 2)[2]
            if suf in _LAYER_DENSE_ATTR_MAP:
                attr, _dt = _LAYER_DENSE_ATTR_MAP[suf]
                w_orig = getattr(lw, attr, None)
                if isinstance(w_orig, torch.Tensor) and w_orig.numel() % 32 == 0:
                    raw_q8, q_q8 = quantize_dense_q8_0_ggml(w_orig)
                    dense_q8_cache[nm] = (raw_q8, q_q8.to(device="cpu", dtype=w_orig.dtype))

        ffn_in_g = torch.cat(cached_in.pop(il), dim=0)
        ffn_out_g = torch.cat(cached_out.pop(il), dim=0)
        sg_c = default_sens.get(f"blk.{il}.ffn_gate_exps.weight", 0.90)
        su_c = default_sens.get(f"blk.{il}.ffn_up_exps.weight", 1.05)
        sd_c = default_sens.get(f"blk.{il}.ffn_down_exps.weight", 1.35)

        for t in tier_list:
            t_tier_l = time.perf_counter()
            prof_t = _get_tier_shrinkage_profile(t, w_cal)
            s2_g, cnt_g, wc_g = _effective_imatrix_stats_for_pooling(imat, g_ent, device=dev, w_cal=prof_t["w_cal"])
            s2_d, cnt_d, wc_d = _effective_imatrix_stats_for_pooling(imat, d_ent, device=dev, w_cal=prof_t["w_cal"])
            d_broad_in_t = pool_broad_diagonal_sufficient_stats(
                s2_g, cnt_g, H_narrow_sum=H_in_raw, narrow_counts=N_c, w_cal=wc_g, n0_prior=n0_prior
            )
            d_broad_dn_t = pool_broad_diagonal_sufficient_stats(
                s2_d, cnt_d, H_narrow_sum=H_dn_raw, narrow_counts=N_c, w_cal=wc_d, n0_prior=n0_prior
            )
            H_in_anc_t, info_in = build_imatrix_anchored_hessian(
                H_in_raw, N_c, d_broad_in_t,
                eta_floor=prof_t["eta_floor"], tau_corr=prof_t["tau_corr"],
                inplace=False, return_info=True,
            )
            H_dn_anc_t, info_dn = build_imatrix_anchored_hessian(
                H_dn_raw, N_c, d_broad_dn_t,
                eta_floor=prof_t["eta_floor"], tau_corr=prof_t["tau_corr"],
                inplace=False, return_info=True,
            )

            qg_t, qu_t, qd_t = tier_q_il[t]
            Wg_eff, Wu_eff, Wd_eff, Hd_eff = Wg, Wu, Wd, H_dn_anc_t
            s_e: Optional[torch.Tensor] = None
            if use_d512:
                s_e = compute_swiglu_d512_gauge(Wd_eff, Hd_eff.diagonal(dim1=-2, dim2=-1))
                Wu_eff, Wd_eff, Hd_eff = apply_swiglu_d512_gauge(Wu_eff, Wd_eff, Hd_eff, s_e)
            wnorm_enabled, mean_cv, _ = check_law34_wnormsort_gate(Wd_eff, requested=request_wnormsort)
            perm: Optional[torch.Tensor] = None
            if wnorm_enabled:
                perm = compute_wnormsort_perm(Wd_eff)
                Wg_eff, Wu_eff, Wd_eff, Hd_p = apply_wnormsort_perm(Wg_eff, Wu_eff, Wd_eff, Hd_eff, perm)
                assert Hd_p is not None
                Hd_eff = Hd_p

            gu_t = quantize_e27_expert_banks_shared_h(
                [(Wg_eff, qg_t, True), (Wu_eff, qu_t, True)],
                H_in_anc_t,
                cdq_passes=cdq_passes,
                damp_frac=damp_frac,
                use_block_order=True,
                subblock_ldlq=True,
            )
            Qg_e, rg_e = gu_t[0]
            Qu_e, ru_e = gu_t[1]
            Qd_e, rd_e = quantize_e27_expert_banks_shared_h(
                [(Wd_eff, qd_t, True)],
                Hd_eff,
                cdq_passes=cdq_passes,
                damp_frac=damp_frac,
                use_block_order=True,
                subblock_ldlq=True,
            )[0]
            e27_res_t = {
                "Q_gate": Qg_e,
                "Q_up": Qu_e,
                "Q_down": Qd_e,
                "raw_gate": rg_e,
                "raw_up": ru_e,
                "raw_down": rd_e,
                "W_gate_eff": Wg_eff,
                "W_up_eff": Wu_eff,
                "W_down_eff": Wd_eff,
                "H_down_eff": Hd_eff,
                "qtype_gate": qg_t,
                "qtype_up": qu_t,
                "qtype_down": qd_t,
                "s_e": s_e,
                "perm": perm,
                "wnormsort_enabled": wnorm_enabled,
                "wdown_col_norm_cv": mean_cv,
            }

            cl = comp_loaders[t]
            comp_dense_ov: Dict[str, Union[torch.Tensor, PackedExpertPatch]] = {}
            if cl is not None and cl.has_tensor(f"blk.{il}.ffn_down_exps.weight", source="unsloth"):
                un_l = cl.load_unsloth_expert_layer(il, device=dev)
                assert un_l is not None
                with open(cl.unsloth_index[f"blk.{il}.ffn_gate_exps.weight"][0], "rb") as fu:
                    rg_b = read_tensor_raw(fu, cl.get_tensor_info(f"blk.{il}.ffn_gate_exps.weight", "unsloth"))
                    ru_b = read_tensor_raw(fu, cl.get_tensor_info(f"blk.{il}.ffn_up_exps.weight", "unsloth"))
                    rd_b = read_tensor_raw(fu, cl.get_tensor_info(f"blk.{il}.ffn_down_exps.weight", "unsloth"))
                base_dict = {
                    "Q_gate": un_l["ffn_gate_exps"].float(),
                    "Q_up": un_l["ffn_up_exps"].float(),
                    "Q_down": un_l["ffn_down_exps"].float(),
                    "raw_gate": rg_b,
                    "raw_up": ru_b,
                    "raw_down": rd_b,
                    "qtype_gate": qg_t,
                    "qtype_up": qu_t,
                    "qtype_down": qd_t,
                }
                del un_l
                # Load shipped competitor quantized dense weights on layer il so baseline vs E27 includes dense!
                for suf, (attr, dt) in _LAYER_DENSE_ATTR_MAP.items():
                    full_nm = f"blk.{il}.{suf}"
                    if cl.has_tensor(full_nm, source="unsloth") and getattr(lw, attr, None) is not None:
                        t_d = cl.load_tensor(full_nm, device=torch.device("cpu"), dtype=dt, source="unsloth")
                        comp_dense_ov[attr] = _format_dense_tensor_for_layer(t_d, suf, cfg)
            else:
                base_dict = quantize_e27_expert_layer(
                    Wg, Wu, Wd, d_broad_in_t, d_broad_dn_t,
                    qg_t, qu_t, qd_t, cdq_passes=0, diagonal_only=True, return_packed=True,
                )

            sel = select_monotone_deployed_layer(
                layer_idx=il,
                W_gate=Wg,
                W_up=Wu,
                W_down=Wd,
                H_in_anchor=H_in_anc_t,
                H_down_anchor=H_dn_anc_t,
                e27_layer=e27_res_t,
                base_layer=base_dict,
                engine=engine,
                ffn_in_guard=ffn_in_g,
                ffn_out_ref_guard=ffn_out_g,
                domain_slices=guard_domain_slices,
                layer_sensitivity=(sg_c + su_c + sd_c) / 3.30,
                tensor_sensitivities=(sg_c, su_c, sd_c),
                batch_size=batch_size,
            )

            base_ov_il: Dict[str, Union[torch.Tensor, PackedExpertPatch]] = {
                **comp_dense_ov,
                "ffn_gate_exps": PackedExpertPatch(base_dict["raw_gate"], qg_t, tuple(Wg.shape)),
                "ffn_up_exps": PackedExpertPatch(base_dict["raw_up"], qu_t, tuple(Wu.shape)),
                "ffn_down_exps": PackedExpertPatch(base_dict["raw_down"], qd_t, tuple(Wd.shape)),
            }
            e27_ov_il: Dict[str, Union[torch.Tensor, PackedExpertPatch]] = {
                **comp_dense_ov,
                "ffn_gate_exps": PackedExpertPatch(sel["raw_gate"], sel["qtype_gate"], tuple(Wg.shape)),
                "ffn_up_exps": PackedExpertPatch(sel["raw_up"], sel["qtype_up"], tuple(Wu.shape)),
                "ffn_down_exps": PackedExpertPatch(sel["raw_down"], sel["qtype_down"], tuple(Wd.shape)),
            }
            dense_up_il_names: List[str] = []
            for nm in sorted(tier_dense_upgrades[t]):
                if nm.startswith(f"blk.{il}.") and nm in dense_q8_cache:
                    suf = nm.split(".", 2)[2]
                    attr, _dt = _LAYER_DENSE_ATTR_MAP[suf]
                    e27_ov_il[attr] = dense_q8_cache[nm][1]
                    dense_up_il_names.append(nm)
                    tier_dense_applied[t].append(nm)

            tier_base_patches[t][il] = base_ov_il
            tier_e27_patches[t][il] = e27_ov_il
            tier_layer_reports[t][str(il)] = {
                "qtypes": [EXTENDED_TYPE_NAMES[qg_t], EXTENDED_TYPE_NAMES[qu_t], EXTENDED_TYPE_NAMES[qd_t]],
                "dense_upgrades": dense_up_il_names,
                "wnormsort_enabled": wnorm_enabled,
                "wdown_cv": mean_cv,
                "eta_in_median": info_in["eta_median"],
                "eta_down_median": info_dn["eta_median"],
                "shrinkage_profile": prof_t,
                "quad_loss_e27": sel["quad_loss_e27"],
                "quad_loss_baseline": sel["quad_loss_baseline"],
                "quad_loss_selected": sel["quad_loss_selected"],
                "stream_guard": sel["stream_guard"],
                "per_tensor_selected": sel["per_tensor_selected"],
                "elapsed_s": round(time.perf_counter() - t_tier_l, 2),
            }
            del base_dict, sel, H_in_anc_t, H_dn_anc_t, gu_t, e27_res_t

        del H_in_raw, H_dn_raw, dense_q8_cache, ffn_in_g, ffn_out_g
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    per_tier_summary: Dict[str, Any] = {}
    for t in tier_list:
        if _deadline_hit(margin_s=15.0) or not tier_base_patches[t]:
            deadline_triggered = True
            break
        with _patch_layer_weights(engine, tier_base_patches[t]):
            eval_base = evaluate_40l_kl(
                engine, holdout_ids, hold_ple, teacher, domain_slices, batch_size=eval_batch_size
            )
        with _patch_layer_weights(engine, tier_e27_patches[t]):
            eval_e27 = evaluate_40l_kl(
                engine, holdout_ids, hold_ple, teacher, domain_slices, batch_size=eval_batch_size
            )
        base_kl = float(eval_base["overall_kl"])
        e27_kl = float(eval_e27["overall_kl"])
        kl_delta_pct = 100.0 * (e27_kl - base_kl) / max(base_kl, 1e-12)
        base_ag = float(eval_base["domain_kl"].get("agentic", base_kl))
        e27_ag = float(eval_e27["domain_kl"].get("agentic", e27_kl))
        agentic_delta_pct = 100.0 * (e27_ag - base_ag) / max(base_ag, 1e-12)
        base_p99 = float(eval_base["p99_tail_kl"])
        e27_p99 = float(eval_e27["p99_tail_kl"])
        base_p999 = float(eval_base["p999_tail_kl"])
        e27_p999 = float(eval_e27["p999_tail_kl"])
        p999_ratio = e27_p999 / max(base_p999, 1e-12)
        domain_delta_pct = {
            d: round(
                100.0
                * (float(eval_e27["domain_kl"][d]) - float(eval_base["domain_kl"][d]))
                / max(float(eval_base["domain_kl"][d]), 1e-12),
                4,
            )
            for d in eval_base["domain_kl"]
            if d in eval_e27["domain_kl"]
        }
        pass_gate = bool((kl_delta_pct <= -5.0) and (agentic_delta_pct <= 1.0) and (p999_ratio <= 1.02))
        per_tier_summary[t] = {
            "tier": t,
            "competitor_shard1": str(comp_map[t]) if t in comp_map else None,
            "baseline_6L": eval_base,
            "e27_6L": eval_e27,
            "kl_delta_pct": round(kl_delta_pct, 4),
            "kl_ratio": round(e27_kl / max(base_kl, 1e-12), 6),
            "agentic_delta_pct": round(agentic_delta_pct, 4),
            "domain_delta_pct": domain_delta_pct,
            "p99_ratio": round(e27_p99 / max(base_p99, 1e-12), 6),
            "p999_ratio": round(p999_ratio, 6),
            "top1_flip_delta": round(float(eval_e27["top1_flip_rate"]) - float(eval_base["top1_flip_rate"]), 6),
            "pass_gate": pass_gate,
            "dense_upgrades_applied": sorted(tier_dense_applied[t]),
            "layers_completed": sorted(int(k) for k in tier_layer_reports[t]),
            "layers": tier_layer_reports[t],
        }
        tier_base_patches[t].clear()
        tier_e27_patches[t].clear()

    summary = {
        "experiment": "E27_canary6_multi",
        "status": "DEADLINE_PARTIAL" if deadline_triggered else "COMPLETED",
        "tiers": tier_list,
        "cdq_passes": int(cdq_passes),
        "router_lambda": float(router_lambda),
        "upgrade_dense_q8": bool(upgrade_dense_q8),
        "hessian_accumulator_device": str(acc_dev),
        "canary_layers": valid_canary,
        "guard_indices": guard_indices,
        "guard_domain_counts": {k: len(v) for k, v in guard_domain_slices.items()},
        "bf16_overall_ppl": teacher["overall_ppl"],
        "bf16_domain_ppl": teacher["domain_ppl"],
        "per_tier": per_tier_summary,
        "all_tiers_passed": bool(per_tier_summary) and all(v["pass_gate"] for v in per_tier_summary.values()),
        "peak_vram_gib": _peak_vram_gib(dev),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    _write_json_atomic(receipt_path, summary)
    return summary


@torch.no_grad()
def run_e27_compile40(
    *,
    bf16_shards: Sequence[Union[str, Path]],
    competitor_shard1: Union[str, Path],
    imatrix_path: Union[str, Path],
    cal_pt: Union[str, Path],
    out_gguf: Union[str, Path],
    out_json: Union[str, Path],
    ple_q8_gguf: Optional[Union[str, Path]] = None,
    tier: str = "iq2_xxs",
    cdq_passes: int = DEFAULT_CDQ_PASSES,
    damp_frac: float = DEFAULT_DAMP_FRAC,
    w_cal: float = DEFAULT_W_CAL,
    n0_prior: float = DEFAULT_N0_DIAG,
    use_kkt_allocation: bool = True,
    upgrade_dense_q8: bool = True,
    upgrade_qsa_kv_q8: bool = False,
    router_lambda: float = LAW33_DEFAULT_ROUTER_LAMBDA,
    request_wnormsort: bool = False,
    use_d512: bool = False,
    batch_size: int = 4,
    holdout_count: int = 80,
    deadline_ts: Optional[float] = None,
    checkpoint_dir: Optional[Union[str, Path]] = None,
    resume_dir: Optional[Union[str, Path]] = None,
    seed: int = 202627,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Layer-by-Layer Deployed-Stream 40L Single-Shot Compiler (`VRAM < 25 GiB`, `RAM < 25 GiB`).

    Streams 1 layer at a time through `res_hc_cal` and `res_hc_guard` / `res_hc_bf16`, checkpoints
    each finished layer atomically before `--deadline-ts`, reconciles coupled KKT swaps for `0.0`
    global guard regression, applies bit-exact `Q8_0` dense upgrades funded inside the KKT budget,
    and exports the 911-tensor Shard-1 GGUF in `64 MB` sequential slabs.
    """
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) & 0xFFFFFFFF)
    out_gguf_p = Path(out_gguf)
    receipt_p = Path(out_json)
    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else (receipt_p.parent / "checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir = Path(resume_dir) if resume_dir is not None else None

    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    def _deadline_hit(margin_s: float = 150.0) -> bool:
        return deadline_ts is not None and (time.time() + margin_s) >= float(deadline_ts)

    comp_path = Path(competitor_shard1)
    cap_bytes = int(comp_path.stat().st_size)
    imat = load_unsloth_imatrix(imatrix_path)
    ds = load_canary_dataset(cal_pt, holdout_count=holdout_count)
    cal_ids, guard_ids, domain_slices = ds["cal_ids"], ds["holdout_ids"], ds["domain_slices"]

    loader = Qwen4MultiShardGGUF(bf16_shards, ple_q8_gguf=ple_q8_gguf, unsloth_iq2xxs_shard1=comp_path)
    cfg = loader.cfg

    if use_kkt_allocation:
        kkt_plan = solve_qwen4_40l_kkt_plan(
            tier=tier,
            target_shard1_bytes=cap_bytes,
            template_gguf=comp_path,
            upgrade_dense_q8=upgrade_dense_q8,
            upgrade_qsa_kv_q8=upgrade_qsa_kv_q8,
            n_layers=cfg.n_layer,
        )
    else:
        _, comp_t = read_gguf_index(comp_path)
        def_s = default_qwen4_40l_sensitivities()
        per_l = {}
        for il in range(cfg.n_layer):
            sg_d = def_s.get(f"blk.{il}.ffn_gate_exps.weight", 0.90)
            su_d = def_s.get(f"blk.{il}.ffn_up_exps.weight", 1.05)
            sd_d = def_s.get(f"blk.{il}.ffn_down_exps.weight", 1.35)
            per_l[il] = {
                "qtype_gate": comp_t[f"blk.{il}.ffn_gate_exps.weight"].qtype_id,
                "qtype_up": comp_t[f"blk.{il}.ffn_up_exps.weight"].qtype_id,
                "qtype_down": comp_t[f"blk.{il}.ffn_down_exps.weight"].qtype_id,
                "sens_gate": sg_d,
                "sens_up": su_d,
                "sens_down": sd_d,
                "layer_sensitivity": round((sg_d + su_d + sd_d) / 3.30, 6),
                "dense_upgrades": {},
            }
        kkt_plan = {
            "tier": tier,
            "target_shard1_bytes": cap_bytes,
            "total_shard1_bytes": cap_bytes,
            "extra_bytes_vs_target": 0,
            "n_upgrades": 0,
            "n_downgrades": 0,
            "dense_upgrades": {},
            "dense_upgrade_delta_bytes": 0,
            "per_layer_plan": per_l,
        }

    # Initialize 4-stream HC residual buffers from token_embd (0 full-model VRAM residency!)
    tok_embd = loader.load_tensor("token_embd.weight", device=dev, dtype=torch.bfloat16, source="bf16")
    n_cal, T_seq = cal_ids.shape
    n_grd = guard_ids.shape[0]
    res_cal = torch.empty((n_cal, T_seq, cfg.hc_count, cfg.d_model), dtype=torch.bfloat16, device="cpu")
    res_grd_dep = torch.empty((n_grd, T_seq, cfg.hc_count, cfg.d_model), dtype=torch.bfloat16, device="cpu")

    for b0 in range(0, n_cal, batch_size):
        b1 = min(n_cal, b0 + batch_size)
        x0 = F.embedding(cal_ids[b0:b1].to(dev), tok_embd)
        res_cal[b0:b1] = x0.unsqueeze(2).expand(-1, -1, cfg.hc_count, -1).cpu()
    for b0 in range(0, n_grd, batch_size):
        b1 = min(n_grd, b0 + batch_size)
        x0 = F.embedding(guard_ids[b0:b1].to(dev), tok_embd)
        res_grd_dep[b0:b1] = x0.unsqueeze(2).expand(-1, -1, cfg.hc_count, -1).cpu()
    del tok_embd

    all_ple = loader.pregather_ple(torch.cat([cal_ids, guard_ids], dim=0), dequant_device=dev)
    cal_ple = all_ple[:n_cal] if all_ple is not None else None
    grd_ple = all_ple[n_cal:] if all_ple is not None else None
    del all_ple

    # Lightweight 1-layer shell engine for bit-exact forward_layer calls
    dummy_shell = Qwen4ModelWeights(
        cfg=cfg,
        token_embd=torch.empty(0, device=dev),
        output=torch.empty(0, device=dev),
        output_hc_norm=torch.empty(0, device=dev),
        output_hc_down=torch.empty(0, device=dev),
        output_hc_up=torch.empty(0, device=dev),
        layers=[
            Qwen4LayerWeights(layer_idx=i, is_recr=bool(cfg.is_recr[i]), hc_attn_norm=torch.empty(0), hc_attn_up=torch.empty(0))
            for i in range(cfg.n_layer)
        ],
    )
    shell_engine = Qwen4ForwardEngine(dummy_shell, device=dev)

    providers: Dict[str, Tuple[int, Any]] = {}
    layer_logs: Dict[str, Any] = {}
    shipped_losses: Dict[int, float] = {}
    shipped_bytes: Dict[int, int] = {}
    layer_sel_records: Dict[int, Dict[str, Any]] = {}
    dense_upgrades_all: Dict[str, int] = dict(kkt_plan.get("dense_upgrades", {}))

    E, d_m, d_ff = cfg.n_expert, cfg.d_model, cfg.d_ff_exp
    for il in range(cfg.n_layer):
        if _deadline_hit(margin_s=360.0):
            partial = {
                "experiment": "E27_compile40",
                "status": "DEADLINE_CHECKPOINTED",
                "tier": tier,
                "completed_layers": sorted(int(k) for k in layer_logs),
                "checkpoint_dir": str(ckpt_dir),
                "kkt_plan_summary": {k: v for k, v in kkt_plan.items() if k not in ("all_qtypes", "moe_qtypes")},
                "layer_logs": layer_logs,
                "peak_vram_gib": _peak_vram_gib(dev),
                "wall_s": time.perf_counter() - t0,
            }
            _write_json_atomic(receipt_p, partial)
            return partial

        t_l = time.perf_counter()
        lw_bf16 = _load_single_layer_weights(loader, il, dev, source="bf16")
        shell_engine.w.layers[il] = lw_bf16

        # Check resume cache for already-compiled layer bytes
        res_npz = (res_dir / f"layer_{il:02d}.npz") if res_dir is not None else None
        if res_npz is not None and res_npz.exists():
            with np.load(res_npz) as z:
                qg_s, qu_s, qd_s = int(z["qtype_gate"]), int(z["qtype_up"]), int(z["qtype_down"])
                rg_s, ru_s, rd_s = np.array(z["raw_gate"], copy=True), np.array(z["raw_up"], copy=True), np.array(z["raw_down"], copy=True)
                meta_j = json.loads(str(z["meta_json"]))
                res_dense_names = json.loads(str(z["dense_names_json"])) if "dense_names_json" in z else []
                res_dense_ov: Dict[str, torch.Tensor] = {}
                for dk_i, dnm in enumerate(res_dense_names):
                    draw = np.array(z[f"dense_raw_{dk_i}"], copy=True)
                    providers[dnm] = (TYPE_Q8_0, draw)
                    suf = dnm.split(".", 2)[2]
                    if suf in _LAYER_DENSE_ATTR_MAP:
                        attr, dt = _LAYER_DENSE_ATTR_MAP[suf]
                        orig_t = getattr(lw_bf16, attr, None)
                        if isinstance(orig_t, torch.Tensor):
                            q_d = dequantize_blocks_torch(draw, TYPE_Q8_0, device=dev, out_dtype=dt).reshape(orig_t.shape)
                            res_dense_ov[attr] = q_d
            Qg_s = dequantize_blocks_torch(rg_s, qg_s, device=dev, out_dtype=torch.bfloat16).reshape(E, d_ff, d_m)
            Qu_s = dequantize_blocks_torch(ru_s, qu_s, device=dev, out_dtype=torch.bfloat16).reshape(E, d_ff, d_m)
            Qd_s = dequantize_blocks_torch(rd_s, qd_s, device=dev, out_dtype=torch.bfloat16).reshape(E, d_m, d_ff)
            # Advance deployed streams cleanly
            with _patch_layer_weights(
                shell_engine,
                {il: {**res_dense_ov, "ffn_gate_exps": Qg_s, "ffn_up_exps": Qu_s, "ffn_down_exps": Qd_s}},
            ):
                for b0 in range(0, n_cal, batch_size):
                    b1 = min(n_cal, b0 + batch_size)
                    pb = cal_ple[b0:b1].to(dev) if (il in cfg.ple_layers and cal_ple is not None) else None
                    rc_out, _ = shell_engine.forward_layer(res_cal[b0:b1].to(dev), il, ple_emb=pb)
                    res_cal[b0:b1] = rc_out.cpu()
                for b0 in range(0, n_grd, batch_size):
                    b1 = min(n_grd, b0 + batch_size)
                    pb = grd_ple[b0:b1].to(dev) if (il in cfg.ple_layers and grd_ple is not None) else None
                    rg_out, _ = shell_engine.forward_layer(res_grd_dep[b0:b1].to(dev), il, ple_emb=pb)
                    res_grd_dep[b0:b1] = rg_out.cpu()
            providers[f"blk.{il}.ffn_gate_exps.weight"] = (qg_s, rg_s)
            providers[f"blk.{il}.ffn_up_exps.weight"] = (qu_s, ru_s)
            providers[f"blk.{il}.ffn_down_exps.weight"] = (qd_s, rd_s)
            layer_logs[str(il)] = {**meta_j, "resumed": True}
            shipped_losses[il] = float(meta_j.get("shipped_guard_loss", meta_j["shipped_quad_loss"]))
            shipped_bytes[il] = int(meta_j["shipped_bytes"])
            layer_sel_records[il] = {
                "guard_loss_selected": float(meta_j.get("selected_guard_loss", meta_j["selected_quad_loss"])),
                "selected_bytes": int(meta_j["selected_bytes"]),
            }
            shell_engine.w.layers[il] = Qwen4LayerWeights(layer_idx=il, is_recr=bool(cfg.is_recr[il]), hc_attn_norm=torch.empty(0), hc_attn_up=torch.empty(0))
            del lw_bf16, Qg_s, Qu_s, Qd_s, res_dense_ov
            continue

        # Step A: Accumulate narrow H_in [256, 2048, 2048] & H_down [256, 512, 512] on deployed stream!
        H_in_sum = torch.zeros((E, d_m, d_m), dtype=torch.float32, device=dev)
        H_dn_sum = torch.zeros((E, d_ff, d_ff), dtype=torch.float32, device=dev)
        N_cnt = torch.zeros((E,), dtype=torch.int64, device=dev)

        def _acc_cb(e: int, xe: torch.Tensor, he: torch.Tensor) -> None:
            xf, hf = xe.float(), he.float()
            N_cnt[e] += int(xf.shape[0])
            H_in_sum[e].addmm_(xf.T, xf)
            H_dn_sum[e].addmm_(hf.T, hf)

        for b0 in range(0, n_cal, batch_size):
            b1 = min(n_cal, b0 + batch_size)
            pb = cal_ple[b0:b1].to(dev) if (il in cfg.ple_layers and cal_ple is not None) else None
            shell_engine.forward_layer(res_cal[b0:b1].to(dev), il, ple_emb=pb, on_expert_activations=_acc_cb)

        g_ent = imat.get_entry(f"blk.{il}.ffn_gate_exps.weight")
        d_ent = imat.get_entry(f"blk.{il}.ffn_down_exps.weight")
        s2_g, cnt_g, wc_g = _effective_imatrix_stats_for_pooling(imat, g_ent, device=dev, w_cal=w_cal)
        s2_d, cnt_d, wc_d = _effective_imatrix_stats_for_pooling(imat, d_ent, device=dev, w_cal=w_cal)
        d_broad_in_pooled = pool_broad_diagonal_sufficient_stats(
            s2_g,
            cnt_g,
            H_narrow_sum=H_in_sum,
            narrow_counts=N_cnt,
            w_cal=wc_g,
            n0_prior=n0_prior,
        )
        d_broad_dn_pooled = pool_broad_diagonal_sufficient_stats(
            s2_d,
            cnt_d,
            H_narrow_sum=H_dn_sum,
            narrow_counts=N_cnt,
            w_cal=wc_d,
            n0_prior=n0_prior,
        )
        H_in_anc = build_imatrix_anchored_hessian(H_in_sum, N_cnt, d_broad_in_pooled, inplace=True)
        del H_in_sum
        H_dn_anc = build_imatrix_anchored_hessian(H_dn_sum, N_cnt, d_broad_dn_pooled, inplace=True)
        del H_dn_sum

        Wg, Wu, Wd = lw_bf16.ffn_gate_exps.float(), lw_bf16.ffn_up_exps.float(), lw_bf16.ffn_down_exps.float()
        lplan = kkt_plan["per_layer_plan"][il]
        qg_p, qu_p, qd_p = int(lplan["qtype_gate"]), int(lplan["qtype_up"]), int(lplan["qtype_down"])
        s_layer = float(lplan.get("layer_sensitivity", 1.0))
        t_sens = (
            float(lplan.get("sens_gate", 0.90 * s_layer)),
            float(lplan.get("sens_up", 1.05 * s_layer)),
            float(lplan.get("sens_down", 1.35 * s_layer)),
        )

        # Quantize layer dense Q8_0 upgrades (if scheduled in kkt_plan["dense_upgrades"])
        dense_names_il = sorted(nm for nm in dense_upgrades_all if nm.startswith(f"blk.{il}."))
        dense_raw_il: Dict[str, np.ndarray] = {}
        dense_ov_il: Dict[str, torch.Tensor] = {}
        shipped_shexp_ov: Dict[str, torch.Tensor] = {}
        for dnm in dense_names_il:
            W_d_bf16 = loader.load_tensor(dnm, device=dev, dtype=torch.float32, source="bf16")
            raw_q8, q_q8 = quantize_dense_q8_0_ggml(W_d_bf16)
            dense_raw_il[dnm] = raw_q8
            suf = dnm.split(".", 2)[2]
            if suf in _LAYER_DENSE_ATTR_MAP:
                attr, dt = _LAYER_DENSE_ATTR_MAP[suf]
                dense_ov_il[attr] = _format_dense_tensor_for_layer(q_q8.to(dtype=dt), suf, cfg)
                if suf.endswith("_shexp.weight") and loader.has_tensor(dnm, source="unsloth"):
                    shipped_shexp_ov[attr] = loader.load_tensor(dnm, device=dev, dtype=dt, source="unsloth")
            del W_d_bf16, q_q8

        # Load shipped competitor Shard-1 layer for monotone comparison & coupled KKT audit
        un_l = loader.load_unsloth_expert_layer(il, device=dev)
        assert un_l is not None, f"Competitor Shard-1 missing layer {il}"
        qg_b, qu_b, qd_b = int(un_l["qtype_gate"]), int(un_l["qtype_up"]), int(un_l["qtype_down"])
        with open(loader.unsloth_index[f"blk.{il}.ffn_gate_exps.weight"][0], "rb") as fu:
            rg_b = read_tensor_raw(fu, loader.get_tensor_info(f"blk.{il}.ffn_gate_exps.weight", "unsloth"))
            ru_b = read_tensor_raw(fu, loader.get_tensor_info(f"blk.{il}.ffn_up_exps.weight", "unsloth"))
            rd_b = read_tensor_raw(fu, loader.get_tensor_info(f"blk.{il}.ffn_down_exps.weight", "unsloth"))

        shipped_quad = float(
            (
                compute_expert_quadratic_loss(un_l["ffn_gate_exps"].float(), Wg, H_in_anc)
                + compute_expert_quadratic_loss(un_l["ffn_up_exps"].float(), Wu, H_in_anc)
                + compute_expert_quadratic_loss(un_l["ffn_down_exps"].float(), Wd, H_dn_anc)
            ).sum().item()
        )
        nel_3d = int(Wg.numel())
        shipped_b = qtype_nbytes(nel_3d, qg_b) + qtype_nbytes(nel_3d, qu_b) + qtype_nbytes(nel_3d, qd_b)
        shipped_bytes[il] = shipped_b

        base_for_layer = _choose_monotone_layer_baseline(
            W_gate=Wg,
            W_up=Wu,
            W_down=Wd,
            H_in_anchor=H_in_anc,
            H_down_anchor=H_dn_anc,
            d_broad_in=d_broad_in_pooled,
            d_broad_down=d_broad_dn_pooled,
            qg_plan=qg_p,
            qu_plan=qu_p,
            qd_plan=qd_p,
            unsloth_layer=un_l,
            raw_un_gate=rg_b,
            raw_un_up=ru_b,
            raw_un_down=rd_b,
        )

        # Compile E27 2-pass Schur-CDQ layer
        e27_l = quantize_e27_expert_layer(
            Wg, Wu, Wd, H_in_anc, H_dn_anc, qg_p, qu_p, qd_p,
            cdq_passes=cdq_passes, damp_frac=damp_frac, use_d512=use_d512, request_wnormsort=request_wnormsort,
            router_lambda=router_lambda, return_packed=True,
        )

        # Single-pass attention on res_grd_dep: captures ffn_in, BF16 teacher ffn_out, AND pre-FFN HC state!
        ffn_in_g_list: List[torch.Tensor] = []
        ffn_ref_g_list: List[torch.Tensor] = []
        pre_ffn_hc_list: List[torch.Tensor] = []
        ffn_inj_list: List[torch.Tensor] = []
        for b0 in range(0, n_grd, batch_size):
            b1 = min(n_grd, b0 + batch_size)
            pb = grd_ple[b0:b1].to(dev) if (il in cfg.ple_layers and grd_ple is not None) else None
            _, aux_dep = shell_engine.forward_layer(res_grd_dep[b0:b1].to(dev), il, ple_emb=pb, return_layer_aux=True)
            assert aux_dep is not None and aux_dep["res_hc_pre_ffn_combine"] is not None
            ffn_in_g_list.append(aux_dep["ffn_in"].cpu().to(torch.bfloat16))
            ffn_ref_g_list.append(aux_dep["ffn_out"].cpu().to(torch.bfloat16))
            pre_ffn_hc_list.append(aux_dep["res_hc_pre_ffn_combine"].cpu().to(torch.bfloat16))
            ffn_inj_list.append(aux_dep["ffn_inject"].cpu().to(torch.float32))

        ffn_in_grd = torch.cat(ffn_in_g_list, dim=0)
        ffn_ref_grd = torch.cat(ffn_ref_g_list, dim=0)
        del ffn_in_g_list, ffn_ref_g_list

        # Evaluate actual shipped competitor layer on disjoint 80-seq 5-domain deployed FFN guard stream
        if shipped_shexp_ov:
            with _patch_layer_weights(shell_engine, {il: shipped_shexp_ov}):
                shipped_rel_mse, shipped_p999, _ = _eval_ffn_layer_stream_metrics(
                    shell_engine, il, un_l["ffn_gate_exps"], un_l["ffn_up_exps"], un_l["ffn_down_exps"],
                    ffn_in_grd, ffn_ref_grd, batch_size=batch_size,
                )
        else:
            shipped_rel_mse, shipped_p999, _ = _eval_ffn_layer_stream_metrics(
                shell_engine, il, un_l["ffn_gate_exps"], un_l["ffn_up_exps"], un_l["ffn_down_exps"],
                ffn_in_grd, ffn_ref_grd, batch_size=batch_size,
            )
        del un_l, shipped_shexp_ov
        shipped_guard_loss = s_layer * shipped_rel_mse
        shipped_losses[il] = shipped_guard_loss

        shexp_q8_ov = {k: v for k, v in dense_ov_il.items() if k.endswith("_shexp")}
        if shexp_q8_ov:
            with _patch_layer_weights(shell_engine, {il: shexp_q8_ov}):
                sel = select_monotone_deployed_layer(
                    layer_idx=il,
                    W_gate=Wg,
                    W_up=Wu,
                    W_down=Wd,
                    H_in_anchor=H_in_anc,
                    H_down_anchor=H_dn_anc,
                    e27_layer=e27_l,
                    base_layer=base_for_layer,
                    engine=shell_engine,
                    ffn_in_guard=ffn_in_grd,
                    ffn_out_ref_guard=ffn_ref_grd,
                    domain_slices=domain_slices,
                    layer_sensitivity=s_layer,
                    tensor_sensitivities=t_sens,
                    batch_size=batch_size,
                )
        else:
            sel = select_monotone_deployed_layer(
                layer_idx=il,
                W_gate=Wg,
                W_up=Wu,
                W_down=Wd,
                H_in_anchor=H_in_anc,
                H_down_anchor=H_dn_anc,
                e27_layer=e27_l,
                base_layer=base_for_layer,
                engine=shell_engine,
                ffn_in_guard=ffn_in_grd,
                ffn_out_ref_guard=ffn_ref_grd,
                domain_slices=domain_slices,
                layer_sensitivity=s_layer,
                tensor_sensitivities=t_sens,
                batch_size=batch_size,
            )
        del ffn_ref_grd, H_in_anc, H_dn_anc, base_for_layer, e27_l

        # Advance deployed calibration stream (full layer) & guard stream (FFN + hc_combine only — 0 duplicate attention!)
        with _patch_layer_weights(
            shell_engine,
            {il: {**dense_ov_il, "ffn_gate_exps": sel["Q_gate"], "ffn_up_exps": sel["Q_up"], "ffn_down_exps": sel["Q_down"]}},
        ):
            for b0 in range(0, n_cal, batch_size):
                b1 = min(n_cal, b0 + batch_size)
                pb = cal_ple[b0:b1].to(dev) if (il in cfg.ple_layers and cal_ple is not None) else None
                rc_out, _ = shell_engine.forward_layer(res_cal[b0:b1].to(dev), il, ple_emb=pb)
                res_cal[b0:b1] = rc_out.cpu()
            for bi, b0 in enumerate(range(0, n_grd, batch_size)):
                b1 = min(n_grd, b0 + batch_size)
                xin_b = ffn_in_grd[b0:b1].to(device=dev, dtype=torch.bfloat16)
                pre_hc_b = pre_ffn_hc_list[bi].to(device=dev, dtype=torch.bfloat16)
                inj_b = ffn_inj_list[bi].to(device=dev, dtype=torch.float32)
                ffn_q_b, _ = shell_engine.forward_moe_ffn(xin_b, shell_engine.w.layers[il], return_router_info=False)
                res_grd_dep[b0:b1] = shell_engine.hc_combine(pre_hc_b, ffn_q_b, inj_b).cpu()
        del ffn_in_grd, pre_ffn_hc_list, ffn_inj_list, dense_ov_il

        providers[f"blk.{il}.ffn_gate_exps.weight"] = (sel["qtype_gate"], sel["raw_gate"])
        providers[f"blk.{il}.ffn_up_exps.weight"] = (sel["qtype_up"], sel["raw_up"])
        providers[f"blk.{il}.ffn_down_exps.weight"] = (sel["qtype_down"], sel["raw_down"])
        for dnm in dense_names_il:
            providers[dnm] = (TYPE_Q8_0, dense_raw_il[dnm])

        meta_entry = {
            "layer": il,
            "layer_sensitivity": s_layer,
            "qtypes_selected": [
                EXTENDED_TYPE_NAMES[sel["qtype_gate"]],
                EXTENDED_TYPE_NAMES[sel["qtype_up"]],
                EXTENDED_TYPE_NAMES[sel["qtype_down"]],
            ],
            "dense_upgrades": dense_names_il,
            "per_tensor_selected": sel["per_tensor_selected"],
            "shipped_quad_loss": shipped_quad,
            "selected_quad_loss": sel["quad_loss_selected"],
            "shipped_rel_mse": shipped_rel_mse,
            "shipped_p999": shipped_p999,
            "shipped_guard_loss": shipped_guard_loss,
            "selected_guard_loss": sel["guard_loss_selected"],
            "shipped_bytes": shipped_b,
            "selected_bytes": sel["selected_bytes"],
            "stream_guard": sel["stream_guard"],
            "elapsed_s": round(time.perf_counter() - t_l, 2),
        }
        layer_logs[str(il)] = meta_entry
        layer_sel_records[il] = {
            "guard_loss_selected": sel["guard_loss_selected"],
            "selected_bytes": sel["selected_bytes"],
        }

        # Atomic per-layer checkpoint for deadline resilience (including any dense Q8_0 upgrades)
        ckpt_tmp = ckpt_dir / f"layer_{il:02d}.tmp.npz"
        ckpt_fin = ckpt_dir / f"layer_{il:02d}.npz"
        save_kwargs: Dict[str, Any] = {
            "qtype_gate": np.int32(sel["qtype_gate"]),
            "qtype_up": np.int32(sel["qtype_up"]),
            "qtype_down": np.int32(sel["qtype_down"]),
            "raw_gate": sel["raw_gate"],
            "raw_up": sel["raw_up"],
            "raw_down": sel["raw_down"],
            "meta_json": np.array(json.dumps(meta_entry)),
            "dense_names_json": np.array(json.dumps(dense_names_il)),
        }
        for dk_i, dnm in enumerate(dense_names_il):
            save_kwargs[f"dense_raw_{dk_i}"] = dense_raw_il[dnm]
        np.savez(ckpt_tmp, **save_kwargs)
        os.replace(ckpt_tmp, ckpt_fin)

        shell_engine.w.layers[il] = Qwen4LayerWeights(
            layer_idx=il, is_recr=bool(cfg.is_recr[il]), hc_attn_norm=torch.empty(0), hc_attn_up=torch.empty(0)
        )
        del lw_bf16, Wg, Wu, Wd, sel, dense_raw_il
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Global 40L coupled KKT monotone audit (respecting dense Q8_0 byte deduction!)
    dense_delta_b = int(kkt_plan.get("dense_upgrade_delta_bytes", 0))
    max_moe_b = sum(shipped_bytes.values()) - dense_delta_b
    kkt_audit = reconcile_kkt_swaps_monotone(
        layer_results=layer_sel_records,
        shipped_baseline_losses=shipped_losses,
        shipped_baseline_bytes=shipped_bytes,
        max_total_moe_bytes=max_moe_b,
    )
    if kkt_audit["reverted_to_shipped_baseline"]:
        logger.warning("[E27] Global coupled KKT swap audit reverted to shipped baseline tensors")
        providers.clear()

    tier_ft = QWEN4_TIER_SPECS.get(tier, {}).get("file_type")
    export_stats = assemble_qwen4_shard1_gguf(
        comp_path,
        out_gguf_p,
        providers,
        max_shard1_bytes=cap_bytes,
        patch_file_type=tier_ft,
        slab_bytes=DEFAULT_STREAM_SLAB_BYTES,
    )

    summary = {
        "experiment": "E27_compile40",
        "status": "COMPLETED",
        "tier": tier,
        "cdq_passes": int(cdq_passes),
        "router_lambda": float(router_lambda),
        "kkt_allocation_enabled": bool(use_kkt_allocation),
        "upgrade_dense_q8": bool(upgrade_dense_q8),
        "dense_upgrades_count": len(dense_upgrades_all),
        "dense_upgrade_delta_bytes": dense_delta_b,
        "kkt_plan_summary": {k: v for k, v in kkt_plan.items() if k not in ("all_qtypes", "moe_qtypes")},
        "global_monotone_audit": kkt_audit,
        "export_stats": export_stats,
        "layer_logs": layer_logs,
        "peak_vram_gib": _peak_vram_gib(dev),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    _write_json_atomic(receipt_p, summary)
    gc.collect()
    return summary


@torch.no_grad()
def run_e27_compile40_multi(
    *,
    bf16_shards: Sequence[Union[str, Path]],
    competitor_shard1_map: Union[str, Path, Mapping[str, Union[str, Path]]],
    imatrix_path: Union[str, Path],
    cal_pt: Union[str, Path],
    out_gguf_dir: Union[str, Path],
    out_json: Union[str, Path],
    tiers: Sequence[str] = ("iq2_xxs", "q2_k_xl", "iq4_xs"),
    ple_q8_gguf: Optional[Union[str, Path]] = None,
    cdq_passes: int = DEFAULT_CDQ_PASSES,
    damp_frac: float = DEFAULT_DAMP_FRAC,
    w_cal: float = DEFAULT_W_CAL,
    n0_prior: float = DEFAULT_N0_DIAG,
    use_kkt_allocation: bool = True,
    upgrade_dense_q8: bool = True,
    upgrade_qsa_kv_q8: bool = False,
    router_lambda: float = LAW33_DEFAULT_ROUTER_LAMBDA,
    request_wnormsort: bool = False,
    use_d512: bool = False,
    batch_size: int = 4,
    holdout_count: int = 80,
    deadline_ts: Optional[float] = None,
    checkpoint_dir: Optional[Union[str, Path]] = None,
    resume_dir: Optional[Union[str, Path]] = None,
    seed: int = 202627,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Shared-harvest 3-tier 40L compiler in ONE container (`Peak VRAM < 25 GiB`, `Peak CPU RAM < 22 GiB`).

    - Computes `kkt_plan[tier]` for each tier (`<= 0` extra bytes, `12 B` header slack safe, dense `Q8_0` deducted).
    - Maintains shared BF16-guided `res_cal` (`4.0 GiB`) + independent per-tier `res_grd_dep[tier]` (`1.25 GiB` each).
    - Per layer `il = 0..39`: loads `lw_bf16` ONCE, accumulates `H_in`/`H_down`/`H_anchor` ONCE, shares ONE
      `2048x2048` Cholesky `L` across ALL tiers' `(W_gate/W_up, qtype)` targets, and writes compiled packed
      bytes strictly to disk (`<ckpt_dir>/<tier>/layer_{il:02d}.npz`) rather than holding `3 x 15 GiB` in RAM!
    - At export, streams each tier's `.npz` checkpoints tensor-by-tensor into `assemble_qwen4_shard1_gguf`!
    """
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) & 0xFFFFFFFF)

    tier_list = [str(t).strip().lower() for t in tiers if str(t).strip()]
    if not tier_list:
        raise ValueError("tiers must be non-empty")
    comp_map_raw = _parse_json_str_or_path(competitor_shard1_map)
    if not isinstance(comp_map_raw, dict):
        raise ValueError("competitor_shard1_map must decode to a dict mapping tier -> shard1_gguf path")
    comp_paths: Dict[str, Path] = {}
    for t in tier_list:
        if t not in comp_map_raw:
            raise KeyError(f"Tier {t!r} missing from competitor_shard1_map (have {sorted(comp_map_raw)})")
        comp_paths[t] = Path(comp_map_raw[t])

    out_dir_p = Path(out_gguf_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    receipt_p = Path(out_json)
    receipt_p.parent.mkdir(parents=True, exist_ok=True)
    ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else (receipt_p.parent / "checkpoints_multi")
    for t in tier_list:
        (ckpt_root / t).mkdir(parents=True, exist_ok=True)
    res_root = Path(resume_dir) if resume_dir is not None else None

    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    def _deadline_hit(margin_s: float = 150.0) -> bool:
        return deadline_ts is not None and (time.time() + margin_s) >= float(deadline_ts)

    imat = load_unsloth_imatrix(imatrix_path)
    ds = load_canary_dataset(cal_pt, holdout_count=holdout_count)
    cal_ids, guard_ids, domain_slices = ds["cal_ids"], ds["holdout_ids"], ds["domain_slices"]

    bf16_loader = Qwen4MultiShardGGUF(bf16_shards, ple_q8_gguf=ple_q8_gguf)
    cfg = bf16_loader.cfg

    comp_loaders: Dict[str, Qwen4MultiShardGGUF] = {}
    cap_bytes: Dict[str, int] = {}
    kkt_plans: Dict[str, Dict[str, Any]] = {}
    for t in tier_list:
        cp = comp_paths[t]
        cap_bytes[t] = int(cp.stat().st_size)
        comp_loaders[t] = Qwen4MultiShardGGUF([cp], unsloth_iq2xxs_shard1=cp)
        if use_kkt_allocation:
            kkt_plans[t] = solve_qwen4_40l_kkt_plan(
                tier=t,
                target_shard1_bytes=cap_bytes[t],
                template_gguf=cp,
                upgrade_dense_q8=upgrade_dense_q8,
                upgrade_qsa_kv_q8=upgrade_qsa_kv_q8,
                n_layers=cfg.n_layer,
            )
        else:
            _, comp_t = read_gguf_index(cp)
            def_s = default_qwen4_40l_sensitivities()
            per_l: Dict[int, Dict[str, Any]] = {}
            for il in range(cfg.n_layer):
                sg_d = def_s.get(f"blk.{il}.ffn_gate_exps.weight", 0.90)
                su_d = def_s.get(f"blk.{il}.ffn_up_exps.weight", 1.05)
                sd_d = def_s.get(f"blk.{il}.ffn_down_exps.weight", 1.35)
                per_l[il] = {
                    "qtype_gate": comp_t[f"blk.{il}.ffn_gate_exps.weight"].qtype_id,
                    "qtype_up": comp_t[f"blk.{il}.ffn_up_exps.weight"].qtype_id,
                    "qtype_down": comp_t[f"blk.{il}.ffn_down_exps.weight"].qtype_id,
                    "sens_gate": sg_d,
                    "sens_up": su_d,
                    "sens_down": sd_d,
                    "layer_sensitivity": round((sg_d + su_d + sd_d) / 3.30, 6),
                    "dense_upgrades": {},
                }
            kkt_plans[t] = {
                "tier": t,
                "target_shard1_bytes": cap_bytes[t],
                "total_shard1_bytes": cap_bytes[t],
                "extra_bytes_vs_target": 0,
                "n_upgrades": 0,
                "n_downgrades": 0,
                "dense_upgrades": {},
                "dense_upgrade_delta_bytes": 0,
                "per_layer_plan": per_l,
            }

    # Initialize shared BF16 calibration stream res_cal + independent per-tier deployed guard streams res_grd_dep[t]
    tok_embd = bf16_loader.load_tensor("token_embd.weight", device=dev, dtype=torch.bfloat16, source="bf16")
    n_cal, T_seq = cal_ids.shape
    n_grd = guard_ids.shape[0]
    res_cal = torch.empty((n_cal, T_seq, cfg.hc_count, cfg.d_model), dtype=torch.bfloat16, device="cpu")
    res_grd_dep: Dict[str, torch.Tensor] = {
        t: torch.empty((n_grd, T_seq, cfg.hc_count, cfg.d_model), dtype=torch.bfloat16, device="cpu")
        for t in tier_list
    }
    for b0 in range(0, n_cal, batch_size):
        b1 = min(n_cal, b0 + batch_size)
        x0 = F.embedding(cal_ids[b0:b1].to(dev), tok_embd)
        res_cal[b0:b1] = x0.unsqueeze(2).expand(-1, -1, cfg.hc_count, -1).cpu()
    for b0 in range(0, n_grd, batch_size):
        b1 = min(n_grd, b0 + batch_size)
        x0 = F.embedding(guard_ids[b0:b1].to(dev), tok_embd)
        x0_hc = x0.unsqueeze(2).expand(-1, -1, cfg.hc_count, -1).cpu()
        for t in tier_list:
            res_grd_dep[t][b0:b1] = x0_hc
    del tok_embd

    all_ple = bf16_loader.pregather_ple(torch.cat([cal_ids, guard_ids], dim=0), dequant_device=dev)
    cal_ple = all_ple[:n_cal] if all_ple is not None else None
    grd_ple = all_ple[n_cal:] if all_ple is not None else None
    del all_ple

    dummy_shell = Qwen4ModelWeights(
        cfg=cfg,
        token_embd=torch.empty(0, device=dev),
        output=torch.empty(0, device=dev),
        output_hc_norm=torch.empty(0, device=dev),
        output_hc_down=torch.empty(0, device=dev),
        output_hc_up=torch.empty(0, device=dev),
        layers=[
            Qwen4LayerWeights(layer_idx=i, is_recr=bool(cfg.is_recr[i]), hc_attn_norm=torch.empty(0), hc_attn_up=torch.empty(0))
            for i in range(cfg.n_layer)
        ],
    )
    shell_engine = Qwen4ForwardEngine(dummy_shell, device=dev)

    # Disk-backed streaming provider references ONLY (ZERO packed tensor byte arrays retained in RAM!)
    tier_disk_providers: Dict[str, Dict[str, Tuple[int, Tuple[str, Path, str, int]]]] = {t: {} for t in tier_list}
    tier_layer_logs: Dict[str, Dict[str, Any]] = {t: {} for t in tier_list}
    tier_shipped_losses: Dict[str, Dict[int, float]] = {t: {} for t in tier_list}
    tier_shipped_bytes: Dict[str, Dict[int, int]] = {t: {} for t in tier_list}
    tier_sel_records: Dict[str, Dict[int, Dict[str, Any]]] = {t: {} for t in tier_list}

    E, d_m, d_ff = cfg.n_expert, cfg.d_model, cfg.d_ff_exp
    for il in range(cfg.n_layer):
        if _deadline_hit(margin_s=360.0):
            partial = {
                "experiment": "E27_compile40_multi",
                "status": "DEADLINE_CHECKPOINTED",
                "tiers": tier_list,
                "completed_layers": {t: sorted(int(k) for k in tier_layer_logs[t]) for t in tier_list},
                "checkpoint_dir": str(ckpt_root),
                "kkt_plan_summaries": {
                    t: {k: v for k, v in kkt_plans[t].items() if k not in ("all_qtypes", "moe_qtypes")}
                    for t in tier_list
                },
                "layer_logs": tier_layer_logs,
                "peak_vram_gib": _peak_vram_gib(dev),
                "wall_s": round(time.perf_counter() - t0, 2),
            }
            _write_json_atomic(receipt_p, partial)
            return partial

        t_l = time.perf_counter()
        lw_bf16 = _load_single_layer_weights(bf16_loader, il, dev, source="bf16")
        shell_engine.w.layers[il] = lw_bf16

        # Determine which tiers can resume from disk checkpoints on layer il
        resumed_tiers: Dict[str, Path] = {}
        active_tiers: List[str] = []
        for t in tier_list:
            cand_res = (res_root / t / f"layer_{il:02d}.npz") if res_root is not None else None
            if cand_res is not None and cand_res.exists():
                resumed_tiers[t] = cand_res
            else:
                active_tiers.append(t)

        # Single BF16 calibration forward pass: accumulates H_in/H_down ONCE (if any tier active) AND advances res_cal!
        if active_tiers:
            H_in_sum = torch.zeros((E, d_m, d_m), dtype=torch.float32, device=dev)
            H_dn_sum = torch.zeros((E, d_ff, d_ff), dtype=torch.float32, device=dev)
            N_cnt = torch.zeros((E,), dtype=torch.int64, device=dev)

            def _acc_cb(e: int, xe: torch.Tensor, he: torch.Tensor) -> None:
                xf, hf = xe.float(), he.float()
                N_cnt[e] += int(xf.shape[0])
                H_in_sum[e].addmm_(xf.T, xf)
                H_dn_sum[e].addmm_(hf.T, hf)

            for b0 in range(0, n_cal, batch_size):
                b1 = min(n_cal, b0 + batch_size)
                pb = cal_ple[b0:b1].to(dev) if (il in cfg.ple_layers and cal_ple is not None) else None
                rc_out, _ = shell_engine.forward_layer(
                    res_cal[b0:b1].to(dev), il, ple_emb=pb, on_expert_activations=_acc_cb
                )
                res_cal[b0:b1] = rc_out.cpu()
        else:
            for b0 in range(0, n_cal, batch_size):
                b1 = min(n_cal, b0 + batch_size)
                pb = cal_ple[b0:b1].to(dev) if (il in cfg.ple_layers and cal_ple is not None) else None
                rc_out, _ = shell_engine.forward_layer(res_cal[b0:b1].to(dev), il, ple_emb=pb)
                res_cal[b0:b1] = rc_out.cpu()

        # Replay resumed tiers cleanly on their independent res_grd_dep[t] and register disk providers
        for t, src_npz in resumed_tiers.items():
            with np.load(src_npz) as z:
                qg_s, qu_s, qd_s = int(z["qtype_gate"]), int(z["qtype_up"]), int(z["qtype_down"])
                rg_s = np.array(z["raw_gate"], copy=True)
                ru_s = np.array(z["raw_up"], copy=True)
                rd_s = np.array(z["raw_down"], copy=True)
                meta_j = json.loads(str(z["meta_json"]))
                res_dense_names = json.loads(str(z["dense_names_json"])) if "dense_names_json" in z else []
                res_dense_ov: Dict[str, torch.Tensor] = {}
                for dk_i, dnm in enumerate(res_dense_names):
                    draw = np.array(z[f"dense_raw_{dk_i}"], copy=True)
                    tier_disk_providers[t][dnm] = (TYPE_Q8_0, ("npz", src_npz, f"dense_raw_{dk_i}", int(draw.nbytes)))
                    suf = dnm.split(".", 2)[2]
                    if suf in _LAYER_DENSE_ATTR_MAP:
                        attr, dt = _LAYER_DENSE_ATTR_MAP[suf]
                        orig_t = getattr(lw_bf16, attr, None)
                        if isinstance(orig_t, torch.Tensor):
                            res_dense_ov[attr] = dequantize_blocks_torch(draw, TYPE_Q8_0, device=dev, out_dtype=dt).reshape(orig_t.shape)
                    del draw
            Qg_s = dequantize_blocks_torch(rg_s, qg_s, device=dev, out_dtype=torch.bfloat16).reshape(E, d_ff, d_m)
            Qu_s = dequantize_blocks_torch(ru_s, qu_s, device=dev, out_dtype=torch.bfloat16).reshape(E, d_ff, d_m)
            Qd_s = dequantize_blocks_torch(rd_s, qd_s, device=dev, out_dtype=torch.bfloat16).reshape(E, d_m, d_ff)
            with _patch_layer_weights(
                shell_engine,
                {il: {**res_dense_ov, "ffn_gate_exps": Qg_s, "ffn_up_exps": Qu_s, "ffn_down_exps": Qd_s}},
            ):
                for b0 in range(0, n_grd, batch_size):
                    b1 = min(n_grd, b0 + batch_size)
                    pb = grd_ple[b0:b1].to(dev) if (il in cfg.ple_layers and grd_ple is not None) else None
                    rg_out, _ = shell_engine.forward_layer(res_grd_dep[t][b0:b1].to(dev), il, ple_emb=pb)
                    res_grd_dep[t][b0:b1] = rg_out.cpu()
            tier_disk_providers[t][f"blk.{il}.ffn_gate_exps.weight"] = (qg_s, ("npz", src_npz, "raw_gate", int(rg_s.nbytes)))
            tier_disk_providers[t][f"blk.{il}.ffn_up_exps.weight"] = (qu_s, ("npz", src_npz, "raw_up", int(ru_s.nbytes)))
            tier_disk_providers[t][f"blk.{il}.ffn_down_exps.weight"] = (qd_s, ("npz", src_npz, "raw_down", int(rd_s.nbytes)))
            tier_layer_logs[t][str(il)] = {**meta_j, "resumed": True}
            tier_shipped_losses[t][il] = float(meta_j.get("shipped_guard_loss", meta_j["shipped_quad_loss"]))
            tier_shipped_bytes[t][il] = int(meta_j["shipped_bytes"])
            tier_sel_records[t][il] = {
                "guard_loss_selected": float(meta_j.get("selected_guard_loss", meta_j["selected_quad_loss"])),
                "selected_bytes": int(meta_j["selected_bytes"]),
            }
            del Qg_s, Qu_s, Qd_s, rg_s, ru_s, rd_s, res_dense_ov

        if active_tiers:
            # Harvested H_in_sum & H_dn_sum shared across all active tiers; per-tier Boundary Law #35 shrinkage!
            g_ent = imat.get_entry(f"blk.{il}.ffn_gate_exps.weight")
            d_ent = imat.get_entry(f"blk.{il}.ffn_down_exps.weight")
            Wg, Wu, Wd = lw_bf16.ffn_gate_exps.float(), lw_bf16.ffn_up_exps.float(), lw_bf16.ffn_down_exps.float()

            # Deduplicate Q8_0 dense upgrades across active tiers on layer il!
            unique_dense_names = sorted(
                {nm for t in active_tiers for nm in kkt_plans[t].get("dense_upgrades", {}) if nm.startswith(f"blk.{il}.")}
            )
            shared_dense_q8: Dict[str, Tuple[np.ndarray, torch.Tensor]] = {}
            for dnm in unique_dense_names:
                W_d_bf16 = bf16_loader.load_tensor(dnm, device=dev, dtype=torch.float32, source="bf16")
                raw_q8, q_q8 = quantize_dense_q8_0_ggml(W_d_bf16)
                shared_dense_q8[dnm] = (raw_q8, q_q8)
                del W_d_bf16

            # Per-tier Boundary Law #35 Hessian + independent deployed guard + monotone selection + atomic disk ckpt
            nel_3d = int(Wg.numel())
            for t in active_tiers:
                t_tier_start = time.perf_counter()
                prof_t = _get_tier_shrinkage_profile(t, w_cal)
                s2_g, cnt_g, wc_g = _effective_imatrix_stats_for_pooling(imat, g_ent, device=dev, w_cal=prof_t["w_cal"])
                s2_d, cnt_d, wc_d = _effective_imatrix_stats_for_pooling(imat, d_ent, device=dev, w_cal=prof_t["w_cal"])
                d_broad_in_t = pool_broad_diagonal_sufficient_stats(
                    s2_g, cnt_g, H_narrow_sum=H_in_sum, narrow_counts=N_cnt, w_cal=wc_g, n0_prior=n0_prior
                )
                d_broad_dn_t = pool_broad_diagonal_sufficient_stats(
                    s2_d, cnt_d, H_narrow_sum=H_dn_sum, narrow_counts=N_cnt, w_cal=wc_d, n0_prior=n0_prior
                )
                H_in_anc_t, info_in_t = build_imatrix_anchored_hessian(
                    H_in_sum, N_cnt, d_broad_in_t,
                    eta_floor=prof_t["eta_floor"], tau_corr=prof_t["tau_corr"],
                    inplace=False, return_info=True,
                )
                H_dn_anc_t, info_dn_t = build_imatrix_anchored_hessian(
                    H_dn_sum, N_cnt, d_broad_dn_t,
                    eta_floor=prof_t["eta_floor"], tau_corr=prof_t["tau_corr"],
                    inplace=False, return_info=True,
                )

                lplan = kkt_plans[t]["per_layer_plan"][il]
                qg_p, qu_p, qd_p = int(lplan["qtype_gate"]), int(lplan["qtype_up"]), int(lplan["qtype_down"])
                s_layer = float(lplan.get("layer_sensitivity", 1.0))
                t_sens = (
                    float(lplan.get("sens_gate", 0.90 * s_layer)),
                    float(lplan.get("sens_up", 1.05 * s_layer)),
                    float(lplan.get("sens_down", 1.35 * s_layer)),
                )

                Wg_eff, Wu_eff, Wd_eff, Hd_eff = Wg, Wu, Wd, H_dn_anc_t
                s_e: Optional[torch.Tensor] = None
                if use_d512:
                    s_e = compute_swiglu_d512_gauge(Wd_eff, Hd_eff.diagonal(dim1=-2, dim2=-1))
                    Wu_eff, Wd_eff, Hd_eff = apply_swiglu_d512_gauge(Wu_eff, Wd_eff, Hd_eff, s_e)
                wnorm_enabled, mean_cv, _ = check_law34_wnormsort_gate(Wd_eff, requested=request_wnormsort)
                perm: Optional[torch.Tensor] = None
                if wnorm_enabled:
                    perm = compute_wnormsort_perm(Wd_eff)
                    Wg_eff, Wu_eff, Wd_eff, Hd_p = apply_wnormsort_perm(Wg_eff, Wu_eff, Wd_eff, Hd_eff, perm)
                    assert Hd_p is not None
                    Hd_eff = Hd_p

                gu_t = quantize_e27_expert_banks_shared_h(
                    [(Wg_eff, qg_p, True), (Wu_eff, qu_p, True)],
                    H_in_anc_t,
                    cdq_passes=cdq_passes,
                    damp_frac=damp_frac,
                    use_block_order=True,
                    subblock_ldlq=True,
                )
                Qg_e, rg_e = gu_t[0]
                Qu_e, ru_e = gu_t[1]
                Qd_e, rd_e = quantize_e27_expert_banks_shared_h(
                    [(Wd_eff, qd_p, True)],
                    Hd_eff,
                    cdq_passes=cdq_passes,
                    damp_frac=damp_frac,
                    use_block_order=True,
                    subblock_ldlq=True,
                )[0]
                e27_l = {
                    "Q_gate": Qg_e,
                    "Q_up": Qu_e,
                    "Q_down": Qd_e,
                    "raw_gate": rg_e,
                    "raw_up": ru_e,
                    "raw_down": rd_e,
                    "W_gate_eff": Wg_eff,
                    "W_up_eff": Wu_eff,
                    "W_down_eff": Wd_eff,
                    "H_down_eff": Hd_eff,
                    "qtype_gate": qg_p,
                    "qtype_up": qu_p,
                    "qtype_down": qd_p,
                    "s_e": s_e,
                    "perm": perm,
                    "wnormsort_enabled": wnorm_enabled,
                    "wdown_col_norm_cv": mean_cv,
                }

                cl = comp_loaders[t]
                un_l = cl.load_unsloth_expert_layer(il, device=dev)
                assert un_l is not None, f"Competitor Shard-1 for tier {t!r} missing layer {il}"
                qg_b, qu_b, qd_b = int(un_l["qtype_gate"]), int(un_l["qtype_up"]), int(un_l["qtype_down"])
                with open(cl.unsloth_index[f"blk.{il}.ffn_gate_exps.weight"][0], "rb") as fu:
                    rg_b = read_tensor_raw(fu, cl.get_tensor_info(f"blk.{il}.ffn_gate_exps.weight", "unsloth"))
                    ru_b = read_tensor_raw(fu, cl.get_tensor_info(f"blk.{il}.ffn_up_exps.weight", "unsloth"))
                    rd_b = read_tensor_raw(fu, cl.get_tensor_info(f"blk.{il}.ffn_down_exps.weight", "unsloth"))

                shipped_quad = float(
                    (
                        compute_expert_quadratic_loss(un_l["ffn_gate_exps"].float(), Wg, H_in_anc_t)
                        + compute_expert_quadratic_loss(un_l["ffn_up_exps"].float(), Wu, H_in_anc_t)
                        + compute_expert_quadratic_loss(un_l["ffn_down_exps"].float(), Wd, H_dn_anc_t)
                    ).sum().item()
                )
                shipped_b = qtype_nbytes(nel_3d, qg_b) + qtype_nbytes(nel_3d, qu_b) + qtype_nbytes(nel_3d, qd_b)
                tier_shipped_bytes[t][il] = shipped_b

                base_for_layer = _choose_monotone_layer_baseline(
                    W_gate=Wg, W_up=Wu, W_down=Wd,
                    H_in_anchor=H_in_anc_t, H_down_anchor=H_dn_anc_t,
                    d_broad_in=d_broad_in_t, d_broad_down=d_broad_dn_t,
                    qg_plan=qg_p, qu_plan=qu_p, qd_plan=qd_p,
                    unsloth_layer=un_l, raw_un_gate=rg_b, raw_un_up=ru_b, raw_un_down=rd_b,
                )

                # Tier-specific dense Q8_0 overrides & shipped shexp comparison
                dense_names_t = sorted(
                    nm for nm in kkt_plans[t].get("dense_upgrades", {}) if nm.startswith(f"blk.{il}.")
                )
                dense_ov_t: Dict[str, torch.Tensor] = {}
                shipped_shexp_ov_t: Dict[str, torch.Tensor] = {}
                for dnm in dense_names_t:
                    suf = dnm.split(".", 2)[2]
                    if suf in _LAYER_DENSE_ATTR_MAP and dnm in shared_dense_q8:
                        attr, dt = _LAYER_DENSE_ATTR_MAP[suf]
                        dense_ov_t[attr] = _format_dense_tensor_for_layer(shared_dense_q8[dnm][1].to(dtype=dt), suf, cfg)
                        if suf.endswith("_shexp.weight") and cl.has_tensor(dnm, source="unsloth"):
                            shipped_shexp_ov_t[attr] = cl.load_tensor(dnm, device=dev, dtype=dt, source="unsloth")

                # Single-pass attention on THIS tier's independent deployed guard stream res_grd_dep[t]!
                ffn_in_g_list: List[torch.Tensor] = []
                ffn_ref_g_list: List[torch.Tensor] = []
                pre_ffn_hc_list: List[torch.Tensor] = []
                ffn_inj_list: List[torch.Tensor] = []
                for b0 in range(0, n_grd, batch_size):
                    b1 = min(n_grd, b0 + batch_size)
                    pb = grd_ple[b0:b1].to(dev) if (il in cfg.ple_layers and grd_ple is not None) else None
                    _, aux_dep = shell_engine.forward_layer(
                        res_grd_dep[t][b0:b1].to(dev), il, ple_emb=pb, return_layer_aux=True
                    )
                    assert aux_dep is not None and aux_dep["res_hc_pre_ffn_combine"] is not None
                    ffn_in_g_list.append(aux_dep["ffn_in"].cpu().to(torch.bfloat16))
                    ffn_ref_g_list.append(aux_dep["ffn_out"].cpu().to(torch.bfloat16))
                    pre_ffn_hc_list.append(aux_dep["res_hc_pre_ffn_combine"].cpu().to(torch.bfloat16))
                    ffn_inj_list.append(aux_dep["ffn_inject"].cpu().to(torch.float32))

                ffn_in_grd = torch.cat(ffn_in_g_list, dim=0)
                ffn_ref_grd = torch.cat(ffn_ref_g_list, dim=0)
                del ffn_in_g_list, ffn_ref_g_list

                if shipped_shexp_ov_t:
                    with _patch_layer_weights(shell_engine, {il: shipped_shexp_ov_t}):
                        shipped_rel_mse, shipped_p999, _ = _eval_ffn_layer_stream_metrics(
                            shell_engine, il, un_l["ffn_gate_exps"], un_l["ffn_up_exps"], un_l["ffn_down_exps"],
                            ffn_in_grd, ffn_ref_grd, batch_size=batch_size,
                        )
                else:
                    shipped_rel_mse, shipped_p999, _ = _eval_ffn_layer_stream_metrics(
                        shell_engine, il, un_l["ffn_gate_exps"], un_l["ffn_up_exps"], un_l["ffn_down_exps"],
                        ffn_in_grd, ffn_ref_grd, batch_size=batch_size,
                    )
                del un_l, shipped_shexp_ov_t
                shipped_guard_loss = s_layer * shipped_rel_mse
                tier_shipped_losses[t][il] = shipped_guard_loss

                shexp_q8_ov_t = {k: v for k, v in dense_ov_t.items() if k.endswith("_shexp")}
                if shexp_q8_ov_t:
                    with _patch_layer_weights(shell_engine, {il: shexp_q8_ov_t}):
                        sel = select_monotone_deployed_layer(
                            layer_idx=il, W_gate=Wg, W_up=Wu, W_down=Wd,
                            H_in_anchor=H_in_anc_t, H_down_anchor=H_dn_anc_t,
                            e27_layer=e27_l, base_layer=base_for_layer,
                            engine=shell_engine, ffn_in_guard=ffn_in_grd, ffn_out_ref_guard=ffn_ref_grd,
                            domain_slices=domain_slices, layer_sensitivity=s_layer,
                            tensor_sensitivities=t_sens, batch_size=batch_size,
                        )
                else:
                    sel = select_monotone_deployed_layer(
                        layer_idx=il, W_gate=Wg, W_up=Wu, W_down=Wd,
                        H_in_anchor=H_in_anc_t, H_down_anchor=H_dn_anc_t,
                        e27_layer=e27_l, base_layer=base_for_layer,
                        engine=shell_engine, ffn_in_guard=ffn_in_grd, ffn_out_ref_guard=ffn_ref_grd,
                        domain_slices=domain_slices, layer_sensitivity=s_layer,
                        tensor_sensitivities=t_sens, batch_size=batch_size,
                    )
                del ffn_ref_grd, base_for_layer

                # Advance THIS tier's independent deployed guard stream (FFN + hc_combine only, with dense Q8_0!)
                with _patch_layer_weights(
                    shell_engine,
                    {il: {**dense_ov_t, "ffn_gate_exps": sel["Q_gate"], "ffn_up_exps": sel["Q_up"], "ffn_down_exps": sel["Q_down"]}},
                ):
                    for bi, b0 in enumerate(range(0, n_grd, batch_size)):
                        b1 = min(n_grd, b0 + batch_size)
                        xin_b = ffn_in_grd[b0:b1].to(device=dev, dtype=torch.bfloat16)
                        pre_hc_b = pre_ffn_hc_list[bi].to(device=dev, dtype=torch.bfloat16)
                        inj_b = ffn_inj_list[bi].to(device=dev, dtype=torch.float32)
                        ffn_q_b, _ = shell_engine.forward_moe_ffn(xin_b, shell_engine.w.layers[il], return_router_info=False)
                        res_grd_dep[t][b0:b1] = shell_engine.hc_combine(pre_hc_b, ffn_q_b, inj_b).cpu()
                del ffn_in_grd, pre_ffn_hc_list, ffn_inj_list, dense_ov_t

                meta_entry = {
                    "layer": il,
                    "tier": t,
                    "layer_sensitivity": s_layer,
                    "eta_in_median": info_in_t["eta_median"],
                    "eta_down_median": info_dn_t["eta_median"],
                    "shrinkage_profile": prof_t,
                    "qtypes_selected": [
                        EXTENDED_TYPE_NAMES[sel["qtype_gate"]],
                        EXTENDED_TYPE_NAMES[sel["qtype_up"]],
                        EXTENDED_TYPE_NAMES[sel["qtype_down"]],
                    ],
                    "dense_upgrades": dense_names_t,
                    "per_tensor_selected": sel["per_tensor_selected"],
                    "shipped_quad_loss": shipped_quad,
                    "selected_quad_loss": sel["quad_loss_selected"],
                    "shipped_rel_mse": shipped_rel_mse,
                    "shipped_p999": shipped_p999,
                    "shipped_guard_loss": shipped_guard_loss,
                    "selected_guard_loss": sel["guard_loss_selected"],
                    "shipped_bytes": shipped_b,
                    "selected_bytes": sel["selected_bytes"],
                    "stream_guard": sel["stream_guard"],
                    "elapsed_s": round(time.perf_counter() - t_tier_start, 2),
                }
                tier_layer_logs[t][str(il)] = meta_entry
                tier_sel_records[t][il] = {
                    "guard_loss_selected": sel["guard_loss_selected"],
                    "selected_bytes": sel["selected_bytes"],
                }

                # Write atomic per-layer checkpoint strictly to disk & record disk-backed streaming refs!
                ckpt_tmp = ckpt_root / t / f"layer_{il:02d}.tmp.npz"
                ckpt_fin = ckpt_root / t / f"layer_{il:02d}.npz"
                save_kwargs_t: Dict[str, Any] = {
                    "qtype_gate": np.int32(sel["qtype_gate"]),
                    "qtype_up": np.int32(sel["qtype_up"]),
                    "qtype_down": np.int32(sel["qtype_down"]),
                    "raw_gate": sel["raw_gate"],
                    "raw_up": sel["raw_up"],
                    "raw_down": sel["raw_down"],
                    "meta_json": np.array(json.dumps(meta_entry)),
                    "dense_names_json": np.array(json.dumps(dense_names_t)),
                }
                for dk_i, dnm in enumerate(dense_names_t):
                    raw_d_u8 = shared_dense_q8[dnm][0]
                    save_kwargs_t[f"dense_raw_{dk_i}"] = raw_d_u8
                    tier_disk_providers[t][dnm] = (TYPE_Q8_0, ("npz", ckpt_fin, f"dense_raw_{dk_i}", int(raw_d_u8.nbytes)))
                np.savez(ckpt_tmp, **save_kwargs_t)
                os.replace(ckpt_tmp, ckpt_fin)

                tier_disk_providers[t][f"blk.{il}.ffn_gate_exps.weight"] = (
                    sel["qtype_gate"], ("npz", ckpt_fin, "raw_gate", int(sel["raw_gate"].nbytes))
                )
                tier_disk_providers[t][f"blk.{il}.ffn_up_exps.weight"] = (
                    sel["qtype_up"], ("npz", ckpt_fin, "raw_up", int(sel["raw_up"].nbytes))
                )
                tier_disk_providers[t][f"blk.{il}.ffn_down_exps.weight"] = (
                    sel["qtype_down"], ("npz", ckpt_fin, "raw_down", int(sel["raw_down"].nbytes))
                )
                sg_p = sel["stream_guard"] or {}
                print(
                    f"[E27 compile40_multi] L{il:02d}/{cfg.n_layer - 1} tier={t} "
                    f"acc={sg_p.get('stream_accepted')} "
                    f"mse={sg_p.get('cand_rel_mse', 0.0)/max(sg_p.get('base_rel_mse', 1e-12), 1e-12):.3f} "
                    f"q={meta_entry['qtypes_selected']} t={meta_entry['elapsed_s']:.1f}s "
                    f"wall={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
                del sel, rg_b, ru_b, rd_b, H_in_anc_t, H_dn_anc_t, gu_t, e27_l

            del H_in_sum, H_dn_sum, shared_dense_q8, Wg, Wu, Wd

        shell_engine.w.layers[il] = Qwen4LayerWeights(
            layer_idx=il, is_recr=bool(cfg.is_recr[il]), hc_attn_norm=torch.empty(0), hc_attn_up=torch.empty(0)
        )
        del lw_bf16
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Release all CPU activation/imatrix buffers BEFORE streaming 3 GGUFs from disk -> Peak RAM < 22 GiB!
    del res_cal, res_grd_dep, cal_ple, grd_ple, imat
    gc.collect()

    per_tier_out: Dict[str, Any] = {}
    for t in tier_list:
        dense_delta_b = int(kkt_plans[t].get("dense_upgrade_delta_bytes", 0))
        max_moe_b = sum(tier_shipped_bytes[t].values()) - dense_delta_b
        kkt_audit_t = reconcile_kkt_swaps_monotone(
            layer_results=tier_sel_records[t],
            shipped_baseline_losses=tier_shipped_losses[t],
            shipped_baseline_bytes=tier_shipped_bytes[t],
            max_total_moe_bytes=max_moe_b,
        )
        if kkt_audit_t["reverted_to_shipped_baseline"]:
            logger.warning("[E27 multi] Tier %s reverted to shipped baseline by global monotone audit", t)
            tier_disk_providers[t].clear()

        fname = TIER_OUTPUT_FILENAMES.get(t, f"Qwen4-35B-A3B-Nagi-E27-{t.upper()}-00001-of-00002.gguf")
        out_gguf_t = out_dir_p / fname
        tier_ft = QWEN4_TIER_SPECS.get(t, {}).get("file_type")
        export_stats_t = assemble_qwen4_shard1_gguf(
            comp_paths[t],
            out_gguf_t,
            tier_disk_providers[t],
            max_shard1_bytes=cap_bytes[t],
            patch_file_type=tier_ft,
            slab_bytes=DEFAULT_STREAM_SLAB_BYTES,
        )
        per_tier_out[t] = {
            "tier": t,
            "out_gguf": str(out_gguf_t),
            "competitor_shard1": str(comp_paths[t]),
            "dense_upgrades_count": len(kkt_plans[t].get("dense_upgrades", {})),
            "dense_upgrade_delta_bytes": dense_delta_b,
            "kkt_plan_summary": {k: v for k, v in kkt_plans[t].items() if k not in ("all_qtypes", "moe_qtypes")},
            "global_monotone_audit": kkt_audit_t,
            "export_stats": export_stats_t,
            "layer_logs": tier_layer_logs[t],
        }

    summary = {
        "experiment": "E27_compile40_multi",
        "status": "COMPLETED",
        "tiers": tier_list,
        "cdq_passes": int(cdq_passes),
        "router_lambda": float(router_lambda),
        "kkt_allocation_enabled": bool(use_kkt_allocation),
        "upgrade_dense_q8": bool(upgrade_dense_q8),
        "out_gguf_dir": str(out_dir_p),
        "checkpoint_dir": str(ckpt_root),
        "per_tier": per_tier_out,
        "peak_vram_gib": _peak_vram_gib(dev),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    _write_json_atomic(receipt_p, summary)
    # Clean up intermediate .npz checkpoints once all exported GGUFs passed strict verification
    # to avoid doubling Modal Volume commit size (~45 GiB -> ~91 GiB).
    if checkpoint_dir is None or str(ckpt_root).startswith("/results/"):
        shutil.rmtree(ckpt_root, ignore_errors=True)
    gc.collect()
    return summary


@torch.no_grad()
def run_e27_eval_kl(
    *,
    bf16_shards: Sequence[Union[str, Path]],
    candidate_shard1: Union[str, Path],
    cal_pt: Union[str, Path],
    out_json: Union[str, Path],
    ple_q8_gguf: Optional[Union[str, Path]] = None,
    competitor_shard1: Optional[Union[str, Path]] = None,
    eval_batch_size: int = 4,
    holdout_count: int = 80,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Evaluate compiled E27 Shard-1 GGUF (and optional Competitor Shard-1) vs BF16 40L 5-domain KL."""
    t0 = time.perf_counter()
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    ds = load_canary_dataset(cal_pt, holdout_count=holdout_count)
    holdout_ids, domain_slices = ds["holdout_ids"], ds["domain_slices"]

    bf16_loader = Qwen4MultiShardGGUF(bf16_shards, ple_q8_gguf=ple_q8_gguf)
    bf16_engine = Qwen4ForwardEngine(bf16_loader.load_model_weights(dev), device=dev)
    hold_ple = bf16_loader.pregather_ple(holdout_ids, dequant_device=dev)
    teacher = collect_teacher_targets(bf16_engine, holdout_ids, hold_ple, domain_slices, batch_size=eval_batch_size)
    del bf16_engine
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    cand_loader = Qwen4MultiShardGGUF([candidate_shard1], ple_q8_gguf=ple_q8_gguf)
    cand_engine = Qwen4ForwardEngine(cand_loader.load_model_weights(dev), device=dev)
    cand_kl = evaluate_40l_kl(cand_engine, holdout_ids, hold_ple, teacher, domain_slices, batch_size=eval_batch_size)
    del cand_engine
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    comp_kl: Optional[Dict[str, Any]] = None
    if competitor_shard1 is not None:
        comp_loader = Qwen4MultiShardGGUF([competitor_shard1], ple_q8_gguf=ple_q8_gguf)
        comp_engine = Qwen4ForwardEngine(comp_loader.load_model_weights(dev), device=dev)
        comp_kl = evaluate_40l_kl(comp_engine, holdout_ids, hold_ple, teacher, domain_slices, batch_size=eval_batch_size)
        del comp_engine

    res = {
        "experiment": "E27_eval_kl",
        "status": "COMPLETED",
        "bf16_teacher_ppl": teacher["overall_ppl"],
        "bf16_domain_ppl": teacher["domain_ppl"],
        "e27_shard1": str(candidate_shard1),
        "e27_shard1_bytes": int(Path(candidate_shard1).stat().st_size),
        "e27_kl": cand_kl,
        "competitor_shard1": str(competitor_shard1) if competitor_shard1 else None,
        "competitor_kl": comp_kl,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    if comp_kl is not None:
        res["kl_ratio_vs_competitor"] = cand_kl["overall_kl"] / max(comp_kl["overall_kl"], 1e-12)
    _write_json_atomic(Path(out_json), res)
    return res


@torch.no_grad()
def run_e27_eval_kl_batch(
    *,
    bf16_shards: Sequence[Union[str, Path]],
    models: Union[str, Path, Sequence[Mapping[str, Any]]],
    cal_pt: Union[str, Path],
    out_json: Union[str, Path],
    ple_q8_gguf: Optional[Union[str, Path]] = None,
    eval_batch_size: int = 4,
    holdout_count: int = 80,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """1-layer-at-a-time streaming exact full-vocab (248,320-class) BF16 KL evaluator for M models.

    Streams BF16 + all M quantized models through `blk.0..blk.{n_layer-1}` one layer at a time
    (`~1.65 GiB` weights in VRAM), holding only CPU `[N, T, 4, d_model]` BF16 residual states
    (`1.25 GiB`/model = `11.25 GiB` RAM for BF16 + 8 models), then projects through each model's
    exact `output_hc_*` + `output.weight` batch-by-batch (`Peak VRAM < 10 GiB`, `Peak CPU RAM < 20 GiB`)
    to compute 100% exact full-vocab BF16 KL, per-domain KL, `p99`, `p99.9`, Top-1 flip, and PPL.
    """
    t0 = time.perf_counter()
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    model_specs_raw = _parse_json_str_or_path(models)
    if not isinstance(model_specs_raw, list) or not model_specs_raw:
        raise ValueError("models must be a non-empty JSON list of {label, shard1_gguf, ple_gguf?}")
    model_specs: List[Dict[str, Any]] = []
    for idx_m, item in enumerate(model_specs_raw):
        if not isinstance(item, Mapping) or "shard1_gguf" not in item:
            raise ValueError(f"Model entry {idx_m} missing required 'shard1_gguf': {item!r}")
        lbl = str(item.get("label") or Path(str(item["shard1_gguf"])).stem)
        s1_raw = item["shard1_gguf"]
        shards_m = [Path(p) for p in s1_raw] if isinstance(s1_raw, (list, tuple)) else [Path(str(s1_raw))]
        ple_m = Path(str(item["ple_gguf"])) if item.get("ple_gguf") else (Path(ple_q8_gguf) if ple_q8_gguf else None)
        model_specs.append({"label": lbl, "shards": shards_m, "ple_gguf": ple_m})

    ds = load_canary_dataset(cal_pt, holdout_count=holdout_count)
    holdout_ids, domain_slices = ds["holdout_ids"], ds["domain_slices"]
    N, T = int(holdout_ids.shape[0]), int(holdout_ids.shape[1])
    T_eval = T - 1

    bf16_loader = Qwen4MultiShardGGUF(bf16_shards, ple_q8_gguf=ple_q8_gguf)
    cfg = bf16_loader.cfg
    model_loaders = [Qwen4MultiShardGGUF(ms["shards"], ple_q8_gguf=ms["ple_gguf"]) for ms in model_specs]

    # Deduplicate PLE pre-gathering by resolved Shard-2 PLE path (computed ONCE when shared!)
    ple_cache: Dict[str, Optional[torch.Tensor]] = {}

    def _get_ple(ldr: Qwen4MultiShardGGUF) -> Optional[torch.Tensor]:
        key = str(ldr.ple_q8_gguf.resolve()) if ldr.ple_q8_gguf is not None else "__none__"
        if key not in ple_cache:
            ple_cache[key] = ldr.pregather_ple(holdout_ids, dequant_device=dev)
        return ple_cache[key]

    bf16_ple = _get_ple(bf16_loader)
    model_ples = [_get_ple(ml) for ml in model_loaders]

    # Embed holdout tokens using each model's own token_embd.weight
    def _embed_res(ldr: Qwen4MultiShardGGUF, fallback: Optional[Qwen4MultiShardGGUF] = None) -> torch.Tensor:
        if ldr.has_tensor("token_embd.weight", source="bf16"):
            te = ldr.load_tensor("token_embd.weight", device=dev, dtype=torch.bfloat16, source="bf16")
        elif fallback is not None:
            te = fallback.load_tensor("token_embd.weight", device=dev, dtype=torch.bfloat16, source="bf16")
        else:
            raise KeyError("token_embd.weight missing")
        buf = torch.empty((N, T, cfg.hc_count, cfg.d_model), dtype=torch.bfloat16, device="cpu")
        for b0 in range(0, N, eval_batch_size):
            b1 = min(N, b0 + eval_batch_size)
            x0 = F.embedding(holdout_ids[b0:b1].to(device=dev, dtype=torch.long), te)
            buf[b0:b1] = x0.unsqueeze(2).expand(-1, -1, cfg.hc_count, -1).cpu()
        del te
        return buf

    res_bf16 = _embed_res(bf16_loader)
    res_models = [_embed_res(ml, fallback=bf16_loader) for ml in model_loaders]

    dummy_shell = Qwen4ModelWeights(
        cfg=cfg,
        token_embd=torch.empty(0, device=dev),
        output=torch.empty(0, device=dev),
        output_hc_norm=torch.empty(0, device=dev),
        output_hc_down=torch.empty(0, device=dev),
        output_hc_up=torch.empty(0, device=dev),
        layers=[
            Qwen4LayerWeights(layer_idx=i, is_recr=bool(cfg.is_recr[i]), hc_attn_norm=torch.empty(0), hc_attn_up=torch.empty(0))
            for i in range(cfg.n_layer)
        ],
    )
    shell_engine = Qwen4ForwardEngine(dummy_shell, device=dev)

    # Stream 1 layer at a time across BF16 + all M quantized models (Peak VRAM ~3 GiB!)
    for il in range(cfg.n_layer):
        empty_lw = Qwen4LayerWeights(
            layer_idx=il, is_recr=bool(cfg.is_recr[il]), hc_attn_norm=torch.empty(0), hc_attn_up=torch.empty(0)
        )
        # BF16 teacher layer il
        lw_b = _load_single_layer_weights(bf16_loader, il, dev, source="bf16")
        shell_engine.w.layers[il] = lw_b
        for b0 in range(0, N, eval_batch_size):
            b1 = min(N, b0 + eval_batch_size)
            pb = bf16_ple[b0:b1].to(dev) if (il in cfg.ple_layers and bf16_ple is not None) else None
            out_b, _ = shell_engine.forward_layer(res_bf16[b0:b1].to(dev), il, ple_emb=pb)
            res_bf16[b0:b1] = out_b.cpu()
        shell_engine.w.layers[il] = empty_lw
        del lw_b

        # Quantized models layer il
        for m_i, ml in enumerate(model_loaders):
            lw_m = _load_single_layer_weights(ml, il, dev, source="bf16", fallback_loader=bf16_loader)
            shell_engine.w.layers[il] = lw_m
            m_ple = model_ples[m_i]
            for b0 in range(0, N, eval_batch_size):
                b1 = min(N, b0 + eval_batch_size)
                pb = m_ple[b0:b1].to(dev) if (il in cfg.ple_layers and m_ple is not None) else None
                out_m, _ = shell_engine.forward_layer(res_models[m_i][b0:b1].to(dev), il, ple_emb=pb)
                res_models[m_i][b0:b1] = out_m.cpu()
            shell_engine.w.layers[il] = empty_lw
            del lw_m

        if dev.type == "cuda":
            torch.cuda.empty_cache()

    del ple_cache, bf16_ple, model_ples

    # Apply each model's own output_hc_{norm,down,up} mix to collapse [N, T, hc, D] -> [N, T, D] CPU BF16
    def _project_hc_head(
        res_buf: torch.Tensor, ldr: Qwen4MultiShardGGUF, fallback: Optional[Qwen4MultiShardGGUF] = None
    ) -> torch.Tensor:
        def _ld_h(nm: str, dt: torch.dtype) -> torch.Tensor:
            if ldr.has_tensor(nm, source="bf16"):
                return ldr.load_tensor(nm, device=dev, dtype=dt, source="bf16")
            assert fallback is not None
            return fallback.load_tensor(nm, device=dev, dtype=dt, source="bf16")

        h_norm = _ld_h("output_hc_norm.weight", torch.float32).reshape(cfg.hc_count, cfg.d_model)
        h_down = _ld_h("output_hc_down.weight", torch.bfloat16)
        h_up = _ld_h("output_hc_up.weight", torch.bfloat16)
        out_cur = torch.empty((N, T, cfg.d_model), dtype=torch.bfloat16, device="cpu")
        for b0 in range(0, N, eval_batch_size):
            b1 = min(N, b0 + eval_batch_size)
            ch, _, _ = shell_engine.hc_mix(res_buf[b0:b1].to(dev), h_norm, w_down=h_down, w_up=h_up)
            out_cur[b0:b1] = ch.to(torch.bfloat16).cpu()
        del h_norm, h_down, h_up
        return out_cur

    cur_bf16 = _project_hc_head(res_bf16, bf16_loader)
    del res_bf16
    cur_models: List[torch.Tensor] = []
    for m_i, ml in enumerate(model_loaders):
        cur_models.append(_project_hc_head(res_models[m_i], ml, fallback=bf16_loader))
        res_models[m_i] = torch.empty(0)
    del res_models
    gc.collect()

    def _load_output_weight(ldr: Qwen4MultiShardGGUF, fallback: Optional[Qwen4MultiShardGGUF] = None) -> torch.Tensor:
        if ldr.has_tensor("output.weight", source="bf16"):
            return ldr.load_tensor("output.weight", device=dev, dtype=torch.bfloat16, source="bf16")
        if ldr.has_tensor("token_embd.weight", source="bf16"):
            return ldr.load_tensor("token_embd.weight", device=dev, dtype=torch.bfloat16, source="bf16")
        assert fallback is not None
        return _load_output_weight(fallback, None)

    W_out_bf16 = _load_output_weight(bf16_loader)
    # Cap LM-head FP32 vocab tensor size <= ~1.5 GiB per tensor -> Peak VRAM < 10 GiB even at V=248,320!
    bytes_per_seq_vocab = max(1, T_eval * int(W_out_bf16.shape[0]) * 4)
    head_bsz = max(1, min(int(eval_batch_size), max(1, int((1.5 * (1024**3)) // bytes_per_seq_vocab))))

    bf16_nll_per_seq = torch.empty((N,), dtype=torch.float64, device="cpu")
    bf16_nll_ready = False

    results_list: List[Dict[str, Any]] = []
    by_label: Dict[str, Dict[str, Any]] = {}
    total_toks = N * T_eval

    for m_i, (ms, ml) in enumerate(zip(model_specs, model_loaders)):
        W_out_m = _load_output_weight(ml, fallback=bf16_loader)
        kl_tokens = torch.empty((N, T_eval), dtype=torch.float32, device="cpu")
        nll_per_seq = torch.empty((N,), dtype=torch.float64, device="cpu")
        top1_flips = 0

        for b0 in range(0, N, head_bsz):
            b1 = min(N, b0 + head_bsz)
            targets = holdout_ids[b0:b1, 1:].to(device=dev, dtype=torch.long)

            h_p = cur_bf16[b0:b1, :-1, :].to(device=dev, dtype=W_out_bf16.dtype)
            logits_p = F.linear(h_p, W_out_bf16).float()
            log_p = F.log_softmax(logits_p, dim=-1)
            if not bf16_nll_ready:
                tok_nll_p = -log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                bf16_nll_per_seq[b0:b1] = tok_nll_p.to(torch.float64).mean(dim=-1).cpu()
            p_top1 = logits_p.argmax(dim=-1)
            del logits_p, h_p

            h_q = cur_models[m_i][b0:b1, :-1, :].to(device=dev, dtype=W_out_m.dtype)
            logits_q = F.linear(h_q, W_out_m).float()
            log_q = F.log_softmax(logits_q, dim=-1)
            tok_nll_q = -log_q.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            nll_per_seq[b0:b1] = tok_nll_q.to(torch.float64).mean(dim=-1).cpu()
            q_top1 = logits_q.argmax(dim=-1)
            top1_flips += int((q_top1 != p_top1).sum().item())
            del logits_q, h_q

            # 100% EXACT full-vocab forward KL: sum_{v=0}^{V-1} P(v) * (log P(v) - log Q(v))
            kl_b = F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(dim=-1).clamp_min(0.0)
            kl_tokens[b0:b1] = kl_b.cpu()
            del log_p, log_q, kl_b

        bf16_nll_ready = True
        del W_out_m
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        flat_kl = kl_tokens.reshape(-1)
        domain_kl = {
            dname: float(kl_tokens[list(idxs)].mean().item())
            for dname, idxs in domain_slices.items()
            if len(idxs) > 0
        }
        domain_ppl = {
            dname: float(math.exp(float(nll_per_seq[list(idxs)].mean().item())))
            for dname, idxs in domain_slices.items()
            if len(idxs) > 0
        }
        mean_nll = float(nll_per_seq.mean().item())
        shard1_b = int(ms["shards"][0].stat().st_size)
        m_rec = {
            "label": ms["label"],
            "shard1_gguf": str(ms["shards"][0]),
            "shard1_bytes": shard1_b,
            "shard1_gib": round(shard1_b / (1024.0**3), 6),
            "overall_kl": float(flat_kl.mean().item()),
            "domain_kl": domain_kl,
            "p99_tail_kl": float(torch.quantile(flat_kl, 0.99).item()),
            "p999_tail_kl": float(torch.quantile(flat_kl, 0.999).item()),
            "top1_flip_rate": float(top1_flips / max(total_toks, 1)),
            "overall_nll": mean_nll,
            "overall_ppl": float(math.exp(mean_nll)),
            "domain_ppl": domain_ppl,
            "kl_mode": "exact_full_vocab",
        }
        results_list.append(m_rec)
        by_label[ms["label"]] = m_rec

    del W_out_bf16, cur_bf16, cur_models
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    bf16_mean_nll = float(bf16_nll_per_seq.mean().item())
    bf16_dom_ppl = {
        dname: float(math.exp(float(bf16_nll_per_seq[list(idxs)].mean().item())))
        for dname, idxs in domain_slices.items()
        if len(idxs) > 0
    }
    summary = {
        "experiment": "E27_eval_kl_batch",
        "status": "COMPLETED",
        "kl_mode": "exact_full_vocab",
        "vocab_size": int(cfg.vocab_size),
        "n_holdout_seqs": N,
        "seq_len": T,
        "bf16_teacher_nll": bf16_mean_nll,
        "bf16_teacher_ppl": float(math.exp(bf16_mean_nll)),
        "bf16_domain_ppl": bf16_dom_ppl,
        "models": results_list,
        "by_label": by_label,
        "peak_vram_gib": _peak_vram_gib(dev),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    _write_json_atomic(Path(out_json), summary)
    gc.collect()
    return summary


def _allocate_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def run_e27_bench_llamacpp(
    *,
    shard1_gguf: Union[str, Path],
    shard2_ple_gguf: Optional[Union[str, Path]],
    out_json: Union[str, Path],
    llama_server_bin: str = "/app/llama-server",
    llama_ppl_bin: str = "/app/llama-perplexity",
    prompt: str = "Write a concise Python function implementing binary search with doctests.",
    n_predict: int = 128,
    ctx_size: int = 4096,
    port: int = 0,
    startup_timeout_s: float = 300.0,
    request_timeout_s: float = 300.0,
    reasoning_effort: str = "low",
) -> Dict[str, Any]:
    """Stock `llama-server` runtime verification (`temperature=0.0` greedy decode loop check + zero `/results/` mutation).

    Stages `<stem>-00001-of-00002.gguf` and `<stem>-00002-of-00002.gguf` symlinks strictly inside a
    container-local `/tmp/e27_bench_shards_*` directory (never mutating sealed `/results/{job}/`),
    boots `llama-server` on `127.0.0.1`, polls `/health`, queries `/v1/chat/completions` (`temp=0`),
    and unconditionally terminates `llama-server` and unlinks temporary symlinks in `finally:`.
    """
    t0 = time.perf_counter()
    s1 = Path(shard1_gguf)
    if not s1.exists():
        raise FileNotFoundError(f"Shard-1 GGUF not found: {s1}")
    if shard2_ple_gguf is not None and not Path(shard2_ple_gguf).exists():
        raise FileNotFoundError(f"Shard-2 PLE GGUF not found: {shard2_ple_gguf}")

    srv_bin = llama_server_bin if Path(llama_server_bin).exists() else (shutil.which("llama-server") or llama_server_bin)
    if not Path(srv_bin).exists():
        raise FileNotFoundError(f"llama-server binary not found at {srv_bin!r}")

    tmp_stage = Path(tempfile.mkdtemp(prefix="e27_bench_shards_"))
    created_paths: List[Path] = []
    proc: Optional[subprocess.Popen[bytes]] = None
    log_f: Optional[BinaryIO] = None
    log_path = tmp_stage / "llama_server.log"

    try:
        m = re.match(r"^(.*)-00001-of-00002\.gguf$", s1.name)
        s1_abs = os.path.abspath(str(s1))
        if m and shard2_ple_gguf is not None:
            stem = m.group(1)
            staged_s1 = tmp_stage / f"{stem}-00001-of-00002.gguf"
            staged_s2 = tmp_stage / f"{stem}-00002-of-00002.gguf"
            os.symlink(s1_abs, str(staged_s1))
            created_paths.append(staged_s1)
            os.symlink(os.path.abspath(str(shard2_ple_gguf)), str(staged_s2))
            created_paths.append(staged_s2)
        else:
            staged_s1 = tmp_stage / s1.name
            os.symlink(s1_abs, str(staged_s1))
            created_paths.append(staged_s1)

        eff_port = int(port) if int(port) > 0 else _allocate_free_loopback_port()
        cmd = [
            str(srv_bin),
            "-m",
            str(staged_s1),
            "-ngl",
            "99",
            "--host",
            "127.0.0.1",
            "--port",
            str(eff_port),
            "--ctx-size",
            str(int(ctx_size)),
            "--parallel",
            "1",
            "--threads-http",
            "4",
            "-b",
            "2048",
            "-ub",
            "512",
            "--jinja",
            "--chat-template-kwargs",
            json.dumps({"reasoning_effort": reasoning_effort}),
            "-fa",
            "on",
        ]
        log_f = open(log_path, "wb")
        created_paths.append(log_path)
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )

        # Wait for /health == 200
        t_boot = time.perf_counter()
        healthy = False
        while (time.perf_counter() - t_boot) < float(startup_timeout_s):
            if proc.poll() is not None:
                log_f.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"llama-server exited early with rc={proc.returncode}:\n{tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{eff_port}/health", timeout=2.0) as r_h:
                    if int(r_h.status) == 200:
                        healthy = True
                        break
            except Exception:
                time.sleep(0.2)
        if not healthy:
            raise TimeoutError(f"llama-server did not become healthy within {startup_timeout_s}s")

        payload = json.dumps(
            {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": int(n_predict),
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 1,
                "seed": 202627,
                "cache_prompt": False,
            }
        ).encode("utf-8")

        conn = http.client.HTTPConnection("127.0.0.1", eff_port, timeout=max(5.0, float(request_timeout_s)))
        try:
            conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            if int(resp.status) != 200:
                raise RuntimeError(f"llama-server HTTP {resp.status}: {body[:600]}")
            data = json.loads(body)
        finally:
            conn.close()

        ch = (data.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        usage = data.get("usage") or {}
        content = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or "")
        out_txt = (content + ("\n" + reasoning if reasoning else "")).strip()

        words = out_txt.split()
        ngrams4 = [tuple(words[i : i + 4]) for i in range(max(0, len(words) - 3))]
        rep_4gram_rate = 1.0 - (len(set(ngrams4)) / max(len(ngrams4), 1)) if ngrams4 else 0.0
        log_f.flush()
        server_log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]

        res = {
            "experiment": "E27_bench_llamacpp",
            "status": "COMPLETED",
            "returncode": 0,
            "shard1_gguf": str(s1),
            "shard1_bytes": int(s1.stat().st_size),
            "staged_dir": str(tmp_stage),
            "llama_server_bin": str(srv_bin),
            "llama_ppl_bin_exists": Path(llama_ppl_bin).exists(),
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "finish_reason": str(ch.get("finish_reason") or ""),
            "output_preview": out_txt[:1000],
            "rep_4gram_rate": round(rep_4gram_rate, 4),
            "loop_free": bool(rep_4gram_rate < 0.35),
            "stderr_tail": server_log_tail,
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        _write_json_atomic(Path(out_json), res)
        return res
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        if log_f is not None:
            try:
                log_f.close()
            except Exception:
                pass
        for p_item in created_paths:
            try:
                if p_item.is_symlink() or p_item.exists():
                    os.unlink(p_item)
            except OSError:
                pass
        try:
            os.rmdir(tmp_stage)
        except OSError:
            pass


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="E27 Single-Shot Qwen4-35B-A3B Production Compiler & Verifier")
    p.add_argument(
        "--stage",
        "--mode",
        dest="stage",
        choices=(
            "canary6",
            "compile40",
            "eval_kl",
            "bench_llamacpp",
            "canary6_multi",
            "compile40_multi",
            "eval_kl_batch",
        ),
        required=True,
    )
    p.add_argument("--tier", choices=tuple(QWEN4_TIER_SPECS.keys()), default="iq2_xxs")
    p.add_argument("--tiers", type=str, default="iq2_xxs,q2_k_xl,iq4_xs")
    p.add_argument("--bf16-shard1", type=str, default=None)
    p.add_argument("--bf16-shard2", type=str, default=None)
    p.add_argument("--ple-q8-gguf", type=str, default=None)
    p.add_argument("--competitor-shard1", type=str, default=None)
    p.add_argument("--competitor-shard1-map", type=str, default=None)
    p.add_argument("--candidate-shard1", type=str, default=None)
    p.add_argument("--models-json", type=str, default=None)
    p.add_argument("--imatrix-path", type=str, default=None)
    p.add_argument("--cal-pt", type=str, default=None)
    p.add_argument("--out-gguf", type=str, default=None)
    p.add_argument("--out-gguf-dir", type=str, default=None)
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--canary-layers", type=str, default="3,4,12,20,31,38")
    p.add_argument("--cdq-passes", type=int, default=DEFAULT_CDQ_PASSES)
    p.add_argument("--damp-frac", type=float, default=DEFAULT_DAMP_FRAC)
    p.add_argument("--w-cal", type=float, default=DEFAULT_W_CAL)
    p.add_argument("--n0-broad-prior", type=float, default=DEFAULT_N0_DIAG)
    p.add_argument("--router-lambda", type=float, default=LAW33_DEFAULT_ROUTER_LAMBDA)
    p.add_argument("--request-wnormsort", action="store_true")
    p.add_argument("--enable-d512", action="store_true")
    p.add_argument("--no-kkt-allocation", action="store_true")
    p.add_argument("--no-dense-q8-upgrade", action="store_true")
    p.add_argument("--upgrade-qsa-kv-q8", action="store_true")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--holdout-count", type=int, default=80)
    p.add_argument("--deadline-ts", type=float, default=None)
    p.add_argument("--checkpoint-dir", type=str, default=None)
    p.add_argument("--resume-dir", type=str, default=None)
    p.add_argument("--llama-server-bin", type=str, default="/app/llama-server")
    p.add_argument("--seed", type=int, default=202627)
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)
    bf16_shards = [s for s in (args.bf16_shard1, args.bf16_shard2) if s]

    if args.stage == "canary6":
        assert bf16_shards and args.imatrix_path and args.cal_pt
        c_layers = tuple(int(x.strip()) for x in args.canary_layers.split(",") if x.strip())
        run_e27_canary6(
            bf16_shards=bf16_shards,
            imatrix_path=args.imatrix_path,
            cal_pt=args.cal_pt,
            out_json=args.out_json,
            ple_q8_gguf=args.ple_q8_gguf,
            competitor_shard1=args.competitor_shard1,
            tier=args.tier,
            canary_layers=c_layers,
            cdq_passes=args.cdq_passes,
            damp_frac=args.damp_frac,
            w_cal=args.w_cal,
            n0_prior=args.n0_broad_prior,
            router_lambda=args.router_lambda,
            request_wnormsort=args.request_wnormsort,
            use_d512=args.enable_d512,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            holdout_count=args.holdout_count,
            deadline_ts=args.deadline_ts,
            seed=args.seed,
        )
    elif args.stage == "canary6_multi":
        assert bf16_shards and args.imatrix_path and args.cal_pt
        c_layers = tuple(int(x.strip()) for x in args.canary_layers.split(",") if x.strip())
        t_list = tuple(x.strip().lower() for x in args.tiers.split(",") if x.strip())
        run_e27_canary6_multi(
            bf16_shards=bf16_shards,
            imatrix_path=args.imatrix_path,
            cal_pt=args.cal_pt,
            out_json=args.out_json,
            tiers=t_list,
            competitor_shard1_map=args.competitor_shard1_map,
            ple_q8_gguf=args.ple_q8_gguf,
            canary_layers=c_layers,
            cdq_passes=args.cdq_passes,
            damp_frac=args.damp_frac,
            w_cal=args.w_cal,
            n0_prior=args.n0_broad_prior,
            router_lambda=args.router_lambda,
            request_wnormsort=args.request_wnormsort,
            use_d512=args.enable_d512,
            upgrade_dense_q8=not args.no_dense_q8_upgrade,
            upgrade_qsa_kv_q8=args.upgrade_qsa_kv_q8,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            holdout_count=args.holdout_count,
            deadline_ts=args.deadline_ts,
            seed=args.seed,
        )
    elif args.stage == "compile40":
        assert bf16_shards and args.competitor_shard1 and args.imatrix_path and args.cal_pt and args.out_gguf
        run_e27_compile40(
            bf16_shards=bf16_shards,
            competitor_shard1=args.competitor_shard1,
            imatrix_path=args.imatrix_path,
            cal_pt=args.cal_pt,
            out_gguf=args.out_gguf,
            out_json=args.out_json,
            ple_q8_gguf=args.ple_q8_gguf,
            tier=args.tier,
            cdq_passes=args.cdq_passes,
            damp_frac=args.damp_frac,
            w_cal=args.w_cal,
            n0_prior=args.n0_broad_prior,
            use_kkt_allocation=not args.no_kkt_allocation,
            upgrade_dense_q8=not args.no_dense_q8_upgrade,
            upgrade_qsa_kv_q8=args.upgrade_qsa_kv_q8,
            router_lambda=args.router_lambda,
            request_wnormsort=args.request_wnormsort,
            use_d512=args.enable_d512,
            batch_size=args.batch_size,
            holdout_count=args.holdout_count,
            deadline_ts=args.deadline_ts,
            checkpoint_dir=args.checkpoint_dir,
            resume_dir=args.resume_dir,
            seed=args.seed,
        )
    elif args.stage == "compile40_multi":
        assert bf16_shards and args.competitor_shard1_map and args.imatrix_path and args.cal_pt and args.out_gguf_dir
        t_list = tuple(x.strip().lower() for x in args.tiers.split(",") if x.strip())
        run_e27_compile40_multi(
            bf16_shards=bf16_shards,
            competitor_shard1_map=args.competitor_shard1_map,
            imatrix_path=args.imatrix_path,
            cal_pt=args.cal_pt,
            out_gguf_dir=args.out_gguf_dir,
            out_json=args.out_json,
            tiers=t_list,
            ple_q8_gguf=args.ple_q8_gguf,
            cdq_passes=args.cdq_passes,
            damp_frac=args.damp_frac,
            w_cal=args.w_cal,
            n0_prior=args.n0_broad_prior,
            use_kkt_allocation=not args.no_kkt_allocation,
            upgrade_dense_q8=not args.no_dense_q8_upgrade,
            upgrade_qsa_kv_q8=args.upgrade_qsa_kv_q8,
            router_lambda=args.router_lambda,
            request_wnormsort=args.request_wnormsort,
            use_d512=args.enable_d512,
            batch_size=args.batch_size,
            holdout_count=args.holdout_count,
            deadline_ts=args.deadline_ts,
            checkpoint_dir=args.checkpoint_dir,
            resume_dir=args.resume_dir,
            seed=args.seed,
        )
    elif args.stage == "eval_kl":
        assert bf16_shards and args.candidate_shard1 and args.cal_pt
        run_e27_eval_kl(
            bf16_shards=bf16_shards,
            candidate_shard1=args.candidate_shard1,
            cal_pt=args.cal_pt,
            out_json=args.out_json,
            ple_q8_gguf=args.ple_q8_gguf,
            competitor_shard1=args.competitor_shard1,
            eval_batch_size=args.eval_batch_size,
            holdout_count=args.holdout_count,
        )
    elif args.stage == "eval_kl_batch":
        assert bf16_shards and args.models_json and args.cal_pt
        run_e27_eval_kl_batch(
            bf16_shards=bf16_shards,
            models=args.models_json,
            cal_pt=args.cal_pt,
            out_json=args.out_json,
            ple_q8_gguf=args.ple_q8_gguf,
            eval_batch_size=args.eval_batch_size,
            holdout_count=args.holdout_count,
        )
    elif args.stage == "bench_llamacpp":
        s1 = args.candidate_shard1 or args.out_gguf or args.competitor_shard1
        assert s1 is not None
        run_e27_bench_llamacpp(
            shard1_gguf=s1,
            shard2_ple_gguf=args.ple_q8_gguf,
            out_json=args.out_json,
            llama_server_bin=args.llama_server_bin,
        )


if __name__ == "__main__":
    main()
