"""E26 Phase-1 Fail-Fast Canary Engine for Qwen/Qwen4-35B-A3B (Nagi-MoE, Pillar XXIII).

Implements:
  1. Multi-shard GGUF loader (`Qwen4MultiShardGGUF`) + zero-RAM-bloat `Q8_0` PLE
     n-gram pre-gather (`pregather_ple_q8`) matching `ggml-org/llama.cpp/src/models/qwen4exp.cpp`.
  2. Bit-exact native PyTorch forward engine (`Qwen4ForwardEngine`) with:
       - 4-stream Hyper-Connections (`hc_mix`, `hc_combine`)
       - Layer-1 PLE gated dilated causal depthwise Conv1D
       - Exact WY chunked FP32 Gated DeltaNet (`gated_delta_net_chunked`, modulo head mapping)
         + standalone recurrent reference (`gated_delta_net_recurrent_ref`)
       - QSA full attention with partial NeoX split-half RoPE (`rope_dim=64, theta=1e7`)
       - 256-expert Top-8 MoE FFN + sigmoid-gated shared expert
  3. Pillar XXIII (`T23a–T23e`) quantization stack:
       - EB-MoE empirical-Bayes + Ledoit-Wolf shrunk expert Hessians (`eb_shrink_expert_hessians`)
       - Per-expert SwiGLU `D^+_{512}` Cauchy-Schwarz gauge (`compute_swiglu_d512_gauge`)
       - Zero-sample `T23e(4)` `WNormSort S_{512}` alignment (`compute_wnormsort_perm`)
       - Exact `B=1` sequential Row-Coupled Router-Nullspace CDQ batched across all `E` experts
         (`row_coupled_cdq_down_exps`) with FP64 Lyapunov guard & bit-exact GGML codewords
  4. End-to-end `E26` Canary runner (`run_e26_canary`) covering `C0` (BF16 sanity/parity),
     `C1` (40L telemetry + `K3` real autograd Jacobian capture), and `C2` (6-layer live-patched
     micro-ablation + 40L 5-domain holdout KL + `K1–K4` kill-gate JSON receipt).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import gguf
import numpy as np
import torch
import torch.nn.functional as F

from nagi_quant.apex_ldlq import (
    CDQUANT_SUPPORTED_QTYPES,
    SUPPORTED_LDLQ_QTYPES,
    _fp16_bracketing_pair_f64,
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
    pack_q8_0_bytes,
    prepare_ldlq_cholesky,
    quantize_tensor_ldlq_ggml,
)
from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    GGUFTensorInfo,
    TYPE_BF16,
    TYPE_F16,
    TYPE_F32,
    TYPE_IQ2_S,
    TYPE_IQ2_XS,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_XS,
    TYPE_NAMES,
    TYPE_Q4_K,
    TYPE_Q5_K,
    TYPE_Q6_K,
    TYPE_Q8_0,
    _get_torch_tables,
    dequantize_blocks_torch,
    read_gguf_index,
    read_tensor_raw,
)

logger = logging.getLogger(__name__)

def _detect_sdpa_gqa() -> bool:
    try:
        q = torch.zeros((1, 2, 1, 4))
        k = torch.zeros((1, 1, 1, 4))
        F.scaled_dot_product_attention(q, k, k, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_SUPPORTS_GQA = _detect_sdpa_gqa()
CANONICAL_DOMAINS = ("fineweb", "code", "math", "agentic", "ifeval")
DEFAULT_CANARY_LAYERS = (3, 4, 12, 20, 31, 38)


# ---------------------------------------------------------------------------
# 0. Architecture Configuration & Weight Containers
# ---------------------------------------------------------------------------

@dataclass
class Qwen4Config:
    arch: str = "qwen4exp"
    n_layer: int = 40
    n_layer_all: int = 0
    n_layer_nextn: int = 0
    d_model: int = 2048
    vocab_size: int = 248320
    hc_count: int = 4
    hc_lowrank: int = 256
    n_expert: int = 256
    top_k: int = 8
    d_ff_exp: int = 512
    d_ff_shexp: int = 512
    rms_eps: float = 1e-6
    n_head: int = 16
    n_head_kv: int = 2
    head_dim: int = 256
    indexer_top_k: int = 2048
    rope_dim: int = 64
    rope_theta: float = 1e7
    full_attn_interval: int = 4
    is_recr: Tuple[bool, ...] = ()
    ssm_conv_kernel: int = 4
    ssm_d_inner: int = 4096
    ssm_d_state: int = 128
    ssm_n_v_heads: int = 32
    ssm_n_k_heads: int = 16
    ple_layers: Tuple[int, ...] = (1,)
    ple_ngram_size: int = 3
    ple_heads_per_ngram: int = 8
    ple_conv_kernel: int = 4
    ple_eos_token_id: int = 248044
    ple_head_dim: int = 128
    ple_layer_multipliers: Tuple[int, ...] = ()
    ple_head_offsets: Tuple[int, ...] = ()
    ple_head_vocab_sizes: Tuple[int, ...] = ()
    expert_weights_scale: float = 1.0

    def __post_init__(self) -> None:
        assert self.n_layer > 0, f"n_layer must be > 0, got {self.n_layer}"
        if self.n_layer_all <= 0:
            self.n_layer_all = self.n_layer + self.n_layer_nextn
        if not self.is_recr:
            self.is_recr = tuple(
                ((i + 1) % self.full_attn_interval != 0) for i in range(self.n_layer)
            )
        assert len(self.is_recr) == self.n_layer, "is_recr length must match n_layer"

    @property
    def ple_n_heads(self) -> int:
        if not self.ple_layers or self.ple_ngram_size < 2:
            return 0
        return (self.ple_ngram_size - 1) * self.ple_heads_per_ngram

    @classmethod
    def from_gguf_kv(
        cls,
        kv: Mapping[str, Any],
        tensors: Mapping[str, GGUFTensorInfo],
    ) -> "Qwen4Config":
        arch = str(kv.get("general.architecture", "qwen4exp"))
        n_layer_all = int(kv.get(f"{arch}.block_count", 40))
        n_layer_nextn = int(kv.get(f"{arch}.nextn_predict_layers", 0))
        n_layer = n_layer_all - n_layer_nextn
        assert n_layer > 0, (
            f"Invalid trunk layer count: block_count={n_layer_all}, nextn_predict_layers={n_layer_nextn}"
        )
        d_model = int(kv.get(f"{arch}.embedding_length", 2048))
        if "token_embd.weight" in tensors:
            vocab_size = int(tensors["token_embd.weight"].shape_py[0])
        else:
            vocab_size = int(kv.get(f"{arch}.vocab_size", 248320))
        hc_count = int(kv.get(f"{arch}.hyper_connection.count", 4))
        hc_lowrank = int(kv.get(f"{arch}.hyper_connection.low_rank", 256))
        n_expert = int(kv.get(f"{arch}.expert_count", 256))
        top_k = int(kv.get(f"{arch}.expert_used_count", 8))

        raw_ff_exp = kv.get(f"{arch}.expert_feed_forward_length", 512)
        d_ff_exp = int(raw_ff_exp[0]) if isinstance(raw_ff_exp, (list, tuple)) else int(raw_ff_exp)
        d_ff_shexp = int(kv.get(f"{arch}.expert_shared_feed_forward_length", d_ff_exp))
        rms_eps = float(kv.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6))

        raw_nh = kv.get(f"{arch}.attention.head_count", 16)
        n_head = int(raw_nh[0]) if isinstance(raw_nh, (list, tuple)) else int(raw_nh)
        raw_nkv = kv.get(f"{arch}.attention.head_count_kv", 2)
        n_head_kv = int(raw_nkv[0]) if isinstance(raw_nkv, (list, tuple)) else int(raw_nkv)
        head_dim = int(kv.get(f"{arch}.attention.key_length", 256))
        indexer_top_k = int(kv.get(f"{arch}.attention.indexer.top_k", 2048))

        rope_sections = kv.get(f"{arch}.rope.dimension_sections")
        if f"{arch}.rope.dimension_count" in kv:
            rope_dim = int(kv[f"{arch}.rope.dimension_count"])
        elif isinstance(rope_sections, (list, tuple)) and len(rope_sections) >= 3:
            rope_dim = 2 * sum(int(x) for x in rope_sections[:3])
        else:
            rope_dim = 64
        rope_theta = float(kv.get(f"{arch}.rope.freq_base", 1e7))
        full_attn_interval = int(kv.get(f"{arch}.full_attention_interval", 4))

        raw_recr = kv.get(f"{arch}.attention.recurrent_layers")
        if isinstance(raw_recr, (list, tuple)) and len(raw_recr) >= n_layer:
            is_recr = tuple(bool(raw_recr[i]) for i in range(n_layer))
        else:
            is_recr = tuple(((i + 1) % full_attn_interval != 0) for i in range(n_layer))

        ssm_conv_kernel = int(kv.get(f"{arch}.ssm.conv_kernel", 4))
        ssm_d_inner = int(kv.get(f"{arch}.ssm.inner_size", 4096))
        ssm_d_state = int(kv.get(f"{arch}.ssm.state_size", 128))
        ssm_n_v_heads = int(kv.get(f"{arch}.ssm.time_step_rank", 32))
        ssm_n_k_heads = int(kv.get(f"{arch}.ssm.group_count", 16))

        raw_ple_layers = kv.get(f"{arch}.ple.layers")
        if isinstance(raw_ple_layers, (list, tuple)):
            ple_layers = tuple(int(x) for x in raw_ple_layers if int(x) < n_layer)
        elif "blk.1.ple_key.weight" in tensors and n_layer > 1:
            ple_layers = (1,)
        else:
            ple_layers = ()

        ple_ngram_size = int(kv.get(f"{arch}.ple.ngram_size", 3))
        ple_heads_per_ngram = int(kv.get(f"{arch}.ple.heads_per_ngram", 8))
        ple_conv_kernel = int(kv.get(f"{arch}.ple.conv_kernel", 4))
        ple_eos_token_id = int(kv.get(f"{arch}.ple.eos_token_id", 248044))
        ple_head_dim = int(kv.get(f"{arch}.embedding_length_per_layer_input", 128))
        ple_mult = tuple(int(x) & 0xFFFFFFFFFFFFFFFF for x in (kv.get(f"{arch}.ple.layer_multipliers") or ()))
        ple_off = tuple(int(x) & 0xFFFFFFFFFFFFFFFF for x in (kv.get(f"{arch}.ple.head_offsets") or ()))
        ple_voc = tuple(int(x) & 0xFFFFFFFFFFFFFFFF for x in (kv.get(f"{arch}.ple.head_vocab_sizes") or ()))

        raw_ews = float(kv.get(f"{arch}.expert_weights_scale", 0.0))
        expert_weights_scale = raw_ews if raw_ews != 0.0 else 1.0

        return cls(
            arch=arch,
            n_layer=n_layer,
            n_layer_all=n_layer_all,
            n_layer_nextn=n_layer_nextn,
            d_model=d_model,
            vocab_size=vocab_size,
            hc_count=hc_count,
            hc_lowrank=hc_lowrank,
            n_expert=n_expert,
            top_k=top_k,
            d_ff_exp=d_ff_exp,
            d_ff_shexp=d_ff_shexp,
            rms_eps=rms_eps,
            n_head=n_head,
            n_head_kv=n_head_kv,
            head_dim=head_dim,
            indexer_top_k=indexer_top_k,
            rope_dim=rope_dim,
            rope_theta=rope_theta,
            full_attn_interval=full_attn_interval,
            is_recr=is_recr,
            ssm_conv_kernel=ssm_conv_kernel,
            ssm_d_inner=ssm_d_inner,
            ssm_d_state=ssm_d_state,
            ssm_n_v_heads=ssm_n_v_heads,
            ssm_n_k_heads=ssm_n_k_heads,
            ple_layers=ple_layers,
            ple_ngram_size=ple_ngram_size,
            ple_heads_per_ngram=ple_heads_per_ngram,
            ple_conv_kernel=ple_conv_kernel,
            ple_eos_token_id=ple_eos_token_id,
            ple_head_dim=ple_head_dim,
            ple_layer_multipliers=ple_mult,
            ple_head_offsets=ple_off,
            ple_head_vocab_sizes=ple_voc,
            expert_weights_scale=expert_weights_scale,
        )


@dataclass
class Qwen4LayerWeights:
    layer_idx: int
    is_recr: bool
    # Hyper-connection attention & FFN mixers
    hc_attn_norm: torch.Tensor
    hc_attn_up: torch.Tensor
    hc_attn_down_inject: Optional[torch.Tensor] = None
    hc_attn_down: Optional[torch.Tensor] = None
    hc_attn_inject: Optional[torch.Tensor] = None
    hc_ffn_norm: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    hc_ffn_up: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    hc_ffn_down_inject: Optional[torch.Tensor] = None
    hc_ffn_down: Optional[torch.Tensor] = None
    hc_ffn_inject: Optional[torch.Tensor] = None
    # Linear attention (Gated DeltaNet)
    attn_qkv_gate: Optional[torch.Tensor] = None
    attn_qkv: Optional[torch.Tensor] = None
    attn_gate: Optional[torch.Tensor] = None
    ssm_beta_alpha: Optional[torch.Tensor] = None
    ssm_beta: Optional[torch.Tensor] = None
    ssm_alpha: Optional[torch.Tensor] = None
    ssm_conv1d: Optional[torch.Tensor] = None
    ssm_dt_bias: Optional[torch.Tensor] = None
    ssm_a: Optional[torch.Tensor] = None
    ssm_norm: Optional[torch.Tensor] = None
    ssm_out: Optional[torch.Tensor] = None
    # Full attention (QSA)
    attn_q: Optional[torch.Tensor] = None
    attn_k: Optional[torch.Tensor] = None
    attn_v: Optional[torch.Tensor] = None
    attn_output: Optional[torch.Tensor] = None
    attn_q_norm: Optional[torch.Tensor] = None
    attn_k_norm: Optional[torch.Tensor] = None
    # Optional PLE (layer 1)
    ple_key: Optional[torch.Tensor] = None
    ple_value: Optional[torch.Tensor] = None
    ple_norm_key: Optional[torch.Tensor] = None
    ple_norm_query: Optional[torch.Tensor] = None
    ple_norm_conv: Optional[torch.Tensor] = None
    ple_conv1d: Optional[torch.Tensor] = None
    # MoE FFN
    ffn_gate_inp: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    ffn_gate_exps: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    ffn_up_exps: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    ffn_down_exps: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    ffn_gate_inp_shexp: Optional[torch.Tensor] = None
    ffn_gate_shexp: Optional[torch.Tensor] = None
    ffn_up_shexp: Optional[torch.Tensor] = None
    ffn_down_shexp: Optional[torch.Tensor] = None


@dataclass
class Qwen4ModelWeights:
    cfg: Qwen4Config
    token_embd: torch.Tensor
    output: torch.Tensor
    output_hc_norm: torch.Tensor
    output_hc_down: torch.Tensor
    output_hc_up: torch.Tensor
    layers: List[Qwen4LayerWeights]


# ---------------------------------------------------------------------------
# 1. Multi-Shard GGUF Loader & Zero-RAM-Bloat Q8_0 PLE Pre-Gather
# ---------------------------------------------------------------------------

def _compute_ple_row_ids_scalar_ref(
    tokens: np.ndarray,
    ngram_size: int,
    heads_per_ngram: int,
    eos_token_id: int,
    layer_multipliers: Sequence[int],
    head_offsets: Sequence[int],
    head_vocab_sizes: Sequence[int],
) -> np.ndarray:
    """Direct scalar reference of `llm_graph_input_qwen4exp_ple::set_input` (for parity testing)."""
    toks = np.asarray(tokens, dtype=np.int64)
    n_seq, seq_len = toks.shape
    n_heads = (ngram_size - 1) * heads_per_ngram
    out = np.empty((n_seq, seq_len, n_heads), dtype=np.int64)
    mask64 = (1 << 64) - 1
    mult = [int(m) & mask64 for m in layer_multipliers]
    for b in range(n_seq):
        for i in range(seq_len):
            ctx = [0] * ngram_size
            ctx[0] = int(toks[b, i]) & mask64
            cut = False
            for s in range(1, ngram_size):
                if cut or i - s < 0:
                    cut = True
                    ctx[s] = int(eos_token_id) & mask64
                else:
                    t = int(toks[b, i - s])
                    if t < 0 or t == eos_token_id:
                        cut = True
                        ctx[s] = int(eos_token_id) & mask64
                    else:
                        ctx[s] = t & mask64
            for n in range(2, ngram_size + 1):
                mixed = (ctx[0] * mult[0]) & mask64
                for j in range(1, n):
                    mixed ^= (ctx[j] * mult[j]) & mask64
                base = (n - 2) * heads_per_ngram
                for g in range(heads_per_ngram):
                    h_i = base + g
                    out[b, i, h_i] = int(mixed % int(head_vocab_sizes[h_i]) + int(head_offsets[h_i]))
    return out


def compute_ple_row_ids(
    tokens: Union[np.ndarray, torch.Tensor],
    ngram_size: int,
    heads_per_ngram: int,
    eos_token_id: int,
    layer_multipliers: Sequence[int],
    head_offsets: Sequence[int],
    head_vocab_sizes: Sequence[int],
) -> np.ndarray:
    """Exact vectorized uint64 `qwen4exp.cpp` PLE n-gram host hash -> int64 `[N_seq, T, n_heads]`."""
    toks = tokens.detach().cpu().numpy() if isinstance(tokens, torch.Tensor) else np.asarray(tokens)
    if toks.ndim == 1:
        toks = toks[None, :]
    toks = toks.astype(np.int64, copy=False)
    n_seq, seq_len = toks.shape
    n_heads = (ngram_size - 1) * heads_per_ngram
    assert len(layer_multipliers) >= ngram_size
    assert len(head_offsets) >= n_heads and len(head_vocab_sizes) >= n_heads

    eos_u64 = np.uint64(int(eos_token_id) & 0xFFFFFFFFFFFFFFFF)
    ctx = np.empty((n_seq, seq_len, ngram_size), dtype=np.uint64)
    ctx[:, :, 0] = toks.astype(np.uint64)
    cut = np.zeros((n_seq, seq_len), dtype=bool)
    for s in range(1, ngram_size):
        pred = np.full((n_seq, seq_len), -1, dtype=np.int64)
        if seq_len > s:
            pred[:, s:] = toks[:, :-s]
        cut = cut | (pred < 0) | (pred == eos_token_id)
        ctx[:, :, s] = np.where(cut, eos_u64, pred.astype(np.uint64))

    row_ids = np.empty((n_seq, seq_len, n_heads), dtype=np.int64)
    mult = [np.uint64(int(m) & 0xFFFFFFFFFFFFFFFF) for m in layer_multipliers]
    with np.errstate(over="ignore"):
        for n in range(2, ngram_size + 1):
            mixed = ctx[:, :, 0] * mult[0]
            for j in range(1, n):
                mixed = mixed ^ (ctx[:, :, j] * mult[j])
            base = (n - 2) * heads_per_ngram
            for g in range(heads_per_ngram):
                h_i = base + g
                vsz = np.uint64(int(head_vocab_sizes[h_i]))
                off = np.uint64(int(head_offsets[h_i]))
                row_ids[:, :, base + g] = ((mixed % vsz) + off).astype(np.int64)
    return row_ids


def _decode_raw_tensor(
    raw_u8: np.ndarray,
    info: GGUFTensorInfo,
    device: torch.device,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Decode raw GGUF tensor bytes into a PyTorch tensor with GGML dims reversed to `shape_py`."""
    qtype = info.qtype_id
    shape_py = info.shape_py
    if qtype == TYPE_BF16:
        arr_i16 = np.ascontiguousarray(raw_u8).view(np.int16)
        t = torch.from_numpy(arr_i16).view(torch.bfloat16).reshape(shape_py)
        return t.to(device=device, dtype=out_dtype, non_blocking=False).contiguous()
    if qtype == TYPE_F32:
        arr_f32 = np.ascontiguousarray(raw_u8).view(np.float32)
        t = torch.from_numpy(arr_f32).reshape(shape_py)
        return t.to(device=device, dtype=out_dtype, non_blocking=False).contiguous()
    if qtype == TYPE_F16:
        arr_f16 = np.ascontiguousarray(raw_u8).view(np.float16)
        t = torch.from_numpy(arr_f16).reshape(shape_py)
        return t.to(device=device, dtype=out_dtype, non_blocking=False).contiguous()
    if qtype in BLOCK_SPECS_ALL:
        t = dequantize_blocks_torch(raw_u8, qtype, device=device, out_dtype=out_dtype)
        return t.reshape(shape_py).contiguous()
    # Fallback via upstream gguf.quants (e.g., IQ4_NL)
    qenum = gguf.GGMLQuantizationType(qtype)
    _, bbytes = gguf.GGML_QUANT_SIZES[qenum]
    blocks = np.ascontiguousarray(raw_u8, dtype=np.uint8).reshape(-1, bbytes)
    arr = gguf.quants.dequantize(blocks, qenum).astype(np.float32, copy=False)
    return torch.from_numpy(arr).reshape(shape_py).to(device=device, dtype=out_dtype).contiguous()


@torch.no_grad()
def pregather_ple_q8(
    tokens: Union[np.ndarray, torch.Tensor],
    ple_q8_gguf: Optional[Union[str, Path]],
    cfg: Qwen4Config,
    *,
    ple_info: Optional[GGUFTensorInfo] = None,
    ple_scale: float = 1.0,
    ple_table_mem: Optional[torch.Tensor] = None,
    dequant_device: Optional[torch.device] = None,
    chunk_rows: int = 262_144,
    slab_bytes: int = 64 * 1024 * 1024,
) -> Optional[torch.Tensor]:
    """Zero-RAM-bloat sequential-slab PLE pre-gather returning CPU BF16 `[N_seq, T, n_heads * ple_head_dim]`.

    Streams `per_layer_token_embd.weight` in sequential `64 MB` (`slab_bytes`) reads via `f.read(...)`
    with `np.searchsorted` on sorted `uniq_rows` so Modal Volume FUSE sees pure sequential I/O (zero
    random mmap page-fault stalls), dequantizes hit rows in bounded chunks, and gathers into compact
    BF16 (`~1.41 GB` for `336x1024`). When `ple_q8_gguf` is None, uses `ple_table_mem` (for synthetic
    unit tests) or returns `None`.
    """
    if not cfg.ple_layers or cfg.ple_n_heads <= 0:
        return None
    if ple_q8_gguf is None and ple_table_mem is None:
        return None

    row_ids = compute_ple_row_ids(
        tokens,
        ngram_size=cfg.ple_ngram_size,
        heads_per_ngram=cfg.ple_heads_per_ngram,
        eos_token_id=cfg.ple_eos_token_id,
        layer_multipliers=cfg.ple_layer_multipliers,
        head_offsets=cfg.ple_head_offsets,
        head_vocab_sizes=cfg.ple_head_vocab_sizes,
    )
    n_seq, seq_len, n_heads = row_ids.shape
    head_dim = cfg.ple_head_dim

    if ple_table_mem is not None:
        idx_t = torch.from_numpy(row_ids.reshape(-1)).long()
        gathered = ple_table_mem[idx_t].to(torch.bfloat16)
        if ple_scale != 1.0:
            gathered = (gathered.float() * float(ple_scale)).to(torch.bfloat16)
        return gathered.reshape(n_seq, seq_len, n_heads * head_dim).cpu()

    assert ple_q8_gguf is not None
    ple_path = Path(ple_q8_gguf)
    if ple_info is None:
        _, ple_tensors = read_gguf_index(ple_path)
        assert "per_layer_token_embd.weight" in ple_tensors, (
            f"per_layer_token_embd.weight missing from {ple_path}"
        )
        ple_info = ple_tensors["per_layer_token_embd.weight"]
        if "per_layer_token_embd.scale" in ple_tensors:
            with open(ple_path, "rb") as fh:
                s_raw = read_tensor_raw(fh, ple_tensors["per_layer_token_embd.scale"])
            ple_scale = float(np.ascontiguousarray(s_raw).view(np.float32)[0])

    n_rows_total, row_dim = ple_info.shape_py
    assert row_dim == head_dim, f"PLE row_dim={row_dim} != cfg.ple_head_dim={head_dim}"
    qtype = ple_info.qtype_id
    if qtype in BLOCK_SPECS_ALL:
        bsz, bbytes = BLOCK_SPECS_ALL[qtype]
    else:
        bsz, bbytes = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(qtype)]
    assert head_dim % bsz == 0
    blocks_per_row = head_dim // bsz
    row_bytes = blocks_per_row * bbytes

    flat_ids = row_ids.reshape(-1)
    uniq_rows, inv_idx = np.unique(flat_ids, return_inverse=True)
    n_uniq = int(uniq_rows.shape[0])
    if n_uniq == 0:
        return torch.empty((n_seq, seq_len, n_heads * head_dim), dtype=torch.bfloat16, device="cpu")
    assert int(uniq_rows[-1]) < n_rows_total, (
        f"PLE row id {int(uniq_rows[-1])} out of bounds for table with {n_rows_total} rows"
    )

    dq_dev = dequant_device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    uniq_bf16 = torch.empty((n_uniq, head_dim), dtype=torch.bfloat16, device="cpu")

    def _decode_ple_chunk(raw_chunk: np.ndarray, dst_start: int, dst_end: int) -> None:
        c_n = dst_end - dst_start
        if qtype == TYPE_Q8_0:
            blks = raw_chunk.reshape(c_n * blocks_per_row, 34)
            if dq_dev.type == "cuda":
                dec = dequantize_blocks_torch(blks, TYPE_Q8_0, device=dq_dev, out_dtype=torch.float32)
                if ple_scale != 1.0:
                    dec.mul_(float(ple_scale))
                uniq_bf16[dst_start:dst_end] = dec.reshape(c_n, head_dim).to(torch.bfloat16).cpu()
            else:
                d = np.ascontiguousarray(blks[:, :2]).view(np.float16).astype(np.float32)
                q = blks[:, 2:34].view(np.int8).astype(np.float32)
                dec_np = (d * q).reshape(c_n, head_dim)
                if ple_scale != 1.0:
                    dec_np *= float(ple_scale)
                uniq_bf16[dst_start:dst_end] = torch.from_numpy(dec_np).to(torch.bfloat16)
        elif qtype in (TYPE_BF16, TYPE_F16, TYPE_F32):
            tmp_info = GGUFTensorInfo(
                name=ple_info.name,
                dims_gguf=(head_dim, c_n),
                qtype_id=qtype,
                rel_offset=0,
                data_offset=0,
                n_elements=c_n * head_dim,
                n_bytes=raw_chunk.nbytes,
            )
            dec = _decode_raw_tensor(raw_chunk.reshape(-1), tmp_info, torch.device("cpu"), torch.float32)
            if ple_scale != 1.0:
                dec.mul_(float(ple_scale))
            uniq_bf16[dst_start:dst_end] = dec.to(torch.bfloat16)
        elif qtype in BLOCK_SPECS_ALL:
            dec = dequantize_blocks_torch(
                raw_chunk.reshape(c_n * blocks_per_row, bbytes),
                qtype,
                device=dq_dev,
                out_dtype=torch.float32,
            )
            if ple_scale != 1.0:
                dec.mul_(float(ple_scale))
            uniq_bf16[dst_start:dst_end] = dec.reshape(c_n, head_dim).to(torch.bfloat16).cpu()
        else:
            qenum = gguf.GGMLQuantizationType(qtype)
            dec_np = gguf.quants.dequantize(
                raw_chunk.reshape(c_n * blocks_per_row, bbytes), qenum
            ).astype(np.float32, copy=False).reshape(c_n, head_dim)
            if ple_scale != 1.0:
                dec_np *= float(ple_scale)
            uniq_bf16[dst_start:dst_end] = torch.from_numpy(dec_np).to(torch.bfloat16)

    rows_per_slab = max(1, int(slab_bytes) // row_bytes)
    row_start = int(uniq_rows[0])
    row_end = int(uniq_rows[-1]) + 1
    with open(ple_path, "rb") as fh:
        fh.seek(ple_info.data_offset + row_start * row_bytes)
        cur_row = row_start
        while cur_row < row_end:
            take_rows = min(rows_per_slab, row_end - cur_row)
            lo = int(np.searchsorted(uniq_rows, cur_row, side="left"))
            hi = int(np.searchsorted(uniq_rows, cur_row + take_rows, side="left"))
            if lo == hi:
                if lo >= n_uniq:
                    break
                cur_row = int(uniq_rows[lo])
                fh.seek(ple_info.data_offset + cur_row * row_bytes)
                continue
            need_bytes = take_rows * row_bytes
            buf = fh.read(need_bytes)
            assert len(buf) == need_bytes, (
                f"Short sequential slab read on {ple_path}: got {len(buf)} < {need_bytes} bytes"
            )
            slab_u8 = np.frombuffer(buf, dtype=np.uint8).reshape(take_rows, row_bytes)
            rel_rows = uniq_rows[lo:hi] - cur_row
            n_hit = hi - lo
            for s0 in range(0, n_hit, chunk_rows):
                s1 = min(n_hit, s0 + chunk_rows)
                raw_chunk = np.ascontiguousarray(slab_u8[rel_rows[s0:s1]])
                _decode_ple_chunk(raw_chunk, lo + s0, lo + s1)
            del slab_u8, buf
            cur_row += take_rows

    # Chunked gather into [N_seq * T * n_heads, head_dim] -> [N_seq, T, n_heads * head_dim]
    total_lookups = int(inv_idx.shape[0])
    out = torch.empty((total_lookups, head_dim), dtype=torch.bfloat16, device="cpu")
    gather_chunk = 1_048_576
    for i0 in range(0, total_lookups, gather_chunk):
        i1 = min(total_lookups, i0 + gather_chunk)
        out[i0:i1] = uniq_bf16[torch.from_numpy(inv_idx[i0:i1]).long()]
    del uniq_bf16, inv_idx, uniq_rows
    return out.reshape(n_seq, seq_len, n_heads * head_dim)


class Qwen4MultiShardGGUF:
    """Multi-shard GGUF index & fast GPU loader for Qwen4-35B-A3B (+ optional PLE & Unsloth competitor)."""

    def __init__(
        self,
        bf16_shards: Sequence[Union[str, Path]],
        ple_q8_gguf: Optional[Union[str, Path]] = None,
        unsloth_iq2xxs_shard1: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
    ) -> None:
        self.bf16_shards = [Path(p) for p in bf16_shards]
        assert len(self.bf16_shards) >= 1, "At least one BF16 shard path is required"
        self.ple_q8_gguf = Path(ple_q8_gguf) if ple_q8_gguf is not None else None
        if unsloth_iq2xxs_shard1 is None:
            self.unsloth_shards: List[Path] = []
        elif isinstance(unsloth_iq2xxs_shard1, (str, Path)):
            self.unsloth_shards = [Path(unsloth_iq2xxs_shard1)]
        else:
            self.unsloth_shards = [Path(p) for p in unsloth_iq2xxs_shard1]

        self.kv: Dict[str, Any] = {}
        self.bf16_index: Dict[str, Tuple[Path, GGUFTensorInfo]] = {}
        all_infos: Dict[str, GGUFTensorInfo] = {}
        for idx_s, sp in enumerate(self.bf16_shards):
            kv_s, t_s = read_gguf_index(sp)
            if idx_s == 0:
                self.kv.update(kv_s)
            else:
                for k, v in kv_s.items():
                    self.kv.setdefault(k, v)
            for name, info in t_s.items():
                self.bf16_index[name] = (sp, info)
                all_infos[name] = info

        self.ple_info: Optional[GGUFTensorInfo] = None
        self.ple_scale: float = 1.0
        if self.ple_q8_gguf is not None:
            _, ple_t = read_gguf_index(self.ple_q8_gguf)
            if "per_layer_token_embd.weight" in ple_t:
                self.ple_info = ple_t["per_layer_token_embd.weight"]
            if "per_layer_token_embd.scale" in ple_t:
                with open(self.ple_q8_gguf, "rb") as fh:
                    s_raw = read_tensor_raw(fh, ple_t["per_layer_token_embd.scale"])
                self.ple_scale = float(np.ascontiguousarray(s_raw).view(np.float32)[0])
        elif "per_layer_token_embd.weight" in self.bf16_index:
            self.ple_q8_gguf, self.ple_info = self.bf16_index["per_layer_token_embd.weight"]
            if "per_layer_token_embd.scale" in self.bf16_index:
                sp_s, info_s = self.bf16_index["per_layer_token_embd.scale"]
                with open(sp_s, "rb") as fh:
                    self.ple_scale = float(np.ascontiguousarray(read_tensor_raw(fh, info_s)).view(np.float32)[0])

        self.unsloth_index: Dict[str, Tuple[Path, GGUFTensorInfo]] = {}
        for up in self.unsloth_shards:
            _, u_t = read_gguf_index(up)
            for name, info in u_t.items():
                self.unsloth_index[name] = (up, info)

        self.cfg = Qwen4Config.from_gguf_kv(self.kv, all_infos)

    def has_tensor(self, name: str, source: str = "bf16") -> bool:
        idx = self.bf16_index if source == "bf16" else self.unsloth_index
        return name in idx

    def get_tensor_info(self, name: str, source: str = "bf16") -> GGUFTensorInfo:
        idx = self.bf16_index if source == "bf16" else self.unsloth_index
        return idx[name][1]

    def load_tensor(
        self,
        name: str,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
        source: str = "bf16",
    ) -> torch.Tensor:
        idx = self.bf16_index if source == "bf16" else self.unsloth_index
        sp, info = idx[name]
        if dtype is None:
            dtype = torch.float32 if info.qtype_id == TYPE_F32 else torch.bfloat16
        with open(sp, "rb") as fh:
            raw = read_tensor_raw(fh, info)
        return _decode_raw_tensor(raw, info, device=device, out_dtype=dtype)

    def pregather_ple(
        self,
        tokens: Union[np.ndarray, torch.Tensor],
        dequant_device: Optional[torch.device] = None,
    ) -> Optional[torch.Tensor]:
        return pregather_ple_q8(
            tokens,
            self.ple_q8_gguf,
            self.cfg,
            ple_info=self.ple_info,
            ple_scale=self.ple_scale,
            dequant_device=dequant_device,
        )

    def load_unsloth_expert_layer(
        self,
        il: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Optional[Dict[str, Any]]:
        """Load competitor quantized expert tensors + exact GGML qtypes for layer `il`."""
        g_name = f"blk.{il}.ffn_gate_exps.weight"
        u_name = f"blk.{il}.ffn_up_exps.weight"
        d_name = f"blk.{il}.ffn_down_exps.weight"
        gu_name = f"blk.{il}.ffn_gate_up_exps.weight"
        if d_name not in self.unsloth_index:
            return None
        d_info = self.get_tensor_info(d_name, source="unsloth")
        w_down = self.load_tensor(d_name, device=device, dtype=dtype, source="unsloth")
        if g_name in self.unsloth_index and u_name in self.unsloth_index:
            g_info = self.get_tensor_info(g_name, source="unsloth")
            u_info = self.get_tensor_info(u_name, source="unsloth")
            w_gate = self.load_tensor(g_name, device=device, dtype=dtype, source="unsloth")
            w_up = self.load_tensor(u_name, device=device, dtype=dtype, source="unsloth")
            q_gate, q_up = g_info.qtype_id, u_info.qtype_id
        elif gu_name in self.unsloth_index:
            gu_info = self.get_tensor_info(gu_name, source="unsloth")
            w_gu = self.load_tensor(gu_name, device=device, dtype=dtype, source="unsloth")
            half = w_gu.shape[1] // 2
            w_gate, w_up = w_gu[:, :half, :].contiguous(), w_gu[:, half:, :].contiguous()
            q_gate = q_up = gu_info.qtype_id
        else:
            return None
        return {
            "ffn_gate_exps": w_gate,
            "ffn_up_exps": w_up,
            "ffn_down_exps": w_down,
            "qtype_gate": int(q_gate),
            "qtype_up": int(q_up),
            "qtype_down": int(d_info.qtype_id),
        }

    def load_model_weights(self, device: torch.device) -> Qwen4ModelWeights:
        """Load 40-layer trunk (`blk.0..blk.{n_layer-1}`), strictly skipping `blk.{n_layer}.*` MTP."""
        cfg = self.cfg
        hc, d_m = cfg.hc_count, cfg.d_model

        def _ld(name: str, dt: torch.dtype) -> torch.Tensor:
            return self.load_tensor(name, device=device, dtype=dt, source="bf16")

        tok_embd = _ld("token_embd.weight", torch.bfloat16)
        output = _ld("output.weight", torch.bfloat16) if self.has_tensor("output.weight") else tok_embd
        out_hc_norm = _ld("output_hc_norm.weight", torch.float32).reshape(hc, d_m)
        out_hc_down = _ld("output_hc_down.weight", torch.bfloat16)
        out_hc_up = _ld("output_hc_up.weight", torch.bfloat16)

        layers: List[Qwen4LayerWeights] = []
        for il in range(cfg.n_layer):
            is_recr = bool(cfg.is_recr[il])
            lw = Qwen4LayerWeights(
                layer_idx=il,
                is_recr=is_recr,
                hc_attn_norm=_ld(f"blk.{il}.hc_attn_norm.weight", torch.float32).reshape(hc, d_m),
                hc_attn_up=_ld(f"blk.{il}.hc_attn_up.weight", torch.bfloat16),
                hc_ffn_norm=_ld(f"blk.{il}.hc_ffn_norm.weight", torch.float32).reshape(hc, d_m),
                hc_ffn_up=_ld(f"blk.{il}.hc_ffn_up.weight", torch.bfloat16),
            )
            if self.has_tensor(f"blk.{il}.hc_attn_down_inject.weight"):
                lw.hc_attn_down_inject = _ld(f"blk.{il}.hc_attn_down_inject.weight", torch.bfloat16)
            else:
                lw.hc_attn_down = _ld(f"blk.{il}.hc_attn_down.weight", torch.bfloat16)
                lw.hc_attn_inject = _ld(f"blk.{il}.hc_attn_inject.weight", torch.bfloat16)

            if self.has_tensor(f"blk.{il}.hc_ffn_down_inject.weight"):
                lw.hc_ffn_down_inject = _ld(f"blk.{il}.hc_ffn_down_inject.weight", torch.bfloat16)
            else:
                lw.hc_ffn_down = _ld(f"blk.{il}.hc_ffn_down.weight", torch.bfloat16)
                lw.hc_ffn_inject = _ld(f"blk.{il}.hc_ffn_inject.weight", torch.bfloat16)

            if is_recr:
                if self.has_tensor(f"blk.{il}.attn_qkv_gate.weight"):
                    lw.attn_qkv_gate = _ld(f"blk.{il}.attn_qkv_gate.weight", torch.bfloat16)
                else:
                    lw.attn_qkv = _ld(f"blk.{il}.attn_qkv.weight", torch.bfloat16)
                    lw.attn_gate = _ld(f"blk.{il}.attn_gate.weight", torch.bfloat16)
                if self.has_tensor(f"blk.{il}.ssm_beta_alpha.weight"):
                    lw.ssm_beta_alpha = _ld(f"blk.{il}.ssm_beta_alpha.weight", torch.float32)
                else:
                    lw.ssm_beta = _ld(f"blk.{il}.ssm_beta.weight", torch.float32)
                    lw.ssm_alpha = _ld(f"blk.{il}.ssm_alpha.weight", torch.float32)
                lw.ssm_conv1d = _ld(f"blk.{il}.ssm_conv1d.weight", torch.float32).reshape(-1, 1, cfg.ssm_conv_kernel)
                lw.ssm_dt_bias = _ld(f"blk.{il}.ssm_dt.bias", torch.float32).reshape(-1)
                a_name = f"blk.{il}.ssm_a" if self.has_tensor(f"blk.{il}.ssm_a") else f"blk.{il}.ssm_a.weight"
                lw.ssm_a = _ld(a_name, torch.float32).reshape(-1)
                lw.ssm_norm = _ld(f"blk.{il}.ssm_norm.weight", torch.float32).reshape(-1)
                lw.ssm_out = _ld(f"blk.{il}.ssm_out.weight", torch.bfloat16)
            else:
                lw.attn_q = _ld(f"blk.{il}.attn_q.weight", torch.bfloat16)
                lw.attn_k = _ld(f"blk.{il}.attn_k.weight", torch.bfloat16)
                lw.attn_v = _ld(f"blk.{il}.attn_v.weight", torch.bfloat16)
                lw.attn_output = _ld(f"blk.{il}.attn_output.weight", torch.bfloat16)
                lw.attn_q_norm = _ld(f"blk.{il}.attn_q_norm.weight", torch.float32).reshape(-1)
                lw.attn_k_norm = _ld(f"blk.{il}.attn_k_norm.weight", torch.float32).reshape(-1)

            if il in cfg.ple_layers and self.has_tensor(f"blk.{il}.ple_key.weight"):
                lw.ple_key = _ld(f"blk.{il}.ple_key.weight", torch.float32)
                lw.ple_value = _ld(f"blk.{il}.ple_value.weight", torch.float32)
                lw.ple_norm_key = _ld(f"blk.{il}.ple_norm_key.weight", torch.float32).reshape(hc, d_m)
                lw.ple_norm_query = _ld(f"blk.{il}.ple_norm_query.weight", torch.float32).reshape(hc, d_m)
                lw.ple_norm_conv = _ld(f"blk.{il}.ple_norm_conv.weight", torch.float32).reshape(hc, d_m)
                lw.ple_conv1d = _ld(f"blk.{il}.ple_conv1d.weight", torch.float32).reshape(
                    hc * d_m, 1, cfg.ple_conv_kernel
                )

            lw.ffn_gate_inp = _ld(f"blk.{il}.ffn_gate_inp.weight", torch.float32)
            if self.has_tensor(f"blk.{il}.ffn_gate_exps.weight"):
                lw.ffn_gate_exps = _ld(f"blk.{il}.ffn_gate_exps.weight", torch.bfloat16)
                lw.ffn_up_exps = _ld(f"blk.{il}.ffn_up_exps.weight", torch.bfloat16)
            else:
                gu = _ld(f"blk.{il}.ffn_gate_up_exps.weight", torch.bfloat16)
                half = gu.shape[1] // 2
                lw.ffn_gate_exps = gu[:, :half, :].contiguous()
                lw.ffn_up_exps = gu[:, half:, :].contiguous()
            lw.ffn_down_exps = _ld(f"blk.{il}.ffn_down_exps.weight", torch.bfloat16)

            if self.has_tensor(f"blk.{il}.ffn_up_shexp.weight"):
                lw.ffn_gate_inp_shexp = _ld(f"blk.{il}.ffn_gate_inp_shexp.weight", torch.float32).reshape(-1)
                lw.ffn_gate_shexp = _ld(f"blk.{il}.ffn_gate_shexp.weight", torch.bfloat16)
                lw.ffn_up_shexp = _ld(f"blk.{il}.ffn_up_shexp.weight", torch.bfloat16)
                lw.ffn_down_shexp = _ld(f"blk.{il}.ffn_down_shexp.weight", torch.bfloat16)

            layers.append(lw)

        return Qwen4ModelWeights(
            cfg=cfg,
            token_embd=tok_embd,
            output=output,
            output_hc_norm=out_hc_norm,
            output_hc_down=out_hc_down,
            output_hc_up=out_hc_up,
            layers=layers,
        )


# ---------------------------------------------------------------------------
# 2. Bit-Exact Qwen4-35B-A3B Native PyTorch Forward Engine
# ---------------------------------------------------------------------------

def grouped_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """FP32-variance RMSNorm over the last dim multiplied by pre-folded GGUF `weight` (`1 + w`)."""
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms) * weight.float()


def apply_partial_neox_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rope_dim: int,
) -> torch.Tensor:
    """Partial NeoX split-half RoPE on `x[..., :rope_dim]` (pairs `(j, j + rope_dim//2)`)."""
    half = rope_dim // 2
    x_rot = x[..., :rope_dim].float()
    x0 = x_rot[..., :half]
    x1 = x_rot[..., half:]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    if rope_dim < x.shape[-1]:
        return torch.cat([y0, y1, x[..., rope_dim:].float()], dim=-1).to(x.dtype)
    return torch.cat([y0, y1], dim=-1).to(x.dtype)


def gated_delta_net_recurrent_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    init_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact sequential Gated DeltaNet reference matching `ggml-cpu/ops.cpp:11507-11535`.

    Args:
      q, k, v: `[B, T, H, D]` (already modulo-head repeated to `H = num_v_heads`)
      g, beta: `[B, T, H]` (FP32, `g <= 0`, `beta in (0, 1)`)
      init_state: optional `[B, H, D, D]` FP32 (`S[i, j]` where `delta = beta*(v - exp(g)*S^T k)`)
    Returns:
      out: `[B, T, H, D]` FP32
      final_state: `[B, H, D, D]` FP32
    """
    qf, kf, vf = q.float(), k.float(), v.float()
    gf, bf = g.float(), beta.float()
    B, T, H, D = vf.shape
    scale = 1.0 / math.sqrt(float(D))
    S = (
        init_state.float().clone()
        if init_state is not None
        else torch.zeros((B, H, D, D), device=vf.device, dtype=torch.float32)
    )
    outs: List[torch.Tensor] = []
    for t in range(T):
        decay = torch.exp(gf[:, t, :])[:, :, None, None]  # [B, H, 1, 1]
        S = S * decay
        kt = kf[:, t, :, :]  # [B, H, D]
        vt = vf[:, t, :, :]  # [B, H, D]
        qt = qf[:, t, :, :]  # [B, H, D]
        bt = bf[:, t, :][:, :, None]  # [B, H, 1]
        pred = torch.einsum("bhij,bhi->bhj", S, kt)  # S^T k_t
        delta = (vt - pred) * bt
        S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)  # S += k_t delta_t^T
        ot = torch.einsum("bhij,bhi->bhj", S, qt) * scale
        outs.append(ot)
    return torch.stack(outs, dim=1), S


def gated_delta_net_chunked(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    init_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact WY chunked FP32 Gated DeltaNet (`chunk_size=64`), autograd-safe & zero-overflow.

    Matches `gated_delta_net_recurrent_ref` and `ops.cpp` to `< 1e-4` max abs diff:
      `S_t = exp(g_t) S_{t-1} + k_t delta_t^T`, `delta_t = beta_t (v_t - exp(g_t) S_{t-1}^T k_t)`,
      `out_t = (S_t^T q_t) / sqrt(D)`.
    """
    qf = q.float().transpose(1, 2).contiguous()  # [B, H, T, D]
    kf = k.float().transpose(1, 2).contiguous()
    vf = v.float().transpose(1, 2).contiguous()
    gf = g.float().transpose(1, 2).contiguous()  # [B, H, T]
    bf = beta.float().transpose(1, 2).contiguous()  # [B, H, T]

    B, H, T, D = vf.shape
    dev = vf.device
    scale = 1.0 / math.sqrt(float(D))

    C = min(chunk_size, max(T, 1))
    pad = (C - (T % C)) % C
    if pad > 0:
        qf = F.pad(qf, (0, 0, 0, pad))
        kf = F.pad(kf, (0, 0, 0, pad))
        vf = F.pad(vf, (0, 0, 0, pad))
        gf = F.pad(gf, (0, pad))
        bf = F.pad(bf, (0, pad))

    T_pad = T + pad
    n_chunks = T_pad // C

    qc = qf.view(B, H, n_chunks, C, D)
    kc = kf.view(B, H, n_chunks, C, D)
    vc = vf.view(B, H, n_chunks, C, D)
    gc = gf.view(B, H, n_chunks, C)
    bc = bf.view(B, H, n_chunks, C)

    g_cum = torch.cumsum(gc, dim=-1)  # [B, H, n_chunks, C]
    exp_g_cum = torch.exp(g_cum)

    tril_strict = torch.tril(torch.ones((C, C), device=dev, dtype=torch.bool), diagonal=-1)
    tril_incl = torch.tril(torch.ones((C, C), device=dev, dtype=torch.bool), diagonal=0)
    eye_c = torch.eye(C, device=dev, dtype=torch.float32)

    g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # [B, H, n_chunks, C, C]
    decay_strict = torch.exp(torch.where(tril_strict, g_diff, torch.zeros_like(g_diff))) * tril_strict.to(torch.float32)
    decay_incl = torch.exp(torch.where(tril_incl, g_diff, torch.zeros_like(g_diff))) * tril_incl.to(torch.float32)

    kk = torch.matmul(kc, kc.transpose(-1, -2))  # [B, H, n_chunks, C, C]
    L_mat = eye_c + bc.unsqueeze(-1) * decay_strict * kk  # unit lower-triangular

    rhs_w = (bc * exp_g_cum).unsqueeze(-1) * kc  # [B, H, n_chunks, C, D]
    rhs_u = bc.unsqueeze(-1) * vc  # [B, H, n_chunks, C, D]
    rhs_wu = torch.cat([rhs_w, rhs_u], dim=-1)  # [B, H, n_chunks, C, 2D]
    sol_wu = torch.linalg.solve_triangular(L_mat, rhs_wu, upper=False, unitriangular=True)
    W_all = sol_wu[..., :D]  # [B, H, n_chunks, C, D]
    U_all = sol_wu[..., D:]  # [B, H, n_chunks, C, D]

    qk = torch.matmul(qc, kc.transpose(-1, -2))  # [B, H, n_chunks, C, C]
    P_all = decay_incl * qk  # causal lower-triangular [B, H, n_chunks, C, C]

    g_end = g_cum[..., -1:]  # [B, H, n_chunks, 1]
    exp_g_tail = torch.exp(g_end - g_cum)  # [B, H, n_chunks, C]
    exp_g_end = torch.exp(g_end).unsqueeze(-1)  # [B, H, n_chunks, 1, 1]

    S = (
        init_state.float()
        if init_state is not None
        else torch.zeros((B, H, D, D), device=dev, dtype=torch.float32)
    )
    out_chunks: List[torch.Tensor] = []
    for c in range(n_chunks):
        W_c = W_all[:, :, c]  # [B, H, C, D]
        U_c = U_all[:, :, c]  # [B, H, C, D]
        P_c = P_all[:, :, c]  # [B, H, C, C]
        Q_c = qc[:, :, c]
        K_c = kc[:, :, c]

        delta_c = U_c - torch.matmul(W_c, S)  # [B, H, C, D]
        q_scaled = Q_c * exp_g_cum[:, :, c].unsqueeze(-1)
        out_c = (torch.matmul(q_scaled, S) + torch.matmul(P_c, delta_c)) * scale
        out_chunks.append(out_c)

        k_scaled = K_c * exp_g_tail[:, :, c].unsqueeze(-1)
        S = S * exp_g_end[:, :, c] + torch.matmul(k_scaled.transpose(-1, -2), delta_c)

    out_full = torch.cat(out_chunks, dim=2)[:, :, :T, :]  # [B, H, T, D]
    return out_full.transpose(1, 2).contiguous(), S


@dataclass
class PackedExpertPatch:
    """Compact CPU packed GGML uint8 patch dequantized on-the-fly inside `patch_experts`."""

    raw: np.ndarray
    qtype_id: int
    shape: Tuple[int, ...]


class Qwen4ForwardEngine:
    """Bit-exact native PyTorch forward engine for Qwen4-35B-A3B (`qwen4exp.cpp`)."""

    def __init__(self, weights: Qwen4ModelWeights, device: Optional[torch.device] = None) -> None:
        self.w = weights
        self.cfg = weights.cfg
        self.device = device or weights.token_embd.device
        self._rope_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_rope_cos_sin(self, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len not in self._rope_cache:
            half = self.cfg.rope_dim // 2
            inv_freq = 1.0 / (
                self.cfg.rope_theta
                ** (torch.arange(0, half, device=self.device, dtype=torch.float32) * (2.0 / float(self.cfg.rope_dim)))
            )
            pos = torch.arange(seq_len, device=self.device, dtype=torch.float32)
            freqs = torch.outer(pos, inv_freq)  # [T, half]
            self._rope_cache[seq_len] = (
                torch.cos(freqs)[None, :, None, :],
                torch.sin(freqs)[None, :, None, :],
            )
        return self._rope_cache[seq_len]

    @contextlib.contextmanager
    def patch_experts(
        self,
        overrides: Mapping[int, Mapping[str, Union[torch.Tensor, PackedExpertPatch]]],
    ) -> Iterator[None]:
        """Temporarily replace `ffn_{gate,up,down}_exps` (tensor or packed GGML bytes) and always restore."""
        saved: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        try:
            for il, ov in overrides.items():
                layer = self.w.layers[il]
                saved[il] = (layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps)
                for attr in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
                    if attr not in ov:
                        continue
                    val = ov[attr]
                    dst_dtype = getattr(layer, attr).dtype
                    if isinstance(val, PackedExpertPatch):
                        t = (
                            dequantize_blocks_torch(
                                val.raw, val.qtype_id, device=self.device, out_dtype=dst_dtype
                            )
                            .reshape(val.shape)
                            .contiguous()
                        )
                    else:
                        t = val.to(device=self.device, dtype=dst_dtype)
                    setattr(layer, attr, t)
            yield
        finally:
            for il, (g, u, d) in saved.items():
                layer = self.w.layers[il]
                layer.ffn_gate_exps = g
                layer.ffn_up_exps = u
                layer.ffn_down_exps = d

    def hc_mix(
        self,
        res_hc: torch.Tensor,
        w_norm: torch.Tensor,
        *,
        w_down_inject: Optional[torch.Tensor] = None,
        w_down: Optional[torch.Tensor] = None,
        w_up: Optional[torch.Tensor] = None,
        w_inject: Optional[torch.Tensor] = None,
        return_effective_gain: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, T, hc, D = res_hc.shape
        inv_hc = 1.0 / float(hc)
        xf = res_hc.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.cfg.rms_eps)  # [B, T, hc, 1]
        xn = (xf * inv_rms) * w_norm.float().view(1, 1, hc, D)
        xn_act = xn.to(res_hc.dtype)
        xn_flat = xn_act.reshape(B, T, hc * D)

        if w_down_inject is not None:
            li = F.linear(xn_flat, w_down_inject.to(xn_flat.dtype)) * inv_hc
            lo = li[..., :-hc]
            inject: Optional[torch.Tensor] = li[..., -hc:]
        else:
            assert w_down is not None
            lo = F.linear(xn_flat, w_down.to(xn_flat.dtype)) * inv_hc
            inject = (
                F.linear(xn_flat, w_inject.to(xn_flat.dtype)) * inv_hc
                if w_inject is not None
                else None
            )

        assert w_up is not None
        gate = F.linear(F.silu(lo.float()).to(w_up.dtype), w_up).float()
        sig_gate = torch.sigmoid(gate).view(B, T, hc, D)
        mixed = (xn * sig_gate).mean(dim=2).to(res_hc.dtype)

        eff_gain: Optional[torch.Tensor] = None
        if return_effective_gain:
            # Per-stream diagonal gain through RMSNorm + gamma + sigmoid gate: [B, T, hc, D]
            eff_gain = inv_rms * w_norm.float().view(1, 1, hc, D) * sig_gate
        return mixed, inject, eff_gain

    @staticmethod
    def hc_combine(
        res_hc: torch.Tensor,
        block_out: torch.Tensor,
        inject: torch.Tensor,
    ) -> torch.Tensor:
        w = (2.0 * torch.sigmoid(inject.float())).unsqueeze(-1)  # [B, T, hc, 1]
        return (res_hc.float() + w * block_out.float().unsqueeze(2)).to(res_hc.dtype)

    def forward_ple(
        self,
        res_hc: torch.Tensor,
        ple_emb: torch.Tensor,
        layer: Qwen4LayerWeights,
    ) -> torch.Tensor:
        assert layer.ple_key is not None and layer.ple_value is not None
        assert layer.ple_norm_key is not None and layer.ple_norm_query is not None
        assert layer.ple_norm_conv is not None and layer.ple_conv1d is not None
        B, T, hc, D = res_hc.shape
        emb = ple_emb.float()
        key = F.linear(emb, layer.ple_key.float()).view(B, T, hc, D)
        val = F.linear(emb, layer.ple_value.float())  # [B, T, D]

        key_n = grouped_rms_norm(key, layer.ple_norm_key.view(1, 1, hc, D), self.cfg.rms_eps)
        qry_n = grouped_rms_norm(res_hc.float(), layer.ple_norm_query.view(1, 1, hc, D), self.cfg.rms_eps)
        s = (key_n * qry_n).sum(dim=-1, keepdim=True) / math.sqrt(float(D))
        gate = torch.sigmoid(torch.sign(s) * torch.sqrt(s.abs().clamp(min=1e-6)))
        gated = val.unsqueeze(2) * gate  # [B, T, hc, D]

        normed = grouped_rms_norm(
            gated, layer.ple_norm_conv.view(1, 1, hc, D), self.cfg.rms_eps
        ).reshape(B, T, hc * D)
        kern = self.cfg.ple_conv_kernel
        dil = self.cfg.ple_ngram_size
        pad_left = (kern - 1) * dil
        x_pad = F.pad(normed.transpose(1, 2), (pad_left, 0))
        conv_out = F.conv1d(
            x_pad,
            layer.ple_conv1d.float().reshape(hc * D, 1, kern),
            dilation=dil,
            groups=hc * D,
        )
        conv_out = F.silu(conv_out).transpose(1, 2).reshape(B, T, hc, D)
        return (res_hc.float() + gated + conv_out).to(res_hc.dtype)

    def forward_linear_attn(self, cur: torch.Tensor, layer: Qwen4LayerWeights) -> torch.Tensor:
        B, T, _ = cur.shape
        n_kh = self.cfg.ssm_n_k_heads
        n_vh = self.cfg.ssm_n_v_heads
        d_k = self.cfg.ssm_d_state
        d_v = self.cfg.ssm_d_state
        key_dim = n_kh * d_k
        val_dim = n_vh * d_v
        conv_dim = 2 * key_dim + val_dim

        if layer.attn_qkv_gate is not None:
            qkvz = F.linear(cur, layer.attn_qkv_gate.to(cur.dtype))
            qkv_mixed = qkvz[..., :conv_dim]
            z = qkvz[..., conv_dim:]
        else:
            assert layer.attn_qkv is not None and layer.attn_gate is not None
            qkv_mixed = F.linear(cur, layer.attn_qkv.to(cur.dtype))
            z = F.linear(cur, layer.attn_gate.to(cur.dtype))

        if layer.ssm_beta_alpha is not None:
            ba = F.linear(cur.float(), layer.ssm_beta_alpha.float())
            beta = torch.sigmoid(ba[..., :n_vh])
            alpha = ba[..., n_vh:]
        else:
            assert layer.ssm_beta is not None and layer.ssm_alpha is not None
            beta = torch.sigmoid(F.linear(cur.float(), layer.ssm_beta.float()))
            alpha = F.linear(cur.float(), layer.ssm_alpha.float())

        assert layer.ssm_dt_bias is not None and layer.ssm_a is not None
        assert layer.ssm_conv1d is not None and layer.ssm_norm is not None and layer.ssm_out is not None
        g = F.softplus(alpha + layer.ssm_dt_bias.float()) * layer.ssm_a.float()

        pad_left = self.cfg.ssm_conv_kernel - 1
        x_pad = F.pad(qkv_mixed.float().transpose(1, 2), (pad_left, 0))
        qkv_c = F.conv1d(
            x_pad,
            layer.ssm_conv1d.float().reshape(conv_dim, 1, self.cfg.ssm_conv_kernel),
            groups=conv_dim,
        )
        qkv_c = F.silu(qkv_c).transpose(1, 2)

        q = qkv_c[..., :key_dim].view(B, T, n_kh, d_k)
        k = qkv_c[..., key_dim : 2 * key_dim].view(B, T, n_kh, d_k)
        v = qkv_c[..., 2 * key_dim :].view(B, T, n_vh, d_v)

        # Exact build_gdn_l2_norm: x / sqrt(sum(x^2) + eps)
        q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + self.cfg.rms_eps)
        k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + self.cfg.rms_eps)

        # CRITICAL ops.cpp:11417 modulo head mapping (iq1 = iv1 % neq1 -> repeat, NOT repeat_interleave!)
        rep = n_vh // n_kh
        if rep > 1:
            q = q.repeat(1, 1, rep, 1)
            k = k.repeat(1, 1, rep, 1)

        out, _ = gated_delta_net_chunked(q, k, v, g, beta, chunk_size=64)
        z_4d = z.float().view(B, T, n_vh, d_v)
        out_norm = grouped_rms_norm(out, layer.ssm_norm.float().view(1, 1, 1, d_v), self.cfg.rms_eps)
        out_gated = (out_norm * torch.sigmoid(z_4d)).reshape(B, T, val_dim)
        return F.linear(out_gated.to(layer.ssm_out.dtype), layer.ssm_out).to(cur.dtype)

    def forward_full_attn(self, cur: torch.Tensor, layer: Qwen4LayerWeights) -> torch.Tensor:
        assert layer.attn_q is not None and layer.attn_k is not None and layer.attn_v is not None
        assert layer.attn_q_norm is not None and layer.attn_k_norm is not None and layer.attn_output is not None
        B, T, _ = cur.shape
        assert T <= self.cfg.indexer_top_k, (
            f"QSA sequence length T={T} exceeds indexer_top_k={self.cfg.indexer_top_k}; "
            "dense causal SDPA is only exact when T <= indexer_top_k"
        )
        n_h = self.cfg.n_head
        n_kv = self.cfg.n_head_kv
        hd = self.cfg.head_dim

        q_full = F.linear(cur, layer.attn_q.to(cur.dtype)).view(B, T, n_h, 2, hd)
        q = q_full[..., 0, :]
        gate = q_full[..., 1, :]
        k = F.linear(cur, layer.attn_k.to(cur.dtype)).view(B, T, n_kv, hd)
        v = F.linear(cur, layer.attn_v.to(cur.dtype)).view(B, T, n_kv, hd)

        q = grouped_rms_norm(q, layer.attn_q_norm.view(1, 1, 1, hd), self.cfg.rms_eps)
        k = grouped_rms_norm(k, layer.attn_k_norm.view(1, 1, 1, hd), self.cfg.rms_eps)

        cos, sin = self._get_rope_cos_sin(T)
        q = apply_partial_neox_rope(q, cos, sin, self.cfg.rope_dim)
        k = apply_partial_neox_rope(k, cos, sin, self.cfg.rope_dim)

        q_t = q.to(v.dtype).transpose(1, 2)  # [B, n_h, T, hd]
        k_t = k.to(v.dtype).transpose(1, 2)  # [B, n_kv, T, hd]
        v_t = v.transpose(1, 2)  # [B, n_kv, T, hd]
        scale = 1.0 / math.sqrt(float(hd))

        if _SDPA_SUPPORTS_GQA:
            attn_out = F.scaled_dot_product_attention(
                q_t, k_t, v_t, is_causal=True, enable_gqa=(n_h != n_kv), scale=scale
            )
        else:
            rep = n_h // n_kv
            attn_out = F.scaled_dot_product_attention(
                q_t,
                k_t.repeat_interleave(rep, dim=1),
                v_t.repeat_interleave(rep, dim=1),
                is_causal=True,
                scale=scale,
            )

        attn_out = attn_out.transpose(1, 2).float()  # [B, T, n_h, hd]
        gated = (attn_out * torch.sigmoid(gate.float())).reshape(B, T, n_h * hd)
        return F.linear(gated.to(layer.attn_output.dtype), layer.attn_output).to(cur.dtype)

    def forward_moe_ffn(
        self,
        cur: torch.Tensor,
        layer: Qwen4LayerWeights,
        *,
        on_expert_activations: Optional[Callable[[int, torch.Tensor, torch.Tensor], None]] = None,
        return_router_info: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, D = cur.shape
        N = B * T
        E = self.cfg.n_expert
        k = self.cfg.top_k
        x_flat = cur.reshape(N, D)

        router_logits = F.linear(x_flat.float(), layer.ffn_gate_inp.float())  # [N, E]
        probs = torch.softmax(router_logits, dim=-1)
        top_w, top_idx = torch.topk(probs, k=k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        if self.cfg.expert_weights_scale != 1.0:
            top_w = top_w * self.cfg.expert_weights_scale

        flat_e = top_idx.reshape(-1)
        flat_tok = torch.arange(N, device=cur.device).repeat_interleave(k)
        flat_w = top_w.reshape(-1)

        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]

        counts = torch.bincount(sorted_e, minlength=E)
        counts_list = counts.tolist()
        x_sorted = x_flat[sorted_tok]
        y_sorted = torch.empty((N * k, D), device=cur.device, dtype=torch.float32)

        w_gate = layer.ffn_gate_exps
        w_up = layer.ffn_up_exps
        w_down = layer.ffn_down_exps
        off = 0
        for e in range(E):
            cnt = counts_list[e]
            if cnt == 0:
                continue
            xe = x_sorted[off : off + cnt]
            ge = F.linear(xe.to(w_gate.dtype), w_gate[e])
            ue = F.linear(xe.to(w_up.dtype), w_up[e])
            he = F.silu(ge.float()) * ue.float()
            if on_expert_activations is not None:
                on_expert_activations(e, xe, he)
            ye = F.linear(he.to(w_down.dtype), w_down[e]).float()
            y_sorted[off : off + cnt] = ye * sorted_w[off : off + cnt, None]
            off += cnt

        moe_out = torch.zeros((N, D), device=cur.device, dtype=torch.float32)
        moe_out.index_add_(0, sorted_tok, y_sorted)

        if layer.ffn_up_shexp is not None:
            assert layer.ffn_gate_shexp is not None and layer.ffn_down_shexp is not None
            assert layer.ffn_gate_inp_shexp is not None
            sh_g = F.linear(x_flat.to(layer.ffn_gate_shexp.dtype), layer.ffn_gate_shexp)
            sh_u = F.linear(x_flat.to(layer.ffn_up_shexp.dtype), layer.ffn_up_shexp)
            sh_h = F.silu(sh_g.float()) * sh_u.float()
            sh_y = F.linear(sh_h.to(layer.ffn_down_shexp.dtype), layer.ffn_down_shexp).float()
            sh_gate = torch.sigmoid(x_flat.float() @ layer.ffn_gate_inp_shexp.float()).unsqueeze(-1)
            ffn_out = moe_out + sh_y * sh_gate
        else:
            ffn_out = moe_out

        rinfo = (
            {
                "router_logits": router_logits.view(B, T, E),
                "top_idx": top_idx.view(B, T, k),
                "top_w": top_w.view(B, T, k),
                "counts": counts,
            }
            if return_router_info
            else None
        )
        return ffn_out.view(B, T, D).to(cur.dtype), rinfo

    def forward_layer(
        self,
        res_hc: torch.Tensor,
        il: int,
        ple_emb: Optional[torch.Tensor] = None,
        *,
        on_expert_activations: Optional[Callable[[int, torch.Tensor, torch.Tensor], None]] = None,
        return_layer_aux: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
        layer = self.w.layers[il]
        if il in self.cfg.ple_layers and layer.ple_key is not None and ple_emb is not None:
            res_hc = self.forward_ple(res_hc, ple_emb, layer)

        cur_attn, inj_attn, _ = self.hc_mix(
            res_hc,
            layer.hc_attn_norm,
            w_down_inject=layer.hc_attn_down_inject,
            w_down=layer.hc_attn_down,
            w_up=layer.hc_attn_up,
            w_inject=layer.hc_attn_inject,
        )
        assert inj_attn is not None
        attn_out = self.forward_linear_attn(cur_attn, layer) if layer.is_recr else self.forward_full_attn(cur_attn, layer)
        res_hc = self.hc_combine(res_hc, attn_out, inj_attn)

        cur_ffn, inj_ffn, ffn_eff_gain = self.hc_mix(
            res_hc,
            layer.hc_ffn_norm,
            w_down_inject=layer.hc_ffn_down_inject,
            w_down=layer.hc_ffn_down,
            w_up=layer.hc_ffn_up,
            w_inject=layer.hc_ffn_inject,
            return_effective_gain=return_layer_aux,
        )
        assert inj_ffn is not None
        res_hc_pre_ffn_combine = res_hc if return_layer_aux else None
        ffn_out, rinfo = self.forward_moe_ffn(
            cur_ffn,
            layer,
            on_expert_activations=on_expert_activations,
            return_router_info=return_layer_aux,
        )
        res_hc = self.hc_combine(res_hc, ffn_out, inj_ffn)

        aux: Optional[Dict[str, Any]] = None
        if return_layer_aux:
            aux = {
                "ffn_in": cur_ffn,
                "ffn_out": ffn_out,
                "ffn_inject": inj_ffn,
                "ffn_eff_gain": ffn_eff_gain,
                "res_hc_pre_ffn_combine": res_hc_pre_ffn_combine,
                **(rinfo or {}),
            }
        return res_hc, aux

    def forward(
        self,
        tokens: torch.Tensor,
        ple_emb: Optional[torch.Tensor] = None,
        *,
        return_logits: bool = True,
        layer_hooks: Optional[Mapping[int, Callable[[int, Dict[str, Any]], None]]] = None,
        expert_hooks: Optional[Mapping[int, Callable[[int, torch.Tensor, torch.Tensor], None]]] = None,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        toks = tokens.to(device=self.device, dtype=torch.long)
        B, T = toks.shape
        x0 = F.embedding(toks, self.w.token_embd)  # [B, T, D] BF16
        res_hc = x0.unsqueeze(2).expand(B, T, self.cfg.hc_count, self.cfg.d_model).clone()
        ple_dev = ple_emb.to(device=self.device, dtype=torch.bfloat16) if ple_emb is not None else None

        for il in range(self.cfg.n_layer):
            need_aux = bool(layer_hooks and il in layer_hooks)
            exp_cb = expert_hooks.get(il) if expert_hooks else None
            res_hc, aux = self.forward_layer(
                res_hc,
                il,
                ple_emb=ple_dev,
                on_expert_activations=exp_cb,
                return_layer_aux=need_aux,
            )
            if need_aux and aux is not None and layer_hooks is not None:
                layer_hooks[il](il, aux)

        cur_head, _, _ = self.hc_mix(
            res_hc,
            self.w.output_hc_norm,
            w_down=self.w.output_hc_down,
            w_up=self.w.output_hc_up,
        )
        logits = (
            F.linear(cur_head.to(self.w.output.dtype), self.w.output).float()
            if return_logits
            else None
        )
        return logits, cur_head


# ---------------------------------------------------------------------------
# 3. Pillar XXIII (`T23a–T23e`) EB-MoE, D^+_512 Gauge, WNormSort & Row-Coupled CDQ
# ---------------------------------------------------------------------------

@torch.no_grad()
def eb_shrink_expert_hessians(
    H_sum: torch.Tensor,
    counts: torch.Tensor,
    *,
    tau: float = 256.0,
    lw_eta: float = 0.28,
    damp_frac: float = 0.01,
    inplace: bool = False,
) -> torch.Tensor:
    """Empirical-Bayes MoE Hessian shrinkage + Ledoit-Wolf shrinkage + relative damping (`Pillar II / T23d`).

    Args:
      H_sum: `[E, d, d]` raw unnormalized outer-product sum `sum_{t in S_e} x_t x_t^T`.
      counts: `[E]` per-expert calibration token counts `N_e`.
      inplace: if True and `H_sum` is FP32, overwrite `H_sum` in-place (0 extra VRAM for `[256, 2048, 2048]`).
    Returns:
      H_eb: `[E, d, d]` FP32 symmetric positive-definite shrunk Hessians.
    """
    E, d, d2 = H_sum.shape
    assert d == d2
    dev = H_sum.device
    cnt = counts.to(device=dev, dtype=torch.float32)
    total_n = cnt.sum().clamp_min(1.0)
    H_pool = H_sum.float().sum(dim=0) / total_n
    H_pool = 0.5 * (H_pool + H_pool.T)

    out = H_sum if (inplace and H_sum.dtype == torch.float32) else H_sum.float().clone()
    eta = float(lw_eta)
    df = float(damp_frac)
    tau_f = float(tau)
    for e in range(E):
        n_e = float(cnt[e].item())
        alpha_e = tau_f / (n_e + tau_f)
        H_e = out[e]
        if n_e > 0.0:
            H_e.mul_((1.0 - alpha_e) / n_e).add_(H_pool, alpha=alpha_e)
        else:
            H_e.copy_(H_pool)
        H_e.copy_(0.5 * (H_e + H_e.T))
        if eta > 0.0:
            d_orig = H_e.diagonal().clone()
            H_e.mul_(1.0 - eta)
            H_e.diagonal().copy_(d_orig)
        if df > 0.0:
            mean_diag = float(H_e.diagonal().clamp_min(1e-8).mean().item())
            H_e.diagonal().add_(df * mean_diag)
    return out


@torch.no_grad()
def compute_swiglu_d512_gauge(
    W_down: torch.Tensor,
    H_down_diag: torch.Tensor,
    *,
    gamma: float = 0.5,
    clamp_lo: float = 0.75,
    clamp_hi: float = 1.33,
) -> torch.Tensor:
    """Per-expert Cauchy-Schwarz SwiGLU `D^+_{512}` gauge `s_e` (`[E, d_ff]`) (`T23e`).

    Median-normalized per expert so `s_e` is dimensionless and centered at `1.0` before clamping
    to `[clamp_lo, clamp_hi]` (`[0.75, 1.33]`):
      `ratio_e = (act_rms_e / wdown_col_rms_e)^gamma`, `s_e = clamp(ratio_e / median(ratio_e), lo, hi)`.
    In `apply_swiglu_d512_gauge`: `W_down' = W_down * s_e`, `W_up' = W_up / s_e`, `H_down' = D^{-1} H_down D^{-1}`
    (protecting salient high-activation channels & shrinking outlier weight columns while keeping
    `SwiGLU` output bit-identical!).
    """
    act_rms = H_down_diag.float().clamp_min(1e-12).sqrt()  # [E, d_ff]
    wdown_col_rms = W_down.float().square().mean(dim=1).clamp_min(1e-12).sqrt()  # [E, d_ff]
    ratio = (act_rms / wdown_col_rms).pow(float(gamma))
    med = ratio.median(dim=-1, keepdim=True).values.clamp_min(1e-6)
    return (ratio / med).clamp(float(clamp_lo), float(clamp_hi))


@torch.no_grad()
def apply_swiglu_d512_gauge(
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    H_down: torch.Tensor,
    s_e: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply bit-exact SwiGLU `D^+_{512}` gauge (`W_up / s_e`, `W_down * s_e`, `H_down / (s_e s_e^T)`)."""
    sf = s_e.to(device=W_down.device, dtype=torch.float32)
    inv_s = 1.0 / sf
    W_up_g = (W_up.float() * inv_s[:, :, None]).to(W_up.dtype)
    W_down_g = (W_down.float() * sf[:, None, :]).to(W_down.dtype)
    H_down_g = H_down.float() * (inv_s[:, :, None] * inv_s[:, None, :])
    return W_up_g, W_down_g, H_down_g


@torch.no_grad()
def compute_wnormsort_perm(W_down: torch.Tensor) -> torch.Tensor:
    """Zero-sample `T23e(4)` `WNormSort S_{512}`: sort each expert's channels by `||W_down[e,:,j]||_2` desc."""
    col_norms = W_down.float().norm(dim=1)  # [E, d_ff]
    return torch.argsort(col_norms, dim=-1, descending=True)  # [E, d_ff]


@torch.no_grad()
def apply_wnormsort_perm(
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    H_down: Optional[torch.Tensor],
    perm: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Permute `gate/up` rows, `down` cols, and `H_down` identically per expert (0 calibration samples)."""
    E = W_down.shape[0]
    p = perm.to(device=W_down.device, dtype=torch.long)
    e_idx = torch.arange(E, device=W_down.device)[:, None]
    W_gate_p = W_gate[e_idx, p, :].contiguous()
    W_up_p = W_up[e_idx, p, :].contiguous()
    W_down_p = W_down.gather(2, p[:, None, :].expand(-1, W_down.shape[1], -1)).contiguous()
    if H_down is None:
        return W_gate_p, W_up_p, W_down_p, None
    H_tmp = H_down.gather(1, p[:, :, None].expand(-1, -1, H_down.shape[2]))
    H_down_p = H_tmp.gather(2, p[:, None, :].expand(-1, H_down.shape[1], -1)).contiguous()
    return W_gate_p, W_up_p, W_down_p, H_down_p


def _normalize_supported_qtype(qtype_id: int) -> int:
    if qtype_id in CDQUANT_SUPPORTED_QTYPES:
        return qtype_id
    # Map unsupported formats (e.g. Q2_K/Q3_K/IQ1_S) to closest supported GGML format with warning
    logger.warning(
        "[qwen4_moe_canary] qtype_id=%d (%s) not in CDQUANT_SUPPORTED_QTYPES; mapping to IQ2_S",
        qtype_id,
        TYPE_NAMES.get(qtype_id, str(qtype_id)),
    )
    return TYPE_IQ2_S


@torch.no_grad()
def _proj_iq_subblock_batched_experts(
    W_sub: torch.Tensor,
    db_c: torch.Tensor,
    h_c: torch.Tensor,
    qtype_id: int,
    tbl: Dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched IQ2/IQ3 lattice projection for `[Ec, M, nt, t_w]` where `h_c` is `[Ec, nt, t_w]`.

    Returns `(g_arr, s_arr_or_sneg, Q_u [Ec, M, nt * t_w])` with ZERO Python loops over `Ec` or `M`.
    """
    Ec, M, nt, t_w = W_sub.shape
    grid = tbl["grids"][qtype_id]
    g2 = grid.square()
    dba = db_c.abs().clamp_min(1e-12).unsqueeze(-1)  # [Ec, M, nt, 1]
    nz_db = (db_c.abs() > 1e-12).unsqueeze(-1)

    if qtype_id in (TYPE_IQ2_S, TYPE_IQ3_S):
        h_gn2 = torch.matmul(h_c, g2.T)  # [Ec, nt, K]
        dot = torch.matmul(W_sub.abs() * h_c[:, None, :, :], grid.T)  # [Ec, M, nt, K]
        scores = dba.square() * h_gn2[:, None, :, :] - 2.0 * dba * dot
        gidx = scores.argmin(dim=-1)  # [Ec, M, nt]
        s_neg = (W_sub < 0.0) ^ (db_c.unsqueeze(-1) < 0.0)  # [Ec, M, nt, t_w]
        q_u = torch.where(nz_db, grid[gidx] * torch.where(s_neg, -1.0, 1.0), torch.zeros_like(W_sub))
        return gidx.to(torch.int32), s_neg, q_u.reshape(Ec, M, nt * t_w)

    ksigns_pm1 = tbl["ksigns_pm1"]
    mask_to_sidx = tbl["mask_to_sidx"]
    bit_w = (1 << tbl["s07_i64"]).view(1, 1, 1, 8)
    w_eff = torch.where(db_c.unsqueeze(-1) >= 0.0, W_sub, -W_sub)
    abs_y = w_eff.abs()
    neg = w_eff < 0.0
    odd = (neg.sum(dim=-1) & 1).bool()  # [Ec, M, nt]

    if qtype_id in (TYPE_IQ2_XXS, TYPE_IQ2_XS):
        abs_h = abs_y * h_c[:, None, :, :]  # [Ec, M, nt, 8]
        h_gn2 = torch.matmul(h_c, g2.T)  # [Ec, nt, K]
        dot = torch.matmul(abs_h, grid.T)  # [Ec, M, nt, K]
        scores = dba.square() * h_gn2[:, None, :, :] - 2.0 * dba * dot
        cand_g_even = scores.argmin(dim=-1)
        min_raw, min_j = (abs_h.unsqueeze(-2) * grid.view(1, 1, 1, grid.shape[0], 8)).min(dim=-1)
        best_g_odd = (scores + (4.0 * dba) * min_raw).argmin(dim=-1)
        flip_j = min_j.gather(-1, best_g_odd.unsqueeze(-1)).squeeze(-1)
        cand_g = torch.where(odd, best_g_odd, cand_g_even)
        flip_mask = torch.zeros_like(neg)
        flip_mask.scatter_(-1, flip_j.unsqueeze(-1), odd.unsqueeze(-1))
        final_neg = neg ^ flip_mask
        sidx = mask_to_sidx[(final_neg.long() * bit_w).sum(dim=-1)]
        q_u = torch.where(nz_db, grid[cand_g] * ksigns_pm1[sidx], torch.zeros_like(W_sub))
        return cand_g.to(torch.int32), sidx.to(torch.uint8), q_u.reshape(Ec, M, nt * t_w)

    # TYPE_IQ3_XXS: exact paired 4D+4D parity search
    even_g: List[torch.Tensor] = []
    even_cost: List[torch.Tensor] = []
    odd_g: List[torch.Tensor] = []
    odd_cost: List[torch.Tensor] = []
    odd_j: List[torch.Tensor] = []
    for a in (0, 1):
        ya = abs_y[..., 4 * a : 4 * a + 4]
        ha = h_c[..., 4 * a : 4 * a + 4]  # [Ec, nt, 4]
        ya_h = ya * ha[:, None, :, :]
        h_gn2 = torch.matmul(ha, g2.T)  # [Ec, nt, 256]
        dot = torch.matmul(ya_h, grid.T)  # [Ec, M, nt, 256]
        sc_e = dba.square() * h_gn2[:, None, :, :] - 2.0 * dba * dot
        ec, eg = sc_e.min(dim=-1)
        even_g.append(eg)
        even_cost.append(ec)
        mr, mj = (ya_h.unsqueeze(-2) * grid.view(1, 1, 1, grid.shape[0], 4)).min(dim=-1)
        oc, og = (sc_e + (4.0 * dba) * mr).min(dim=-1)
        odd_cost.append(oc)
        odd_g.append(og)
        odd_j.append(mj.gather(-1, og.unsqueeze(-1)).squeeze(-1))

    use0 = (odd_cost[0] + even_cost[1]) <= (even_cost[0] + odd_cost[1])
    g0 = torch.where(odd, torch.where(use0, odd_g[0], even_g[0]), even_g[0])
    g1 = torch.where(odd, torch.where(use0, even_g[1], odd_g[1]), even_g[1])
    flip_pos = torch.where(use0, odd_j[0], odd_j[1] + 4)
    flip_mask = torch.zeros_like(neg)
    flip_mask.scatter_(-1, flip_pos.unsqueeze(-1), odd.unsqueeze(-1))
    final_neg = neg ^ flip_mask
    sidx = mask_to_sidx[(final_neg.long() * bit_w).sum(dim=-1)]
    q_u = torch.where(nz_db, torch.cat([grid[g0], grid[g1]], dim=-1) * ksigns_pm1[sidx], torch.zeros_like(W_sub))
    g_pair = torch.stack([g0, g1], dim=-1).reshape(Ec, M, 2 * nt).to(torch.int32)
    return g_pair, sidx.to(torch.uint8), q_u.reshape(Ec, M, nt * t_w)


@torch.no_grad()
def _prepare_batched_expert_cholesky(
    H_c: torch.Tensor,
    *,
    damp_frac: float = 1e-4,
    use_block_order: bool = True,
    subblock_ldlq: bool = True,
) -> Dict[str, Any]:
    """Prepare batched Block-ActOrder FP64 Cholesky & 32-col sub-block Schur factors for `[Ec, K, K]`."""
    Ec, K, _ = H_c.shape
    dev = H_c.device
    n_blk = K // 256
    H_obj = 0.5 * (H_c.float() + H_c.float().transpose(-1, -2))
    if damp_frac > 0.0:
        dmean = H_obj.diagonal(dim1=-2, dim2=-1).clamp_min(1e-8).mean(dim=-1)  # [Ec]
        diag_idx = torch.arange(K, device=dev)
        H_obj[:, diag_idx, diag_idx] += (float(damp_frac) * dmean)[:, None]

    if use_block_order and n_blk > 1:
        diag_blk = H_obj.diagonal(dim1=-2, dim2=-1).reshape(Ec, n_blk, 256).sum(dim=-1)
        blk_perm = torch.argsort(diag_blk, dim=-1, descending=True)  # [Ec, n_blk]
    else:
        blk_perm = torch.arange(n_blk, device=dev).unsqueeze(0).expand(Ec, -1).contiguous()
    inv_blk_perm = torch.argsort(blk_perm, dim=-1)
    col_perm = (blk_perm[:, :, None] * 256 + torch.arange(256, device=dev)[None, None, :]).reshape(Ec, K)
    inv_col_perm = torch.argsort(col_perm, dim=-1)

    if use_block_order and n_blk > 1:
        Hp = H_obj.gather(1, col_perm[:, :, None].expand(-1, -1, K)).gather(
            2, col_perm[:, None, :].expand(-1, K, -1)
        )
    else:
        Hp = H_obj

    U = _batched_cholesky_u(Hp)  # [Ec, K, K]
    del Hp
    U_bb_all = torch.stack(
        [U[:, b * 256 : (b + 1) * 256, b * 256 : (b + 1) * 256] for b in range(n_blk)], dim=1
    )  # [Ec, n_blk, 256, 256]
    eye_256 = torch.eye(256, device=dev, dtype=torch.float32).unsqueeze(0).expand(Ec * n_blk, -1, -1)
    M_bb_all = torch.linalg.solve_triangular(
        U_bb_all.reshape(Ec * n_blk, 256, 256), eye_256, upper=True
    ).reshape(Ec, n_blk, 256, 256)
    h_s_all = (M_bb_all * M_bb_all).sum(dim=-1).clamp_min(1e-12)  # [Ec, n_blk, 256]
    U_outer_list: List[Optional[torch.Tensor]] = [
        torch.bmm(M_bb_all[:, b], U[:, b * 256 : (b + 1) * 256, (b + 1) * 256 :]) if (b + 1) * 256 < K else None
        for b in range(n_blk)
    ]

    ht_sb_all: Optional[torch.Tensor] = None
    uinv_sb_list: Optional[List[List[Optional[torch.Tensor]]]] = None
    if subblock_ldlq:
        U_sb_all = torch.stack(
            [U_bb_all[:, :, s * 32 : (s + 1) * 32, s * 32 : (s + 1) * 32] for s in range(8)], dim=2
        )  # [Ec, n_blk, 8, 32, 32]
        eye_32 = torch.eye(32, device=dev, dtype=torch.float32).unsqueeze(0).expand(Ec * n_blk * 8, -1, -1)
        M_sb_all = torch.linalg.solve_triangular(
            U_sb_all.reshape(Ec * n_blk * 8, 32, 32), eye_32, upper=True
        ).reshape(Ec, n_blk, 8, 32, 32)
        ht_sb_all = (M_sb_all * M_sb_all).sum(dim=-1).clamp_min(1e-12)  # [Ec, n_blk, 8, 32]
        uinv_sb_list = []
        for b in range(n_blk):
            U_bb = U_bb_all[:, b]
            uinv_sb_list.append(
                [
                    torch.bmm(M_sb_all[:, b, s], U_bb[:, s * 32 : (s + 1) * 32, (s + 1) * 32 :]) if s < 7 else None
                    for s in range(8)
                ]
            )
    del U, U_bb_all

    # Canonical block order for CDQ (descending mean diagonal energy across chunk)
    blk_energy = H_obj.diagonal(dim1=-2, dim2=-1).reshape(Ec, n_blk, 256).sum(dim=-1).mean(dim=0)
    cdq_blk_order = torch.argsort(blk_energy, descending=True).tolist()

    return {
        "H_obj": H_obj,
        "blk_perm": blk_perm,
        "inv_blk_perm": inv_blk_perm,
        "col_perm": col_perm,
        "inv_col_perm": inv_col_perm,
        "M_bb_all": M_bb_all,
        "h_s_all": h_s_all,
        "U_outer_list": U_outer_list,
        "ht_sb_all": ht_sb_all,
        "uinv_sb_list": uinv_sb_list,
        "cdq_blk_order": cdq_blk_order,
    }


@torch.no_grad()
def _prepare_batched_htt_inv(H_obj: torch.Tensor, t_w: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched FP64 tuple-block inverse `H_tt^{-1}` and Schur diagonal precision `p_t` for `[Ec, K, K]`."""
    Ec, K, _ = H_obj.shape
    dev = H_obj.device
    n_blk = K // 256
    n_tup = 256 // t_w
    total_tup = n_blk * n_tup
    B_f64 = (
        torch.diagonal(H_obj.reshape(Ec, total_tup, t_w, total_tup, t_w), dim1=1, dim2=3)
        .permute(0, 3, 1, 2)
        .contiguous()
        .reshape(Ec * total_tup, t_w, t_w)
        .to(torch.float64)
    )
    B_f64 = 0.5 * (B_f64 + B_f64.transpose(-1, -2))
    eye_t = torch.eye(t_w, device=dev, dtype=torch.float64)
    L_tt, info = torch.linalg.cholesky_ex(B_f64)
    bad = info != 0
    if bool(bad.any().item()):
        dmean = B_f64.diagonal(dim1=-2, dim2=-1).abs().mean(dim=-1).clamp_min(1e-12)
        for mult in (1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0):
            if not bool(bad.any().item()):
                break
            B_try = B_f64[bad] + (mult * dmean[bad])[:, None, None] * eye_t[None, :, :]
            L_try, info_try = torch.linalg.cholesky_ex(B_try)
            ok = info_try == 0
            if bool(ok.any().item()):
                idx_ok = bad.nonzero(as_tuple=False).squeeze(-1)[ok]
                L_tt[idx_ok] = L_try[ok]
                bad[idx_ok] = False
        if bool(bad.any().item()):
            L_tt[bad] = torch.diag_embed(B_f64[bad].diagonal(dim1=-2, dim2=-1).clamp_min(1e-12).sqrt())
    H_inv = torch.cholesky_solve(eye_t.unsqueeze(0).expand(L_tt.shape[0], -1, -1), L_tt)
    H_inv = 0.5 * (H_inv + H_inv.transpose(-1, -2))
    p_t = (1.0 / H_inv.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)).float().reshape(Ec, n_blk, n_tup, t_w)
    H_tt_inv = H_inv.float().reshape(Ec, n_blk, n_tup, t_w, t_w)
    return H_tt_inv, p_t


@torch.no_grad()
def _quantize_chunk_ldlq_cdq_batched(
    W_sub: torch.Tensor,
    qtype_id: int,
    tbl: Dict[str, Any],
    *,
    factors: Optional[Dict[str, Any]] = None,
    h_diag_sub: Optional[torch.Tensor] = None,
    htt_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    cdq_passes: int = 1,
    init_iters: int = 2,
    return_packed: bool = False,
) -> Tuple[torch.Tensor, Optional[np.ndarray]]:
    """GPU-batched LDLQ + Block-Newton CDQ kernel over `[Ec, M, K]` returning exact `(Q, raw_bytes)`.

    - When `factors is None` and `h_diag_sub` (`[Ec, K]`) is given, executes pure analytic diagonal
      scaling (`U = diag(1/sqrt(h_diag))`, zero dense Cholesky, zero off-diagonal propagation).
    - Reconstructs final `Q` using the EXACT IEEE-754 parenthesization of `_dequant_chunk_torch` so
      `(dequantize_blocks_torch(raw) - Q).abs().max() == 0.0` across all 9 GGML formats!
    """
    Ec, M, K = W_sub.shape
    n_blk = K // 256
    dev = W_sub.device
    _, bbytes = BLOCK_SPECS_ALL[qtype_id]
    diagonal_only = factors is None

    is_iq = qtype_id in (TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_IQ3_S)
    r_grid = torch.tensor([0.74, 0.80, 0.86, 0.92, 0.96, 1.00, 1.04], device=dev, dtype=torch.float32)

    if diagonal_only:
        assert h_diag_sub is not None
        h_s_all = h_diag_sub.float().clamp_min(1e-6).reshape(Ec, n_blk, 256)
        ht_sb_all = h_s_all.reshape(Ec, n_blk, 8, 32)
        M_bb_all = None
        U_outer_list: List[Optional[torch.Tensor]] = [None] * n_blk
        uinv_sb_list: Optional[List[List[Optional[torch.Tensor]]]] = None
        inv_blk_perm = None
        inv_col_perm = None
        Wp = W_sub.float().clone()
    else:
        assert factors is not None
        col_perm = factors["col_perm"]
        inv_col_perm = factors["inv_col_perm"]
        inv_blk_perm = factors["inv_blk_perm"]
        M_bb_all = factors["M_bb_all"]
        h_s_all = factors["h_s_all"]
        U_outer_list = factors["U_outer_list"]
        ht_sb_all = factors["ht_sb_all"]
        uinv_sb_list = factors["uinv_sb_list"]
        Wp = W_sub.float().gather(2, col_perm[:, None, :].expand(-1, M, -1)).clone()

    # Format buffers in permuted block order `[Ec, M, n_blk, ...]`
    d_buf = torch.empty((Ec, M, n_blk), device=dev, dtype=torch.float32)
    if is_iq:
        n_sub, sub_w, t_w, max_cf, _cf, _inv_cf = _iq_format_spec(qtype_id)
        n_tup = 256 // t_w
        tup_per_sub = sub_w // t_w
        nt_sb = 32 // t_w
        grid = tbl["grids"][qtype_id]
        g2 = grid.square()
        scale_rms = float(g2.mean().sqrt().item())
        ls_buf = torch.empty((Ec, M, n_blk, n_sub), device=dev, dtype=torch.float32)
        g_ncols = 64 if qtype_id in (TYPE_IQ3_S, TYPE_IQ3_XXS) else 32
        g_buf = torch.empty((Ec, M, n_blk, g_ncols), device=dev, dtype=torch.int32)
        qu_buf = torch.empty((Ec, M, n_blk, 256), device=dev, dtype=torch.float32)
        if qtype_id in (TYPE_IQ2_S, TYPE_IQ3_S):
            sneg_buf = torch.empty((Ec, M, n_blk, n_tup, t_w), device=dev, dtype=torch.bool)
            s_buf = torch.empty(0, device=dev, dtype=torch.uint8)
        else:
            s_buf = torch.empty((Ec, M, n_blk, 32), device=dev, dtype=torch.uint8)
            sneg_buf = torch.empty(0, device=dev, dtype=torch.bool)
    elif qtype_id == TYPE_IQ4_XS:
        kvals = tbl["kvalues_iq4nl"]
        mids = 0.5 * (kvals[:-1] + kvals[1:])
        ls_buf = torch.empty((Ec, M, n_blk, 8), device=dev, dtype=torch.float32)
        qidx_buf = torch.empty((Ec, M, n_blk, 256), device=dev, dtype=torch.long)
        qu_buf = torch.empty((Ec, M, n_blk, 256), device=dev, dtype=torch.float32)
    elif qtype_id == TYPE_Q6_K:
        sc_buf = torch.empty((Ec, M, n_blk, 16), device=dev, dtype=torch.float32)
        qi_buf = torch.empty((Ec, M, n_blk, 256), device=dev, dtype=torch.float32)
    elif qtype_id in (TYPE_Q4_K, TYPE_Q5_K):
        qmax = 15.0 if qtype_id == TYPE_Q4_K else 31.0
        dm_buf = torch.empty((Ec, M, n_blk), device=dev, dtype=torch.float32)
        sc_buf = torch.empty((Ec, M, n_blk, 8), device=dev, dtype=torch.float32)
        mn_buf = torch.empty((Ec, M, n_blk, 8), device=dev, dtype=torch.float32)
        qu_buf = torch.empty((Ec, M, n_blk, 256), device=dev, dtype=torch.float32)
    else:
        raise ValueError(f"Unsupported qtype_id for quantize_expert_bank_batched_ggml: {qtype_id}")

    Qp = torch.empty_like(Wp)
    e_ar = torch.arange(Ec, device=dev)[:, None]
    m_ar = torch.arange(M, device=dev)[None, :]

    for b in range(n_blk):
        c0, c1 = b * 256, (b + 1) * 256
        W_blk = Wp[:, :, c0:c1]  # [Ec, M, 256]
        h_s = h_s_all[:, b, :]  # [Ec, 256]
        M_bb = M_bb_all[:, b] if M_bb_all is not None else None  # [Ec, 256, 256]

        if is_iq:
            W_sub_s = W_blk.reshape(Ec, M, n_sub, sub_w)
            h_sub = h_s.reshape(Ec, 1, n_sub, sub_w)
            rms_sub = ((h_sub * W_sub_s.square()).sum(dim=-1) / h_sub.sum(dim=-1).clamp_min(1e-18)).sqrt()
            dl_init = rms_sub / max(scale_rms, 1e-12)
            d = (dl_init.amax(dim=-1) / max_cf).clamp(0.0, 65504.0).to(torch.float16).float()  # [Ec, M]
            ls = torch.where(
                (d > 0.0).unsqueeze(-1),
                _inv_cf((dl_init / d.unsqueeze(-1).clamp_min(1e-12)).clamp_min(0.0)),
                torch.zeros((Ec, M, n_sub), device=dev, dtype=torch.float32),
            )

            # Scale init over 8 sub-blocks of 32 cols (caps VRAM < 540 MB!)
            for _ in range(max(init_iters, 1)):
                db_tup = (d.unsqueeze(-1) * _cf(ls)).repeat_interleave(tup_per_sub, dim=-1)  # [Ec, M, n_tup]
                qu_parts: List[torch.Tensor] = []
                for sb in range(8):
                    s0, s1 = sb * 32, (sb + 1) * 32
                    t0_s, t1_s = sb * nt_sb, (sb + 1) * nt_sb
                    _, _, qc_sb = _proj_iq_subblock_batched_experts(
                        W_blk[:, :, s0:s1].reshape(Ec, M, nt_sb, t_w),
                        db_tup[:, :, t0_s:t1_s],
                        h_s[:, s0:s1].reshape(Ec, nt_sb, t_w),
                        qtype_id,
                        tbl,
                    )
                    qu_parts.append(qc_sb)
                Q_u_init = torch.cat(qu_parts, dim=-1)
                Q_sub = Q_u_init.reshape(Ec, M, n_sub, sub_w)
                d_sgn = torch.where(d < 0.0, -1.0, 1.0)
                hq2_sub = (h_sub * Q_sub.square()).sum(dim=-1)  # [Ec, M, n_sub]
                dl_opt = torch.where(
                    hq2_sub > 1e-18,
                    ((h_sub * W_sub_s * Q_sub).sum(dim=-1) * d_sgn.unsqueeze(-1)) / hq2_sub.clamp_min(1e-18),
                    torch.zeros_like(hq2_sub),
                ).clamp_min(0.0)
                d_max = (dl_opt.amax(dim=-1) / max_cf).clamp(0.0, 65504.0)  # [Ec, M]
                d_cands = (d_max.unsqueeze(-1) * r_grid.view(1, 1, -1)).clamp_min(1e-12)  # [Ec, M, R]
                ls_c = _inv_cf((dl_opt.unsqueeze(-2) / d_cands.unsqueeze(-1)).clamp_min(0.0))  # [Ec, M, R, n_sub]
                dl_q_c = d_cands.unsqueeze(-1) * _cf(ls_c)
                sc_err = (hq2_sub.clamp_min(1e-18).unsqueeze(-2) * (dl_q_c - dl_opt.unsqueeze(-2)).square()).sum(dim=-1)
                best_r = sc_err.argmin(dim=-1)  # [Ec, M]
                ls = torch.where(
                    (d_max > 0.0).unsqueeze(-1),
                    ls_c[e_ar, m_ar, best_r],
                    torch.zeros_like(ls),
                )
                cq = _cf(ls).repeat_interleave(sub_w, dim=-1) * Q_u_init
                hcq2 = (h_s[:, None, :] * cq.square()).sum(dim=-1)
                d_raw = torch.where(
                    hcq2 > 1e-18,
                    (h_s[:, None, :] * W_blk * cq).sum(dim=-1) / hcq2.clamp_min(1e-18),
                    torch.zeros_like(hcq2),
                )
                d = d_raw.clamp(-65504.0, 65504.0).to(torch.float16).float()

            # 8-step (32-col) sub-block Schur LDLQ inside the 256-col super-block
            db_tup = (d.unsqueeze(-1) * _cf(ls)).repeat_interleave(tup_per_sub, dim=-1)
            W_cur = W_blk.clone()
            Q_u = torch.empty((Ec, M, 256), device=dev, dtype=torch.float32)
            uinv_sb = uinv_sb_list[b] if uinv_sb_list is not None else None
            ht_sb = ht_sb_all[:, b] if ht_sb_all is not None else h_s.reshape(Ec, 8, 32)

            for sb in range(8):
                s0, s1 = sb * 32, (sb + 1) * 32
                t0_s, t1_s = sb * nt_sb, (sb + 1) * nt_sb
                gc, sc_out, qc = _proj_iq_subblock_batched_experts(
                    W_cur[:, :, s0:s1].reshape(Ec, M, nt_sb, t_w),
                    db_tup[:, :, t0_s:t1_s],
                    ht_sb[:, sb].reshape(Ec, nt_sb, t_w),
                    qtype_id,
                    tbl,
                )
                if qtype_id == TYPE_IQ3_XXS:
                    g_buf[:, :, b, 2 * t0_s : 2 * t1_s] = gc
                    s_buf[:, :, b, t0_s:t1_s] = sc_out
                elif qtype_id in (TYPE_IQ2_S, TYPE_IQ3_S):
                    g_buf[:, :, b, t0_s:t1_s] = gc
                    sneg_buf[:, :, b, t0_s:t1_s] = sc_out
                else:
                    g_buf[:, :, b, t0_s:t1_s] = gc
                    s_buf[:, :, b, t0_s:t1_s] = sc_out
                Q_u[:, :, s0:s1] = qc
                if uinv_sb is not None and uinv_sb[sb] is not None:
                    db_w = db_tup[:, :, t0_s:t1_s].repeat_interleave(t_w, dim=-1)
                    W_cur[:, :, s1:].sub_(torch.bmm(W_cur[:, :, s0:s1] - db_w * qc, uinv_sb[sb]))

            # Exact FP64 d-ray polish with FP16 bracketing pair under M_bb (or diagonal h_s)
            cq = _cf(ls).repeat_interleave(sub_w, dim=-1) * Q_u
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
            db_exact = (d.unsqueeze(-1) * _cf(ls)).repeat_interleave(sub_w, dim=-1)
            Q_blk = db_exact * Q_u
            d_buf[:, :, b] = d
            ls_buf[:, :, b] = ls
            qu_buf[:, :, b] = Q_u

        elif qtype_id == TYPE_IQ4_XS:
            W8 = W_blk.reshape(Ec, M, 8, 32)
            h8 = h_s.reshape(Ec, 1, 8, 32)
            s_raw = W8.abs().amax(dim=-1) / 120.0
            d = (s_raw.amax(dim=-1) / 31.0).clamp(0.0, 65504.0).to(torch.float16).float()
            inv_d = torch.where(d > 0.0, 1.0 / d.clamp_min(1e-12), torch.zeros_like(d))
            ls = torch.where(
                (d > 0.0).unsqueeze(-1) & (s_raw > 0.0),
                torch.round(s_raw * inv_d.unsqueeze(-1)).clamp(1.0, 31.0),
                torch.zeros((Ec, M, 8), device=dev, dtype=torch.float32),
            )
            for _ in range(max(init_iters, 1)):
                dl = (d.unsqueeze(-1) * ls).unsqueeze(-1)
                dl_nz = dl.abs() > 1e-12
                dl_safe = torch.where(dl_nz, dl, torch.where(dl < 0.0, -1e-12, 1e-12))
                idx = torch.bucketize(W8 / dl_safe, mids)
                q_val = torch.where(dl_nz, kvals[idx], torch.zeros_like(W8))
                hq2 = (h8 * q_val.square()).sum(dim=-1)
                dl_opt = torch.where(hq2 > 1e-18, (h8 * W8 * q_val).sum(dim=-1) / hq2.clamp_min(1e-18), torch.zeros_like(hq2))
                d_max = dl_opt.abs().amax(dim=-1) / 31.0
                inv_dn = torch.where(d_max > 0.0, 1.0 / d_max.clamp_min(1e-12), torch.zeros_like(d_max))
                ls = torch.where(
                    (d_max > 0.0).unsqueeze(-1),
                    torch.round(dl_opt * inv_dn.unsqueeze(-1)).clamp(-32.0, 31.0),
                    torch.zeros_like(ls),
                )
                cq = (ls.unsqueeze(-1) * q_val).reshape(Ec, M, 256)
                hcq2 = (h_s[:, None, :] * cq.square()).sum(dim=-1)
                d_raw = torch.where(hcq2 > 1e-18, (h_s[:, None, :] * W_blk * cq).sum(dim=-1) / hcq2.clamp_min(1e-18), torch.zeros_like(hcq2))
                d = d_raw.clamp(-65504.0, 65504.0).to(torch.float16).float()

            W_cur = W_blk.clone()
            Q_idx = torch.empty((Ec, M, 256), device=dev, dtype=torch.long)
            Q_val = torch.empty((Ec, M, 256), device=dev, dtype=torch.float32)
            uinv_sb = uinv_sb_list[b] if uinv_sb_list is not None else None
            for sb in range(8):
                s0, s1 = sb * 32, (sb + 1) * 32
                ws = W_cur[:, :, s0:s1]
                dls = (d * ls[:, :, sb]).unsqueeze(-1)
                valid_d = dls.abs() > 1e-12
                safe_dl = torch.where(valid_d, dls, torch.ones_like(dls))
                is_idx = torch.bucketize(ws / safe_dl, mids)
                qs_v = torch.where(valid_d, kvals[is_idx], torch.zeros_like(ws))
                Q_idx[:, :, s0:s1] = is_idx
                Q_val[:, :, s0:s1] = qs_v
                if uinv_sb is not None and uinv_sb[sb] is not None:
                    W_cur[:, :, s1:].sub_(torch.bmm(ws - dls * qs_v, uinv_sb[sb]))

            cq = ls.repeat_interleave(32, dim=-1) * Q_val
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
            Q_blk = (d.unsqueeze(-1) * ls).repeat_interleave(32, dim=-1) * Q_val
            d_buf[:, :, b] = d
            ls_buf[:, :, b] = ls
            qidx_buf[:, :, b] = Q_idx
            qu_buf[:, :, b] = Q_val

        elif qtype_id == TYPE_Q6_K:
            W16 = W_blk.reshape(Ec, M, 16, 16)
            h16 = h_s.reshape(Ec, 1, 16, 16)
            s_raw = W16.abs().amax(dim=-1) / 31.0
            d = (s_raw.amax(dim=-1) / 127.0).clamp(0.0, 65504.0).to(torch.float16).float()
            inv_d = torch.where(d > 0.0, 1.0 / d.clamp_min(1e-12), torch.zeros_like(d))
            sc = torch.where(
                (d > 0.0).unsqueeze(-1) & (s_raw > 0.0),
                torch.round(s_raw * inv_d.unsqueeze(-1)).clamp(1.0, 127.0),
                torch.zeros((Ec, M, 16), device=dev, dtype=torch.float32),
            )
            for _ in range(max(init_iters, 1)):
                dl = (d.unsqueeze(-1) * sc).unsqueeze(-1)
                dl_nz = dl.abs() > 1e-12
                dl_safe = torch.where(dl_nz, dl, torch.where(dl < 0.0, -1e-12, 1e-12))
                q_i = torch.where(dl_nz, torch.round(W16 / dl_safe).clamp(-32.0, 31.0), torch.zeros_like(W16))
                hq2 = (h16 * q_i.square()).sum(dim=-1)
                dl_opt = torch.where(hq2 > 1e-18, (h16 * W16 * q_i).sum(dim=-1) / hq2.clamp_min(1e-18), torch.zeros_like(hq2))
                d_max = dl_opt.abs().amax(dim=-1) / 127.0
                inv_dn = torch.where(d_max > 0.0, 1.0 / d_max.clamp_min(1e-12), torch.zeros_like(d_max))
                sc = torch.where(
                    (d_max > 0.0).unsqueeze(-1),
                    torch.round(dl_opt * inv_dn.unsqueeze(-1)).clamp(-127.0, 127.0),
                    torch.zeros_like(sc),
                )
                cq = (sc.unsqueeze(-1) * q_i).reshape(Ec, M, 256)
                hcq2 = (h_s[:, None, :] * cq.square()).sum(dim=-1)
                d_raw = torch.where(hcq2 > 1e-18, (h_s[:, None, :] * W_blk * cq).sum(dim=-1) / hcq2.clamp_min(1e-18), torch.zeros_like(hcq2))
                d = d_raw.clamp(-65504.0, 65504.0).to(torch.float16).float()

            dl_col = (d.unsqueeze(-1) * sc).repeat_interleave(16, dim=-1)
            W_cur = W_blk.clone()
            Q_i = torch.empty((Ec, M, 256), device=dev, dtype=torch.float32)
            uinv_sb = uinv_sb_list[b] if uinv_sb_list is not None else None
            for sb in range(8):
                s0, s1 = sb * 32, (sb + 1) * 32
                ws = W_cur[:, :, s0:s1]
                dls = dl_col[:, :, s0:s1]
                valid_d = dls.abs() > 1e-12
                safe_dl = torch.where(valid_d, dls, torch.ones_like(dls))
                qs_v = torch.where(valid_d, torch.round(ws / safe_dl).clamp(-32.0, 31.0), torch.zeros_like(ws))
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

        else:  # TYPE_Q4_K, TYPE_Q5_K
            W8 = W_blk.reshape(Ec, M, 8, 32)
            h8 = h_s.reshape(Ec, 1, 8, 32)
            w_min = W8.amin(dim=-1).clamp_max(0.0)
            w_max = W8.amax(dim=-1)
            ml_raw = (-w_min).clamp_min(0.0)
            dl_raw = ((w_max + ml_raw) / qmax).clamp_min(0.0)
            d = (dl_raw.amax(dim=-1) / 63.0).clamp(0.0, 65504.0).to(torch.float16).float()
            dmin = (ml_raw.amax(dim=-1) / 63.0).clamp(0.0, 65504.0).to(torch.float16).float()
            inv_d = torch.where(d > 0.0, 1.0 / d.clamp_min(1e-12), torch.zeros_like(d))
            inv_dm = torch.where(dmin > 0.0, 1.0 / dmin.clamp_min(1e-12), torch.zeros_like(dmin))
            sc = torch.round(dl_raw * inv_d.unsqueeze(-1)).clamp(0.0, 63.0)
            mn = torch.round(ml_raw * inv_dm.unsqueeze(-1)).clamp(0.0, 63.0)
            for _ in range(max(init_iters, 1)):
                dl = (d.unsqueeze(-1) * sc).unsqueeze(-1)
                ml = (dmin.unsqueeze(-1) * mn).unsqueeze(-1)
                dl_pos = dl > 1e-12
                safe_dl = torch.where(dl_pos, dl, torch.ones_like(dl))
                q_u = torch.where(dl_pos, torch.round((W8 + ml) / safe_dl).clamp(0.0, qmax), torch.zeros_like(W8))
                sw = h8.sum(dim=-1)
                sq = (h8 * q_u).sum(dim=-1)
                sq2 = (h8 * q_u.square()).sum(dim=-1)
                sy = (h8 * W8).sum(dim=-1)
                sqy = (h8 * q_u * W8).sum(dim=-1)
                det = sw * sq2 - sq.square()
                good_det = det > 1e-12 * (sw * sq2).clamp_min(1e-12)
                safe_det = torch.where(good_det, det, torch.ones_like(det))
                dl_u = torch.where(good_det, (sw * sqy - sq * sy) / safe_det, torch.full_like(det, -1.0))
                ml_u = torch.where(good_det, (sq * sqy - sq2 * sy) / safe_det, torch.full_like(det, -1.0))
                use_2d = good_det & (dl_u >= 0.0) & (ml_u >= 0.0)
                y_mean = sy / sw.clamp_min(1e-18)
                has_q = sq2 > 1e-18
                dl_f1 = torch.where(has_q, (sqy / sq2.clamp_min(1e-18)).clamp_min(0.0), (y_mean / qmax).clamp_min(0.0))
                ml_f2 = (-y_mean).clamp_min(0.0)
                pick_f1 = torch.where(
                    has_q,
                    sq2 * dl_f1.square() - 2.0 * sqy * dl_f1 <= sw * ml_f2.square() + 2.0 * sy * ml_f2,
                    y_mean > 0.0,
                )
                dl_opt = torch.where(use_2d, dl_u, torch.where(pick_f1, dl_f1, torch.zeros_like(dl_f1))).clamp_min(0.0)
                ml_opt = torch.where(use_2d, ml_u, torch.where(pick_f1, torch.zeros_like(ml_f2), ml_f2)).clamp_min(0.0)
                d = (dl_opt.amax(dim=-1) / 63.0).clamp(0.0, 65504.0).to(torch.float16).float()
                dmin = (ml_opt.amax(dim=-1) / 63.0).clamp(0.0, 65504.0).to(torch.float16).float()
                inv_d = torch.where(d > 0.0, 1.0 / d.clamp_min(1e-12), torch.zeros_like(d))
                inv_dm = torch.where(dmin > 0.0, 1.0 / dmin.clamp_min(1e-12), torch.zeros_like(dmin))
                sc = torch.round(dl_opt * inv_d.unsqueeze(-1)).clamp(0.0, 63.0)
                mn = torch.round(ml_opt * inv_dm.unsqueeze(-1)).clamp(0.0, 63.0)

            W_cur = W_blk.clone()
            Q_u = torch.empty((Ec, M, 256), device=dev, dtype=torch.float32)
            uinv_sb = uinv_sb_list[b] if uinv_sb_list is not None else None
            for sb in range(8):
                s0, s1 = sb * 32, (sb + 1) * 32
                ws = W_cur[:, :, s0:s1]
                dls = (d * sc[:, :, sb]).unsqueeze(-1)
                mls = (dmin * mn[:, :, sb]).unsqueeze(-1)
                safe_dl = torch.where(dls > 1e-12, dls, torch.ones_like(dls))
                qs_v = torch.where(dls > 1e-12, torch.round((ws + mls) / safe_dl).clamp(0.0, qmax), torch.zeros_like(ws))
                Q_u[:, :, s0:s1] = qs_v
                if uinv_sb is not None and uinv_sb[sb] is not None:
                    W_cur[:, :, s1:].sub_(torch.bmm(ws - (dls * qs_v - mls), uinv_sb[sb]))

            Q_blk = (d.unsqueeze(-1) * sc).repeat_interleave(32, dim=-1) * Q_u - (dmin.unsqueeze(-1) * mn).repeat_interleave(32, dim=-1)
            d_buf[:, :, b] = d
            dm_buf[:, :, b] = dmin
            sc_buf[:, :, b] = sc
            mn_buf[:, :, b] = mn
            qu_buf[:, :, b] = Q_u

        Qp[:, :, c0:c1] = Q_blk
        U_out = U_outer_list[b]
        if U_out is not None:
            Wp[:, :, c1:].sub_(torch.bmm(W_blk - Q_blk, U_out))

    # Un-permute block buffers back to canonical block order 0..n_blk-1
    if inv_blk_perm is not None and inv_col_perm is not None:
        Q_canon = Qp.gather(2, inv_col_perm[:, None, :].expand(-1, M, -1)).contiguous()
        ib3 = inv_blk_perm[:, None, :].expand(-1, M, -1)
        d_c = d_buf.gather(2, ib3).contiguous()
        if is_iq:
            ls_c = ls_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, n_sub)).contiguous()
            g_c = g_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, g_ncols)).contiguous()
            qu_c = qu_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 256)).contiguous()
            if qtype_id in (TYPE_IQ2_S, TYPE_IQ3_S):
                sneg_c = sneg_buf.gather(2, ib3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, n_tup, t_w)).contiguous()
                s_c = s_buf
            else:
                s_c = s_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 32)).contiguous()
                sneg_c = sneg_buf
        elif qtype_id == TYPE_IQ4_XS:
            ls_c = ls_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 8)).contiguous()
            qidx_c = qidx_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 256)).contiguous()
            qu_c = qu_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 256)).contiguous()
        elif qtype_id == TYPE_Q6_K:
            sc_c = sc_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 16)).contiguous()
            qi_c = qi_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 256)).contiguous()
        else:
            dm_c = dm_buf.gather(2, ib3).contiguous()
            sc_c = sc_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 8)).contiguous()
            mn_c = mn_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 8)).contiguous()
            qu_c = qu_buf.gather(2, ib3.unsqueeze(-1).expand(-1, -1, -1, 256)).contiguous()
    else:
        Q_canon = Qp
        d_c = d_buf
        if is_iq:
            ls_c, g_c, qu_c, s_c, sneg_c = ls_buf, g_buf, qu_buf, s_buf, sneg_buf
        elif qtype_id == TYPE_IQ4_XS:
            ls_c, qidx_c, qu_c = ls_buf, qidx_buf, qu_buf
        elif qtype_id == TYPE_Q6_K:
            sc_c, qi_c = sc_buf, qi_buf
        else:
            dm_c, sc_c, mn_c, qu_c = dm_buf, sc_buf, mn_buf, qu_buf

    # --- Optional GPU-batched Block-Newton CDQ refinement (exact monotone descent under H_obj!) ---
    if (not diagonal_only) and cdq_passes > 0:
        assert factors is not None
        H_obj: torch.Tensor = factors["H_obj"]
        blk_order: List[int] = factors["cdq_blk_order"]
        W_orig = W_sub.float()
        R = torch.bmm(W_orig - Q_canon, H_obj)  # [Ec, M, K]

        if is_iq:
            assert htt_cache is not None
            if t_w not in htt_cache:
                htt_cache[t_w] = _prepare_batched_htt_inv(H_obj, t_w)
            H_tt_inv_all, p_t_all = htt_cache[t_w]
            ksigns_pm1 = tbl["ksigns_pm1"]
            mask_to_sidx = tbl["mask_to_sidx"]
            bit_w_8 = (1 << tbl["s07_i64"]).view(1, 1, 8)
            k_c = min(16 if qtype_id in (TYPE_IQ2_S, TYPE_IQ3_S, TYPE_IQ2_XS) else 32, grid.shape[0])
            k4 = 6
            kh = k4 // 2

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

                    # Step A: global-H_bb sub-scale ls[s] sweep
                    for s in range(n_sub):
                        ls0, ls1 = s * sub_w, (s + 1) * sub_w
                        qs = qu_c[:, :, b, ls0:ls1]
                        qH = torch.bmm(qs, H_bb[:, ls0:ls1, ls0:ls1])
                        denom = (qH * qs).sum(dim=-1)
                        r_dot = (R_b[:, :, ls0:ls1] * qs).sum(dim=-1)
                        a_old = d_b * _cf(ls_c[:, :, b, s])
                        a_opt = torch.where(denom > 1e-14, a_old + r_dot / denom.clamp_min(1e-14), a_old)
                        ls_new = torch.where(valid_d, _inv_cf((a_opt / safe_d).clamp_min(0.0)), ls_c[:, :, b, s])
                        da = d_b * (_cf(ls_new) - _cf(ls_c[:, :, b, s]))
                        acc_s = valid_d & ((da.square() * denom - 2.0 * da * r_dot) < -1e-12)
                        da_eff = torch.where(acc_s, da, torch.zeros_like(da))
                        ls_c[:, :, b, s] = torch.where(acc_s, ls_new, ls_c[:, :, b, s])
                        dq_s = da_eff.unsqueeze(-1) * qs
                        Q_canon[:, :, c0 + ls0 : c0 + ls1].add_(dq_s)
                        R_b.sub_(torch.bmm(dq_s, H_bb[:, ls0:ls1, :]))

                    # Step B: exact Full-H_tt (8x8 / 4x4) Block-Newton Top-K Tuple Coordinate Sweep
                    db_all = (d_b.unsqueeze(-1) * _cf(ls_c[:, :, b, :])).repeat_interleave(tup_per_sub, dim=-1)
                    for t in range(n_tup):
                        lt0, lt1 = t * t_w, (t + 1) * t_w
                        ts, te = c0 + lt0, c0 + lt1
                        H_tt = H_bb[:, lt0:lt1, lt0:lt1]  # [Ec, t_w, t_w]
                        db = db_all[:, :, t]  # [Ec, M]
                        valid_db = db.abs() > 1e-12
                        q_old = Q_canon[:, :, ts:te]  # [Ec, M, t_w]
                        c_t = R_b[:, :, lt0:lt1] + torch.bmm(q_old, H_tt)
                        w_eff = torch.bmm(c_t, H_tt_inv_all[:, b, t])  # [Ec, M, t_w]
                        w_wt = p_t_all[:, b, t]  # [Ec, t_w]
                        cur_val = (torch.bmm(q_old, H_tt) * q_old).sum(dim=-1) - 2.0 * (q_old * c_t).sum(dim=-1)
                        dba = db.abs().clamp_min(1e-12).unsqueeze(-1)

                        if qtype_id in (TYPE_IQ2_S, TYPE_IQ3_S):
                            h_gn2 = torch.matmul(w_wt, g2.T)  # [Ec, K]
                            dot = torch.matmul(w_eff.abs() * w_wt[:, None, :], grid.T)  # [Ec, M, K]
                            diag_sc = dba.square() * h_gn2[:, None, :] - 2.0 * dba * dot
                            top_idx = torch.topk(diag_sc, k=k_c, dim=-1, largest=False).indices  # [Ec, M, k_c]
                            s_neg_c = (w_eff < 0.0) ^ (db.unsqueeze(-1) < 0.0)  # [Ec, M, t_w]
                            sgn = torch.where(s_neg_c, -1.0, 1.0)
                            cand_u = grid[top_idx] * sgn.unsqueeze(-2)  # [Ec, M, k_c, t_w]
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
                            sneg_c[:, :, b, t] = torch.where(acc_t.unsqueeze(-1), s_neg_c, sneg_c[:, :, b, t])
                            dq_t = torch.where(acc_t.unsqueeze(-1), best_q - q_old, torch.zeros_like(q_old))
                            qu_c[:, :, b, lt0:lt1] = torch.where(acc_t.unsqueeze(-1), best_u, qu_c[:, :, b, lt0:lt1])
                            Q_canon[:, :, ts:te].add_(dq_t)
                            R_b.sub_(torch.bmm(dq_t, H_bb[:, lt0:lt1, :]))

                        elif qtype_id in (TYPE_IQ2_XXS, TYPE_IQ2_XS):
                            w_pos = torch.where(db.unsqueeze(-1) >= 0.0, w_eff, -w_eff)
                            neg = w_pos < 0.0
                            odd = (neg.sum(dim=-1) & 1).bool()  # [Ec, M]
                            h_gn2 = torch.matmul(w_wt, g2.T)  # [Ec, K]
                            abs_h = w_pos.abs() * w_wt[:, None, :]  # [Ec, M, 8]
                            dot = torch.matmul(abs_h, grid.T)
                            sc_e = dba.square() * h_gn2[:, None, :] - 2.0 * dba * dot
                            min_raw, min_j = (abs_h.unsqueeze(-2) * grid.view(1, 1, grid.shape[0], 8)).min(dim=-1)
                            sc_eff = torch.where(odd.unsqueeze(-1), sc_e + (4.0 * dba) * min_raw, sc_e)
                            top_idx = torch.topk(sc_eff, k=k_c, dim=-1, largest=False).indices  # [Ec, M, k_c]
                            flip_j = min_j.gather(-1, top_idx)
                            neg_c = neg.unsqueeze(-2).expand(Ec, M, k_c, 8).clone()
                            flip_m = torch.zeros((Ec, M, k_c, 8), device=dev, dtype=torch.bool)
                            flip_m.scatter_(-1, flip_j.unsqueeze(-1), odd[:, :, None, None].expand(Ec, M, k_c, 1))
                            final_neg_c = neg_c ^ flip_m
                            cand_u = grid[top_idx] * torch.where(final_neg_c, -1.0, 1.0)
                            cand_q = db[:, :, None, None] * cand_u
                            cand_val = (torch.einsum("emkj,ejl->emkl", cand_q, H_tt) * cand_q).sum(dim=-1) - 2.0 * (
                                cand_q * c_t.unsqueeze(-2)
                            ).sum(dim=-1)
                            best_val, best_k = cand_val.min(dim=-1)
                            best_g = top_idx[e_ar, m_ar, best_k].to(torch.int32)
                            best_neg = final_neg_c[e_ar, m_ar, best_k]
                            best_sidx = mask_to_sidx[(best_neg.long() * bit_w_8).sum(dim=-1)].to(torch.uint8)
                            best_u = grid[best_g] * ksigns_pm1[best_sidx.long()]
                            best_q = db.unsqueeze(-1) * best_u
                            acc_t = valid_db & (best_val < cur_val - 1e-12)
                            g_c[:, :, b, t] = torch.where(acc_t, best_g, g_c[:, :, b, t])
                            s_c[:, :, b, t] = torch.where(acc_t, best_sidx, s_c[:, :, b, t])
                            dq_t = torch.where(acc_t.unsqueeze(-1), best_q - q_old, torch.zeros_like(q_old))
                            qu_c[:, :, b, lt0:lt1] = torch.where(acc_t.unsqueeze(-1), best_u, qu_c[:, :, b, lt0:lt1])
                            Q_canon[:, :, ts:te].add_(dq_t)
                            R_b.sub_(torch.bmm(dq_t, H_bb[:, lt0:lt1, :]))

                        else:  # IQ3_XXS paired 4+4 exact Block-Newton Top-(k4*k4)
                            w_pos = torch.where(db.unsqueeze(-1) >= 0.0, w_eff, -w_eff)
                            neg = w_pos < 0.0
                            odd = (neg.sum(dim=-1) & 1).bool()  # [Ec, M]
                            ev_idx_l: List[torch.Tensor] = []
                            od_idx_l: List[torch.Tensor] = []
                            od_j_l: List[torch.Tensor] = []
                            for a in (0, 1):
                                ya = w_pos[..., 4 * a : 4 * a + 4].abs()
                                ha = w_wt[:, 4 * a : 4 * a + 4]
                                h_gn2 = torch.matmul(ha, g2.T)  # [Ec, 256]
                                ya_h = ya * ha[:, None, :]
                                sc_e = dba.square() * h_gn2[:, None, :] - 2.0 * dba * torch.matmul(ya_h, grid.T)
                                ev_idx_l.append(torch.topk(sc_e, k=k4, dim=-1, largest=False).indices)
                                mr, mj = (ya_h.unsqueeze(-2) * grid.view(1, 1, grid.shape[0], 4)).min(dim=-1)
                                sc_o = sc_e + (4.0 * dba) * mr
                                oi = torch.topk(sc_o, k=kh, dim=-1, largest=False).indices
                                od_idx_l.append(oi)
                                od_j_l.append(mj.gather(-1, oi))
                            n_cand = k4 * k4
                            g0_ev = ev_idx_l[0].unsqueeze(-1).expand(Ec, M, k4, k4).reshape(Ec, M, n_cand)
                            g1_ev = ev_idx_l[1].unsqueeze(-2).expand(Ec, M, k4, k4).reshape(Ec, M, n_cand)
                            g0_o0 = od_idx_l[0].unsqueeze(-1).expand(Ec, M, kh, k4).reshape(Ec, M, kh * k4)
                            g1_o0 = ev_idx_l[1].unsqueeze(-2).expand(Ec, M, kh, k4).reshape(Ec, M, kh * k4)
                            fj_o0 = od_j_l[0].unsqueeze(-1).expand(Ec, M, kh, k4).reshape(Ec, M, kh * k4)
                            g0_o1 = ev_idx_l[0].unsqueeze(-1).expand(Ec, M, k4, kh).reshape(Ec, M, k4 * kh)
                            g1_o1 = od_idx_l[1].unsqueeze(-2).expand(Ec, M, k4, kh).reshape(Ec, M, k4 * kh)
                            fj_o1 = od_j_l[1].unsqueeze(-2).expand(Ec, M, k4, kh).reshape(Ec, M, k4 * kh) + 4
                            g0_c = torch.where(odd.unsqueeze(-1), torch.cat([g0_o0, g0_o1], dim=-1), g0_ev)
                            g1_c = torch.where(odd.unsqueeze(-1), torch.cat([g1_o0, g1_o1], dim=-1), g1_ev)
                            fj_c = torch.cat([fj_o0, fj_o1], dim=-1)
                            neg_c = neg.unsqueeze(-2).expand(Ec, M, n_cand, 8).clone()
                            flip_m = torch.zeros((Ec, M, n_cand, 8), device=dev, dtype=torch.bool)
                            flip_m.scatter_(-1, fj_c.unsqueeze(-1), odd[:, :, None, None].expand(Ec, M, n_cand, 1))
                            final_neg_c = neg_c ^ flip_m
                            cand_u = torch.cat([grid[g0_c], grid[g1_c]], dim=-1) * torch.where(final_neg_c, -1.0, 1.0)
                            cand_q = db[:, :, None, None] * cand_u
                            cand_val = (torch.einsum("emkj,ejl->emkl", cand_q, H_tt) * cand_q).sum(dim=-1) - 2.0 * (
                                cand_q * c_t.unsqueeze(-2)
                            ).sum(dim=-1)
                            best_val, best_k = cand_val.min(dim=-1)
                            bg0 = g0_c[e_ar, m_ar, best_k].to(torch.int32)
                            bg1 = g1_c[e_ar, m_ar, best_k].to(torch.int32)
                            best_neg = final_neg_c[e_ar, m_ar, best_k]
                            best_sidx = mask_to_sidx[(best_neg.long() * bit_w_8).sum(dim=-1)].to(torch.uint8)
                            best_u = torch.cat([grid[bg0], grid[bg1]], dim=-1) * ksigns_pm1[best_sidx.long()]
                            best_q = db.unsqueeze(-1) * best_u
                            acc_t = valid_db & (best_val < cur_val - 1e-12)
                            g_c[:, :, b, 2 * t] = torch.where(acc_t, bg0, g_c[:, :, b, 2 * t])
                            g_c[:, :, b, 2 * t + 1] = torch.where(acc_t, bg1, g_c[:, :, b, 2 * t + 1])
                            s_c[:, :, b, t] = torch.where(acc_t, best_sidx, s_c[:, :, b, t])
                            dq_t = torch.where(acc_t.unsqueeze(-1), best_q - q_old, torch.zeros_like(q_old))
                            qu_c[:, :, b, lt0:lt1] = torch.where(acc_t.unsqueeze(-1), best_u, qu_c[:, :, b, lt0:lt1])
                            Q_canon[:, :, ts:te].add_(dq_t)
                            R_b.sub_(torch.bmm(dq_t, H_bb[:, lt0:lt1, :]))

                    # Step C1: post-code sub-scale ls[s] re-polish
                    for s in range(n_sub):
                        ls0, ls1 = s * sub_w, (s + 1) * sub_w
                        qs = qu_c[:, :, b, ls0:ls1]
                        qH = torch.bmm(qs, H_bb[:, ls0:ls1, ls0:ls1])
                        denom = (qH * qs).sum(dim=-1)
                        r_dot = (R_b[:, :, ls0:ls1] * qs).sum(dim=-1)
                        a_old = d_b * _cf(ls_c[:, :, b, s])
                        a_opt = torch.where(denom > 1e-14, a_old + r_dot / denom.clamp_min(1e-14), a_old)
                        ls_new = torch.where(valid_d, _inv_cf((a_opt / safe_d).clamp_min(0.0)), ls_c[:, :, b, s])
                        da = d_b * (_cf(ls_new) - _cf(ls_c[:, :, b, s]))
                        acc_s = valid_d & ((da.square() * denom - 2.0 * da * r_dot) < -1e-12)
                        da_eff = torch.where(acc_s, da, torch.zeros_like(da))
                        ls_c[:, :, b, s] = torch.where(acc_s, ls_new, ls_c[:, :, b, s])
                        dq_s = da_eff.unsqueeze(-1) * qs
                        Q_canon[:, :, c0 + ls0 : c0 + ls1].add_(dq_s)
                        R_b.sub_(torch.bmm(dq_s, H_bb[:, ls0:ls1, :]))

                    # Step C2: exact FP64 d-ray polish with FP16 bracketing pair under H_bb
                    U_b = _cf(ls_c[:, :, b, :]).repeat_interleave(sub_w, dim=-1) * qu_c[:, :, b, :]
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
                    d_new64 = torch.where(pick_hi, d_hi, d_lo)
                    best_dL = torch.where(pick_hi, dL_hi, dL_lo)
                    acc_d = best_dL < -1e-12
                    d_new = torch.where(acc_d, d_new64, d0_64).float().to(torch.float16).float()
                    dd_eff = d_new - d_b
                    d_c[:, :, b] = d_new
                    Q_canon[:, :, c0:c1].add_(dd_eff.unsqueeze(-1) * U_b)
                    R.sub_(torch.bmm(Q_canon[:, :, c0:c1] - Q_b_start, H_obj[:, c0:c1, :]))

        elif qtype_id == TYPE_IQ4_XS:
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
                    for s in range(8):
                        ls0, ls1 = s * 32, (s + 1) * 32
                        H_ss = H_bb[:, ls0:ls1, ls0:ls1]
                        qs = qu_c[:, :, b, ls0:ls1]
                        qH = torch.bmm(qs, H_ss)
                        denom = (qH * qs).sum(dim=-1)
                        r_dot = (R_b[:, :, ls0:ls1] * qs).sum(dim=-1)
                        a_old = d_b * ls_c[:, :, b, s]
                        a_opt = torch.where(denom > 1e-14, a_old + r_dot / denom.clamp_min(1e-14), a_old)
                        ls_new = torch.where(valid_d, torch.round(a_opt / safe_d).clamp(-32.0, 31.0), ls_c[:, :, b, s])
                        da = d_b * (ls_new - ls_c[:, :, b, s])
                        acc_s = valid_d & ((da.square() * denom - 2.0 * da * r_dot) < -1e-12)
                        da_eff = torch.where(acc_s, da, torch.zeros_like(da))
                        ls_c[:, :, b, s] = torch.where(acc_s, ls_new, ls_c[:, :, b, s])
                        dq_s = da_eff.unsqueeze(-1) * qs
                        Q_canon[:, :, c0 + ls0 : c0 + ls1].add_(dq_s)
                        R_b.sub_(torch.bmm(dq_s, H_bb[:, ls0:ls1, :]))

                        a_s = d_b * ls_c[:, :, b, s]
                        valid_a = a_s.abs() > 1e-12
                        inv_a = torch.where(valid_a, 1.0 / torch.where(valid_a, a_s, torch.ones_like(a_s)), torch.zeros_like(a_s))
                        for k_loc in range(32):
                            j = ls0 + k_loc
                            h_jj = h_bb_diag[:, j].unsqueeze(-1)  # [Ec, 1]
                            valid_h = h_jj > 1e-14
                            g_j = R_b[:, :, j]
                            u_old = qu_c[:, :, b, j]
                            u_opt = (a_s * u_old + g_j / h_jj.clamp_min(1e-14)) * inv_a
                            idx_new = torch.bucketize(u_opt, mids)
                            u_new = kvals[idx_new]
                            dq_j = a_s * (u_new - u_old)
                            acc_j = valid_a & valid_h & ((dq_j.square() * h_jj - 2.0 * dq_j * g_j) < -1e-12)
                            dq_eff = torch.where(acc_j, dq_j, torch.zeros_like(dq_j))
                            qidx_c[:, :, b, j] = torch.where(acc_j, idx_new, qidx_c[:, :, b, j])
                            qu_c[:, :, b, j] = torch.where(acc_j, u_new, u_old)
                            Q_canon[:, :, c0 + j].add_(dq_eff)
                            R_b.sub_(dq_eff.unsqueeze(-1) * H_bb[:, None, j, :])

                    U_b = ls_c[:, :, b, :].repeat_interleave(32, dim=-1) * qu_c[:, :, b, :]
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

        elif qtype_id == TYPE_Q6_K:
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
                        sc_new = torch.where(valid_d, torch.round(a_opt / safe_d).clamp(-127.0, 127.0), sc_c[:, :, b, s])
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
                            q_new_int = torch.round(q_old_int + (g_j / h_jj.clamp_min(1e-14)) * inv_a).clamp(-32.0, 31.0)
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

        else:  # Q4_K, Q5_K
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
                    for s in range(8):
                        ls0, ls1 = s * 32, (s + 1) * 32
                        H_ss = H_bb[:, ls0:ls1, ls0:ls1]
                        h_row_sum = H_bb[:, ls0:ls1, :].sum(dim=1)  # [Ec, 256]
                        denom_m = H_ss.sum(dim=(1, 2)).unsqueeze(-1)  # [Ec, 1]
                        valid_denom_m = denom_m > 1e-14

                        qs = qu_c[:, :, b, ls0:ls1]
                        qH = torch.bmm(qs, H_ss)
                        denom_s = (qH * qs).sum(dim=-1)
                        r_dot_q = (R_b[:, :, ls0:ls1] * qs).sum(dim=-1)
                        a_old = d_b * sc_c[:, :, b, s]
                        da_opt = torch.where(denom_s > 1e-14, r_dot_q / denom_s.clamp_min(1e-14), torch.zeros_like(denom_s))
                        sc_new = torch.where(valid_d, torch.round((a_old + da_opt) / safe_d).clamp(0.0, 63.0), sc_c[:, :, b, s])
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
                        mn_new = torch.where(valid_dm, torch.round((m_old + dm_opt) / safe_dm).clamp(0.0, 63.0), mn_c[:, :, b, s])
                        dm_chg = dm_b * (mn_new - mn_c[:, :, b, s])
                        acc_m = valid_dm & valid_denom_m & ((dm_chg.square() * denom_m + 2.0 * dm_chg * r_sum) < -1e-12)
                        dm_eff = torch.where(acc_m, dm_chg, torch.zeros_like(dm_chg))
                        mn_c[:, :, b, s] = torch.where(acc_m, mn_new, mn_c[:, :, b, s])
                        Q_canon[:, :, c0 + ls0 : c0 + ls1].add_(-dm_eff.unsqueeze(-1))
                        R_b.add_(dm_eff.unsqueeze(-1) * h_row_sum[:, None, :])

                        a_s = d_b * sc_c[:, :, b, s]
                        valid_a = a_s.abs() > 1e-12
                        inv_a = torch.where(valid_a, 1.0 / torch.where(valid_a, a_s, torch.ones_like(a_s)), torch.zeros_like(a_s))
                        for k_loc in range(32):
                            j = ls0 + k_loc
                            h_jj = h_bb_diag[:, j].unsqueeze(-1)
                            valid_h = h_jj > 1e-14
                            g_j = R_b[:, :, j]
                            q_old_int = qu_c[:, :, b, j]
                            q_new_int = torch.round(q_old_int + (g_j / h_jj.clamp_min(1e-14)) * inv_a).clamp(0.0, qmax)
                            dq_j = a_s * (q_new_int - q_old_int)
                            acc_j = valid_a & valid_h & ((dq_j.square() * h_jj - 2.0 * dq_j * g_j) < -1e-12)
                            dq_eff = torch.where(acc_j, dq_j, torch.zeros_like(dq_j))
                            qu_c[:, :, b, j] = torch.where(acc_j, q_new_int, q_old_int)
                            Q_canon[:, :, c0 + j].add_(dq_eff)
                            R_b.sub_(dq_eff.unsqueeze(-1) * H_bb[:, None, j, :])

                    R.sub_(torch.bmm(Q_canon[:, :, c0:c1] - Q_b_start, H_obj[:, c0:c1, :]))

    # Reconstruct exact IEEE-754 Q matching `_dequant_chunk_torch` bit-for-bit (`0.0` diff!)
    d_c = d_c.to(torch.float16).float()
    if is_iq:
        Q_exact = ((d_c.unsqueeze(-1) * _cf(ls_c)).repeat_interleave(sub_w, dim=-1) * qu_c).reshape(Ec, M, K)
        if return_packed:
            if qtype_id == TYPE_IQ2_S:
                sb = (sneg_c.to(torch.uint8) << tbl["s07_u8"]).sum(dim=-1).to(torch.uint8)
            elif qtype_id == TYPE_IQ3_S:
                sb = (sneg_c.reshape(Ec, M, n_blk, 32, 8).to(torch.uint8) << tbl["s07_u8"]).sum(dim=-1).to(torch.uint8)
            else:
                sb = s_c
            raw_out = _pack_fields_to_bytes({"d": d_c, "ls": ls_c.to(torch.uint8), "g": g_c, "s": sb}, qtype_id)
        else:
            raw_out = None
    elif qtype_id == TYPE_IQ4_XS:
        Q_exact = ((d_c.unsqueeze(-1) * ls_c).repeat_interleave(32, dim=-1) * qu_c).reshape(Ec, M, K)
        raw_out = (
            _pack_fields_to_bytes({"d": d_c, "ls": ls_c.to(torch.int8), "q": qidx_c.to(torch.uint8)}, qtype_id)
            if return_packed
            else None
        )
    elif qtype_id == TYPE_Q6_K:
        Q_exact = ((d_c.unsqueeze(-1) * sc_c).repeat_interleave(16, dim=-1) * qi_c).reshape(Ec, M, K)
        raw_out = (
            _pack_fields_to_bytes({"d": d_c, "sc": sc_c.to(torch.int8), "q": qi_c.to(torch.int8)}, qtype_id)
            if return_packed
            else None
        )
    else:
        dm_c = dm_c.to(torch.float16).float()
        Q_exact = (
            (d_c.unsqueeze(-1) * sc_c).repeat_interleave(32, dim=-1) * qu_c
            - (dm_c.unsqueeze(-1) * mn_c).repeat_interleave(32, dim=-1)
        ).reshape(Ec, M, K)
        raw_out = (
            _pack_fields_to_bytes(
                {"d": d_c, "dmin": dm_c, "sc": sc_c.to(torch.uint8), "mn": mn_c.to(torch.uint8), "q": qu_c.to(torch.uint8)},
                qtype_id,
            )
            if return_packed
            else None
        )

    if raw_out is not None:
        raw_out = np.ascontiguousarray(raw_out, dtype=np.uint8).reshape(Ec, M, n_blk, bbytes)
    return Q_exact, raw_out


@_strict_fp32_matmul()
@torch.no_grad()
def _quantize_expert_banks_shared_h(
    banks_and_qtypes: Sequence[Tuple[torch.Tensor, int, bool]],
    H_bank: torch.Tensor,
    *,
    cdq_passes: int = 1,
    damp_frac: float = 1e-4,
    use_block_order: bool = True,
    subblock_ldlq: bool = True,
    init_iters: int = 2,
    expert_chunk: Optional[int] = None,
    diagonal_only: bool = False,
) -> List[Tuple[torch.Tensor, Optional[np.ndarray]]]:
    """Quantize one or more `[E, M_i, K]` expert banks sharing ONE chunked `H_bank` Cholesky pass."""
    assert len(banks_and_qtypes) >= 1
    W0 = banks_and_qtypes[0][0]
    E, _, K = W0.shape
    assert K % 256 == 0, f"K={K} must be divisible by 256"
    n_blk = K // 256
    dev = W0.device
    tbl = _get_torch_tables(dev)

    if expert_chunk is None:
        if diagonal_only:
            Ec_max = min(E, 64)
        elif K <= 512:
            Ec_max = min(E, 64)
        else:
            Ec_max = min(E, 32)
    else:
        Ec_max = max(1, min(E, int(expert_chunk)))

    results_q: List[torch.Tensor] = [
        torch.empty((E, int(W_i.shape[1]), K), device=dev, dtype=torch.float32) for W_i, _, _ in banks_and_qtypes
    ]
    results_raw: List[Optional[np.ndarray]] = []
    for W_i, qt_i, want_p in banks_and_qtypes:
        qd_i = _normalize_supported_qtype(qt_i)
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

        for b_idx, (W_i, qt_i, want_p) in enumerate(banks_and_qtypes):
            qd_i = _normalize_supported_qtype(qt_i)
            M_i = int(W_i.shape[1])
            max_em = 8192 if qd_i == TYPE_IQ2_XS else 16384
            M_sub = max(1, min(M_i, max_em // Ec))
            for m0 in range(0, M_i, M_sub):
                m1 = min(M_i, m0 + M_sub)
                q_sub, raw_sub = _quantize_chunk_ldlq_cdq_batched(
                    W_i[e0:e1, m0:m1],
                    qd_i,
                    tbl,
                    factors=factors,
                    h_diag_sub=h_diag_c,
                    htt_cache=htt_cache,
                    cdq_passes=0 if diagonal_only else cdq_passes,
                    init_iters=init_iters,
                    return_packed=want_p,
                )
                results_q[b_idx][e0:e1, m0:m1] = q_sub
                if want_p and raw_sub is not None and results_raw[b_idx] is not None:
                    results_raw[b_idx][e0:e1, m0:m1] = raw_sub
        del factors, htt_cache

    return [
        (results_q[i], np.ascontiguousarray(results_raw[i]).reshape(-1) if results_raw[i] is not None else None)
        for i in range(len(banks_and_qtypes))
    ]


@_strict_fp32_matmul()
@torch.no_grad()
def quantize_expert_bank_batched_ggml(
    W_bank: torch.Tensor,
    H_bank: torch.Tensor,
    qtype_id: int,
    *,
    cdq_passes: int = 1,
    damp_frac: float = 1e-4,
    use_block_order: bool = True,
    subblock_ldlq: bool = True,
    init_iters: int = 2,
    expert_chunk: Optional[int] = None,
    return_packed: bool = False,
    diagonal_only: bool = False,
) -> Tuple[torch.Tensor, Optional[np.ndarray]]:
    """GPU-batched multi-expert Block-ActOrder LDLQ + Block-Newton CDQ over `[E, n_out, n_in]`.

    Eliminates per-expert Python loops (256x batching across experts, chunked to cap VRAM < 2 GB)
    while producing 100% bit-exact stock GGML codewords (`0.0` diff vs `dequantize_blocks_torch`).
    """
    return _quantize_expert_banks_shared_h(
        [(W_bank, qtype_id, return_packed)],
        H_bank,
        cdq_passes=cdq_passes,
        damp_frac=damp_frac,
        use_block_order=use_block_order,
        subblock_ldlq=subblock_ldlq,
        init_iters=init_iters,
        expert_chunk=expert_chunk,
        diagonal_only=diagonal_only,
    )[0]


@torch.no_grad()
def quantize_expert_bank_schur_cdq(
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    H_in_eb: torch.Tensor,
    H_down_eb: torch.Tensor,
    qtype_gate: int,
    qtype_up: int,
    qtype_down: int,
    *,
    cdq_passes: int = 1,
    subblock_ldlq: bool = True,
    use_d512: bool = False,
    use_wnormsort: bool = False,
    reuse_Q_gate: Optional[torch.Tensor] = None,
    reuse_Q_up: Optional[torch.Tensor] = None,
    reuse_Q_up_is_d512: bool = False,
    return_down_raw: bool = False,
) -> Dict[str, Any]:
    """Quantize `[E, d_ff, d_model]` gate/up and `[E, d_model, d_ff]` down via GPU-batched Schur-LDLQ + CDQuant.

    Applies optional `D^+_{512}` gauge and `WNormSort S_{512}` permutation before quantization.
    Expects `H_in_eb` and `H_down_eb` already EB+LW shrunk and damped (passes minimal numerical
    jitter `damp_frac=1e-4` inside LDLQ/CDQ to preserve SPD stability without double damping).
    """
    dev = W_down.device
    E = W_gate.shape[0]
    qg = _normalize_supported_qtype(qtype_gate)
    qu = _normalize_supported_qtype(qtype_up)
    qd = _normalize_supported_qtype(qtype_down)

    Wg = W_gate.float()
    Wu = W_up.float()
    Wd = W_down.float()
    Hd = H_down_eb.float()

    s_e: Optional[torch.Tensor] = None
    if use_d512:
        s_e = compute_swiglu_d512_gauge(Wd, Hd.diagonal(dim1=-2, dim2=-1))
        Wu, Wd, Hd = apply_swiglu_d512_gauge(Wu, Wd, Hd, s_e)

    perm: Optional[torch.Tensor] = None
    if use_wnormsort:
        perm = compute_wnormsort_perm(Wd)
        Wg, Wu, Wd, Hd_p = apply_wnormsort_perm(Wg, Wu, Wd, Hd, perm)
        assert Hd_p is not None
        Hd = Hd_p

    need_gate = reuse_Q_gate is None
    can_reuse_up = (reuse_Q_up is not None) and ((not use_d512) or reuse_Q_up_is_d512)
    need_up = not can_reuse_up

    e_idx = torch.arange(E, device=dev)[:, None]
    if not need_gate:
        assert reuse_Q_gate is not None
        Q_gate = reuse_Q_gate.to(device=dev, dtype=torch.float32)
        if perm is not None:
            Q_gate = Q_gate[e_idx, perm, :].contiguous()
    if not need_up:
        assert reuse_Q_up is not None
        Q_up = reuse_Q_up.to(device=dev, dtype=torch.float32)
        if perm is not None:
            Q_up = Q_up[e_idx, perm, :].contiguous()

    if need_gate or need_up:
        req: List[Tuple[torch.Tensor, int, bool]] = []
        if need_gate:
            req.append((Wg, qg, False))
        if need_up:
            req.append((Wu, qu, False))
        res_gu = _quantize_expert_banks_shared_h(
            req, H_in_eb, cdq_passes=cdq_passes, damp_frac=1e-4, subblock_ldlq=subblock_ldlq
        )
        pos = 0
        if need_gate:
            Q_gate = res_gu[pos][0]
            pos += 1
        if need_up:
            Q_up = res_gu[pos][0]

    Q_down, raw_down = quantize_expert_bank_batched_ggml(
        Wd,
        Hd,
        qd,
        cdq_passes=cdq_passes,
        damp_frac=1e-4,
        subblock_ldlq=subblock_ldlq,
        return_packed=return_down_raw,
    )

    out: Dict[str, Any] = {
        "Q_gate": Q_gate,
        "Q_up": Q_up,
        "Q_down": Q_down,
        "W_gate_eff": Wg,
        "W_up_eff": Wu,
        "W_down_eff": Wd,
        "H_down_eff": Hd,
        "s_e": s_e,
        "perm": perm,
        "qtype_gate": qg,
        "qtype_up": qu,
        "qtype_down": qd,
    }
    if return_down_raw:
        out["raw_down"] = raw_down
    return out


@torch.no_grad()
def quantize_diag_imatrix_baseline(
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    H_in_sum: torch.Tensor,
    H_down_sum: torch.Tensor,
    qtype_gate: int,
    qtype_up: int,
    qtype_down: int,
    *,
    return_packed: bool = False,
) -> Dict[str, Any]:
    """Analytic-diagonal imatrix control (`U = diag(1/sqrt(h_diag))`, zero dense `2048^2` Cholesky!)."""
    dev = W_down.device
    qg = _normalize_supported_qtype(qtype_gate)
    qu = _normalize_supported_qtype(qtype_up)
    qd = _normalize_supported_qtype(qtype_down)

    h_in_d = (
        H_in_sum.to(device=dev, dtype=torch.float32)
        if H_in_sum.ndim == 2
        else H_in_sum.diagonal(dim1=-2, dim2=-1).to(device=dev, dtype=torch.float32)
    ).clamp_min(1e-6)
    h_dn_d = (
        H_down_sum.to(device=dev, dtype=torch.float32)
        if H_down_sum.ndim == 2
        else H_down_sum.diagonal(dim1=-2, dim2=-1).to(device=dev, dtype=torch.float32)
    ).clamp_min(1e-6)

    res_gu = _quantize_expert_banks_shared_h(
        [(W_gate, qg, return_packed), (W_up, qu, return_packed)],
        h_in_d,
        cdq_passes=0,
        use_block_order=False,
        diagonal_only=True,
    )
    Q_gate, raw_gate = res_gu[0]
    Q_up, raw_up = res_gu[1]
    Q_down, raw_down = quantize_expert_bank_batched_ggml(
        W_down,
        h_dn_d,
        qd,
        cdq_passes=0,
        use_block_order=False,
        diagonal_only=True,
        return_packed=return_packed,
    )
    out: Dict[str, Any] = {
        "Q_gate": Q_gate,
        "Q_up": Q_up,
        "Q_down": Q_down,
        "qtype_gate": qg,
        "qtype_up": qu,
        "qtype_down": qd,
    }
    if return_packed:
        out["raw_gate"] = raw_gate
        out["raw_up"] = raw_up
        out["raw_down"] = raw_down
    return out


@torch.no_grad()
def build_router_nullspace_metric(
    router_weights: Sequence[torch.Tensor],
    gamma_effs: Sequence[torch.Tensor],
    d_routers: Optional[Sequence[Optional[torch.Tensor]]] = None,
    *,
    decay: float = 0.75,
    max_rank: int = 256,
    iso_blend: float = 0.20,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct shared rank-`<=r` discrepancy-weighted Router-Boundary metric `U_eff, eig_lam`.

    Aggregates `m`-layer lookahead router metrics `A_j = M_j^T D_j M_j` with `M_j = W_R^{(j)} diag(gamma_eff_j)`,
    returning orthonormal `U_eff [d_model, r]` and mean-1 normalized `eig_lam [r]` so that
    `G_R = I + lam * U_eff @ diag(eig_lam) @ U_eff^T` has canonical `Pillar XXIII` scaling.
    """
    assert len(router_weights) >= 1 and len(router_weights) == len(gamma_effs)
    dev = router_weights[0].device
    d_model = int(router_weights[0].shape[1])
    A_tot = torch.zeros((d_model, d_model), device=dev, dtype=torch.float64)

    for step, (W_r, gam) in enumerate(zip(router_weights, gamma_effs)):
        g_norm = gam.to(device=dev, dtype=torch.float64)
        g_rms = g_norm.square().mean().sqrt().clamp_min(1e-8)
        g_norm = g_norm / g_rms
        M_j = W_r.to(device=dev, dtype=torch.float64) * g_norm[None, :]  # [E_r, d_model]
        E_r = M_j.shape[0]
        D_j = d_routers[step] if (d_routers is not None and step < len(d_routers)) else None
        if D_j is not None:
            Df = D_j.to(device=dev, dtype=torch.float64)
            Df = 0.5 * (Df + Df.T)
            tr_d = float(Df.diagonal().sum().clamp_min(1e-12).item())
            Df = Df * (float(E_r) / tr_d)
            Df = (1.0 - iso_blend) * Df + iso_blend * torch.eye(E_r, device=dev, dtype=torch.float64)
            A_j = M_j.T @ (Df @ M_j)
        else:
            A_j = M_j.T @ M_j
        A_j = 0.5 * (A_j + A_j.T)
        tr_j = float(A_j.diagonal().sum().clamp_min(1e-12).item())
        A_tot = A_tot + (float(decay) ** step) * (A_j / tr_j)

    A_tot = 0.5 * (A_tot + A_tot.T)
    evals, evecs = torch.linalg.eigh(A_tot)  # ascending
    pos_mask = evals > (evals[-1].clamp_min(1e-18) * 1e-7)
    r = min(int(max_rank), int(pos_mask.sum().item()), d_model)
    if r == 0:
        return (
            torch.zeros((d_model, 1), device=dev, dtype=torch.float32),
            torch.zeros((1,), device=dev, dtype=torch.float32),
        )
    top_vals = evals[-r:].flip(0)
    top_vecs = evecs[:, -r:].flip(1)
    top_vals = top_vals / top_vals.mean().clamp_min(1e-12)
    return top_vecs.float().contiguous(), top_vals.float().contiguous()


# ---------------------------------------------------------------------------
# 3B. Batched Multi-Expert 2-Superblock GGML Row Quantizer + Row-Coupled CDQ
# ---------------------------------------------------------------------------

def _iq_format_spec(qtype_id: int) -> Tuple[int, int, int, float, Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], torch.Tensor]]:
    if qtype_id in (TYPE_IQ2_S, TYPE_IQ2_XS):
        return (
            16,
            16,
            8,
            15.5 * 0.25,
            lambda ls: (0.5 + ls) * 0.25,
            lambda v: torch.round(v * 4.0 - 0.5).clamp(0.0, 15.0),
        )
    if qtype_id == TYPE_IQ2_XXS:
        return (
            8,
            32,
            8,
            15.5 * 0.25,
            lambda ls: (0.5 + ls) * 0.25,
            lambda v: torch.round(v * 4.0 - 0.5).clamp(0.0, 15.0),
        )
    if qtype_id == TYPE_IQ3_S:
        return (
            8,
            32,
            4,
            31.0,
            lambda ls: 1.0 + 2.0 * ls,
            lambda v: torch.round((v - 1.0) * 0.5).clamp(0.0, 15.0),
        )
    if qtype_id == TYPE_IQ3_XXS:
        return (
            8,
            32,
            8,
            15.5 * 0.5,
            lambda ls: (0.5 + ls) * 0.5,
            lambda v: torch.round(v * 2.0 - 0.5).clamp(0.0, 15.0),
        )
    raise ValueError(f"Not an IQ2/IQ3 lattice format: {qtype_id}")


@torch.no_grad()
def _proj_iq_batched_per_expert(
    W_blk: torch.Tensor,
    db_tup: torch.Tensor,
    h_s: torch.Tensor,
    qtype_id: int,
    tbl: Dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact batched lattice/parity projection for `[E, 256]` where EACH expert `e` has its own `h_s[e]`.

    Returns `(g_arr, s_arr_or_sneg, Q_u [E, 256])` with ZERO Python loops over `E` and ZERO CPU-GPU syncs!
    """
    E = W_blk.shape[0]
    grid = tbl["grids"][qtype_id]
    g2 = grid.square()

    if qtype_id in (TYPE_IQ2_S, TYPE_IQ3_S):
        t_w = 4 if qtype_id == TYPE_IQ3_S else 8
        n_tup = 256 // t_w
        W_t = W_blk.reshape(E, n_tup, t_w)
        h_t = h_s.reshape(E, n_tup, t_w)
        h_gn2 = torch.matmul(h_t, g2.T)  # [E, n_tup, K]
        dot = torch.matmul(W_t.abs() * h_t, grid.T)  # [E, n_tup, K]
        dba = db_tup.abs().clamp_min(1e-12).unsqueeze(-1)
        scores = dba.square() * h_gn2 - 2.0 * dba * dot
        gidx = scores.argmin(dim=-1)  # [E, n_tup]
        s_neg = (W_t < 0.0) ^ (db_tup.unsqueeze(-1) < 0.0)
        q_u = torch.where(
            db_tup.abs().unsqueeze(-1) > 1e-12,
            grid[gidx] * torch.where(s_neg, -1.0, 1.0),
            torch.zeros_like(W_t),
        )
        return gidx.to(torch.int32), s_neg, q_u.reshape(E, 256)

    ksigns_pm1 = tbl["ksigns_pm1"]
    mask_to_sidx = tbl["mask_to_sidx"]
    bit_w = (1 << tbl["s07_i64"]).view(1, 1, 8)
    W_t = W_blk.reshape(E, 32, 8)
    h_t = h_s.reshape(E, 32, 8)
    w_eff = torch.where(db_tup.unsqueeze(-1) >= 0.0, W_t, -W_t)
    abs_y = w_eff.abs()
    neg = w_eff < 0.0
    odd = (neg.sum(dim=-1) & 1).bool()  # [E, 32]
    dba = db_tup.abs().clamp_min(1e-12).unsqueeze(-1)  # [E, 32, 1]

    if qtype_id in (TYPE_IQ2_XXS, TYPE_IQ2_XS):
        abs_h = abs_y * h_t
        h_gn2 = torch.matmul(h_t, g2.T)  # [E, 32, K]
        dot = torch.matmul(abs_h, grid.T)  # [E, 32, K]
        scores = dba.square() * h_gn2 - 2.0 * dba * dot
        cand_g_even = scores.argmin(dim=-1)
        if E <= 256:
            min_raw, min_j = (abs_h[:, :, None, :] * grid[None, None, :, :]).min(dim=-1)
            best_g_odd = (scores + (4.0 * dba) * min_raw).argmin(dim=-1)
            flip_j = min_j.gather(-1, best_g_odd.unsqueeze(-1)).squeeze(-1)
        else:
            best_g_odd = torch.empty((E, 32), device=W_blk.device, dtype=torch.long)
            flip_j = torch.empty((E, 32), device=W_blk.device, dtype=torch.long)
            for t0 in range(0, 32, 8):
                t1 = t0 + 8
                min_raw, min_j = (abs_h[:, t0:t1, None, :] * grid[None, None, :, :]).min(dim=-1)
                bg = (scores[:, t0:t1] + (4.0 * dba[:, t0:t1]) * min_raw).argmin(dim=-1)
                best_g_odd[:, t0:t1] = bg
                flip_j[:, t0:t1] = min_j.gather(-1, bg.unsqueeze(-1)).squeeze(-1)
        cand_g = torch.where(odd, best_g_odd, cand_g_even)
        flip_mask = torch.zeros_like(neg)
        flip_mask.scatter_(2, flip_j.unsqueeze(-1), odd.unsqueeze(-1))
        final_neg = neg ^ flip_mask
        sidx = mask_to_sidx[(final_neg.long() * bit_w).sum(dim=-1)]
        q_u = torch.where(
            db_tup.abs().unsqueeze(-1) > 1e-12,
            grid[cand_g] * ksigns_pm1[sidx],
            torch.zeros_like(W_t),
        )
        return cand_g.to(torch.int32), sidx.to(torch.uint8), q_u.reshape(E, 256)

    # TYPE_IQ3_XXS: exact Theorem 6f paired 4D+4D parity search
    even_g: List[torch.Tensor] = []
    even_cost: List[torch.Tensor] = []
    odd_g: List[torch.Tensor] = []
    odd_cost: List[torch.Tensor] = []
    odd_j: List[torch.Tensor] = []
    for a in (0, 1):
        ya = abs_y[:, :, 4 * a : 4 * a + 4]
        ha = h_t[:, :, 4 * a : 4 * a + 4]
        ya_h = ya * ha
        h_gn2 = torch.matmul(ha, g2.T)  # [E, 32, 256]
        dot = torch.matmul(ya_h, grid.T)  # [E, 32, 256]
        sc_e = dba.square() * h_gn2 - 2.0 * dba * dot
        ec, eg = sc_e.min(dim=-1)
        even_g.append(eg)
        even_cost.append(ec)

        if E <= 256:
            mr, mj = (ya_h[:, :, None, :] * grid[None, None, :, :]).min(dim=-1)
            oc, og = (sc_e + (4.0 * dba) * mr).min(dim=-1)
            oj = mj.gather(-1, og.unsqueeze(-1)).squeeze(-1)
        else:
            oc = torch.empty((E, 32), device=W_blk.device, dtype=torch.float32)
            og = torch.empty((E, 32), device=W_blk.device, dtype=torch.long)
            oj = torch.empty((E, 32), device=W_blk.device, dtype=torch.long)
            for t0 in range(0, 32, 8):
                t1 = t0 + 8
                mr, mj = (ya_h[:, t0:t1, None, :] * grid[None, None, :, :]).min(dim=-1)
                oc_c, og_c = (sc_e[:, t0:t1] + (4.0 * dba[:, t0:t1]) * mr).min(dim=-1)
                oc[:, t0:t1] = oc_c
                og[:, t0:t1] = og_c
                oj[:, t0:t1] = mj.gather(-1, og_c.unsqueeze(-1)).squeeze(-1)
        odd_cost.append(oc)
        odd_g.append(og)
        odd_j.append(oj)

    use0 = (odd_cost[0] + even_cost[1]) <= (even_cost[0] + odd_cost[1])
    g0 = torch.where(odd, torch.where(use0, odd_g[0], even_g[0]), even_g[0])
    g1 = torch.where(odd, torch.where(use0, even_g[1], odd_g[1]), even_g[1])
    flip_pos = torch.where(use0, odd_j[0], odd_j[1] + 4)
    flip_mask = torch.zeros_like(neg)
    flip_mask.scatter_(2, flip_pos.unsqueeze(-1), odd.unsqueeze(-1))
    final_neg = neg ^ flip_mask
    sidx = mask_to_sidx[(final_neg.long() * bit_w).sum(dim=-1)]
    q_u = torch.where(
        db_tup.abs().unsqueeze(-1) > 1e-12,
        torch.cat([grid[g0], grid[g1]], dim=-1) * ksigns_pm1[sidx],
        torch.zeros_like(W_t),
    )
    g_pair = torch.stack([g0, g1], dim=-1).reshape(E, 64).to(torch.int32)
    return g_pair, sidx.to(torch.uint8), q_u.reshape(E, 256)


@torch.no_grad()
def _quantize_row_batched_ggml(
    W_row: torch.Tensor,
    H_blocks: Sequence[torch.Tensor],
    M_bb_list: Sequence[torch.Tensor],
    h_s_list: Sequence[torch.Tensor],
    U_outer_list: Sequence[Optional[torch.Tensor]],
    qtype_id: int,
    tbl: Dict[str, Any],
    *,
    init_iters: int = 2,
    row_polish: bool = True,
    return_fields: bool = False,
    r_grid: Optional[torch.Tensor] = None,
    e_arange: Optional[torch.Tensor] = None,
    scale_rms_cache: Optional[float] = None,
) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
    """Batched 2-superblock Block-Schur GGML row quantizer across ALL `E` experts in parallel.

    Produces 100% bit-exact stock GGML codewords (`0.0` diff vs `dequantize_blocks_torch`)
    for all 9 `CDQUANT_SUPPORTED_QTYPES` with ZERO Python loops over `E` and ZERO GPU-CPU syncs!
    """
    E, K = W_row.shape
    n_blk = K // 256
    dev = W_row.device
    W_work = W_row.float().clone()
    Q_row = torch.empty_like(W_work)

    fields_list: List[Dict[str, torch.Tensor]] = []
    if r_grid is None:
        r_grid = torch.tensor([0.74, 0.80, 0.86, 0.92, 0.96, 1.00, 1.04], device=dev, dtype=torch.float32)
    if e_arange is None:
        e_arange = torch.arange(E, device=dev)

    is_iq = qtype_id in (TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_IQ3_S)
    if is_iq:
        n_sub, sub_w, t_w, max_cf, _cf, _inv_cf = _iq_format_spec(qtype_id)
        tup_per_sub = sub_w // t_w
        grid = tbl["grids"][qtype_id]
        scale_rms = (
            float(scale_rms_cache)
            if scale_rms_cache is not None
            else float(grid.square().mean().sqrt().item())
        )

    for b in range(n_blk):
        c0, c1 = b * 256, (b + 1) * 256
        W_blk = W_work[:, c0:c1]
        H_bb = H_blocks[b]  # [E, 256, 256]
        M_bb = M_bb_list[b]  # [E, 256, 256]
        h_s = h_s_list[b]  # [E, 256]

        if is_iq:
            W_sub = W_blk.reshape(E, n_sub, sub_w)
            h_sub = h_s.reshape(E, n_sub, sub_w)
            rms_sub = ((h_sub * W_sub.square()).sum(dim=-1) / h_sub.sum(dim=-1).clamp_min(1e-18)).sqrt()
            dl_init = rms_sub / max(scale_rms, 1e-12)
            d = (dl_init.amax(dim=-1) / max_cf).clamp(0.0, 65504.0).to(torch.float16).float()
            ls = torch.where(
                (d > 0.0)[:, None],
                _inv_cf((dl_init / d[:, None].clamp_min(1e-12)).clamp_min(0.0)),
                torch.zeros((E, n_sub), device=dev, dtype=torch.float32),
            )

            g_arr = torch.empty(0, device=dev)
            s_out = torch.empty(0, device=dev)
            Q_u = torch.empty_like(W_blk)
            for _ in range(max(init_iters, 1)):
                db_tup = (d[:, None] * _cf(ls)).repeat_interleave(tup_per_sub, dim=-1)
                g_arr, s_out, Q_u = _proj_iq_batched_per_expert(W_blk, db_tup, h_s, qtype_id, tbl)
                Q_sub = Q_u.reshape(E, n_sub, sub_w)
                d_sgn = torch.where(d < 0.0, -1.0, 1.0)
                hq2_sub = (h_sub * Q_sub.square()).sum(dim=-1)
                dl_opt = torch.where(
                    hq2_sub > 1e-18,
                    ((h_sub * W_sub * Q_sub).sum(dim=-1) * d_sgn[:, None]) / hq2_sub.clamp_min(1e-18),
                    torch.zeros_like(hq2_sub),
                ).clamp_min(0.0)
                d_max = (dl_opt.amax(dim=-1) / max_cf).clamp(0.0, 65504.0)
                d_cands = (d_max[:, None] * r_grid[None, :]).clamp_min(1e-12)  # [E, R]
                ls_c = _inv_cf((dl_opt[:, None, :] / d_cands[:, :, None]).clamp_min(0.0))
                dl_q_c = d_cands[:, :, None] * _cf(ls_c)
                sc_err = (hq2_sub.clamp_min(1e-18)[:, None, :] * (dl_q_c - dl_opt[:, None, :]).square()).sum(dim=-1)
                best_r = sc_err.argmin(dim=-1)
                ls = torch.where(
                    (d_max > 0.0)[:, None],
                    ls_c[e_arange, best_r],
                    torch.zeros_like(ls),
                )
                cq = _cf(ls).repeat_interleave(sub_w, dim=-1) * Q_u
                hcq2 = (h_s * cq.square()).sum(dim=-1)
                d_raw = torch.where(
                    hcq2 > 1e-18, (h_s * W_blk * cq).sum(dim=-1) / hcq2.clamp_min(1e-18), torch.zeros_like(hcq2)
                )
                d = d_raw.clamp(-65504.0, 65504.0).to(torch.float16).float()

            # Final exact lattice projection + optional 1-pass full-H_bb ls polish + FP64 d-ray polish
            db_tup = (d[:, None] * _cf(ls)).repeat_interleave(tup_per_sub, dim=-1)
            g_arr, s_out, Q_u = _proj_iq_batched_per_expert(W_blk, db_tup, h_s, qtype_id, tbl)
            cq = _cf(ls).repeat_interleave(sub_w, dim=-1) * Q_u
            Q_blk = d[:, None] * cq

            if row_polish:
                # 1-pass exact H_bb sub-scale `ls` polish
                R_b = torch.bmm((W_blk - Q_blk)[:, None, :], H_bb).squeeze(1)
                valid_d = d.abs() > 1e-12
                safe_d = torch.where(valid_d, d, torch.ones_like(d))
                for s in range(n_sub):
                    ls0, ls1 = s * sub_w, (s + 1) * sub_w
                    qs = Q_u[:, ls0:ls1]
                    qH = torch.bmm(qs[:, None, :], H_bb[:, ls0:ls1, ls0:ls1]).squeeze(1)
                    denom = (qH * qs).sum(dim=-1)
                    r_dot = (R_b[:, ls0:ls1] * qs).sum(dim=-1)
                    a_old = d * _cf(ls[:, s])
                    a_opt = torch.where(denom > 1e-14, a_old + r_dot / denom.clamp_min(1e-14), a_old)
                    ls_new = torch.where(valid_d, _inv_cf((a_opt / safe_d).clamp_min(0.0)), ls[:, s])
                    da = d * (_cf(ls_new) - _cf(ls[:, s]))
                    dL = da.square() * denom - 2.0 * da * r_dot
                    acc_s = valid_d & (dL < -1e-12)
                    da_eff = torch.where(acc_s, da, torch.zeros_like(da))
                    ls[:, s] = torch.where(acc_s, ls_new, ls[:, s])
                    dq_s = da_eff[:, None] * qs
                    Q_blk[:, ls0:ls1].add_(dq_s)
                    R_b.sub_(torch.bmm(dq_s[:, None, :], H_bb[:, ls0:ls1, :]).squeeze(1))
                cq = _cf(ls).repeat_interleave(sub_w, dim=-1) * Q_u

            # Exact FP64 d-ray polish with FP16 bracketing pair under M_bb (H_bb metric!)
            WM = torch.bmm(W_blk[:, None, :], M_bb).squeeze(1).to(torch.float64)
            QM = torch.bmm(cq[:, None, :], M_bb).squeeze(1).to(torch.float64)
            qm2 = QM.square().sum(dim=-1)
            wq_dot = (WM * QM).sum(dim=-1)
            d_pol = torch.where(qm2 > 1e-18, wq_dot / qm2.clamp_min(1e-18), torch.zeros_like(qm2))
            d_lo, d_hi = _fp16_bracketing_pair_f64(d_pol, -65504.0, 65504.0)
            L_lo = qm2 * d_lo.square() - 2.0 * wq_dot * d_lo
            L_hi = qm2 * d_hi.square() - 2.0 * wq_dot * d_hi
            d = torch.where(L_lo <= L_hi, d_lo, d_hi).float().to(torch.float16).float()
            Q_blk = (d[:, None] * _cf(ls)).repeat_interleave(sub_w, dim=-1) * Q_u

            if return_fields:
                if qtype_id == TYPE_IQ2_S:
                    sb = (s_out.to(torch.uint8) << tbl["s07_u8"]).sum(dim=-1).to(torch.uint8)
                elif qtype_id == TYPE_IQ3_S:
                    sb = (s_out.reshape(E, 32, 8).to(torch.uint8) << tbl["s07_u8"]).sum(dim=-1).to(torch.uint8)
                else:
                    sb = s_out.to(torch.uint8)
                fields_list.append({"d": d, "ls": ls.to(torch.uint8), "g": g_arr, "s": sb})

        elif qtype_id == TYPE_IQ4_XS:
            kvals = tbl["kvalues_iq4nl"]
            mids = 0.5 * (kvals[:-1] + kvals[1:])
            W8 = W_blk.reshape(E, 8, 32)
            h8 = h_s.reshape(E, 8, 32)
            s_raw = W8.abs().amax(dim=-1) / 120.0
            d = (s_raw.amax(dim=-1) / 31.0).clamp(0.0, 65504.0).to(torch.float16).float()
            inv_d = torch.where(d > 0.0, 1.0 / d.clamp_min(1e-12), torch.zeros_like(d))
            ls = torch.where(
                (d > 0.0)[:, None] & (s_raw > 0.0),
                torch.round(s_raw * inv_d[:, None]).clamp(1.0, 31.0),
                torch.zeros((E, 8), device=dev, dtype=torch.float32),
            )
            idx = torch.zeros((E, 8, 32), device=dev, dtype=torch.long)
            q_val = torch.zeros_like(W8)
            for _ in range(max(init_iters, 1)):
                dl = (d[:, None] * ls).unsqueeze(-1)
                dl_nz = dl.abs() > 1e-12
                dl_safe = torch.where(dl_nz, dl, torch.where(dl < 0.0, -1e-12, 1e-12))
                idx = torch.bucketize(W8 / dl_safe, mids)
                q_val = torch.where(dl_nz, kvals[idx], torch.zeros_like(W8))
                hq2 = (h8 * q_val.square()).sum(dim=-1)
                dl_opt = torch.where(hq2 > 1e-18, (h8 * W8 * q_val).sum(dim=-1) / hq2.clamp_min(1e-18), torch.zeros_like(hq2))
                d_max = dl_opt.abs().amax(dim=-1) / 31.0
                inv_dn = torch.where(d_max > 0.0, 1.0 / d_max.clamp_min(1e-12), torch.zeros_like(d_max))
                ls = torch.where(
                    (d_max > 0.0)[:, None],
                    torch.round(dl_opt * inv_dn[:, None]).clamp(-32.0, 31.0),
                    torch.zeros_like(ls),
                )
                cq = (ls.unsqueeze(-1) * q_val).reshape(E, 256)
                hcq2 = (h_s * cq.square()).sum(dim=-1)
                d_raw = torch.where(hcq2 > 1e-18, (h_s * W_blk * cq).sum(dim=-1) / hcq2.clamp_min(1e-18), torch.zeros_like(hcq2))
                d = d_raw.clamp(-65504.0, 65504.0).to(torch.float16).float()

            dl = (d[:, None] * ls).unsqueeze(-1)
            dl_nz = dl.abs() > 1e-12
            dl_safe = torch.where(dl_nz, dl, torch.where(dl < 0.0, -1e-12, 1e-12))
            idx = torch.bucketize(W8 / dl_safe, mids)
            q_val = torch.where(dl_nz, kvals[idx], torch.zeros_like(W8))
            cq = (ls.unsqueeze(-1) * q_val).reshape(E, 256)
            WM = torch.bmm(W_blk[:, None, :], M_bb).squeeze(1).to(torch.float64)
            QM = torch.bmm(cq[:, None, :], M_bb).squeeze(1).to(torch.float64)
            qm2 = QM.square().sum(dim=-1)
            wq_dot = (WM * QM).sum(dim=-1)
            d_pol = torch.where(qm2 > 1e-18, wq_dot / qm2.clamp_min(1e-18), torch.zeros_like(qm2))
            d_lo, d_hi = _fp16_bracketing_pair_f64(d_pol, -65504.0, 65504.0)
            d = torch.where(
                qm2 * d_lo.square() - 2.0 * wq_dot * d_lo <= qm2 * d_hi.square() - 2.0 * wq_dot * d_hi,
                d_lo,
                d_hi,
            ).float().to(torch.float16).float()
            Q_blk = (d[:, None] * ls).repeat_interleave(32, dim=-1) * q_val.reshape(E, 256)
            if return_fields:
                fields_list.append({"d": d, "ls": ls.to(torch.int8), "q": idx.reshape(E, 256).to(torch.uint8)})

        elif qtype_id == TYPE_Q6_K:
            W16 = W_blk.reshape(E, 16, 16)
            h16 = h_s.reshape(E, 16, 16)
            s_raw = W16.abs().amax(dim=-1) / 31.0
            d = (s_raw.amax(dim=-1) / 127.0).clamp(0.0, 65504.0).to(torch.float16).float()
            inv_d = torch.where(d > 0.0, 1.0 / d.clamp_min(1e-12), torch.zeros_like(d))
            sc = torch.where(
                (d > 0.0)[:, None],
                torch.round(s_raw * inv_d[:, None]).clamp(-127.0, 127.0),
                torch.zeros((E, 16), device=dev, dtype=torch.float32),
            )
            q_i = torch.zeros_like(W16)
            for _ in range(max(init_iters, 1)):
                dl = (d[:, None] * sc).unsqueeze(-1)
                dl_nz = dl.abs() > 1e-12
                dl_safe = torch.where(dl_nz, dl, torch.where(dl < 0.0, -1e-12, 1e-12))
                q_i = torch.where(dl_nz, torch.round(W16 / dl_safe).clamp(-32.0, 31.0), torch.zeros_like(W16))
                hq2 = (h16 * q_i.square()).sum(dim=-1)
                dl_opt = torch.where(hq2 > 1e-18, (h16 * W16 * q_i).sum(dim=-1) / hq2.clamp_min(1e-18), torch.zeros_like(hq2))
                d_max = dl_opt.abs().amax(dim=-1) / 127.0
                inv_dn = torch.where(d_max > 0.0, 1.0 / d_max.clamp_min(1e-12), torch.zeros_like(d_max))
                sc = torch.where(
                    (d_max > 0.0)[:, None],
                    torch.round(dl_opt * inv_dn[:, None]).clamp(-127.0, 127.0),
                    torch.zeros_like(sc),
                )
                cq = (sc.unsqueeze(-1) * q_i).reshape(E, 256)
                hcq2 = (h_s * cq.square()).sum(dim=-1)
                d_raw = torch.where(hcq2 > 1e-18, (h_s * W_blk * cq).sum(dim=-1) / hcq2.clamp_min(1e-18), torch.zeros_like(hcq2))
                d = d_raw.clamp(-65504.0, 65504.0).to(torch.float16).float()

            dl = (d[:, None] * sc).unsqueeze(-1)
            dl_nz = dl.abs() > 1e-12
            dl_safe = torch.where(dl_nz, dl, torch.where(dl < 0.0, -1e-12, 1e-12))
            q_i = torch.where(dl_nz, torch.round(W16 / dl_safe).clamp(-32.0, 31.0), torch.zeros_like(W16))
            cq = (sc.unsqueeze(-1) * q_i).reshape(E, 256)
            WM = torch.bmm(W_blk[:, None, :], M_bb).squeeze(1).to(torch.float64)
            QM = torch.bmm(cq[:, None, :], M_bb).squeeze(1).to(torch.float64)
            qm2 = QM.square().sum(dim=-1)
            wq_dot = (WM * QM).sum(dim=-1)
            d_pol = torch.where(qm2 > 1e-18, wq_dot / qm2.clamp_min(1e-18), torch.zeros_like(qm2))
            d_lo, d_hi = _fp16_bracketing_pair_f64(d_pol, -65504.0, 65504.0)
            d = torch.where(
                qm2 * d_lo.square() - 2.0 * wq_dot * d_lo <= qm2 * d_hi.square() - 2.0 * wq_dot * d_hi,
                d_lo,
                d_hi,
            ).float().to(torch.float16).float()
            Q_blk = (d[:, None] * sc).repeat_interleave(16, dim=-1) * q_i.reshape(E, 256)
            if return_fields:
                fields_list.append({"d": d, "sc": sc.to(torch.int8), "q": q_i.reshape(E, 256).to(torch.int8)})

        elif qtype_id in (TYPE_Q4_K, TYPE_Q5_K):
            qmax = 15.0 if qtype_id == TYPE_Q4_K else 31.0
            W8 = W_blk.reshape(E, 8, 32)
            w_min = W8.amin(dim=-1).clamp_max(0.0)
            w_max = W8.amax(dim=-1)
            ml_raw = (-w_min).clamp_min(0.0)
            dl_raw = ((w_max + ml_raw) / qmax).clamp_min(0.0)
            d = (dl_raw.amax(dim=-1) / 63.0).clamp(0.0, 65504.0).to(torch.float16).float()
            dmin = (ml_raw.amax(dim=-1) / 63.0).clamp(0.0, 65504.0).to(torch.float16).float()
            sc = torch.where((d > 0.0)[:, None], torch.round(dl_raw / d[:, None].clamp_min(1e-12)).clamp(0.0, 63.0), torch.zeros_like(dl_raw))
            mn = torch.where((dmin > 0.0)[:, None], torch.round(ml_raw / dmin[:, None].clamp_min(1e-12)).clamp(0.0, 63.0), torch.zeros_like(ml_raw))
            dl_eff = (d[:, None] * sc).unsqueeze(-1)
            ml_eff = (dmin[:, None] * mn).unsqueeze(-1)
            q_u = torch.where(
                dl_eff > 1e-12,
                torch.round((W8 + ml_eff) / dl_eff.clamp_min(1e-12)).clamp(0.0, qmax),
                torch.zeros_like(W8),
            )
            Q_blk = (dl_eff * q_u - ml_eff).reshape(E, 256)
            if return_fields:
                fields_list.append({
                    "d": d,
                    "dmin": dmin,
                    "sc": sc.to(torch.uint8),
                    "mn": mn.to(torch.uint8),
                    "q": q_u.reshape(E, 256).to(torch.uint8),
                })
        else:
            raise ValueError(f"Unsupported qtype_id for batched row quantizer: {qtype_id}")

        Q_row[:, c0:c1] = Q_blk
        U_out = U_outer_list[b]
        if U_out is not None:
            err_b = W_blk - Q_blk  # [E, 256]
            W_work[:, c1:].sub_(torch.bmm(err_b[:, None, :], U_out).squeeze(1))

    if not return_fields:
        return Q_row, None
    merged: Dict[str, torch.Tensor] = {}
    for k in fields_list[0]:
        merged[k] = torch.stack([fl[k] for fl in fields_list], dim=1)  # [E, n_blk, ...]
    return Q_row, merged


def _pack_fields_to_bytes(
    fields: Mapping[str, torch.Tensor],
    qtype_id: int,
) -> np.ndarray:
    """Pack `[N_blocks, ...]` GPU/CPU field tensors into bit-exact GGML uint8 `[N_blocks, bbytes]`."""
    d_c = fields["d"].reshape(-1).detach().cpu().numpy()
    if qtype_id == TYPE_IQ2_XXS:
        return pack_iq2_xxs_bytes(
            d_c,
            fields["ls"].reshape(-1, 8).cpu().numpy(),
            fields["g"].reshape(-1, 8, 4).cpu().numpy(),
            fields["s"].reshape(-1, 8, 4).cpu().numpy(),
        )
    if qtype_id == TYPE_IQ2_XS:
        return pack_iq2_xs_bytes(
            d_c,
            fields["ls"].reshape(-1, 16).cpu().numpy(),
            fields["g"].reshape(-1, 32).cpu().numpy(),
            fields["s"].reshape(-1, 32).cpu().numpy(),
        )
    if qtype_id == TYPE_IQ2_S:
        return pack_iq2_s_bytes(
            d_c,
            fields["ls"].reshape(-1, 16).cpu().numpy(),
            fields["g"].reshape(-1, 32).cpu().numpy(),
            fields["s"].reshape(-1, 32).cpu().numpy(),
        )
    if qtype_id == TYPE_IQ3_XXS:
        return pack_iq3_xxs_bytes(
            d_c,
            fields["ls"].reshape(-1, 8).cpu().numpy(),
            fields["g"].reshape(-1, 64).cpu().numpy(),
            fields["s"].reshape(-1, 8, 4).cpu().numpy(),
        )
    if qtype_id == TYPE_IQ3_S:
        return pack_iq3_s_bytes(
            d_c,
            fields["ls"].reshape(-1, 8).cpu().numpy(),
            fields["g"].reshape(-1, 64).cpu().numpy(),
            fields["s"].reshape(-1, 32).cpu().numpy(),
        )
    if qtype_id == TYPE_IQ4_XS:
        return pack_iq4_xs_bytes(
            d_c,
            fields["ls"].reshape(-1, 8).cpu().numpy(),
            fields["q"].reshape(-1, 256).cpu().numpy(),
        )
    if qtype_id == TYPE_Q6_K:
        return pack_q6_k_bytes(
            d_c,
            fields["sc"].reshape(-1, 16).cpu().numpy(),
            fields["q"].reshape(-1, 256).cpu().numpy(),
        )
    if qtype_id == TYPE_Q4_K:
        return pack_q4_k_bytes(
            d_c,
            fields["dmin"].reshape(-1).cpu().numpy(),
            fields["sc"].reshape(-1, 8).cpu().numpy(),
            fields["mn"].reshape(-1, 8).cpu().numpy(),
            fields["q"].reshape(-1, 256).cpu().numpy(),
        )
    if qtype_id == TYPE_Q5_K:
        return pack_q5_k_bytes(
            d_c,
            fields["dmin"].reshape(-1).cpu().numpy(),
            fields["sc"].reshape(-1, 8).cpu().numpy(),
            fields["mn"].reshape(-1, 8).cpu().numpy(),
            fields["q"].reshape(-1, 256).cpu().numpy(),
        )
    raise ValueError(f"Unsupported qtype_id for field packing: {qtype_id}")


@torch.no_grad()
def _batched_cholesky_u(H_batch: torch.Tensor) -> torch.Tensor:
    """Batched FP64 Cholesky producing upper-triangular `U [E, K, K]` with `H_e^{-1} = U_e^T U_e`."""
    E, K, _ = H_batch.shape
    dev = H_batch.device
    Hf = 0.5 * (H_batch.to(torch.float64) + H_batch.to(torch.float64).transpose(-1, -2))
    eye = torch.eye(K, device=dev, dtype=torch.float64).unsqueeze(0).expand(E, -1, -1)
    L, info = torch.linalg.cholesky_ex(Hf)
    bad = info != 0
    if bool(bad.any().item()):
        dmean = Hf.diagonal(dim1=-2, dim2=-1).abs().mean(dim=-1).clamp_min(1e-12)
        for mult in (1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0):
            if not bool(bad.any().item()):
                break
            H_try = Hf[bad] + (mult * dmean[bad])[:, None, None] * eye[: int(bad.sum().item())]
            L_try, info_try = torch.linalg.cholesky_ex(H_try)
            ok = info_try == 0
            if bool(ok.any().item()):
                idx_ok = bad.nonzero(as_tuple=False).squeeze(-1)[ok]
                L[idx_ok] = L_try[ok]
                bad[idx_ok] = False
        if bool(bad.any().item()):
            diag_fb = Hf[bad].diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
            L[bad] = torch.diag_embed(diag_fb.sqrt())
    H_inv = torch.cholesky_solve(eye, L)
    H_inv = 0.5 * (H_inv + H_inv.transpose(-1, -2))
    U, info_u = torch.linalg.cholesky_ex(H_inv, upper=True)
    bad_u = info_u != 0
    if bool(bad_u.any().item()):
        diag_u = H_inv[bad_u].diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
        U[bad_u] = torch.diag_embed(diag_u.sqrt())
    return U.float()


@_strict_fp32_matmul()
@torch.no_grad()
def row_coupled_cdq_down_exps(
    W_down_bf: torch.Tensor,
    Q_init: torch.Tensor,
    H_down: torch.Tensor,
    U_eff: torch.Tensor,
    eig_lam: torch.Tensor,
    qtype_id: int,
    lam: float,
    *,
    homotopy_fracs: Sequence[float] = (0.5, 1.0),
    raw_init: Optional[np.ndarray] = None,
    return_packed: bool = False,
    row_polish: bool = False,
    init_iters: int = 2,
) -> Tuple[torch.Tensor, Optional[np.ndarray], Dict[str, Any]]:
    """Exact `B=1` Sequential Row-Coupled Router-Nullspace CDQ Batched Across All Experts (`T23a`).

    Optimizes `L_G(Q) = sum_e tr((Q_e - W_e)^T G_R (Q_e - W_e) H_e)` with
    `G_R = I + lam * U_eff @ diag(eig_lam) @ U_eff^T` by looping `i = 0 .. D_out-1` sequentially
    (exact Gauss-Seidel, NEVER Jacobi!) while vectorizing across all `E` experts simultaneously.
    Every row update passes an exact FP64 per-expert Lyapunov guard (`0` violations guaranteed!).
    When `return_packed=True` and `raw_init is None`, `Q` is cleanly packed onto the exact GGML
    lattice BEFORE `L_G_init` and BEFORE the Gauss-Seidel loop so `Q` is never mutated afterward.
    """
    t0 = time.perf_counter()
    qd = _normalize_supported_qtype(qtype_id)
    dev = W_down_bf.device
    W = W_down_bf.to(device=dev, dtype=torch.float32)
    Q = Q_init.to(device=dev, dtype=torch.float32).clone()
    H = H_down.to(device=dev, dtype=torch.float32)
    U = U_eff.to(device=dev, dtype=torch.float32)
    ev = eig_lam.to(device=dev, dtype=torch.float32).clamp_min(0.0)

    E, D_out, D_in = W.shape
    assert D_in % 256 == 0, f"D_in={D_in} must be divisible by 256"
    n_blk = D_in // 256
    _, bbytes = BLOCK_SPECS_ALL[qd]
    tbl = _get_torch_tables(dev)

    # Precompute batched per-expert Block-Schur factors ONCE across all E experts
    U_chol = _batched_cholesky_u(H)  # [E, D_in, D_in]
    eye_256 = torch.eye(256, device=dev, dtype=torch.float32).unsqueeze(0).expand(E, -1, -1)
    H_blocks: List[torch.Tensor] = []
    M_bb_list: List[torch.Tensor] = []
    h_s_list: List[torch.Tensor] = []
    U_outer_list: List[Optional[torch.Tensor]] = []
    for b in range(n_blk):
        c0, c1 = b * 256, (b + 1) * 256
        H_blocks.append(H[:, c0:c1, c0:c1].contiguous())
        U_bb = U_chol[:, c0:c1, c0:c1]
        M_bb = torch.linalg.solve_triangular(U_bb, eye_256, upper=True)
        M_bb_list.append(M_bb)
        h_s_list.append((M_bb * M_bb).sum(dim=-1).clamp_min(1e-12))
        U_outer_list.append(
            torch.bmm(M_bb, U_chol[:, c0:c1, c1:]) if c1 < D_in else None
        )
    del U_chol

    # When return_packed=True and raw_init is omitted, pack Q_init cleanly BEFORE L_G_init so Q
    # and packed bytes start 100% consistent and Q is NEVER silently mutated after the GS loop!
    raw_init_eff: Optional[np.ndarray] = None
    if return_packed:
        if raw_init is not None:
            raw_init_eff = np.ascontiguousarray(raw_init, dtype=np.uint8).reshape(E, D_out, n_blk, bbytes).copy()
        else:
            Q_packed_init, raw_packed_init = quantize_expert_bank_batched_ggml(
                Q,
                H,
                qd,
                cdq_passes=0,
                damp_frac=0.0,
                use_block_order=False,
                subblock_ldlq=False,
                init_iters=1,
                return_packed=True,
            )
            assert raw_packed_init is not None
            Q = Q_packed_init
            raw_init_eff = np.ascontiguousarray(raw_packed_init, dtype=np.uint8).reshape(E, D_out, n_blk, bbytes)

    def _eval_obj(Q_cur: torch.Tensor, lam_val: float) -> Tuple[float, float, float]:
        Err = Q_cur - W  # [E, D_out, D_in]
        iso_v = float((torch.bmm(Err, H).to(torch.float64) * Err.to(torch.float64)).sum().item())
        Zc = torch.einsum("ir,ein->ern", U, Err)  # [E, r, D_in]
        rtr_v = float(
            (torch.bmm(Zc, H).to(torch.float64) * Zc.to(torch.float64) * ev.to(torch.float64)[None, :, None]).sum().item()
        )
        return iso_v + float(lam_val) * rtr_v, iso_v, rtr_v

    L_G_init, iso_init, rtr_init = _eval_obj(Q, lam)
    if lam <= 0.0 or float(ev.sum().item()) <= 0.0:
        packed_out = np.ascontiguousarray(raw_init_eff).reshape(-1) if (return_packed and raw_init_eff is not None) else None
        return Q, packed_out, {
            "lam": float(lam),
            "n_accepted": 0,
            "n_rejected": 0,
            "lyapunov_violations": 0,
            "loss_G_init": L_G_init,
            "loss_G_final": L_G_init,
            "iso_ratio": 1.0,
            "router_ratio": 1.0,
            "elapsed_s": time.perf_counter() - t0,
        }

    # Optional packed-field buffers on GPU (zero CPU sync inside row loop!)
    packed_fields: Optional[Dict[str, torch.Tensor]] = None
    row_changed: Optional[torch.Tensor] = torch.zeros((E, D_out), device=dev, dtype=torch.bool) if return_packed else None

    u_norm2_w = (U.square() * ev[None, :]).sum(dim=-1)  # [D_out]
    n_accepted_t = torch.zeros((), device=dev, dtype=torch.int64)
    n_rejected_t = torch.zeros((), device=dev, dtype=torch.int64)
    lyap_viol_t = torch.zeros((), device=dev, dtype=torch.int64)

    r_grid_cached = torch.tensor([0.74, 0.80, 0.86, 0.92, 0.96, 1.00, 1.04], device=dev, dtype=torch.float32)
    e_arange_cached = torch.arange(E, device=dev)
    scale_rms_cached: Optional[float] = (
        float(tbl["grids"][qd].square().mean().sqrt().item())
        if qd in (TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_IQ3_S)
        else None
    )
    r_dim = U.shape[1]

    for p_idx, frac in enumerate(homotopy_fracs):
        lam_cur = float(lam) * float(frac)
        if lam_cur <= 0.0:
            continue
        # Re-anchor exact Z at start of each homotopy pass (prevents any FP32 drift)
        Z = torch.einsum("ir,ein->ern", U, Q - W)  # [E, r, D_in]
        g_vec = 1.0 + lam_cur * u_norm2_w  # [D_out]
        w_coeffs = lam_cur * (U * ev[None, :])  # [D_out, r]
        pass_iters = 1 if (p_idx == 0 and len(homotopy_fracs) > 1 and init_iters >= 2) else init_iters

        for i in range(D_out):
            u_i = U[i]  # [r]
            g_i = g_vec[i]  # 0-D tensor on GPU
            w_c = w_coeffs[i]  # [r]

            q_old = Q[:, i, :]  # [E, D_in]
            w_i = W[:, i, :]  # [E, D_in]
            delta_i = q_old - w_i
            # Algebraic zero-allocation coupling: sum_r w_c[r] (Z[:, r, :] - u_i[r] delta_i)
            # = w_c @ Z - (g_i - 1) * delta_i  (eliminates [E, r, D_in] 134 MB temp per row!)
            coupling = torch.matmul(w_c, Z) - (g_i - 1.0) * delta_i
            w_tilde = w_i - coupling / g_i

            q_cand, cand_fields = _quantize_row_batched_ggml(
                w_tilde,
                H_blocks,
                M_bb_list,
                h_s_list,
                U_outer_list,
                qd,
                tbl,
                init_iters=pass_iters,
                row_polish=row_polish,
                return_fields=return_packed,
                r_grid=r_grid_cached,
                e_arange=e_arange_cached,
                scale_rms_cache=scale_rms_cached,
            )

            # Exact FP64 per-expert Lyapunov guard (`T23a`): batch old & cand into ONE bmm
            errs = torch.stack([q_old - w_tilde, q_cand - w_tilde], dim=1)  # [E, 2, D_in]
            Herrs = torch.bmm(errs, H)
            quads = (Herrs.to(torch.float64) * errs.to(torch.float64)).sum(dim=-1)  # [E, 2]
            g_i64 = g_i.to(torch.float64)
            loss_old = g_i64 * quads[:, 0]
            loss_new = g_i64 * quads[:, 1]
            accept = loss_new < loss_old - 1e-12

            q_final = torch.where(accept[:, None], q_cand, q_old)
            dq = q_final - q_old
            Q[:, i, :] = q_final
            # In-place fused rank-1 Z update (zero [E, r, D_in] 134 MB temp allocation!)
            Z.baddbmm_(u_i.view(1, r_dim, 1).expand(E, r_dim, 1), dq.unsqueeze(1))

            # Sanity verify zero violation on accepted entries
            loss_fin = torch.where(accept, loss_new, loss_old)
            lyap_viol_t.add_((loss_fin > loss_old + 1e-9).long().sum())
            n_accepted_t.add_(accept.long().sum())
            n_rejected_t.add_((~accept).long().sum())

            if return_packed and cand_fields is not None and row_changed is not None:
                if packed_fields is None:
                    packed_fields = {
                        fk: torch.empty((E, D_out, *fv.shape[1:]), device=dev, dtype=fv.dtype)
                        for fk, fv in cand_fields.items()
                    }
                for fk, fv in cand_fields.items():
                    mask_shape = [E] + [1] * (fv.ndim - 1)
                    packed_fields[fk][:, i] = torch.where(accept.view(*mask_shape), fv, packed_fields[fk][:, i])
                row_changed[:, i] |= accept

    L_G_final, iso_final, rtr_final = _eval_obj(Q, lam)
    n_acc = int(n_accepted_t.item())
    n_rej = int(n_rejected_t.item())
    n_viol = int(lyap_viol_t.item())

    packed_out: Optional[np.ndarray] = None
    if return_packed:
        assert raw_init_eff is not None
        packed_3d = raw_init_eff
        if packed_fields is not None and row_changed is not None:
            changed_idx = row_changed.nonzero(as_tuple=False)  # [N_chg, 2] -> (e, i)
            if changed_idx.numel() > 0:
                ce = changed_idx[:, 0]
                ci = changed_idx[:, 1]
                sub_fields = {fk: fv[ce, ci] for fk, fv in packed_fields.items()}
                sub_bytes = _pack_fields_to_bytes(sub_fields, qd).reshape(-1, n_blk, bbytes)
                packed_3d[ce.cpu().numpy(), ci.cpu().numpy()] = sub_bytes
        packed_out = np.ascontiguousarray(packed_3d).reshape(-1)

    metrics = {
        "lam": float(lam),
        "n_accepted": n_acc,
        "n_rejected": n_rej,
        "accept_rate": float(n_acc / max(n_acc + n_rej, 1)),
        "lyapunov_violations": n_viol,
        "loss_G_init": L_G_init,
        "loss_G_final": L_G_final,
        "loss_G_ratio": float(L_G_final / max(L_G_init, 1e-18)),
        "iso_init": iso_init,
        "iso_final": iso_final,
        "iso_ratio": float(iso_final / max(iso_init, 1e-18)),
        "router_init": rtr_init,
        "router_final": rtr_final,
        "router_ratio": float(rtr_final / max(rtr_init, 1e-18)),
        "elapsed_s": time.perf_counter() - t0,
    }
    return Q, packed_out, metrics


# ---------------------------------------------------------------------------
# 4. Dataset Loader, Teacher KL / OOD Evaluators, C1 Telemetry & K3 Autograd
# ---------------------------------------------------------------------------

def load_canary_dataset(
    cal_pt: Union[str, Path],
    holdout_count: int = 80,
) -> Dict[str, Any]:
    """Load calibration & disjoint 5-domain holdout token tensors with programmatic 0-overlap guard."""
    obj = torch.load(cal_pt, map_location="cpu", weights_only=True)
    cal_ids: torch.Tensor
    holdout_ids: torch.Tensor
    domain_slices: Dict[str, List[int]] = {}

    if isinstance(obj, dict) and any(k in obj for k in ("cal_ids", "train_ids")) and any(
        k in obj for k in ("holdout_ids", "val_ids")
    ):
        cal_ids = torch.as_tensor(obj.get("cal_ids", obj.get("train_ids")), dtype=torch.long)
        holdout_ids = torch.as_tensor(obj.get("holdout_ids", obj.get("val_ids")), dtype=torch.long)
        raw_doms = obj.get("holdout_domains") or obj.get("val_domains") or obj.get("domain_slices")
        val_dom_ids = obj.get("val_dom") if "val_dom" in obj else obj.get("holdout_dom")
        dom_names_list = obj.get("domains") if isinstance(obj.get("domains"), (list, tuple)) else None
        if raw_doms is None and val_dom_ids is not None:
            dom_ids_list = torch.as_tensor(val_dom_ids, dtype=torch.long).reshape(-1).tolist()
            names = [str(x) for x in dom_names_list] if dom_names_list else list(CANONICAL_DOMAINS)
            for idx_i, d_id in enumerate(dom_ids_list):
                dname = names[int(d_id)] if 0 <= int(d_id) < len(names) else f"dom_{int(d_id)}"
                domain_slices.setdefault(dname, []).append(idx_i)
        elif isinstance(raw_doms, dict):
            n_h_tot = int(holdout_ids.shape[0])
            all_range_pairs = bool(raw_doms) and all(
                isinstance(dv, (list, tuple))
                and len(dv) == 2
                and all(isinstance(x, int) for x in dv)
                and 0 <= dv[0] < dv[1] <= n_h_tot
                for dv in raw_doms.values()
            ) and sum(int(dv[1]) - int(dv[0]) for dv in raw_doms.values()) == n_h_tot
            for dk, dv in raw_doms.items():
                if isinstance(dv, slice):
                    domain_slices[str(dk)] = list(range(*dv.indices(n_h_tot)))
                elif all_range_pairs:
                    domain_slices[str(dk)] = list(range(int(dv[0]), int(dv[1])))
                else:
                    domain_slices[str(dk)] = [int(x) for x in dv]
        elif isinstance(raw_doms, (list, tuple)):
            for idx_i, dname in enumerate(raw_doms):
                domain_slices.setdefault(str(dname), []).append(idx_i)
    elif isinstance(obj, dict) and "domains" in obj and isinstance(obj["domains"], dict):
        cal_parts: List[torch.Tensor] = []
        hold_parts: List[torch.Tensor] = []
        n_dom = len(obj["domains"])
        per_dom_hold = max(1, holdout_count // max(n_dom, 1))
        cursor = 0
        for dname, dseq in obj["domains"].items():
            t = torch.as_tensor(dseq, dtype=torch.long)
            h_n = min(per_dom_hold, max(1, t.shape[0] // 4))
            cal_parts.append(t[:-h_n])
            hold_parts.append(t[-h_n:])
            domain_slices[str(dname)] = list(range(cursor, cursor + h_n))
            cursor += h_n
        cal_ids = torch.cat(cal_parts, dim=0)
        holdout_ids = torch.cat(hold_parts, dim=0)
    else:
        if isinstance(obj, dict):
            seqs = torch.as_tensor(obj.get("seqs", obj.get("input_ids")), dtype=torch.long)
            dom_labels = obj.get("domains") or obj.get("domain_labels")
        else:
            seqs = torch.as_tensor(obj, dtype=torch.long)
            dom_labels = None
        if isinstance(dom_labels, (list, tuple)) and len(dom_labels) == seqs.shape[0]:
            by_dom: Dict[str, List[int]] = {}
            for idx_i, dname in enumerate(dom_labels):
                by_dom.setdefault(str(dname), []).append(idx_i)
            cal_idx: List[int] = []
            hold_idx: List[int] = []
            per_dom_hold = max(1, holdout_count // max(len(by_dom), 1))
            cursor = 0
            for dname, idxs in by_dom.items():
                h_n = min(per_dom_hold, max(1, len(idxs) // 4))
                cal_idx.extend(idxs[:-h_n])
                hold_idx.extend(idxs[-h_n:])
                domain_slices[dname] = list(range(cursor, cursor + h_n))
                cursor += h_n
            cal_ids = seqs[cal_idx]
            holdout_ids = seqs[hold_idx]
        else:
            h_n = min(holdout_count, max(1, seqs.shape[0] // 4))
            cal_ids = seqs[:-h_n]
            holdout_ids = seqs[-h_n:]

    if not domain_slices:
        # Partition holdout evenly across the 5 canonical domain buckets if unlabeled
        n_h = int(holdout_ids.shape[0])
        if n_h >= len(CANONICAL_DOMAINS):
            step = n_h // len(CANONICAL_DOMAINS)
            for idx_d, dname in enumerate(CANONICAL_DOMAINS):
                s0 = idx_d * step
                s1 = n_h if idx_d == len(CANONICAL_DOMAINS) - 1 else (idx_d + 1) * step
                domain_slices[dname] = list(range(s0, s1))
        else:
            domain_slices["all"] = list(range(n_h))

    # Strict programmatic Zero-Overlap Guard
    cal_hashes = {bytes(cal_ids[i].numpy().tobytes()) for i in range(cal_ids.shape[0])}
    hold_hashes = {bytes(holdout_ids[i].numpy().tobytes()) for i in range(holdout_ids.shape[0])}
    overlap = len(cal_hashes & hold_hashes)
    assert overlap == 0, f"Calibration/holdout contamination detected: {overlap} identical sequences!"

    return {
        "cal_ids": cal_ids.contiguous(),
        "holdout_ids": holdout_ids.contiguous(),
        "domain_slices": domain_slices,
        "overlap_count": overlap,
    }


@torch.no_grad()
def collect_teacher_targets(
    engine: Qwen4ForwardEngine,
    holdout_ids: torch.Tensor,
    holdout_ple: Optional[torch.Tensor],
    domain_slices: Mapping[str, Sequence[int]],
    *,
    top_k: int = 128,
    batch_size: int = 4,
    capture_router_layers: Sequence[int] = (),
) -> Dict[str, Any]:
    """Run BF16 teacher forward on holdout sequences, caching compact Top-K targets + exact NLL/PPL."""
    N, T = holdout_ids.shape
    T_eval = T - 1
    k_eff = min(int(top_k), engine.cfg.vocab_size)
    top_idx_all = torch.empty((N, T_eval, k_eff), dtype=torch.int32, device="cpu")
    top_prob_all = torch.empty((N, T_eval, k_eff), dtype=torch.float32, device="cpu")
    tail_prob_all = torch.empty((N, T_eval), dtype=torch.float32, device="cpu")
    nll_per_seq = torch.empty((N,), dtype=torch.float64, device="cpu")
    router_top8: Dict[int, torch.Tensor] = {
        il: torch.empty((N, T, engine.cfg.top_k), dtype=torch.int16, device="cpu")
        for il in capture_router_layers
    }

    for b0 in range(0, N, batch_size):
        b1 = min(N, b0 + batch_size)
        toks = holdout_ids[b0:b1]
        ple_b = holdout_ple[b0:b1] if holdout_ple is not None else None

        hooks: Dict[int, Callable[[int, Dict[str, Any]], None]] = {}
        for il in capture_router_layers:
            def _make_hook(layer_id: int, s0: int, s1: int) -> Callable[[int, Dict[str, Any]], None]:
                def _cb(_il: int, aux: Dict[str, Any]) -> None:
                    router_top8[layer_id][s0:s1] = aux["top_idx"].to(dtype=torch.int16, device="cpu")
                return _cb
            hooks[il] = _make_hook(il, b0, b1)

        logits, _ = engine.forward(toks, ple_b, return_logits=True, layer_hooks=hooks or None)
        assert logits is not None
        pred_logits = logits[:, :-1, :].float()  # [B, T-1, V]
        targets = toks[:, 1:].to(device=pred_logits.device, dtype=torch.long)

        log_p = F.log_softmax(pred_logits, dim=-1)
        tok_nll = -log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [B, T-1]
        nll_per_seq[b0:b1] = tok_nll.to(torch.float64).mean(dim=-1).cpu()

        tk_logp, tk_idx = torch.topk(log_p, k=k_eff, dim=-1)
        tk_prob = torch.exp(tk_logp)
        tail_p = (1.0 - tk_prob.sum(dim=-1)).clamp(min=0.0, max=1.0)
        top_idx_all[b0:b1] = tk_idx.to(dtype=torch.int32, device="cpu")
        top_prob_all[b0:b1] = tk_prob.cpu()
        tail_prob_all[b0:b1] = tail_p.cpu()
        del logits, pred_logits, log_p

    mean_nll = float(nll_per_seq.mean().item())
    domain_ppl = {
        dname: float(math.exp(float(nll_per_seq[list(idxs)].mean().item())))
        for dname, idxs in domain_slices.items()
        if len(idxs) > 0
    }
    return {
        "top_idx": top_idx_all,
        "top_prob": top_prob_all,
        "tail_prob": tail_prob_all,
        "nll_per_seq": nll_per_seq,
        "overall_nll": mean_nll,
        "overall_ppl": float(math.exp(mean_nll)),
        "domain_ppl": domain_ppl,
        "router_top8": router_top8,
    }


@torch.no_grad()
def evaluate_40l_kl(
    engine: Qwen4ForwardEngine,
    holdout_ids: torch.Tensor,
    holdout_ple: Optional[torch.Tensor],
    teacher: Mapping[str, Any],
    domain_slices: Mapping[str, Sequence[int]],
    *,
    batch_size: int = 4,
    monitor_router_layers: Sequence[int] = (),
) -> Dict[str, Any]:
    """Evaluate 40L forward KL, per-domain KL, `p99.9` tail KL, top-1 flip, PPL, and live router flips."""
    N, T = holdout_ids.shape
    T_eval = T - 1
    kl_tokens = torch.empty((N, T_eval), dtype=torch.float32, device="cpu")
    nll_per_seq = torch.empty((N,), dtype=torch.float64, device="cpu")
    top1_flips = 0
    total_toks = N * T_eval

    ref_rtop8: Mapping[int, torch.Tensor] = teacher.get("router_top8", {})
    flip_hits: Dict[int, int] = {il: 0 for il in monitor_router_layers}
    flip_tot: Dict[int, int] = {il: 0 for il in monitor_router_layers}

    for b0 in range(0, N, batch_size):
        b1 = min(N, b0 + batch_size)
        toks = holdout_ids[b0:b1]
        ple_b = holdout_ple[b0:b1] if holdout_ple is not None else None

        hooks: Dict[int, Callable[[int, Dict[str, Any]], None]] = {}
        for il in monitor_router_layers:
            if il not in ref_rtop8:
                continue
            def _make_rhook(layer_id: int, s0: int, s1: int) -> Callable[[int, Dict[str, Any]], None]:
                def _cb(_il: int, aux: Dict[str, Any]) -> None:
                    q_top = aux["top_idx"].to(dtype=torch.int16, device="cpu")  # [B, T, k]
                    r_top = ref_rtop8[layer_id][s0:s1]  # [B, T, k]
                    # Set-membership Top-k flip fraction: fraction of ref top-k slots missing in q_top
                    matches = (q_top.unsqueeze(-1) == r_top.unsqueeze(-2)).any(dim=-1)  # [B, T, k]
                    any_flip = (~matches).any(dim=-1)  # [B, T]
                    flip_hits[layer_id] += int(any_flip.sum().item())
                    flip_tot[layer_id] += int(any_flip.numel())
                return _cb
            hooks[il] = _make_rhook(il, b0, b1)

        logits, _ = engine.forward(toks, ple_b, return_logits=True, layer_hooks=hooks or None)
        assert logits is not None
        pred = logits[:, :-1, :].float()
        targets = toks[:, 1:].to(device=pred.device, dtype=torch.long)

        log_q = F.log_softmax(pred, dim=-1)
        tok_nll = -log_q.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        nll_per_seq[b0:b1] = tok_nll.to(torch.float64).mean(dim=-1).cpu()

        t_idx = teacher["top_idx"][b0:b1].to(device=pred.device, dtype=torch.long)
        t_prob = teacher["top_prob"][b0:b1].to(device=pred.device, dtype=torch.float32)
        t_tail = teacher["tail_prob"][b0:b1].to(device=pred.device, dtype=torch.float32)

        q_top1 = pred.argmax(dim=-1)
        top1_flips += int((q_top1 != t_idx[..., 0]).sum().item())

        log_q_top = log_q.gather(-1, t_idx)
        q_tail = (1.0 - torch.exp(log_q_top).sum(dim=-1)).clamp_min(1e-12)
        kl_top = (t_prob * (torch.log(t_prob.clamp_min(1e-12)) - log_q_top)).sum(dim=-1)
        kl_tail = torch.where(
            t_tail > 1e-9,
            t_tail * (torch.log(t_tail.clamp_min(1e-12)) - torch.log(q_tail)),
            torch.zeros_like(t_tail),
        )
        kl_tokens[b0:b1] = (kl_top + kl_tail).clamp_min(0.0).cpu()
        del logits, pred, log_q

    flat_kl = kl_tokens.reshape(-1)
    domain_kl = {
        dname: float(kl_tokens[list(idxs)].mean().item())
        for dname, idxs in domain_slices.items()
        if len(idxs) > 0
    }
    mean_nll = float(nll_per_seq.mean().item())
    router_flip_rates = {
        str(il): float(flip_hits[il] / max(flip_tot[il], 1))
        for il in monitor_router_layers
        if flip_tot[il] > 0
    }
    return {
        "overall_kl": float(flat_kl.mean().item()),
        "domain_kl": domain_kl,
        "p99_tail_kl": float(torch.quantile(flat_kl, 0.99).item()),
        "p999_tail_kl": float(torch.quantile(flat_kl, 0.999).item()),
        "top1_flip_rate": float(top1_flips / max(total_toks, 1)),
        "overall_nll": mean_nll,
        "overall_ppl": float(math.exp(mean_nll)),
        "live_router_top8_flip_rates": router_flip_rates,
    }


def _accumulate_router_discrepancy(
    D_acc: torch.Tensor,
    router_logits: torch.Tensor,
    top_k: int = 8,
    eps_margin: float = 0.25,
) -> None:
    """Accumulate symmetric PSD router-space discrepancy matrix `D_router [E, E]` from top-k vs runner-ups."""
    logits = router_logits.reshape(-1, router_logits.shape[-1]).float()  # [N, E]
    E = logits.shape[-1]
    k_plus = min(top_k + 2, E)
    vals, idxs = torch.topk(logits, k=k_plus, dim=-1)  # [N, k+2]
    if k_plus <= top_k:
        return
    # Pair every active expert a in 0..k-1 against runner-up b = rank k (9th place)
    b_idx = idxs[:, top_k]  # [N]
    b_val = vals[:, top_k]  # [N]
    probs = torch.softmax(logits, dim=-1)
    for slot in range(top_k):
        a_idx = idxs[:, slot]
        margin = (vals[:, slot] - b_val).clamp_min(0.0)
        p_a = probs.gather(-1, a_idx[:, None]).squeeze(-1)
        w = (p_a / (margin + eps_margin).square()).clamp(max=100.0)  # [N]
        # v = e_a - e_b => v v^T adds +w to (a,a) and (b,b), -w to (a,b) and (b,a)
        D_acc.view(-1).index_add_(0, a_idx * E + a_idx, w)
        D_acc.view(-1).index_add_(0, b_idx * E + b_idx, w)
        D_acc.view(-1).index_add_(0, a_idx * E + b_idx, -w)
        D_acc.view(-1).index_add_(0, b_idx * E + a_idx, -w)


@torch.no_grad()
def collect_c1_telemetry(
    engine: Qwen4ForwardEngine,
    cal_ids: torch.Tensor,
    cal_ple: Optional[torch.Tensor],
    holdout_ids: torch.Tensor,
    holdout_ple: Optional[torch.Tensor],
    canary_layers: Sequence[int],
    *,
    batch_size: int = 4,
    lookahead_max: int = 4,
    holdout_cache_seqs: int = 16,
) -> Dict[str, Any]:
    """Phase C1: 40L routing/weight telemetry + per-expert Cal & OOD Hessians + router discrepancy."""
    cfg = engine.cfg
    dev = engine.device
    E, d_m, d_ff = cfg.n_expert, cfg.d_model, cfg.d_ff_exp
    canary_set = sorted({int(il) for il in canary_layers if 0 <= int(il) < cfg.n_layer})

    # Determine router layers needed for lookahead 1..lookahead_max from every canary layer
    router_target_layers = sorted(
        {
            il + d
            for il in canary_set
            for d in range(1, lookahead_max + 1)
            if il + d < cfg.n_layer
        }
    )

    # Choose Hessian accumulation device automatically (keep on GPU on H200 to stay well under 48 GiB CPU RAM!)
    h_in_bytes_total = len(canary_set) * E * d_m * d_m * 4
    acc_dev = dev
    if dev.type == "cuda":
        free_b, _ = torch.cuda.mem_get_info(dev)
        if h_in_bytes_total > int(0.55 * free_b):
            acc_dev = torch.device("cpu")
            logger.info("[C1] Offloading H_in accumulators (%.2f GB) to CPU RAM", h_in_bytes_total / 1e9)

    counts_40l = torch.zeros((cfg.n_layer, E), dtype=torch.int64, device=dev)
    margin_sum_40l = torch.zeros((cfg.n_layer,), dtype=torch.float64, device=dev)
    margin_lt01_40l = torch.zeros((cfg.n_layer,), dtype=torch.int64, device=dev)
    tok_cnt_40l = torch.zeros((cfg.n_layer,), dtype=torch.int64, device=dev)

    H_in_cal = {il: torch.zeros((E, d_m, d_m), dtype=torch.float32, device=acc_dev) for il in canary_set}
    H_dn_cal = {il: torch.zeros((E, d_ff, d_ff), dtype=torch.float32, device=dev) for il in canary_set}
    N_cal = {il: torch.zeros((E,), dtype=torch.int64, device=dev) for il in canary_set}

    D_router = {j: torch.zeros((E, E), dtype=torch.float32, device=dev) for j in router_target_layers}
    gamma_eff_sum = {j: torch.zeros((d_m,), dtype=torch.float64, device=dev) for j in router_target_layers}
    gamma_eff_cnt = {j: 0 for j in router_target_layers}

    # --- Calibration pass across all 40 layers ---
    n_cal = int(cal_ids.shape[0])
    for b0 in range(0, n_cal, batch_size):
        b1 = min(n_cal, b0 + batch_size)
        toks = cal_ids[b0:b1]
        ple_b = cal_ple[b0:b1] if cal_ple is not None else None

        exp_hooks: Dict[int, Callable[[int, torch.Tensor, torch.Tensor], None]] = {}
        for il in canary_set:
            def _make_exp_cb(layer_id: int) -> Callable[[int, torch.Tensor, torch.Tensor], None]:
                def _cb(e: int, xe: torch.Tensor, he: torch.Tensor) -> None:
                    xf = xe.float()
                    hf = he.float()
                    N_cal[layer_id][e] += int(xf.shape[0])
                    H_dn_cal[layer_id][e].addmm_(hf.T, hf)
                    gin = xf.T @ xf
                    H_in_cal[layer_id][e].add_(gin.to(acc_dev))
                return _cb
            exp_hooks[il] = _make_exp_cb(il)

        l_hooks: Dict[int, Callable[[int, Dict[str, Any]], None]] = {}
        for il in range(cfg.n_layer):
            def _make_l_cb(layer_id: int) -> Callable[[int, Dict[str, Any]], None]:
                def _cb(_il: int, aux: Dict[str, Any]) -> None:
                    counts_40l[layer_id] += aux["counts"].to(torch.int64)
                    rlog = aux["router_logits"]  # [B, T, E]
                    k_p = min(cfg.top_k + 1, E)
                    if k_p > cfg.top_k:
                        tv = torch.topk(rlog, k=k_p, dim=-1).values
                        marg = (tv[..., cfg.top_k - 1] - tv[..., cfg.top_k]).clamp_min(0.0)
                        margin_sum_40l[layer_id] += marg.to(torch.float64).sum()
                        margin_lt01_40l[layer_id] += (marg < 0.1).to(torch.int64).sum()
                        tok_cnt_40l[layer_id] += int(marg.numel())
                    if layer_id in D_router:
                        _accumulate_router_discrepancy(D_router[layer_id], rlog, top_k=cfg.top_k)
                        eg = aux["ffn_eff_gain"]  # [B, T, hc, D]
                        if eg is not None:
                            # Mean over streams & tokens -> effective diagonal gain entering router
                            gamma_eff_sum[layer_id] += eg.mean(dim=2).to(torch.float64).sum(dim=(0, 1))
                            gamma_eff_cnt[layer_id] += int(eg.shape[0] * eg.shape[1])
                return _cb
            l_hooks[il] = _make_l_cb(il)

        engine.forward(toks, ple_b, return_logits=False, layer_hooks=l_hooks, expert_hooks=exp_hooks)

    gamma_eff = {
        j: (gamma_eff_sum[j] / max(gamma_eff_cnt[j], 1)).float()
        for j in router_target_layers
    }

    # --- Disjoint Holdout OOD Hessian + Cached Layer Inputs for Fast Single-Layer Ablation ---
    H_dn_ood = {il: torch.zeros((E, d_ff, d_ff), dtype=torch.float32, device=dev) for il in canary_set}
    N_ood = {il: torch.zeros((E,), dtype=torch.int64, device=dev) for il in canary_set}
    n_hold = int(holdout_ids.shape[0])
    n_cache = min(holdout_cache_seqs, n_hold)
    cached_ffn_in: Dict[int, List[torch.Tensor]] = {il: [] for il in canary_set}
    cached_ffn_out: Dict[int, List[torch.Tensor]] = {il: [] for il in canary_set}
    cached_res_pre: Dict[int, List[torch.Tensor]] = {il: [] for il in canary_set}
    cached_ffn_inj: Dict[int, List[torch.Tensor]] = {il: [] for il in canary_set}
    cached_next_top8: Dict[int, List[torch.Tensor]] = {il: [] for il in canary_set if il + 1 < cfg.n_layer}

    for b0 in range(0, n_hold, batch_size):
        b1 = min(n_hold, b0 + batch_size)
        toks = holdout_ids[b0:b1]
        ple_b = holdout_ple[b0:b1] if holdout_ple is not None else None
        want_cache = b0 < n_cache

        exp_hooks_o: Dict[int, Callable[[int, torch.Tensor, torch.Tensor], None]] = {}
        for il in canary_set:
            def _make_o_cb(layer_id: int) -> Callable[[int, torch.Tensor, torch.Tensor], None]:
                def _cb(e: int, _xe: torch.Tensor, he: torch.Tensor) -> None:
                    hf = he.float()
                    N_ood[layer_id][e] += int(hf.shape[0])
                    H_dn_ood[layer_id][e].addmm_(hf.T, hf)
                return _cb
            exp_hooks_o[il] = _make_o_cb(il)

        l_hooks_o: Dict[int, Callable[[int, Dict[str, Any]], None]] = {}
        if want_cache:
            for il in canary_set:
                def _make_c_cb(layer_id: int) -> Callable[[int, Dict[str, Any]], None]:
                    def _cb(_il: int, aux: Dict[str, Any]) -> None:
                        cached_ffn_in[layer_id].append(aux["ffn_in"].to(device="cpu", dtype=torch.bfloat16))
                        cached_ffn_out[layer_id].append(aux["ffn_out"].to(device="cpu", dtype=torch.bfloat16))
                        cached_res_pre[layer_id].append(
                            aux["res_hc_pre_ffn_combine"].to(device="cpu", dtype=torch.bfloat16)
                        )
                        cached_ffn_inj[layer_id].append(aux["ffn_inject"].to(device="cpu", dtype=torch.bfloat16))
                    return _cb
                l_hooks_o[il] = _make_c_cb(il)
                if il + 1 < cfg.n_layer:
                    def _make_n_cb(prev_id: int) -> Callable[[int, Dict[str, Any]], None]:
                        def _cb(_il: int, aux: Dict[str, Any]) -> None:
                            cached_next_top8[prev_id].append(aux["top_idx"].to(device="cpu", dtype=torch.int16))
                        return _cb
                    l_hooks_o[il + 1] = _make_n_cb(il)

        engine.forward(toks, ple_b, return_logits=False, layer_hooks=l_hooks_o or None, expert_hooks=exp_hooks_o)

    # Static 40-layer weight norm CV & routing summary
    wdown_cv_40l: Dict[str, float] = {}
    routing_summary_40l: Dict[str, Any] = {}
    counts_cpu = counts_40l.cpu().numpy()
    for il in range(cfg.n_layer):
        cn = engine.w.layers[il].ffn_down_exps.float().norm(dim=1)  # [E, d_ff]
        cv = (cn.std(dim=-1) / cn.mean(dim=-1).clamp_min(1e-12)).mean().item()
        wdown_cv_40l[str(il)] = float(cv)
        c_row = counts_cpu[il]
        nt = max(int(tok_cnt_40l[il].item()), 1)
        routing_summary_40l[str(il)] = {
            "min_Ne": int(c_row.min()),
            "p5_Ne": float(np.percentile(c_row, 5)),
            "median_Ne": float(np.median(c_row)),
            "max_Ne": int(c_row.max()),
            "n_cold_lt_128": int((c_row < 128).sum()),
            "n_cold_lt_256": int((c_row < 256).sum()),
            "n_dead_eq_0": int((c_row == 0).sum()),
            "mean_margin": float(margin_sum_40l[il].item() / nt),
            "frac_margin_lt_0p1": float(margin_lt01_40l[il].item() / nt),
        }

    return {
        "H_in_cal": H_in_cal,
        "H_dn_cal": H_dn_cal,
        "N_cal": N_cal,
        "H_dn_ood": H_dn_ood,
        "N_ood": N_ood,
        "D_router": D_router,
        "gamma_eff": gamma_eff,
        "cached_ffn_in": {il: torch.cat(v, dim=0) for il, v in cached_ffn_in.items() if v},
        "cached_ffn_out": {il: torch.cat(v, dim=0) for il, v in cached_ffn_out.items() if v},
        "cached_res_pre": {il: torch.cat(v, dim=0) for il, v in cached_res_pre.items() if v},
        "cached_ffn_inj": {il: torch.cat(v, dim=0) for il, v in cached_ffn_inj.items() if v},
        "cached_next_top8": {il: torch.cat(v, dim=0) for il, v in cached_next_top8.items() if v},
        "n_swiglu_seqs": int(n_cache),
        "n_wdown_ood_seqs": int(n_hold),
        "wdown_cv_40l": wdown_cv_40l,
        "routing_summary_40l": routing_summary_40l,
    }


def measure_k3_hc_jacobian_capture(
    engine: Qwen4ForwardEngine,
    probe_ids: torch.Tensor,
    probe_ple: Optional[torch.Tensor],
    canary_layers: Sequence[int],
    gamma_effs: Mapping[int, torch.Tensor],
    *,
    n_vjp: int = 16,
    max_seq_len: int = 128,
    n_probe_pos: int = 8,
    seed: int = 26,
) -> Dict[str, Any]:
    """K3 Real Autograd Jacobian Capture through `hc_combine -> hc_mix + DeltaNet/QSA -> router_logits`.

    Computes exact PyTorch autograd VJPs (zero approximation!) at sampled positions on every canary
    layer `il` (`il + 1 < n_layer`) and projects them onto the static-256 router subspace
    `colspace(diag(gamma_eff[il+1]) @ W_R[il+1]^T)`.
    """
    cfg = engine.cfg
    dev = engine.device
    gen = torch.Generator(device=dev).manual_seed(seed)

    toks = probe_ids[: min(2, probe_ids.shape[0]), : min(max_seq_len, probe_ids.shape[1])].to(dev)
    ple_p = (
        probe_ple[: toks.shape[0], : toks.shape[1]].to(device=dev, dtype=torch.bfloat16)
        if probe_ple is not None
        else None
    )
    B, T = toks.shape
    pos_idx = torch.linspace(max(0, T // 4), T - 1, steps=min(n_probe_pos, T), device=dev).long().unique()

    canary_valid = sorted({int(il) for il in canary_layers if 0 <= int(il) < cfg.n_layer - 1})
    saved_inputs: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        hooks: Dict[int, Callable[[int, Dict[str, Any]], None]] = {}
        for il in canary_valid:
            def _make_h(lid: int) -> Callable[[int, Dict[str, Any]], None]:
                def _cb(_i: int, aux: Dict[str, Any]) -> None:
                    saved_inputs[lid] = (
                        aux["res_hc_pre_ffn_combine"].detach().clone(),
                        aux["ffn_out"].detach().clone(),
                        aux["ffn_inject"].detach().clone(),
                    )
                return _cb
            hooks[il] = _make_h(il)
        engine.forward(toks, ple_p, return_logits=False, layer_hooks=hooks)

    per_layer: Dict[str, Any] = {}
    mixer_caps: List[float] = []
    hc_only_caps: List[float] = []

    for il in canary_valid:
        nxt = il + 1
        res_pre, ffn_out0, ffn_inj = saved_inputs[il]
        next_layer = engine.w.layers[nxt]
        W_r = next_layer.ffn_gate_inp.float()  # [E, D]
        gam = gamma_effs.get(nxt, next_layer.hc_ffn_norm.float().mean(dim=0)).to(dev).float()
        gam = gam / gam.square().mean().sqrt().clamp_min(1e-8)

        # Orthonormal static-256 basis U_256 = orth(diag(gam) @ W_r^T)
        M_static = (W_r * gam[None, :]).T  # [D, E]
        U_256, _ = torch.linalg.qr(M_static, mode="reduced")  # [D, min(D, E)]

        # Measure real D_hc CV^2 on next layer's hc_ffn_mix evaluated at true `res_post` (after PLE + DeltaNet/QSA)
        with torch.no_grad():
            res_after_ffn = engine.hc_combine(res_pre, ffn_out0, ffn_inj)
            if nxt in cfg.ple_layers and next_layer.ple_key is not None and ple_p is not None:
                res_after_ffn = engine.forward_ple(res_after_ffn, ple_p, next_layer)
            c_a0, inj_a0, _ = engine.hc_mix(
                res_after_ffn,
                next_layer.hc_attn_norm,
                w_down_inject=next_layer.hc_attn_down_inject,
                w_down=next_layer.hc_attn_down,
                w_up=next_layer.hc_attn_up,
                w_inject=next_layer.hc_attn_inject,
            )
            assert inj_a0 is not None
            a_out0 = (
                engine.forward_linear_attn(c_a0, next_layer)
                if next_layer.is_recr
                else engine.forward_full_attn(c_a0, next_layer)
            )
            res_post0 = engine.hc_combine(res_after_ffn, a_out0, inj_a0)
            _, _, eff_g = engine.hc_mix(
                res_post0,
                next_layer.hc_ffn_norm,
                w_down_inject=next_layer.hc_ffn_down_inject,
                w_down=next_layer.hc_ffn_down,
                w_up=next_layer.hc_ffn_up,
                w_inject=next_layer.hc_ffn_inject,
                return_effective_gain=True,
            )
            assert eff_g is not None
            d_hc = (2.0 * torch.sigmoid(ffn_inj.float())).unsqueeze(-1) * eff_g  # [B, T, hc, D]
            d_hc_sum = d_hc.mean(dim=2)  # [B, T, D]
            cv_sq = float((d_hc_sum.var(dim=(0, 1)) / d_hc_sum.mean(dim=(0, 1)).square().clamp_min(1e-12)).mean().item())

        # Exact autograd path 1: HC-only (skipping DeltaNet/QSA residual branch)
        # Exact autograd path 2: Full HC + real DeltaNet / QSA mixer
        def _probe_path(include_mixer: bool) -> Tuple[float, float]:
            y_var = ffn_out0.float().detach().requires_grad_(True)
            res_next = engine.hc_combine(res_pre.float(), y_var, ffn_inj.float())
            if nxt in cfg.ple_layers and next_layer.ple_key is not None and ple_p is not None:
                res_next = engine.forward_ple(res_next, ple_p, next_layer)
            if include_mixer:
                c_a, inj_a, _ = engine.hc_mix(
                    res_next,
                    next_layer.hc_attn_norm,
                    w_down_inject=next_layer.hc_attn_down_inject,
                    w_down=next_layer.hc_attn_down,
                    w_up=next_layer.hc_attn_up,
                    w_inject=next_layer.hc_attn_inject,
                )
                assert inj_a is not None
                a_out = (
                    engine.forward_linear_attn(c_a, next_layer)
                    if next_layer.is_recr
                    else engine.forward_full_attn(c_a, next_layer)
                )
                res_post = engine.hc_combine(res_next, a_out, inj_a)
            else:
                res_post = res_next

            c_f, _, _ = engine.hc_mix(
                res_post,
                next_layer.hc_ffn_norm,
                w_down_inject=next_layer.hc_ffn_down_inject,
                w_down=next_layer.hc_ffn_down,
                w_up=next_layer.hc_ffn_up,
                w_inject=next_layer.hc_ffn_inject,
            )
            r_logits = F.linear(c_f.float(), W_r)  # [B, T, E]

            same_proj_e = 0.0
            same_tot_e = 0.0
            full_proj_e = 0.0
            full_tot_e = 0.0
            V_rand = torch.randn((n_vjp, cfg.n_expert), device=dev, generator=gen)
            V_rand = V_rand / V_rand.norm(dim=-1, keepdim=True).clamp_min(1e-12)

            # Evaluate independent scalar probes across sampled (b, t) & VJP directions
            probes_per_dir = max(1, len(pos_idx))
            for k_i in range(n_vjp):
                t_sel = int(pos_idx[k_i % probes_per_dir].item())
                b_sel = k_i % B
                scalar = (r_logits[b_sel, t_sel] * V_rand[k_i]).sum()
                grad_y = torch.autograd.grad(scalar, y_var, retain_graph=(k_i + 1 < n_vjp))[0]  # [B, T, D]
                g_same = grad_y[b_sel, t_sel]  # [D]
                p_same = U_256.T @ g_same
                same_proj_e += float(p_same.square().sum().item())
                same_tot_e += float(g_same.square().sum().item())

                g_causal = grad_y[b_sel, : t_sel + 1]  # [t+1, D]
                p_causal = g_causal @ U_256
                full_proj_e += float(p_causal.square().sum().item())
                full_tot_e += float(g_causal.square().sum().item())

            return (
                float(same_proj_e / max(same_tot_e, 1e-18)),
                float(full_proj_e / max(full_tot_e, 1e-18)),
            )

        with torch.enable_grad():
            hc_same, _ = _probe_path(include_mixer=False)
            mix_same, mix_causal = _probe_path(include_mixer=True)

        hc_only_caps.append(hc_same)
        mixer_caps.append(mix_same)
        per_layer[str(il)] = {
            "next_layer": nxt,
            "next_mixer": "deltanet" if next_layer.is_recr else "qsa",
            "hc_only_static256_capture": hc_same,
            "hc_plus_mixer_same_token_capture": mix_same,
            "hc_plus_mixer_full_causal_capture": mix_causal,
            "D_hc_cv_sq": cv_sq,
        }

    mean_mix = float(np.mean(mixer_caps)) if mixer_caps else 0.0
    mean_hc = float(np.mean(hc_only_caps)) if hc_only_caps else 0.0
    return {
        "mean_hc_only_static256_capture": mean_hc,
        "mean_hc_plus_mixer_static256_capture": mean_mix,
        "min_hc_plus_mixer_static256_capture": float(min(mixer_caps)) if mixer_caps else 0.0,
        "K3_PASS": bool(mean_mix >= 0.75),
        "per_layer": per_layer,
    }


@torch.no_grad()
def eval_layer_ood_swiglu_mse(
    engine: Qwen4ForwardEngine,
    il: int,
    ffn_in_hold: torch.Tensor,
    ffn_out_bf16_hold: torch.Tensor,
    Q_gate: torch.Tensor,
    Q_up: torch.Tensor,
    Q_down: torch.Tensor,
    W_down_eff: torch.Tensor,
    H_dn_ood_eff: torch.Tensor,
    N_cal: torch.Tensor,
    N_ood: torch.Tensor,
    *,
    batch_size: int = 4,
    cold_threshold: int = 256,
    n_wdown_ood_seqs: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate exact end-to-end SwiGLU OOD MSE + per-expert warm/cold `W_down` OOD MSE."""
    dev = engine.device
    err_sq = 0.0
    ref_sq = 0.0
    N = int(ffn_in_hold.shape[0])
    layer = engine.w.layers[il]
    with engine.patch_experts({il: {"ffn_gate_exps": Q_gate, "ffn_up_exps": Q_up, "ffn_down_exps": Q_down}}):
        for b0 in range(0, N, batch_size):
            b1 = min(N, b0 + batch_size)
            xin = ffn_in_hold[b0:b1].to(device=dev, dtype=torch.bfloat16)
            y_ref = ffn_out_bf16_hold[b0:b1].to(device=dev, dtype=torch.float32)
            y_q, _ = engine.forward_moe_ffn(xin, layer, return_router_info=False)
            diff = y_q.float() - y_ref
            err_sq += float(diff.square().sum().item())
            ref_sq += float(y_ref.square().sum().item())

    # Exact quadratic W_down OOD MSE per expert for cold-expert guard
    Err_d = Q_down.to(device=dev, dtype=torch.float32) - W_down_eff.to(device=dev, dtype=torch.float32)
    Hd_o = H_dn_ood_eff.to(device=dev, dtype=torch.float32)
    W_o = W_down_eff.to(device=dev, dtype=torch.float32)
    err_e = (torch.bmm(Err_d, Hd_o).to(torch.float64) * Err_d.to(torch.float64)).sum(dim=(1, 2))
    ref_e = (torch.bmm(W_o, Hd_o).to(torch.float64) * W_o.to(torch.float64)).sum(dim=(1, 2))

    n_cal_f = N_cal.to(device=dev)
    n_ood_f = N_ood.to(device=dev)
    has_ood = n_ood_f > 0
    cold_mask = (n_cal_f < cold_threshold) & has_ood
    if not bool(cold_mask.any().item()):
        # Fall back to bottom-25% calibration count among experts seen in OOD
        q25 = torch.quantile(n_cal_f.float(), 0.25)
        cold_mask = (n_cal_f.float() <= q25) & has_ood

    cold_rel = float(err_e[cold_mask].sum().item() / max(ref_e[cold_mask].sum().item(), 1e-18)) if bool(cold_mask.any().item()) else 0.0
    all_wdown_rel = float(err_e[has_ood].sum().item() / max(ref_e[has_ood].sum().item(), 1e-18)) if bool(has_ood.any().item()) else 0.0

    return {
        "swiglu_ood_rel_mse": float(err_sq / max(ref_sq, 1e-18)),
        "wdown_ood_rel_mse": all_wdown_rel,
        "cold_expert_ood_rel_mse": cold_rel,
        "n_cold_experts_eval": int(cold_mask.sum().item()),
        "n_swiglu_seqs": int(N),
        "n_wdown_ood_seqs": int(n_wdown_ood_seqs) if n_wdown_ood_seqs is not None else int(N),
    }


@torch.no_grad()
def eval_single_layer_router_flip(
    engine: Qwen4ForwardEngine,
    il: int,
    ffn_in_hold: torch.Tensor,
    res_pre_hold: torch.Tensor,
    ffn_inj_hold: torch.Tensor,
    ref_next_top8: torch.Tensor,
    Q_gate: torch.Tensor,
    Q_up: torch.Tensor,
    Q_down: torch.Tensor,
    *,
    ple_hold: Optional[torch.Tensor] = None,
    batch_size: int = 4,
) -> float:
    """Exact single-layer-patched Top-8 router flip rate at layer `il + 1` on cached holdout states."""
    if il + 1 >= engine.cfg.n_layer:
        return 0.0
    dev = engine.device
    nxt = il + 1
    layer = engine.w.layers[il]
    next_layer = engine.w.layers[nxt]
    N = int(ffn_in_hold.shape[0])
    flips = 0
    total = 0

    with engine.patch_experts({il: {"ffn_gate_exps": Q_gate, "ffn_up_exps": Q_up, "ffn_down_exps": Q_down}}):
        for b0 in range(0, N, batch_size):
            b1 = min(N, b0 + batch_size)
            xin = ffn_in_hold[b0:b1].to(device=dev, dtype=torch.bfloat16)
            rpre = res_pre_hold[b0:b1].to(device=dev, dtype=torch.bfloat16)
            inj = ffn_inj_hold[b0:b1].to(device=dev, dtype=torch.bfloat16)
            y_q, _ = engine.forward_moe_ffn(xin, layer, return_router_info=False)
            res_next = engine.hc_combine(rpre, y_q, inj)

            if nxt in engine.cfg.ple_layers and next_layer.ple_key is not None and ple_hold is not None:
                res_next = engine.forward_ple(res_next, ple_hold[b0:b1].to(dev, torch.bfloat16), next_layer)
            c_a, inj_a, _ = engine.hc_mix(
                res_next,
                next_layer.hc_attn_norm,
                w_down_inject=next_layer.hc_attn_down_inject,
                w_down=next_layer.hc_attn_down,
                w_up=next_layer.hc_attn_up,
                w_inject=next_layer.hc_attn_inject,
            )
            assert inj_a is not None
            a_out = (
                engine.forward_linear_attn(c_a, next_layer)
                if next_layer.is_recr
                else engine.forward_full_attn(c_a, next_layer)
            )
            res_post = engine.hc_combine(res_next, a_out, inj_a)
            c_f, _, _ = engine.hc_mix(
                res_post,
                next_layer.hc_ffn_norm,
                w_down_inject=next_layer.hc_ffn_down_inject,
                w_down=next_layer.hc_ffn_down,
                w_up=next_layer.hc_ffn_up,
                w_inject=next_layer.hc_ffn_inject,
            )
            rlog = F.linear(c_f.float(), next_layer.ffn_gate_inp.float())
            q_top = torch.topk(rlog, k=engine.cfg.top_k, dim=-1).indices.to(dtype=torch.int16, device="cpu")
            r_top = ref_next_top8[b0:b1]
            matches = (q_top.unsqueeze(-1) == r_top.unsqueeze(-2)).any(dim=-1)
            any_flip = (~matches).any(dim=-1)
            flips += int(any_flip.sum().item())
            total += int(any_flip.numel())

    return float(flips / max(total, 1))


# ---------------------------------------------------------------------------
# 5. End-to-End E26 Phase-1 Canary Runner & CLI
# ---------------------------------------------------------------------------

def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _peak_vram_gib(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))
    return 0.0


def run_e26_canary(
    *,
    bf16_shards: Sequence[Union[str, Path]],
    cal_pt: Union[str, Path],
    out_dir: Optional[Union[str, Path]] = None,
    out_json: Optional[Union[str, Path]] = None,
    ple_q8_gguf: Optional[Union[str, Path]] = None,
    unsloth_iq2xxs_shard1: Optional[Union[str, Path]] = None,
    imatrix_path: Optional[Union[str, Path]] = None,
    canary_layers: Sequence[int] = DEFAULT_CANARY_LAYERS,
    deadline_ts: Optional[float] = None,
    batch_size: int = 4,
    eval_batch_size: int = 4,
    cdq_passes: int = 1,
    lambdas: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
    lookahead_depths: Sequence[int] = (1, 4),
    lambdas_by_depth: Optional[Mapping[int, Sequence[float]]] = None,
    holdout_count: int = 80,
    llama_parity_ppl: Optional[float] = None,
    seed: int = 202626,
    device: Optional[torch.device] = None,
    engine_override: Optional[Qwen4ForwardEngine] = None,
    ple_table_mem: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Run complete E26 Phase-1 Fail-Fast Canary (C0 -> C1 -> C2 -> K4) with deadline guard & atomic receipts."""
    t_start = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) & 0xFFFFFFFF)
    if out_json is not None:
        receipt_path = Path(out_json)
        out_path = receipt_path.parent
    else:
        assert out_dir is not None, "Either out_dir or out_json must be provided"
        out_path = Path(out_dir)
        receipt_path = out_path / "e26_canary_summary.json"
    out_path.mkdir(parents=True, exist_ok=True)
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    def _deadline_hit(margin_s: float = 30.0) -> bool:
        return deadline_ts is not None and (time.time() + margin_s) >= float(deadline_ts)

    if lambdas_by_depth is not None:
        depth_lambdas: Dict[int, Tuple[float, ...]] = {
            int(m): tuple(float(v) for v in ls) for m, ls in lambdas_by_depth.items()
        }
    elif tuple(int(m) for m in lookahead_depths) == (1, 4) and tuple(float(v) for v in lambdas) == (0.5, 1.0, 2.0, 4.0):
        # Fast pre-committed E26 sweep schedule: 6 unique configs on layers 0..4, 4 unique on blk.38 = 34 sweeps
        depth_lambdas = {1: (1.0, 2.0), 4: (0.5, 1.0, 2.0, 4.0)}
    else:
        depth_lambdas = {int(m): tuple(float(v) for v in lambdas) for m in lookahead_depths}

    summary: Dict[str, Any] = {
        "experiment": "E26_phase1_canary",
        "status": "RUNNING",
        "device": str(dev),
        "seed": int(seed),
        "imatrix_path": str(imatrix_path) if imatrix_path is not None else None,
        "canary_layers": [int(x) for x in canary_layers],
        "lambdas": [float(x) for x in lambdas],
        "lookahead_depths": [int(x) for x in lookahead_depths],
        "depth_lambdas": {str(m): list(ls) for m, ls in depth_lambdas.items()},
        "batch_size": int(batch_size),
        "eval_batch_size": int(eval_batch_size),
        "deadline_hit": False,
        "timings_s": {},
        "kill_gates": {
            "K1_PASS": None,
            "K1_PASS_vs_arm0_unsloth": None,
            "K1_PASS_vs_arm1_diag": None,
            "K2_PASS": None,
            "K3_PASS": None,
            "K4_PASS": None,
            "PHASE2_GO": None,
        },
    }

    # --- Load dataset & model ---
    ds = load_canary_dataset(cal_pt, holdout_count=holdout_count)
    cal_ids: torch.Tensor = ds["cal_ids"]
    holdout_ids: torch.Tensor = ds["holdout_ids"]
    domain_slices: Dict[str, List[int]] = ds["domain_slices"]
    summary["dataset"] = {
        "cal_shape": list(cal_ids.shape),
        "holdout_shape": list(holdout_ids.shape),
        "domains": {k: len(v) for k, v in domain_slices.items()},
        "zero_overlap_verified": ds["overlap_count"] == 0,
    }

    loader: Optional[Qwen4MultiShardGGUF] = None
    if engine_override is not None:
        engine = engine_override
        cfg = engine.cfg
        all_ids = torch.cat([cal_ids, holdout_ids], dim=0)
        all_ple = pregather_ple_q8(all_ids, None, cfg, ple_table_mem=ple_table_mem)
    else:
        t_ld = time.perf_counter()
        loader = Qwen4MultiShardGGUF(bf16_shards, ple_q8_gguf=ple_q8_gguf, unsloth_iq2xxs_shard1=unsloth_iq2xxs_shard1)
        cfg = loader.cfg
        weights = loader.load_model_weights(dev)
        engine = Qwen4ForwardEngine(weights, device=dev)
        summary["timings_s"]["load_weights"] = time.perf_counter() - t_ld

        t_ple = time.perf_counter()
        all_ids = torch.cat([cal_ids, holdout_ids], dim=0)
        all_ple = loader.pregather_ple(all_ids, dequant_device=dev)
        summary["timings_s"]["pregather_ple"] = time.perf_counter() - t_ple

    summary["model_config"] = {
        "arch": cfg.arch,
        "n_layer": int(cfg.n_layer),
        "n_layer_all": int(cfg.n_layer_all),
        "n_layer_nextn": int(cfg.n_layer_nextn),
        "indexer_top_k": int(cfg.indexer_top_k),
    }

    cal_ple = all_ple[: cal_ids.shape[0]] if all_ple is not None else None
    holdout_ple = all_ple[cal_ids.shape[0] :] if all_ple is not None else None
    valid_canary = [int(il) for il in canary_layers if 0 <= int(il) < cfg.n_layer]
    summary["canary_layers"] = valid_canary

    # --- Phase C0: BF16 PPL Sanity Check & Teacher Targets ---
    t_c0 = time.perf_counter()
    monitor_router_layers = sorted({il + 1 for il in valid_canary if il + 1 < cfg.n_layer})
    teacher = collect_teacher_targets(
        engine,
        holdout_ids,
        holdout_ple,
        domain_slices,
        top_k=128,
        batch_size=eval_batch_size,
        capture_router_layers=monitor_router_layers,
    )
    c0_info: Dict[str, Any] = {
        "bf16_overall_ppl": teacher["overall_ppl"],
        "bf16_overall_nll": teacher["overall_nll"],
        "bf16_domain_ppl": teacher["domain_ppl"],
        "peak_vram_gib": _peak_vram_gib(dev),
    }
    if llama_parity_ppl is not None:
        c0_info["llama_parity_ppl"] = float(llama_parity_ppl)
        c0_info["ppl_abs_diff"] = abs(float(teacher["overall_ppl"]) - float(llama_parity_ppl))
        c0_info["ppl_rel_diff"] = abs(float(teacher["overall_ppl"]) - float(llama_parity_ppl)) / max(
            float(llama_parity_ppl), 1e-6
        )
    summary["C0"] = c0_info
    summary["timings_s"]["C0"] = time.perf_counter() - t_c0
    _write_json_atomic(receipt_path, summary)
    if _deadline_hit():
        summary["deadline_hit"] = True
        summary["status"] = "DEADLINE_AFTER_C0"
        _write_json_atomic(receipt_path, summary)
        return summary

    # --- Phase C1: 40L Telemetry + K3 Autograd Jacobian ---
    t_c1 = time.perf_counter()
    lookahead_max = max(depth_lambdas.keys()) if depth_lambdas else 1
    tel = collect_c1_telemetry(
        engine,
        cal_ids,
        cal_ple,
        holdout_ids,
        holdout_ple,
        valid_canary,
        batch_size=batch_size,
        lookahead_max=lookahead_max,
    )
    n_swiglu_seqs = int(tel["n_swiglu_seqs"])
    n_wdown_ood_seqs = int(tel["n_wdown_ood_seqs"])
    k3_res = measure_k3_hc_jacobian_capture(
        engine,
        holdout_ids,
        holdout_ple,
        valid_canary,
        tel["gamma_eff"],
    )
    summary["C1"] = {
        "n_swiglu_seqs": n_swiglu_seqs,
        "n_wdown_ood_seqs": n_wdown_ood_seqs,
        "wdown_cv_40l": tel["wdown_cv_40l"],
        "routing_summary_40l": tel["routing_summary_40l"],
        "K3_jacobian_capture": k3_res,
        "peak_vram_gib": _peak_vram_gib(dev),
    }
    summary["kill_gates"]["K3_PASS"] = bool(k3_res["K3_PASS"])
    summary["timings_s"]["C1"] = time.perf_counter() - t_c1
    _write_json_atomic(receipt_path, summary)
    if _deadline_hit():
        summary["deadline_hit"] = True
        summary["status"] = "DEADLINE_AFTER_C1"
        _write_json_atomic(receipt_path, summary)
        return summary

    # --- Phase C2: 6-Layer Live-Patched Micro-Ablation (Packed CPU Patches + 180s K4 Reserve) ---
    t_c2 = time.perf_counter()
    unsloth_disk_layers: List[int] = []
    unsloth_patches: Dict[int, Dict[str, Union[torch.Tensor, PackedExpertPatch]]] = {}
    diag_patches: Dict[int, Dict[str, PackedExpertPatch]] = {}
    core_patches: Dict[int, Dict[str, PackedExpertPatch]] = {}
    rc_patches_by_cfg: Dict[str, Dict[int, Dict[str, PackedExpertPatch]]] = {}
    layer_reports: Dict[str, Any] = {}

    k1_ratios_arm0: List[float] = []
    k1_ratios_arm1: List[float] = []
    cold_reg_arm0_cnt = 0
    cold_reg_arm1_cnt = 0
    best_cfg_votes: Dict[str, List[float]] = {}
    rc_layer_flip_cuts: Dict[str, Dict[int, float]] = {}

    K4_RESERVE_S = 180.0

    for il in valid_canary:
        if _deadline_hit(margin_s=K4_RESERVE_S):
            logger.warning("[C2] Deadline within %.0fs K4 reserve before blk.%d; moving to K4 eval", K4_RESERVE_S, il)
            summary["deadline_hit"] = True
            break
        t_ly = time.perf_counter()
        layer = engine.w.layers[il]
        W_g0 = layer.ffn_gate_exps.float()
        W_u0 = layer.ffn_up_exps.float()
        W_d0 = layer.ffn_down_exps.float()
        H_in_cal_e = tel["H_in_cal"].pop(il).to(dev)
        H_dn_cal_e = tel["H_dn_cal"].pop(il).to(dev)
        N_cal_e = tel["N_cal"].pop(il).to(dev)
        H_dn_ood_e = tel["H_dn_ood"].pop(il).to(dev)
        N_ood_e = tel["N_ood"].pop(il).to(dev)

        # Save compact diagonals BEFORE in-place EB shrinkage (`2.5 MB` vs `4.29 GB`!)
        h_in_diag = H_in_cal_e.diagonal(dim1=-2, dim2=-1).float().clamp_min(1e-6).clone()
        h_dn_diag = H_dn_cal_e.diagonal(dim1=-2, dim2=-1).float().clamp_min(1e-6).clone()

        ffn_in_h = tel["cached_ffn_in"].pop(il)
        ffn_out_h = tel["cached_ffn_out"].pop(il)
        res_pre_h = tel["cached_res_pre"].pop(il)
        ffn_inj_h = tel["cached_ffn_inj"].pop(il)
        ref_top8_h = tel["cached_next_top8"].pop(il, None)
        ple_h_slice = holdout_ple[: ffn_in_h.shape[0]] if holdout_ple is not None else None

        # --- Arm 0: Shipped Unsloth UD-IQ2_XXS (when shard present) ---
        un_l = loader.load_unsloth_expert_layer(il, device=dev) if loader is not None else None
        if un_l is not None:
            q_g = int(un_l["qtype_gate"])
            q_u = int(un_l["qtype_up"])
            q_d = int(un_l["qtype_down"])
            m_arm0 = eval_layer_ood_swiglu_mse(
                engine, il, ffn_in_h, ffn_out_h,
                un_l["ffn_gate_exps"], un_l["ffn_up_exps"], un_l["ffn_down_exps"],
                W_d0, H_dn_ood_e, N_cal_e, N_ood_e,
                batch_size=batch_size, n_wdown_ood_seqs=n_wdown_ood_seqs,
            )
            flip_arm0 = (
                eval_single_layer_router_flip(
                    engine, il, ffn_in_h, res_pre_h, ffn_inj_h, ref_top8_h,
                    un_l["ffn_gate_exps"], un_l["ffn_up_exps"], un_l["ffn_down_exps"],
                    ple_hold=ple_h_slice, batch_size=batch_size,
                )
                if ref_top8_h is not None
                else 0.0
            )
            unsloth_disk_layers.append(il)
            arm0_source = "unsloth_shipped"
            del un_l
        else:
            q_g = q_u = q_d = TYPE_IQ2_XXS
            m_arm0 = {}
            flip_arm0 = 0.0
            arm0_source = "absent_mirrored_from_arm1_diag"

        qg_eff = _normalize_supported_qtype(q_g)
        qu_eff = _normalize_supported_qtype(q_u)
        qd_eff = _normalize_supported_qtype(q_d)

        # --- Arm 1: ALWAYS run in-corpus analytic-diagonal imatrix control (`e26_cal_v1.pt`, ZERO Cholesky!) ---
        arm1 = quantize_diag_imatrix_baseline(
            W_g0, W_u0, W_d0, h_in_diag, h_dn_diag, qg_eff, qu_eff, qd_eff, return_packed=True
        )
        m_arm1 = eval_layer_ood_swiglu_mse(
            engine, il, ffn_in_h, ffn_out_h, arm1["Q_gate"], arm1["Q_up"], arm1["Q_down"],
            W_d0, H_dn_ood_e, N_cal_e, N_ood_e,
            batch_size=batch_size, n_wdown_ood_seqs=n_wdown_ood_seqs,
        )
        flip_arm1 = (
            eval_single_layer_router_flip(
                engine, il, ffn_in_h, res_pre_h, ffn_inj_h, ref_top8_h,
                arm1["Q_gate"], arm1["Q_up"], arm1["Q_down"],
                ple_hold=ple_h_slice, batch_size=batch_size,
            )
            if ref_top8_h is not None
            else 0.0
        )
        diag_patches[il] = {
            "ffn_gate_exps": PackedExpertPatch(arm1["raw_gate"], qg_eff, tuple(W_g0.shape)),
            "ffn_up_exps": PackedExpertPatch(arm1["raw_up"], qu_eff, tuple(W_u0.shape)),
            "ffn_down_exps": PackedExpertPatch(arm1["raw_down"], qd_eff, tuple(W_d0.shape)),
        }
        if arm0_source != "unsloth_shipped":
            m_arm0 = dict(m_arm1)
            flip_arm0 = flip_arm1
            unsloth_patches[il] = diag_patches[il]
        del arm1, h_in_diag, h_dn_diag

        # --- EB-MoE shrunk Hessians (in-place -> +0.0 GB VRAM overhead!) ---
        H_in_eb = eb_shrink_expert_hessians(H_in_cal_e, N_cal_e, tau=256.0, lw_eta=0.28, damp_frac=0.01, inplace=True)
        del H_in_cal_e
        H_dn_eb = eb_shrink_expert_hessians(H_dn_cal_e, N_cal_e, tau=256.0, lw_eta=0.28, damp_frac=0.01, inplace=True)
        del H_dn_cal_e

        # Precompute D^+_512 gauge BEFORE gate/up quantize so gate, up, up_d512 share ONE H_in_eb Cholesky!
        s_e = compute_swiglu_d512_gauge(W_d0, H_dn_eb.diagonal(dim1=-2, dim2=-1))
        W_u_d512, W_d_d512, H_dn_d512 = apply_swiglu_d512_gauge(W_u0, W_d0, H_dn_eb, s_e)

        res_gu = _quantize_expert_banks_shared_h(
            [(W_g0, qg_eff, True), (W_u0, qu_eff, False), (W_u_d512, qu_eff, True)],
            H_in_eb,
            cdq_passes=cdq_passes,
            damp_frac=1e-4,
            subblock_ldlq=True,
        )
        del H_in_eb  # Immediately reclaim 4.29 GB VRAM BEFORE Arm 2/3/4/5!
        Q_gate_shared, raw_gate_shared = res_gu[0]
        Q_up_arm2, _ = res_gu[1]
        Q_up_arm3, raw_up_arm3 = res_gu[2]
        assert raw_gate_shared is not None and raw_up_arm3 is not None
        del res_gu

        # --- Arm 2: EB-MoE Batched Schur-LDLQ + Block-Newton CDQ ---
        Q_down_arm2, _ = quantize_expert_bank_batched_ggml(
            W_d0, H_dn_eb, qd_eff, cdq_passes=cdq_passes, damp_frac=1e-4, subblock_ldlq=True, return_packed=False
        )
        m_arm2 = eval_layer_ood_swiglu_mse(
            engine, il, ffn_in_h, ffn_out_h, Q_gate_shared, Q_up_arm2, Q_down_arm2,
            W_d0, H_dn_ood_e, N_cal_e, N_ood_e,
            batch_size=batch_size, n_wdown_ood_seqs=n_wdown_ood_seqs,
        )
        del Q_up_arm2, Q_down_arm2, H_dn_eb

        # --- Arm 3: + Per-Expert SwiGLU D^+_512 Gauge (reuses Q_gate_shared & Q_up_arm3!) ---
        Q_down_arm3, _ = quantize_expert_bank_batched_ggml(
            W_d_d512, H_dn_d512, qd_eff, cdq_passes=cdq_passes, damp_frac=1e-4, subblock_ldlq=True, return_packed=False
        )
        _, _, H_ood_arm3 = apply_swiglu_d512_gauge(W_u0, W_d0, H_dn_ood_e, s_e)
        m_arm3 = eval_layer_ood_swiglu_mse(
            engine, il, ffn_in_h, ffn_out_h, Q_gate_shared, Q_up_arm3, Q_down_arm3,
            W_d_d512, H_ood_arm3, N_cal_e, N_ood_e,
            batch_size=batch_size, n_wdown_ood_seqs=n_wdown_ood_seqs,
        )
        del Q_down_arm3

        # --- Arm 4: + Zero-Sample T23e(4) WNormSort S_512 (ZERO gate/up quantize: exact row perm!) ---
        perm_s = compute_wnormsort_perm(W_d_d512)
        e_arange = torch.arange(cfg.n_expert, device=dev)[:, None]
        arm4_Qg = Q_gate_shared[e_arange, perm_s, :].contiguous()
        arm4_Qu = Q_up_arm3[e_arange, perm_s, :].contiguous()

        e_np = np.arange(cfg.n_expert)[:, None]
        perm_np = perm_s.cpu().numpy()
        n_blk_in = cfg.d_model // 256
        _, bbytes_g = BLOCK_SPECS_ALL[qg_eff]
        _, bbytes_u = BLOCK_SPECS_ALL[qu_eff]
        raw_g_perm = np.ascontiguousarray(
            raw_gate_shared.reshape(cfg.n_expert, cfg.d_ff_exp, n_blk_in, bbytes_g)[e_np, perm_np]
        ).reshape(-1)
        raw_u_perm = np.ascontiguousarray(
            raw_up_arm3.reshape(cfg.n_expert, cfg.d_ff_exp, n_blk_in, bbytes_u)[e_np, perm_np]
        ).reshape(-1)
        del Q_gate_shared, Q_up_arm3, raw_gate_shared, raw_up_arm3

        _, _, arm4_Wd_eff, arm4_Hd_eb = apply_wnormsort_perm(W_g0, W_u_d512, W_d_d512, H_dn_d512, perm_s)
        _, _, _, H_ood_arm4 = apply_wnormsort_perm(W_g0, W_u_d512, W_d_d512, H_ood_arm3, perm_s)
        assert arm4_Hd_eb is not None and H_ood_arm4 is not None
        del W_u_d512, W_d_d512, H_dn_d512, H_ood_arm3

        arm4_Qd, arm4_raw_down = quantize_expert_bank_batched_ggml(
            arm4_Wd_eff, arm4_Hd_eb, qd_eff, cdq_passes=cdq_passes, damp_frac=1e-4, subblock_ldlq=True, return_packed=True
        )
        assert arm4_raw_down is not None

        m_arm4 = eval_layer_ood_swiglu_mse(
            engine, il, ffn_in_h, ffn_out_h, arm4_Qg, arm4_Qu, arm4_Qd,
            arm4_Wd_eff, H_ood_arm4, N_cal_e, N_ood_e,
            batch_size=batch_size, n_wdown_ood_seqs=n_wdown_ood_seqs,
        )
        flip_arm4 = (
            eval_single_layer_router_flip(
                engine, il, ffn_in_h, res_pre_h, ffn_inj_h, ref_top8_h, arm4_Qg, arm4_Qu, arm4_Qd,
                ple_hold=ple_h_slice, batch_size=batch_size,
            )
            if ref_top8_h is not None
            else 0.0
        )

        core_patches[il] = {
            "ffn_gate_exps": PackedExpertPatch(raw_g_perm, qg_eff, tuple(arm4_Qg.shape)),
            "ffn_up_exps": PackedExpertPatch(raw_u_perm, qu_eff, tuple(arm4_Qu.shape)),
            "ffn_down_exps": PackedExpertPatch(arm4_raw_down, qd_eff, tuple(arm4_Qd.shape)),
        }

        mse_ratio_arm0 = float(m_arm4["swiglu_ood_rel_mse"] / max(m_arm0["swiglu_ood_rel_mse"], 1e-18))
        mse_ratio_arm1 = float(m_arm4["swiglu_ood_rel_mse"] / max(m_arm1["swiglu_ood_rel_mse"], 1e-18))
        k1_ratios_arm0.append(mse_ratio_arm0)
        k1_ratios_arm1.append(mse_ratio_arm1)
        cold_reg_arm0 = bool(m_arm4["cold_expert_ood_rel_mse"] > m_arm0["cold_expert_ood_rel_mse"] * 1.005)
        cold_reg_arm1 = bool(m_arm4["cold_expert_ood_rel_mse"] > m_arm1["cold_expert_ood_rel_mse"] * 1.005)
        if cold_reg_arm0:
            cold_reg_arm0_cnt += 1
        if cold_reg_arm1:
            cold_reg_arm1_cnt += 1

        # --- Arm 5 Sweep: Fast Row-Coupled Router-Nullspace CDQ (deduped nxt_ids, packed uint8 patches!) ---
        rc_sweep_report: Dict[str, Any] = {}
        rc_dedup_cache: Dict[Tuple[Tuple[int, ...], float], Tuple[Dict[str, Any], PackedExpertPatch, float, float]] = {}
        metric_cache: Dict[Tuple[int, ...], Tuple[torch.Tensor, torch.Tensor]] = {}

        if not _deadline_hit(margin_s=K4_RESERVE_S):
            for m_depth, lam_list in depth_lambdas.items():
                nxt_ids = tuple(il + step for step in range(1, int(m_depth) + 1) if il + step < cfg.n_layer)
                if not nxt_ids:
                    continue
                if nxt_ids not in metric_cache:
                    r_ws = [engine.w.layers[j].ffn_gate_inp for j in nxt_ids]
                    g_es = [tel["gamma_eff"][j] for j in nxt_ids]
                    d_rs = [tel["D_router"][j] for j in nxt_ids]
                    metric_cache[nxt_ids] = build_router_nullspace_metric(r_ws, g_es, d_rs, decay=0.75, max_rank=256)
                U_eff, eig_lam = metric_cache[nxt_ids]

                for lam_v in lam_list:
                    cfg_key = f"m{int(m_depth)}_lam{lam_v:g}"
                    dedup_key = (nxt_ids, float(lam_v))
                    if dedup_key in rc_dedup_cache:
                        rep_c, patch_c, flip_cut_c, vote_c = rc_dedup_cache[dedup_key]
                        rc_sweep_report[cfg_key] = {**rep_c, "deduplicated_nxt_ids": list(nxt_ids)}
                        rc_layer_flip_cuts.setdefault(cfg_key, {})[il] = flip_cut_c
                        best_cfg_votes.setdefault(cfg_key, []).append(vote_c)
                        rc_patches_by_cfg.setdefault(cfg_key, {})[il] = {
                            "ffn_gate_exps": core_patches[il]["ffn_gate_exps"],
                            "ffn_up_exps": core_patches[il]["ffn_up_exps"],
                            "ffn_down_exps": patch_c,
                        }
                        continue
                    if _deadline_hit(margin_s=K4_RESERVE_S):
                        summary["deadline_hit"] = True
                        break

                    h_fracs = (1.0,) if float(lam_v) <= 1.0 else (0.5, 1.0)
                    Q_rc, packed_rc, rc_m = row_coupled_cdq_down_exps(
                        arm4_Wd_eff, arm4_Qd, arm4_Hd_eb, U_eff, eig_lam, qd_eff, float(lam_v),
                        homotopy_fracs=h_fracs, raw_init=arm4_raw_down, return_packed=True, row_polish=False,
                    )
                    assert packed_rc is not None
                    assert rc_m["lyapunov_violations"] == 0, f"Lyapunov violation on blk.{il} {cfg_key}!"
                    m_rc = eval_layer_ood_swiglu_mse(
                        engine, il, ffn_in_h, ffn_out_h, arm4_Qg, arm4_Qu, Q_rc,
                        arm4_Wd_eff, H_ood_arm4, N_cal_e, N_ood_e,
                        batch_size=batch_size, n_wdown_ood_seqs=n_wdown_ood_seqs,
                    )
                    flip_rc = (
                        eval_single_layer_router_flip(
                            engine, il, ffn_in_h, res_pre_h, ffn_inj_h, ref_top8_h, arm4_Qg, arm4_Qu, Q_rc,
                            ple_hold=ple_h_slice, batch_size=batch_size,
                        )
                        if ref_top8_h is not None
                        else 0.0
                    )
                    del Q_rc
                    flip_cut_vs_core = float((flip_arm4 - flip_rc) / max(flip_arm4, 1e-12)) if flip_arm4 > 0.0 else 0.0
                    rep_entry = {
                        **rc_m,
                        **m_rc,
                        "homotopy_fracs": list(h_fracs),
                        "next_layer_top8_flip_rate": flip_rc,
                        "flip_cut_vs_core": flip_cut_vs_core,
                    }
                    vote_val = (
                        flip_cut_vs_core
                        if rc_m["iso_ratio"] <= 1.045
                        else flip_cut_vs_core - 0.5 * (rc_m["iso_ratio"] - 1.045)
                    )
                    patch_down = PackedExpertPatch(packed_rc, qd_eff, tuple(arm4_Qd.shape))
                    rc_dedup_cache[dedup_key] = (rep_entry, patch_down, flip_cut_vs_core, vote_val)

                    rc_sweep_report[cfg_key] = rep_entry
                    rc_layer_flip_cuts.setdefault(cfg_key, {})[il] = flip_cut_vs_core
                    best_cfg_votes.setdefault(cfg_key, []).append(vote_val)
                    rc_patches_by_cfg.setdefault(cfg_key, {})[il] = {
                        "ffn_gate_exps": core_patches[il]["ffn_gate_exps"],
                        "ffn_up_exps": core_patches[il]["ffn_up_exps"],
                        "ffn_down_exps": patch_down,
                    }
        else:
            summary["deadline_hit"] = True

        layer_reports[str(il)] = {
            "qtypes": {
                "gate": TYPE_NAMES.get(q_g, str(q_g)),
                "up": TYPE_NAMES.get(q_u, str(q_u)),
                "down": TYPE_NAMES.get(q_d, str(q_d)),
            },
            "arm0_source": arm0_source,
            "arm0_unsloth": {**m_arm0, "next_layer_top8_flip_rate": flip_arm0},
            "arm1_diag_imatrix": {**m_arm1, "next_layer_top8_flip_rate": flip_arm1},
            "arm2_eb_schur_cdq": m_arm2,
            "arm3_eb_schur_d512": m_arm3,
            "arm4_eb_schur_d512_wnormsort": {
                **m_arm4,
                "next_layer_top8_flip_rate": flip_arm4,
                "ood_mse_ratio_vs_arm0_unsloth": mse_ratio_arm0,
                "ood_mse_ratio_vs_arm1_diag": mse_ratio_arm1,
                "cold_expert_regression_vs_arm0_unsloth": cold_reg_arm0,
                "cold_expert_regression_vs_arm1_diag": cold_reg_arm1,
            },
            "arm5_row_coupled_sweep": rc_sweep_report,
            "elapsed_s": time.perf_counter() - t_ly,
        }

        del (
            W_g0, W_u0, W_d0, H_dn_ood_e, N_cal_e, N_ood_e,
            ffn_in_h, ffn_out_h, res_pre_h, ffn_inj_h, ref_top8_h,
            arm4_Qg, arm4_Qu, arm4_Qd, arm4_Wd_eff, arm4_Hd_eb, H_ood_arm4,
            metric_cache, rc_dedup_cache,
        )
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Incremental atomic receipt flush after every completed canary layer
        summary["C2"] = {
            "n_swiglu_seqs": n_swiglu_seqs,
            "n_wdown_ood_seqs": n_wdown_ood_seqs,
            "layers_completed": sorted(int(k) for k in layer_reports),
            "layers": layer_reports,
            "peak_vram_gib": _peak_vram_gib(dev),
        }
        _write_json_atomic(receipt_path, summary)

    # Free any remaining C1 caches before K4 40L evaluation
    tel["H_in_cal"].clear()
    tel["H_dn_cal"].clear()
    tel["H_dn_ood"].clear()
    tel["cached_ffn_in"].clear()
    tel["cached_ffn_out"].clear()
    tel["cached_res_pre"].clear()
    tel["cached_ffn_inj"].clear()
    tel["cached_next_top8"].clear()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Select best complete Row-Coupled config PER lookahead depth (fair m=1 vs m=4 evaluation!)
    complete_rc_cfgs = [
        ck for ck, pmap in rc_patches_by_cfg.items() if len(pmap) == len(core_patches) and len(pmap) > 0
    ]
    best_by_depth: Dict[int, str] = {}
    for m_depth in sorted(depth_lambdas.keys()):
        prefix = f"m{int(m_depth)}_"
        d_cfgs = [ck for ck in complete_rc_cfgs if ck.startswith(prefix)]
        if d_cfgs:
            best_by_depth[int(m_depth)] = max(
                d_cfgs, key=lambda ck: float(np.mean(best_cfg_votes.get(ck, [-1e9])))
            )

    # --- Phase K4: 40L End-to-End 5-Domain Holdout KL Evaluation ---
    eval_40l: Dict[str, Any] = {}
    if (unsloth_disk_layers or unsloth_patches) and not _deadline_hit(margin_s=20.0):
        if loader is not None and unsloth_disk_layers:
            un_live: Dict[int, Dict[str, torch.Tensor]] = {}
            for il_u in unsloth_disk_layers:
                ul = loader.load_unsloth_expert_layer(il_u, device=dev)
                if ul is not None:
                    un_live[il_u] = {
                        "ffn_gate_exps": ul["ffn_gate_exps"],
                        "ffn_up_exps": ul["ffn_up_exps"],
                        "ffn_down_exps": ul["ffn_down_exps"],
                    }
            with engine.patch_experts(un_live):
                eval_40l["unsloth_ud35_6L"] = evaluate_40l_kl(
                    engine, holdout_ids, holdout_ple, teacher, domain_slices,
                    batch_size=eval_batch_size, monitor_router_layers=monitor_router_layers,
                )
            del un_live
        else:
            with engine.patch_experts(unsloth_patches):
                eval_40l["unsloth_ud35_6L"] = evaluate_40l_kl(
                    engine, holdout_ids, holdout_ple, teacher, domain_slices,
                    batch_size=eval_batch_size, monitor_router_layers=monitor_router_layers,
                )
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if diag_patches and not _deadline_hit(margin_s=20.0):
        with engine.patch_experts(diag_patches):
            eval_40l["diag_imatrix_6L"] = evaluate_40l_kl(
                engine, holdout_ids, holdout_ple, teacher, domain_slices,
                batch_size=eval_batch_size, monitor_router_layers=monitor_router_layers,
            )
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if core_patches and not _deadline_hit(margin_s=20.0):
        with engine.patch_experts(core_patches):
            eval_40l["nagi_moe_core_6L"] = evaluate_40l_kl(
                engine, holdout_ids, holdout_ple, teacher, domain_slices,
                batch_size=eval_batch_size, monitor_router_layers=monitor_router_layers,
            )
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Evaluate BOTH best m=1 (`nagi_moe_rc_m1_6L`) AND best m=4 (`nagi_moe_rc_m4_6L`) on 40L 5-domain KL!
    rc_eval_arms: List[Tuple[str, str]] = []
    for m_depth, cfg_key in sorted(best_by_depth.items()):
        if _deadline_hit(margin_s=20.0):
            summary["deadline_hit"] = True
            break
        arm_name = f"nagi_moe_rc_m{int(m_depth)}_6L"
        with engine.patch_experts(rc_patches_by_cfg[cfg_key]):
            ev_res = evaluate_40l_kl(
                engine, holdout_ids, holdout_ple, teacher, domain_slices,
                batch_size=eval_batch_size, monitor_router_layers=monitor_router_layers,
            )
            ev_res["selected_cfg"] = cfg_key
            eval_40l[arm_name] = ev_res
        rc_eval_arms.append((arm_name, cfg_key))
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # --- Compute Exact Pre-Committed Kill Gates (K1 vs BOTH Arm 0 & Arm 1, Fair K2 across m=1 & m=4, K3, K4) ---
    def _geomean(vals: Sequence[float]) -> float:
        if not vals:
            return 1.0
        return float(math.exp(sum(math.log(max(r, 1e-12)) for r in vals) / len(vals)))

    geomean_k1_arm0 = _geomean(k1_ratios_arm0)
    geomean_k1_arm1 = _geomean(k1_ratios_arm1)
    k1_pass_arm0 = bool((len(k1_ratios_arm0) > 0) and (geomean_k1_arm0 <= 0.85) and (cold_reg_arm0_cnt == 0))
    k1_pass_arm1 = bool((len(k1_ratios_arm1) > 0) and (geomean_k1_arm1 <= 0.85) and (cold_reg_arm1_cnt == 0))
    k1_pass = k1_pass_arm0

    # Fair K2 evaluation across BOTH m=1 and m=4 (lowest 40L KL among qualifying candidates!)
    k2_candidates: Dict[str, Any] = {}
    qualifying_rc: List[Tuple[float, str, str, int, float]] = []
    all_rc_scored: List[Tuple[float, str, str, int, float]] = []
    if "nagi_moe_core_6L" in eval_40l:
        core_kl = float(eval_40l["nagi_moe_core_6L"]["overall_kl"])
        for arm_name, cfg_key in rc_eval_arms:
            cuts = rc_layer_flip_cuts.get(cfg_key, {})
            n_flip_10 = sum(1 for v in cuts.values() if v >= 0.10)
            req_layers = min(4, max(1, len(cuts)))
            rc_kl = float(eval_40l[arm_name]["overall_kl"])
            kl_rat = float(rc_kl / max(core_kl, 1e-12))
            qualifies = bool((n_flip_10 >= req_layers) and (kl_rat < 0.995))
            k2_candidates[arm_name] = {
                "selected_cfg": cfg_key,
                "overall_kl": rc_kl,
                "kl_ratio_vs_core": kl_rat,
                "n_layers_flip_cut_ge_10pct": n_flip_10,
                "req_layers": req_layers,
                "qualifies": qualifies,
            }
            rec = (rc_kl, arm_name, cfg_key, n_flip_10, kl_rat)
            all_rc_scored.append(rec)
            if qualifies:
                qualifying_rc.append(rec)

    best_rc_key: Optional[str] = None
    best_rc_arm_name: Optional[str] = None
    n_layers_flip_10pct = 0
    k2_kl_ratio = 1.0
    k2_pass = False
    if qualifying_rc:
        qualifying_rc.sort(key=lambda x: x[0])
        _, best_rc_arm_name, best_rc_key, n_layers_flip_10pct, k2_kl_ratio = qualifying_rc[0]
        k2_pass = True
    elif all_rc_scored:
        all_rc_scored.sort(key=lambda x: x[0])
        _, best_rc_arm_name, best_rc_key, n_layers_flip_10pct, k2_kl_ratio = all_rc_scored[0]
        k2_pass = False

    if best_rc_arm_name is not None and best_rc_arm_name in eval_40l:
        eval_40l["nagi_moe_rc_6L"] = dict(eval_40l[best_rc_arm_name])

    final_arm_name = (
        best_rc_arm_name
        if (k2_pass and best_rc_arm_name is not None and best_rc_arm_name in eval_40l)
        else "nagi_moe_core_6L"
    )
    k4_pass = False
    k4_details: Dict[str, Any] = {}
    if final_arm_name in eval_40l and "unsloth_ud35_6L" in eval_40l:
        fin = eval_40l[final_arm_name]
        uns = eval_40l["unsloth_ud35_6L"]
        dom_wins = {
            d: bool(fin["domain_kl"][d] < uns["domain_kl"][d])
            for d in uns["domain_kl"]
            if d in fin["domain_kl"]
        }
        overall_ratio = float(fin["overall_kl"] / max(uns["overall_kl"], 1e-12))
        p999_ratio = float(fin["p999_tail_kl"] / max(uns["p999_tail_kl"], 1e-12))
        all_dom_win = bool(dom_wins) and all(dom_wins.values())
        k4_pass = bool(all_dom_win and (overall_ratio <= 0.88) and (p999_ratio <= 1.02))
        k4_details = {
            "final_arm": final_arm_name,
            "overall_kl_ratio_vs_unsloth": overall_ratio,
            "p999_tail_kl_ratio_vs_unsloth": p999_ratio,
            "domain_wins": dom_wins,
            "n_domains_won": sum(1 for v in dom_wins.values() if v),
            "n_domains_total": len(dom_wins),
        }
        if "diag_imatrix_6L" in eval_40l:
            dg = eval_40l["diag_imatrix_6L"]
            k4_details["overall_kl_ratio_vs_arm1_diag"] = float(fin["overall_kl"] / max(dg["overall_kl"], 1e-12))
            k4_details["p999_tail_kl_ratio_vs_arm1_diag"] = float(fin["p999_tail_kl"] / max(dg["p999_tail_kl"], 1e-12))

    k3_pass = bool(summary["kill_gates"]["K3_PASS"])
    phase2_go = bool(k1_pass and k4_pass)

    summary["C2"] = {
        "n_swiglu_seqs": n_swiglu_seqs,
        "n_wdown_ood_seqs": n_wdown_ood_seqs,
        "layers_completed": sorted(int(k) for k in layer_reports),
        "layers": layer_reports,
        "eval_40l": eval_40l,
        "best_rc_cfg": best_rc_key,
        "best_rc_arm": best_rc_arm_name,
        "k2_candidates": k2_candidates,
        "k1_geomean_ood_mse_ratio": geomean_k1_arm0,
        "k1_geomean_ood_mse_ratio_vs_arm0_unsloth": geomean_k1_arm0,
        "k1_geomean_ood_mse_ratio_vs_arm1_diag": geomean_k1_arm1,
        "k1_cold_expert_regressions": cold_reg_arm0_cnt,
        "k1_cold_expert_regressions_vs_arm0_unsloth": cold_reg_arm0_cnt,
        "k1_cold_expert_regressions_vs_arm1_diag": cold_reg_arm1_cnt,
        "k2_layers_flip_cut_ge_10pct": n_layers_flip_10pct,
        "k2_rc_vs_core_kl_ratio": k2_kl_ratio,
        "k4_details": k4_details,
        "recommended_lambda_policy": best_rc_key if k2_pass else "lambda=0 (K2 rollback)",
        "peak_vram_gib": _peak_vram_gib(dev),
    }
    summary["kill_gates"] = {
        "K1_PASS": k1_pass,
        "K1_PASS_vs_arm0_unsloth": k1_pass_arm0,
        "K1_PASS_vs_arm1_diag": k1_pass_arm1,
        "K2_PASS": k2_pass,
        "K3_PASS": k3_pass,
        "K4_PASS": k4_pass,
        "PHASE2_GO": phase2_go,
    }
    summary["timings_s"]["C2"] = time.perf_counter() - t_c2
    summary["timings_s"]["total"] = time.perf_counter() - t_start
    summary["peak_vram_gib"] = _peak_vram_gib(dev)
    summary["status"] = "DEADLINE_PARTIAL" if summary["deadline_hit"] else "COMPLETED"
    _write_json_atomic(receipt_path, summary)
    gc.collect()
    return summary


def _parse_int_csv(spec: str) -> Tuple[int, ...]:
    return tuple(int(x.strip()) for x in spec.split(",") if x.strip())


def _parse_float_csv(spec: str) -> Tuple[float, ...]:
    return tuple(float(x.strip()) for x in spec.split(",") if x.strip())


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="E26 Phase-1 Fail-Fast Canary for Qwen/Qwen4-35B-A3B (Nagi-MoE)")
    p.add_argument("--bf16-s1", "--bf16-shard1", dest="bf16_s1", type=str, required=True, help="Path to Qwen4 BF16 GGUF shard 1")
    p.add_argument("--bf16-s2", "--bf16-shard2", dest="bf16_s2", type=str, default=None, help="Optional path to Qwen4 BF16 GGUF shard 2")
    p.add_argument("--ple-q8", "--ple-q8-gguf", dest="ple_q8", type=str, default=None, help="Optional path to Q8_0 per_layer_token_embd GGUF")
    p.add_argument("--unsloth-xxs-s1", "--unsloth-iq2-gguf", dest="unsloth_xxs_s1", type=str, default=None, help="Optional path to Unsloth UD-IQ2_XXS shard 1")
    p.add_argument("--imatrix-path", type=str, default=None, help="Optional path to Unsloth imatrix file (logged in receipt)")
    p.add_argument("--cal-pt", type=str, required=True, help="Path to calibration/holdout token .pt bundle")
    p.add_argument("--out-dir", type=str, default=None, help="Output directory for e26_canary_summary.json")
    p.add_argument("--out-json", type=str, default=None, help="Explicit path for output JSON summary receipt")
    p.add_argument("--canary-layers", type=str, default="3,4,12,20,31,38", help="Comma-separated canary layer indices")
    p.add_argument("--deadline-ts", type=float, default=None, help="Unix timestamp hard wall-clock deadline guard")
    p.add_argument("--seed", type=int, default=202626, help="Deterministic RNG seed")
    p.add_argument("--batch-size", type=int, default=4, help="Calibration / single-layer batch size")
    p.add_argument("--eval-batch-size", type=int, default=4, help="40L holdout logit evaluation batch size")
    p.add_argument("--cdq-passes", type=int, default=1, help="Number of CDQuant refinement passes per expert")
    p.add_argument("--lambdas", type=str, default="0.5,1.0,2.0,4.0", help="Comma-separated Row-Coupled lambdas")
    p.add_argument("--lookahead-depths", type=str, default="1,4", help="Comma-separated lookahead depths m")
    p.add_argument("--holdout-count", type=int, default=80, help="Number of disjoint holdout sequences")
    p.add_argument("--llama-parity-ppl", type=float, default=None, help="Optional llama-perplexity BF16 reference PPL")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)
    if args.out_dir is None and args.out_json is None:
        raise SystemExit("Either --out-dir or --out-json must be specified")
    shards = [args.bf16_s1] + ([args.bf16_s2] if args.bf16_s2 else [])
    summary = run_e26_canary(
        bf16_shards=shards,
        ple_q8_gguf=args.ple_q8,
        unsloth_iq2xxs_shard1=args.unsloth_xxs_s1,
        imatrix_path=args.imatrix_path,
        cal_pt=args.cal_pt,
        out_dir=args.out_dir,
        out_json=args.out_json,
        canary_layers=_parse_int_csv(args.canary_layers),
        deadline_ts=args.deadline_ts,
        seed=args.seed,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        cdq_passes=args.cdq_passes,
        lambdas=_parse_float_csv(args.lambdas),
        lookahead_depths=_parse_int_csv(args.lookahead_depths),
        holdout_count=args.holdout_count,
        llama_parity_ppl=args.llama_parity_ppl,
    )
    logger.info("E26 Canary finished: status=%s kill_gates=%s", summary["status"], summary["kill_gates"])


if __name__ == "__main__":
    main()
