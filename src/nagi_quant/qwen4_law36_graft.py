"""Boundary Law #36 Zero-Delta GGUF v3 Shard-1 Graft Engine & Binary Verifier for Qwen4-35B-A3B.

Fixes Boundary Law #36 (Dec-07 RTN vs Dec-28 UD 3.5 Dense/Attention/Shared-Expert Compensation Gap)
on `Qwen4-35B-A3B-Nagi-E27-IQ4_XS-00001-of-00002.gguf` (`911` tensors, `20,514,971,744 B = 19.106056 GiB`,
`-1,310,720 B` below Unsloth `UD-IQ4_XS` `20,516,282,464 B`, `data_start_bytes = 11,006,560`,
`0 B` inter-tensor padding, `general.file_type = 30`) with ZERO tensor qtype downgrades and `+0 B`
exact file-size delta:

  - KEEP from Base (`Nagi-E27-IQ4_XS` v1):
      * All `120` BF16-compiled Boundary Law #35 Routed 3D MoE tensors
        (`blk.0..39.ffn_{gate,up,down}_exps.weight`: `7 Q5_K + 113 IQ4_XS = 17,406,361,600 B`)
      * `token_embd.weight` (`Q5_K`, `349,634,560 B` — never `UD-Q2_K_XL`'s `IQ4_NL` downgrade)
      * All `30` `blk.40.*` MTP tensors (`17 Q5_K + 11 F32 + 2 BF16` — never `UD-Q2_K_XL`'s `Q4_K` downgrade)
      * `output_hc_{down,up}.weight` (`2 x Q8_0`) + all `347` exact float tensors (`F32`/`BF16`/`F16`)
      * All `70` raw binary GGUF KVs (`0..11,006,560 B` header + alignment verbatim)
  - GRAFT from Donor 1 (`UD-Q2_K_XL`, `261` Dec-28 UD 3.5 same-qtype tensors):
      * `output.weight` (`1 x Q6_K`, `417,177,600 B`)
      * `blk.{QSA 10L}.attn_q.weight` (`10 x Q8_0`, `178,257,920 B`)
      * `blk.{QSA 10L}.attn_output.weight` (`10 x Q8_0`, `89,128,960 B`)
      * `blk.{QSA 10L}.attn_{k,v}.weight` (`20 x Q8_0`, `22,282,240 B`)
      * `blk.0..39.hc_{attn,ffn}_down_inject.weight` (`80 x Q8_0`, `181,043,200 B`)
      * `blk.0..39.hc_{attn,ffn}_up.weight` (`80 x Q8_0`, `178,257,920 B`)
      * `blk.{DeltaNet 30L}.attn_qkv_gate.weight` (`30 x Q5_K`, `519,045,120 B`)
      * `blk.{DeltaNet 30L}.ssm_beta_alpha.weight` (`30 x Q8_0`, `4,177,920 B`)
  - GRAFT from Donor 2 (`UD-Q4_K_XL` HTTP-Range slice fetcher in `g2_ud4bit`, `150` `Q8_0` tensors = `401.08 MB`):
      * `blk.0..39.ffn_{gate,up,down}_shexp.weight` (`120 x Q8_0`, `133,693,440 B`)
      * `blk.{DeltaNet 30L}.ssm_out.weight` (`30 x Q8_0`, `267,386,880 B`)
    (or in `g1_cache_only`: `30 x ssm_out.weight` [`Q8_0`] from `UD-Q2_K_XL` = `291` grafted tensors,
     keeping `120 x ffn_*_shexp.weight` [`Q8_0`] from Base).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import struct
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union

import gguf
import numpy as np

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
    TYPE_IQ4_NL,
    TYPE_IQ4_XS,
    TYPE_NAMES,
    TYPE_Q2_0,
    TYPE_Q2_K,
    TYPE_Q3_K,
    TYPE_Q4_K,
    TYPE_Q5_K,
    TYPE_Q6_K,
    TYPE_Q8_0,
    dequantize_blocks_any,
)

# ---------------------------------------------------------------------------
# 1. Production Shard-1 Constants & Canonical Tensor Sets
# ---------------------------------------------------------------------------

EXPECTED_NAGI_IQ4_XS_BYTES: int = 20_514_971_744
UNSLOTH_UD_IQ4_XS_BYTES: int = 20_516_282_464
EXPECTED_DATA_START_BYTES: int = 11_006_560
EXPECTED_N_TENSORS: int = 911
EXPECTED_N_KV: int = 70
EXPECTED_FILE_TYPE_IQ4_XS: int = 30
DEFAULT_HTTP_HEADER_RANGE_BYTES: int = 16 * 1024 * 1024  # 16 MiB (0..16,777,215)
DEFAULT_STREAM_CHUNK_BYTES: int = 8 * 1024 * 1024        # 8 MiB streaming slab

DEFAULT_BASE_NAGI_IQ4_PATH: str = (
    "/results/e27_compile40_multi_v2/ggufs/Qwen4-35B-A3B-Nagi-E27-IQ4_XS-00001-of-00002.gguf"
)
DEFAULT_UD_Q2_K_XL_PATH: str = (
    "/results/cache/qwen4_35b/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf"
)
DEFAULT_UD_Q4_REPO_ID: str = "unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_UD_Q4_FILENAME: str = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
TARGET_HF_REPO_ID: str = "nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF"
TARGET_HF_IQ4_SHARD1_RELPATH: str = (
    "Nagi-E27-IQ4_XS/Qwen4-35B-A3B-Nagi-E27-IQ4_XS-00001-of-00002.gguf"
)

VALID_GRAFT_MODES: Tuple[str, ...] = ("g2_ud4bit", "g1_cache_only")

QWEN4_N_LAYERS: int = 40
QWEN4_QSA_LAYERS: Tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
QWEN4_DELTANET_LAYERS: Tuple[int, ...] = tuple(
    il for il in range(QWEN4_N_LAYERS) if il not in set(QWEN4_QSA_LAYERS)
)

# Exact production byte totals for Law-36 family audits
PRODUCTION_FAMILY_BYTES: Dict[str, int] = {
    "routed_moe_120": 17_406_361_600,
    "token_embd_1": 349_634_560,
    "output_weight_1": 417_177_600,
    "qsa_attn_q_10": 178_257_920,
    "qsa_attn_output_10": 89_128_960,
    "qsa_attn_kv_20": 22_282_240,
    "hc_down_inject_80": 181_043_200,
    "hc_up_80": 178_257_920,
    "deltanet_qkv_gate_30": 519_045_120,
    "deltanet_ssm_beta_alpha_30": 4_177_920,
    "shexp_120": 133_693_440,
    "deltanet_ssm_out_30": 267_386_880,
    "donor1_261_total": 1_589_370_880,
    "donor2_150_total": 401_080_320,
}

# Monotone precision rank (bits-per-weight + fidelity tie-break).
# Raw GGML integer IDs are NOT monotone (e.g. IQ4_NL=20 < Q5_K=13 < Q8_0=8 < F32=0)!
QTYPE_PRECISION_RANK: Dict[int, int] = {
    TYPE_IQ1_S: 10,    # 1.5625 bpw
    TYPE_IQ1_M: 15,    # 1.7500 bpw
    TYPE_IQ2_XXS: 20,  # 2.0625 bpw
    TYPE_Q2_0: 22,     # 2.2500 bpw
    TYPE_IQ2_XS: 25,   # 2.3125 bpw
    TYPE_IQ2_S: 30,    # 2.5625 bpw
    TYPE_Q2_K: 32,     # 2.6250 bpw
    TYPE_IQ3_XXS: 40,  # 3.0625 bpw
    TYPE_Q3_K: 45,     # 3.4375 bpw
    TYPE_IQ3_S: 46,    # 3.4375 bpw
    TYPE_IQ4_XS: 50,   # 4.2500 bpw
    TYPE_IQ4_NL: 54,   # 4.5000 bpw
    TYPE_Q4_K: 55,     # 4.5000 bpw
    TYPE_Q5_K: 60,     # 5.5000 bpw
    TYPE_Q6_K: 70,     # 6.5625 bpw
    TYPE_Q8_0: 80,     # 8.5000 bpw
    TYPE_F16: 90,      # 16.000 bpw
    TYPE_BF16: 91,     # 16.000 bpw
    TYPE_F32: 100,     # 32.000 bpw
}


def qtype_name(qtype_id: int) -> str:
    return TYPE_NAMES.get(int(qtype_id), f"QTYPE_{int(qtype_id)}")


def qtype_precision_rank(qtype_id: int) -> int:
    qid = int(qtype_id)
    if qid not in QTYPE_PRECISION_RANK:
        raise ValueError(f"Unknown GGML qtype_id={qid} for precision ranking")
    return QTYPE_PRECISION_RANK[qid]


def _build_canonical_sets() -> Dict[str, FrozenSet[str]]:
    routed_moe = frozenset(
        f"blk.{il}.ffn_{proj}_exps.weight"
        for il in range(QWEN4_N_LAYERS)
        for proj in ("gate", "up", "down")
    )
    shexp = frozenset(
        f"blk.{il}.ffn_{proj}_shexp.weight"
        for il in range(QWEN4_N_LAYERS)
        for proj in ("gate", "up", "down")
    )
    ssm_out = frozenset(f"blk.{il}.ssm_out.weight" for il in QWEN4_DELTANET_LAYERS)

    donor1_list: List[str] = ["output.weight"]
    for il in QWEN4_QSA_LAYERS:
        donor1_list.append(f"blk.{il}.attn_q.weight")
        donor1_list.append(f"blk.{il}.attn_output.weight")
        donor1_list.append(f"blk.{il}.attn_k.weight")
        donor1_list.append(f"blk.{il}.attn_v.weight")
    for il in range(QWEN4_N_LAYERS):
        donor1_list.append(f"blk.{il}.hc_attn_down_inject.weight")
        donor1_list.append(f"blk.{il}.hc_ffn_down_inject.weight")
        donor1_list.append(f"blk.{il}.hc_attn_up.weight")
        donor1_list.append(f"blk.{il}.hc_ffn_up.weight")
    for il in QWEN4_DELTANET_LAYERS:
        donor1_list.append(f"blk.{il}.attn_qkv_gate.weight")
        donor1_list.append(f"blk.{il}.ssm_beta_alpha.weight")

    donor1 = frozenset(donor1_list)
    assert len(routed_moe) == 120
    assert len(shexp) == 120
    assert len(ssm_out) == 30
    assert len(donor1) == 261
    assert routed_moe.isdisjoint(donor1)
    assert routed_moe.isdisjoint(shexp)
    assert routed_moe.isdisjoint(ssm_out)
    assert donor1.isdisjoint(shexp)
    assert donor1.isdisjoint(ssm_out)
    assert shexp.isdisjoint(ssm_out)
    return {
        "routed_moe_120": routed_moe,
        "shexp_120": shexp,
        "ssm_out_30": ssm_out,
        "donor1_261": donor1,
        "donor2_150": shexp | ssm_out,
        "g1_donor1_291": donor1 | ssm_out,
    }


CANONICAL_LAW36_SETS: Dict[str, FrozenSet[str]] = _build_canonical_sets()
ROUTED_MOE_120_SET: FrozenSet[str] = CANONICAL_LAW36_SETS["routed_moe_120"]
SHEXP_120_SET: FrozenSet[str] = CANONICAL_LAW36_SETS["shexp_120"]
DELTANET_SSM_OUT_30_SET: FrozenSet[str] = CANONICAL_LAW36_SETS["ssm_out_30"]
DONOR1_UD_Q2_261_SET: FrozenSet[str] = CANONICAL_LAW36_SETS["donor1_261"]
DONOR2_UD_Q4_150_SET: FrozenSet[str] = CANONICAL_LAW36_SETS["donor2_150"]
G1_DONOR1_291_SET: FrozenSet[str] = CANONICAL_LAW36_SETS["g1_donor1_291"]


def classify_law36_tensor_family(name: str) -> str:
    """Classify any of the 911 Qwen4-35B-A3B Shard-1 tensors into its canonical Law-36 family."""
    if name == "token_embd.weight":
        return "keep_base_token_embd"
    if name.startswith("blk.40."):
        return "keep_base_blk40_mtp"
    if name in ROUTED_MOE_120_SET:
        return "keep_base_routed_moe_120"
    if name in ("output_hc_down.weight", "output_hc_up.weight"):
        return "keep_base_output_hc_proj"
    if name == "output.weight":
        return "donor1_output_weight"
    if name in SHEXP_120_SET:
        return "donor2_shexp_120"
    if name in DELTANET_SSM_OUT_30_SET:
        return "donor2_or_g1_ssm_out_30"
    if name in DONOR1_UD_Q2_261_SET:
        if name.endswith(".attn_q.weight"):
            return "donor1_qsa_attn_q_10"
        if name.endswith(".attn_output.weight"):
            return "donor1_qsa_attn_output_10"
        if name.endswith((".attn_k.weight", ".attn_v.weight")):
            return "donor1_qsa_attn_kv_20"
        if name.endswith("_down_inject.weight"):
            return "donor1_hc_down_inject_80"
        if name.endswith((".hc_attn_up.weight", ".hc_ffn_up.weight")):
            return "donor1_hc_up_80"
        if name.endswith(".attn_qkv_gate.weight"):
            return "donor1_deltanet_qkv_gate_30"
        if name.endswith(".ssm_beta_alpha.weight"):
            return "donor1_deltanet_ssm_beta_alpha_30"
    return "keep_base_exact_float"


# ---------------------------------------------------------------------------
# 2. Stream-Safe GGUF v2/v3 Binary Header Parser (Local Files & HTTP Range)
# ---------------------------------------------------------------------------

class IncompleteGGUFHeaderError(EOFError):
    """Raised when an HTTP Range prefix buffer ends before the GGUF tensor directory completes."""


@dataclass
class GGUFHeaderParsed:
    version: int
    n_tensors: int
    n_kv: int
    alignment: int
    header_end_unaligned: int
    data_start_bytes: int
    kv: Dict[str, Any]
    tensor_order: List[str]
    tensors: Dict[str, GGUFTensorInfo]
    total_payload_bytes_aligned: int
    projected_file_bytes: int
    inter_tensor_padding_bytes: int


_SCALAR_FMT: Dict[int, Tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}


def _read_exact(f: BinaryIO, n: int) -> bytes:
    if n == 0:
        return b""
    buf = f.read(n)
    if len(buf) != n:
        raise IncompleteGGUFHeaderError(
            f"Incomplete GGUF header read: needed {n} B, got {len(buf)} B at pos={f.tell()}"
        )
    return buf


def _read_u32_exact(f: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]


def _read_u64_exact(f: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _read_str_exact(f: BinaryIO) -> str:
    n = _read_u64_exact(f)
    return _read_exact(f, n).decode("utf-8")


def _read_kv_val_exact(f: BinaryIO, vtype: int, keep_arrays: bool = True) -> Any:
    if vtype == 8:
        return _read_str_exact(f)
    if vtype == 9:
        elem_type = _read_u32_exact(f)
        count = _read_u64_exact(f)
        if elem_type in _SCALAR_FMT:
            fmt, sz = _SCALAR_FMT[elem_type]
            raw = _read_exact(f, count * sz)
            if keep_arrays and count <= 512:
                return list(struct.unpack("<" + fmt[1] * count, raw))
            return f"<array[{count}] type={elem_type}>"
        if elem_type == 8:
            if keep_arrays and count <= 512:
                return [_read_str_exact(f) for _ in range(count)]
            for _ in range(count):
                slen = _read_u64_exact(f)
                _read_exact(f, slen)
            return f"<str_array[{count}]>"
        vals = [_read_kv_val_exact(f, elem_type, keep_arrays=False) for _ in range(count)]
        return vals if (keep_arrays and count <= 512) else f"<array[{count}]>"
    if vtype not in _SCALAR_FMT:
        raise ValueError(f"Unsupported GGUF KV value type id={vtype}")
    fmt, sz = _SCALAR_FMT[vtype]
    return struct.unpack(fmt, _read_exact(f, sz))[0]


def _compute_tensor_nbytes(n_elements: int, qtype_id: int) -> int:
    if qtype_id in BLOCK_SPECS_ALL:
        bsz, bbytes = BLOCK_SPECS_ALL[qtype_id]
    else:
        qenum = gguf.GGMLQuantizationType(qtype_id)
        bsz, bbytes = gguf.GGML_QUANT_SIZES[qenum]
    if n_elements % bsz != 0:
        raise ValueError(
            f"Tensor n_elements={n_elements} not divisible by block size {bsz} for qtype {qtype_name(qtype_id)}"
        )
    return (n_elements // bsz) * bbytes


def parse_gguf_header_from_stream(f: BinaryIO) -> GGUFHeaderParsed:
    """Parse exact GGUF v2/v3 header, KV count, `data_start_bytes`, and tensor directory from any stream."""
    magic = _read_exact(f, 4)
    if magic != b"GGUF":
        raise ValueError(f"Invalid GGUF magic {magic!r} (expected b'GGUF')")
    version = _read_u32_exact(f)
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version {version} (expected 2 or 3)")
    n_tensors = _read_u64_exact(f)
    n_kv = _read_u64_exact(f)

    kv: Dict[str, Any] = {}
    for _ in range(n_kv):
        key = _read_str_exact(f)
        vtype = _read_u32_exact(f)
        keep = not key.startswith("tokenizer.ggml.")
        kv[key] = _read_kv_val_exact(f, vtype, keep_arrays=keep)

    raw_dir: List[Tuple[str, Tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        name = _read_str_exact(f)
        ndims = _read_u32_exact(f)
        dims = tuple(_read_u64_exact(f) for _ in range(ndims))
        qtype_id = _read_u32_exact(f)
        rel_off = _read_u64_exact(f)
        raw_dir.append((name, dims, qtype_id, rel_off))

    align = int(kv.get("general.alignment", 32))
    if align <= 0:
        raise ValueError(f"Invalid general.alignment={align}")
    hdr_end = f.tell()
    data_start = ((hdr_end + align - 1) // align) * align

    tensor_order: List[str] = []
    tensors: Dict[str, GGUFTensorInfo] = {}
    for name, dims, qtype_id, rel_off in raw_dir:
        if name in tensors:
            raise ValueError(f"Duplicate tensor {name!r} in GGUF header")
        n_elem = 1
        for d in dims:
            n_elem *= int(d)
        n_bytes = _compute_tensor_nbytes(n_elem, qtype_id)
        tensor_order.append(name)
        tensors[name] = GGUFTensorInfo(
            name=name,
            dims_gguf=dims,
            qtype_id=int(qtype_id),
            rel_offset=int(rel_off),
            data_offset=int(data_start + rel_off),
            n_elements=int(n_elem),
            n_bytes=int(n_bytes),
        )

    sorted_infos = sorted(tensors.values(), key=lambda t: (t.rel_offset, t.name))
    inter_pad = 0
    cursor = 0
    for idx, ti in enumerate(sorted_infos):
        if ti.rel_offset < cursor:
            raise ValueError(
                f"Overlapping tensor offset in GGUF header at {ti.name!r}: rel_offset={ti.rel_offset} < {cursor}"
            )
        if idx > 0:
            inter_pad += ti.rel_offset - cursor
        cursor = ti.rel_offset + ti.n_bytes
    aligned_payload = ((cursor + align - 1) // align) * align
    inter_pad += aligned_payload - cursor

    return GGUFHeaderParsed(
        version=version,
        n_tensors=int(n_tensors),
        n_kv=int(n_kv),
        alignment=align,
        header_end_unaligned=hdr_end,
        data_start_bytes=data_start,
        kv=kv,
        tensor_order=tensor_order,
        tensors=tensors,
        total_payload_bytes_aligned=aligned_payload,
        projected_file_bytes=data_start + aligned_payload,
        inter_tensor_padding_bytes=inter_pad,
    )


def parse_gguf_header_file(path: Union[str, Path]) -> GGUFHeaderParsed:
    with open(path, "rb") as f:
        return parse_gguf_header_from_stream(f)


# ---------------------------------------------------------------------------
# 3. HTTP-Range Slice Fetcher for `UD-Q4_K_XL` (`150` Q8_0 Tensors = 401.08 MB)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FetchedTensorSlice:
    name: str
    qtype_id: int
    dims_gguf: Tuple[int, ...]
    n_elements: int
    n_bytes: int
    remote_data_offset: int
    cache_path: Path
    cache_offset: int
    sha256: str

    def read_bytes(self) -> bytes:
        with open(self.cache_path, "rb") as f:
            f.seek(self.cache_offset)
            data = f.read(self.n_bytes)
        if len(data) != self.n_bytes:
            raise EOFError(
                f"Cached slice read truncated for {self.name!r}: got {len(data)} B != {self.n_bytes} B"
            )
        return data


class _RangePreservingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Preserves `Range` across 301/302/303/307/308 redirects while stripping cross-host `Authorization`."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        newreq = super().redirect_request(req, fp, code, msg, headers, newurl)
        if newreq is None:
            return None
        range_hdr = req.get_header("Range") or req.headers.get("Range")
        if range_hdr and not newreq.has_header("Range"):
            newreq.add_header("Range", range_hdr)
        old_host = urllib.parse.urlparse(req.full_url).netloc.lower()
        new_host = urllib.parse.urlparse(newreq.full_url).netloc.lower()
        if old_host != new_host:
            for k in list(newreq.headers.keys()):
                if k.lower() == "authorization":
                    del newreq.headers[k]
            for k in list(newreq.unredirected_hdrs.keys()):
                if k.lower() == "authorization":
                    del newreq.unredirected_hdrs[k]
        return newreq


def _build_hf_resolve_url(repo_id: str, filename: str, revision: str = "main", base_url: Optional[str] = None) -> str:
    quoted_file = "/".join(urllib.parse.quote(seg, safe="") for seg in filename.split("/"))
    if base_url:
        root = base_url.rstrip("/")
        return f"{root}/{repo_id}/resolve/{revision}/{quoted_file}"
    try:
        from huggingface_hub import hf_hub_url

        return hf_hub_url(repo_id=repo_id, filename=filename, revision=revision)
    except Exception:
        return f"https://huggingface.co/{repo_id}/resolve/{revision}/{quoted_file}"


def _http_range_fetch_bytes(
    url: str,
    start_byte: int,
    end_byte_inclusive: int,
    *,
    hf_token: Optional[str] = None,
    timeout_s: float = 120.0,
    allow_short_eof: bool = False,
) -> bytes:
    if start_byte < 0 or end_byte_inclusive < start_byte:
        raise ValueError(f"Invalid HTTP byte range: {start_byte}..{end_byte_inclusive}")
    expected_len = end_byte_inclusive - start_byte + 1
    headers: Dict[str, str] = {
        "Range": f"bytes={start_byte}-{end_byte_inclusive}",
        "User-Agent": "nagi-quant-law36-range-fetcher/1.0",
    }
    tok = (hf_token if hf_token is not None else os.environ.get("HF_TOKEN", "")).strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    opener = urllib.request.build_opener(_RangePreservingRedirectHandler())
    req = urllib.request.Request(url, headers=headers, method="GET")
    with opener.open(req, timeout=timeout_s) as resp:
        status = getattr(resp, "status", None) or resp.getcode()
        if status == 200:
            if start_byte > 0:
                raise RuntimeError(
                    f"Server ignored HTTP Range header (returned HTTP 200 for bytes={start_byte}-{end_byte_inclusive})"
                )
            data = resp.read(expected_len)
        elif status == 206:
            chunks: List[bytes] = []
            rem = expected_len
            while rem > 0:
                buf = resp.read(min(rem, 4 * 1024 * 1024))
                if not buf:
                    break
                chunks.append(buf)
                rem -= len(buf)
            data = b"".join(chunks)
        else:
            raise RuntimeError(f"Unexpected HTTP status {status} for Range {start_byte}-{end_byte_inclusive} on {url}")

    if not allow_short_eof and len(data) != expected_len:
        raise ValueError(
            f"Truncated HTTP Range response for {url} [{start_byte}..{end_byte_inclusive}]: "
            f"got {len(data)} B, expected {expected_len} B"
        )
    return data


def coalesce_tensor_byte_ranges(
    infos: Sequence[GGUFTensorInfo],
    *,
    max_gap_bytes: int = 4096,
    max_span_bytes: int = 64 * 1024 * 1024,
) -> List[Tuple[int, int, List[GGUFTensorInfo]]]:
    """Coalesce contiguous/near-adjacent tensor slices into `(start, end_inclusive, [infos])` spans."""
    if not infos:
        return []
    ordered = sorted(infos, key=lambda t: t.data_offset)
    groups: List[Tuple[int, int, List[GGUFTensorInfo]]] = []
    cur_start = ordered[0].data_offset
    cur_end = ordered[0].data_offset + ordered[0].n_bytes - 1
    cur_list: List[GGUFTensorInfo] = [ordered[0]]

    for ti in ordered[1:]:
        t_start = ti.data_offset
        t_end = ti.data_offset + ti.n_bytes - 1
        gap = t_start - (cur_end + 1)
        merged_len = t_end - cur_start + 1
        if gap <= max_gap_bytes and merged_len <= max_span_bytes:
            cur_end = max(cur_end, t_end)
            cur_list.append(ti)
        else:
            groups.append((cur_start, cur_end, cur_list))
            cur_start, cur_end, cur_list = t_start, t_end, [ti]
    groups.append((cur_start, cur_end, cur_list))
    return groups


def fetch_hf_gguf_tensors_via_http_range(
    repo_id: str = DEFAULT_UD_Q4_REPO_ID,
    filename: str = DEFAULT_UD_Q4_FILENAME,
    tensor_names: Sequence[str] = tuple(sorted(DONOR2_UD_Q4_150_SET)),
    cache_dir: Union[str, Path] = "/tmp/qwen4_law36_ud_q4_slices",
    *,
    revision: str = "main",
    hf_token: Optional[str] = None,
    base_url: Optional[str] = None,
    header_range_bytes: int = DEFAULT_HTTP_HEADER_RANGE_BYTES,
    max_gap_bytes: int = 4096,
    max_span_bytes: int = 64 * 1024 * 1024,
    expected_specs: Optional[Mapping[str, Tuple[int, int]]] = None,
    timeout_s: float = 120.0,
) -> Dict[str, FetchedTensorSlice]:
    """Fetch exact tensor binary slices from a remote HF GGUF v3 Shard-1 via HTTP `Range`.

    1. Reuses verified local slice cache (`slices.pack` + `slices_manifest.json`) in `cache_dir` if present.
    2. Otherwise fetches first `16 MiB` (`Range: bytes=0-16777215`), automatically falling back from bare
       `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` to `UD-Q4_K_XL/<filename>` if HF returns HTTP 404.
    3. Parses the exact `911`-tensor GGUF header + `data_start_bytes`, coalesces contiguous tensor spans
       (merging each layer's 3 contiguous `ffn_{gate,up,down}_shexp.weight` into 1 range request),
       streams ONLY the requested slices into `slices.pack`, and verifies exact `qtype_id` + `n_bytes`.
    """
    req_names = list(dict.fromkeys(tensor_names))
    if not req_names:
        return {}

    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    pack_path = cdir / "slices.pack"
    manifest_path = cdir / "slices_manifest.json"

    if pack_path.is_file() and manifest_path.is_file():
        try:
            cached_meta = json.loads(manifest_path.read_text(encoding="utf-8"))
            entries = cached_meta.get("tensors") or {}
            pack_sz = pack_path.stat().st_size
            if cached_meta.get("repo_id") == repo_id and all(nm in entries for nm in req_names):
                reused: Dict[str, FetchedTensorSlice] = {}
                valid_cache = True
                for nm in req_names:
                    em = entries[nm]
                    coff = int(em["cache_offset"])
                    nb = int(em["n_bytes"])
                    qid = int(em["qtype_id"])
                    if coff < 0 or coff + nb > pack_sz:
                        valid_cache = False
                        break
                    if expected_specs and nm in expected_specs:
                        exp_q, exp_nb = expected_specs[nm]
                        if qid != int(exp_q) or nb != int(exp_nb):
                            raise ValueError(
                                f"Cached Donor-2 tensor {nm!r} mismatch: got ({qtype_name(qid)}, {nb} B) "
                                f"!= expected ({qtype_name(exp_q)}, {exp_nb} B)"
                            )
                    reused[nm] = FetchedTensorSlice(
                        name=nm,
                        qtype_id=qid,
                        dims_gguf=tuple(int(d) for d in em["dims_gguf"]),
                        n_elements=int(em["n_elements"]),
                        n_bytes=nb,
                        remote_data_offset=int(em["remote_data_offset"]),
                        cache_path=pack_path,
                        cache_offset=coff,
                        sha256=str(em["sha256"]),
                    )
                if valid_cache:
                    return reused
        except ValueError:
            raise
        except Exception:
            pass

    # Candidate HF filenames: try caller's exact filename first; on HTTP 404 for bare split shard,
    # try Unsloth's standard `<UD-TAG>/<filename>` subfolder layout.
    candidate_filenames = [filename]
    if "/" not in filename:
        m_sub = re.search(r"-(UD-[A-Za-z0-9_]+)-\d{5}-of-\d{5}\.gguf$", filename)
        if m_sub:
            candidate_filenames.append(f"{m_sub.group(1)}/{filename}")

    resolved_filename = filename
    resolved_url = ""
    hdr_bytes = b""
    hdr_span = max(65536, int(header_range_bytes))
    last_err: Optional[Exception] = None
    for cand_fn in candidate_filenames:
        cand_url = _build_hf_resolve_url(repo_id, cand_fn, revision=revision, base_url=base_url)
        try:
            hdr_bytes = _http_range_fetch_bytes(
                cand_url,
                0,
                hdr_span - 1,
                hf_token=hf_token,
                timeout_s=timeout_s,
                allow_short_eof=True,
            )
            resolved_filename = cand_fn
            resolved_url = cand_url
            break
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 404 and cand_fn != candidate_filenames[-1]:
                continue
            raise
    if not resolved_url:
        raise RuntimeError(f"Failed to resolve remote GGUF {repo_id}:{filename}: {last_err}")

    try:
        hdr = parse_gguf_header_from_stream(io.BytesIO(hdr_bytes))
    except IncompleteGGUFHeaderError:
        more = _http_range_fetch_bytes(
            resolved_url,
            len(hdr_bytes),
            len(hdr_bytes) + hdr_span - 1,
            hf_token=hf_token,
            timeout_s=timeout_s,
            allow_short_eof=True,
        )
        hdr = parse_gguf_header_from_stream(io.BytesIO(hdr_bytes + more))

    missing = [nm for nm in req_names if nm not in hdr.tensors]
    if missing:
        raise ValueError(
            f"Remote GGUF {repo_id}:{resolved_filename} missing {len(missing)} requested tensor(s): {missing[:5]}"
        )

    req_infos: List[GGUFTensorInfo] = []
    for nm in req_names:
        ti = hdr.tensors[nm]
        if expected_specs and nm in expected_specs:
            exp_q, exp_nb = expected_specs[nm]
            if ti.qtype_id != int(exp_q) or ti.n_bytes != int(exp_nb):
                raise ValueError(
                    f"Remote Donor-2 tensor {nm!r} spec mismatch: remote=({qtype_name(ti.qtype_id)}, {ti.n_bytes} B) "
                    f"!= expected=({qtype_name(exp_q)}, {exp_nb} B)"
                )
        req_infos.append(ti)

    coalesced = coalesce_tensor_byte_ranges(
        req_infos, max_gap_bytes=max_gap_bytes, max_span_bytes=max_span_bytes
    )

    tmp_pack = pack_path.with_suffix(".pack.part")
    out_slices: Dict[str, FetchedTensorSlice] = {}
    manifest_tensors: Dict[str, Any] = {}

    with open(tmp_pack, "wb") as fpack:
        for span_start, span_end, span_infos in coalesced:
            span_blob = _http_range_fetch_bytes(
                resolved_url,
                span_start,
                span_end,
                hf_token=hf_token,
                timeout_s=timeout_s,
                allow_short_eof=False,
            )
            mv = memoryview(span_blob)
            for ti in span_infos:
                rel_s = ti.data_offset - span_start
                rel_e = rel_s + ti.n_bytes
                if rel_s < 0 or rel_e > len(mv):
                    raise ValueError(
                        f"Coalesced span [{span_start}..{span_end}] out of bounds for {ti.name!r}"
                    )
                tslice = mv[rel_s:rel_e]
                if len(tslice) != ti.n_bytes:
                    raise ValueError(
                        f"Extracted slice size mismatch for {ti.name!r}: {len(tslice)} != {ti.n_bytes}"
                    )
                digest = hashlib.sha256(tslice).hexdigest()
                coff = fpack.tell()
                fpack.write(tslice)
                rec = FetchedTensorSlice(
                    name=ti.name,
                    qtype_id=ti.qtype_id,
                    dims_gguf=ti.dims_gguf,
                    n_elements=ti.n_elements,
                    n_bytes=ti.n_bytes,
                    remote_data_offset=ti.data_offset,
                    cache_path=pack_path,
                    cache_offset=coff,
                    sha256=digest,
                )
                out_slices[ti.name] = rec
                manifest_tensors[ti.name] = {
                    "qtype_id": rec.qtype_id,
                    "qtype": qtype_name(rec.qtype_id),
                    "dims_gguf": list(rec.dims_gguf),
                    "n_elements": rec.n_elements,
                    "n_bytes": rec.n_bytes,
                    "remote_data_offset": rec.remote_data_offset,
                    "cache_offset": rec.cache_offset,
                    "sha256": rec.sha256,
                }
            del mv
            del span_blob

    os.replace(tmp_pack, pack_path)
    tmp_man = manifest_path.with_suffix(".json.part")
    tmp_man.write_text(
        json.dumps(
            {
                "repo_id": repo_id,
                "resolved_filename": resolved_filename,
                "n_remote_tensors": hdr.n_tensors,
                "remote_data_start_bytes": hdr.data_start_bytes,
                "n_http_range_requests_for_payload": len(coalesced),
                "total_fetched_tensor_bytes": sum(s.n_bytes for s in out_slices.values()),
                "tensors": manifest_tensors,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(tmp_man, manifest_path)
    return {nm: out_slices[nm] for nm in req_names}


# ---------------------------------------------------------------------------
# 4. Law-36 Graft Plan Builder, Streaming 8-MiB Writer & Post-Write Verifier
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GraftTensorAssignment:
    name: str
    family: str
    source_kind: str  # "base" | "ud_q2_k_xl" | "ud_q4_k_xl"
    qtype_id: int
    dims_gguf: Tuple[int, ...]
    n_elements: int
    n_bytes: int
    dst_rel_offset: int
    dst_data_offset: int
    src_path: Optional[Path]
    src_offset: int
    raw_bytes: Optional[bytes] = field(default=None, repr=False)


@dataclass
class Law36GraftPlan:
    mode: str
    base_path: Path
    ud_q2_k_xl_path: Path
    base_header: GGUFHeaderParsed
    assignments: List[GraftTensorAssignment]
    counts_by_source: Dict[str, int]
    bytes_by_source: Dict[str, int]
    counts_by_family: Dict[str, int]
    bytes_by_family: Dict[str, int]
    strict_production: bool


def _is_production_scale_header(hdr: GGUFHeaderParsed) -> bool:
    te = hdr.tensors.get("token_embd.weight")
    return bool(te is not None and te.dims_gguf == (2048, 248320))


def _coerce_donor2_entry(
    name: str,
    entry: Union[FetchedTensorSlice, bytes, bytearray, memoryview, Tuple[Union[str, Path], int, int]],
    base_info: GGUFTensorInfo,
) -> Tuple[int, Tuple[int, ...], int, Optional[Path], int, Optional[bytes]]:
    if isinstance(entry, FetchedTensorSlice):
        return (
            int(entry.qtype_id),
            tuple(entry.dims_gguf),
            int(entry.n_bytes),
            Path(entry.cache_path),
            int(entry.cache_offset),
            None,
        )
    if isinstance(entry, (bytes, bytearray, memoryview)):
        raw = bytes(entry)
        return (
            int(base_info.qtype_id),
            tuple(base_info.dims_gguf),
            len(raw),
            None,
            0,
            raw,
        )
    if isinstance(entry, tuple) and len(entry) == 3:
        sp, soff, snb = entry
        return (
            int(base_info.qtype_id),
            tuple(base_info.dims_gguf),
            int(snb),
            Path(sp),
            int(soff),
            None,
        )
    raise TypeError(f"Unsupported ud_q4_range_dict entry type for {name!r}: {type(entry)!r}")


def build_law36_graft_plan(
    base_nagi_iq4_path: Union[str, Path],
    ud_q2_k_xl_path: Union[str, Path],
    *,
    mode: str = "g2_ud4bit",
    ud_q4_range_dict: Optional[Mapping[str, Any]] = None,
    strict_production: Optional[bool] = None,
) -> Law36GraftPlan:
    """Build & fail-closed validate the exact 911-tensor Law-36 graft plan (`+0 B` delta, `0` downgrades)."""
    if mode not in VALID_GRAFT_MODES:
        raise ValueError(f"Invalid graft mode {mode!r}; expected one of {VALID_GRAFT_MODES}")

    base_p = Path(base_nagi_iq4_path)
    donor1_p = Path(ud_q2_k_xl_path)
    base_hdr = parse_gguf_header_file(base_p)
    donor1_hdr = parse_gguf_header_file(donor1_p)

    base_actual_size = int(base_p.stat().st_size)
    if base_actual_size != base_hdr.projected_file_bytes:
        raise ValueError(
            f"Base GGUF {base_p} size {base_actual_size} != header projected {base_hdr.projected_file_bytes}"
        )

    is_prod = _is_production_scale_header(base_hdr) if strict_production is None else bool(strict_production)
    if is_prod:
        if base_actual_size != EXPECTED_NAGI_IQ4_XS_BYTES:
            raise ValueError(
                f"Base GGUF byte size {base_actual_size:,} != expected {EXPECTED_NAGI_IQ4_XS_BYTES:,}"
            )
        if base_hdr.n_tensors != EXPECTED_N_TENSORS:
            raise ValueError(f"Base GGUF n_tensors={base_hdr.n_tensors} != expected {EXPECTED_N_TENSORS}")
        if base_hdr.n_kv != EXPECTED_N_KV:
            raise ValueError(f"Base GGUF n_kv={base_hdr.n_kv} != expected {EXPECTED_N_KV}")
        if base_hdr.data_start_bytes != EXPECTED_DATA_START_BYTES:
            raise ValueError(
                f"Base GGUF data_start_bytes={base_hdr.data_start_bytes} != expected {EXPECTED_DATA_START_BYTES}"
            )
        if base_hdr.inter_tensor_padding_bytes != 0:
            raise ValueError(
                f"Base GGUF inter_tensor_padding_bytes={base_hdr.inter_tensor_padding_bytes} != 0"
            )
        ft = int(base_hdr.kv.get("general.file_type", -1))
        if ft != EXPECTED_FILE_TYPE_IQ4_XS:
            raise ValueError(f"Base GGUF general.file_type={ft} != expected {EXPECTED_FILE_TYPE_IQ4_XS}")

    if mode == "g2_ud4bit" and ud_q4_range_dict is None:
        raise ValueError("ud_q4_range_dict is required when mode='g2_ud4bit'")

    # Order strictly by manifest rel_offset (and verify header order matches offset order)
    ordered_base_infos = sorted(base_hdr.tensors.values(), key=lambda t: t.rel_offset)
    if [t.name for t in ordered_base_infos] != base_hdr.tensor_order:
        raise ValueError("Base GGUF tensor directory is not sorted in monotonic offset order")

    assignments: List[GraftTensorAssignment] = []
    counts_by_source: Dict[str, int] = {"base": 0, "ud_q2_k_xl": 0, "ud_q4_k_xl": 0}
    bytes_by_source: Dict[str, int] = {"base": 0, "ud_q2_k_xl": 0, "ud_q4_k_xl": 0}
    counts_by_family: Dict[str, int] = {}
    bytes_by_family: Dict[str, int] = {}

    for binfo in ordered_base_infos:
        nm = binfo.name
        fam = classify_law36_tensor_family(nm)

        if mode == "g2_ud4bit":
            if nm in DONOR1_UD_Q2_261_SET:
                src_kind = "ud_q2_k_xl"
            elif nm in DONOR2_UD_Q4_150_SET:
                src_kind = "ud_q4_k_xl"
            else:
                src_kind = "base"
        else:  # g1_cache_only
            if nm in G1_DONOR1_291_SET:
                src_kind = "ud_q2_k_xl"
            else:
                src_kind = "base"

        # Hard protection invariants: NEVER graft token_embd, blk.40.*, or 120 routed MoE tensors!
        if nm == "token_embd.weight" or nm.startswith("blk.40.") or nm in ROUTED_MOE_120_SET:
            if src_kind != "base":
                raise AssertionError(f"Protected tensor {nm!r} illegally routed to {src_kind!r}")

        if src_kind == "base":
            asgn = GraftTensorAssignment(
                name=nm,
                family=fam,
                source_kind="base",
                qtype_id=binfo.qtype_id,
                dims_gguf=binfo.dims_gguf,
                n_elements=binfo.n_elements,
                n_bytes=binfo.n_bytes,
                dst_rel_offset=binfo.rel_offset,
                dst_data_offset=binfo.data_offset,
                src_path=base_p,
                src_offset=binfo.data_offset,
                raw_bytes=None,
            )
        elif src_kind == "ud_q2_k_xl":
            if nm not in donor1_hdr.tensors:
                raise ValueError(f"Donor-1 (UD-Q2_K_XL) is missing required grafted tensor {nm!r}")
            d1 = donor1_hdr.tensors[nm]
            if d1.qtype_id != binfo.qtype_id:
                raise ValueError(
                    f"Donor-1 qtype mismatch on {nm!r}: donor={qtype_name(d1.qtype_id)} (id={d1.qtype_id}) "
                    f"!= base={qtype_name(binfo.qtype_id)} (id={binfo.qtype_id})"
                )
            if qtype_precision_rank(d1.qtype_id) < qtype_precision_rank(binfo.qtype_id):
                raise ValueError(f"Donor-1 qtype downgrade refused on {nm!r}")
            if d1.dims_gguf != binfo.dims_gguf:
                raise ValueError(
                    f"Donor-1 dims mismatch on {nm!r}: donor={d1.dims_gguf} != base={binfo.dims_gguf}"
                )
            if d1.n_bytes != binfo.n_bytes:
                raise ValueError(
                    f"Donor-1 byte-size mismatch on {nm!r}: donor={d1.n_bytes} B != base={binfo.n_bytes} B"
                )
            asgn = GraftTensorAssignment(
                name=nm,
                family=fam,
                source_kind="ud_q2_k_xl",
                qtype_id=binfo.qtype_id,
                dims_gguf=binfo.dims_gguf,
                n_elements=binfo.n_elements,
                n_bytes=binfo.n_bytes,
                dst_rel_offset=binfo.rel_offset,
                dst_data_offset=binfo.data_offset,
                src_path=donor1_p,
                src_offset=d1.data_offset,
                raw_bytes=None,
            )
        else:
            assert ud_q4_range_dict is not None
            if nm not in ud_q4_range_dict:
                raise ValueError(f"Donor-2 (UD-Q4_K_XL range dict) is missing required tensor {nm!r}")
            d2_q, d2_dims, d2_nb, d2_path, d2_off, d2_raw = _coerce_donor2_entry(
                nm, ud_q4_range_dict[nm], binfo
            )
            if d2_q != binfo.qtype_id:
                raise ValueError(
                    f"Donor-2 qtype mismatch on {nm!r}: donor={qtype_name(d2_q)} (id={d2_q}) "
                    f"!= base={qtype_name(binfo.qtype_id)} (id={binfo.qtype_id})"
                )
            if qtype_precision_rank(d2_q) < qtype_precision_rank(binfo.qtype_id):
                raise ValueError(f"Donor-2 qtype downgrade refused on {nm!r}")
            if d2_dims != binfo.dims_gguf:
                raise ValueError(
                    f"Donor-2 dims mismatch on {nm!r}: donor={d2_dims} != base={binfo.dims_gguf}"
                )
            if d2_nb != binfo.n_bytes:
                raise ValueError(
                    f"Donor-2 byte-size mismatch on {nm!r}: donor={d2_nb} B != base={binfo.n_bytes} B"
                )
            asgn = GraftTensorAssignment(
                name=nm,
                family=fam,
                source_kind="ud_q4_k_xl",
                qtype_id=binfo.qtype_id,
                dims_gguf=binfo.dims_gguf,
                n_elements=binfo.n_elements,
                n_bytes=binfo.n_bytes,
                dst_rel_offset=binfo.rel_offset,
                dst_data_offset=binfo.data_offset,
                src_path=d2_path,
                src_offset=d2_off,
                raw_bytes=d2_raw,
            )

        assignments.append(asgn)
        counts_by_source[asgn.source_kind] += 1
        bytes_by_source[asgn.source_kind] += asgn.n_bytes
        counts_by_family[fam] = counts_by_family.get(fam, 0) + 1
        bytes_by_family[fam] = bytes_by_family.get(fam, 0) + asgn.n_bytes

    if base_hdr.n_tensors == EXPECTED_N_TENSORS:
        if mode == "g2_ud4bit":
            if counts_by_source != {"base": 500, "ud_q2_k_xl": 261, "ud_q4_k_xl": 150}:
                raise ValueError(f"Unexpected g2_ud4bit tensor source counts: {counts_by_source}")
        else:
            if counts_by_source != {"base": 620, "ud_q2_k_xl": 291, "ud_q4_k_xl": 0}:
                raise ValueError(f"Unexpected g1_cache_only tensor source counts: {counts_by_source}")

    if is_prod:
        if bytes_by_family.get("keep_base_routed_moe_120") != PRODUCTION_FAMILY_BYTES["routed_moe_120"]:
            raise ValueError(
                f"Routed MoE byte total {bytes_by_family.get('keep_base_routed_moe_120')} "
                f"!= {PRODUCTION_FAMILY_BYTES['routed_moe_120']}"
            )
        if bytes_by_family.get("keep_base_token_embd") != PRODUCTION_FAMILY_BYTES["token_embd_1"]:
            raise ValueError("token_embd.weight byte total mismatch")
        if mode == "g2_ud4bit":
            if bytes_by_source["ud_q2_k_xl"] != PRODUCTION_FAMILY_BYTES["donor1_261_total"]:
                raise ValueError(
                    f"Donor-1 byte total {bytes_by_source['ud_q2_k_xl']} != {PRODUCTION_FAMILY_BYTES['donor1_261_total']}"
                )
            if bytes_by_source["ud_q4_k_xl"] != PRODUCTION_FAMILY_BYTES["donor2_150_total"]:
                raise ValueError(
                    f"Donor-2 byte total {bytes_by_source['ud_q4_k_xl']} != {PRODUCTION_FAMILY_BYTES['donor2_150_total']}"
                )

    return Law36GraftPlan(
        mode=mode,
        base_path=base_p,
        ud_q2_k_xl_path=donor1_p,
        base_header=base_hdr,
        assignments=assignments,
        counts_by_source=counts_by_source,
        bytes_by_source=bytes_by_source,
        counts_by_family=counts_by_family,
        bytes_by_family=bytes_by_family,
        strict_production=is_prod,
    )


def stream_graft_qwen4_shard1(
    base_nagi_iq4_path: Union[str, Path],
    ud_q2_k_xl_path: Union[str, Path],
    dst_gguf_path: Union[str, Path],
    *,
    mode: str = "g2_ud4bit",
    ud_q4_range_dict: Optional[Mapping[str, Any]] = None,
    ud_q4_repo_id: str = DEFAULT_UD_Q4_REPO_ID,
    ud_q4_filename: str = DEFAULT_UD_Q4_FILENAME,
    ud_q4_cache_dir: Optional[Union[str, Path]] = None,
    chunk_bytes: int = DEFAULT_STREAM_CHUNK_BYTES,
    strict_production: Optional[bool] = None,
    verify: bool = True,
) -> Dict[str, Any]:
    """Stream-graft Qwen4-35B-A3B Shard-1 in `8 MiB` chunks with on-the-fly SHA256 and `+0 B` delta."""
    base_p = Path(base_nagi_iq4_path)
    donor1_p = Path(ud_q2_k_xl_path)
    dst_p = Path(dst_gguf_path)
    if dst_p.resolve() in (base_p.resolve(), donor1_p.resolve()):
        raise ValueError("dst_gguf_path must not overwrite base_nagi_iq4_path or ud_q2_k_xl_path in place")

    eff_q4_dict = ud_q4_range_dict
    if mode == "g2_ud4bit" and eff_q4_dict is None:
        base_hdr_pre = parse_gguf_header_file(base_p)
        expected_q4_specs = {
            nm: (base_hdr_pre.tensors[nm].qtype_id, base_hdr_pre.tensors[nm].n_bytes)
            for nm in sorted(DONOR2_UD_Q4_150_SET)
            if nm in base_hdr_pre.tensors
        }
        eff_q4_dict = fetch_hf_gguf_tensors_via_http_range(
            repo_id=ud_q4_repo_id,
            filename=ud_q4_filename,
            tensor_names=tuple(sorted(expected_q4_specs.keys())),
            cache_dir=ud_q4_cache_dir or (dst_p.parent / "_ud_q4_k_xl_range_cache"),
            expected_specs=expected_q4_specs,
        )

    plan = build_law36_graft_plan(
        base_p,
        donor1_p,
        mode=mode,
        ud_q4_range_dict=eff_q4_dict,
        strict_production=strict_production,
    )

    slab = max(65536, int(chunk_bytes))
    expected_total_bytes = int(base_p.stat().st_size)
    data_start = plan.base_header.data_start_bytes

    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_p.with_suffix(dst_p.suffix + ".part")
    file_hasher = hashlib.sha256()
    header_hasher = hashlib.sha256()
    open_handles: Dict[Path, BinaryIO] = {}

    try:
        open_handles[base_p] = open(base_p, "rb")
        fbase = open_handles[base_p]
        with open(tmp_dst, "wb") as fout:
            # 1. Copy [0 .. data_start_bytes) verbatim from base_nagi_iq4_path
            fbase.seek(0)
            rem_hdr = data_start
            while rem_hdr > 0:
                buf = fbase.read(min(rem_hdr, slab))
                if not buf:
                    raise EOFError(f"Unexpected EOF reading base GGUF header at {fout.tell()}")
                fout.write(buf)
                file_hasher.update(buf)
                header_hasher.update(buf)
                rem_hdr -= len(buf)

            # 2. Stream all 911 tensors in exact manifest offset order (8 MiB chunks)
            for asgn in plan.assignments:
                cur_pos = fout.tell()
                if asgn.dst_data_offset > cur_pos:
                    # Copy any alignment gap bytes verbatim from base (0 B on production Qwen4)
                    gap = asgn.dst_data_offset - cur_pos
                    fbase.seek(cur_pos)
                    gbuf = fbase.read(gap)
                    if len(gbuf) != gap:
                        raise EOFError("Unexpected EOF copying alignment gap from base GGUF")
                    fout.write(gbuf)
                    file_hasher.update(gbuf)
                elif asgn.dst_data_offset < cur_pos:
                    raise RuntimeError(
                        f"Offset overlap streaming {asgn.name!r}: cur={cur_pos} > target={asgn.dst_data_offset}"
                    )

                if asgn.raw_bytes is not None:
                    mv = memoryview(asgn.raw_bytes)
                    for off in range(0, len(mv), slab):
                        sub = mv[off : off + slab]
                        fout.write(sub)
                        file_hasher.update(sub)
                else:
                    assert asgn.src_path is not None
                    sp = asgn.src_path
                    if sp not in open_handles:
                        open_handles[sp] = open(sp, "rb")
                    fsrc = open_handles[sp]
                    fsrc.seek(asgn.src_offset)
                    rem = asgn.n_bytes
                    while rem > 0:
                        buf = fsrc.read(min(rem, slab))
                        if not buf:
                            raise EOFError(
                                f"Unexpected EOF streaming {asgn.name!r} from {sp} ({rem} B remaining)"
                            )
                        fout.write(buf)
                        file_hasher.update(buf)
                        rem -= len(buf)

            # 3. Copy any trailing alignment bytes verbatim from base (0 B on production Qwen4)
            end_pos = fout.tell()
            if expected_total_bytes > end_pos:
                tail_len = expected_total_bytes - end_pos
                fbase.seek(end_pos)
                tbuf = fbase.read(tail_len)
                if len(tbuf) != tail_len:
                    raise EOFError("Unexpected EOF reading trailing alignment bytes from base GGUF")
                fout.write(tbuf)
                file_hasher.update(tbuf)
    except Exception:
        try:
            if tmp_dst.exists():
                os.unlink(tmp_dst)
        except OSError:
            pass
        raise
    finally:
        for fh in open_handles.values():
            try:
                fh.close()
            except OSError:
                pass

    os.replace(tmp_dst, dst_p)
    out_bytes = int(dst_p.stat().st_size)
    if out_bytes != expected_total_bytes:
        raise RuntimeError(f"Grafted GGUF byte size {out_bytes} != expected {expected_total_bytes}")

    result: Dict[str, Any] = {
        "mode": mode,
        "dst_path": str(dst_p),
        "base_path": str(base_p),
        "ud_q2_k_xl_path": str(donor1_p),
        "bytes": out_bytes,
        "gib": round(out_bytes / (1024.0**3), 6),
        "byte_delta_vs_base": out_bytes - expected_total_bytes,
        "byte_delta_vs_unsloth_ud_iq4_xs": out_bytes - UNSLOTH_UD_IQ4_XS_BYTES,
        "sha256": file_hasher.hexdigest(),
        "header_sha256": header_hasher.hexdigest(),
        "n_tensors": plan.base_header.n_tensors,
        "n_kv": plan.base_header.n_kv,
        "data_start_bytes": data_start,
        "counts_by_source": dict(plan.counts_by_source),
        "bytes_by_source": dict(plan.bytes_by_source),
        "counts_by_family": dict(plan.counts_by_family),
        "bytes_by_family": dict(plan.bytes_by_family),
    }
    if verify:
        result["verification"] = verify_grafted_qwen4_shard1(
            dst_p,
            base_p,
            donor1_p,
            mode=mode,
            ud_q4_range_dict=eff_q4_dict,
            strict_production=plan.strict_production,
        )
    return result


def _dequantize_raw_prefix_fp32(raw_bytes: bytes, qtype_id: int) -> np.ndarray:
    """Dequantize a block-aligned byte slice of any Shard-1 tensor to 1D FP32 numpy array."""
    u8 = np.frombuffer(raw_bytes, dtype=np.uint8).copy()
    if qtype_id == TYPE_F32:
        return u8.view(np.float32)
    if qtype_id == TYPE_F16:
        return u8.view(np.float16).astype(np.float32)
    if qtype_id == TYPE_BF16:
        return (u8.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    bsz, bbytes = BLOCK_SPECS_ALL[qtype_id]
    assert u8.size % bbytes == 0, f"Slice len {u8.size} not a multiple of block_bytes={bbytes}"
    blocks = u8.reshape(-1, bbytes)
    return dequantize_blocks_any(blocks, qtype_id).reshape(-1)


def _read_multi_window_slices(f: BinaryIO, offset: int, n_bytes: int, window_bytes: int) -> bytes:
    """Read deterministic head + mid + tail block-aligned slices (100% of tensor when `n_bytes <= 3 * window_bytes`)."""
    if window_bytes <= 0 or n_bytes <= 3 * window_bytes:
        f.seek(offset)
        data = f.read(n_bytes)
        if len(data) != n_bytes:
            raise EOFError(f"Short read at offset={offset}: got {len(data)} != {n_bytes}")
        return data
    mid_off = offset + ((n_bytes - window_bytes) // 2)
    tail_off = offset + n_bytes - window_bytes
    parts: List[bytes] = []
    for pos in (offset, mid_off, tail_off):
        f.seek(pos)
        buf = f.read(window_bytes)
        if len(buf) != window_bytes:
            raise EOFError(f"Short window read at offset={pos}: got {len(buf)} != {window_bytes}")
        parts.append(buf)
    return b"".join(parts)


def _read_block_aligned_prefix(
    f: BinaryIO, info: GGUFTensorInfo, max_blocks: int = 256
) -> bytes:
    bsz, bbytes = BLOCK_SPECS_ALL[info.qtype_id]
    total_blocks = info.n_bytes // bbytes
    take_blocks = min(total_blocks, max(1, int(max_blocks)))
    take_bytes = take_blocks * bbytes
    f.seek(info.data_offset)
    buf = f.read(take_bytes)
    if len(buf) != take_bytes:
        raise EOFError(f"Short dequant prefix read for {info.name!r}")
    return buf


def _read_donor2_window_and_prefix(
    entry: Any,
    info: GGUFTensorInfo,
    window_bytes: int,
    max_blocks: int = 256,
) -> Tuple[bytes, bytes]:
    _, _, d_nb, d_path, d_off, d_raw = _coerce_donor2_entry(info.name, entry, info)
    if d_nb != info.n_bytes:
        raise ValueError(f"Donor-2 byte length mismatch for {info.name!r}: {d_nb} != {info.n_bytes}")
    _, bbytes = BLOCK_SPECS_ALL[info.qtype_id]
    take_bytes = min(info.n_bytes, max(1, int(max_blocks)) * bbytes)
    if d_raw is not None:
        bio = io.BytesIO(d_raw)
        return _read_multi_window_slices(bio, 0, d_nb, window_bytes), d_raw[:take_bytes]
    assert d_path is not None
    with open(d_path, "rb") as fd:
        win = _read_multi_window_slices(fd, d_off, d_nb, window_bytes)
        fd.seek(d_off)
        pref = fd.read(take_bytes)
    return win, pref


def verify_grafted_qwen4_shard1(
    grafted_gguf_path: Union[str, Path],
    base_nagi_iq4_path: Union[str, Path],
    ud_q2_k_xl_path: Union[str, Path],
    *,
    mode: str = "g2_ud4bit",
    ud_q4_range_dict: Optional[Mapping[str, Any]] = None,
    strict_production: Optional[bool] = None,
    moe_window_bytes: int = 256 * 1024,
) -> Dict[str, Any]:
    """Re-parse grafted GGUF binary header & verify zero downgrades, `+0 B` delta, MoE SHA256, and UD 3.5 diffs."""
    if mode not in VALID_GRAFT_MODES:
        raise ValueError(f"Invalid graft mode {mode!r}; expected one of {VALID_GRAFT_MODES}")

    out_p = Path(grafted_gguf_path)
    base_p = Path(base_nagi_iq4_path)
    d1_p = Path(ud_q2_k_xl_path)

    out_hdr = parse_gguf_header_file(out_p)
    base_hdr = parse_gguf_header_file(base_p)
    d1_hdr = parse_gguf_header_file(d1_p)

    out_size = int(out_p.stat().st_size)
    base_size = int(base_p.stat().st_size)
    is_prod = _is_production_scale_header(base_hdr) if strict_production is None else bool(strict_production)

    if out_size != base_size:
        raise ValueError(f"File size delta is non-zero: out={out_size} != base={base_size}")
    if out_hdr.n_tensors != base_hdr.n_tensors:
        raise ValueError(f"n_tensors mismatch: out={out_hdr.n_tensors} != base={base_hdr.n_tensors}")
    if out_hdr.n_kv != base_hdr.n_kv:
        raise ValueError(f"n_kv mismatch: out={out_hdr.n_kv} != base={base_hdr.n_kv}")
    if out_hdr.data_start_bytes != base_hdr.data_start_bytes:
        raise ValueError(
            f"data_start_bytes mismatch: out={out_hdr.data_start_bytes} != base={base_hdr.data_start_bytes}"
        )
    if out_hdr.tensor_order != base_hdr.tensor_order:
        raise ValueError("Output GGUF tensor manifest order diverged from base GGUF")

    if is_prod:
        if out_size != EXPECTED_NAGI_IQ4_XS_BYTES or out_size > UNSLOTH_UD_IQ4_XS_BYTES:
            raise ValueError(
                f"Production size check failed: out_size={out_size:,} "
                f"(expected {EXPECTED_NAGI_IQ4_XS_BYTES:,} <= {UNSLOTH_UD_IQ4_XS_BYTES:,})"
            )
        if out_hdr.n_tensors != EXPECTED_N_TENSORS:
            raise ValueError(f"Production n_tensors={out_hdr.n_tensors} != {EXPECTED_N_TENSORS}")
        if out_hdr.n_kv != EXPECTED_N_KV:
            raise ValueError(f"Production n_kv={out_hdr.n_kv} != {EXPECTED_N_KV}")
        if out_hdr.data_start_bytes != EXPECTED_DATA_START_BYTES:
            raise ValueError(
                f"Production data_start_bytes={out_hdr.data_start_bytes} != {EXPECTED_DATA_START_BYTES}"
            )
        if out_hdr.inter_tensor_padding_bytes != 0:
            raise ValueError(
                f"Production inter_tensor_padding_bytes={out_hdr.inter_tensor_padding_bytes} != 0"
            )
        if int(out_hdr.kv.get("general.file_type", -1)) != EXPECTED_FILE_TYPE_IQ4_XS:
            raise ValueError(
                f"Production general.file_type={out_hdr.kv.get('general.file_type')} != {EXPECTED_FILE_TYPE_IQ4_XS}"
            )

    # Check zero downgrades across ALL tensors
    for nm in out_hdr.tensor_order:
        ot = out_hdr.tensors[nm]
        bt = base_hdr.tensors[nm]
        if ot.dims_gguf != bt.dims_gguf or ot.n_bytes != bt.n_bytes or ot.data_offset != bt.data_offset:
            raise ValueError(f"Tensor layout drift on {nm!r}: out={ot} != base={bt}")
        if ot.qtype_id != bt.qtype_id or qtype_precision_rank(ot.qtype_id) < qtype_precision_rank(bt.qtype_id):
            raise ValueError(
                f"Tensor qtype downgrade detected on {nm!r}: out={qtype_name(ot.qtype_id)} vs base={qtype_name(bt.qtype_id)}"
            )

    moe_verified = 0
    mtp_verified = 0
    shexp_verified = 0
    ssm_out_verified = 0
    spot_dequant_diffs: Dict[str, Dict[str, float]] = {}

    with open(out_p, "rb") as fout, open(base_p, "rb") as fbase, open(d1_p, "rb") as fd1:
        # 1. Raw binary header [0 .. data_start_bytes) bit-for-bit equality
        out_hdr_sha = hashlib.sha256(fout.read(out_hdr.data_start_bytes)).hexdigest()
        base_hdr_sha = hashlib.sha256(fbase.read(base_hdr.data_start_bytes)).hexdigest()
        if out_hdr_sha != base_hdr_sha:
            raise ValueError(f"Binary GGUF header SHA256 mismatch: out={out_hdr_sha} != base={base_hdr_sha}")

        # 2. token_embd.weight bit-identity vs Base
        if "token_embd.weight" in out_hdr.tensors:
            ti = out_hdr.tensors["token_embd.weight"]
            h_out = hashlib.sha256(_read_multi_window_slices(fout, ti.data_offset, ti.n_bytes, moe_window_bytes)).hexdigest()
            h_base = hashlib.sha256(_read_multi_window_slices(fbase, ti.data_offset, ti.n_bytes, moe_window_bytes)).hexdigest()
            if h_out != h_base:
                raise ValueError("token_embd.weight SHA256 diverged from Base Nagi-E27-IQ4_XS!")

        # 3. All blk.40.* MTP tensors bit-identity vs Base
        for nm in out_hdr.tensor_order:
            if nm.startswith("blk.40."):
                ti = out_hdr.tensors[nm]
                h_out = hashlib.sha256(_read_multi_window_slices(fout, ti.data_offset, ti.n_bytes, moe_window_bytes)).hexdigest()
                h_base = hashlib.sha256(_read_multi_window_slices(fbase, ti.data_offset, ti.n_bytes, moe_window_bytes)).hexdigest()
                if h_out != h_base:
                    raise ValueError(f"MTP tensor {nm!r} SHA256 diverged from Base Nagi-E27-IQ4_XS!")
                mtp_verified += 1

        # 4. All 120 Routed MoE tensors: slice SHA256 bit-identity + spot dequantized L2 norm diff == 0.0
        moe_names = [nm for nm in out_hdr.tensor_order if nm in ROUTED_MOE_120_SET]
        for idx, nm in enumerate(moe_names):
            ti = out_hdr.tensors[nm]
            s_out = _read_multi_window_slices(fout, ti.data_offset, ti.n_bytes, moe_window_bytes)
            s_base = _read_multi_window_slices(fbase, ti.data_offset, ti.n_bytes, moe_window_bytes)
            if hashlib.sha256(s_out).hexdigest() != hashlib.sha256(s_base).hexdigest():
                raise ValueError(f"Routed MoE tensor {nm!r} SHA256 mismatch vs Base Nagi-E27-IQ4_XS!")
            moe_verified += 1
            if idx in (0, 9, len(moe_names) - 1):
                p_out = _dequantize_raw_prefix_fp32(_read_block_aligned_prefix(fout, ti, 128), ti.qtype_id)
                p_base = _dequantize_raw_prefix_fp32(_read_block_aligned_prefix(fbase, ti, 128), ti.qtype_id)
                l2_vs_base = float(np.linalg.norm(p_out - p_base))
                if l2_vs_base != 0.0:
                    raise ValueError(f"Routed MoE {nm!r} dequantized L2 diff vs base = {l2_vs_base} != 0.0")
                spot_dequant_diffs[nm] = {"l2_vs_base": l2_vs_base}

        # 5. output.weight (Donor 1 UD-Q2_K_XL): SHA256 equality + dequantized L2 diff vs UD 3.5 == 0.0
        if "output.weight" in out_hdr.tensors:
            ti_out = out_hdr.tensors["output.weight"]
            ti_d1 = d1_hdr.tensors["output.weight"]
            s_out = _read_multi_window_slices(fout, ti_out.data_offset, ti_out.n_bytes, moe_window_bytes)
            s_d1 = _read_multi_window_slices(fd1, ti_d1.data_offset, ti_d1.n_bytes, moe_window_bytes)
            if hashlib.sha256(s_out).hexdigest() != hashlib.sha256(s_d1).hexdigest():
                raise ValueError("output.weight SHA256 mismatch vs Donor-1 UD-Q2_K_XL!")
            dq_out = _dequantize_raw_prefix_fp32(_read_block_aligned_prefix(fout, ti_out, 256), ti_out.qtype_id)
            dq_d1 = _dequantize_raw_prefix_fp32(_read_block_aligned_prefix(fd1, ti_d1, 256), ti_d1.qtype_id)
            dq_base = _dequantize_raw_prefix_fp32(_read_block_aligned_prefix(fbase, ti_out, 256), ti_out.qtype_id)
            l2_ud = float(np.linalg.norm(dq_out - dq_d1))
            l2_base = float(np.linalg.norm(dq_out - dq_base))
            if l2_ud != 0.0:
                raise ValueError(f"output.weight dequantized L2 diff vs UD 3.5 = {l2_ud} != 0.0")
            spot_dequant_diffs["output.weight"] = {"l2_vs_ud35": l2_ud, "l2_vs_dec07_base": l2_base}

        # 6. All 30 DeltaNet ssm_out.weight tensors: bit-for-bit match vs UD 3.5 donor (Donor 2 in G2, Donor 1 in G1)
        ssm_names = [nm for nm in out_hdr.tensor_order if nm in DELTANET_SSM_OUT_30_SET]
        for idx, nm in enumerate(ssm_names):
            ti_out = out_hdr.tensors[nm]
            s_out = _read_multi_window_slices(fout, ti_out.data_offset, ti_out.n_bytes, moe_window_bytes)
            if mode == "g2_ud4bit":
                if ud_q4_range_dict is None or nm not in ud_q4_range_dict:
                    raise ValueError(f"Missing {nm!r} in ud_q4_range_dict during g2_ud4bit verification")
                s_donor, pref_donor = _read_donor2_window_and_prefix(
                    ud_q4_range_dict[nm], ti_out, moe_window_bytes, 256
                )
            else:
                ti_d1 = d1_hdr.tensors[nm]
                s_donor = _read_multi_window_slices(fd1, ti_d1.data_offset, ti_d1.n_bytes, moe_window_bytes)
                pref_donor = _read_block_aligned_prefix(fd1, ti_d1, 256)
            if hashlib.sha256(s_out).hexdigest() != hashlib.sha256(s_donor).hexdigest():
                raise ValueError(f"ssm_out tensor {nm!r} SHA256 mismatch vs assigned UD 3.5 donor!")
            ssm_out_verified += 1
            if idx in (0, len(ssm_names) - 1):
                dq_out = _dequantize_raw_prefix_fp32(_read_block_aligned_prefix(fout, ti_out, 256), ti_out.qtype_id)
                dq_donor = _dequantize_raw_prefix_fp32(pref_donor, ti_out.qtype_id)
                dq_base = _dequantize_raw_prefix_fp32(_read_block_aligned_prefix(fbase, ti_out, 256), ti_out.qtype_id)
                l2_ud = float(np.linalg.norm(dq_out - dq_donor))
                l2_base = float(np.linalg.norm(dq_out - dq_base))
                if l2_ud != 0.0:
                    raise ValueError(f"{nm!r} dequantized L2 diff vs UD 3.5 = {l2_ud} != 0.0")
                spot_dequant_diffs[nm] = {"l2_vs_ud35": l2_ud, "l2_vs_dec07_base": l2_base}

        # 7. Shared-expert shexp_120 verification (Donor 2 in G2, Base in G1)
        shexp_names = [nm for nm in out_hdr.tensor_order if nm in SHEXP_120_SET]
        for idx, nm in enumerate(shexp_names):
            ti_out = out_hdr.tensors[nm]
            s_out = _read_multi_window_slices(fout, ti_out.data_offset, ti_out.n_bytes, moe_window_bytes)
            if mode == "g2_ud4bit":
                assert ud_q4_range_dict is not None
                s_exp, pref_exp = _read_donor2_window_and_prefix(
                    ud_q4_range_dict[nm], ti_out, moe_window_bytes, 256
                )
            else:
                s_exp = _read_multi_window_slices(fbase, ti_out.data_offset, ti_out.n_bytes, moe_window_bytes)
                pref_exp = _read_block_aligned_prefix(fbase, ti_out, 256)
            if hashlib.sha256(s_out).hexdigest() != hashlib.sha256(s_exp).hexdigest():
                raise ValueError(f"Shared-expert tensor {nm!r} SHA256 mismatch in mode={mode!r}!")
            shexp_verified += 1
            if idx == 0:
                dq_out = _dequantize_raw_prefix_fp32(_read_block_aligned_prefix(fout, ti_out, 256), ti_out.qtype_id)
                dq_exp = _dequantize_raw_prefix_fp32(pref_exp, ti_out.qtype_id)
                if float(np.linalg.norm(dq_out - dq_exp)) != 0.0:
                    raise ValueError(f"{nm!r} dequantized L2 diff != 0.0")

    return {
        "verified_ok": True,
        "mode": mode,
        "strict_production": is_prod,
        "file_size_bytes": out_size,
        "byte_delta_vs_base": 0,
        "n_tensors": out_hdr.n_tensors,
        "n_kv": out_hdr.n_kv,
        "data_start_bytes": out_hdr.data_start_bytes,
        "inter_tensor_padding_bytes": out_hdr.inter_tensor_padding_bytes,
        "header_sha256": out_hdr_sha,
        "n_qtype_downgrades": 0,
        "routed_moe_tensors_verified": moe_verified,
        "mtp_blk40_tensors_verified": mtp_verified,
        "ssm_out_tensors_verified": ssm_out_verified,
        "shexp_tensors_verified": shexp_verified,
        "spot_dequant_l2_diffs": spot_dequant_diffs,
    }


# ---------------------------------------------------------------------------
# 5. Atomic `SHA256SUMS` Line Updater Helper (Preserves Other 7 Entries Verbatim)
# ---------------------------------------------------------------------------

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SHA256SUMS_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})(\s+\*?)(\S+?)(\r?\n?)$")


def update_sha256sums_text(
    sha256sums_text: str,
    target_relpath: str = TARGET_HF_IQ4_SHARD1_RELPATH,
    new_sha256: str = "",
    *,
    expected_other_entries: Optional[int] = 7,
) -> str:
    """Replace `target_relpath`'s 64-hex SHA256 while preserving all other lines character-for-character."""
    digest = str(new_sha256).strip().lower()
    if not _SHA256_HEX_RE.match(digest):
        raise ValueError(f"Invalid SHA256 hex digest {new_sha256!r} (expected 64 hex chars)")

    target = str(target_relpath).strip().lstrip("*")
    if not target:
        raise ValueError("target_relpath must be non-empty")

    out_lines: List[str] = []
    n_replaced = 0
    n_other = 0

    for raw_line in sha256sums_text.splitlines(keepends=True):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            out_lines.append(raw_line)
            continue
        m = _SHA256SUMS_LINE_RE.match(raw_line)
        if not m:
            raise ValueError(f"Malformed SHA256SUMS line: {raw_line!r}")
        _old_hash, sep, entry_path, eol = m.groups()
        if entry_path == target:
            out_lines.append(f"{digest}{sep}{entry_path}{eol}")
            n_replaced += 1
        else:
            out_lines.append(raw_line)
            n_other += 1

    if n_replaced != 1:
        raise ValueError(
            f"Expected exactly 1 match for {target!r} in SHA256SUMS, found {n_replaced}"
        )
    if expected_other_entries is not None and n_other != int(expected_other_entries):
        raise ValueError(
            f"Expected {int(expected_other_entries)} untouched entries in SHA256SUMS, found {n_other}"
        )
    return "".join(out_lines)
