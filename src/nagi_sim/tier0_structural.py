"""Tier-0 Zero-GPU GGUF Binary X-Ray, Integer KKT-DP Allocator & Analytical Gates."""

from __future__ import annotations

import heapq
import math
import struct
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import gguf
import numpy as np
import torch

from nagi_quant.post_rco_codecs import (
    BIHOMOGENEOUS_SPECS,
    BLOCK_SPECS_ALL,
    HOMOGENEOUS_SPECS,
    TYPE_BF16,
    TYPE_F16,
    TYPE_F32,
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
    dequantize_blocks_torch,
    unpack_super_d,
)


class BoundaryLawError(ValueError):
    """Raised when a candidate quantization recipe violates a hard structural Boundary Law."""


# ---------------------------------------------------------------------------
# 1. Verified 13-Format GAMMA_GGML & Block Geometry Table (IQ1_S .. Q8_0)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CodecSpec:
    name: str
    qtype_id: int
    block_size: int
    byte_size: int
    bpw: float
    lattice_dim: int
    gaussian_mse: float
    gamma_ggml: float
    dominated_by: Optional[str] = None
    dominance_note: Optional[str] = None


GGML_13_CODEC_TABLE: Dict[str, CodecSpec] = {
    "IQ1_S": CodecSpec("IQ1_S", TYPE_IQ1_S, 256, 50, 1.5625, 8, 0.199720, 1.728),
    "IQ2_XXS": CodecSpec("IQ2_XXS", TYPE_IQ2_XXS, 256, 66, 2.0625, 8, 0.109273, 1.891),
    "IQ2_XS": CodecSpec("IQ2_XS", TYPE_IQ2_XS, 256, 74, 2.3125, 8, 0.084542, 2.069),
    "IQ2_S": CodecSpec("IQ2_S", TYPE_IQ2_S, 256, 82, 2.5625, 8, 0.059416, 2.056),
    "Q2_K": CodecSpec(
        "Q2_K",
        TYPE_Q2_K,
        256,
        84,
        2.6250,
        1,
        0.076340,
        2.881,
        dominated_by="IQ2_S",
        dominance_note="Strictly Pareto-dominated by IQ2_S (-2 B/superblock = -0.0625 bpw and -22.2% Gaussian MSE / -28.9% OOD MSE).",
    ),
    "IQ3_XXS": CodecSpec("IQ3_XXS", TYPE_IQ3_XXS, 256, 98, 3.0625, 4, 0.033640, 2.328),
    "IQ3_S": CodecSpec("IQ3_S", TYPE_IQ3_S, 256, 110, 3.4375, 4, 0.019103, 2.223),
    "Q3_K": CodecSpec(
        "Q3_K",
        TYPE_Q3_K,
        256,
        110,
        3.4375,
        1,
        0.028764,
        3.348,
        dominated_by="IQ3_S",
        dominance_note="Strictly dominated by IQ3_S at +0 B identical (256, 110) byte size (-33.6% Gaussian MSE).",
    ),
    "IQ4_XS": CodecSpec("IQ4_XS", TYPE_IQ4_XS, 256, 136, 4.2500, 1, 0.006620, 2.377),
    "Q4_K": CodecSpec("Q4_K", TYPE_Q4_K, 256, 144, 4.5000, 1, 0.005481, 2.782),
    "Q5_K": CodecSpec("Q5_K", TYPE_Q5_K, 256, 176, 5.5000, 1, 0.001390, 2.823),
    "Q6_K": CodecSpec("Q6_K", TYPE_Q6_K, 256, 210, 6.5625, 1, 0.000352, 3.122),
    "Q8_0": CodecSpec("Q8_0", TYPE_Q8_0, 32, 34, 8.5000, 1, 0.000028, 3.650),
}

CODEC_SPECS_BY_ID: Dict[int, CodecSpec] = {spec.qtype_id: spec for spec in GGML_13_CODEC_TABLE.values()}
GAMMA_GGML: Dict[str, float] = {name: spec.gamma_ggml for name, spec in GGML_13_CODEC_TABLE.items()}


def get_codec_spec(qtype: Union[int, str]) -> CodecSpec:
    if isinstance(qtype, str):
        key = qtype.strip().upper()
        if key not in GGML_13_CODEC_TABLE:
            raise KeyError(f"Unknown 13-format GGML codec name: {qtype!r}")
        return GGML_13_CODEC_TABLE[key]
    qid = int(qtype)
    if qid not in CODEC_SPECS_BY_ID:
        raise KeyError(f"Unknown 13-format GGML qtype_id: {qtype!r}")
    return CODEC_SPECS_BY_ID[qid]


def get_gamma_ggml(qtype: Union[int, str]) -> float:
    return get_codec_spec(qtype).gamma_ggml


def check_codec_dominance(qtype: Union[int, str]) -> Dict[str, Any]:
    spec = get_codec_spec(qtype)
    if spec.dominated_by is None:
        return {
            "qtype": spec.name,
            "qtype_id": spec.qtype_id,
            "is_dominated": False,
            "replacement": spec.name,
            "replacement_id": spec.qtype_id,
            "delta_bytes_per_block": 0,
            "delta_bpw": 0.0,
            "mse_reduction_pct": 0.0,
            "gamma_ratio": 1.0,
            "note": None,
        }
    rep = GGML_13_CODEC_TABLE[spec.dominated_by]
    mse_cut_pct = 100.0 * (spec.gaussian_mse - rep.gaussian_mse) / spec.gaussian_mse
    return {
        "qtype": spec.name,
        "qtype_id": spec.qtype_id,
        "is_dominated": True,
        "replacement": rep.name,
        "replacement_id": rep.qtype_id,
        "delta_bytes_per_block": rep.byte_size - spec.byte_size,
        "delta_bpw": rep.bpw - spec.bpw,
        "mse_reduction_pct": round(mse_cut_pct, 3),
        "gamma_ratio": round(rep.gamma_ggml / spec.gamma_ggml, 6),
        "note": spec.dominance_note,
    }


def audit_plan_codec_dominance(
    plan: Mapping[str, Union[int, str]],
    tensor_elements: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    flagged: List[Dict[str, Any]] = []
    upgraded_plan: Dict[str, int] = {}
    total_bytes_saved = 0
    zero_byte_q3k_to_iq3s_count = 0
    pareto_q2k_to_iq2s_count = 0

    for name, qt in plan.items():
        if isinstance(qt, int) and qt not in CODEC_SPECS_BY_ID:
            upgraded_plan[name] = qt
            continue
        if isinstance(qt, str) and qt.strip().upper() not in GGML_13_CODEC_TABLE:
            continue
        dom = check_codec_dominance(qt)
        spec = get_codec_spec(qt)
        if not dom["is_dominated"]:
            upgraded_plan[name] = spec.qtype_id
            continue
        rep = GGML_13_CODEC_TABLE[dom["replacement"]]
        upgraded_plan[name] = rep.qtype_id
        nel = int(tensor_elements[name]) if (tensor_elements and name in tensor_elements) else spec.block_size
        n_blocks = nel // spec.block_size
        bytes_delta = n_blocks * dom["delta_bytes_per_block"]
        total_bytes_saved += -bytes_delta
        if spec.name == "Q3_K":
            zero_byte_q3k_to_iq3s_count += 1
        elif spec.name == "Q2_K":
            pareto_q2k_to_iq2s_count += 1
        flagged.append({
            "tensor": name,
            "from_qtype": spec.name,
            "to_qtype": rep.name,
            "delta_bytes": bytes_delta,
            "mse_reduction_pct": dom["mse_reduction_pct"],
            "note": dom["note"],
        })

    return {
        "n_flagged": len(flagged),
        "zero_byte_q3k_to_iq3s_count": zero_byte_q3k_to_iq3s_count,
        "pareto_q2k_to_iq2s_count": pareto_q2k_to_iq2s_count,
        "total_bytes_saved": total_bytes_saved,
        "flagged_tensors": flagged,
        "upgraded_plan": upgraded_plan,
    }


# ---------------------------------------------------------------------------
# 2. Real GGUF v2/v3 Binary Header Parser, Serializer & HTTP-Range Fetcher
# ---------------------------------------------------------------------------

_GGUF_SCALAR_STRUCT: Dict[int, Tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}

_MAX_GGUF_STR_LEN = 16 * 1024 * 1024
_MAX_GGUF_ARRAY_LEN = 4 * 1024 * 1024
_MAX_GGUF_TENSORS = 262_144
_MAX_GGUF_KVS = 65_536

_KNOWN_TEMPLATE_DELIMITERS: Tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|User|>",
    "<|Assistant|>",
    "<|user|>",
    "<|assistant|>",
    "<|channel|>",
    "<|thought|>",
    "<|message|>",
    "<start_of_turn>",
    "[INST]",
    "### Instruction:",
)


@dataclass(frozen=True)
class GGUFTensorDescriptor:
    name: str
    dims: Tuple[int, ...]
    ggml_type: int
    qtype_name: str
    n_elements: int
    byte_size: int
    offset: int
    abs_data_offset: int

    @property
    def shape_py(self) -> Tuple[int, ...]:
        return tuple(reversed(self.dims))

    @property
    def bpw(self) -> float:
        return (8.0 * self.byte_size) / float(max(self.n_elements, 1))


@dataclass(frozen=True)
class GGUFHeader:
    magic: bytes
    version: int
    tensor_count: int
    kv_count: int
    alignment: int
    header_byte_length: int
    data_offset: int
    file_type: Optional[int]
    architecture: Optional[str]
    chat_template: Optional[str]
    law24_chat_template_check: Dict[str, Any]
    kv_metadata: Dict[str, Any]
    tensors: Dict[str, GGUFTensorDescriptor]
    total_tensor_bytes: int


def check_chat_template_law24(
    kv_metadata: Mapping[str, Any],
    *,
    required_delimiters: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Boundary Law #24 native chat_template.jinja delimiter audit."""
    tpl = kv_metadata.get("tokenizer.chat_template")
    if not isinstance(tpl, str) or not tpl.strip():
        return {
            "present": False,
            "valid": False,
            "matched_delimiters": [],
            "missing_required_delimiters": list(required_delimiters or ()),
            "has_jinja_control": False,
            "reason": "missing_tokenizer_chat_template",
        }

    matched = [d for d in _KNOWN_TEMPLATE_DELIMITERS if d in tpl]
    has_jinja = ("{{" in tpl and "}}" in tpl) or ("{%" in tpl and "%}" in tpl)
    missing_req: List[str] = []
    if required_delimiters:
        missing_req = [d for d in required_delimiters if d not in tpl]
        valid = has_jinja and len(missing_req) == 0
    else:
        valid = has_jinja and len(matched) > 0

    return {
        "present": True,
        "valid": bool(valid),
        "matched_delimiters": matched,
        "missing_required_delimiters": missing_req,
        "has_jinja_control": has_jinja,
        "reason": "ok" if valid else ("missing_required_delimiters" if missing_req else "no_native_turn_delimiters"),
    }


def _ggml_type_block_spec(ggml_type: int) -> Tuple[int, int, str]:
    if ggml_type in BLOCK_SPECS_ALL:
        bsz, bbytes = BLOCK_SPECS_ALL[ggml_type]
        return bsz, bbytes, TYPE_NAMES.get(ggml_type, f"TYPE_{ggml_type}")
    qenum = gguf.GGMLQuantizationType(ggml_type)
    bsz, bbytes = gguf.GGML_QUANT_SIZES[qenum]
    return int(bsz), int(bbytes), qenum.name


class _ByteCursor:
    def __init__(self, buf: memoryview) -> None:
        self._buf = buf
        self.pos = 0
        self.limit = len(buf)

    def _need(self, n: int) -> None:
        if n < 0 or self.pos + n > self.limit:
            raise ValueError(
                f"Truncated GGUF header buffer at offset {self.pos}: needed {n} bytes, have {self.limit - self.pos}"
            )

    def read_bytes(self, n: int) -> bytes:
        self._need(n)
        out = bytes(self._buf[self.pos : self.pos + n])
        self.pos += n
        return out

    def skip(self, n: int) -> None:
        self._need(n)
        self.pos += n

    def read_u32(self) -> int:
        self._need(4)
        val = struct.unpack_from("<I", self._buf, self.pos)[0]
        self.pos += 4
        return int(val)

    def read_u64(self) -> int:
        self._need(8)
        val = struct.unpack_from("<Q", self._buf, self.pos)[0]
        self.pos += 8
        return int(val)

    def read_str(self) -> str:
        n = self.read_u64()
        if n > _MAX_GGUF_STR_LEN:
            raise ValueError(f"GGUF string length {n} exceeds safety cap {_MAX_GGUF_STR_LEN}")
        raw = self.read_bytes(n)
        return raw.decode("utf-8", errors="replace")

    def read_kv_value(self, vtype: int, *, keep_arrays: bool, max_array_keep: int = 512) -> Any:
        if vtype == 8:
            return self.read_str()
        if vtype == 9:
            elem_type = self.read_u32()
            count = self.read_u64()
            if count > _MAX_GGUF_ARRAY_LEN:
                raise ValueError(f"GGUF array length {count} exceeds safety cap {_MAX_GGUF_ARRAY_LEN}")
            if elem_type in _GGUF_SCALAR_STRUCT:
                fmt, sz = _GGUF_SCALAR_STRUCT[elem_type]
                total_sz = count * sz
                if keep_arrays and count <= max_array_keep:
                    raw = self.read_bytes(total_sz)
                    return list(struct.unpack("<" + fmt[1] * count, raw))
                self.skip(total_sz)
                return f"<array[{count}] type={elem_type}>"
            if elem_type == 8:
                if keep_arrays and count <= max_array_keep:
                    return [self.read_str() for _ in range(count)]
                for _ in range(count):
                    slen = self.read_u64()
                    if slen > _MAX_GGUF_STR_LEN:
                        raise ValueError(f"GGUF array string length {slen} exceeds cap")
                    self.skip(slen)
                return f"<str_array[{count}]>"
            vals = [self.read_kv_value(elem_type, keep_arrays=False) for _ in range(count)]
            return vals if (keep_arrays and count <= max_array_keep) else f"<array[{count}]>"
        if vtype not in _GGUF_SCALAR_STRUCT:
            raise ValueError(f"Unsupported GGUF KV value type ID: {vtype}")
        fmt, sz = _GGUF_SCALAR_STRUCT[vtype]
        self._need(sz)
        val = struct.unpack_from(fmt, self._buf, self.pos)[0]
        self.pos += sz
        return val


def parse_gguf_header_bytes(
    data: Union[bytes, bytearray, memoryview],
    *,
    required_chat_delimiters: Optional[Sequence[str]] = None,
) -> GGUFHeader:
    """Parse a binary GGUF v2/v3 header buffer into structured metadata & tensor descriptors."""
    cur = _ByteCursor(memoryview(data))
    magic = cur.read_bytes(4)
    if magic != b"GGUF":
        raise ValueError(f"Invalid GGUF magic bytes: {magic!r}")
    version = cur.read_u32()
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version {version}; expected 2 or 3")

    tensor_count = cur.read_u64()
    kv_count = cur.read_u64()
    if tensor_count > _MAX_GGUF_TENSORS:
        raise ValueError(f"GGUF tensor_count {tensor_count} exceeds safety cap {_MAX_GGUF_TENSORS}")
    if kv_count > _MAX_GGUF_KVS:
        raise ValueError(f"GGUF kv_count {kv_count} exceeds safety cap {_MAX_GGUF_KVS}")

    kv: Dict[str, Any] = {}
    for _ in range(kv_count):
        key = cur.read_str()
        vtype = cur.read_u32()
        keep_arr = not key.startswith("tokenizer.ggml.")
        kv[key] = cur.read_kv_value(vtype, keep_arrays=keep_arr)

    raw_tensors: List[Tuple[str, Tuple[int, ...], int, int]] = []
    for _ in range(tensor_count):
        name = cur.read_str()
        ndims = cur.read_u32()
        if ndims > 8:
            raise ValueError(f"Invalid tensor ndims={ndims} for {name!r}")
        dims = tuple(cur.read_u64() for _ in range(ndims))
        ggml_type = cur.read_u32()
        rel_offset = cur.read_u64()
        raw_tensors.append((name, dims, ggml_type, rel_offset))

    header_len = cur.pos
    raw_align = kv.get("general.alignment", 32)
    alignment = int(raw_align) if isinstance(raw_align, (int, np.integer)) else 32
    if alignment < 1 or alignment > 1048576:
        raise ValueError(f"Invalid GGUF general.alignment: {alignment}")
    data_offset = ((header_len + alignment - 1) // alignment) * alignment

    tensors: Dict[str, GGUFTensorDescriptor] = {}
    total_bytes = 0
    for name, dims, ggml_type, rel_off in raw_tensors:
        if name in tensors:
            raise ValueError(f"Duplicate tensor name in GGUF header: {name!r}")
        n_elem = 1
        for d in dims:
            n_elem *= int(d)
        bsz, bbytes, qname = _ggml_type_block_spec(ggml_type)
        if n_elem % bsz != 0:
            raise ValueError(f"Tensor {name!r} n_elements={n_elem} not divisible by block_size={bsz} ({qname})")
        byte_size = (n_elem // bsz) * bbytes
        total_bytes += byte_size
        tensors[name] = GGUFTensorDescriptor(
            name=name,
            dims=dims,
            ggml_type=ggml_type,
            qtype_name=qname,
            n_elements=n_elem,
            byte_size=byte_size,
            offset=rel_off,
            abs_data_offset=data_offset + rel_off,
        )

    ft_raw = kv.get("general.file_type")
    file_type = int(ft_raw) if isinstance(ft_raw, (int, np.integer)) and not isinstance(ft_raw, bool) else None
    arch_raw = kv.get("general.architecture")
    architecture = str(arch_raw) if isinstance(arch_raw, str) else None
    tpl_raw = kv.get("tokenizer.chat_template")
    chat_template = str(tpl_raw) if isinstance(tpl_raw, str) else None
    law24 = check_chat_template_law24(kv, required_delimiters=required_chat_delimiters)

    return GGUFHeader(
        magic=magic,
        version=version,
        tensor_count=tensor_count,
        kv_count=kv_count,
        alignment=alignment,
        header_byte_length=header_len,
        data_offset=data_offset,
        file_type=file_type,
        architecture=architecture,
        chat_template=chat_template,
        law24_chat_template_check=law24,
        kv_metadata=kv,
        tensors=tensors,
        total_tensor_bytes=total_bytes,
    )


def parse_gguf_file(
    path: Union[str, Path],
    *,
    max_header_bytes: int = 32 * 1024 * 1024,
    required_chat_delimiters: Optional[Sequence[str]] = None,
) -> GGUFHeader:
    """Read and parse the binary header of a local `.gguf` file without loading tensor weights."""
    if max_header_bytes < 64 or max_header_bytes > 256 * 1024 * 1024:
        raise ValueError(f"max_header_bytes out of range: {max_header_bytes}")
    p = Path(path)
    with open(p, "rb") as f:
        buf = f.read(max_header_bytes)
    return parse_gguf_header_bytes(buf, required_chat_delimiters=required_chat_delimiters)


def fetch_gguf_header_http_range(
    url: str,
    *,
    range_bytes: int = 16 * 1024 * 1024,
    timeout: float = 15.0,
    headers: Optional[Mapping[str, str]] = None,
    opener: Optional[Callable[[urllib.request.Request, float], bytes]] = None,
    required_chat_delimiters: Optional[Sequence[str]] = None,
) -> GGUFHeader:
    """Fetch only the leading GGUF header bytes via HTTP Range (`bytes=0-{range_bytes-1}`) and parse."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise ValueError(f"Only http(s) GGUF URLs are permitted, got {url!r}")
    if range_bytes < 1024 or range_bytes > 64 * 1024 * 1024:
        raise ValueError(f"range_bytes must lie in [1024, 67108864], got {range_bytes}")

    req_headers = {"Range": f"bytes=0-{range_bytes - 1}"}
    if headers:
        for k, v in headers.items():
            if k.lower() != "range":
                req_headers[str(k)] = str(v)
    req = urllib.request.Request(url, headers=req_headers, method="GET")

    if opener is not None:
        raw = opener(req, timeout)
    else:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(range_bytes)
    return parse_gguf_header_bytes(raw, required_chat_delimiters=required_chat_delimiters)


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def build_gguf_header_bytes(
    kv_metadata: Mapping[str, Any],
    tensors: Sequence[Tuple[str, Sequence[int], int]],
    *,
    version: int = 3,
    pad_to_alignment: bool = True,
) -> bytes:
    """Serialize a valid GGUF v2/v3 binary header buffer (for testing & manifest synthesis)."""
    if version not in (2, 3):
        raise ValueError(f"version must be 2 or 3, got {version}")
    parts: List[bytes] = [b"GGUF", struct.pack("<IQQ", version, len(tensors), len(kv_metadata))]

    for key, val in kv_metadata.items():
        parts.append(_pack_gguf_str(str(key)))
        if isinstance(val, bool):
            parts.append(struct.pack("<I?", 7, val))
        elif isinstance(val, (int, np.integer)):
            iv = int(val)
            if 0 <= iv <= 0xFFFFFFFF:
                parts.append(struct.pack("<II", 4, iv))
            else:
                parts.append(struct.pack("<IQ", 10, iv))
        elif isinstance(val, float):
            parts.append(struct.pack("<If", 6, val))
        elif isinstance(val, str):
            parts.append(struct.pack("<I", 8))
            parts.append(_pack_gguf_str(val))
        elif isinstance(val, (list, tuple)):
            if all(isinstance(x, str) for x in val):
                parts.append(struct.pack("<IIQ", 9, 8, len(val)))
                for x in val:
                    parts.append(_pack_gguf_str(x))
            elif all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in val):
                parts.append(struct.pack("<IIQ", 9, 5, len(val)))
                for x in val:
                    parts.append(struct.pack("<i", int(x)))
            elif all(isinstance(x, (int, float)) for x in val):
                parts.append(struct.pack("<IIQ", 9, 6, len(val)))
                for x in val:
                    parts.append(struct.pack("<f", float(x)))
            else:
                raise TypeError(f"Unsupported KV array element types for key {key!r}")
        else:
            raise TypeError(f"Unsupported KV value type {type(val)} for key {key!r}")

    alignment = int(kv_metadata.get("general.alignment", 32))
    rel_offset = 0
    for name, dims, ggml_type in tensors:
        dims_t = tuple(int(d) for d in dims)
        n_elem = 1
        for d in dims_t:
            n_elem *= d
        bsz, bbytes, _ = _ggml_type_block_spec(int(ggml_type))
        if n_elem % bsz != 0:
            raise ValueError(f"Tensor {name!r} n_elements={n_elem} not divisible by block_size={bsz}")
        byte_sz = (n_elem // bsz) * bbytes
        parts.append(_pack_gguf_str(name))
        parts.append(struct.pack("<I", len(dims_t)))
        for d in dims_t:
            parts.append(struct.pack("<Q", d))
        parts.append(struct.pack("<IQ", int(ggml_type), rel_offset))
        rel_offset = ((rel_offset + byte_sz + alignment - 1) // alignment) * alignment

    raw = b"".join(parts)
    if pad_to_alignment:
        pad = ((-len(raw)) % alignment)
        if pad:
            raw += b"\x00" * pad
    return raw


# ---------------------------------------------------------------------------
# 3. Boundary Law #36: Non-MoE Scaffold Binary X-Ray
# ---------------------------------------------------------------------------


def _classify_scaffold_role(tensor_name: str) -> Tuple[bool, str]:
    nm = tensor_name.lower()
    if ("_exps" in nm or ".experts." in nm) and ("shexp" not in nm and "shared_expert" not in nm):
        return True, "moe_routed_experts"
    if nm == "output.weight" or nm.endswith("lm_head.weight"):
        return False, "output_head"
    if "token_embd" in nm or "embed_tokens" in nm or "per_layer_token_embd" in nm:
        return False, "token_embd"
    if "norm" in nm:
        return False, "norm"
    if "ffn_gate_inp" in nm or "router" in nm:
        return False, "router"
    if "ssm_" in nm:
        return False, "ssm"
    if "attn_" in nm:
        return False, "attention"
    if "hc_" in nm or "shexp" in nm or "shared_expert" in nm:
        return False, "shared_expert_or_hc"
    return False, "dense_ffn_or_other"


def _extract_tensor_map(
    src: Union[GGUFHeader, Mapping[str, GGUFTensorDescriptor], str, Path],
) -> Tuple[Optional[GGUFHeader], Mapping[str, GGUFTensorDescriptor]]:
    if isinstance(src, (str, Path)):
        hdr = parse_gguf_file(src)
        return hdr, hdr.tensors
    if isinstance(src, GGUFHeader):
        return src, src.tensors
    return None, src


def _extract_block_scales(raw_u8: np.ndarray, qtype_id: int) -> Optional[np.ndarray]:
    if qtype_id in HOMOGENEOUS_SPECS:
        bsz, bbytes, off = HOMOGENEOUS_SPECS[qtype_id]
        if off is not None or qtype_id == 29:
            blocks = np.ascontiguousarray(raw_u8, dtype=np.uint8).reshape(-1, bbytes)
            return unpack_super_d(blocks, qtype_id)
    if qtype_id in BIHOMOGENEOUS_SPECS:
        _, bbytes, d_off, dmin_off, _, _ = BIHOMOGENEOUS_SPECS[qtype_id]
        blocks = np.ascontiguousarray(raw_u8, dtype=np.uint8).reshape(-1, bbytes)
        d = np.ascontiguousarray(blocks[:, d_off : d_off + 2]).view(np.float16).astype(np.float32).reshape(-1)
        dm = np.ascontiguousarray(blocks[:, dmin_off : dmin_off + 2]).view(np.float16).astype(np.float32).reshape(-1)
        return np.concatenate([d, dm], axis=0)
    return None


def _dequant_for_xray(raw_u8: np.ndarray, qtype_id: int) -> np.ndarray:
    buf = np.ascontiguousarray(raw_u8, dtype=np.uint8)
    if qtype_id == TYPE_F32:
        return buf.view(np.float32).copy()
    if qtype_id == TYPE_F16:
        return buf.view(np.float16).astype(np.float32)
    if qtype_id == TYPE_BF16:
        u16 = buf.view(np.uint16).astype(np.uint32)
        return (u16 << 16).view(np.float32)
    t = dequantize_blocks_torch(buf, qtype_id, device=torch.device("cpu"), out_dtype=torch.float32)
    return t.numpy().reshape(-1)


def xray_non_moe_scaffold(
    candidate: Union[GGUFHeader, Mapping[str, GGUFTensorDescriptor], str, Path],
    reference: Optional[Union[GGUFHeader, Mapping[str, GGUFTensorDescriptor], str, Path]] = None,
    *,
    candidate_raw_tensors: Optional[Mapping[str, Union[bytes, np.ndarray]]] = None,
    reference_raw_tensors: Optional[Mapping[str, Union[bytes, np.ndarray]]] = None,
    target_moe_bpw: float = 4.5,
    scale_drift_tol: float = 1e-4,
    dequant_rel_l2_tol: float = 1e-4,
) -> Dict[str, Any]:
    """Boundary Law #36 Non-MoE Scaffold X-Ray for legacy vs UD 3.5 qtype & block-scale drift."""
    cand_hdr, cand_map = _extract_tensor_map(candidate)
    ref_hdr, ref_map = _extract_tensor_map(reference) if reference is not None else (None, None)

    moe_count = 0
    non_moe_count = 0
    role_counts: Dict[str, int] = {}
    qtype_mismatches: List[Dict[str, Any]] = []
    qtype_downgrades: List[Dict[str, Any]] = []
    block_scale_drifts: List[Dict[str, Any]] = []
    standalone_warnings: List[Dict[str, Any]] = []

    for name, c_desc in cand_map.items():
        is_moe, role = _classify_scaffold_role(name)
        role_counts[role] = role_counts.get(role, 0) + 1
        if is_moe:
            moe_count += 1
            continue
        non_moe_count += 1

        if role in ("norm", "router") and c_desc.ggml_type not in (TYPE_F32, TYPE_F16, TYPE_BF16):
            standalone_warnings.append({
                "tensor": name,
                "role": role,
                "qtype": c_desc.qtype_name,
                "issue": "norm_or_router_quantized_below_fp16",
            })
        elif (
            ref_map is None
            and target_moe_bpw >= 4.0
            and role in ("output_head", "ssm")
            and c_desc.bpw < 4.5
        ):
            standalone_warnings.append({
                "tensor": name,
                "role": role,
                "qtype": c_desc.qtype_name,
                "bpw": round(c_desc.bpw, 4),
                "issue": "high_bit_moe_with_low_bit_critical_scaffold",
            })

        if ref_map is not None and name in ref_map:
            r_desc = ref_map[name]
            if c_desc.ggml_type != r_desc.ggml_type:
                entry = {
                    "tensor": name,
                    "role": role,
                    "candidate_qtype": c_desc.qtype_name,
                    "reference_qtype": r_desc.qtype_name,
                    "candidate_bpw": round(c_desc.bpw, 4),
                    "reference_bpw": round(r_desc.bpw, 4),
                }
                qtype_mismatches.append(entry)
                if c_desc.bpw < r_desc.bpw - 1e-6:
                    qtype_downgrades.append(entry)
            elif (
                candidate_raw_tensors is not None
                and reference_raw_tensors is not None
                and name in candidate_raw_tensors
                and name in reference_raw_tensors
            ):
                c_raw = np.frombuffer(candidate_raw_tensors[name], dtype=np.uint8)
                r_raw = np.frombuffer(reference_raw_tensors[name], dtype=np.uint8)
                bytes_eq = bool(c_raw.shape == r_raw.shape and np.array_equal(c_raw, r_raw))
                if not bytes_eq:
                    c_sc = _extract_block_scales(c_raw, c_desc.ggml_type)
                    r_sc = _extract_block_scales(r_raw, r_desc.ggml_type)
                    scale_rel_l2 = 0.0
                    if c_sc is not None and r_sc is not None and c_sc.shape == r_sc.shape:
                        sc_den = max(float(np.linalg.norm(r_sc.astype(np.float64))), 1e-12)
                        scale_rel_l2 = float(np.linalg.norm((c_sc - r_sc).astype(np.float64))) / sc_den

                    c_w = _dequant_for_xray(c_raw, c_desc.ggml_type).astype(np.float64)
                    r_w = _dequant_for_xray(r_raw, r_desc.ggml_type).astype(np.float64)
                    w_den = max(float(np.linalg.norm(r_w)), 1e-12)
                    rel_l2 = float(np.linalg.norm(c_w - r_w)) / w_den
                    max_abs = float(np.max(np.abs(c_w - r_w))) if c_w.size > 0 else 0.0
                    if scale_rel_l2 > scale_drift_tol or rel_l2 > dequant_rel_l2_tol:
                        block_scale_drifts.append({
                            "tensor": name,
                            "role": role,
                            "qtype": c_desc.qtype_name,
                            "bytes_identical": False,
                            "block_scale_rel_l2": round(scale_rel_l2, 6),
                            "dequant_rel_l2": round(rel_l2, 6),
                            "max_abs_diff": round(max_abs, 6),
                        })

    kv_file_type_diff: Optional[Dict[str, Any]] = None
    if cand_hdr is not None and ref_hdr is not None and cand_hdr.file_type != ref_hdr.file_type:
        kv_file_type_diff = {
            "candidate_file_type": cand_hdr.file_type,
            "reference_file_type": ref_hdr.file_type,
        }

    law36_triggered = bool(
        len(qtype_downgrades) > 0
        or len(qtype_mismatches) > 0
        or len(block_scale_drifts) > 0
        or len(standalone_warnings) > 0
    )

    return {
        "boundary_law": 36,
        "law36_triggered": law36_triggered,
        "verdict": "LAW36_SCAFFOLD_MISMATCH_DETECTED" if law36_triggered else "SCAFFOLD_CLEAN",
        "target_moe_bpw": target_moe_bpw,
        "moe_tensor_count": moe_count,
        "non_moe_tensor_count": non_moe_count,
        "role_counts": role_counts,
        "kv_file_type_diff": kv_file_type_diff,
        "qtype_mismatches": qtype_mismatches,
        "qtype_downgrades": qtype_downgrades,
        "block_scale_drifts": block_scale_drifts,
        "standalone_warnings": standalone_warnings,
        "remediation": (
            "Graft compensated UD 3.5 non-MoE dense/output/ssm/attn scaffold tensors before compiling >=4-bit MoE banks."
            if law36_triggered
            else "Non-MoE scaffold verified clean."
        ),
    }


# ---------------------------------------------------------------------------
# 4. Hard Structural Boundary Law Gates & Exact 64 KiB KKT-DP Bit Allocator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorAllocItem:
    name: str
    dims: Tuple[int, ...]
    sensitivity: float = 1.0
    role: Optional[str] = None
    layer_idx: Optional[int] = None
    is_global_nope: Optional[bool] = None
    base_qtype: Optional[Union[int, str]] = None
    candidate_qtypes: Optional[Sequence[Union[int, str]]] = None
    explicit_options: Optional[Sequence[Tuple[int, int, float]]] = None
    request_q3c: bool = False
    request_wnorm_sort: bool = False
    col_norm_cv: Optional[float] = None

    @property
    def n_elements(self) -> int:
        p = 1
        for d in self.dims:
            p *= int(d)
        return p

    @property
    def innermost_dim(self) -> int:
        return int(self.dims[0]) if self.dims else 0


def check_law33_q3c_barrier(in_features: int, *, superblock_size: int = 256, min_superblocks: int = 4) -> Dict[str, Any]:
    """Boundary Law #33 Q3c superblock count barrier (`B = d_in // 256 >= 4`)."""
    if superblock_size <= 0:
        raise ValueError(f"superblock_size must be positive, got {superblock_size}")
    aligned = (in_features % superblock_size == 0)
    n_blocks = in_features // superblock_size
    allowed = aligned and (n_blocks >= min_superblocks)
    return {
        "in_features": int(in_features),
        "n_superblocks": int(n_blocks),
        "min_superblocks": int(min_superblocks),
        "aligned": bool(aligned),
        "q3c_allowed": bool(allowed),
    }


def check_law34_wnorm_sort_cv(
    weights_or_cv: Union[float, np.ndarray, torch.Tensor],
    *,
    cv_threshold: float = 0.15,
) -> Dict[str, Any]:
    """Boundary Law #34 WNormSort column-norm CV gate (`CV >= 0.15`)."""
    if isinstance(weights_or_cv, (int, float, np.floating)):
        cv = float(weights_or_cv)
    elif isinstance(weights_or_cv, torch.Tensor):
        w = weights_or_cv.detach().to(torch.float64)
        col_norms = torch.linalg.vector_norm(w, ord=2, dim=0)
        mean_n = float(col_norms.mean().item())
        std_n = float(col_norms.std(unbiased=False).item())
        cv = std_n / max(mean_n, 1e-18)
    else:
        arr = np.asarray(weights_or_cv, dtype=np.float64)
        col_norms = np.linalg.norm(arr, ord=2, axis=0)
        mean_n = float(np.mean(col_norms))
        std_n = float(np.std(col_norms))
        cv = std_n / max(mean_n, 1e-18)

    if not math.isfinite(cv) or cv < 0.0:
        raise ValueError(f"col_norm_cv must be finite and >= 0, got {cv}")
    return {
        "col_norm_cv": round(cv, 6),
        "cv_threshold": cv_threshold,
        "wnorm_sort_allowed": bool(cv >= cv_threshold),
    }


def _infer_role_and_layer(item: TensorAllocItem, nope_stride: int) -> Tuple[str, Optional[int], bool]:
    nm = item.name.lower()
    il = item.layer_idx
    if il is None and nm.startswith("blk."):
        parts = nm.split(".")
        if len(parts) >= 2 and parts[1].isdigit():
            il = int(parts[1])

    if item.is_global_nope is not None:
        is_nope = bool(item.is_global_nope)
    elif il is not None and nope_stride > 0:
        is_nope = (il % nope_stride == nope_stride - 1)
    else:
        is_nope = False

    if item.role is not None:
        return item.role.lower(), il, is_nope
    if "token_embd" in nm:
        return "token_embd", il, is_nope
    if nm == "output.weight" or "lm_head" in nm:
        return "output", il, is_nope
    if "attn_q" in nm and "norm" not in nm:
        return "attn_q", il, is_nope
    if "attn_k" in nm and "norm" not in nm:
        return "attn_k", il, is_nope
    if "attn_v" in nm:
        return "attn_v", il, is_nope
    if "attn_output" in nm or "attn_out" in nm:
        return "attn_output", il, is_nope
    if "attn_gate" in nm:
        return "attn_gate", il, is_nope
    if any(k in nm for k in ("ffn_gate", "ffn_up", "ffn_down")) and "inp" not in nm:
        return "ffn", il, is_nope
    return "other", il, is_nope


def _pareto_prune_options(opts: Sequence[Tuple[int, int, float]]) -> List[Tuple[int, int, float]]:
    # Sort ascending by bytes, breaking byte ties strictly by lowest distortion (e.g. IQ3_S beats Q3_K at +0 B!)
    by_bytes = sorted(opts, key=lambda o: (o[1], o[2]))
    pruned: List[Tuple[int, int, float]] = []
    best_d = math.inf
    for qid, b, d in by_bytes:
        if pruned and b == pruned[-1][1]:
            continue
        if d < best_d - 1e-15:
            pruned.append((qid, b, d))
            best_d = d
    return pruned


def _lower_convex_hull(opts: Sequence[Tuple[int, int, float]]) -> List[Tuple[int, int, float]]:
    # opts already strictly increasing in bytes and strictly decreasing in distortion.
    if len(opts) <= 2:
        return list(opts)
    hull: List[Tuple[int, int, float]] = [opts[0]]
    for pt in opts[1:]:
        while len(hull) >= 2:
            p1 = hull[-2]
            p2 = hull[-1]
            # Slope of distortion reduction -(d - d_prev)/(b - b_prev) must strictly decrease along lower hull.
            lhs = (p1[2] - p2[2]) * (pt[1] - p2[1])
            rhs = (p2[2] - pt[2]) * (p2[1] - p1[1])
            if lhs <= rhs + 1e-15:
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def solve_integer_kkt_dp(
    items: Sequence[TensorAllocItem],
    byte_cap: int,
    *,
    quantum_bytes: int = 65_536,
    target_tier_bpw: Optional[float] = None,
    regime: Optional[str] = None,
    opkl_steps: int = 0,
    nope_stride: int = 4,
    allow_dominated_codecs: bool = False,
    strict_laws: bool = True,
    max_dp_states: int = 65_536,
) -> Dict[str, Any]:
    """Exact Lagrangian Lower-Convex-Hull + 64 KiB-quantum DP bit allocator (`<= byte_cap`, zero extra bytes)."""
    if not items:
        raise ValueError("items must be non-empty")
    if byte_cap <= 0:
        raise ValueError(f"byte_cap must be positive, got {byte_cap}")
    if quantum_bytes <= 0:
        raise ValueError(f"quantum_bytes must be positive, got {quantum_bytes}")

    tot_elems = sum(it.n_elements for it in items)
    implied_bpw = float(target_tier_bpw) if target_tier_bpw is not None else (8.0 * byte_cap) / float(max(tot_elems, 1))
    eff_regime = (regime.strip().upper() if regime is not None else ("SATURATED" if implied_bpw >= 3.0 else "UNSATURATED"))
    if eff_regime not in ("SATURATED", "UNSATURATED"):
        raise ValueError(f"Invalid regime {regime!r}")

    # Boundary Law #23: opkl_steps == 0 on saturated substrates
    if eff_regime == "SATURATED" and opkl_steps > 0:
        raise BoundaryLawError(f"Boundary Law #23 violation: opkl_steps={opkl_steps} > 0 forbidden on SATURATED substrate")

    default_qtypes = (
        "IQ2_XXS",
        "IQ2_XS",
        "IQ2_S",
        "IQ3_XXS",
        "IQ3_S",
        "IQ4_XS",
        "Q4_K",
        "Q5_K",
        "Q6_K",
        "Q8_0",
    )

    filtered_opts_per_item: List[List[Tuple[int, int, float]]] = []
    law2_filtered: List[Dict[str, Any]] = []
    law11_blocked = 0
    law17_blocked = 0
    law21_blocked = 0
    q3c_decisions: Dict[str, bool] = {}
    wnorm_decisions: Dict[str, bool] = {}

    for it in items:
        if it.sensitivity <= 0.0 or not math.isfinite(it.sensitivity):
            raise ValueError(f"Tensor {it.name!r} sensitivity must be finite and > 0, got {it.sensitivity}")
        role, _, is_nope = _infer_role_and_layer(it, nope_stride)
        nel = it.n_elements
        ne0 = it.innermost_dim

        # Law #33 Q3c gate (`B >= 4`)
        if it.request_q3c:
            l33 = check_law33_q3c_barrier(ne0)
            if not l33["q3c_allowed"] and strict_laws:
                raise BoundaryLawError(
                    f"Boundary Law #33 violation on {it.name!r}: Q3c requires B >= 4 256-col superblocks, got B={l33['n_superblocks']} (ne0={ne0})"
                )
            q3c_decisions[it.name] = bool(l33["q3c_allowed"])
        else:
            q3c_decisions[it.name] = False

        # Law #34 WNormSort gate (`CV >= 0.15`)
        if it.request_wnorm_sort:
            if it.col_norm_cv is None:
                if strict_laws:
                    raise BoundaryLawError(f"Boundary Law #34 requires col_norm_cv on {it.name!r} when request_wnorm_sort=True")
                wnorm_decisions[it.name] = False
            else:
                l34 = check_law34_wnorm_sort_cv(it.col_norm_cv)
                if not l34["wnorm_sort_allowed"] and strict_laws:
                    raise BoundaryLawError(
                        f"Boundary Law #34 violation on {it.name!r}: WNormSort requires column CV >= 0.15, got {l34['col_norm_cv']}"
                    )
                wnorm_decisions[it.name] = bool(l34["wnorm_sort_allowed"])
        else:
            wnorm_decisions[it.name] = False

        base_bytes: Optional[int] = None
        if it.base_qtype is not None:
            bspec = get_codec_spec(it.base_qtype)
            if ne0 % bspec.block_size != 0:
                raise BoundaryLawError(
                    f"Boundary Law #2 violation: base_qtype {bspec.name} block_size={bspec.block_size} does not divide ne0={ne0} on {it.name!r}"
                )
            base_bytes = (nel // bspec.block_size) * bspec.byte_size

        raw_opts: List[Tuple[int, int, float]] = []
        if it.explicit_options is not None:
            for qid, b_sz, dist in it.explicit_options:
                bsz, _, qname = _ggml_type_block_spec(int(qid))
                if ne0 % bsz != 0 or nel % bsz != 0:
                    law2_filtered.append({"tensor": it.name, "qtype": qname, "ne0": ne0, "block_size": bsz})
                    continue
                raw_opts.append((int(qid), int(b_sz), float(dist)))
        else:
            cands = it.candidate_qtypes if it.candidate_qtypes is not None else default_qtypes
            cand_specs = [get_codec_spec(q) for q in cands]
            cand_names = {s.name for s in cand_specs}
            for spec in cand_specs:
                # Law #2: QK_K=256 (or block_size) alignment check prevents silent IQ4_NL fallback!
                if ne0 % spec.block_size != 0 or nel % spec.block_size != 0:
                    law2_filtered.append({"tensor": it.name, "qtype": spec.name, "ne0": ne0, "block_size": spec.block_size})
                    continue
                if not allow_dominated_codecs and spec.dominated_by is not None and spec.dominated_by in cand_names:
                    continue
                b_sz = (nel // spec.block_size) * spec.byte_size
                dist = float(it.sensitivity) * (float(nel) / 1e6) * spec.gamma_ggml * (2.0 ** (-2.0 * spec.bpw))
                raw_opts.append((spec.qtype_id, b_sz, dist))

        if not raw_opts:
            raise BoundaryLawError(
                f"Boundary Law #2 violation on {it.name!r} (ne0={ne0}): zero aligned GGML candidate formats survive"
            )

        # Apply donor bans: Law #11 (ffn_donors == 0 at >=3-bit), Law #17 (nope_donors == 0), Law #21 (swa_q_donors == 0)
        legal_opts: List[Tuple[int, int, float]] = []
        for qid, b_sz, dist in raw_opts:
            if base_bytes is not None and b_sz < base_bytes:
                if is_nope:
                    law17_blocked += 1
                    continue
                if (not is_nope) and role == "attn_q":
                    law21_blocked += 1
                    continue
                if (implied_bpw >= 3.0 or eff_regime == "SATURATED") and role.startswith("ffn"):
                    law11_blocked += 1
                    continue
            legal_opts.append((qid, b_sz, dist))

        if not legal_opts:
            raise BoundaryLawError(f"No legal non-donor options survive Boundary Laws #11/#17/#21 on {it.name!r}")

        pruned = _pareto_prune_options(legal_opts)
        filtered_opts_per_item.append(pruned)

    min_bytes = sum(opts[0][1] for opts in filtered_opts_per_item)
    if min_bytes > byte_cap:
        raise BoundaryLawError(f"Minimum legal byte budget {min_bytes} exceeds byte_cap {byte_cap}")

    # ---- Stage 1: Exact Lower-Convex-Hull Lagrangian KKT Solver ----
    hulls = [_lower_convex_hull(opts) for opts in filtered_opts_per_item]
    hull_pos = [0] * len(items)
    kkt_bytes = min_bytes
    kkt_dist = sum(h[0][2] for h in hulls)

    # Max-heap of (-slope, item_idx, next_hull_pos)
    heap: List[Tuple[float, int, int]] = []
    for i, h in enumerate(hulls):
        if len(h) > 1:
            db = h[1][1] - h[0][1]
            dd = h[0][2] - h[1][2]
            heapq.heappush(heap, (-(dd / float(db)), i, 1))

    while heap:
        neg_slope, i, nxt = heapq.heappop(heap)
        if nxt != hull_pos[i] + 1:
            continue
        cur_b = hulls[i][hull_pos[i]][1]
        cur_d = hulls[i][hull_pos[i]][2]
        nxt_b = hulls[i][nxt][1]
        nxt_d = hulls[i][nxt][2]
        if kkt_bytes + (nxt_b - cur_b) <= byte_cap:
            kkt_bytes += nxt_b - cur_b
            kkt_dist += nxt_d - cur_d
            hull_pos[i] = nxt
            if nxt + 1 < len(hulls[i]):
                db2 = hulls[i][nxt + 1][1] - nxt_b
                dd2 = nxt_d - hulls[i][nxt + 1][2]
                heapq.heappush(heap, (-(dd2 / float(db2)), i, nxt + 1))

    kkt_choice_idx = [
        next(j for j, o in enumerate(filtered_opts_per_item[i]) if o[0] == hulls[i][hull_pos[i]][0])
        for i in range(len(items))
    ]
    best_choice_idx = list(kkt_choice_idx)
    best_bytes = kkt_bytes
    best_dist = kkt_dist

    # ---- Stage 2: 64 KiB-Quantum Vectorized Dynamic Programming Refinement ----
    rem_budget = byte_cap - min_bytes
    nonzero_dbs = [
        o[1] - opts[0][1]
        for opts in filtered_opts_per_item
        for o in opts[1:]
        if o[1] > opts[0][1]
    ]

    dp_used_quantum = quantum_bytes
    if rem_budget > 0 and nonzero_dbs:
        exact_gcd = nonzero_dbs[0]
        for db in nonzero_dbs[1:]:
            exact_gcd = math.gcd(exact_gcd, db)
        if exact_gcd > 0 and (rem_budget // exact_gcd) <= max_dp_states:
            q_step = exact_gcd
        else:
            q_step = quantum_bytes
            if (rem_budget // q_step) > max_dp_states:
                q_step = (rem_budget + max_dp_states - 1) // max_dp_states
        dp_used_quantum = q_step
        u_cap = rem_budget // q_step

        if u_cap >= 1:
            n_items = len(items)
            dp = np.full(u_cap + 1, np.inf, dtype=np.float64)
            dp[0] = sum(opts[0][2] for opts in filtered_opts_per_item)
            back_ptr = np.zeros((n_items, u_cap + 1), dtype=np.int16)

            for i, opts in enumerate(filtered_opts_per_item):
                b0, d0 = opts[0][1], opts[0][2]
                dp_next = dp.copy()
                # Option 0 needs delta_u = 0, delta_d = 0 (already in dp_next, back_ptr[i, :] = 0)
                for j in range(1, len(opts)):
                    db = opts[j][1] - b0
                    # Safe ceiling discretization guarantees sum(actual_db) <= sum(w * q_step) <= u_cap * q_step <= rem_budget!
                    w = (db + q_step - 1) // q_step
                    if w > u_cap:
                        continue
                    dd = opts[j][2] - d0  # negative
                    cand = dp[: u_cap + 1 - w] + dd
                    better = cand < dp_next[w:]
                    if np.any(better):
                        dp_next[w:] = np.where(better, cand, dp_next[w:])
                        back_ptr[i, w:] = np.where(better, j, back_ptr[i, w:])
                dp = dp_next

            best_u = int(np.argmin(dp))
            if math.isfinite(float(dp[best_u])):
                dp_choices = [0] * n_items
                u_cur = best_u
                for i in range(n_items - 1, -1, -1):
                    j_sel = int(back_ptr[i, u_cur])
                    dp_choices[i] = j_sel
                    if j_sel > 0:
                        db = filtered_opts_per_item[i][j_sel][1] - filtered_opts_per_item[i][0][1]
                        u_cur -= (db + q_step - 1) // q_step
                dp_bytes = sum(filtered_opts_per_item[i][dp_choices[i]][1] for i in range(n_items))
                dp_dist = sum(filtered_opts_per_item[i][dp_choices[i]][2] for i in range(n_items))
                if dp_bytes <= byte_cap and dp_dist < best_dist - 1e-15:
                    best_choice_idx = dp_choices
                    best_bytes = dp_bytes
                    best_dist = dp_dist

    # Zero-extra-byte exact residual slack greedy fill (`< quantum_bytes` polish)
    while True:
        slack = byte_cap - best_bytes
        if slack <= 0:
            break
        best_move: Optional[Tuple[int, int, int, float]] = None
        best_slope = 0.0
        for i, opts in enumerate(filtered_opts_per_item):
            cj = best_choice_idx[i]
            cb, cd = opts[cj][1], opts[cj][2]
            for nj in range(cj + 1, len(opts)):
                nb, nd = opts[nj][1], opts[nj][2]
                if (nb - cb) <= slack and nd < cd:
                    slope = (cd - nd) / float(nb - cb)
                    if slope > best_slope:
                        best_slope = slope
                        best_move = (i, nj, nb - cb, nd - cd)
        if best_move is None:
            break
        mi, mnj, mdb, mdd = best_move
        best_choice_idx[mi] = mnj
        best_bytes += mdb
        best_dist += mdd

    assert best_bytes <= byte_cap, f"Byte cap invariant violated: {best_bytes} > {byte_cap}"

    allocation: Dict[str, int] = {}
    allocation_names: Dict[str, str] = {}
    ffn_donors = 0
    nope_donors = 0
    swa_q_donors = 0
    total_donors = 0

    for i, it in enumerate(items):
        qid, b_sel, _ = filtered_opts_per_item[i][best_choice_idx[i]]
        allocation[it.name] = qid
        allocation_names[it.name] = TYPE_NAMES.get(qid, f"TYPE_{qid}")
        if it.base_qtype is not None:
            bspec = get_codec_spec(it.base_qtype)
            base_b = (it.n_elements // bspec.block_size) * bspec.byte_size
            if b_sel < base_b:
                total_donors += 1
                role, _, is_nope = _infer_role_and_layer(it, nope_stride)
                if is_nope:
                    nope_donors += 1
                if (not is_nope) and role == "attn_q":
                    swa_q_donors += 1
                if role.startswith("ffn"):
                    ffn_donors += 1
        # Disable Q3c if allocated qtype is not 2-bit
        if q3c_decisions.get(it.name) and qid not in (TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S):
            q3c_decisions[it.name] = False

    return {
        "allocation": allocation,
        "allocation_names": allocation_names,
        "total_bytes": int(best_bytes),
        "byte_cap": int(byte_cap),
        "slack_bytes": int(byte_cap - best_bytes),
        "extra_bytes_over_cap": max(0, int(best_bytes - byte_cap)),
        "mean_bpw": round((8.0 * best_bytes) / float(max(tot_elems, 1)), 6),
        "total_distortion": float(best_dist),
        "kkt_hull_distortion": float(kkt_dist),
        "kkt_hull_bytes": int(kkt_bytes),
        "dp_quantum_bytes_used": int(dp_used_quantum),
        "regime": eff_regime,
        "q3c_enabled": q3c_decisions,
        "wnorm_sort_enabled": wnorm_decisions,
        "law_guards": {
            "law2_qk256_filtered": law2_filtered,
            "law11_ffn_donors": ffn_donors,
            "law11_options_blocked": law11_blocked,
            "law17_nope_donors": nope_donors,
            "law17_options_blocked": law17_blocked,
            "law21_swa_q_donors": swa_q_donors,
            "law21_options_blocked": law21_blocked,
            "law23_opkl_steps": opkl_steps,
            "total_donors": total_donors,
        },
    }


# ---------------------------------------------------------------------------
# 5. Closed-Form Analytical Gates: T24g (Law #35), T25d (P19), and T18c
# ---------------------------------------------------------------------------


def eta_star(
    bpw: float,
    c_base_1bit: float = 0.55,
    sigma_shift_sq: float = 0.035,
) -> float:
    """Closed-form T24g (Boundary Law #35) bitrate-adaptive OOD shrinkage `eta*(b) = s / (c(b) + s)`.

    With dyadic off-diagonal Schur gain `c_true(b) = c_base_1bit * 2^(-2 * (b - 1))`,
    `eta_star` lies strictly in `(0, 1)` and increases strictly with bitrate `bpw`.
    """
    for nm, val in (("bpw", bpw), ("c_base_1bit", c_base_1bit), ("sigma_shift_sq", sigma_shift_sq)):
        if not math.isfinite(val):
            raise ValueError(f"{nm} must be finite, got {val}")
    if bpw <= 0.0:
        raise ValueError(f"bpw must be > 0, got {bpw}")
    if c_base_1bit <= 0.0:
        raise ValueError(f"c_base_1bit must be > 0, got {c_base_1bit}")
    if sigma_shift_sq < 0.0:
        raise ValueError(f"sigma_shift_sq must be >= 0, got {sigma_shift_sq}")
    if sigma_shift_sq == 0.0:
        return 0.0

    c_true = float(c_base_1bit) * (2.0 ** (-2.0 * (float(bpw) - 1.0)))
    return float(sigma_shift_sq) / (c_true + float(sigma_shift_sq))


def ood_shrinkage_loss(
    eta: float,
    e0: float,
    c_true: float,
    sigma_shift_sq: float,
) -> float:
    """Pillar 24 :: T24g quadratic OOD shrinkage risk `e0 - 2(1-eta)c + (1-eta)^2 (c + s)`."""
    one_m = 1.0 - float(eta)
    return float(e0) - 2.0 * one_m * float(c_true) + (one_m * one_m) * (float(c_true) + float(sigma_shift_sq))


def evaluate_p19_crossover(
    e_prune: float,
    dd_rate: Optional[float] = None,
    *,
    d_stock: float = 0.072,
    d_ff: int = 19_968,
    prune_cols: int = 1_024,
    bpw_base: float = 2.20,
    alpha_rd: float = 2.0,
    delta_req_kept: float = 0.0,
    sink_stock_gain: float = 0.0,
) -> Dict[str, Any]:
    """Closed-form T25d P19 equal-byte 256-aligned width-pruning crossover evaluator.

    `D_P19 = D_stock - dD_rate + E_prune + delta_req_kept - sink_stock_gain`.
    Wins over full-width stock iff `E_prune + delta_req_kept < dD_rate + sink_stock_gain`
    (winning at 2-bit when `E_prune < dD_rate` and reversing at >=3-bit as `dD_rate` shrinks).
    """
    if d_ff <= 0 or d_ff % 256 != 0:
        raise ValueError(f"d_ff must be a positive multiple of QK_K=256, got {d_ff}")
    if prune_cols < 0 or prune_cols >= d_ff or prune_cols % 256 != 0:
        raise ValueError(f"prune_cols must be a multiple of 256 in [0, {d_ff}), got {prune_cols}")
    for nm, val in (("e_prune", e_prune), ("d_stock", d_stock), ("bpw_base", bpw_base), ("alpha_rd", alpha_rd)):
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{nm} must be finite and >= 0, got {val}")
    if bpw_base <= 0.0:
        raise ValueError(f"bpw_base must be > 0, got {bpw_base}")

    d_kept = d_ff - prune_cols
    keep_ratio = float(d_kept) / float(d_ff)
    bpw_kept = float(bpw_base) / keep_ratio

    if dd_rate is None:
        rate_factor = 1.0 - (2.0 ** (-float(alpha_rd) * (bpw_kept - float(bpw_base))))
        eff_dd_rate = float(d_stock) * rate_factor
    else:
        if not math.isfinite(dd_rate) or dd_rate < 0.0:
            raise ValueError(f"dd_rate must be finite and >= 0, got {dd_rate}")
        eff_dd_rate = float(dd_rate)

    lhs_cost = float(e_prune) + float(delta_req_kept)
    rhs_gain = eff_dd_rate + float(sink_stock_gain)
    d_p19 = float(d_stock) - rhs_gain + lhs_cost
    wins = bool(lhs_cost < rhs_gain)

    return {
        "d_ff": int(d_ff),
        "prune_cols": int(prune_cols),
        "d_kept": int(d_kept),
        "kept_is_256_aligned": (d_kept % 256 == 0),
        "flop_reduction_frac": float(prune_cols) / float(d_ff),
        "bpw_base": float(bpw_base),
        "bpw_kept": bpw_kept,
        "equal_row_bits_verified": math.isclose(d_kept * bpw_kept, d_ff * bpw_base, rel_tol=1e-12),
        "d_stock": float(d_stock),
        "e_prune": float(e_prune),
        "dd_rate": eff_dd_rate,
        "d_p19": d_p19,
        "net_distortion_delta": lhs_cost - rhs_gain,
        "wins_over_stock": wins,
        "verdict": "P19_WIN" if wins else "P19_REVERSAL_KEEP_FULL_WIDTH",
    }


def evaluate_power_floor(
    delta_expected: float,
    *,
    sigma_b2: float = 0.014,
    sigma_w2: float = 0.009,
    n_prompts: int = 541,
    k_samples: int = 3,
    p0: Optional[float] = None,
    p_bf16: Optional[float] = None,
    z: float = 1.96,
) -> Dict[str, Any]:
    """Closed-form T18c Cantelli / `N_crit` statistical power-floor gate."""
    for nm, val in (("delta_expected", delta_expected), ("sigma_b2", sigma_b2), ("sigma_w2", sigma_w2), ("z", z)):
        if not math.isfinite(val):
            raise ValueError(f"{nm} must be finite, got {val}")
    if delta_expected < 0.0 or sigma_b2 < 0.0 or sigma_w2 < 0.0 or z <= 0.0:
        raise ValueError("delta_expected, sigma_b2, sigma_w2 must be >= 0 and z > 0")
    if not isinstance(n_prompts, int) or isinstance(n_prompts, bool) or n_prompts < 1:
        raise ValueError(f"n_prompts must be int >= 1, got {n_prompts!r}")
    if not isinstance(k_samples, int) or isinstance(k_samples, bool) or k_samples < 1:
        raise ValueError(f"k_samples must be int >= 1, got {k_samples!r}")

    if p0 is not None and p_bf16 is not None:
        if not (0.0 <= p0 <= 1.0 and 0.0 <= p_bf16 <= 1.0):
            raise ValueError("p0 and p_bf16 must lie in [0, 1]")
        headroom = max(0.0, float(p_bf16) - float(p0))
        delta_eff = min(float(delta_expected), headroom)
    else:
        headroom = math.inf
        delta_eff = float(delta_expected)

    var_per_prompt = float(sigma_b2) + (float(sigma_w2) / float(k_samples))
    var_mean = var_per_prompt / float(n_prompts)
    se = math.sqrt(var_mean)
    z_se = float(z) * se

    if se > 0.0:
        snr = delta_eff / se
    else:
        snr = math.inf if delta_eff > 0.0 else 0.0

    n_crit = (float(z) * float(z) * var_per_prompt) / (delta_eff * delta_eff) if delta_eff > 0.0 else math.inf
    denom = var_mean + delta_eff * delta_eff
    cantelli_upper = (delta_eff * delta_eff) / denom if denom > 0.0 else 0.0

    resolvable = (delta_eff > 0.0) and (delta_eff >= z_se)
    status = "RESOLVABLE" if resolvable else "CEILING_NOISE_DOMINATED"

    return {
        "status": status,
        "SNR": snr,
        "snr": snr,
        "cantelli_upper_bound": cantelli_upper,
        "n_crit": n_crit,
        "se": se,
        "z_se": z_se,
        "delta_expected": float(delta_expected),
        "delta_eff": delta_eff,
        "headroom": headroom,
        "n_prompts": n_prompts,
        "k_samples": k_samples,
    }
