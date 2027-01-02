"""Deterministic unit test suite for Qwen4-35B-A3B Boundary Law #36 Shard-1 Graft & HF v2 Updater.

Builds synthetic 911-tensor, 70-KV GGUF v3 Shard-1 files (`alignment=32`, exact padding, 3D MoE dims,
`uint64 >= 2^53` PLE KVs, and realistic qtype downgrades in `UD-Q2_K_XL` such as `token_embd IQ4_NL`,
`shexp Q5_K`, `blk.40.* Q4_K`, and `ffn_*_exps IQ3_XXS`) and verifies:
  1. Exact 911-tensor partition & production byte totals against `build_qwen4_911_shard1_manifest`.
  2. Precision-rank monotonicity (`IQ4_NL < Q5_K < Q8_0 < F32` despite non-monotone GGML integer IDs).
  3. Full 911-tensor `g2_ud4bit` streaming graft (`261` Donor-1 + `150` Donor-2 + `500` Base, `+0 B` delta).
  4. 100% bit-identity on `token_embd.weight`, `blk.40.*`, and `120` 3D MoE tensors (`0` downgrades).
  5. Full 911-tensor `g1_cache_only` streaming graft (`291` Donor-1 + `620` Base keeping `120` `Q8_0` `shexp`).
  6. Fail-closed `ValueError` on any Donor-1 qtype mismatch, Donor-1 dims/byte mismatch, or Donor-2 mismatch.
  7. End-to-end mocked HTTP `Range` server (with `302` redirect, cross-host `Authorization` stripping,
     RFC 7233 `206 Partial Content`, contiguous range coalescing, cache reuse, and `UD-Q4_K_XL/` fallback).
  8. Post-write dequantized L2 norm diff & MoE bit-flip tamper detection + `strict_production=True` guards.
  9. Atomic `SHA256SUMS` line replacement preserving all 7 sibling entries character-for-character verbatim.
 10. `scripts/modal_qwen4_v2_law36.py` `$0.00` `--dry-run` validation and byte-for-byte `spin_image` parity.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import http.server
import re
import socketserver
import struct
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pytest

from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    TYPE_BF16,
    TYPE_F16,
    TYPE_F32,
    TYPE_IQ2_XXS,
    TYPE_IQ3_XXS,
    TYPE_IQ4_NL,
    TYPE_IQ4_XS,
    TYPE_Q4_K,
    TYPE_Q5_K,
    TYPE_Q6_K,
    TYPE_Q8_0,
)
from nagi_quant.qwen4_e27_compiler import build_qwen4_911_shard1_manifest
from nagi_quant.qwen4_law36_graft import (
    DELTANET_SSM_OUT_30_SET,
    DONOR1_UD_Q2_261_SET,
    DONOR2_UD_Q4_150_SET,
    EXPECTED_DATA_START_BYTES,
    EXPECTED_FILE_TYPE_IQ4_XS,
    EXPECTED_N_KV,
    EXPECTED_N_TENSORS,
    EXPECTED_NAGI_IQ4_XS_BYTES,
    G1_DONOR1_291_SET,
    PRODUCTION_FAMILY_BYTES,
    ROUTED_MOE_120_SET,
    SHEXP_120_SET,
    TARGET_HF_IQ4_SHARD1_RELPATH,
    TARGET_HF_REPO_ID,
    UNSLOTH_UD_IQ4_XS_BYTES,
    FetchedTensorSlice,
    build_law36_graft_plan,
    fetch_hf_gguf_tensors_via_http_range,
    parse_gguf_header_file,
    qtype_precision_rank,
    stream_graft_qwen4_shard1,
    update_sha256sums_text,
    verify_grafted_qwen4_shard1,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Synthetic 911-Tensor / 70-KV Mini-GGUF v3 Factory (256 elements/tensor)
# ---------------------------------------------------------------------------

def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _make_valid_quant_bytes(n_elements: int, qtype_id: int, seed_tag: str) -> bytes:
    """Generate deterministic, valid non-NaN FP16-scale GGML block bytes for `n_elements`."""
    h = hashlib.sha256(seed_tag.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(h[:8], "little"))

    if qtype_id == TYPE_F32:
        arr = rng.standard_normal(n_elements, dtype=np.float32) * np.float32(0.125)
        return arr.tobytes()
    if qtype_id == TYPE_F16:
        arr = (rng.standard_normal(n_elements) * 0.125).astype(np.float16)
        return arr.tobytes()
    if qtype_id == TYPE_BF16:
        f32 = (rng.standard_normal(n_elements) * 0.125).astype(np.float32)
        bf16_u16 = (f32.view(np.uint32) >> 16).astype(np.uint16)
        return bf16_u16.tobytes()

    bsz, bbytes = BLOCK_SPECS_ALL[qtype_id]
    assert n_elements % bsz == 0
    n_blocks = n_elements // bsz
    blocks = rng.integers(1, 250, size=(n_blocks, bbytes), dtype=np.uint8)

    # Stamp finite positive FP16 scales so gguf.quants.dequantize produces clean finite FP32 values
    d_fp16 = np.array([0.03125 + 0.015625 * ((h[8] % 5) + 1)], dtype=np.float16).view(np.uint8)
    dmin_fp16 = np.array([0.015625 * ((h[9] % 3) + 1)], dtype=np.float16).view(np.uint8)
    if qtype_id in (TYPE_Q8_0, TYPE_IQ4_NL, TYPE_IQ4_XS, TYPE_IQ3_XXS, TYPE_IQ2_XXS):
        blocks[:, 0:2] = d_fp16
    elif qtype_id == TYPE_Q6_K:
        blocks[:, 208:210] = d_fp16
    elif qtype_id in (TYPE_Q4_K, TYPE_Q5_K):
        blocks[:, 0:2] = d_fp16
        blocks[:, 2:4] = dmin_fp16
    return blocks.tobytes()


def write_synthetic_qwen4_911_gguf(
    dst_path: Path,
    *,
    role: str,  # "base_nagi_iq4" | "ud_q2_k_xl" | "ud_q4_k_xl"
    override_qtype_fn: Optional[Callable[[str, int], int]] = None,
    override_dims_fn: Optional[Callable[[str, Tuple[int, ...]], Tuple[int, ...]]] = None,
    n_kv: int = 70,
    file_type: int = 30,
) -> Tuple[Dict[str, bytes], int]:
    """Write a complete 911-tensor, 70-KV GGUF v3 file with 1 superblock (256 elements) per tensor."""
    assert role in ("base_nagi_iq4", "ud_q2_k_xl", "ud_q4_k_xl")
    manifest = build_qwen4_911_shard1_manifest("iq4_xs")
    tensor_order = manifest["tensor_order"]
    assert len(tensor_order) == 911

    # 7 Q5_K + 113 IQ4_XS routed MoE layers in Base Nagi-E27-IQ4_XS v1
    q5k_moe_names = {
        f"blk.{il}.ffn_down_exps.weight" for il in (3, 7, 11, 15, 19, 23, 27)
    }

    kv_chunks: List[bytes] = []
    # Core KVs including general.alignment=32, general.file_type, and uint64 PLE array >= 2^53
    kv_chunks.append(_pack_gguf_str("general.architecture") + struct.pack("<I", 8) + _pack_gguf_str("qwen4exp"))
    kv_chunks.append(_pack_gguf_str("general.alignment") + struct.pack("<II", 4, 32))
    kv_chunks.append(_pack_gguf_str("general.file_type") + struct.pack("<II", 4, int(file_type)))
    kv_chunks.append(
        _pack_gguf_str("qwen4exp.ple.layer_multipliers")
        + struct.pack("<IIQ", 9, 10, 3)
        + struct.pack("<3Q", (1 << 53) + 17, (1 << 54) + 99, (1 << 55) + 313)
    )
    for idx in range(4, n_kv):
        kv_chunks.append(_pack_gguf_str(f"qwen4exp.synthetic_kv_{idx:03d}") + struct.pack("<II", 4, idx))
    assert len(kv_chunks) == n_kv

    dir_chunks: List[bytes] = []
    payload_blobs: List[Tuple[int, bytes]] = []
    raw_by_name: Dict[str, bytes] = {}
    align = 32
    rel_off = 0

    for nm in tensor_order:
        orig_info = manifest["tensors"][nm]
        nd = len(orig_info["dims_gguf"])
        if nd == 1:
            dims: Tuple[int, ...] = (256,)
        elif nd == 2:
            dims = (16, 16)
        else:
            dims = (16, 8, 2)  # 3D MoE tensor (256 elements)

        # Realistic per-role qtype table matching production Base vs UD-Q2_K_XL vs UD-Q4_K_XL!
        base_q = int(orig_info["qtype_id"])
        if nm.endswith((".hc_attn_up.weight", ".hc_ffn_up.weight")):
            # In Nagi-E27-IQ4_XS v1, all 80 hc_*_up were upgraded Q6_K -> Q8_0 (matching UD-Q2_K_XL)
            base_q = TYPE_Q8_0
        elif nm in ROUTED_MOE_120_SET:
            base_q = TYPE_Q5_K if nm in q5k_moe_names else TYPE_IQ4_XS

        if role == "base_nagi_iq4":
            qid = base_q
        elif role == "ud_q2_k_xl":
            # UD-Q2_K_XL has genuine downgrades on non-grafted families that MUST NEVER be taken:
            if nm == "token_embd.weight":
                qid = TYPE_IQ4_NL  # downgrade vs base Q5_K!
            elif nm in SHEXP_120_SET:
                qid = TYPE_Q5_K    # downgrade vs base Q8_0!
            elif nm.startswith("blk.40.") and base_q == TYPE_Q5_K:
                qid = TYPE_Q4_K    # downgrade vs base Q5_K!
            elif nm in ROUTED_MOE_120_SET:
                qid = TYPE_IQ3_XXS  # 2-bit tier MoE vs base IQ4_XS/Q5_K!
            else:
                qid = base_q
        else:  # ud_q4_k_xl
            qid = base_q

        if override_qtype_fn is not None:
            qid = int(override_qtype_fn(nm, qid))
        if override_dims_fn is not None:
            dims = tuple(override_dims_fn(nm, dims))

        nel = 1
        for d in dims:
            nel *= int(d)
        raw = _make_valid_quant_bytes(nel, qid, f"{role}::{nm}")
        raw_by_name[nm] = raw

        dir_chunks.append(
            _pack_gguf_str(nm)
            + struct.pack("<I", len(dims))
            + struct.pack(f"<{len(dims)}Q", *dims)
            + struct.pack("<IQ", qid, rel_off)
        )
        payload_blobs.append((rel_off, raw))
        rel_off = ((rel_off + len(raw) + align - 1) // align) * align

    header_prefix = (
        b"GGUF"
        + struct.pack("<IQQ", 3, len(tensor_order), n_kv)
        + b"".join(kv_chunks)
        + b"".join(dir_chunks)
    )
    data_start = ((len(header_prefix) + align - 1) // align) * align

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dst_path, "wb") as f:
        f.write(header_prefix)
        if data_start > len(header_prefix):
            f.write(b"\x00" * (data_start - len(header_prefix)))
        for roff, blob in payload_blobs:
            target = data_start + roff
            cur = f.tell()
            if target > cur:
                f.write(b"\x00" * (target - cur))
            f.write(blob)
        final_sz = data_start + rel_off
        if final_sz > f.tell():
            f.write(b"\x00" * (final_sz - f.tell()))
    return raw_by_name, data_start


@pytest.fixture(scope="module")
def synthetic_trio(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    root = tmp_path_factory.mktemp("law36_trio")
    base_p = root / "Qwen4-35B-A3B-Nagi-E27-IQ4_XS-00001-of-00002.gguf"
    d1_p = root / "Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf"
    d2_p = root / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"

    base_raw, base_ds = write_synthetic_qwen4_911_gguf(base_p, role="base_nagi_iq4")
    d1_raw, _ = write_synthetic_qwen4_911_gguf(d1_p, role="ud_q2_k_xl")
    d2_raw, _ = write_synthetic_qwen4_911_gguf(d2_p, role="ud_q4_k_xl")

    d2_hdr = parse_gguf_header_file(d2_p)
    d2_range_dict: Dict[str, FetchedTensorSlice] = {}
    for nm in sorted(DONOR2_UD_Q4_150_SET):
        ti = d2_hdr.tensors[nm]
        d2_range_dict[nm] = FetchedTensorSlice(
            name=nm,
            qtype_id=ti.qtype_id,
            dims_gguf=ti.dims_gguf,
            n_elements=ti.n_elements,
            n_bytes=ti.n_bytes,
            remote_data_offset=ti.data_offset,
            cache_path=d2_p,
            cache_offset=ti.data_offset,
            sha256=hashlib.sha256(d2_raw[nm]).hexdigest(),
        )

    return {
        "base_path": base_p,
        "d1_path": d1_p,
        "d2_path": d2_p,
        "base_raw": base_raw,
        "d1_raw": d1_raw,
        "d2_raw": d2_raw,
        "base_data_start": base_ds,
        "d2_range_dict": d2_range_dict,
    }


# ---------------------------------------------------------------------------
# Mock HTTP `Range` + `302` Redirect Server for End-to-End Network Slice Tests
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _run_mock_hf_range_server(
    files_by_url_path: Dict[str, bytes],
    *,
    use_cross_host_redirect: bool = True,
    truncate_payload_ranges: bool = False,
    ignore_range_return_200: bool = False,
) -> Iterator[Tuple[str, Dict[str, Any]]]:
    stats: Dict[str, Any] = {
        "hub_requests": [],
        "cdn_range_requests": [],
        "cdn_saw_auth_header": False,
    }

    class _CDNHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.headers.get("Authorization"):
                stats["cdn_saw_auth_header"] = True
            blob = files_by_url_path.get(self.path)
            if blob is None:
                self.send_response(404)
                self.end_headers()
                return
            rng = self.headers.get("Range", "")
            stats["cdn_range_requests"].append((self.path, rng))
            if ignore_range_return_200 or not rng.startswith("bytes="):
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
                return
            m = re.match(r"^bytes=(\d+)-(\d+)$", rng)
            assert m is not None
            s_idx = int(m.group(1))
            e_idx = min(int(m.group(2)), len(blob) - 1)
            part = blob[s_idx : e_idx + 1]
            if truncate_payload_ranges and s_idx > 0:
                part = part[:-8]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {s_idx}-{s_idx + len(part) - 1}/{len(blob)}")
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            self.wfile.write(part)

    cdn_srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _CDNHandler)
    cdn_port = cdn_srv.server_address[1]
    cdn_thread = threading.Thread(target=cdn_srv.serve_forever, daemon=True)
    cdn_thread.start()

    class _HubHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            stats["hub_requests"].append(
                {
                    "path": self.path,
                    "range": self.headers.get("Range"),
                    "has_auth": bool(self.headers.get("Authorization")),
                }
            )
            if self.path not in files_by_url_path:
                self.send_response(404)
                self.end_headers()
                return
            # Redirect to distinct host:port (`localhost:<cdn_port>`) to verify cross-host Auth stripping
            redir_host = f"localhost:{cdn_port}" if use_cross_host_redirect else f"127.0.0.1:{cdn_port}"
            self.send_response(302)
            self.send_header("Location", f"http://{redir_host}{self.path}")
            self.end_headers()

    hub_srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _HubHandler)
    hub_port = hub_srv.server_address[1]
    hub_thread = threading.Thread(target=hub_srv.serve_forever, daemon=True)
    hub_thread.start()
    try:
        yield f"http://127.0.0.1:{hub_port}", stats
    finally:
        hub_srv.shutdown()
        hub_srv.server_close()
        cdn_srv.shutdown()
        cdn_srv.server_close()


# ---------------------------------------------------------------------------
# Unit Tests (>= 10 Required; 14 Comprehensive Tests Implemented)
# ---------------------------------------------------------------------------

def test_01_canonical_911_partition_and_byte_math() -> None:
    manifest = build_qwen4_911_shard1_manifest("iq4_xs")
    all_names = set(manifest["tensor_order"])
    assert len(all_names) == EXPECTED_N_TENSORS == 911
    assert EXPECTED_NAGI_IQ4_XS_BYTES == 20_514_971_744
    assert EXPECTED_NAGI_IQ4_XS_BYTES - UNSLOTH_UD_IQ4_XS_BYTES == -1_310_720

    assert len(ROUTED_MOE_120_SET) == 120
    assert len(DONOR1_UD_Q2_261_SET) == 261
    assert len(DONOR2_UD_Q4_150_SET) == 150
    assert len(G1_DONOR1_291_SET) == 291
    assert DONOR1_UD_Q2_261_SET <= all_names
    assert DONOR2_UD_Q4_150_SET <= all_names
    assert ROUTED_MOE_120_SET <= all_names
    assert len(all_names - DONOR1_UD_Q2_261_SET - DONOR2_UD_Q4_150_SET) == 500
    assert len(all_names - G1_DONOR1_291_SET) == 620

    tmap = manifest["tensors"]
    assert tmap["token_embd.weight"]["n_bytes"] == PRODUCTION_FAMILY_BYTES["token_embd_1"] == 349_634_560
    assert tmap["output.weight"]["n_bytes"] == PRODUCTION_FAMILY_BYTES["output_weight_1"] == 417_177_600
    assert sum(tmap[n]["n_bytes"] for n in SHEXP_120_SET) == PRODUCTION_FAMILY_BYTES["shexp_120"] == 133_693_440
    assert (
        sum(tmap[n]["n_bytes"] for n in DELTANET_SSM_OUT_30_SET)
        == PRODUCTION_FAMILY_BYTES["deltanet_ssm_out_30"]
        == 267_386_880
    )


def test_02_qtype_precision_rank_prevents_id_inversion() -> None:
    # Raw GGML integer IDs have IQ4_NL(20) > Q5_K(13) > Q8_0(8) > F32(0), which would miss downgrades!
    assert TYPE_IQ4_NL > TYPE_Q5_K > TYPE_Q8_0 > TYPE_F32
    assert qtype_precision_rank(TYPE_IQ4_XS) < qtype_precision_rank(TYPE_IQ4_NL)
    assert qtype_precision_rank(TYPE_IQ4_NL) < qtype_precision_rank(TYPE_Q5_K)
    assert qtype_precision_rank(TYPE_Q4_K) < qtype_precision_rank(TYPE_Q5_K)
    assert qtype_precision_rank(TYPE_Q5_K) < qtype_precision_rank(TYPE_Q6_K)
    assert qtype_precision_rank(TYPE_Q6_K) < qtype_precision_rank(TYPE_Q8_0)
    assert qtype_precision_rank(TYPE_Q8_0) < qtype_precision_rank(TYPE_BF16) < qtype_precision_rank(TYPE_F32)


def test_03_g2_ud4bit_stream_graft_911_tensors_bit_exact(
    synthetic_trio: Dict[str, Any], tmp_path: Path
) -> None:
    out_p = tmp_path / "grafted_g2.gguf"
    res = stream_graft_qwen4_shard1(
        synthetic_trio["base_path"],
        synthetic_trio["d1_path"],
        out_p,
        mode="g2_ud4bit",
        ud_q4_range_dict=synthetic_trio["d2_range_dict"],
        chunk_bytes=65536,
        strict_production=False,
        verify=True,
    )
    assert res["byte_delta_vs_base"] == 0
    assert res["n_tensors"] == 911
    assert res["n_kv"] == 70
    assert res["data_start_bytes"] == synthetic_trio["base_data_start"]
    assert res["counts_by_source"] == {"base": 500, "ud_q2_k_xl": 261, "ud_q4_k_xl": 150}
    assert res["sha256"] == hashlib.sha256(out_p.read_bytes()).hexdigest()

    out_hdr = parse_gguf_header_file(out_p)
    assert out_hdr.kv["qwen4exp.ple.layer_multipliers"] == [(1 << 53) + 17, (1 << 54) + 99, (1 << 55) + 313]

    with open(out_p, "rb") as f:
        for nm in out_hdr.tensor_order:
            ti = out_hdr.tensors[nm]
            f.seek(ti.data_offset)
            got = f.read(ti.n_bytes)
            if nm in DONOR1_UD_Q2_261_SET:
                assert got == synthetic_trio["d1_raw"][nm], f"Donor-1 mismatch on {nm}"
                assert got != synthetic_trio["base_raw"][nm]
            elif nm in DONOR2_UD_Q4_150_SET:
                assert got == synthetic_trio["d2_raw"][nm], f"Donor-2 mismatch on {nm}"
                assert got != synthetic_trio["base_raw"][nm]
            else:
                assert got == synthetic_trio["base_raw"][nm], f"Base mismatch on {nm}"


def test_04_protected_tensors_never_downgraded(
    synthetic_trio: Dict[str, Any], tmp_path: Path
) -> None:
    d1_hdr = parse_gguf_header_file(synthetic_trio["d1_path"])
    # Confirm donor1 actually carries lower-precision qtypes on protected families:
    assert d1_hdr.tensors["token_embd.weight"].qtype_id == TYPE_IQ4_NL
    assert d1_hdr.tensors["blk.0.ffn_gate_shexp.weight"].qtype_id == TYPE_Q5_K
    assert d1_hdr.tensors["blk.40.attn_q.weight"].qtype_id == TYPE_Q4_K
    assert d1_hdr.tensors["blk.0.ffn_gate_exps.weight"].qtype_id == TYPE_IQ3_XXS

    out_p = tmp_path / "grafted_protected_check.gguf"
    stream_graft_qwen4_shard1(
        synthetic_trio["base_path"],
        synthetic_trio["d1_path"],
        out_p,
        mode="g2_ud4bit",
        ud_q4_range_dict=synthetic_trio["d2_range_dict"],
        strict_production=False,
    )
    out_hdr = parse_gguf_header_file(out_p)
    assert out_hdr.tensors["token_embd.weight"].qtype_id == TYPE_Q5_K
    assert out_hdr.tensors["blk.0.ffn_gate_shexp.weight"].qtype_id == TYPE_Q8_0
    assert out_hdr.tensors["blk.40.attn_q.weight"].qtype_id == TYPE_Q5_K

    with open(out_p, "rb") as f:
        for nm in ["token_embd.weight"] + [k for k in out_hdr.tensor_order if k.startswith("blk.40.")] + sorted(ROUTED_MOE_120_SET):
            ti = out_hdr.tensors[nm]
            f.seek(ti.data_offset)
            assert f.read(ti.n_bytes) == synthetic_trio["base_raw"][nm], f"Protected tensor altered: {nm}"


def test_05_g1_cache_only_mode_291_tensors(
    synthetic_trio: Dict[str, Any], tmp_path: Path
) -> None:
    out_p = tmp_path / "grafted_g1.gguf"
    res = stream_graft_qwen4_shard1(
        synthetic_trio["base_path"],
        synthetic_trio["d1_path"],
        out_p,
        mode="g1_cache_only",
        strict_production=False,
        verify=True,
    )
    assert res["byte_delta_vs_base"] == 0
    assert res["counts_by_source"] == {"base": 620, "ud_q2_k_xl": 291, "ud_q4_k_xl": 0}

    out_hdr = parse_gguf_header_file(out_p)
    with open(out_p, "rb") as f:
        for nm in out_hdr.tensor_order:
            ti = out_hdr.tensors[nm]
            f.seek(ti.data_offset)
            got = f.read(ti.n_bytes)
            if nm in G1_DONOR1_291_SET:
                assert got == synthetic_trio["d1_raw"][nm]
            else:
                # Includes all 120 Q8_0 shexp kept bit-for-bit from Base!
                assert got == synthetic_trio["base_raw"][nm]


def test_06_fail_closed_on_donor1_qtype_mismatch(
    synthetic_trio: Dict[str, Any], tmp_path: Path
) -> None:
    bad_d1 = tmp_path / "bad_d1_qtype.gguf"
    write_synthetic_qwen4_911_gguf(
        bad_d1,
        role="ud_q2_k_xl",
        override_qtype_fn=lambda nm, q: TYPE_Q6_K if nm == "blk.3.attn_q.weight" else q,
    )
    out_p = tmp_path / "should_not_exist.gguf"
    with pytest.raises(ValueError, match=r"Donor-1 qtype mismatch on 'blk\.3\.attn_q\.weight'"):
        stream_graft_qwen4_shard1(
            synthetic_trio["base_path"],
            bad_d1,
            out_p,
            mode="g1_cache_only",
            strict_production=False,
        )
    assert not out_p.exists()


def test_07_fail_closed_on_donor1_byte_size_or_dims_mismatch(
    synthetic_trio: Dict[str, Any], tmp_path: Path
) -> None:
    bad_d1 = tmp_path / "bad_d1_dims.gguf"
    write_synthetic_qwen4_911_gguf(
        bad_d1,
        role="ud_q2_k_xl",
        override_dims_fn=lambda nm, dims: (32, 16) if nm == "blk.0.hc_attn_up.weight" else dims,
    )
    with pytest.raises(ValueError, match=r"Donor-1 dims mismatch on 'blk\.0\.hc_attn_up\.weight'"):
        build_law36_graft_plan(
            synthetic_trio["base_path"],
            bad_d1,
            mode="g1_cache_only",
            strict_production=False,
        )


def test_08_fail_closed_on_donor2_qtype_or_byte_mismatch(
    synthetic_trio: Dict[str, Any]
) -> None:
    bad_q4 = dict(synthetic_trio["d2_range_dict"])
    orig = bad_q4["blk.0.ssm_out.weight"]
    bad_q4["blk.0.ssm_out.weight"] = FetchedTensorSlice(
        name=orig.name,
        qtype_id=TYPE_Q6_K,
        dims_gguf=orig.dims_gguf,
        n_elements=orig.n_elements,
        n_bytes=orig.n_bytes,
        remote_data_offset=orig.remote_data_offset,
        cache_path=orig.cache_path,
        cache_offset=orig.cache_offset,
        sha256=orig.sha256,
    )
    with pytest.raises(ValueError, match=r"Donor-2 qtype mismatch on 'blk\.0\.ssm_out\.weight'"):
        build_law36_graft_plan(
            synthetic_trio["base_path"],
            synthetic_trio["d1_path"],
            mode="g2_ud4bit",
            ud_q4_range_dict=bad_q4,
            strict_production=False,
        )

    bad_q4_bytes = dict(synthetic_trio["d2_range_dict"])
    bad_q4_bytes["blk.0.ffn_gate_shexp.weight"] = b"\x00" * 17
    with pytest.raises(ValueError, match=r"Donor-2 byte-size mismatch on 'blk\.0\.ffn_gate_shexp\.weight'"):
        build_law36_graft_plan(
            synthetic_trio["base_path"],
            synthetic_trio["d1_path"],
            mode="g2_ud4bit",
            ud_q4_range_dict=bad_q4_bytes,
            strict_production=False,
        )


def test_09_http_range_fetcher_with_redirect_and_coalescing(
    synthetic_trio: Dict[str, Any], tmp_path: Path
) -> None:
    d2_bytes = Path(synthetic_trio["d2_path"]).read_bytes()
    url_path = "/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    cache_dir = tmp_path / "range_cache"

    with _run_mock_hf_range_server({url_path: d2_bytes}, use_cross_host_redirect=True) as (base_url, stats):
        fetched = fetch_hf_gguf_tensors_via_http_range(
            repo_id="unsloth/Qwen4-35B-A3B-GGUF",
            filename="Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            tensor_names=tuple(sorted(DONOR2_UD_Q4_150_SET)),
            cache_dir=cache_dir,
            hf_token="hf_unit_test_secret_token_do_not_leak",
            base_url=base_url,
            max_gap_bytes=32,  # merge 32B-aligned contiguous ffn_{gate,up,down}_shexp triples (120 -> 40)
        )
        assert len(fetched) == 150
        # Hub saw Authorization header, while cross-host CDN redirect stripped Authorization cleanly!
        assert all(r["has_auth"] for r in stats["hub_requests"])
        assert stats["cdn_saw_auth_header"] is False
        # 1 header Range request + 40 coalesced shexp triples + 30 ssm_out = 71 Range requests (< 151)!
        assert len(stats["cdn_range_requests"]) == 71

        for nm, sl in fetched.items():
            assert sl.read_bytes() == synthetic_trio["d2_raw"][nm]

        # Second call hits local cache_dir with ZERO new HTTP requests!
        prev_req_count = len(stats["cdn_range_requests"])
        fetched_cached = fetch_hf_gguf_tensors_via_http_range(
            repo_id="unsloth/Qwen4-35B-A3B-GGUF",
            filename="Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            tensor_names=tuple(sorted(DONOR2_UD_Q4_150_SET)),
            cache_dir=cache_dir,
            base_url=base_url,
        )
        assert len(stats["cdn_range_requests"]) == prev_req_count
        assert fetched_cached["blk.0.ssm_out.weight"].read_bytes() == synthetic_trio["d2_raw"]["blk.0.ssm_out.weight"]


def test_10_http_range_fetcher_subfolder_fallback_and_truncation_guard(
    synthetic_trio: Dict[str, Any], tmp_path: Path
) -> None:
    d2_bytes = Path(synthetic_trio["d2_path"]).read_bytes()
    sub_url_path = (
        "/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/"
        "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    )
    # 1. Bare filename automatically resolves `UD-Q4_K_XL/<filename>` when root returns 404
    with _run_mock_hf_range_server({sub_url_path: d2_bytes}) as (base_url, _):
        fetched = fetch_hf_gguf_tensors_via_http_range(
            repo_id="unsloth/Qwen4-35B-A3B-GGUF",
            filename="Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            tensor_names=("blk.0.ssm_out.weight", "blk.0.ffn_gate_shexp.weight"),
            cache_dir=tmp_path / "subfolder_cache",
            base_url=base_url,
        )
        assert fetched["blk.0.ssm_out.weight"].read_bytes() == synthetic_trio["d2_raw"]["blk.0.ssm_out.weight"]

    # 2. Truncated Range payload raises ValueError
    with _run_mock_hf_range_server({sub_url_path: d2_bytes}, truncate_payload_ranges=True) as (base_url, _):
        with pytest.raises(ValueError, match="Truncated HTTP Range response"):
            fetch_hf_gguf_tensors_via_http_range(
                repo_id="unsloth/Qwen4-35B-A3B-GGUF",
                filename="UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                tensor_names=("blk.0.ssm_out.weight",),
                cache_dir=tmp_path / "trunc_cache",
                base_url=base_url,
            )

    # 3. Server ignoring Range (returning 200 OK on offset > 0) raises RuntimeError
    with _run_mock_hf_range_server({sub_url_path: d2_bytes}, ignore_range_return_200=True) as (base_url, _):
        with pytest.raises(RuntimeError, match="Server ignored HTTP Range header"):
            fetch_hf_gguf_tensors_via_http_range(
                repo_id="unsloth/Qwen4-35B-A3B-GGUF",
                filename="UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                tensor_names=("blk.0.ssm_out.weight",),
                cache_dir=tmp_path / "no_range_cache",
                base_url=base_url,
            )


def test_11_dequantized_norm_diff_verifier_detects_moe_tampering(
    synthetic_trio: Dict[str, Any], tmp_path: Path
) -> None:
    out_p = tmp_path / "grafted_verify.gguf"
    res = stream_graft_qwen4_shard1(
        synthetic_trio["base_path"],
        synthetic_trio["d1_path"],
        out_p,
        mode="g2_ud4bit",
        ud_q4_range_dict=synthetic_trio["d2_range_dict"],
        strict_production=False,
        verify=True,
    )
    ver = res["verification"]
    assert ver["routed_moe_tensors_verified"] == 120
    assert ver["mtp_blk40_tensors_verified"] == 30
    assert ver["ssm_out_tensors_verified"] == 30
    assert ver["shexp_tensors_verified"] == 120
    assert ver["spot_dequant_l2_diffs"]["output.weight"]["l2_vs_ud35"] == 0.0
    assert ver["spot_dequant_l2_diffs"]["output.weight"]["l2_vs_dec07_base"] > 0.0
    assert ver["spot_dequant_l2_diffs"]["blk.0.ssm_out.weight"]["l2_vs_ud35"] == 0.0
    assert ver["spot_dequant_l2_diffs"]["blk.0.ssm_out.weight"]["l2_vs_dec07_base"] > 0.0

    # Flip 1 byte inside blk.19.ffn_down_exps.weight and confirm verifier fails closed!
    hdr = parse_gguf_header_file(out_p)
    moe_off = hdr.tensors["blk.19.ffn_down_exps.weight"].data_offset + 8
    buf = bytearray(out_p.read_bytes())
    buf[moe_off] ^= 0xFF
    out_p.write_bytes(bytes(buf))

    with pytest.raises(ValueError, match=r"Routed MoE tensor 'blk\.19\.ffn_down_exps\.weight' SHA256 mismatch"):
        verify_grafted_qwen4_shard1(
            out_p,
            synthetic_trio["base_path"],
            synthetic_trio["d1_path"],
            mode="g2_ud4bit",
            ud_q4_range_dict=synthetic_trio["d2_range_dict"],
            strict_production=False,
        )


def test_12_strict_production_verifier_guards(
    synthetic_trio: Dict[str, Any], tmp_path: Path
) -> None:
    # Miniature synthetic GGUF (~250 KB) must fail strict_production=True 20,514,971,744 B size gate
    with pytest.raises(ValueError, match="20,514,971,744"):
        build_law36_graft_plan(
            synthetic_trio["base_path"],
            synthetic_trio["d1_path"],
            mode="g1_cache_only",
            strict_production=True,
        )
    assert EXPECTED_DATA_START_BYTES == 11_006_560
    assert EXPECTED_N_KV == 70
    assert EXPECTED_FILE_TYPE_IQ4_XS == 30


def test_13_sha256sums_updater_preserves_other_7_lines_verbatim() -> None:
    other_7_lines = [
        "12308b39c3e4da7f3b791bf121c302366b88615200791ad7e81fb83bcbbbd74c  Nagi-E27-IQ2_XXS/Qwen4-35B-A3B-Nagi-E27-IQ2_XXS-00001-of-00002.gguf\n",
        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4  Nagi-E27-IQ2_XXS/Qwen4-35B-A3B-Nagi-E27-IQ2_XXS-00002-of-00002.gguf\n",
        "bc392a3d0c18f2f19bc234d66c5fe112b80da90c8c97a9e2ac74ba731727b762  Nagi-E27-Q2_K_XL/Qwen4-35B-A3B-Nagi-E27-Q2_K_XL-00001-of-00002.gguf\n",
        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4  Nagi-E27-Q2_K_XL/Qwen4-35B-A3B-Nagi-E27-Q2_K_XL-00002-of-00002.gguf\n",
        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4  Nagi-E27-IQ4_XS/Qwen4-35B-A3B-Nagi-E27-IQ4_XS-00002-of-00002.gguf\n",
        "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e  mmproj-BF16.gguf\n",
        "9f8e7d6c5b4a392817263544536271809f8e7d6c5b4a39281726354453627180 *Qwen4-35B-A3B-DFlash-Q8_0.gguf\n",
    ]
    old_iq4_line = (
        f"d4137bc0b870b804bd8479a938cbae8efaaf675964ce9a1e24901c3c4b4e9ff6  {TARGET_HF_IQ4_SHARD1_RELPATH}\n"
    )
    orig_text = "".join(other_7_lines[:4] + [old_iq4_line] + other_7_lines[4:])
    new_digest = "a" * 64

    updated = update_sha256sums_text(
        orig_text,
        target_relpath=TARGET_HF_IQ4_SHARD1_RELPATH,
        new_sha256=new_digest.upper(),
        expected_other_entries=7,
    )
    upd_lines = updated.splitlines(keepends=True)
    assert len(upd_lines) == 8
    assert upd_lines[4] == f"{new_digest}  {TARGET_HF_IQ4_SHARD1_RELPATH}\n"
    assert upd_lines[:4] + upd_lines[5:] == other_7_lines

    with pytest.raises(ValueError, match="Expected 7 untouched entries"):
        update_sha256sums_text(old_iq4_line, TARGET_HF_IQ4_SHARD1_RELPATH, new_digest, expected_other_entries=7)

    with pytest.raises(ValueError, match="Expected exactly 1 match"):
        update_sha256sums_text(orig_text, "nonexistent/file.gguf", new_digest, expected_other_entries=7)


def _extract_spin_image_ast_dump(script_path: Path) -> str:
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "spin_image":
                    return ast.dump(node.value)
    raise AssertionError(f"spin_image assignment not found in {script_path}")


def test_14_modal_v2_law36_dry_run_and_spin_image_parity() -> None:
    import importlib.util

    script_p = REPO_ROOT / "scripts" / "modal_qwen4_v2_law36.py"
    ref_p = REPO_ROOT / "scripts" / "modal_e27_qwen4.py"
    assert _extract_spin_image_ast_dump(script_p) == _extract_spin_image_ast_dump(ref_p)

    spec = importlib.util.spec_from_file_location("modal_qwen4_v2_law36", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rep1 = mod._dry_run_report(stage="graft_and_ppl", job="law36_graft_test_01", budget_cap=5.0)
    assert rep1["status"] == "dry_run_ok"
    assert rep1["bundle_valid"] is True
    assert rep1["server_bounds"]["work_s"] == 960
    assert rep1["server_bounds"]["timeout_s"] == 1140
    assert rep1["server_bounds"]["startup_timeout_s"] == 300

    rep2 = mod._dry_run_report(
        stage="hf_upload_v2",
        job="law36_upload_test_01",
        graft_job="law36_graft_test_01",
        budget_cap=2.0,
    )
    assert rep2["status"] == "dry_run_ok"
    assert rep2["stage_plan"]["repo_id"] == TARGET_HF_REPO_ID == "nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF"
    assert rep2["stage_plan"]["target_path_in_repo"] == TARGET_HF_IQ4_SHARD1_RELPATH
    assert rep2["server_bounds"]["work_s"] == 1200
    assert rep2["server_bounds"]["timeout_s"] == 1500
    assert rep2["server_bounds"]["startup_timeout_s"] == 300

    with pytest.raises(ValueError, match="Budget guard REFUSED"):
        mod._dry_run_report(stage="graft_and_ppl", job="law36_graft_low_cap", budget_cap=0.10)
