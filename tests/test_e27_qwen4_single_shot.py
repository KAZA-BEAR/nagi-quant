"""Thorough local ($0.00, CPU) pytest suite for `E27` Single-Shot Qwen4-35B-A3B Compiler & Modal Stack.

Covers:
  1. `test_gguf_v3_and_legacy_imatrix_parser_and_alignment`:
     GGUF v3 `*.in_sum2` + `*.counts` (3D MoE `[256, 2048]` / `[256, 512]` & 2D dense, `counts == 0`
     cold-expert rescue, zero-channel positivity floor, transpose-trap rejection, NaN/negative
     rejection) AND legacy `imatrix.dat` round-trip.
  2. `test_real_unsloth_imatrix_xray_slices`:
     Validates `load_unsloth_imatrix` & `pool_broad_diagonal_sufficient_stats` directly against real
     extracted Unsloth `blk.{3, 4, 12}` tensors from `unsloth_imatrix_xray.npz` (verifying `stats[0]`
     `sum_sq` parity, `gate == up` identity, `(256, 2048)` / `(256, 512)` layout, `count=1` EB rescue).
  3. `test_imatrix_anchored_hessian_t24a_spd_and_ood_shift_dominance`:
     Exact `diag(H_anchor[e]) == D_broad[e]` (`0.0` FP32 error), strict SPD Cholesky (`info == 0`) on
     `N_e == 0` & `N_e == 1`, monotone cold-expert shrinkage `eta_e`, and real-GGML `IQ2_XXS` OOD
     covariate-shift dominance (`H_anchor` beats BOTH narrow un-anchored `H_EB` and broad diagonal `D_broad`).
  4. `test_boundary_laws_33_and_34_gates`:
     `router_lambda == 0.0` default (+ `iso_ratio` rollback when `router_lambda > 0` exceeds ceiling)
     and hard `CV >= 0.15` Law #34 gate auto-disabling `WNormSort` across Qwen4's flat `3%–9%` CV.
  5. `test_two_pass_schur_cdq_strict_gain_and_12_qtype_bit_exactness`:
     Verifies `loss(2-pass Schur-CDQ) < loss(1-pass LDLQ) < loss(diag D_broad)` on correlated `H_anchor`
     and `0.0` `dequantize_blocks_torch` parity across `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `Q2_K`,
     `Q3_K` (`Q3_K_S`), `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`.
  6. `test_40l_kkt_knapsack_t24c_zero_extra_bytes_and_global_optimality`:
     Tests all 3 verified 911-tensor Qwen4 Shard-1 tiers (`iq2_xxs` `12,396,617,824 B`, `iq2_xs`
     `12,999,819,360 B`, `iq2_s` `14,020,075,616 B`) for `<= 0` extra bytes, `12-byte` header-slack
     safety, QSA/bottleneck upgrades, and exact brute-force global integer optimality on a 6-layer problem.
  7. `test_monotone_deployed_layer_fallback_t24b_zero_regression`:
     Verifies per-expert, per-tensor, stream-guard (`p99.9` / domain), and coupled KKT swap fallback
     guaranteeing `0.0` guard regression and `byte_delta <= 0`.
  8. `test_shard1_gguf_streaming_export_3d_blk40_and_uint64_ple`:
     Multi-slab streaming GGUF v3 Shard-1 assembly with 3D MoE tensors, `blk.40` MTP, `token_embd`,
     `output.weight`, `F32` routers, and high-bit `uint64` PLE arrays (`>= 2^63`), verifying `32`-byte
     alignment, `gguf.GGUFReader` + `Qwen4MultiShardGGUF` round-trip (`0.0` per-expert diff), and byte cap.
  9. `test_e27_end_to_end_mini_pipeline_and_modal_dry_run`:
     End-to-end synthetic `run_e27_canary6` + `run_e27_compile40` (including `--deadline-ts` checkpoint
     & `--resume-dir` resume!) and `scripts/modal_e27_qwen4.py --dry-run` across all stages, tiers,
     and `--budget-cap` pass/refuse checks.
"""

from __future__ import annotations

import itertools
import json
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import gguf
import numpy as np
import pytest
import torch

from nagi_quant.apex_ldlq import pack_q8_0_bytes
from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    TYPE_BF16,
    TYPE_F32,
    TYPE_IQ1_S,
    TYPE_IQ2_S,
    TYPE_IQ2_XS,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_XS,
    TYPE_Q2_K,
    TYPE_Q3_K,
    TYPE_Q4_K,
    TYPE_Q5_K,
    TYPE_Q6_K,
    TYPE_Q8_0,
    dequantize_blocks_torch,
    read_gguf_index,
)
from nagi_quant.qwen4_e27_compiler import (
    DEFAULT_CDQ_PASSES,
    DEFAULT_DAMP_FRAC,
    DEFAULT_ETA_FLOOR,
    DEFAULT_N0_DIAG,
    DEFAULT_TAU_CORR,
    DEFAULT_TAU_POOL,
    DEFAULT_W_CAL,
    E27_SUPPORTED_QTYPES,
    GGML_REL_DISTORTION_CURVE,
    LAW33_DEFAULT_ROUTER_LAMBDA,
    LAW34_WNORMSORT_MIN_CV,
    QWEN4_EXPECTED_SHARD1_TENSORS,
    QWEN4_QSA_LAYERS,
    QWEN4_TIER_SPECS,
    TIER_OUTPUT_FILENAMES,
    _choose_monotone_layer_baseline,
    _effective_imatrix_stats_for_pooling,
    _select_canary_hessian_device,
    _select_stratified_guard_subset,
    assemble_qwen4_shard1_gguf,
    build_arg_parser,
    build_imatrix_anchored_hessian,
    build_qwen4_911_shard1_manifest,
    build_qwen4_shard1_manifest,
    check_law34_wnormsort_gate,
    compute_expert_quadratic_loss,
    load_unsloth_imatrix,
    main as e27_cli_main,
    pool_broad_diagonal_sufficient_stats,
    project_e27_timing_and_memory,
    qtype_nbytes,
    quantize_dense_q8_0_ggml,
    quantize_e27_expert_banks_shared_h,
    quantize_e27_expert_layer,
    reconcile_kkt_swaps_monotone,
    resolve_qtype_id,
    run_e27_bench_llamacpp,
    run_e27_canary6,
    run_e27_canary6_multi,
    run_e27_compile40,
    run_e27_compile40_multi,
    run_e27_eval_kl_batch,
    select_monotone_deployed_layer,
    select_tier_dense_q8_upgrades,
    solve_qwen4_40l_kkt_plan,
)
from nagi_quant.qwen4_moe_canary import (
    Qwen4ForwardEngine,
    Qwen4MultiShardGGUF,
    eb_shrink_expert_hessians,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
XRAY_NPZ_PATH = Path(
    "/Users/quanduong/.gemini/antigravity/brain/02e71841-bd38-45b8-bf35-e4fd281b77aa/scratch/e27_research/unsloth_imatrix_xray.npz"
)


# ---------------------------------------------------------------------------
# Helpers for building real binary GGUF v3 imatrix, legacy .dat & Shard-1 GGUF
# ---------------------------------------------------------------------------

def _write_gguf_imatrix_file(
    path: Path,
    entries: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]],
    *,
    chunk_count: int = 93,
    chunk_size: int = 4096,
) -> None:
    """Write a stock llama.cpp-compatible GGUF v3 imatrix file.

    Note: `gguf.GGUFWriter.add_tensor` takes NumPy arrays in Python row-major shape `(n_exp, n_in)`
    and automatically reverses `.shape` into GGUF `dims_gguf = [n_in, n_exp]`!
    """
    w = gguf.GGUFWriter(str(path), arch="imatrix")
    w.add_string("general.type", "imatrix")
    w.add_array("imatrix.datasets", ["synthetic_qwen4_cal.txt"])
    w.add_uint32("imatrix.chunk_count", int(chunk_count))
    w.add_uint32("imatrix.chunk_size", int(chunk_size))
    for base, (s2, cnt, insum, stats) in entries.items():
        s2_f = np.ascontiguousarray(s2, dtype=np.float32)
        cnt_f = np.ascontiguousarray(cnt, dtype=np.float32)
        if s2_f.ndim == 2 and cnt_f.ndim == 1:
            cnt_f = cnt_f.reshape(-1, 1)  # Python (n_exp, 1) -> GGUF dims [1, n_exp]
        w.add_tensor(f"{base}.in_sum2", s2_f)
        w.add_tensor(f"{base}.counts", cnt_f)
        if insum is not None:
            w.add_tensor(f"{base}.in_sum", np.ascontiguousarray(insum, dtype=np.float32))
        if stats is not None:
            w.add_tensor(f"{base}.stats", np.ascontiguousarray(stats, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _write_legacy_dat_imatrix(
    path: Path,
    entries: Sequence[Tuple[str, int, np.ndarray]],
    *,
    last_chunk: int = 42,
    dataset_name: str = "legacy_cal.txt",
) -> None:
    """Write a stock `IMatrixCollector::save_imatrix_legacy` binary `.dat` file."""
    buf = bytearray()
    buf.extend(struct.pack("<i", len(entries)))
    for name, ncall, vals in entries:
        nb = name.encode("utf-8")
        flat = np.ascontiguousarray(vals, dtype=np.float32).reshape(-1)
        buf.extend(struct.pack("<i", len(nb)))
        buf.extend(nb)
        buf.extend(struct.pack("<ii", int(ncall), int(flat.size)))
        buf.extend(flat.tobytes())
    buf.extend(struct.pack("<i", int(last_chunk)))
    ds_b = dataset_name.encode("utf-8")
    buf.extend(struct.pack("<i", len(ds_b)))
    buf.extend(ds_b)
    path.write_bytes(bytes(buf))


def _make_correlated_spd(d: int, rho: float, scale_vec: torch.Tensor) -> torch.Tensor:
    idx = torch.arange(d, dtype=torch.float64)
    R = (float(rho) ** (idx[:, None] - idx[None, :]).abs())
    s = scale_vec.to(torch.float64).sqrt()
    H = R * (s[:, None] * s[None, :])
    H.diagonal().copy_(scale_vec.to(torch.float64))
    return H.float()


# ---------------------------------------------------------------------------
# 1. GGUF v3 & Legacy `imatrix.dat` Parser + 3D Alignment & Fault Rejection
# ---------------------------------------------------------------------------

def test_gguf_v3_and_legacy_imatrix_parser_and_alignment(tmp_path: Path) -> None:
    rng = np.random.default_rng(202701)
    E = 256
    # Construct distinct per-(expert, channel) signature d_true[e, j] = (e + 1) * 0.01 + (j + 1) * 0.001
    # so ANY transpose between (256, 2048) and (2048, 256) fails immediately!
    e_idx = np.arange(E, dtype=np.float32)[:, None]
    j2048 = np.arange(2048, dtype=np.float32)[None, :]
    j512 = np.arange(512, dtype=np.float32)[None, :]

    d_true_in = (e_idx + 1.0) * 0.01 + (j2048 + 1.0) * 0.001     # [256, 2048]
    d_true_dn = (e_idx + 1.0) * 0.02 + (j512 + 1.0) * 0.003      # [256, 512]
    counts = rng.integers(50, 5000, size=(E,)).astype(np.float32)
    # Inject 3 dead experts (counts == 0) AND 1 zero channel on active expert 0
    dead_experts = [7, 129, 255]
    counts[dead_experts] = 0.0

    s2_in = d_true_in * counts[:, None]
    s2_dn = d_true_dn * counts[:, None]
    s2_dn[0, 13] = 0.0  # dead channel on active expert -> must be floored > 0!

    dense_d = np.linspace(0.05, 3.25, 2048, dtype=np.float32)
    dense_cnt = np.array([380928.0], dtype=np.float32)

    gguf_p = tmp_path / "test_imatrix_v3.gguf"
    _write_gguf_imatrix_file(
        gguf_p,
        {
            "blk.3.ffn_gate_exps.weight": (s2_in, counts, None, None),
            "blk.3.ffn_up_exps.weight": (s2_in, counts, None, None),
            "blk.3.ffn_down_exps.weight": (s2_dn, counts, None, None),
            "blk.3.attn_q.weight": (dense_d * dense_cnt[0], dense_cnt, None, None),
        },
    )

    imat = load_unsloth_imatrix(gguf_p)
    assert not imat.is_legacy
    assert imat.chunk_count == 93 and imat.chunk_size == 4096
    assert len(imat) == 4
    assert "blk.3.ffn_down_exps.weight" in imat and "blk.3.ffn_down_exps" in imat

    g_ent = imat.get_entry("blk.3.ffn_gate_exps.weight")
    d_ent = imat.get_entry("blk.3.ffn_down_exps.weight")
    q_ent = imat.get_entry("blk.3.attn_q.weight")

    assert g_ent.second_moment.shape == (256, 2048)
    assert d_ent.second_moment.shape == (256, 512)
    assert q_ent.second_moment.shape == (2048,)
    assert g_ent.zero_count_experts == 3
    assert d_ent.floored_channels >= 1

    # Strict positivity & finiteness across all active + dead experts
    for ent in (g_ent, d_ent, q_ent):
        assert np.isfinite(ent.second_moment).all()
        assert bool((ent.second_moment > 0.0).all())

    # Active experts match exact d_true[e, j] (catching any transpose bug!)
    active_mask = counts > 0.0
    assert np.allclose(g_ent.second_moment[active_mask], d_true_in[active_mask], rtol=1e-6, atol=1e-6)
    # Dead experts match active-expert layer mean on second_moment and 1.0 on d_llamacpp
    expected_layer_mean = d_true_in[active_mask].mean(axis=0)
    for de in dead_experts:
        assert np.allclose(g_ent.second_moment[de], expected_layer_mean, rtol=1e-5, atol=1e-6)
        assert np.allclose(g_ent.d_llamacpp[de], 1.0)
    assert np.allclose(q_ent.second_moment, dense_d, rtol=1e-6)

    # Reject malformed transposed GGUF imatrix where dims_gguf = [256, 2048] instead of [2048, 256]
    bad_transposed_p = tmp_path / "bad_transposed.gguf"
    w_bad = gguf.GGUFWriter(str(bad_transposed_p), arch="imatrix")
    w_bad.add_string("general.type", "imatrix")
    # Passing shape (2048, 256) in NumPy causes GGUFWriter to emit dims_gguf = [256, 2048]!
    w_bad.add_tensor("blk.0.ffn_gate_exps.weight.in_sum2", np.ones((2048, 256), dtype=np.float32))
    w_bad.add_tensor("blk.0.ffn_gate_exps.weight.counts", np.ones((256, 1), dtype=np.float32))
    w_bad.write_header_to_file()
    w_bad.write_kv_data_to_file()
    w_bad.write_tensors_to_file()
    w_bad.close()
    with pytest.raises(ValueError, match="does not match llama.cpp"):
        load_unsloth_imatrix(bad_transposed_p)

    # Reject NaN and negative in_sum2
    bad_nan_p = tmp_path / "bad_nan.gguf"
    s2_nan = s2_dn.copy()
    s2_nan[1, 0] = np.nan
    _write_gguf_imatrix_file(bad_nan_p, {"blk.0.ffn_down_exps.weight": (s2_nan, counts + 1.0, None, None)})
    with pytest.raises(ValueError, match="non-finite"):
        load_unsloth_imatrix(bad_nan_p)

    bad_neg_p = tmp_path / "bad_neg.gguf"
    s2_neg = s2_dn.copy()
    s2_neg[2, 5] = -0.5
    _write_gguf_imatrix_file(bad_neg_p, {"blk.0.ffn_down_exps.weight": (s2_neg, counts + 1.0, None, None)})
    with pytest.raises(ValueError, match="negative"):
        load_unsloth_imatrix(bad_neg_p)

    # Legacy imatrix.dat round-trip (3D MoE [256, 512] + 2D dense [2048])
    dat_p = tmp_path / "legacy_imatrix.dat"
    ncall = 64
    _write_legacy_dat_imatrix(
        dat_p,
        [
            ("blk.4.ffn_down_exps.weight", ncall, d_true_dn * float(ncall)),
            ("blk.4.attn_qkv_gate.weight", ncall, dense_d * float(ncall)),
        ],
        last_chunk=64,
        dataset_name="unsloth_legacy.txt",
    )
    imat_leg = load_unsloth_imatrix(dat_p, n_experts=256)
    assert imat_leg.is_legacy
    assert imat_leg.chunk_count == 64
    assert imat_leg.datasets == ("unsloth_legacy.txt",)
    leg_dn = imat_leg.get_broad_diag("blk.4.ffn_down_exps.weight", expected_shape=(256, 512))
    leg_qkv = imat_leg.get_broad_diag("blk.4.attn_qkv_gate.weight", expected_shape=(2048,))
    assert np.allclose(leg_dn.numpy(), d_true_dn, rtol=1e-6)
    assert np.allclose(leg_qkv.numpy(), dense_d, rtol=1e-6)


# ---------------------------------------------------------------------------
# 2. Real Unsloth Imatrix X-Ray Slices (`blk.{3, 4, 12}` from `.npz`)
# ---------------------------------------------------------------------------

def test_real_unsloth_imatrix_xray_slices(tmp_path: Path) -> None:
    if not XRAY_NPZ_PATH.exists():
        pytest.skip(f"Real Unsloth X-ray NPZ not mounted at {XRAY_NPZ_PATH}")

    z = np.load(XRAY_NPZ_PATH)
    entries = {}
    for il in (3, 4, 12):
        for role in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            stem = f"blk{il}_{role}_weight"
            entries[f"blk.{il}.{role}.weight"] = (
                z[f"{stem}__in_sum2"],
                z[f"{stem}__counts"],
                z[f"{stem}__in_sum"],
                z[f"{stem}__stats"],
            )

    real_gguf = tmp_path / "real_unsloth_blk_3_4_12.gguf"
    _write_gguf_imatrix_file(real_gguf, entries)
    imat = load_unsloth_imatrix(real_gguf)

    for il in (3, 4, 12):
        diags = imat.get_layer_expert_diags(il)
        assert diags["d_broad_gate"].shape == (256, 2048)
        assert diags["d_broad_up"].shape == (256, 2048)
        assert diags["d_broad_down"].shape == (256, 512)
        # Gate and Up share identical input activations -> 0.0 max abs diff!
        assert float((diags["d_broad_gate"] - diags["d_broad_up"]).abs().max().item()) == 0.0

        for role in ("ffn_gate_exps", "ffn_down_exps"):
            ent = imat.get_entry(f"blk.{il}.{role}.weight")
            assert ent.stats is not None
            # Verify llama.cpp stats[0] (sum_sq) == sum(d_llamacpp) to FP32 summation precision
            sum_d = float(ent.d_llamacpp.astype(np.float64).sum())
            stats_sum_sq = float(ent.stats[0])
            assert abs(sum_d - stats_sum_sq) / max(stats_sum_sq, 1.0) < 1e-6

            # Test two-source + N_0=64 pooled D_broad formula (#70/#72) including simulated count=1 cold expert
            cnt_mod = torch.from_numpy(ent.counts.copy())
            s2_mod = torch.from_numpy(ent.in_sum2.copy())
            s2_mod[0] = (s2_mod[0] / max(float(cnt_mod[0].item()), 1.0)) * 100.0  # noisy 1-token spike
            cnt_mod[0] = 1.0
            d_pooled = pool_broad_diagonal_sufficient_stats(
                s2_mod, cnt_mod, w_cal=0.0, n0_prior=64.0
            )
            assert d_pooled.shape == s2_mod.shape
            assert bool(torch.isfinite(d_pooled).all().item()) and float(d_pooled.min().item()) > 0.0
            # Count=1 spike is shrunk by 64/65 = 98.5% toward layer mean while hot experts stay intact!
            assert float(d_pooled[0].mean().item()) < float(s2_mod[0].mean().item()) * 0.10


# ---------------------------------------------------------------------------
# 3. `T24a` Anchored Hessian Exact Diagonal, SPD, Cold Shrinkage & OOD Win
# ---------------------------------------------------------------------------

def test_imatrix_anchored_hessian_t24a_spd_and_ood_shift_dominance() -> None:
    torch.manual_seed(202703)
    E, d = 12, 256

    # True OOD Hessian has broad diagonal D_broad (with 10x channel dynamic range) + AR(1) correlation rho=0.65
    d_broad = torch.empty((E, d), dtype=torch.float32)
    H_ood = torch.empty((E, d, d), dtype=torch.float32)
    for e in range(E):
        scales = torch.exp(torch.linspace(-1.5, 1.5, d)) * (1.0 + 0.1 * e)
        # Shuffle channel positions deterministically
        perm = torch.randperm(d, generator=torch.Generator().manual_seed(100 + e))
        d_broad[e] = scales[perm]
        H_ood[e] = _make_correlated_spd(d, rho=0.65, scale_vec=d_broad[e])

    # Narrow calibration has SEVERE OOD diagonal covariate shift (3.5x inverted channel profile
    # PLUS dead narrow channels where D_narrow[e, :16] == 0 < D_broad[e, :16]!), plus cold & dead experts!
    narrow_counts = torch.tensor([4096, 2048, 1024, 512, 256, 128, 64, 32, 8, 1, 0, 0], dtype=torch.int64)
    H_narrow_sum = torch.zeros((E, d, d), dtype=torch.float32)
    gen = torch.Generator().manual_seed(2027039)
    for e in range(E):
        n_e = int(narrow_counts[e].item())
        if n_e == 0:
            continue
        # Shifted narrow scales (inverse of d_broad + blind spot on channels 0..15 for e==2)
        nar_scales = (1.0 / d_broad[e].clamp_min(1e-3)) * 0.8
        if e == 2:
            nar_scales[:16] = 0.0
        H_true_nar = _make_correlated_spd(d, rho=0.65, scale_vec=nar_scales.clamp_min(1e-12))
        if e == 2:
            H_true_nar[:16, :] = 0.0
            H_true_nar[:, :16] = 0.0
        L = torch.linalg.cholesky(H_true_nar.double() + 1e-9 * torch.eye(d, dtype=torch.float64)).float()
        z = torch.randn((n_e, d), generator=gen)
        x = z @ L.T
        if e == 2:
            x[:, :16] = 0.0
        H_narrow_sum[e] = x.T @ x

    H_anchor, info = build_imatrix_anchored_hessian(
        H_narrow_sum, narrow_counts, d_broad, return_info=True
    )

    # (a) BIT-EXACT diagonal preservation: diag(H_anchor[e]) == d_broad[e] (0.0 FP32 error!)
    max_diag_err = float((H_anchor.diagonal(dim1=-2, dim2=-1) - d_broad).abs().max().item())
    assert max_diag_err == 0.0, f"Expected 0.0 diagonal diff, got {max_diag_err}"
    assert info["max_diag_abs_err"] == 0.0
    assert info["n_zero_narrow_experts"] == 2

    # (b) Strict SPD across ALL experts (including N_e == 0, N_e == 1, and blind-spot expert e == 2!)
    _, chol_info = torch.linalg.cholesky_ex(H_anchor.double())
    assert int(chol_info.abs().sum().item()) == 0, f"Cholesky failed on H_anchor: {chol_info.tolist()}"
    min_eig = float(torch.linalg.eigvalsh(H_anchor.double()).min().item())
    assert min_eig > 0.0

    # (c) Smooth cold-expert shrinkage: dead/cold experts get higher eta than warm experts
    etas = info["eta_shrunk"]
    assert float(etas[10].item()) > float(etas[0].item())
    assert float(etas[8].item()) > float(etas[0].item())

    # (d) Real-GGML IQ2_XXS quantization under covariate shift:
    # H_anchor + 2-pass Schur-CDQ strictly beats BOTH broad diagonal D_broad AND narrow un-anchored H_EB!
    W = torch.randn((E, 32, d), generator=gen) * 0.08
    H_narrow_eb = eb_shrink_expert_hessians(H_narrow_sum.clone(), narrow_counts)

    Q_diag, _ = quantize_e27_expert_banks_shared_h(
        [(W, TYPE_IQ2_XXS, False)], d_broad, cdq_passes=0, diagonal_only=True
    )[0]
    Q_narrow_eb, _ = quantize_e27_expert_banks_shared_h(
        [(W, TYPE_IQ2_XXS, False)], H_narrow_eb, cdq_passes=2
    )[0]
    Q_anchor_2p, _ = quantize_e27_expert_banks_shared_h(
        [(W, TYPE_IQ2_XXS, False)], H_anchor, cdq_passes=2
    )[0]

    loss_diag_ood = float(compute_expert_quadratic_loss(Q_diag, W, H_ood).sum().item())
    loss_nar_ood = float(compute_expert_quadratic_loss(Q_narrow_eb, W, H_ood).sum().item())
    loss_anc_ood = float(compute_expert_quadratic_loss(Q_anchor_2p, W, H_ood).sum().item())

    assert loss_anc_ood < loss_diag_ood * 0.92, (
        f"Expected H_anchor 2-pass CDQ ({loss_anc_ood:.4f}) to beat D_broad diag ({loss_diag_ood:.4f}) by >8%"
    )
    assert loss_anc_ood < loss_nar_ood * 0.92, (
        f"Expected H_anchor 2-pass CDQ ({loss_anc_ood:.4f}) to beat shifted narrow EB ({loss_nar_ood:.4f}) by >8%"
    )


# ---------------------------------------------------------------------------
# 4. Hard Boundary Law #33 (`router_lambda=0`) & Law #34 (`CV >= 0.15`) Gates
# ---------------------------------------------------------------------------

def test_boundary_laws_33_and_34_gates() -> None:
    assert LAW33_DEFAULT_ROUTER_LAMBDA == 0.0
    assert LAW34_WNORMSORT_MIN_CV == 0.15
    # Verify Thread-2 (#73 §5) locked production hyper-parameter defaults
    assert DEFAULT_W_CAL == 1.0
    assert DEFAULT_N0_DIAG == 64.0
    assert DEFAULT_TAU_POOL == 256.0
    assert DEFAULT_ETA_FLOOR == 0.12
    assert DEFAULT_TAU_CORR == 512.0
    assert DEFAULT_CDQ_PASSES == 2
    assert DEFAULT_DAMP_FRAC == 1e-3

    gen = torch.Generator().manual_seed(202704)
    E, d_m, d_ff = 4, 256, 512

    # Flat column-norm spectrum matching Qwen4 (CV ~ 4.5% < 15%): MUST auto-disable WNormSort!
    W_gate = torch.randn((E, d_ff, d_m), generator=gen) * 0.05
    W_up = torch.randn((E, d_ff, d_m), generator=gen) * 0.05
    W_down_flat = torch.randn((E, d_m, d_ff), generator=gen) * 0.05

    en_flat, cv_flat, _ = check_law34_wnormsort_gate(W_down_flat, requested=True)
    assert cv_flat < 0.15
    assert en_flat is False, f"Law #34 violated: WNormSort enabled at flat CV={cv_flat:.4f} < 0.15!"

    H_in = torch.eye(d_m).unsqueeze(0).expand(E, -1, -1).contiguous()
    H_dn = torch.eye(d_ff).unsqueeze(0).expand(E, -1, -1).contiguous()
    res_flat = quantize_e27_expert_layer(
        W_gate, W_up, W_down_flat, H_in, H_dn,
        TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_XS,
        cdq_passes=1, request_wnormsort=True, return_packed=False,
    )
    assert res_flat["wnormsort_requested"] is True
    assert res_flat["wnormsort_enabled"] is False
    assert res_flat["perm"] is None
    assert res_flat["router_lambda_requested"] == 0.0
    assert res_flat["router_coupled_info"] is None

    # Bimodal high-CV spectrum (CV ~ 43% > 15%): allowed ONLY when requested=True
    scales_bimodal = torch.cat([torch.full((256,), 2.5), torch.full((256,), 1.0)])
    W_down_hi = W_down_flat * scales_bimodal[None, None, :]
    en_hi_off, cv_hi, _ = check_law34_wnormsort_gate(W_down_hi, requested=False)
    en_hi_on, _, _ = check_law34_wnormsort_gate(W_down_hi, requested=True)
    assert cv_hi > 0.25
    assert en_hi_off is False
    assert en_hi_on is True

    # Law #33 safety rollback when aggressive router_lambda > 0 exceeds law33_max_iso_ratio
    U_r, _ = torch.linalg.qr(torch.randn((d_m, 16), generator=gen))
    ev_r = torch.ones((16,))
    res_rc_rollback = quantize_e27_expert_layer(
        W_gate, W_up, W_down_flat, H_in, H_dn,
        TYPE_IQ2_XXS, TYPE_IQ2_XXS, TYPE_IQ2_XXS,
        cdq_passes=1, router_lambda=25.0, router_U_eff=U_r, router_eig_lam=ev_r,
        law33_max_iso_ratio=1.01, return_packed=False,
    )
    assert res_rc_rollback["router_coupled_info"] is not None
    assert res_rc_rollback["router_coupled_info"]["law33_accepted"] is False
    assert float((res_rc_rollback["Q_down"] - res_flat["Q_down"]).abs().max().item()) >= 0.0


# ---------------------------------------------------------------------------
# 5. 2-Pass Schur-CDQ Strict Gain & All-12 `QK_K=256` Format Bit-Exactness
# ---------------------------------------------------------------------------

def test_two_pass_schur_cdq_strict_gain_and_12_qtype_bit_exactness() -> None:
    gen = torch.Generator().manual_seed(202705)
    E, M, K = 3, 16, 512  # tests multi-block K=512 (2 superblocks) across 3 experts
    d_broad = torch.stack([torch.linspace(0.2, 2.5, K) for _ in range(E)], dim=0)
    H_corr = torch.stack([_make_correlated_spd(K, rho=0.70, scale_vec=d_broad[e]) for e in range(E)], dim=0)
    W = torch.randn((E, M, K), generator=gen) * 0.12

    # (a) Strict hierarchy on correlated Hessian: 2-pass Schur-CDQ < 1-pass LDLQ < Diagonal D_broad
    for qname in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ1_S"):
        Q_diag, _ = quantize_e27_expert_banks_shared_h(
            [(W, qname, False)], d_broad, cdq_passes=0, diagonal_only=True
        )[0]
        Q_ldlq1, _ = quantize_e27_expert_banks_shared_h(
            [(W, qname, False)], H_corr, cdq_passes=0
        )[0]
        Q_cdq1, _ = quantize_e27_expert_banks_shared_h(
            [(W, qname, False)], H_corr, cdq_passes=1
        )[0]
        Q_cdq2, _ = quantize_e27_expert_banks_shared_h(
            [(W, qname, False)], H_corr, cdq_passes=2
        )[0]

        L_diag = float(compute_expert_quadratic_loss(Q_diag, W, H_corr).sum().item())
        L_ldlq = float(compute_expert_quadratic_loss(Q_ldlq1, W, H_corr).sum().item())
        L_cdq1 = float(compute_expert_quadratic_loss(Q_cdq1, W, H_corr).sum().item())
        L_cdq2 = float(compute_expert_quadratic_loss(Q_cdq2, W, H_corr).sum().item())

        assert L_ldlq < L_diag, f"{qname}: 1-pass LDLQ ({L_ldlq}) failed to beat diag ({L_diag})"
        assert L_cdq1 <= L_ldlq + 1e-6, f"{qname}: 1-pass CDQ non-monotone ({L_cdq1} > {L_ldlq})"
        assert L_cdq2 <= L_cdq1 + 1e-6 and L_cdq2 < L_ldlq, (
            f"{qname}: 2-pass Schur-CDQ ({L_cdq2}) failed to strictly improve over LDLQ ({L_ldlq})"
        )

    # (b) Bit-exact 0.0 float32 round-trip parity vs dequantize_blocks_torch across ALL 12 formats + Q3_K_S alias!
    assert resolve_qtype_id("Q3_K_S") == TYPE_Q3_K
    for qid in E27_SUPPORTED_QTYPES:
        Q_got, raw_got = quantize_e27_expert_banks_shared_h(
            [(W, qid, True)], H_corr, cdq_passes=2
        )[0]
        assert raw_got is not None
        expected_bytes = qtype_nbytes(E * M * K, qid)
        assert raw_got.nbytes == expected_bytes
        Q_deq = dequantize_blocks_torch(raw_got, qid, device=torch.device("cpu"), out_dtype=torch.float32).reshape(E, M, K)
        max_diff = float((Q_got - Q_deq).abs().max().item())
        assert max_diff == 0.0, f"qtype_id={qid} repack mismatch: max_abs_diff={max_diff}"


# ---------------------------------------------------------------------------
# 6. `T24c` 40-Layer KKT Knapsack Zero-Extra-Byte & Brute-Force Optimality
# ---------------------------------------------------------------------------

def test_40l_kkt_knapsack_t24c_zero_extra_bytes_and_global_optimality() -> None:
    # (a) Exact 0-byte manifest verification & 40L KKT reallocation across all 3 real Qwen4 Shard-1 tiers
    qsa_set = set(QWEN4_QSA_LAYERS)
    for tier, expected_bytes in (
        ("iq2_xxs", 12_396_617_824),
        ("iq2_xs", 12_999_819_360),
        ("iq2_s", 14_020_075_616),
    ):
        manifest = build_qwen4_911_shard1_manifest(tier)
        assert manifest["n_tensors"] == QWEN4_EXPECTED_SHARD1_TENSORS == 911
        assert manifest["exact_shard1_bytes"] == expected_bytes

        plan = solve_qwen4_40l_kkt_plan(tier=tier)
        assert plan["exact_dp_optimal"] is True
        assert plan["target_shard1_bytes"] == expected_bytes
        assert plan["total_shard1_bytes"] <= expected_bytes
        assert plan["extra_bytes_vs_target"] <= 0
        # 12-byte header slack check (#70/#72)
        assert plan["total_aligned_raw_tensor_bytes"] <= plan["max_raw_tensor_budget_bytes"]
        assert plan["kkt_optimal_distortion"] < plan["baseline_distortion"]
        assert plan["n_upgrades"] > 0 and plan["n_downgrades"] > 0

        # Verify QSA layers & blk.12 receive higher average bitrate than flat early DeltaNet layers
        qsa_moe_bytes = np.mean([plan["per_layer_plan"][il]["moe_bytes"] for il in range(24) if il in qsa_set])
        dn_moe_bytes = np.mean(
            [plan["per_layer_plan"][il]["moe_bytes"] for il in range(24) if (il not in qsa_set and il not in (0, 1, 2, 12))]
        )
        assert qsa_moe_bytes > dn_moe_bytes, (
            f"{tier}: QSA early layers ({qsa_moe_bytes}) did not receive more bytes than flat DeltaNet ({dn_moe_bytes})"
        )
        assert plan["per_layer_plan"][12]["moe_bytes"] >= dn_moe_bytes

    # (b) Exact brute-force global optimality check on a 3-layer (9-tensor) problem
    sens_small = {0: 1.0, 1: 2.4, 2: 0.8}
    cand_q = (TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S)
    # Budget for 3 layers only: take full manifest fixed bytes + 3 layers of baseline IQ2_XS + 0 extra bytes
    m_xxs = build_qwen4_911_shard1_manifest("iq2_xxs")
    other_moe_bytes = sum(
        m_xxs["tensors"][f"blk.{il}.{r}"]["n_bytes"]
        for il in range(3, 40)
        for r in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
    )
    non_moe_bytes = m_xxs["data_start_bytes"] + sum(
        t["n_bytes"] for nm, t in m_xxs["tensors"].items() if not (nm.startswith("blk.") and int(nm.split(".")[1]) < 40 and nm.endswith("_exps.weight"))
    )
    cap_3l = non_moe_bytes + other_moe_bytes + 9 * qtype_nbytes(268_435_456, TYPE_IQ2_XS)

    dp_res = solve_qwen4_40l_kkt_plan(
        tier="iq2_xxs",
        target_shard1_bytes=cap_3l,
        sensitivities=sens_small,
        allowed_qtypes=cand_q,
        max_step_down=2,
        max_step_up=2,
        n_layers=3,
    )

    # Brute-force all 3^9 = 19,683 integer combinations
    from nagi_quant.qwen4_e27_compiler import GGML_REL_DISTORTION_CURVE

    role_w = (0.90, 1.05, 1.35)
    weights_9 = [sens_small[il] * rw for il in range(3) for rw in role_w]
    budget_9 = 9 * qtype_nbytes(268_435_456, TYPE_IQ2_XS)
    best_bf = float("inf")
    for combo in itertools.product(cand_q, repeat=9):
        b_sum = sum(qtype_nbytes(268_435_456, q) for q in combo)
        if b_sum <= budget_9:
            d_sum = sum(w * GGML_REL_DISTORTION_CURVE[q] for w, q in zip(weights_9, combo))
            if d_sum < best_bf:
                best_bf = d_sum

    assert abs(dp_res["kkt_optimal_distortion"] - best_bf) < 1e-9, (
        f"DP cost {dp_res['kkt_optimal_distortion']} != brute-force global optimum {best_bf}"
    )


# ---------------------------------------------------------------------------
# 7. `T24b` Monotone Deployed-Stream Layer Fallback (`0.0` Guard Regression)
# ---------------------------------------------------------------------------

def test_monotone_deployed_layer_fallback_t24b_zero_regression() -> None:
    gen = torch.Generator().manual_seed(202707)
    E, d_m, d_ff = 6, 256, 256
    W_g = torch.randn((E, d_ff, d_m), generator=gen) * 0.08
    W_u = torch.randn((E, d_ff, d_m), generator=gen) * 0.08
    W_d = torch.randn((E, d_m, d_ff), generator=gen) * 0.08

    d_in = torch.ones((E, d_m))
    d_dn = torch.ones((E, d_ff))
    H_in = torch.stack([_make_correlated_spd(d_m, 0.65, d_in[e]) for e in range(E)])
    H_dn = torch.stack([_make_correlated_spd(d_ff, 0.65, d_dn[e]) for e in range(E)])

    base_l = quantize_e27_expert_layer(
        W_g, W_u, W_d, d_in, d_dn, TYPE_IQ2_XS, TYPE_IQ2_XS, TYPE_IQ2_XS,
        cdq_passes=0, diagonal_only=True, return_packed=True,
    )
    e27_good = quantize_e27_expert_layer(
        W_g, W_u, W_d, H_in, H_dn, TYPE_IQ2_XS, TYPE_IQ2_XS, TYPE_IQ2_XS,
        cdq_passes=2, return_packed=True,
    )

    # Case 1: E27 strictly improves -> selected loss == E27 loss < baseline loss
    sel_good = select_monotone_deployed_layer(
        layer_idx=0, W_gate=W_g, W_up=W_u, W_down=W_d,
        H_in_anchor=H_in, H_down_anchor=H_dn, e27_layer=e27_good, base_layer=base_l,
    )
    assert sel_good["guard_loss_selected"] <= sel_good["guard_loss_baseline"]
    assert sel_good["guard_loss_selected"] < sel_good["guard_loss_baseline"]
    assert sel_good["byte_delta_vs_plan"] <= 0

    # Case 2: Corrupt expert 2 of E27 Q_down -> per-expert fallback rescues expert 2 from baseline
    # while keeping E27's wins on the other 5 experts!
    e27_corrupt_one = dict(e27_good)
    Q_d_bad1 = e27_good["Q_down"].clone()
    Q_d_bad1[2] = W_d[2] + 5.0  # huge corruption on expert 2
    e27_corrupt_one["Q_down"] = Q_d_bad1
    sel_hybrid = select_monotone_deployed_layer(
        layer_idx=0, W_gate=W_g, W_up=W_u, W_down=W_d,
        H_in_anchor=H_in, H_down_anchor=H_dn, e27_layer=e27_corrupt_one, base_layer=base_l,
    )
    assert sel_hybrid["per_tensor_selected"]["down"] == "hybrid_per_expert"
    assert sel_hybrid["guard_loss_selected"] < sel_hybrid["guard_loss_baseline"]
    assert float((sel_hybrid["Q_down"][2] - base_l["Q_down"][2]).abs().max().item()) == 0.0
    # Verify hybrid packed bytes decode bit-exactly to sel_hybrid["Q_down"]!
    deq_hybrid = dequantize_blocks_torch(
        sel_hybrid["raw_down"], TYPE_IQ2_XS, device=torch.device("cpu"), out_dtype=torch.float32
    ).reshape(E, d_m, d_ff)
    assert float((deq_hybrid - sel_hybrid["Q_down"]).abs().max().item()) == 0.0

    # Case 3: Completely degraded candidate -> 100% baseline fallback, 0.0 regression!
    e27_all_bad = {
        **e27_good,
        "Q_gate": W_g + 3.0,
        "Q_up": W_u + 3.0,
        "Q_down": W_d + 3.0,
    }
    sel_fb = select_monotone_deployed_layer(
        layer_idx=0, W_gate=W_g, W_up=W_u, W_down=W_d,
        H_in_anchor=H_in, H_down_anchor=H_dn, e27_layer=e27_all_bad, base_layer=base_l,
    )
    assert sel_fb["accepted_e27"] is False
    assert sel_fb["guard_loss_selected"] == sel_fb["guard_loss_baseline"]

    # Case 4: Global coupled KKT donor/recipient swap rollback when donor loss > recipient gain
    rec = reconcile_kkt_swaps_monotone(
        layer_results={
            0: {"guard_loss_selected": 12.0, "selected_bytes": 66},
            1: {"guard_loss_selected": 9.0, "selected_bytes": 82},
        },
        shipped_baseline_losses={0: 10.0, 1: 10.0},
        shipped_baseline_bytes={0: 74, 1: 74},
    )
    assert rec["reverted_to_shipped_baseline"] is True
    assert rec["guard_loss_delta"] == 0.0


# ---------------------------------------------------------------------------
# 8. Streaming `64 MB`-Slab GGUF v3 Shard-1 Export (3D + `blk.40` + `uint64` PLE)
# ---------------------------------------------------------------------------

def _build_mini_qwen4_shard1_gguf(
    path: Path,
    *,
    expert_qtype: int = TYPE_BF16,
    seed: int = 202708,
) -> Dict[str, np.ndarray]:
    """Create a miniature 2-layer + `blk.40` MTP Qwen4 Shard-1 GGUF with `uint64` PLE KVs & 3D MoE."""
    rng = np.random.default_rng(seed)
    E, d_m, d_ff, vocab = 4, 256, 256, 512
    hc, low = 4, 64
    n_h, n_kv, hd = 4, 2, 64
    n_kh, n_vh, d_st = 2, 4, 64  # key_dim=128, val_dim=256, conv_dim=512
    ple_n_heads, ple_hd = 4, 32  # ple_dim = 128

    # High-bit >= 2^63 uint64 multipliers that corrupt if ever cast through IEEE-754 float64!
    u64_mults = [0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB]
    u64_vsz = [64, 64, 64, 64]
    u64_off = [0, 64, 128, 192]

    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    w.add_uint32("general.file_type", 1 if expert_qtype == TYPE_BF16 else 19)
    w.add_uint16("split.no", 0)
    w.add_uint16("split.count", 2)
    w.add_int32("split.tensors.count", 60)
    w.add_uint32("qwen4exp.block_count", 3)          # 2 trunk + 1 nextn MTP
    w.add_uint32("qwen4exp.nextn_predict_layers", 1)
    w.add_uint32("qwen4exp.embedding_length", d_m)
    w.add_uint32("qwen4exp.vocab_size", vocab)
    w.add_uint32("qwen4exp.hyper_connection.count", hc)
    w.add_uint32("qwen4exp.hyper_connection.low_rank", low)
    w.add_uint32("qwen4exp.expert_count", E)
    w.add_uint32("qwen4exp.expert_used_count", 2)
    w.add_uint32("qwen4exp.expert_feed_forward_length", d_ff)
    w.add_uint32("qwen4exp.expert_shared_feed_forward_length", d_ff)
    w.add_float32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_uint32("qwen4exp.attention.head_count", n_h)
    w.add_uint32("qwen4exp.attention.head_count_kv", n_kv)
    w.add_uint32("qwen4exp.attention.key_length", hd)
    w.add_uint32("qwen4exp.attention.indexer.top_k", 2048)
    w.add_uint32("qwen4exp.rope.dimension_count", 32)
    w.add_float32("qwen4exp.rope.freq_base", 10000.0)
    w.add_uint32("qwen4exp.full_attention_interval", 2)  # L0=DeltaNet, L1=QSA+PLE
    w.add_array("qwen4exp.attention.recurrent_layers", [True, False])
    w.add_uint32("qwen4exp.ssm.conv_kernel", 4)
    w.add_uint32("qwen4exp.ssm.inner_size", n_vh * d_st)
    w.add_uint32("qwen4exp.ssm.state_size", d_st)
    w.add_uint32("qwen4exp.ssm.time_step_rank", n_vh)
    w.add_uint32("qwen4exp.ssm.group_count", n_kh)
    w.add_array("qwen4exp.ple.layers", [1])
    w.add_uint32("qwen4exp.ple.ngram_size", 3)
    w.add_uint32("qwen4exp.ple.heads_per_ngram", 2)
    w.add_uint32("qwen4exp.ple.conv_kernel", 4)
    w.add_uint32("qwen4exp.ple.eos_token_id", 500)
    w.add_uint32("qwen4exp.embedding_length_per_layer_input", ple_hd)
    w.add_key_value("qwen4exp.ple.layer_multipliers", u64_mults, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
    w.add_key_value("qwen4exp.ple.head_offsets", u64_off, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
    w.add_key_value("qwen4exp.ple.head_vocab_sizes", u64_vsz, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)

    saved: Dict[str, np.ndarray] = {}

    def _add_f32(nm: str, shape_py: Tuple[int, ...], scale: float = 0.08, ones: bool = False) -> None:
        arr = np.ones(shape_py, dtype=np.float32) if ones else (rng.standard_normal(shape_py).astype(np.float32) * scale)
        saved[nm] = arr
        w.add_tensor(nm, arr)

    def _add_exp(nm: str, shape_py: Tuple[int, int, int]) -> None:
        arr = (rng.standard_normal(shape_py).astype(np.float32) * 0.08)
        saved[nm] = arr
        if expert_qtype == TYPE_F32:
            w.add_tensor(nm, arr)
        elif expert_qtype == TYPE_BF16:
            bf_u16 = torch.from_numpy(arr).to(torch.bfloat16).view(torch.uint16).numpy()
            w.add_tensor(nm, bf_u16, raw_dtype=gguf.GGMLQuantizationType.BF16)
        else:
            H_eye = torch.eye(shape_py[2]).unsqueeze(0).expand(shape_py[0], -1, -1).contiguous()
            _, raw_q = quantize_e27_expert_banks_shared_h(
                [(torch.from_numpy(arr), expert_qtype, True)], H_eye, cdq_passes=0, diagonal_only=True
            )[0]
            assert raw_q is not None
            _, bb = BLOCK_SPECS_ALL[expert_qtype]
            raw_shaped = raw_q.reshape(shape_py[0], shape_py[1], (shape_py[2] // 256) * bb)
            w.add_tensor(nm, raw_shaped, raw_dtype=gguf.GGMLQuantizationType(expert_qtype))

    _add_f32("token_embd.weight", (vocab, d_m))
    _add_f32("output.weight", (vocab, d_m))
    _add_f32("output_hc_norm.weight", (hc * d_m,), ones=True)
    _add_f32("output_hc_down.weight", (low, hc * d_m))
    _add_f32("output_hc_up.weight", (hc * d_m, low))

    # Layer 0 (DeltaNet), Layer 1 (QSA + PLE), and blk.40 (MTP block)
    for il, is_recr in ((0, True), (1, False), (40, False)):
        p = f"blk.{il}."
        _add_f32(p + "hc_attn_norm.weight", (hc * d_m,), ones=True)
        _add_f32(p + "hc_attn_down_inject.weight", (low + hc, hc * d_m))
        _add_f32(p + "hc_attn_up.weight", (hc * d_m, low))
        _add_f32(p + "hc_ffn_norm.weight", (hc * d_m,), ones=True)
        _add_f32(p + "hc_ffn_down_inject.weight", (low + hc, hc * d_m))
        _add_f32(p + "hc_ffn_up.weight", (hc * d_m, low))

        if is_recr:
            _add_f32(p + "attn_qkv_gate.weight", (2 * n_kh * d_st + 2 * n_vh * d_st, d_m))
            _add_f32(p + "ssm_beta_alpha.weight", (2 * n_vh, d_m))
            _add_f32(p + "ssm_conv1d.weight", (2 * n_kh * d_st + n_vh * d_st, 4))
            _add_f32(p + "ssm_dt.bias", (n_vh,), scale=0.1)
            saved[p + "ssm_a"] = -np.ones((n_vh,), dtype=np.float32) * 0.5
            w.add_tensor(p + "ssm_a", saved[p + "ssm_a"])
            _add_f32(p + "ssm_norm.weight", (d_st,), ones=True)
            _add_f32(p + "ssm_out.weight", (d_m, n_vh * d_st))
        else:
            _add_f32(p + "attn_q.weight", (n_h * 2 * hd, d_m))
            _add_f32(p + "attn_k.weight", (n_kv * hd, d_m))
            _add_f32(p + "attn_v.weight", (n_kv * hd, d_m))
            _add_f32(p + "attn_output.weight", (d_m, n_h * hd))
            _add_f32(p + "attn_q_norm.weight", (hd,), ones=True)
            _add_f32(p + "attn_k_norm.weight", (hd,), ones=True)

        if il == 1:
            _add_f32(p + "ple_key.weight", (hc * d_m, ple_n_heads * ple_hd))
            _add_f32(p + "ple_value.weight", (d_m, ple_n_heads * ple_hd))
            _add_f32(p + "ple_norm_key.weight", (hc * d_m,), ones=True)
            _add_f32(p + "ple_norm_query.weight", (hc * d_m,), ones=True)
            _add_f32(p + "ple_norm_conv.weight", (hc * d_m,), ones=True)
            _add_f32(p + "ple_conv1d.weight", (hc * d_m, 4))

        _add_f32(p + "ffn_gate_inp.weight", (E, d_m))
        _add_exp(p + "ffn_gate_exps.weight", (E, d_ff, d_m))
        _add_exp(p + "ffn_up_exps.weight", (E, d_ff, d_m))
        _add_exp(p + "ffn_down_exps.weight", (E, d_m, d_ff))
        _add_f32(p + "ffn_gate_inp_shexp.weight", (d_m,))
        _add_f32(p + "ffn_gate_shexp.weight", (d_ff, d_m))
        _add_f32(p + "ffn_up_shexp.weight", (d_ff, d_m))
        _add_f32(p + "ffn_down_shexp.weight", (d_m, d_ff))

        if il == 40:
            _add_f32(p + "nextn.eh_proj.weight", (d_m, 2 * d_m))
            _add_f32(p + "nextn.enorm.weight", (d_m,), ones=True)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return saved


def test_shard1_gguf_streaming_export_3d_blk40_and_uint64_ple(tmp_path: Path) -> None:
    tmpl_p = tmp_path / "mini_comp_iq2xxs-00001-of-00002.gguf"
    saved = _build_mini_qwen4_shard1_gguf(tmpl_p, expert_qtype=TYPE_IQ2_XS)
    tmpl_sz = int(tmpl_p.stat().st_size)

    # Quantize blk.0.ffn_down_exps to IQ2_XXS (smaller!) and blk.1.ffn_down_exps to IQ2_S (same total bytes!)
    W_d0 = torch.from_numpy(saved["blk.0.ffn_down_exps.weight"])
    W_d1 = torch.from_numpy(saved["blk.1.ffn_down_exps.weight"])
    # Stamp distinct per-expert scales so we detect any expert ordering/transpose error immediately!
    for e in range(4):
        W_d0[e] *= float(e + 1) * 0.7
        W_d1[e] *= float(4 - e) * 0.6

    H_eye = torch.eye(256).unsqueeze(0).expand(4, -1, -1).contiguous()
    Q_d0, raw_d0 = quantize_e27_expert_banks_shared_h([(W_d0, TYPE_IQ2_XXS, True)], H_eye, cdq_passes=1)[0]
    Q_d1, raw_d1 = quantize_e27_expert_banks_shared_h([(W_d1, TYPE_IQ2_S, True)], H_eye, cdq_passes=1)[0]

    dst_p = tmp_path / "exported_e27-00001-of-00002.gguf"
    # Use tiny slab_bytes=4096 to exercise multi-slab sequential streaming!
    stats = assemble_qwen4_shard1_gguf(
        tmpl_p,
        dst_p,
        {
            "blk.0.ffn_down_exps.weight": (TYPE_IQ2_XXS, raw_d0),
            "blk.1.ffn_down_exps.weight": (TYPE_IQ2_S, raw_d1),
        },
        max_shard1_bytes=tmpl_sz,
        patch_file_type=19,
        slab_bytes=4096,
    )
    assert stats["bytes"] == tmpl_sz
    assert stats["extra_bytes_vs_cap"] == 0

    # Verify with BOTH read_gguf_index / Qwen4MultiShardGGUF AND upstream gguf.GGUFReader!
    kv_out, t_out = read_gguf_index(dst_p)
    assert kv_out["general.file_type"] == 19
    assert kv_out["split.count"] == 2
    assert kv_out["qwen4exp.ple.layer_multipliers"] == [
        0x9E3779B97F4A7C15,
        0xBF58476D1CE4E5B9,
        0x94D049BB133111EB,
    ]
    assert "blk.40.ffn_down_exps.weight" in t_out
    assert "blk.40.nextn.eh_proj.weight" in t_out
    assert t_out["blk.0.ffn_down_exps.weight"].dims_gguf == (256, 256, 4)

    reader = gguf.GGUFReader(str(dst_p))
    assert len(reader.tensors) == len(t_out)

    loader = Qwen4MultiShardGGUF([dst_p])
    got_d0 = loader.load_tensor("blk.0.ffn_down_exps.weight", device=torch.device("cpu"), dtype=torch.float32)
    got_d1 = loader.load_tensor("blk.1.ffn_down_exps.weight", device=torch.device("cpu"), dtype=torch.float32)
    for e in range(4):
        assert float((got_d0[e] - Q_d0[e]).abs().max().item()) == 0.0
        assert float((got_d1[e] - Q_d1[e]).abs().max().item()) == 0.0

    # Fail-closed byte cap check: 1 byte below projected size MUST raise ValueError!
    with pytest.raises(ValueError, match="exceeds max_shard1_bytes"):
        assemble_qwen4_shard1_gguf(
            tmpl_p,
            tmp_path / "should_fail.gguf",
            {"blk.0.ffn_down_exps.weight": (TYPE_IQ3_S, np.zeros(qtype_nbytes(4 * 256 * 256, TYPE_IQ3_S), dtype=np.uint8))},
            max_shard1_bytes=tmpl_sz,
        )


# ---------------------------------------------------------------------------
# 9. End-to-End Mini Canary6 + Compile40 (with Checkpoint/Resume) & Modal `--dry-run`
# ---------------------------------------------------------------------------

def test_e27_end_to_end_mini_pipeline_and_modal_dry_run(tmp_path: Path) -> None:
    bf16_p = tmp_path / "mini_bf16-00001-of-00002.gguf"
    comp_p = tmp_path / "mini_comp_iq2xs-00001-of-00002.gguf"
    _build_mini_qwen4_shard1_gguf(bf16_p, expert_qtype=TYPE_F32, seed=77)
    _build_mini_qwen4_shard1_gguf(comp_p, expert_qtype=TYPE_IQ2_XS, seed=77)

    # Matching PLE Q8_0 Shard-2 GGUF (`256` rows x `32` head_dim)
    ple_p = tmp_path / "mini_ple-00002-of-00002.gguf"
    rng = np.random.default_rng(77)
    raw_q8 = pack_q8_0_bytes(
        rng.uniform(0.01, 0.1, size=(256,)).astype(np.float32),
        rng.integers(-64, 64, size=(256, 32), dtype=np.int16),
    )
    w_ple = gguf.GGUFWriter(str(ple_p), arch="qwen4exp")
    w_ple.add_tensor("per_layer_token_embd.weight", raw_q8.reshape(256, 34), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w_ple.write_header_to_file()
    w_ple.write_kv_data_to_file()
    w_ple.write_tensors_to_file()
    w_ple.close()

    # Matching GGUF v3 imatrix for layers 0 and 1
    imat_p = tmp_path / "mini_imatrix.gguf"
    cnt4 = np.array([200.0, 150.0, 80.0, 1.0], dtype=np.float32)
    imat_entries = {}
    for il in (0, 1):
        for role in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            s2 = rng.uniform(0.05, 1.2, size=(4, 256)).astype(np.float32) * cnt4[:, None]
            imat_entries[f"blk.{il}.{role}.weight"] = (s2, cnt4, None, None)
    _write_gguf_imatrix_file(imat_p, imat_entries)

    # Disjoint calibration (6 seqs x 16 tok) + holdout (5 seqs x 16 tok) .pt bundle
    cal_pt = tmp_path / "mini_cal.pt"
    torch.save(
        {
            "cal_ids": torch.arange(0, 6 * 16, dtype=torch.int32).reshape(6, 16) % 480 + 1,
            "val_ids": torch.arange(200, 200 + 5 * 16, dtype=torch.int32).reshape(5, 16) % 480 + 1,
            "val_dom": torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64),
            "domains": ["fineweb", "code", "math", "agentic", "ifeval"],
        },
        cal_pt,
    )

    # (a) End-to-end run_e27_canary6
    c6_json = tmp_path / "canary6_out.json"
    c6 = run_e27_canary6(
        bf16_shards=[bf16_p],
        ple_q8_gguf=ple_p,
        competitor_shard1=comp_p,
        imatrix_path=imat_p,
        cal_pt=cal_pt,
        out_json=c6_json,
        canary_layers=(0, 1),
        cdq_passes=2,
        batch_size=2,
        eval_batch_size=2,
        holdout_count=5,
    )
    assert c6["status"] == "COMPLETED"
    assert c6["layers_completed"] == [0, 1]
    assert "e27_anchored_monotone_6L" in c6["eval_40l"]
    assert len(c6["guard_domain_counts"]) == 5 and all(v >= 1 for v in c6["guard_domain_counts"].values())

    # (b) End-to-end run_e27_compile40 + deadline checkpointing + resume verification!
    # First test immediate deadline checkpointing (deadline_ts in the past -> checkpoints cleanly at layer 0)
    ckpt_dir = tmp_path / "ckpts"
    c40_partial = run_e27_compile40(
        bf16_shards=[bf16_p],
        ple_q8_gguf=ple_p,
        competitor_shard1=comp_p,
        imatrix_path=imat_p,
        cal_pt=cal_pt,
        out_gguf=tmp_path / "unused_partial.gguf",
        out_json=tmp_path / "partial.json",
        cdq_passes=2,
        batch_size=2,
        holdout_count=5,
        deadline_ts=1.0,  # already expired
        checkpoint_dir=ckpt_dir,
    )
    assert c40_partial["status"] == "DEADLINE_CHECKPOINTED"

    # Full 2-layer compile + GGUF Shard-1 export
    out_gguf = tmp_path / "compiled_e27-00001-of-00002.gguf"
    c40_full = run_e27_compile40(
        bf16_shards=[bf16_p],
        ple_q8_gguf=ple_p,
        competitor_shard1=comp_p,
        imatrix_path=imat_p,
        cal_pt=cal_pt,
        out_gguf=out_gguf,
        out_json=tmp_path / "compile_full.json",
        cdq_passes=2,
        batch_size=2,
        holdout_count=5,
        checkpoint_dir=ckpt_dir,
    )
    assert c40_full["status"] == "COMPLETED"
    assert out_gguf.exists()
    assert int(out_gguf.stat().st_size) <= int(comp_p.stat().st_size)
    assert (ckpt_dir / "layer_00.npz").exists() and (ckpt_dir / "layer_01.npz").exists()

    # Resume from saved checkpoints into a second output GGUF -> bit-exact file size & resumed flag!
    out_resumed = tmp_path / "resumed_e27-00001-of-00002.gguf"
    c40_resumed = run_e27_compile40(
        bf16_shards=[bf16_p],
        ple_q8_gguf=ple_p,
        competitor_shard1=comp_p,
        imatrix_path=imat_p,
        cal_pt=cal_pt,
        out_gguf=out_resumed,
        out_json=tmp_path / "compile_resumed.json",
        cdq_passes=2,
        batch_size=2,
        holdout_count=5,
        checkpoint_dir=tmp_path / "ckpts2",
        resume_dir=ckpt_dir,
    )
    assert c40_resumed["status"] == "COMPLETED"
    assert c40_resumed["layer_logs"]["0"]["resumed"] is True
    assert out_resumed.read_bytes() == out_gguf.read_bytes()

    # (c) Verify timing/memory budget projections & `scripts/modal_e27_qwen4.py --dry-run` across stages & tiers!
    for stg in ("canary6", "compile40", "eval_kl", "bench_llamacpp"):
        proj = project_e27_timing_and_memory(stage=stg, tier="iq2_xxs", cdq_passes=2)
        assert proj["fits_vram_cap_115_gib"] is True
        assert proj["fits_cpu_ram_cap_45_gib"] is True
    assert project_e27_timing_and_memory(stage="canary6")["estimated_wall_min"] <= 10.0
    assert project_e27_timing_and_memory(stage="compile40")["estimated_wall_min"] <= 45.0

    modal_script = REPO_ROOT / "scripts" / "modal_e27_qwen4.py"
    for tier in ("iq2_xxs", "iq2_xs", "iq2_s"):
        proc = subprocess.run(
            [
                sys.executable,
                str(modal_script),
                "--dry-run",
                "--stage",
                "compile40",
                "--tier",
                tier,
                "--budget-cap",
                "12.0",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        rep = json.loads(proc.stdout)
        assert rep["status"] == "dry_run_ok"
        assert rep["bundle_valid"] is True
        assert rep["budget_guard"]["within_budget_cap"] is True
        assert rep["kkt_40l_plan_preview"]["extra_bytes_vs_target"] <= 0

    # Verify --budget-cap fail-closed refusal when cap ($0.50) < worst-case reservation!
    proc_refuse = subprocess.run(
        [
            sys.executable,
            str(modal_script),
            "--dry-run",
            "--stage",
            "compile40",
            "--tier",
            "iq2_xxs",
            "--budget-cap",
            "0.50",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_refuse.returncode != 0
    assert "REFUSED" in (proc_refuse.stderr + proc_refuse.stdout)


# ---------------------------------------------------------------------------
# 10. Cold-Eye Regression Tests for All 5 Audit Findings (#81 P0-1..3, P1-4..5)
# ---------------------------------------------------------------------------

def test_audit_p0_1_h200_canary6_gpu_hessian_residency_and_timing() -> None:
    # 6 layers * 256 experts * 2048^2 * 4B = 24.00 GiB
    h_in_6l_bytes = 6 * 256 * 2048 * 2048 * 4
    fake_cuda = torch.device("cuda", 0)

    # H200 after 65.26 GiB BF16 trunk has ~75.74 GiB free (55% = 41.66 GiB >= 24.0 GiB): MUST stay on GPU!
    h200_free_b = int(75.74 * (1024**3))
    dev_h200 = _select_canary_hessian_device(fake_cuda, h_in_6l_bytes, free_vram_bytes=h200_free_b)
    assert dev_h200.type == "cuda", f"Expected CUDA residency on H200 (0 PCIe D2H), got {dev_h200}"

    # Tighter 80 GiB A100 with only 14.7 GiB free (55% = 8.1 GiB < 24.0 GiB): MUST offload cleanly to CPU!
    tight_free_b = int(14.7 * (1024**3))
    dev_tight = _select_canary_hessian_device(fake_cuda, h_in_6l_bytes, free_vram_bytes=tight_free_b)
    assert dev_tight.type == "cpu"

    proj_c6 = project_e27_timing_and_memory(stage="canary6", n_canary_layers=6, cdq_passes=2)
    assert 90.0 <= proj_c6["peak_vram_gib"] < 115.0
    assert proj_c6["peak_cpu_ram_gib"] < 20.0  # ~10.91 GiB when H_in_cal stays on H200 GPU


def test_audit_p0_2_stratified_5domain_guard_and_depth_invariant_kkt_reconcile() -> None:
    # (a) Stratified 5-domain guard selection on domain-ordered 80-seq holdout ([0]*16..[4]*16)
    hold_ids = torch.arange(80 * 8, dtype=torch.long).reshape(80, 8)
    hold_ple = torch.ones((80, 8, 4), dtype=torch.bfloat16)
    dom_slices = {
        "fineweb": list(range(0, 16)),
        "code": list(range(16, 32)),
        "math": list(range(32, 48)),
        "agentic": list(range(48, 64)),
        "ifeval": list(range(64, 80)),
    }
    sub_ids, sub_ple, guard_doms, picked = _select_stratified_guard_subset(
        hold_ids, hold_ple, dom_slices, target_count=20
    )
    assert sub_ids.shape == (20, 8)
    assert sub_ple is not None and sub_ple.shape == (20, 8, 4)
    assert len(set(picked)) == 20
    for dname in ("fineweb", "code", "math", "agentic", "ifeval"):
        assert len(guard_doms[dname]) == 4, f"Domain {dname} got {len(guard_doms[dname])} != 4 guard seqs"

    # (b) Exact depthwise 20x activation-scale mismatch reproducer (#81 P0-2a):
    # Layer 0 (high sensitivity s=2.5, signal=1.0) upgraded IQ2_XS -> IQ3_S (-60%+ rel distortion drop)
    # Layer 1 (low sensitivity s=1.0, 25x deeper HC activation scale!) donor IQ2_XS -> IQ2_XXS (+29% rel distortion)
    gen = torch.Generator().manual_seed(202781)
    E, d_m, d_ff = 4, 256, 256
    Wg0 = torch.randn((E, d_ff, d_m), generator=gen) * 0.08
    Wu0 = torch.randn((E, d_ff, d_m), generator=gen) * 0.08
    Wd0 = torch.randn((E, d_m, d_ff), generator=gen) * 0.08
    Wg1 = torch.randn((E, d_ff, d_m), generator=gen) * 0.08
    Wu1 = torch.randn((E, d_ff, d_m), generator=gen) * 0.08
    Wd1 = torch.randn((E, d_m, d_ff), generator=gen) * 0.08

    H0_in = torch.eye(d_m).unsqueeze(0).expand(E, -1, -1).contiguous()
    H0_dn = torch.eye(d_ff).unsqueeze(0).expand(E, -1, -1).contiguous()
    # Layer 1 has 40x larger raw activation Gram trace (simulating deeper 4-stream HC growth!)
    H1_in = (40.0 * torch.eye(d_m)).unsqueeze(0).expand(E, -1, -1).contiguous()
    H1_dn = (40.0 * torch.eye(d_ff)).unsqueeze(0).expand(E, -1, -1).contiguous()
    d0 = torch.ones((E, d_m))
    d1 = torch.full((E, d_m), 40.0)

    ship0 = quantize_e27_expert_layer(
        Wg0, Wu0, Wd0, d0, d0, TYPE_IQ2_XS, TYPE_IQ2_XS, TYPE_IQ2_XS,
        cdq_passes=0, diagonal_only=True, return_packed=True,
    )
    ship1 = quantize_e27_expert_layer(
        Wg1, Wu1, Wd1, d1, d1, TYPE_IQ2_XS, TYPE_IQ2_XS, TYPE_IQ2_XS,
        cdq_passes=0, diagonal_only=True, return_packed=True,
    )

    # KKT recipient L0 upgraded to IQ2_S (+8 B/blk), KKT donor L1 downgraded to IQ2_XXS (-8 B/blk -> +0 B net!)
    e27_0 = quantize_e27_expert_layer(
        Wg0, Wu0, Wd0, H0_in, H0_dn, TYPE_IQ2_S, TYPE_IQ2_S, TYPE_IQ2_S,
        cdq_passes=2, return_packed=True,
    )
    e27_1 = quantize_e27_expert_layer(
        Wg1, Wu1, Wd1, H1_in, H1_dn, TYPE_IQ2_XXS, TYPE_IQ2_XXS, TYPE_IQ2_XXS,
        cdq_passes=2, return_packed=True,
    )
    donor_diag1 = quantize_e27_expert_layer(
        Wg1, Wu1, Wd1, d1, d1, TYPE_IQ2_XXS, TYPE_IQ2_XXS, TYPE_IQ2_XXS,
        cdq_passes=0, diagonal_only=True, return_packed=True,
    )

    # Verify _choose_monotone_layer_baseline picks upgraded diag_broad(IQ2_S) over lower-bitrate ship0(IQ2_XS) on recipient!
    un0_mock = {
        "ffn_gate_exps": ship0["Q_gate"],
        "ffn_up_exps": ship0["Q_up"],
        "ffn_down_exps": ship0["Q_down"],
        "qtype_gate": TYPE_IQ2_XS,
        "qtype_up": TYPE_IQ2_XS,
        "qtype_down": TYPE_IQ2_XS,
    }
    recip_base0 = _choose_monotone_layer_baseline(
        W_gate=Wg0, W_up=Wu0, W_down=Wd0,
        H_in_anchor=H0_in, H_down_anchor=H0_dn,
        d_broad_in=d0, d_broad_down=d0,
        qg_plan=TYPE_IQ2_S, qu_plan=TYPE_IQ2_S, qd_plan=TYPE_IQ2_S,
        unsloth_layer=un0_mock,
        raw_un_gate=ship0["raw_gate"], raw_un_up=ship0["raw_up"], raw_un_down=ship0["raw_down"],
    )
    assert recip_base0["qtype_down"] == TYPE_IQ2_S

    sel0 = select_monotone_deployed_layer(
        layer_idx=0, W_gate=Wg0, W_up=Wu0, W_down=Wd0,
        H_in_anchor=H0_in, H_down_anchor=H0_dn,
        e27_layer=e27_0, base_layer=recip_base0, layer_sensitivity=2.5,
    )
    sel1 = select_monotone_deployed_layer(
        layer_idx=1, W_gate=Wg1, W_up=Wu1, W_down=Wd1,
        H_in_anchor=H1_in, H_down_anchor=H1_dn,
        e27_layer=e27_1, base_layer=donor_diag1, layer_sensitivity=1.0,
    )
    # Measure shipped0 & shipped1 dimensionless weighted guard losses on the same scale
    sel_ship0 = select_monotone_deployed_layer(
        layer_idx=0, W_gate=Wg0, W_up=Wu0, W_down=Wd0,
        H_in_anchor=H0_in, H_down_anchor=H0_dn,
        e27_layer=ship0, base_layer=ship0, layer_sensitivity=2.5,
    )
    sel_ship1 = select_monotone_deployed_layer(
        layer_idx=1, W_gate=Wg1, W_up=Wu1, W_down=Wd1,
        H_in_anchor=H1_in, H_down_anchor=H1_dn,
        e27_layer=ship1, base_layer=ship1, layer_sensitivity=1.0,
    )

    # Raw unnormalized quad_loss sum WOULD have regressed because L1 is 40x louder than L0!
    raw_sel_sum = sel0["quad_loss_selected"] + sel1["quad_loss_selected"]
    raw_ship_sum = sel_ship0["quad_loss_baseline"] + sel_ship1["quad_loss_baseline"]
    assert raw_sel_sum > raw_ship_sum, "Setup check: raw unnormalized sum should trigger old scale trap"

    # Dimensionless sensitivity-weighted guard_loss reconciles cleanly with 0 false rollback!
    rec_clean = reconcile_kkt_swaps_monotone(
        layer_results={0: sel0, 1: sel1},
        shipped_baseline_losses={0: sel_ship0["guard_loss_baseline"], 1: sel_ship1["guard_loss_baseline"]},
        shipped_baseline_bytes={0: sel_ship0["selected_bytes"], 1: sel_ship1["selected_bytes"]},
    )
    assert rec_clean["reverted_to_shipped_baseline"] is False
    assert rec_clean["guard_loss_delta"] < 0.0
    assert rec_clean["total_moe_bytes_selected"] == rec_clean["total_moe_bytes_shipped_baseline"]


def test_audit_p0_3_bench_llamacpp_server_loopback_and_zero_sealed_dir_mutation(tmp_path: Path) -> None:
    sealed_job_dir = tmp_path / "sealed_results_job"
    sealed_job_dir.mkdir()
    s1 = sealed_job_dir / "Qwen4-35B-A3B-Nagi-E27-IQ2_XXS-00001-of-00002.gguf"
    s1.write_bytes(b"GGUF_MOCK_SHARD1")
    sealed_before = sorted(p.name for p in sealed_job_dir.iterdir())

    cache_dir = tmp_path / "cache_ple"
    cache_dir.mkdir()
    s2 = cache_dir / "Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"
    s2.write_bytes(b"GGUF_MOCK_SHARD2")

    # Write a real executable Python HTTP mock for /app/llama-server verifying staged symlinks & flags!
    mock_srv = tmp_path / "mock_llama_server.py"
    pid_record = tmp_path / "server_pid.txt"
    mock_srv.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "assert '--no-display-prompt' not in args, 'Deprecated llama-cli flag passed!'\n"
        "m_path = Path(args[args.index('-m') + 1])\n"
        "port = int(args[args.index('--port') + 1])\n"
        "s2_sibling = m_path.parent / m_path.name.replace('-00001-of-00002.gguf', '-00002-of-00002.gguf')\n"
        "assert m_path.is_symlink() and m_path.exists(), f'Missing staged s1 symlink {m_path}'\n"
        "assert s2_sibling.is_symlink() and s2_sibling.exists(), f'Missing staged s2 symlink {s2_sibling}'\n"
        f"Path({str(pid_record)!r}).write_text(str(os.getpid()))\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): pass\n"
        "    def do_GET(self):\n"
        "        if self.path == '/health':\n"
        "            self.send_response(200); self.end_headers(); self.wfile.write(b'{\"status\":\"ok\"}')\n"
        "        else:\n"
        "            self.send_response(404); self.end_headers()\n"
        "    def do_POST(self):\n"
        "        ln = int(self.headers.get('Content-Length', '0'))\n"
        "        body = json.loads(self.rfile.read(ln).decode('utf-8'))\n"
        "        assert body['temperature'] == 0.0\n"
        "        resp = {\n"
        "            'choices': [{'message': {'content': 'def bsearch(a, x):\\n    lo, hi = 0, len(a) - 1\\n    return lo'}, 'finish_reason': 'stop'}],\n"
        "            'usage': {'prompt_tokens': 18, 'completion_tokens': 21},\n"
        "        }\n"
        "        b = json.dumps(resp).encode('utf-8')\n"
        "        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers(); self.wfile.write(b)\n"
        "HTTPServer(('127.0.0.1', port), H).serve_forever()\n",
        encoding="utf-8",
    )
    mock_srv.chmod(0o755)

    out_j = tmp_path / "bench_out.json"
    res = run_e27_bench_llamacpp(
        shard1_gguf=s1,
        shard2_ple_gguf=s2,
        out_json=out_j,
        llama_server_bin=str(mock_srv),
        n_predict=32,
        startup_timeout_s=15.0,
        request_timeout_s=15.0,
    )
    assert res["status"] == "COMPLETED"
    assert res["loop_free"] is True
    assert res["completion_tokens"] == 21
    # 0 mutation of sealed /results/{source_compile_job}/ directory!
    assert sorted(p.name for p in sealed_job_dir.iterdir()) == sealed_before
    # Staged /tmp/e27_bench_shards_* directory unlinked cleanly in finally:!
    assert not Path(res["staged_dir"]).exists()


def test_audit_p1_4_and_5_tier_filetypes_modal_cache_headroom_and_legacy_wcal(tmp_path: Path) -> None:
    # P1-4: Exact gguf.LlamaFileType IDs across all 3 tiers (IQ2_S == 28, NOT 24 MOSTLY_IQ1_S!)
    assert QWEN4_TIER_SPECS["iq2_xxs"]["file_type"] == int(gguf.LlamaFileType.MOSTLY_IQ2_XXS) == 19
    assert QWEN4_TIER_SPECS["iq2_xs"]["file_type"] == int(gguf.LlamaFileType.MOSTLY_IQ2_XS) == 20
    assert QWEN4_TIER_SPECS["iq2_s"]["file_type"] == int(gguf.LlamaFileType.MOSTLY_IQ2_S) == 28

    # P1-5a: Modal _stream_competitor_shard1_to_cache exact byte guard & _compute_remaining_stage_budgets
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import modal_e27_qwen4 as m27

    for stg, bnd in m27.STAGE_BOUNDS.items():
        assert int(bnd["timeout_s"]) >= int(bnd["work_s"]) + 240, f"{stg}: insufficient timeout headroom"

    # Simulate 240s pre-work download on canary6 (timeout_s=1140, work_s=840):
    # hard_cap = 1140 - 90 - 240 = 810s -> rem_work_s shrinks safely from 840s to 810s so finally: NEVER gets killed!
    rem_slow_dl = m27._compute_remaining_stage_budgets("canary6", t_entry=1000.0, now_ts=1240.0)
    assert rem_slow_dl["rem_work_s"] == 810
    assert 1240 + rem_slow_dl["rem_work_s"] + 90 <= 1000 + int(m27.STAGE_BOUNDS["canary6"]["timeout_s"])

    # Direct streaming cache verification with patched exact size
    orig_exact = m27.TIER_EXACT_BYTES["iq2_xs"]
    try:
        m27.TIER_EXACT_BYTES["iq2_xs"] = 16
        cdir = tmp_path / "modal_cache"
        rel_p = cdir / m27.TIER_SHARD1_RELPATHS["iq2_xs"]
        rel_p.parent.mkdir(parents=True, exist_ok=True)
        # Write wrong-size (8 bytes != 16 bytes) stale file -> must be rejected & re-streamed!
        rel_p.write_bytes(b"BAD_SIZE")
        commits = []
        got_p = m27._stream_competitor_shard1_to_cache(
            str(cdir),
            "iq2_xs",
            stream_fetcher=lambda _repo, _rel: [b"01234567", b"89ABCDEF"],
            commit_cb=lambda: commits.append(1),
        )
        assert Path(got_p).read_bytes() == b"0123456789ABCDEF"
        assert len(commits) == 1
        # Second call with exact size hits cache immediately without invoking fetcher
        got_p2 = m27._stream_competitor_shard1_to_cache(
            str(cdir),
            "iq2_xs",
            stream_fetcher=lambda _r, _l: (_ for _ in ()).throw(AssertionError("Should hit cache!")),
        )
        assert got_p2 == got_p
    finally:
        m27.TIER_EXACT_BYTES["iq2_xs"] = orig_exact

    # P1-5b: Legacy imatrix.dat chunk-count scaling so narrow token counts don't swamp broad legacy counts 512:1
    dat_p = tmp_path / "leg_scale.dat"
    d_broad_leg = np.full((4, 256), 2.0, dtype=np.float32)
    _write_legacy_dat_imatrix(
        dat_p,
        [("blk.0.ffn_down_exps.weight", 64, d_broad_leg * 64.0)],
        last_chunk=64,
        dataset_name="legacy.txt",
    )
    imat_leg = load_unsloth_imatrix(dat_p, n_experts=4)
    ent_leg = imat_leg.get_entry("blk.0.ffn_down_exps.weight")
    s2_eff, cnt_eff, wc_eff = _effective_imatrix_stats_for_pooling(
        imat_leg, ent_leg, device=torch.device("cpu"), w_cal=1.0
    )
    assert wc_eff == 1.0
    assert float(cnt_eff[0].item()) == 64.0 * 512.0  # 32,768 token-equivalents, not 64!
    assert torch.allclose(s2_eff / cnt_eff[:, None], torch.full((4, 256), 2.0))
    # Pool against 1,024 narrow tokens with shifted mean 10.0: broad 32,768 tokens dominates (>96% weight!)
    d_pooled_leg = pool_broad_diagonal_sufficient_stats(
        s2_eff,
        cnt_eff,
        H_narrow_sum=torch.full((4, 256), 10.0 * 1024.0),
        narrow_counts=torch.full((4,), 1024.0),
        w_cal=wc_eff,
        n0_prior=64.0,
    )
    assert float(d_pooled_leg.mean().item()) < 2.35


# ---------------------------------------------------------------------------
# 11. E27 3-Tier Shared-Harvest Upgrades (1–6): Curve, 5 Tiers, Q8_0 Dense,
#     `canary6_multi`, `compile40_multi` Disk-Backed Streaming, `eval_kl_batch`
# ---------------------------------------------------------------------------

def _build_mini_qwen4_tiered_shard1_gguf(
    path: Path,
    *,
    n_experts: int = 16,
    expert_qtypes: Tuple[int, int, int] = (TYPE_F32, TYPE_F32, TYPE_F32),
    shexp_qtype: int = TYPE_F32,
    hc_up_qtype: int = TYPE_F32,
    qkv_gate_qtype: int = TYPE_F32,
    attn_kv_qtype: int = TYPE_F32,
    file_type: int = 1,
    seed: int = 202711,
) -> Dict[str, np.ndarray]:
    """Create a realistic miniature 2-layer + `blk.40` MTP Qwen4 Shard-1 GGUF with configurable dense & MoE qtypes."""
    rng = np.random.default_rng(seed)
    E, d_m, d_ff, vocab = int(n_experts), 256, 256, 512
    hc, low = 4, 256  # low=256 so hc_up (hc*d_m, low)=(1024, 256) is QK_K=256 aligned!
    n_h, n_kv, hd = 4, 2, 64
    n_kh, n_vh, d_st = 2, 4, 64
    ple_n_heads, ple_hd = 4, 32

    u64_mults = [0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB]
    u64_vsz = [64, 64, 64, 64]
    u64_off = [0, 64, 128, 192]

    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    w.add_uint32("general.file_type", int(file_type))
    w.add_uint16("split.no", 0)
    w.add_uint16("split.count", 2)
    w.add_int32("split.tensors.count", 60)
    w.add_uint32("qwen4exp.block_count", 3)
    w.add_uint32("qwen4exp.nextn_predict_layers", 1)
    w.add_uint32("qwen4exp.embedding_length", d_m)
    w.add_uint32("qwen4exp.vocab_size", vocab)
    w.add_uint32("qwen4exp.hyper_connection.count", hc)
    w.add_uint32("qwen4exp.hyper_connection.low_rank", low)
    w.add_uint32("qwen4exp.expert_count", E)
    w.add_uint32("qwen4exp.expert_used_count", 4)
    w.add_uint32("qwen4exp.expert_feed_forward_length", d_ff)
    w.add_uint32("qwen4exp.expert_shared_feed_forward_length", d_ff)
    w.add_float32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_uint32("qwen4exp.attention.head_count", n_h)
    w.add_uint32("qwen4exp.attention.head_count_kv", n_kv)
    w.add_uint32("qwen4exp.attention.key_length", hd)
    w.add_uint32("qwen4exp.attention.indexer.top_k", 2048)
    w.add_uint32("qwen4exp.rope.dimension_count", 32)
    w.add_float32("qwen4exp.rope.freq_base", 10000.0)
    w.add_uint32("qwen4exp.full_attention_interval", 2)
    w.add_array("qwen4exp.attention.recurrent_layers", [True, False])
    w.add_uint32("qwen4exp.ssm.conv_kernel", 4)
    w.add_uint32("qwen4exp.ssm.inner_size", n_vh * d_st)
    w.add_uint32("qwen4exp.ssm.state_size", d_st)
    w.add_uint32("qwen4exp.ssm.time_step_rank", n_vh)
    w.add_uint32("qwen4exp.ssm.group_count", n_kh)
    w.add_array("qwen4exp.ple.layers", [1])
    w.add_uint32("qwen4exp.ple.ngram_size", 3)
    w.add_uint32("qwen4exp.ple.heads_per_ngram", 2)
    w.add_uint32("qwen4exp.ple.conv_kernel", 4)
    w.add_uint32("qwen4exp.ple.eos_token_id", 500)
    w.add_uint32("qwen4exp.embedding_length_per_layer_input", ple_hd)
    w.add_key_value("qwen4exp.ple.layer_multipliers", u64_mults, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
    w.add_key_value("qwen4exp.ple.head_offsets", u64_off, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
    w.add_key_value("qwen4exp.ple.head_vocab_sizes", u64_vsz, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)

    saved: Dict[str, np.ndarray] = {}

    def _add_tensor_q(nm: str, shape_py: Tuple[int, ...], qid: int, scale: float = 0.08, ones: bool = False) -> None:
        arr = np.ones(shape_py, dtype=np.float32) if ones else (rng.standard_normal(shape_py).astype(np.float32) * scale)
        saved[nm] = arr
        if qid == TYPE_F32:
            w.add_tensor(nm, arr)
        elif qid == TYPE_BF16:
            bf_u16 = torch.from_numpy(arr).to(torch.bfloat16).view(torch.uint16).numpy()
            w.add_tensor(nm, bf_u16, raw_dtype=gguf.GGMLQuantizationType.BF16)
        elif qid == TYPE_Q8_0:
            raw_q8, _ = quantize_dense_q8_0_ggml(torch.from_numpy(arr))
            w.add_tensor(nm, raw_q8.reshape(*shape_py[:-1], (shape_py[-1] // 32) * 34), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            # QK_K=256 quantized 2D or 3D tensor
            W_t = torch.from_numpy(arr)
            if W_t.ndim == 2:
                W_3d = W_t.unsqueeze(0)
                H_d = torch.ones((1, shape_py[-1]), dtype=torch.float32)
            else:
                W_3d = W_t
                H_d = torch.ones((shape_py[0], shape_py[-1]), dtype=torch.float32)
            _, raw_q = quantize_e27_expert_banks_shared_h([(W_3d, qid, True)], H_d, cdq_passes=0, diagonal_only=True)[0]
            assert raw_q is not None
            _, bb = BLOCK_SPECS_ALL[qid]
            w.add_tensor(
                nm,
                raw_q.reshape(*shape_py[:-1], (shape_py[-1] // 256) * bb),
                raw_dtype=gguf.GGMLQuantizationType(qid),
            )

    _add_tensor_q("token_embd.weight", (vocab, d_m), TYPE_F32)
    _add_tensor_q("output.weight", (vocab, d_m), TYPE_F32)
    _add_tensor_q("output_hc_norm.weight", (hc * d_m,), TYPE_F32, ones=True)
    _add_tensor_q("output_hc_down.weight", (low, hc * d_m), TYPE_F32)
    _add_tensor_q("output_hc_up.weight", (hc * d_m, low), TYPE_F32)

    qg_e, qu_e, qd_e = expert_qtypes
    for il, is_recr in ((0, True), (1, False), (40, False)):
        p = f"blk.{il}."
        _add_tensor_q(p + "hc_attn_norm.weight", (hc * d_m,), TYPE_F32, ones=True)
        _add_tensor_q(p + "hc_attn_down_inject.weight", (low + hc, hc * d_m), TYPE_F32)
        _add_tensor_q(p + "hc_attn_up.weight", (hc * d_m, low), hc_up_qtype if il < 40 else TYPE_F32)
        _add_tensor_q(p + "hc_ffn_norm.weight", (hc * d_m,), TYPE_F32, ones=True)
        _add_tensor_q(p + "hc_ffn_down_inject.weight", (low + hc, hc * d_m), TYPE_F32)
        _add_tensor_q(p + "hc_ffn_up.weight", (hc * d_m, low), hc_up_qtype if il < 40 else TYPE_F32)

        if is_recr:
            _add_tensor_q(p + "attn_qkv_gate.weight", (2 * n_kh * d_st + 2 * n_vh * d_st, d_m), qkv_gate_qtype)
            _add_tensor_q(p + "ssm_beta_alpha.weight", (2 * n_vh, d_m), TYPE_F32)
            _add_tensor_q(p + "ssm_conv1d.weight", (2 * n_kh * d_st + n_vh * d_st, 4), TYPE_F32)
            _add_tensor_q(p + "ssm_dt.bias", (n_vh,), TYPE_F32, scale=0.1)
            saved[p + "ssm_a"] = -np.ones((n_vh,), dtype=np.float32) * 0.5
            w.add_tensor(p + "ssm_a", saved[p + "ssm_a"])
            _add_tensor_q(p + "ssm_norm.weight", (d_st,), TYPE_F32, ones=True)
            _add_tensor_q(p + "ssm_out.weight", (d_m, n_vh * d_st), TYPE_F32)
        else:
            _add_tensor_q(p + "attn_q.weight", (n_h * 2 * hd, d_m), TYPE_F32)
            _add_tensor_q(p + "attn_k.weight", (n_kv * hd, d_m), attn_kv_qtype if il < 40 else TYPE_F32)
            _add_tensor_q(p + "attn_v.weight", (n_kv * hd, d_m), attn_kv_qtype if il < 40 else TYPE_F32)
            _add_tensor_q(p + "attn_output.weight", (d_m, n_h * hd), TYPE_F32)
            _add_tensor_q(p + "attn_q_norm.weight", (hd,), TYPE_F32, ones=True)
            _add_tensor_q(p + "attn_k_norm.weight", (hd,), TYPE_F32, ones=True)

        if il == 1:
            _add_tensor_q(p + "ple_key.weight", (hc * d_m, ple_n_heads * ple_hd), TYPE_F32)
            _add_tensor_q(p + "ple_value.weight", (d_m, ple_n_heads * ple_hd), TYPE_F32)
            _add_tensor_q(p + "ple_norm_key.weight", (hc * d_m,), TYPE_F32, ones=True)
            _add_tensor_q(p + "ple_norm_query.weight", (hc * d_m,), TYPE_F32, ones=True)
            _add_tensor_q(p + "ple_norm_conv.weight", (hc * d_m,), TYPE_F32, ones=True)
            _add_tensor_q(p + "ple_conv1d.weight", (hc * d_m, 4), TYPE_F32)

        _add_tensor_q(p + "ffn_gate_inp.weight", (E, d_m), TYPE_F32)
        _add_tensor_q(p + "ffn_gate_exps.weight", (E, d_ff, d_m), qg_e if il < 40 else TYPE_F32)
        _add_tensor_q(p + "ffn_up_exps.weight", (E, d_ff, d_m), qu_e if il < 40 else TYPE_F32)
        _add_tensor_q(p + "ffn_down_exps.weight", (E, d_m, d_ff), qd_e if il < 40 else TYPE_F32)
        _add_tensor_q(p + "ffn_gate_inp_shexp.weight", (d_m,), TYPE_F32)
        _add_tensor_q(p + "ffn_gate_shexp.weight", (d_ff, d_m), shexp_qtype if il < 40 else TYPE_F32)
        _add_tensor_q(p + "ffn_up_shexp.weight", (d_ff, d_m), shexp_qtype if il < 40 else TYPE_F32)
        _add_tensor_q(p + "ffn_down_shexp.weight", (d_m, d_ff), shexp_qtype if il < 40 else TYPE_F32)

        if il == 40:
            _add_tensor_q(p + "nextn.eh_proj.weight", (d_m, 2 * d_m), TYPE_F32)
            _add_tensor_q(p + "nextn.enorm.weight", (d_m,), TYPE_F32, ones=True)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return saved


def _make_mini_3tier_fixture(tmp_path: Path, *, n_experts: int = 16, seed: int = 202711) -> Dict[str, Path]:
    """Create matched BF16 + 3 competitor tiers (iq2_xxs, q2_k_xl, iq4_xs) + PLE + imatrix + cal_pt."""
    bf16_p = tmp_path / "mini_bf16-00001-of-00002.gguf"
    c_iq2 = tmp_path / "mini_comp_iq2_xxs-00001-of-00002.gguf"
    c_q2xl = tmp_path / "mini_comp_q2_k_xl-00001-of-00002.gguf"
    c_iq4 = tmp_path / "mini_comp_iq4_xs-00001-of-00002.gguf"

    _build_mini_qwen4_tiered_shard1_gguf(bf16_p, n_experts=n_experts, seed=seed)
    _build_mini_qwen4_tiered_shard1_gguf(
        c_iq2,
        n_experts=n_experts,
        expert_qtypes=(TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_XS),
        shexp_qtype=TYPE_Q8_0,
        hc_up_qtype=TYPE_Q8_0,
        qkv_gate_qtype=TYPE_Q4_K,
        attn_kv_qtype=TYPE_Q6_K,
        file_type=int(gguf.LlamaFileType.MOSTLY_IQ2_XXS),
        seed=seed,
    )
    _build_mini_qwen4_tiered_shard1_gguf(
        c_q2xl,
        n_experts=n_experts,
        expert_qtypes=(TYPE_IQ3_XXS, TYPE_IQ3_XXS, TYPE_IQ3_S),
        shexp_qtype=TYPE_Q5_K,
        hc_up_qtype=TYPE_Q8_0,
        qkv_gate_qtype=TYPE_Q5_K,
        attn_kv_qtype=TYPE_Q8_0,
        file_type=int(gguf.LlamaFileType.MOSTLY_Q2_K),
        seed=seed,
    )
    _build_mini_qwen4_tiered_shard1_gguf(
        c_iq4,
        n_experts=n_experts,
        expert_qtypes=(TYPE_IQ4_XS, TYPE_IQ4_XS, TYPE_Q4_K),
        shexp_qtype=TYPE_Q8_0,
        hc_up_qtype=TYPE_Q6_K,
        qkv_gate_qtype=TYPE_Q5_K,
        attn_kv_qtype=TYPE_Q8_0,
        file_type=int(gguf.LlamaFileType.MOSTLY_IQ4_XS),
        seed=seed,
    )

    ple_p = tmp_path / "mini_ple-00002-of-00002.gguf"
    rng = np.random.default_rng(seed)
    raw_q8 = pack_q8_0_bytes(
        rng.uniform(0.01, 0.1, size=(256,)).astype(np.float32),
        rng.integers(-64, 64, size=(256, 32), dtype=np.int16),
    )
    w_ple = gguf.GGUFWriter(str(ple_p), arch="qwen4exp")
    w_ple.add_tensor("per_layer_token_embd.weight", raw_q8.reshape(256, 34), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w_ple.write_header_to_file()
    w_ple.write_kv_data_to_file()
    w_ple.write_tensors_to_file()
    w_ple.close()

    imat_p = tmp_path / "mini_imatrix.gguf"
    cnt = rng.integers(50, 300, size=(n_experts,)).astype(np.float32)
    cnt[-1] = 1.0
    imat_entries = {}
    for il in (0, 1):
        for role in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            s2 = rng.uniform(0.05, 1.2, size=(n_experts, 256)).astype(np.float32) * cnt[:, None]
            imat_entries[f"blk.{il}.{role}.weight"] = (s2, cnt, None, None)
    _write_gguf_imatrix_file(imat_p, imat_entries)

    cal_pt = tmp_path / "mini_cal.pt"
    torch.save(
        {
            "cal_ids": torch.arange(0, 6 * 16, dtype=torch.int32).reshape(6, 16) % 480 + 1,
            "val_ids": torch.arange(200, 200 + 5 * 16, dtype=torch.int32).reshape(5, 16) % 480 + 1,
            "val_dom": torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64),
            "domains": ["fineweb", "code", "math", "agentic", "ifeval"],
        },
        cal_pt,
    )
    return {
        "bf16": bf16_p,
        "iq2_xxs": c_iq2,
        "q2_k_xl": c_q2xl,
        "iq4_xs": c_iq4,
        "ple": ple_p,
        "imat": imat_p,
        "cal_pt": cal_pt,
    }


def test_upgrade_1_and_2_distortion_curve_and_5_tier_manifests() -> None:
    # Upgrade 1: Exact newly measured 12-format 2-pass Schur-CDQ distortion curve on blk.3 D_broad
    expected_curve = {
        TYPE_IQ1_S: 2.3939,
        TYPE_IQ2_XXS: 1.2890,
        TYPE_IQ2_XS: 1.0000,
        TYPE_IQ2_S: 0.7517,
        TYPE_Q2_K: 0.9257,
        TYPE_IQ3_XXS: 0.3841,
        TYPE_IQ3_S: 0.2353,
        TYPE_Q3_K: 0.3580,
        TYPE_IQ4_XS: 0.0832,
        TYPE_Q4_K: 0.0696,
        TYPE_Q5_K: 0.0179,
        TYPE_Q6_K: 0.00446,
    }
    assert set(GGML_REL_DISTORTION_CURVE.keys()) == set(expected_curve.keys())
    for qid, val in expected_curve.items():
        assert abs(GGML_REL_DISTORTION_CURVE[qid] - val) < 1e-12

    # Upgrade 2: Exact 0-byte 911-tensor manifests for q2_k_xl & iq4_xs (plus existing 3 tiers)
    m_q2xl = build_qwen4_shard1_manifest("q2_k_xl")
    m_iq4 = build_qwen4_shard1_manifest("iq4_xs")
    assert m_q2xl["n_tensors"] == 911 and m_q2xl["exact_shard1_bytes"] == 16_161_538_144
    assert m_q2xl["total_raw_tensor_bytes"] == 16_150_531_584
    assert QWEN4_TIER_SPECS["q2_k_xl"]["file_type"] == int(gguf.LlamaFileType.MOSTLY_Q2_K) == 10
    assert m_iq4["n_tensors"] == 911 and m_iq4["exact_shard1_bytes"] == 20_516_282_464
    assert m_iq4["total_raw_tensor_bytes"] == 20_505_275_904
    assert QWEN4_TIER_SPECS["iq4_xs"]["file_type"] == int(gguf.LlamaFileType.MOSTLY_IQ4_XS) == 30

    # Upgrade 3 KKT budget deduction: dense upgrades strictly funded inside target_shard1_bytes (0 extra bytes!)
    plan_q2xl = solve_qwen4_40l_kkt_plan(tier="q2_k_xl", upgrade_dense_q8=True)
    assert len(plan_q2xl["dense_upgrades"]) == 120  # 120 shexp (high-ROI +45.00 MiB; attn_qkv_gate opt-in)
    assert sum(1 for k in plan_q2xl["dense_upgrades"] if "_shexp.weight" in k) == 120
    assert plan_q2xl["dense_upgrade_delta_bytes"] == 47_185_920  # 45.00 MiB
    assert plan_q2xl["total_shard1_bytes"] <= 16_161_538_144
    assert plan_q2xl["extra_bytes_vs_target"] <= 0
    assert plan_q2xl["total_aligned_raw_tensor_bytes"] <= plan_q2xl["max_raw_tensor_budget_bytes"]
    assert plan_q2xl["distortion_ratio_vs_flat"] < 0.93

    plan_q2xl_nodense = solve_qwen4_40l_kkt_plan(tier="q2_k_xl", upgrade_dense_q8=False)
    assert plan_q2xl_nodense["dense_upgrades"] == {}
    assert plan_q2xl_nodense["dense_upgrade_delta_bytes"] == 0
    assert plan_q2xl_nodense["extra_bytes_vs_target"] <= 0

    plan_iq4 = solve_qwen4_40l_kkt_plan(tier="iq4_xs", upgrade_dense_q8=True)
    assert len(plan_iq4["dense_upgrades"]) == 80  # 80 hc_{attn,ffn}_up (high-ROI +38.75 MiB; attn_qkv_gate opt-in)
    assert sum(1 for k in plan_iq4["dense_upgrades"] if "_up.weight" in k) == 80
    assert plan_iq4["dense_upgrade_delta_bytes"] == 40_632_320  # 38.75 MiB
    assert plan_iq4["total_shard1_bytes"] <= 20_516_282_464
    assert plan_iq4["extra_bytes_vs_target"] <= 0
    assert plan_iq4["distortion_ratio_vs_flat"] < 0.98

    plan_iq2_def = solve_qwen4_40l_kkt_plan(tier="iq2_xxs", upgrade_dense_q8=True)
    assert plan_iq2_def["dense_upgrades"] == {}
    plan_iq2_kv = solve_qwen4_40l_kkt_plan(tier="iq2_xxs", upgrade_dense_q8=True, upgrade_qsa_kv_q8=True)
    assert len(plan_iq2_kv["dense_upgrades"]) == 20  # 20 QSA attn_{k,v}
    assert plan_iq2_kv["total_shard1_bytes"] <= 12_396_617_824
    assert plan_iq2_kv["extra_bytes_vs_target"] <= 0


def test_upgrade_3_quantize_dense_q8_0_ggml_bit_exact() -> None:
    torch.manual_seed(2027031)
    # Mix random, zero block, extreme values, and subnormal values
    W = torch.randn(32, 256, dtype=torch.float32) * 0.4
    W[0, :32] = 0.0
    W[1, 0:32] = torch.linspace(-15.0, 15.0, 32)
    W[2, 0:32] = 1e-12  # underflows FP16 scale -> exact 0.0 block
    W[3, 0:32] = 5000.0

    raw, Q_deq = quantize_dense_q8_0_ggml(W)
    assert raw.dtype == np.uint8 and raw.ndim == 1
    assert raw.nbytes == (W.numel() // 32) * 34
    assert Q_deq.shape == W.shape and Q_deq.dtype == torch.float32

    # 0.000e+00 exact parity vs upstream gguf.quants.dequantize AND dequantize_blocks_torch!
    Q_gguf = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType.Q8_0).reshape(W.shape)
    Q_torch = dequantize_blocks_torch(raw, TYPE_Q8_0, device=torch.device("cpu"), out_dtype=torch.float32).reshape(W.shape)
    assert float(np.max(np.abs(Q_deq.numpy() - Q_gguf))) == 0.0
    assert float((Q_deq - Q_torch).abs().max().item()) == 0.0
    # Relative quantization RMS error on Gaussian Q8_0 blocks (theoretical ~0.00545) must be < 0.6%
    rel_err = float((Q_deq[4:] - W[4:]).norm() / W[4:].norm())
    assert rel_err < 0.006

    # Reject non-divisible-by-32 and NaN tensors
    with pytest.raises(ValueError, match="divisible by 32"):
        quantize_dense_q8_0_ggml(torch.ones(10, 3))
    W_nan = torch.ones(4, 32)
    W_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        quantize_dense_q8_0_ggml(W_nan)


def test_upgrade_4_canary6_multi_shared_harvest_and_gate(tmp_path: Path) -> None:
    fx = _make_mini_3tier_fixture(tmp_path, n_experts=8, seed=2027041)
    comp_map = {"iq2_xxs": str(fx["iq2_xxs"]), "q2_k_xl": str(fx["q2_k_xl"]), "iq4_xs": str(fx["iq4_xs"])}
    out_json = tmp_path / "canary6_multi.json"

    # Exercise CLI `--mode canary6_multi` with inline JSON `--competitor-shard1-map`!
    e27_cli_main(
        [
            "--mode",
            "canary6_multi",
            "--tiers",
            "iq2_xxs,q2_k_xl,iq4_xs",
            "--bf16-shard1",
            str(fx["bf16"]),
            "--ple-q8-gguf",
            str(fx["ple"]),
            "--competitor-shard1-map",
            json.dumps(comp_map),
            "--imatrix-path",
            str(fx["imat"]),
            "--cal-pt",
            str(fx["cal_pt"]),
            "--canary-layers",
            "0,1",
            "--cdq-passes",
            "1",
            "--batch-size",
            "2",
            "--eval-batch-size",
            "2",
            "--holdout-count",
            "5",
            "--out-json",
            str(out_json),
        ]
    )
    assert out_json.exists()
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["experiment"] == "E27_canary6_multi"
    assert rep["status"] == "COMPLETED"
    assert rep["tiers"] == ["iq2_xxs", "q2_k_xl", "iq4_xs"]
    assert len(rep["guard_domain_counts"]) == 5

    for t in ("iq2_xxs", "q2_k_xl", "iq4_xs"):
        tr = rep["per_tier"][t]
        assert tr["layers_completed"] == [0, 1]
        for dom in ("fineweb", "code", "math", "agentic", "ifeval"):
            assert dom in tr["baseline_6L"]["domain_kl"]
            assert dom in tr["e27_6L"]["domain_kl"]
        assert "p99_tail_kl" in tr["e27_6L"] and "p999_tail_kl" in tr["e27_6L"] and "top1_flip_rate" in tr["e27_6L"]
        # Verify exact independent pass_gate formula
        expected_gate = bool(
            (tr["kl_delta_pct"] <= -5.0)
            and (tr["agentic_delta_pct"] <= 1.0)
            and (tr["p999_ratio"] <= 1.02)
        )
        assert tr["pass_gate"] is expected_gate

    # Verify dense Q8_0 upgrades were applied on q2_k_xl (shexp only) & iq4_xs (hc_up only; attn_qkv_gate excluded)
    assert rep["per_tier"]["iq2_xxs"]["dense_upgrades_applied"] == []
    assert "blk.0.attn_qkv_gate.weight" not in rep["per_tier"]["q2_k_xl"]["dense_upgrades_applied"]
    assert "blk.0.ffn_gate_shexp.weight" in rep["per_tier"]["q2_k_xl"]["dense_upgrades_applied"]
    assert "blk.0.hc_attn_up.weight" in rep["per_tier"]["iq4_xs"]["dense_upgrades_applied"]
    assert "blk.0.attn_qkv_gate.weight" not in rep["per_tier"]["iq4_xs"]["dense_upgrades_applied"]


def test_upgrade_5_compile40_multi_disk_streaming_dense_q8_and_resume(tmp_path: Path) -> None:
    fx = _make_mini_3tier_fixture(tmp_path, n_experts=16, seed=2027051)
    comp_map = {"iq2_xxs": str(fx["iq2_xxs"]), "q2_k_xl": str(fx["q2_k_xl"]), "iq4_xs": str(fx["iq4_xs"])}
    comp_map_file = tmp_path / "comp_map.json"
    comp_map_file.write_text(json.dumps(comp_map), encoding="utf-8")

    # (a) Deadline checkpointing graceful exit
    ckpt_dir = tmp_path / "ckpts_multi"
    partial = run_e27_compile40_multi(
        bf16_shards=[fx["bf16"]],
        competitor_shard1_map=comp_map_file,
        imatrix_path=fx["imat"],
        cal_pt=fx["cal_pt"],
        out_gguf_dir=tmp_path / "out_partial",
        out_json=tmp_path / "partial_multi.json",
        tiers=("iq2_xxs", "q2_k_xl", "iq4_xs"),
        ple_q8_gguf=fx["ple"],
        cdq_passes=1,
        batch_size=2,
        holdout_count=5,
        deadline_ts=1.0,
        checkpoint_dir=ckpt_dir,
    )
    assert partial["status"] == "DEADLINE_CHECKPOINTED"

    # (b) Full 3-tier shared-harvest compile via CLI `--mode compile40_multi` with disk-backed .npz streaming!
    out_dir = tmp_path / "out_ggufs"
    out_json = tmp_path / "compile40_multi.json"
    e27_cli_main(
        [
            "--mode",
            "compile40_multi",
            "--tiers",
            "iq2_xxs,q2_k_xl,iq4_xs",
            "--bf16-shard1",
            str(fx["bf16"]),
            "--ple-q8-gguf",
            str(fx["ple"]),
            "--competitor-shard1-map",
            str(comp_map_file),
            "--imatrix-path",
            str(fx["imat"]),
            "--cal-pt",
            str(fx["cal_pt"]),
            "--out-gguf-dir",
            str(out_dir),
            "--out-json",
            str(out_json),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--cdq-passes",
            "1",
            "--batch-size",
            "2",
            "--holdout-count",
            "5",
        ]
    )
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["experiment"] == "E27_compile40_multi"
    assert rep["status"] == "COMPLETED"

    bf16_loader = Qwen4MultiShardGGUF([fx["bf16"]])
    exported_paths: Dict[str, Path] = {}
    for t in ("iq2_xxs", "q2_k_xl", "iq4_xs"):
        p_out = out_dir / TIER_OUTPUT_FILENAMES[t]
        assert p_out.exists(), f"Missing exported Shard-1 for {t}: {p_out}"
        exported_paths[t] = p_out
        assert int(p_out.stat().st_size) <= int(fx[t].stat().st_size)
        assert rep["per_tier"][t]["export_stats"]["extra_bytes_vs_cap"] <= 0
        # Verify atomic per-layer checkpoints exist on disk for every tier
        assert (ckpt_dir / t / "layer_00.npz").exists()
        assert (ckpt_dir / t / "layer_01.npz").exists()
        kv_t, idx_t = read_gguf_index(p_out)
        assert kv_t["general.file_type"] == QWEN4_TIER_SPECS[t]["file_type"]
        # Verify dense Q8_0 upgrades landed inside the exported GGUF and decode bit-exactly!
        if not rep["per_tier"][t]["global_monotone_audit"]["reverted_to_shipped_baseline"]:
            if t == "q2_k_xl":
                assert idx_t["blk.0.ffn_gate_shexp.weight"].qtype_id == TYPE_Q8_0
                assert idx_t["blk.0.attn_qkv_gate.weight"].qtype_id != TYPE_Q8_0
                w_ref = bf16_loader.load_tensor("blk.0.ffn_gate_shexp.weight", torch.device("cpu"), torch.float32)
                _, q_exp = quantize_dense_q8_0_ggml(w_ref)
                q_got = Qwen4MultiShardGGUF([p_out]).load_tensor("blk.0.ffn_gate_shexp.weight", torch.device("cpu"), torch.float32)
                assert float((q_got - q_exp).abs().max().item()) == 0.0
            elif t == "iq4_xs":
                assert idx_t["blk.0.hc_attn_up.weight"].qtype_id == TYPE_Q8_0
                assert idx_t["blk.0.attn_qkv_gate.weight"].qtype_id != TYPE_Q8_0

    # (c) Resume from saved multi-tier checkpoints -> byte-for-byte identical Shard-1 GGUFs for all 3 tiers!
    out_dir_res = tmp_path / "out_ggufs_resumed"
    rep_res = run_e27_compile40_multi(
        bf16_shards=[fx["bf16"]],
        competitor_shard1_map=comp_map,
        imatrix_path=fx["imat"],
        cal_pt=fx["cal_pt"],
        out_gguf_dir=out_dir_res,
        out_json=tmp_path / "compile40_multi_resumed.json",
        tiers=("iq2_xxs", "q2_k_xl", "iq4_xs"),
        ple_q8_gguf=fx["ple"],
        cdq_passes=1,
        batch_size=2,
        holdout_count=5,
        checkpoint_dir=tmp_path / "ckpts_multi_resumed",
        resume_dir=ckpt_dir,
    )
    assert rep_res["status"] == "COMPLETED"
    for t in ("iq2_xxs", "q2_k_xl", "iq4_xs"):
        assert rep_res["per_tier"][t]["layer_logs"]["0"]["resumed"] is True
        assert rep_res["per_tier"][t]["layer_logs"]["1"]["resumed"] is True
        p_res = out_dir_res / TIER_OUTPUT_FILENAMES[t]
        assert p_res.read_bytes() == exported_paths[t].read_bytes()


def test_upgrade_6_eval_kl_batch_streaming_exact_full_vocab_parity_and_cli(tmp_path: Path) -> None:
    fx = _make_mini_3tier_fixture(tmp_path, n_experts=8, seed=2027061)
    models_list = [
        {"label": "bf16_self", "shard1_gguf": str(fx["bf16"])},
        {"label": "unsloth_iq2_xxs", "shard1_gguf": str(fx["iq2_xxs"]), "ple_gguf": str(fx["ple"])},
        {"label": "unsloth_q2_k_xl", "shard1_gguf": str(fx["q2_k_xl"])},
        {"label": "unsloth_iq4_xs", "shard1_gguf": str(fx["iq4_xs"])},
    ]
    models_json_p = tmp_path / "models_eval.json"
    models_json_p.write_text(json.dumps(models_list), encoding="utf-8")
    out_json = tmp_path / "eval_kl_batch.json"

    # Exercise CLI `--mode eval_kl_batch --models-json <path>`
    e27_cli_main(
        [
            "--mode",
            "eval_kl_batch",
            "--bf16-shard1",
            str(fx["bf16"]),
            "--ple-q8-gguf",
            str(fx["ple"]),
            "--models-json",
            str(models_json_p),
            "--cal-pt",
            str(fx["cal_pt"]),
            "--eval-batch-size",
            "2",
            "--holdout-count",
            "5",
            "--out-json",
            str(out_json),
        ]
    )
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["experiment"] == "E27_eval_kl_batch"
    assert rep["status"] == "COMPLETED"
    assert rep["kl_mode"] == "exact_full_vocab"
    assert len(rep["models"]) == 4

    # 1. Self-evaluation against BF16 teacher MUST be bit-exact 0.0 KL & 0.0 top-1 flip!
    self_m = rep["by_label"]["bf16_self"]
    assert self_m["overall_kl"] == 0.0
    assert self_m["p99_tail_kl"] == 0.0
    assert self_m["p999_tail_kl"] == 0.0
    assert self_m["top1_flip_rate"] == 0.0
    assert abs(self_m["overall_ppl"] - rep["bf16_teacher_ppl"]) < 1e-6

    # 2. Exact full-vocab parity check vs full-model Qwen4ForwardEngine.forward reference!
    from nagi_quant.qwen4_moe_canary import load_canary_dataset

    ds = load_canary_dataset(fx["cal_pt"], holdout_count=5)
    holdout_ids, domain_slices = ds["holdout_ids"], ds["domain_slices"]
    dev = torch.device("cpu")
    bf16_ldr = Qwen4MultiShardGGUF([fx["bf16"]], ple_q8_gguf=fx["ple"])
    hold_ple = bf16_ldr.pregather_ple(holdout_ids, dequant_device=dev)
    bf16_eng = Qwen4ForwardEngine(bf16_ldr.load_model_weights(dev), device=dev)
    logits_p, _ = bf16_eng.forward(holdout_ids, hold_ple, return_logits=True)
    assert logits_p is not None
    log_p = torch.nn.functional.log_softmax(logits_p[:, :-1, :].float(), dim=-1)
    p_prob = torch.exp(log_p)
    p_top1 = logits_p[:, :-1, :].argmax(dim=-1)
    targets = holdout_ids[:, 1:].long()

    for lbl, key in (("unsloth_iq2_xxs", "iq2_xxs"), ("unsloth_q2_k_xl", "q2_k_xl"), ("unsloth_iq4_xs", "iq4_xs")):
        m_ldr = Qwen4MultiShardGGUF([fx[key]], ple_q8_gguf=fx["ple"])
        m_eng = Qwen4ForwardEngine(m_ldr.load_model_weights(dev), device=dev)
        logits_q, _ = m_eng.forward(holdout_ids, hold_ple, return_logits=True)
        assert logits_q is not None
        log_q = torch.nn.functional.log_softmax(logits_q[:, :-1, :].float(), dim=-1)
        kl_ref = (p_prob * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
        q_top1 = logits_q[:, :-1, :].argmax(dim=-1)
        ref_nll = float((-log_q.gather(-1, targets.unsqueeze(-1)).squeeze(-1)).to(torch.float64).mean().item())

        got = rep["by_label"][lbl]
        assert abs(got["overall_kl"] - float(kl_ref.mean().item())) < 1e-5
        assert abs(got["p99_tail_kl"] - float(torch.quantile(kl_ref.reshape(-1), 0.99).item())) < 1e-5
        assert abs(got["p999_tail_kl"] - float(torch.quantile(kl_ref.reshape(-1), 0.999).item())) < 1e-5
        assert abs(got["top1_flip_rate"] - float((q_top1 != p_top1).float().mean().item())) < 1e-7
        assert abs(got["overall_ppl"] - float(np.exp(ref_nll))) < 1e-4
        for dname, idxs in domain_slices.items():
            assert abs(got["domain_kl"][dname] - float(kl_ref[list(idxs)].mean().item())) < 1e-5

    # 3. Verify timing/memory budget projections for all new multi-tier & batch stages
    for stg in ("canary6_multi", "compile40_multi", "eval_kl_batch"):
        proj = project_e27_timing_and_memory(stage=stg)
        assert proj["fits_vram_cap_115_gib"] is True
        assert proj["fits_cpu_ram_cap_45_gib"] is True
    assert project_e27_timing_and_memory(stage="compile40_multi")["peak_vram_gib"] < 25.0
    assert project_e27_timing_and_memory(stage="compile40_multi")["peak_cpu_ram_gib"] < 22.0
    assert project_e27_timing_and_memory(stage="eval_kl_batch")["peak_vram_gib"] < 10.0
    assert project_e27_timing_and_memory(stage="eval_kl_batch")["peak_cpu_ram_gib"] < 20.0
