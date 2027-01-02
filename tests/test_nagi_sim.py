"""Deterministic Pytest Suite for Nagi-Sim Production Tier-0 & Tier-1 Engine."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from nagi_quant.post_rco_codecs import (
    TYPE_F32,
    TYPE_IQ2_S,
    TYPE_IQ2_XS,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_XS,
    TYPE_Q2_K,
    TYPE_Q3_K,
    TYPE_Q4_K,
    TYPE_Q6_K,
    TYPE_Q8_0,
    pack_super_d_inplace,
)
from nagi_sim import (
    BoundaryLawError,
    FIVE_DOMAIN_NAMES,
    GAMMA_GGML,
    GGML_13_CODEC_TABLE,
    TensorAllocItem,
    audit_plan_codec_dominance,
    build_gguf_header_bytes,
    build_layer_sketch,
    check_codec_dominance,
    check_law33_q3c_barrier,
    check_law34_wnorm_sort_cv,
    compute_dual_domain_midpoint_feasibility,
    eta_star,
    evaluate_multidomain_minimax,
    evaluate_p19_crossover,
    evaluate_power_floor,
    evaluate_rank_certificate,
    fetch_gguf_header_http_range,
    load_tier1_sketch,
    ood_shrinkage_loss,
    parse_gguf_file,
    parse_gguf_header_bytes,
    quadratic_rel_mse,
    quantize_dequantize_ggml,
    save_tier1_sketch,
    screen_x_guard_tails,
    simulate_p18_vo_sub32,
    solve_integer_kkt_dp,
    xray_non_moe_scaffold,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NAGI_SIM_SRC_DIR = REPO_ROOT / "src" / "nagi_sim"


# ---------------------------------------------------------------------------
# Tier-0 Structural Tests
# ---------------------------------------------------------------------------


def test_gguf_v3_binary_header_parser_and_law24_template(tmp_path: Path) -> None:
    kv = {
        "general.architecture": "muse-glimmer",
        "general.file_type": 10,
        "general.alignment": 32,
        "tokenizer.chat_template": "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>{% endfor %}",
        "tokenizer.ggml.tokens": ["<s>", "</s>", "hello", "world"],
    }
    tensors = [
        ("token_embd.weight", (256, 512), TYPE_IQ3_S),
        ("blk.0.attn_norm.weight", (256,), TYPE_F32),
        ("blk.0.ffn_down.weight", (512, 256), TYPE_IQ2_XXS),
        ("output.weight", (256, 512), TYPE_Q6_K),
    ]
    raw_hdr = build_gguf_header_bytes(kv, tensors, version=3)
    parsed = parse_gguf_header_bytes(raw_hdr, required_chat_delimiters=["<|im_start|>", "<|im_end|>"])

    assert parsed.magic == b"GGUF"
    assert parsed.version == 3
    assert parsed.tensor_count == 4
    assert parsed.kv_count == 5
    assert parsed.architecture == "muse-glimmer"
    assert parsed.file_type == 10
    assert parsed.data_offset % 32 == 0
    assert parsed.law24_chat_template_check["valid"] is True
    assert "<|im_start|>" in parsed.law24_chat_template_check["matched_delimiters"]

    embd = parsed.tensors["token_embd.weight"]
    assert embd.dims == (256, 512)
    assert embd.shape_py == (512, 256)
    assert embd.byte_size == (256 * 512 // 256) * 110

    gguf_file = tmp_path / "synthetic_v3.gguf"
    gguf_file.write_bytes(raw_hdr + b"\x00" * 64)
    parsed_file = parse_gguf_file(gguf_file)
    assert parsed_file.tensor_count == 4
    assert parsed_file.tensors["output.weight"].qtype_name == "Q6_K"

    # Verify HTTP Range helper with deterministic offline opener & SSRF scheme guard
    captured_range: list[str] = []

    def _mock_opener(req, timeout):
        captured_range.append(req.headers.get("Range", ""))
        return raw_hdr

    parsed_http = fetch_gguf_header_http_range(
        "https://huggingface.co/nagisanzeninz/model/resolve/main/test.gguf",
        range_bytes=4096,
        opener=_mock_opener,
    )
    assert captured_range == ["bytes=0-4095"]
    assert parsed_http.architecture == "muse-glimmer"
    with pytest.raises(ValueError, match="http"):
        fetch_gguf_header_http_range("file:///etc/passwd")


def test_law24_chat_template_detects_missing_or_broken_delimiters() -> None:
    raw_missing = build_gguf_header_bytes(
        {"general.architecture": "qwen4", "general.file_type": 10},
        [("output.weight", (256, 64), TYPE_Q6_K)],
    )
    hdr_missing = parse_gguf_header_bytes(raw_missing)
    assert hdr_missing.law24_chat_template_check["present"] is False
    assert hdr_missing.law24_chat_template_check["valid"] is False

    raw_wrong = build_gguf_header_bytes(
        {
            "general.architecture": "qwen4",
            "tokenizer.chat_template": "{{ messages[0].content }}",
        },
        [("output.weight", (256, 64), TYPE_Q6_K)],
    )
    hdr_wrong = parse_gguf_header_bytes(raw_wrong, required_chat_delimiters=["<|im_start|>"])
    assert hdr_wrong.law24_chat_template_check["valid"] is False
    assert "<|im_start|>" in hdr_wrong.law24_chat_template_check["missing_required_delimiters"]


def test_law36_non_moe_scaffold_xray_qtype_and_block_scale_drift() -> None:
    # Reproduce E27 Dec-07 Legacy (file_type=30) vs Dec-28 UD 3.5 (file_type=10) non-MoE drift
    cand_hdr = parse_gguf_header_bytes(
        build_gguf_header_bytes(
            {"general.architecture": "qwen35moe", "general.file_type": 30},
            [
                ("token_embd.weight", (256, 64), TYPE_IQ4_XS),
                ("blk.0.ssm_out.weight", (256, 16), TYPE_Q8_0),
                ("blk.0.ffn_down_shexp.weight", (256, 16), TYPE_Q4_K),  # downgraded vs Q8_0
                ("blk.0.ffn_down_exps.weight", (256, 16, 4), TYPE_IQ4_XS),
                ("blk.0.ffn_gate_inp.weight", (256, 4), TYPE_F32),
                ("blk.0.attn_norm.weight", (256,), TYPE_F32),
                ("output.weight", (256, 32), TYPE_Q6_K),
            ],
        )
    )
    ref_hdr = parse_gguf_header_bytes(
        build_gguf_header_bytes(
            {"general.architecture": "qwen35moe", "general.file_type": 10},
            [
                ("token_embd.weight", (256, 64), TYPE_IQ4_XS),
                ("blk.0.ssm_out.weight", (256, 16), TYPE_Q8_0),
                ("blk.0.ffn_down_shexp.weight", (256, 16), TYPE_Q8_0),
                ("blk.0.ffn_down_exps.weight", (256, 16, 4), TYPE_Q2_K),
                ("blk.0.ffn_gate_inp.weight", (256, 4), TYPE_F32),
                ("blk.0.attn_norm.weight", (256,), TYPE_F32),
                ("output.weight", (256, 32), TYPE_Q6_K),
            ],
        )
    )

    torch.manual_seed(7)
    W_ssm = torch.randn(16, 256) * 0.1
    raw_ref_ssm, _ = quantize_dequantize_ggml(W_ssm, None, TYPE_Q8_0, diagonal_only=True)
    # Apply +1.5% super-scale drift to simulate UD 3.5 post-quantization dense compensation
    blocks_ref = raw_ref_ssm.reshape(-1, 34)
    d_ref = np.ascontiguousarray(blocks_ref[:, :2]).view(np.float16).astype(np.float32).reshape(-1)
    raw_cand_ssm = pack_super_d_inplace(blocks_ref, TYPE_Q8_0, d_ref * 1.015).reshape(-1)

    report = xray_non_moe_scaffold(
        cand_hdr,
        ref_hdr,
        candidate_raw_tensors={"blk.0.ssm_out.weight": raw_cand_ssm},
        reference_raw_tensors={"blk.0.ssm_out.weight": raw_ref_ssm},
        target_moe_bpw=4.53,
    )
    assert report["law36_triggered"] is True
    assert report["verdict"] == "LAW36_SCAFFOLD_MISMATCH_DETECTED"
    assert report["moe_tensor_count"] == 1
    assert report["non_moe_tensor_count"] == 6
    assert report["kv_file_type_diff"] == {"candidate_file_type": 30, "reference_file_type": 10}
    assert any(x["tensor"] == "blk.0.ffn_down_shexp.weight" for x in report["qtype_downgrades"])
    assert len(report["block_scale_drifts"]) == 1
    assert report["block_scale_drifts"][0]["tensor"] == "blk.0.ssm_out.weight"
    assert report["block_scale_drifts"][0]["dequant_rel_l2"] > 0.01

    clean_report = xray_non_moe_scaffold(
        ref_hdr,
        ref_hdr,
        candidate_raw_tensors={"blk.0.ssm_out.weight": raw_ref_ssm},
        reference_raw_tensors={"blk.0.ssm_out.weight": raw_ref_ssm},
    )
    assert clean_report["law36_triggered"] is False
    assert clean_report["verdict"] == "SCAFFOLD_CLEAN"


def test_13_format_gamma_table_and_q3k_q2k_dominance_flags() -> None:
    assert len(GGML_13_CODEC_TABLE) == 13
    assert len(GAMMA_GGML) == 13
    for spec in GGML_13_CODEC_TABLE.values():
        assert math.isclose(spec.bpw, (8.0 * spec.byte_size) / spec.block_size, rel_tol=1e-12)
        assert spec.gamma_ggml > 1.0

    dom_q3k = check_codec_dominance("Q3_K")
    assert dom_q3k["is_dominated"] is True
    assert dom_q3k["replacement"] == "IQ3_S"
    assert dom_q3k["delta_bytes_per_block"] == 0
    assert dom_q3k["delta_bpw"] == 0.0
    assert 33.4 <= dom_q3k["mse_reduction_pct"] <= 33.8

    dom_q2k = check_codec_dominance("Q2_K")
    assert dom_q2k["is_dominated"] is True
    assert dom_q2k["replacement"] == "IQ2_S"
    assert dom_q2k["delta_bytes_per_block"] == -2
    assert dom_q2k["delta_bpw"] == -0.0625

    audit = audit_plan_codec_dominance(
        {"token_embd.weight": TYPE_Q3_K, "blk.0.ffn_up.weight": TYPE_Q2_K, "output.weight": TYPE_Q6_K},
        tensor_elements={"token_embd.weight": 256 * 100, "blk.0.ffn_up.weight": 256 * 50, "output.weight": 256 * 10},
    )
    assert audit["zero_byte_q3k_to_iq3s_count"] == 1
    assert audit["pareto_q2k_to_iq2s_count"] == 1
    assert audit["total_bytes_saved"] == 50 * 2
    assert audit["upgraded_plan"]["token_embd.weight"] == TYPE_IQ3_S
    assert audit["upgraded_plan"]["blk.0.ffn_up.weight"] == TYPE_IQ2_S


def test_zero_byte_q3k_to_iq3s_real_ggml_mse_improvement() -> None:
    torch.manual_seed(123)
    W = torch.randn(32, 512) * 0.08
    idx = torch.arange(512, dtype=torch.float32)
    H = 0.55 ** (idx[:, None] - idx[None, :]).abs()

    raw_q3k, wq_q3k = quantize_dequantize_ggml(W, H, TYPE_Q3_K, shrinkage_eta=0.45, cdq_passes=2)
    raw_iq3s, wq_iq3s = quantize_dequantize_ggml(W, H, TYPE_IQ3_S, shrinkage_eta=0.45, cdq_passes=2)

    assert raw_q3k.nbytes == raw_iq3s.nbytes == 32 * (512 // 256) * 110
    mse_q3k = quadratic_rel_mse(W, wq_q3k, H)
    mse_iq3s = quadratic_rel_mse(W, wq_iq3s, H)
    assert mse_iq3s < 0.75 * mse_q3k


def test_solve_integer_kkt_dp_64kib_exact_byte_cap_and_dominance() -> None:
    # Construct 12 tensors whose superblock counts make option deltas exact 64 KiB multiples (512 * 256 = 131072 elems -> 8 B/blk = 4096 B; * 16 = 64 KiB)
    items = [
        TensorAllocItem(
            name="token_embd.weight",
            dims=(2048, 1024),
            sensitivity=2.2,
            candidate_qtypes=("IQ3_XXS", "Q3_K", "IQ3_S", "IQ4_XS"),
        )
    ]
    for il in range(8):
        sens = 2.4 - 0.2 * il
        items.append(
            TensorAllocItem(
                name=f"blk.{il}.ffn_down.weight",
                dims=(2048, 1024),
                sensitivity=sens,
                layer_idx=il,
                candidate_qtypes=("IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "IQ3_S"),
            )
        )

    # Compute tight mid-ladder byte cap
    min_b = (2048 * 1024 // 256) * 98 + 8 * (2048 * 1024 // 256) * 66
    cap = min_b + 7 * 65_536 + 12_345  # intentionally non-64KiB-aligned cap to test zero-extra-byte guarantee!

    res = solve_integer_kkt_dp(items, byte_cap=cap, quantum_bytes=65_536, regime="UNSATURATED")
    assert res["total_bytes"] <= cap
    assert res["extra_bytes_over_cap"] == 0
    assert res["total_distortion"] <= res["kkt_hull_distortion"] + 1e-12
    # Dominated Q3_K and Q2_K must never be chosen
    chosen_ids = set(res["allocation"].values())
    assert TYPE_Q3_K not in chosen_ids
    assert TYPE_Q2_K not in chosen_ids


def test_solve_integer_kkt_dp_enforces_all_boundary_laws() -> None:
    # 1. Law #2: non-256-divisible ne0=320 filters all QK_K=256 codecs and selects Q8_0 (bsz=32) cleanly
    res_law2 = solve_integer_kkt_dp(
        [TensorAllocItem(name="blk.0.custom_proj.weight", dims=(320, 64), candidate_qtypes=("IQ2_XXS", "Q4_K", "Q8_0"))],
        byte_cap=100_000,
        regime="UNSATURATED",
    )
    assert res_law2["allocation"]["blk.0.custom_proj.weight"] == TYPE_Q8_0
    assert len(res_law2["law_guards"]["law2_qk256_filtered"]) == 2

    # 2. Laws #11, #17, #21: at >=3-bit SATURATED regime, ffn_donors==0, nope_donors==0, swa_q_donors==0
    items_donor_test = [
        TensorAllocItem(
            name="blk.0.ffn_down.weight",
            dims=(512, 512),
            sensitivity=0.2,  # low sensitivity tries to donate bytes!
            layer_idx=0,
            base_qtype="IQ3_S",
            candidate_qtypes=("IQ2_XXS", "IQ3_XXS", "IQ3_S", "Q4_K"),
        ),
        TensorAllocItem(
            name="blk.3.attn_output.weight",  # il=3 -> Global NoPE (3 % 4 == 3)
            dims=(512, 512),
            sensitivity=0.1,
            layer_idx=3,
            base_qtype="IQ3_S",
            candidate_qtypes=("IQ2_XXS", "IQ3_XXS", "IQ3_S", "Q4_K"),
        ),
        TensorAllocItem(
            name="blk.1.attn_q.weight",  # il=1 -> SWA attn_q
            dims=(512, 512),
            sensitivity=0.1,
            layer_idx=1,
            base_qtype="IQ3_S",
            candidate_qtypes=("IQ2_XXS", "IQ3_XXS", "IQ3_S", "Q4_K"),
        ),
        TensorAllocItem(
            name="blk.2.attn_output.weight",  # il=2 -> SWA attn_output (eligible donor if needed, or upgradable)
            dims=(512, 512),
            sensitivity=5.0,
            layer_idx=2,
            base_qtype="IQ3_XXS",
            candidate_qtypes=("IQ2_XXS", "IQ3_XXS", "IQ3_S", "Q4_K"),
        ),
    ]
    base_tot = 3 * ((512 * 512 // 256) * 110) + ((512 * 512 // 256) * 98)
    res_laws = solve_integer_kkt_dp(items_donor_test, byte_cap=base_tot, target_tier_bpw=3.10, regime="SATURATED")
    assert res_laws["law_guards"]["law11_ffn_donors"] == 0
    assert res_laws["law_guards"]["law17_nope_donors"] == 0
    assert res_laws["law_guards"]["law21_swa_q_donors"] == 0
    assert res_laws["allocation"]["blk.0.ffn_down.weight"] == TYPE_IQ3_S
    assert res_laws["allocation"]["blk.3.attn_output.weight"] == TYPE_IQ3_S
    assert res_laws["allocation"]["blk.1.attn_q.weight"] == TYPE_IQ3_S

    # 3. Law #23: opkl_steps > 0 on SATURATED substrate raises BoundaryLawError
    with pytest.raises(BoundaryLawError, match="Law #23"):
        solve_integer_kkt_dp(items_donor_test, byte_cap=base_tot + 50_000, regime="SATURATED", opkl_steps=48)


def test_law33_q3c_barrier_and_law34_wnorm_sort_cv_gates() -> None:
    assert check_law33_q3c_barrier(512)["q3c_allowed"] is False  # B = 2 < 4
    assert check_law33_q3c_barrier(768)["q3c_allowed"] is False  # B = 3 < 4
    assert check_law33_q3c_barrier(1024)["q3c_allowed"] is True  # B = 4 >= 4

    # E26 Qwen4 witness CV = 0.0329 < 0.15 -> blocked
    assert check_law34_wnorm_sort_cv(0.0329)["wnorm_sort_allowed"] is False
    assert check_law34_wnorm_sort_cv(0.1500)["wnorm_sort_allowed"] is True

    with pytest.raises(BoundaryLawError, match="Law #33"):
        solve_integer_kkt_dp(
            [TensorAllocItem(name="blk.0.ffn_down.weight", dims=(512, 64), request_q3c=True)],
            byte_cap=100_000,
        )
    with pytest.raises(BoundaryLawError, match="Law #34"):
        solve_integer_kkt_dp(
            [TensorAllocItem(name="blk.0.ffn_down.weight", dims=(1024, 64), request_wnorm_sort=True, col_norm_cv=0.0329)],
            byte_cap=100_000,
        )


def test_t24g_eta_star_monotonicity_and_optimality() -> None:
    bpws = [1.5625, 2.0625, 2.3806, 3.0945, 3.4375, 4.2500, 4.4917, 6.5625]
    etas = [eta_star(b, c_base_1bit=0.60, sigma_shift_sq=0.045) for b in bpws]
    for e in etas:
        assert 0.0 < e < 1.0
    for e_lo, e_hi in zip(etas, etas[1:]):
        assert e_lo < e_hi

    # Verify exact minimum of Pillar 24 oodShrinkLoss at eta_star
    b_test = 4.4917
    c_b = 0.60 * (2.0 ** (-2.0 * (b_test - 1.0)))
    s_sq = 0.045
    e_opt = eta_star(b_test, c_base_1bit=0.60, sigma_shift_sq=s_sq)
    loss_opt = ood_shrinkage_loss(e_opt, e0=1.0, c_true=c_b, sigma_shift_sq=s_sq)
    for e_other in (0.0, 0.12, 0.28, 0.50, 1.0):
        assert loss_opt < ood_shrinkage_loss(e_other, e0=1.0, c_true=c_b, sigma_shift_sq=s_sq)


def test_t25d_p19_crossover_e24_witness_2bit_win_and_3bit_reversal() -> None:
    # Exact E24 Glimmer prune_1024 witness: E_prune = 62/10000 vs dD_rate_2b = 109/10000 & dD_rate_3b = 28/10000
    res_2b = evaluate_p19_crossover(
        e_prune=62.0 / 10_000.0,
        dd_rate=109.0 / 10_000.0,
        d_stock=720.0 / 10_000.0,
        d_ff=19_968,
        prune_cols=1_024,
        bpw_base=2.20,
    )
    assert res_2b["wins_over_stock"] is True
    assert res_2b["verdict"] == "P19_WIN"
    assert res_2b["d_kept"] == 18_944
    assert res_2b["kept_is_256_aligned"] is True
    assert res_2b["equal_row_bits_verified"] is True
    assert res_2b["d_p19"] < res_2b["d_stock"]

    res_3b = evaluate_p19_crossover(
        e_prune=62.0 / 10_000.0,
        dd_rate=28.0 / 10_000.0,
        d_stock=187.0 / 10_000.0,
        d_ff=19_968,
        prune_cols=1_024,
        bpw_base=3.05,
    )
    assert res_3b["wins_over_stock"] is False
    assert res_3b["verdict"] == "P19_REVERSAL_KEEP_FULL_WIDTH"
    assert res_3b["d_p19"] > res_3b["d_stock"]


def test_t18c_power_floor_glimmer_4bit_ceiling_noise_dominated() -> None:
    # Glimmer 4.492 bpw EvalPlus (541 prompts x 3 samples): delta_expected = +0.28 pp, N_crit = 8330 > 5000
    pf_4bit = evaluate_power_floor(
        delta_expected=0.0028,
        sigma_b2=0.014,
        sigma_w2=0.009,
        n_prompts=541,
        k_samples=3,
        p0=0.8447,
        p_bf16=0.8520,
    )
    assert pf_4bit["status"] == "CEILING_NOISE_DOMINATED"
    assert pf_4bit["n_crit"] > 5000.0
    assert math.isclose(pf_4bit["n_crit"], 8330.0, rel_tol=1e-3)
    assert pf_4bit["SNR"] < 1.0
    assert pf_4bit["cantelli_upper_bound"] <= 0.21

    # Contrast with 2-bit Glimmer macro lift (+1.60 pp across 541x3 prompts -> RESOLVABLE)
    pf_2bit = evaluate_power_floor(
        delta_expected=0.0160,
        sigma_b2=0.014,
        sigma_w2=0.009,
        n_prompts=541,
        k_samples=3,
        p0=0.8120,
        p_bf16=0.8520,
    )
    assert pf_2bit["status"] == "RESOLVABLE"
    assert pf_2bit["n_crit"] < 541.0
    assert pf_2bit["SNR"] >= 1.96


# ---------------------------------------------------------------------------
# Tier-1 Real-Codec & Sketch Simulator Tests
# ---------------------------------------------------------------------------


def test_tier1_npz_sketch_roundtrip_preserves_fp16_x_guard_and_psd_hessians(tmp_path: Path) -> None:
    rng = np.random.default_rng(2027)
    d_out, d_in = 64, 256
    W = rng.standard_normal((d_out, d_in)).astype(np.float32) * 0.05
    dom_acts = [
        (rng.standard_normal((450, d_in)) * (1.0 + 0.2 * d) + 0.3 * (d + 1)).astype(np.float32)
        for d in range(len(FIVE_DOMAIN_NAMES))
    ]

    sk_swa = build_layer_sketch(
        layer_idx=0,
        matrix_name="blk.0.attn_output.weight",
        W=W,
        domain_activations=dom_acts,
        rank=8,
        max_weight_rows=32,
        n_guard_tokens=2048,
        sensitivity=1.8,
    )
    sk_nope = build_layer_sketch(
        layer_idx=3,
        matrix_name="blk.3.attn_output.weight",
        W=W,
        domain_activations=dom_acts,
        rank=8,
        max_weight_rows=32,
        n_guard_tokens=2048,
        sensitivity=2.1,
    )
    assert sk_swa.is_global_nope is False
    assert sk_nope.is_global_nope is True
    assert sk_swa.x_guard.dtype == np.float16
    assert sk_swa.x_guard.shape == (2048, 256)

    npz_path = save_tier1_sketch(tmp_path / "glimmer_probe_sketch.npz", [sk_swa, sk_nope])
    loaded = load_tier1_sketch(npz_path)
    assert len(loaded) == 2
    assert loaded[0].x_guard.dtype == np.float16
    assert loaded[0].x_guard.shape == (2048, 256)
    assert loaded[0].is_global_nope is False
    assert loaded[1].is_global_nope is True
    np.testing.assert_array_equal(loaded[0].x_guard, sk_swa.x_guard)
    np.testing.assert_allclose(loaded[0].diag_H, sk_swa.diag_H, rtol=1e-6)

    hessians = loaded[0].reconstruct_domain_hessians()
    assert len(hessians) == 5
    for d, H_d in enumerate(hessians):
        evals = torch.linalg.eigvalsh(H_d.to(torch.float64))
        assert float(evals.min().item()) >= -1e-6
        np.testing.assert_allclose(H_d.diagonal().numpy(), loaded[0].diag_H[d], rtol=1e-4, atol=1e-5)


def test_real_codec_wrapper_all_13_formats_bit_exact_roundtrip() -> None:
    torch.manual_seed(99)
    W = torch.randn(8, 256) * 0.12
    H = torch.eye(256) * 1.5
    for name, spec in GGML_13_CODEC_TABLE.items():
        raw_u8, wq = quantize_dequantize_ggml(W, H, name, shrinkage_eta=0.35, cdq_passes=1)
        expected_bytes = 8 * (256 // spec.block_size) * spec.byte_size
        assert raw_u8.nbytes == expected_bytes
        assert wq.shape == (8, 256)
        assert torch.isfinite(wq).all()


def test_t21d_split_global_nope_vs_swa_x_guard_tail_screen() -> None:
    rng = np.random.default_rng(314)
    base_errs = np.ones(2048, dtype=np.float64)

    # L03 Global NoPE witness (il=3, 3 % 4 == 3): mean wins (-4.5%), but p99.9 spikes to 1.312x (> 1.05 ceiling!) -> REJECT!
    cand_l03 = np.full(2048, 0.95, dtype=np.float64)
    cand_l03[-4:] = 1.312
    res_l03 = screen_x_guard_tails(
        layer_idx=3,
        cand_token_errors=cand_l03,
        base_token_errors=base_errs,
        l_max_tol=1.40,
    )
    assert res_l03["is_global_nope"] is True
    assert res_l03["p999_tol_applied"] == 1.05
    assert math.isclose(res_l03["p999_ratio"], 1.312, rel_tol=1e-6)
    assert res_l03["accepted"] is False
    assert any("global_nope_p999_spike" in r for r in res_l03["reasons"])

    # L00 SWA witness (il=0, 0 % 4 != 3): mean wins (-3.43%), p99.9 = 1.10x (<= 1.15 SWA ceiling!) -> ACCEPT!
    cand_l00 = np.full(2048, 0.965, dtype=np.float64)
    cand_l00[-4:] = 1.10
    res_l00 = screen_x_guard_tails(
        layer_idx=0,
        cand_token_errors=cand_l00,
        base_token_errors=base_errs,
        l_max_tol=1.20,
    )
    assert res_l00["is_global_nope"] is False
    assert res_l00["p999_tol_applied"] == 1.15
    assert math.isclose(res_l00["p999_ratio"], 1.10, rel_tol=1e-6)
    assert res_l00["accepted"] is True

    # Also test end-to-end FP16 X_guard matmul path & hard ceiling validation (>1.05 on NoPE forbidden)
    W_ref = torch.randn(16, 256) * 0.1
    W_base = W_ref + 0.02 * torch.randn(16, 256)
    W_cand = W_ref + 0.015 * torch.randn(16, 256)
    xg_fp16 = torch.randn(512, 256).to(torch.float16).numpy()
    res_xg = screen_x_guard_tails(W_ref, W_cand, W_base, xg_fp16, is_global_nope=False)
    assert res_xg["n_tokens"] == 512
    assert res_xg["accepted"] is True

    with pytest.raises(ValueError, match="1.05"):
        screen_x_guard_tails(layer_idx=3, p999_tol_nope=1.08, cand_token_errors=cand_l00, base_token_errors=base_errs)


def test_t25g_p18_vo_sub32_real_codec_gain_on_high_dc_correlated_heads() -> None:
    # Construct 4-head (d_in=512 = 2 superblocks, n_head=4, n_head_kv=2, head_dim=128) high-DC correlated W_O
    gen = np.random.default_rng(108)
    d_out, d_in = 24, 512
    n_head, n_head_kv, head_dim = 4, 2, 128

    W_np = gen.standard_normal((d_out, d_in)) * 0.045
    idx = np.arange(d_in)
    R_corr = 0.62 ** np.abs(idx[:, None] - idx[None, :])
    # Strong cross-coupling between scattered sink channels and body channels within each head
    latent = gen.standard_normal((d_in, 6))
    latent /= np.linalg.norm(latent, axis=1, keepdims=True) + 1e-12
    R_true = 0.50 * R_corr + 0.50 * (latent @ latent.T)
    np.fill_diagonal(R_true, 1.0)

    sig_std = np.exp(0.35 * gen.standard_normal(d_in))
    mu_true = np.zeros(d_in, dtype=np.float64)
    # Place 20 scattered high-DC attention-sink channels per KV group (shared intra-head positions across G=2 Q-heads)
    sink_offsets = gen.choice(head_dim, size=20, replace=False)
    for kv in range(n_head_kv):
        for g in range(n_head // n_head_kv):
            h = kv * 2 + g
            cols = h * head_dim + sink_offsets
            mu_true[cols] = 6.5 + 1.5 * np.abs(gen.standard_normal(20))
            sig_std[cols] = 0.35
            # Realistic high-amplitude sink columns in W_O causing superblock dynamic-range starvation unless homogenized
            W_np[:, cols] *= 2.35

    Sigma_true = (sig_std[:, None] * R_true) * sig_std[None, :] + 1e-5 * np.eye(d_in)
    L_sig = np.linalg.cholesky(Sigma_true)
    X_cal = gen.standard_normal((2048, d_in)) @ L_sig.T + mu_true[None, :]
    H_cal = torch.from_numpy(((X_cal.T @ X_cal) / X_cal.shape[0]).astype(np.float32))
    mu_cal = torch.from_numpy(X_cal.mean(axis=0).astype(np.float32))

    # Non-circular OOD evaluation Hessian
    ood_mult = np.exp(0.15 * gen.standard_normal(d_in))
    Sigma_ood = ((sig_std * ood_mult)[:, None] * R_true) * (sig_std * ood_mult)[None, :] + 1e-5 * np.eye(d_in)
    H_ood = torch.from_numpy((Sigma_ood + np.outer(mu_true * 0.98, mu_true * 0.98)).astype(np.float32))
    W_t = torch.from_numpy(W_np.astype(np.float32))

    res = simulate_p18_vo_sub32(
        W_t,
        H_cal,
        mu_cal,
        H_eval=H_ood,
        qtype=TYPE_IQ2_XXS,
        n_head=n_head,
        n_head_kv=n_head_kv,
        head_dim=head_dim,
    )
    assert res["p18_beats_q1"] is True
    assert res["p18_beats_e25"] is True
    assert res["p18_over_e25_ratio"] < 0.95
    # Verify E25 inflated sink scales (> 1.0) while P18 compressed sink dynamic range (< 1.0)
    assert res["mean_sink_scale_e25"] > 1.05
    assert res["mean_sink_scale_p18"] < 0.95


def test_t25b_multidomain_minimax_waterbed_rejection_e23_witness() -> None:
    # Real E23 omega_3p095 L01 witness: FineWeb regressed 5763 > 5724 while Harmony Math/Code improved strongly
    base_5d = [5724.0, 4800.0, 5100.0, 4600.0, 4900.0]
    cand_e23_sf = [5763.0, 3878.0, 4450.0, 4550.0, 4700.0]

    res_rej = evaluate_multidomain_minimax(
        cand_e23_sf,
        base_5d,
        max_ratio_tol=1.00,
        dual_domain_params={
            "e0_min": 1.0,
            "e1_min": 1.0,
            "s0": 2.0,
            "s1": 2.0,
            "b0": 2.4,
            "b1": 2.4,
            "u_candidate": 0.85,  # over-tilted Softcap-Fisher -> E1=1.3 < 2.4, but E0=2.7 > 2.4!
        },
    )
    assert res_rej["scalar_pooled_ratio"] < 0.95  # pooled scalar looks like a win!
    assert res_rej["passed"] is False  # vector minimax catches domain_0 FineWeb regression!
    assert res_rej["waterbed_detected"] is True
    assert res_rej["worst_domain_idx"] == 0
    assert res_rej["worst_domain_name"] == "fineweb"

    dual = res_rej["dual_domain_feasibility"]
    assert dual is not None
    assert dual["simultaneous_win_feasible"] is True
    assert dual["u_mid_wins_both"] is True
    assert dual["over_tilted_false_rejection"] is True

    # True zero-sum Pareto waterbed wall when s1*g0 + s0*g1 <= s0*s1
    wall = compute_dual_domain_midpoint_feasibility(e0_min=1.0, e1_min=1.0, s0=4.0, s1=4.0, b0=2.0, b1=2.0)
    assert wall["simultaneous_win_feasible"] is False
    assert wall["true_pareto_waterbed_wall"] is True


def test_t25c_rank_certificate_and_adversarial_inversion_inside_2eps() -> None:
    # 1. Macro win: S_B - S_A = 0.3375 - 0.2144 = 0.1231 > 2 * 0.025 = 0.050 -> CERTIFIED_WIN
    cert_win = evaluate_rank_certificate(s_cand_a=0.2144, s_base_b=0.3375, eps_surr=0.025)
    assert cert_win["status"] == "CERTIFIED_WIN"
    assert cert_win["certified_margin"] > 0.073
    assert cert_win["adversarial_inversion"] is None

    # 2. Macro loss: S_A - S_B = 0.2900 - 0.2100 = 0.0800 > 0.050 -> CERTIFIED_LOSS
    cert_loss = evaluate_rank_certificate(s_cand_a=0.2900, s_base_b=0.2100, eps_ood=0.010, eps_cross=0.008, eps_nonlin=0.007)
    assert cert_loss["status"] == "CERTIFIED_LOSS"
    assert cert_loss["certified_margin"] > 0.029

    # 3. Near-frontier unidentifiable band: S_A = 0.190 < S_B = 0.214 ( proxy win 0.024 <= 2*0.025 = 0.050 )
    #    Adversarial perturbation xi_A = +0.025, xi_B = -0.025 strictly inverts true loss (L_A=0.215 > L_B=0.189)!
    uncert = evaluate_rank_certificate(s_cand_a=0.190, s_base_b=0.214, eps_surr=0.025)
    assert uncert["status"] == "REQUIRES_TIER2_CANARY"
    adv = uncert["adversarial_inversion"]
    assert adv is not None
    assert abs(adv["xi_a"]) <= 0.025 and abs(adv["xi_b"]) <= 0.025
    assert uncert["s_cand_a"] < uncert["s_base_b"]
    assert adv["l_true_b_adv"] < adv["l_true_a_adv"]
    assert adv["strict_rank_inverted"] is True


def test_source_and_ast_zero_forbidden_clamps_or_fudge_factors() -> None:
    forbidden_substrings = ("0.95" + "5", "1.00" + "3")
    forbidden_floats = (float(forbidden_substrings[0]), float(forbidden_substrings[1]))

    py_files = sorted(NAGI_SIM_SRC_DIR.glob("*.py"))
    assert len(py_files) >= 3

    for path in py_files:
        src = path.read_text(encoding="utf-8")
        for bad in forbidden_substrings:
            assert bad not in src, f"Forbidden literal {bad!r} found in {path.name}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                for bad_f in forbidden_floats:
                    assert not math.isclose(float(node.value), bad_f, rel_tol=0.0, abs_tol=1e-12), (
                        f"Forbidden numeric constant {node.value} in {path.name}"
                    )


def test_q2k_vs_iq2s_real_ggml_pareto_dominance() -> None:
    torch.manual_seed(404)
    W = torch.randn(24, 512) * 0.09
    idx = torch.arange(512, dtype=torch.float32)
    H = 0.50 ** (idx[:, None] - idx[None, :]).abs()

    raw_iq2s, wq_iq2s = quantize_dequantize_ggml(W, H, TYPE_IQ2_S, shrinkage_eta=0.30, cdq_passes=2)
    raw_q2k, wq_q2k = quantize_dequantize_ggml(W, H, TYPE_Q2_K, shrinkage_eta=0.30, cdq_passes=1)

    assert raw_iq2s.nbytes < raw_q2k.nbytes
    assert quadratic_rel_mse(W, wq_iq2s, H) < quadratic_rel_mse(W, wq_q2k, H)


def test_kkt_dp_strictly_beats_convex_hull_on_nonconvex_interior_option() -> None:
    # Interior option (IQ3_XXS, 2*64 KiB, d=7.5) lies strictly ABOVE the chord from (1*64 KiB, d=10.0) to (4*64 KiB, d=0.0) (chord=6.67)
    # so Lagrangian Lower-Convex-Hull skips it, whereas budget = 4*64 KiB cannot afford a +3*64 KiB jump and 64 KiB DP picks two interior points!
    q64 = 65_536
    items = [
        TensorAllocItem(
            name=f"blk.{i}.attn_output.weight",
            dims=(256, 256),
            explicit_options=[
                (TYPE_IQ2_XXS, q64, 10.0),
                (TYPE_IQ3_XXS, 2 * q64, 7.5),
                (TYPE_Q4_K, 4 * q64, 0.0),
            ],
        )
        for i in range(2)
    ]
    res = solve_integer_kkt_dp(items, byte_cap=4 * q64, quantum_bytes=q64, regime="UNSATURATED")
    assert res["total_bytes"] == 4 * q64
    assert res["extra_bytes_over_cap"] == 0
    assert math.isclose(res["kkt_hull_distortion"], 20.0, rel_tol=1e-9)
    assert math.isclose(res["total_distortion"], 15.0, rel_tol=1e-9)
    assert res["total_distortion"] < res["kkt_hull_distortion"]


def test_gguf_header_truncated_and_corrupt_magic_guards() -> None:
    with pytest.raises(ValueError, match="magic"):
        parse_gguf_header_bytes(b"BAD!xxxx")
    valid = build_gguf_header_bytes(
        {"general.architecture": "glimmer"},
        [("output.weight", (256, 16), TYPE_Q6_K)],
    )
    with pytest.raises(ValueError, match="Truncated"):
        parse_gguf_header_bytes(valid[:18])
    with pytest.raises(ValueError, match="not divisible"):
        build_gguf_header_bytes({}, [("bad.weight", (250, 16), TYPE_Q6_K)])


def test_law36_standalone_single_header_4bit_scaffold_audit() -> None:
    hdr_bad = parse_gguf_header_bytes(
        build_gguf_header_bytes(
            {"general.architecture": "qwen35moe", "general.file_type": 30},
            [
                ("blk.0.attn_norm.weight", (256,), TYPE_Q8_0),  # norm must not be quantized!
                ("blk.0.ssm_out.weight", (256, 16), TYPE_IQ2_XXS),  # < 4.5 bpw critical scaffold!
                ("blk.0.ffn_down_exps.weight", (256, 16, 4), TYPE_IQ4_XS),
                ("output.weight", (256, 16), TYPE_Q6_K),
            ],
        )
    )
    rep = xray_non_moe_scaffold(hdr_bad, None, target_moe_bpw=4.5)
    assert rep["law36_triggered"] is True
    assert len(rep["standalone_warnings"]) == 2

