"""Deterministic unit & empirical-receipt audit tests for Pillar XVIII Predictive Bridge."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from predictive_bridge import (
    evaluate_four_tier_screening_gate,
    goodhart_inversion_window,
    margin_weighted_risk,
    nagi_pi_compare,
    trajectory_accuracy_drop,
    two_regime_phase_check,
    verification_cascade_economics,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RECEIPTS_DIR = REPO_ROOT / "experiments" / "receipts" / "retro_predictive_bridge"
MASTER_DATASET_PATH = RECEIPTS_DIR / "retro_master_dataset.json"
STATS_RESULTS_PATH = RECEIPTS_DIR / "retro_stats_results.json"


# ---------------------------------------------------------------------------
# Pillar XVIII T18a: Margin-Weighted Risk & Trajectory Accuracy Drop
# ---------------------------------------------------------------------------


def test_t18a_margin_weighted_risk_sandwich_and_100x_blindness_gap() -> None:
    # Exact Pillar 18 T18a convention: steps = [(d_t, m_t), ...] where m_t > 0 is Top-2 margin
    steps = [(0.05, 5.0), (0.01, 0.5), (0.04, 2.0), (0.06, 1.0)]
    mean_unw, mw_risk, env_ratio = margin_weighted_risk(steps)

    n = float(len(steps))
    m_min = min(m for _, m in steps)
    m_max = max(m for _, m in steps)
    assert math.isclose(mean_unw, (0.05 + 0.01 + 0.04 + 0.06) / 4.0, rel_tol=1e-12)
    assert math.isclose(
        mw_risk,
        0.05 / 25.0 + 0.01 / 0.25 + 0.04 / 4.0 + 0.06 / 1.0,
        rel_tol=1e-12,
    )
    assert (n / (m_max * m_max)) * mean_unw <= mw_risk <= (n / (m_min * m_min)) * mean_unw
    assert math.isclose(env_ratio, 100.0, rel_tol=1e-12)

    # Exact 100x blindness gap (matches Lean 4 witness18a_margin_bridge_and_blindness_qfield):
    # identical unweighted mean KL (0.05), opposite concentration on m_max=5.0 vs m_min=0.5
    safe_mean, safe_mw, safe_env = margin_weighted_risk([(0.10, 5.0), (0.00, 0.5)])
    fatal_mean, fatal_mw, fatal_env = margin_weighted_risk([(0.00, 5.0), (0.10, 0.5)])
    assert math.isclose(safe_mean, fatal_mean, rel_tol=1e-12)
    assert math.isclose(safe_env, 100.0, rel_tol=1e-12)
    assert math.isclose(fatal_env, 100.0, rel_tol=1e-12)
    assert math.isclose(fatal_mw / safe_mw, 100.0, rel_tol=1e-12)

    # Unweighted-KL inversion witness from Lean 4 T18a: lower mean KL (0.30 vs 0.55) yet 45.5x worse mwRisk!
    inv_a_unw, inv_a_mw, _ = margin_weighted_risk([(0.10, 5.0), (0.50, 0.5)])
    inv_b_unw, inv_b_mw, _ = margin_weighted_risk([(1.10, 5.0), (0.00, 0.5)])
    assert inv_a_unw < inv_b_unw and inv_b_mw < inv_a_mw

    # Homogeneous margins collapse blindness envelope to 1.0
    hom_mean, hom_mw, hom_env = margin_weighted_risk([(0.03, 2.0), (0.09, 2.0)])
    assert math.isclose(hom_env, 1.0, rel_tol=1e-12)
    assert math.isclose(hom_mw, (2.0 / 4.0) * hom_mean, rel_tol=1e-12)

    with pytest.raises(ValueError):
        margin_weighted_risk([])
    with pytest.raises(ValueError):
        margin_weighted_risk([(-0.01, 1.0)])
    with pytest.raises(ValueError):
        margin_weighted_risk([(0.01, 0.0)])


@pytest.mark.parametrize("k_checks", [1, 2, 10, 40])
@pytest.mark.parametrize("h_star,h_q", [(0.005, 0.015), (0.02, 0.02), (0.02, 0.005)])
def test_t18a_trajectory_accuracy_drop_exact_identity_and_survival_bounds(
    k_checks: int, h_star: float, h_q: float
) -> None:
    res = trajectory_accuracy_drop(p_b=0.96, dp_flip=0.012, h_star=h_star, h_q=h_q, k_checks=k_checks)

    assert math.isclose(
        res["exact_drop"],
        res["flip_component"] + res["hazard_component"],
        rel_tol=1e-12,
        abs_tol=1e-15,
    )
    assert res["survival_drop_lower_bound"] <= res["survival_drop"] + 1e-15
    assert res["survival_drop"] <= res["survival_drop_upper_bound"] + 1e-15
    assert res["drop_lower_bound"] <= res["exact_drop"] + 1e-15
    assert res["exact_drop"] <= res["drop_upper_bound"] + 1e-15
    if k_checks == 1 or h_star == h_q:
        assert math.isclose(res["drop_lower_bound"], res["exact_drop"], rel_tol=1e-12, abs_tol=1e-15)
        assert math.isclose(res["drop_upper_bound"], res["exact_drop"], rel_tol=1e-12, abs_tol=1e-15)


# ---------------------------------------------------------------------------
# Pillar XVIII T18b: Multi-Channel Goodhart Inversion Cone
# ---------------------------------------------------------------------------


def test_t18b_goodhart_inversion_window_and_proportionality_zero_inversion() -> None:
    # Proxy overweights calibrated channel (alpha/beta = 4.0 > wc/woff = 0.5)
    cone = goodhart_inversion_window(wc=0.2, woff=0.4, alpha=0.8, beta=0.2, delta_c=0.10)
    assert math.isclose(cone["lower_bound"], 0.05, rel_tol=1e-12)
    assert math.isclose(cone["upper_bound"], 0.40, rel_tol=1e-12)
    assert math.isclose(cone["cone_width"], 0.35, rel_tol=1e-12)
    assert cone["inversion_cone_nonempty"] is True
    assert cone["zero_inversion_guaranteed"] is False

    # Constructive midpoint simultaneously improves proxy and degrades true risk
    mid = cone["midpoint_delta_off"]
    assert mid is not None
    assert cone["lower_bound"] < mid < cone["upper_bound"]
    assert cone["midpoint_proxy_delta"] is not None and cone["midpoint_proxy_delta"] < 0.0
    assert cone["midpoint_true_risk_delta"] is not None and cone["midpoint_true_risk_delta"] > 0.0

    # Exact proportionality (alpha / beta == wc / woff) eliminates inversion cone completely
    aligned = goodhart_inversion_window(wc=0.3, woff=0.7, alpha=0.6, beta=1.4, delta_c=0.10)
    assert aligned["is_proportional"] is True
    assert aligned["zero_inversion_guaranteed"] is True
    assert aligned["inversion_cone_nonempty"] is False
    assert aligned["cone_width"] == 0.0
    assert aligned["midpoint_delta_off"] is None


# ---------------------------------------------------------------------------
# Pillar XVIII T18c: Two-Regime Phase Boundary, Cantelli & 1/rho^2 Blowup
# ---------------------------------------------------------------------------


def test_t18c_two_regime_phase_check_and_inverse_rho_squared_blowup() -> None:
    # 1. Macro separable regime (e.g., E08 Qwen3-8B IQ2_XXS)
    macro = two_regime_phase_check(
        p0=0.4628,
        p_bf16=0.85,
        delta_expected=0.1284,
        eps_surr=0.02,
        sigma_b2=0.10,
        sigma_w2=0.02,
        n_prompts=500,
        k_samples=1,
    )
    assert macro["regime"] == "MACRO_SEPARABLE"
    assert macro["n_prompts"] >= macro["n_crit"]
    assert 0.90 < macro["cantelli_win_upper_bound"] < 1.0
    assert math.isclose(macro["rho"], 1.0, rel_tol=1e-12)
    assert math.isclose(macro["blowup_factor"], 1.0, rel_tol=1e-12)

    # 2. Sub-residual unidentifiable regime (live eval powered, surrogate residual dominates)
    sub_res = two_regime_phase_check(
        p0=0.85,
        p_bf16=0.96,
        delta_expected=0.015,
        eps_surr=0.025,
        sigma_b2=0.01,
        sigma_w2=0.01,
        n_prompts=2000,
        k_samples=3,
    )
    assert sub_res["regime"] == "SUB_RESIDUAL_UNIDENTIFIABLE"
    assert sub_res["delta_eff"] >= sub_res["z_se"]
    assert sub_res["delta_eff"] <= sub_res["eps_surr"]

    # 3. Ceiling noise-dominated regime (e.g., E20-E22 <10 GiB near 96.07% BF16 ceiling)
    ceil = two_regime_phase_check(
        p0=0.9508,
        p_bf16=0.9607,
        delta_expected=0.0032,
        eps_surr=0.015,
        sigma_b2=0.012,
        sigma_w2=0.015,
        n_prompts=864,
        k_samples=3,
    )
    assert ceil["regime"] == "CEILING_NOISE_DOMINATED"
    assert ceil["n_prompts"] < ceil["n_crit"]
    assert math.isclose(
        ceil["cantelli_win_upper_bound"] + ceil["cantelli_fail_lower_bound"],
        1.0,
        rel_tol=1e-12,
    )
    assert ceil["cantelli_win_upper_bound"] < 0.5

    # 4. Exact 1/rho^2 sample complexity blowup (both direct delta shrink and ceiling cap)
    rho = 0.25
    r_hi = two_regime_phase_check(0.50, 0.98, 0.08, 0.01, 0.02, 0.03, 500, 3)
    r_lo = two_regime_phase_check(0.50, 0.98, rho * 0.08, 0.01, 0.02, 0.03, 500, 3)
    assert math.isclose(r_lo["n_crit"] / r_hi["n_crit"], 1.0 / (rho * rho), rel_tol=1e-12)

    r_capped = two_regime_phase_check(
        p0=0.90,
        p_bf16=0.90 + rho * 0.08,
        delta_expected=0.08,
        eps_surr=0.01,
        sigma_b2=0.02,
        sigma_w2=0.03,
        n_prompts=500,
        k_samples=3,
    )
    assert math.isclose(r_capped["rho"], rho, rel_tol=1e-12)
    assert math.isclose(r_capped["blowup_factor"], 1.0 / (rho * rho), rel_tol=1e-12)
    assert math.isclose(
        r_capped["n_crit"] / r_capped["n_crit_uncapped"],
        1.0 / (rho * rho),
        rel_tol=1e-12,
    )


# ---------------------------------------------------------------------------
# Pillar XVIII T18d: Verification Cascade Economics & Anti-Proxy Waste
# ---------------------------------------------------------------------------


def test_t18d_verification_cascade_youden_iff_and_anti_proxy_waste() -> None:
    # Realistic Nagi 4-Tier Cascade: pi=0.25, costs=($0, $0.05, $0.55, $3.50)
    good = verification_cascade_economics(
        pi=0.25,
        costs=(0.0, 0.05, 0.55, 3.50),
        recalls=(1.0, 1.0, 1.0),
        fprs=(0.75, 0.50, 0.18),
    )
    assert math.isclose(good["R_tot"], 1.0, rel_tol=1e-12)
    assert math.isclose(good["F_tot"], 0.75 * 0.50 * 0.18, rel_tol=1e-12)
    assert math.isclose(good["J_youden"], good["R_tot"] - good["F_tot"], rel_tol=1e-12)
    assert good["cascade_beats_naive"] is True
    assert good["anti_proxy_waste"] is False
    assert good["cost_per_winner"] < good["naive_cost_per_winner"]
    assert good["leverage"] > 1.0
    assert good["savings_pct"] > 0.0

    # Exact Youden-J iff boundary check: (1 - pi) * J * c3 == overhead
    pi, c3 = 0.25, 4.0
    recalls = (0.9, 1.0, 1.0)
    fprs = (0.5, 1.0, 1.0)  # J = 0.4, (1-pi)*J*c3 = 0.75 * 0.4 * 4.0 = 1.2
    just_below = verification_cascade_economics(pi, (1.199, 0.0, 0.0, c3), recalls, fprs)
    just_above = verification_cascade_economics(pi, (1.201, 0.0, 0.0, c3), recalls, fprs)
    assert just_below["cascade_beats_naive"] is True
    assert just_below["cost_per_winner"] < just_below["naive_cost_per_winner"]
    assert just_above["cascade_beats_naive"] is False
    assert just_above["cost_per_winner"] > just_above["naive_cost_per_winner"]

    # Lean 4 witness18d_verification_cascade_qfield exact parity:
    # Good: pi=1/5, costs=(0, 0.25, 0.80, 10.0), r=(1,1,1), f=(0.5, 0.5, 0.25) -> C_casc = 2.97, cpw = 14.85 < 50
    w18d = verification_cascade_economics(
        pi=0.20,
        costs=(0.0, 0.25, 0.80, 10.0),
        recalls=(1.0, 1.0, 1.0),
        fprs=(0.5, 0.5, 0.25),
    )
    assert math.isclose(w18d["cascade_cost"], 2.97, rel_tol=1e-12)
    assert math.isclose(w18d["cost_per_winner"], 14.85, rel_tol=1e-12)
    assert w18d["cascade_beats_naive"] is True and w18d["anti_proxy_waste"] is False

    # Inverted: r=(0.5, 0.5, 1.0), f=(0.5, 1.0, 1.0) -> q1=0.5, q2=q3=0.45, oh=0.485, C_casc=4.985, cpw=99.70 > 50
    w18d_bad = verification_cascade_economics(
        pi=0.20,
        costs=(0.0, 0.25, 0.80, 10.0),
        recalls=(0.5, 0.5, 1.0),
        fprs=(0.5, 1.0, 1.0),
    )
    assert math.isclose(w18d_bad["overhead"], 0.485, rel_tol=1e-12)
    assert math.isclose(w18d_bad["cascade_cost"], 4.985, rel_tol=1e-12)
    assert math.isclose(w18d_bad["cost_per_winner"], 99.70, rel_tol=1e-12)
    assert w18d_bad["J_youden"] < 0.0 and w18d_bad["anti_proxy_waste"] is True

    # Fail-closed production telemetry mode rejects empty candidate at Tier 0
    empty_strict = evaluate_four_tier_screening_gate({"require_complete_telemetry": True})
    assert empty_strict["decision"] == "KILL" and empty_strict["killed_at_tier"] == 0

    # Anti-Proxy Waste Theorem: J <= 0 (e.g., inverted scalar KL on saturated frontier)
    anti = verification_cascade_economics(
        pi=0.25,
        costs=(0.0, 0.05, 0.55, 3.50),
        recalls=(0.50, 0.50, 0.40),  # R_tot = 0.10
        fprs=(0.90, 0.90, 0.90),  # F_tot = 0.729 -> J = -0.629 < 0
    )
    assert anti["J_youden"] < 0.0
    assert anti["anti_proxy_waste"] is True
    assert anti["cascade_beats_naive"] is False
    assert anti["leverage"] < 1.0
    assert anti["savings_pct"] < 0.0
    assert anti["cost_per_winner"] > anti["naive_cost_per_winner"]


# ---------------------------------------------------------------------------
# Pillar XVIII T18e: Nagi-PI Certified Rank vs Adversarial Flip Inside U12
# ---------------------------------------------------------------------------


def test_t18e_nagi_pi_compare_certified_vs_adversarial_flip() -> None:
    weights = (-10.0, -5.0, -0.5, 0.4)

    # Certified rank: |P1 - P2| > U1 + U2
    m_strong = {"id": "E22_S2", "base_acc": 95.0, "channels": (0.1289, 0.0754, 0.0, 83.59), "U": 0.40}
    m_weak = {"id": "E21_C1", "base_acc": 95.0, "channels": (0.1211, 0.0781, 18.0, 75.78), "U": 0.50}
    cert = nagi_pi_compare(m_strong, m_weak, weights)
    assert math.isclose(cert["U12"], 0.90, rel_tol=1e-12)
    assert cert["delta_pi"] > cert["U12"]
    assert cert["status"] == "CERTIFIED_RANK"
    assert cert["certified_winner"] == "E22_S2"
    assert cert["guaranteed_margin"] > 0.0
    assert cert["adversarial_flip"] is None
    # Worst-case admissible residuals cannot overturn certified rank
    assert (cert["pi1"] - cert["U1"]) > (cert["pi2"] + cert["U2"])

    # Unidentifiable inside U12: constructive adversarial flip witness reverses ranking
    m_a = {"id": "E22_S2", "base_acc": 95.0, "channels": (0.1289, 0.0754, 0.0, 83.59), "u_surr": 0.4, "u_horizon": 0.3, "u_eval": 0.3}
    m_b = {"id": "Unsloth", "base_acc": 95.0, "channels": (0.1502, 0.0813, 0.0, 81.25), "u_surr": 0.4, "u_horizon": 0.3, "u_eval": 0.3}
    ambig = nagi_pi_compare(m_a, m_b, weights)
    assert math.isclose(ambig["U12"], 2.0, rel_tol=1e-12)
    assert abs(ambig["delta_pi"]) <= ambig["U12"]
    assert ambig["status"] == "UNIDENTIFIABLE_REQUIRES_LIVE_EVAL"
    assert ambig["certified_winner"] is None
    flip = ambig["adversarial_flip"]
    assert flip is not None
    assert abs(flip["eta1"]) <= ambig["U1"] + 1e-12
    assert abs(flip["eta2"]) <= ambig["U2"] + 1e-12
    assert flip["adv_diff_m1_minus_m2"] < 0.0  # True rank reversed inside U12!

    # Named-key interface produces identical score & envelope to tuple channels
    m_named = {
        "id": "E22_S2",
        "base_acc": 95.0,
        "kl_term": 0.1289,
        "tail_term": 0.0754,
        "struct_term": 0.0,
        "ood_term": 83.59,
        "uncertainty": 0.40,
    }
    cert_named = nagi_pi_compare(m_named, m_weak, weights)
    assert math.isclose(cert_named["pi1"], cert["pi1"], rel_tol=1e-12)
    assert cert_named["status"] == "CERTIFIED_RANK"

    # Lean 4 witness18e_nagi_pi_envelope_qfield exact parity (risk-index convention with b_G + b_Attr):
    # Uncontracted U12 = 0.60 > delta_pi = 0.35 -> unidentifiable; contracted U12' = 0.15 < 0.35 -> certified!
    w_lean = (1.0, 1.0, 0.5, 1.0)
    m_e22_3a_pre = {"id": "E22_3A", "d_mw": 0.20, "d_long": 0.10, "h_haz": 0.50, "phi_donor": 0.10, "b_G": 0.40, "b_Attr": 0.10}
    m_e22_s2 = {"id": "E22_S2", "d_mw": 0.15, "d_long": 0.10, "h_haz": 0.10, "phi_donor": 0.00, "b_G": 0.00, "b_Attr": 0.10}
    pre = nagi_pi_compare(m_e22_3a_pre, m_e22_s2, w_lean)
    assert math.isclose(pre["delta_pi"], 0.35, rel_tol=1e-12)
    assert math.isclose(pre["U12"], 0.60, rel_tol=1e-12)
    assert pre["status"] == "UNIDENTIFIABLE_REQUIRES_LIVE_EVAL"
    assert pre["adversarial_flip"] is not None and pre["adversarial_flip"]["adv_diff_m1_minus_m2"] < 0.0

    m_e22_3a_post = {**m_e22_3a_pre, "b_G": 0.00, "b_Attr": 0.05}
    post = nagi_pi_compare(m_e22_3a_post, m_e22_s2, w_lean)
    assert math.isclose(post["U12"], 0.15, rel_tol=1e-12)
    assert post["status"] == "CERTIFIED_RANK"
    assert post["certified_lower_risk"] == "E22_S2"

    # Zero-headroom & zero-recall boundary guards
    zero_hr = two_regime_phase_check(0.96, 0.96, 0.01, 0.02, 0.01, 0.01, 500, 3)
    assert zero_hr["regime"] == "CEILING_NOISE_DOMINATED"
    assert math.isinf(zero_hr["n_crit"]) and zero_hr["cantelli_win_upper_bound"] == 0.0

    zero_rec = verification_cascade_economics(0.25, (0.0, 0.05, 0.55, 3.50), (0.0, 1.0, 1.0), (0.5, 0.5, 0.5))
    assert zero_rec["anti_proxy_waste"] is True and zero_rec["leverage"] == 0.0


# ---------------------------------------------------------------------------
# Actionable 4-Tier Gate + Audited Empirical Receipt Invariants
# ---------------------------------------------------------------------------


def test_four_tier_gate_unit_checks_all_tiers() -> None:
    # Tier 0 kill: Nemotron 97% silent IQ4_NL fallback
    r0 = evaluate_four_tier_screening_gate(
        {"id": "E04_nemotron", "regime": "UNSATURATED", "silent_fallback_pct": 97.0}
    )
    assert r0["decision"] == "KILL" and r0["killed_at_tier"] == 0

    # Tier 0 kill: native template delimiters unverified (Law #24)
    r0_delim = evaluate_four_tier_screening_gate(
        {"id": "E22_stage0_v1", "regime": "SATURATED", "native_template_delimiters_verified": False}
    )
    assert r0_delim["decision"] == "KILL" and r0_delim["killed_at_tier"] == 0

    # Tier 1 kill: E19 beta_top10 contraction (-0.0141)
    r1 = evaluate_four_tier_screening_gate(
        {
            "id": "E19_beta",
            "regime": "SATURATED",
            "opkl_steps": 92,
            "beta_top10_delta": -0.0141,
            "kl_improves_all": True,
            "ood_measured": True,
            "ood_nonreg": True,
        }
    )
    assert r1["decision"] == "KILL" and r1["killed_at_tier"] == 1

    # Tier 2 kill: E22-3A over-distillation inversion on OOD gate
    r2 = evaluate_four_tier_screening_gate(
        {
            "id": "E22_3A",
            "regime": "SATURATED",
            "opkl_steps": 96,
            "donor_count": 0,
            "kl_improves_all": True,
            "ood_128_acc": 79.69,
            "baseline_ood_128_acc": 83.59,
            "ood_loops": 2,
            "baseline_ood_loops": 1,
        }
    )
    assert r2["decision"] == "KILL" and r2["killed_at_tier"] == 2

    # Clean Tier 3 promotion: E22-S2 zero-donor gauge champion
    r_win = evaluate_four_tier_screening_gate(
        {
            "id": "E22_S2",
            "baseline_val128_kl_overall": 0.0793,
            "opkl_steps": 0,
            "ffn_donors": 0,
            "donor_count": 0,
            "nope_donors": 0,
            "matrix_win_rate": 1.0,
            "kl_improves_all": True,
            "beta_top10_delta": 0.0104,
            "ood_128_acc": 83.59,
            "baseline_ood_128_acc": 81.25,
            "ood_loops": 1,
            "baseline_ood_loops": 1,
            "strict_zero_donor": True,
        }
    )
    assert r_win["regime"] == "SATURATED"
    assert r_win["decision"] == "PROMOTE"
    assert r_win["next_tier"] == "TIER_3_GOLD_EXTERNAL_EVAL"
    assert r_win["reasons"] == []


def test_audited_receipts_simpsons_paradox_loocv_gate_and_dollars() -> None:
    assert MASTER_DATASET_PATH.is_file(), f"Missing {MASTER_DATASET_PATH}"
    assert STATS_RESULTS_PATH.is_file(), f"Missing {STATS_RESULTS_PATH}"

    master = json.loads(MASTER_DATASET_PATH.read_text(encoding="utf-8"))
    stats = json.loads(STATS_RESULTS_PATH.read_text(encoding="utf-8"))

    # Dataset cohort counts
    assert master["metadata"]["cohorts"] == {
        "cohort_a_glimmer_iq2_xxs": 13,
        "cohort_b_glimmer_iq2_xs": 8,
        "cohort_c_cross_scale_pairs": 12,
    }

    # 1. Simpson's Paradox sign flip across compression regimes
    p1b = stats["part_1b_simpsons_paradox_and_sign_flips"]
    macro_fw = p1b["macro_pinsker_4arm_fw_kl_vs_greedy3bench"]
    assert macro_fw["pearson_r"] < -0.97
    assert macro_fw["spearman_rho"] == -1.0
    assert macro_fw["pairwise_concordant_acc"] == 1.0
    assert macro_fw["inverted_sign"] is False

    pooled_math_n6 = p1b["pooled_frontier_val128_comp_vs_gold_n3_math_fc_n6"]
    assert pooled_math_n6["pearson_r"] > 0.86
    assert pooled_math_n6["pairwise_concordant_acc"] <= 0.10
    assert pooled_math_n6["inverted_sign"] is True

    pooled_avg_n5 = p1b["pooled_frontier_val128_comp_vs_gold_n3_avg_fc_n5"]
    assert pooled_avg_n5["pearson_r"] > 0.70
    assert pooled_avg_n5["pairwise_concordant_acc"] <= 0.10
    assert pooled_avg_n5["inverted_sign"] is True

    # 2. Strict LOO-CV: Structural [is_zero_opkl, donor_count] strictly beats scalar val_128_comp
    p2 = stats["part_2_loocv_and_structural_predictors"]
    math_struct = p2["target_gold_n3_math500_failclosed"]["model_2b_zero_opkl_plus_donor_count_n7_all"]
    math_scalar = p2["target_gold_n3_math500_failclosed"]["model_1_scalar_val128_comp_ols_n6_with_e19"]
    assert math_struct["loo_r2"] > 0.94
    assert math_scalar["loo_r2"] < 0.10
    assert math_struct["loo_r2"] > math_scalar["loo_r2"]

    avg_struct = p2["target_gold_n3_avg_failclosed"]["model_2b_zero_opkl_plus_donor_count_n6_all"]
    avg_scalar = p2["target_gold_n3_avg_failclosed"]["model_1_scalar_val128_comp_ols_n5_with_e19"]
    assert avg_struct["loo_r2"] > 0.74
    assert avg_scalar["loo_r2"] < -1.5
    assert avg_struct["loo_r2"] > avg_scalar["loo_r2"]

    # 3. Zero-false-kill promotion gate invariants & exact replay via evaluate_four_tier_screening_gate
    gate_audit = p2["multichannel_promotion_gate_e08_e22"]["primary_zero_false_kill_gate"]
    assert gate_audit["tp"] == 5
    assert gate_audit["fn_false_kills"] == 0
    assert gate_audit["tn"] >= 14
    assert gate_audit["balanced_accuracy"] >= 0.96
    promoted_winners = {
        d["id"] for d in gate_audit["decisions"] if d["is_true_winner"] and d["gate_decision"] == "PROMOTE"
    }
    assert promoted_winners == {"E08", "E09", "E10", "E17", "E22_S2"}

    # Replay all 20 E08-E22 audited gate candidates directly through evaluate_four_tier_screening_gate
    replay_inputs = [
        {"id": "E08", "regime": "UNSATURATED", "opkl_steps": 130, "kl_improves_all": True, "loops_ok": True},
        {"id": "E09", "regime": "UNSATURATED", "opkl_steps": 105, "kl_improves_all": True, "loops_ok": True},
        {"id": "E10", "regime": "UNSATURATED", "opkl_steps": 140, "kl_improves_all": True, "loops_ok": True},
        {"id": "E11", "regime": "SATURATED", "opkl_steps": 140, "kl_improves_all": True, "loops_ok": True},
        {"id": "E12", "regime": "SATURATED", "opkl_steps": 50, "kl_improves_all": True, "loops_ok": True},
        {"id": "E13", "regime": "SATURATED", "opkl_steps": 120, "matrix_win_rate": 1.0, "kl_improves_all": False, "loops_ok": True},
        {"id": "E14", "regime": "SATURATED", "opkl_steps": 120, "donor_count": 63, "matrix_win_rate": 1.0, "kl_improves_all": False, "loops_ok": True},
        {"id": "E15", "regime": "SATURATED", "opkl_steps": 96, "kl_improves_all": True, "loops_ok": True},
        {"id": "E16", "regime": "SATURATED", "opkl_steps": 0, "ffn_donors": 14, "donor_count": 45, "matrix_win_rate": 1.0, "kl_improves_all": False, "loops_ok": True},
        {"id": "E17", "regime": "SATURATED", "opkl_steps": 0, "ffn_donors": 0, "donor_count": 27, "matrix_win_rate": 0.9904, "kl_improves_all": True, "loops_ok": True},
        {"id": "E18b", "regime": "SATURATED", "opkl_steps": 0, "ffn_donors": 0, "donor_count": 27, "matrix_win_rate": 0.8561, "kl_improves_all": True, "loops_ok": True},
        {"id": "E18c", "regime": "SATURATED", "opkl_steps": 0, "ffn_donors": 0, "donor_count": 32, "matrix_win_rate": 0.9976, "kl_improves_all": True, "loops_ok": True},
        {"id": "E19", "regime": "SATURATED", "opkl_steps": 92, "donor_count": 16, "matrix_win_rate": 0.9167, "kl_improves_all": True, "loops_ok": False},
        {"id": "E20", "regime": "SATURATED", "opkl_steps": 120, "donor_count": 4, "matrix_win_rate": 1.0, "kl_improves_all": True, "loops_ok": True},
        {"id": "E21_S2_L23", "regime": "SATURATED", "opkl_steps": 0, "donor_count": 12, "matrix_win_rate": 1.0, "kl_improves_all": True, "ood_measured": True, "ood_nonreg": False, "loops_ok": False},
        {"id": "E21_S2_18SWA", "regime": "SATURATED", "opkl_steps": 0, "donor_count": 18, "matrix_win_rate": 1.0, "kl_improves_all": True, "ood_measured": True, "ood_nonreg": False, "loops_ok": False},
        {"id": "E21_C1", "regime": "SATURATED", "opkl_steps": 40, "donor_count": 18, "kl_improves_all": True, "ood_measured": True, "ood_nonreg": False, "loops_ok": False},
        {"id": "E21_C2", "regime": "SATURATED", "opkl_steps": 96, "donor_count": 18, "kl_improves_all": True, "ood_measured": True, "ood_nonreg": False, "loops_ok": True},
        {"id": "E22_S2", "regime": "SATURATED", "opkl_steps": 0, "donor_count": 0, "matrix_win_rate": 1.0, "kl_improves_all": True, "ood_measured": True, "ood_nonreg": True, "loops_ok": True},
        {"id": "E22_3A", "regime": "SATURATED", "opkl_steps": 96, "donor_count": 0, "kl_improves_all": True, "ood_measured": True, "ood_nonreg": False, "loops_ok": False},
    ]
    expected_by_id = {d["id"]: d["gate_decision"] for d in gate_audit["decisions"]}
    for cand in replay_inputs:
        out = evaluate_four_tier_screening_gate(cand)
        assert out["decision"] == expected_by_id[cand["id"]], f"Mismatch on {cand['id']}: {out}"

    # Replay strict zero-donor variant across all 20 candidates (15/15 losers killed, 0 false promotes)
    strict_audit = p2["multichannel_promotion_gate_e08_e22"]["strict_zero_donor_variant"]
    strict_expected = {d["id"]: d["gate_decision"] for d in strict_audit["decisions"]}
    assert strict_audit["fp"] == 0 and strict_audit["tn"] == 15
    for cand in replay_inputs:
        out_strict = evaluate_four_tier_screening_gate({**cand, "strict_zero_donor": True})
        assert out_strict["decision"] == strict_expected[cand["id"]], f"Strict mismatch on {cand['id']}: {out_strict}"

    # 4. Exact audited ledger totals and retrospective backtest savings bounds
    p3 = stats["part_3_dollar_forensics"]
    prim = p3["primary_18_ledgers_e18a_to_crown5"]
    comb = p3["combined_e11_to_crown5_totals"]
    assert prim["n_ledgers"] == 18
    assert math.isclose(prim["total_reconciled_usd"], 94.4047, abs_tol=1e-4)
    assert math.isclose(prim["total_effective_usd"], 99.3685, abs_tol=1e-4)
    assert comb["n_ledgers"] == 36
    assert comb["n_jobs"] == 115
    assert math.isclose(comb["total_reconciled_usd"], 145.2251, abs_tol=1e-4)
    assert math.isclose(comb["total_effective_usd"], 151.5211, abs_tol=1e-4)

    bt = p3["retrospective_gate_backtest"]
    assert bt["winners_protected_zero_false_kills"] == ["E08", "E09", "E10", "E17", "E22_S2"]
    s1_keep = bt["scope_1_primary_18_ledgers_e18a_to_crown5"]["mode_b_full_stage3_and_eval_keep_e20"]
    s1_strict = bt["scope_1_primary_18_ledgers_e18a_to_crown5"]["mode_b_full_stage3_and_eval_strict"]
    assert 38.4 <= s1_keep["pct_of_total_effective"] <= 38.5
    assert 47.4 <= s1_strict["pct_of_total_effective"] <= 47.55
    assert s1_keep["false_kills_among_winners"] == []
    assert s1_strict["false_kills_among_winners"] == []

    s2_keep = bt["scope_2_full_e11_to_e22_plus_crown5"]["mode_b_full_stage3_and_eval_keep_e20"]
    s2_strict = bt["scope_2_full_e11_to_e22_plus_crown5"]["mode_b_full_stage3_and_eval_strict"]
    assert 35.6 <= s2_keep["pct_of_total_effective"] <= 35.7
    assert 41.5 <= s2_strict["pct_of_total_effective"] <= 41.6
    assert s2_keep["false_kills_among_winners"] == []
    assert s2_strict["false_kills_among_winners"] == []
