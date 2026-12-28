"""Pillar XVIII Predictive Bridge, Identifiability Envelopes & 4-Tier Screening Gate.

Stdlib-only implementation of the formal theorems in
`formal/Pillar18_PredictiveBridge_SurrogateIdentifiability.lean` (`T18a`-`T18e`)
and the actionable zero-false-kill 4-Tier Screening Gate calibrated on the
audited `E01`-`E22` + `Crown 5-Suite` corpus (`$0.00` external dependencies).
"""

from __future__ import annotations

import math
from typing import Any


def margin_weighted_risk(steps: list[tuple[float, float]]) -> tuple[float, float, float]:
    """Compute unweighted KL mean, margin-weighted risk, and sandwich envelope ratio (`T18a`).

    Matches `formal/Pillar18_PredictiveBridge_SurrogateIdentifiability.lean` (`theorem18a_margin_weighted_risk_bridge`):
    each element of `steps` is `(d_t, m_t)` where `d_t >= 0` is per-step divergence
    and `m_t > 0` is the Top-2 logit decision margin at step `t`:
        `mean_unw = (1 / L) * sum(d_t)`
        `mw_risk  = sum(d_t / m_t^2)`

    Satisfies the exact algebraic sandwich inequality:
        `(L / m_max^2) * mean_unw <= mw_risk <= (L / m_min^2) * mean_unw`
    with exact envelope ratio `envelope_ratio = m_max^2 / m_min^2` (e.g., `100.0` for
    `m_min = 0.5, m_max = 5.0`).

    Returns:
        `(mean_unw, mw_risk, envelope_ratio)`
    """
    if not steps:
        raise ValueError("steps must be non-empty")

    total_d = 0.0
    mw_risk = 0.0
    m_min = math.inf
    m_max = -math.inf

    for d_t, m_t in steps:
        if not (math.isfinite(d_t) and math.isfinite(m_t)):
            raise ValueError("step values must be finite")
        if d_t < 0.0:
            raise ValueError(f"d_t must be non-negative, got {d_t}")
        if m_t <= 0.0:
            raise ValueError(f"margin m_t must be strictly positive, got {m_t}")
        total_d += d_t
        mw_risk += d_t / (m_t * m_t)
        if m_t < m_min:
            m_min = m_t
        if m_t > m_max:
            m_max = m_t

    mean_unw = total_d / float(len(steps))
    envelope_ratio = (m_max * m_max) / (m_min * m_min)
    return (mean_unw, mw_risk, envelope_ratio)


def trajectory_accuracy_drop(
    p_b: float,
    dp_flip: float,
    h_star: float,
    h_q: float,
    k_checks: int,
) -> dict[str, Any]:
    """Exact trajectory accuracy drop identity and universal K-step survival bounds (`T18a`).

    Models `K = k_checks` critical reasoning checkpoints with per-check exit/failure
    hazard `h_star` (reference) and `h_q` (quantized), conditional solve rate `p_b`
    (reference) and `p_q = p_b - dp_flip` (quantized):
        `acc_b = (1 - h_star)^K * p_b`
        `acc_q = (1 - h_q)^K * (p_b - dp_flip)`
        `exact_drop = acc_b - acc_q`
                    `= (1 - h_q)^K * dp_flip + ((1 - h_star)^K - (1 - h_q)^K) * p_b`

    By convexity of `f(h) = (1 - h)^K` on `[0, 1]`, for all `h_star, h_q in [0, 1]`:
        `K * (h_q - h_star) * (1 - h_q)^(K-1) <= (1 - h_star)^K - (1 - h_q)^K`
                                              `<= K * (h_q - h_star) * (1 - h_star)^(K-1)`.
    """
    if not isinstance(k_checks, int) or isinstance(k_checks, bool) or k_checks < 1:
        raise ValueError(f"k_checks must be an integer >= 1, got {k_checks!r}")
    for name, val in (("p_b", p_b), ("dp_flip", dp_flip), ("h_star", h_star), ("h_q", h_q)):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite, got {val}")
    if not (0.0 <= p_b <= 1.0):
        raise ValueError(f"p_b must be in [0, 1], got {p_b}")
    p_q = p_b - dp_flip
    if not (-1e-12 <= p_q <= 1.0 + 1e-12):
        raise ValueError(f"p_q = p_b - dp_flip must lie in [0, 1], got {p_q}")
    p_q = min(1.0, max(0.0, p_q))
    if not (0.0 <= h_star <= 1.0):
        raise ValueError(f"h_star must be in [0, 1], got {h_star}")
    if not (0.0 <= h_q <= 1.0):
        raise ValueError(f"h_q must be in [0, 1], got {h_q}")

    survival_b = (1.0 - h_star) ** k_checks
    survival_q = (1.0 - h_q) ** k_checks
    survival_drop = survival_b - survival_q

    acc_b = survival_b * p_b
    acc_q = survival_q * p_q
    exact_drop = acc_b - acc_q

    flip_component = survival_q * dp_flip
    hazard_component = survival_drop * p_b

    dh = h_q - h_star
    survival_drop_lower_bound = k_checks * dh * ((1.0 - h_q) ** (k_checks - 1))
    survival_drop_upper_bound = k_checks * dh * ((1.0 - h_star) ** (k_checks - 1))

    drop_lower_bound = flip_component + survival_drop_lower_bound * p_b
    drop_upper_bound = flip_component + survival_drop_upper_bound * p_b

    return {
        "p_b": p_b,
        "p_q": p_q,
        "dp_flip": dp_flip,
        "h_star": h_star,
        "h_q": h_q,
        "k_checks": k_checks,
        "survival_b": survival_b,
        "survival_q": survival_q,
        "survival_drop": survival_drop,
        "survival_drop_lower_bound": survival_drop_lower_bound,
        "survival_drop_upper_bound": survival_drop_upper_bound,
        "acc_b": acc_b,
        "acc_q": acc_q,
        "exact_drop": exact_drop,
        "flip_component": flip_component,
        "hazard_component": hazard_component,
        "drop_lower_bound": drop_lower_bound,
        "drop_upper_bound": drop_upper_bound,
    }


def goodhart_inversion_window(
    wc: float,
    woff: float,
    alpha: float,
    beta: float,
    delta_c: float,
) -> dict[str, Any]:
    """Exact multi-channel Goodhart proxy inversion cone & proportionality diagnostic (`T18b`).

    For true risk `R = wc * L_c + woff * L_off` and proxy `S = alpha * L_c + beta * L_off`,
    reducing calibrated-channel loss by `delta_c >= 0` while increasing off-support loss
    by `delta_off` causes simultaneous strict proxy improvement (`Delta S < 0`) and
    strict true-risk degradation (`Delta R > 0`) iff:
        `(wc / woff) * delta_c < delta_off < (alpha / beta) * delta_c`.

    Exact proportionality `alpha * woff == beta * wc` collapses both false-promote and
    false-kill cones identically to zero (`zero_inversion_guaranteed = True`).
    """
    for name, val in (
        ("wc", wc),
        ("woff", woff),
        ("alpha", alpha),
        ("beta", beta),
        ("delta_c", delta_c),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite, got {val}")
    if wc <= 0.0 or woff <= 0.0 or alpha <= 0.0 or beta <= 0.0:
        raise ValueError("weights wc, woff, alpha, beta must all be strictly positive")
    if delta_c < 0.0:
        raise ValueError(f"delta_c must be non-negative, got {delta_c}")

    ratio_true = wc / woff
    ratio_proxy = alpha / beta
    lower_bound = ratio_true * delta_c
    upper_bound = ratio_proxy * delta_c
    determinant = alpha * woff - beta * wc
    is_proportional = math.isclose(alpha * woff, beta * wc, rel_tol=1e-12, abs_tol=1e-15)

    inversion_cone_nonempty = (delta_c > 0.0) and (upper_bound > lower_bound) and (not is_proportional)
    cone_width = (upper_bound - lower_bound) if inversion_cone_nonempty else 0.0

    midpoint_delta_off: float | None = None
    midpoint_proxy_delta: float | None = None
    midpoint_true_risk_delta: float | None = None
    if inversion_cone_nonempty:
        midpoint_delta_off = 0.5 * (lower_bound + upper_bound)
        midpoint_proxy_delta = -alpha * delta_c + beta * midpoint_delta_off
        midpoint_true_risk_delta = -wc * delta_c + woff * midpoint_delta_off

    return {
        "wc": wc,
        "woff": woff,
        "alpha": alpha,
        "beta": beta,
        "delta_c": delta_c,
        "weight_ratio_true": ratio_true,
        "weight_ratio_proxy": ratio_proxy,
        "determinant": determinant,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "cone_width": cone_width,
        "is_proportional": is_proportional,
        "zero_inversion_guaranteed": is_proportional,
        "inversion_cone_nonempty": inversion_cone_nonempty,
        "midpoint_delta_off": midpoint_delta_off,
        "midpoint_proxy_delta": midpoint_proxy_delta,
        "midpoint_true_risk_delta": midpoint_true_risk_delta,
    }


def two_regime_phase_check(
    p0: float,
    p_bf16: float,
    delta_expected: float,
    eps_surr: float,
    sigma_b2: float,
    sigma_w2: float,
    n_prompts: int,
    k_samples: int,
    z: float = 1.96,
) -> dict[str, Any]:
    """Two-regime identifiability classifier, `N_crit`, Cantelli ceiling, and `1/rho^2` blowup (`T18c`).

    Classifies an evaluation regime into:
      - `MACRO_SEPARABLE`: achievable signal `delta_eff = min(delta_expected, headroom)`
        clears both surrogate residual (`delta_eff > eps_surr`) and finite-sample
        paired noise (`delta_eff >= z * se`, i.e., `n_prompts >= N_crit`).
      - `SUB_RESIDUAL_UNIDENTIFIABLE`: live evaluation is statistically powered
        (`delta_eff >= z * se`), but `delta_eff <= eps_surr` so scalar surrogates cannot
        separate models without live rollout / target evaluation.
      - `CEILING_NOISE_DOMINATED`: BF16 ceiling headroom or achievable signal is drowned
        by two-level paired evaluation noise (`delta_eff < z * se`, i.e., `n_prompts < N_crit`).
    """
    for name, val in (
        ("p0", p0),
        ("p_bf16", p_bf16),
        ("delta_expected", delta_expected),
        ("eps_surr", eps_surr),
        ("sigma_b2", sigma_b2),
        ("sigma_w2", sigma_w2),
        ("z", z),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite, got {val}")
    if not (0.0 <= p0 <= 1.0) or not (0.0 <= p_bf16 <= 1.0):
        raise ValueError("p0 and p_bf16 must lie in [0, 1]")
    if delta_expected < 0.0 or eps_surr < 0.0 or sigma_b2 < 0.0 or sigma_w2 < 0.0:
        raise ValueError("delta_expected, eps_surr, sigma_b2, sigma_w2 must be non-negative")
    if z <= 0.0:
        raise ValueError(f"z must be strictly positive, got {z}")
    if not isinstance(n_prompts, int) or isinstance(n_prompts, bool) or n_prompts < 1:
        raise ValueError(f"n_prompts must be an integer >= 1, got {n_prompts!r}")
    if not isinstance(k_samples, int) or isinstance(k_samples, bool) or k_samples < 1:
        raise ValueError(f"k_samples must be an integer >= 1, got {k_samples!r}")

    headroom = max(0.0, p_bf16 - p0)
    delta_eff = min(delta_expected, headroom)
    var_per_prompt = sigma_b2 + (sigma_w2 / float(k_samples))
    var_mean = var_per_prompt / float(n_prompts)
    se = math.sqrt(var_mean)
    z_se = z * se

    n_crit = (z * z * var_per_prompt) / (delta_eff * delta_eff) if delta_eff > 0.0 else math.inf
    n_crit_headroom = (z * z * var_per_prompt) / (headroom * headroom) if headroom > 0.0 else math.inf
    n_crit_uncapped = (
        (z * z * var_per_prompt) / (delta_expected * delta_expected)
        if delta_expected > 0.0
        else math.inf
    )

    denom = var_mean + delta_eff * delta_eff
    if denom > 0.0:
        cantelli_win_upper_bound = (delta_eff * delta_eff) / denom
        cantelli_fail_lower_bound = var_mean / denom
    else:
        cantelli_win_upper_bound = 0.0
        cantelli_fail_lower_bound = 1.0

    snr_sq = (delta_eff * delta_eff) / var_mean if var_mean > 0.0 else (math.inf if delta_eff > 0.0 else 0.0)
    rho = (delta_eff / delta_expected) if delta_expected > 0.0 else 0.0
    blowup_factor = (1.0 / (rho * rho)) if rho > 0.0 else math.inf

    if delta_eff <= 0.0 or delta_eff < z_se:
        regime = "CEILING_NOISE_DOMINATED"
    elif delta_eff <= eps_surr:
        regime = "SUB_RESIDUAL_UNIDENTIFIABLE"
    else:
        regime = "MACRO_SEPARABLE"

    return {
        "regime": regime,
        "headroom": headroom,
        "delta_expected": delta_expected,
        "delta_eff": delta_eff,
        "eps_surr": eps_surr,
        "var_per_prompt": var_per_prompt,
        "var_mean": var_mean,
        "se": se,
        "z_se": z_se,
        "snr": (delta_eff / se) if se > 0.0 else (math.inf if delta_eff > 0.0 else 0.0),
        "snr_sq": snr_sq,
        "n_crit": n_crit,
        "n_crit_headroom": n_crit_headroom,
        "n_crit_uncapped": n_crit_uncapped,
        "cantelli_win_upper_bound": cantelli_win_upper_bound,
        "cantelli_fail_lower_bound": cantelli_fail_lower_bound,
        "rho": rho,
        "blowup_factor": blowup_factor,
        "n_prompts": n_prompts,
        "k_samples": k_samples,
        "z": z,
    }


def verification_cascade_economics(
    pi: float,
    costs: tuple[float, float, float, float],
    recalls: tuple[float, float, float],
    fprs: tuple[float, float, float],
) -> dict[str, Any]:
    """Exact economics of a 4-tier verification cascade (`T18d`).

    Args:
        pi: Prior winner rate in `(0, 1)`.
        costs: `(c0, c1, c2, c3)` per-candidate tier costs (`c0, c1, c2 >= 0`, `c3 > 0`).
        recalls: `(r0, r1, r2)` winner pass rates across screening Tiers 0, 1, 2 in `[0, 1]`.
        fprs: `(f0, f1, f2)` loser pass rates (FPRs) across screening Tiers 0, 1, 2 in `[0, 1]`.

    Satisfies the exact Youden-J iff theorem (`T18d`):
        `cost_per_winner < c3 / pi`  <=>  `(1 - pi) * J_youden * c3 > overhead`
    and the Anti-Proxy Waste Theorem:
        `J_youden <= 0` => `anti_proxy_waste = True` and `leverage <= 1.0`.
    """
    if not math.isfinite(pi) or not (0.0 < pi < 1.0):
        raise ValueError(f"pi must lie in (0, 1), got {pi}")
    if len(costs) != 4 or len(recalls) != 3 or len(fprs) != 3:
        raise ValueError("expected costs len 4, recalls len 3, fprs len 3")

    c0, c1, c2, c3 = costs
    r0, r1, r2 = recalls
    f0, f1, f2 = fprs

    for val in (c0, c1, c2, c3, r0, r1, r2, f0, f1, f2):
        if not math.isfinite(val):
            raise ValueError("all numeric inputs must be finite")
    if c0 < 0.0 or c1 < 0.0 or c2 < 0.0 or c3 <= 0.0:
        raise ValueError("costs must satisfy c0, c1, c2 >= 0 and c3 > 0")
    if any(not (0.0 <= x <= 1.0) for x in (r0, r1, r2, f0, f1, f2)):
        raise ValueError("all recalls and fprs must lie in [0, 1]")

    r_tot = r0 * r1 * r2
    f_tot = f0 * f1 * f2
    j_youden = r_tot - f_tot

    q1 = pi * r0 + (1.0 - pi) * f0
    q2 = pi * (r0 * r1) + (1.0 - pi) * (f0 * f1)
    q3 = pi * r_tot + (1.0 - pi) * f_tot

    overhead = c0 + q1 * c1 + q2 * c2
    cascade_cost = overhead + q3 * c3
    naive_cost_per_winner = c3 / pi

    if r_tot > 0.0:
        cost_per_winner = cascade_cost / (pi * r_tot)
        savings_pct = 100.0 * (naive_cost_per_winner - cost_per_winner) / naive_cost_per_winner
        leverage = naive_cost_per_winner / cost_per_winner
    else:
        cost_per_winner = math.inf
        savings_pct = -math.inf
        leverage = 0.0

    youden_threshold = overhead / ((1.0 - pi) * c3)
    youden_margin = (1.0 - pi) * j_youden * c3 - overhead
    cascade_beats_naive = (r_tot > 0.0) and (youden_margin > 0.0)
    anti_proxy_waste = (j_youden <= 0.0) or (r_tot == 0.0)

    return {
        "pi": pi,
        "q1": q1,
        "q2": q2,
        "q3": q3,
        "R_tot": r_tot,
        "F_tot": f_tot,
        "J_youden": j_youden,
        "overhead": overhead,
        "cascade_cost": cascade_cost,
        "naive_cost_per_winner": naive_cost_per_winner,
        "cost_per_winner": cost_per_winner,
        "savings_pct": savings_pct,
        "raw_spend_savings_pct": 100.0 * (c3 - cascade_cost) / c3,
        "leverage": leverage,
        "youden_threshold": youden_threshold,
        "youden_margin": youden_margin,
        "cascade_beats_naive": cascade_beats_naive,
        "anti_proxy_waste": anti_proxy_waste,
    }


def _extract_nagi_pi_model(
    model: dict[str, Any],
    weights: tuple[float, float, float, float],
    default_id: str,
) -> tuple[str, float, float, tuple[float, float, float, float]]:
    model_id = str(model.get("id", default_id))
    base_acc = float(model.get("base_acc", 0.0))
    if not math.isfinite(base_acc):
        raise ValueError(f"{model_id}: base_acc must be finite")

    if "channels" in model:
        ch = model["channels"]
        if len(ch) != 4:
            raise ValueError(f"{model_id}: channels must have length 4")
        x = (float(ch[0]), float(ch[1]), float(ch[2]), float(ch[3]))
    elif "features" in model:
        ch = model["features"]
        if len(ch) != 4:
            raise ValueError(f"{model_id}: features must have length 4")
        x = (float(ch[0]), float(ch[1]), float(ch[2]), float(ch[3]))
    elif "d_mw" in model or "d_long" in model or "h_haz" in model or "phi_donor" in model:
        x = (
            float(model.get("d_mw", 0.0)),
            float(model.get("d_long", 0.0)),
            float(model.get("h_haz", 0.0)),
            float(model.get("phi_donor", 0.0)),
        )
    else:
        x = (
            float(model.get("kl_term", model.get("kl_signal", 0.0))),
            float(model.get("tail_term", model.get("tail_signal", 0.0))),
            float(model.get("struct_term", model.get("structural_signal", 0.0))),
            float(model.get("ood_term", model.get("ood_signal", 0.0))),
        )
    if any(not math.isfinite(v) for v in x):
        raise ValueError(f"{model_id}: all channel features must be finite")

    if "U" in model:
        u = float(model["U"])
    elif "u" in model:
        u = float(model["u"])
    elif "uncertainty" in model:
        u = float(model["uncertainty"])
    elif any(k in model for k in ("b_G", "bG", "b_Attr", "bAttr")):
        u = float(model.get("b_G", model.get("bG", 0.0))) + float(
            model.get("b_Attr", model.get("bAttr", 0.0))
        )
    else:
        u = (
            float(model.get("u_surr", 0.0))
            + float(model.get("u_horizon", 0.0))
            + float(model.get("u_eval", 0.0))
        )
    if not math.isfinite(u) or u < 0.0:
        raise ValueError(f"{model_id}: uncertainty envelope U must be finite and >= 0, got {u}")

    pi_score = base_acc + sum(w * xi for w, xi in zip(weights, x))
    return model_id, pi_score, u, x


def nagi_pi_compare(
    m1: dict[str, Any],
    m2: dict[str, Any],
    weights: tuple[float, float, float, float],
) -> dict[str, Any]:
    """Compare two candidates via `Nagi-PI` and combined identifiability envelope `U12 = U1 + U2` (`T18e`).

    Certifies `CERTIFIED_RANK` iff `|Nagi_PI(m1) - Nagi_PI(m2)| > U1 + U2`.
    Otherwise emits `UNIDENTIFIABLE_REQUIRES_LIVE_EVAL` together with a constructive
    admissible adversarial flip witness `(eta1, eta2)` satisfying `|eta1| <= U1`,
    `|eta2| <= U2` that ties or reverses the true ranking.
    """
    if len(weights) != 4 or any(not math.isfinite(w) for w in weights):
        raise ValueError("weights must be a 4-tuple of finite floats")

    id1, pi1, u1, x1 = _extract_nagi_pi_model(m1, weights, "m1")
    id2, pi2, u2, x2 = _extract_nagi_pi_model(m2, weights, "m2")

    u12 = u1 + u2
    delta_pi = pi1 - pi2
    abs_delta = abs(delta_pi)

    if abs_delta > u12:
        status = "CERTIFIED_RANK"
        certified_winner: str | None = id1 if delta_pi > 0.0 else id2
        certified_lower_risk: str | None = id2 if delta_pi > 0.0 else id1
        guaranteed_margin = abs_delta - u12
        adversarial_flip: dict[str, float] | None = None
    else:
        status = "UNIDENTIFIABLE_REQUIRES_LIVE_EVAL"
        certified_winner = None
        certified_lower_risk = None
        guaranteed_margin = 0.0
        if delta_pi >= 0.0:
            eta1, eta2 = -u1, u2
        else:
            eta1, eta2 = u1, -u2
        a1_adv = pi1 + eta1
        a2_adv = pi2 + eta2
        adversarial_flip = {
            "eta1": eta1,
            "eta2": eta2,
            "a1_adv": a1_adv,
            "a2_adv": a2_adv,
            "adv_diff_m1_minus_m2": a1_adv - a2_adv,
        }

    return {
        "m1_id": id1,
        "m2_id": id2,
        "pi1": pi1,
        "pi2": pi2,
        "delta_pi": delta_pi,
        "U1": u1,
        "U2": u2,
        "U12": u12,
        "channels_m1": x1,
        "channels_m2": x2,
        "status": status,
        "certified_winner": certified_winner,
        "certified_lower_risk": certified_lower_risk,
        "guaranteed_margin": guaranteed_margin,
        "adversarial_flip": adversarial_flip,
    }


def evaluate_four_tier_screening_gate(candidate: dict[str, Any]) -> dict[str, Any]:
    """Actionable 4-Tier Screening Gate (`Tier 0 $0 -> Tier 1 ~$0.05 -> Tier 2 $0.37-$0.80 -> Tier 3`).

    Implements the empirically verified, zero-false-kill promotion policy derived from
    `E01`-`E22` + `Crown 5-Suite`:
      - Regime Classification: `UNSATURATED` (`baseline_plain_kl > 0.10` or
        `baseline_val128_kl_overall > 0.085`) vs `SATURATED`.
      - Tier 0 (`$0.00` Structural/GGUF Audit): silent fallback check (`<= 5%`),
        `file_type` validity, exact byte budget, zero-leak verification, native
        `chat_template.jinja` delimiter alignment, zero FFN donors on saturated
        substrates, optional `strict_zero_donor` (`donor_count == 0`) & `forbid_nope_donors`,
        and deployed-oracle matrix win rate `>= 0.95`.
      - Tier 1 (`~$0.05` Multi-Channel `--jinja` KL + Margin + `beta_top10`): Step-0
        logit parity (`max_lp_diff <= 0.05`, `top1_match`), multi-channel KL improvement
        without FineWeb/Harmony regression, margin non-regression, and `beta_top10`
        contraction floor (`beta_top10_delta >= -0.010`).
      - Tier 2 (`$0.37-$0.80` lean / `$1.10-$1.32` full Zero-Leak OOD & Stress Rollout):
        Mandatory for saturated-regime OPKL/gradient candidates (`opkl_steps > 0`);
        whenever measured on any candidate, requires OOD non-regression (`ood_nonreg`)
        and loop safety (`loops_ok`).
      - Tier 3: Promoted to full Gold `n=3/n=5` & External (`Crown 5-Suite`) evaluation.
    """
    raw_regime = candidate.get("regime")
    if raw_regime is not None:
        norm = str(raw_regime).strip().upper()
        if norm not in ("UNSATURATED", "SATURATED"):
            raise ValueError(f"regime must be UNSATURATED or SATURATED, got {raw_regime!r}")
        regime = norm
    elif candidate.get("baseline_plain_kl") is not None:
        regime = "UNSATURATED" if float(candidate["baseline_plain_kl"]) > 0.10 else "SATURATED"
    elif candidate.get("baseline_val128_kl_overall") is not None:
        regime = (
            "UNSATURATED"
            if float(candidate["baseline_val128_kl_overall"]) > 0.085
            else "SATURATED"
        )
    else:
        regime = "SATURATED"

    opkl_steps = int(candidate.get("opkl_steps", 0))
    ffn_donors = int(candidate.get("ffn_donors", 0))
    donor_count = candidate.get("donor_count")
    nope_donors = int(candidate.get("nope_donors", 0))
    strict_zero_donor = bool(candidate.get("strict_zero_donor", False))
    forbid_nope_donors = bool(candidate.get("forbid_nope_donors", False))
    forbid_opkl = bool(candidate.get("forbid_opkl", False))
    require_tier2_on_saturated = bool(candidate.get("require_tier2_on_saturated", False))
    require_complete_telemetry = bool(candidate.get("require_complete_telemetry", False))
    matrix_win_rate = candidate.get("matrix_win_rate")

    tier0_reasons: list[str] = []
    tier1_reasons: list[str] = []
    tier2_reasons: list[str] = []

    # ---- Tier 0: Structural & GGUF Audit ($0.00) ----
    if require_complete_telemetry:
        for req_t0 in ("file_type_valid", "zero_leak_verified", "native_template_delimiters_verified"):
            if candidate.get(req_t0) is not True:
                tier0_reasons.append(f"missing_or_unverified_{req_t0}")
        for req_t0_num in ("silent_fallback_pct", "size_bytes", "matrix_win_rate", "donor_count"):
            if candidate.get(req_t0_num) is None:
                tier0_reasons.append(f"missing_{req_t0_num}")
        if candidate.get("step0_top1_match_ok") is not True:
            tier1_reasons.append("missing_or_unverified_step0_top1_match_ok")
        if candidate.get("kl_improves_all") is not True:
            tier1_reasons.append("missing_or_unverified_kl_improves_all")
        for req_t1_num in ("max_lp_diff", "beta_top10_delta", "fw_max"):
            if candidate.get(req_t1_num) is None:
                tier1_reasons.append(f"missing_{req_t1_num}")
    if forbid_opkl and opkl_steps > 0:
        tier0_reasons.append(f"opkl_steps={opkl_steps}>0_forbidden")
    silent_fallback_pct = candidate.get("silent_fallback_pct")
    if silent_fallback_pct is not None and float(silent_fallback_pct) > 5.0:
        tier0_reasons.append(f"silent_iq4_nl_fallback={float(silent_fallback_pct):.1f}pct>5pct")
    if candidate.get("file_type_valid") is False:
        tier0_reasons.append("invalid_gguf_file_type")
    if (
        candidate.get("size_bytes") is not None
        and candidate.get("max_size_bytes") is not None
        and int(candidate["size_bytes"]) > int(candidate["max_size_bytes"])
    ):
        tier0_reasons.append("exceeds_byte_budget")
    if candidate.get("zero_leak_verified") is False:
        tier0_reasons.append("calibration_eval_contamination")
    if candidate.get("native_template_delimiters_verified") is False:
        tier0_reasons.append("native_template_delimiters_unverified")

    if regime == "SATURATED":
        if ffn_donors > 0:
            tier0_reasons.append(f"ffn_donors={ffn_donors}>0")
        if strict_zero_donor and (donor_count is None or int(donor_count) > 0):
            tier0_reasons.append(f"donor_count={donor_count}>0")
        if forbid_nope_donors and nope_donors > 0:
            tier0_reasons.append(f"nope_donors={nope_donors}>0")
        if matrix_win_rate is not None and float(matrix_win_rate) < 0.95:
            tier0_reasons.append(f"guard_fragmentation_win_rate={float(matrix_win_rate):.4f}<0.95")

    tier0_pass = len(tier0_reasons) == 0

    # ---- Tier 1: Multi-Channel --jinja KL + Margin + beta_top10 (~$0.05) ----
    if candidate.get("step0_top1_match_ok") is False:
        tier1_reasons.append("step0_top1_parity_failed")
    max_lp_diff = candidate.get("max_lp_diff")
    if max_lp_diff is not None and float(max_lp_diff) > 0.05:
        tier1_reasons.append(f"step0_max_lp_diff={float(max_lp_diff):.4f}>0.05")

    kl_improves_all = candidate.get("kl_improves_all")
    if kl_improves_all is False:
        tier1_reasons.append("kl_not_improved_all_channels")
    if candidate.get("fineweb_kl_regressed") is True:
        tier1_reasons.append("fineweb_kl_regressed")
    if candidate.get("harmony_kl_regressed") is True:
        tier1_reasons.append("harmony_jinja_kl_regressed")
    if candidate.get("margin_regressed") is True:
        tier1_reasons.append("top2_margin_regressed")

    fw_max = candidate.get("fw_max")
    max_fw_max = candidate.get("max_fw_max")
    if fw_max is not None and max_fw_max is not None and float(fw_max) > float(max_fw_max):
        tier1_reasons.append(f"fw_max_spike_regressed={float(fw_max):.4f}>{float(max_fw_max):.4f}")

    beta_delta = candidate.get("beta_top10_delta")
    if beta_delta is not None and float(beta_delta) < -0.010:
        tier1_reasons.append(f"beta_top10_contraction={float(beta_delta):.4f}<-0.010")
    elif (
        candidate.get("beta_top10_min") is not None
        and candidate.get("baseline_beta_top10_min") is not None
    ):
        delta_min = float(candidate["beta_top10_min"]) - float(candidate["baseline_beta_top10_min"])
        if delta_min < -0.010:
            tier1_reasons.append(f"beta_top10_min_contraction={delta_min:.4f}<-0.010")

    tier1_pass = len(tier1_reasons) == 0

    # ---- Tier 2: Zero-Leak OOD & Stress Rollout ($0.37-$0.80 lean / ~$1.15 full) ----
    ood_measured = bool(candidate.get("ood_measured", False))
    if (
        not ood_measured
        and candidate.get("ood_128_acc") is not None
        and candidate.get("baseline_ood_128_acc") is not None
    ):
        ood_measured = True

    ood_nonreg = candidate.get("ood_nonreg")
    if ood_nonreg is None and ood_measured:
        if (
            candidate.get("ood_128_acc") is not None
            and candidate.get("baseline_ood_128_acc") is not None
        ):
            ood_nonreg = float(candidate["ood_128_acc"]) >= float(
                candidate["baseline_ood_128_acc"]
            )
        else:
            ood_nonreg = False

    loops_ok = candidate.get("loops_ok")
    if loops_ok is None:
        if (
            candidate.get("ood_loops") is not None
            and candidate.get("baseline_ood_loops") is not None
        ):
            loops_ok = int(candidate["ood_loops"]) <= int(candidate["baseline_ood_loops"])
        else:
            loops_ok = True

    if candidate.get("canary_runaways_ok") is False:
        tier2_reasons.append("canary_runaway_loops_detected")
    if candidate.get("censored") is True or (
        candidate.get("n_completed") is not None
        and candidate.get("n_expected") is not None
        and int(candidate["n_completed"]) < int(candidate["n_expected"])
    ):
        tier2_reasons.append("censored_eval_completions_law18")

    if regime == "UNSATURATED":
        if not loops_ok:
            tier2_reasons.append("loop_regression")
        if ood_measured and not ood_nonreg:
            tier2_reasons.append("ood_gate_regressed")
    else:
        if opkl_steps > 0:
            if not ood_measured:
                tier2_reasons.append("saturated_opkl_without_ood_win")
            elif (not ood_nonreg) or (not loops_ok):
                tier2_reasons.append("ood_gate_regressed")
        else:
            if ood_measured:
                if (not ood_nonreg) or (not loops_ok):
                    tier2_reasons.append("ood_gate_or_loops_regressed")
            elif require_tier2_on_saturated:
                tier2_reasons.append("tier2_ood_required_on_saturated")

    tier2_pass = len(tier2_reasons) == 0

    all_reasons = tier0_reasons + tier1_reasons + tier2_reasons
    if not tier0_pass:
        killed_at_tier: int | None = 0
        decision = "KILL"
        est_cost = 0.0
    elif not tier1_pass:
        killed_at_tier = 1
        decision = "KILL"
        est_cost = 0.05
    elif not tier2_pass:
        killed_at_tier = 2
        decision = "KILL"
        est_cost = 0.05 + (0.55 if ood_measured else 0.0)
    else:
        killed_at_tier = None
        decision = "PROMOTE"
        est_cost = 0.05 + (0.55 if ood_measured else 0.0)

    return {
        "candidate_id": candidate.get("id", "unknown"),
        "decision": decision,
        "regime": regime,
        "killed_at_tier": killed_at_tier,
        "next_tier": "TIER_3_GOLD_EXTERNAL_EVAL" if decision == "PROMOTE" else "STOP_DO_NOT_EVAL",
        "reasons": all_reasons,
        "estimated_screening_cost_usd": round(est_cost, 4),
        "tier_results": {
            "tier_0_structural_gguf": {"passed": tier0_pass, "cost_usd": 0.0, "reasons": tier0_reasons},
            "tier_1_multichannel_jinja_kl": {
                "passed": tier1_pass,
                "cost_usd": 0.05,
                "reasons": tier1_reasons,
            },
            "tier_2_ood_stress_rollout": {
                "passed": tier2_pass,
                "executed": ood_measured,
                "cost_usd": 0.55 if ood_measured else 0.0,
                "reasons": tier2_reasons,
            },
            "tier_3_gold_external_eval": {
                "cleared": decision == "PROMOTE",
            },
        },
    }
