"""Deterministic verification tests for Pillar XIX & Single-Shot Nagi-v3 Master Plan.

Stdlib + `src/predictive_bridge.py` only ($0.00 cloud spend, 100% reproducible).
Verifies:
  - T19a: Monomial commutant iff, exact orthogonal leakage `c*s*(g2-g1)`, superblock
    pairing contraction, Wreath-Monomial GQA V<->O exact invariance through `attn_gate`,
    and `H_4 / 2` Parseval isometry + 2x crest-factor contraction.
  - T19b: Row-wise scalar `G` null effect, `H_mw` zero-inversion alignment, and
    adjoint `G` AM-GM strict gain `(sqrt(g1) - sqrt(g2))^2 * sqrt(e1 * e2)`.
  - T19c: EIV-free `D_bias` split and `D=5`-domain `alpha_ell^Pareto` simultaneous
    improvement vs undamped overshoot vs zero-collapse on any misaligned domain.
  - T19d: 5-domain trace-norm invariance, `1/pi_min` worst-case risk bound, and
    zero-weight nullspace blindness.
  - T19e: Full-coverage Schur-CDQ gain (`6.3% -> 100%`), irreducible Shannon floor,
    and exact dyadic `2^{-k}` near-lossless ladder (`3.095 -> 4.595 bpw`).
  - Sec 1.2 `two_regime_phase_check()` power audit + fail-closed 4-tier gate wiring.
  - Exact `731`-tensor byte-sum (`33,972,224 B`), `E22-S2` `69.6%` / `93.7%` coverage,
    and verified BF16 headroom ratios.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predictive_bridge import (  # noqa: E402
    evaluate_four_tier_screening_gate,
    goodhart_inversion_window,
    margin_weighted_risk,
    two_regime_phase_check,
)


def _mat2_mul(a: tuple[tuple[float, float], tuple[float, float]], b: tuple[tuple[float, float], tuple[float, float]]) -> tuple[tuple[float, float], tuple[float, float]]:
    return (
        (a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]),
        (a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]),
    )


def _mat2_inv(a: tuple[tuple[float, float], tuple[float, float]]) -> tuple[tuple[float, float], tuple[float, float]]:
    det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    assert abs(det) > 1e-12
    return ((a[1][1] / det, -a[0][1] / det), (-a[1][0] / det, a[0][0] / det))


def _quad_form(v: tuple[float, ...], h: list[list[float]]) -> float:
    return sum(v[i] * h[i][j] * v[j] for i in range(len(v)) for j in range(len(v)))


# ---------------------------------------------------------------------------
# Pillar XIX :: T19a — Wreath-Monomial Commutant, Leakage, Pairing & H_4/2
# ---------------------------------------------------------------------------


def test_t19a_monomial_commutant_iff_and_orthogonal_leakage() -> None:
    g1, g2 = 0.25, 0.90
    d_mat = ((g1, 0.0), (0.0, g2))

    # Any 2x2 monomial matrix (diagonal or anti-diagonal) conjugates D to diagonal
    monomial_cases = [
        ((1.5, 0.0), (0.0, -0.8)),
        ((0.0, 2.0), (-0.5, 0.0)),
    ]
    for m in monomial_cases:
        conj = _mat2_mul(_mat2_mul(m, d_mat), _mat2_inv(m))
        assert math.isclose(conj[0][1], 0.0, abs_tol=1e-12)
        assert math.isclose(conj[1][0], 0.0, abs_tol=1e-12)

    # Exact orthogonal leakage formula: R(theta) D R(theta)^T has off-diag +-c*s*(g2 - g1)
    for theta in (0.0, math.pi / 6.0, math.pi / 4.0, math.pi / 3.0, math.pi / 2.0):
        c, s = math.cos(theta), math.sin(theta)
        r = ((c, -s), (s, c))
        r_t = ((c, s), (-s, c))
        conj = _mat2_mul(_mat2_mul(r, d_mat), r_t)
        expected_off = -c * s * (g2 - g1)  # == c * s * (g1 - g2)
        assert math.isclose(conj[0][1], expected_off, abs_tol=1e-12)
        assert math.isclose(conj[1][0], expected_off, abs_tol=1e-12)
        frob_off_sq = conj[0][1] ** 2 + conj[1][0] ** 2
        assert math.isclose(frob_off_sq, 2.0 * (c * s * (g2 - g1)) ** 2, abs_tol=1e-12)
        is_monomial = math.isclose(c * s, 0.0, abs_tol=1e-12)
        assert is_monomial == math.isclose(frob_off_sq, 0.0, abs_tol=1e-12)


def test_t19a_wreath_monomial_gqa_exact_forward_invariance_through_attn_gate() -> None:
    # Real GQA block with T=3 tokens, 1 KV head (d=4) broadcast to G=2 Q-heads with DISTINCT
    # per-head attention matrices A_h = softmax(q_h k^T / sqrt(d)), shared q_norm [d], and attn_gate!
    d, g_heads, t_len = 4, 2, 3
    q_norm_w = [1.1, 0.9, 1.3, 0.8]  # head-shared RMSNorm weight [d] (exact Muse-Glimmer geometry)
    # Per-Q-head pre-norm queries q_raw[h][t][j], shared keys k[t][j], values v[t][j]
    q_raw = [
        [[0.4, -0.7, 0.9, 0.2], [-0.3, 0.8, 0.1, -0.5], [0.6, 0.2, -0.4, 0.7]],
        [[-0.8, 0.3, 0.5, -0.6], [0.9, -0.2, 0.7, 0.4], [-0.1, 0.6, 0.3, -0.9]],
    ]
    k_seq = [[0.5, 0.2, -0.3, 0.8], [-0.4, 0.7, 0.6, 0.1], [0.2, -0.5, 0.9, -0.2]]
    v_seq = [[0.7, -1.2, 0.3, 1.8], [-0.5, 0.9, -0.8, 0.4], [1.1, 0.2, 0.6, -0.7]]
    # Distinct per-Q-head gate values per token and output projection rows (output dim = 2)
    gates = [
        [[0.2, 0.85, 0.4, 0.95], [0.5, 0.3, 0.7, 0.6], [0.8, 0.25, 0.55, 0.9]],
        [[0.9, 0.15, 0.75, 0.3], [0.35, 0.8, 0.2, 0.65], [0.45, 0.7, 0.9, 0.1]],
    ]
    w_o = [
        [[0.5, -0.3, 0.8, 0.2], [-0.4, 0.6, 0.1, -0.9]],
        [[-0.2, 0.9, -0.5, 0.4], [0.7, -0.1, 0.3, 0.6]],
    ]

    def rms_norm(vec: list[float], w: list[float]) -> list[float]:
        inv_rms = 1.0 / math.sqrt(sum(x * x for x in vec) / len(vec) + 1e-5)
        return [x * inv_rms * wi for x, wi in zip(vec, w)]

    def forward(
        q_in: list[list[list[float]]],
        v_in: list[list[float]],
        g_in: list[list[list[float]]],
        o_in: list[list[list[float]]],
    ) -> list[list[float]]:
        out_seq = [[0.0, 0.0] for _ in range(t_len)]
        for h in range(g_heads):
            qn = [rms_norm(q_in[h][t], q_norm_w) for t in range(t_len)]
            for t in range(t_len):
                scores = [sum(qn[t][j] * k_seq[s][j] for j in range(d)) / math.sqrt(d) for s in range(t_len)]
                m = max(scores)
                exps = [math.exp(sc - m) for sc in scores]
                probs = [e / sum(exps) for e in exps]
                ctx = [sum(probs[s] * v_in[s][j] for s in range(t_len)) for j in range(d)]
                gated = [ctx[j] * g_in[h][t][j] for j in range(d)]
                for out_idx in range(2):
                    out_seq[t][out_idx] += sum(o_in[out_idx][h][j] * gated[j] for j in range(d))
        return out_seq

    base_out = forward(q_raw, v_seq, gates, w_o)

    # Element of Wreath-Monomial (D_4 ⋊ S_4) x S_2:
    # (D_4 ⋊ S_4) acts on (V, gate, O); S_2 Q-head perm acts jointly on (Q, gate, O)!
    pi_c = [2, 0, 3, 1]
    scales = [1.25, 0.8, 1.15, 0.9]
    pi_h = [1, 0]

    q_t = [q_raw[pi_h[h]] for h in range(g_heads)]  # MUST co-permute W_Q head blocks!
    v_t = [[scales[j] * v_seq[t][pi_c[j]] for j in range(d)] for t in range(t_len)]
    gates_t = [[[gates[pi_h[h]][t][pi_c[j]] for j in range(d)] for t in range(t_len)] for h in range(g_heads)]
    w_o_t = [
        [[w_o[out_idx][pi_h[h]][pi_c[j]] / scales[j] for j in range(d)] for h in range(g_heads)]
        for out_idx in range(2)
    ]

    trans_out = forward(q_t, v_t, gates_t, w_o_t)
    for t in range(t_len):
        for b, tr in zip(base_out[t], trans_out[t]):
            assert math.isclose(b, tr, rel_tol=1e-12, abs_tol=1e-12)

    # Negative check (P0-1): omitting W_Q head-block permutation breaks GQA forward parity!
    broken_out = forward(q_raw, v_t, gates_t, w_o_t)
    max_broken_err = max(abs(base_out[t][o] - broken_out[t][o]) for t in range(t_len) for o in range(2))
    assert max_broken_err > 1e-2


def test_t19a_superblock_pairing_contraction_and_h4_parseval_crest() -> None:
    # Exact 2-superblock pairing contraction for sorted magnitudes 0 <= a <= b < c <= d
    a, b, c, d = 0.10, 0.25, 0.80, 1.40
    mixed_cost = max(a, d) ** 2 + max(b, c) ** 2
    grouped_cost = max(a, b) ** 2 + max(c, d) ** 2
    assert math.isclose(mixed_cost - grouped_cost, c * c - b * b, rel_tol=1e-12)
    assert grouped_cost < mixed_cost

    # Exact H_4 / 2 orthogonal transform: Parseval isometry & exact 2x crest contraction
    h4 = (
        (0.5, 0.5, 0.5, 0.5),
        (0.5, -0.5, 0.5, -0.5),
        (0.5, 0.5, -0.5, -0.5),
        (0.5, -0.5, -0.5, 0.5),
    )

    def apply_h4(x: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        return tuple(sum(row[j] * x[j] for j in range(4)) for row in h4)  # type: ignore[return-value]

    for vec in ((3.2, -1.1, 0.4, 2.5), (4.0, 0.0, 0.0, 0.0), (-0.7, 0.7, -0.7, 0.7)):
        y = apply_h4(vec)
        assert math.isclose(sum(v * v for v in y), sum(v * v for v in vec), rel_tol=1e-12)

    spike = (4.0, 0.0, 0.0, 0.0)
    spread = apply_h4(spike)
    assert math.isclose(max(abs(v) for v in spread), 0.5 * max(abs(v) for v in spike), rel_tol=1e-12)
    assert math.isclose(max(abs(v) for v in spread) ** 2, 0.25 * max(abs(v) for v in spike) ** 2, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# Pillar XIX :: T19b — Row-Wise G Null-Effect, H_mw Alignment & Adjoint AM-GM
# ---------------------------------------------------------------------------


def test_t19b_rowwise_g_null_effect_hmw_alignment_and_adjoint_amgm_gain() -> None:
    # 1. Row-wise positive scalar g_i leaves discrete codebook argmin strictly invariant
    w_true = (0.37, -0.82)
    h_x = [[2.0, 0.6], [0.6, 1.5]]
    codebook = [(0.0, -1.0), (0.5, -1.0), (0.5, -0.5), (0.25, -0.75), (0.4, -0.85)]

    def best_code(g_scalar: float) -> tuple[float, float]:
        return min(
            codebook,
            key=lambda q: g_scalar * _quad_form((q[0] - w_true[0], q[1] - w_true[1]), h_x),
        )

    base_best = best_code(1.0)
    for g_val in (0.01, 0.5, 3.7, 100.0):
        assert best_code(g_val) == base_best

    # 2. H_mw alignment collapses Goodhart inversion cone identically to 0 (vs unweighted inversion)
    steps_a = [(0.10, 5.0), (0.50, 0.5)]
    steps_b = [(1.10, 5.0), (0.00, 0.5)]
    unw_a, mw_a, _ = margin_weighted_risk(steps_a)
    unw_b, mw_b, _ = margin_weighted_risk(steps_b)
    assert unw_a < unw_b and mw_b < mw_a  # unweighted proxy inverted

    unaligned = goodhart_inversion_window(wc=1.0 / 25.0, woff=1.0 / 0.25, alpha=1.0, beta=1.0, delta_c=0.10)
    assert unaligned["inversion_cone_nonempty"] is True
    assert unaligned["zero_inversion_guaranteed"] is False

    aligned = goodhart_inversion_window(
        wc=1.0 / 25.0, woff=1.0 / 0.25, alpha=2.0 / 25.0, beta=2.0 / 0.25, delta_c=0.10
    )
    assert aligned["zero_inversion_guaranteed"] is True
    assert aligned["cone_width"] == 0.0

    # 3. Adjoint G AM-GM strict gain: R_myop - R_adj == (sqrt(g1) - sqrt(g2))^2 * sqrt(e1 * e2)
    e1, e2 = 0.04, 0.09
    g1, g2 = 1.0, 9.0
    s_myop_sq = math.sqrt(e2 / e1)
    s_adj_sq = math.sqrt((g2 * e2) / (g1 * e1))
    r_myop = g1 * e1 * s_myop_sq + g2 * e2 / s_myop_sq
    r_adj = g1 * e1 * s_adj_sq + g2 * e2 / s_adj_sq
    expected_gain = (math.sqrt(g1) - math.sqrt(g2)) ** 2 * math.sqrt(e1 * e2)
    assert math.isclose(r_myop - r_adj, expected_gain, rel_tol=1e-12)
    assert r_adj < r_myop

    # Equal adjoint gains collapse advantage to 0
    g_eq = 4.0
    r_myop_eq = g_eq * e1 * s_myop_sq + g_eq * e2 / s_myop_sq
    r_adj_eq = 2.0 * math.sqrt(g_eq * g_eq * e1 * e2)
    assert math.isclose(r_myop_eq - r_adj_eq, 0.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# Pillar XIX :: T19c — EIV-Free D_bias Split & 5-Domain alpha_ell^Pareto
# ---------------------------------------------------------------------------


def test_t19c_eiv_free_dbias_split_and_five_domain_pareto_alpha() -> None:
    # 1. Exact EIV-free split: orthogonal EIV noise adds pure +alpha^2 * q_eiv without shifting b_d
    # Let x_bf = (1, 0), dx_sys = (0.4, 0), eps_eiv = (0, 0.5) (orthogonal to x_bf & dx_sys)
    w, dw_bias = 1.0, 0.5
    q_sys = (dw_bias * 1.0) ** 2
    q_eiv = (dw_bias * 0.5) ** 2
    b_sys = (w * 0.4) * (dw_bias * 1.0)
    for alpha in (0.2, 0.5, 1.0):
        # Total squared output error change on x_q = x_bf + eps_eiv vs target w*(x_bf + dx_sys)
        dl_total = alpha * alpha * (q_sys + q_eiv) - 2.0 * alpha * b_sys
        dl_clean = alpha * alpha * q_sys - 2.0 * alpha * b_sys
        assert math.isclose(dl_total - dl_clean, alpha * alpha * q_eiv, rel_tol=1e-12)
        assert dl_total > dl_clean

    # 2. D=5-domain alpha_ell^Pareto guarantees simultaneous improvement vs undamped alpha=1 overshoot
    # 5 domains: FineWeb, Math, Code, STEM, IFEval-Format (FineWeb has smaller b/q = 0.35 -> 2b/q = 0.70 < 1!)
    domains = [
        ("fineweb", 0.35, 1.00),
        ("math", 0.90, 1.00),
        ("code", 0.80, 1.00),
        ("stem", 0.70, 1.00),
        ("ifeval", 0.55, 1.00),
    ]

    def delta_loss(alpha: float, b: float, q: float) -> float:
        return alpha * alpha * q - 2.0 * alpha * b

    def alpha_pareto(doms: list[tuple[str, float, float]]) -> float:
        if any(b <= 0.0 for _, b, _ in doms):
            return 0.0
        return min(1.0, min(b / q for _, b, q in doms))

    a_star = alpha_pareto(domains)
    assert math.isclose(a_star, 0.35, rel_tol=1e-12)
    assert all(delta_loss(a_star, b, q) < 0.0 for _, b, q in domains)
    # Undamped alpha=1.0 overshoots and degrades FineWeb (0.35*2 = 0.70 < 1.0 => +0.30 > 0)
    assert delta_loss(1.0, domains[0][1], domains[0][2]) > 0.0

    # 3. Zero-collapse when ANY domain is misaligned (b_d <= 0)
    misaligned = domains[:-1] + [("ifeval", -0.10, 1.00)]
    assert alpha_pareto(misaligned) == 0.0
    for alpha in (0.05, 0.25, 0.50, 1.0):
        assert delta_loss(alpha, misaligned[-1][1], misaligned[-1][2]) > 0.0


# ---------------------------------------------------------------------------
# Pillar XIX :: T19d — 5-Domain Trace-Norm Minimax Mixing & Zero-Weight Blindness
# ---------------------------------------------------------------------------


def test_t19d_trace_norm_invariance_pimin_bound_and_zero_weight_blindness() -> None:
    pis = (0.30, 0.25, 0.20, 0.15, 0.10)
    assert math.isclose(sum(pis), 1.0, rel_tol=1e-12)
    pi_min = min(pis)
    assert math.isclose(pi_min, 0.10, rel_tol=1e-12)

    # 5 PSD 3x3 domain Hessians with wildly different raw scales
    raw_hs = [
        [[100.0, 20.0, 0.0], [20.0, 40.0, 0.0], [0.0, 0.0, 10.0]],
        [[4.0, 0.0, 1.0], [0.0, 9.0, 0.0], [1.0, 0.0, 2.0]],
        [[25.0, -5.0, 0.0], [-5.0, 25.0, 0.0], [0.0, 0.0, 5.0]],
        [[1.0, 0.2, 0.1], [0.2, 3.0, 0.0], [0.1, 0.0, 2.0]],
        [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 1.8]],
    ]

    def normalize(h: list[list[float]]) -> list[list[float]]:
        tr = sum(h[i][i] for i in range(len(h)))
        return [[v / tr for v in row] for row in h]

    def mix(hs: list[list[list[float]]], weights: tuple[float, ...]) -> list[list[float]]:
        n = len(hs[0])
        out = [[0.0] * n for _ in range(n)]
        for w, h in zip(weights, hs):
            hn = normalize(h)
            for i in range(n):
                for j in range(n):
                    out[i][j] += w * hn[i][j]
        return out

    h_mix = mix(raw_hs, pis)
    assert math.isclose(sum(h_mix[i][i] for i in range(3)), 1.0, rel_tol=1e-12)

    # Trace-norm invariance under arbitrary positive per-domain rescaling
    scale_factors = (7.3, 0.002, 412.0, 0.5, 99.9)
    rescaled_hs = [[[c * v for v in row] for row in h] for c, h in zip(scale_factors, raw_hs)]
    h_mix_rescaled = mix(rescaled_hs, pis)
    for i in range(3):
        for j in range(3):
            assert math.isclose(h_mix[i][j], h_mix_rescaled[i][j], rel_tol=1e-12)

    # Worst-case per-domain bound <= (1 / pi_min) * mixture risk
    norm_hs = [normalize(h) for h in raw_hs]
    for dw in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.6, -0.8, 1.2)):
        mix_risk = _quad_form(dw, h_mix)
        for d_idx, nh in enumerate(norm_hs):
            dom_risk = _quad_form(dw, nh)
            assert dom_risk <= (1.0 / pis[d_idx]) * mix_risk + 1e-12
            assert dom_risk <= (1.0 / pi_min) * mix_risk + 1e-12

    # Zero-weight blindness: domain 5 supported exclusively along e_2 while domains 1..4 lie in span(e_0, e_1)
    blind_hs = [
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]],
        [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    ]
    h_blind = mix(blind_hs, (0.35, 0.25, 0.25, 0.15, 0.0))
    dw_null = (0.0, 0.0, 10.0)
    assert _quad_form(dw_null, h_blind) == 0.0
    assert _quad_form(dw_null, normalize(blind_hs[4])) == 100.0


# ---------------------------------------------------------------------------
# Pillar XIX :: T19e — Coverage Gain (6.3% -> 100%), Shannon Floor & 2^{-k} Ladder
# ---------------------------------------------------------------------------


def test_t19e_coverage_gain_shannon_floor_and_dyadic_near_lossless_ladder() -> None:
    # Exact CDQ-attempted coverage fraction f0 = 1,683,488,768 / 26,508,558,336 = 0.06350737
    f0 = 1_683_488_768 / 26_508_558_336
    gamma = 0.35
    d_floor = 0.068
    d_untouched = 0.025

    d_0 = d_floor + d_untouched
    d_f0 = d_floor + (1.0 - gamma * f0) * d_untouched
    d_full = d_floor + (1.0 - gamma) * d_untouched

    # Exact fractional drop on the reducible component above d_floor
    reducible_frac_drop = (d_f0 - d_full) / (d_f0 - d_floor)
    assert math.isclose(reducible_frac_drop, gamma * (1.0 - f0) / (1.0 - gamma * f0), rel_tol=1e-12)
    assert reducible_frac_drop > 0.33
    # Total multiplier over f=0 is 1/f0 ~= 15.75x; incremental gain beyond E22-S2 is (1-f0)/f0 ~= 14.75x
    assert math.isclose((d_0 - d_full) / (d_0 - d_f0), 1.0 / f0, rel_tol=1e-12)
    assert math.isclose((d_f0 - d_full) / (d_0 - d_f0), (1.0 - f0) / f0, rel_tol=1e-12)
    assert math.isclose(1.0 / f0, 15.7462, rel_tol=1e-3)
    assert math.isclose((1.0 - f0) / f0, 14.7462, rel_tol=1e-3)
    assert d_full > d_floor  # strictly above irreducible lattice floor

    # Irreducible Shannon rate-distortion floor & exact dyadic 2^{-k} ladder (3.095 -> 4.595 bpw)
    c_codec, sigma_sq = 1.45, 1.0
    r0 = 3.095

    def floor_d(rate: float) -> float:
        return c_codec * sigma_sq * (2.0 ** (-2.0 * rate))

    d_r0 = floor_d(r0)
    assert d_r0 > 0.0
    for k in (0, 1, 2, 3):
        rk = r0 + 0.5 * k
        assert math.isclose(floor_d(rk) / d_r0, 2.0 ** (-k), rel_tol=1e-12)
    assert math.isclose(floor_d(4.595) / d_r0, 0.125, rel_tol=1e-12)  # exact 8x reduction
    # Companion 4.25 and 4.50 bpw sit between 4x and 8x floor reduction
    assert 0.125 < floor_d(4.50) / d_r0 < floor_d(4.25) / d_r0 < 0.25


# ---------------------------------------------------------------------------
# Sec 1.2 Power Audit (`two_regime_phase_check`) & Fail-Closed Gate Wiring
# ---------------------------------------------------------------------------


def test_sec12_power_audit_two_regime_phase_checks() -> None:
    # Gold MATH-500 (n=5): SE ~= 0.352 pp, N_crit@1.0pp = 238 < 500, MACRO_SEPARABLE at +1.5 pp
    g_math_10 = two_regime_phase_check(0.9736, 0.9920, 0.010, 0.010, 0.0040, 0.0110, 500, 5)
    g_math_15 = two_regime_phase_check(0.9736, 0.9920, 0.015, 0.010, 0.0040, 0.0110, 500, 5)
    assert math.isclose(g_math_10["se"] * 100.0, 0.352136, rel_tol=1e-3)
    assert g_math_10["n_crit"] < 250.0
    assert g_math_10["cantelli_win_upper_bound"] > 0.88
    assert g_math_10["regime"] == "SUB_RESIDUAL_UNIDENTIFIABLE"
    assert g_math_15["regime"] == "MACRO_SEPARABLE"

    # MMLU-Pro STEM BF16 (n=1, N=200): SE ~= 2.34 pp, heavily ceiling-noise dominated
    mmlu_bf16 = two_regime_phase_check(0.8750, 0.9150, 0.010, 0.010, 0.0000, 0.109375, 200, 1)
    assert math.isclose(mmlu_bf16["se"] * 100.0, 2.3385, rel_tol=1e-3)
    assert mmlu_bf16["regime"] == "CEILING_NOISE_DOMINATED"
    assert mmlu_bf16["cantelli_win_upper_bound"] < 0.16

    # EvalPlus (537x3): SE = 0.618 pp, N_crit@1.5pp ~= 350 < 537 -> MACRO_SEPARABLE
    evalplus_15 = two_regime_phase_check(0.8464, 0.9200, 0.015, 0.010, 0.0145, 0.018028, 537, 3)
    assert math.isclose(evalplus_15["se"] * 100.0, 0.618, rel_tol=1e-3)
    assert evalplus_15["n_crit"] < 537.0
    assert evalplus_15["regime"] == "MACRO_SEPARABLE"
    assert evalplus_15["cantelli_win_upper_bound"] > 0.85

    # IFEval single-pass (K=1) vs powered (K=3): K=3 drops SE 1.017 -> 0.758 pp & flips +1.5 pp to MACRO_SEPARABLE
    if_k1 = two_regime_phase_check(0.9112, 0.9600, 0.015, 0.010, 0.0182, 0.036514, 529, 1)
    if_k3 = two_regime_phase_check(0.9112, 0.9600, 0.015, 0.010, 0.0182, 0.036514, 529, 3)
    assert math.isclose(if_k1["se"] * 100.0, 1.017, rel_tol=2e-3)
    assert math.isclose(if_k3["se"] * 100.0, 0.7577, rel_tol=2e-3)
    assert if_k1["regime"] == "CEILING_NOISE_DOMINATED"
    assert if_k3["regime"] == "MACRO_SEPARABLE"
    assert if_k3["n_crit"] < 529.0 < if_k1["n_crit"]

    # LiveCodeBench Hard (92, k=1): SE = 5.12 pp -> completely noise dominated at +1.0/+1.5 pp
    lcb_hard = two_regime_phase_check(0.5000, 0.6500, 0.015, 0.010, 0.1206, 0.120572, 92, 1)
    assert math.isclose(lcb_hard["se"] * 100.0, 5.12, rel_tol=2e-3)
    assert lcb_hard["regime"] == "CEILING_NOISE_DOMINATED"
    assert lcb_hard["cantelli_win_upper_bound"] < 0.09

    # Fail-closed 4-tier gate wiring for Single-Shot Nagi-v3
    base_v3 = {
        "id": "nagi_v3_s2",
        "regime": "SATURATED",
        "require_complete_telemetry": True,
        "strict_zero_donor": True,
        "forbid_nope_donors": True,
        "forbid_opkl": True,
        "require_tier2_on_saturated": True,
        "opkl_steps": 0,
        "donor_count": 0,
        "ffn_donors": 0,
        "nope_donors": 0,
        "silent_fallback_pct": 0.0,
        "file_type_valid": True,
        "size_bytes": 10_774_552_352,
        "max_size_bytes": 10_774_552_352,
        "zero_leak_verified": True,
        "native_template_delimiters_verified": True,
        "matrix_win_rate": 0.995,
        "step0_top1_match_ok": True,
        "max_lp_diff": 0.008,
        "kl_improves_all": True,
        "fineweb_kl_regressed": False,
        "harmony_kl_regressed": False,
        "margin_regressed": False,
        "fw_max": 7.45,
        "max_fw_max": 8.6342,
        "beta_top10_delta": -0.002,
        "ood_128_acc": 0.8516,
        "baseline_ood_128_acc": 0.8359,
        "ood_loops": 0,
        "baseline_ood_loops": 1,
        "canary_runaways_ok": True,
        "censored": False,
        "n_completed": 192,
        "n_expected": 192,
    }
    assert evaluate_four_tier_screening_gate(base_v3)["decision"] == "PROMOTE"

    # Negative fail-closed checks (P0-4): fw_max spike, censored completion, forbidden OPKL, missing fields
    bad_fw = evaluate_four_tier_screening_gate({**base_v3, "fw_max": 11.1201})
    assert bad_fw["decision"] == "KILL" and bad_fw["killed_at_tier"] == 1
    bad_cens = evaluate_four_tier_screening_gate({**base_v3, "censored": True})
    assert bad_cens["decision"] == "KILL" and bad_cens["killed_at_tier"] == 2
    bad_ncomp = evaluate_four_tier_screening_gate({**base_v3, "n_completed": 190, "n_expected": 192})
    assert bad_ncomp["decision"] == "KILL" and bad_ncomp["killed_at_tier"] == 2
    bad_opkl = evaluate_four_tier_screening_gate({**base_v3, "opkl_steps": 16})
    assert bad_opkl["decision"] == "KILL" and bad_opkl["killed_at_tier"] == 0
    missing_fw = {k: v for k, v in base_v3.items() if k != "fw_max"}
    bad_missing_fw = evaluate_four_tier_screening_gate(missing_fw)
    assert bad_missing_fw["decision"] == "KILL" and bad_missing_fw["killed_at_tier"] == 1

    # Missing required telemetry must fail closed at Tier 0
    v3_missing = evaluate_four_tier_screening_gate(
        {
            "id": "nagi_v3_missing_telemetry",
            "regime": "SATURATED",
            "require_complete_telemetry": True,
            "strict_zero_donor": True,
            "donor_count": 0,
        }
    )
    assert v3_missing["decision"] == "KILL"
    assert v3_missing["killed_at_tier"] == 0


# ---------------------------------------------------------------------------
# Exact 731-Tensor Byte Sum, E22-S2 Coverage & BF16 Headroom Consistency
# ---------------------------------------------------------------------------


def test_exact_731_tensor_byte_sum_coverage_and_bf16_headroom_ratios() -> None:
    # Exact byte delta between E22-S2 and Unsloth UD-IQ2_XXS
    e22_bytes = 10_774_552_352
    unsloth_bytes = 10_740_580_128
    assert e22_bytes - unsloth_bytes == 33_972_224
    assert math.isclose((e22_bytes - unsloth_bytes) / (1024**2), 32.3984375, rel_tol=1e-12)

    # Exact Muse-Glimmer-1.5-30B architecture dimensions & 731-tensor / 417-linear inventory
    n_layer, d_model, vocab, n_heads, n_kv_heads, head_dim, d_ff = 52, 6656, 202048, 32, 2, 128, 19968
    assert n_layer * 14 + 3 == 731
    assert n_layer * 8 + 1 == 417
    assert n_heads // n_kv_heads == 16  # G = 16
    assert n_layer * 2 * d_model == 692_224  # untapped pre-norm gauge DOFs

    p_q = (n_heads * head_dim) * d_model
    p_k = (n_kv_heads * head_dim) * d_model
    p_v = (n_kv_heads * head_dim) * d_model
    p_o = d_model * (n_heads * head_dim)
    p_gate = (n_heads * head_dim) * d_model
    p_ffn = d_ff * d_model
    p_out = vocab * d_model

    total_lin = n_layer * (p_q + p_k + p_v + p_o + p_gate + 3 * p_ffn) + p_out
    assert total_lin == 26_508_558_336
    assert round(total_lin / 1e9, 2) == 26.51

    # E22-S2 untouched (136) + row-permuted-only (96) = 232/417 never re-quantized (~69.6%)
    untouched_136 = 48 * p_q + 51 * p_gate + 24 * p_k + 4 * (3 * p_ffn) + p_out
    row_perm_96 = 48 * (2 * p_ffn)
    never_requant_232 = untouched_136 + row_perm_96
    assert 136 + 96 == 232
    assert math.isclose(never_requant_232 / total_lin, 0.695576, abs_tol=1e-4)
    assert round(100.0 * never_requant_232 / total_lin, 1) == 69.6

    # E22-S2 never got Schur-CDQ (+ 48 ffn_down + 4 Q8_0 L3/L7 KV = 284/417, exact 93.65%)
    never_cdq_284 = never_requant_232 + 48 * p_ffn + 2 * (p_k + p_v)
    assert 232 + 48 + 4 == 284
    assert never_cdq_284 == 24_825_069_568
    assert total_lin - never_cdq_284 == 1_683_488_768
    assert math.isclose(never_cdq_284 / total_lin, 0.936493, abs_tol=1e-4)
    assert round(100.0 * never_cdq_284 / total_lin, 2) == 93.65
    assert round(100.0 * (1.0 - never_cdq_284 / total_lin), 2) == 6.35

    # Exact verified BF16 headroom remaining & residual MSE ratios
    assert math.isclose((7.1419 - 6.7090) / (7.1692 - 6.7090), 0.940678, abs_tol=1e-4)  # 94.07%
    assert math.isclose(0.090254 / 0.093022, 0.970244, abs_tol=1e-4)  # 97.02%
    assert math.isclose(0.093441 / 0.096371, 0.969597, abs_tol=1e-4)  # 96.96%
    assert math.isclose(0.128896 / 0.150222, 0.858037, abs_tol=1e-4)  # 85.80% (-14.20%)
    assert math.isclose((11.1201 - 8.6342) / 8.6342, 0.287913, abs_tol=1e-4)  # +28.8%
    assert math.isclose(5.723583 / 2.451422, 2.3348, abs_tol=1e-3)  # 2.33x FFN/Attn MSE
