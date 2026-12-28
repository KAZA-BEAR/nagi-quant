# Predictive Bridge & Surrogate Identifiability (`Pillar XVIII`)

> **Zero-Interpolation Audit Policy:** Every empirical metric, correlation, LOO-CV error, and Modal GPU dollar figure in this monograph is computed directly from raw JSON receipts archived in [`experiments/receipts/retro_predictive_bridge/`](../experiments/receipts/retro_predictive_bridge/) (`retro_master_dataset.json`, `retro_stats_results.json`, `retro_stats_audit.py`). Unmeasured quantities are strictly `null`—never interpolated. Executable math and gate code live in [`src/predictive_bridge.py`](../src/predictive_bridge.py) (verified by [`tests/test_predictive_bridge.py`](../tests/test_predictive_bridge.py)); machine-checked Lean 4 proofs live in [`formal/Pillar18_PredictiveBridge_SurrogateIdentifiability.lean`](../formal/Pillar18_PredictiveBridge_SurrogateIdentifiability.lean).

---

## 1. Direct Scientific Verdict

**Core Question:** *Can a cheap, deterministic proxy formula predict exact downstream benchmark accuracy (`MATH-500`, `MMLU-Pro STEM`, `HumanEval`, `EvalPlus`, `LiveCodeBench`, `RULER`, `IFEval`) of a 2–3 bit quantized LLM before spending GPU dollars on full autoregressive evaluation?*

**Brutally Honest Answer: NO scalar bijection exists — YES to a two-regime predictive equation with an explicit identifiability envelope and a 4-tier verification cascade.**

1. **No Scalar Bijection (`T18a–T18b`):** Across our entire `1.5B → 30B` archive (`E01–E22` + `Crown 5-Suite`, `33` audited arms/pairs across three cohorts), **no scalar teacher-forced metric (`val_64`, `val_128`, `val_long_2048`, `p99`, `max`, `beta_top10`) is globally monotone with downstream reasoning accuracy**. On the `< 10 GiB` `Muse-Glimmer-1.5-30B` frontier (`Unsloth UD-IQ2_XXS` already at `95.08%`, within `~0.99 pp` of the `~96.07%` BF16 ceiling), scalar `val_128` composite KL **flips sign completely** against `Gold n=3 MATH-500` (`r = +0.8679`, `p = 0.025`, Spearman `ρ = +0.9429`, pairwise concordant accuracy **`6.67%`** — worse than a coin flip, and **`0.0%`** once censored `E19` is excluded!).
2. **Yes to a Two-Regime Predictive Equation (`Nagi-PI` + Envelope `U₁₂`, `T18c`, `T18e`):**
   - **Regime I — Unsaturated / Macro Distortion (`baseline plain KL > 0.10` or `Δ_expected > ε_surr` and `≥ z·SE`):** Multi-channel KL is genuinely predictive (`4`-arm Pinsker `FineWeb KL` vs `1,064`-prompt greedy 3-Bench Avg: `r = -0.9725`, `p = 0.0275`, `ρ = -1.000`, `100.0%` pairwise ranking accuracy; unsaturated cross-scale `ΔKL%` vs `ΔAcc pp`, `n = 5`: `r = -0.8136`, `80.0%` pairwise).
   - **Regime II — Saturated Frontier (`baseline plain KL ≤ 0.10` / `val_128 KL ≤ 0.085`, `< 1–2 pp` BF16 headroom):** Scalar KL collapses into **Goodhart over-distillation inversion**. Structural mechanism features (`[is_zero_opkl, donor_count]`) dominate scalar KL under strict Leave-One-Out Cross-Validation (`LOO-R² = +0.9639` vs `+0.0588` on `Gold n=3 MATH-500`; `LOO-R² = +0.7486` vs `-1.5496` on `Gold n=3 Macro Avg`), while fine deltas `< 1 pp` inside the combined identifiability envelope `U₁₂ = U₁ + U₂` are provably **unidentifiable without live evaluation** (`T18e`).
3. **Yes to a Zero-False-Kill 4-Tier Screening Cascade (`T18d`):** Combining `$0` structural/GGUF guards (Tier 0), `~$0.05` multi-channel `--jinja` KL+margin+`beta_top10` checks (Tier 1), and `$0.37–$0.80` lean / `$1.10–$1.32` full zero-leak OOD rollouts (Tier 2) before Tier 3 Gold/External eval retains **`5/5` (`100%`) true winners** (`E08, E09, E10, E17 [greedy-only], E22-S2`) with **`0` false kills** while blocking **`14/15` (`93.3%`)** historical losers (`96.67%` balanced accuracy; `15/15 = 100%` losers under the strict zero-donor variant).

---

## 2. Complete Empirical Correlation & Strict LOO-CV Audit (`E01–E22` + `Crown 5-Suite`)

All correlations below follow the physical sign convention for KL-like distortion metrics (**expected sign: NEGATIVE**, i.e., lower KL $\Rightarrow$ higher accuracy; `Inverted? = YES` flags an active proxy sign flip).

### 2.1 Simpson's Paradox Across Compression Regimes (`part_1b_simpsons_paradox_and_sign_flips`)

| Regime / Cohort Slice | Proxy `X` vs. Target `Y` | `n` | Pearson `r` (`p`) | Spearman `ρ` (`p`) | Kendall `τ_b` | Pairwise Acc | Inverted? |
|---|---|---:|---:|---:|---:|---:|---|
| **Macro Pinsker Levels (`IQ2_XS` greedy)** | `val_64 FW KL` vs. `Greedy 3-Bench` | 4 | **`-0.9725`** (`0.0275`) | **`-1.0000`** (`0.0000`) | `-1.0000` | **`100.0%`** | NO |
| **Macro Pinsker Levels (`+ E14` plain)** | `val_64 FW KL` vs. `Greedy 3-Bench` | 5 | **`-0.9674`** (`0.0070`) | **`-0.9000`** (`0.0374`) | `-0.8000` | **`90.0%`** | NO |
| **Unsaturated Transitions (`1.7B → 30B`)** | `ΔKL %` vs. `ΔAcc pp` (`E01,E08–E10`) | 5 | **`-0.8136`** (`0.0938`) | `-0.8000` (`0.1041`) | `-0.6000` | **`80.0%`** | NO |
| **All Cross-Scale Transitions (`1.7B → 30B`)** | `ΔKL %` vs. `ΔAcc pp` (`E01–E22`) | 18 | `-0.7068` (`0.0010`) | `-0.5356` (`0.0220`) | `-0.3856` | `69.3%` | NO |
| **Saturated 30B Transitions (`E11–E22`)** | `ΔKL %` vs. `ΔAcc pp` | 13 | `-0.3036` (`0.3132`) | `-0.4176` (`0.1557`) | `-0.2564` | `62.8%` | NO *(weak)* |
| **Zero-OPKL Weight-Space (`Cohort A`)** | `val_128 comp` vs. `OOD-128 Acc` | 4 | `-0.6809` (`0.3191`) | `-0.4000` (`0.6000`) | `-0.3333` | `66.7%` | NO |
| **Zero-OPKL Weight-Space (`Cohort A`)** | `val_128 kl_code` vs. `OOD Code` | 4 | **`-0.9864`** (`0.0136`) | **`-1.0000`** | `-1.0000` | **`100.0%`** | NO |
| **OPKL-Tuned Frontier (`E21-C1/C2, E22-3A`)** | `val_128 comp` vs. `OOD-128 Acc` | 3 | `+0.1554` (`0.9007`) | `+0.5000` (`0.6667`) | `+0.3333` | `33.3%` | **YES** |
| **Pooled `<10 GiB` Frontier (`Cohort A`)** | `val_128 comp` vs. `OOD-128 Acc` | 7 | `+0.3767` (`0.4049`) | `+0.5225` (`0.2289`) | `+0.3904` | `30.0%` | **YES** |
| **Pooled `<10 GiB` Frontier (with `E19` fc)** | `val_128 comp` vs. `Gold n=3 Avg` | 5 | **`+0.7117`** (`0.1776`) | **`+0.9000`** (`0.0374`) | `+0.8000` | **`10.0%`** | **YES** |
| **Pooled `<10 GiB` Frontier (no `E19`)** | `val_128 comp` vs. `Gold n=3 Avg` | 4 | `+0.5960` (`0.4040`) | `+0.8000` (`0.2000`) | `+0.6667` | `16.7%` | **YES** |
| **Pooled `<10 GiB` Frontier (with `E19` fc)** | `val_128 comp` vs. `Gold n=3 MATH` | 6 | **`+0.8679`** (`0.0250`) | **`+0.9429`** (`0.0048`) | `+0.8667` | **`6.7%`** | **YES** |
| **Pooled `<10 GiB` Frontier (no `E19`)** | `val_128 comp` vs. `Gold n=3 MATH` | 5 | **`+0.8326`** (`0.0801`) | **`+1.0000`** (`0.0000`) | `+1.0000` | **`0.0%`** | **YES** |
| **Pooled `<10 GiB` Frontier (no `E19`)** | **`donor_count`** vs. `Gold n=3 Avg` | 5 | **`-0.8504`** (`0.0679`) | **`-0.9747`** (`0.0048`) | `-0.9487` | **`100.0%`** *(9/9 untied; 90% w/ tie)* | NO *(correct)* |
| **Pooled `<10 GiB` Frontier (`n=4` / `n=3`)** | **`ood_128_acc`** vs. `Gold MATH / Avg` | 4 / 3 | `+0.7981` / `+0.9826` | `+0.800` / `+1.000` | `+0.667` / `+1.0` | `83.3%` / `100%` | NO *(correct)* |

**Mechanism of the Sign Flip:** Within fixed pure weight-space compilation (`opkl_steps = 0`), lower `val_128` KL still points in the right direction (`r = -0.6809` vs `OOD-128`, `r = -0.9864` vs `OOD Code`). Pooling OPKL-tuned runs (`E19, E20, E21-C1/C2, E22-3A`) alongside zero-OPKL runs (`Unsloth, E22-S2`) creates a textbook **Simpson's Paradox**: OPKL drives `val_128` composite KL down `-16.2%` to `-24.7%` on `1024`-token teacher-forced prefixes while degrading `[1024, 8192]` autonomous reasoning (`Laws #15–#23`), making the lowest-KL models the *worst* live performers!

### 2.2 Strict Leave-One-Out Cross-Validation (`Model 1`–`Model 4`, `part_2_loocv_and_structural_predictors`)

Every linear predictor below standardizes features strictly inside each `(n - 1)` training fold before predicting the held-out model (zero fold leakage). `Null RMSE` is the LOO mean baseline.

| Target Metric | Model Family & Features (`ridge`) | `n` | LOO RMSE (pp) | Null RMSE (pp) | **LOO-$R^2$** | LOO `r` | LOO `ρ` | Pairwise Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Gold n=3 MATH-500`** *(fail-closed)* | **Model 1:** Scalar `val_128_comp` (OLS, w/ `E19`) | 6 | `0.5036` | `0.5191` | `0.0588` | `+0.7056`* | `+0.9429`* | `93.3%`* *(sign inverted!)* |
| **`Gold n=3 MATH-500`** *(fail-closed)* | **Model 1 (physics sign):** `-val_128_comp` (w/ `E19`) | 6 | — | — | — | **`+0.8679`** | **`+0.9429`** | **`6.7%`** *(anti-proxy!)* |
| **`Gold n=3 MATH-500`** *(no `E19`)* | **Model 1:** Scalar `val_128_comp` (OLS, no `E19`) | 5 | `0.7353` | `0.5296` | `-0.9279` | `+0.6003`* | `+1.000`* | *(physics rank: `0.0%`)* |
| **`Gold n=3 MATH-500`** *(fail-closed)* | **Model 2a:** `[is_zero_opkl, is_zero_donor]` (OLS) | 7 | `0.2830` | `0.4910` | `+0.6680` | `+0.7831` | `+0.6071` | `66.7%` |
| **`Gold n=3 MATH-500`** *(fail-closed)* | **Model 2b:** **`[is_zero_opkl, donor_count]` (OLS)** | 7 | **`0.0933`** | `0.4910` | **`+0.9639`** | **`+0.9772`** | **`+0.8571`** | **`85.7%`** |
| **`Gold n=3 MATH-500`** *(no `E19`)* | **Model 2b:** **`[is_zero_opkl, donor_count]` (OLS)** | 6 | **`0.1228`** | `0.5070` | **`+0.9414`** | **`+0.9643`** | **`+0.8857`** | **`86.7%`** |
| **`Gold n=3 MATH-500`** *(fail-closed)* | **Model 2c:** `[is_zero_opkl, is_zero_donor, fw_kl]` (OLS / `λ=1`) | 6 | `0.9679` / `0.4761` | `0.5191` | `-2.477` / `+0.159` | `+0.407` / `+0.788` | `+0.200` / `+0.771` | `53.3%` / `80.0%` |
| **`Gold n=3 MATH-500`** *(fail-closed)* | **Model 3:** Live `ood_128_acc` (OLS / physics rank) | 4 | `0.7527` | `0.6019` | `-0.5640` | `+0.406` / `+0.798` | `0.0` / `+0.800` | `50.0%` / `83.3%` |
| **`Gold n=3 Macro Avg`** *(fail-closed)* | **Model 1:** Scalar `val_128_comp` (OLS, w/ `E19`) | 5 | `0.9665` | `0.6053` | **`-1.5496`** | `+0.3913`* | `+0.800`* | *(physics rank: `10.0%`)* |
| **`Gold n=3 Macro Avg`** *(no `E19`)* | **Model 1:** Scalar `val_128_comp` (OLS, no `E19`) | 4 | `0.9757` | `0.4992` | **`-2.8197`** | `+0.2165`* | `-0.400` | *(physics rank: `16.7%`)* |
| **`Gold n=3 Macro Avg`** *(fail-closed)* | **Model 2a:** `[is_zero_opkl, is_zero_donor]` (OLS) | 6 | `0.3958` | `0.5649` | `+0.5091` | `+0.6254` | `+0.4286` | `60.0%` |
| **`Gold n=3 Macro Avg`** *(fail-closed)* | **Model 2b:** **`[is_zero_opkl, donor_count]` (OLS)** | 6 | **`0.2832`** | `0.5649` | **`+0.7486`** | **`+0.8112`** | **`+0.7143`** | **`73.3%`** |
| **`Gold n=3 Macro Avg`** *(no `E19`)* | **Model 2b:** `[is_zero_opkl, donor_count]` (OLS) | 5 | `0.3285` | `0.5176` | `+0.5972` | `+0.6775` | `+0.8000` | `80.0%` |
| **`Gold n=3 Macro Avg`** *(fail-closed)* | **Model 3 (physics rank):** Live `ood_128_acc` | 3 | — | — | — | **`+0.9826`** | **`+1.0000`** | **`100.0%`** |
| **`Zero-Leak OOD-128`** | **Model 1:** Scalar `val_128_comp` (OLS / physics rank) | 7 | `2.6275` | `2.5965` | `-0.0240` | `-0.220` / `+0.377` | `-0.036` / `+0.523` | `50.0%` / `30.0%` |
| **`Zero-Leak OOD-128`** | **Model 2a:** `[is_zero_opkl, is_zero_donor]` (OLS) | 7 | `1.8837` | `2.5965` | `+0.4737` | `+0.6164` | `+0.7207` | `75.0%` |
| **`Zero-Leak OOD-128`** | **Model 2b:** `[is_zero_opkl, donor_count]` (OLS) | 7 | `2.0487` | `2.5965` | `+0.3775` | `+0.5360` | `+0.7207` | `75.0%` |
| **`Zero-Leak OOD-128`** | **Model 2c:** `[0_opkl, 0_donor, val_long_tail]` (OLS / `λ=1`) | 7 | `3.7675` / `2.1942` | `2.5965` | `-1.105` / `+0.286` | `+0.401` / `+0.456` | `+0.721` / `+0.775` | `75.0%` / `80.0%` |
| **`Zero-Leak OOD-128`** | **Model 2d:** `[0_opkl, 0_donor, fw_kl]` (OLS / `λ=1`) | 7 | `20.152` / `1.9828` | `2.5965` | **`-59.24`** / `+0.417` | `+0.717` / `+0.500` | `+0.793` / `+0.721` | `85.0%` / `75.0%` |
| **`Zero-Leak OOD-128`** | **Model 4:** **`[is_zero_opkl, is_zero_donor, ood_loops]`** | 7 | **`1.4683`** | `2.5965` | **`+0.6802`** | **`+0.7686`** | `+0.6667` | `75.0%` |

*\*Note on OLS `Model 1`:* Unconstrained OLS fits a **positive** slope on `val_128_comp` (`w = +0.374` on MATH, `+0.358` on Avg)—literally inverting physics ("higher KL predicts higher accuracy")! Even with that anti-physical cheat, OLS still fails LOO-CV (`R² = +0.059` on MATH, `-1.550` on Avg).

> **Explicit Small-$n$ & Multicollinearity Caveat:** On the `< 10 GiB` frontier, `n = 4` to `7` checkpoints per target is too small for multi-feature unconstrained OLS. Look at `Model 2d` (`[is_zero_opkl, is_zero_donor, val_128_fw_kl]` on `OOD-128`, `n = 7, d = 3`): near-collinearity between `is_zero_opkl` and `val_128_fw_kl` causes OLS to extrapolate `E22_S2` to `136.73%` (`LOO-R² = -59.24`, `RMSE = 20.15 pp`!), which `ridge = 1.0` immediately stabilizes (`LOO-R² = +0.4169`, `RMSE = 1.98 pp`). Similarly, `Model 2b`'s `LOO-R² = +0.9639` on `Gold n=3 MATH` (`n = 7`, `RMSE = 0.093 pp`) reflects clean within-architecture linearity of `Muse-Glimmer-1.5-30B` donor raids (`0 → 4 → 16 → 18 → 32`) + OPKL penalty, **not** an out-of-distribution universal constant across unrelated model families. Always use zero-parameter physical gates (Section 6) rather than unregularized small-$n$ regression fits.

---

## 3. Taxonomy of All 14 Historical Proxy Inversions (`E04–E22` + `Crown 5 IFEval`)

Every historical failure where a cheaper proxy pointed in the wrong direction falls into exactly **three physical detectability tiers**:

| # | Campaign / Arm | What the Cheaper Proxy Claimed | Actual Live Outcome | Physical Boundary Law | Detectability Bucket | Min Catch Cost |
|---:|---|---|---|---|---|---:|
| 1 | **`E04`** `Nemotron-30B-A3B` | Claimed `IQ3_XXS` 50/50 OP imatrix | `-0.95 pp` Avg Math; JSON `100% → 90%`; `97%` silent `IQ4_NL` (`16.69 GiB`) + `368×` cold-expert starvation | **Law #2** | **Catchable `≤ $0.30`** (Tier 0 GGUF header + imatrix count audit) | **`$0.00`** |
| 2 | **`E07`** `Qwen3-8B R1+R2` | Exact FP64 orthogonal weight-activation invariance | `3.32×–3.65×` KL blowup (`IQ2_XXS: 0.52 → 1.72`; `Q2_K: 0.18 → 0.66`) from folding FP32 RMSNorm into 2-bit weights | **Law #1** (`T3.6`) | **Catchable `≤ $0.30`** (Tier 1 held-out KL gate) | **`~$0.05`** |
| 3 | **`E11`** `Unsloth XS + Post-RCO v1` | `-12.76%` held-out KL (`0.0483 → 0.0422`) | `-1.40 pp` `MATH-500` (`78.20% → 76.80%`) | **Law #4 / #10** | **Catchable `≤ $0.30`** (Tier 0/1 saturated-OPKL block + margin/scale check) | **`$0.00–$0.05`** |
| 4 | **`E12`** `Unsloth XS + Polyak T234` | `-30.0%` train KL, `5,946` Polyak flips | Held-out KL stalled `-5.31%`; Math+Sci flip `-0.036 pp` (`6/6` backtracks; `226K` tok SNR wall) | **Law #5** (`T5d`) | **Catchable `≤ $0.30`** (Tier 1 held-out KL/flip fail-fast) | **`~$0.05`** |
| 5 | **`E13`** `Nagi-Apex v1` | `417/417` LDLQ wins; aggregate plain KL `0.0401 < 0.0410` | `-1.34 pp` 3-Bench Avg (`85.21% vs 86.55%`) due to `FineWeb +13.7%` deficit (`blk.0..3 IQ2_XXS`, omitted `output.weight`) | **Laws #6–#7** (`T7a/c`) | **Catchable `≤ $0.30`** (Tier 0 imatrix check + Tier 1 per-channel Pareto) | **`$0.00–$0.05`** |
| 6 | **`E14`** `Nagi-Apex Pareto` | `10/10` plain-text Pareto sweep (`KL 0.03725`, `-9.03%`) | `-1.03 pp` 3-Bench Avg (`85.52% vs 86.55%`); native Harmony `--jinja` KL exploded **`2.77×`** (`0.2043 vs 0.0738`; `4.66×` Stage 3) | **Laws #8–#9** (`T8a, T9a`) | **Catchable `≤ $0.30`** (Tier 1 native `--jinja` 5-channel KL gate) | **`~$0.05`** |
| 7 | **`E16`** `Nagi-IQ2_XXS` Stage 3 | `417/417` wins; `-9.51%` Harmony KL (`Math -40.2%`, `Ctrl -45.7%`, `0` OPKL) | `MATH-64` dropped `-4.69 pp` (`75.00% vs 79.69%`, `trunc 1→4`) from `14` FFN donors (`1.47B` params) + `FineWeb +8.79%` (`n_cal=160`) | **Law #11** (`T10a/b`) | **Catchable `≤ $0.30`** (Tier 0 zero-FFN-donor + Tier 1 FineWeb Pareto; actual `eval_xxs_gate_v1` = `$0.0485`) | **`$0.00–$0.05`** |
| 8 | **`E19`** `Plan S1a + 92st OPKL` | All-time `val_128` KL record (`0.11318`, `-24.7%`, `12/12` sweep) | `4/12 → 6/12` `he_145` runaways, `3` HE loops, `38` censored stragglers, `-1.06 pp` fail-closed Gold `n=3` (`94.01% vs 95.08%`) | **Laws #15–#18** (`T15a–e`) | **Catchable `≤ $0.30`** (Tier 0 `4` NoPE donors + `91.7% < 95%` win rate + Tier 1 `beta_top10` `-0.0141` crash) | **`$0.00–$0.05`** |
| 9 | **`E15`** `Harmony Post-RCO XS` | **`16/16`** strict Harmony `--jinja` Pareto (`-14.96%` KL, `-48.2%` Math margin) | Forward-KL shrinkage inflated `MATH-250` length (`trunc = 20/250`, `77.20% vs 78.20%`) | **Law #10** (`T9b/c`) | **Live-Rollout Only** (Tier 2 stress/length rollout, or structural saturated-OPKL prohibition) | **`$0.37–$0.80`** |
| 10 | **`E21-S2-L23`, `S2-18SWA`, `E21-C1`** | `0` NoPE/FFN donors, `4/4` VO-gauge, `val_128` `-4.4%` to `-19.4%`, best `val_long_2048` (`0.0877 / 0.0781` on `C1`) | Hard OOD Math dropped **`-6.25` to `-12.50 pp`** (`68.75% / 67.19% / 62.50%` vs `75.00%`) + `2–3` OOD loops | **Law #21** (`T16c`) | **Live-Rollout Only** (caught by Tier 2 Zero-Leak OOD gate before `$3.63` Gold `n=3`; full OOD+val `$1.11–$1.32`, lean `$0.55`) | **`$0.37–$0.80`** |
| 11 | **`E22-3A`** `Hazard-Lock OPKL` | `0` donors, native delimiters, beat `E22-S2` on `val_128` (`0.1259 vs 0.1289`) & `val_long_2048` (`0.0850 vs 0.0886`), `max_lp=0.0032` | Dropped OOD `-3.90 pp` (`83.59% → 79.69%`, Code `-7.81 pp`, loops `1 → 2`) & Gold `n=3 MATH-500` `-0.40 pp` (`97.40% → 97.00%`) | **Law #23** (`T17b/c`) | **Live-Rollout Only** (caught by Tier 2 Zero-Leak OOD gate; `$1.15` full / `~$0.55` lean) | **`$0.37–$0.80`** |
| 12 | **`E18b`** `Nagi-CDQ v2` | Best `val_64` KL (`0.07637`, `-19.05%`, beat `+737 MiB` `UD-IQ2_XS` on `4/4` Harmony), tied MATH `78.8%` & HE `96.95%` | `MMLU-Pro STEM` dropped **`-4.00 pp`** vs `E17` (`86.00% → 82.00%`, McNemar `3–11`, `p90 +60 tok`) | **Laws #13–#14** (`T12f, T13d`) | **Uncatchable Without Target Eval** *(post-hoc Tier 0 `357/417 = 85.6% < 95%` guard fragmentation flags risk, but no KL/Math/Code proxy foresaw STEM-only drop)* | **Target Eval** |
| 13 | **`E20` & `E21-C2`** `[1024, 8192]` Cliff | `E20`: `8/8` gates, `5/5` `beta_top10 ∈ [0.989, 1.008]`, `132/132` smoke (`0` loops). `E21-C2`: `-23.0%` `val_128`, best `J_OOD 0.643`, `4/4` short STEM win (`+1.1 pp`) | `E20`: `MATH [1024, 2048)` **`-7.1 pp`** (`-9.1 pp` vs `E19`, `-37.5%` self-checks). `E21-C2`: `MATH [2048, ∞)` **`-22.2 pp`** (`55.6% vs 77.8%`), `MMLU Eng -4.4 pp` | **Laws #19, #22** (`T16a, T16d`) | **Uncatchable Without Target Eval** *(truncated `≤ 1024` proxies are structurally blind to `[2048, 8192]` multi-step verification)* | **Target Eval** |
| 14 | **`Crown 5` `Google IFEval`** (`E22-S2`) | `E22-S2` beat Unsloth on `val_128` (`-14.2%`), `val_long_2048` (`-9.4%`), `WikiText-2/C4` (`3/3`), `Gold n=5`, `OOD` (`+2.34 pp`), `EvalPlus` (`+0.78 pp`), `LiveCodeBench` (`+1.45 pp`), `0` loops | Trailed **`-0.95 pp`** on `Google IFEval` prompt-strict (`90.17% vs 91.12%`, `p = 0.458`) & `-1.00 pp` inst-strict (`93.42% vs 94.42%`) | **`T18b`, `T18e`** (sub-residual orthogonal channel) | **Uncatchable Without Target Eval** *(strict verifiable formatting instructions live inside `< 1 pp` noise envelope orthogonal to PPL/Math/Code)* | **Target Eval** |

*Additional Raw-Receipt Notes:* (i) `E09_ctrl` (`Qwen3-8B` stock FineWeb `Q2_K` + OPKL) cut KL `-9.57%` and loops `2.53% → 1.83%` while Avg Math dipped `-1.08 pp` (`68.36% → 67.28%`); (ii) `E18c` won legacy greedy (`+0.34 pp`, all-time HE record `98.17%`) yet trailed `-0.80 pp` (`6` loops) under stochastic `T = 0.6` `Gold n=3` due to `32` Q4_K donors (`6` NoPE Q).

**Takeaway:** **`11/14` (`78.6%`)** historical proxy inversions are eliminated before Tier 3—`8` at `≤ $0.30` (`$0.00–$0.05` in Tiers 0–1) and `3` via Tier 2 live OOD/stress rollouts—while the remaining `3` prove the irreducible mathematical walls formalized below.

---

## 4. The Predictive Equation (`Nagi-PI`) & Three Mathematical Walls (`Pillar XVIII :: T18a–T18e`)

Machine-checked in pure Lean 4 (`0 sorry`, zero custom axioms) in [`formal/Pillar18_PredictiveBridge_SurrogateIdentifiability.lean`](../formal/Pillar18_PredictiveBridge_SurrogateIdentifiability.lean) and implemented verbatim in [`src/predictive_bridge.py`](../src/predictive_bridge.py).

### 4.1 Wall I — Margin-Weighted Blindness & $K$-Step Survival Collapse (`T18a`)

Unweighted token KL $\overline{\mathrm{KL}} = \frac{1}{L}\sum_{t=1}^L d_t$ treats high-margin boilerplate identically to razor-thin reasoning decision tokens. Weighting each step's divergence $d_t \ge 0$ by inverse squared Top-2 logit margin $1 / m_t^2$ (`m_min ≤ m_t ≤ m_max`) yields the cumulative margin-weighted risk $R_{\mathrm{mw}} = \sum_{t=1}^L d_t / m_t^2$, satisfying the exact sandwich envelope (`theorem18a_margin_weighted_risk_bridge`):
$$\frac{L}{m_{\max}^2}\,\overline{\mathrm{KL}} \;\le\; R_{\mathrm{mw}} \;\le\; \frac{L}{m_{\min}^2}\,\overline{\mathrm{KL}}, \qquad \mathrm{EnvelopeRatio} = \frac{m_{\max}^2}{m_{\min}^2}.$$
Two models with **identical unweighted KL** can differ by $m_{\max}^2 / m_{\min}^2$ (e.g., **`100×`** when $m_{\max} = 5.0$ and $m_{\min} = 0.5$), and `theorem18a_unweighted_mean_kl_blindness` proves strict unweighted-KL inversion occurs iff $(m_{\mathrm{lo}}^2 / m_{\mathrm{hi}}^2)\,d_{\mathrm{safe}} < d_{\mathrm{crit}} < d_{\mathrm{safe}}$. Across $K$ critical checkpoints with per-check exit/loop hazards $h^*, h_q \in [0, 1]$ and conditional solve drop $\Delta p_{\mathrm{flip}} = p_B - p_Q$, exact trajectory accuracy drop obeys:
$$\Delta A = (1 - h_q)^K \Delta p_{\mathrm{flip}} + \Bigl((1 - h^*)^K - (1 - h_q)^K\Bigr) p_B \;\ge\; (1 - h_q)^K \Delta p_{\mathrm{flip}} + K(h_q - h^*)(1 - h_q)^{K-1} p_B,$$
holding universally for all $h^*, h_q \in [0, 1]$ by convexity of $(1 - h)^K$ (and yielding the actionable upper bound $\Delta A \le R_{\mathrm{mw}} + d_{\mathrm{donor}} + \Delta S$).

### 4.2 Wall II — Multi-Channel Goodhart Inversion Cone (`T18b`)

Let true deployment risk be $R = w_c L_c + w_{\mathrm{off}} L_{\mathrm{off}}$ and the optimization surrogate be $S = \alpha L_c + \beta L_{\mathrm{off}}$ ($w_c, w_{\mathrm{off}}, \alpha, \beta > 0$). Reducing calibrated loss by $\Delta_c > 0$ while increasing off-support/long-horizon loss by $\Delta_{\mathrm{off}}$ produces **strict proxy improvement ($\Delta S < 0$) simultaneous with strict true-risk degradation ($\Delta R > 0$)** if and only if $\Delta_{\mathrm{off}}$ lies inside the open Goodhart cone:
$$\frac{w_c}{w_{\mathrm{off}}}\,\Delta_c \;<\; \Delta_{\mathrm{off}} \;<\; \frac{\alpha}{\beta}\,\Delta_c \qquad \Bigl(\text{non-empty} \iff \alpha w_{\mathrm{off}} - \beta w_c > 0\Bigr).$$
Zero-inversion across both false promotes and false kills holds **if and only if exact weight proportionality** $\alpha w_{\mathrm{off}} = \beta w_c$ holds (collapsing cone width to `0`). This single inequality explains `E11`, `E13`, `E14`, `E15`, `E16`, `E19`, `E20`, `E21-C1/C2`, `E22-3A`, and `Crown 5 IFEval`.

### 4.3 Wall III — Two-Regime Phase Boundary, Cantelli Ceiling & $1/\rho^2$ Blowup (`T18c`)

Under two-level paired evaluation variance $v_{\mathrm{prompt}} = \sigma_b^2 + \sigma_w^2 / k$ over $N$ prompts (`Pillar XVII :: T17e`), paired mean variance is $\sigma_{\bar{\Delta}}^2 = v_{\mathrm{prompt}} / N$ and the achievable gain is capped by BF16 headroom $H_{\mathrm{ceil}} = \max(0, p_{\mathrm{BF16}} - p_0)$ via $\Delta_{\mathrm{eff}} = \min(\Delta_{\mathrm{expected}}, H_{\mathrm{ceil}})$. Then:
$$N_{\mathrm{crit}}(\Delta_{\mathrm{eff}}) = \frac{z^2\,(\sigma_b^2 + \sigma_w^2 / k)}{\Delta_{\mathrm{eff}}^2}, \qquad P_{\max}^{\mathrm{Cantelli}}(\mathrm{win}) = \frac{\Delta_{\mathrm{eff}}^2}{\sigma_{\bar{\Delta}}^2 + \Delta_{\mathrm{eff}}^2} < 1.$$
Shrinking the true/headroom-capped signal by factor $\rho = \Delta_{\mathrm{eff}} / \Delta_{\mathrm{expected}} \in (0, 1)$ blows up required evaluation size by **exact factor $1/\rho^2$**:
- **`MACRO_SEPARABLE`:** $\Delta_{\mathrm{eff}} > \varepsilon_{\mathrm{surr}}$ AND $\Delta_{\mathrm{eff}} \ge z\,\mathrm{SE}$ ($N \ge N_{\mathrm{crit}}$).
- **`SUB_RESIDUAL_UNIDENTIFIABLE`:** $\Delta_{\mathrm{eff}} \ge z\,\mathrm{SE}$ BUT $\Delta_{\mathrm{eff}} \le \varepsilon_{\mathrm{surr}}$ (surrogates fail; live eval succeeds).
- **`CEILING_NOISE_DOMINATED`:** $\Delta_{\mathrm{eff}} < z\,\mathrm{SE}$ ($N < N_{\mathrm{crit}}$; even current live eval is drowned by ceiling noise).

### 4.4 Economics of Verification Cascades (`T18d`)

For a 4-tier cascade with prior winner rate $\pi \in (0, 1)$, tier costs $(c_0, c_1, c_2, c_3)$, and screening recalls/FPRs $(r_0, r_1, r_2)$, $(f_0, f_1, f_2)$, cumulative pass rates are $q_1 = \pi r_0 + (1-\pi)f_0$, $q_2 = \pi r_0 r_1 + (1-\pi)f_0 f_1$, $q_3 = \pi R_{\mathrm{tot}} + (1-\pi) F_{\mathrm{tot}}$ with $R_{\mathrm{tot}} = r_0 r_1 r_2$, $F_{\mathrm{tot}} = f_0 f_1 f_2$, Youden's $J = R_{\mathrm{tot}} - F_{\mathrm{tot}}$, and screening overhead $\mathrm{OH} = c_0 + q_1 c_1 + q_2 c_2$. The cascade strictly reduces cost per certified winner below blind Tier 3 ($c_3 / \pi$) **if and only if**:
$$\frac{\mathrm{OH} + q_3 c_3}{\pi R_{\mathrm{tot}}} \;<\; \frac{c_3}{\pi} \;\Longleftrightarrow\; (1 - \pi)\,J\,c_3 \;>\; \mathrm{OH}, \qquad \mathrm{Leverage} = \frac{R_{\mathrm{tot}}\,c_3}{\mathrm{OH} + q_3 c_3}.$$
**Anti-Proxy Waste Theorem:** Whenever a surrogate gate is inverted ($J \le 0$, as with scalar `val_128_comp` on the saturated `< 10 GiB` frontier), `(1 - π) J c₃ ≤ 0 ≤ OH`, so screening **provably wastes dollars per certified winner** (`Leverage ≤ 1.0`, `savings_pct ≤ 0%`).

### 4.5 The Master Predictive Equation (`Nagi-PI`) & Certified Ranking Envelope (`T18e`)

Define the 4-channel composite risk index (`nagiPI` in `theorem18e_nagi_pi_identifiability_envelope`) and model-specific identifiability envelope $U(m) = b_G(m) + b_{\mathrm{Attr}}(m)$ (Goodhart / off-support uncertainty $b_G$ plus autoregressive attractor/horizon uncertainty $b_{\mathrm{Attr}}$):
$$\mathrm{Nagi\text{-}PI}(m) = w_1\, d_{\mathrm{mw}}(m) + w_2\, d_{\mathrm{long}}(m) + w_3\, h_{\mathrm{haz}}(m) + w_4\, \Phi_{\mathrm{donor}}(m), \qquad \bigl|R(m) - \mathrm{Nagi\text{-}PI}(m)\bigr| \le U(m) = b_G(m) + b_{\mathrm{Attr}}(m),$$
where:
- $d_{\mathrm{mw}}$: margin-weighted multi-channel `--jinja` divergence (`val_128` + Top-2 margin criticality),
- $d_{\mathrm{long}}$: long-horizon tail divergence (`val_long_2048` `[1024, 2048)` + `beta_top10` logit-scale integrity),
- $h_{\mathrm{haz}}$: autoregressive exit-hazard / loop attractor risk (measured directly by Tier 2 OOD/stress rollouts),
- $\Phi_{\mathrm{donor}}$: structural donor & guard-fragmentation penalty (`donor_count`, `ffn_donors`, `nope_donors`, deployed-oracle `matrix_win_rate`, saturated `opkl_steps`).

For any two candidates $m_1, m_2$ with combined envelope $U_{12} = U(m_1) + U(m_2)$ and score gap $\Delta\widehat{\mathrm{PI}}_{12} = \mathrm{Nagi\text{-}PI}(m_1) - \mathrm{Nagi\text{-}PI}(m_2)$:
- **Certified Rank (`CERTIFIED_RANK`):** $\bigl|\Delta\widehat{\mathrm{PI}}_{12}\bigr| > U_{12} \implies$ true ordering is guaranteed across all admissible residuals ($|\eta_G| \le b_G, |\eta_{\mathrm{Attr}}| \le b_{\mathrm{Attr}}$) with margin at least $|\Delta\widehat{\mathrm{PI}}_{12}| - U_{12} > 0$ (e.g., $\Delta\widehat{\mathrm{PI}}_{12} > U_{12} \implies R_2 < R_1$).
- **Unidentifiable (`UNIDENTIFIABLE_REQUIRES_LIVE_EVAL`):** $|\Delta\widehat{\mathrm{PI}}_{12}| \le U_{12} \implies$ an explicit admissible adversarial residual $(\eta_1, \eta_2) = (\mp U_1, \pm U_2)$ ties or flips the true ranking—mandating Tier 3 live evaluation. Zero-gradient compilation (`b_G → 0`) plus Tier 2 execution (`b_Attr' < b_Attr`) strictly contracts $U_{12} \to U'_{12}$, whereas omitting any of the four channels strictly inflates $U_{12}$ by $+w_k c_k$.

---

## 5. Complete Dollar Forensics & Honest Retrospective Backtest (`36` Ledgers, `115` Jobs)

### 5.1 Audited Modal GPU Spend Breakdown (`part_3_dollar_forensics`)

| Scope | Ledgers | Jobs (Reconciled / Unrec.) | Reconciled USD | Unreconciled Wall-Est. USD | **Effective Total USD** | Compile & Prep (%) | Expensive Live Eval (%) | Cheap Diag / Canary / OOD (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Primary (`E18a → Crown 5`)** | `18` | `64` (`61` / `3`) | **`$94.4047`** | `$4.9638` | **`$99.3685`** | `$40.5430` (`40.80%`) | `$47.3388` (`47.64%`) | `$11.4867` (`11.56%`) |
| **Historical (`E11 → E17`, `s45..s62`)** | `18` | `51` (`49` / `2`) | `$50.8204` | `$1.3322` | `$52.1526` | `$37.0735` (`71.09%`) | `$13.7135` (`26.29%`) | `$1.3656` (`2.62%`) |
| **Combined (`E11 → Crown 5`)** | **`36`** | **`115`** (`110` / `5`) | **`$145.2251`** | **`$6.2960`** | **`$151.5211`** | **`$77.6165` (`51.22%`)** | **`$61.0523` (`40.29%`)** | **`$12.8523` (`8.48%`)** |

*The 5 unreconciled jobs (transparent wall-clock or expected-cost estimates from exact ledger timestamps):* `eval_v2_e18b` (`$1.9126`), `crown5_ruler_nagi_v1` (`$1.5244`), `crown5_ruler_unsloth_v1` (`$1.5268`), `post_rco_unsloth_t234_v2` (`$0.8167`), and failed `prep_cdq_1m_v1` (`$0.5155`).

**Key Cost Realities:**
- On the modern `E18a → Crown 5` campaign, **expensive live evaluation (`$47.34`, `47.64%`) exceeded compilation/prep (`$40.54`, `40.80%`)**—dominated by `Gold n=3` (`$24.84`, `11` jobs), `Crown 5 External` (`$13.57`, `8` jobs), and `Gold n=5` delta (`$4.81`, `2` jobs).
- Meanwhile, the shipped 2-bit SOTA champion **`E22-S2`** compiled in just **`16.9 min` billed H200 (`18.2 min` wall) / `$1.6097`** on 1× H200 with zero gradient OPKL, whereas saturated-regime Stage 3 OPKL (`$16.13` primary + `$7.20` historical = `$23.33`) + Stage 3B GRPO (`$2.09`) + dedicated LongCoT/hazard prep burned over `$30` without beating `E22-S2`.

### 5.2 Retrospective Gate Backtest (`0` False Kills Across All `5/5` Winners)

Protected winners (`0` false kills in every scenario): **`E08, E09, E10, E17 (greedy-only), E22-S2`** (plus `Crown 5-Suite` validation of `E22-S2` and `Unsloth` reference baselines).

| Scope & Backtest Mode | Jobs Blocked | Saved Reconciled USD | **Saved Effective USD** | % of Total Effective | % of Expensive Eval Spend | False Kills |
|---|---:|---:|---:|---:|---:|---:|
| **Primary 18 (`E18a–Crown5`) — Mode A (Eval-Only, keep `E20`)** | 7 | `$11.6778` | `$13.5904` | `13.68%` | `28.71%` | **0** |
| **Primary 18 (`E18a–Crown5`) — Mode A (Eval-Only, strict)** | 8 | `$14.7094` | `$16.6220` | `16.73%` | `35.11%` | **0** |
| **Primary 18 (`E18a–Crown5`) — Mode B (Full Sat-OPKL + Eval, keep `E20`)** | 20 | `$36.2923` | **`$38.2049`** | **`38.45%`** | `28.71%` | **0** |
| **Primary 18 (`E18a–Crown5`) — Mode B (Full Sat-OPKL + Eval, strict)** | 25 | `$45.2731` | **`$47.1857`** | **`47.49%`** | `35.11%` | **0** |
| **Full 36 (`E11–Crown5`) — Mode A (Eval-Only, keep `E20`)** | 14 | `$18.1668` | `$20.0794` | `13.25%` | `32.89%` | **0** |
| **Full 36 (`E11–Crown5`) — Mode A (Eval-Only, strict)** | 15 | `$21.1984` | `$23.1110` | `15.25%` | `37.85%` | **0** |
| **Full 36 (`E11–Crown5`) — Mode B (Full Sat-OPKL + Eval, keep `E20`)** | 35 | `$51.2288` | **`$53.9581`** | **`35.61%`** | `32.89%` | **0** |
| **Full 36 (`E11–Crown5`) — Mode B (Full Sat-OPKL + Eval, strict)** | 40 | `$60.2096` | **`$62.9389`** | **`41.54%`** | `37.85%` | **0** |

> **Hindsight vs. Prospective Transfer Disclaimer (Mandatory):** The `$38.20–$47.19` (`38.4%–47.5%`) primary and `$53.96–$62.94` (`35.6%–41.5%`) full backtest savings are **in-sample retrospective counterfactuals**, NOT an out-of-sample prospective proof. We could not have known Boundary Laws `#4–#24` before running `E11–E22`: that `$151.52` was the **R&D discovery cost** that purchased these mathematical laws, verified codecs, and screening gates. Their true economic payoff is **prospective**—cutting `35%–45%` of wasted GPU spend on *future* model families (`Qwen4`, `Gemma4`, `Llama4`, `DeepSeek-V4`) where the two-regime boundary and 4-tier cascade are enforced *ex ante* from Day 1.

---

## 6. Actionable 4-Tier Screening Playbook for Future Research Campaigns

Every future quantization candidate MUST pass sequentially through `evaluate_four_tier_screening_gate()` in [`src/predictive_bridge.py`](../src/predictive_bridge.py) before unlocking the next GPU dollar:

### Step 0 — Classify Regime (`UNSATURATED` vs. `SATURATED`)
Run a single baseline `val_128` + plain-text KL check (`~$0.05`):
- **`UNSATURATED`** (`baseline plain KL > 0.10` or `val_128 overall KL > 0.085` or `BF16 headroom > 3 pp`): End-to-end OPKL distillation is high-leverage (e.g., `E01, E08, E09, E10`).
- **`SATURATED`** (`baseline plain KL ≤ 0.10` or `val_128 overall KL ≤ 0.085` or `BF16 headroom ≤ 2–3 pp`): Prioritize **zero-donor bilinear-gauge + Schur-CDQ weight-space compilation** (`E22-S2` template). Default **NO** to gradient OPKL unless justified by a strict Tier 2 OOD win.

### Tier 0 — Structural & GGUF Integrity Audit (`$0.00` CPU)
**Hard Kill Gates (any violation $\Rightarrow$ immediate `KILL`):**
1. **QType Inventory (`Law #2`):** Assert silent fallback (e.g., `IQ4_NL` on non-256-divisible dims) `≤ 5.0%` of weights; verify exact byte size `≤ budget` and valid `general.file_type` (`19` for `IQ2_XXS`, never `32`).
2. **Zero Contamination (`Issue #1`):** Programmatically assert `0` boilerplate-aware 8-gram overlaps between calibration/rollout prompts and every eval benchmark.
3. **Native Template Delimiters (`Law #24`):** Parse exit/channel token IDs directly from `chat_template.jinja` (never hard-code generic Harmony tags).
4. **Donor & Deployed-Oracle Safety (Saturated Regime):**
   - `ffn_donors == 0` (**Law #11** — hard ban).
   - Deployed-stream `hv_q` CDQ win rate `≥ 0.95` (**Laws #13–#14** — blocks guard fragmentation).
   - **Recommended Production Default:** `strict_zero_donor = True` (`donor_count == 0`, `nope_donors == 0`, **Laws #17, #21**).

### Tier 1 — Multi-Channel `--jinja` KL + Margin + `beta_top10` Gate (`~$0.05` GPU)
**Hard Kill Gates (any violation $\Rightarrow$ immediate `KILL`):**
1. **Step-0 Parity:** `verify_logits` Top-1 match `3/3` and `max_lp_diff ≤ 0.05` against stock `llama-server`.
2. **Multi-Channel Simplex Non-Regression (`Laws #7–#9`):** Strict improvement on `val_128` composite KL with **zero** regression on `FineWeb` OOD KL, native `--jinja` control-token KL, or Top-2 margin.
3. **Logit-Scale Integrity (`Law #15`):** `beta_top10` delta vs. baseline `≥ -0.010` on every domain (`FineWeb`, `STEM`, `Math`, `Code`, `Sci`).
4. *Fast-Track Rule (`UNSATURATED` only):* Candidates passing Tier 0 + Tier 1 with no loop regression may promote straight to Tier 3.

### Tier 2 — Zero-Leak OOD & Stress Rollout Gate (`$0.37–$0.80` lean / `$1.10–$1.32` full 192-gen)
*Mandatory for all `SATURATED` OPKL candidates (`opkl_steps > 0`) and strongly recommended (`require_tier2_on_saturated = True`) for all saturated Stage-2 builds:*
1. Run zero-leak OOD Math + Code stress rollout (`64–128` lean gens or `192`-gen `suite.json`, `max_tokens = 4096`) + `he_145`/`he_39`-style loop canary.
2. **Hard Kill Gates (`Laws #16, #21, #23`):**
   - `ood_acc ≥ baseline_ood_acc` (block any OOD regression—immediately catches `E21-S2-L23/18SWA`, `E21-C1/C2`, `E22-3A`).
   - `ood_loops ≤ baseline_ood_loops` and `0` uncensored runaway motif spirals (fail-closed on deadline timeouts, **Law #18**).

### Tier 3 — Gold Paired & External Certification (`$3.00–$15.00` GPU)
Only `PROMOTE` candidates reaching Tier 3 earn full paired `Gold n=3/n=5` (`T = 0.6`, `max_tokens = 8192`, `100%` fail-closed coverage) and official external suites (`Crown 5-Suite`: `llama-perplexity` PPL+KLD, `EvalPlus`, `LiveCodeBench`, `RULER`, `IFEval`). Before dispatching Tier 3, call `two_regime_phase_check()` to confirm `n_prompts` and `k_samples` clear $N_{\mathrm{crit}}$ for the expected delta inside the BF16 ceiling—and never use a non-target proxy to claim victory inside `U₁₂`.
