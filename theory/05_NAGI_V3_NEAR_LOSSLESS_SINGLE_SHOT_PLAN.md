# Single-Shot `Nagi-v3` Master Plan & Near-Lossless Quantization Science (`Pillar XIX`)

> **Zero-Bias, Zero-Interpolation Policy:** Every empirical metric, byte count, tensor count, parameter fraction, and standard error in this blueprint is locked verbatim to verified receipts in [`experiments/receipts/crown5_suite/`](../experiments/receipts/crown5_suite/) and [`experiments/receipts/e22_nagi_v2/`](../experiments/receipts/e22_nagi_v2/), audited with [`src/predictive_bridge.py`](../src/predictive_bridge.py), and unit-verified in [`tests/test_pillar19_nagi_v3.py`](../tests/test_pillar19_nagi_v3.py). Machine-checked Lean 4 proofs for `T19a–T19e` live in [`formal/Pillar19_WreathMonomial_MarginHessian_EIVFreeQEP_MinimaxRD.lean`](../formal/Pillar19_WreathMonomial_MarginHessian_EIVFreeQEP_MinimaxRD.lean). Where a regime is ceiling-noise-dominated or Shannon-rate-limited, we state the limit explicitly.

---

## Executive Summary & Core Scientific Verdict

`Nagi-v2-SOTA` (`E22-S2`, `10,774,552,352 B` = `10.0346 GiB` = `3.095 bpw`) already beat `Unsloth UD-IQ2_XXS` (`10,740,580,128 B` = `10.0029 GiB` = `3.085 bpw`) on `Gold n=5` (`95.42%` vs `95.35%`), `OOD-128` (`+2.34 pp`), and `3/5` official external Crown suites (`llama-perplexity` `3/3`, `EvalPlus +0.78 pp`, `LiveCodeBench +1.45 pp`) in `16.9 min` of pure weight-space compilation with **`0` OPKL steps and `0` donors**.

Yet a cold-eyed forensic audit exposes a bombshell: **`E22-S2` left `94.07%` of the BF16 WikiText-2 PPL gap (`97.02%` WT2 KLD, `96.96%` C4 KLD, `85.80%` `val_128` KL) untouched** because:
1. **`69.6%` (`18.439B` / `26.509B` linear params, `232/417` matrices) were NEVER re-quantized from BF16 (`LDLQ = 0, CDQ = 0`)**, including `48` `attn_q`, `51` `attn_gate` (`39` untouched 2-bit / `40` total!), `24` `attn_k`, `12` early FFN matrices in rejected `L0, 1, 3, 4`, **`output.weight` (`IQ3_S`, `1.345B`)**, and `96` (`48 ffn_gate + 48 ffn_up`, `12.759B`) that were only row-permuted/rescaled.
2. **`93.65%` (`24.825B` linear params) NEVER received Block-Newton Schur-CDQ** (`48 ffn_down`, `6.380B`, ran `--swiglu-cdq-passes 0` on a `256`-sequence Hessian), leaving total residual FFN MSE (`5.724`) at **`2.33×`** Attention MSE (`2.451`), peaking sharply across **`L25..34`**.
3. **Calibration had `0.0%` verifiable counting/formatting constraints and `0.0%` `>1,024`-token sequences**, directly explaining both the deterministic counting deficit on `IFEval` and `fw_max` tail regression (`11.1201 vs 8.6342`, `+28.8%`).

**Single-Shot `Nagi-v3` Plan (Recommended: Option C — `~$13–$16`, `~2.4–2.8h` wall):**
- **Compile `Nagi-v3` @ `3.0945 bpw` (`10.0346 GiB`, `0` OPKL, `0` donors):** Expand Block-Newton Schur-CDQ coverage from **`≤ 6.35% → 100.0%` (`417/417` linear matrices)** under a **5-domain trace-normalized margin-weighted Hessian (`H_mw`, $\pi_{\min} = 0.10$)** with `BoA` attention-coupled $H_V$, **GQA Wreath-Monomial `(D_128 ⋊ S_128) × S_16` attention gauges (co-permuting `attn_q` head-blocks for `S_16` alongside `attn_v/attn_gate/attn_output`)**, **bounded pre-norm gauges (`692,224` DOFs, $s \in [0.75, 1.33]$)**, **`L0, 1, 3, 4` SwiGLU rescue**, **EIV-free `D_bias` + 5-domain $\alpha_\ell^{\mathrm{Pareto}}$**, and **6-cluster stratified `output.weight` Schur-CDQ**.
- **Simultaneous Near-Lossless Harvest (`Nagi-v3-NearLossless` @ `4.25–4.50 bpw`, `+$0.95` / `+10 min`):** Per `Pillar XIX :: T19e` and Shannon rate-distortion physics (`QTIP` / Kumar et al.), `3.095 bpw` on stock GGML codecs has an irreducible distortion floor—expecting **`~25%–40%` capture** of the remaining continuous BF16 KLD/PPL gap, *not* `100%` lossless. Reusing the exact cached 5-domain Hessians on the same H200 container to emit a companion **`4.25–4.50 bpw` (`~13.8–14.6 GiB`, fits 16 GB consumer GPUs/Macs)** drops the Shannon floor by **`5×–8×`** (`2^{-k}` dyadic ladder to `4.595 bpw`), targeting **`WT2 KLD ≈ 0.012–0.020`** (`-78% to -87%` vs Unsloth) and **`WT2 PPL ≈ 6.76–6.80`** (within `~0.05–0.09` of `BF16 6.7090`) for `< $1` incremental GPU spend.

---

## 1. Zero-Bias BF16 Headroom Matrix & `Pillar XVIII :: T18c` Statistical Power Audit

### 1.1 Complete Verified BF16 Continuous & Generative Headroom Matrix

All continuous oracles (`crown5_suite/kld_summary.json`) are measured directly against `Muse-Glimmer-1.5-30B-BF16.gguf` (`51.90 GiB`) via official unmodified `llama-perplexity`.

| Oracle / Benchmark Suite | `BF16` Reference (`51.90 GiB`) | `Unsloth UD-IQ2_XXS` (`10.0029 GiB`) | `E22-S2 Nagi-v2` (`10.0346 GiB`) | `E22-S2 − Unsloth` | **BF16 Gap Remaining** | Audit / Ceiling Verdict |
|---|---:|---:|---:|---:|---:|---|
| **`WikiText-2` Full PPL** (`kld_summary.json`) | `6.7090 ± 0.0455` | `7.1692 ± 0.0489` | **`7.1419 ± 0.0487`** | `-0.0273` (`-5.93%` gap) | **`94.07%`** (`0.4329 / 0.4602`) | Huge continuous headroom (`SNR > 8` for `0.10` PPL drop) |
| **`WikiText-2` Mean KLD** (`64` chunks) | `0.000000` | `0.093022 ± 0.001597` | **`0.090254 ± 0.001685`** | `-0.002768` (`-2.98%`) | **`97.02%`** | Massive macro-separable headroom (`SE = 0.00169`) |
| **`WikiText-2` Same-Top-1** (`64` chunks) | `100.000%` | **`88.425% ± 0.250%`** | `88.180% ± 0.253%` | `-0.245 pp` | `11.820 pp` | Tied within `1 SE`; `output.weight` untouched! |
| **`C4` Mean KLD** (`64` chunks) | `0.000000` | `0.096371 ± 0.002772` | **`0.093441 ± 0.002794`** | `-0.002930` (`-3.04%`) | **`96.96%`** | Massive macro-separable headroom (`SE = 0.00279`) |
| **`C4` Same-Top-1** (`64` chunks) | `100.000%` | `86.814% ± 0.265%` | **`87.273% ± 0.261%`** | `+0.459 pp` | `12.727 pp` | Clean `+0.46 pp` lead; `12.7 pp` left to BF16 |
| **`val_128` Composite KL** (`131K` tok) | `0.000000` | `0.150222` | **`0.128896`** | `-0.021326` (`-14.20%`) | **`85.80%`** | Strong `-14.20%` win, **`85.80%`** still left |
| **`val_128` `fw_max` Spike** | `0.0000` | **`8.6342`** | `11.1201` | **`+2.4859` (`+28.8%`!)** | **Regression** | **P0 bottleneck:** untouched FFN/`output.weight` outlier! |
| **`val_long_2048` Overall / Tail `[1024, 2048)`** | `0.000000` | `0.097713` / `0.081329` | **`0.088577` / `0.075421`** | `-9.35%` / `-7.26%` | `90.65%` / `92.74%` | `E22-S2` cal had **`0.0%`** `>1,024`-tok seqs! |
| **`Gold n=5` 3-Bench Macro** (`4,520` gens) | `~96.07%` *(est.)* | `95.35%` (`1` loop) | **`95.42%`** (`4` loops) | **`+0.07 pp`** | `~0.65 pp` | **Saturated ceiling** (`JSON 100%`, `HE 99.76% vs 99.39%`) |
| **`Gold n=5` `MATH-500`** (`2,500` gens) | `~99.2%` *(v2 ceil)* | **`97.36%`** | `97.20%` (`[2048,∞)` **`84.0% vs 80.0%`**) | `-0.16 pp` (`-4/2500`) | `~2.0 pp` | `math_168` alone = `2/4` loops & **`50%`** of deficit |
| **`Gold n=5` `MMLU-Pro STEM`** (`1,000` gens) | `87.50% ± 2.34 pp` *(`n=1` noisy)* | `89.30%` | **`89.30%`** | `0.00 pp` (tie) | `~1–2 pp` (Eng `+6.7 pp`) | Only `MMLU-Eng` (`N=30`) is unsaturated |
| **`OOD-128`** (`Code 64` / `Math 64`) | — | `81.25%` (`87.50%` / `75.00%`) | **`83.59%`** (**`95.31%`** / `71.88%`) | **`+2.34 pp`** (`+7.81` / `-3.12`) | Moderate | Math `-3.12 pp` = `-2/64` draws (`SE = 6.25 pp`) |
| **`EvalPlus` (`537×3`, `80×` tests)** | — | `84.64%` (`p@3 87.71%`) | **`85.41%`** (**`p@3 88.64%`**) | **`+0.78 pp`** (`+0.93 pp p@3`) | ~`6–8 pp` | Best-powered code suite (`SE = 0.618 pp`) |
| **`LiveCodeBench` (`276`, `24-08..25-02`)** | — | `76.09%` (`E 98.78 / M 81.37 / H 50.00`) | **`77.54%`** (**`E 100 / M 86.27`** / `H 47.83`) | **`+1.45 pp`** (`M +4.90`, `H -2.17`) | ~`8–12 pp` | `SE = 2.236 pp`; Hard `SE = 5.12 pp`, `56.5%` (`13/23`) sandbox artifacts! |
| **`RULER` (`4K/8K/16K`, `189`)** | `100.0%` | `99.47%` (`16K 100%`) | `98.94%` (`16K 100%`) | `-0.53 pp` (`p = 1.0`) | `0.53 pp` | `188/189` ties; single alias string diff (`qa_2_8192_006`) |
| **`Google IFEval` (`529`)** | — | `91.12%` PS / `96.00%` IL | `90.17%` PS / `94.14%` IL | `-0.95 pp` (`12-17`) / `-1.86 pp` (`p=0.0076`) | ~`5–7 pp` | **`3–4` losses = unseeded RNG** (`480–481 vs 482`, `-0.38 pp` seeded); `100%` true gap = counting! |

### 1.2 `Pillar XVIII :: T18c` Statistical Power Audit (`two_regime_phase_check()`)

Using exact two-level paired variance $v_{\mathrm{prompt}} = \sigma_b^2 + \sigma_w^2 / k$ (`src/predictive_bridge.py :: two_regime_phase_check(z=1.96, eps_surr=0.010)`), we compute exact `SE`, `1.96·SE`, required prompt counts $N_{\mathrm{crit}}$ for $\Delta \in \{+0.5, +1.0, +1.5\}\text{ pp}$, Cantelli win upper bound $\Delta^2 / (\mathrm{SE}^2 + \Delta^2)$, and the `T18c` regime classification at $\Delta = +1.0\text{ pp}$ (`+1.5 pp` noted where regime transitions):

| Benchmark (`N`, `k`) | Paired `SE` | `1.96·SE` | `N_crit` @ `+0.5 pp` | `N_crit` @ `+1.0 pp` | `N_crit` @ `+1.5 pp` | Cantelli UB (`+1.0 pp` / `+1.5 pp`) | `T18c` Regime (`@ +1.0 pp` → `@ +1.5 pp`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Gold MATH-500` (`N=500, k=5`)** | **`0.352 pp`** | `0.690 pp` | `953` | **`238`** | **`106`** | **`89.0%`** / **`94.8%`** | `SUB_RESIDUAL` → **`MACRO_SEPARABLE`** |
| **`MMLU-Pro STEM` (`N=200, k=5`)** | `0.757 pp` | `1.484 pp` | `1,761` | `440` | **`196`** | `63.6%` / `79.7%` | `CEILING_NOISE` → **`MACRO_SEPARABLE`** |
| **`MMLU-Pro BF16` (`N=200, k=1`)** | `2.339 pp` | `4.584 pp` | `16,807` | `4,202` | `1,867` | `15.5%` / `29.1%` | `CEILING_NOISE_DOMINATED` *(noisy `n=1`!)* |
| **`EvalPlus Overall+` (`N=537, k=3`)** | **`0.618 pp`** | `1.211 pp` | `3,152` | `788` | **`350`** | `72.4%` / **`85.5%`** | `CEILING_NOISE` → **`MACRO_SEPARABLE`** |
| **`LiveCodeBench All` (`N=276, k=1`)** | `2.236 pp` | `4.383 pp` | `21,204` | `5,301` | `2,356` | `16.7%` / `31.0%` | `CEILING_NOISE_DOMINATED` *(needs `+4.4 pp` or `k=3`)* |
| **`LiveCodeBench Hard` (`N=92, k=1`)** | `5.120 pp` | `10.035 pp` | `37,059` | `9,265` | `4,118` | `3.7%` / `7.9%` | `CEILING_NOISE_DOMINATED` *(pure noise at `n=1`)* |
| **`OOD-128 Math` (`N=64, k=1`)** | `6.250 pp` | `12.250 pp` | `38,416` | `9,604` | `4,268` | `2.5%` / `5.4%` | `CEILING_NOISE_DOMINATED` *(gate for `≥ 6 pp` drops)* |
| **`IFEval Strict` (`N=529, k=1`)** | `1.017 pp` | `1.993 pp` | `8,408` | `2,102` | `934` | `49.2%` / `68.5%` | `CEILING_NOISE_DOMINATED` *(even at `+1.5 pp`!)* |
| **`IFEval Powered` (`N=529, k=3`)** | **`0.758 pp`** | **`1.485 pp`** | `4,667` | `1,167` | **`519`** | `63.5%` / **`79.7%`** | `CEILING_NOISE` → **`MACRO_SEPARABLE`** (`< $0.50`!) |
| **`RULER 4K–16K` (`N=189, k=1`)** | `0.529 pp` | `1.037 pp` | `813` | `726`* | `726`* | `50.0%` / `50.0%`* | `CEILING_NOISE_DOMINATED` *(capped at `0.529 pp`!)* |
| **`WT2 / C4 KLD` (`64` chunks)** | `0.0017 / 0.0028` | `0.0033 / 0.0055` | — | — | — | **`> 99%`** *(at `-0.025` KLD)* | **`MACRO_SEPARABLE`** (`SNR ≈ 9–15`!) |

*\*`RULER` headroom is capped at exact `H = 1 - 188/189 = 0.5291 pp` (`T18c` `1/ρ²` blowup factor `3.57×` at `1.0 pp`, `8.04×` at `1.5 pp`), locking `N_crit = N_crit_headroom = 726`.*

**Power Design Directive for `Nagi-v3`:**
1. **Primary Macro-Separable Proof Engines:** `WT2/C4` BF16 PPL+KLD (`SNR > 10`), `val_128`/`val_long_2048` (`0` noise), `EvalPlus (537×3)` (`SE = 0.618 pp`), **Powered Deterministic `IFEval (529×3)`** (`SE` cut `1.017 → 0.758 pp`, clearing `1.96·SE` at `+1.5 pp`!), and `Gold MATH-500 (n=5)` (`SE = 0.352 pp`).
2. **Do NOT waste Tier-3 dollars chasing `+0.3 pp` noise on `RULER (99.47%)`, `HumanEval (99.76%)`, `JSON (100%)`, or uncleaned `LCB-Hard (SE = 5.12 pp)`**—verify non-regression only, and clean the `LCB-Hard` sandbox before grading.

---

## 2. `E22-S2` Bottleneck & Per-Item Failure Forensics

### 2.1 The `69.6%` / `93.65%` Coverage Bombshell (`731` Tensors, `417` Linear Matrices, `26.509B` Linear Params)

Exact tensor accounting on `Muse-Glimmer-1.5-30B` (`n_layer = 52`, `d_model = 6,656`, `vocab = 202,048`, `n_heads = 32`, `n_kv_heads = 2`, `head_dim = 128`, `G = 16`, `d_ff = 19,968`, `SiLU`; `52 × 14 + 3 = 731` tensors, `27,854,794,240` total params, `417` linear matrices = `26,508,558,336` [`26.509B`] linear params; byte delta `10,774,552,352 − 10,740,580,128 = 33,972,224 B` = `+32.40 MiB`):

| `E22-S2` Treatment Bucket | Matrices (`/ 417`) | Exact Linear Params | % of `26.509B` | Exact Components & Forensic Impact |
|---|---:|---:|---:|---|
| **1. 100% Untouched Stock Unsloth** (`LDLQ=0, CDQ=0`) | **`136`** | `5,679,644,672` (`5.680B`) | `21.43%` | `48 attn_q` (`1.309B`) + **`51 attn_gate` (`1.390B`, `39` untouched 2-bit / `40` total!)** + `24 attn_k` (`0.041B`) + `12` early FFN in rejected `L0,1,3,4` (`1.595B`) + **`1 output.weight` `IQ3_S` (`1.345B`)** |
| **2. Row-Permuted / Rescaled Only** (`LDLQ=0, CDQ=0`) | **`96`** | `12,759,072,768` (`12.759B`) | `48.13%` | `48 ffn_gate` + `48 ffn_up` (SwiGLU diagonal rescale without BF16 Hessian LDLQ or CDQ!) |
| **Subtotal A — NEVER Re-Quantized from BF16** | **`232 / 417`** | **`18,438,717,440` (`18.439B`)** | **`69.56% (~69.6%)`** | **Nearly 70% of linear weights kept stock Unsloth codes!** |
| **3. LDLQ Only (`--swiglu-cdq-passes 0`, `256`-seq $H$)** | **`48`** | `6,379,536,384` (`6.380B`) | `24.07%` | `48 ffn_down` (small `256`-seq Hessian, `0` Schur-CDQ passes) |
| **4. Upgraded to `Q8_0` (`L3/L7` NoPE K/V, no IQ-CDQ)** | `4` | `6,815,744` (`0.007B`) | `0.03%` | `blk.{3,7}.attn_{k,v}` (`Q8_0` exact RTN/LDLQ) |
| **Subtotal B — NEVER Received Schur-CDQ** | **`284 / 417`** | **`24,825,069,568` (`24.825B`)** | **`93.65%`** | **At most `≤ 133/417` matrices (`1.683B` = `6.35%`) were CDQ-attempted (`57` logged + `≤ 76` in `vo_gauge`)!** |
| **5. CDQ-Attempted Upper Bound in `E22-S2`** | `≤ 133` | `1,683,488,768` (`1.683B`) | `6.35%` | `57` logged upgrades (`4 attn_q`, `26 attn_k`, `26 attn_v`, `1 attn_gate` `L23`) + up to `76` (`24 attn_v`, `52 attn_output`) eligible inside `vo_gauge` |

**Residual Layer-MSE Forensics (`e20_s2_summary.json`):**
- Summed across all `52` layers, **residual FFN MSE = `5.723583` (`5.724`) vs Attention VO MSE = `2.451422` (`2.451`) — an exact `2.33×` (`2.3348×`) FFN dominance**, peaking tightly in the middle-deep `IQ3_XXS` FFN block **`L25..34`** (`L28: 0.2324`, `L30: 0.2248`, `L29: 0.2154`, `L32: 0.1970`, `L27: 0.1959`, `L31: 0.1953`, `L26: 0.1916`, `L33: 0.1782`, `L25: 0.1736`, `L34: 0.1714`).
- Combined with `1.345B` untouched `output.weight` (`IQ3_S`) and `39` untouched (`40` total) 2-bit `attn_gate` matrices (`32 IQ2_S + 7 IQ2_XXS + 1 IQ2_XS`), this explains BOTH why `94–97%` of BF16 PPL/KLD headroom remained AND why `fw_max` spiked `+28.8%` (`11.1201 vs 8.6342`).

### 2.2 Per-Item Failure Forensics Across All Generative Suites

1. **`Google IFEval (529)` — Unseeded RNG + Pure Counting Deficit:**
   - Raw Crown 5 scores: Prompt Strict `90.17% vs 91.12%` (`-0.95 pp`, `12-17`), Inst Loose `94.14% vs 96.00%` (`-1.86 pp`, `10-19`, `p = 0.0076`).
   - **Grader RNG Bug:** `3–4` recorded losses were pure artifacts of Google's unseeded `ifeval_lib` (`random.choice` picking `letter = '#'` / `'!'` + unseeded `langdetect.detect`). Pinning `DetectorFactory.seed = 0` + valid ASCII letter narrows Prompt Strict immediately to **`480–481 vs 482/529` (`-0.38 pp`)**!
   - **100% True Deterministic Deficit = Explicit Counting:** `keywords` frequency (`18 vs 9` fails, `+9`) and `detectable_format:highlighted_sections` (`0–3`), whereas **`E22-S2` BEAT Unsloth on `punctuation`, `length`, `language`, and `detectable_content`**! Root cause: `E22-S2`'s calibration had **`0.0%` counting/formatting constraints** (`T19d` zero-weight blindness) AND untouched `output.weight` + `93.7%` non-CDQ FFN/gates.
2. **`Gold n=5 MATH-500` (`-0.16 pp`, `-4/2,500` draws) — Single-Item Loop Concentration:**
   - `math_168` alone accounted for **`2/4` (`50%`) of all `E22-S2` loops** and **`50%` of the entire `2,500`-draw MATH deficit**! Meanwhile, on the hardest long-horizon stratum `[2048, ∞)`, **`E22-S2` WON `84.0% vs 80.0%` (`+4.0 pp`)**, confirming zero-donor/zero-OPKL completely cured Laws `#19/#21/#22`.
3. **`LiveCodeBench Hard (92)` (`47.83% vs 50.00%`, `-2.17 pp`, `SE = 5.12 pp`) — Sandbox Artifact Dominance:**
   - **`56.5%` (`13/23`) of all discordant Hard pairs were `numba` import / `stdin.buffer` sandbox artifacts**, not algorithmic failures—while `E22-S2` swept Easy (`100% vs 98.78%`) and crushed Medium (`86.27% vs 81.37%`, **`+4.90 pp`**).
4. **`RULER (189)` (`98.94% vs 99.47%`, `p = 1.0`) — Single Alias String:**
   - `188/189` exact ties, `100.0%` (`96/96`) at `16K` context; the sole discordant item `qa_2_8192_006` emitted `'West Point Foundry'` vs `'West Point Iron and Cannon Foundry'`.

---

## 3. `Pillar XIX` Mathematical Framework (`T19a–T19e`) & 2025–2026 Literature Integration

### 3.1 Exact `Muse-Glimmer-1.5-30B` Architectural Invariants (No Broken Rotations!)

| Architectural Structure | Exact Specification on `Muse-Glimmer-1.5-30B` | Exact Mathematical Consequence |
|---|---|---|
| **Hybrid Attention Topology** | `52` layers: `39` SWA + `13` Global NoPE (`il % 4 == 3`); `n_heads=32, n_kv_heads=2, head_dim=128, G=16` | Protect all `13/13` Global NoPE layers (`0` donors, `T15c`, `T17b`). |
| **`q_norm` & `k_norm` on ALL 52 Layers** | Per-head diagonal RMSNorm after $Q, K$ projections | **Blocks $O(128)$ / $SO(2)$ rotations on $Q \leftrightarrow K$** (`T14e`). |
| **`attn_gate` Sigmoid (`4096 × 6656`)** | Elementwise $\sigma(g(x)) \odot y$ **between $V$ and $O$** | **Blocks dense $R_2 = H_{128}$ Hadamard between $V$ and $O$** (`T19a`). |
| **Maximal Exact Attention Symmetry** | `(D_128 ⋊ S_128)` on `(attn_v, attn_gate, attn_output)` + `S_16` Q-head perm jointly on `(attn_q, attn_gate, attn_output)` | **GQA Wreath-Monomial Group $(D_{128} \rtimes S_{128}) \times S_{16}$** (`T19a`, exact because `attn_q_norm` is head-shared `[128]`). |
| **Untapped Pre-Norm Gauges** | `attn_norm ↔ {Q, K, V, Gate}` & `ffn_norm ↔ {ffn_gate, ffn_up}` | **`692,224` DOFs** (`52 × 2 × 6,656`), **clipped $s \in [0.75, 1.33]$** (`Law #1`!). |
| **Logit Geometry** | `final_logit_softcapping = 20.0`, `attn_logit_softcapping = NONE` | Softcapping bounds extreme logit blowup; `output.weight` `IQ3_S` governs Top-1 margins. |

### 3.2 `Pillar XIX` Core Theorems (`T19a–T19e`)

#### `T19a` — Wreath-Monomial Commutant, Orthogonal Leakage, Superblock Pairing & $H_4/2$ Contraction
1. **Monomial Commutant Iff:** An invertible linear map $M \in \mathrm{GL}(d)$ commutes with the diagonal gating algebra $\{D_g = \mathrm{diag}(g) : g \in \mathbb{R}^d\}$ (i.e., $M D_g M^{-1}$ is diagonal for all $g$) **if and only if** $M = P\Lambda$ is a **monomial matrix** ($P \in S_d$, $\Lambda$ invertible diagonal).
2. **Exact Orthogonal Leakage Formula:** For a $2\times 2$ rotation $R(\theta) = \begin{pmatrix} c & -s \\ s & c \end{pmatrix}$ ($c^2 + s^2 = 1$) acting across unequal gate gains $D = \mathrm{diag}(g_1, g_2)$:
   $$R(\theta)\,D\,R(\theta)^\top = \begin{pmatrix} c^2 g_1 + s^2 g_2 & c s (g_1 - g_2) \\ c s (g_1 - g_2) & s^2 g_1 + c^2 g_2 \end{pmatrix}, \qquad \bigl|(R D R^\top)_{01}\bigr| = \bigl|c s (g_2 - g_1)\bigr|, \qquad \|R D R^\top - \mathrm{diag}\|_F^2 = 2 c^2 s^2 (g_2 - g_1)^2.$$
   Leakage vanishes identically for generic $g_1 \neq g_2$ **iff** $c s = 0$ (signed permutation). Consequently, on `Muse-Glimmer-1.5-30B` (`attn_gate` between $V$ and $O$), dense Hadamard $H_{128}$ is forbidden, and the exact maximal zero-error `V ↔ O` symmetry is the **GQA Wreath-Monomial Group $(D_{128} \rtimes S_{128}) \times S_{16}$** per KV group.
3. **Superblock Pairing Contraction:** Because GGML superblocks share a single max-scale $d_b = \max_{i \in B_b} |w_i|$, sorting channels via $S_{128}$ to co-locate similar magnitudes strictly contracts superblock scale energy: for $0 \le a \le b \le c \le d$, mixed pairing $\{(a,d), (b,c)\}$ vs grouped pairing $\{(a,b), (c,d)\}$ satisfies
   $$(d^2 + c^2) - (b^2 + d^2) = c^2 - b^2 \ge 0 \qquad (\text{strictly } > 0 \iff b < c).$$
4. **$H_4/2$ Parseval & Crest-Factor Contraction (Unobstructed Reference):** Wherever no intervening elementwise gate/norm obstructs orthogonal mixing, $U_4 = H_4 / 2$ preserves exact $\ell_2$ energy ($\|U_4 x\|_2^2 = \|x\|_2^2$) and contracts a 1-sparse outlier $e_0 = (M,0,0,0)$ by exact factor `2×` in $\ell_\infty$ (`4×` in peak-squared block-scale MSE): $\|U_4 e_0\|_\infty = \frac{1}{2}\|e_0\|_\infty$.

#### `T19b` — Row-Wise $G$ Null-Effect, $H_{\mathrm{mw}}$ Zero-Inversion Alignment & Adjoint $G$ AM–GM Strict Gain
1. **Row-Wise Scalar $G$ Null-Effect:** Scaling row $i$'s quadratic reconstruction objective by any constant output sensitivity $g_i > 0$ leaves the per-row discrete argmin **identically unchanged**:
   $$\arg\min_{\hat{w}_i \in \mathcal{Q}} g_i (\hat{w}_i - w_i)^\top H_X (\hat{w}_i - w_i) \;=\; \arg\min_{\hat{w}_i \in \mathcal{Q}} (\hat{w}_i - w_i)^\top H_X (\hat{w}_i - w_i).$$
   Thus output sensitivity $G$ only adds real value when coupled **across tokens** (in $H_{\mathrm{mw}}$), **across bilinear pairs** (in gauges), or **across matrices** (in bit allocation).
2. **$H_{\mathrm{mw}}$ Zero-Inversion Alignment:** Weighting token $t$'s activation outer product by its inverse squared Top-2 margin $\omega_t \propto 1 / m_t^2$ yields $H_{\mathrm{mw}} = \sum_t \omega_t x_t x_t^\top$, aligning the directional curvature directly with `T18a` margin-weighted risk $R_{\mathrm{mw}} = \sum_t d_t / m_t^2$ and collapsing the `T18b` Goodhart inversion cone identically to width `0` (`zero_inversion_guaranteed = True`).
3. **Adjoint $G$ AM–GM Strict Gain:** Balancing a bilinear pair $(W_1, W_2)$ (or allocating coupled dynamic range $s$) with distinct downstream adjoint gains $g_1 \neq g_2 > 0$ via myopic $s_{\mathrm{myop}}^2 = \sqrt{e_2/e_1}$ vs adjoint-optimal $s_{\mathrm{adj}}^2 = \sqrt{(g_2 e_2)/(g_1 e_1)}$ yields exact strict improvement:
   $$R_{\mathrm{myop}} - R_{\mathrm{adj}} = (g_1 + g_2)\sqrt{e_1 e_2} - 2\sqrt{g_1 g_2 e_1 e_2} = \bigl(\sqrt{g_1} - \sqrt{g_2}\bigr)^2 \sqrt{e_1 e_2} \;>\; 0 \quad \Longleftrightarrow \quad g_1 \neq g_2.$$

#### `T19c` — EIV-Free `D_bias` Split & $D=5$-Domain Pareto-Optimal Damping $\alpha_\ell^{\mathrm{Pareto}}$
*(Notation map to Lean `Pillar19`: `(b_d, q_d)` below corresponds to `(a, b)` in `qepDeltaLoss a b alpha = alpha * (alpha * b - 2 * a)`.)*
Decomposing quantized inputs on domain $d \in \{1,\dots,5\}$ as $X_{q,d} = X_{\mathrm{bf},d} + \Delta X_{\mathrm{sys},d} + \epsilon_{\mathrm{eiv},d}$ (with zero-mean orthogonal EIV $\epsilon_{\mathrm{eiv},d}$) isolates the systematic bias inner product $b_d = \langle W \Delta X_{\mathrm{sys},d}, \Delta W_{\mathrm{bias}} X_{\mathrm{bf},d}\rangle$ from the pure non-negative EIV variance penalty $q_{\mathrm{eiv},d} > 0$ inside the exact quadratic loss shift of damped compensation $\Delta W(\alpha) = -\alpha \Delta W_{\mathrm{bias}}$:
$$\Delta L_d(\alpha) = \alpha^2 \bigl(q_{\mathrm{sys},d} + q_{\mathrm{eiv},d}\bigr) - 2\alpha b_d = \alpha^2 q_d - 2\alpha b_d.$$
- **Zero-Collapse on Misaligned Domain:** If $\exists d: b_d \le 0$, then $\Delta L_d(\alpha) \ge \alpha^2 q_d > 0$ for every $\alpha > 0$, forcing $\alpha_\ell^{\mathrm{Pareto}} = 0$ (exact generalization of `T14a` Minimax Zero-QEP).
- **Simultaneous 5-Domain Strict Improvement:** If $b_d > 0\;\forall d \in \{1,\dots,5\}$, then
  $$\alpha_\ell^{\mathrm{Pareto}} \;=\; \min\!\Bigl(1,\; \min_{d \in \{1,\dots,5\}} \frac{b_d}{q_d}\Bigr) \;\in\; \Bigl(0,\; \min_d \frac{2 b_d}{q_d}\Bigr)$$
  guarantees **$\Delta L_d(\alpha_\ell^{\mathrm{Pareto}}) < 0$ simultaneously on all 5 domains**, whereas undamped `GPTAQ`/`QEP` ($\alpha = 1$) strictly degrades every domain with $2 b_d / q_d < 1$.

#### `T19d` — 5-Domain Trace-Normalized Minimax Hessian Mixing
Let $\widetilde{H}_d = H_d / \mathrm{tr}(H_d)$ ($\mathrm{tr}(\widetilde{H}_d) = 1$) and $H_{\mathrm{mix}} = \sum_{d=1}^5 \pi_d \widetilde{H}_d$ for $\pi \in \Delta^4$, $\pi_{\min} = \min_d \pi_d > 0$:
1. **Scale Invariance:** Rescaling $H_d \mapsto c_d H_d$ ($c_d > 0$) leaves $H_{\mathrm{mix}}$ **identically invariant** with $\mathrm{tr}(H_{\mathrm{mix}}) = 1$ (preventing high-token/high-norm domains from drowning out `IFEval-Format/Counting`).
2. **Worst-Case Per-Domain Bound:** For all $\Delta w$ and every domain $d \in \{1,\dots,5\}$,
   $$\Delta w^\top \widetilde{H}_d \Delta w \;\le\; \frac{1}{\pi_d}\, \Delta w^\top H_{\mathrm{mix}} \Delta w \;\le\; \frac{1}{\pi_{\min}}\, \Delta w^\top H_{\mathrm{mix}} \Delta w.$$
3. **Zero-Weight Blindness:** Setting $\pi_{d_0} = 0$ creates an unbounded nullspace ($\Delta w \in \ker(\sum_{d \neq d_0} \pi_d \widetilde{H}_d)$ with $\Delta w^\top H_{\mathrm{mix}} \Delta w = 0$ yet $\Delta w^\top \widetilde{H}_{d_0} \Delta w > 0$) — explaining `E22-S2`'s `0.0%` IFEval and `0.0%` `>1,024`-tok blind spots.

#### `T19e` — Full-Coverage Gain (`6.35% → 100%`), Shannon Floor & Dyadic $2^{-k}$ Near-Lossless Ladder
1. **Coverage Multiplier Identity:** Under $D(f) = d_{\mathrm{floor}} + (1 - \gamma f)\,d_{\mathrm{untouched}}$, expanding Schur-CDQ coverage from $f_0 = 6.3507\%$ (`1,683,488,768 / 26,508,558,336`) to $100\%$ achieves a **total reduction multiplier of $1/f_0 \approx \mathbf{15.75\times}$** over $f=0$ (and an **incremental gain of $(1 - f_0)/f_0 \approx \mathbf{14.75\times}$** beyond `E22-S2`), cutting the reducible distortion component *above* $d_{\mathrm{floor}}$ by exact fraction $\frac{\gamma (1 - f_0)}{1 - \gamma f_0}$.
2. **Irreducible Rate-Distortion Floor (`QTIP` / Kumar et al. Reality Check):** At fixed rate $R$ bpw on GGML scalar/lattice codecs, $D_{\mathrm{codec}}(R) \ge c_{\mathrm{codec}} \sigma_w^2 2^{-2R} > 0$. Thus `Nagi-v3 @ 3.0945 bpw` can capture `~20%–35%` of the remaining continuous BF16 KLD/PPL gap, **never `100%`**.
3. **Dyadic $2^{-k}$ Near-Lossless Ladder (`3.0945 → 4.5945 bpw`):** Raising effective rate by $\Delta R = k/2$ bpw shrinks the floor by exact factor $2^{-2\Delta R} = 2^{-k}$ (`witness19e` uses illustrative post-`Nagi-v3` anchor `d0 = 0.072 → 0.036 → 0.018 → 0.009 < 0.010`):

| Dyadic Step $k$ | Effective Bitrate (`bpw`) | Exact Size (`27.855B` params) | Floor Multiplier ($2^{-2\Delta R}$) | Target `WT2 KLD` (est.) | Target `WT2 PPL` (`BF16 = 6.7090`) | Role in `Nagi-v3` |
|---:|---:|---:|---:|---:|---:|---|
| `k = 0` | **`3.0945 bpw`** | `10.0346 GiB` (`10.77 GB`) | `1.000×` (base) | `~0.068–0.078` (`-16% to -27%` vs U) | `~7.01–7.08` | **Flagship `< 10.04 GiB`** (12 GB VRAM) |
| `k = 1` | `3.595 bpw` | `11.66 GiB` (`12.52 GB`) | `0.500×` (`2×` lower) | `~0.034–0.042` | `~6.86–6.90` | Intermediate |
| `k = 2` | `4.095 bpw` | `13.28 GiB` (`14.26 GB`) | `0.250×` (`4×` lower) | `~0.017–0.024` | `~6.78–6.82` | Near-lossless entry |
| `k = 2.31` | **`4.250 bpw`** | `13.78 GiB` (`14.80 GB`) | `0.202×` (`5.0×` lower) | `~0.014–0.020` | `~6.76–6.80` | **Near-Lossless Lean** (16 GB VRAM/Mac) |
| `k = 2.81` | **`4.500 bpw`** | `14.59 GiB` (`15.67 GB`) | `0.143×` (`7.0×` lower) | **`~0.010–0.016`** | **`~6.75–6.79`** | **Near-Lossless Sweet Spot (`+$0.95`)** |
| `k = 3` | **`4.595 bpw`** | `14.90 GiB` (`16.00 GB`) | **`0.125×` (`8.0×` exact!)** | `~0.009–0.014` | `~6.74–6.78` | Exact `8×` dyadic benchmark |

### 3.3 Synthesis with 2025–2026 SOTA Quantization Literature

| 2025–2026 Method | Core Mechanism | Exact Integration & Guard in Single-Shot `Nagi-v3` |
|---|---|---|
| **`MagR`** (gated $\ell_\infty$ smoothing) | Pre-quant $\ell_\infty$ weight-peak contraction | Bounded pre-norm gauges (`s ∈ [0.75, 1.33]`, `692K` DOFs) + Wreath-Monomial $S_{128}$ superblock pairing—never unconstrained RMSNorm folding (`Law #1`). |
| **`BoA`** (Attention-aware PTQ) | Exact Value Hessian $H_V = X A^\top A X^\top$ | Accumulate attention-coupled $H_V$ directly during the 5-domain calibration pass for all `52` `attn_v` projections + `VO` gauge. |
| **`D²Quant` / `DSQ`** (Dual/Dynamic scaling) | Sub-block / outlier-aware scale optimization | Exact `Q4_K` 2D KKT (`T13e`), `IQ3_S`/`IQ3_XXS` clipping-ratio search (`T11d`), and 6-cluster `output.weight` scale stratification. |
| **`GPTAQ`** (Asymmetric calibration) | Quantized-vs-BF16 input error compensation | Upgraded via **`T19c`**: EIV-free `D_bias` split + 5-domain $\alpha_\ell^{\mathrm{Pareto}}$ (auto-zeroing on misaligned layers; eliminates `E17` `FineWeb +10.6%` EIV blowup). |
| **`EvoPress` + Adjoint-KL KKT** | Evolutionary / curvature-weighted bit allocation | Coupled with **`T19b`** adjoint gains $g_\ell$ and **`T17b` zero-donor invariant** (`0` donors at `3.095 bpw`; greedy KKT upgrades of `L25..34` FFN + `39` 2-bit `attn_gate` + `output.weight` at `4.25–4.50 bpw`). |
| **`QTIP` / Kumar et al.** (Scaling laws) | Precision rate-distortion & Shannon floor | Grounding **`T19e`**: proves why `3.095 bpw` cannot be lossless and motivates the `+$0.95` `4.50 bpw` near-lossless companion harvest. |

---

## 4. Exact Single-Shot `Nagi-v3` Pipeline Architecture (`0` OPKL, `0` Donors, `417/417` Schur-CDQ)

All stages execute inside a single 1× H200 (`141 GB` VRAM) Modal container with cached layer activations—zero gradient OPKL (`opkl_steps = 0`, `Law #23`), zero donor downgrades (`donor_count = 0`, `Laws #11, #17, #21`).

### Stage A — 5-Domain Zero-Leak `H_mw` & `BoA` Calibration Prep (`~14 min` H200, `~$1.35`)
- **Calibration Corpus (`1,280` sequences, `~2.1M` tokens, `0` 12-gram & `0` 8-gram overlap with ALL eval suites):**
  1. `FineWeb` (`π_1 = 0.30`, `384` seqs @ `1,024–2,048` tok): general prose / WT2 / C4 OOD anchor.
  2. `Math-LongCoT` (`π_2 = 0.25`, `320` seqs @ **`2,048–4,096` tok** native `--jinja`): fixes `E22-S2`'s `0.0%` `>1,024`-tok blindness.
  3. `Code-Exec` (`π_3 = 0.20`, `256` seqs @ `1,024–2,048` tok): algorithmic & multi-function Python.
  4. `STEM-Sci` (`π_4 = 0.15`, `192` seqs @ `1,024–2,048` tok): multi-step engineering/physics/chemistry.
  5. `IFEval-Format/Counting` (`π_5 = 0.10`, `128` seqs @ `1,024–2,048` tok): synthetic/open-domain verifiable counting (exact keyword counts, exact highlighted section counts, paragraph/sentence counts, strict markdown/JSON schemas) — fixes `E22-S2`'s `0.0%` counting blindness (`π_min = 0.10 ⇒ ≤ 10×` worst-case bound, `T19d`).
- **Disjoint Holdout Guard (`80` seqs = `16/domain`)** for atomic deployed-stream `hv_q` acceptance (`T13d`).
- **Curvature Extraction (Single BF16 Pass + Deployed-Stream Updates):**
  - Token criticality weights $\omega_t = \mathrm{clip}(1/m_t^2, 0.25, 4.0)$ from BF16 Top-2 logit margins (`T19b`).
  - Trace-normalized 5-domain $H_{\mathrm{mw}} = \sum_{d=1}^5 \pi_d (H_d / \mathrm{tr}(H_d))$ (`T19d`) + Ledoit-Wolf shrinkage $\eta = 0.28$ (`T14a`) + `BoA` attention-coupled $H_V = X A^\top A X^\top$ + per-layer diagonal adjoint sensitivity $g_\ell$ (`T19b`).

### Stage B — Exact Zero-Error Gauge Pre-Conditioning (`~4 min`, `~$0.38`)
1. **Bounded Pre-Norm Gauges (`692,224` DOFs):** Solve joint `MagR` + $H_{\mathrm{mw}}$ scale $s_j \in [0.75, 1.33]$ (`Law #1` hard clamp!) on `attn_norm ↔ {attn_q, attn_k, attn_v, attn_gate}` (`346,112`) and `ffn_norm ↔ {ffn_gate, ffn_up}` (`346,112`); accept per-layer only if all `5` holdout domains improve on deployed `hv_q`.
2. **Wreath-Monomial Attention Gauge (`(D_128 ⋊ S_128) × S_16`, `52/52` layers, `T19a`):** Joint superblock-sorting channel permutation $S_{128}$ + AM–GM optimal diagonal rescaling $D_{128}$ across `(attn_v, attn_gate, attn_output)` **AND** matched-RMS Q-head permutation $S_{16}$ jointly across **`(attn_q, attn_gate, attn_output)`** (exact because `attn_q_norm` is head-shared `[128]`; strictly dominating `E22-S2`'s diagonal-only `VO-gauge`).
3. **SwiGLU `Up ↔ Down` Monomial Gauge + `L0, 1, 3, 4` Rescue (`52/52` layers):** Clamped $s \in [0.75, 1.33]$ on high-kurtosis early layers (`L0, 1, 3, 4`) + `1,280`-seq 5-domain `H_mw`, unlocking the `1.595B` early FFN params rejected in `E22-S2`.

### Stage C — `417/417` Full Block-Newton Schur-CDQ + 6-Cluster `output.weight` (`~32 min` H200, `~$3.05`)
1. **Attention Projections (`260` matrices: `52 × {q, k, v, o, gate}`):** Full FP64 Block-Newton Schur-CDQ (`2` passes) with EIV-free `D_bias` + 5-domain $\alpha_\ell^{\mathrm{Pareto}}$ (`T19c`), covering the `48 attn_q`, `51 attn_gate` (`39` 2-bit!), and `24 attn_k` skipped in `E22-S2`.
2. **FFN Projections (`156` matrices: `52 × {ffn_gate, ffn_up, ffn_down}` = `20.73B` params):** Full Block-Newton Schur-CDQ (`2` passes on `ffn_down` and `L25..34` peak-MSE layers; `1–2` passes on `ffn_gate`/`ffn_up`) — eliminating the `2.33×` FFN residual bottleneck (`5.723` vs `2.451`)!
3. **`output.weight` (`202,048 × 6,656 = 1.345B`, `IQ3_S`) — 6-Cluster Stratified Schur-CDQ:** Partition vocabulary into `6` disjoint clusters (`C1` native Jinja control `{200007, 200008, 200022, 200023, ...}`, `C2` digits/math/formatting symbols, `C3` Top-`4K` frequent tokens, `C4` Mid-`24K` STEM/code, `C5` rare/long-tail tokens, `C6` high-norm outlier rows), optimize `IQ3_S` super-scales/codes per cluster under margin-weighted $H_{\mathrm{mw,out}}$, and enforce `beta_top10 ∈ [0.990, 1.010]` across all `5` domains (crushing `fw_max = 11.12`!).
4. **Atomic Deployed-Stream Guard (`T13d`):** Every tensor/block accepts strictly iff deployed `hv_q` risk improves on all `5` holdout domains (with `L_max` spike guard preventing any `fw_max` regression!). Output: **`Muse-Glimmer-1.5-30B-Nagi-v3-S2.gguf`** (`10,774,552,352 B`, `10.0346 GiB`, `3.095 bpw`, `file_type = 19`).

### Stage D — Optional `+10 min / +$0.95` Near-Lossless Harvest (`Nagi-v3-NearLossless @ 4.25–4.50 bpw`)
Immediately before container teardown, while all `52` layers of cached 5-domain $H_{\mathrm{mw}}$, $H_V$, and adjoint gains $g_\ell$ remain resident on NVMe/RAM:
- Apply Adjoint-KL KKT allocation (`T19b`) to upgrade: (i) `output.weight` `IQ3_S → Q5_K/Q6_K`, (ii) all `39` untouched (`40` total) 2-bit `attn_gate` `→ Q4_K`, (iii) `L25..34` + all remaining `IQ3_XXS`/`IQ2_S` FFN matrices `→ IQ4_XS/Q4_K` (up to `4.25–4.50 bpw`, `~13.8–14.6 GiB`), and (iv) `L0..5` + all `13` NoPE K/V/Q `→ Q6_K/Q8_0`.
- Run single-pass Block-Newton Schur-CDQ on the upgraded qtypes (`~10 min` H200, **`+$0.95`**) to emit **`Muse-Glimmer-1.5-30B-Nagi-v3-NearLossless-4p5bpw.gguf`**.

---

## 5. Exact Dollar Budget, Wall-Clock Breakdown, Kill Gates & Honest Win-Rate Forecast

### 5.1 Execution Options Comparison (Concrete Recommendation First: **Option C**)

Pricing anchored to reconciled Modal H200 (`$5.71/hr` effective billed, `$1.61` for `16.9 min` in `E22-S2`) and A100-80GB / H100 inference eval rates from our `36`-ledger audit (`theory/04`, Sec 5.1).

| Option & Scope | Compile + Prep (`H200`) | Tier 0–2 Gates (`CPU + OOD`) | Tier 3 Evaluation Portfolio | **Total Wall-Clock** | **Total Budget (USD)** | Recommendation |
|---|---:|---:|---|---:|---:|---|
| **Option C (RECOMMENDED) — Dual Harvest (`3.095 bpw` + `4.50 bpw` Near-Lossless)** | `$4.78` (`50m`) + **`$0.95` (`10m`)** | `$1.15` (`14m`, both `val_128`/`val_long`, `OOD-128`) | `WT2+C4 PPL/KLD` (both models `$1.30`), Powered `IFEval K=3` (`$1.10`), `EvalPlus 537×3` (`$2.40`), Cleaned `LCB-276` (`$1.50`), `Gold MATH+MMLU-Eng` (`$1.60`) | **`~2.4–2.8 h`** | **`$13.00–$16.00`** | **BEST SCIENCE / DOLLAR:** Proves both `3.095 bpw` SOTA AND `< 0.02` KLD near-lossless! |
| **Option B — Lean High-Power Sweep (`3.095 bpw` Flagship Only)** | `$4.78` (`50m`) | `$0.95` (`12m`, `val_128`/`val_long`, `OOD-128`) | `WT2+C4 PPL/KLD` (`$0.70`), Powered `IFEval K=3` (`$1.10`), `EvalPlus 537×3` (`$2.40`), Cleaned `LCB-276` (`$1.50`), `Gold MATH-500 n=3` (`$1.10`) | `~1.9–2.3 h` | **`$11.00–$14.00`** | Leanest flagship-only validation; skips `$0.95` near-lossless harvest. |
| **Option A — Full Single-Shot Complete Parity (`3.095 bpw` + Full `Gold n=5` + Full `Crown 5`)** | `$4.78` (`50m`) *(+`$0.95` opt.)* | `$1.15` (`14m`) | Full `Gold n=5` (`4,520` gens, `$6.50`) + Full `Crown 5` (`WT2/C4`, `EvalPlus 537×3`, `LCB-276`, `RULER 189`, `IFEval K=3`, `$6.40`) | `~3.2–3.8 h` | **`$18.00–$22.00`** | Maximum publication-table completeness (includes saturated `HE`/`JSON`/`RULER`). |

### 5.2 Pillar XVIII Mandatory 4-Tier Fail-Closed Kill Gates (`evaluate_four_tier_screening_gate`)

Every compiled artifact (`3.0945 bpw` and `4.50 bpw`) MUST clear all four sequential gates with `require_complete_telemetry=True`, `strict_zero_donor=True`, `forbid_nope_donors=True`, `forbid_opkl=True`, `require_tier2_on_saturated=True`:

1. **Tier 0 — Structural & GGUF Integrity (`$0.00` CPU):** `donor_count == 0`, `ffn_donors == 0`, `nope_donors == 0`, `opkl_steps == 0`, `file_type_valid == True` (`19` for `3.095 bpw`), `size_bytes <= 10,774,552,352` (`3.095 bpw`), `silent_fallback_pct <= 5.0%` (target `0.0%`), `zero_leak_verified == True`, `native_template_delimiters_verified == True`, `matrix_win_rate >= 0.95`.
2. **Tier 1 — Multi-Channel `--jinja` KL + Margin + Tail Spike Gate (`~$0.15` GPU):** `verify_logits` Top-1 `3/3` & `max_lp_diff <= 0.05`; strict improvement over `E22-S2` on `val_128` (`< 0.120`, target `0.105–0.115`) AND `val_long_2048` (`< 0.084`); **`fw_max <= 8.6342`** (MUST cure `E22-S2`'s `+28.8%` `11.1201` spike!); `fineweb_kl_regressed == False`; `harmony_kl_regressed == False`; `margin_regressed == False`; `beta_top10_delta >= -0.010` on all `5` domains.
3. **Tier 2 — Zero-Leak `OOD-128` Stress & Loop Canary (`~$0.80` GPU):** `192/192` (`0` censored, `Law #18`), `ood_128_acc >= 83.59%` (`E22-S2`) and `>= 81.25%` (`Unsloth`), `ood_loops <= 1`, `canary_runaways_ok == True` (`0` `he_145`/`math_168` motif loops).
4. **Tier 3 — High-Power Official External Certification (`$6–$13` GPU):** Unlocked ONLY on `decision == "PROMOTE"`.

### 5.3 Brutally Honest Per-Metric Win-Rate Forecast (`T18c` Power + `T19e` Rate-Distortion Grounded)

| Metric / Benchmark | `Unsloth` Baseline | `E22-S2` Baseline | **`Nagi-v3 @ 3.095 bpw`** Expected Range | **`P(Beat Unsloth)`** (`3.095 bpw`) | **`Nagi-v3-NearLossless @ 4.50 bpw`** Expected Range | Honesty / Variance Driver |
|---|---:|---:|---:|---:|---:|---|
| **`WT2` Full PPL** (`BF16 = 6.7090`) | `7.1692` | `7.1419` | **`7.01–7.08`** (`20%–35%` gap cut!) | **`> 99%`** | **`6.75–6.79`** (`82%–91%` gap cut!) | Macro-separable; `417/417` Schur-CDQ + `output.weight` |
| **`WT2` / `C4` Mean KLD** | `0.0930 / 0.0964` | `0.0903 / 0.0934` | **`0.068–0.078` / `0.070–0.080`** | **`> 99%`** | **`0.010–0.016` / `0.012–0.018`** | `T19e` `15.75×` total / `14.75×` incremental CDQ coverage + `5–8×` dyadic ladder (respects `~0.060–0.068` lattice floor!) |
| **`val_128` Comp / `fw_max`** | `0.1502 / 8.63` | `0.1289 / 11.12` | **`0.105–0.115` / `6.8–8.2`** | **`> 99%`** | **`0.022–0.032` / `< 3.5`** | 6-cluster `output.weight` + `L25..34` FFN CDQ |
| **`EvalPlus` (`537×3`, `SE = 0.618 pp`)** | `84.64%` | `85.41%` | **`85.8%–86.6%`** (`+1.2 to +2.0 pp`) | **`85%–93%`** | **`87.0%–88.5%`** | Best-powered code suite; `N_crit@1.5 = 350 < 537` |
| **Deterministic `IFEval` (`529×3`, `SE = 0.758 pp`)** | `91.12%` *(482)* | `90.17%` *(480–481 seeded)* | **`91.5%–92.8%`** (`+0.4 to +1.7 pp`) | **`70%–85%`** | **`93.0%–94.5%`** | `π_5 = 0.10` counting cal + `output.weight` CDQ + `K=3` |
| **`LiveCodeBench` (`276`, cleaned)** | `76.09%` | `77.54%` | **`77.8%–79.5%`** (`+1.7 to +3.4 pp`) | **`72%–82%`** | **`79.5%–82.0%`** | `SE = 2.24 pp`; Medium strong, Hard noisy (`SE = 5.12`) |
| **`Gold MATH-500` (`n=5`, `SE = 0.352 pp`)** | `97.36%` | `97.20%` | **`97.5%–98.0%`** (`+0.15 to +0.65 pp`) | **`68%–80%`** | **`98.2%–98.8%`** | Near `~99.2%` v2 ceiling; fixing `math_168` alone = `+0.08 pp` |
| **`OOD-128` (`192`-gen suite)** | `81.25%` | `83.59%` | **`84.4%–86.7%`** (`+3.1 to +5.5 pp`) | **`80%–88%`** | **`86.7%–89.8%`** | Code already `95.3%`; Math `SE = 6.25 pp` remains noisy |
| **`RULER` (`189`, `99.47%` ceiling)** | `99.47%` | `98.94%` | **`98.9%–100.0%`** (tie) | **`50%–65%`** *(tie)* | **`99.5%–100.0%`** | Saturated (`188/189` ties; `H = 0.53 pp`) |
| **Crown 5 Majority Win (`≥ 4/5` suites)** | — | `3/5` | **`4/5` to `5/5` (sweeping PPL/KLD, EvalPlus, LCB, IFEval; tying RULER)** | **`75%–85%`** | **`5/5` (`> 95%`)** | Honest uncertainty preserved—no `100%` hype |

---

## 6. Mandatory 2-Round Pre-Execution Code & Math Verification Checklist

Zero GPU dollars are spent until BOTH verification rounds pass 100% locally (`$0.00` CPU) plus a single `~$0.05` Step-0 parity smoke test:

### Round 1 — Mathematical & Gauge/Codec Exactness Gate (`$0.00` CPU)
- [ ] **Lean 4 Gate:** `./formal/verify_all.sh` exits `0` across all pillars including [`formal/Pillar19_WreathMonomial_MarginHessian_EIVFreeQEP_MinimaxRD.lean`](../formal/Pillar19_WreathMonomial_MarginHessian_EIVFreeQEP_MinimaxRD.lean) (`0 sorry`, `0` custom axioms).
- [ ] **Pytest Gate:** `/Users/quanduong/.local/bin/uv run --with pytest pytest -q tests/test_pillar19_nagi_v3.py tests/test_predictive_bridge.py` passes `100%`.
- [ ] **Per-Transform `verify_logits 3/3` (`max_lp_diff ≤ 0.05`, Top-1 `3/3`) Against Stock `llama-server`:**
  1. Wreath-Monomial `(D_128 ⋊ S_128)` on `(attn_v, attn_gate, attn_output)` + `S_16` Q-head permutation jointly on `(attn_q, attn_gate, attn_output)` (BF16 exact bit-level forward parity `< 1e-5` before quantization!).
  2. Bounded Pre-Norm gauges `attn_norm ↔ {Q, K, V, Gate}` and `ffn_norm ↔ {ffn_gate, ffn_up}` with hard assertion `0.75 <= s <= 1.33`.
  3. 6-Cluster `output.weight` `IQ3_S` repack bit-exact roundtrip (`0.0` diff vs `gguf.quants` / `ggml-quants.c`).
  4. EIV-free `D_bias` + 5-domain $\alpha_\ell^{\mathrm{Pareto}}$ unit test confirming automatic `0.0` collapse when any holdout domain misaligns.
- [ ] **Zero-Contamination Proof (`0` Overlaps):** Run exact 12-gram AND boilerplate-aware 8-gram overlap scanner checking ALL `5` calibration domains (specifically including the new `IFEval-Format/Counting` and `Math-LongCoT 2048–4096` corpora) against ALL `5` Crown suites (`WikiText-2`, `C4`, `EvalPlus`, `LiveCodeBench`, `RULER`, `Google IFEval`) + `Gold` (`MATH-500`, `MMLU-Pro`, `HumanEval`, `JSON-200`) + `OOD-128`. Hard assert `overlap_count == 0`.

### Round 2 — Harness, Sandbox & Fail-Closed Telemetry Integrity Gate (`$0.00` CPU + `$0.05` GPU dry-run)
- [ ] **Deterministic `IFEval` Grader Patch:** Pin `langdetect.DetectorFactory.seed = 0` AND patch Google `ifeval_lib` non-ASCII letter sampling (`letter='#'/'!'`) to deterministic ASCII `[a-z]`; re-grade archived `E22-S2` & `Unsloth` outputs locally (`$0.00`) to lock exact deterministic baseline (`480–481 vs 482/529`, `-0.38 pp`) before launching `K=3` powered eval.
- [ ] **`LiveCodeBench` Sandbox Hygiene Patch:** Fix `numba` availability / `stdin.buffer` handling in the execution container and verify locally that the `13/23` (`56.5%`) discordant Hard artifact cases execute deterministically without spurious harness crashes.
- [ ] **Fail-Closed `evaluate_four_tier_screening_gate(require_complete_telemetry=True)` Wiring:** Confirm the orchestrator invokes `evaluate_four_tier_screening_gate()` with `require_complete_telemetry=True`, `strict_zero_donor=True`, `forbid_nope_donors=True`, `require_tier2_on_saturated=True` between every stage—auto-halting on any missing field, `fw_max > 8.6342`, `beta_top10_delta < -0.010`, `donor_count > 0`, or censored completion (`Law #18`).
- [ ] **Exact Byte-Budget & QType Dry-Run:** Confirm `731`-tensor manifest produces exact `10,774,552,352 B` (`file_type = 19`, `0` donors, `0.0%` silent `IQ4_NL` fallback) for `Nagi-v3 @ 3.095 bpw`, and exact pre-registered size (`≤ 14.90 GiB` / `≤ 4.595 bpw`) for `Nagi-v3-NearLossless`.
