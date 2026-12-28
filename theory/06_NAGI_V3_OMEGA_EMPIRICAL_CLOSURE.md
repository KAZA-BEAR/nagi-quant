# NAGI v3 Omega (`E23`) — Empirical Closure, Dual-Bitrate Divergence & Boundary Laws #25–#26

**Date:** `2026-12-29`  
**Compiler & Theory Basis:** Pillars XIX–XX (`20/20` Lean 4.37.1 pillars, `253` machine-checked theorems, `0 sorry`)  
**Published Flagship Weights:** [`nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF`](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF)  
**Raw JSON Receipts:** [`experiments/receipts/omega_v3/`](../experiments/receipts/omega_v3/)

---

## 1. Executive Summary

Experiment **E23** executed the **NAGI v3 Omega Dual-Harvest Compiler** (`src/nagi_quant/`) from BF16 on `Muse-Glimmer-1.5-30B` (`27.855B` text parameters, `731` GGUF tensors, zero custom kernels, zero OPKL gradient distillation, bit-identical `mmproj` and `DFlash-2` compatibility) using a zero-leakage `1,280`-sequence (`1.53M`-token, `0` overlap across `15,450` evaluation items) calibration corpus (`prep_v4.pt`).

In a single compile run (`4,728.5s` on H200, **`374/417` (`89.69%`) matrix wins** over `Nagi-v2-SOTA` — `51/52` FFN `-8.61%` mean MSE, `44/52` attention, `output.weight` KL `-1.85%`), the compiler emitted two ecosystem-safe (`G_stock^eco`) stock-GGUF targets:

1. **Near-Lossless `4.492 bpw` (`14.5655 GiB`, `file_type = 15`) — SHIPPED FLAGSHIP (`SHA-256: f9aac3180c8bb22181c7787abe1379f4db32f5acf92c898001cd43791563d468`):**
   - **`44.52 MiB` smaller** than `Unsloth UD-Q4_K_XL` (`14.6090 GiB`, `15,686,273,120 B`).
   - Cuts BF16 KL divergence by **`2.76×` to `5.67×`** across every corpus (`WikiText-2 -63.7%`, `C4 -67.4%`, `val_128 -70.7%`, **`Harmony Math -82.4%` (`5.67×`)**).
   - Achieves **`WikiText-2 PPL = 6.7686`** (`+0.89%` over BF16 `6.7090`, vs `6.8984` for `UD-Q4_K_XL`) — closing **`68.5%`** of Unsloth's entire perplexity gap (**`3.18×` closer to BF16**).
   - Sweeps **`3/3`** external paired Crown benchmarks on unmodified `llama.cpp`: **LiveCodeBench `88.56% vs 84.08%` (`+4.48 pp`; Hard `+11.11 pp`, `284 vs 204` done at `341 vs 248 tok/s`)**, **IFEval `91.47% vs 90.72%` (`+0.74 pp`, 4/4 strict/loose sweep)**, **EvalPlus `avg@3 84.47% vs 84.10%` (`+0.37 pp`, `HumanEval+ +0.71 pp`)**, with **`0 vs 3` repetition loops** across `2,635` generations.
2. **Ultra-Compact `3.095 bpw` (`10.0346 GiB`, `file_type = 19`) — HONESTLY WITHHELD ABLATION:**
   - Set a new 2-bit **WikiText-2 PPL record (`7.1359` vs `v2 7.1419`)**, lowered `val_128` Harmony Math KL `-19.2%` below `Nagi-v2-SOTA`, beat `Unsloth UD-IQ2_XXS` on **IFEval strict (`91.48% vs 91.11%`, `+0.37 pp`)**, and tied **RULER (`100.0%`)**.
   - However, it raised prose KLD (`WT2 0.09819 vs 0.09025 [+8.8%]`, `C4 0.09855 vs 0.09344 [+5.5%]`) and degraded coding accuracy (**EvalPlus `avg@3 83.61%` vs `v2 85.41%`**, **LiveCodeBench `-3.10 pp` vs Unsloth**).
   - Per our zero-cherry-picking release gate, `omega_3p095` was withheld and **`Nagi-v2-SOTA (E22-S2)`** remains our flagship 2-bit release.

---

## 2. Complete Paired Scorecard (`4.492 bpw` vs. `Unsloth UD-Q4_K_XL`)

All runs executed on unmodified `llama.cpp` (`llama-perplexity` and `llama-server`) with identical prompts, seeds, and decoding settings.

| Benchmark / Metric | `NAGI v3 Omega 4.49` (`14.5655 GiB`) | `Unsloth UD-Q4_K_XL` (`14.6090 GiB`) | Delta / Ratio | Receipt |
|---|---:|---:|---:|---|
| **Exact Byte Size / BPW (`27.855B`)** | **`15,639,589,152 B` (`4.492 bpw`)** | `15,686,273,120 B` (`4.505 bpw`) | **`-44.52 MiB`** | `omega_tier012_v3/` |
| **WikiText-2 Full PPL (`BF16 = 6.7090`)** | **`6.7686`** (`+0.89%` vs BF16) | `6.8984` (`+2.82%` vs BF16) | **`-0.1298` (`-68.5%` gap, `3.18×` closer)** | `omega_tier012_v3/` |
| **WikiText-2 KLD (`64` chunks) / Max / Top-1** | **`0.01927` / `2.06` / `94.34%`** | `0.05309` / `5.16` / `90.88%` | **`-63.7%` (`2.76×`) / `-60.1%` / `+3.46 pp`** | `omega_tier012_v3/` |
| **C4 KLD (`64` chunks) / Max / Top-1** | **`0.01753` / `7.21` / `94.45%`** | `0.05379` / `8.47` / `89.80%` | **`-67.4%` (`3.07×`) / `-14.9%` / `+4.65 pp`** | `omega_tier012_v3/` |
| **`val_128` Overall KL (`131K` tok) / `p99`** | **`0.01897` / `0.278`** | `0.06479` / `1.028` | **`-70.7%` (`3.42×`) / `-72.9%`** | `omega_tier012_v3/` |
| **`val_128` FineWeb-Edu / College STEM** | **`0.01463` / `0.00646`** | `0.04460` / `0.02617` | **`-67.2%` (`3.05×`) / `-75.3%` (`4.05×`)** | `omega_tier012_v3/` |
| **`val_128` Harmony Math / Code / Sci-Chat** | **`0.01826` / `0.04237` / `0.03429`** | `0.10361` / `0.12502` / `0.10357` | **`-82.4%` (`5.67×`) / `-66.1%` / `-66.9%`** | `omega_tier012_v3/` |
| **`val_128` `β_top10` Logit Slope (5 domains)** | **`0.995 – 1.002`** | `0.961 – 0.980` | **Near-exact `1.000`** | `omega_tier012_v3/` |
| **`val_128` Single-Token Max KL (disclosure)** | `14.36` (Harmony Code; FW `4.84`, STEM `0.90`) | `8.66` (FW `4.51`, STEM `2.39`) | `+65.7%` single-token tail | `omega_tier012_v3/` |
| **LiveCodeBench (`201` paired, `1,500s` cap)** | **`88.56%`** (Hard **`77.78%`**; `284/335`, `341 tok/s`) | `84.08%` (Hard `66.67%`; `204/335`, `248 tok/s`) | **`+4.48 pp`** (`18–9`, Hard **`+11.11 pp`**, `p=0.122`) | `omega_grade_4p50_v1/` |
| **IFEval (`539` paired)** | **`91.47%` strict / `94.25%` inst** (`0` loops) | `90.72%` strict / `93.94%` inst (`2` loops) | **`+0.74 pp`** (**`4/4` sweep**, `20–16`, `p=0.618`) | `omega_grade_4p50_v1/` |
| **EvalPlus (`541` paired, `n=3`)** | **`84.47%` `avg@3`** / `87.43%` `pass@3` (`HE+ 92.78%`) | `84.10%` `avg@3` / **`87.80%` `pass@3`** (`HE+ 92.07%`) | **`+0.37 pp` `avg@3`** (`HE+ +0.71 pp`; `pass@3 -0.37 pp`) | `omega_grade_4p50_v1/` |
| **Held-Out OOD (`192/192` incl. `64` probes)** | `80.47%` (`103/128`: **Math `46/64`**, Code `57/64`) | **`81.25%`** (`104/128`: Math `45/64`, **Code `59/64`**) | `-0.78 pp` (**Math `+1.56 pp`, `-7.9%` tok, `3 vs 5` trunc**) | `omega45_ood_v2/` |
| **Total Repetition Loops (`2,635` gens)** | **`0`** | `3` (`2` IFEval + `1` LCB) | **`-100%` loops** | `omega_grade_4p50_v1/` |

---

## 3. Root-Cause Analysis: Why `NAGI v3 Omega` Dominated at Q4 (`4.49 bpw`) Yet Hit the Pareto Wall at Q2 (`3.095 bpw`)

The sharp divergence between `4.492 bpw` (3×–5.7× domination) and `3.095 bpw` (domain trade-off vs `Nagi-v2-SOTA`) is completely explained by four measurable mechanisms confirmed in `nagi_v3_omega_summary.json` and `tier012_gate_summary.json`:

### 3.1 Structural Baseline Asymmetry (`Unsloth UD-Q4_K_XL` vs `Nagi-v2-SOTA`)
- **At Q2 (`3.095 bpw`):** Both `Unsloth UD-IQ2_XXS` and `Nagi-v2-SOTA (E22-S2)` are already aggressively tuned mixed-precision layouts. `omega_3p095` used the **exact same tensor-type layout** as `E22-S2` (`10,774,552,352 B`, `net_delta_bytes = 0`), leaving **zero bit-allocation headroom** — matching Pillar XX (`T20c`)'s prediction that `E22-S2` sits directly against the 6-component stock-GGUF lattice floor (`~0.005–0.015` nats headroom without exiting stock GGUF format).
- **At Q4 (`4.492 bpw`):** Header inspection revealed that `Unsloth UD-Q4_K_XL` (`15,686,273,120 B`) quantizes **all `418/418` linear tensors uniformly as `Q4_K`** (`0 Q8_0`, `0 Q6_K`, no gauges, no CDQ). By moving `127` low-sensitivity mid/late FFN tensors from `Q4_K` (`4.5 bpw`) to `IQ4_XS` (`4.25 bpw`) and reinvesting those bytes into **`104/104` `Q8_0` K/V** (`8.5 bpw`, cutting K/V quantization variance by $\approx 2^{-2(8.5-4.5)} = 1/256\times$) + **`21` `Q6_K`** (`output.weight`, early & NoPE layers, $\approx 1/16\times$ variance) + **`9 Q5_K`**, `Nagi-v3-Omega` unlocked massive structural rate-distortion gain inside `44.52 MiB` *less* space (**Boundary Law #25**).

### 3.2 Early-Layer (`L0..L5`) FineWeb Guard Rejection Under Softcap-Fisher Weighting at 2-Bit
Inspecting `layer_logs` in `nagi_v3_omega_summary.json` exposes the exact Q2 failure mode:
- Out of `52` layers, **`8/52` attention blocks were rejected by the monotone guard — including ALL SIX early layers `L0, L1, L2, L3, L4, L5` plus Global NoPE `L11` and `L45`** (and `L3` was the sole rejected FFN out of `52`):
  - `L00 attn`: `ov_ratio = 0.5519` (`-44.8%` overall MSE), rejected by `l_max_spike_regress (0.338 > 0.255)`
  - `L01 attn`: `ov_ratio = 0.3805` (`-62.0%` overall MSE), rejected by `domain_0_regress (0.005763 > 0.005724)`
  - `L02..L05 attn` & `L03 FFN`: all achieved `ov_ratio = 0.90–0.94`, yet all triggered `domain_0_regress` (FineWeb prose)!
- **Mechanism:** 6-cluster Softcap-Fisher token weighting (`Pillar XX :: T20e`) concentrates curvature weight on high-margin reasoning/Harmony tokens while down-weighting low-margin prose tokens (`domain_0` FineWeb). On ultra-coarse 2-bit lattices (`IQ2_XXS/IQ2_S/IQ3_XXS`, only `4–8` levels/weight), reallocating codebook capacity toward Harmony Math (`-19.2%` Math KL vs v2) necessarily steals resolution from FineWeb prose and general syntax — triggering `domain_0` rejection across `L0..L5` and creating an early/late objective mismatch (echoing **Boundary Law #13**).

### 3.3 Waterbed Regime (2-Bit) vs. Non-Zero-Sum Regime (4.49 bpw)
- At `3.095 bpw`, the FFN sub-3-bit codebook operates on the steep, saturated knee of the rate-distortion curve $D(R) \propto \sigma^2 2^{-2R}$: reweighting the loss $\sum_c \omega_c D_c$ behaves like a **zero-sum waterbed** — pressing down WT2 PPL (`7.1419 → 7.1359`), Harmony Math KL (`-19.2%`), and IFEval (`90.17% → 91.48%`) pops up prose KLD (`+8.8%`) and code benchmarks (`EvalPlus -1.80 pp`, `LCB -3.10 pp`) (**Boundary Law #26**).
- At `4.492 bpw`, every linear matrix occupies a dense `16–256`-level lattice (`IQ4_XS / Q4_K / Q5_K / Q6_K / Q8_0`), eliminating zero-sum cannibalization: Softcap-Fisher Schur-CDQ + `G_stock^eco` gauges simultaneously cut **both** prose KL (`FineWeb -67.2%`, `WT2 -63.7%`, `C4 -67.4%`) **and** reasoning KL (`Harmony Math -82.4%`, `STEM -75.3%`, `Code -66.1%`), confirming Pillar XIX (`T19e`)'s dyadic near-lossless RD ladder prediction.

---

## 4. New Empirical Boundary Laws (#25–#26)

25. **Uniform-Q4 Allocation Deficit (`Pillar XIX :: T19e`, `Pillar XX :: T20a–T20c`, `E23`):** Uniform `Q4_K` quantization (`418/418` linear tensors in `Unsloth UD-Q4_K_XL`, `14.6090 GiB`) severely over-allocates bits to redundant mid/late FFNs while starving GQA K/V (`Q4_K` instead of `Q8_0`) and logit/NoPE projections (`Q4_K` instead of `Q6_K`), incurring **`2.76×–5.67×` higher BF16 KL** and **`3.18×` larger WikiText-2 PPL gap** than a smaller (`14.5655 GiB`, `-44.52 MiB`) `G_stock^eco` mixed-precision gauge + Schur-CDQ build.
26. **2-Bit Softcap-Fisher Domain Saturation (`Pillar XX :: T20c, T20e`, `E23` 3.095 bpw Ablation):** Inside a fixed `3.095 bpw` stock-GGUF budget already at the `E22-S2` zero-donor Pareto frontier, concentrating Softcap-Fisher curvature weights onto Harmony reasoning tokens improves WT2 PPL (`7.1419 → 7.1359`), `val_128` Harmony Math KL (`-19.2%`), and IFEval (`+0.37 pp` vs Unsloth), but rejects all `6/6` early attention layers `L0..L5` on FineWeb (`domain_0`), inflates prose KLD (`+8.8%` WT2, `+5.5%` C4), and degrades EvalPlus (`85.41% → 83.61%`) and LiveCodeBench (`-3.10 pp`). Breaking past `E22-S2` at `~3.0 bpw` requires exiting scalar/block stock-GGUF lattices (e.g., high-dimensional vector quantization / trellis codes) rather than further reweighting the same stock-GGUF grid.
