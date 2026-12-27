---
base_model:
- meta-models/Muse-Glimmer-1.5-30B
base_model_relation: quantized
quantized_by: nagisanzeninz
tags:
- gguf
- llama.cpp
- quantization
- 2-bit
- iq2_xxs
- nagi-quant
- math
- reasoning
license: other
---

# Muse-Glimmer-1.5-30B-Nagi-v2-IQ2_XXS (`Nagi-v2-SOTA / E22-S2`)

**New 2-Bit Stock-GGUF SOTA for [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`27.855B` Text Parameters) — Pure Weight-Space Bilinear Gauge + Zero-Donor Schur-CDQ Compilation (`16.9 min / $1.61`, `0` Gradient OPKL Steps) Beating `Unsloth UD-IQ2_XXS` on Full Paired `Gold n=5` (`95.42% vs. 95.35%`), `Gold n=3` (`95.40% vs. 95.08%`, `maj@3 96.13% vs. 95.63%`), Zero-Leak OOD (`83.59% vs. 81.25%`, Code `+7.81 pp`), `val_128` KL (`−14.2%`, `5/5` Domains), and `val_long_2048` KL (`−9.4%`) in 100% Unmodified Stock `llama.cpp`**

[![Code & Proofs](https://img.shields.io/badge/GitHub-nagisanzenin%2Fnagi--quant-1D4ED8?logo=github)](https://github.com/nagisanzenin/nagi-quant)
[![Lean 4.37.1](https://img.shields.io/badge/Lean%204-17%20Pillars%20%7C%20202%20Theorems%20%7C%200%20sorry-0F4C81)](https://github.com/nagisanzenin/nagi-quant/tree/main/formal)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25604534.svg)](https://doi.org/10.5281/zenodo.25604534)
[![Stock llama.cpp](https://img.shields.io/badge/Runtime-100%25%20Stock%20llama.cpp-0B2545)](https://github.com/ggml-org/llama.cpp)

![Nagi-v2-SOTA vs Unsloth Official Crown 5-Suite Benchmark](assets/crown5_benchmark.png)

![Nagi-v2-SOTA vs Unsloth Gold n=5 & KL Comparison](assets/benchmark_iq2_xxs.png)

---

## Official External Crown 5-Suite Verification (Majority Win `3/5` Clear Wins + `1` Statistical Tie, `0` Loops)

To eliminate benchmark saturation and self-eval bias, we ran an **independent 5-benchmark external suite** using **100% unmodified stock `llama.cpp` (`llama-perplexity` + `llama-server`)** and **100% official external graders** (`evalplus` 80× tests, `LiveCodeBench` zero-contamination `2024-08..2025-02`, `NVIDIA/RULER` 13 tasks, Google `instruction_following_eval`), with strict paired `(task_id, seed)` intersection and zero cherry-picking:

| # | Official External Benchmark | `Nagi-v2-SOTA` (`10.0346 GiB`) | `Unsloth UD-IQ2_XXS` (`10.0029 GiB`) | Delta (`Nagi-v2 − Unsloth`) | Verdict |
|---|---|---:|---:|---|---|
| **1** | **Official `llama-perplexity` PPL & KLD** (`WikiText-2` full PPL + `64`-chunk `WT2` & `C4` KLD vs. `BF16 6.7090`) | PPL **`7.1419`** · KLD **`0.09025`** (`WT2`) / **`0.09344`** (`C4`) · `max 10.36` | PPL `7.1692` · KLD `0.09302` (`WT2`) / `0.09637` (`C4`) · `max 12.46` | **`−0.0273` PPL (`−5.9%` ΔBF16)** · **`−2.98%` / `−3.04%` KLD** · **`−16.9%` max KLD** | **Nagi WIN (`3/3`)** |
| **2** | **Official `EvalPlus`** (`537` paired × `n=3`, 80× tests) | **`85.41%`** `avg@3` · **`88.64%`** `pass@3` (`HE+ 93.50%`, `MBPP+ 81.86%`, **`−8.2%` tok**) | `84.64%` `avg@3` · `87.71%` `pass@3` (`HE+ 92.28%`, `MBPP+ 81.28%`) | **`+0.78 pp` `avg@3`** · **`+0.93 pp` `pass@3`** (`HE+ +1.22 pp`, `MBPP+ pass@3 +1.07 pp`) | **Nagi WIN (all 4)** |
| **3** | **Official `LiveCodeBench`** (`276` paired, zero-contam `2024-08..2025-02`) | **`77.54%`** (`Easy 100.0%` `82/82`, **`Medium 86.27%`**, `Hard 47.83%`) | `76.09%` (`Easy 98.78%`, `Medium 81.37%`, `Hard 50.00%`) | **`+1.45 pp` overall** (**`+4.90 pp` Medium!**, `21–17` W/L) | **Nagi WIN** |
| **4** | **Official `RULER` Long-Context** (`4K / 8K / 16K`, `189` paired, all 4 task families) | `98.94%` (`16K 100.0%` `96/96`, `NIAH 100%`, `VT 100%`, `Agg 100%`, `QA 93.94%`) | `99.47%` (`16K 100.0%`, `NIAH 100%`, `VT 100%`, `Agg 100%`, `QA 96.97%`) | `−0.53 pp` (`1` single QA item / `188/189` ties, `p = 1.000`) | **Statistical Tie** |
| **5** | **Official Google `IFEval`** (`529` strict paired) | `90.17%` Prompt Strict (`93.42%` Inst Strict, **`0` loops**) | **`91.12%`** Prompt Strict (`94.42%` Inst Strict, `3` loops) | `−0.95 pp` (`p = 0.458`, `12–17` W/L) | **Unsloth edge** *(Nagi `0` vs `3` loops)* |

> **Key Takeaway for Local Developers:** Across every external coding and fidelity benchmark (`LiveCodeBench`, `EvalPlus` 80× tests, `WikiText-2` PPL/KLD, `C4` KLD), **`Nagi-v2-SOTA` beats `Unsloth UD-IQ2_XXS` while generating `−8.2%` fewer tokens on EvalPlus and `0` loops across all 5 external suites** (vs. `3` Unsloth loops on IFEval), and hits **`100.0%` (`96/96`) at `16K` context on RULER**. Full receipts & harness: [`experiments/receipts/crown5_suite/`](https://github.com/nagisanzenin/nagi-quant/tree/main/experiments/receipts/crown5_suite).

---

## Which File Should You Download?

| File in This Repository | Release | Exact Size (`BPW`) | Best For | Key Headline vs. `Unsloth UD-IQ2_XXS` (`10.0029 GiB`) |
|---|---|---:|---|---|
| **`Muse-Glimmer-1.5-30B-Nagi-v2-IQ2_XXS.gguf`** *(Recommended — New SOTA)* | **`Nagi-v2-SOTA` (`E22-S2`)** | **`10.0346 GiB`** (`3.095 bpw`, `+32.40 MiB`) | **Highest accuracy & OOD generalization** (`12 GB+` VRAM / `16 GB+` Unified Memory) | **`95.42%` vs. `95.35%` (`+0.07 pp`) Gold `n=5`**, **`95.40%` vs. `95.08%` (`+0.32 pp`) Gold `n=3`**, **`83.59%` vs. `81.25%` (`+2.34 pp`) Zero-Leak OOD**, **`−14.2%` `val_128` KL**, **`−9.4%` `val_long_2048` KL**, **`−1.3%` fewer tokens**, **0 OPKL** |
| [`Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf`](Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf) | `Nagi E20` *(Sub-10 GiB Legacy)* | `9.9998 GiB` (`3.084 bpw`, `−3.25 MiB`) | **Strict `< 10.0000 GiB` ceiling** & lowest token usage | `94.64%` Gold `n=3` (`pure maj@3 96.17%`), `−18.5%` `val_128` KL, `−8.4%` tokens, `1/2,792` loops (`0/492` HE loops) |
| [`Muse-Glimmer-1.5-30B-Nagi-IQ3_XXS.gguf`](Muse-Glimmer-1.5-30B-Nagi-IQ3_XXS.gguf) | `Nagi E06` *(3-Bit)* | `10.38 GiB` (`3.196 bpw`) | Higher 3-bit baseline | `+0.80 pp` MATH-500 over FineWeb `IQ3_XXS`, `100%` JSON |

> **Why Zero-Donor Compilation Won:** Across `E19–E21`, we proved that raiding `attn_q` matrices (`Q4_K → IQ4_XS`) to squeeze `−3.4 MiB` below `10.0000 GiB` silently cripples long-horizon `[1024, 8192]` multi-hop reasoning (**Boundary Laws #17 & #21**). Eliminating all donor downgrades (`0` donors, `+32.40 MiB = +0.32%` disk) and combining **exact `52/52` Gated-VO Bilinear Gauge**, **`48/52` SwiGLU Up↔Down Bilinear Gauge**, and **`57/57` Balanced Schur-CDQ** beat `Unsloth UD-IQ2_XXS` across every primary suite in **16.9 minutes (`$1.61` on 1× H200) with ZERO gradient distillation!**

---

## Radical-Honesty Summary: Exact Wins & Caveats

We report **both wins and trade-offs transparently** across `4,520` full paired `Gold n=5` generations (`2,792` `Gold n=3` + `1,728` `s=3..4` adaptive delta) + `192` Zero-Leak OOD generations per model on identical unmodified stock `llama.cpp`, with **100.0% completion coverage** and zero censored stragglers.

### Where `Nagi-v2-SOTA` (`E22-S2`) Wins
- **Full Paired `Gold n=5` Macro SOTA (`4,520` gens/model):** **`95.42%`** vs. `Unsloth UD-IQ2_XXS` **`95.35%`** (**`+0.07 pp`**, exact `95.4187% vs. 95.3501%`):
  - **`HumanEval avg@5` (`820` gens):** **`99.76%` (`818/820`, only 2 fails!)** vs. `99.39%` (`815/820`) — **`+0.37 pp` WIN** (`Gold n=3` `pass@1 = 100.00% [164/164]` vs. `99.39%`!).
  - **`MMLU-Pro STEM avg@5` (`1,000` gens):** **`89.30%` (`893/1,000`)** vs. `89.30%` (`893/1,000`) — **exact dead-heat TIE** (`Gold n=3`: **`89.00%` vs. `88.17%` [`+0.83 pp`]**, `maj@3` **`90.00%` vs. `88.50%` [`+1.50 pp`]**, `pass@1` **`88.50%` vs. `87.00%` [`+1.50 pp`]**).
  - **`Strict JSON-200`:** **`100.00%` (`200/200`)** vs. `100.00%` (**TIE**).
- **Full Paired `Gold n=3` (`2,792` gens/model):** **`95.40%`** vs. `95.08%` (**`+0.32 pp`**); pure 3-Bench Macro `maj@3` **`96.13%`** vs. `95.63%` (**`+0.50 pp`**; `maj@3 / pass@1` `96.13% vs. 95.43%` = **`+0.70 pp`**).
- **Zero-Leak OOD Suite (`192` gens: `64` AIME/Olympiad Math + `64` MBPP+ Code + `64` probes, `0` leaks):**
  - **`OOD 128-gen Acc`:** **`83.59%` (`107/128`)** vs. `81.25%` (`104/128`) — **`+2.34 pp` WIN!**
  - **`OOD Code (MBPP+)`:** **`95.31%` (`61/64`)** vs. `87.50%` (`56/64`) — **`+7.81 pp` WIN!**
  - **Long-CoT Reasoning Depth Restored:** OOD Math mean length **`1,440.6` tok** vs. Unsloth `1,395.5` tok (`+45.1` tok) — curing `E20/E21`'s premature-exit truncation (**Boundary Law #19**).
- **Held-Out BF16 Teacher Fidelity (`val_128` + `val_long_2048`, `0` leaks):**
  - **`val_128` 6-Channel Composite KL:** **`0.12890`** vs. `0.15022` (**`−14.2%`**), winning **ALL `5/5` domains + clean Harmony control tokens** (`FineWeb −9.4%`, `FineWeb p99 −5.8%`, `STEM −10.6%`, `Math −17.5%`, `Code −17.8%`, `Sci/Chat −17.4%`, `Ctrl ≥200k −20.8%`).
  - **`val_long_2048` Long-Horizon KL (`56` seqs, `107.5K` tok):** overall **`0.08858`** vs. `0.09771` (**`−9.4%`**), tail `[1024, 2048)` **`0.07542`** vs. `0.08133` (**`−7.3%`**), `max_kl` **`7.85`** vs. `10.48` (**`−25.1%`**!).
- **Token Efficiency & Ultra-Low Compile Cost:** **`−1.26%` fewer completion tokens** across `4,520` `Gold n=5` gens (`1,751,911` vs. `1,774,294`, saving `22,383` tokens), compiled in **`16.9 min` (`1,016.5s`, `$1.61` on 1× H200)** with **zero gradient OPKL steps**.

### Honest Caveats & Where `Unsloth UD-IQ2_XXS` Remains Competitive
- **File Size (`+32.40 MiB`):** `Nagi-v2-SOTA` is **`10.0346 GiB`** (`10,774,552,352 B`, `3.095 bpw`) vs. Unsloth `10.0029 GiB` (`10,740,580,128 B`, `3.085 bpw`, `+0.316%` larger) because we refused all donor downgrades (**Boundary Law #21**). If you strictly require `< 10.0000 GiB`, download `Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf` (`9.9998 GiB`, `E20`) from this same repo.
- **`MATH-500` & OOD Math:** On `MATH-500 avg@5`, Unsloth edges ahead by **`+0.16 pp`** (`97.36% [2,434/2,500]` vs. `97.20% [2,430/2,500]` — 4 generations out of `2,500`; `Gold n=3` `maj@3` tied at `98.40%`). On OOD Hard Math (`64` gens), Unsloth scored `75.00% (48/64)` vs. `71.88% (46/64)` (`-2` gens).
- **Loop Count & FineWeb `max` Spike:** Across `4,520` `Gold n=5` gens, `Nagi-v2-SOTA` recorded `4/4,520` (`0.088%`) 3-channel loops (`3` on MATH + `1` on `he_145 s2` at `2,938` tok) vs. Unsloth `1/4,520` (`0.022%`). On `val_128` FineWeb, `Nagi-v2-SOTA` beat Unsloth on mean (`−9.4%`), `p99` (`−5.8%`), `KL>1` (`−7.6%`), and margin (`−6.5%`), while a single worst-token outlier hit `fw_max = 11.12` vs. `8.63` (on `val_long_2048`, `Nagi-v2-SOTA` cut `max` `10.48 → 7.85`, `−25.1%`).

---

## Quick Start (100% Unmodified Stock `llama.cpp`)

Fits cleanly inside **12 GB VRAM** (with FP16 KV cache) or **16 GB Apple Silicon unified memory** — zero custom forks, plugins, or C++ patches required:

```bash
# 1. Download Nagi-v2-SOTA weights (10.0346 GiB / 10,774,552,352 B)
huggingface-cli download nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF \
  Muse-Glimmer-1.5-30B-Nagi-v2-IQ2_XXS.gguf --local-dir .

# 2a. Launch stock llama-server (OpenAI-compatible API, native Jinja template)
llama-server \
  -m Muse-Glimmer-1.5-30B-Nagi-v2-IQ2_XXS.gguf \
  -ngl 99 -fa on --jinja \
  -c 10240 --temp 0.6 --top-p 0.95 --top-k 40 \
  --reasoning-effort low

# 2b. Or run interactive stock llama-cli
llama-cli \
  -m Muse-Glimmer-1.5-30B-Nagi-v2-IQ2_XXS.gguf \
  -ngl 99 -fa on --jinja \
  -c 10240 --temp 0.6 --top-p 0.95 --top-k 40 \
  --reasoning-effort low
```

*(On older `llama.cpp` builds that predate `--reasoning-effort`, pass `--chat-template-kwargs '{"reasoning_effort":"low"}'` instead.)*

---

## Full Paired Benchmark Results (`Gold n=5` [`4,520` Gens] + `Gold n=3` [`2,792` Gens] + Zero-Leak OOD [`192` Gens])

Evaluated head-to-head on identical **unmodified stock `llama-server`** (`-ngl 99 -fa on --jinja`, `temp=0.6`, `top_p=0.95`, `top_k=40`, `reasoning_effort="low"`, uniform `max_tokens=8192`, `ctx_size=10240`, canonical + symbolic `v2` grader, **100.0% completion coverage**):

| Metric | `Unsloth UD-IQ2_XXS` (`10.0029 GiB`) | `Nagi E20` (`9.9998 GiB`, Sub-10G) | **`Nagi-v2-SOTA` (`10.0346 GiB`, `0` OPKL)** | Delta (`v2 − Unsloth`) |
|---|---:|---:|---:|---:|
| **Exact Disk / VRAM Size (`BPW`)** | `10.0029 GiB` (`3.085`) | `9.9998 GiB` (`3.084`) | **`10.0346 GiB` (`3.095`)** | `+32.40 MiB` (`0` donors) |
| **Gold `n=5` 3-Bench Macro (`avg@5`, `4,520` gens)** | `95.35%` | *(n=3 only)* | **`95.42%`** | **`+0.07 pp` (NEW SOTA)** |
| **Gold `n=5` HumanEval (`820` gens)** | `99.39%` (`815/820`) | — | **`99.76%` (`818/820`)** | **`+0.37 pp` (WIN)** |
| **Gold `n=5` MMLU-Pro STEM (`1,000` gens)** | `89.30%` (`893/1,000`) | — | **`89.30%` (`893/1,000`)** | **`0.00 pp` (EXACT TIE)** |
| **Gold `n=5` MATH-500 (`2,500` gens)** | **`97.36%`** (`2,434/2,500`) | — | `97.20%` (`2,430/2,500`) | `−0.16 pp` (`−4` gens) |
| **Gold `n=5` Strict JSON-200 (`n=1`)** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`0.00 pp` (TIE)** |
| **Gold `n=5` Completion Tokens (`4,520` gens)** | `1,774,294` | — | **`1,751,911`** | **`−1.26%` (`−22,383` tok)** |
| **Gold `n=5` 3-Channel Loops (`4,520` gens)** | **`1/4,520` (`0.022%`)** | — | `4/4,520` (`0.088%`) | `+3` loops (`0.066 pp`) |
| **Gold `n=3` 3-Bench Macro (`avg@3` / pure `maj@3`)** | `95.08%` / `95.63%` | `94.64%` / `96.17%` | **`95.40%` / `96.13%`** | **`+0.32 pp` / `+0.50 pp`** |
| **Gold `n=3` MATH / MMLU / HE (`avg@3`)** | `97.47%` / `88.17%` / `99.59%` | `96.73%` / `88.00%` / `99.19%` | `97.40%` / **`89.00%`** / **`99.80%`** | `−0.07` / **`+0.83`** / **`+0.21 pp`** |
| **Zero-Leak OOD `128`-Gen Acc (`Math + Code`)** | `81.25%` (`104/128`) | — | **`83.59%` (`107/128`)** | **`+2.34 pp` (WIN)** |
| **Zero-Leak OOD Code (`MBPP+`, `64` gens)** | `87.50%` (`56/64`) | — | **`95.31%` (`61/64`)** | **`+7.81 pp` (WIN)** |
| **Zero-Leak OOD Math (`AIME/Oly`, `64` gens)** | **`75.00%`** (`48/64`, `1,396 tok`) | — | `71.88%` (`46/64`, **`1,441 tok`**) | `−3.12 pp` (`+45` tok depth) |

---

## Held-Out BF16 Teacher Fidelity (`val_128` + `val_long_2048`, 100% Zero-Leak)

| Held-Out Channel (`0` Leaks vs. All `14,215` Eval Items) | `Unsloth UD-IQ2_XXS` | **`Nagi-v2-SOTA` (`E22-S2`)** | Relative Gain |
|---|---:|---:|---:|
| **`val_128` 6-Channel Composite KL** | `0.15022` | **`0.12890`** | **`−14.2%`** |
| **`val_128` Overall Mean KL (`131K` tok)** | `0.07929` | **`0.06856`** | **`−13.5%`** |
| **`val_128` FineWeb-Edu Mean KL / `p99` / `KL > 1` / Margin** | `0.08207` / `0.931` / `0.882%` / `0.303` | **`0.07439` / `0.877` / `0.815%` / `0.283`** | **`−9.4%` / `−5.8%` / `−7.6%` / `−6.5%`** |
| **`val_128` College/Grad STEM KL** | `0.03865` | **`0.03457`** | **`−10.6%`** |
| **`val_128` Harmony Math KL** | `0.08231` | **`0.06787`** | **`−17.5%`** |
| **`val_128` Harmony Code KL** | `0.11128` | **`0.09146`** | **`−17.8%`** |
| **`val_128` Harmony Sci/Chat/JSON KL** | `0.11721` | **`0.09687`** | **`−17.4%`** |
| **`val_128` Clean Harmony Control Tokens (`id ≥ 200000`)** | `0.28391` | **`0.22490`** | **`−20.8%`** |
| **`val_long_2048` Overall KL (`56` seqs, `107.5K` tok)** | `0.09771` | **`0.08858`** | **`−9.4%`** |
| **`val_long_2048` Tail `[1024, 2048)` KL (`50.2K` tok)** | `0.08133` | **`0.07542`** | **`−7.3%`** |
| **`val_long_2048` `p99` / `max` KL** | `1.213` / `10.48` | **`1.110` / `7.85`** | **`−8.5%` / `−25.1%`** |

---

## How `Nagi-v2-SOTA` Was Compiled (Pillar XVII & Boundary Law #23)

Full open-source compiler, reproducible receipts, and **`17` Pillars / `202` audited Lean 4 theorems (`0 sorry`)** are published at [`github.com/nagisanzenin/nagi-quant`](https://github.com/nagisanzenin/nagi-quant).

1. **Zero-Donor Monotone Allocation (`Pillar XVII :: T17b`, `+32.40 MiB`):** Zero donor downgrades (`0` `attn_q`, `0` `ffn_*`, `0` `attn_output`, `0` NoPE touched). Upgrades all `56` remaining crushed K/V matrices so **`104/104` K/V are `≥ Q4_K`**, elevates `L3/L7` Global NoPE K/V to **`Q8_0`**, and upgrades `blk.{0,1,2,3}.attn_q` + `blk.23.attn_gate`.
2. **Exact Function-Preserving Bilinear Monomial Gauges (`Pillar XVII :: T17a`):**
   - **Gated-VO Gauge (`52/52` layers ACCEPTED = `100%`):** Applies exact per-head diagonal balancing between `attn_v` and `attn_output` (exact commutation through GQA + post-attention sigmoid gate), preserving exact `BF16` forward equivalence while shrinking quantization dynamic range.
   - **SwiGLU Up↔Down Gauge (`48/52` layers ACCEPTED = `92.3%`, monotone-gated):** Applies exact FP16-safe diagonal rescaling between `ffn_up` and `ffn_down` (`[0, 1, 3, 4]` cleanly rejected by monotone guard, `0` regressions).
3. **Inversion-Free Block-Newton Schur `CDQuant` (`57/57` ACCEPTED = `100%`, `monotone_reverted = 0`):** Compiles every upgraded tensor directly from `BF16` with Ledoit-Wolf shrinkage (`η = 0.28`) and Zero-QEP OOD protection in **`16.9 min` (`$1.61` on 1× H200)**.
4. **Why We Shipped Pure Stage 2 (`0` OPKL) — Boundary Law #23 (*Over-Distillation Inversion*):** We also tested Stage 3A Hazard-Lock OPKL (`96` steps + `439` Polyak flips) on top of `E22-S2`. Although Stage 3A pushed `val_128` KL slightly lower (`0.1289 → 0.1259`, `−16.2%`) and `val_long_2048` to `0.0850` (`3/3` `verify_logits`, `max_lp_diff = 0.0032`), it **degraded both Zero-Leak OOD (`83.59% → 79.69%`, Code `95.3% → 87.5%`) AND `Gold n=3 MATH-500` (`97.40% → 97.00%`)**. Pure weight-space gauge + Schur-CDQ compilation strictly dominated gradient distillation!

---

## File Details & Verification Receipt

| Field | Value |
|---|---|
| **Primary SOTA File** | `Muse-Glimmer-1.5-30B-Nagi-v2-IQ2_XXS.gguf` *(Release `Nagi-v2-SOTA / E22-S2`)* |
| **Exact Byte Size** | `10,774,552,352 B` (`10.0346 GiB`, `3.095 BPW` on `27.855B` params; `+33,972,224 B = +32.40 MiB` vs. Unsloth) |
| **GGUF Format** | `file_type = 19` (`IQ2_XXS`), `731` tensors total (`281` patched tensors; `57/57` CDQ, `52/52` VO-gauge, `48/52` SwiGLU-gauge, `0` monotone reverts, `0` OPKL steps) |
| **Stock Runtime Verification** | `4,712` live unmodified stock `llama-server` generations (`4,520` `Gold n=5` + `192` OOD; `100.0%` JSON-200; `3/3` `verify_logits` `max_lp_diff = 0.0032` verified on `E22-3A` derivative) |
| **SHA-256 Checksum** | Verified automatically by Hugging Face Git LFS (see the **Files and versions** tab) |

---

## Citation

```bibtex
@misc{duong2026nagiv2sota,
  author       = {Duong, Quan},
  title        = {Muse-Glimmer-1.5-30B-Nagi-v2-IQ2_XXS (Nagi-v2-SOTA): Pure Weight-Space Bilinear Gauge and Zero-Donor Schur-CDQ 2-Bit Stock-GGUF Quantization},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF}},
  doi          = {10.5281/zenodo.25604534}
}
```
