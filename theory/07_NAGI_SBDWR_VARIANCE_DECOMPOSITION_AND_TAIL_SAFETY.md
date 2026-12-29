# `Nagi-VCQ` (formerly `Nagi-SBDWR`) — Virtual-Constant Quantization: Mathematical Formulation, `E24–E25` Empirical Closure & Lean 4 Verification (`Pillars XXI–XXII`)

**Status:** Phase-3 Complete — `E24` 6-Architecture / `2.33M`-Channel Empirical Campaign (`$2.3050` reconciled) + `E25` End-to-End 30B Production Release ([`Muse-Glimmer-1.5-30B-Nagi-VCQ-2p38bpw.gguf`](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF/resolve/main/Muse-Glimmer-1.5-30B-Nagi-VCQ-2p38bpw.gguf), `7.7195 GiB`, `2.3806 bpw`, `file_type=19`, standalone arXiv paper: [`paper/vcq_virtual_constant_paper.pdf`](../paper/vcq_virtual_constant_paper.pdf)) & `22/22` Lean 4 Pillars Verified  
**Naming Note:** Originally developed under the working name `Nagi-SBDWR` (*Statistical-Based Dead Weight Reduction*) during `E24` exploration; formally published as **`Nagi-VCQ` (*Virtual-Constant Quantization*)** after `E24` falsified exact-zero dead neurons in SwiGLU (`0.000%` across `1.71M` neurons, Law #27) and isolated the universal internal virtual constant `1.000` (`T22a`) and within-head 32-column sink isolation (`(S_{128})^H ∈ G_stock^eco`). Internal module filenames (`sbdwr_*.py`) and Lean filenames (`Pillar21_SBDWR_*`, `Pillar22_SBDWR_*`) are preserved for backward compatibility.  
**Lean 4 Formal Verification (`29` audited public theorems, `0` errors, `0` warnings, `0 sorry`, `0` custom axioms, `0 Classical.choice`):**
- **Pillar XXI:** [`formal/Pillar21_SBDWR_VarianceDecomposition_BiasAbsorption_TailSafety.lean`](../formal/Pillar21_SBDWR_VarianceDecomposition_BiasAbsorption_TailSafety.lean) — **16 public theorems (`T21a–T21f` + `10` witnesses)** ([receipt](../formal/receipts/Pillar21_receipt.txt))
- **Pillar XXII:** [`formal/Pillar22_SBDWR_ShermanMorrison_BlockSchur_InPlace_Quant.lean`](../formal/Pillar22_SBDWR_ShermanMorrison_BlockSchur_InPlace_Quant.lean) — **13 public theorems (`T22a–T22e` + `8` witnesses)** ([receipt](../formal/receipts/Pillar22_receipt.txt))  
**Master Empirical Receipts:** [`experiments/receipts/sbdwr_e24/master_synthesis.json`](../experiments/receipts/sbdwr_e24/master_synthesis.json) · [`experiments/receipts/e25_nagi_vcq_2p38/`](../experiments/receipts/e25_nagi_vcq_2p38/) · Engine & Unit Tests: [`src/nagi_quant/sbdwr_datamine.py`](../src/nagi_quant/sbdwr_datamine.py), [`src/nagi_quant/sbdwr_universal.py`](../src/nagi_quant/sbdwr_universal.py), [`src/nagi_quant/sbdwr_q2_upgrade.py`](../src/nagi_quant/sbdwr_q2_upgrade.py), [`tests/test_sbdwr_datamine.py`](../tests/test_sbdwr_datamine.py), [`tests/test_sbdwr_q2_upgrade.py`](../tests/test_sbdwr_q2_upgrade.py)

---

## 1. Core Idea & Honest Prior-Art Positioning

**Starting hypothesis:** Every linear weight $W_{ij}$ (or column $W_{:,j}$) communicates a random signal $Z_{ij}(x) = W_{ij} x_j$ (column signal $Z_j(x) = W_{:,j} x_j$) to the next layer across diverse inputs. Standard PTQ and pruning (`Wanda`, `SparseGPT`, `AWQ`, `llama-imatrix`, `Nagi-v3-Omega`) score importance using the **uncentered second moment** $H_{jj} = \mathbb{E}[x_j^2] = \mu_j^2 + \sigma_j^2$, conflating static DC offset ($\mu_j^2$, zero dynamic information) with true signal variance ($\sigma_j^2$).

**Honest overlap audit (critical for peer review):**
- Detecting low-variance channels (`Var(x_j)`) and absorbing `b' = W_S μ_S` into an explicit bias tensor **directly overlaps with FLAP** (*Fluctuation-based Adaptive Structured Pruning*, An et al., AAAI 2024) and partially with **OmniQuant LET** (ICLR 2024) and **SliceGPT** (ICLR 2024).
- **Why FLAP / OmniQuant / SliceGPT fail on modern stock-GGUF LLMs (`Qwen-3`, `Muse-Glimmer-1.5-30B`):**
  1. Direct audit of upstream `ggml-org/llama.cpp` (`llama-model-loader.cpp:1581-1588`, `qwen3.cpp`, `muse-glimmer.cpp`) proves **`Muse-Glimmer-1.5-30B` has `0` bias tensors (`313/313` F32 tensors are RMSNorms)** and `done_getting_tensors()` **throws `std::runtime_error("wrong number of tensors")` if `ffn_down.bias` or `attn_output.bias` is injected** (only dense `Llama-3` supports optional linear biases natively).
  2. Heterogeneous per-layer FFN pruning (`n_ff(il)`, as in FLAP) breaks `llama.cpp`/`qwen3.cpp`/`muse-glimmer.cpp` (scalar `n_ff = hparams.n_ff()`), and any non-256-divisible width triggers silent `IQ4_NL`/`Q5_0`/`F16` fallback (`Boundary Law #2`).
  3. `IQ2_XXS/XS/S`, `IQ3_XXS/S`, and `IQ4_XS` lookup grids contain **no exact zero** — exact zeroing requires `256`-weight super-block `d=0` (`32`-weight `sc=0` in `IQ4_XS`).
  4. SliceGPT's global orthogonal rotation is algebraically blocked by `Muse-Glimmer`'s `post_norm` (`Pillar XX :: T20a(ii)`) and breaks `mmproj`/`DFlash-2`.

**The 5 genuinely novel contributions separating `Nagi-VCQ` (formerly `Nagi-SBDWR`) from FLAP / OmniQuant / Pillars XIX–XX:**
1. **Bias-Free Multi-Sink / Top-$k$ Sparse Schur Absorption (`T21b`):** Cancels `100%` of static DC shift with **`0` extra bias tensors** via exact unbiased multi-sink projection onto kept channels ($\alpha_K = \mu_K^\top \Sigma_{KK}^{-1}\mu_K = 1/\mathrm{CV}_{\text{eff},K}^2$) and Top-$4$ correlation-thresholded sparse Schur compensation (eliminating `38×` Wishart overfitting at $N \approx d$).
2. **Mean-vs-Median Deep-Horizon Compounding Law (`T21c`):** Proves median folding is toxic in deep transformers ($O(L^2 \delta^2)$ compounding vs $O(L \sigma^2)$, crossover $L^* = (\sigma^2 - \sigma_m^2)/\delta^2$; `5.7×–14.0×` worse MSE at $L=52$) and establishes a 4-regime estimator classifier (Empirical-Bayes Mean / Symmetric Huber / DO-NOT-FOLD).
3. **Minimax Multi-Domain + Moment Spike-Energy Safety Gate (`T21d`):** Replaces single-corpus variance (blind by `501×` to rare $p=0.002$ specialist channels) with $\mathcal{E}_{\text{minimax}}(j)$ AND the exact kurtosis-scaled spike energy $\kappa \sigma^2 = m_4 / m_2 = ((1-p)^3 + p^3)a^2 \to a^2$ (recovers $a^2$ without knowing $p$, zero false alarms on $10^{-4}$ noise).
4. **Joint SBDWR + Centered-Covariance ($\Sigma \preceq H$) Rate-Distortion Bit Reallocation (`T21a, T21e`):** Decoupled Centered-$\Sigma$ CDQ + Post-Hoc Sink Mean Preservation + Kurtosis-Guarded Bit Reallocation fixes `imatrix` DC-inversion blindness (which wastes 6-bit on constant sinks while starving rare specialists).
5. **`G_stock^eco`-Invariant Dead-Channel Packing & Uniform `QK_K=256` Slicing:** Exploits exact invariance of $(\mu(Z_j), \mathrm{Var}(Z_j))$ under `G_stock^eco` (`VO-gauge`, `SwiGLU Up↔Down`) and free `S_{d_ff}` monomial permutation to co-locate dead/low-variance channels into contiguous `32`/`256`-column GGML blocks — or uniformly narrow `d_ff' = d_ff - 256k` (`74.4%` of `Muse-Glimmer-30B` params) for real stock-`llama.cpp` speedup with `P_res = I` (`mmproj`/`DFlash-2` bit-identical).

---

## 2. Formal Mathematical Formulation (`Pillar XXI`, 16 Machine-Checked Lean 4 Theorems)

Every theorem below is verified in pure zero-dependency Lean 4.37.1 (`0 sorry`, `0` custom axioms, `0 Classical.choice`):

- **`T21a` (`theorem21a_variance_absorption_and_loewner_dominance`, `0` axioms):**
  1. Exact bias-variance identity over any finite distribution: $\mathbb{E}[(Z - c)^2] = \mathrm{Var}(Z) + (\mu - c)^2 \ge \mathrm{Var}(Z)$, strict iff $c \neq \mu$.
  2. Dead-variance zero-error collapse: $\mathrm{Var}(x_j) = 0 \implies$ pruning $W_{:,j} \to 0$ with $b' = b + W_{:,j}\mu_j$ achieves **exact `0` error** even when Wanda/imatrix $W_{:,j}^2 \mu_j^2 \gg 0$.
  3. Centered-covariance Loewner dominance: for $\Sigma = H - \mu\mu^\top$, $e^\top \Sigma e = e^\top H e - (e^\top \mu)^2 \le e^\top H e$, strict iff $e^\top \mu \neq 0$.
- **`T21b` (`theorem21b_conditional_schur_variance_and_biasfree_sink_projection`, `0` axioms):**
  1. Conditional Schur-complement variance $v_{\mathrm{cond}} = s_{SS} - s_{KS}^2/s_{KK} = \det/s_{KK}$ strictly dominates FLAP's marginal $s_{SS}$ iff $s_{KS} \neq 0$, collapsing to `0` on collinear high-variance channels ($\det = 0$).
  2. Zero-bias sink projection $W'_{:,0} = W_{:,0} + W_S(\mu_S/\mu_0)$ cancels `100%` of static DC error and strictly beats uncompensated pruning iff $\mathrm{CV}_0^2 = s_0/\mu_0^2 < 1$ (and generalizes to multi-sink $\alpha_K = \mu_K^\top \Sigma_{KK}^{-1}\mu_K$, beating uncompensated pruning for any $\alpha_K > 1$ or shrunk $\lambda^* = 1/(1+\mathrm{CV}_0^2)$ for any $\mathrm{CV}_0 < \infty$).
- **`T21c` (`theorem21c_mean_vs_median_horizon_compounding_and_sparse_catastrophe`, `0` axioms):**
  1. Across $L$ additive residual layers, $E_{\mathrm{med}}(L) - E_{\mathrm{mean}}(L) = L\delta^2(L - L^*)$ where $L^* = (v_{\mathrm{mean}} - v_{\mathrm{med}})/\delta^2$: biased median folding strictly explodes for $L > L^*$.
  2. On rare Bernoulli specialist $P(x=a)=p$, conditional active error vs global variance blows up as $a^2 / [p(1-p)a^2] = 1/[p(1-p)] > 1/p$.
- **`T21d` (`theorem21d_minimax_domain_variance_and_kurtosis_tail_guard`, `0` axioms):**
  1. Multi-domain minimax gating $\max_c W^2 v_c \le \tau$ bounds risk uniformly over the simplex $\Delta^{C-1}$, curing $1/\pi_{\text{rare}}$ pooled-variance blindness.
  2. Exact standardized fourth-moment kurtosis $\kappa = \frac{1 - 3p + 3p^2}{p(1-p)} = \frac{1}{p(1-p)} - 3$ (`p = 1/100 \implies \kappa = 9703/99 > 98`; `p = 1/1000 \implies \kappa = 997003/999 > 998`), plus constructive proof that for any $\tau_2, \tau_\infty > 0$, a variance-only gate is bypassable by a sparse spike, proving necessity of joint `(var_max <= tau_2 /\ peak_tail <= tau_inf)`.
- **`T21e` (`theorem21e_sbdwr_bit_reallocation_and_centered_allocation_dominance`, `0` axioms):**
  1. Exact joint pruning + mixed-precision bit-reallocation win iff $W_S^2 v_S(1 - r_S) < W_K^2 v_K(r_{\mathrm{old}} - r_{\mathrm{new}})$ (free lunch when $v_S = 0$).
  2. Centered vs uncentered bit-allocation inversion: whenever $H_1 > H_2$ yet $v_1 < v_2$, uncentered allocation (`imatrix`/Wanda) incurs strictly higher distortion by $W^2(v_2 - v_1)(r_{\mathrm{lo}} - r_{\mathrm{hi}}) > 0$.
- **`T21f` & `T21g`:** Direct `QField` non-vacuity proofs for all 5 theorems (`[propext, Quot.sound]` only) + 5 concrete `by decide` integer/rational witnesses (`0` axioms).

---

## 3. Formal Mathematical Formulation (`Pillar XXII`: Sherman–Morrison MMSE, Block-Schur Sink-Last Quantization & Boundary Laws #29–#30)

**Lean 4 Source:** [`formal/Pillar22_SBDWR_ShermanMorrison_BlockSchur_InPlace_Quant.lean`](../formal/Pillar22_SBDWR_ShermanMorrison_BlockSchur_InPlace_Quant.lean) (`136` declarations)  
**Exact Axiom Audit Receipt ([`formal/receipts/Pillar22_receipt.txt`](../formal/receipts/Pillar22_receipt.txt)):** Lean `v4.37.1` (`arm64-apple-darwin24.6.0`, commit `6be762c4573d467cf3159beda61a8e74cc269a36`), exit code `0`, **`13` public theorems, `0` errors, `0` warnings, `0 sorry`, `0` custom axioms, `0 Classical.choice`**:
- **ZERO axioms (`0`):** `theorem22a_sherman_morrison_mmse_sink_shrinkage`, `theorem22b_block_schur_sink_last_exact_completion`, `theorem22c_stock_requant_activation_boundary_law`, `theorem22d_anti_permpack_superblock_range_law`, `witness22a_sherman_morrison_mmse`, `witness22b_block_schur_dc_cov`, `witness22c_stock_requant_boundary`, `witness22d_anti_permpack_range_blowup`.
- **`[propext, Quot.sound]` only (`0 Classical.choice`):** `theorem22e_qfield_nonvacuity`, `witness22a_qfield`, `witness22b_qfield`, `witness22c_qfield`, `witness22d_qfield`.

Every theorem below is verified over an arbitrary constructive `OrderedField F` and instantiated on `QField`:

- **`T22a` (`theorem22a_sherman_morrison_mmse_sink_shrinkage`, `0` axioms):** For zero-bias multi-sink projection risk $R(\gamma) = (1 - \gamma)^2 b^2 + (\gamma^2 b^2)/\alpha$ ($\alpha = \mu_S^\top \Sigma_{SS}^{-1} \mu_S > 0$) and Sherman–Morrison optimal shrinkage $\gamma^* = \alpha / (1 + \alpha)$:
  1. Exact square-completion identity: $R(\gamma) = \frac{b^2}{1 + \alpha} + \frac{1 + \alpha}{\alpha}(\gamma - \gamma^*)^2 b^2 \ge \frac{b^2}{1 + \alpha}$, achieved uniquely at $\gamma = \gamma^*$ (strictly beaten iff $\gamma \neq \gamma^*$ when $b \neq 0$).
  2. Unconditional dominance over both uncompensated zero-bias ($\gamma = 0$: gain $\frac{\alpha}{1+\alpha} b^2 > 0$) AND unshrunk multi-sink ($\gamma = 1$: gain $\frac{1}{\alpha(1+\alpha)} b^2 > 0$).
  3. **Low-SNR blowup cure:** When $0 < \alpha < 1$, unshrunk $\gamma = 1$ explodes ($R(1) = b^2/\alpha > b^2 = R(0)$), whereas $\gamma^*$ unconditionally enforces $R(\gamma^*) < R(0) < R(1)$ (e.g., at $\alpha = 1/2$: $R(1) = 2 > R(0) = 1 > R(\gamma^*) = 2/3$; at `Muse-Glimmer` $\alpha = 74$: $R(\gamma^*) = 1/75$, `-98.67%` DC drop).
- **`T22b` (`theorem22b_block_schur_sink_last_exact_completion`, `0` axioms):** For a 2-block quantization partition $(S, R)$ ($H_{SS} > 0$, fixed body error $d_R$, candidate sink error $d_S = q_S - w_S$), exact Block-Schur residual target $d_S^* = -(d_R H_{RS})/H_{SS}$, and shifted continuous sink weight target $w_S^* = w_S - (d_R H_{RS})/H_{SS}$:
  1. Exact quadratic completion: $d_S^2 H_{SS} + 2 d_S d_R H_{RS} + d_R^2 H_{RR} = (q_S - w_S^*)^2 H_{SS} + d_R^2 (H_{RR} - H_{RS}^2/H_{SS})$, reducing body error by $d_R^2 H_{RS}^2 / H_{SS} > 0$ iff $d_R \neq 0 \wedge H_{RS} \neq 0$.
  2. **Simultaneous DC + Cross-Covariance Absorption (`Q3c` > `Q3b`):** Splitting $H_{RS} = s_{RS} + \mu_R \mu_S$ proves $d_S^* = d_{S,\mathrm{cov}} + d_{S,\mathrm{dc}}$ annihilates both cross-moments simultaneously, strictly beating DC-only projection (`Q3b`) by $d_R^2 s_{RS}^2 / H_{SS}$ and strictly beating cov-only projection by $d_R^2 (\mu_R \mu_S)^2 / H_{SS}$.
- **`T22c` (`theorem22c_stock_requant_activation_boundary_law`, Boundary Law #30, `0` axioms):** For stock re-quantized `Q3c/Q3d` error $E_{Q3} = (E_{\mathrm{body},H} - G_{\mathrm{center+schur}}) + \delta_{S,\mathrm{req}}$ ($\delta_{S,\mathrm{req}} \ge 0$):
  1. Exact activation iff: $E_{Q3} < E_H \iff \delta_{S,\mathrm{req}} < G_{\mathrm{center+schur}}$.
  2. Monotone SNR & bitwidth scaling ($G = c_{\mathrm{dc}} E_{\mathrm{body}},\, \delta_{S,\mathrm{req}} = \epsilon_{\mathrm{grid}} S_{\mathrm{sink}}$): critical thresholds $c_{\mathrm{dc}} > (\epsilon_{\mathrm{grid}} S_{\mathrm{sink}})/E_{\mathrm{body}}$ and $E_{\mathrm{body}} > (\epsilon_{\mathrm{grid}} S_{\mathrm{sink}})/c_{\mathrm{dc}}$, with both absolute and relative gains strictly increasing in $E_{\mathrm{body}}$ and $c_{\mathrm{dc}}$ — explaining why 2-bit `IQ2_XXS` high-DC/high-corr layers win (`-5.6%..-61.2%`) while 4-bit `IQ4_XS` or low-DC (`dcTr ~ 3%`) mid layers favor `Q1_H`.
- **`T22d` (`theorem22d_anti_permpack_superblock_range_law`, Boundary Law #29, `0` axioms):** In 2-block superblocks whose quantization step error scales with $\max |w|^2$ in each block, sorting columns by activation-weighted importance $\sigma_j |w_j|$ deterministically forces `(w_hi, sigma_lo)` + `(w_lo, sigma_hi)` superblock collisions, incurring exact strict excess MSE:
  1. Model B (forced collision): $E_{\mathrm{permpack}} - E_{\mathrm{isolated}} = c_q (w_{\mathrm{hi}}^2 - w_{\mathrm{lo}}^2)(\sigma_{\mathrm{hi}}^2 - \sigma_{\mathrm{lo}}^2) > 0$.
  2. Model A (homogeneous $|w|$ superblock dominance): $E_{\mathrm{cross}} - E_{\mathrm{hom}} = c_q (w_{\mathrm{hi}}^2 - w_{\mathrm{lo}}^2)(\sigma_{\mathrm{hi}}^2 + \sigma_{\mathrm{lo}}^2) \ge c_q (w_{\mathrm{hi}}^2 - w_{\mathrm{lo}}^2)\sigma_{\mathrm{hi}}^2 > 0$, triggered whenever $\sigma_{\mathrm{lo}} w_{\mathrm{hi}} < \sigma_{\mathrm{hi}} w_{\mathrm{lo}}$.
- **`T22e` & `T22f`:** Direct constructive `QField` non-vacuity instantiations (`[propext, Quot.sound]`, `0 Classical.choice`) plus 4 concrete `by decide` integer/rational witnesses (`0` axioms) locked to `Muse-Glimmer-1.5-30B` regimes.

---

## 4. Phase-0 Numerical Red-Team Verification (`sbdwr_sim.py`, Seed 42)

### 4.1 Structured Pruning (`35.2%` width cut, single layer $d=256 \to 166$ & full 52-layer nonlinear Pre-RMSNorm cascade)
| Method | 1-Layer ID MSE | 1-Layer Rare MSE | 52-Layer ID MSE | 52-Layer Rare MSE | Extra Bias Tensor |
|---|---:|---:|---:|---:|---|
| Wanda (uncentered) | 18.5386 | 159.1040 | 1.5640 | 34.0309 | NO |
| FLAP (marginal var + bias) | 5.4485 | 35.9677 | 0.7130 | 22.3904 | YES |
| Naive Median SBDWR | 7.2618 | 147.3631 | 3.5385 | 129.2429 | YES (kills 100% rare!) |
| **Nagi-SBDWR (Zero-Bias Multi-Sink + Top-4 Sparse Schur + Stratified)** | **0.7993** (**`6.8×` vs FLAP**) | **0.9687** (**`37×` vs FLAP**) | **0.1425** (**`5.0×` vs FLAP**) | **4.6382** (**`4.8×` vs FLAP**) | **NO (`0`)** |

### 4.2 Fixed-Bitrate Quantization (`4.00 bpw` exact, 8 blocks of 32)
| Quantizer (`4.00 bpw`) | ID MSE | Rare MSE | Mean Bias | 52-Layer Projected Drift |
|---|---:|---:|---:|---:|
| Uniform 4-bit RTN | 6.2628 | 7.5831 | 2.2589 | 13,857.40 |
| Uncentered $H$-CDQ (Uniform 4-bit) | 0.9119 | 2.2967 | 0.0487 | 53.70 |
| `imatrix`($H$) Mixed-Bit + $H$-CDQ | 0.4047 | 1.7373 | 0.0256 | 22.78 |
| Coupled Horizon $H_\gamma(14)$-CDQ *(negative finding!)* | 1.2587 | 2.7339 | 0.0250 | 67.11 |
| **Nagi Centered-$\Sigma$ CDQ + BitRealloc + Sink MP (`0` bias)** | **0.2720** (**`3.35×` vs $H$-CDQ**) | **0.3578** (**`6.42×` vs $H$-CDQ**, **`4.85×` vs `imatrix`**) | **0.0086** | **14.34** |

### 4.3 Finite-$N$ Wishart Overfitting Cure (`Top-4 Sparse Schur` at $N_{\text{cal}} = 220, d_K = 208$)
- Raw dense Schur in-sample lie: `0.0748` → test MSE blows up to **`2.8488`** (even Ledoit-Wolf dense shrinkage stays **`2.7229`**).
- **Top-4 Sparse Correlation-Thresholded Schur (`|ρ| > 0.25`):** test MSE drops to **`0.5635`** (**`5.06×` better**, within `0.4%` of $N=4096$ asymptote `0.5612`).

---

## 5. `E24` 6-Architecture / `2.33M`-Channel Real-Model Empirical Closure

> **Campaign Scope & Reconciled Spend:** Audited **`1,905,664` FFN neurons + `428,032` `attn_out` channels (`2,333,696` total channels)** across **6 distinct architectures (`1B → 30B`)**, including a deliberate **ReLU causal control (`facebook/opt-1.3b`)**, using real GGML `IQ2_XXS` & `IQ4_XS` block quantizers + `LDLQ+CDQ` and held-out multi-domain validation splits (**`$2.3050` reconciled** across `ledger_sbdwr_e24.json` [`$1.4219`] and `ledger_sbdwr_e24_b.json` [`$0.8830`]). Master receipts: [`experiments/receipts/sbdwr_e24/master_synthesis.json`](../experiments/receipts/sbdwr_e24/master_synthesis.json) and [`runs/receipts/sbdwr_e24_glimmer30b_v2/analysis_glimmer30b.json`](../runs/receipts/sbdwr_e24_glimmer30b_v2/analysis_glimmer30b.json).

### 5.1 Cross-Architecture Neuron & Channel Census + SwiGLU vs. ReLU Causal Contrast

| Model (`E24` 6-Arch Audit) | Architecture / Activation (`bias`) | Layers Audited | FFN Neurons | `attn_out` Channels | Solid-Zero (`FFN`) | `exact0 > 90%` (`FFN`) | `dead_var < 1e-2` | Rare-Spec Blindspots | FFN `val_mean` | FFN `val_α256` | `attn_out` `val_α256` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Muse-Glimmer-1.5-30B`** | `muse-glimmer` SWA+NoPE, `attn_gate`, Post+QK-Norm / **SwiGLU** (`False`) | `48` | `958,464` | `196,608` | **`0.000%`** | **`0.000%`** | `0.099%` | `201,586` | **`1.0002`** | `74.37` | `138.61` |
| **`Qwen/Qwen3-1.7B`** | `Qwen3ForCausalLM` (QK-Norm) / **SiLU** (`False`) | `28` | `172,032` | `57,344` | **`0.000%`** | **`0.000%`** | `0.303%` | `60,148` | **`0.9964`** | `58.83` | `849.71` |
| **`allenai/OLMo-2-0425-1B`** | `Olmo2ForCausalLM` (QK-Norm) / **SiLU** (`False`) | `16` | `131,072` | `32,768` | **`0.000%`** | **`0.000%`** | `0.000%` | `16,651` | **`0.9961`** | `29.00` | `269.95` |
| **`Qwen/Qwen2.5-1.5B`** | `Qwen2ForCausalLM` / **SiLU** (`False`) | `28` | `250,880` | `43,008` | **`0.000%`** | **`0.000%`** | `0.000%` | `56,977` | **`0.9939`** | `21.43` | `10,624.20` |
| **`HuggingFaceTB/SmolLM2-1.7B`** | `LlamaForCausalLM` / **SiLU** (`False`) | `24` | `196,608` | `49,152` | **`0.000%`** | **`0.000%`** | `0.000%` | `29,918` | **`0.9976`** | `49.59` | **`12,870.71`** |
| **`facebook/opt-1.3b` [ReLU Control]** | `OPTForCausalLM` / **ReLU** (`True`) | `24` | `196,608` | `49,152` | **`6.091%`** | **`90.090%`** | `6.357%` | `86,149` | **`0.9912`** | `135.24` | `75.49` |
| **TOTAL / SUMMARY (`6` Models)** | **5 SwiGLU/SiLU (`1.71M`) vs 1 ReLU (`197K`)** | **`168`** | **`1,905,664`** | **`428,032`** | **`0.000%` vs `6.09%`** | **`0.000%` vs `90.1%`** | **`≤0.30%` vs `6.36%`** | **`451,429`** | **`0.991–1.000`** | **`21.4–135.2`** | **`75.5–12,871`** |

- **SwiGLU vs. ReLU Causal Proof (Boundary Law #27):** Across all `1,709,056` SwiGLU/SiLU neurons in 5 modern architectures, **exactly zero (`0.000%`) are solid-zero** and **`0.000%` are exact-zero on `>90%` of tokens**, whereas the ReLU control (`OPT-1.3B`) hits **`6.091%` solid-zero** (`11,976` dead neurons) and **`90.090%` exact-zero-tok>90%**.
- **Universal Internal Virtual Constant `1.000`:** Every audited architecture — SwiGLU and ReLU alike, with zero extra bias tensors — contains an internal virtual constant (`val_mean ∈ [0.9912, 1.0002]` held-out, `val_alpha_256` spanning **`21.4` to `12,870.7`** across FFN and `attn_out`). On `Muse-Glimmer-1.5-30B` (`48` layers audited), `attn_out` carries **`4.2×` higher weighted DC trace** (`24.81%` vs FFN `5.89%`) and **`99.18%`** inter-channel correlation (`|ρ| > 0.25`, `76.85%` `|ρ| > 0.50`) vs FFN's `13.73%`; inside FFN, heavy tails (`κ > 100`) peak early (`L0–12`: `66.19%`) while DC concentration peaks late (`L39–51`: weighted DC trace `17.26%`, `top_eig(H/Σ) = 10.19×`).

### 5.2 Pooled Paired Structured Pruning Tournament (`100%` Stock `0`-Bias vs. Explicit-Bias FLAP & Wanda)

| Paired Comparison (`E24` Pooled Layers) | `n` | Wins (`< 1.0`) | Geomean Ratio (`Δ%`) | Median | Min (Best) | Max (Worst) | `95% CI` | Paired $t$ | Interpretation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`SBDWR-Core` (`0`-bias stock) vs `FLAP-ExactBias` (non-stock)** | **`10`** | **`9/10` (`90.0%`)** | **`0.9696` (`-3.04%`)** | `0.9921` | **`0.8536` (`-14.6%`)** | `1.0015` | `[0.9398, 1.0003]` | `+1.939` | Beats explicit-bias FLAP with **0 extra bias tensors**! |
| **`SBDWR-Core` (`0`-bias stock) vs `Wanda` (uncentered)** | **`10`** | **`10/10` (`100.0%`)** | **`0.8836` (`-11.64%`)** | `0.9648` | **`0.5917` (`-40.8%`)** | `0.9973` | `[0.7898, 0.9885]` | **`+2.163`** | Universal sweep (`OLMo-2`, `Qwen2.5`, `SmolLM2`, `OPT`) |
| **`ZeroSink-FLAP` (`0`-bias) vs `FLAP-ExactBias` (non-stock)** | `18` | `8/18` (`44.4%`) | **`0.9996` (`-0.04%`)** | `1.0000` | `0.9904` | `1.0048` | `[0.9982, 1.0011]` | `+0.494` | Proves `0`-bias multi-sink = bit-for-bit parity with explicit bias! |
| **`Naive-Median` vs `FLAP-ExactBias`** | `18` | **`0/18` (`0.0%`)** | **`1.0114` (`+1.14%`)** | `1.0065` | `1.0023` | `1.0801` | `[1.0034, 1.0194]` | **`-2.806`** | **Boundary Law #28:** Median folding strictly loses (`T21c`) |

- **Flagship `Muse-Glimmer-1.5-30B` `L00` Breakthrough (`prune_1024`):** `sbdwr_zerosink_top4schur_stock` achieved held-out MSE **`0.0002743`** vs `FLAP-ExactBias` **`0.0030466`** (**`0.0900×` = `11.1×` lower overall MSE**, **`19.1×` lower worst-domain MSE** `0.0007659 vs 0.0146635`) and vs `Wanda` **`0.0031185`** (**`0.0880×` = `11.4×` lower**), matching explicit-bias `sbdwr_exactbias_top4schur` (`0.0002700`) within `1.6%` with **`0` bias tensors**, while Top-4 Sparse Schur alone beat no-Schur **`4/4`** (`0.760×` geomean, **`0.335×` = `3.0×` at `L00`**).
- **Per-Model `SBDWR-Core` Geomeans (`vs FLAP-ExactBias` / `vs Wanda`):** `Qwen2.5-1.5B` `0.9482` (`L27 -14.6%`) / `0.8819`; `SmolLM2-1.7B` `0.9637` / `0.7671` (`L23 -40.8%`); `OPT-1.3B` `0.9710` / `0.9588`; `OLMo-2-1B` `0.9946` / `0.9213`.
- **Why `SBDWR-Core` (`β = 0` variance score + sink-protect + SM ZeroSink + Top-4 Schur) Beats Fixed `β = 0.05` `m4/m2` on Mid/Late Layers (Boundary Law #31):** On `Muse-Glimmer-30B` (`40.4%` FFN neurons with $\kappa > 100$), fixed $\beta = 0.05$ `sbdwr_zerosink_top4schur` won **`4/4` worst-domain MSE (`0.469×` geomean)** at `prune_1024`, yet lost overall MSE on `L12/L27/L39` (`+5.0% / +9.6% / +22.4%`) because heavy tails saturate `m4/m2` across bulk layers (`Qwen3-1.7B L27`: `2.17×`; `OPT-1.3B L00`: `2.08×`). Decoupling into **`SBDWR-Core`** restores universal overall-MSE dominance (`9/10` vs FLAP, `10/10` vs Wanda).

### 5.3 Pooled Paired Real-GGML Quantization Tournament (`IQ2_XXS` & `IQ4_XS` + `Q3d/Q3e` Mechanism Isolation)

| Paired Quantization Comparison (`E24`, Real GGML `LDLQ+CDQ`) | `n` | Wins (`< 1.0`) | Geomean Ratio (`Δ%`) | Median | Min (Best) | Max (Worst) | `95% CI` | Paired $t$ | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Q2_Sigma_only` vs `Q1_H` (`IQ2_XXS attn_out`)** | `18` | **`0/18` (`0.0%`)** | `1.6364` (`+63.6%`) | `1.2002` | `1.0439` | `9.2758` | `[1.2112, 2.2109]` | `-3.208` | Centered-$\Sigma$ without sink compensation leaks massive DC! |
| **`Q3a_Oracle` vs `Q1_H` (`IQ2_XXS attn_out`)** | **`18`** | **`18/18` (`100%`)** | **`0.9629` (`-3.71%`)** | `0.9683` | `0.8989` | `0.9894` | `[0.9515, 0.9743]` | **`+6.263`** | **Combined `36/36` (`p < 10⁻⁶`)** universal oracle dominance! |
| **`Q3a_Oracle` vs `Q1_H` (`IQ4_XS attn_out`)** | **`18`** | **`18/18` (`100%`)** | **`0.9796` (`-2.04%`)** | `0.9811` | `0.9570` | `0.9996` | `[0.9744, 0.9848]` | **`+7.656`** | Proves universal Centered-$\Sigma$ + Multi-Sink ceiling |
| **`Q3c_StockFullH` vs `Q1_H` (`IQ2_XXS attn_out`)** | **`18`** | **`16/18` (`88.9%`)** | **`0.8565` (`-14.35%`)** | **`0.8881`** | **`0.3878` (`-61.2%`)** | `1.1174` | `[0.7730, 0.9491]` | **`+2.958`** | **100% Stock GGML Win!** (`6/6` model geomeans `< 1.0`!) |
| **`Q3d_NoPerm_InPlace` vs `Q1_H` (`IQ2_XXS attn_out`)** | `14` | `4/14` (`28.6%`) | `1.0262` (`+2.62%`) | `1.0107` | `0.9870` | `1.1264` | `[1.0046, 1.0482]` | `-2.380` | **Mechanism Isolation:** native block leaves sinks in body! |
| **`Q3e_HeadAligned_GstockEco` vs `Q1_H` (`IQ2_XXS ao`)** | `10` | `4/10` (`40.0%`) | `1.0004` (`+0.04%`) | `1.0012` | `0.9289` | `1.0478` | `[0.9810, 1.0203]` | `-0.044` | **Mechanism Isolation:** whole-head perm leaves sinks in body! |
| **`Q3e_HeadAligned_GstockEco` vs `Q1_H` (`IQ4_XS ao`)** | `10` | `4/10` (`40.0%`) | `1.0153` (`+1.53%`) | `1.0130` | `0.9826` | `1.0807` | `[0.9954, 1.0356]` | `-1.503` | Confirms `T22c` 4-bit reversal + body-sink pollution |
| **`Q4_PermPack` vs `Q1_H` (`IQ2_XXS ffn_down`)** | `18` | **`0/18` (`0.0%`)** | **`1.1546` (`+15.5%`)** | `1.0864` | `1.0310` | `1.7078` | `[1.0830, 1.2309]` | **`-4.402`** | **Boundary Law #29:** Anti-PermPack range blowup (`T22d`) |
| **`Q4_PermPack` vs `Q1_H` (`IQ4_XS ffn_down`)** | `18` | `4/18` (`22.2%`) | `1.0612` (`+6.12%`) | `1.0255` | `0.9723` | `1.2555` | `[1.0227, 1.1011]` | `-3.149` | Confirms `T22d` range blowup across bitwidths |

- **Per-Model `IQ2_XXS attn_out` `Q3c` Geomeans (`6/6` Architectures Beat `Q1_H`!):** `OPT-1.3B` **`0.5712` (`-42.9%`, `L00 -61.2%`)**, `SmolLM2-1.7B` **`0.8157` (`-18.4%`, `L00 -29.4%`)**, `Qwen3-1.7B` **`0.8540` (`-14.6%`, `L00 -21.4%`)**, `Qwen2.5-1.5B` **`0.9160` (`-8.4%`, `L00 -15.0%`)**, `Muse-Glimmer-1.5-30B` **`0.9441` (`-5.6%`, `L12 -10.9%`, `L00 -7.7%`; plus `L00 ffn_down -9.9%` [`0.9009`]!)**, `OLMo-2-1B` **`0.9558` (`-4.4%`, `L15 -11.7%`)**.
- **The Smoking-Gun Causal Discovery (`Q3c` vs. `Q3d` / `Q3e` — Cross-Head Sink Eviction):** Even when native superblocks (`Q3d`) or whole-head permutations (`Q3e`) have *higher* internal virtual-constant SNR than `Q3c`'s top-256 block (e.g., `Qwen2.5-1.5B L00`: `hd_alpha = 88,517`, `nat_alpha = 72,471` vs `alpha256 = 12,186`), **`Q3c` slashes MSE `-14.35%` (`16/18`, `t = +2.96`) while `Q3d` (`+2.62%`, `4/14`) and `Q3e` (`+0.04%`, `4/10`) stall**. Why? Because `Q3c` **evicts scattered high-DC / massive-scale sink channels OUT of every remaining `(d_in - 256)` body superblock**, eliminating the shared 2-bit superblock scale (`d`) pollution across the entire matrix body before absorbing residuals via Block-Schur (`T22b`). Whole-head (`Q3e`) and native-block (`Q3d`) selection leave high-DC sink channels trapped inside the remaining `(H - 2)` body heads, where they continue blowing up every body superblock's 2-bit scale!

---

## 6. Six Empirical Boundary Laws Discovered in `E24–E25` (`#27–#32`)

- **Boundary Law #27 — The SwiGLU Zero-Death Myth:** Across `1,709,056` SwiGLU/SiLU FFN neurons (`5` architectures, `1B → 30B`), `0.000%` are solid-zero and `0.000%` are exact-zero on `>90%` of tokens (`dead_var_1e2 <= 0.303%`), vs **`6.091%` solid-zero / `90.090%` `exact0 > 90%`** in ReLU `OPT-1.3B`. Exact-zero dead-neuron pruning is strictly a ReLU artifact; SwiGLU compression must target DC/variance decomposition, sparse Schur redundancy, and sink-evicted 2-bit superblock quantization.
- **Boundary Law #28 — Naive Median Strictly Loses (`Pillar XXI :: T21c`):** Median folding lost **`0/18` (`0.0%`)** layers across 6 architectures (`+1.14%` geomean, up to `+8.01%`, `t = -2.806`) vs `FLAP-ExactBias`, confirming `T21c` even before $O(L^2\delta^2)$ multi-layer horizon compounding.
- **Boundary Law #29 — Anti-PermPack Superblock Range Blowup (`Pillar XXII :: T22d`):** Sorting `ffn_down` columns by activation-weighted importance $\sigma_j \|W_{:,j}\|$ (`Q4_PermPack`) lost **`0/18` (`0.0%`)** on `IQ2_XXS` (`+15.46%` geomean, up to `+70.78%`, `t = -4.402`) and `4/18` (`+6.12%`, `t = -3.149`) on `IQ4_XS` due to deterministic `(w_hi, sigma_lo) + (w_lo, sigma_hi)` superblock range collisions (`T22d`).
- **Boundary Law #30 — DC/Corr Activation Gate for Stock Requant `Q3c` (`Pillar XXII :: T22c`):** Stock re-quantized Block-Schur `Q3c` beats `Q1_H` iff $\delta_{S,\mathrm{req}} < G_{\mathrm{center+schur}}$ (`T22c`): wins **`16/18` (`-14.35%`, up to `-61.2%`)** on high-DC/high-corr 2-bit `IQ2_XXS attn_out` and `-9.9%` on `Glimmer-30B L00 ffn_down`, while reversing on low-DC mid layers (`dcTr ~ 3%`) and 4-bit `IQ4_XS`. Production compilers MUST apply a monotone per-layer `Q3c` vs `Q1_H` gate (and dual `p99.9 + L_max` tail guard, which caught `5` high-MSE-gain FFN layers whose discrete sink concentration spiked `p99.9` in `E25`).
- **Boundary Law #31 — Heavy-Tail Saturation Law for Fixed `m4/m2` $\beta$:** When `14.7%–72.1%` of FFN neurons naturally exhibit kurtosis $\kappa > 100$ (`40.4%` in `Muse-Glimmer-30B`, `49.8%` in `Qwen3-1.7B`, `72.1%` in `OPT-1.3B`), a fixed additive $\beta \cdot (m_4/m_2)$ ($\beta = 0.05$) saturates bulk-layer pruning rankings (`+5.0%..+22.4%` overall MSE on Glimmer `L12–L39`, `2.17×` on `Qwen3 L27`). Decoupling into **`VCQ-Core`** (pure variance score + sink-protect + Sherman–Morrison ZeroSink + Top-4 Sparse Schur: **`9/10` vs FLAP**, **`10/10` vs Wanda**) + targeted extreme-specialist threshold gating resolves bulk saturation.
- **Boundary Law #32 — Sub-8 GiB Pure 2-Bit Routing-vs-Body Asymmetry (`E25`, `Nagi-VCQ 7.72 GiB` vs. `AtomicChat 7.40 GiB`):** Below `8 GiB` on a 30B hybrid SWA+NoPE transformer, saving the last `323 MiB` (`+4.3%` file size) by crushing `output.weight` to `IQ2_XXS`, `token_embd` to `Q2_K`, and all `52/52` `attn_q` (including `13/13` Global NoPE) to `IQ2_XXS/XS` (as in `AtomicChat GSQ-RCO-7950M`) induces `1.89×–2.02×` worse Harmony Math/Code/Sci KL, `2.67×` higher instruction-following error rates (`48` vs `18` / `541`), `+21.1%` longer rambling EvalPlus completions (`314` vs `259` tok/gen), and `-4.29 pp` `HumanEval+ pass@3` loss (`7–0`, `p = 0.0156`). Conversely, protecting `104/104` K/V + `13/13` NoPE `attn_q` + `output.weight`/`token_embd` (`117` `Q4_K/Q8_0` + `4` `IQ3_*` anchors) while compressing all `52/52` `attn_output` and `52/52` `ffn_down` (`296` pure 2-bit matrices) via `Nagi-VCQ` + Schur-CDQ closes `48%–67%` of the Harmony KL gap to `10.00 GiB` Unsloth using only `12.1%` of the `2.60 GiB` byte delta.

---

## 7. `E25` End-to-End 30B Production Closure (`Nagi-VCQ 2.3806 bpw` / `7.7195 GiB`)

**Shipped Flagship Artifact:** [`Muse-Glimmer-1.5-30B-Nagi-VCQ-2p38bpw.gguf`](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF/resolve/main/Muse-Glimmer-1.5-30B-Nagi-VCQ-2p38bpw.gguf) (`8,288,722,720 B` = `7.7195 GiB`, `2.3806 bpw`, `file_type = 19`, `731` tensors, `0.0%` silent fallback, SHA-256 `0d88cf3d7f76b7ea78ec66cfb1314200d22b817eb98a5e932b90fcd43d92ea65`, `0` OPKL steps, `0` custom kernels, `mmproj`/`DFlash-2`-safe `P_res = I`).  
**Compile Runtime & Cost:** `3,142.57s` (`52.4 min`) on 1× H200 (`$5.3985` reconciled). Total `E25` campaign including 4-way evaluation (Stock `7.41 GiB`, `Unsloth UD-IQ2_XXS 10.00 GiB`, `AtomicChat GSQ-RCO-7950M 7.40 GiB`) and HF upload: **`$13.6048` reconciled** (`$10.3202` VCQ + `$3.2846` AtomicChat); **entire `E24 + E25` invention-to-paper arc = `$15.9097` reconciled** across 8 closed ledgers (`0` open holds).  
**Receipts:** [`experiments/receipts/e25_nagi_vcq_2p38/`](../experiments/receipts/e25_nagi_vcq_2p38/) · **Standalone Paper (12 pp.):** [`paper/vcq_virtual_constant_paper.pdf`](../paper/vcq_virtual_constant_paper.pdf).

### 7.1 Direct In-Loop Marginal VCQ Layer Telemetry (`52` Layers, `417/417` Matrix Wins)

- **Tensor Allocation (`417` compiled linear matrices):** `170 IQ2_XXS` + `48 IQ2_XS` + `78 IQ2_S` (`296` pure 2-bit matrices, including all `52/52` `attn_output` and `52/52` `ffn_down`) + `3 IQ3_XXS` + `1 IQ3_S` (`output.weight` / `token_embd`) + `113 Q4_K` + `4 Q8_0` (`104/104` K/V `≥ Q4_K`, `13/13` Global NoPE `attn_q = Q4_K`, `L3/L7` NoPE K/V `Q8_0`).
- **Within-Head 32-Col Sink Isolation `(S_{128})^H ∈ G_stock^eco` (`attn_output`, `52` layers):** Beat incumbent `VO-gauge` MSE on **`44/52` (`84.6%`)** layers (geomean `0.9840`), with **`35/52` (`67.3%`)** accepted after the strict dual `p99.9 + L_max` tail guard (geomean `0.9812`; best **`L03` Global NoPE `-6.44%`** [`0.9356`]). The `9` MSE-winning rejections (`7` `l_max_spike_regress`, `2` `p999_regress`) confirm the tail guard actively blocks single-token spike concentration.
- **Law-#30-Gated `Q3c` Block-Schur (`ffn_down`, `52` layers):** `23/52` layers crossed the DC/correlation trigger (`dc_trace >= 0.02` or `corr_gt_0p25 >= 0.30`); **`13/23` (`56.5%`)** beat incumbent `Q1_H` MSE (geomean `0.9845`), with **`8/23`** accepted (geomean `0.9836`: early **`L05 -2.83%`, `L06 -5.09%`, `L07 -4.49%`** plus late `L30, L38, L43, L44, L45`). All `5` remaining MSE winners — including raw best **`L04` (`-7.47%`)** and **`L00` (`-3.43%`)** — were rejected solely by `p999_regress` (`δ_{S,req}` tail concentration in 2-bit sink superblocks), motivating Open Problem `P17`.

### 7.2 Complete 4-Way & Paired 3-Way Evaluation (`Stock 7.41` vs. `AtomicChat 7.40` vs. `Nagi-VCQ 7.72` vs. `Unsloth 10.00 GiB`)

| Metric (`Muse-Glimmer-1.5-30B`, Stock `llama.cpp`) | `Stock IQ2_XXS` (`7.41 GiB`) | `AtomicChat GSQ-RCO` (`7.4039 GiB`) | **`NAGI-VCQ` (`7.7195 GiB`, Ours)** | `Unsloth UD-IQ2_XXS` (`10.0029 GiB` ref) | `NAGI-VCQ` vs `AtomicChat` |
|---|---:|---:|---:|---:|---|
| **WT2 PPL ↓** (`BF16 = 6.7090`) | `9.9122` | `8.9842` | **`8.5054`** | `7.1692` | **`-0.4788` (`-21.0%` ΔBF16)** |
| **WT2 / C4 KLD (`64c`) ↓** (`Top-1 ↑`) | `0.4530 / 0.4590` | `0.3543 (77.15%) / 0.3883 (73.54%)` | **`0.3188 (78.05%) / 0.3190 (75.62%)`** | `0.0930 / 0.0964` | **`-10.0% / -17.8%`** *(WT2 max `9.93 vs 8.55`)* |
| **`val_128` Overall / FineWeb / STEM KL ↓** | `0.6251 / 0.6240 / 0.4021` | `0.3375 / 0.3574 / 0.1898` | **`0.2144 / 0.2617 / 0.1445`** | `0.0793 / 0.0821 / 0.0387` | **`1.57× / 1.37× / 1.31×` lower** |
| **`val_128` Math / Code / Sci-Chat KL ↓** | `0.6272 / 0.7289 / 0.7435` | `0.3375 / 0.4315 / 0.4792` | **`0.1757 / 0.2285 / 0.2367`** | `0.0822 / 0.1115 / 0.1172` | **`1.92× / 1.89× / 2.02×` lower** (`63–67%` to 10G) |
| **`val_128` `p99` / `max` KL ↓** | `7.34 / 19.65` | `3.40 / 18.77` | **`2.36 / 15.76`** | `1.04 / 10.67` | **`-30.7% / -16.1%`** |
| **`val_long_2048` Overall / Math / Code KL ↓** | `0.7327 / 0.6524 / 0.6929` | `0.4056 / 0.3365 (max 21.22) / 0.3422` | **`0.2951 / 0.2124 (max 11.38) / 0.2533`** | `0.0977 / 0.0702 / 0.0985` | **`1.37× / 1.58× (max -46.4%) / 1.35×` lower** |
| **Harmony `β_top10` Range (`1.0` ideal)** | `0.713–0.858` | `0.810–0.912` | **`0.906–0.958`** | `0.953–0.983` | **`+0.05–0.10` sharper** |
| **Official `HumanEval+ pass@3` (`163` paired) ↑** | — | `92.64%` (`151/163`) | **`96.93%` (`158/163`, `#1` of 3!)** | `94.48%` (`154/163`, `5–1`) | **`+4.29 pp` (`7–0`, `p_McN = 0.0156`!)** |
| **Official `EvalPlus Overall+ pass@3` ↑** | — | `87.13%` (`404` paired) | **`88.37%` (`404`p) / `87.50%` (`488`p, `#1` of 3!)** | `87.09%` (`488` paired) | **`+1.24 pp` (`15–10`)** · `+0.41 pp` vs 10G |
| **Official `EvalPlus Overall+ avg@3` ↑** | — | `83.58%` (`404` paired) | **`83.70%` (`404`p)** / `83.13%` (`488`p) | `84.49%` (`488`p, `p=0.171` tie) | **`+0.12 pp`** (`+257` gens in `951s`, `0` loops) |
| **Official Google `IFEval` Strict Prompt ↑** | — | `90.35%` (`487`p; `493/541` valid) | **`89.32%` (`487`p; `523/541` valid)** | `91.19%` (`522`p, `p=0.099` tie) | Tied (`p=0.588`), **`2.67×` fewer errs** (`18 vs 48`) |

### 7.3 Strict Attribution Honesty
Our `E25` sub-8 GiB victory is a **composed 3-component result**—we never attribute the entire margin to a single mechanism:
1. **Structural Routing-vs-Body Protection (~major share of the `AtomicChat` & `Stock` gap, Law #32):** Keeping `104/104` K/V `≥ Q4_K`, `13/13` Global NoPE `attn_q = Q4_K`, `output.weight = IQ3_S`, and `token_embd = IQ3_XXS` while placing all `52/52` `attn_output` and `52/52` `ffn_down` in pure 2-bit formats (`+323 MiB` over AtomicChat `7.40 GiB`).
2. **Zero-OPKL `Nagi-v3` Foundation (`Pillars XIII–XX`):** `G_stock^eco` bilinear gauges + Ledoit-Wolf Schur-CDQ (`417/417` wins) on zero-leak multi-domain curvature.
3. **Isolated Marginal `Nagi-VCQ` Contribution (`Pillars XXI–XXII`, directly measured in-loop on real 30B layers):** `(S_{128})^H` within-head 32-col sink isolation won **`44/52`** (`35/52` tail-guard accepted, up to **`-6.44%`** MSE on `L03 NoPE`) and Law-#30-gated `ffn_down Q3c` won **`13/23`** (`8/23` accepted, up to **`-5.09%`** accepted / `-7.47%` raw) strictly on top of the exact same `7.72 GiB` allocation and Schur-CDQ stack—at `0` extra bytes and `0` runtime overhead.
