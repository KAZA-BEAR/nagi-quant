# First-Principles Mathematical Limits, Error Decomposition & `Nagi-Sim` Identifiability Theory (`Nagi V4`)

**Author:** `@v4-theorist` (First-Principles Mathematical Limit & V4 Optimization Theorist)  
**Target Architecture:** `Muse-Glimmer-1.5-30B` (`27,854,794,240` params, `52` layers = `39` SWA + `13` Global NoPE, `731` GGUF tensors, `417` linear matrices = `26,508,558,336` params, `token_embd.weight` = `1,344,831,488` params, `313` F32 RMSNorms = `5,617,664 B`, header = `13,138,208 B`, `BF16 WT2 PPL = 6.7090 ± 0.0455`)  
**Empirical & Formal Lock:** Every constant below is computed directly from real `nagi_quant` GGML codecs (`post_rco_codecs.py`, `apex_ldlq.py`, `qwen4_e27_compiler.py`), audited JSON receipts (`E01–E27`), and `24/24` Lean 4.37.1 pillars (`318` theorems, `0 sorry`). Cloud spend: **`$0.00`**.

---

## 1. Question 1 — Unified 5-Channel First-Principles Error Decomposition (`2.381`, `3.095`, `4.492` bpw)

### 1.1 Exact Telescoping Decomposition (`T25a`)

For total file byte budget $B_{\mathrm{tot}} = B_{\mathrm{lin}} + B_{\mathrm{embd}} + B_{\mathrm{norms+hdr}}$ and linear mean rate $\bar{b}_{\mathrm{lin}} = \frac{8 B_{\mathrm{lin}}}{N_{\mathrm{lin}}}$, define the nested sequence of constrained global minima over the true end-to-end divergence $D_{\mathrm{total}}(Q) := \mathrm{KL}(P_{\mathrm{BF16}} \,\|\, P_Q)$:
$$0 \;<\; D_{\mathrm{Zador\_Shannon}}(\bar{b}) \;\le\; D_{\mathrm{lat}}^\star(B_{\mathrm{tot}}) \;\le\; D_{\mathrm{alloc}}^\star(\mathbf{q}_{\mathrm{ship}}) \;\le\; D_{\mathrm{solv}}(\mathbf{q}_{\mathrm{ship}}, \eta, \omega) \;\le\; D_{\mathrm{sink}}(Q) \;\le\; D_{\mathrm{total}}(Q).$$

Telescoping yields the exact **Floor + 5 Orthogonal Gap Channels** equation:
$$D_{\mathrm{total}}(Q) \;=\; \underbrace{D_{\mathrm{Zador\_Shannon}}(b)}_{\text{Irreducible Info/Lattice Floor}} \;+\; \underbrace{D_{\mathrm{GGML\_codec\_gap}}(b)}_{\text{Channel 1: Stock Codec Penalty}} \;+\; \underbrace{D_{\mathrm{alloc\_KKT}}}_{\text{Channel 2: Integer KKT Deficit}} \;+\; \underbrace{D_{\mathrm{solver\_shrinkage\_OOD}}}_{\text{Channel 3: CDQ + Laws \#26/\#35}} \;+\; \underbrace{D_{\mathrm{sink\_reQ}}}_{\text{Channel 4: Law \#30 DC/Sink ReQ}} \;+\; \underbrace{D_{\mathrm{horizon\_tail}}}_{\text{Channel 5: Non-Quadratic / Horizon}}.$$

Where:
1. **Irreducible Information-Theoretic / Lattice Floor ($D_{\mathrm{Zador\_Shannon}}$):**
   For matrix Fisher-curvature sensitivities $w_m = \frac{1}{2} g_m \sigma_{W,m}^2 \mathrm{tr}(\Sigma_m)$ and parameter shares $p_m = N_m / N_{\mathrm{lin}}$, continuous KKT minimization of $\sum_{m=1}^{418} w_m \Gamma_{\mathrm{Zador}}(n_m) 2^{-2 b_m}$ subject to $\sum_m p_m b_m \le \bar{b}$ yields:
   $$D_{\mathrm{Shan}}(\bar{b}) \;=\; C_{\mathrm{geo}}\,2^{-2\bar{b}}, \qquad C_{\mathrm{geo}} := N_{\mathrm{all}}\prod_{m}\left(\frac{w_m}{N_m}\right)^{p_m}, \qquad D_{\mathrm{Zador},n}(\bar{b}) \;=\; \frac{G_n}{G_\infty}\,D_{\mathrm{Shan}}(\bar{b}) \;=\; (2\pi e\,G_n)\,C_{\mathrm{geo}}\,2^{-2\bar{b}},$$
   with $G_\infty = \frac{1}{2\pi e} \approx 0.0585498$.

   - **Marginal vs. Joint KLT+Waterfilling Shannon Floors:** For correlated activation Hessian $H \succ 0$ of dimension $d$, the **marginal (coordinate-wise) Shannon floor** is $D_{\mathrm{Shan}}^{\mathrm{marg}}(b) = \sigma_W^2 \frac{\mathrm{tr}(H)}{d} 2^{-2b}$, whereas the **joint transform-coded (KLT + reverse-waterfilling) Gaussian Shannon floor** in the high-rate regime is $D_{\mathrm{Shan}}^{\mathrm{KLT}}(b) = \sigma_W^2 (\det H)^{1/d} 2^{-2b} \le D_{\mathrm{Shan}}^{\mathrm{marg}}(b)$ (strictly smaller by the AM–GM spectral determinant ratio $\frac{(\det H)^{1/d}}{\mathrm{tr}(H)/d} \in (0, 1]$, e.g. `0.2504×` = `-6.01 dB` on AR(1) $\rho=0.65$; at `2.381 bpw` Glimmer, marginal W-only Shannon projects `WT2 PPL ~8.00` while full RHT+KLT Shannon projects `~7.22`).
   - **Pure Zador Lattice Shape Bound (`T25a`):** At fixed dimension without transform coding, moving from 8D $E_8$ ($G_8 = \frac{929}{12960} \approx 0.071682$) to 24D Leech ($G_{24} \approx 0.065771$) cuts lattice MSE by **only `-8.25%` (`-0.374 dB`)**, and even $E_8 \to \infty\text{-D}$ Shannon sphere ($G_\infty = \frac{1}{2\pi e} \approx 0.058550$) cuts pure lattice shape MSE by at most **`(G_8 - G_\infty)/G_8 = 18.32%` (`-0.879 dB`)** — proving why `QTIP`/trellis gains beyond `-0.88 dB` come primarily from **online RHT kurtosis Gaussianization (`40.4%` $\kappa > 100$ neurons) + superblock scale amortization**, not lattice packing alone!

2. **Channel 1 — Stock GGML Codec Gap ($D_{\mathrm{GGML\_codec\_gap}}$):**
   Every stock GGML block format $q \in \mathcal{Q}_{\mathrm{stock}}$ incurs exact multiplicative overhead $\gamma_{\mathrm{GGML}}(q) = D_{\mathrm{GGML}}(q;\mathcal{N}(0,1)) / 2^{-2 b_q}$ decomposing into scale metadata bits $b_{\mathrm{meta}}(q)$, finite-$n$ Zador factor $G_{n(q)}/G_\infty$, and finite-shell/clipping loss $\kappa_{\mathrm{shell}}(q)$:
   $$\gamma_{\mathrm{GGML}}(q) \;=\; 2^{2 b_{\mathrm{meta}}(q)} \cdot \frac{G_{n(q)}}{G_\infty} \cdot \kappa_{\mathrm{shell}}(q) \;>\; \frac{G_{n(q)}}{G_\infty} \;>\; 1, \qquad D_{\mathrm{GGML\_codec\_gap}}(B) \;=\; \sum_{m=1}^{418} w_m^\star\bigl(\gamma_{\mathrm{GGML}}(q_m^\star) - \Gamma_{\mathrm{Zador}}(n_m)\bigr) 2^{-2 b(q_m^\star)}.$$
   Define the **Unbreakable Stock-GGUF Lattice Floor**:
   $$D_{\mathrm{lat}}^\star(B) \;:=\; D_{\mathrm{Zador\_Shannon}}(B) + D_{\mathrm{GGML\_codec\_gap}}(B).$$

3. **Channel 2 — Discrete Bit-Allocation Deficit ($D_{\mathrm{alloc\_KKT}}$):**
   $$D_{\mathrm{alloc\_KKT}}(\mathbf{q}_{\mathrm{ship}}) \;=\; \sum_{m=1}^{418} E_m^\star(q_{\mathrm{ship},m}) \;-\; \min_{\substack{\mathbf{q} \in \prod_m \mathcal{Q}_{\mathrm{safe}}(m) \\ \sum_m B_m(q_m) \le B_{\mathrm{cap}}}} \sum_{m=1}^{418} E_m^\star(q_m) \;\ge\; 0.$$

4. **Channel 3 — Solver Nash Gap, Domain Curvature Waterbed (`Law #26`) & OOD Shrinkage Mismatch (`Law #35`, `T24g`):**
   $$D_{\mathrm{solver\_shrinkage\_OOD}} \;=\; \sum_{m=1}^{418} \Bigl[\underbrace{\bigl(E_m^{\mathrm{CDQ}(p)} - E_m^{\mathrm{CVP}}\bigr)}_{\text{Pass }p\text{ + Nash gap (T20b)}} \;+\; \underbrace{\bigl(c_{m,\mathrm{true}}(b_m) + \sigma_{m,\mathrm{shift}}^2\bigr)\bigl(\eta_m - \eta_m^\star(b_m)\bigr)^2}_{\text{Law \#35 shrinkage penalty (T24g)}} \;+\; \underbrace{\Delta E_{m,\mathrm{waterbed}}(\omega, \pi)}_{\text{Law \#26 guard reverts (T25b)}}\Bigr],$$
   where $\eta_m^\star(b_m) = \frac{\sigma_{m,\mathrm{shift}}^2}{c_{m,\mathrm{true}}(b_m) + \sigma_{m,\mathrm{shift}}^2}$ increases strictly with bitrate $b_m$ because $c_{m,\mathrm{true}}(b_m) \propto 2^{-2 b_m}$ shrinks $7\times\text{–}19\times$ from 2-bit to 4-bit while OOD covariance shift $\sigma_{m,\mathrm{shift}}^2$ is bitrate-invariant.

5. **Channel 4 — Virtual-Constant DC Pollution & Discrete Sink Re-Quantization (`Law #30`, `T22b–T22c`, `P17`, `P18`):**
   Under $H_m = \Sigma_m + \mu_m\mu_m^\top$, Centered-$\Sigma$ + Block-Schur sink absorption removes $G_{m,\mathrm{center+schur}} > 0$ from the body while injecting discrete sink re-quantization error $\delta_{m,S,\mathrm{req}}(q_m) \ge 0$:
   $$D_{\mathrm{sink\_reQ}} \;=\; \sum_{m \in \mathcal{M}_{\mathrm{VCQ\text{-}acc}}} \delta_{m,S,\mathrm{req}}(q_m) \;+\; \sum_{m \notin \mathcal{M}_{\mathrm{VCQ\text{-}acc}}} G_{m,\mathrm{center+schur}}.$$

6. **Channel 5 — Cross-Layer Drift, Softmax/Norm Nonlinearity & Autoregressive Horizon Tail ($D_{\mathrm{horizon\_tail}}$):**
   $$D_{\mathrm{horizon\_tail}} \;=\; D_{\mathrm{total}}(Q) \;-\; \frac{1}{2}\sum_{m=1}^{418}\mathrm{tr}\!\left(G_m \Delta W_m H_{m,\mathrm{deploy}} \Delta W_m^\top\right).$$

---

### 1.2 Verified Empirical Codec Table (`13` Real Stock GGML Formats on `nagi_quant` CPU Engine)

Measured directly on `32,768` Gaussian $\mathcal{N}(0,1)$ weights ($H = I$, 2-pass Schur-CDQ) and correlated AR(1) Hessian ($H_{ij} = 0.65^{|i-j|}$, comparing diagonal `imatrix` vs 2-pass Block-Newton Schur-CDQ):

| GGML Format | Block `(bsz, B)` | Exact `bpw` | Lattice Dim | Gaussian `MSE` | Shannon $2^{-2b}$ | $\gamma_{\mathrm{GGML}} = \frac{\mathrm{MSE}}{2^{-2b}}$ | Gap over Shannon | Effective Rate | Schur-CDQ Gain ($\rho=0.65$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `IQ1_S` | `(256, 50)` | `1.5625` | 8D grid | `0.199720` | `0.115599` | **`1.728×`** | `+2.37 dB` (`-0.394 bpw`) | `1.1681 bpw` | `-37.5%` |
| `IQ2_XXS` | `(256, 66)` | `2.0625` | 8D $E_8$ | `0.109273` | `0.057800` | **`1.891×`** | `+2.77 dB` (`-0.459 bpw`) | `1.6031 bpw` | `-38.5%` |
| `IQ2_XS` | `(256, 74)` | `2.3125` | 8D $E_8$ | `0.084542` | `0.040871` | **`2.069×`** | `+3.16 dB` (`-0.524 bpw`) | `1.7882 bpw` | `-39.2%` |
| `IQ2_S` | `(256, 82)` | `2.5625` | 8D $E_8$ | `0.059416` | `0.028900` | **`2.056×`** | `+3.13 dB` (`-0.520 bpw`) | `2.0426 bpw` | **`-41.8%`** |
| `Q2_K` | `(256, 84)` | `2.6250` | 1D `(d,dmin)` | `0.076340` | `0.026501` | **`2.881×`** | `+4.59 dB` (`-0.763 bpw`) | `1.8618 bpw` | `-28.6%` *(FALSIFIED full-tensor vs `IQ2_S`: `+28.9%` worse OOD MSE in `+0.0625 bpw` more!)* |
| `IQ3_XXS` | `(256, 98)` | `3.0625` | 4D $D_4$ | `0.033640` | `0.014450` | **`2.328×`** | `+3.67 dB` (`-0.610 bpw`) | `2.4529 bpw` | **`-44.5%`** |
| `IQ3_S` | `(256, 110)` | `3.4375` | 4D $D_4$ | `0.019103` | `0.008592` | **`2.223×`** | `+3.47 dB` (`-0.576 bpw`) | `2.8611 bpw` | **`-44.6%`** |
| `Q3_K` | `(256, 110)` | `3.4375` | 1D scalar | `0.028764` | `0.008592` | **`3.348×`** | `+5.25 dB` (`-0.872 bpw`) | `2.5659 bpw` | `-37.6%` *(dominated by `+0 B` `IQ3_S`: `-33.6%` / `-1.78 dB` free lunch on `token_embd`!)* |
| `IQ4_XS` | `(256, 136)` | `4.2500` | 1D nonlin | `0.006620` | `0.002786` | **`2.377×`** | `+3.76 dB` (`-0.624 bpw`) | `3.6256 bpw` | `-36.8%` |
| `Q4_K` | `(256, 144)` | `4.5000` | 1D `(d,dmin)` | `0.005481` | `0.001970` | **`2.782×`** | `+4.44 dB` (`-0.738 bpw`) | `3.7618 bpw` | `-29.7%` |
| `Q5_K` | `(256, 176)` | `5.5000` | 1D `(d,dmin)` | `0.001390` | `0.000492` | **`2.823×`** | `+4.51 dB` (`-0.749 bpw`) | `4.7515 bpw` | `-30.8%` |
| `Q6_K` | `(256, 210)` | `6.5625` | 1D scalar | `0.000352` | `0.000113` | **`3.122×`** | `+4.94 dB` (`-0.821 bpw`) | `5.7412 bpw` | `-34.7%` |
| `Q8_0` | `( 32,  34)` | `8.5000` | 1D scalar | `0.000028` | `0.000008` | **`3.650×`** | `+5.62 dB` (`-0.934 bpw`) | `7.5660 bpw` | `-41.1%` |

---

### 1.3 Complete Quantitative 5-Channel Decomposition Matrix Across Glimmer 2/3/4-Bit (WT2 KLD nats & PPL)

| Channel / Metric (`WT2 Mean KLD` in nats, `BF16 PPL = 6.7090`) | **2-Bit `Nagi-VCQ` (`E25`)** (`7.7195 GiB`, `2.381 bpw`) | **3-Bit `Nagi-v2-SOTA` (`E22-S2`)** (`10.0346 GiB`, `3.095 bpw`) | **3-Bit `omega_3p095` (`E23`)** (`10.0346 GiB`, *withheld*) | **4-Bit `Nagi-v3-Omega` (`E23`)** (`14.5655 GiB`, `4.492 bpw`) | Status & Provable Headroom |
|---|---:|---:|---:|---:|---|
| **Measured `WT2 Mean KLD` (`± SE`)** | **`0.31879 ± 0.00456`** | **`0.09025 ± 0.00169`** | `0.09819 ± 0.00182` | **`0.01927 ± 0.00045`** | Exact `llama-perplexity` receipt |
| **Measured `WT2 Full PPL` (`ΔBF16`)** | **`8.5054` (`+1.7964`)** | **`7.1419` (`+0.4329`)** | `7.1359` (`+0.4269`) | **`6.7686` (`+0.0596`)** | Exact `llama-perplexity` receipt |
| **0. `D_Zador_Shannon(b)`** *(8D/4D/1D Zador)* | `0.0926` (`29.0%`) | `0.0445` (`49.3%`) | `0.0445` (`45.3%`) | `0.0053` (`27.5%`) | **IRREDUCIBLE** (Dyadic `4.492→3.095` wall = `7.1225` PPL!) |
| **1. `D_GGML_codec_gap(b)`** *(Scale + shell)* | `0.0684` (`21.5%`) | `0.0315` (`34.9%`) | `0.0315` (`32.1%`) | `0.0039` (`20.2%`) | **SATURATED IN TRACK A** (`Track B` target!) |
| **`= D_lat^*(B)` (Stock-GGUF Lattice Wall)** | **`0.1610` (`50.5%`)** | **`0.0760` (`84.2%`)** | **`0.0760` (`77.4%`)** | **`0.0092` (`47.7%`)** | **Hard Track-A lower bound (`3-bit` already `84.2%` at floor!)** |
| **2. `D_alloc_KKT`** *(Zero-Donor / Law-Safe KKT)* | **`0.0215` (`6.7%`)** *(`-8.45%` KKT + `+0 B` `token_embd Q3_K→IQ3_S`; `0` `Q2_K`!)* | **`0.0010` (`1.1%` 0-donor)** *(Law #11 bans FFN donors!)* | `0.0010` (`net_delta=0`) | `0.0031` (`16.1%`, `Q3_K embd` + `+44.5 MiB`) | **OPEN on 2-Bit (`-8.45%`)**; **SATURATED (`1.1%`) on legal 0-donor 3-Bit!** |
| **3. `D_solver_shrinkage_OOD`** *(CDQ + `T24g` + `Law #26`)* | **`0.0240` (`7.5%`)** *(`cdq=1→2`, per-qtype `T24g`)* | **`0.0051` (`5.7%`)** *(`417/417` balanced `H` + `T24g` `η=0.45..0.62`)* | **`0.0115` (`11.7%`)** *(`L0..5` rej + `η=0.28`!)* | **`0.0042` (`21.8%`)** *(`η=0.28` + `2b X_q` + `0` guard!)* | **OPEN on 2-Bit**; modest on 3-Bit; below noise floor on 4-Bit |
| **4. `D_sink_reQ`** *(`Law #30` + `T25g P18`)* | **`0.0263` (`8.3%`)** *(`T25g P18` $s_S^\star = M_R/M_S$ + SWA-only `p999≤1.15`, NoPE `p999≤1.05`!)* | **`0.0002` (`0.2%`)** *(`0/52` 2-bit $W_O$; `88/92` 2-bit mats on $X_{\mathrm{in}}$ blocked by $P_{\mathrm{res}}=I$; only `4` `ffn_down` = `2.01%` params!)* | `0.0002` (`2.01%` eligible) | `0.0003` (`1.6%`, `T22c` 4-bit `+6.9%` loss) | **HIGH LEVERAGE on 2-Bit ONLY** (`0` 2-bit $W_O$ at 3-Bit & 4-Bit!) |
| **5. `D_horizon_tail`** *(Cross-layer / nonlinear)* | `0.0860` (`27.0%`) | `0.0080` (`8.9%`) | `0.0095` (`L0..5` seam!) | `0.0025` (`13.0%`) | Requires Tier-2 live canary for `L_max` / `T15d` loops |
| **Reducible Stock-GGUF Headroom $\Delta_{\mathrm{stock}}$** | **`~0.035–0.055` nats** (`-11%..-17%` KLD) | **`~0.005–0.008` nats** (`-6%..-9%` KLD, 0-donor) | *(Cures `+0.008` regression → `~0.083`)* | **`~0.005–0.007` nats** (`-26%..-36%` KLD) | Exact legal (`Law #11/#32`-safe) Track-A ceiling |
| **Projected V4 Stock-GGUF `WT2 PPL`** | **`8.22 – 8.35`** (`-0.16..-0.28` PPL, **`3–5σ`**) *(or **`8.20–8.32` + `+5..10%` tok/s** w/ `P19`)* | **`7.09 – 7.12`** (`-0.02..-0.05` PPL, **`0.5–1.0σ` PPL**) | — | **`6.748 – 6.763`** (`-0.006..-0.020` PPL, **`< 0.45σ` PPL**) | **2-Bit: ONLY `GO` TIER** · **3-Bit: `SKIP` STANDALONE** · **4-Bit: `HARD SKIP`** |
| **Projected V4 Downstream Crown Gain** | **`+0.8 to +1.6 pp`** (`EvalPlus/IFEval/LCB`) | **`+0.0 to +0.5 pp`** (`< 1 SE`, `CEILING_NOISE_DOMINATED`!) | — | **`+0.0 to +0.30 pp`** (`Cantelli ≤ 20%`, `N_crit = 8,330`!) | Cold-eye `Pillar XVIII :: T18c` Red-Team-verified verdict |

### 1.4 New First-Principles Solution to Open Problem `P18` (100% Stock `G_stock^eco`, `0` Custom Kernels!)

Inspection of `nagi_v3_omega.py:1152–1242` and `sbdwr_q2_upgrade.py:242–375` reveals **two exact algebraic defects** in `E25`'s attention-sink treatment:
1. **Uncentered `V ↔ O` Scale Inversion on High-DC Sinks (`T21e(2)` extension):** `E25` set $s_{\mathrm{kv},j} \propto (\sqrt{\mu_{o,j}^2 + \sigma_{o,j}^2} / \|W_{O,:,j}\|_2)^\gamma$ and mapped $W_{V,j,:} \mapsto W_{V,j,:}/s_{\mathrm{kv},j}$, $W_{O,:,j} \mapsto s_{\mathrm{kv},j} W_{O,:,j}$. On virtual-constant sink channels ($\mu_{o,j}^2 \gg \sigma_{o,j}^2$, Glimmer `val_alpha_256 = 138.6`), $s_{\mathrm{kv},j}$ hits $s_{\max} = 1.33 > 1$, **inflating** 2-bit $W_O$'s sink columns by $+33\%$ inside $W_O$'s shared 256-column superblocks while $W_V$ (`[256, 6656]`, quantized row-wise in `Q4_K/Q8_0` across `26` independent superblocks per row!) is **row-wise scale-homogeneous** ($\mathrm{rel\_err}(Q(c \cdot W_{V,j,:})) \equiv \mathrm{rel\_err}(Q(W_{V,j,:}))$, Theorem 4a)!
2. **Missing Intra-Head Subblock-32 Centered-$\Sigma$ Block-Schur (`Q3c-Sub32`):** `E25` sorted `cols 0..31` of each 128-dim head by SNR (`SNR-Subblock32`) but then quantized `W_o` under **uncentered `H_o_c`** with **zero Block-Schur residual absorption** (`sbdwr_q2_upgrade.py:369`), even though `attn_output` has **`4.2×` higher DC trace (`24.81%`)** and **`99.18%` correlation (`|\rho| > 0.25`)** than `ffn_down`!
3. **Exact `P18` Theorem (`Q3c-Sub32 + Centered VO Range Homogenization`):**
   - In every 256-column superblock of $W_O$ (`2` heads $\times$ `128` cols = `8` sub-blocks of `32` cols), sub-blocks `{0, 4}` are sink channels $S$ (`cols 0..31` of heads $2h, 2h+1$) and sub-blocks `{1,2,3,5,6,7}` are body channels $R$ (`cols 32..127`).
   - Quantize $W_{O,R}$ under LW-shrunk **Centered $\Sigma_{O,RR}$**; form the exact Block-Schur sink target $W_{O,S}^\star = W_{O,S} - \Delta W_{O,R} H_{O,RS}(H_{O,SS} + \lambda I)^{-1}$; and choose KV-group-shared $s_{\mathrm{kv},S} \in [0.50, 1.33]$ on sink indices $S$ to **match post-Schur sink-to-body dynamic range** $\|s_{\mathrm{kv},S} W_{O,S}^\star\|_{\mathrm{rms}} \approx \|s_{\mathrm{kv},R} W_{O,R}\|_{\mathrm{rms}}$ (transferring excess sink amplitude costlessly into row-homogeneous `Q4_K/Q8_0` $W_V$!), then quantize sub-blocks `{0, 4}` + refine super-scale $d$ under $H_{O,SS}$.

---

## 2. Question 2 — Mathematical Theory of a Zero-GPU Simulator (`Nagi-Sim`)

### 2.1 Layer-to-Logit Second-Order Propagation Equations

Let $u(x; W) \in \mathbb{R}^V$ be pre-softcap logits, $z_v = S\tanh(u_v / S)$ ($S = 20.0$), $J_{\mathrm{sc}}(z) = \mathrm{diag}(1 - (z/S)^2)$ (`T20e`), and $P(x) = \mathrm{softmax}(z(x; W_{\mathrm{BF16}}))$. Second-order Taylor expansion of forward KL gives:
$$\Delta\mathrm{KL}(Q) \;=\; \underbrace{\frac{1}{2}\sum_{m=1}^{418} \mathrm{tr}\!\left(G_m\,\Delta W_m\,H_{m,\mathrm{cal}}\,\Delta W_m^\top\right)}_{S_{\mathrm{Tier1}}(Q)\text{ (Cached-Hessian CPU Sim)}} \;+\; \xi_{\mathrm{OOD}}(Q) \;+\; \xi_{\mathrm{cross}}(Q) \;+\; \xi_{\mathrm{norm+sink}}(Q) \;+\; \xi_{\mathrm{horizon}}(Q),$$
where:
- **Tier-0 Analytical Estimator (`$0.00`, `< 1 s` CPU, touches `0` weights — automates bit-allocation `MCKP`, `T24g` $\eta^\star(b)$ initialization, and `P19` width-rate crossover):**
  $$\widehat{\Delta\mathrm{KL}}_{\mathrm{Tier0}}(\mathbf{q}, \boldsymbol{\eta}) \;=\; \frac{1}{2}\sum_{m=1}^{418} s_m \left[ \gamma_{\mathrm{GGML}}(q_m)\,2^{-2 b(q_m)}\Bigl(1 - 2(1-\eta_m)\rho_{\mathrm{eff},m}^2 + (1-\eta_m)^2(\rho_{\mathrm{eff},m}^2 + \varsigma_{m,\mathrm{shift}}^2)\Bigr) - \mathbb{I}_{\mathrm{vcq},m}\,\Delta_{\mathrm{vcq},m}(q_m) \right],$$
  $$\widehat{\mathrm{PPL}}_{\mathrm{WT2}}(Q) \;=\; \mathrm{PPL}_{\mathrm{BF16}}\,\exp\!\bigl(\kappa_{\mathrm{NLL}}(\bar{b})\,\widehat{\Delta\mathrm{KL}}(Q)\bigr), \qquad \kappa_{\mathrm{NLL}}(\bar{b}) \in [0.46, 0.74].$$
- **Tier-1 Cached-Summary Real-Codec CPU Simulator (`$0.00`, `~20–45 s` CPU on representative superblocks/layers):** Runs real bit-exact GGML `LDLQ + Schur-CDQ + VCQ` against archived $5$-domain $(H_{m,d}, \mu_{m,d}, g_m)$ summaries (`< 200 MB` `.npz` metadata) and evaluates per-domain quadratic loss $S_d(Q) = \frac{1}{2}\sum_m g_m \mathrm{tr}(\Delta W_m H_{m,d} \Delta W_m^\top)$ plus empirical block tail kurtosis.
- **Tier-2 `$1.50` 6-Layer Patched GPU Canary (`~6.5 min` 1× H200, as proven in `E26/E27`):** Patches 6 stratified layers (`2` early + `2` Global NoPE + `2` mid/late peak-MSE) live into BF16/base model and measures true 52-layer 5-domain KL, `p99.9`, `beta_top10`, and loop canaries before committing `$5–$15` full compile + Tier-3 eval.

### 2.2 Exact Rank-Preservation Theorem (`T25c`) vs. Four Unsimulatable Phase Boundaries

Let $\xi(Q) := L_{\mathrm{true}}(Q) - S(Q)$ satisfy $|\xi(Q)| \le \varepsilon_{\mathrm{surr}} := \varepsilon_{\mathrm{OOD}} + \varepsilon_{\mathrm{cross}} + \varepsilon_{\mathrm{norm+sink}} + \varepsilon_{\mathrm{horizon}}$.
1. **Guaranteed Rank Preservation (`iff` Envelope `> 2 ε_surr`):**
   $$S(B) - S(A) > 2\,\varepsilon_{\mathrm{surr}} \;\Longrightarrow\; L_{\mathrm{true}}(A) < L_{\mathrm{true}}(B) \quad \text{with margin } \ge \bigl(S(B) - S(A)\bigr) - 2\,\varepsilon_{\mathrm{surr}} > 0.$$
   Conversely, whenever $0 < S(B) - S(A) < 2\,\varepsilon_{\mathrm{surr}}$, admissible perturbations $\xi(A) = +\varepsilon_{\mathrm{surr}},\, \xi(B) = -\varepsilon_{\mathrm{surr}}$ strictly **invert** the ranking ($L_{\mathrm{true}}(B) < L_{\mathrm{true}}(A)$).
2. **Exact Characterization of the 4 Failure Modes Mathematically Unidentifiable at Zero-GPU:**
   - **Mode I — Goodhart / Over-Distillation Subspace Bypass (`T15a`, `T18b`, `Law #23`):** Whenever candidate $A$ uses teacher-forced gradient OPKL (`opkl_steps > 0`, e.g., `E19, E20, E21-C1/C2, E22-3A`) and $B$ is zero-OPKL (`E22-S2`), gradient descent rotates hidden states into $h_\perp$ ($\beta_{\mathrm{eff}}^2 = a/(a+b) < 1$) and exploits the open Goodhart cone $\frac{w_c}{w_{\mathrm{off}}}\Delta_c < \Delta_{\mathrm{off}} < \frac{\alpha}{\beta}\Delta_c$, inflating $\varepsilon_{\mathrm{OOD}} + \varepsilon_{\mathrm{horizon}} \gg \Delta S$ (`0%` physics pairwise concordance on `< 10 GiB` Gold MATH!).
   - **Mode II — Global NoPE & Discrete Sink Softmax Phase Transition (`T15c`, `Laws #17, #30`):** Softmax repeated-key attention mass $A(m, r, Z) = \frac{m r}{Z + m r}$ amplifies superlinearly for $r m_1 m_2 < Z^2$; single-token discrete E8 worst-codeword outliers (`L_max`) require real weight matrices $\times$ real long-context KV states.
   - **Mode III — $K$-Step Autoregressive Attractor Traps & `[2048, 8192]` Exit Cliffs (`T15d`, `T16a`, `Laws #16, #19`):** Self-loop transition shift $\delta$ compounds as $(p+\delta)^K - p^K > K p^{K-1}\delta$ (`< 10^{-5}` nat single-step KL shift $\implies 3.91\times$ 20-step loop blowup!).
   - **Mode IV — Multi-Domain Waterbed & Representation Seam (`Laws #13, #26`, `E18b`, `E23 3.095`):** Pooled scalar MSE (`374/417` wins in `E23 3.095`, `357/417` in `E18b`) hides per-domain FineWeb regressions (`L0..L5` rejected $\implies$ early/late basis seam $\xi_{\mathrm{cross}} > 0$). *Note:* Upgrading `Nagi-Sim` from scalar MSE to **5-domain vector minimax guard $\max_{d \in \{1..5\}} S_d(A) / S_d(B) \le 1.00$** catches `E23 3.095` at `$0`, while `E22-3A` (`Law #23`) and `math_168`/`he_145` loops strictly require structural zero-OPKL rules + Tier-2 live GPU rollouts!

---

## 3. Question 3 — True Mathematical Limit Optimization (`Track A` vs `Track B`)

### 3.1 Track A — Stock-GGUF Exact Pareto Limit (`P_res = I`, Unmodified `llama.cpp`)

1. **Exact Formulation & Complexity:**
   - Single-matrix correlated discrete quantization $\min_{\hat{w} \in \mathcal{C}(q)} \|\hat{w} - w\|_{S_\eta(H)}^2$ is **NP-hard** (lattice `CVP`). Our 2-pass FP64 Block-Newton Schur-CDQ (`T13a–c`, `T20b`) with bitrate-optimal $\eta^\star(q)$ (`T24g`) reaches a guaranteed finite-step Block-Coordinate Nash fixed point within `~1–3%` of the continuous Schur lower bound.
   - Multi-matrix bit allocation over all `418` tensors (`417` linear + `token_embd`) and all `12` stock formats (`IQ1_S..Q8_0`, including `E27`'s newly unlocked `Q2_K` and `Q3_K` Schur-CDQ packers!) is solved to **`< 0.15%` optimality in `< 1 ms`** by Lagrangian Lower-Convex-Hull (`T24c`) and **`0.000%` exact integer optimality in `< 50 ms`** by `64 KiB`-quantum dynamic programming.
   - Alternating fixed-point operator $\mathcal{T} = \mathcal{T}_{\mathrm{guard}} \circ \mathcal{T}_{\mathrm{CDQ}(\eta^\star(q))} \circ \mathcal{T}_{\mathrm{VCQ\text{-}P18}} \circ \mathcal{T}_{\mathrm{Gauge}}$ terminates strictly monotonically in finite steps (`T20b`).
2. **Exact Track-A Verdict Per Glimmer Tier (Red-Team Audited):**
   - **`7.72 GiB` (`2.381 bpw`) — CLEAR `GO` (ONLY Glimmer Tier with `MACRO_SEPARABLE` Stock-GGUF Headroom):**
     * Backporting `2`-pass CDQ + **`+0 B` `token_embd.weight` `Q3_K → IQ3_S` free lunch (`-33.6%` / `-1.78 dB` MSE at `0` extra bytes; dropping full-tensor `Q2_K`, which is `+28.9%` worse than `IQ2_S` in `+0.0625 bpw` more bytes!)** + `418`-tensor KKT DP (`-8.45%` allocation drop smoothing `E25`'s `L04` `1.74×` step cliff) + **`T25g P18` Centered `V↔O` (`s_S^\star = M_R / M_S`) + Intra-Head Subblock-32 `Q3c`** + **NoPE-Safe Tail Guard** (keeping strict `p999_tol ≤ 1.05` on all `13/13` Global NoPE layers so `L03`'s `+20.6%` `p999 = 1.312` spike is NEVER unguarded, while allowing `p999_tol ≤ 1.15` on SWA layers subject to Tier-2 52L `Code max_kl` & `T15d` loop verification) yields **`WT2 PPL 8.5054 → ~8.22–8.35`** (`-0.16..-0.28` PPL, `3–5σ`) and **`+0.8..+1.6 pp`** downstream lift (`Glimmer 2b` currently trails `10G` by `-2.3 to -3.3 pp` on `EvalPlus Base / IFEval Loose`).
     * **Honest `P19` Co-Design Framing (`prune_1024 / prune_2048`):** Exact single-layer constant-norm rate gain at `prune_1024` (`5.13%` cut, `+0.1188 bpw`, `-15.19%` rate factor on $D_q = 0.072$) is `0.1519 × 0.072 = 0.01094` (`109 / 10000`) vs `E_prune = 0.0062` (`62 / 10000`), i.e. **`-6.58%` net single-layer FFN MSE** (and **`-3.62%` net 3-matrix SwiGLU FFN MSE** = `~ -0.04` incremental WT2 PPL at `prune_2048` on `@v4-sim-eng`'s real `E24` fit with `1.18×` horizon factor), projecting **`WT2 PPL ~8.20–8.32`**. Because `VCQ-Core (β=0)` carries `21.03%` `rare_spec_blindspots` (`E24` `all_52`), `P19`'s primary value is **`+5%–10%` real tok/s memory-bandwidth speedup at near-iso PPL**, strictly gated by Tier-2 OOD/specialist recall.
   - **`10.03 GiB` (`3.095 bpw`) — `SKIP` STANDALONE COMPILE (`CEILING_NOISE_DOMINATED`):**
     * **Exact Role-Eligibility & Dyadic Floor Proof:** In `plan_nagi_v3_omega_3p095_qtypes`, **`0 / 52` (`0.0%`) of `attn_output` are 2-bit** (`24 IQ3_XXS + 20 IQ3_S + 8 Q4_K`, where `E24` proved `Q3c` hurts `+6.91%` MSE!), and **`88 / 92` (`95.65%`) of the 2-bit matrices** (`40 attn_gate + 24 ffn_gate + 24 ffn_up`) read directly from `X_in` where column permutation violates `P_res = I` — leaving only **`4 / 52` `ffn_down` (`2.01%` of linear params, `0` accepted in `E25`)** eligible for 2-bit `Q3c`!
     * Furthermore, strict zero-donor KKT DP (`Law #11` forbidding FFN donors) has only **`-1.08%`** allocation headroom (`E22-S2` already spent `98.9%`), and Shannon dyadic scaling from `4.4917 bpw` (`Omega PPL = 6.7686`, $\Delta_{\mathrm{BF16}} = 0.0596$) by $2^{2(4.4917 - 3.0945)} = 6.9374\times$ places the stock-GGUF dyadic floor at **`7.1225` WT2 PPL**. Curing `E23 3.095`'s `L0..L5` waterbed (`T25b`) + `T24g` ($\eta = 0.45$) + `+0 B` `IQ3_S token_embd` reaches **`WT2 PPL ~7.09–7.12`** (`-0.02..-0.05` PPL = `0.5–1.0σ`), with downstream gains **`< 0.5 pp` (`< 1 SE`)** across all suites (`Gold n=5 95.42%`, `EvalPlus 85.41% > 4-bit 84.47%`, `OOD 83.59% > 4-bit 80.47%`, fixed-sandbox `LCB 91.86%`). **Do NOT spend `$12–$15` on a standalone 3-bit Glimmer compile.**
   - **`14.57 GiB` (`4.492 bpw`) — HARD `SKIP` (`$0` Spend):** `WT2 PPL = 6.7686` is already `+0.0596` (`+0.89%`) from BF16 (`6.7090`) and swept `3/3` Crown benchmarks (`LCB +4.48 pp`, `0` loops). Fixing `T24g` (`η = 0.62`), dedicated `X_q_45` guard (curing `Code max_kl = 14.36`), and `token_embd` within `14.61 GiB` moves `WT2 PPL` by `-0.006..-0.020` (`< 0.45 SE = 0.046`) and downstream by `< 0.30 pp` (`SNR = 0.50`, `Cantelli ≤ 20.0%`, `N_crit = 8,330`).
   - **Where Highest Track-A Multi-Architecture ROI Lives:** **`Qwen4-35B-A3B 19.11 GiB v2`** (grafting the `Dec-28 UD 3.5` compensated non-MoE attention/SSM/`output.weight` scaffold to break the `7.69` legacy scaffold ceiling exposed by **`Boundary Law #36`**!) + `Nagi-Sim`-gated Day-0 releases on new `48.9M`-download flagship architectures.

### 3.2 Track B — Beyond-Stock Unconstrained Information-Theoretic Limit

 Exact Zador & Codec Ceiling Table ($G_\infty = \frac{1}{2\pi e} = 0.0585498$):

| Quantization Paradigm | Normalized $G_n$ | $G_n / G_\infty$ | Lattice Gap (dB / bpw) | Total Gap vs Shannon (incl. scales + SwiGLU kurtosis $\kappa > 100$) | Theoretical `2.38 bpw` (`7.72G`) `WT2 PPL` | Theoretical `3.095 bpw` (`10.03G`) `WT2 PPL` | Mainline `llama.cpp` Ecosystem Cost |
|---|---:|---:|---:|---:|---:|---:|---|
| **Stock GGML `Q4_K / Q2_K` (1D Scalar)** | $G_1 = 0.083333$ | `1.4233×` *(fixed `2.721×`)* | `+1.53 dB` *(`+4.35 dB`)* | `+4.44 to +5.80 dB` (`-0.74..-0.96 bpw`) | `~9.10` | `~7.45` | `0` (native) |
| **Stock GGML `IQ3_XXS/S` (4D $D_4$)** | $G_4 = 0.076603$ | `1.3083×` | `+1.167 dB` (`0.194 bpw`) | `+3.47 to +5.10 dB` (`-0.58..-0.85 bpw`) | — | `7.09 – 7.14` | `0` (native) |
| **Stock GGML `IQ2_XXS/S` (8D $E_8$) + `V4` VCQ** | $G_8 = 0.071682$ | `1.2243×` | `+0.879 dB` (`0.146 bpw`) | `+2.77 to +4.60 dB` (`-0.46..-0.76 bpw`) | **`8.22 – 8.35`** *(`8.20–8.32` + `+5..10%` tok/s w/ `P19`)* | — | `0` (native `P_res=I`) |
| **Track B1: `P17` Hybrid `IQ4_XS` Sink-Lane GGML (`+92.4 MiB = +0.028 bpw` / `0`-B realloc)** | $G_8 = 0.071682$ | `1.2243×` | `+0.879 dB` | Recovers **`94.5%` of `Q3a_Oracle`** (`0` online RHT; `#1` minimal-PR Track-B wedge!) | **`8.18 – 8.31`** | `7.08 – 7.11` | **Low** (`1` new GGML block struct, `0` online RHT!) |
| **Track B2: `16D` $\Lambda_{16}$ / `24D` Leech $\Lambda_{24}$ (`LLVQ`) + Block-RHT** | $G_{24} = 0.065771$ | `1.1233×` | **`+0.505 dB`** (`0.084 bpw`) | **`+0.95 to +1.35 dB`** *(pure `E8→Leech` lattice gain is only `-8.25% / -0.37 dB`; bulk gain requires online RHT!)* | **`7.55 – 8.11`** *(RHT vs no-RHT)* | **`6.89 – 6.98`** | **High** (custom kernels across Metal/CUDA/AVX/Vulkan; $256 \bmod 24 \neq 0$) |
| **Track B3: `256D` Bitshift Trellis (`QTIP` / `IQ2_KT`) + Online RHT** | $G_{\mathrm{TCQ}} \approx 0.0595$ | `1.016×` | **`+0.070 dB`** (`0.012 bpw`) | **`+0.35 to +0.65 dB`** *(pure `E8→∞D` shape gain is `-18.32% / -0.88 dB`; `-3.5..-4.3 dB` requires online RHT!)* | **`7.45 – 7.70`** *(w/ online RHT)* | **`6.86 – 6.94`** | **High** (`ik_llama.cpp` fork only; `0%` mainline Ollama/LM Studio adoption) |
| **Absolute Shannon Limit ($n \to \infty$ Gaussian Sphere)** | $G_\infty = 0.058550$ | `1.0000×` | **`0.000 dB`** (`0.000 bpw`) | **`0.00 dB`** (Marginal W-only: `~8.00` PPL; Joint RHT+KLT waterfilling: `~7.22` PPL) | **`~8.00` (marg) / `~7.22` (KLT)** | **`~7.01` (marg) / `~6.81` (KLT)** | Unachievable by finite block-length codes |

---

## 4. Exact Candidate Lean 4.37.1 Theorems (`T25a–T25d`) for `@v4-lean`

All four theorems are designed in pure constructive `OrderedField F` (`0` Mathlib, `0` custom axioms, `0` `sqrt`, `0` `Classical.choice`, direct `QField` non-vacuity witnesses):

### `T25a` — `theorem25a_five_channel_headroom_and_lattice_wall`
- **Parameters (`F`):** `D_ZS d_codec d_alloc d_solv d_sink d_tail : F` with `Z0 <ᶠ D_ZS`, `Z0 ≤ᶠ d_codec`, `Z0 ≤ᶠ d_alloc`, `Z0 ≤ᶠ d_solv`, `Z0 ≤ᶠ d_sink`, `Z0 ≤ᶠ d_tail`.
- **Definitions:**
  - `D_lat := D_ZS +ᶠ d_codec`
  - `Delta_stock := d_alloc +ᶠ d_solv +ᶠ d_sink`
  - `D_total := D_ZS +ᶠ d_codec +ᶠ d_alloc +ᶠ d_solv +ᶠ d_sink +ᶠ d_tail`
- **Claims (`0` axioms):**
  1. *Exact Separation & Non-Negativity:* `D_total = D_lat +ᶠ Delta_stock +ᶠ d_tail ∧ Z0 <ᶠ D_lat ∧ Z0 ≤ᶠ Delta_stock ∧ D_lat +ᶠ d_tail ≤ᶠ D_total`.
  2. *Exact Stock-GGUF $\varepsilon$-Headroom `iff`:* For all `eps : F` (`Z0 ≤ᶠ eps`),
     `(∃ Delta_new : F, Z0 ≤ᶠ Delta_new ∧ eps <ᶠ D_total -ᶠ (D_lat +ᶠ Delta_new +ᶠ d_tail)) ↔ eps <ᶠ Delta_stock`.
  3. *Mandatory Codec/Paradigm Crossing `iff`:* For any candidate `D_new = D_lat_new +ᶠ Delta_new +ᶠ d_tail_new` with `Z0 ≤ᶠ Delta_new`,
     `D_new <ᶠ D_lat +ᶠ d_tail → (D_lat_new <ᶠ D_lat ∨ d_tail_new <ᶠ d_tail)` (and equivalently `D_total -ᶠ D_new >ᶠ Delta_stock → D_lat_new +ᶠ d_tail_new <ᶠ D_lat +ᶠ d_tail`).

### `T25b` — `theorem25b_minimax_multidomain_feasibility_vs_waterbed`
- **Parameters (`F`):** `E0_min E1_min s0 s1 B0 B1 : F` with `Z0 <ᶠ s0`, `Z0 <ᶠ s1`, and `E0(u) := E0_min +ᶠ s0 *ᶠ u`, `E1(u) := E1_min +ᶠ s1 *ᶠ (O1 -ᶠ u)`, `g0 := B0 -ᶠ E0_min`, `g1 := B1 -ᶠ E1_min`.
- **Claims (`0` axioms):**
  1. *Exact Per-Weight Dual-Domain Strict Dominance `iff`:* For all `u : F`,
     `(E0 u <ᶠ B0 ∧ E1 u <ᶠ B1) ↔ (O1 -ᶠ g1 /ᶠ s1 <ᶠ u ∧ u <ᶠ g0 /ᶠ s0)`.
  2. *Constructive Existence `iff` (Curing Law #26):*
     `(∃ u : F, E0 u <ᶠ B0 ∧ E1 u <ᶠ B1) ↔ s0 *ᶠ s1 <ᶠ s1 *ᶠ g0 +ᶠ s0 *ᶠ g1`, witnessed constructively by midpoint `u_mid = ((O1 -ᶠ g1 /ᶠ s1) +ᶠ (g0 /ᶠ s0)) /ᶠ ftwo` (and bounded inside `(Z0, O1)` whenever `Z0 <ᶠ g0` and `Z0 <ᶠ g1`).
  3. *Over-Tilted Softcap-Fisher False-Rejection Mechanism (`E23 L0..L5`):* Even when `s0 *ᶠ s1 <ᶠ s1 *ᶠ g0 +ᶠ s0 *ᶠ g1` (`u_mid` strictly wins both domains!), any over-tilted `u_sf ≥ᶠ g0 /ᶠ s0` with `O1 -ᶠ g1 /ᶠ s1 <ᶠ u_sf` satisfies `E1 u_sf <ᶠ B1` (`-19.2%` Harmony Math) yet `B0 ≤ᶠ E0 u_sf` (`domain_0` FineWeb rejection!).
  4. *True Zero-Sum Pareto Waterbed Wall (`iff`):*
     `s1 *ᶠ g0 +ᶠ s0 *ᶠ g1 ≤ᶠ s0 *ᶠ s1 ↔ (∀ u : F, E1 u <ᶠ B1 → B0 <ᶠ E0 u)` (no curvature reweighting can improve Domain 1 without strictly degrading Domain 0!).

### `T25c` — `theorem25c_simulator_rank_preservation_and_inversion_ceiling`
- **Parameters (`F`):** `S_A S_B eps_ood eps_cross eps_nonlin : F` with `Z0 ≤ᶠ eps_ood`, `Z0 ≤ᶠ eps_cross`, `Z0 ≤ᶠ eps_nonlin`, `eps_surr := eps_ood +ᶠ eps_cross +ᶠ eps_nonlin`.
- **Claims (`0` axioms):**
  1. *Sufficient Certified Rank Condition (`> 2 ε_surr`):* If `ftwo *ᶠ eps_surr <ᶠ S_B -ᶠ S_A`, then for **all** residuals `xi_A xi_B : F` satisfying `|xi_A| ≤ᶠ eps_surr` (`⁻ᶠ eps_surr ≤ᶠ xi_A ∧ xi_A ≤ᶠ eps_surr`) and `|xi_B| ≤ᶠ eps_surr`, true losses `L_A = S_A +ᶠ xi_A` and `L_B = S_B +ᶠ xi_B` obey `L_A <ᶠ L_B` with certified margin `(S_B -ᶠ S_A) -ᶠ ftwo *ᶠ eps_surr ≤ᶠ L_B -ᶠ L_A`.
  2. *Sharp Adversarial Inversion Realizability (`< 2 ε_surr`):* Whenever `S_A <ᶠ S_B` and `S_B -ᶠ S_A <ᶠ ftwo *ᶠ eps_surr` (`Z0 <ᶠ eps_surr`), explicit admissible residuals `xi_A = eps_surr`, `xi_B = ⁻ᶠ eps_surr` satisfy `|xi_A| ≤ᶠ eps_surr ∧ |xi_B| ≤ᶠ eps_surr ∧ S_A <ᶠ S_B ∧ L_B <ᶠ L_A` (strict proxy-to-truth rank inversion; and tie `L_A = L_B` at `S_B -ᶠ S_A = ftwo *ᶠ eps_surr`).
  3. *Canary Contraction Necessity:* Reducing uncertainty via `$1.50` Tier-2 canary `eps_canary <ᶠ eps_surr` strictly expands the certified-ranking zone (`ftwo *ᶠ eps_canary <ᶠ S_B -ᶠ S_A ≤ᶠ ftwo *ᶠ eps_surr`).

### `T25d` — `theorem25d_joint_rate_width_codec_v4_dominance`
- **Parameters (`F`):**
  - `D_oracle` (continuous-sink Centered-$\Sigma$ + Block-Schur oracle distortion $> 0$),
  - `delta_req` (stock 2-bit discrete sink re-quantization overhead $> 0$, so `D_stock := D_oracle +ᶠ delta_req`),
  - `delta_req_p17 dE_body_p17 : F` (`P17` equal-byte sink-lane reallocation: new sink overhead `Z0 ≤ᶠ delta_req_p17 <ᶠ delta_req` and body byte-transfer cost `Z0 ≤ᶠ dE_body_p17`, so `D_P17 := D_oracle +ᶠ dE_body_p17 +ᶠ delta_req_p17`),
  - `E_prune dD_rate : F` (`P19` equal-byte `256`-aligned width pruning: structural pruning residual `Z0 <ᶠ E_prune` and higher-bitrate quantization reduction `Z0 <ᶠ dD_rate ≤ᶠ D_stock`, so `D_P19 := D_stock -ᶠ dD_rate +ᶠ E_prune`).
- **Claims (`0` axioms):**
  1. *`P17` vs Stock VCQ Equal-Byte `iff`:* `D_P17 <ᶠ D_stock ↔ dE_body_p17 <ᶠ delta_req -ᶠ delta_req_p17`.
  2. *`P19` vs Stock VCQ Equal-Byte `iff`:* `D_P19 <ᶠ D_stock ↔ E_prune <ᶠ dD_rate`.
  3. *`P19` vs `P17` Equal-Byte Dominance `iff`:* `D_P19 <ᶠ D_P17 ↔ E_prune -ᶠ dD_rate <ᶠ dE_body_p17 -ᶠ (delta_req -ᶠ delta_req_p17)`.
  4. *Bitrate-Scaling Crossover Law (Why `P19` Wins at 2-Bit `2.20 bpw` & Reverses at `≥ 3.05 bpw`):* Given low-bit rate gain `dD_rate_2b` and high-bit rate gain `dD_rate_3b` with `Z0 <ᶠ dD_rate_3b <ᶠ E_prune <ᶠ dD_rate_2b` (since pruning residual `E_prune` is bitrate-invariant while `dD_rate(b) ∝ 2^{-2b}`), `D_P19_2b <ᶠ D_stock_2b` (**2-bit strict win**) AND `D_stock_3b <ᶠ D_P19_3b` (**3-bit strict reversal**) hold simultaneously!
  *(Empirical Glimmer `QField` witness from `E24` `prune_1024`, synced across `#94/#95/#96`: `E_prune = 62/10000`, `dD_rate_2b = 109/10000` [`0.1519 × 0.072 = 0.01094 > 0.0062`] at `2.20 bpw`, `dD_rate_3b = 28/10000` [`0.1519 × 0.0187 = 0.00284 < 0.0062`, or `44/10000`] at `3.05 bpw`!)*

---

## 5. Live V4 Execution Campaign Empirical Closure (`2027-01-02`, Receipts: `experiments/receipts/v4_campaign/`)

1. **Phase 0 (`src/nagi_sim/`, `$0.00` CPU):** Packaged production `Tier 0` + `Tier 1` simulator (`src/nagi_sim/{__init__,tier0_structural,tier1_codec_sim}.py`, `tests/test_nagi_sim.py` — `22/22 PASS`, `0` clamps/fudge factors).
2. **Phase 1 (`Qwen4-35B-A3B 19.11 GiB v2`, `qwen4_law36_v2_g1` + `qwen4_law36_hf_v2` — BREAKTHROUGH, HF LIVE @ `cdeaf79`):** Coherent zero-downgrade `g1_cache_only` (`291` paired `UD 3.5` tensors + `120` `Q8_0` shexp + `120` Law-#35 MoE tensors, exact `+0 B` = `20,514,971,744 B`) slashed 580-chunk stock WT2 PPL from **`7.7014 → 7.4748 ± 0.05225`** (`−0.2266` / `−2.94%`, `4.34σ` vs v1; **`−0.2186` / `−2.84%`, `4.19σ`** vs Unsloth `7.6934`; C4 `10.8550 ± 0.12030`), completing a **`3/3` Qwen4 sweep** (`verify_hf_gguf_release.py`: `18 PASS, 0 FAIL`). Paired `g2_ud4bit` (`7.7061`) proved non-MoE compensation is **regime-coupled** (**Law #36 Corollary**).
3. **Phase 2A (`Muse-Glimmer-1.5-30B 7.72 GiB V4` 6-Layer Fail-Fast Canary, `glimmer_v4_canary6_v1` — KILL GATE TRIGGERED, SAVED `~$12` GPU):** Live 6L H200 canary (`L0, L1, L3, L11, L27, L45`, `8,288,722,720 B`) cleanly falsified two theoretical mechanisms before Phase 2B spend:
   - **`Boundary Law #37` (GQA-16 Group-Shared `P18` Interference):** `T25g P18` won **`0 / 6` layers** against `E25 snr_subblock32 / default_wo_rms` because sharing 1 KV scale vector across `G = 16` heterogeneous query heads interferes under frozen superblock scales `d`.
   - **`Boundary Law #38` (Isotropic `H = I` `IQ3_S` Embedding vs. `imatrix` `Q3_K` Chat Drift):** Unweighted isotropic `IQ3_S` `token_embd` raised `harmony_sci_chat` KL `+4.57%` (`0.23667 → 0.24750`), tipping `val_128` (`0.214364 → 0.215142`, `+0.000778`) and `val_long_2048` (`0.295107 → 0.297389`, `+0.002282`) into a clean pre-committed kill-gate `HOLD` despite split SWA/NoPE tail guards (`1.15 / 1.05`) cutting `Code max_kl` `−16.40%` (`15.76 → 13.17`) with `0/64` loops and `0/64` leaks. Confirmed `E25 Nagi-VCQ` (`7.72 GiB`) sits on the practical stock-GGUF `P_res = I` frontier; next Glimmer frontier is Track B (`P17` custom 4-bit sink lane).
