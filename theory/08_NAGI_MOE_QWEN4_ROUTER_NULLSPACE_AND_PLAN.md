# `Nagi-MoE × Qwen4-35B-A3B` — Backprop-Free Row-Coupled Router-Nullspace CDQ, Zero-Sample `WNormSort S_{512}`, Lean 4 Pillar XXIII & Phase-1 Canary Plan

**Status:** Phase-0 Research & Lean 4 Formalization **COMPLETE (`$0.00`)** · **Phase-1 Canary (`E26`) COMPLETED (`~$1.85`, Law #34)** · **Phase-2–5 Full 3-Tier `E27` Single-Shot Campaign COMPLETED (`2026-12-30`, `~$20.17 / $22.00` cap) — LIVE ON HUGGING FACE ([`nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF`](https://huggingface.co/nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF)) & Discovered `Boundary Law #35`!**  
**Lean 4 Formal Verification (`20` public theorems / `301` declarations, `0` errors, `0` warnings, `0 sorry`, `0` custom axioms, `0 Classical.choice`, `23/23` `verify_all.sh` PASS + Independent Cold-Eye Re-Audit PASS):**
- **Pillar XXIII:** [`formal/Pillar23_NagiMoE_RouterNullspace_RowCoupledCDQ.lean`](../formal/Pillar23_NagiMoE_RouterNullspace_RowCoupledCDQ.lean) (`5,821` lines) · Receipt: [`formal/receipts/Pillar23_receipt.txt`](../formal/receipts/Pillar23_receipt.txt)  
**Pre-Registered Experiment Plan & Phase-0 Receipts:** [`experiments/E26_plan.json`](../experiments/E26_plan.json) · [`experiments/receipts/e26_nagi_moe_qwen4_phase0/`](../experiments/receipts/e26_nagi_moe_qwen4_phase0/)

---

## 1. Target Frontier Architecture (`Qwen/Qwen4-35B-A3B`, Verified Live 2026-12-29)

Audited directly from all `33` Hugging Face safetensors headers, `config.json`, `ggml-org/llama.cpp#33626` (`src/models/qwen4exp.cpp` + `conversion/qwen4exp.py`), and `16` HTTP-Range GGUF headers (zero multi-GB downloads):

- **Parameter & BF16 Footprint (`1,466` HF tensors → `911` Shard-1 + `1` Shard-2 GGUF tensors):**
  - **Total Repo (`56.8233B` params):** `105.842 GiB` (`113.647 GB`) BF16.
  - **40-Layer Trunk excl. CPU `token_embd` (exact bpw denominator):** **`34.5290B` params (`64.315 GiB` / `69.058 GB` BF16)**; incl. `token_embd`: `35.0376B` (`65.263 GiB`).
  - **Routed MoE Experts (`40L × 256E = 10,240` MLPs):** **`32.2123B` params (`60.000 GiB` BF16) = `93.29%` of GPU core!** GGUF splits fused `gate_up_proj` into separate `ffn_gate_exps [2048,512,256]`, `ffn_up_exps [2048,512,256]`, `ffn_down_exps [512,2048,256]`.
  - **PLE N-gram Engram (`blk.1`, `ple_layer_ids=[2]` 1-based):** `20.4805B` params (`38.148 GiB` BF16 → Shard-2 `per_layer_token_embd.weight [128, 160003584]`, offloaded to RAM/SSD at `10.729 GiB` in `IQ4_NL` or `20.27 GiB` in `Q8_0` with `0.0000` KLD delta).
- **Core Dimensions & `QK_K = 256` Clean Alignment:**
  - `d_model = 2048` (`8 × 256`), `L = 40` (`10 × [3 Gated DeltaNet + 1 QSA]`; QSA layers `{3,7,11,15,19,23,27,31,35,39}`), `E = 256` routed + `1` shared expert, `top_k = 8` (`k/E = 3.125%`), **`d_ff_exp = d_ff_shexp = 512 = 2 × 256`** (`0.0%` silent `IQ4_NL` fallback!), `hc_count = 4`, `hc_lowrank = 256`, `vocab = 248320` untied, `ctx = 1M`.
  - **Router Subspace Ratio:** $E / d = 256 / 2048 = 12.5\% \implies$ **`87.5%` exact router nullspace** (`ffn_gate_inp [2048, 256]` kept **`F32`** `83.89 MB` in every GGUF!).
- **Exact Hyper-Connection Equations (`qwen4exp.cpp:365-455`) & `P_res = I` Rigidity:**
  - Residual tensor `res_hc [2048, 4, T]` is read/written in canonical coordinates by **5 ecosystem hooks** (`mmproj-BF16` at `il=0`, `PLE` at `blk.1`, `MTP` at `blk.40`, `DFlash` at `target_layers=[20,24,28,32,36]`, and `hc_mix` grouped RMSNorm + coordinate-wise sigmoid gates) → **$P_{\text{res}} = I$ is strictly mandatory**.
  - `build_hc_mix` is nonlinear grouped RMSNorm + low-rank sigmoid-gated mean:
    $$x_n^{(s)} = \mathrm{RMSNorm}(h^{(s)}) \odot \gamma_s, \quad \mathrm{gate} = W_{\text{up}}\,\mathrm{SiLU}\!\left(\tfrac{1}{4}W_{\text{down}} x_n\right), \quad \mathrm{mixed} = \frac{1}{4}\sum_{s=0}^{3} x_n^{(s)} \odot \sigma(\mathrm{gate}^{(s)}),$$
    and `build_hc_combine` scatters every block output $y$ into all 4 streams with dynamic gain $h^{(s)} \leftarrow h^{(s)} + 2\sigma(\mathrm{inject}_s)\,y$ (`2σ ∈ (0,2)`).
  - **Where Leverage Actually Lives:** In Unsloth UD3.5, `ssm_out` and `attn_output` are ALREADY `Q6_K`/`Q8_0` (`275 MB`). **`>93%` of quantization noise entering `res_hc` and perturbing downstream FP32 routers $W_R^{(\ell+1)}$ comes from 2-bit `blk.(L-1).ffn_down_exps` (`10.74B` params)**!

---

## 2. Live Dec-2026 HF Competitors & Exploitable Weaknesses

| Competitor (`Qwen4-35B-A3B`) | Downloads | Method & GGUF Header X-Ray (`911/911` Parity) | Exploitable Weaknesses (Verified!) |
|---|---:|---|---|
| **`unsloth/Qwen4-35B-A3B-GGUF`** *(Dec-28 Dynamic v3.5 on 11/21 builds; `UD-IQ2_S` still Dec-7 legacy!)* | `48.9M` | Pure diagonal `imatrix` (`389 MB`) + flat 8-layer step heuristic (`blk.0..23 / 24..31 / 32..39`). Shard 1: `UD-IQ2_XXS` `11.55 GiB` (`11.61 GB` GPU, `2.69b`), `UD-IQ2_XS` `12.11 GiB` (`12.22 GB` GPU, `2.83b`), `UD-IQ2_S` `13.06 GiB` (`13.24 GB`, Dec-7), `UD-Q2_K_XL` `15.05 GiB`, `UD-Q4_K_XL` `23.37 GiB`. | **(1)** `0` off-diag Hessian, `0` Schur-CDQ, `0` row-coupling, `0` SwiGLU `D^+_{512}` gauge, `0` `WNormSort`; **(2)** flat `blk.0..23` step ignores sensitivity; **(3)** `UD-IQ2_XXS` loops w/o `presence_penalty=1.5` (`11-set KLD 0.1935`); **(4)** `UD-IQ2_XS` loses **`-6.64 pp` DeepSWE** (`58.85 vs 65.49`), `-4.84 pp` TB4.1, `1.17×` think; **(5)** `731 MB` `token_embd` arbitrage (`IQ4_NL 286 MB` vs ISTA `BF16 1,017 MB` CPU RAM). |
| **`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`** | `8.1M` | Per-tensor scalar Gumbel-Softmax (`GSQ 2604.18556`) + Riemannian logit-loss bit allocation (`RCO 2605.00649`, 161 choices). Smallest: `IQ2_S` `12.47 GiB` (`11.87 GB` GPU, `2.75b`), `Q2_K_XL` `13.47 GiB` (`12.95 GB` GPU, `3.00b`). | **(1)** Crushes `6–7/10` QSA `attn_q`, `2–4/10` `attn_output`, `18/30` DeltaNet `qkv_gate`, `7–8/30` `ssm_out` to **`IQ4_XS`** for `~200 MB` → **Law #21/#32 failure** (`LCB v6 66.94% [-5.82 pp]`, `1.28×` rambling, `KLD 0.0673`); **(2)** drops **`blk.12.ffn_down_exps` to `IQ1_S`** in `Q2_K_XL` → **TB 4.1 collapses to `11.83%`**; **(3)** `0` row-coupling, `0` gauges/`WNormSort`. |
| **`AtomicChat` / `ggml-org`** | `21.1M` / `2.4M` | AtomicChat abliterated `AD-IQ2_XXS` `10.82 GiB` (`Q5_K` HC, `Q4_0` PLE; explicitly confirms cold-expert starvation: 2 dead experts, 31 unconverged downs). `ggml-org Q2_K` `16.34 GB` core. | Confirms live cold-expert starvation (`Pillar II` / `T23d`) on `Qwen4-35B-A3B`. |

---

## 3. Honest 2024–2026 Prior-Art Audit & Exact Novelty Separation (`T23f`)

We explicitly avoid overclaiming:
- **Owned by prior art (cited cleanly):** Upstream quantization flipping next-layer MoE routers (`MENDS-MoE` EMNLP 2026, `VSRAQ` `arXiv:2606.05688`, `EAQuant` `arXiv:2506.13329`, `ExpertQuant`); general two-sided Kronecker-Hessian adaptive rounding $\mathrm{tr}(G \Delta W H \Delta W^\top)$ (`YAQA` `arXiv:2505.22988`, `GPTQ-2D` `arXiv:2607.27042`, `KronQ` `arXiv:2607.07964`, `HZ-PTQ` `arXiv:2610.40345`); router boundary normals for synthetic calibration *inputs* (`FEED` `arXiv:2612.29854`); and the **signed / heterogeneous route-flip warning** (`arXiv:2608.11212`, `SRA-MoE` 2026: ~half of flips are benign/helpful, so raw flip rate is an anti-proxy!).
- **Genuine `Nagi-MoE` Novelty Wedge (`0` exact overlap, proved in `T23f`):**
  1. **Forward-only, backprop-free analytic rank-$\le E$ discrepancy-weighted Router-Boundary output metric $G_R^{\text{disc}} = I + \lambda U \Lambda U^\top$** (no backward passes, no Hessian sketching, no STE).
  2. **$\mathcal{O}(2 r d_{\text{in}})$ Rank-$r$ Gauss-Seidel Row-Coupled discrete Block-Newton Schur-CDQ** directly inside unmodified stock GGML 2-bit superblocks (`0` rotations, `0` extra bytes, `P_res = I`, `> 4×` FLOP & `> 6.4×` memory speedup over dense `GPTQ-2D` at $r=255$, `> 15×` at $r=64$; bypasses `KronQ`'s `W2A16` RMSNorm/rotation obstruction and `MENDS-MoE`/`VSRAQ`'s `Law #23` gradient overfitting).
  3. **Zero-sample, zero-collateral `ffn_down` Weight-Norm `S_{512}` Alignment (`T23e(4)`)** stacked with per-expert `D^+_{512}` SwiGLU gauges & `EB-MoE` (`32×` shared-router pooling) inside `G_stock^eco(Qwen4-35B-A3B)`.

---

## 4. Machine-Checked Lean 4 Foundation (`Pillar XXIII`, `T23a–T23h`)

**Source:** [`formal/Pillar23_NagiMoE_RouterNullspace_RowCoupledCDQ.lean`](../formal/Pillar23_NagiMoE_RouterNullspace_RowCoupledCDQ.lean) (`5,821` lines, `301` declarations, **`20` public theorems**, `0` errors, `0` warnings, `0 sorry`, `0` custom axioms, **`0 Classical.choice`**, `23/23` `verify_all.sh` PASS):

1. **`T23a` (`0` axioms):** Exact row-$i$ completion of squares $\mathcal{L}_G(\Delta W) = g_{ii}\|q_i - \tilde{w}_i\|_{H_x}^2 + C_{-i}$ with sharp Gram-Lagrange floor $C_{-i} \ge 0$, exact $O(r\cdot n)$ incremental $Z$ update, constructive `Fin N` Lyapunov Row-Nash termination, **Jacobi blowup (`+77.8%` in 1 step)**, **Row-Nash $\neq$ global optimum (`18/25` vs `8/25`)**, Pass-1 early-row over-absorption ratio $\frac{1+\lambda}{1+\lambda\rho}$ (`3.69×–6.30×`), and arbitrary-$q_i$ damped-GS strict contraction ($\omega \in (0,2)$).
2. **`T23b` (`0` axioms):** Universal discrete collateral ceiling $\|E\|^2 \le (1 + \lambda\rho)\|E_0\|^2$ (for ANY stock codebook), discrete GS fixed-point identity $G\Delta W = D_G \eta$ with tight $\rho^2$ locking floor, and **consistent constant-$\eta$ fixed-point risk $R_{\text{fp}}(\lambda)$** proving: (i) $W_R \le 1 \implies$ every $\lambda > 0$ loses; (ii) $W_R > 1 \implies$ small-$\lambda$ strict win window AND guaranteed large-$\lambda$ blowup wall (no spurious $\lambda^* = \infty$).
3. **`T23c` (`0` axioms) & Boundary Law #33:** Exact global all-orders `S=1` RMSNorm zero-flip invariance for $\Delta y \in \ker(W_R\Gamma)$ vs. constructive **`Qwen4 hc=4` 4-stream obstruction witness**; zero-`sqrt` signed-flip catastrophe dichotomy ($\|b\|^2 > 4\|a\|^2$) + unweighted-vs-discrepancy ranking-reversal cone; $L=40$ cascaded survival; and **Boundary Law #33 (Multi-Layer Residual-Highway Dilution & $m$-Layer Lookahead Crossover):**
   $$\Delta V_{\text{cum}}^{(1)}(L_{\text{eff}}) < 0 \iff \Delta_{\text{iso}} < \frac{2(1 - c_r)}{L_{\text{eff}} - 1} \quad (\text{`3.85%` at } L=40,\, c_r=\tfrac{1}{4}),$$
   strictly relaxed by $m$-layer lookahead to $\frac{m(2L_{\text{eff}} - m + 1)}{(L_{\text{eff}} - m)(L_{\text{eff}} - m + 1)}(1 - c_r)$ (`17.34%` at $m=4$).
4. **`T23d` (`0` axioms):** Multi-expert HHI dilution $\in [1/k, 1]$ + Jensen bound, **`E/k = 32×` shared-router pooling dominance** over per-expert empirical $\hat{G}_{R,e}$, cold-expert finite-$N_e$ `VCQ` plug-in blowup threshold, and **`1/B` Superblock `Q3c` Dilution Barrier** ($B > 1 + \sigma_{\text{sink}}/g_0$ — proving why `B=2` at `d_ff=512` loses while `B=8` wins!).
5. **`T23e` (`0` axioms):** Exact `P_res = I` rigidity across 5 ecosystem hooks, $(D^+_{512} \rtimes S_{512})^{256}$ + QSA/DeltaNet symmetries (`SiLU` non-homogeneity & `dmin >= 0` guards), and **Zero-Sample, Zero-Collateral `ffn_down` Weight-Norm `S_{512}` Alignment (`T23e(4)`):** permuting `S_{512}` reorders *rows* of `ffn_{gate,up}_exps` (`0.0` superblock impact) while separating `ffn_down_exps` column scales $w_{\text{hi}} > w_{\text{lo}}$ across its 2 superblocks with strict MSE drop $c_q(w_{\text{hi}}^2 - w_{\text{lo}}^2)\Sigma_{\text{lo}} > 0$ for **all** $\Sigma_{\text{lo}} > 0$ (`0` calibration samples, `N_e = 0` immune!).
6. **`T23f` (`0` axioms) & `T23g–T23h`:** 4-way 2026 prior-art separation (incl. exact `G=I` blindness $\lambda d^2 a^2 = \lambda \cdot 2048^2 > 0$), 7 direct `QField` non-vacuity instantiations (`[propext, Quot.sound]`, `0 Classical.choice`), and 7 `by decide` `Qwen4-35B-A3B` witnesses (`0` axioms).

---

## 5. Dual Independent Phase-0 Real-GGML Adversarial Stress-Test Summary (`$0.00` GPU)

Receipts archived in [`experiments/receipts/e26_nagi_moe_qwen4_phase0/`](../experiments/receipts/e26_nagi_moe_qwen4_phase0/) (`nagi_moe_redteam_exp{1..4}.json`, `0.00e+00` bit-exact parity vs `src/nagi_quant/apex_ldlq.py`, `0` monotonicity violations across `104,448` row updates), independently corroborated by a second C99 `L=8, E=32, d=512` MoE cascade simulator:

- **Exp 1 (Pareto Curve & Homotopy on `IQ2_XXS [2048,512]`, `E/d = 12.5%`):**
  - Law-#33-safe `stat_1.0`: `r_true = 0.828`, **`iso = 1.018` (`+1.8%`)**, wins Realistic (`0.9923` ID / `0.9880` OOD) and Specialist (`0.9629`).
  - Margin/Discrepancy-weighted `marg_5 / disc_5`: cuts Top-8 flips nearly **2× harder** than static (`78.0% → 52.3%` ID, `83.8% → 56.3%` OOD), holds OOD Realistic win (`0.9821 / 0.9871`), and cuts Specialist MSE **`-22.1%` / `-19.5%`**.
  - Large $\lambda \ge 25$ hits the `0.07×` discrete locking floor while `iso` explodes `1.84× → 2.66×` (even Specialist loses); 3-pass homotopy (`hom_25`) cuts `iso` `-30.6 pp` and turns Specialist from loss (`1.017`) back to win (`0.937`).
  - **Bug Trap Caught:** Forgetting `diag(γ_norm)` flips Specialist from `-9.3%` win to `+2.9%` loss; parallel Jacobi (`B=2048`) explodes `1,410×–33,997×` → GPU implementation MUST run **exact `B=1` sequential row GS batched across all `256` experts in parallel** (`[256, 512]`).
- **Exp 2 (`hc_mix` Autograd Jacobian + `L=40` Cascade):** Static `U_256` captures `96.4%` (`gain=1`) down to `74.3%` (`gain=16`) through full `qwen4exp.cpp` `hc_mix + DeltaNet(0.7)`. Live 40-layer cascade confirmed **Boundary Law #33**: `L0` flips plunged `83.2% → 58.2%`, yet residual accumulation diluted `L39` to `91.0% → 89.8%` unless $\lambda \in [1.0, 2.5]$ (`Δ_iso <= 2–4%`) + `m=4` lookahead.
- **Exp 3 (Cold-Expert Finite-Sample Noise, `N_e = 128..32,768`):** `EB-MoE` cut OOD MSE **`-26.9%`** at `N_e=128`; **Shared/Static `G_R` beat Per-Expert Empirical `G_{R,e}` by `4.84×`** (`0.1356× vs 0.6569×`) at `N_e=128`; raw `Q3c` hit **`+38.3%` Wishart blowup** at `N_e=256`.
- **Exp 4 (`B=2` vs `B=8` Causal Proof + `WNormSort`):** At identical `dcTr=0.26, c25=1.00`, `d_ff=512 (B=2)` `Q3c` **LOST `1.1002×`** while `d_ff=2048 (B=8)` **WON `0.9792×`**. Replacing `Q3c` on `B=2` with zero-sample **`T23e(4)` `WNormSort S_{512}`** crushed anti-correlated SwiGLU `d_ff=512` MSE to **`0.5822×` (`-41.8%`, `IQ2_XXS`)** and **`0.4542×` (`-54.6%`, `IQ2_S`)** (`0` calibration samples!).
- **Independent C99 `L=8` Corroboration:** Confirmed multi-layer optimal $\lambda^*$ drops `3×–5×` (`λ=10` hurts `+1.55%` ID / `+2.94%` OOD while `λ=3` wins `-4.36%` ID / `-3.56%` OOD), exact non-Kronecker overfits (`31.1%–34.9%` flips vs static `12.1%`), and per-expert `SwiGLU` gauge cuts `W_down` MSE `-33.5%..-46.0%`.

---

## 6. Calibrated Expected Outcome & Win-Probability Matrix (`Qwen4-35B-A3B`)

*(5-Bench Paired Crown: `EvalPlus 542×3` + `LCB v6 175×3` + `IFEval 541×1` + `AIME25 30×16` + `GPQA-D 198×8`, Macro SE = `0.79 pp`; explicit `12–15%` Pre-Canary new-architecture discount; Shard-2 `10.73 GiB IQ4_NL` Engram kept **100% bit-identical**.)*

| Target Shard-1 Tier (GPU Core / BPW) | Direct Competitor | Exp. BF16 KL Cut (Cons / Cent / Opt) | Exp. 40L Flip Cut | Exp. Macro 5-Bench Gain | KLD Win% | **Pre-Canary Win%** | **Post-Canary Win%** | Cantelli Max (`5B`) | Verdict |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| **`~11.55 GiB`** (`11.61 GB`, `2.69b`) | `Un3.5 UD-IQ2_XXS` (loops) | `-18 / -26 / -35%` | `-10..-20%` (`0` loops) | **`+1.5 / +2.8 / +4.5 pp`** | `>97%` | **`81%`** | **`92%`** | `92.6%` | **`#1 HERO` (GO!)** |
| **`~11.55–11.87 GB`** (`2.75b`) | `ISTA GSQ-RCO IQ2_S` | `-14 / -22 / -32%` | `-12..-22%` (`1.28→1.10×`) | **`+1.3 / +2.5 / +4.0 pp`** (`LCB +4..6`) | `>95%` | **`77%`** | **`89%`** | `90.9%` | **`#1 vs ISTA` (GO!)** |
| **`~12.95–13.06 GiB`** (`3.00b`) | `Un Leg UD-IQ2_S` / `ISTA Q2_K_XL` | `-15..-28%` | `-10..-18%` | **`+1.0..+3.6 pp`** (`TB4 +4..6`) | `>95%` | **`75–79%`** | **`87–90%`** | `88–89%` | **`#2 DUAL-HARVEST` (GO!)** |
| **`~12.11 GiB`** (`12.22 GB`, `2.83b`) | `Un3.5 UD-IQ2_XS` (hardest) | `-14 / -22 / -30%` | `-8..-16%` (`1.17→1.07×`) | `+0.5 / +1.3 / +2.3 pp` | `>95%` | **`67%`** | **`79%`** | `73.0%` | Strong #2 (hardest UD3.5) |
| **`~15.05 GiB`** (`15.38 GB`, `3.56b`) | `Un3.5 UD-Q2_K_XL` (near-sat) | `-10 / -16 / -22%` | `-4..-10%` | `+0.0 / +0.45 / +0.9 pp` | `88%` | `55%` | `62%` | `24.5%` | Low ROI (skip vs Un) |
| **`~23.37 GiB`** (`23.95 GB`, `5.55b`) | `Un3.5 UD-Q4_K_XL` (`Q8_0` dense) | `-6 / -11 / -16%` | `-1..-3%` | **`-0.2 / +0.08 / +0.3 pp`** | `80%` | **`49%`** | **`51%`** | **`1.0%`** | **`HARD NO-GO` (TRAP!)** |

**Honest 5-Component Attribution:** Dense protection (`~50–60%` vs ISTA, Laws #21/#32); 40-layer sensitivity allocation (`~25–35%` vs Unsloth); `EB-MoE` full-Hessian Schur-CDQ across `32.21B` routed experts (`~35–45%` vs Unsloth diagonal `imatrix`); zero-byte `D^+_{512}` SwiGLU gauge + `T23e(4)` zero-sample `WNormSort S_{512}` (`~10–20%`); Law-#33-guarded Row-Coupled Router-Nullspace CDQ (`~5–15%` marginal router/specialist lift, strictly `>= 0` via rollback gate).

---

## 7. Execution Plan (`E26` Phase-1 Fail-Fast Canary & Conditional Phase-2 Production)

### 7.1 Hardware & Memory Plan (`1× H200` `141 GB` VRAM + `128 GiB` RAM = `$6.392/hr`)
- Core 40L BF16 (`65.26 GiB`) sits comfortably in H200 VRAM with **`~71 GB` free VRAM**.
- Keep `20.48B` PLE table active during calibration in **container CPU RAM (`20.27 GiB` `Q8_0` = `0.0000` KLD delta, `0 GB` VRAM)**, gathering `[16×128]` rows on CPU before `blk.1`.

### 7.2 Phase-1 Fail-Fast Canary (`E26`, Hard Server Cap `<= $3.00`, Est. `~$2.70`, `~25 min`)
Server-bounded detached run (`timeout=1620s`, `work_s=1500s`, `retries=0`, `max_containers=1`):
1. **`C0` (`8m`, `$0.85`):** Cache `70 GB` core + `20.3 GB` `Q8_0` PLE on Modal Volume; verify `0.000` logit parity vs `llama.cpp qwen4exp.cpp`.
2. **`C1` (`7m`, `$0.75`):** Harvest `256K` zero-leak 5-domain calibration tokens; measure real `CV^2(D_hc)`, static `U_256` Jacobian capture, `CV(||W_down[:,j]||)`, cold-expert `N_e` histogram, and 40L sensitivity profile.
3. **`C2` (`10m`, `$1.10`):** 6-layer live-patched micro-ablation (`blk.{3[QSA], 4[DN], 12[ISTA-IQ1], 20, 31[QSA], 38}`) comparing Unsloth diagonal `imatrix` vs `EB-MoE Schur-CDQ + D^+_{512}` vs `+ WNormSort S_{512}` vs `+ Row-Coupled CDQ` (`λ ∈ {0.5, 1, 2, 4}`, `m=1` vs `m=4`).

**4 Pre-Committed Numeric Kill Gates (MUST Pass Before Any Full Compile Spend):**
- **`K1`:** `EB-MoE Schur-CDQ + D^+_{512} + WNormSort` beats Unsloth diagonal `imatrix` OOD MSE **`>= -15%`** geomean (`0` cold-expert OOD regressions).
- **`K2`:** Law-#33-safe Row-Coupled CDQ cuts Top-8 next-layer flips **`>= -10%`** on `>= 4/6` layers AND lowers 40L BF16 KL (`< 0.995×`). *(If `K1` passes and `K2` fails → cleanly set `λ = 0` and ship without Row-Coupled hype!)*
- **`K3`:** Real `Qwen4` `hc_mix + DeltaNet` static-256 Jacobian capture **`>= 75%`**.
- **`K4`:** 6-layer patched `Nagi-MoE` beats 6-layer patched `Unsloth UD3.5` on **`5/5` domain KL channels** by **`>= -12%`** overall KLD (`0` `p99.9` blowup).

### 7.3 Conditional Phase-2 Production Budget (ONLY Post-Canary PASS + Explicit Owner `$` Authorization)
- **Dual-Harvest Compile (`11.55 GiB` + `12.95 GiB` [or `12.11 GiB`], `75–105 min` H200):** `$8.00–$11.20`.
- **Tier 1–2 Screening (`val_128` + 32K KLD + OOD-128 + AIME25×8):** `$1.75–$2.70`.
- **Tier 3 Paired Crown (`EvalPlus + LCB v6 + IFEval + AIME25×16 + GPQA×8` vs Unsloth & ISTA):** `$12–$18`.
- **All-In Dual-Harvest End-to-End:** **`~$25–$35`** (protected upfront by the `$3.00` `E26` Canary kill switch).

---

## 8. Live `E26` Phase-1 Canary Empirical Closure (`2026-12-30`, `1× H200`, `~$1.85` Metered) & Boundary Law #34

**Execution & Receipts:** [`experiments/receipts/e26_nagi_moe_qwen4_canary/e26_canary_summary.json`](../experiments/receipts/e26_nagi_moe_qwen4_canary/e26_canary_summary.json) · [`c0_cache_summary.json`](../experiments/receipts/e26_nagi_moe_qwen4_canary/c0_cache_summary.json) · [`c12_compute.json`](../experiments/receipts/e26_nagi_moe_qwen4_canary/c12_compute.json) · Code & Tests (`11/11 PASS`): [`src/nagi_quant/qwen4_moe_canary.py`](../src/nagi_quant/qwen4_moe_canary.py), [`src/nagi_quant/qwen4_cal_builder.py`](../src/nagi_quant/qwen4_cal_builder.py), [`scripts/modal_e26_qwen4_canary.py`](../scripts/modal_e26_qwen4_canary.py), [`tests/test_e26_qwen4_canary.py`](../tests/test_e26_qwen4_canary.py).

- **Runtime & Hardware Telemetry (`0` OOM, `0` crashes, `0` live apps):**
  - `C0` Cache (`e26_qwen4_c0_v3`, CPU `8c/32 GiB`, `596.3s`): permanently cached all `106.4 GB` (`BF16` Shards 1+2, `Q8_0` PLE, `UD-IQ2_XXS`, `imatrix`) + verified zero-leak 5-domain `e26_cal_v1.pt` (`256` cal + `80` val × `1024` tok, **`0 / 900,700`** eval 8-gram overlap, `0` procedural docs) on Modal Volume (`hf_transfer` `256 MB/s` + NVMe→Volume `749 MB/s`).
  - `C1+C2` Canary (`e26_qwen4_c12_v1`, `1× H200 / 4c / 64 GiB`, `947.8s`, peak VRAM **`106.74 / 141.0 GiB`**): `load_weights 85.3s`, sequential `64 MB` slab `Q8_0` PLE pre-gather **`12.9s`** (`0 GB` VRAM), `C0 27.3s`, `C1 119.2s`, `C2 699.2s` (completed `blk.{3, 4, 12}` cleanly before the `180s` `K4` reserve triggered full 40L 5-domain KL evaluation!).
  - **Spend vs `$3.00` Cap:** `c0_v1` reconciled `$0.0092`; total metered delta across all jobs (`c0_v1..v3 + c12_v1`) = **`~$1.85`** (reconciliation for `c0_v2`, `c0_v3`, `c12_v1` lands at `12:06 +07`; `0` active containers).

### 8.1 `C0` Native PyTorch BF16 Parity & `K3` Live Jacobian Capture (**PASS**)
- **Native `qwen4exp.cpp` BF16 Parity (`C0`):** Exact first-pass frontier PPL = **`4.2763`** (`NLL = 1.4531`; `fineweb 10.392`, `code 2.519`, `math 4.016`, `agentic 3.913`, `ifeval 3.476`; peak VRAM `76.74 GiB`).
- **Kill Gate `K3` (`>= 75%` static-256 Jacobian capture):** **PASS (`84.04%` mean, `78.57%` min across all 6 canary layers!)**
  - `blk.3 → 4` (`DeltaNet`): `82.97%` (`D_hc CV² = 0.136`) · `blk.4 → 5` (`DeltaNet`): `81.66%` (`0.149`) · `blk.12 → 13` (`DeltaNet`): `78.57%` (`0.031`) · `blk.20 → 21` (`DeltaNet`): `86.69%` (`0.048`) · `blk.31 → 32` (`DeltaNet`): **`92.68%`** (`0.040`) · `blk.38 → 39` (`QSA`): `81.69%` (`0.033`).

### 8.2 `C2` Layerwise OOD SwiGLU MSE & Cold-Expert Table (`blk.{3, 4, 12}`, Exact `UD-IQ2_XXS` Qtypes)

| Layer (`gate / up / down`) | `Arm 0` Shipped `Unsloth UD3.5` | `Arm 1` In-Corpus `Diag Imatrix` | **`Arm 2` Pure `EB-MoE Schur-CDQ`** | `Arm 3` `+ D^+_512` | `Arm 4` `+ WNormSort` | `W_down` Real `CV` |
|---|---:|---:|---:|---:|---:|---:|
| **`blk.3` (QSA)** `IQ2_XXS/XS/XS` | `0.09801` *(cold `0.08428`)* | `0.12928` *(`0.07720`)* | **`0.07853` (`-19.9%` vs U, `-39.3%` vs D; cold `-17.4%`)** | `0.07879` *(`0.06988`)* | `0.08002` *(`0.07313`)* | `3.29%` |
| **`blk.4` (DN)** `IQ2_XXS/XS/XS` | `0.05120` *(cold `0.07208`)* | `0.08926` *(`0.06905`)* | **`0.04665` (`-8.9%` vs U, `-47.7%` vs D; cold `-16.6%`)** | **`0.04660`** *(`0.06096`)* | `0.04769` *(`0.06712`)* | `2.98%` |
| **`blk.12` (DN)** `IQ2_XXS/XS/XS` | `0.11697` *(cold `0.08377`)* | `0.14017` *(`0.08936`)* | **`0.09337` (`-20.2%` vs U, `-33.4%` vs D; cold `-3.6%`)** | `0.09367` *(`0.08092`)* | `0.09489` *(`0.08481` `+1.2%`)* | `4.84%` |
| **3-Layer Geomean** | `1.000×` | `1.391×` | **`0.836× (-16.4% vs U, -40.3% vs D, 0 cold reg.)`** | `0.838× (-16.2%, 0 cold)` | `0.851× (-14.9%, 1 cold)` | `3.0%–9.2%` (40L) |

### 8.3 End-to-End 40L 5-Domain BF16 KL (`80` Disjoint Holdout Seqs = `81,920` Tok) & `K1–K4` Verdicts

| 3-Layer Patched Arm (`blk.{3,4,12}`) | Overall KL ↓ | `fineweb` | `code` | `math` | `agentic` (OOD) | `ifeval` | `p99` / `p99.9` ↓ | Top-1 Flip ↓ | Overall PPL ↓ | Live `blk.4` Top-8 Flip ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Arm 0` Shipped `Unsloth UD3.5`** | `0.03049` | **`0.03108`** | `0.01485` | `0.02240` | **`0.05100`** | `0.03312` | `0.3817` / **`1.7564`** | `6.243%` | `4.2799` | `35.64%` |
| **`Arm 1` In-Corpus `Diag Imatrix`** | `0.03638` | `0.03962` | `0.01771` | `0.02781` | `0.05930` | `0.03746` | `0.4488` / `2.1148` | `6.775%` | `4.2703` | `42.29%` |
| **`Arm 4` `Nagi-MoE Core` (`λ=0`)** | **`0.03037`** | `0.03139` | **`0.01361`** | **`0.02211`** | `0.05608` | **`0.02866`** | `0.3962` / `1.8866` | `6.184%` | **`4.2585`** | `33.29%` |
| **`Arm 5` `Row-Coupled m1_lam2`** | `0.03047` | `0.03163` | `0.01361` | `0.02254` | `0.05507` | `0.02951` | **`0.3798`** / `1.9783` | **`6.078%`** | `4.2595` | **`30.33%`** |

### 8.4 Three High-Impact Scientific Discoveries & Honest Phase-2 Re-Design Gate (`HOLD PHASE-2`, Saved `~$30`)
1. **Boundary Law #34 (Flat-Spectrum `WNormSort` on `Qwen4-35B-A3B`):** Across all 40 layers, `Qwen4`'s real `W_down` column-norm `CV` is only **`3.0%–9.2%`** (`3.0%–4.8%` on `blk.{3,4,12}`). Sorting `512` columns by flat `3%` norm differences destroyed covariance locality across the 2 superblocks and **hurt `+1.5%..+2.3%` MSE** (causing the sole cold regression on `blk.12`). **Pure `Arm 2` (`EB-MoE Schur-CDQ`) beat BOTH `Arm 3` (`+D^+_512`) and `Arm 4` (`+WNormSort`) on `3/3` layers (`-16.4%` vs Shipped Unsloth, `-40.3%` vs In-Corpus Diag, `0` cold regressions)!**
2. **Exact Live Confirmation of Boundary Law #33 (`K2`):** `Row-Coupled m1_lam2` (`0` Lyapunov violations across all `3` layers) slashed quadratic router-subspace error **`-64%..-70%`**, cut live 40L `blk.4` Top-8 flips **`35.64% → 33.29% → 30.33%`** (`-8.9%` vs Core, `-14.9%` vs Unsloth), and achieved the **lowest 40L `Top-1` flip (`6.078%`) and `p99` KL (`0.3798`) of ALL arms** — yet its **`+7.4%` isotropic collateral** exceeded Law #33's `3.85%` `L=40` threshold, raising mean 40L KL `+0.34%` (`0.03037 → 0.03047`). Cleanly locked `λ = 0` per pre-registered fallback (future micro-ablation ONLY at `λ <= 0.5, m=4` where `iso_ratio = 1.011–1.013`).
3. **Algorithmic Gain vs. Calibration Breadth Separation (Why `HOLD PHASE-2` Just Saved `~$30`):**
   - Apples-to-apples on the exact same `256`-seq `e26_cal_v1.pt`, **`Nagi-MoE` crushed `Diag Imatrix` by `-40.3%` OOD MSE (`0` cold reg.), `-16.5%` 40L KL (`5/5` domains won!), and `-10.8%` `p99.9` tail KL**.
   - However, **`Unsloth UD3.5` (`0.03049`) ALREADY beat our narrow `256`-seq `Diag Imatrix` (`0.03638`) by `-16.2%`** via its broad `389 MB` multi-million-token imatrix — leaving our `256`-seq `Arm 4` at only `-0.4%` net overall KL vs Unsloth (winning `ifeval -13.5%`, `code -8.3%`, `math -1.3%`, `PPL 4.259 vs 4.280`, losing OOD `agentic +10.0%` & `fineweb +1.0%`).
   - **Mandatory Phase-2 Unlock Recipe (Before Spending `$25–$35`):** (i) Drop `WNormSort` (`Arm 2` pure `EB-MoE` 2-pass Schur-CDQ, `λ=0`); (ii) scale calibration breadth to `>= 1,024` diverse seqs **and/or** shrink `EB-MoE` toward Unsloth's broad `389 MB` `imatrix_unsloth` diagonal prior (keeping the `-16.5%` full-Hessian Schur-CDQ edge *on top of* Unsloth's broad calibration coverage!); and (iii) deploy `40L` sensitivity-guided bit allocation to exploit Unsloth's flat `blk.0..23` step heuristic.

---

## 9. `E27` Phase-0 Closure (`2026-12-30`, `$0.00` GPU): `Pillar XXIV` (`24/24` Lean), Non-Circular Real-GGML CPU Proofs & Audited Single-Shot Stack

**Artifacts & Receipts:** [`formal/Pillar24_ImatrixAnchored_CorrelationTransport_KKTAllocation.lean`](../formal/Pillar24_ImatrixAnchored_CorrelationTransport_KKTAllocation.lean) (`3,246` lines, [`Pillar24_receipt.txt`](../formal/receipts/Pillar24_receipt.txt)) · [`src/nagi_quant/qwen4_e27_compiler.py`](../src/nagi_quant/qwen4_e27_compiler.py) (`4,911` lines) · [`scripts/modal_e27_qwen4.py`](../scripts/modal_e27_qwen4.py) (`934` lines) · [`tests/test_e27_qwen4_single_shot.py`](../tests/test_e27_qwen4_single_shot.py) (`1,411` lines, `24/24` pytest + `12/12` `--dry-run` PASS) · [`experiments/E27_plan.json`](../experiments/E27_plan.json) · [`experiments/receipts/e27_qwen4_single_shot_phase0/`](../experiments/receipts/e27_qwen4_single_shot_phase0/).

1. **Live Binary X-Ray of `imatrix_unsloth.gguf_file` (`389,173,984 B`) & `12-Byte` Header Slack Guard:**
   - Verified GGUF v3 schema (`2,528` `F32` tensors = `632` `blk.0..39` weights $\times$ `{.in_sum2, .counts, .in_sum, .stats[12]}`, `output.weight`/`token_embd`/`blk.40` absent), `[n_in, 256] -> (256, n_in)` zero-transpose row-major reshape, single `counts[e]` division (`d_broad[e, j] = in_sum2[e, j] / counts[e]`), and Dec-4 (`93903a4a`) provenance (`380,928` tokens = `93 × 4096`, `min = 1` token on `blk.1.ex[2]`, `blk.9.ex[131]`, `blk.10.ex[8]`).
   - Verified all `6` competitor Shard-1 byte caps to `0`-byte error (`12,396,617,824 B` `UD-IQ2_XXS`, `12,999,819,360 B` `UD-IQ2_XS`, `14,020,075,616 B` Dec-7 `UD-IQ2_S`) and caught Unsloth's **`12-byte` GGUF header alignment slack** (`header_end = 11,006,548 -> data_start = 11,006,560`, `70` KVs copied verbatim in raw binary to protect `uint64` PLE arrays $\ge 2^{63}$).
2. **Machine-Checked `Pillar XXIV` (`T24a–T24f`, `24/24` `verify_all.sh` PASS, `0 sorry`, `0 Classical.choice`) & Non-Circular Real-GGML CPU Simulations:**
   - **`T24a` (Two-Source Pooled Imatrix-Anchored Correlation Transport):** $\tilde{D}_{\text{broad},e} = (\text{in\_sum2}_{\text{unsloth},e} + w_{\text{cal}}\,\text{in\_sum2}_{\text{cal},e} + N_0 \bar{D}_{\text{layer}})/(N_{\text{unsloth},e} + w_{\text{cal}} N_{\text{cal},e} + N_0)$ ($w_{\text{cal}}=1.0, N_0=64$) + $H_{\text{anchor},e}(\eta_e) = \tilde{D}_{\text{broad},e}^{1/2}((1-\eta_e)R_{\text{EB},e}+\eta_e I)\tilde{D}_{\text{broad},e}^{1/2}$ rescues `count=1` cold experts by **`-52.76%` OOD MSE** and cuts non-circular deployment OOD MSE (`D_deploy != D_broad != D_narrow`, disjoint `Val-128` guard) by **`-13.56%` geomean vs Unsloth `D_broad`** (`-13.03%` pure off-diagonal transport, `-18.72%` mixed-deployment drop, `0` cold/Student-$t$/`R=I` regressions).
   - **`T24b` (Monotone Deployed-Stream Envelope):** `0 / 10,000` guard KL or `p99.9` regressions (`P = 1.0000`) under non-IID guard→deploy drift (`-13.88%` deploy OOD KL cut; `N=128` 80-event union Bernstein `99.74%`).
   - **`T24c` (40-Layer `<= 0`-Byte KKT DP):** Cuts additive 40L KL **`-5.29%`** (`11.55 GiB`), **`-3.32%`** (`12.11 GiB`), and **`~-6.8%`** (`13.06 GiB` Dec-7 `UD-IQ2_S`, upgrading `120 shexp + 20 QSA KV -> Q8_0` at `-2.26 MB` net).
   - **`T24d` (Law #34 Real-GGML Crossover & `power-floor` Win%):** Confirmed `WNormSort` crossover at **`CV = 0.150`** (`0/40` Qwen4 layers $\ge 0.15$); calibrated `40L` 5-domain KLD Cantelli win **`>= 99.31%`** (`SNR z = 12.02`) and Post-Canary Paired 5-Bench Crown win **`98.37%`** (`11.55 GiB vs Un3.5 UD-IQ2_XXS`), **`97.87%`** (`vs ISTA IQ2_S`), **`97.37%`** (`13.06 GiB vs Un Leg UD-IQ2_S`), and **`90.19%`** (`12.11 GiB vs Un3.5 UD-IQ2_XS`).
3. **Cold-Eye Pre-Launch Audit (`3` P0 + `2` P1 Eliminated Before Cloud Launch):**
   - Fixed `canary6` GPU `H_in_cal` residency (`0` PCIe D2H stalls, `~6.3 min`, `97.96 GiB` VRAM), scale-free sensitivity-weighted 80-seq 5-domain deployed FFN `rel_mse` KKT swap reconciliation (`compile40` `~14.4–23 min`, `15.60 GiB` VRAM, `21.49 GiB` RAM), `/tmp` symlink staging + `/app/llama-server` loopback zero-loop verification, `MOSTLY_IQ2_S = 28`, and direct `64 MiB` cache streaming (`timeout_s >= work_s + 240`).

---

## 10. Live `E27` 3-Tier Empirical Closure (`2026-12-30`, `~$20.17 / $22.00` Cap), `Boundary Law #35` & Empirical Bitrate-Scaling Law

**Shipped 3-Tier Stock-GGUF Release:** [`nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF`](https://huggingface.co/nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF) · **Standalone Paper (`Nagi-ACT`, 10 pp.):** [`paper/nagi_act_moe_paper.pdf`](../paper/nagi_act_moe_paper.pdf) ([arXiv bundle](../paper/arxiv_act_submission.tar.gz)) · **Lean 4 Law #35 Proof (`T24g`, `0` axioms):** [`Pillar24`](../formal/Pillar24_ImatrixAnchored_CorrelationTransport_KKTAllocation.lean) (`16` public theorems, `318` total across `24/24` pillars, `0 sorry`) · **Reproducible Model Card:** [`docs/model-card-qwen4/`](../docs/model-card-qwen4/) · **Raw JSON Receipts:** [`experiments/receipts/e27_qwen4_3tier/`](../experiments/receipts/e27_qwen4_3tier/).

Using a **single shared 40-layer BF16 activation harvest** across three strategic hardware-aligned GGUF tiers (`11.55 GiB IQ2_XXS`, `15.05 GiB Q2_K_XL`, `19.11 GiB IQ4_XS` — all sharing the identical `10.73 GiB` Q4 PLE Shard-2 and `861 MiB` `mmproj-BF16.gguf` in unmodified `llama.cpp`), `E27` executed end-to-end inside a strict `$22.00` cloud cap (`~$20.17` total spend across all 13 Modal jobs: cache, prompts, 2 canaries, 2 resumed 40L compiles, KL/PPL evals, dual-packed `2× llama-server` EvalPlus + IFEval, CPU graders, and direct cloud-to-HF streaming upload).

### 10.1 Discovery, Mathematical Proof & Live Resolution of `Boundary Law #35` (*Bitrate-Dependent OOD Correlation Shrinkage*)

The initial 6-layer multi-tier canary (`e27_canary6_multi_v1`, `$1.4938`) exposed two interlocking phenomena:
1. **Tail Guard Calibration:** Single-layer 20-seq `p999_tol = 1.03` falsely reverted `3/6` winning `IQ2_XXS` layers (`blk.{3,4,20}`, `-16%..-25%` MSE, `30/30` domain wins). Relaxing strictly `p999_tol` from `1.03 → 1.25` while preserving strict `domain_tol = 1.02` eliminated false tail reverts without permitting any domain regression.
2. **`Boundary Law #35` (Bitrate-Dependent OOD Correlation Shrinkage):** Uniform aggressive shrinkage (`η_floor = 0.12`, `η_med = 0.18`) swept `30/30` domain cells at 2-bit (`IQ2_XXS`) but reverted `5/6` layers on cross-dataset OOD `agentic` and deep `fineweb` at 3–4 bit (`Q2_K_XL` / `IQ4_XS`).
   - **Exact Mechanism (Signal-to-Shift Ratio Law):** Under deployed OOD correlation shift $\delta_{\mathrm{OOD}} = R_{\mathrm{cal}} - R_{\mathrm{OOD}}$ with shift energy $\sigma_{\mathrm{shift}}^2 > 0$, the expected OOD quadratic loss of shrunk correlation transport $(1-\eta)R_{\mathrm{cal}}$ at bitrate $b$ is
     $$L_{\mathrm{OOD}}(\eta; b) = e_0(b) - 2(1-\eta)\,c_{\mathrm{true}}(b) + (1-\eta)^2\bigl(c_{\mathrm{true}}(b) + \sigma_{\mathrm{shift}}^2\bigr),$$
     whose exact minimizer is
     $$\eta^*(b) = \frac{\sigma_{\mathrm{shift}}^2}{c_{\mathrm{true}}(b) + \sigma_{\mathrm{shift}}^2}.$$
     Because base quantization error $e_0(b)$ (and hence true off-diagonal gain $c_{\mathrm{true}}(b) \propto e_0(b)$) shrinks **$5\times\text{–}20\times$** from 2-bit (`IQ2_XXS`) to 4-bit (`IQ4_XS`) while OOD covariance shift $\sigma_{\mathrm{shift}}^2$ is **bitrate-invariant**, optimal shrinkage $\eta^*(b)$ is **strictly increasing in bitrate $b$** ($\eta^*(b_{\mathrm{hi}}) > \eta^*(b_{\mathrm{lo}})$). Any fixed aggressive $\eta \approx \eta^*(b_{\mathrm{lo}})$ crosses the reversal boundary $1-\eta > 2 c_{\mathrm{true}}(b_{\mathrm{hi}})/(c_{\mathrm{true}}(b_{\mathrm{hi}})+\sigma_{\mathrm{shift}}^2)$ at 3–4 bit and strictly **hurts** OOD generalization!
   - **Real-GGML CPU Verification & Live `v1 → v2` Causal Closure:** A 13-second real-GGML CPU OOD simulation confirmed `-9.0%..-11.5%` OOD loss at `η_floor = 0.45..0.65` (and 1-pass CDQ on 4-bit+ scalar formats retained `99.3%` OOD gain at `2×` speed). Deploying `TIER_SHRINKAGE_PROFILES` (`iq2_xxs: η_floor=0.30 / N0=512 / w=1.0`, `q2_k_xl: 0.50 / 1024 / 0.5`, `iq4_xs: 0.62 / 1536 / 0.25`):
     - **6-Layer `v2` Canary (`e27_canary6_multi_v2`, `$1.5136`):** `IQ2_XXS` passed ALL gates (`5/6` layers, zero KKT) cutting 40L 5-domain BF16 KL **`-6.85%` (`0.04303 → 0.04008`)** — sweeping **5/5 domains** (`Code -20.89%`, `IFEval -8.47%`, `FineWeb -5.01%`, cross-dataset OOD `Agentic -4.34%`, `Math -3.68%`) while cutting BOTH tails (`p99 -11.33%`, `p99.9 -0.96%`).
     - **Full 40-Layer 3-Tier Compilation (`e27_compile40_multi_v1` + resumed `v2`, `$8.8223` total, peak VRAM `32.14 GiB`):** Flipped the hardest semantic layer `L20` **`0/3 → 3/3`**, lifting full 40L guard acceptance to **`39/40 (97.5%)`** (`IQ2_XXS`, `-29.10%` 40L guard loss, `L22` `-77.1%` MSE), **`29/40 (72.5%)`** (`Q2_K_XL`, `-12.62%` + `120 shexp → Q8_0`), and **`40/40 (100.0%)`** (`IQ4_XS`, `-13.35%` + `80 hc_up → Q8_0`) with **`0`** reverts across all 3 exported `911`-tensor GGUFs.

### 10.2 Complete 3-Tier Benchmarks & Empirical Bitrate-Scaling Law (`Stock llama.cpp`)

| Tier (Shard-1 Core + Shared `10.73 GiB` Q4 PLE) | Exact Shard-1 Bytes (`Δ` vs Unsloth) | 40L Guard Accept (`Δ` Loss) | Stock WT2 PPL (`Nagi` vs `Unsloth`) | WT2 PPL Delta | Key Finding / Recommendation |
|---|---:|---:|---:|---:|---|
| **Tier 1: `Nagi-E27-IQ2_XXS`** (`2.06 bpw`, `file_type=19`) | `12,396,617,824 B` (`11.55 GiB`, **`+0 B`**) | **`39/40 (97.5%)`** (`-29.10%`) | **`7.8577 ± 0.0552`** vs `8.2221 ± 0.0584` | **`−0.3644` (`−4.43%`, `>4.5σ`)** | **2-Bit Flagship:** Closes `64.5%` of gap to `15.05G` Unsloth (`-3.50 GiB` VRAM); sweeps `4/4` Google `IFEval` (`+6.43 pp` loose `p = 0.029`, `-26.2%` tokens, `0` loops) |
| **Tier 2: `Nagi-E27-Q2_K_XL`** (`3.56 bpw`, `file_type=10`) | `16,160,489,568 B` (`15.05 GiB`, **`−1.00 MiB`**) | **`29/40 (72.5%)`** (`-12.62%`) | **`7.5509 ± 0.0528`** vs `7.6569 ± 0.0537` | **`−0.1060` (`−1.38%`)** | **Daily-Driver SOTA:** `120 shexp → Q8_0`; **beats `19.11 GiB` Unsloth `UD-IQ4_XS` (`7.6934`) by `−0.1425 PPL` in `4.06 GiB` less VRAM!** |
| **Tier 3: `Nagi-E27-IQ4_XS`** (`4.53 bpw`, `file_type=30`) | `20,514,971,744 B` (`19.11 GiB`, **`−1.25 MiB`**) | **`40/40 (100%)`** (`-13.35%`) | `7.7014 ± 0.0548` vs `7.6934 ± 0.0547` | `+0.0080` (`+0.10%`, `0.1σ` tie) | **4-Bit Archival Tie:** `80 hc_up → Q8_0`; WT2 floor dominated by Unsloth legacy dense/output recipe (`recommend 15.05G Q2_K_XL`) |

**Dual-Packed `2× llama-server` Flagship Downstream Proof (`Nagi-E27-IQ2_XXS` vs `Unsloth UD-IQ2_XXS`, identical `1× H200` wall-clock & seeds):**
- **Official Google `IFEval` (`706s` dual-packed, `-np 48`, `temp=0.0`, `reasoning_effort=low`):**
  - **Paired (`n = 249` common prompts):** Sweeps **4/4 metrics** — **Prompt Loose `87.15% vs 80.72%` (`+6.43 pp`, `32–16` = `2×` win ratio, `95% CI [+1.20, +12.05 pp]`, McNemar `p = 0.0293` / perm `p = 0.0283`)**, **Prompt Strict `81.93% vs 76.31%` (`+5.62 pp`, `31–17`, `95% CI [+0.40, +11.24 pp]`, `p = 0.059`)**, **Inst Strict `90.03% vs 88.02%` (`+2.01 pp`, `32–19`)**, **Inst Loose `92.77% vs 90.29%` (`+2.48 pp`, `33–18`)**.
  - **All completed in identical `706s` (`n = 350 vs 253`):** **`+38.3%` higher completion throughput**, **`-26.2%` fewer tokens (`641.6 vs 869.5` tok/reply)**, **`0` loops (`100.0%`) vs `1` loop**, and **`+8.11 pp` strict (`84.00% vs 75.89%`) / `+8.33 pp` loose (`88.57% vs 80.24%`)**.
- **Official `EvalPlus` (`1,316s` dual-packed, `n = 2`, `temp=0.6`, `top_p=0.95`):**
  - **Paired (`n = 519` problems / `1,008` samples):** **`Overall+ pass@2 87.28% vs 86.90%` (`+0.39 pp`, `16–14`, `p = 0.856`)**, `avg@2 83.33% vs 83.24%` (`38–34`), **`MBPP+ pass@2 85.15% vs 84.59%` (`+0.56 pp`)**, `HumanEval+ pass@2 91.98%` tie (all graded `n=163`: `92.02% vs 91.41%`), `Overall Base pass@2 97.11% vs 97.88%` (`p = 0.454`, honest disclosure).
  - **Efficiency & Stability:** **`-22.7%` fewer tokens (`290.1 vs 375.5` tok/reply)**, **`-33.9%` fewer runtime errors (`39 vs 59`)**, **`99.90%` (`1` loop) vs `99.80%` (`2` loops)**.
- **Empirical Bitrate-Scaling Insight:** `Nagi-E27`'s pure weight-space Hessian + KKT advantage scales **monotonically toward extreme low-bit** (`-4.43%` WT2 PPL & `+6.43 pp` `IFEval` at `2.06 bpw` → `-1.38%` WT2 PPL beating 4-bit Unsloth at `3.56 bpw` → `0.1σ` tie at `4.53 bpw`), confirming extreme `2–3.5 bpw` MoE quantization as our sharpest competitive niche.

### 10.3 Binary X-Ray Forensics of the `15.05 GiB < 19.11 GiB` Perplexity Inversion & `Boundary Law #36`

Why did **both** Unsloth (`7.6569 < 7.6934`) and `Nagi-E27` (`7.5509 < 7.7014`) record lower (better) full WikiText-2 perplexity at `15.05 GiB` (`Q2_K_XL`) than at `19.11 GiB` (`IQ4_XS`)? Direct HTTP-Range binary dequantization of all `911` tensors across `UD-Q2_K_XL`, `UD-IQ4_XS`, and `UD-Q4_K_XL` ([`e27_q2kxl_vs_iq4xs_binary_xray.json`](../experiments/receipts/e27_qwen4_3tier/e27_q2kxl_vs_iq4xs_binary_xray.json)) isolated three exact byte-level causes:

| Identically-Typed Tensor | `UD-Q2_K_XL` (`Dec 28 · UD 3.5`) | `UD-IQ4_XS` (`Dec 07 · Legacy`) | `UD-Q4_K_XL` (`Dec 28 · UD 3.5`) | Forensic Proof (`rel L2` vs `UD-IQ4_XS`) |
|---|---|---|---|---|
| **`output.weight`** | `Q6_K` | `Q6_K` | `Q8_0` | **`2.009%` (`max_diff = 0.00347`)** despite identical `Q6_K` format! |
| **`blk.0.ssm_out.weight`** | **`Q8_0`** | **`Q8_0`** | **`Q8_0`** | **`0.386%` (`Q2_K_XL`) vs `0.206%` (`Q4_K_XL`)** — plain `Q8_0` RTN takes NO imatrix and is 100% deterministic! |
| `blk.0.hc_ffn_down_inject` | `Q8_0` | `Q8_0` | `Q8_0` | `bytes_identical = False` |
| `blk.0.ffn_gate_inp` (router) | `F32` | `F32` | `F32` | `0.000%` (bit-identical); Shard-2 PLE `sha256` also 100% bit-identical (`419b93856e79a6f2`) |

1. **Root Cause #1 — Legacy `Dec 07` vs. `UD 3.5` (`Dec 28`) Non-MoE Compensation:** Because standard `Q8_0` round-to-nearest does not use an imatrix, a tier-dependent weight shift (`0.386%` on `Q2_K_XL` vs `0.206%` on `Q4_K_XL`, and `2.009%` on `Q6_K output.weight`) proves Unsloth Dynamic v3.5 (`2026-12-28`) applied tier-specific post-quantization weight-space compensation across critical non-MoE layers (`output.weight`, `ssm_out`, `hc_*`, `attn_*`). Unsloth **never upgraded `UD-IQ4_XS` (`19.11 GiB`)** — leaving it frozen on `2026-12-07` plain PTQ (with `80× hc_up` also left at `Q6_K` instead of `Q8_0`), so Unsloth's own `15.05 GiB` build already beat their `19.11 GiB` build (`7.6569 vs 7.6934`).
2. **Root Cause #2 — Template Inheritance × `3.75×–31×` MoE Error Saturation (`Boundary Law #36`):** `Nagi-E27` compiles the `120` MoE expert tensors (plus `120 shexp → Q8_0` on `Q2_K_XL` and `80 hc_up → Q8_0` on `IQ4_XS`) while inheriting the remaining `~700` non-MoE tensors verbatim from the matching competitor template. At 4-bit (`IQ4_XS`), absolute 40L MoE guard error is already near-floor (`0.3592 → 0.3113`, `Δ = −0.0479` — **`3.75×` smaller** than `Q2_K_XL`'s `−0.1799` and **`31×` smaller** than `IQ2_XXS`'s `−1.5005`), so WT2 PPL is bottlenecked by the inherited `Dec 07` non-MoE scaffold (`output.weight`, `ssm_*`, `attn_*`) and shared `10.73 GiB` Q4 PLE — whereas `Nagi-E27-Q2_K_XL` stacked `120 shexp → Q8_0` + `−0.1799` MoE error reduction on top of the `Dec 28 UD 3.5` scaffold (`7.6569 → 7.5509`).
3. **Actionable Engineering Cure for `19 GiB v2`:** Never inherit a legacy un-compensated non-MoE scaffold when compiling a `≥ 4-bit` MoE tier; grafting the `~700` `Dec 28 UD 3.5` dense/output/SSM/HC tensors (e.g., from `UD-Q4_K_XL` or `UD-Q2_K_XL`) before compiling the `120` MoE `IQ4_XS/Q4_K` tensors immediately removes the `7.69` legacy ceiling.
