# Open Mathematical Problems (`P1–P19`)

This living ledger tracks **resolved** (machine-checked in Lean 4.37.1, `0 sorry`) and **active next-generation** open problems in extreme sub-4-bit LLM quantization, virtual-constant compression, and sparse MoE router-nullspace compilation, updated through the `Muse-Glimmer-1.5-30B` 3-tier release + `Nagi-ACT × Qwen4-35B-A3B` 3-tier release + `V4 Frontier / Nagi-Sim` formal closure (`29` experiment suites `E01–E27` incl. `E18a/b/c`, **`25/25` Pillars / `333` axiom-audited Lean 4 headline theorems / `0 sorry` / `0` custom axioms**, **36 Boundary Laws**).

---

## Resolved Problems (Machine-Checked in Lean 4.37.1, `0 sorry`)

### ~~P1~~ — Discrete KKT Convex-Hull Optimality for Mixed-Precision GGML Bit Allocation — **RESOLVED (`Pillar VI :: T6c + T6g`, `Pillar VII :: T7a`, `Pillar X :: T10b`)**
- **Resolution:** Formalized exact KKT Lagrangian marginal slope exchange (`T6c`), `16×` GQA `K/V` precision dominance (`T6d`), seeded `(1+λ)`-EvoPress monotonicity (`T6g`), zero-allocation-deficit anchoring (`T7a`), and convex-knee zero-FFN-donor asymmetry (`T10b`). *(Further sharpened by `Pillar XVI :: T16c` / Law #21 showing `attn_q` donor raids still incur long-horizon math penalties.)*

### ~~P2~~ — Exact Non-Diagonal Cholesky/LDLQ & Block-Newton Advantage over Diagonal `imatrix` — **RESOLVED (`Pillar VI :: T6b + T6f`, `Pillar XI :: T11a–c`, `Pillar XIII :: T13a–c`)**
- **Resolution:** Proved Schur-complement LDLQ dominance (`T6b`), exact `IQ3_XXS` paired-parity argmin (`T6f`), inversion-free asymmetric CDQuant exactness (`T11a–c`), and the exact universal diagonal-proxy energy loss law $\|q_{\mathrm{diag}} - q^\star\|_H^2 = \rho^2 \|q^\star\|_H^2$ (`T13b`) with Schur-precision weighting $p_1 = (ac - b^2)/c \le a$ (`T13c`), validated at `416/417` deployed-stream wins in `E18c`.

### ~~P6~~ — Exact Margin-to-Pass@1 Transfer & Censored Evaluation Bounds for Multi-Step Reasoning — **RESOLVED (`Pillar VII :: T7g–h`, `Pillar VIII :: T8a–d`, `Pillar XIV :: T14b–c`, `Pillar XV :: T15d–e`)**
- **Resolution:** Unified greedy trajectory survival (`T7g`), Cantelli win-rate bounds (`T7h`), Harmony control-token covariate shift and stopping-hazard truncation (`T8a–d`), heavy-tail dispersion chain penalties (`T14b`), Condorcet `maj@3` frontier compression (`T14c`), $K$-step attractor trap superlinear amplification (`T15d`), and exact censored straggler survivorship bias (`T15e`).

### ~~P8~~ — Optimal Multi-Domain Calibration Hessian Mixing Ratio (`FineWeb` vs. On-Policy) — **RESOLVED (`Pillar X :: T10d–e`, `Pillar XIV :: T14a`)**
- **Resolution:** Derived the exact feasible mixing band (`T10d`), per-channel strict Pareto sufficiency (`T10e`), and minimax Zero-QEP + Ledoit-Wolf shrinkage ($\eta = 0.28$, `T14a`), eliminating `E16–E18c` FineWeb OOD regressions (`E19` `S1a` beat Unsloth on all 5 channels at Step 0).

### ~~P10~~ — Zero-Nullspace Hessian Coverage Bounds for Special Control-Token Subspaces — **RESOLVED (`Pillar IX :: T9a`, `Pillar X :: T10a + T10d`, Cured in `E16–E20`)**
- **Resolution:** Formalized zero-Hessian nullspace error dumping (`T9a`, explaining `E15`'s `4.66×` blowup) and empirically eliminated it across `E16–E21` (`-35.0%` to `-45.7%` Harmony control-token KL).

### ~~P11~~ — Mode-Seeking Reverse-KL vs. Norm-Locked Forward-KL Scale Preservation (`Boundary Laws #10 & #15`) — **RESOLVED (`Pillar XIV :: T14d`, `Pillar XV :: T15a–b`, Validated in `E20`)**
- **Resolution:** Proved zero-shrinkage FKL/RKL equilibrium (`T14d`), uncovered the RMSNorm directional-contraction bypass (`T15a`) plus the dual mechanism of asymmetric pure-FKL Huber shrinkage and `185×` flipped-token margin collapse (`T15b`), and proved exact scale-invariant margin normalization $\hat{m}_q(\beta) = \frac{\beta m_q}{\beta s_q} s_p$. **100% validated in `E20`:** locked all `5/5` domain `beta_top10` values into `[0.989, 1.008]` with hard-frozen `output_norm = 1.000000` and zero length inflation (`-8.4%` fewer tokens than Unsloth) — while exposing the opposite over-sharpening cliff (**Law #19**, spawning Open Problem `P14`).

### ~~P12~~ — Variance-Debiased Errors-in-Variables (`EIV`) Asymmetric CDQuant (`Boundary Laws #12–#13`) — **RESOLVED (`Pillar XII :: T12a–d`, `Pillar XIV :: T14a`, `Pillar XIX :: T19c`, Empirically Closed in `E18a–E23`)**
- **Resolution:** Algebraically solved the exact perfect-square bias–variance optimum $\alpha^\star$ (`T12c`), zero-byte `output_norm` variance restoration (`T12d`), and EIV-free cross-covariance QEP (`T19c`). Read-only X-ray `E18a` proved global scalar `T12d` moves FineWeb KL by only `0.000057` because `95.2%` of EIV tail spikes originate inside `blk.0..51`; Zero-QEP + Ledoit-Wolf shrinkage (`T14a`) eliminated FineWeb OOD regression across `E19–E25`.

### ~~P9 & P15~~ — Unbiased High-$n$ / Non-Saturated Paired Evaluation & Minimum-Cost Power Sizing — **RESOLVED (`Pillar XVII :: T17e`, `Pillar XVIII :: T18c–e`, Deployed in `E22–E25`)**
- **Resolution:** Formalized two-level paired variance $V(N,K) = (\sigma_b^2 + \sigma_w^2/K)/N$ (`T17e`), the two-regime BF16-ceiling phase boundary (`T18c`), and Youden-$J$ 4-tier verification cascade economics (`T18d`), then moved frontier gating onto non-saturated external Crown suites (`EvalPlus 80×`, `LiveCodeBench`, `Google IFEval`, `OOD AIME/Olympiad`) with paired McNemar/permutation testing and strict completion accounting across `E22–E25`.

---

## Active Next-Generation Open Problems (`P17–P19` from `Nagi-VCQ` `E24–E25`, Plus `P3–P5, P7, P13–P14, P16`)

### P17 — Low-Noise Sink-Lane 2-Bit Codec Beyond Stock GGML Re-Quantization Overhead (`Law #30`, `Pillar XXII :: T22c`, `E25`)
- **Motivation:** In `E24`, continuous-sink `Q3a_Oracle` swept **`36/36` (`100%`, `p < 10⁻⁶`)** layers across 6 architectures. In `E25` (`Nagi-VCQ 7.72 GiB`), stock `IQ2_XXS/XS` discrete sink re-quantization overhead (`δ_{S,req}`) caused the dual `p99.9 + L_max` tail guard to reject `9/44` MSE-winning `attn_output` layers (`7` `l_max`, `2` `p999`) and `5/13` MSE-winning `ffn_down` layers (including `L04 -7.47%` and `L00 -3.43%` raw MSE gains!).
- **Statement to Formalize & Solve:** Characterize the minimum extra bits per 256-weight superblock (e.g., 1 dedicated 4-bit/FP16 sink sub-block per 8 sub-blocks, costing `< +0.12 bpw`) needed so discrete sink re-quantization satisfies $\delta_{S,\mathrm{req}} \ll G_{\mathrm{center+schur}}$ uniformly with zero `p99.9` spike inflation, closing the gap between stock `Nagi-VCQ` and `Q3a_Oracle`.

### ~~P18~~ — Joint GQA `V ↔ O` Centered-$\Sigma$ Sink Alignment Beyond Independent `(S_{128})^H` — **THEORY RESOLVED (`Pillar XXV :: T25g`, Ready for `Glimmer 2-bit v4` Canary)**
- **Resolution (`2027-01-02`):** Identified exact root bug in `E25`: `nagi_v3_omega.py` computed uncentered `s_kv` (hitting `s_max = 1.33` on high-DC sinks and inflating 2-bit `W_O` sink cols `+33%` despite row-homogeneous `W_V`), and `sbdwr_q2_upgrade.py` omitted Centered-$\Sigma$ Block-Schur on `W_O`. Machine-checked `Pillar XXV :: theorem25g_p18_centered_vo_range_homogenization` proves unique global optimality of `s_S* = M_R / M_S` with zero `W_V` cross-channel penalty; real-GGML CPU simulation measured `-3.83%` unclamped OOD MSE vs `E25` (`-10.64%` vs Q1). Also formalized `P17` vs `P19` equal-byte crossovers in `T25d` (`P17` `IQ4_XS` sink lane closes `94.52%` of oracle gap at `+0.0278 bpw` / `+92.4 MiB`; `P19` wins at 2-bit and strictly reverses at `>= 3-bit`).

### P19 — Unified End-to-End `Nagi-VCQ` Structured Width Pruning (`d_ff' = d_ff - 256k`) + 2-Bit Quantization Co-Design (`Pillar XXI`, `Pillar XXV :: T25d`, `E24`)
- **Motivation:** `E24` proved `VCQ-Core` (`0` extra bias tensors, Sherman–Morrison multi-sink + Top-4 Sparse Schur) beats non-stock explicit-bias `FLAP-ExactBias` **`9/10` (`-3.04%`, up to `-14.6%`)** and `Wanda` **`10/10` (`-11.64%`, up to `-40.8%`)**, plus **`11.1×`** at `Muse-Glimmer-30B L00`, while keeping `100%` stock `llama.cpp` compatibility whenever widths remain uniform multiples of `QK_K = 256` (`d_ff' = d_ff - 256k`, `0%` silent fallback).
- **Statement to Formalize & Solve:** Formulate the joint rate-distortion-width KKT frontier comparing pure 2-bit bit-reduction (`7.72 GiB`, full `d_ff`) vs uniform `256`-aligned `VCQ-Core` width reduction + slightly higher bitwidth (`6.5–7.5 GiB`, faster tok/s), and validate end-to-end on 30B downstream reasoning (`EvalPlus`, `LiveCodeBench`, `IFEval`).

### P13 — Native `4,096–8,192`-Token Post-PTQ Calibration / RLVR (`Laws #21–#23`, Partially Resolved by `E22-S2`)
- **Progress (`E22–E25`):** Zero-donor pure weight-space compilation (`E22-S2`, `E23`, `E25`) completely resolved the `attn_q` donor problem (`0` OPKL beat gradient OPKL — **Law #23**).
- **Remaining Formal Problem:** For future QAT/RLVR phases targeting gains *beyond* the stock-GGUF pure PTQ limit (`Pillar XX :: T20d`), characterize the minimum calibration horizon $L_{\mathrm{cal}}^\star(H)$ and verifiable reward signal needed to improve `[2048, 8192]` reasoning without triggering `seq_len = 1024` premature exits.

### P14 — Horizon-Matched On-Policy Distillation Without Truncated-Prior Exit Collapse (`Law #19`, `Pillar XVI :: T16a`)
- **Motivation:** In `E20`, `seq_len = 1024` on-policy rollouts cured `HumanEval` (`p99 = 992 < 1024`, `0/492` loops!) yet created a sharp premature-exit cliff right across `1,024` tokens on `MATH-500` (`[1024, 2048)` dropped `-7.1 pp` vs Unsloth / `-9.1 pp` vs `E19`; completion density plunged `0.99× → 0.54×`; `-37.5%` self-verification markers). In `E21-C1`, `169` `2048`-token sequences improved `val_long_2048` KL (`0.08772 / 0.07808`) but lacked enough statistical mass and could not undo Stage-2 `attn_q` loss.
- **Statement to Formalize & Solve:** Prove an exact hazard-preservation condition linking teacher-rollout truncation cutoff $L_{\mathrm{rollout}}$, per-domain stopping-token weight $w_{\mathrm{ctrl}}$, and target logit slope $\beta_d^\star \in (\beta_{\min}, 1)$ that eliminates absorbing-basin loops (`T15d`) without raising premature-exit hazards on reasoning chains of length $D \in [1024, 8192]$.

### P16 — Unbounded Extreme-Tail Distillation Objectives Without `4·JSD` Saturation or FKL Scale Contraction (`Laws #15, #20`, `Pillar XVI :: T16b`)
- **Motivation:** `E20` revealed a fundamental tension: applying `Huber-Tail` to bounded `4·JSD ≤ 4 ln 2 ≈ 2.77` preserves $\beta \approx 1$ yet saturates on extreme outliers (`105.6%` of `E20`'s `fw_max` gap `8.43` vs `E19 7.16`), whereas applying `Huber-Tail` to unbounded `FKL` crushes `fw_max` (`7.16`) at the risk of directional contraction (`T15b`).
- **Statement to Formalize & Solve:** Construct a strictly unbounded, $C^1$-smooth, scale-invariant divergence functional $\mathcal{D}_{\mathrm{tail}}(p \,\|\, q)$ whose gradient with respect to global logit scale $\beta$ vanishes identically at $\beta = 1$ ($\partial \mathcal{D}_{\mathrm{tail}} / \partial \beta |_{\beta=1} = 0$) while maintaining non-vanishing $\Omega(1)$ recovery slope on arbitrarily extreme crushed-token outliers ($\mathrm{KL} \in [3, 15]$).

---

## Ongoing Structural & Multi-Architecture Open Problems (`P3–P5, P7, P9`)

### P3 — **`Nagi-MoE` (Top Priority #1 — Theory & Lean 4 `Pillar XXIII` CLOSED; Ready for `Qwen4-35B-A3B` Phase-1 Canary):** Backprop-Free Row-Coupled Upstream Router-Nullspace CDQ + Zero-Sample `WNormSort S_{512}` on `Qwen4-35B-A3B` (`256` Experts)
- **Theory Status (`RESOLVED` in [`formal/Pillar23_NagiMoE_RouterNullspace_RowCoupledCDQ.lean`](../formal/Pillar23_NagiMoE_RouterNullspace_RowCoupledCDQ.lean), `20` public theorems / `301` decls, `0 sorry`, `0 Classical.choice`):** Machine-checked exact non-isotropic row-coupled completion & Gauss-Seidel Row-Nash (`T23a`), discrete collateral ceiling & consistent fixed-point risk `R_fp` (`T23b`), global `S=1` RMSNorm zero-flip invariance vs `Qwen4 hc=4` obstruction, signed-flip dichotomy (`arXiv:2608.11212`/`SRA-MoE`), and **Boundary Law #33** multi-layer residual-highway dilution crossover (`Δ_iso < 2(1 - c_r)/(L_eff - 1) = 3.85%` at `L=40`, relaxed to `17.34%` by `m=4` lookahead, `T23c`), `E/k = 32×` shared-router pooling & `1/B` superblock `Q3c` dilution barrier (`B=2` falsified `0/4` vs `B=8` win, `T23d`), `P_res = I` rigidity & zero-sample `WNormSort S_{512}` (`-41.8%` `IQ2_XXS` / `-54.6%` `IQ2_S`, `N_e=0` immune, `T23e`), and exact 4-way 2026 prior-art separation (`GPTQ-2D/YAQA`, `KronQ`, `MENDS-MoE/VSRAQ/EAQuant`, `GSQ-RCO/Unsloth`, `T23f`).
- **Remaining Empirical Milestone (`Phase 1`):** Execute the pre-registered `<= $3.00` (`~$2.70`) `1× H200` 6-layer Fail-Fast Canary ([`experiments/E26_plan.json`](../experiments/E26_plan.json), `K1–K4` kill gates) on `Qwen/Qwen4-35B-A3B` (`40L`, `30` DeltaNet + `10` QSA, `256` experts `d_ff = 512`, `hc=4`) before targeting Dual-Harvest `11.55 GiB` (`UD-IQ2_XXS` / `ISTA IQ2_S`) + `12.95–13.06 GiB` (`UD-IQ2_S` / `ISTA Q2_K_XL`). Full monograph, forensics & calibrated win-probability matrix: [`theory/08_NAGI_MOE_QWEN4_ROUTER_NULLSPACE_AND_PLAN.md`](08_NAGI_MOE_QWEN4_ROUTER_NULLSPACE_AND_PLAN.md).

### P4 — Optimal Calibration Sample Size Scaling Law for Post-Quantization Distillation
- **Statement to Formalize:** Sharpen `Pillar V :: theorem5d` into an explicit sample-complexity lower bound $N^*(d_{\mathrm{eff}}, L_0, \sigma^2, H) = \Omega(d_{\mathrm{eff}} \sigma^2 / L_0)$ incorporating trajectory horizon $H$, quantifying the transition from `226K` tokens (`E12` SNR wall) to `1.57M–1.97M` tokens (`E19–E20`) and `4,096–8,192`-token long-CoT corpora (`E21-C1`).

### P5 — Analytical Curvature Theory for Hybrid SWA + Global NoPE Architectures
- **Progress (`E19–E21`):** Empirically & formally established two pieces: `Pillar XV :: T15c` proved why late Global NoPE `attn_q` `dmin` stripping amplifies repeated-key loops (`Law #17`), while `E21-Ultimate` (`Law #21`) showed even SWA-only `attn_q` donors degrade long-horizon math.
- **Remaining Formal Problem:** Characterize analytically how `3:1` interleaved `SWA=2048` (RoPE) and Global `NoPE` (`il % 4 == 3`) attention layers couple Fisher information across multi-hop reasoning chains of length $L > 2048$.

### P7 — Online Non-Monomial Block-Local Gauge Equivariance Without `RMSNorm` Folding
- **Progress (`E21–E25`):** All exact **monomial** gauges inside `G_stock^eco` (`P_res = I`, `0` runtime overhead) are now fully resolved and shipped: `52/52` `VO-gauge` + `48/52` `SwiGLU Up↔Down` (`E22`, `Pillar XVII`), GQA Wreath-Monomial (`Pillar XIX–XX`), and within-head `(S_{128})^H` 32-col sink isolation + `S_{d_ff}` `Q3c` (`E25`, `Pillar XXII`, `44/52` & `13/23` wins).
- **Remaining Formal Problem:** Determine whether *non-monomial* paired block-local Hadamard / Givens transforms that exclude `RMSNorm` gains (e.g., per-head `Q/K` rotations or post-`SiLU` `FFN` transforms) can further contract weight outliers on stock GGML super-blocks without violating `Pillar III :: theorem6` or `Pillar XIV :: T14e`.
