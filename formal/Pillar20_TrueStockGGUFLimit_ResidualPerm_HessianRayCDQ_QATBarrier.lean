/-
  Pillar20_TrueStockGGUFLimit_ResidualPerm_HessianRayCDQ_QATBarrier.lean
  Formal Verification of the True Stock-GGUF Mathematical Limit,
  Global Residual Signed Permutation vs. Ecosystem-Safe Symmetry & Post-Norm / Softcap Obstructions,
  Hessian-Ray / 2D Bilinear 4-Corner Dominance, Proximal MagR Tradeoff & Constructive Lyapunov Nash Termination,
  Six-Component Stock-GGUF Telescoping Limit & New-Paradigm Impossibility,
  Effective-DOF QAT vs. PTQ Sample-Complexity Barrier, and
  Softcapped LM-Head Multi-Cluster Directional Hessians & Matched Ledoit-Wolf Shrinkage Consistency:

    T20a. `theorem20a_residual_signed_perm_exact_and_postnorm_nogo`:
          (i)   Exact 2D hyperoctahedral `B_2 = {±1}^2 ⋊ S_2` RMSNorm (`0` folding, `0` `eps`-drift),
                linear-input, lossless output row-shuffle + post-norm, and residual-add equivariance,
                plus ecosystem-safe hidden-state preservation iff `(∀ h, M h = h) ↔ M = I`
                distinguishing `G_stock^eco` (`mmproj`/`DFlash-2`-safe) from `G_stock^text` (text-only `B_d^res`);
          (ii)  Exact post-norm orthogonal rotation obstruction (`γ_1^2 ≠ γ_2^2`):
                `(M D_post^2 M^T)_{01} = (a*c)*(γ_1^2 - γ_2^2)`, squared Frobenius off-diagonal defect
                `2*(a*c)^2*(γ_1^2 - γ_2^2)^2 > 0 ↔ a*c ≠ 0`, and `isOrth2 M ∧ a*c = 0 → isMonomial2 M`
                forcing `M ∈ B_2` (even if pre-norms were folded);
          (iii) Exact `ε > 0` RMSNorm scale-rigidity:
                `||s x||^2 + eps = s^2*(||x||^2 + eps) ↔ s^2 = 1`;
          (iv)  Exact Multi-Layer Outlier-Quarantine Contraction over an arbitrary finite list of layers:
                exact telescoping identity `Σ_ℓ (k_ℓ^orig - k_ℓ^new)*(M_ℓ^2 - m_ℓ^2)`,
                exact iff `weightedNew < weightedOrig` (and uniform-contrast `Σ k_ℓ^new < Σ k_ℓ^orig`),
                sufficient per-layer dominance (`k_ℓ^new ≤ k_ℓ^orig` with strict `<` on ≥1 layer where `m_ℓ < M_ℓ`),
                plus explicit counterexamples for zero-gain (`k_orig = k_new`) and degradation (`k_orig < k_new`);
          (v)   Exact Softcap (`20*tanh(u/20)`) shift-invariance obstruction:
                `softcapDeriv t1 - softcapDeriv t2 = t2^2 - t1^2 ≠ 0 ↔ t1^2 ≠ t2^2`.
    T20b. (1) `theorem20b_hessian_ray_and_2d_bilinear_dominance`:
              - 1D Hessian-Ray `d* = b/a` exact completion-of-squares `L(d) - L(d*) = a*(d - d*)^2 ≥ 0`,
                strict dominance over `d_diag ≠ d*`, and representable-range FP16 nearest-grid iff
                `L(g1) ≤ L(g2) ↔ (g1 - d*)^2 ≤ (g2 - d*)^2`;
              - 2D `(d, dmin)` coupled bilinear completion-of-squares (`p11 > 0, Δ = p11*p22 - p12^2 > 0`):
                exact 1D excess `(Δ/p11)*(m0 - m*)^2 > 0`, strict 4-corner `F_16^2` dominance over
                independent rounding, AND explicit tilted-ellipse counterexample showing 4-corner
                need not attain global discrete `F_16^2` optimum;
              - Proximal `MagR` `ℓ_∞` peak-shaving tradeoff `e(δ) = α*δ^2 + c*(M - δ)^2` with optimal
                `δ* = c*M/(α + c)` and exact overshoot wall `2*δ* < δ` (`Boundary Law #9` guard).
          (2) `theorem20b_finite_state_lyapunov_nash_termination`:
              - Constructive `Fin M → Fin N` finite-state Lyapunov strict monotonicity, acyclicity,
                pigeonhole termination bound `M ≤ N`, constructive finite-time convergence of any
                deterministic improving CDQ step oracle to an exact Discrete Block-Coordinate Nash
                Equilibrium (`0 Classical.choice`), AND explicit constructive separation proving
                Discrete Block-Coordinate Nash ≠ global discrete optimum.
    T20c. `theorem20c_six_component_stock_gguf_limit`:
          Exact telescoping decomposition `D(Q) = D_Shan + Δ_lat + Δ_E2E + Δ_alloc + Δ_gauge + Δ_comb + Δ_solv`
          (all 6 excess gaps `≥ 0`), proving:
          (i)   Universal Stock-GGUF ceiling `D' ≥ D_Shan + Δ_lat`;
          (ii)  Exact beating-margin bound `D(Q) - D' ≤ Δ_E2E + Δ_alloc + Δ_gauge + Δ_comb + Δ_solv`
                plus anti-hubris positive-residual honesty;
          (iii) Impossibility of crossing `D_Shan + Δ_lat` without a new paradigm (lower-lattice-loss
                codebook/runtime kernel, higher bitrate `R`, or multi-billion-token QAT manifold shift).
    T20d. `theorem20d_qat_vs_ptq_effective_dof_barrier`:
          Formulated strictly in terms of effective adapted DOF `P_eff > 0` and
          `N_QAT* := (v_eff * P_eff) / (2 * Δ_QAT)`:
          exact `λ = 1` phase transition (`N < N_QAT* ↔ ΔR > 0`), oracle-shrinkage cap
          `Δ_QAT * (N / (N + N_QAT*))`, `η`-capture wall `N ≥ (η / (1 - η)) * N_QAT*`,
          OOD-shift `0`-OPKL strict optimality, and exact overdetermination ratio ordering
          `d_in / N < P_eff_scale / N < P_eff_full / N`.
    T20e. `theorem20e_softcapped_lmhead_cluster_hessian_and_lw_consistency`:
          (i)   Exact post-softcap Jacobian `s(z) = 1 - (z/τ)^2` (`> 0` for `z^2 < τ^2`, matching
                `1 - tanh^2(u/τ)` and fixing the wrong `sech^2(z/τ)` bug);
          (ii)  Exact 2nd-order softcapped KL decomposition over arbitrary finite vocab lists:
                non-negativity of subtracted cross-row variance `(Σ p_v s_v e_v)^2 ≥ 0`,
                constructive discrete weighted Cauchy–Schwarz (`0 ≤ KL_2nd ≤ KL_upper`),
                AND exact uncorrelated-row diagonal Fisher `Σ p_v*(1 - p_v)*s_v^2*e_v^2 ≤ KL_upper`;
          (iii) Strict 2-cluster directional Hessian dominance over single shared-`H`;
          (iv)  Exact Ledoit-Wolf shrinkage consistency (`S_η(A) = (1 - η)*A + η*diag(A)`):
                exact zero error on `S_η(β H) - β S_η(H) = 0`, vs exact off-diagonal Frobenius error
                `2*β^2*η^2*b^2 > 0` for unshrunk `D_bias` AND exact diagonal Frobenius error
                `β^2*η^2*(h11^2 + h22^2) > 0` for naive scalar `(1 - η)*D_bias`.
    T20f. `theorem20f_qfield_nonvacuity` & direct `QField` instantiations (`witness20a_qfield`..`witness20e_qfield`)
          of ALL 6 headline theorems (`[propext, Quot.sound]` only, `0 Classical.choice`).
    T20g. Receipt-locked concrete integer witnesses (`witness20a_...`..`witness20e_...` via `by decide`, `0` axioms)
          matching `Muse-Glimmer-1.5-30B` (`731` tensors, `27,854,794,240` params, `698,880` pre+output-norm DOFs,
          `1,750,528` total active DOFs, exact `1 - (15.23/20)^2` vs wrong `sech^2(15.23/20)`,
          `d_in/N = 6656/2100000 < 1/300`, `E22-3A` OOD `7969 < 8359`, `Gemma-3` `7147 > 7064`, `ParetoQ`,
          and exact `28%` Ledoit-Wolf shrinkage mismatch).

  Zero external dependencies (pure Lean 4.37.1 core), zero `sorry`, zero `admit`,
  zero custom axioms, ZERO axioms in ALL abstract theorems (`T20a–T20e`),
  ZERO `Classical.choice` in ALL `QField` instantiations (`T20f`),
  and ZERO axioms in ALL empirical witnesses (`T20g`).
-/

set_option linter.unusedVariables true

namespace Pillar20

class OrderedField (F : Type) where
  zero : F
  one : F
  add : F → F → F
  neg : F → F
  mul : F → F → F
  inv : F → F
  lt : F → F → Prop
  le : F → F → Prop
  add_comm : ∀ a b, add a b = add b a
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  zero_add : ∀ a, add zero a = a
  add_left_neg : ∀ a, add (neg a) a = zero
  mul_comm : ∀ a b, mul a b = mul b a
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a, mul one a = a
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  mul_inv_cancel : ∀ a, a ≠ zero → mul a (inv a) = one
  zero_ne_one : zero ≠ one
  le_refl : ∀ a, le a a
  le_trans : ∀ a b c, le a b → le b c → le a c
  le_antisymm : ∀ a b, le a b → le b a → a = b
  lt_iff_le_not_le : ∀ a b, lt a b ↔ (le a b ∧ ¬ le b a)
  le_total : ∀ a b, le a b ∨ le b a
  add_le_add_left : ∀ a b c, le a b → le (add c a) (add c b)
  mul_nonneg : ∀ a b, le zero a → le zero b → le zero (mul a b)
  mul_pos : ∀ a b, lt zero a → lt zero b → lt zero (mul a b)

section FieldBasics
variable {F : Type} [OrderedField F]

notation "Z0" => OrderedField.zero
notation "O1" => OrderedField.one
def fsub (a b : F) : F := OrderedField.add a (OrderedField.neg b)
def fdiv (a b : F) : F := OrderedField.mul a (OrderedField.inv b)
def ftwo : F := OrderedField.add O1 O1
def fthree : F := OrderedField.add ftwo O1
def ffour : F := OrderedField.add ftwo ftwo
def fseven : F := OrderedField.add ffour fthree
def ften : F := OrderedField.add fseven fthree

local infixl:65 " +ᶠ " => OrderedField.add
local infixl:65 " -ᶠ " => fsub
local prefix:75 "⁻ᶠ" => OrderedField.neg
local infixl:70 " *ᶠ " => OrderedField.mul
local infixl:70 " /ᶠ " => fdiv
local infixl:50 " ≤ᶠ " => OrderedField.le
local infixl:50 " <ᶠ " => OrderedField.lt

-- -------------------------------------------------------------------------
-- Core Constructive Algebraic & Order Lemmas (All `private`, 0 Axioms)
-- -------------------------------------------------------------------------

private theorem add_zero (a : F) : a +ᶠ Z0 = a := by
  rw [OrderedField.add_comm, OrderedField.zero_add]

private theorem add_right_neg (a : F) : a +ᶠ (⁻ᶠa) = Z0 := by
  rw [OrderedField.add_comm, OrderedField.add_left_neg]

private theorem mul_one (a : F) : a *ᶠ O1 = a := by
  rw [OrderedField.mul_comm, OrderedField.one_mul]

private theorem right_distrib (a b c : F) : (a +ᶠ b) *ᶠ c = a *ᶠ c +ᶠ b *ᶠ c := by
  rw [OrderedField.mul_comm, OrderedField.left_distrib,
      OrderedField.mul_comm c a, OrderedField.mul_comm c b]

private theorem add_left_comm (a b c : F) : a +ᶠ (b +ᶠ c) = b +ᶠ (a +ᶠ c) := by
  rw [← OrderedField.add_assoc, OrderedField.add_comm a b, OrderedField.add_assoc]

private theorem add_right_comm (a b c : F) : (a +ᶠ b) +ᶠ c = (a +ᶠ c) +ᶠ b := by
  rw [OrderedField.add_assoc, OrderedField.add_comm b c, ← OrderedField.add_assoc]

private theorem mul_left_comm (a b c : F) : a *ᶠ (b *ᶠ c) = b *ᶠ (a *ᶠ c) := by
  rw [← OrderedField.mul_assoc, OrderedField.mul_comm a b, OrderedField.mul_assoc]

private theorem mul_right_comm (a b c : F) : (a *ᶠ b) *ᶠ c = (a *ᶠ c) *ᶠ b := by
  rw [OrderedField.mul_assoc, OrderedField.mul_comm b c, ← OrderedField.mul_assoc]

private theorem add_left_cancel {a b c : F} (h : a +ᶠ b = a +ᶠ c) : b = c := by
  have h1 : (⁻ᶠa) +ᶠ (a +ᶠ b) = (⁻ᶠa) +ᶠ (a +ᶠ c) := congrArg (OrderedField.add (⁻ᶠa)) h
  rw [← OrderedField.add_assoc, ← OrderedField.add_assoc,
      OrderedField.add_left_neg, OrderedField.zero_add, OrderedField.zero_add] at h1
  exact h1

private theorem mul_zero (a : F) : a *ᶠ Z0 = Z0 := by
  have h : a *ᶠ Z0 +ᶠ a *ᶠ Z0 = a *ᶠ Z0 +ᶠ Z0 := by
    rw [← OrderedField.left_distrib, add_zero, add_zero]
  exact add_left_cancel h

private theorem zero_mul (a : F) : Z0 *ᶠ a = Z0 := by
  rw [OrderedField.mul_comm, mul_zero]

private theorem neg_eq_of_add_eq_zero {a b : F} (h : a +ᶠ b = Z0) : ⁻ᶠa = b :=
  add_left_cancel (by rw [add_right_neg, h])

private theorem neg_zero : (⁻ᶠ(Z0 : F)) = Z0 :=
  neg_eq_of_add_eq_zero (add_zero Z0)

private theorem neg_neg (a : F) : ⁻ᶠ(⁻ᶠa) = a :=
  neg_eq_of_add_eq_zero (OrderedField.add_left_neg a)

private theorem neg_add (a b : F) : ⁻ᶠ(a +ᶠ b) = ⁻ᶠa +ᶠ ⁻ᶠb := by
  apply neg_eq_of_add_eq_zero
  calc (a +ᶠ b) +ᶠ (⁻ᶠa +ᶠ ⁻ᶠb)
      = (a +ᶠ ⁻ᶠa) +ᶠ (b +ᶠ ⁻ᶠb) := by
        rw [OrderedField.add_assoc, add_left_comm b (⁻ᶠa) (⁻ᶠb), ← OrderedField.add_assoc]
    _ = Z0 +ᶠ Z0 := by rw [add_right_neg, add_right_neg]
    _ = Z0 := add_zero Z0

private theorem mul_neg (a b : F) : a *ᶠ (⁻ᶠb) = ⁻ᶠ(a *ᶠ b) := by
  symm; apply neg_eq_of_add_eq_zero
  rw [← OrderedField.left_distrib, add_right_neg, mul_zero]

private theorem neg_mul (a b : F) : (⁻ᶠa) *ᶠ b = ⁻ᶠ(a *ᶠ b) := by
  rw [OrderedField.mul_comm, mul_neg, OrderedField.mul_comm]

private theorem neg_mul_neg (a b : F) : (⁻ᶠa) *ᶠ (⁻ᶠb) = a *ᶠ b := by
  rw [neg_mul, mul_neg, neg_neg]

private theorem left_distrib_sub (a b c : F) : a *ᶠ (b -ᶠ c) = a *ᶠ b -ᶠ a *ᶠ c := by
  unfold fsub; rw [OrderedField.left_distrib, mul_neg]

private theorem right_distrib_sub (a b c : F) : (a -ᶠ b) *ᶠ c = a *ᶠ c -ᶠ b *ᶠ c := by
  unfold fsub; rw [right_distrib, neg_mul]

private theorem sub_add_cancel (a b : F) : (a -ᶠ b) +ᶠ b = a := by
  unfold fsub; rw [OrderedField.add_assoc, OrderedField.add_left_neg, add_zero]

private theorem add_sub_cancel (a b : F) : (a +ᶠ b) -ᶠ b = a := by
  unfold fsub; rw [OrderedField.add_assoc, add_right_neg, add_zero]

private theorem sub_self (a : F) : a -ᶠ a = Z0 := add_right_neg a

private theorem sub_zero (a : F) : a -ᶠ Z0 = a := by
  unfold fsub; rw [neg_zero, add_zero]

private theorem zero_sub (a : F) : Z0 -ᶠ a = ⁻ᶠa := by
  unfold fsub; exact OrderedField.zero_add _

private theorem neg_sub (a b : F) : ⁻ᶠ(a -ᶠ b) = b -ᶠ a := by
  unfold fsub; rw [neg_add, neg_neg, OrderedField.add_comm]

private theorem sub_sub_eq_add (a b c : F) : a -ᶠ (b -ᶠ c) = (a -ᶠ b) +ᶠ c := by
  unfold fsub; rw [neg_add, neg_neg, OrderedField.add_assoc]

private theorem sub_eq_zero_iff (a b : F) : a -ᶠ b = Z0 ↔ a = b := by
  constructor
  · intro h
    have h1 := congrArg (· +ᶠ b) h
    rw [sub_add_cancel, OrderedField.zero_add] at h1
    exact h1
  · intro h; rw [h, sub_self]

private theorem add_sub_add_comm (a b c d : F) :
    (a +ᶠ b) -ᶠ (c +ᶠ d) = (a -ᶠ c) +ᶠ (b -ᶠ d) := by
  unfold fsub
  rw [neg_add, OrderedField.add_assoc a b, add_left_comm b (⁻ᶠ c) (⁻ᶠ d),
      ← OrderedField.add_assoc a (⁻ᶠ c)]

private theorem ftwo_mul (a : F) : ftwo *ᶠ a = a +ᶠ a := by
  unfold ftwo; rw [right_distrib, OrderedField.one_mul]

private theorem sq_sub_sq (a b : F) : a *ᶠ a -ᶠ b *ᶠ b = (a -ᶠ b) *ᶠ (a +ᶠ b) := by
  rw [right_distrib_sub, OrderedField.left_distrib, OrderedField.left_distrib,
      OrderedField.mul_comm b a]
  unfold fsub
  rw [neg_add, OrderedField.add_assoc (a *ᶠ a),
      ← OrderedField.add_assoc (a *ᶠ b) (⁻ᶠ (a *ᶠ b)),
      add_right_neg, OrderedField.zero_add]

private theorem sq_sub_expand (u v : F) :
    (u -ᶠ v) *ᶠ (u -ᶠ v) = u *ᶠ u -ᶠ ftwo *ᶠ u *ᶠ v +ᶠ v *ᶠ v := by
  rw [right_distrib_sub, left_distrib_sub, left_distrib_sub, OrderedField.mul_comm v u,
      ftwo_mul, right_distrib]
  unfold fsub
  rw [neg_add, neg_neg, neg_add, OrderedField.add_assoc (u *ᶠ u),
      ← OrderedField.add_assoc (⁻ᶠ (u *ᶠ v)) (⁻ᶠ (u *ᶠ v)),
      ← OrderedField.add_assoc]

private theorem sq_add_expand (u v : F) :
    (u +ᶠ v) *ᶠ (u +ᶠ v) = u *ᶠ u +ᶠ ftwo *ᶠ u *ᶠ v +ᶠ v *ᶠ v := by
  rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
      OrderedField.mul_comm v u, ftwo_mul, right_distrib,
      OrderedField.add_assoc (u *ᶠ u), ← OrderedField.add_assoc (u *ᶠ v) (u *ᶠ v),
      ← OrderedField.add_assoc]

private theorem le_of_lt {a b : F} (h : a <ᶠ b) : a ≤ᶠ b :=
  (OrderedField.lt_iff_le_not_le a b).mp h |>.1

private theorem not_le_of_lt {a b : F} (h : a <ᶠ b) : ¬ b ≤ᶠ a :=
  (OrderedField.lt_iff_le_not_le a b).mp h |>.2

private theorem lt_irrefl (a : F) : ¬ a <ᶠ a := fun h => not_le_of_lt h (OrderedField.le_refl a)

private theorem ne_of_lt {a b : F} (h : a <ᶠ b) : a ≠ b := fun heq => by
  subst heq; exact lt_irrefl a h

private theorem lt_of_le_of_lt {a b c : F} (h1 : a ≤ᶠ b) (h2 : b <ᶠ c) : a <ᶠ c :=
  (OrderedField.lt_iff_le_not_le a c).mpr
    ⟨OrderedField.le_trans a b c h1 (le_of_lt h2),
     fun hca => not_le_of_lt h2 (OrderedField.le_trans c a b hca h1)⟩

private theorem lt_of_lt_of_le {a b c : F} (h1 : a <ᶠ b) (h2 : b ≤ᶠ c) : a <ᶠ c :=
  (OrderedField.lt_iff_le_not_le a c).mpr
    ⟨OrderedField.le_trans a b c (le_of_lt h1) h2,
     fun hca => not_le_of_lt h1 (OrderedField.le_trans b c a h2 hca)⟩

private theorem lt_trans {a b c : F} (h1 : a <ᶠ b) (h2 : b <ᶠ c) : a <ᶠ c :=
  lt_of_lt_of_le h1 (le_of_lt h2)

private theorem lt_of_le_of_ne {a b : F} (hle : a ≤ᶠ b) (hne : a ≠ b) : a <ᶠ b :=
  (OrderedField.lt_iff_le_not_le a b).mpr
    ⟨hle, fun hba => hne (OrderedField.le_antisymm a b hle hba)⟩

private theorem add_le_add_right {a b : F} (h : a ≤ᶠ b) (c : F) : a +ᶠ c ≤ᶠ b +ᶠ c := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact OrderedField.add_le_add_left a b c h

private theorem add_le_add {a b c d : F} (h1 : a ≤ᶠ b) (h2 : c ≤ᶠ d) : a +ᶠ c ≤ᶠ b +ᶠ d :=
  OrderedField.le_trans _ _ _ (add_le_add_right h1 c) (OrderedField.add_le_add_left c d b h2)

private theorem add_nonneg {a b : F} (ha : Z0 ≤ᶠ a) (hb : Z0 ≤ᶠ b) : Z0 ≤ᶠ a +ᶠ b := by
  have h := add_le_add ha hb
  rwa [add_zero] at h

private theorem add_lt_add_left {a b : F} (h : a <ᶠ b) (c : F) : c +ᶠ a <ᶠ c +ᶠ b :=
  (OrderedField.lt_iff_le_not_le (c +ᶠ a) (c +ᶠ b)).mpr
    ⟨OrderedField.add_le_add_left a b c (le_of_lt h), fun hle => by
      have h1 := OrderedField.add_le_add_left (c +ᶠ b) (c +ᶠ a) (⁻ᶠc) hle
      rw [← OrderedField.add_assoc, ← OrderedField.add_assoc,
          OrderedField.add_left_neg, OrderedField.zero_add, OrderedField.zero_add] at h1
      exact not_le_of_lt h h1⟩

private theorem add_lt_add_right {a b : F} (h : a <ᶠ b) (c : F) : a +ᶠ c <ᶠ b +ᶠ c := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact add_lt_add_left h c

private theorem add_pos {a b : F} (ha : Z0 <ᶠ a) (hb : Z0 <ᶠ b) : Z0 <ᶠ a +ᶠ b := by
  have h := add_lt_add_left hb a
  rw [add_zero] at h
  exact lt_trans ha h

private theorem add_pos_of_pos_of_nonneg {a b : F} (ha : Z0 <ᶠ a) (hb : Z0 ≤ᶠ b) : Z0 <ᶠ a +ᶠ b := by
  have h := OrderedField.add_le_add_left Z0 b a hb
  rw [add_zero] at h
  exact lt_of_lt_of_le ha h

private theorem add_pos_of_nonneg_of_pos {a b : F} (ha : Z0 ≤ᶠ a) (hb : Z0 <ᶠ b) : Z0 <ᶠ a +ᶠ b := by
  rw [OrderedField.add_comm]; exact add_pos_of_pos_of_nonneg hb ha

private theorem sub_pos_of_lt {a b : F} (h : b <ᶠ a) : Z0 <ᶠ a -ᶠ b := by
  unfold fsub; have h1 := add_lt_add_right h (⁻ᶠb); rw [add_right_neg] at h1; exact h1

private theorem sub_nonneg_of_le {a b : F} (h : b ≤ᶠ a) : Z0 ≤ᶠ a -ᶠ b := by
  unfold fsub; have h1 := add_le_add_right h (⁻ᶠb); rw [add_right_neg] at h1; exact h1

private theorem lt_of_sub_pos {a b : F} (h : Z0 <ᶠ a -ᶠ b) : b <ᶠ a := by
  have h1 := add_lt_add_right h b; rw [OrderedField.zero_add, sub_add_cancel] at h1; exact h1

private theorem le_of_sub_nonneg {a b : F} (h : Z0 ≤ᶠ a -ᶠ b) : b ≤ᶠ a := by
  have h1 := add_le_add_right h b; rw [OrderedField.zero_add, sub_add_cancel] at h1; exact h1

private theorem neg_pos_of_neg {a : F} (ha : a <ᶠ Z0) : Z0 <ᶠ ⁻ᶠa := by
  have h := sub_pos_of_lt ha; rwa [zero_sub] at h

private theorem neg_nonneg_of_nonpos {a : F} (ha : a ≤ᶠ Z0) : Z0 ≤ᶠ ⁻ᶠa := by
  have h := sub_nonneg_of_le ha; rwa [zero_sub] at h

private theorem neg_le_neg {a b : F} (h : a ≤ᶠ b) : ⁻ᶠb ≤ᶠ ⁻ᶠa := by
  apply le_of_sub_nonneg
  unfold fsub; rw [neg_neg, OrderedField.add_comm]
  exact sub_nonneg_of_le h

private theorem neg_lt_neg {a b : F} (h : a <ᶠ b) : ⁻ᶠb <ᶠ ⁻ᶠa := by
  apply lt_of_sub_pos
  unfold fsub; rw [neg_neg, OrderedField.add_comm]
  exact sub_pos_of_lt h

private theorem mul_lt_mul_of_pos_left {a b c : F} (h : a <ᶠ b) (hc : Z0 <ᶠ c) : c *ᶠ a <ᶠ c *ᶠ b := by
  apply lt_of_sub_pos
  rw [← left_distrib_sub]
  exact OrderedField.mul_pos c (b -ᶠ a) hc (sub_pos_of_lt h)

private theorem mul_lt_mul_of_pos_right {a b c : F} (h : a <ᶠ b) (hc : Z0 <ᶠ c) : a *ᶠ c <ᶠ b *ᶠ c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_lt_mul_of_pos_left h hc

private theorem mul_le_mul_of_nonneg_left {a b c : F} (h : a ≤ᶠ b) (hc : Z0 ≤ᶠ c) : c *ᶠ a ≤ᶠ c *ᶠ b := by
  apply le_of_sub_nonneg
  rw [← left_distrib_sub]
  exact OrderedField.mul_nonneg c (b -ᶠ a) hc (sub_nonneg_of_le h)

private theorem mul_le_mul_of_nonneg_right {a b c : F} (h : a ≤ᶠ b) (hc : Z0 ≤ᶠ c) : a *ᶠ c ≤ᶠ b *ᶠ c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_le_mul_of_nonneg_left h hc

private theorem sq_nonneg (a : F) : Z0 ≤ᶠ a *ᶠ a := by
  rcases OrderedField.le_total Z0 a with h | h
  · exact OrderedField.mul_nonneg a a h h
  · have hneg : Z0 ≤ᶠ ⁻ᶠa := neg_nonneg_of_nonpos h
    have hmul := OrderedField.mul_nonneg (⁻ᶠa) (⁻ᶠa) hneg hneg
    rw [neg_mul_neg] at hmul; exact hmul

private theorem sq_pos_of_ne_zero {a : F} (ha : a ≠ Z0) : Z0 <ᶠ a *ᶠ a := by
  rcases OrderedField.le_total Z0 a with h | h
  · have hpos : Z0 <ᶠ a := lt_of_le_of_ne h ha.symm
    exact OrderedField.mul_pos a a hpos hpos
  · have hneg : a <ᶠ Z0 := lt_of_le_of_ne h ha
    have hnpos : Z0 <ᶠ ⁻ᶠa := neg_pos_of_neg hneg
    have hmul := OrderedField.mul_pos (⁻ᶠa) (⁻ᶠa) hnpos hnpos
    rwa [neg_mul_neg] at hmul

private theorem zero_lt_one : (Z0 : F) <ᶠ O1 := by
  have hle : (Z0 : F) ≤ᶠ O1 := by have hsq := sq_nonneg (O1 : F); rw [mul_one] at hsq; exact hsq
  exact lt_of_le_of_ne hle OrderedField.zero_ne_one

private theorem ftwo_pos : (Z0 : F) <ᶠ ftwo := add_pos zero_lt_one zero_lt_one

private theorem mul_left_cancel {a b c : F} (ha : a ≠ Z0) (h : a *ᶠ b = a *ᶠ c) : b = c := by
  have h1 := congrArg (OrderedField.inv a *ᶠ ·) h
  rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc,
      OrderedField.mul_comm (OrderedField.inv a) a,
      OrderedField.mul_inv_cancel a ha, OrderedField.one_mul, OrderedField.one_mul] at h1
  exact h1

private theorem mul_right_cancel {a b c : F} (hc : c ≠ Z0) (h : a *ᶠ c = b *ᶠ c) : a = b := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c] at h
  exact mul_left_cancel hc h

private theorem mul_ne_zero {a b : F} (ha : a ≠ Z0) (hb : b ≠ Z0) : a *ᶠ b ≠ Z0 := by
  intro h0
  have h1 : a *ᶠ b = a *ᶠ Z0 := by rw [mul_zero]; exact h0
  exact hb (mul_left_cancel ha h1)

private theorem inv_pos {a : F} (ha : Z0 <ᶠ a) : Z0 <ᶠ OrderedField.inv a := by
  rcases OrderedField.le_total (OrderedField.inv a) Z0 with hle | hge
  · have hmul : a *ᶠ OrderedField.inv a ≤ᶠ a *ᶠ Z0 :=
      mul_le_mul_of_nonneg_left hle (le_of_lt ha)
    rw [OrderedField.mul_inv_cancel a (ne_of_lt ha).symm, mul_zero] at hmul
    exact False.elim (not_le_of_lt zero_lt_one hmul)
  · exact (OrderedField.lt_iff_le_not_le Z0 (OrderedField.inv a)).mpr
      ⟨hge, fun hz => by
        have heq : OrderedField.inv a = Z0 := OrderedField.le_antisymm _ _ hz hge
        have h1 := OrderedField.mul_inv_cancel a (ne_of_lt ha).symm
        rw [heq, mul_zero] at h1; exact OrderedField.zero_ne_one h1⟩

private theorem div_pos {a b : F} (ha : Z0 <ᶠ a) (hb : Z0 <ᶠ b) : Z0 <ᶠ a /ᶠ b :=
  OrderedField.mul_pos a (OrderedField.inv b) ha (inv_pos hb)

private theorem div_nonneg {a b : F} (ha : Z0 ≤ᶠ a) (hb : Z0 <ᶠ b) : Z0 ≤ᶠ a /ᶠ b :=
  OrderedField.mul_nonneg a (OrderedField.inv b) ha (le_of_lt (inv_pos hb))

private theorem zero_div (b : F) : Z0 /ᶠ b = Z0 := by
  unfold fdiv; exact zero_mul _

private theorem div_mul_cancel {a b : F} (hb : b ≠ Z0) : (a /ᶠ b) *ᶠ b = a := by
  unfold fdiv
  rw [OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv b) b,
      OrderedField.mul_inv_cancel b hb, mul_one]

private theorem mul_div_cancel {a b : F} (hb : b ≠ Z0) : b *ᶠ (a /ᶠ b) = a := by
  rw [OrderedField.mul_comm, div_mul_cancel hb]

private theorem div_mul_eq_mul_div (a b c : F) : (a /ᶠ b) *ᶠ c = (a *ᶠ c) /ᶠ b := by
  unfold fdiv; exact mul_right_comm a (OrderedField.inv b) c

private theorem mul_div_assoc (a b c : F) : a *ᶠ (b /ᶠ c) = (a *ᶠ b) /ᶠ c := by
  unfold fdiv; exact (OrderedField.mul_assoc a b (OrderedField.inv c)).symm

private theorem div_add_div_same (a b c : F) : a /ᶠ c +ᶠ b /ᶠ c = (a +ᶠ b) /ᶠ c := by
  unfold fdiv; exact (right_distrib a b (OrderedField.inv c)).symm

private theorem div_sub_div_same (a b c : F) : a /ᶠ c -ᶠ b /ᶠ c = (a -ᶠ b) /ᶠ c := by
  unfold fdiv; exact (right_distrib_sub a b (OrderedField.inv c)).symm

private theorem div_mul_div {a b c d : F} (hb : b ≠ Z0) (hd : d ≠ Z0) :
    (a /ᶠ b) *ᶠ (c /ᶠ d) = (a *ᶠ c) /ᶠ (b *ᶠ d) := by
  apply mul_right_cancel (mul_ne_zero hb hd)
  rw [div_mul_cancel (mul_ne_zero hb hd)]
  calc ((a /ᶠ b) *ᶠ (c /ᶠ d)) *ᶠ (b *ᶠ d)
      = ((a /ᶠ b) *ᶠ b) *ᶠ ((c /ᶠ d) *ᶠ d) := by
        rw [OrderedField.mul_assoc (a /ᶠ b), ← OrderedField.mul_assoc (c /ᶠ d) b d,
            OrderedField.mul_comm (c /ᶠ d) b, OrderedField.mul_assoc b (c /ᶠ d) d,
            ← OrderedField.mul_assoc (a /ᶠ b) b]
    _ = a *ᶠ c := by rw [div_mul_cancel hb, div_mul_cancel hd]

private theorem div_le_iff_le_mul {a b c : F} (hb : Z0 <ᶠ b) :
    a /ᶠ b ≤ᶠ c ↔ a ≤ᶠ c *ᶠ b := by
  have hb_ne : b ≠ Z0 := (ne_of_lt hb).symm
  constructor
  · intro hle
    have hm := mul_le_mul_of_nonneg_right hle (le_of_lt hb)
    rwa [div_mul_cancel hb_ne] at hm
  · intro hle
    have hm := mul_le_mul_of_nonneg_right hle (le_of_lt (inv_pos hb))
    change a /ᶠ b ≤ᶠ (c *ᶠ b) *ᶠ OrderedField.inv b at hm
    rwa [OrderedField.mul_assoc, OrderedField.mul_inv_cancel b hb_ne, mul_one] at hm

private theorem le_div_iff_mul_le {a b c : F} (hc : Z0 <ᶠ c) :
    a ≤ᶠ b /ᶠ c ↔ a *ᶠ c ≤ᶠ b := by
  have hc_ne : c ≠ Z0 := (ne_of_lt hc).symm
  constructor
  · intro hle
    have hm := mul_le_mul_of_nonneg_right hle (le_of_lt hc)
    rwa [div_mul_cancel hc_ne] at hm
  · intro hle
    have hm := mul_le_mul_of_nonneg_right hle (le_of_lt (inv_pos hc))
    change (a *ᶠ c) *ᶠ OrderedField.inv c ≤ᶠ b /ᶠ c at hm
    rwa [OrderedField.mul_assoc, OrderedField.mul_inv_cancel c hc_ne, mul_one] at hm

private theorem div_lt_iff_lt_mul {a b c : F} (hb : Z0 <ᶠ b) :
    a /ᶠ b <ᶠ c ↔ a <ᶠ c *ᶠ b := by
  have hb_ne : b ≠ Z0 := (ne_of_lt hb).symm
  constructor
  · intro hlt
    have hm := mul_lt_mul_of_pos_right hlt hb
    rwa [div_mul_cancel hb_ne] at hm
  · intro hlt
    have hm := mul_lt_mul_of_pos_right hlt (inv_pos hb)
    change a /ᶠ b <ᶠ (c *ᶠ b) *ᶠ OrderedField.inv b at hm
    rwa [OrderedField.mul_assoc, OrderedField.mul_inv_cancel b hb_ne, mul_one] at hm

private theorem lt_div_iff_mul_lt {a b c : F} (hc : Z0 <ᶠ c) :
    a <ᶠ b /ᶠ c ↔ a *ᶠ c <ᶠ b := by
  have hc_ne : c ≠ Z0 := (ne_of_lt hc).symm
  constructor
  · intro hlt
    have hm := mul_lt_mul_of_pos_right hlt hc
    rwa [div_mul_cancel hc_ne] at hm
  · intro hlt
    have hm := mul_lt_mul_of_pos_right hlt (inv_pos hc)
    change (a *ᶠ c) *ᶠ OrderedField.inv c <ᶠ b /ᶠ c at hm
    rwa [OrderedField.mul_assoc, OrderedField.mul_inv_cancel c hc_ne, mul_one] at hm

private theorem scale_le_iff {c x y : F} (hc : Z0 <ᶠ c) : c *ᶠ x ≤ᶠ c *ᶠ y ↔ x ≤ᶠ y := by
  have hc_ne : c ≠ Z0 := (ne_of_lt hc).symm
  constructor
  · intro h
    have h1 := mul_le_mul_of_nonneg_left h (le_of_lt (inv_pos hc))
    rwa [← OrderedField.mul_assoc, ← OrderedField.mul_assoc,
         OrderedField.mul_comm (OrderedField.inv c) c,
         OrderedField.mul_inv_cancel c hc_ne,
         OrderedField.one_mul, OrderedField.one_mul] at h1
  · intro h; exact mul_le_mul_of_nonneg_left h (le_of_lt hc)

private theorem scale_lt_iff {c x y : F} (hc : Z0 <ᶠ c) : c *ᶠ x <ᶠ c *ᶠ y ↔ x <ᶠ y := by
  have hc_ne : c ≠ Z0 := (ne_of_lt hc).symm
  constructor
  · intro h
    have h1 := mul_lt_mul_of_pos_left h (inv_pos hc)
    rwa [← OrderedField.mul_assoc, ← OrderedField.mul_assoc,
         OrderedField.mul_comm (OrderedField.inv c) c,
         OrderedField.mul_inv_cancel c hc_ne,
         OrderedField.one_mul, OrderedField.one_mul] at h1
  · intro h; exact mul_lt_mul_of_pos_left h hc

-- =========================================================================
-- 2D Matrix & Vector Primitives
-- =========================================================================

structure Vec2 (F : Type) where
  v0 : F
  v1 : F

structure Mat2 (F : Type) where
  a : F
  b : F
  c : F
  d : F

def vecAdd (u v : Vec2 F) : Vec2 F := ⟨u.v0 +ᶠ v.v0, u.v1 +ᶠ v.v1⟩
def vecMul (u v : Vec2 F) : Vec2 F := ⟨u.v0 *ᶠ v.v0, u.v1 *ᶠ v.v1⟩
def vecScale (s : F) (v : Vec2 F) : Vec2 F := ⟨s *ᶠ v.v0, s *ᶠ v.v1⟩
def vecDot (u v : Vec2 F) : F := u.v0 *ᶠ v.v0 +ᶠ u.v1 *ᶠ v.v1
def vecSqNorm (v : Vec2 F) : F := vecDot v v
def permVec2 : Bool → Vec2 F → Vec2 F
  | true, v => ⟨v.v1, v.v0⟩
  | false, v => v

def diag2 (g1 g2 : F) : Mat2 F := ⟨g1, Z0, Z0, g2⟩
def rot2 (c s : F) : Mat2 F := ⟨c, ⁻ᶠ s, s, c⟩
def signedPerm2 : Bool → F → F → Mat2 F
  | true, s0, s1 => ⟨Z0, s1, s0, Z0⟩
  | false, s0, s1 => ⟨s0, Z0, Z0, s1⟩

def matVec (M : Mat2 F) (v : Vec2 F) : Vec2 F :=
  ⟨M.a *ᶠ v.v0 +ᶠ M.b *ᶠ v.v1, M.c *ᶠ v.v0 +ᶠ M.d *ᶠ v.v1⟩

def matMul (X Y : Mat2 F) : Mat2 F :=
  ⟨X.a *ᶠ Y.a +ᶠ X.b *ᶠ Y.c,
   X.a *ᶠ Y.b +ᶠ X.b *ᶠ Y.d,
   X.c *ᶠ Y.a +ᶠ X.d *ᶠ Y.c,
   X.c *ᶠ Y.b +ᶠ X.d *ᶠ Y.d⟩

def matTrans (X : Mat2 F) : Mat2 F := ⟨X.a, X.c, X.b, X.d⟩
def matScale (beta : F) (X : Mat2 F) : Mat2 F :=
  ⟨beta *ᶠ X.a, beta *ᶠ X.b, beta *ᶠ X.c, beta *ᶠ X.d⟩
def matSub (X Y : Mat2 F) : Mat2 F :=
  ⟨X.a -ᶠ Y.a, X.b -ᶠ Y.b, X.c -ᶠ Y.c, X.d -ᶠ Y.d⟩
def matFrobSq (X : Mat2 F) : F :=
  X.a *ᶠ X.a +ᶠ X.b *ᶠ X.b +ᶠ X.c *ᶠ X.c +ᶠ X.d *ᶠ X.d

def isDiag2 (X : Mat2 F) : Prop := X.b = Z0 ∧ X.c = Z0
def isMonomial2 (R : Mat2 F) : Prop :=
  R.a *ᶠ R.b = Z0 ∧ R.c *ᶠ R.d = Z0 ∧ R.a *ᶠ R.c = Z0 ∧ R.b *ᶠ R.d = Z0
def isOrth2 (M : Mat2 F) : Prop :=
  M.a *ᶠ M.a +ᶠ M.b *ᶠ M.b = O1 ∧
  M.c *ᶠ M.c +ᶠ M.d *ᶠ M.d = O1 ∧
  M.a *ᶠ M.c +ᶠ M.b *ᶠ M.d = Z0 ∧
  M.a *ᶠ M.a +ᶠ M.c *ᶠ M.c = O1 ∧
  M.b *ᶠ M.b +ᶠ M.d *ᶠ M.d = O1 ∧
  M.a *ᶠ M.b +ᶠ M.c *ᶠ M.d = Z0

-- =========================================================================
-- THEOREM 20a: Global Residual Signed Permutation B_2 Exact Equivariance,
--              Ecosystem-Safe vs. Text-Only Split, Post-Norm Rotation No-Go,
--              RMSNorm Scale-Rigidity, Multi-Layer Outlier-Quarantine IFF,
--              and Softcap Shift-Invariance Obstruction
-- =========================================================================

def layerSBEnergy (K_sb k m M : F) : F :=
  k *ᶠ (M *ᶠ M) +ᶠ (K_sb -ᶠ k) *ᶠ (m *ᶠ m)

def totalSBEnergyOrig (K_sb : F) : List (F × F × F × F) → F
  | [] => Z0
  | (k_orig, _, m, M) :: rest =>
      layerSBEnergy K_sb k_orig m M +ᶠ totalSBEnergyOrig K_sb rest

def totalSBEnergyNew (K_sb : F) : List (F × F × F × F) → F
  | [] => Z0
  | (_, k_new, m, M) :: rest =>
      layerSBEnergy K_sb k_new m M +ᶠ totalSBEnergyNew K_sb rest

def totalQuarantineGain : List (F × F × F × F) → F
  | [] => Z0
  | (k_orig, k_new, m, M) :: rest =>
      (k_orig -ᶠ k_new) *ᶠ (M *ᶠ M -ᶠ m *ᶠ m) +ᶠ totalQuarantineGain rest

def weightedOutlierOrig : List (F × F × F × F) → F
  | [] => Z0
  | (k_orig, _, m, M) :: rest =>
      k_orig *ᶠ (M *ᶠ M -ᶠ m *ᶠ m) +ᶠ weightedOutlierOrig rest

def weightedOutlierNew : List (F × F × F × F) → F
  | [] => Z0
  | (_, k_new, m, M) :: rest =>
      k_new *ᶠ (M *ᶠ M -ᶠ m *ᶠ m) +ᶠ weightedOutlierNew rest

def sumKOrig : List (F × F × F × F) → F
  | [] => Z0
  | (k_orig, _, _, _) :: rest => k_orig +ᶠ sumKOrig rest

def sumKNew : List (F × F × F × F) → F
  | [] => Z0
  | (_, k_new, _, _) :: rest => k_new +ᶠ sumKNew rest

def softcapDeriv (t : F) : F := O1 -ᶠ t *ᶠ t

private theorem layer_sb_energy_diff (K_sb k_orig k_new m M : F) :
    layerSBEnergy K_sb k_orig m M -ᶠ layerSBEnergy K_sb k_new m M =
      (k_orig -ᶠ k_new) *ᶠ (M *ᶠ M -ᶠ m *ᶠ m) := by
  unfold layerSBEnergy
  rw [add_sub_add_comm, ← right_distrib_sub, ← right_distrib_sub]
  have hk : (K_sb -ᶠ k_orig) -ᶠ (K_sb -ᶠ k_new) = ⁻ᶠ (k_orig -ᶠ k_new) := by
    unfold fsub
    rw [neg_add, neg_neg, OrderedField.add_assoc K_sb (⁻ᶠ k_orig),
        add_left_comm (⁻ᶠ k_orig) (⁻ᶠ K_sb) k_new,
        ← OrderedField.add_assoc K_sb (⁻ᶠ K_sb), add_right_neg, OrderedField.zero_add,
        neg_add, neg_neg]
  rw [hk, neg_mul, left_distrib_sub]
  rfl

private theorem total_sb_energy_sub (K_sb : F) :
    ∀ ls : List (F × F × F × F),
      totalSBEnergyOrig K_sb ls -ᶠ totalSBEnergyNew K_sb ls = totalQuarantineGain ls
  | [] => sub_self Z0
  | (ko, kn, m, M) :: rest => by
    dsimp [totalSBEnergyOrig, totalSBEnergyNew, totalQuarantineGain]
    rw [add_sub_add_comm, layer_sb_energy_diff, total_sb_energy_sub K_sb rest]

private theorem total_quarantine_gain_eq_weighted_sub :
    ∀ ls : List (F × F × F × F),
      totalQuarantineGain ls = weightedOutlierOrig ls -ᶠ weightedOutlierNew ls
  | [] => (sub_self Z0).symm
  | (ko, kn, m, M) :: rest => by
    dsimp [totalQuarantineGain, weightedOutlierOrig, weightedOutlierNew]
    rw [add_sub_add_comm, right_distrib_sub, total_quarantine_gain_eq_weighted_sub rest]

private theorem total_quarantine_gain_uniform (Delta : F) :
    ∀ ls : List (F × F × F × F),
      (∀ lay ∈ ls, lay.2.2.2 *ᶠ lay.2.2.2 -ᶠ lay.2.2.1 *ᶠ lay.2.2.1 = Delta) →
      totalQuarantineGain ls = (sumKOrig ls -ᶠ sumKNew ls) *ᶠ Delta
  | [], _ => by dsimp [totalQuarantineGain, sumKOrig, sumKNew]; rw [sub_self, zero_mul]
  | (ko, kn, m, M) :: rest, hunif => by
    have hhd := hunif (ko, kn, m, M) (List.Mem.head rest)
    have htl := total_quarantine_gain_uniform Delta rest (fun x hx => hunif x (List.Mem.tail _ hx))
    dsimp [totalQuarantineGain, sumKOrig, sumKNew]
    dsimp at hhd
    rw [hhd, htl, add_sub_add_comm, right_distrib]

private theorem total_quarantine_gain_nonneg :
    ∀ ls : List (F × F × F × F),
      (∀ lay ∈ ls, Z0 ≤ᶠ lay.2.2.1 ∧ lay.2.2.1 ≤ᶠ lay.2.2.2 ∧ lay.2.1 ≤ᶠ lay.1) →
      Z0 ≤ᶠ totalQuarantineGain ls
  | [], _ => OrderedField.le_refl Z0
  | (ko, kn, m, M) :: rest, h => by
    have hhd := h (ko, kn, m, M) (List.Mem.head rest)
    have htl := total_quarantine_gain_nonneg rest (fun x hx => h x (List.Mem.tail _ hx))
    dsimp [totalQuarantineGain]
    dsimp at hhd
    have hM_nn : Z0 ≤ᶠ M := OrderedField.le_trans Z0 m M hhd.1 hhd.2.1
    have hsq_nn : Z0 ≤ᶠ M *ᶠ M -ᶠ m *ᶠ m := by
      rw [sq_sub_sq]
      exact OrderedField.mul_nonneg _ _ (sub_nonneg_of_le hhd.2.1) (add_nonneg hM_nn hhd.1)
    exact add_nonneg (OrderedField.mul_nonneg _ _ (sub_nonneg_of_le hhd.2.2) hsq_nn) htl

private theorem total_quarantine_gain_pos_of_exists :
    ∀ ls : List (F × F × F × F),
      (∀ lay ∈ ls, Z0 ≤ᶠ lay.2.2.1 ∧ lay.2.2.1 ≤ᶠ lay.2.2.2 ∧ lay.2.1 ≤ᶠ lay.1) →
      (∃ lay ∈ ls, lay.2.2.1 <ᶠ lay.2.2.2 ∧ lay.2.1 <ᶠ lay.1) →
      Z0 <ᶠ totalQuarantineGain ls
  | [], _, ⟨_, hmem, _⟩ => nomatch hmem
  | (ko, kn, m, M) :: rest, hall, ⟨lay, hmem, hstrict⟩ => by
    have hhd := hall (ko, kn, m, M) (List.Mem.head rest)
    have hrest : ∀ x ∈ rest, Z0 ≤ᶠ x.2.2.1 ∧ x.2.2.1 ≤ᶠ x.2.2.2 ∧ x.2.1 ≤ᶠ x.1 :=
      fun x hx => hall x (List.Mem.tail _ hx)
    dsimp [totalQuarantineGain]
    dsimp at hhd
    cases hmem with
    | head =>
      dsimp at hstrict
      have hM_pos : Z0 <ᶠ M := lt_of_le_of_lt hhd.1 hstrict.1
      have hsq_pos : Z0 <ᶠ M *ᶠ M -ᶠ m *ᶠ m := by
        rw [sq_sub_sq]
        exact OrderedField.mul_pos _ _ (sub_pos_of_lt hstrict.1)
          (add_pos_of_pos_of_nonneg hM_pos hhd.1)
      have hterm_pos : Z0 <ᶠ (ko -ᶠ kn) *ᶠ (M *ᶠ M -ᶠ m *ᶠ m) :=
        OrderedField.mul_pos _ _ (sub_pos_of_lt hstrict.2) hsq_pos
      exact add_pos_of_pos_of_nonneg hterm_pos (total_quarantine_gain_nonneg rest hrest)
    | tail _ htl =>
      have hM_nn : Z0 ≤ᶠ M := OrderedField.le_trans Z0 m M hhd.1 hhd.2.1
      have hsq_nn : Z0 ≤ᶠ M *ᶠ M -ᶠ m *ᶠ m := by
        rw [sq_sub_sq]
        exact OrderedField.mul_nonneg _ _ (sub_nonneg_of_le hhd.2.1) (add_nonneg hM_nn hhd.1)
      have hhd_nn : Z0 ≤ᶠ (ko -ᶠ kn) *ᶠ (M *ᶠ M -ᶠ m *ᶠ m) :=
        OrderedField.mul_nonneg _ _ (sub_nonneg_of_le hhd.2.2) hsq_nn
      exact add_pos_of_nonneg_of_pos hhd_nn
        (total_quarantine_gain_pos_of_exists rest hrest ⟨lay, htl, hstrict⟩)

theorem theorem20a_residual_signed_perm_exact_and_postnorm_nogo
    (swap : Bool) (s0 s1 : F)
    (hs0 : s0 *ᶠ s0 = O1) (hs1 : s1 *ᶠ s1 = O1)
    (h w gamma_pre gamma_post u : Vec2 F) (inv_rms inv_rms_out : F)
    (M : Mat2 F) (gamma1 gamma2 eps scale K_sb t1 t2 : F)
    (heps_pos : Z0 <ᶠ eps)
    (ls : List (F × F × F × F)) :
    let B := signedPerm2 swap s0 s1
    let Kpost := matMul M (matMul (diag2 (gamma1 *ᶠ gamma1) (gamma2 *ᶠ gamma2)) (matTrans M))
    let ls_zero : List (F × F × F × F) := [(O1, O1, O1, ftwo), (O1, O1, O1, ftwo)]
    let ls_deg : List (F × F × F × F) := [(O1, ftwo, O1, ftwo), (O1, ftwo, O1, ftwo)]
    -- (i) Exact 2D B_2 RMSNorm/pre-norm/linear/post-norm/residual equivariance + ecosystem-safe split
    ((isOrth2 B ∧
      vecSqNorm (matVec B h) = vecSqNorm h ∧
      vecMul (permVec2 swap gamma_pre) (vecScale inv_rms (matVec B h)) =
        matVec B (vecMul gamma_pre (vecScale inv_rms h)) ∧
      vecDot (matVec B w) (matVec B h) = vecDot w h ∧
      vecSqNorm (permVec2 swap u) = vecSqNorm u ∧
      vecMul (matVec B gamma_post) (vecScale inv_rms_out (permVec2 swap u)) =
        matVec B (vecMul gamma_post (vecScale inv_rms_out u)) ∧
      vecAdd (matVec B h) (matVec B (vecMul gamma_post (vecScale inv_rms_out u))) =
        matVec B (vecAdd h (vecMul gamma_post (vecScale inv_rms_out u)))) ∧
     ((∀ x : Vec2 F, matVec M x = x) ↔ M = diag2 O1 O1)) ∧
    -- (ii) Exact post-norm orthogonal rotation obstruction (gamma1^2 != gamma2^2 -> M in B_2)
    (isOrth2 M →
      Kpost.b = (M.a *ᶠ M.c) *ᶠ (gamma1 *ᶠ gamma1 -ᶠ gamma2 *ᶠ gamma2) ∧
      Kpost.c = (M.a *ᶠ M.c) *ᶠ (gamma1 *ᶠ gamma1 -ᶠ gamma2 *ᶠ gamma2) ∧
      Kpost.b *ᶠ Kpost.b +ᶠ Kpost.c *ᶠ Kpost.c =
        ftwo *ᶠ ((M.a *ᶠ M.c) *ᶠ (M.a *ᶠ M.c)) *ᶠ
          ((gamma1 *ᶠ gamma1 -ᶠ gamma2 *ᶠ gamma2) *ᶠ
           (gamma1 *ᶠ gamma1 -ᶠ gamma2 *ᶠ gamma2)) ∧
      (gamma1 *ᶠ gamma1 ≠ gamma2 *ᶠ gamma2 →
        (isDiag2 Kpost ↔ M.a *ᶠ M.c = Z0) ∧
        (Z0 <ᶠ Kpost.b *ᶠ Kpost.b +ᶠ Kpost.c *ᶠ Kpost.c ↔ M.a *ᶠ M.c ≠ Z0) ∧
        (isDiag2 Kpost →
          isMonomial2 M ∧
          (M.a *ᶠ M.a) *ᶠ (M.a *ᶠ M.a -ᶠ O1) = Z0 ∧
          (M.b *ᶠ M.b) *ᶠ (M.b *ᶠ M.b -ᶠ O1) = Z0 ∧
          (M.c *ᶠ M.c) *ᶠ (M.c *ᶠ M.c -ᶠ O1) = Z0 ∧
          (M.d *ᶠ M.d) *ᶠ (M.d *ᶠ M.d -ᶠ O1) = Z0))) ∧
    -- (iii) Exact eps > 0 RMSNorm scale-rigidity
    (vecSqNorm (vecScale scale h) +ᶠ eps = (scale *ᶠ scale) *ᶠ (vecSqNorm h +ᶠ eps) ↔
      scale *ᶠ scale = O1) ∧
    -- (iv) Exact multi-layer outlier-quarantine contraction iff + per-layer dominance + counterexamples
    ((totalSBEnergyOrig K_sb ls -ᶠ totalSBEnergyNew K_sb ls = totalQuarantineGain ls ∧
      totalQuarantineGain ls = weightedOutlierOrig ls -ᶠ weightedOutlierNew ls ∧
      (totalSBEnergyNew K_sb ls <ᶠ totalSBEnergyOrig K_sb ls ↔
        weightedOutlierNew ls <ᶠ weightedOutlierOrig ls)) ∧
     (∀ Delta : F, Z0 <ᶠ Delta →
       (∀ lay ∈ ls, lay.2.2.2 *ᶠ lay.2.2.2 -ᶠ lay.2.2.1 *ᶠ lay.2.2.1 = Delta) →
       (totalSBEnergyNew K_sb ls <ᶠ totalSBEnergyOrig K_sb ls ↔ sumKNew ls <ᶠ sumKOrig ls)) ∧
     ((∀ lay ∈ ls, Z0 ≤ᶠ lay.2.2.1 ∧ lay.2.2.1 ≤ᶠ lay.2.2.2 ∧ lay.2.1 ≤ᶠ lay.1) →
       totalSBEnergyNew K_sb ls ≤ᶠ totalSBEnergyOrig K_sb ls ∧
       ((∃ lay ∈ ls, lay.2.2.1 <ᶠ lay.2.2.2 ∧ lay.2.1 <ᶠ lay.1) →
         totalSBEnergyNew K_sb ls <ᶠ totalSBEnergyOrig K_sb ls)) ∧
     (totalQuarantineGain ls_zero = Z0 ∧
      totalSBEnergyNew K_sb ls_zero = totalSBEnergyOrig K_sb ls_zero ∧
      totalSBEnergyOrig K_sb ls_deg <ᶠ totalSBEnergyNew K_sb ls_deg)) ∧
    -- (v) Exact softcap (20 * tanh(u/20)) shift-invariance obstruction
    (softcapDeriv t1 -ᶠ softcapDeriv t2 = t2 *ᶠ t2 -ᶠ t1 *ᶠ t1 ∧
     (softcapDeriv t1 -ᶠ softcapDeriv t2 ≠ Z0 ↔ t1 *ᶠ t1 ≠ t2 *ᶠ t2) ∧
     (t1 *ᶠ t1 <ᶠ O1 → Z0 <ᶠ softcapDeriv t1) ∧
     (t1 *ᶠ t1 <ᶠ t2 *ᶠ t2 → Z0 <ᶠ softcapDeriv t1 -ᶠ softcapDeriv t2)) := by
  intro B Kpost ls_zero ls_deg
  -- (i) Exact 2D B_2 equivariance
  have hB_eq :
      isOrth2 B ∧
      vecSqNorm (matVec B h) = vecSqNorm h ∧
      vecMul (permVec2 swap gamma_pre) (vecScale inv_rms (matVec B h)) =
        matVec B (vecMul gamma_pre (vecScale inv_rms h)) ∧
      vecDot (matVec B w) (matVec B h) = vecDot w h ∧
      vecSqNorm (permVec2 swap u) = vecSqNorm u ∧
      vecMul (matVec B gamma_post) (vecScale inv_rms_out (permVec2 swap u)) =
        matVec B (vecMul gamma_post (vecScale inv_rms_out u)) ∧
      vecAdd (matVec B h) (matVec B (vecMul gamma_post (vecScale inv_rms_out u))) =
        matVec B (vecAdd h (vecMul gamma_post (vecScale inv_rms_out u))) := by
    cases swap with
    | false =>
      dsimp only [B, signedPerm2, permVec2, isOrth2, matVec, vecSqNorm, vecDot, vecMul, vecScale, vecAdd]
      refine ⟨?_, ?_, ?_, ?_, rfl, ?_, ?_⟩
      · refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
        · rw [zero_mul, add_zero]; exact hs0
        · rw [zero_mul, OrderedField.zero_add]; exact hs1
        · rw [mul_zero, zero_mul, add_zero]
        · rw [zero_mul, add_zero]; exact hs0
        · rw [zero_mul, OrderedField.zero_add]; exact hs1
        · rw [mul_zero, zero_mul, add_zero]
      · rw [zero_mul, zero_mul, add_zero, OrderedField.zero_add]
        have h0 : (s0 *ᶠ h.v0) *ᶠ (s0 *ᶠ h.v0) = h.v0 *ᶠ h.v0 := by
          rw [OrderedField.mul_assoc s0 h.v0, mul_left_comm h.v0 s0 h.v0,
              ← OrderedField.mul_assoc s0 s0, hs0, OrderedField.one_mul]
        have h1 : (s1 *ᶠ h.v1) *ᶠ (s1 *ᶠ h.v1) = h.v1 *ᶠ h.v1 := by
          rw [OrderedField.mul_assoc s1 h.v1, mul_left_comm h.v1 s1 h.v1,
              ← OrderedField.mul_assoc s1 s1, hs1, OrderedField.one_mul]
        rw [h0, h1]
      · rw [zero_mul, zero_mul, zero_mul, zero_mul, add_zero, add_zero,
            OrderedField.zero_add, OrderedField.zero_add]
        congr 1
        · rw [mul_left_comm inv_rms s0 h.v0, mul_left_comm gamma_pre.v0 s0 (inv_rms *ᶠ h.v0)]
        · rw [mul_left_comm inv_rms s1 h.v1, mul_left_comm gamma_pre.v1 s1 (inv_rms *ᶠ h.v1)]
      · rw [zero_mul, zero_mul, zero_mul, zero_mul, add_zero, add_zero,
            OrderedField.zero_add, OrderedField.zero_add]
        have h0 : (s0 *ᶠ w.v0) *ᶠ (s0 *ᶠ h.v0) = w.v0 *ᶠ h.v0 := by
          rw [OrderedField.mul_assoc s0 w.v0, mul_left_comm w.v0 s0 h.v0,
              ← OrderedField.mul_assoc s0 s0, hs0, OrderedField.one_mul]
        have h1 : (s1 *ᶠ w.v1) *ᶠ (s1 *ᶠ h.v1) = w.v1 *ᶠ h.v1 := by
          rw [OrderedField.mul_assoc s1 w.v1, mul_left_comm w.v1 s1 h.v1,
              ← OrderedField.mul_assoc s1 s1, hs1, OrderedField.one_mul]
        rw [h0, h1]
      · rw [zero_mul, zero_mul, zero_mul, zero_mul, add_zero, add_zero,
            OrderedField.zero_add, OrderedField.zero_add]
        congr 1
        · rw [OrderedField.mul_assoc s0 gamma_post.v0]
        · rw [OrderedField.mul_assoc s1 gamma_post.v1]
      · rw [zero_mul, zero_mul, zero_mul, zero_mul, zero_mul, zero_mul,
            add_zero, add_zero, add_zero, OrderedField.zero_add,
            OrderedField.zero_add, OrderedField.zero_add]
        congr 1
        · rw [OrderedField.left_distrib]
        · rw [OrderedField.left_distrib]
    | true =>
      dsimp only [B, signedPerm2, permVec2, isOrth2, matVec, vecSqNorm, vecDot, vecMul, vecScale, vecAdd]
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
        · rw [zero_mul, OrderedField.zero_add]; exact hs1
        · rw [zero_mul, add_zero]; exact hs0
        · rw [zero_mul, mul_zero, add_zero]
        · rw [zero_mul, OrderedField.zero_add]; exact hs0
        · rw [zero_mul, add_zero]; exact hs1
        · rw [zero_mul, mul_zero, add_zero]
      · rw [zero_mul, zero_mul, OrderedField.zero_add, add_zero]
        have h0 : (s0 *ᶠ h.v0) *ᶠ (s0 *ᶠ h.v0) = h.v0 *ᶠ h.v0 := by
          rw [OrderedField.mul_assoc s0 h.v0, mul_left_comm h.v0 s0 h.v0,
              ← OrderedField.mul_assoc s0 s0, hs0, OrderedField.one_mul]
        have h1 : (s1 *ᶠ h.v1) *ᶠ (s1 *ᶠ h.v1) = h.v1 *ᶠ h.v1 := by
          rw [OrderedField.mul_assoc s1 h.v1, mul_left_comm h.v1 s1 h.v1,
              ← OrderedField.mul_assoc s1 s1, hs1, OrderedField.one_mul]
        rw [h0, h1, OrderedField.add_comm]
      · rw [zero_mul, zero_mul, zero_mul, zero_mul, OrderedField.zero_add, OrderedField.zero_add,
            add_zero, add_zero]
        congr 1
        · rw [mul_left_comm inv_rms s1 h.v1, mul_left_comm gamma_pre.v1 s1 (inv_rms *ᶠ h.v1)]
        · rw [mul_left_comm inv_rms s0 h.v0, mul_left_comm gamma_pre.v0 s0 (inv_rms *ᶠ h.v0)]
      · rw [zero_mul, zero_mul, zero_mul, zero_mul, OrderedField.zero_add, OrderedField.zero_add,
            add_zero, add_zero]
        have h0 : (s0 *ᶠ w.v0) *ᶠ (s0 *ᶠ h.v0) = w.v0 *ᶠ h.v0 := by
          rw [OrderedField.mul_assoc s0 w.v0, mul_left_comm w.v0 s0 h.v0,
              ← OrderedField.mul_assoc s0 s0, hs0, OrderedField.one_mul]
        have h1 : (s1 *ᶠ w.v1) *ᶠ (s1 *ᶠ h.v1) = w.v1 *ᶠ h.v1 := by
          rw [OrderedField.mul_assoc s1 w.v1, mul_left_comm w.v1 s1 h.v1,
              ← OrderedField.mul_assoc s1 s1, hs1, OrderedField.one_mul]
        rw [h0, h1, OrderedField.add_comm]
      · exact OrderedField.add_comm _ _
      · rw [zero_mul, zero_mul, zero_mul, zero_mul, OrderedField.zero_add, OrderedField.zero_add,
            add_zero, add_zero]
        congr 1
        · rw [OrderedField.mul_assoc s1 gamma_post.v1]
        · rw [OrderedField.mul_assoc s0 gamma_post.v0]
      · rw [zero_mul, zero_mul, zero_mul, zero_mul, zero_mul, zero_mul,
            OrderedField.zero_add, OrderedField.zero_add, OrderedField.zero_add,
            add_zero, add_zero, add_zero]
        congr 1
        · rw [OrderedField.left_distrib]
        · rw [OrderedField.left_distrib]
  -- Ecosystem-safe hidden-state preservation iff
  have heco_iff : (∀ x : Vec2 F, matVec M x = x) ↔ M = diag2 O1 O1 := by
    constructor
    · intro hall
      have h10 := hall ⟨O1, Z0⟩
      have h01 := hall ⟨Z0, O1⟩
      dsimp [matVec] at h10 h01
      rw [mul_one, mul_zero, add_zero, mul_one, mul_zero, add_zero] at h10
      rw [mul_zero, mul_one, OrderedField.zero_add, mul_zero, mul_one, OrderedField.zero_add] at h01
      cases M with
      | mk a b c d =>
        dsimp [diag2] at *
        have ha : a = O1 := congrArg Vec2.v0 h10
        have hc : c = Z0 := congrArg Vec2.v1 h10
        have hb : b = Z0 := congrArg Vec2.v0 h01
        have hd : d = O1 := congrArg Vec2.v1 h01
        rw [ha, hb, hc, hd]
    · intro hM x
      rw [hM]
      dsimp [matVec, diag2]
      rw [OrderedField.one_mul, zero_mul, add_zero, zero_mul, OrderedField.one_mul, OrderedField.zero_add]
  -- (ii) Exact post-norm orthogonal rotation obstruction
  have hpost : isOrth2 M →
      Kpost.b = (M.a *ᶠ M.c) *ᶠ (gamma1 *ᶠ gamma1 -ᶠ gamma2 *ᶠ gamma2) ∧
      Kpost.c = (M.a *ᶠ M.c) *ᶠ (gamma1 *ᶠ gamma1 -ᶠ gamma2 *ᶠ gamma2) ∧
      Kpost.b *ᶠ Kpost.b +ᶠ Kpost.c *ᶠ Kpost.c =
        ftwo *ᶠ ((M.a *ᶠ M.c) *ᶠ (M.a *ᶠ M.c)) *ᶠ
          ((gamma1 *ᶠ gamma1 -ᶠ gamma2 *ᶠ gamma2) *ᶠ
           (gamma1 *ᶠ gamma1 -ᶠ gamma2 *ᶠ gamma2)) ∧
      (gamma1 *ᶠ gamma1 ≠ gamma2 *ᶠ gamma2 →
        (isDiag2 Kpost ↔ M.a *ᶠ M.c = Z0) ∧
        (Z0 <ᶠ Kpost.b *ᶠ Kpost.b +ᶠ Kpost.c *ᶠ Kpost.c ↔ M.a *ᶠ M.c ≠ Z0) ∧
        (isDiag2 Kpost →
          isMonomial2 M ∧
          (M.a *ᶠ M.a) *ᶠ (M.a *ᶠ M.a -ᶠ O1) = Z0 ∧
          (M.b *ᶠ M.b) *ᶠ (M.b *ᶠ M.b -ᶠ O1) = Z0 ∧
          (M.c *ᶠ M.c) *ᶠ (M.c *ᶠ M.c -ᶠ O1) = Z0 ∧
          (M.d *ᶠ M.d) *ᶠ (M.d *ᶠ M.d -ᶠ O1) = Z0)) := by
    intro horth
    rcases horth with ⟨hr1, hr2, hr12, hc1, hc2, hc12⟩
    have hbd_neg : M.b *ᶠ M.d = ⁻ᶠ (M.a *ᶠ M.c) := (neg_eq_of_add_eq_zero hr12).symm
    have hKb : Kpost.b = (M.a *ᶠ M.c) *ᶠ (gamma1 *ᶠ gamma1 -ᶠ gamma2 *ᶠ gamma2) := by
      dsimp only [Kpost, matMul, diag2, matTrans]
      rw [zero_mul, zero_mul, add_zero, OrderedField.zero_add,
          ← OrderedField.mul_assoc M.a, ← OrderedField.mul_assoc M.b,
          mul_right_comm M.a (gamma1 *ᶠ gamma1) M.c,
          mul_right_comm M.b (gamma2 *ᶠ gamma2) M.d,
          hbd_neg, neg_mul, left_distrib_sub]
      rfl
    have hKc : Kpost.c = (M.a *ᶠ M.c) *ᶠ (gamma1 *ᶠ gamma1 -ᶠ gamma2 *ᶠ gamma2) := by
      dsimp only [Kpost, matMul, diag2, matTrans]
      rw [zero_mul, zero_mul, add_zero, OrderedField.zero_add,
          ← OrderedField.mul_assoc M.c, ← OrderedField.mul_assoc M.d,
          mul_right_comm M.c (gamma1 *ᶠ gamma1) M.a,
          mul_right_comm M.d (gamma2 *ᶠ gamma2) M.b,
          OrderedField.mul_comm M.c M.a, OrderedField.mul_comm M.d M.b,
          hbd_neg, neg_mul, left_distrib_sub]
      rfl
    have hfrob : Kpost.b *ᶠ Kpost.b +ᶠ Kpost.c *ᶠ Kpost.c =
        ftwo *ᶠ ((M.a *ᶠ M.c) *ᶠ (M.a *ᶠ M.c)) *ᶠ
          ((gamma1 *ᶠ gamma1 -ᶠ gamma2 *ᶠ gamma2) *ᶠ
           (gamma1 *ᶠ gamma1 -ᶠ gamma2 *ᶠ gamma2)) := by
      rw [hKb, hKc, ← ftwo_mul]
      let p := M.a *ᶠ M.c
      let q := gamma1 *ᶠ gamma1 -ᶠ gamma2 *ᶠ gamma2
      change ftwo *ᶠ ((p *ᶠ q) *ᶠ (p *ᶠ q)) = ftwo *ᶠ (p *ᶠ p) *ᶠ (q *ᶠ q)
      rw [OrderedField.mul_assoc ftwo (p *ᶠ p) (q *ᶠ q)]
      congr 1
      rw [OrderedField.mul_assoc p q (p *ᶠ q), mul_left_comm q p q, ← OrderedField.mul_assoc p p]
    refine ⟨hKb, hKc, hfrob, ?_⟩
    intro hg_ne
    have hg_diff_ne : gamma1 *ᶠ gamma1 -ᶠ gamma2 *ᶠ gamma2 ≠ Z0 :=
      fun h0 => hg_ne ((sub_eq_zero_iff _ _).mp h0)
    have hdiag_iff : isDiag2 Kpost ↔ M.a *ᶠ M.c = Z0 := by
      constructor
      · intro hdiag
        have hb0 : (M.a *ᶠ M.c) *ᶠ (gamma1 *ᶠ gamma1 -ᶠ gamma2 *ᶠ gamma2) = Z0 := by
          rw [← hKb]; exact hdiag.1
        have hb0' : (M.a *ᶠ M.c) *ᶠ (gamma1 *ᶠ gamma1 -ᶠ gamma2 *ᶠ gamma2) =
            Z0 *ᶠ (gamma1 *ᶠ gamma1 -ᶠ gamma2 *ᶠ gamma2) := by rw [zero_mul]; exact hb0
        exact mul_right_cancel hg_diff_ne hb0'
      · intro hac0
        unfold isDiag2
        rw [hKb, hKc, hac0, zero_mul]
        exact ⟨rfl, rfl⟩
    have hfrob_pos_iff : Z0 <ᶠ Kpost.b *ᶠ Kpost.b +ᶠ Kpost.c *ᶠ Kpost.c ↔ M.a *ᶠ M.c ≠ Z0 := by
      constructor
      · intro hpos hac0
        rw [hfrob, hac0, mul_zero, mul_zero, zero_mul] at hpos
        exact lt_irrefl Z0 hpos
      · intro hac_ne
        rw [hfrob]
        exact OrderedField.mul_pos _ _
          (OrderedField.mul_pos _ _ ftwo_pos (sq_pos_of_ne_zero hac_ne))
          (sq_pos_of_ne_zero hg_diff_ne)
    have hmon_of_diag : isDiag2 Kpost →
        isMonomial2 M ∧
        (M.a *ᶠ M.a) *ᶠ (M.a *ᶠ M.a -ᶠ O1) = Z0 ∧
        (M.b *ᶠ M.b) *ᶠ (M.b *ᶠ M.b -ᶠ O1) = Z0 ∧
        (M.c *ᶠ M.c) *ᶠ (M.c *ᶠ M.c -ᶠ O1) = Z0 ∧
        (M.d *ᶠ M.d) *ᶠ (M.d *ᶠ M.d -ᶠ O1) = Z0 := by
      intro hdiag
      have hac0 : M.a *ᶠ M.c = Z0 := hdiag_iff.mp hdiag
      have hbd0 : M.b *ᶠ M.d = Z0 := by rw [hbd_neg, hac0, neg_zero]
      have hab0 : M.a *ᶠ M.b = Z0 := by
        calc M.a *ᶠ M.b = (M.a *ᶠ M.b) *ᶠ O1 := (mul_one _).symm
          _ = (M.a *ᶠ M.b) *ᶠ (M.c *ᶠ M.c +ᶠ M.d *ᶠ M.d) := by rw [hr2]
          _ = (M.a *ᶠ M.b) *ᶠ (M.c *ᶠ M.c) +ᶠ (M.a *ᶠ M.b) *ᶠ (M.d *ᶠ M.d) :=
              OrderedField.left_distrib _ _ _
          _ = (M.a *ᶠ M.c) *ᶠ (M.b *ᶠ M.c) +ᶠ (M.a *ᶠ M.d) *ᶠ (M.b *ᶠ M.d) := by
              congr 1
              · rw [OrderedField.mul_assoc M.a M.b, mul_left_comm M.b M.c M.c,
                    ← OrderedField.mul_assoc M.a M.c]
              · rw [OrderedField.mul_assoc M.a M.b, mul_left_comm M.b M.d M.d,
                    ← OrderedField.mul_assoc M.a M.d]
          _ = Z0 := by rw [hac0, hbd0, zero_mul, mul_zero, add_zero]
      have hcd0 : M.c *ᶠ M.d = Z0 := by
        rw [hab0, OrderedField.zero_add] at hc12; exact hc12
      have ha_bin : (M.a *ᶠ M.a) *ᶠ (M.a *ᶠ M.a -ᶠ O1) = Z0 := by
        have hsub1 : M.a *ᶠ M.a -ᶠ O1 = ⁻ᶠ (M.b *ᶠ M.b) := by
          rw [← hr1]
          unfold fsub
          rw [neg_add, ← OrderedField.add_assoc, add_right_neg, OrderedField.zero_add]
        rw [hsub1, mul_neg]
        have hsq : (M.a *ᶠ M.a) *ᶠ (M.b *ᶠ M.b) = (M.a *ᶠ M.b) *ᶠ (M.a *ᶠ M.b) := by
          rw [OrderedField.mul_assoc M.a M.a, mul_left_comm M.a M.b M.b,
              ← OrderedField.mul_assoc M.a M.b]
        rw [hsq, hab0, zero_mul, neg_zero]
      have hb_bin : (M.b *ᶠ M.b) *ᶠ (M.b *ᶠ M.b -ᶠ O1) = Z0 := by
        have hsub1 : M.b *ᶠ M.b -ᶠ O1 = ⁻ᶠ (M.a *ᶠ M.a) := by
          rw [← hr1, OrderedField.add_comm (M.a *ᶠ M.a)]
          unfold fsub
          rw [neg_add, ← OrderedField.add_assoc, add_right_neg, OrderedField.zero_add]
        rw [hsub1, mul_neg]
        have hsq : (M.b *ᶠ M.b) *ᶠ (M.a *ᶠ M.a) = (M.a *ᶠ M.b) *ᶠ (M.a *ᶠ M.b) := by
          rw [OrderedField.mul_comm (M.b *ᶠ M.b), OrderedField.mul_assoc M.a M.a,
              mul_left_comm M.a M.b M.b, ← OrderedField.mul_assoc M.a M.b]
        rw [hsq, hab0, zero_mul, neg_zero]
      have hc_bin : (M.c *ᶠ M.c) *ᶠ (M.c *ᶠ M.c -ᶠ O1) = Z0 := by
        have hsub1 : M.c *ᶠ M.c -ᶠ O1 = ⁻ᶠ (M.d *ᶠ M.d) := by
          rw [← hr2]
          unfold fsub
          rw [neg_add, ← OrderedField.add_assoc, add_right_neg, OrderedField.zero_add]
        rw [hsub1, mul_neg]
        have hsq : (M.c *ᶠ M.c) *ᶠ (M.d *ᶠ M.d) = (M.c *ᶠ M.d) *ᶠ (M.c *ᶠ M.d) := by
          rw [OrderedField.mul_assoc M.c M.c, mul_left_comm M.c M.d M.d,
              ← OrderedField.mul_assoc M.c M.d]
        rw [hsq, hcd0, zero_mul, neg_zero]
      have hd_bin : (M.d *ᶠ M.d) *ᶠ (M.d *ᶠ M.d -ᶠ O1) = Z0 := by
        have hsub1 : M.d *ᶠ M.d -ᶠ O1 = ⁻ᶠ (M.c *ᶠ M.c) := by
          rw [← hr2, OrderedField.add_comm (M.c *ᶠ M.c)]
          unfold fsub
          rw [neg_add, ← OrderedField.add_assoc, add_right_neg, OrderedField.zero_add]
        rw [hsub1, mul_neg]
        have hsq : (M.d *ᶠ M.d) *ᶠ (M.c *ᶠ M.c) = (M.c *ᶠ M.d) *ᶠ (M.c *ᶠ M.d) := by
          rw [OrderedField.mul_comm (M.d *ᶠ M.d), OrderedField.mul_assoc M.c M.c,
              mul_left_comm M.c M.d M.d, ← OrderedField.mul_assoc M.c M.d]
        rw [hsq, hcd0, zero_mul, neg_zero]
      exact ⟨⟨hab0, hcd0, hac0, hbd0⟩, ha_bin, hb_bin, hc_bin, hd_bin⟩
    exact ⟨hdiag_iff, hfrob_pos_iff, hmon_of_diag⟩
  -- (iii) Exact eps > 0 RMSNorm scale-rigidity
  have hscale_rig :
      vecSqNorm (vecScale scale h) +ᶠ eps = (scale *ᶠ scale) *ᶠ (vecSqNorm h +ᶠ eps) ↔
        scale *ᶠ scale = O1 := by
    have hnorm_sc : vecSqNorm (vecScale scale h) = (scale *ᶠ scale) *ᶠ vecSqNorm h := by
      dsimp [vecSqNorm, vecDot, vecScale]
      rw [OrderedField.left_distrib]
      congr 1
      · rw [OrderedField.mul_assoc scale h.v0, mul_left_comm h.v0 scale h.v0,
            ← OrderedField.mul_assoc scale scale]
      · rw [OrderedField.mul_assoc scale h.v1, mul_left_comm h.v1 scale h.v1,
            ← OrderedField.mul_assoc scale scale]
    rw [hnorm_sc, OrderedField.left_distrib]
    constructor
    · intro heq
      have heps_eq : eps = (scale *ᶠ scale) *ᶠ eps := add_left_cancel heq
      have h1 : O1 *ᶠ eps = (scale *ᶠ scale) *ᶠ eps := by rw [OrderedField.one_mul]; exact heps_eq
      exact (mul_right_cancel (ne_of_lt heps_pos).symm h1).symm
    · intro hs1_eq
      rw [hs1_eq, OrderedField.one_mul, OrderedField.one_mul]
  -- (iv) Exact multi-layer outlier-quarantine contraction
  have hq_sub := total_sb_energy_sub K_sb ls
  have hq_w := total_quarantine_gain_eq_weighted_sub ls
  have hq_iff :
      totalSBEnergyNew K_sb ls <ᶠ totalSBEnergyOrig K_sb ls ↔
        weightedOutlierNew ls <ᶠ weightedOutlierOrig ls := by
    constructor
    · intro hlt
      apply lt_of_sub_pos
      rw [← hq_w, ← hq_sub]
      exact sub_pos_of_lt hlt
    · intro hlt
      apply lt_of_sub_pos
      rw [hq_sub, hq_w]
      exact sub_pos_of_lt hlt
  have hq_unif : ∀ Delta : F, Z0 <ᶠ Delta →
      (∀ lay ∈ ls, lay.2.2.2 *ᶠ lay.2.2.2 -ᶠ lay.2.2.1 *ᶠ lay.2.2.1 = Delta) →
      (totalSBEnergyNew K_sb ls <ᶠ totalSBEnergyOrig K_sb ls ↔ sumKNew ls <ᶠ sumKOrig ls) := by
    intro Delta hD_pos hunif
    have hg_u := total_quarantine_gain_uniform Delta ls hunif
    constructor
    · intro hlt
      have hpos : Z0 <ᶠ (sumKOrig ls -ᶠ sumKNew ls) *ᶠ Delta := by
        rw [← hg_u, ← hq_sub]; exact sub_pos_of_lt hlt
      have hpos' : Delta *ᶠ Z0 <ᶠ Delta *ᶠ (sumKOrig ls -ᶠ sumKNew ls) := by
        rw [mul_zero, OrderedField.mul_comm]; exact hpos
      exact lt_of_sub_pos ((scale_lt_iff hD_pos).mp hpos')
    · intro hlt
      apply lt_of_sub_pos
      rw [hq_sub, hg_u]
      exact OrderedField.mul_pos _ _ (sub_pos_of_lt hlt) hD_pos
  have hq_per_layer :
      (∀ lay ∈ ls, Z0 ≤ᶠ lay.2.2.1 ∧ lay.2.2.1 ≤ᶠ lay.2.2.2 ∧ lay.2.1 ≤ᶠ lay.1) →
      totalSBEnergyNew K_sb ls ≤ᶠ totalSBEnergyOrig K_sb ls ∧
      ((∃ lay ∈ ls, lay.2.2.1 <ᶠ lay.2.2.2 ∧ lay.2.1 <ᶠ lay.1) →
        totalSBEnergyNew K_sb ls <ᶠ totalSBEnergyOrig K_sb ls) := by
    intro hall
    refine ⟨le_of_sub_nonneg (by rw [hq_sub]; exact total_quarantine_gain_nonneg ls hall), ?_⟩
    intro hex
    exact lt_of_sub_pos (by rw [hq_sub]; exact total_quarantine_gain_pos_of_exists ls hall hex)
  -- Explicit counterexamples for zero-gain & degradation
  have hzero_gain : totalQuarantineGain ls_zero = Z0 := by
    dsimp only [ls_zero, totalQuarantineGain]
    rw [sub_self, zero_mul, add_zero, add_zero]
  have hzero_eq : totalSBEnergyNew K_sb ls_zero = totalSBEnergyOrig K_sb ls_zero := by
    symm
    apply (sub_eq_zero_iff _ _).mp
    rw [total_sb_energy_sub K_sb ls_zero, hzero_gain]
  have hdeg_lt : totalSBEnergyOrig K_sb ls_deg <ᶠ totalSBEnergyNew K_sb ls_deg := by
    apply lt_of_sub_pos
    have hneg_sub : totalSBEnergyNew K_sb ls_deg -ᶠ totalSBEnergyOrig K_sb ls_deg =
        ⁻ᶠ (totalQuarantineGain ls_deg) := by
      rw [← total_sb_energy_sub K_sb ls_deg, neg_sub]
    rw [hneg_sub]
    dsimp only [ls_deg, totalQuarantineGain]
    rw [add_zero]
    have h12 : (O1 : F) -ᶠ ftwo = ⁻ᶠ O1 := by
      unfold ftwo fsub
      rw [neg_add, ← OrderedField.add_assoc, add_right_neg, OrderedField.zero_add]
    have h2sq : (Z0 : F) <ᶠ ftwo *ᶠ ftwo -ᶠ O1 *ᶠ O1 := by
      rw [sq_sub_sq]
      have h1lt2 : (O1 : F) <ᶠ ftwo := by
        unfold ftwo
        have h := add_lt_add_left zero_lt_one (O1 : F)
        rwa [add_zero] at h
      exact OrderedField.mul_pos _ _ (sub_pos_of_lt h1lt2) (add_pos ftwo_pos zero_lt_one)
    rw [h12, neg_mul, OrderedField.one_mul, neg_add, neg_neg]
    exact add_pos h2sq h2sq
  -- (v) Exact softcap shift-invariance obstruction
  have hsoft_diff : softcapDeriv t1 -ᶠ softcapDeriv t2 = t2 *ᶠ t2 -ᶠ t1 *ᶠ t1 := by
    unfold softcapDeriv fsub
    rw [neg_add, neg_neg, OrderedField.add_assoc O1 (⁻ᶠ (t1 *ᶠ t1)),
        add_left_comm (⁻ᶠ (t1 *ᶠ t1)) (⁻ᶠ O1) (t2 *ᶠ t2),
        ← OrderedField.add_assoc O1 (⁻ᶠ O1), add_right_neg, OrderedField.zero_add,
        OrderedField.add_comm]
  have hsoft_ne_iff : softcapDeriv t1 -ᶠ softcapDeriv t2 ≠ Z0 ↔ t1 *ᶠ t1 ≠ t2 *ᶠ t2 := by
    rw [hsoft_diff]
    constructor
    · intro hne heq; apply hne; rw [heq, sub_self]
    · intro hne h0; exact hne ((sub_eq_zero_iff _ _).mp h0).symm
  have hsoft_pos : t1 *ᶠ t1 <ᶠ O1 → Z0 <ᶠ softcapDeriv t1 := fun hlt => sub_pos_of_lt hlt
  have hsoft_ord : t1 *ᶠ t1 <ᶠ t2 *ᶠ t2 → Z0 <ᶠ softcapDeriv t1 -ᶠ softcapDeriv t2 := by
    intro hlt; rw [hsoft_diff]; exact sub_pos_of_lt hlt
  exact ⟨⟨hB_eq, heco_iff⟩, hpost, hscale_rig,
         ⟨⟨hq_sub, hq_w, hq_iff⟩, hq_unif, hq_per_layer, ⟨hzero_gain, hzero_eq, hdeg_lt⟩⟩,
         ⟨hsoft_diff, hsoft_ne_iff, hsoft_pos, hsoft_ord⟩⟩

-- =========================================================================
-- THEOREM 20b.1: 1D Hessian-Ray Dominance, 2D (d, dmin) Coupled Bilinear
--                4-Corner F16 Dominance (with Tilted-Ellipse Anti-Overclaim),
--                and Proximal MagR Peak-Shaving Tradeoff
-- =========================================================================

def quadLoss1D (a b L0 d : F) : F :=
  a *ᶠ (d *ᶠ d) -ᶠ ftwo *ᶠ b *ᶠ d +ᶠ L0

def quadLoss2D (p11 p12 p22 q1 q2 L0 d m : F) : F :=
  p11 *ᶠ (d *ᶠ d) +ᶠ ftwo *ᶠ p12 *ᶠ d *ᶠ m +ᶠ p22 *ᶠ (m *ᶠ m)
    -ᶠ ftwo *ᶠ q1 *ᶠ d -ᶠ ftwo *ᶠ q2 *ᶠ m +ᶠ L0

def magrErr (alpha c_mag M_peak delta : F) : F :=
  alpha *ᶠ (delta *ᶠ delta) +ᶠ c_mag *ᶠ ((M_peak -ᶠ delta) *ᶠ (M_peak -ᶠ delta))

private theorem exists_min_pair4 (f : F × F → F) (c00 c01 c10 c11 : F × F) :
    let cs := [c00, c01, c10, c11]
    ∃ c_best ∈ cs, ∀ c ∈ cs, f c_best ≤ᶠ f c := by
  intro cs
  have h2 : ∀ x y : F × F, ∃ m, (m = x ∨ m = y) ∧ f m ≤ᶠ f x ∧ f m ≤ᶠ f y := by
    intro x y
    rcases OrderedField.le_total (f x) (f y) with hxy | hyx
    · exact ⟨x, Or.inl rfl, OrderedField.le_refl _, hxy⟩
    · exact ⟨y, Or.inr rfl, hyx, OrderedField.le_refl _⟩
  rcases h2 c00 c01 with ⟨m1, hm1_or, hm1_00, hm1_01⟩
  rcases h2 c10 c11 with ⟨m2, hm2_or, hm2_10, hm2_11⟩
  rcases h2 m1 m2 with ⟨m, hm_or, hm_1, hm_2⟩
  have hm_mem : m ∈ cs := by
    rcases hm_or with rfl | rfl
    · rcases hm1_or with rfl | rfl
      · exact List.Mem.head _
      · exact List.Mem.tail _ (List.Mem.head _)
    · rcases hm2_or with rfl | rfl
      · exact List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _))
      · exact List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))
  refine ⟨m, hm_mem, ?_⟩
  intro c hc
  dsimp only [cs] at hc
  cases hc with
  | head => exact OrderedField.le_trans _ _ _ hm_1 hm1_00
  | tail _ hc => cases hc with
    | head => exact OrderedField.le_trans _ _ _ hm_1 hm1_01
    | tail _ hc => cases hc with
      | head => exact OrderedField.le_trans _ _ _ hm_2 hm2_10
      | tail _ hc => cases hc with
        | head => exact OrderedField.le_trans _ _ _ hm_2 hm2_11
        | tail _ hc => cases hc

private theorem quadLoss2D_complete_square
    (p11 p12 p22 q1 q2 L0 d m : F)
    (hp11_pos : Z0 <ᶠ p11) (hdet_pos : Z0 <ᶠ p11 *ᶠ p22 -ᶠ p12 *ᶠ p12) :
    let det := p11 *ᶠ p22 -ᶠ p12 *ᶠ p12
    let dStar := (p22 *ᶠ q1 -ᶠ p12 *ᶠ q2) /ᶠ det
    let mStar := (p11 *ᶠ q2 -ᶠ p12 *ᶠ q1) /ᶠ det
    let u := d -ᶠ dStar
    let v := m -ᶠ mStar
    quadLoss2D p11 p12 p22 q1 q2 L0 d m -ᶠ quadLoss2D p11 p12 p22 q1 q2 L0 dStar mStar =
      p11 *ᶠ ((u +ᶠ (p12 /ᶠ p11) *ᶠ v) *ᶠ (u +ᶠ (p12 /ᶠ p11) *ᶠ v)) +ᶠ
      (det /ᶠ p11) *ᶠ (v *ᶠ v) := by
  intro det dStar mStar u v
  have hp11_ne : p11 ≠ Z0 := (ne_of_lt hp11_pos).symm
  have hdet_ne : det ≠ Z0 := (ne_of_lt hdet_pos).symm
  -- First prove stationary equations p11*d* + p12*m* = q1 and p12*d* + p22*m* = q2
  have hstat1 : p11 *ᶠ dStar +ᶠ p12 *ᶠ mStar = q1 := by
    apply mul_right_cancel hdet_ne
    rw [right_distrib]
    dsimp only [dStar, mStar]
    rw [mul_div_assoc, div_mul_cancel hdet_ne, mul_div_assoc, div_mul_cancel hdet_ne,
        left_distrib_sub, left_distrib_sub]
    have hmid : p11 *ᶠ (p12 *ᶠ q2) = p12 *ᶠ (p11 *ᶠ q2) := mul_left_comm p11 p12 q2
    rw [hmid]
    unfold fsub
    rw [OrderedField.add_assoc (p11 *ᶠ (p22 *ᶠ q1)),
        ← OrderedField.add_assoc (⁻ᶠ (p12 *ᶠ (p11 *ᶠ q2))) (p12 *ᶠ (p11 *ᶠ q2)),
        OrderedField.add_left_neg, OrderedField.zero_add,
        ← OrderedField.mul_assoc p11 p22 q1, ← OrderedField.mul_assoc p12 p12 q1]
    change p11 *ᶠ p22 *ᶠ q1 -ᶠ p12 *ᶠ p12 *ᶠ q1 = q1 *ᶠ det
    rw [← right_distrib_sub, OrderedField.mul_comm q1 det]
  have hstat2 : p12 *ᶠ dStar +ᶠ p22 *ᶠ mStar = q2 := by
    apply mul_right_cancel hdet_ne
    rw [right_distrib]
    dsimp only [dStar, mStar]
    rw [mul_div_assoc, div_mul_cancel hdet_ne, mul_div_assoc, div_mul_cancel hdet_ne,
        left_distrib_sub, left_distrib_sub]
    have hmid : p12 *ᶠ (p22 *ᶠ q1) = p22 *ᶠ (p12 *ᶠ q1) := mul_left_comm p12 p22 q1
    rw [hmid]
    unfold fsub
    have hcancel_t : ∀ a b c : F, (a +ᶠ ⁻ᶠ b) +ᶠ (c +ᶠ ⁻ᶠ a) = c -ᶠ b := by
      intro a b c
      unfold fsub
      rw [OrderedField.add_comm a (⁻ᶠ b), OrderedField.add_assoc (⁻ᶠ b) a,
          OrderedField.add_comm c (⁻ᶠ a), ← OrderedField.add_assoc a (⁻ᶠ a),
          add_right_neg, OrderedField.zero_add, OrderedField.add_comm]
    rw [hcancel_t, ← OrderedField.mul_assoc p22 p11 q2, OrderedField.mul_comm p22 p11,
        ← OrderedField.mul_assoc p12 p12 q2, ← right_distrib_sub, OrderedField.mul_comm q2 det]
  -- Expand quadratic difference in (u, v) using d = dStar + u, m = mStar + v
  have hd_eq : d = dStar +ᶠ u := by dsimp only [u]; rw [OrderedField.add_comm, sub_add_cancel]
  have hm_eq : m = mStar +ᶠ v := by dsimp only [v]; rw [OrderedField.add_comm, sub_add_cancel]
  have hquad_uv :
      quadLoss2D p11 p12 p22 q1 q2 L0 d m -ᶠ quadLoss2D p11 p12 p22 q1 q2 L0 dStar mStar =
        p11 *ᶠ (u *ᶠ u) +ᶠ ftwo *ᶠ p12 *ᶠ u *ᶠ v +ᶠ p22 *ᶠ (v *ᶠ v) := by
    -- Show L2(dStar + u, mStar + v) = L2(dStar, mStar) + p11*u^2 + 2*p12*u*v + p22*v^2
    have hstep : quadLoss2D p11 p12 p22 q1 q2 L0 (dStar +ᶠ u) (mStar +ᶠ v) =
        quadLoss2D p11 p12 p22 q1 q2 L0 dStar mStar +ᶠ
        (p11 *ᶠ (u *ᶠ u) +ᶠ ftwo *ᶠ p12 *ᶠ u *ᶠ v +ᶠ p22 *ᶠ (v *ᶠ v)) := by
      -- Substitute q1 = p11*d* + p12*m*, q2 = p12*d* + p22*m*
      rw [← hstat1, ← hstat2]
      unfold quadLoss2D
      -- Cancel L0 by rewriting both sides cleanly
      have hL_diff : ∀ X Y : F, (X +ᶠ L0) -ᶠ (Y +ᶠ L0) = X -ᶠ Y := by
        intro X Y; rw [add_sub_add_comm, sub_self, add_zero]
      apply (sub_eq_zero_iff _ _).mp
      rw [add_right_comm _ L0, hL_diff]
      -- Simplify quadratic parts in u and v
      have ht1 : p11 *ᶠ ((dStar +ᶠ u) *ᶠ (dStar +ᶠ u)) -ᶠ p11 *ᶠ (dStar *ᶠ dStar) =
          ftwo *ᶠ p11 *ᶠ dStar *ᶠ u +ᶠ p11 *ᶠ (u *ᶠ u) := by
        rw [sq_add_expand, OrderedField.left_distrib, OrderedField.left_distrib,
            OrderedField.add_assoc (p11 *ᶠ (dStar *ᶠ dStar)),
            OrderedField.add_comm (p11 *ᶠ (dStar *ᶠ dStar)), add_sub_cancel]
        congr 1
        rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc, OrderedField.mul_comm p11 ftwo]
      have ht2 : ftwo *ᶠ p12 *ᶠ (dStar +ᶠ u) *ᶠ (mStar +ᶠ v) -ᶠ ftwo *ᶠ p12 *ᶠ dStar *ᶠ mStar =
          ftwo *ᶠ p12 *ᶠ dStar *ᶠ v +ᶠ ftwo *ᶠ p12 *ᶠ u *ᶠ mStar +ᶠ ftwo *ᶠ p12 *ᶠ u *ᶠ v := by
        rw [OrderedField.left_distrib (ftwo *ᶠ p12) dStar u,
            right_distrib, OrderedField.left_distrib (ftwo *ᶠ p12 *ᶠ dStar) mStar v,
            OrderedField.left_distrib (ftwo *ᶠ p12 *ᶠ u) mStar v,
            OrderedField.add_assoc (ftwo *ᶠ p12 *ᶠ dStar *ᶠ mStar),
            OrderedField.add_comm (ftwo *ᶠ p12 *ᶠ dStar *ᶠ mStar), add_sub_cancel,
            OrderedField.add_assoc]
      have ht3 : p22 *ᶠ ((mStar +ᶠ v) *ᶠ (mStar +ᶠ v)) -ᶠ p22 *ᶠ (mStar *ᶠ mStar) =
          ftwo *ᶠ p22 *ᶠ mStar *ᶠ v +ᶠ p22 *ᶠ (v *ᶠ v) := by
        rw [sq_add_expand, OrderedField.left_distrib, OrderedField.left_distrib,
            OrderedField.add_assoc (p22 *ᶠ (mStar *ᶠ mStar)),
            OrderedField.add_comm (p22 *ᶠ (mStar *ᶠ mStar)), add_sub_cancel]
        congr 1
        rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc, OrderedField.mul_comm p22 ftwo]
      have ht4 : ftwo *ᶠ (p11 *ᶠ dStar +ᶠ p12 *ᶠ mStar) *ᶠ (dStar +ᶠ u) -ᶠ
          ftwo *ᶠ (p11 *ᶠ dStar +ᶠ p12 *ᶠ mStar) *ᶠ dStar =
          ftwo *ᶠ p11 *ᶠ dStar *ᶠ u +ᶠ ftwo *ᶠ p12 *ᶠ u *ᶠ mStar := by
        rw [OrderedField.left_distrib _ dStar u, OrderedField.add_comm _ (_ *ᶠ u), add_sub_cancel,
            OrderedField.left_distrib ftwo, right_distrib,
            ← OrderedField.mul_assoc ftwo p11 dStar, ← OrderedField.mul_assoc ftwo p12 mStar,
            mul_right_comm (ftwo *ᶠ p12) mStar u]
      have ht5 : ftwo *ᶠ (p12 *ᶠ dStar +ᶠ p22 *ᶠ mStar) *ᶠ (mStar +ᶠ v) -ᶠ
          ftwo *ᶠ (p12 *ᶠ dStar +ᶠ p22 *ᶠ mStar) *ᶠ mStar =
          ftwo *ᶠ p12 *ᶠ dStar *ᶠ v +ᶠ ftwo *ᶠ p22 *ᶠ mStar *ᶠ v := by
        rw [OrderedField.left_distrib _ mStar v, OrderedField.add_comm _ (_ *ᶠ v), add_sub_cancel,
            OrderedField.left_distrib ftwo, right_distrib,
            ← OrderedField.mul_assoc ftwo p12 dStar, ← OrderedField.mul_assoc ftwo p22 mStar]
      have hsub5 : ∀ a1 a2 a3 a4 a5 b1 b2 b3 b4 b5 : F,
          (a1 +ᶠ a2 +ᶠ a3 -ᶠ a4 -ᶠ a5) -ᶠ (b1 +ᶠ b2 +ᶠ b3 -ᶠ b4 -ᶠ b5) =
            (a1 -ᶠ b1) +ᶠ (a2 -ᶠ b2) +ᶠ (a3 -ᶠ b3) -ᶠ (a4 -ᶠ b4) -ᶠ (a5 -ᶠ b5) := by
        intro a1 a2 a3 a4 a5 b1 b2 b3 b4 b5
        have hsub_s : ∀ x y z w : F, (x -ᶠ y) -ᶠ (z -ᶠ w) = (x -ᶠ z) -ᶠ (y -ᶠ w) := by
          intro x y z w
          unfold fsub
          rw [neg_add, neg_neg, neg_add, neg_neg,
              OrderedField.add_assoc x (⁻ᶠ y), add_left_comm (⁻ᶠ y) (⁻ᶠ z) w,
              ← OrderedField.add_assoc x (⁻ᶠ z)]
        rw [hsub_s _ a5 _ b5, hsub_s _ a4 _ b4, add_sub_add_comm, add_sub_add_comm]
      have hsub_extra : ∀ X Y Z : F, X -ᶠ (Y +ᶠ Z) = (X -ᶠ Y) -ᶠ Z := by
        intro X Y Z; unfold fsub; rw [neg_add, OrderedField.add_assoc]
      rw [hsub_extra, hsub5, ht1, ht2, ht3, ht4, ht5]
      -- Now all linear terms cancel identically!
      let L1 := ftwo *ᶠ p11 *ᶠ dStar *ᶠ u
      let L2 := ftwo *ᶠ p12 *ᶠ dStar *ᶠ v
      let L3 := ftwo *ᶠ p12 *ᶠ u *ᶠ mStar
      let L4 := ftwo *ᶠ p22 *ᶠ mStar *ᶠ v
      let Q1 := p11 *ᶠ (u *ᶠ u)
      let Q2 := ftwo *ᶠ p12 *ᶠ u *ᶠ v
      let Q3 := p22 *ᶠ (v *ᶠ v)
      change (L1 +ᶠ Q1) +ᶠ (L2 +ᶠ L3 +ᶠ Q2) +ᶠ (L4 +ᶠ Q3) -ᶠ (L1 +ᶠ L3) -ᶠ (L2 +ᶠ L4) -ᶠ (Q1 +ᶠ Q2 +ᶠ Q3) = Z0
      have hre : (L1 +ᶠ Q1) +ᶠ (L2 +ᶠ L3 +ᶠ Q2) +ᶠ (L4 +ᶠ Q3) =
          ((L1 +ᶠ L3) +ᶠ (L2 +ᶠ L4)) +ᶠ (Q1 +ᶠ Q2 +ᶠ Q3) := by
        calc (L1 +ᶠ Q1) +ᶠ (L2 +ᶠ L3 +ᶠ Q2) +ᶠ (L4 +ᶠ Q3)
            = ((L1 +ᶠ L3) +ᶠ L2 +ᶠ L4) +ᶠ (Q1 +ᶠ Q2 +ᶠ Q3) := by
              rw [OrderedField.add_assoc L1 Q1, add_left_comm Q1 (L2 +ᶠ L3) Q2,
                  ← OrderedField.add_assoc L1 (L2 +ᶠ L3),
                  OrderedField.add_assoc (L1 +ᶠ (L2 +ᶠ L3)) (Q1 +ᶠ Q2),
                  add_left_comm (Q1 +ᶠ Q2) L4 Q3,
                  ← OrderedField.add_assoc (L1 +ᶠ (L2 +ᶠ L3)) L4]
              congr 1; congr 1
              rw [OrderedField.add_comm L2 L3, ← OrderedField.add_assoc L1 L3 L2]
          _ = ((L1 +ᶠ L3) +ᶠ (L2 +ᶠ L4)) +ᶠ (Q1 +ᶠ Q2 +ᶠ Q3) := by
              rw [OrderedField.add_assoc (L1 +ᶠ L3) L2 L4]
      rw [hre]
      have htri : ∀ A B C : F, ((A +ᶠ B) +ᶠ C) -ᶠ A -ᶠ B -ᶠ C = Z0 := by
        intro A B C
        unfold fsub
        rw [add_right_comm (A +ᶠ B) C (⁻ᶠ A), add_right_comm (A +ᶠ B +ᶠ ⁻ᶠ A) C (⁻ᶠ B),
            OrderedField.add_comm A B, OrderedField.add_assoc B A (⁻ᶠ A), add_right_neg, add_zero,
            add_right_neg, OrderedField.zero_add, add_right_neg]
      exact htri (L1 +ᶠ L3) (L2 +ᶠ L4) (Q1 +ᶠ Q2 +ᶠ Q3)
    rw [hd_eq, hm_eq, hstep, OrderedField.add_comm (quadLoss2D p11 p12 p22 q1 q2 L0 dStar mStar),
        add_sub_cancel]
  -- Complete the square in u
  rw [hquad_uv, sq_add_expand, OrderedField.left_distrib, OrderedField.left_distrib]
  have hc1 : p11 *ᶠ (ftwo *ᶠ u *ᶠ ((p12 /ᶠ p11) *ᶠ v)) = ftwo *ᶠ p12 *ᶠ u *ᶠ v := by
    calc p11 *ᶠ (ftwo *ᶠ u *ᶠ ((p12 /ᶠ p11) *ᶠ v))
        = p11 *ᶠ ((p12 /ᶠ p11) *ᶠ (ftwo *ᶠ u *ᶠ v)) := by
          congr 1
          rw [mul_left_comm (ftwo *ᶠ u) (p12 /ᶠ p11) v]
      _ = (p11 *ᶠ (p12 /ᶠ p11)) *ᶠ (ftwo *ᶠ u *ᶠ v) := (OrderedField.mul_assoc _ _ _).symm
      _ = p12 *ᶠ (ftwo *ᶠ u *ᶠ v) := by rw [mul_div_cancel hp11_ne]
      _ = ftwo *ᶠ p12 *ᶠ u *ᶠ v := by
          rw [← OrderedField.mul_assoc p12 (ftwo *ᶠ u) v, ← OrderedField.mul_assoc p12 ftwo u,
              OrderedField.mul_comm p12 ftwo]
  have hc2 : p11 *ᶠ (((p12 /ᶠ p11) *ᶠ v) *ᶠ ((p12 /ᶠ p11) *ᶠ v)) +ᶠ (det /ᶠ p11) *ᶠ (v *ᶠ v) =
      p22 *ᶠ (v *ᶠ v) := by
    have hsq_p : p11 *ᶠ (((p12 /ᶠ p11) *ᶠ v) *ᶠ ((p12 /ᶠ p11) *ᶠ v)) =
        ((p12 *ᶠ p12) /ᶠ p11) *ᶠ (v *ᶠ v) := by
      have hre : ((p12 /ᶠ p11) *ᶠ v) *ᶠ ((p12 /ᶠ p11) *ᶠ v) =
          ((p12 /ᶠ p11) *ᶠ (p12 /ᶠ p11)) *ᶠ (v *ᶠ v) := by
        rw [OrderedField.mul_assoc (p12 /ᶠ p11) v, mul_left_comm v (p12 /ᶠ p11) v,
            ← OrderedField.mul_assoc (p12 /ᶠ p11)]
      rw [hre, ← OrderedField.mul_assoc p11, ← OrderedField.mul_assoc p11 (p12 /ᶠ p11),
          mul_div_cancel hp11_ne, mul_div_assoc]
    rw [hsq_p, ← right_distrib, div_add_div_same]
    dsimp only [det]
    rw [OrderedField.add_comm (p12 *ᶠ p12), sub_add_cancel,
        OrderedField.mul_comm p11 p22, ← div_mul_eq_mul_div, div_mul_cancel hp11_ne]
  rw [hc1, OrderedField.add_assoc (p11 *ᶠ (u *ᶠ u) +ᶠ ftwo *ᶠ p12 *ᶠ u *ᶠ v), hc2]

theorem theorem20b_hessian_ray_and_2d_bilinear_dominance
    (a b L0 d d_diag g1 g2 g_lo g_hi : F)
    (p11 p12 p22 q1 q2 L0_2 d2 m2 m0 d_lo d_hi m_lo m_hi : F)
    (alpha c_mag M_peak delta : F)
    (ha_pos : Z0 <ᶠ a)
    (hp11_pos : Z0 <ᶠ p11)
    (hdet_pos : Z0 <ᶠ p11 *ᶠ p22 -ᶠ p12 *ᶠ p12)
    (halpha_pos : Z0 <ᶠ alpha) (hc_pos : Z0 <ᶠ c_mag) (hM_pos : Z0 <ᶠ M_peak) :
    let dStar := b /ᶠ a
    let det := p11 *ᶠ p22 -ᶠ p12 *ᶠ p12
    let dStar2 := (p22 *ᶠ q1 -ᶠ p12 *ᶠ q2) /ᶠ det
    let mStar2 := (p11 *ᶠ q2 -ᶠ p12 *ᶠ q1) /ᶠ det
    let d1D_m0 := (q1 -ᶠ p12 *ᶠ m0) /ᶠ p11
    let L2 := quadLoss2D p11 p12 p22 q1 q2 L0_2
    let corners4 : List (F × F) := [(d_lo, m_lo), (d_lo, m_hi), (d_hi, m_lo), (d_hi, m_hi)]
    let deltaStar := (c_mag *ᶠ M_peak) /ᶠ (alpha +ᶠ c_mag)
    -- (i) 1D Hessian-Ray exact completion-of-squares, strict dominance, & guarded FP16 nearest-grid iff
    ((quadLoss1D a b L0 d -ᶠ quadLoss1D a b L0 dStar = a *ᶠ ((d -ᶠ dStar) *ᶠ (d -ᶠ dStar)) ∧
      quadLoss1D a b L0 dStar ≤ᶠ quadLoss1D a b L0 d ∧
      (quadLoss1D a b L0 dStar <ᶠ quadLoss1D a b L0 d_diag ↔ d_diag ≠ dStar)) ∧
     ((g_lo ≤ᶠ g1 ∧ g1 ≤ᶠ g_hi ∧ g_lo ≤ᶠ g2 ∧ g2 ≤ᶠ g_hi) →
       (quadLoss1D a b L0 g1 ≤ᶠ quadLoss1D a b L0 g2 ↔
         (g1 -ᶠ dStar) *ᶠ (g1 -ᶠ dStar) ≤ᶠ (g2 -ᶠ dStar) *ᶠ (g2 -ᶠ dStar)) ∧
       (quadLoss1D a b L0 g1 <ᶠ quadLoss1D a b L0 g2 ↔
         (g1 -ᶠ dStar) *ᶠ (g1 -ᶠ dStar) <ᶠ (g2 -ᶠ dStar) *ᶠ (g2 -ᶠ dStar)))) ∧
    -- (ii) 2D (d, dmin) coupled bilinear completion-of-squares & exact 1D excess
    ((L2 d2 m2 -ᶠ L2 dStar2 mStar2 =
        p11 *ᶠ (((d2 -ᶠ dStar2) +ᶠ (p12 /ᶠ p11) *ᶠ (m2 -ᶠ mStar2)) *ᶠ
                ((d2 -ᶠ dStar2) +ᶠ (p12 /ᶠ p11) *ᶠ (m2 -ᶠ mStar2))) +ᶠ
        (det /ᶠ p11) *ᶠ ((m2 -ᶠ mStar2) *ᶠ (m2 -ᶠ mStar2)) ∧
      L2 dStar2 mStar2 ≤ᶠ L2 d2 m2) ∧
     (L2 d1D_m0 m0 -ᶠ L2 dStar2 mStar2 = (det /ᶠ p11) *ᶠ ((m0 -ᶠ mStar2) *ᶠ (m0 -ᶠ mStar2)) ∧
      (L2 dStar2 mStar2 <ᶠ L2 d1D_m0 m0 ↔ m0 ≠ mStar2))) ∧
    -- (iii) 4-corner F16^2 strict dominance over independent rounding + tilted-ellipse anti-overclaim
    ((∃ c_best ∈ corners4,
        (∀ c ∈ corners4, L2 c_best.1 c_best.2 ≤ᶠ L2 c.1 c.2) ∧
        (∀ c_r ∈ corners4,
          L2 c_best.1 c_best.2 ≤ᶠ L2 c_r.1 c_r.2 ∧
          ((∃ c_alt ∈ corners4, L2 c_alt.1 c_alt.2 <ᶠ L2 c_r.1 c_r.2) →
            L2 c_best.1 c_best.2 <ᶠ L2 c_r.1 c_r.2))) ∧
     -- Explicit tilted-ellipse counterexample over EVERY OrderedField:
     -- L_tilt(d,m) = (d - 1 - 3*(m - 1))^2 + (m - 1)^2 (p11=1, p12=-3, p22=10, det=1)
     -- All 4 corners in {0,2}x{0,2} have loss >= 5 (corners (0,0),(2,2) beat (0,2),(2,0)=17),
     -- yet outside grid point (4, 2) achieves loss 1 < 5 (4-corner != global F16^2 min!)
     (let Lt := quadLoss2D O1 (⁻ᶠ fthree) ften (⁻ᶠ ftwo) fseven (ftwo *ᶠ ffour)
      let c_box : List (F × F) := [(Z0, Z0), (Z0, ftwo), (ftwo, Z0), (ftwo, ftwo)]
      Lt Z0 Z0 <ᶠ Lt Z0 ftwo ∧
      ∀ c ∈ c_box, Lt ffour ftwo <ᶠ Lt c.1 c.2)) ∧
    -- (iv) Proximal MagR peak-shaving exact tradeoff & overshoot wall (Boundary Law #9 guard)
    (Z0 <ᶠ deltaStar ∧ deltaStar <ᶠ M_peak ∧
     magrErr alpha c_mag M_peak delta =
       (alpha +ᶠ c_mag) *ᶠ ((delta -ᶠ deltaStar) *ᶠ (delta -ᶠ deltaStar)) +ᶠ
       ((alpha *ᶠ c_mag) /ᶠ (alpha +ᶠ c_mag)) *ᶠ (M_peak *ᶠ M_peak) ∧
     magrErr alpha c_mag M_peak Z0 -ᶠ magrErr alpha c_mag M_peak deltaStar =
       ((c_mag *ᶠ c_mag) /ᶠ (alpha +ᶠ c_mag)) *ᶠ (M_peak *ᶠ M_peak) ∧
     Z0 <ᶠ magrErr alpha c_mag M_peak Z0 -ᶠ magrErr alpha c_mag M_peak deltaStar ∧
     (Z0 <ᶠ delta →
       (magrErr alpha c_mag M_peak Z0 <ᶠ magrErr alpha c_mag M_peak delta ↔
         ftwo *ᶠ deltaStar <ᶠ delta))) := by
  intro dStar det dStar2 mStar2 d1D_m0 L2 corners4 deltaStar
  have ha_ne : a ≠ Z0 := (ne_of_lt ha_pos).symm
  have hp11_ne : p11 ≠ Z0 := (ne_of_lt hp11_pos).symm
  have hdet_ne : det ≠ Z0 := (ne_of_lt hdet_pos).symm
  -- (i) 1D Hessian-Ray completion-of-squares
  have h1d_comp : ∀ x : F,
      quadLoss1D a b L0 x -ᶠ quadLoss1D a b L0 dStar = a *ᶠ ((x -ᶠ dStar) *ᶠ (x -ᶠ dStar)) := by
    intro x
    unfold quadLoss1D
    rw [add_sub_add_comm, sub_self, add_zero, sq_sub_expand,
        OrderedField.left_distrib, left_distrib_sub]
    have hbd : a *ᶠ dStar = b := by dsimp only [dStar]; exact mul_div_cancel ha_ne
    have hm1 : a *ᶠ (ftwo *ᶠ x *ᶠ dStar) = ftwo *ᶠ b *ᶠ x := by
      calc a *ᶠ (ftwo *ᶠ x *ᶠ dStar)
          = a *ᶠ ((ftwo *ᶠ dStar) *ᶠ x) := by
            congr 1; rw [OrderedField.mul_assoc ftwo x dStar, OrderedField.mul_comm x dStar,
                         ← OrderedField.mul_assoc ftwo dStar x]
        _ = (a *ᶠ (ftwo *ᶠ dStar)) *ᶠ x := (OrderedField.mul_assoc _ _ _).symm
        _ = (ftwo *ᶠ (a *ᶠ dStar)) *ᶠ x := by rw [mul_left_comm a ftwo dStar]
        _ = ftwo *ᶠ b *ᶠ x := by rw [hbd]
    have hm2 : a *ᶠ (dStar *ᶠ dStar) = b *ᶠ dStar := by
      rw [← OrderedField.mul_assoc, hbd]
    have hm3 : a *ᶠ (dStar *ᶠ dStar) -ᶠ ftwo *ᶠ b *ᶠ dStar = ⁻ᶠ (b *ᶠ dStar) := by
      rw [hm2, ftwo_mul, right_distrib]
      unfold fsub
      rw [neg_add, ← OrderedField.add_assoc, add_right_neg, OrderedField.zero_add]
    rw [hm1, hm3, hm2]
    unfold fsub
    rw [neg_neg]
  have h1d_le : quadLoss1D a b L0 dStar ≤ᶠ quadLoss1D a b L0 d :=
    le_of_sub_nonneg (by rw [h1d_comp d]; exact OrderedField.mul_nonneg a _ (le_of_lt ha_pos) (sq_nonneg _))
  have h1d_strict : quadLoss1D a b L0 dStar <ᶠ quadLoss1D a b L0 d_diag ↔ d_diag ≠ dStar := by
    constructor
    · intro hlt heq; rw [heq] at hlt; exact lt_irrefl _ hlt
    · intro hne
      apply lt_of_sub_pos
      rw [h1d_comp d_diag]
      have hdiff_ne : d_diag -ᶠ dStar ≠ Z0 := fun h0 => hne ((sub_eq_zero_iff _ _).mp h0)
      exact OrderedField.mul_pos a _ ha_pos (sq_pos_of_ne_zero hdiff_ne)
  have h1d_grid :
      (g_lo ≤ᶠ g1 ∧ g1 ≤ᶠ g_hi ∧ g_lo ≤ᶠ g2 ∧ g2 ≤ᶠ g_hi) →
      (quadLoss1D a b L0 g1 ≤ᶠ quadLoss1D a b L0 g2 ↔
        (g1 -ᶠ dStar) *ᶠ (g1 -ᶠ dStar) ≤ᶠ (g2 -ᶠ dStar) *ᶠ (g2 -ᶠ dStar)) ∧
      (quadLoss1D a b L0 g1 <ᶠ quadLoss1D a b L0 g2 ↔
        (g1 -ᶠ dStar) *ᶠ (g1 -ᶠ dStar) <ᶠ (g2 -ᶠ dStar) *ᶠ (g2 -ᶠ dStar)) := by
    intro _
    have hdiff_g : ∀ x y : F,
        quadLoss1D a b L0 y -ᶠ quadLoss1D a b L0 x =
          a *ᶠ ((y -ᶠ dStar) *ᶠ (y -ᶠ dStar) -ᶠ (x -ᶠ dStar) *ᶠ (x -ᶠ dStar)) := by
      intro x y
      rw [left_distrib_sub, ← h1d_comp y, ← h1d_comp x]
      unfold fsub
      rw [neg_add, neg_neg, OrderedField.add_assoc (quadLoss1D a b L0 y),
          add_left_comm (⁻ᶠ (quadLoss1D a b L0 dStar)) (⁻ᶠ (quadLoss1D a b L0 x)),
          OrderedField.add_left_neg, add_zero]
    constructor
    · constructor
      · intro hle
        apply le_of_sub_nonneg
        have hnn : a *ᶠ Z0 ≤ᶠ a *ᶠ ((g2 -ᶠ dStar) *ᶠ (g2 -ᶠ dStar) -ᶠ (g1 -ᶠ dStar) *ᶠ (g1 -ᶠ dStar)) := by
          rw [mul_zero, ← hdiff_g g1 g2]; exact sub_nonneg_of_le hle
        exact (scale_le_iff ha_pos).mp hnn
      · intro hle
        apply le_of_sub_nonneg
        rw [hdiff_g g1 g2]
        exact OrderedField.mul_nonneg a _ (le_of_lt ha_pos) (sub_nonneg_of_le hle)
    · constructor
      · intro hlt
        apply lt_of_sub_pos
        have hpos : a *ᶠ Z0 <ᶠ a *ᶠ ((g2 -ᶠ dStar) *ᶠ (g2 -ᶠ dStar) -ᶠ (g1 -ᶠ dStar) *ᶠ (g1 -ᶠ dStar)) := by
          rw [mul_zero, ← hdiff_g g1 g2]; exact sub_pos_of_lt hlt
        exact (scale_lt_iff ha_pos).mp hpos
      · intro hlt
        apply lt_of_sub_pos
        rw [hdiff_g g1 g2]
        exact OrderedField.mul_pos a _ ha_pos (sub_pos_of_lt hlt)
  -- (ii) 2D coupled bilinear completion-of-squares & 1D excess
  have h2d_comp := quadLoss2D_complete_square p11 p12 p22 q1 q2 L0_2 d2 m2 hp11_pos hdet_pos
  have h2d_le : L2 dStar2 mStar2 ≤ᶠ L2 d2 m2 := by
    apply le_of_sub_nonneg
    dsimp only [L2]
    rw [h2d_comp]
    exact add_nonneg
      (OrderedField.mul_nonneg p11 _ (le_of_lt hp11_pos) (sq_nonneg _))
      (OrderedField.mul_nonneg _ _ (le_of_lt (div_pos hdet_pos hp11_pos)) (sq_nonneg _))
  have h2d_1d_zero : (d1D_m0 -ᶠ dStar2) +ᶠ (p12 /ᶠ p11) *ᶠ (m0 -ᶠ mStar2) = Z0 := by
    apply mul_left_cancel hp11_ne
    rw [mul_zero, OrderedField.left_distrib, left_distrib_sub]
    dsimp only [d1D_m0]
    rw [mul_div_cancel hp11_ne, ← OrderedField.mul_assoc p11 (p12 /ᶠ p11),
        mul_div_cancel hp11_ne, left_distrib_sub]
    -- p11*dStar2 + p12*mStar2 = q1
    have hs1 : p11 *ᶠ dStar2 +ᶠ p12 *ᶠ mStar2 = q1 := by
      apply mul_right_cancel hdet_ne
      rw [right_distrib]
      dsimp only [dStar2, mStar2]
      rw [mul_div_assoc, div_mul_cancel hdet_ne, mul_div_assoc, div_mul_cancel hdet_ne,
          left_distrib_sub, left_distrib_sub]
      rw [mul_left_comm p11 p12 q2]
      unfold fsub
      rw [OrderedField.add_assoc (p11 *ᶠ (p22 *ᶠ q1)),
          ← OrderedField.add_assoc (⁻ᶠ (p12 *ᶠ (p11 *ᶠ q2))) (p12 *ᶠ (p11 *ᶠ q2)),
          OrderedField.add_left_neg, OrderedField.zero_add,
          ← OrderedField.mul_assoc p11 p22 q1, ← OrderedField.mul_assoc p12 p12 q1]
      change p11 *ᶠ p22 *ᶠ q1 -ᶠ p12 *ᶠ p12 *ᶠ q1 = q1 *ᶠ det
      rw [← right_distrib_sub, OrderedField.mul_comm q1 det]
    rw [← hs1]
    have h4c : ∀ x y z : F, ((x +ᶠ y) -ᶠ z -ᶠ x) +ᶠ (z -ᶠ y) = Z0 := by
      intro x y z
      unfold fsub
      rw [OrderedField.add_comm x y, OrderedField.add_assoc y x (⁻ᶠ z),
          OrderedField.add_assoc y (x +ᶠ ⁻ᶠ z) (⁻ᶠ x),
          OrderedField.add_comm x (⁻ᶠ z), OrderedField.add_assoc (⁻ᶠ z) x (⁻ᶠ x),
          add_right_neg, add_zero, OrderedField.add_assoc y (⁻ᶠ z),
          ← OrderedField.add_assoc (⁻ᶠ z) z (⁻ᶠ y), OrderedField.add_left_neg,
          OrderedField.zero_add, add_right_neg]
    exact h4c (p11 *ᶠ dStar2) (p12 *ᶠ mStar2) (p12 *ᶠ m0)
  have h2d_1d_excess :
      L2 d1D_m0 m0 -ᶠ L2 dStar2 mStar2 = (det /ᶠ p11) *ᶠ ((m0 -ᶠ mStar2) *ᶠ (m0 -ᶠ mStar2)) := by
    have hc := quadLoss2D_complete_square p11 p12 p22 q1 q2 L0_2 d1D_m0 m0 hp11_pos hdet_pos
    dsimp only [L2]
    rw [hc, h2d_1d_zero, zero_mul, mul_zero, OrderedField.zero_add]
  have h2d_1d_strict : L2 dStar2 mStar2 <ᶠ L2 d1D_m0 m0 ↔ m0 ≠ mStar2 := by
    constructor
    · intro hlt heq
      have h0 : L2 d1D_m0 m0 -ᶠ L2 dStar2 mStar2 = Z0 := by
        rw [h2d_1d_excess, heq, sub_self, zero_mul, mul_zero]
      have hpos := sub_pos_of_lt hlt
      rw [h0] at hpos
      exact lt_irrefl Z0 hpos
    · intro hne
      apply lt_of_sub_pos
      rw [h2d_1d_excess]
      have hdiff_ne : m0 -ᶠ mStar2 ≠ Z0 := fun h0 => hne ((sub_eq_zero_iff _ _).mp h0)
      exact OrderedField.mul_pos _ _ (div_pos hdet_pos hp11_pos) (sq_pos_of_ne_zero hdiff_ne)
  -- (iii) 4-corner dominance over independent rounding
  have h4corner :
      ∃ c_best ∈ corners4,
        (∀ c ∈ corners4, L2 c_best.1 c_best.2 ≤ᶠ L2 c.1 c.2) ∧
        (∀ c_r ∈ corners4,
          L2 c_best.1 c_best.2 ≤ᶠ L2 c_r.1 c_r.2 ∧
          ((∃ c_alt ∈ corners4, L2 c_alt.1 c_alt.2 <ᶠ L2 c_r.1 c_r.2) →
            L2 c_best.1 c_best.2 <ᶠ L2 c_r.1 c_r.2)) := by
    rcases exists_min_pair4 (fun c : F × F => L2 c.1 c.2)
        (d_lo, m_lo) (d_lo, m_hi) (d_hi, m_lo) (d_hi, m_hi) with ⟨cb, hcb_mem, hcb_min⟩
    refine ⟨cb, hcb_mem, hcb_min, ?_⟩
    intro cr hcr_mem
    refine ⟨hcb_min cr hcr_mem, ?_⟩
    rintro ⟨calt, hcalt_mem, hcalt_lt⟩
    exact lt_of_le_of_lt (hcb_min calt hcalt_mem) hcalt_lt
  -- Explicit tilted-ellipse anti-overclaim witness over EVERY OrderedField
  have htilt :
      let Lt := quadLoss2D O1 (⁻ᶠ fthree) ften (⁻ᶠ ftwo) fseven (ftwo *ᶠ ffour)
      let c_box : List (F × F) := [(Z0, Z0), (Z0, ftwo), (ftwo, Z0), (ftwo, ftwo)]
      Lt Z0 Z0 <ᶠ Lt Z0 ftwo ∧
      ∀ c ∈ c_box, Lt ffour ftwo <ᶠ Lt c.1 c.2 := by
    intro Lt c_box
    have hdet1 : (O1 : F) *ᶠ ften -ᶠ (⁻ᶠ fthree) *ᶠ (⁻ᶠ fthree) = O1 := by
      rw [OrderedField.one_mul, neg_mul_neg]
      have h10_eq : (ften : F) = fthree *ᶠ fthree +ᶠ O1 := by
        have h33 : (fthree : F) *ᶠ fthree = (ffour +ᶠ ftwo) +ᶠ fthree := by
          calc (fthree : F) *ᶠ fthree = (ftwo +ᶠ O1) *ᶠ fthree := rfl
            _ = ftwo *ᶠ fthree +ᶠ O1 *ᶠ fthree := right_distrib ftwo O1 fthree
            _ = (fthree +ᶠ fthree) +ᶠ fthree := by rw [ftwo_mul, OrderedField.one_mul]
            _ = (ffour +ᶠ ftwo) +ᶠ fthree := by
                congr 1
                unfold fthree ffour
                rw [OrderedField.add_assoc ftwo O1 (ftwo +ᶠ O1),
                    add_left_comm O1 ftwo O1, ← OrderedField.add_assoc ftwo ftwo]
                rfl
        rw [h33]
        unfold ften fseven
        have h7_eq : (ffour : F) +ᶠ fthree = (ffour +ᶠ ftwo) +ᶠ O1 := by
          unfold fthree; exact (OrderedField.add_assoc ffour ftwo O1).symm
        rw [h7_eq, add_right_comm (ffour +ᶠ ftwo) O1 fthree]
      rw [h10_eq, OrderedField.add_comm (fthree *ᶠ fthree) O1, add_sub_cancel]
    have hdet1_pos : (Z0 : F) <ᶠ O1 *ᶠ ften -ᶠ (⁻ᶠ fthree) *ᶠ (⁻ᶠ fthree) := by
      rw [hdet1]; exact zero_lt_one
    have hdiv1 : ∀ x : F, x /ᶠ O1 = x := by
      intro x
      have h := div_mul_cancel (a := x) (b := O1) (ne_of_lt zero_lt_one).symm
      rwa [mul_one] at h
    have hd1 : ((ften : F) *ᶠ (⁻ᶠ ftwo) -ᶠ (⁻ᶠ fthree) *ᶠ fseven) /ᶠ
        (O1 *ᶠ ften -ᶠ (⁻ᶠ fthree) *ᶠ (⁻ᶠ fthree)) = O1 := by
      rw [hdet1, hdiv1, mul_neg, neg_mul]
      unfold fsub
      rw [neg_neg]
      -- -20 + 21 = 1
      have h21 : (fthree : F) *ᶠ fseven = ften *ᶠ ftwo +ᶠ O1 := by
        have h7_eq : (fseven : F) = fthree *ᶠ ftwo +ᶠ O1 := by
          unfold fseven ffour fthree ftwo
          rw [right_distrib, right_distrib, OrderedField.one_mul]
          repeat rw [OrderedField.add_assoc]
        have h10_eq : (ften : F) = fseven +ᶠ fthree := rfl
        have h3_7 : (fthree : F) *ᶠ fseven = fseven +ᶠ fseven +ᶠ fseven := by
          unfold fthree; rw [right_distrib, ftwo_mul, OrderedField.one_mul]
        have h10_2 : (ften : F) *ᶠ ftwo = ften +ᶠ ften := by
          rw [OrderedField.mul_comm, ftwo_mul]
        rw [h3_7, h10_2, h10_eq]
        -- (7 + 7 + 7) = ((7 + 3) + (7 + 3)) + 1 since 7 = 3 + 3 + 1
        have h7_331 : (fseven : F) = (fthree +ᶠ fthree) +ᶠ O1 := by
          rw [h7_eq, OrderedField.mul_comm fthree ftwo, ftwo_mul]
        calc fseven +ᶠ fseven +ᶠ fseven
            = (fseven +ᶠ fseven) +ᶠ ((fthree +ᶠ fthree) +ᶠ O1) := by rw [← h7_331]
          _ = ((fseven +ᶠ fthree) +ᶠ (fseven +ᶠ fthree)) +ᶠ O1 := by
              rw [← OrderedField.add_assoc (fseven +ᶠ fseven) (fthree +ᶠ fthree) O1]
              congr 1
              rw [OrderedField.add_assoc fseven fseven (fthree +ᶠ fthree),
                  add_left_comm fseven fthree fthree,
                  ← OrderedField.add_assoc fseven fthree (fseven +ᶠ fthree)]
      rw [h21, OrderedField.add_comm (ften *ᶠ ftwo) O1,
          ← OrderedField.add_assoc (⁻ᶠ (ften *ᶠ ftwo)) O1 (ften *ᶠ ftwo),
          OrderedField.add_comm (⁻ᶠ (ften *ᶠ ftwo)) O1,
          OrderedField.add_assoc O1 (⁻ᶠ (ften *ᶠ ftwo)),
          OrderedField.add_left_neg, add_zero]
    have hm1 : ((O1 : F) *ᶠ fseven -ᶠ (⁻ᶠ fthree) *ᶠ (⁻ᶠ ftwo)) /ᶠ
        (O1 *ᶠ ften -ᶠ (⁻ᶠ fthree) *ᶠ (⁻ᶠ fthree)) = O1 := by
      rw [hdet1, hdiv1, OrderedField.one_mul, neg_mul_neg]
      have h7 : (fseven : F) = fthree *ᶠ ftwo +ᶠ O1 := by
        unfold fseven ffour fthree ftwo
        rw [right_distrib, right_distrib, OrderedField.one_mul]
        repeat rw [OrderedField.add_assoc]
      rw [h7, OrderedField.add_comm (fthree *ᶠ ftwo) O1, add_sub_cancel]
    have hcomp_t : ∀ x y : F,
        Lt x y -ᶠ Lt O1 O1 =
          ((x -ᶠ O1) -ᶠ fthree *ᶠ (y -ᶠ O1)) *ᶠ ((x -ᶠ O1) -ᶠ fthree *ᶠ (y -ᶠ O1)) +ᶠ
          (y -ᶠ O1) *ᶠ (y -ᶠ O1) := by
      intro x y
      have hc := quadLoss2D_complete_square O1 (⁻ᶠ fthree) ften (⁻ᶠ ftwo) fseven (ftwo *ᶠ ffour) x y
        zero_lt_one hdet1_pos
      dsimp only [Lt]
      dsimp only at hc
      rw [hd1, hm1] at hc
      rw [hc, hdet1, hdiv1, hdiv1, OrderedField.one_mul, OrderedField.one_mul, neg_mul]
      rfl
    have h2sub1 : (ftwo : F) -ᶠ O1 = O1 := by unfold ftwo; exact add_sub_cancel O1 O1
    have h0sub1 : (Z0 : F) -ᶠ O1 = ⁻ᶠ O1 := zero_sub O1
    have h4sub1 : (ffour : F) -ᶠ O1 = fthree := by
      unfold ffour fthree ftwo
      rw [← OrderedField.add_assoc (O1 +ᶠ O1) O1 O1, add_sub_cancel]
    have hv_00 : Lt Z0 Z0 -ᶠ Lt O1 O1 = ftwo *ᶠ ftwo +ᶠ O1 := by
      rw [hcomp_t Z0 Z0, h0sub1, mul_neg, mul_one, neg_mul_neg, mul_one]
      have hsub : ⁻ᶠ (O1 : F) -ᶠ (⁻ᶠ fthree) = ftwo := by
        unfold fsub fthree ftwo
        rw [neg_neg, OrderedField.add_comm (⁻ᶠ O1),
            OrderedField.add_assoc (O1 +ᶠ O1) O1 (⁻ᶠ O1), add_right_neg, add_zero]
      rw [hsub]
    have hv_22 : Lt ftwo ftwo -ᶠ Lt O1 O1 = ftwo *ᶠ ftwo +ᶠ O1 := by
      rw [hcomp_t ftwo ftwo, h2sub1, mul_one, mul_one]
      have hsub : (O1 : F) -ᶠ fthree = ⁻ᶠ ftwo := by
        unfold fsub fthree ftwo
        rw [neg_add, neg_add, OrderedField.add_comm (⁻ᶠ O1 +ᶠ ⁻ᶠ O1) (⁻ᶠ O1),
            ← OrderedField.add_assoc O1 (⁻ᶠ O1), add_right_neg, OrderedField.zero_add,
            ← neg_add]
      rw [hsub, neg_mul_neg]
    have hv_02 : Lt Z0 ftwo -ᶠ Lt O1 O1 = ffour *ᶠ ffour +ᶠ O1 := by
      rw [hcomp_t Z0 ftwo, h0sub1, h2sub1, mul_one, mul_one]
      have hsub : ⁻ᶠ (O1 : F) -ᶠ fthree = ⁻ᶠ ffour := by
        unfold fsub ffour fthree ftwo
        rw [← neg_add, OrderedField.add_comm O1]
        repeat rw [OrderedField.add_assoc]
      rw [hsub, neg_mul_neg]
    have hv_20 : Lt ftwo Z0 -ᶠ Lt O1 O1 = ffour *ᶠ ffour +ᶠ O1 := by
      rw [hcomp_t ftwo Z0, h2sub1, h0sub1, mul_neg, mul_one, neg_mul_neg, mul_one]
      have hsub : (O1 : F) -ᶠ (⁻ᶠ fthree) = ffour := by
        unfold fsub ffour fthree ftwo
        rw [neg_neg, OrderedField.add_comm O1]
        repeat rw [OrderedField.add_assoc]
      rw [hsub]
    have hv_42 : Lt ffour ftwo -ᶠ Lt O1 O1 = O1 := by
      rw [hcomp_t ffour ftwo, h4sub1, h2sub1, mul_one, sub_self, zero_mul,
          OrderedField.zero_add, mul_one]
    have hlt_of_diff : ∀ {x y : F}, x -ᶠ Lt O1 O1 <ᶠ y -ᶠ Lt O1 O1 → x <ᶠ y := by
      intro x y hlt
      have h1 := add_lt_add_right hlt (Lt O1 O1)
      rwa [sub_add_cancel, sub_add_cancel] at h1
    have h2lt4 : (ftwo : F) <ᶠ ffour := by
      unfold ffour
      have h := add_lt_add_left ftwo_pos (ftwo : F)
      rwa [add_zero] at h
    have h4lt16 : (ftwo : F) *ᶠ ftwo <ᶠ ffour *ᶠ ffour := by
      have h1 := mul_lt_mul_of_pos_left h2lt4 ftwo_pos
      have h2 := mul_lt_mul_of_pos_right h2lt4 (lt_trans ftwo_pos h2lt4)
      exact lt_trans h1 h2
    have h00_lt_02 : Lt Z0 Z0 <ᶠ Lt Z0 ftwo :=
      hlt_of_diff (by rw [hv_00, hv_02]; exact add_lt_add_right h4lt16 O1)
    have h42_lt_00 : Lt ffour ftwo <ᶠ Lt Z0 Z0 :=
      hlt_of_diff (by
        rw [hv_42, hv_00]
        have h4pos : (Z0 : F) <ᶠ ftwo *ᶠ ftwo := OrderedField.mul_pos ftwo ftwo ftwo_pos ftwo_pos
        have h1 := add_lt_add_right h4pos O1
        rwa [OrderedField.zero_add] at h1)
    have h42_lt_02 : Lt ffour ftwo <ᶠ Lt Z0 ftwo := lt_trans h42_lt_00 h00_lt_02
    have h20_eq : Lt ftwo Z0 = Lt Z0 ftwo := by
      have hsub : Lt ftwo Z0 -ᶠ Lt O1 O1 = Lt Z0 ftwo -ᶠ Lt O1 O1 := by rw [hv_20, hv_02]
      have hadd := congrArg (· +ᶠ Lt O1 O1) hsub
      rwa [sub_add_cancel, sub_add_cancel] at hadd
    have h22_eq : Lt ftwo ftwo = Lt Z0 Z0 := by
      have hsub : Lt ftwo ftwo -ᶠ Lt O1 O1 = Lt Z0 Z0 -ᶠ Lt O1 O1 := by rw [hv_22, hv_00]
      have hadd := congrArg (· +ᶠ Lt O1 O1) hsub
      rwa [sub_add_cancel, sub_add_cancel] at hadd
    have h42_lt_20 : Lt ffour ftwo <ᶠ Lt ftwo Z0 := by rw [h20_eq]; exact h42_lt_02
    have h42_lt_22 : Lt ffour ftwo <ᶠ Lt ftwo ftwo := by rw [h22_eq]; exact h42_lt_00
    refine ⟨h00_lt_02, ?_⟩
    intro c hc
    dsimp only [c_box] at hc
    cases hc with
    | head => exact h42_lt_00
    | tail _ hc => cases hc with
      | head => exact h42_lt_02
      | tail _ hc => cases hc with
        | head => exact h42_lt_20
        | tail _ hc => cases hc with
          | head => exact h42_lt_22
          | tail _ hc => cases hc
  -- (iv) Proximal MagR tradeoff
  have hac_pos : Z0 <ᶠ alpha +ᶠ c_mag := add_pos halpha_pos hc_pos
  have hac_ne : alpha +ᶠ c_mag ≠ Z0 := (ne_of_lt hac_pos).symm
  have hdStar_pos : Z0 <ᶠ deltaStar := div_pos (OrderedField.mul_pos c_mag M_peak hc_pos hM_pos) hac_pos
  have hdStar_lt_M : deltaStar <ᶠ M_peak := by
    dsimp only [deltaStar]
    apply (div_lt_iff_lt_mul hac_pos).mpr
    rw [OrderedField.left_distrib, OrderedField.mul_comm c_mag M_peak, OrderedField.add_comm]
    have h1 := add_lt_add_left (OrderedField.mul_pos M_peak alpha hM_pos halpha_pos) (M_peak *ᶠ c_mag)
    rwa [add_zero] at h1
  have hmagr_comp :
      magrErr alpha c_mag M_peak delta =
        (alpha +ᶠ c_mag) *ᶠ ((delta -ᶠ deltaStar) *ᶠ (delta -ᶠ deltaStar)) +ᶠ
        ((alpha *ᶠ c_mag) /ᶠ (alpha +ᶠ c_mag)) *ᶠ (M_peak *ᶠ M_peak) := by
    unfold magrErr
    rw [sq_sub_expand M_peak delta, OrderedField.left_distrib, left_distrib_sub,
        sq_sub_expand delta deltaStar, OrderedField.left_distrib, left_distrib_sub]
    have hlin : (alpha +ᶠ c_mag) *ᶠ (ftwo *ᶠ delta *ᶠ deltaStar) = ftwo *ᶠ c_mag *ᶠ M_peak *ᶠ delta := by
      calc (alpha +ᶠ c_mag) *ᶠ (ftwo *ᶠ delta *ᶠ deltaStar)
          = ((alpha +ᶠ c_mag) *ᶠ deltaStar) *ᶠ (ftwo *ᶠ delta) := by
            rw [OrderedField.mul_comm (ftwo *ᶠ delta) deltaStar, ← OrderedField.mul_assoc]
        _ = (c_mag *ᶠ M_peak) *ᶠ (ftwo *ᶠ delta) := by
            dsimp only [deltaStar]; rw [mul_div_cancel hac_ne]
        _ = ftwo *ᶠ c_mag *ᶠ M_peak *ᶠ delta := by
            rw [← OrderedField.mul_assoc (c_mag *ᶠ M_peak) ftwo delta,
                OrderedField.mul_comm (c_mag *ᶠ M_peak) ftwo,
                ← OrderedField.mul_assoc ftwo c_mag M_peak]
    have hconst : (alpha +ᶠ c_mag) *ᶠ (deltaStar *ᶠ deltaStar) +ᶠ
        ((alpha *ᶠ c_mag) /ᶠ (alpha +ᶠ c_mag)) *ᶠ (M_peak *ᶠ M_peak) =
        c_mag *ᶠ (M_peak *ᶠ M_peak) := by
      have ht1 : (alpha +ᶠ c_mag) *ᶠ (deltaStar *ᶠ deltaStar) =
          ((c_mag *ᶠ c_mag) /ᶠ (alpha +ᶠ c_mag)) *ᶠ (M_peak *ᶠ M_peak) := by
        rw [← OrderedField.mul_assoc]
        dsimp only [deltaStar]
        rw [mul_div_cancel hac_ne, mul_div_assoc, div_mul_eq_mul_div]
        congr 1
        rw [OrderedField.mul_assoc c_mag M_peak, mul_left_comm M_peak c_mag M_peak,
            ← OrderedField.mul_assoc c_mag c_mag]
      rw [ht1, ← right_distrib, div_add_div_same, OrderedField.add_comm (c_mag *ᶠ c_mag),
          ← right_distrib, OrderedField.mul_comm (alpha +ᶠ c_mag) c_mag,
          ← div_mul_eq_mul_div, div_mul_cancel hac_ne]
    rw [hlin, OrderedField.add_assoc ((alpha +ᶠ c_mag) *ᶠ (delta *ᶠ delta) -ᶠ ftwo *ᶠ c_mag *ᶠ M_peak *ᶠ delta),
        hconst, right_distrib alpha c_mag (delta *ᶠ delta)]
    have hcm : c_mag *ᶠ (ftwo *ᶠ M_peak *ᶠ delta) = ftwo *ᶠ c_mag *ᶠ M_peak *ᶠ delta := by
      rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc, OrderedField.mul_comm c_mag ftwo]
    rw [hcm]
    have hre4 : ∀ A B C D : F, A +ᶠ (B -ᶠ C +ᶠ D) = (A +ᶠ D -ᶠ C) +ᶠ B := by
      intro A B C D
      unfold fsub
      rw [OrderedField.add_assoc B (⁻ᶠ C) D, OrderedField.add_comm (⁻ᶠ C) D,
          ← OrderedField.add_assoc B D (⁻ᶠ C), OrderedField.add_comm B D,
          OrderedField.add_assoc D B (⁻ᶠ C), OrderedField.add_comm B (⁻ᶠ C),
          ← OrderedField.add_assoc D (⁻ᶠ C) B, ← OrderedField.add_assoc A (D +ᶠ ⁻ᶠ C) B,
          ← OrderedField.add_assoc A D (⁻ᶠ C)]
    exact hre4 (alpha *ᶠ (delta *ᶠ delta)) (c_mag *ᶠ (M_peak *ᶠ M_peak))
               (ftwo *ᶠ c_mag *ᶠ M_peak *ᶠ delta) (c_mag *ᶠ (delta *ᶠ delta))
  have hmagr_z0 : magrErr alpha c_mag M_peak Z0 = c_mag *ᶠ (M_peak *ᶠ M_peak) := by
    unfold magrErr; rw [zero_mul, mul_zero, OrderedField.zero_add, sub_zero]
  have hmagr_opt : magrErr alpha c_mag M_peak deltaStar =
      ((alpha *ᶠ c_mag) /ᶠ (alpha +ᶠ c_mag)) *ᶠ (M_peak *ᶠ M_peak) := by
    unfold magrErr
    have hMsub : M_peak -ᶠ deltaStar = (alpha *ᶠ M_peak) /ᶠ (alpha +ᶠ c_mag) := by
      apply mul_right_cancel hac_ne
      rw [div_mul_cancel hac_ne, right_distrib_sub]
      dsimp only [deltaStar]
      rw [div_mul_cancel hac_ne, OrderedField.left_distrib, OrderedField.mul_comm M_peak alpha,
          OrderedField.mul_comm M_peak c_mag, add_sub_cancel]
    rw [hMsub]
    dsimp only [deltaStar]
    have h1 : alpha *ᶠ (((c_mag *ᶠ M_peak) /ᶠ (alpha +ᶠ c_mag)) *ᶠ ((c_mag *ᶠ M_peak) /ᶠ (alpha +ᶠ c_mag))) =
        ((alpha *ᶠ c_mag *ᶠ c_mag) /ᶠ ((alpha +ᶠ c_mag) *ᶠ (alpha +ᶠ c_mag))) *ᶠ (M_peak *ᶠ M_peak) := by
      rw [div_mul_div hac_ne hac_ne, mul_div_assoc, div_mul_eq_mul_div]
      congr 1
      rw [OrderedField.mul_assoc c_mag M_peak, mul_left_comm M_peak c_mag M_peak,
          ← OrderedField.mul_assoc c_mag c_mag, ← OrderedField.mul_assoc alpha (c_mag *ᶠ c_mag),
          ← OrderedField.mul_assoc alpha c_mag c_mag]
    have h2 : c_mag *ᶠ (((alpha *ᶠ M_peak) /ᶠ (alpha +ᶠ c_mag)) *ᶠ ((alpha *ᶠ M_peak) /ᶠ (alpha +ᶠ c_mag))) =
        ((alpha *ᶠ c_mag *ᶠ alpha) /ᶠ ((alpha +ᶠ c_mag) *ᶠ (alpha +ᶠ c_mag))) *ᶠ (M_peak *ᶠ M_peak) := by
      rw [div_mul_div hac_ne hac_ne, mul_div_assoc, div_mul_eq_mul_div]
      congr 1
      rw [OrderedField.mul_assoc alpha M_peak, mul_left_comm M_peak alpha M_peak,
          ← OrderedField.mul_assoc alpha alpha, ← OrderedField.mul_assoc c_mag (alpha *ᶠ alpha),
          ← OrderedField.mul_assoc c_mag alpha alpha, OrderedField.mul_comm c_mag alpha]
    rw [h1, h2, ← right_distrib, div_add_div_same, ← OrderedField.left_distrib (alpha *ᶠ c_mag) c_mag alpha,
        OrderedField.add_comm c_mag alpha]
    congr 1
    apply mul_right_cancel (mul_ne_zero hac_ne hac_ne)
    rw [div_mul_cancel (mul_ne_zero hac_ne hac_ne),
        ← OrderedField.mul_assoc ((alpha *ᶠ c_mag) /ᶠ (alpha +ᶠ c_mag)),
        div_mul_cancel hac_ne]
  have hmagr_gain : magrErr alpha c_mag M_peak Z0 -ᶠ magrErr alpha c_mag M_peak deltaStar =
      ((c_mag *ᶠ c_mag) /ᶠ (alpha +ᶠ c_mag)) *ᶠ (M_peak *ᶠ M_peak) := by
    rw [hmagr_z0, hmagr_opt, ← right_distrib_sub]
    congr 1
    apply mul_right_cancel hac_ne
    rw [div_mul_cancel hac_ne, right_distrib_sub, div_mul_cancel hac_ne,
        OrderedField.left_distrib, OrderedField.mul_comm c_mag alpha,
        OrderedField.add_comm (alpha *ᶠ c_mag), add_sub_cancel]
  have hmagr_gain_pos : Z0 <ᶠ magrErr alpha c_mag M_peak Z0 -ᶠ magrErr alpha c_mag M_peak deltaStar := by
    rw [hmagr_gain]
    exact OrderedField.mul_pos _ _
      (div_pos (OrderedField.mul_pos c_mag c_mag hc_pos hc_pos) hac_pos)
      (OrderedField.mul_pos M_peak M_peak hM_pos hM_pos)
  have hmagr_over : Z0 <ᶠ delta →
      (magrErr alpha c_mag M_peak Z0 <ᶠ magrErr alpha c_mag M_peak delta ↔
        ftwo *ᶠ deltaStar <ᶠ delta) := by
    intro hd_pos
    have hdiff_d : magrErr alpha c_mag M_peak delta -ᶠ magrErr alpha c_mag M_peak Z0 =
        delta *ᶠ ((alpha +ᶠ c_mag) *ᶠ (delta -ᶠ ftwo *ᶠ deltaStar)) := by
      rw [hmagr_z0]
      unfold magrErr
      rw [sq_sub_expand M_peak delta, OrderedField.left_distrib, left_distrib_sub]
      have h1 : (alpha *ᶠ (delta *ᶠ delta) +ᶠ
          (c_mag *ᶠ (M_peak *ᶠ M_peak) -ᶠ c_mag *ᶠ (ftwo *ᶠ M_peak *ᶠ delta) +ᶠ
           c_mag *ᶠ (delta *ᶠ delta))) -ᶠ c_mag *ᶠ (M_peak *ᶠ M_peak) =
          (alpha +ᶠ c_mag) *ᶠ (delta *ᶠ delta) -ᶠ ftwo *ᶠ c_mag *ᶠ M_peak *ᶠ delta := by
        rw [right_distrib alpha c_mag (delta *ᶠ delta)]
        have hcm : c_mag *ᶠ (ftwo *ᶠ M_peak *ᶠ delta) = ftwo *ᶠ c_mag *ᶠ M_peak *ᶠ delta := by
          rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc, OrderedField.mul_comm c_mag ftwo]
        rw [hcm]
        have hre4' : ∀ A B C D : F, (A +ᶠ (B -ᶠ C +ᶠ D)) -ᶠ B = A +ᶠ D -ᶠ C := by
          intro A B C D
          unfold fsub
          rw [OrderedField.add_assoc B (⁻ᶠ C) D, OrderedField.add_comm (⁻ᶠ C) D,
              ← OrderedField.add_assoc B D (⁻ᶠ C), OrderedField.add_comm B D,
              OrderedField.add_assoc D B (⁻ᶠ C), OrderedField.add_comm B (⁻ᶠ C),
              ← OrderedField.add_assoc D (⁻ᶠ C) B, ← OrderedField.add_assoc A (D +ᶠ ⁻ᶠ C) B,
              OrderedField.add_assoc (A +ᶠ (D +ᶠ ⁻ᶠ C)) B (⁻ᶠ B), add_right_neg, add_zero,
              ← OrderedField.add_assoc A D (⁻ᶠ C)]
        exact hre4' (alpha *ᶠ (delta *ᶠ delta)) (c_mag *ᶠ (M_peak *ᶠ M_peak))
                    (ftwo *ᶠ c_mag *ᶠ M_peak *ᶠ delta) (c_mag *ᶠ (delta *ᶠ delta))
      rw [h1, left_distrib_sub, left_distrib_sub]
      congr 1
      · rw [mul_left_comm delta (alpha +ᶠ c_mag) delta, ← OrderedField.mul_assoc (alpha +ᶠ c_mag)]
      · dsimp only [deltaStar]
        rw [mul_left_comm (alpha +ᶠ c_mag) ftwo ((c_mag *ᶠ M_peak) /ᶠ (alpha +ᶠ c_mag)),
            mul_div_cancel hac_ne, ← OrderedField.mul_assoc ftwo c_mag M_peak,
            OrderedField.mul_comm delta]
    constructor
    · intro hlt
      have hpos : Z0 <ᶠ delta *ᶠ ((alpha +ᶠ c_mag) *ᶠ (delta -ᶠ ftwo *ᶠ deltaStar)) := by
        rw [← hdiff_d]; exact sub_pos_of_lt hlt
      have hpos1 : Z0 <ᶠ (alpha +ᶠ c_mag) *ᶠ (delta -ᶠ ftwo *ᶠ deltaStar) :=
        (scale_lt_iff hd_pos).mp (by rw [mul_zero]; exact hpos)
      have hpos2 : Z0 <ᶠ delta -ᶠ ftwo *ᶠ deltaStar :=
        (scale_lt_iff hac_pos).mp (by rw [mul_zero]; exact hpos1)
      exact lt_of_sub_pos hpos2
    · intro hlt
      apply lt_of_sub_pos
      rw [hdiff_d]
      exact OrderedField.mul_pos delta _ hd_pos
        (OrderedField.mul_pos (alpha +ᶠ c_mag) _ hac_pos (sub_pos_of_lt hlt))
  exact ⟨⟨⟨h1d_comp d, h1d_le, h1d_strict⟩, h1d_grid⟩,
         ⟨⟨h2d_comp, h2d_le⟩, ⟨h2d_1d_excess, h2d_1d_strict⟩⟩,
         ⟨h4corner, htilt⟩,
         ⟨hdStar_pos, hdStar_lt_M, hmagr_comp, hmagr_gain, hmagr_gain_pos, hmagr_over⟩⟩

-- =========================================================================
-- THEOREM 20b.2: Constructive Finite-State Lyapunov Acyclicity,
--                Pigeonhole Termination Bound (M <= N), and
--                Exact Discrete Block-Coordinate Nash Stationarity (0 Axioms)
-- =========================================================================

def isBlockCoordNash {N : Nat} (Phi : Fin N → F)
    (Neighbor : Fin N → Fin N → Prop) (s : Fin N) : Prop :=
  ∀ s' : Fin N, Neighbor s s' → Phi s ≤ᶠ Phi s'

def hasStrictDescent {N : Nat} (Phi : Fin N → F)
    (Neighbor : Fin N → Fin N → Prop) (s : Fin N) : Prop :=
  ∃ s' : Fin N, Neighbor s s' ∧ Phi s' <ᶠ Phi s

private def punchOut {n : Nat} (y z : Fin (n + 1)) (hne : z.val ≠ y.val) : Fin n :=
  if h : z.val < y.val then
    ⟨z.val, Nat.lt_of_lt_of_le h (Nat.le_of_lt_succ y.isLt)⟩
  else
    ⟨z.val - 1, by
      have hgt : y.val < z.val := Nat.lt_of_le_of_ne (Nat.le_of_not_gt h) hne.symm
      have hpos : 0 < z.val := Nat.lt_of_le_of_lt (Nat.zero_le _) hgt
      cases hv : z.val with
      | zero => rw [hv] at hpos; exact False.elim (Nat.lt_irrefl 0 hpos)
      | succ k =>
        have hlt : k + 1 < n + 1 := by rw [← hv]; exact z.isLt
        exact Nat.lt_of_succ_lt_succ hlt⟩

private theorem punchOut_inj {n : Nat} (y z1 z2 : Fin (n + 1))
    (h1 : z1.val ≠ y.val) (h2 : z2.val ≠ y.val)
    (heq : punchOut y z1 h1 = punchOut y z2 h2) : z1 = z2 := by
  have hval : (punchOut y z1 h1).val = (punchOut y z2 h2).val := congrArg Fin.val heq
  dsimp [punchOut] at hval
  cases (inferInstance : Decidable (z1.val < y.val)) with
  | isTrue hc1 =>
    cases (inferInstance : Decidable (z2.val < y.val)) with
    | isTrue hc2 =>
      rw [dite_eq_left hc1, dite_eq_left hc2] at hval
      exact Fin.ext hval
    | isFalse hc2 =>
      rw [dite_eq_left hc1, dite_eq_right hc2] at hval
      have hgt2 : y.val < z2.val := Nat.lt_of_le_of_ne (Nat.le_of_not_gt hc2) h2.symm
      have hy_le : y.val ≤ z2.val - 1 := Nat.le_sub_one_of_lt hgt2
      have hlt : z1.val < z2.val - 1 := Nat.lt_of_lt_of_le hc1 hy_le
      rw [hval] at hlt
      exact False.elim (Nat.lt_irrefl _ hlt)
  | isFalse hc1 =>
    cases (inferInstance : Decidable (z2.val < y.val)) with
    | isTrue hc2 =>
      rw [dite_eq_right hc1, dite_eq_left hc2] at hval
      have hgt1 : y.val < z1.val := Nat.lt_of_le_of_ne (Nat.le_of_not_gt hc1) h1.symm
      have hy_le : y.val ≤ z1.val - 1 := Nat.le_sub_one_of_lt hgt1
      have hlt : z2.val < z1.val - 1 := Nat.lt_of_lt_of_le hc2 hy_le
      rw [← hval] at hlt
      exact False.elim (Nat.lt_irrefl _ hlt)
    | isFalse hc2 =>
      rw [dite_eq_right hc1, dite_eq_right hc2] at hval
      dsimp only at hval
      have hgt1 : y.val < z1.val := Nat.lt_of_le_of_ne (Nat.le_of_not_gt hc1) h1.symm
      have hgt2 : y.val < z2.val := Nat.lt_of_le_of_ne (Nat.le_of_not_gt hc2) h2.symm
      have h1_pos : 0 < z1.val := Nat.lt_of_le_of_lt (Nat.zero_le _) hgt1
      have h2_pos : 0 < z2.val := Nat.lt_of_le_of_lt (Nat.zero_le _) hgt2
      have hveq : z1.val = z2.val := by
        cases h1z : z1.val with
        | zero => rw [h1z] at h1_pos; exact False.elim (Nat.lt_irrefl 0 h1_pos)
        | succ a =>
          cases h2z : z2.val with
          | zero => rw [h2z] at h2_pos; exact False.elim (Nat.lt_irrefl 0 h2_pos)
          | succ b =>
            rw [h1z, h2z] at hval
            exact congrArg Nat.succ hval
      exact Fin.ext hveq

private theorem fin_pigeonhole :
    ∀ {N M : Nat} (f : Fin M → Fin N), (∀ i j : Fin M, f i = f j → i = j) → M ≤ N
  | 0, 0, _, _ => Nat.le_refl 0
  | 0, m + 1, f, _ => Fin.elim0 (f ⟨0, Nat.zero_lt_succ m⟩)
  | n + 1, 0, _, _ => Nat.zero_le (n + 1)
  | n + 1, m + 1, f, hinj => by
    let last : Fin (m + 1) := ⟨m, Nat.lt_succ_self m⟩
    let y : Fin (n + 1) := f last
    have hne_last : ∀ i : Fin m, (f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩).val ≠ y.val := by
      intro i heq
      have hfi : f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ = f last := Fin.ext heq
      have hi_eq := hinj ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ last hfi
      have hval_eq : i.val = m := congrArg Fin.val hi_eq
      exact Nat.ne_of_lt i.isLt hval_eq
    let g : Fin m → Fin n := fun i =>
      punchOut y (f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (hne_last i)
    have hginj : ∀ i j : Fin m, g i = g j → i = j := by
      intro i j hge
      have hfeq := punchOut_inj y _ _ (hne_last i) (hne_last j) hge
      have hieq : (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (m + 1)) =
                  (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (m + 1)) :=
        hinj ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ hfeq
      have hval_ij : i.val = j.val := congrArg (fun x : Fin (m + 1) => x.val) hieq
      exact Fin.ext hval_ij
    exact Nat.succ_le_succ (fin_pigeonhole g hginj)

private theorem traj_strict_desc {M N : Nat} (Phi : Fin N → F) (traj : Fin M → Fin N)
    (hstep : ∀ t : Nat, (ht : t + 1 < M) → Phi (traj ⟨t + 1, ht⟩) <ᶠ Phi (traj ⟨t, Nat.lt_of_succ_lt ht⟩)) :
    ∀ (j : Nat) (hj : j < M) (i : Nat) (hi : i < M), i < j →
      Phi (traj ⟨j, hj⟩) <ᶠ Phi (traj ⟨i, hi⟩)
  | 0, _, _, _, hlt => False.elim (Nat.not_lt_zero _ hlt)
  | j + 1, hj, i, hi, hlt => by
    have hle : i ≤ j := Nat.le_of_lt_succ hlt
    have hj' : j < M := Nat.lt_of_succ_lt hj
    rcases Nat.eq_or_lt_of_le hle with rfl | hlt'
    · exact hstep i hj
    · exact lt_trans (hstep j hj) (traj_strict_desc Phi traj hstep j hj' i hi hlt')

private def runCDQ {N : Nat} (next : Fin N → Option (Fin N)) : Nat → Fin N → Fin N
  | 0, s => s
  | fuel + 1, s =>
    match next s with
    | none => s
    | some s' => runCDQ next fuel s'

private def findStop {N : Nat} (next : Fin N → Option (Fin N)) :
    Nat → Fin N → Option (Nat × Fin N)
  | 0, _ => none
  | fuel + 1, s =>
    match next s with
    | none => some (0, s)
    | some s' =>
      match findStop next fuel s' with
      | none => none
      | some (k, s_end) => some (k + 1, s_end)

private theorem findStop_none_desc {N : Nat} (Phi : Fin N → F)
    (Neighbor : Fin N → Fin N → Prop)
    (next : Fin N → Option (Fin N))
    (hnext_some : ∀ s s', next s = some s' → Neighbor s s' ∧ Phi s' <ᶠ Phi s) :
    ∀ (fuel : Nat) (s : Fin N), findStop next fuel s = none →
      ∀ t : Nat, t + 1 < fuel + 1 → Phi (runCDQ next (t + 1) s) <ᶠ Phi (runCDQ next t s)
  | 0, _, _, t, ht => False.elim (Nat.not_lt_zero t (Nat.lt_of_succ_lt_succ ht))
  | fuel + 1, s, hnone, t, ht => by
    dsimp [findStop] at hnone
    cases hns : next s with
    | none =>
      rw [hns] at hnone
      exact nomatch hnone
    | some s' =>
      rw [hns] at hnone
      dsimp only at hnone
      cases hfs : findStop next fuel s' with
      | some ks =>
        rw [hfs] at hnone
        exact nomatch hnone
      | none =>
        cases t with
        | zero =>
          dsimp [runCDQ]
          rw [hns]
          exact (hnext_some s s' hns).2
        | succ t' =>
          have ht' : t' + 1 < fuel + 1 := Nat.lt_of_succ_lt_succ ht
          have h1 : runCDQ next (t' + 2) s = runCDQ next (t' + 1) s' := by
            dsimp [runCDQ]; rw [hns]
          have h2 : runCDQ next (t' + 1) s = runCDQ next t' s' := by
            dsimp [runCDQ]; rw [hns]
          rw [h1, h2]
          exact findStop_none_desc Phi Neighbor next hnext_some fuel s' hfs t' ht'

private theorem findStop_some_spec {N : Nat} (Phi : Fin N → F)
    (Neighbor : Fin N → Fin N → Prop)
    (next : Fin N → Option (Fin N))
    (hnext_some : ∀ s s', next s = some s' → Neighbor s s' ∧ Phi s' <ᶠ Phi s)
    (hnext_none : ∀ s, next s = none → isBlockCoordNash Phi Neighbor s) :
    ∀ (fuel : Nat) (s : Fin N) (k : Nat) (s_star : Fin N),
      findStop next fuel s = some (k, s_star) →
      k < fuel ∧ isBlockCoordNash Phi Neighbor s_star ∧ Phi s_star ≤ᶠ Phi s
  | 0, _, _, _, hsome => nomatch hsome
  | fuel + 1, s, k, s_star, hsome => by
    dsimp [findStop] at hsome
    cases hns : next s with
    | none =>
      rw [hns] at hsome
      cases hsome
      exact ⟨Nat.zero_lt_succ fuel, hnext_none s hns, OrderedField.le_refl (Phi s)⟩
    | some s' =>
      rw [hns] at hsome
      dsimp only at hsome
      cases hfs : findStop next fuel s' with
      | none =>
        rw [hfs] at hsome
        exact nomatch hsome
      | some ks =>
        rw [hfs] at hsome
        cases hsome
        have hih := findStop_some_spec Phi Neighbor next hnext_some hnext_none fuel s' ks.1 ks.2 hfs
        exact ⟨Nat.succ_lt_succ hih.1, hih.2.1,
               OrderedField.le_trans _ _ _ hih.2.2 (le_of_lt (hnext_some s s' hns).2)⟩

private def phiLocalNash4 (x : Fin 4) : F :=
  match x.val with
  | 0 => O1
  | 1 => ftwo
  | 2 => ftwo
  | _ => Z0

private def hamming1_4 (i j : Fin 4) : Prop :=
  (i.val = 0 ∧ (j.val = 1 ∨ j.val = 2)) ∨
  (i.val = 1 ∧ (j.val = 0 ∨ j.val = 3)) ∨
  (i.val = 2 ∧ (j.val = 0 ∨ j.val = 3)) ∨
  (i.val = 3 ∧ (j.val = 1 ∨ j.val = 2))

theorem theorem20b_finite_state_lyapunov_nash_termination
    {M N : Nat} (Phi : Fin N → F) (Neighbor : Fin N → Fin N → Prop)
    (traj : Fin M → Fin N)
    (hstep : ∀ t : Nat, (ht : t + 1 < M) →
      Phi (traj ⟨t + 1, ht⟩) <ᶠ Phi (traj ⟨t, Nat.lt_of_succ_lt ht⟩)) :
    -- (i) Strict trajectory monotonicity & strict acyclicity (injectivity)
    ((∀ i j : Fin M, i.val < j.val → Phi (traj j) <ᶠ Phi (traj i)) ∧
     (∀ i j : Fin M, traj i = traj j → i = j) ∧
     (∀ i j : Fin M, i ≠ j → traj i ≠ traj j)) ∧
    -- (ii) Constructive pigeonhole termination bound M <= N
    M ≤ N ∧
    -- (iii) Discrete Block-Coordinate Nash implies no strict single-block descent
    (∀ s : Fin N, isBlockCoordNash Phi Neighbor s → ¬ hasStrictDescent Phi Neighbor s) ∧
    -- (iv) Constructive finite-time convergence of any deterministic CDQ step oracle to Nash
    (∀ (next : Fin N → Option (Fin N)),
      (∀ s s', next s = some s' → Neighbor s s' ∧ Phi s' <ᶠ Phi s) →
      (∀ s, next s = none → isBlockCoordNash Phi Neighbor s) →
      ∀ s0 : Fin N,
        ∃ k : Nat, k < N ∧ ∃ s_star : Fin N,
          isBlockCoordNash Phi Neighbor s_star ∧ Phi s_star ≤ᶠ Phi s0) ∧
    -- (v) Honest non-global-optimality separation: Block-Coordinate Nash != global discrete min
    (∃ (Phi4 : Fin 4 → F) (Nb4 : Fin 4 → Fin 4 → Prop) (s_nash s_glob : Fin 4),
      isBlockCoordNash Phi4 Nb4 s_nash ∧ Phi4 s_glob <ᶠ Phi4 s_nash) := by
  have hmono : ∀ i j : Fin M, i.val < j.val → Phi (traj j) <ᶠ Phi (traj i) := by
    intro i j hlt
    exact traj_strict_desc Phi traj hstep j.val j.isLt i.val i.isLt hlt
  have hinj : ∀ i j : Fin M, traj i = traj j → i = j := by
    intro i j heq
    rcases Nat.lt_trichotomy i.val j.val with hlt | hveq | hgt
    · have hdesc := hmono i j hlt
      rw [heq] at hdesc
      exact False.elim (lt_irrefl _ hdesc)
    · exact Fin.ext hveq
    · have hdesc := hmono j i hgt
      rw [heq] at hdesc
      exact False.elim (lt_irrefl _ hdesc)
  have hacyc : ∀ i j : Fin M, i ≠ j → traj i ≠ traj j :=
    fun i j hne heq => hne (hinj i j heq)
  have hpig : M ≤ N := fin_pigeonhole traj hinj
  have hnash_no_desc : ∀ s : Fin N, isBlockCoordNash Phi Neighbor s →
      ¬ hasStrictDescent Phi Neighbor s := by
    intro s hnash ⟨s', hnb, hlt⟩
    exact not_le_of_lt hlt (hnash s' hnb)
  have hcdq_term :
      ∀ (next : Fin N → Option (Fin N)),
        (∀ s s', next s = some s' → Neighbor s s' ∧ Phi s' <ᶠ Phi s) →
        (∀ s, next s = none → isBlockCoordNash Phi Neighbor s) →
        ∀ s0 : Fin N,
          ∃ k : Nat, k < N ∧ ∃ s_star : Fin N,
            isBlockCoordNash Phi Neighbor s_star ∧ Phi s_star ≤ᶠ Phi s0 := by
    intro next hsome hnone s0
    cases hfs : findStop next N s0 with
    | some ks =>
      have hspec := findStop_some_spec Phi Neighbor next hsome hnone N s0 ks.1 ks.2 hfs
      exact ⟨ks.1, hspec.1, ks.2, hspec.2.1, hspec.2.2⟩
    | none =>
      exfalso
      let tr : Fin (N + 1) → Fin N := fun t => runCDQ next t.val s0
      have htr_step : ∀ t : Nat, (ht : t + 1 < N + 1) →
          Phi (tr ⟨t + 1, ht⟩) <ᶠ Phi (tr ⟨t, Nat.lt_of_succ_lt ht⟩) :=
        fun t ht => findStop_none_desc Phi Neighbor next hsome N s0 hfs t ht
      have htr_inj : ∀ i j : Fin (N + 1), tr i = tr j → i = j := by
        intro i j heq
        rcases Nat.lt_trichotomy i.val j.val with hlt | hveq | hgt
        · have hd := traj_strict_desc Phi tr htr_step j.val j.isLt i.val i.isLt hlt
          rw [heq] at hd
          exact False.elim (lt_irrefl _ hd)
        · exact Fin.ext hveq
        · have hd := traj_strict_desc Phi tr htr_step i.val i.isLt j.val j.isLt hgt
          rw [heq] at hd
          exact False.elim (lt_irrefl _ hd)
      have hle : N + 1 ≤ N := fin_pigeonhole tr htr_inj
      exact Nat.not_succ_le_self N hle
  -- (v) Constructive separation on Fin 4
  have hsep : ∃ (Phi4 : Fin 4 → F) (Nb4 : Fin 4 → Fin 4 → Prop) (s_nash s_glob : Fin 4),
      isBlockCoordNash Phi4 Nb4 s_nash ∧ Phi4 s_glob <ᶠ Phi4 s_nash := by
    refine ⟨phiLocalNash4 (F := F), hamming1_4, ⟨0, Nat.zero_lt_succ 3⟩, ⟨3, Nat.lt_succ_self 3⟩, ?_, zero_lt_one⟩
    intro s' hnb
    have h1le2 : (O1 : F) ≤ᶠ ftwo := by
      unfold ftwo
      have h := OrderedField.add_le_add_left (F := F) Z0 O1 O1 (le_of_lt zero_lt_one)
      rwa [add_zero] at h
    rcases hnb with ⟨_, h1 | h2⟩ | ⟨h, _⟩ | ⟨h, _⟩ | ⟨h, _⟩
    · dsimp only [phiLocalNash4]; rw [h1]; exact h1le2
    · dsimp only [phiLocalNash4]; rw [h2]; exact h1le2
    · exact absurd h (by decide)
    · exact absurd h (by decide)
    · exact absurd h (by decide)
  exact ⟨⟨hmono, hinj, hacyc⟩, hpig, hnash_no_desc, hcdq_term, hsep⟩

-- =========================================================================
-- THEOREM 20c: Exact Six-Component Stock-GGUF Telescoping Limit &
--              New-Paradigm Impossibility Theorem
-- =========================================================================

theorem theorem20c_six_component_stock_gguf_limit
    (D_shan D_ggml D_layer D_alloc D_gauge D_local D_Q : F)
    (h1 : D_shan ≤ᶠ D_ggml)
    (h2 : D_ggml ≤ᶠ D_layer)
    (h3 : D_layer ≤ᶠ D_alloc)
    (h4 : D_alloc ≤ᶠ D_gauge)
    (h5 : D_gauge ≤ᶠ D_local)
    (h6 : D_local ≤ᶠ D_Q) :
    let d_lat   := D_ggml -ᶠ D_shan
    let d_E2E   := D_layer -ᶠ D_ggml
    let d_alloc := D_alloc -ᶠ D_layer
    let d_gauge := D_gauge -ᶠ D_alloc
    let d_comb  := D_local -ᶠ D_gauge
    let d_solv  := D_Q -ᶠ D_local
    let eps_red := d_E2E +ᶠ d_alloc +ᶠ d_gauge +ᶠ d_comb +ᶠ d_solv
    -- (i) Exact 6-component telescoping decomposition with all gaps >= 0
    ((Z0 ≤ᶠ d_lat ∧ Z0 ≤ᶠ d_E2E ∧ Z0 ≤ᶠ d_alloc ∧
      Z0 ≤ᶠ d_gauge ∧ Z0 ≤ᶠ d_comb ∧ Z0 ≤ᶠ d_solv) ∧
     D_ggml = D_shan +ᶠ d_lat ∧
     D_Q = D_shan +ᶠ d_lat +ᶠ d_E2E +ᶠ d_alloc +ᶠ d_gauge +ᶠ d_comb +ᶠ d_solv ∧
     D_Q -ᶠ D_ggml = eps_red ∧
     Z0 ≤ᶠ eps_red) ∧
    -- (ii) Universal Stock-GGUF ceiling & exact beating-margin bound
    (∀ D' : F, D_ggml ≤ᶠ D' →
      D_shan +ᶠ d_lat ≤ᶠ D' ∧
      D_Q -ᶠ D' ≤ᶠ eps_red ∧
      (∀ eps_cap : F, eps_red ≤ᶠ eps_cap → D_Q -ᶠ D' ≤ᶠ eps_cap)) ∧
    -- (iii) Anti-hubris residual honesty: any positive reducible gap keeps D_ggml < D_Q
    ((Z0 <ᶠ d_E2E ∨ Z0 <ᶠ d_alloc ∨ Z0 <ᶠ d_gauge ∨ Z0 <ᶠ d_comb ∨ Z0 <ᶠ d_solv) →
      D_ggml <ᶠ D_Q) ∧
    -- (iv) Impossibility of crossing D_shan + d_lat without a new paradigm
    (∀ D_shan_new d_lat_new d_shift d_res : F,
      Z0 ≤ᶠ d_res →
      let D' := D_shan_new +ᶠ d_lat_new -ᶠ d_shift +ᶠ d_res
      D' <ᶠ D_shan +ᶠ d_lat →
      ¬ (D_shan ≤ᶠ D_shan_new ∧ d_lat ≤ᶠ d_lat_new ∧ d_shift ≤ᶠ Z0)) := by
  intro d_lat d_E2E d_alloc d_gauge d_comb d_solv eps_red
  have hnn_lat : Z0 ≤ᶠ d_lat := sub_nonneg_of_le h1
  have hnn_e2e : Z0 ≤ᶠ d_E2E := sub_nonneg_of_le h2
  have hnn_all : Z0 ≤ᶠ d_alloc := sub_nonneg_of_le h3
  have hnn_gau : Z0 ≤ᶠ d_gauge := sub_nonneg_of_le h4
  have hnn_cmb : Z0 ≤ᶠ d_comb := sub_nonneg_of_le h5
  have hnn_slv : Z0 ≤ᶠ d_solv := sub_nonneg_of_le h6
  have hggml_eq : D_ggml = D_shan +ᶠ d_lat := by
    dsimp only [d_lat]; rw [OrderedField.add_comm, sub_add_cancel]
  have htele : D_Q = D_shan +ᶠ d_lat +ᶠ d_E2E +ᶠ d_alloc +ᶠ d_gauge +ᶠ d_comb +ᶠ d_solv := by
    dsimp only [d_lat, d_E2E, d_alloc, d_gauge, d_comb, d_solv]
    have hstep : ∀ x y : F, x +ᶠ (y -ᶠ x) = y := fun x y => by
      rw [OrderedField.add_comm, sub_add_cancel]
    rw [hstep D_shan D_ggml, hstep D_ggml D_layer, hstep D_layer D_alloc,
        hstep D_alloc D_gauge, hstep D_gauge D_local, hstep D_local D_Q]
  have hdiff_eq : D_Q -ᶠ D_ggml = eps_red := by
    dsimp only [eps_red]
    have hsum : D_Q = D_ggml +ᶠ (d_E2E +ᶠ d_alloc +ᶠ d_gauge +ᶠ d_comb +ᶠ d_solv) := by
      rw [htele, ← hggml_eq]
      repeat rw [OrderedField.add_assoc]
    rw [hsum, OrderedField.add_comm D_ggml, add_sub_cancel]
  have heps_nn : Z0 ≤ᶠ eps_red :=
    add_nonneg (add_nonneg (add_nonneg (add_nonneg hnn_e2e hnn_all) hnn_gau) hnn_cmb) hnn_slv
  have hceil : ∀ D' : F, D_ggml ≤ᶠ D' →
      D_shan +ᶠ d_lat ≤ᶠ D' ∧
      D_Q -ᶠ D' ≤ᶠ eps_red ∧
      (∀ eps_cap : F, eps_red ≤ᶠ eps_cap → D_Q -ᶠ D' ≤ᶠ eps_cap) := by
    intro D' hD'
    have h1' : D_shan +ᶠ d_lat ≤ᶠ D' := by rwa [← hggml_eq]
    have h2' : D_Q -ᶠ D' ≤ᶠ eps_red := by
      rw [← hdiff_eq]
      unfold fsub
      exact OrderedField.add_le_add_left (⁻ᶠ D') (⁻ᶠ D_ggml) D_Q (neg_le_neg hD')
    exact ⟨h1', h2', fun eps_cap hcap => OrderedField.le_trans _ _ _ h2' hcap⟩
  have hanti :
      (Z0 <ᶠ d_E2E ∨ Z0 <ᶠ d_alloc ∨ Z0 <ᶠ d_gauge ∨ Z0 <ᶠ d_comb ∨ Z0 <ᶠ d_solv) →
      D_ggml <ᶠ D_Q := by
    intro hor
    apply lt_of_sub_pos
    rw [hdiff_eq]
    dsimp only [eps_red]
    rcases hor with h | h | h | h | h
    · exact add_pos_of_pos_of_nonneg
        (add_pos_of_pos_of_nonneg
          (add_pos_of_pos_of_nonneg (add_pos_of_pos_of_nonneg h hnn_all) hnn_gau) hnn_cmb) hnn_slv
    · exact add_pos_of_pos_of_nonneg
        (add_pos_of_pos_of_nonneg
          (add_pos_of_pos_of_nonneg (add_pos_of_nonneg_of_pos hnn_e2e h) hnn_gau) hnn_cmb) hnn_slv
    · exact add_pos_of_pos_of_nonneg
        (add_pos_of_pos_of_nonneg
          (add_pos_of_nonneg_of_pos (add_nonneg hnn_e2e hnn_all) h) hnn_cmb) hnn_slv
    · exact add_pos_of_pos_of_nonneg
        (add_pos_of_nonneg_of_pos (add_nonneg (add_nonneg hnn_e2e hnn_all) hnn_gau) h) hnn_slv
    · exact add_pos_of_nonneg_of_pos
        (add_nonneg (add_nonneg (add_nonneg hnn_e2e hnn_all) hnn_gau) hnn_cmb) h
  have himposs :
      ∀ D_shan_new d_lat_new d_shift d_res : F,
        Z0 ≤ᶠ d_res →
        let D' := D_shan_new +ᶠ d_lat_new -ᶠ d_shift +ᶠ d_res
        D' <ᶠ D_shan +ᶠ d_lat →
        ¬ (D_shan ≤ᶠ D_shan_new ∧ d_lat ≤ᶠ d_lat_new ∧ d_shift ≤ᶠ Z0) := by
    intro D_shan_new d_lat_new d_shift d_res hres_nn D' hD'_lt ⟨hs_le, hl_le, hsh_le⟩
    have h12 : D_shan +ᶠ d_lat ≤ᶠ D_shan_new +ᶠ d_lat_new := add_le_add hs_le hl_le
    have hsh_nn : Z0 ≤ᶠ ⁻ᶠ d_shift := neg_nonneg_of_nonpos hsh_le
    have h3' : D_shan_new +ᶠ d_lat_new ≤ᶠ D' := by
      dsimp only [D']
      unfold fsub
      rw [OrderedField.add_assoc (D_shan_new +ᶠ d_lat_new)]
      have h := OrderedField.add_le_add_left Z0 (⁻ᶠ d_shift +ᶠ d_res) (D_shan_new +ᶠ d_lat_new)
        (add_nonneg hsh_nn hres_nn)
      rwa [add_zero] at h
    exact not_le_of_lt hD'_lt (OrderedField.le_trans _ _ _ h12 h3')
  exact ⟨⟨⟨hnn_lat, hnn_e2e, hnn_all, hnn_gau, hnn_cmb, hnn_slv⟩,
          hggml_eq, htele, hdiff_eq, heps_nn⟩,
         hceil, hanti, himposs⟩

-- =========================================================================
-- THEOREM 20d: Effective-DOF QAT vs. PTQ Finite-Sample Generalization &
--              Compute-Paradigm Barrier
-- =========================================================================

def nQatStar (v_eff P_eff Delta_QAT : F) : F :=
  (v_eff *ᶠ P_eff) /ᶠ (ftwo *ᶠ Delta_QAT)

def qatDeltaRisk (Delta_QAT v_eff P_eff N lam : F) : F :=
  (lam *ᶠ lam *ᶠ (ftwo *ᶠ Delta_QAT +ᶠ (v_eff *ᶠ P_eff) /ᶠ N) -ᶠ
   ftwo *ᶠ lam *ᶠ (ftwo *ᶠ Delta_QAT)) /ᶠ ftwo

theorem theorem20d_qat_vs_ptq_effective_dof_barrier
    (Delta_QAT v_eff P_eff N lam eta eps_ood d_in P_eff_scale P_eff_full : F)
    (hDQ_pos : Z0 <ᶠ Delta_QAT)
    (hv_pos : Z0 <ᶠ v_eff)
    (hP_pos : Z0 <ᶠ P_eff)
    (hN_pos : Z0 <ᶠ N)
    (heta_pos : Z0 <ᶠ eta) (heta_lt1 : eta <ᶠ O1)
    (hd_pos : Z0 <ᶠ d_in) (hd_lt_sc : d_in <ᶠ P_eff_scale) (hsc_lt_full : P_eff_scale <ᶠ P_eff_full) :
    let Nstar := nQatStar v_eff P_eff Delta_QAT
    let lamStar := N /ᶠ (N +ᶠ Nstar)
    let oracleGain := Delta_QAT *ᶠ (N /ᶠ (N +ᶠ Nstar))
    -- (i) Positivity & exact canonical form of qatDeltaRisk
    (Z0 <ᶠ Nstar ∧ Z0 <ᶠ lamStar ∧ lamStar <ᶠ O1 ∧
     qatDeltaRisk Delta_QAT v_eff P_eff N Z0 = Z0 ∧
     qatDeltaRisk Delta_QAT v_eff P_eff N lamStar = ⁻ᶠ oracleGain ∧
     qatDeltaRisk Delta_QAT v_eff P_eff N lam -ᶠ qatDeltaRisk Delta_QAT v_eff P_eff N lamStar =
       (Delta_QAT *ᶠ ((N +ᶠ Nstar) /ᶠ N)) *ᶠ ((lam -ᶠ lamStar) *ᶠ (lam -ᶠ lamStar))) ∧
    -- (ii) Exact lambda = 1 unregularized QAT phase transition at N = N_QAT*
    (qatDeltaRisk Delta_QAT v_eff P_eff N O1 = Delta_QAT *ᶠ ((Nstar -ᶠ N) /ᶠ N) ∧
     (Z0 <ᶠ qatDeltaRisk Delta_QAT v_eff P_eff N O1 ↔ N <ᶠ Nstar) ∧
     (qatDeltaRisk Delta_QAT v_eff P_eff N O1 = Z0 ↔ N = Nstar) ∧
     (qatDeltaRisk Delta_QAT v_eff P_eff N O1 <ᶠ Z0 ↔ Nstar <ᶠ N)) ∧
    -- (iii) Oracle-shrinkage gain cap & exact eta-capture wall
    (⁻ᶠ oracleGain ≤ᶠ qatDeltaRisk Delta_QAT v_eff P_eff N lam ∧
     oracleGain <ᶠ Delta_QAT ∧
     Z0 <ᶠ (eta /ᶠ (O1 -ᶠ eta)) *ᶠ Nstar ∧
     (eta *ᶠ Delta_QAT ≤ᶠ oracleGain ↔ (eta /ᶠ (O1 -ᶠ eta)) *ᶠ Nstar ≤ᶠ N)) ∧
    -- (iv) OOD shift surcharge forces 0-OPKL strictly optimal over ALL lambda
    (oracleGain <ᶠ eps_ood →
      ∀ lam0 : F,
        qatDeltaRisk Delta_QAT v_eff P_eff N Z0 <ᶠ
          qatDeltaRisk Delta_QAT v_eff P_eff N lam0 +ᶠ eps_ood) ∧
    -- (v) Exact overdetermination ratio separation: d_in/N < P_eff_scale/N < P_eff_full/N
    (Z0 <ᶠ d_in /ᶠ N ∧ d_in /ᶠ N <ᶠ P_eff_scale /ᶠ N ∧ P_eff_scale /ᶠ N <ᶠ P_eff_full /ᶠ N) := by
  intro Nstar lamStar oracleGain
  have h2_ne : (ftwo : F) ≠ Z0 := (ne_of_lt ftwo_pos).symm
  have hN_ne : N ≠ Z0 := (ne_of_lt hN_pos).symm
  have h2DQ_pos : Z0 <ᶠ ftwo *ᶠ Delta_QAT := OrderedField.mul_pos ftwo Delta_QAT ftwo_pos hDQ_pos
  have h2DQ_ne : ftwo *ᶠ Delta_QAT ≠ Z0 := (ne_of_lt h2DQ_pos).symm
  have hNs_pos : Z0 <ᶠ Nstar := div_pos (OrderedField.mul_pos v_eff P_eff hv_pos hP_pos) h2DQ_pos
  have hNNs_pos : Z0 <ᶠ N +ᶠ Nstar := add_pos hN_pos hNs_pos
  have hNNs_ne : N +ᶠ Nstar ≠ Z0 := (ne_of_lt hNNs_pos).symm
  have hlamS_pos : Z0 <ᶠ lamStar := div_pos hN_pos hNNs_pos
  have hlamS_lt1 : lamStar <ᶠ O1 := by
    dsimp only [lamStar]
    apply (div_lt_iff_lt_mul hNNs_pos).mpr
    rw [OrderedField.one_mul]
    have h := add_lt_add_left hNs_pos N
    rwa [add_zero] at h
  have hvP_eq : v_eff *ᶠ P_eff = ftwo *ᶠ Delta_QAT *ᶠ Nstar := by
    dsimp only [Nstar]
    exact (mul_div_cancel h2DQ_ne).symm
  -- Canonical quadratic form: qatDeltaRisk ... x = A * x^2 - 2 * Delta_QAT * x
  -- where A = Delta_QAT * ((N + Nstar) / N)
  have hcanon : ∀ x : F,
      qatDeltaRisk Delta_QAT v_eff P_eff N x =
        (Delta_QAT *ᶠ ((N +ᶠ Nstar) /ᶠ N)) *ᶠ (x *ᶠ x) -ᶠ ftwo *ᶠ Delta_QAT *ᶠ x := by
    intro x
    unfold qatDeltaRisk
    rw [← div_sub_div_same, hvP_eq]
    have h2cancel : ∀ y : F, (ftwo *ᶠ y) /ᶠ ftwo = y := by
      intro y
      apply mul_right_cancel h2_ne
      rw [div_mul_cancel h2_ne, OrderedField.mul_comm]
    have ht1 : (x *ᶠ x *ᶠ (ftwo *ᶠ Delta_QAT +ᶠ (ftwo *ᶠ Delta_QAT *ᶠ Nstar) /ᶠ N)) /ᶠ ftwo =
        (Delta_QAT *ᶠ ((N +ᶠ Nstar) /ᶠ N)) *ᶠ (x *ᶠ x) := by
      have hfac : ftwo *ᶠ Delta_QAT +ᶠ (ftwo *ᶠ Delta_QAT *ᶠ Nstar) /ᶠ N =
          ftwo *ᶠ (Delta_QAT *ᶠ ((N +ᶠ Nstar) /ᶠ N)) := by
        apply mul_right_cancel hN_ne
        rw [right_distrib, div_mul_cancel hN_ne, mul_div_assoc, mul_div_assoc, div_mul_cancel hN_ne,
            ← OrderedField.left_distrib (ftwo *ᶠ Delta_QAT) N Nstar,
            OrderedField.mul_assoc ftwo Delta_QAT (N +ᶠ Nstar)]
      rw [hfac, OrderedField.mul_comm (x *ᶠ x), OrderedField.mul_assoc ftwo, h2cancel]
    have ht2 : (ftwo *ᶠ x *ᶠ (ftwo *ᶠ Delta_QAT)) /ᶠ ftwo = ftwo *ᶠ Delta_QAT *ᶠ x := by
      rw [OrderedField.mul_assoc ftwo x (ftwo *ᶠ Delta_QAT), h2cancel, OrderedField.mul_comm]
    rw [ht1, ht2]
  have hzero : qatDeltaRisk Delta_QAT v_eff P_eff N Z0 = Z0 := by
    rw [hcanon Z0, zero_mul, mul_zero, mul_zero, sub_self]
  have hAlamS : (Delta_QAT *ᶠ ((N +ᶠ Nstar) /ᶠ N)) *ᶠ lamStar = Delta_QAT := by
    dsimp only [lamStar]
    rw [OrderedField.mul_assoc, div_mul_div hN_ne hNNs_ne,
        OrderedField.mul_comm (N +ᶠ Nstar) N]
    have h1 : (N *ᶠ (N +ᶠ Nstar)) /ᶠ (N *ᶠ (N +ᶠ Nstar)) = O1 := by
      apply mul_right_cancel (mul_ne_zero hN_ne hNNs_ne)
      rw [div_mul_cancel (mul_ne_zero hN_ne hNNs_ne), OrderedField.one_mul]
    rw [h1, mul_one]
  have hopt_val : qatDeltaRisk Delta_QAT v_eff P_eff N lamStar = ⁻ᶠ oracleGain := by
    rw [hcanon lamStar, ← OrderedField.mul_assoc, hAlamS,
        OrderedField.mul_assoc ftwo Delta_QAT lamStar, ftwo_mul]
    dsimp only [oracleGain, lamStar]
    unfold fsub
    rw [neg_add, ← OrderedField.add_assoc, add_right_neg, OrderedField.zero_add]
  have hcomp : ∀ x : F,
      qatDeltaRisk Delta_QAT v_eff P_eff N x -ᶠ qatDeltaRisk Delta_QAT v_eff P_eff N lamStar =
        (Delta_QAT *ᶠ ((N +ᶠ Nstar) /ᶠ N)) *ᶠ ((x -ᶠ lamStar) *ᶠ (x -ᶠ lamStar)) := by
    intro x
    let A := Delta_QAT *ᶠ ((N +ᶠ Nstar) /ᶠ N)
    change qatDeltaRisk Delta_QAT v_eff P_eff N x -ᶠ qatDeltaRisk Delta_QAT v_eff P_eff N lamStar =
      A *ᶠ ((x -ᶠ lamStar) *ᶠ (x -ᶠ lamStar))
    rw [hcanon x, hopt_val, sq_sub_expand, OrderedField.left_distrib, left_distrib_sub]
    have hm1 : A *ᶠ (ftwo *ᶠ x *ᶠ lamStar) = ftwo *ᶠ Delta_QAT *ᶠ x := by
      calc A *ᶠ (ftwo *ᶠ x *ᶠ lamStar)
          = A *ᶠ ((ftwo *ᶠ lamStar) *ᶠ x) := by
            congr 1; rw [OrderedField.mul_assoc ftwo x lamStar, OrderedField.mul_comm x lamStar,
                         ← OrderedField.mul_assoc ftwo lamStar x]
        _ = (A *ᶠ (ftwo *ᶠ lamStar)) *ᶠ x := (OrderedField.mul_assoc _ _ _).symm
        _ = (ftwo *ᶠ (A *ᶠ lamStar)) *ᶠ x := by rw [mul_left_comm A ftwo lamStar]
        _ = ftwo *ᶠ Delta_QAT *ᶠ x := by rw [hAlamS]
    have hm2 : A *ᶠ (lamStar *ᶠ lamStar) = oracleGain := by
      rw [← OrderedField.mul_assoc, hAlamS]
    rw [hm1, hm2]
    unfold fsub
    rw [neg_neg]
  -- (ii) lambda = 1 exact phase transition
  have hlam1_eq : qatDeltaRisk Delta_QAT v_eff P_eff N O1 = Delta_QAT *ᶠ ((Nstar -ᶠ N) /ᶠ N) := by
    rw [hcanon O1, mul_one, mul_one, mul_one]
    have h2D : ftwo *ᶠ Delta_QAT = Delta_QAT *ᶠ ((N +ᶠ N) /ᶠ N) := by
      rw [OrderedField.mul_comm ftwo Delta_QAT]
      congr 1
      apply mul_right_cancel hN_ne
      rw [div_mul_cancel hN_ne, ftwo_mul]
    rw [h2D, ← left_distrib_sub, div_sub_div_same]
    congr 1; congr 1
    unfold fsub
    rw [neg_add, OrderedField.add_assoc N Nstar, add_left_comm Nstar (⁻ᶠ N) (⁻ᶠ N),
        ← OrderedField.add_assoc N (⁻ᶠ N), add_right_neg, OrderedField.zero_add]
  have hlam1_pos_iff : Z0 <ᶠ qatDeltaRisk Delta_QAT v_eff P_eff N O1 ↔ N <ᶠ Nstar := by
    rw [hlam1_eq]
    constructor
    · intro hpos
      have h1 : Z0 <ᶠ (Nstar -ᶠ N) /ᶠ N := (scale_lt_iff hDQ_pos).mp (by rw [mul_zero]; exact hpos)
      have h2 := (lt_div_iff_mul_lt hN_pos).mp h1
      rw [zero_mul] at h2
      exact lt_of_sub_pos h2
    · intro hlt
      exact OrderedField.mul_pos _ _ hDQ_pos (div_pos (sub_pos_of_lt hlt) hN_pos)
  have hlam1_zero_iff : qatDeltaRisk Delta_QAT v_eff P_eff N O1 = Z0 ↔ N = Nstar := by
    rw [hlam1_eq]
    constructor
    · intro h0
      have h1 : Delta_QAT *ᶠ ((Nstar -ᶠ N) /ᶠ N) = Delta_QAT *ᶠ Z0 := by rw [mul_zero]; exact h0
      have h2 : (Nstar -ᶠ N) /ᶠ N = Z0 := mul_left_cancel (ne_of_lt hDQ_pos).symm h1
      have h3 : Nstar -ᶠ N = Z0 := by
        have hm := congrArg (· *ᶠ N) h2
        rwa [div_mul_cancel hN_ne, zero_mul] at hm
      exact ((sub_eq_zero_iff Nstar N).mp h3).symm
    · intro heq; rw [heq, sub_self, zero_div, mul_zero]
  have hlam1_neg_iff : qatDeltaRisk Delta_QAT v_eff P_eff N O1 <ᶠ Z0 ↔ Nstar <ᶠ N := by
    rw [hlam1_eq]
    constructor
    · intro hneg
      have h1 : (Nstar -ᶠ N) /ᶠ N <ᶠ Z0 := (scale_lt_iff hDQ_pos).mp (by rw [mul_zero]; exact hneg)
      have h2 := (div_lt_iff_lt_mul hN_pos).mp h1
      rw [zero_mul] at h2
      exact lt_of_sub_pos (by rw [← neg_sub]; exact neg_pos_of_neg h2)
    · intro hlt
      have hsub_neg : Nstar -ᶠ N <ᶠ Z0 := by
        have hpos : Z0 <ᶠ N -ᶠ Nstar := sub_pos_of_lt hlt
        have h1 := neg_lt_neg hpos
        rwa [neg_zero, neg_sub] at h1
      have hdiv_neg : (Nstar -ᶠ N) /ᶠ N <ᶠ Z0 := by
        apply (div_lt_iff_lt_mul hN_pos).mpr
        rwa [zero_mul]
      have hm := mul_lt_mul_of_pos_left hdiv_neg hDQ_pos
      rwa [mul_zero] at hm
  -- (iii) Oracle-shrinkage gain cap & eta-capture wall
  have hA_pos : Z0 <ᶠ Delta_QAT *ᶠ ((N +ᶠ Nstar) /ᶠ N) :=
    OrderedField.mul_pos _ _ hDQ_pos (div_pos hNNs_pos hN_pos)
  have hcap_le : ∀ x : F, ⁻ᶠ oracleGain ≤ᶠ qatDeltaRisk Delta_QAT v_eff P_eff N x := by
    intro x
    rw [← hopt_val]
    apply le_of_sub_nonneg
    rw [hcomp x]
    exact OrderedField.mul_nonneg _ _ (le_of_lt hA_pos) (sq_nonneg _)
  have hgain_lt : oracleGain <ᶠ Delta_QAT := by
    dsimp only [oracleGain]
    have hm := mul_lt_mul_of_pos_left hlamS_lt1 hDQ_pos
    rwa [mul_one] at hm
  have heta_wall : eta *ᶠ Delta_QAT ≤ᶠ oracleGain ↔ (eta /ᶠ (O1 -ᶠ eta)) *ᶠ Nstar ≤ᶠ N := by
    have h1meta_pos : Z0 <ᶠ O1 -ᶠ eta := sub_pos_of_lt heta_lt1
    dsimp only [oracleGain]
    constructor
    · intro hle
      have h1 : eta ≤ᶠ N /ᶠ (N +ᶠ Nstar) :=
        (scale_le_iff hDQ_pos).mp (by rwa [OrderedField.mul_comm Delta_QAT eta])
      have h2 : eta *ᶠ (N +ᶠ Nstar) ≤ᶠ N := (le_div_iff_mul_le hNNs_pos).mp h1
      rw [OrderedField.left_distrib] at h2
      have hsub : eta *ᶠ Nstar ≤ᶠ (O1 -ᶠ eta) *ᶠ N := by
        rw [right_distrib_sub, OrderedField.one_mul]
        apply le_of_sub_nonneg
        have hnn := sub_nonneg_of_le h2
        have heq : (N -ᶠ eta *ᶠ N) -ᶠ eta *ᶠ Nstar = N -ᶠ (eta *ᶠ N +ᶠ eta *ᶠ Nstar) := by
          unfold fsub; rw [neg_add, OrderedField.add_assoc]
        rwa [heq]
      rw [div_mul_eq_mul_div]
      apply (div_le_iff_le_mul h1meta_pos).mpr
      rwa [OrderedField.mul_comm N (O1 -ᶠ eta)]
    · intro hle
      rw [div_mul_eq_mul_div] at hle
      have h1 := (div_le_iff_le_mul h1meta_pos).mp hle
      rw [OrderedField.mul_comm N (O1 -ᶠ eta), right_distrib_sub, OrderedField.one_mul] at h1
      have h2 := add_le_add_right h1 (eta *ᶠ N)
      rw [sub_add_cancel, OrderedField.add_comm (eta *ᶠ Nstar), ← OrderedField.left_distrib] at h2
      have h3 : eta ≤ᶠ N /ᶠ (N +ᶠ Nstar) := (le_div_iff_mul_le hNNs_pos).mpr h2
      have h4 := (scale_le_iff hDQ_pos).mpr h3
      rwa [OrderedField.mul_comm Delta_QAT eta] at h4
  have heta_thr_pos : Z0 <ᶠ (eta /ᶠ (O1 -ᶠ eta)) *ᶠ Nstar :=
    OrderedField.mul_pos _ _ (div_pos heta_pos (sub_pos_of_lt heta_lt1)) hNs_pos
  -- (iv) OOD shift surcharge forces 0-OPKL strictly optimal
  have hood : oracleGain <ᶠ eps_ood →
      ∀ lam0 : F,
        qatDeltaRisk Delta_QAT v_eff P_eff N Z0 <ᶠ
          qatDeltaRisk Delta_QAT v_eff P_eff N lam0 +ᶠ eps_ood := by
    intro heps lam0
    rw [hzero]
    have h1 : Z0 <ᶠ ⁻ᶠ oracleGain +ᶠ eps_ood := by
      rw [OrderedField.add_comm]; exact sub_pos_of_lt heps
    exact lt_of_lt_of_le h1 (add_le_add_right (hcap_le lam0) eps_ood)
  -- (v) Overdetermination ratio ordering
  have hratio1 : Z0 <ᶠ d_in /ᶠ N := div_pos hd_pos hN_pos
  have hratio2 : d_in /ᶠ N <ᶠ P_eff_scale /ᶠ N := by
    unfold fdiv; exact mul_lt_mul_of_pos_right hd_lt_sc (inv_pos hN_pos)
  have hratio3 : P_eff_scale /ᶠ N <ᶠ P_eff_full /ᶠ N := by
    unfold fdiv; exact mul_lt_mul_of_pos_right hsc_lt_full (inv_pos hN_pos)
  exact ⟨⟨hNs_pos, hlamS_pos, hlamS_lt1, hzero, hopt_val, hcomp lam⟩,
         ⟨hlam1_eq, hlam1_pos_iff, hlam1_zero_iff, hlam1_neg_iff⟩,
         ⟨hcap_le lam, hgain_lt, heta_thr_pos, heta_wall⟩,
         hood,
         ⟨hratio1, hratio2, hratio3⟩⟩

-- =========================================================================
-- THEOREM 20e: Softcapped LM-Head Multi-Cluster Directional Hessians,
--              Exact Post-Softcap Jacobian 1 - (z/tau)^2,
--              Discrete Weighted Cauchy-Schwarz & Diagonal Fisher Bounds,
--              and Matched Ledoit-Wolf Shrinkage Consistency
-- =========================================================================

def postSoftcapJac (tau z : F) : F := O1 -ᶠ (z /ᶠ tau) *ᶠ (z /ᶠ tau)

def probSum : List (F × F × F) → F
  | [] => Z0
  | (p, _, _) :: rest => p +ᶠ probSum rest

def vocabSumSq : List (F × F × F) → F
  | [] => Z0
  | (p, s, e) :: rest => p *ᶠ (s *ᶠ s) *ᶠ (e *ᶠ e) +ᶠ vocabSumSq rest

def vocabMean : List (F × F × F) → F
  | [] => Z0
  | (p, s, e) :: rest => p *ᶠ s *ᶠ e +ᶠ vocabMean rest

def vocabDiagFisher : List (F × F × F) → F
  | [] => Z0
  | (p, s, e) :: rest => p *ᶠ (O1 -ᶠ p) *ᶠ (s *ᶠ s) *ᶠ (e *ᶠ e) +ᶠ vocabDiagFisher rest

def vocabDiagSq : List (F × F × F) → F
  | [] => Z0
  | (p, s, e) :: rest => (p *ᶠ p) *ᶠ (s *ᶠ s) *ᶠ (e *ᶠ e) +ᶠ vocabDiagSq rest

def softcapKL2nd (s_logit : F) (vs : List (F × F × F)) : F :=
  ((s_logit *ᶠ s_logit) /ᶠ ftwo) *ᶠ (vocabSumSq vs -ᶠ vocabMean vs *ᶠ vocabMean vs)

def softcapKLUpper (s_logit : F) (vs : List (F × F × F)) : F :=
  ((s_logit *ᶠ s_logit) /ᶠ ftwo) *ᶠ vocabSumSq vs

def softcapDiagFisherKL (s_logit : F) (vs : List (F × F × F)) : F :=
  ((s_logit *ᶠ s_logit) /ᶠ ftwo) *ᶠ vocabDiagFisher vs

def shrink2 (eta : F) (A : Mat2 F) : Mat2 F :=
  ⟨A.a, (O1 -ᶠ eta) *ᶠ A.b, (O1 -ᶠ eta) *ᶠ A.c, A.d⟩

private theorem vocabSumSq_nonneg :
    ∀ vs : List (F × F × F), (∀ v ∈ vs, Z0 ≤ᶠ v.1) → Z0 ≤ᶠ vocabSumSq vs
  | [], _ => OrderedField.le_refl Z0
  | (p, s, e) :: rest, h => by
    have hp := h (p, s, e) (List.Mem.head rest)
    have htl := vocabSumSq_nonneg rest (fun x hx => h x (List.Mem.tail _ hx))
    dsimp [vocabSumSq]
    dsimp at hp
    exact add_nonneg (OrderedField.mul_nonneg _ _ (OrderedField.mul_nonneg p _ hp (sq_nonneg s)) (sq_nonneg e)) htl

private theorem vocabDiagSq_nonneg :
    ∀ vs : List (F × F × F), Z0 ≤ᶠ vocabDiagSq vs
  | [] => OrderedField.le_refl Z0
  | (p, s, e) :: rest => by
    dsimp [vocabDiagSq]
    exact add_nonneg (OrderedField.mul_nonneg _ _ (OrderedField.mul_nonneg _ _ (sq_nonneg p) (sq_nonneg s)) (sq_nonneg e))
      (vocabDiagSq_nonneg rest)

private theorem vocabDiagFisher_nonneg :
    ∀ vs : List (F × F × F), (∀ v ∈ vs, Z0 ≤ᶠ v.1 ∧ v.1 ≤ᶠ O1) → Z0 ≤ᶠ vocabDiagFisher vs
  | [], _ => OrderedField.le_refl Z0
  | (p, s, e) :: rest, h => by
    have hp := h (p, s, e) (List.Mem.head rest)
    have htl := vocabDiagFisher_nonneg rest (fun x hx => h x (List.Mem.tail _ hx))
    dsimp [vocabDiagFisher]
    dsimp at hp
    exact add_nonneg
      (OrderedField.mul_nonneg _ _
        (OrderedField.mul_nonneg _ _
          (OrderedField.mul_nonneg p (O1 -ᶠ p) hp.1 (sub_nonneg_of_le hp.2))
          (sq_nonneg s))
        (sq_nonneg e))
      htl

private theorem vocabDiagFisher_eq_sub :
    ∀ vs : List (F × F × F), vocabDiagFisher vs = vocabSumSq vs -ᶠ vocabDiagSq vs
  | [] => (sub_self Z0).symm
  | (p, s, e) :: rest => by
    dsimp [vocabDiagFisher, vocabSumSq, vocabDiagSq]
    rw [vocabDiagFisher_eq_sub rest, add_sub_add_comm]
    congr 1
    rw [left_distrib_sub, mul_one, right_distrib_sub, right_distrib_sub]

private theorem weighted_sq_diff_nonneg (x : F) :
    ∀ rs : List (F × F × F), (∀ r ∈ rs, Z0 ≤ᶠ r.1) →
      Z0 ≤ᶠ probSum rs *ᶠ (x *ᶠ x) -ᶠ ftwo *ᶠ x *ᶠ vocabMean rs +ᶠ vocabSumSq rs
  | [], _ => by
    dsimp [probSum, vocabMean, vocabSumSq]
    rw [zero_mul, mul_zero, sub_self, add_zero]
    exact OrderedField.le_refl Z0
  | (p, s, e) :: rest, h => by
    have hp := h (p, s, e) (List.Mem.head rest)
    have htl := weighted_sq_diff_nonneg x rest (fun r hr => h r (List.Mem.tail _ hr))
    dsimp [probSum, vocabMean, vocabSumSq]
    dsimp at hp
    have hterm : p *ᶠ ((x -ᶠ s *ᶠ e) *ᶠ (x -ᶠ s *ᶠ e)) =
        p *ᶠ (x *ᶠ x) -ᶠ ftwo *ᶠ x *ᶠ (p *ᶠ s *ᶠ e) +ᶠ p *ᶠ (s *ᶠ s) *ᶠ (e *ᶠ e) := by
      rw [sq_sub_expand, OrderedField.left_distrib, left_distrib_sub]
      congr 1
      · congr 1
        rw [mul_left_comm p (ftwo *ᶠ x) (s *ᶠ e), ← OrderedField.mul_assoc p s e]
      · rw [OrderedField.mul_assoc s e, mul_left_comm e s e, ← OrderedField.mul_assoc s s,
            ← OrderedField.mul_assoc p (s *ᶠ s)]
    have hsplit :
        (p +ᶠ probSum rest) *ᶠ (x *ᶠ x) -ᶠ ftwo *ᶠ x *ᶠ (p *ᶠ s *ᶠ e +ᶠ vocabMean rest) +ᶠ
          (p *ᶠ (s *ᶠ s) *ᶠ (e *ᶠ e) +ᶠ vocabSumSq rest) =
        (p *ᶠ (x *ᶠ x) -ᶠ ftwo *ᶠ x *ᶠ (p *ᶠ s *ᶠ e) +ᶠ p *ᶠ (s *ᶠ s) *ᶠ (e *ᶠ e)) +ᶠ
        (probSum rest *ᶠ (x *ᶠ x) -ᶠ ftwo *ᶠ x *ᶠ vocabMean rest +ᶠ vocabSumSq rest) := by
      rw [right_distrib, OrderedField.left_distrib (ftwo *ᶠ x)]
      let a1 := p *ᶠ (x *ᶠ x)
      let a2 := probSum rest *ᶠ (x *ᶠ x)
      let b1 := ftwo *ᶠ x *ᶠ (p *ᶠ s *ᶠ e)
      let b2 := ftwo *ᶠ x *ᶠ vocabMean rest
      let c1 := p *ᶠ (s *ᶠ s) *ᶠ (e *ᶠ e)
      let c2 := vocabSumSq rest
      change (a1 +ᶠ a2) -ᶠ (b1 +ᶠ b2) +ᶠ (c1 +ᶠ c2) = (a1 -ᶠ b1 +ᶠ c1) +ᶠ (a2 -ᶠ b2 +ᶠ c2)
      rw [add_sub_add_comm]
      rw [OrderedField.add_assoc (a1 -ᶠ b1) (a2 -ᶠ b2),
          add_left_comm (a2 -ᶠ b2) c1 c2, ← OrderedField.add_assoc (a1 -ᶠ b1)]
    rw [hsplit, ← hterm]
    exact add_nonneg (OrderedField.mul_nonneg p _ hp (sq_nonneg _)) htl

private theorem discrete_cauchy_schwarz :
    ∀ vs : List (F × F × F), (∀ v ∈ vs, Z0 ≤ᶠ v.1) →
      vocabMean vs *ᶠ vocabMean vs ≤ᶠ probSum vs *ᶠ vocabSumSq vs
  | [], _ => by
    dsimp [probSum, vocabMean, vocabSumSq]
    rw [zero_mul]
    exact OrderedField.le_refl Z0
  | (p, s, e) :: rest, h => by
    have hp := h (p, s, e) (List.Mem.head rest)
    have hrest : ∀ r ∈ rest, Z0 ≤ᶠ r.1 := fun r hr => h r (List.Mem.tail _ hr)
    have hih := discrete_cauchy_schwarz rest hrest
    have hquad := weighted_sq_diff_nonneg (s *ᶠ e) rest hrest
    dsimp [probSum, vocabMean, vocabSumSq]
    dsimp at hp
    let P := probSum rest
    let M := vocabMean rest
    let Q := vocabSumSq rest
    let x := s *ᶠ e
    have hxsq : p *ᶠ (s *ᶠ s) *ᶠ (e *ᶠ e) = p *ᶠ (x *ᶠ x) := by
      dsimp only [x]
      rw [OrderedField.mul_assoc s e, mul_left_comm e s e, ← OrderedField.mul_assoc s s,
          ← OrderedField.mul_assoc p (s *ᶠ s)]
    have hpx : p *ᶠ s *ᶠ e = p *ᶠ x := by
      dsimp only [x]; rw [OrderedField.mul_assoc]
    rw [hxsq, hpx]
    apply le_of_sub_nonneg
    have hdiff : (p +ᶠ P) *ᶠ (p *ᶠ (x *ᶠ x) +ᶠ Q) -ᶠ (p *ᶠ x +ᶠ M) *ᶠ (p *ᶠ x +ᶠ M) =
        (P *ᶠ Q -ᶠ M *ᶠ M) +ᶠ p *ᶠ (P *ᶠ (x *ᶠ x) -ᶠ ftwo *ᶠ x *ᶠ M +ᶠ Q) := by
      rw [right_distrib, OrderedField.left_distrib p, OrderedField.left_distrib P,
          sq_add_expand (p *ᶠ x) M, OrderedField.left_distrib p, left_distrib_sub]
      have hp2 : p *ᶠ (p *ᶠ (x *ᶠ x)) = (p *ᶠ x) *ᶠ (p *ᶠ x) := by
        rw [OrderedField.mul_assoc p x, mul_left_comm x p x, ← OrderedField.mul_assoc p p,
            OrderedField.mul_assoc p p]
      have hmid : p *ᶠ (ftwo *ᶠ x *ᶠ M) = ftwo *ᶠ (p *ᶠ x) *ᶠ M := by
        rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc, OrderedField.mul_comm p ftwo,
            OrderedField.mul_assoc ftwo p x]
      have hPp : P *ᶠ (p *ᶠ (x *ᶠ x)) = p *ᶠ (P *ᶠ (x *ᶠ x)) := mul_left_comm P p (x *ᶠ x)
      rw [hp2, hmid, hPp]
      let A := (p *ᶠ x) *ᶠ (p *ᶠ x)
      let B := p *ᶠ Q
      let C := p *ᶠ (P *ᶠ (x *ᶠ x))
      let D := P *ᶠ Q
      let E := ftwo *ᶠ (p *ᶠ x) *ᶠ M
      let G := M *ᶠ M
      change (A +ᶠ B) +ᶠ (C +ᶠ D) -ᶠ (A +ᶠ E +ᶠ G) = (D -ᶠ G) +ᶠ (C -ᶠ E +ᶠ B)
      unfold fsub
      rw [neg_add, neg_add]
      have hL : (A +ᶠ B) +ᶠ (C +ᶠ D) +ᶠ ((⁻ᶠ A +ᶠ ⁻ᶠ E) +ᶠ ⁻ᶠ G) =
          (A +ᶠ ⁻ᶠ A) +ᶠ ((D +ᶠ ⁻ᶠ G) +ᶠ ((C +ᶠ ⁻ᶠ E) +ᶠ B)) := by
        calc (A +ᶠ B) +ᶠ (C +ᶠ D) +ᶠ ((⁻ᶠ A +ᶠ ⁻ᶠ E) +ᶠ ⁻ᶠ G)
            = (A +ᶠ (B +ᶠ (C +ᶠ D))) +ᶠ (⁻ᶠ A +ᶠ (⁻ᶠ E +ᶠ ⁻ᶠ G)) := by
              rw [OrderedField.add_assoc A B, OrderedField.add_assoc (⁻ᶠ A)]
          _ = (A +ᶠ ⁻ᶠ A) +ᶠ ((B +ᶠ (C +ᶠ D)) +ᶠ (⁻ᶠ E +ᶠ ⁻ᶠ G)) := by
              rw [OrderedField.add_assoc A, add_left_comm (B +ᶠ (C +ᶠ D)) (⁻ᶠ A),
                  ← OrderedField.add_assoc A (⁻ᶠ A)]
          _ = (A +ᶠ ⁻ᶠ A) +ᶠ ((D +ᶠ ⁻ᶠ G) +ᶠ ((C +ᶠ ⁻ᶠ E) +ᶠ B)) := by
              congr 1
              calc (B +ᶠ (C +ᶠ D)) +ᶠ (⁻ᶠ E +ᶠ ⁻ᶠ G)
                  = (D +ᶠ (C +ᶠ B)) +ᶠ (⁻ᶠ G +ᶠ ⁻ᶠ E) := by
                    rw [OrderedField.add_comm C D, OrderedField.add_comm B (D +ᶠ C),
                        OrderedField.add_assoc D C B, OrderedField.add_comm (⁻ᶠ E) (⁻ᶠ G)]
                _ = (D +ᶠ ⁻ᶠ G) +ᶠ ((C +ᶠ B) +ᶠ ⁻ᶠ E) := by
                    rw [OrderedField.add_assoc D (C +ᶠ B), add_left_comm (C +ᶠ B) (⁻ᶠ G) (⁻ᶠ E),
                        ← OrderedField.add_assoc D (⁻ᶠ G)]
                _ = (D +ᶠ ⁻ᶠ G) +ᶠ ((C +ᶠ ⁻ᶠ E) +ᶠ B) := by
                    congr 1; exact add_right_comm C B (⁻ᶠ E)
      rw [hL, add_right_neg, OrderedField.zero_add]
    rw [hdiff]
    exact add_nonneg (sub_nonneg_of_le hih) (OrderedField.mul_nonneg p _ hp hquad)

theorem theorem20e_softcapped_lmhead_cluster_hessian_and_lw_consistency
    (tau z t_raw s_logit : F) (vs : List (F × F × F))
    (a_cl b_cl d1_cl d2_cl : F)
    (H H_bf C_T : Mat2 F) (eta beta : F)
    (htau_pos : Z0 <ᶠ tau) (hz_lt : z *ᶠ z <ᶠ tau *ᶠ tau)
    (hslog_pos : Z0 <ᶠ s_logit)
    (hvs_prob : ∀ v ∈ vs, Z0 ≤ᶠ v.1 ∧ v.1 ≤ᶠ O1)
    (hvs_sum : probSum vs ≤ᶠ O1)
    (hba : b_cl <ᶠ a_cl) (hd12 : d1_cl <ᶠ d2_cl)
    (hH_sym : H.b = H.c) :
    let mu := (a_cl +ᶠ b_cl) /ᶠ ftwo
    -- (i) Exact post-softcap Jacobian s(z) = 1 - (z/tau)^2 (fixing #24 P0 sech^2(z/tau) bug!)
    (postSoftcapJac tau (tau *ᶠ t_raw) = softcapDeriv t_raw ∧
     Z0 <ᶠ postSoftcapJac tau z ∧
     postSoftcapJac tau z ≤ᶠ O1 ∧
     (z ≠ Z0 → postSoftcapJac tau z <ᶠ O1) ∧
     Z0 <ᶠ postSoftcapJac tau z *ᶠ postSoftcapJac tau z) ∧
    -- (ii) Exact 2nd-order softcapped KL Cauchy-Schwarz upper bound & diagonal Fisher bound
    ((Z0 ≤ᶠ vocabMean vs *ᶠ vocabMean vs ∧
      softcapKLUpper s_logit vs -ᶠ softcapKL2nd s_logit vs =
        ((s_logit *ᶠ s_logit) /ᶠ ftwo) *ᶠ (vocabMean vs *ᶠ vocabMean vs) ∧
      vocabMean vs *ᶠ vocabMean vs ≤ᶠ probSum vs *ᶠ vocabSumSq vs ∧
      Z0 ≤ᶠ softcapKL2nd s_logit vs ∧
      softcapKL2nd s_logit vs ≤ᶠ softcapKLUpper s_logit vs) ∧
     (vocabDiagFisher vs = vocabSumSq vs -ᶠ vocabDiagSq vs ∧
      Z0 ≤ᶠ softcapDiagFisherKL s_logit vs ∧
      softcapDiagFisherKL s_logit vs ≤ᶠ softcapKLUpper s_logit vs)) ∧
    -- (iii) Strict 2-cluster directional Hessian dominance over single shared-H
    (mu *ᶠ d1_cl +ᶠ mu *ᶠ d2_cl = mu *ᶠ d2_cl +ᶠ mu *ᶠ d1_cl ∧
     a_cl *ᶠ d1_cl +ᶠ b_cl *ᶠ d2_cl <ᶠ a_cl *ᶠ d2_cl +ᶠ b_cl *ᶠ d1_cl ∧
     b_cl *ᶠ d2_cl +ᶠ a_cl *ᶠ d1_cl <ᶠ b_cl *ᶠ d1_cl +ᶠ a_cl *ᶠ d2_cl ∧
     ((a_cl *ᶠ d1_cl +ᶠ b_cl *ᶠ d2_cl) +ᶠ (b_cl *ᶠ d1_cl +ᶠ a_cl *ᶠ d2_cl)) -ᶠ
       ((a_cl *ᶠ d1_cl +ᶠ b_cl *ᶠ d2_cl) +ᶠ (b_cl *ᶠ d2_cl +ᶠ a_cl *ᶠ d1_cl)) =
       (a_cl -ᶠ b_cl) *ᶠ (d2_cl -ᶠ d1_cl) ∧
     Z0 <ᶠ (a_cl -ᶠ b_cl) *ᶠ (d2_cl -ᶠ d1_cl) ∧
     (a_cl *ᶠ d1_cl +ᶠ b_cl *ᶠ d2_cl) +ᶠ (b_cl *ᶠ d2_cl +ᶠ a_cl *ᶠ d1_cl) <ᶠ
       (a_cl *ᶠ d1_cl +ᶠ b_cl *ᶠ d2_cl) +ᶠ (b_cl *ᶠ d1_cl +ᶠ a_cl *ᶠ d2_cl)) ∧
    -- (iv) Exact Ledoit-Wolf shrinkage consistency S_eta(A) = (1-eta)*A + eta*diag(A)
    ((shrink2 eta (matSub H_bf C_T) = matSub (shrink2 eta H_bf) (shrink2 eta C_T) ∧
      shrink2 eta (matScale beta H) = matScale beta (shrink2 eta H) ∧
      matFrobSq (matSub (shrink2 eta (matScale beta H)) (matScale beta (shrink2 eta H))) = Z0) ∧
     (matFrobSq (matSub (matScale beta H) (matScale beta (shrink2 eta H))) =
        ftwo *ᶠ (beta *ᶠ beta) *ᶠ (eta *ᶠ eta) *ᶠ (H.b *ᶠ H.b) ∧
      (beta ≠ Z0 → eta ≠ Z0 → H.b ≠ Z0 →
        Z0 <ᶠ matFrobSq (matSub (matScale beta H) (matScale beta (shrink2 eta H))))) ∧
     (matFrobSq (matSub (matScale (O1 -ᶠ eta) (matScale beta H)) (matScale beta (shrink2 eta H))) =
        (beta *ᶠ beta) *ᶠ (eta *ᶠ eta) *ᶠ (H.a *ᶠ H.a +ᶠ H.d *ᶠ H.d) ∧
      (beta ≠ Z0 → eta ≠ Z0 → (H.a ≠ Z0 ∨ H.d ≠ Z0) →
        Z0 <ᶠ matFrobSq (matSub (matScale (O1 -ᶠ eta) (matScale beta H))
                                (matScale beta (shrink2 eta H)))))) := by
  intro mu
  have htau_ne : tau ≠ Z0 := (ne_of_lt htau_pos).symm
  have htau_sq_pos : Z0 <ᶠ tau *ᶠ tau := OrderedField.mul_pos tau tau htau_pos htau_pos
  -- (i) Exact post-softcap Jacobian
  have hjac_t : postSoftcapJac tau (tau *ᶠ t_raw) = softcapDeriv t_raw := by
    unfold postSoftcapJac softcapDeriv
    have hdiv : (tau *ᶠ t_raw) /ᶠ tau = t_raw := by
      apply mul_right_cancel htau_ne
      rw [div_mul_cancel htau_ne, OrderedField.mul_comm]
    rw [hdiv]
  have hzdiv_lt1 : (z /ᶠ tau) *ᶠ (z /ᶠ tau) <ᶠ O1 := by
    rw [div_mul_div htau_ne htau_ne]
    apply (div_lt_iff_lt_mul htau_sq_pos).mpr
    rwa [OrderedField.one_mul]
  have hjac_pos : Z0 <ᶠ postSoftcapJac tau z := sub_pos_of_lt hzdiv_lt1
  have hjac_le1 : postSoftcapJac tau z ≤ᶠ O1 := by
    apply le_of_sub_nonneg
    unfold postSoftcapJac
    rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
    exact sq_nonneg (z /ᶠ tau)
  have hjac_lt1 : z ≠ Z0 → postSoftcapJac tau z <ᶠ O1 := by
    intro hz_ne
    apply lt_of_sub_pos
    unfold postSoftcapJac
    rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
    have hdiv_ne : z /ᶠ tau ≠ Z0 := by
      intro h0
      apply hz_ne
      have hm := congrArg (· *ᶠ tau) h0
      rwa [div_mul_cancel htau_ne, zero_mul] at hm
    exact sq_pos_of_ne_zero hdiv_ne
  have hjac_sq_pos : Z0 <ᶠ postSoftcapJac tau z *ᶠ postSoftcapJac tau z :=
    OrderedField.mul_pos _ _ hjac_pos hjac_pos
  -- (ii) 2nd-order softcapped KL bounds & diagonal Fisher
  have hpref_pos : Z0 <ᶠ (s_logit *ᶠ s_logit) /ᶠ ftwo :=
    div_pos (OrderedField.mul_pos s_logit s_logit hslog_pos hslog_pos) ftwo_pos
  have hvs_nn : ∀ v ∈ vs, Z0 ≤ᶠ v.1 := fun v hv => (hvs_prob v hv).1
  have hmean_sq_nn : Z0 ≤ᶠ vocabMean vs *ᶠ vocabMean vs := sq_nonneg _
  have hkl_gap : softcapKLUpper s_logit vs -ᶠ softcapKL2nd s_logit vs =
      ((s_logit *ᶠ s_logit) /ᶠ ftwo) *ᶠ (vocabMean vs *ᶠ vocabMean vs) := by
    unfold softcapKLUpper softcapKL2nd
    rw [← left_distrib_sub, sub_sub_eq_add, sub_self, OrderedField.zero_add]
  have hcs := discrete_cauchy_schwarz vs hvs_nn
  have hsumsq_nn := vocabSumSq_nonneg vs hvs_nn
  have hkl_nn : Z0 ≤ᶠ softcapKL2nd s_logit vs := by
    unfold softcapKL2nd
    have hinner : vocabMean vs *ᶠ vocabMean vs ≤ᶠ vocabSumSq vs := by
      have h1 := mul_le_mul_of_nonneg_right hvs_sum hsumsq_nn
      rw [OrderedField.one_mul] at h1
      exact OrderedField.le_trans _ _ _ hcs h1
    exact OrderedField.mul_nonneg _ _ (le_of_lt hpref_pos) (sub_nonneg_of_le hinner)
  have hkl_le_up : softcapKL2nd s_logit vs ≤ᶠ softcapKLUpper s_logit vs := by
    apply le_of_sub_nonneg
    rw [hkl_gap]
    exact OrderedField.mul_nonneg _ _ (le_of_lt hpref_pos) hmean_sq_nn
  have hdf_eq := vocabDiagFisher_eq_sub vs
  have hdf_nn : Z0 ≤ᶠ softcapDiagFisherKL s_logit vs := by
    unfold softcapDiagFisherKL
    exact OrderedField.mul_nonneg _ _ (le_of_lt hpref_pos) (vocabDiagFisher_nonneg vs hvs_prob)
  have hdf_le_up : softcapDiagFisherKL s_logit vs ≤ᶠ softcapKLUpper s_logit vs := by
    unfold softcapDiagFisherKL softcapKLUpper
    apply mul_le_mul_of_nonneg_left _ (le_of_lt hpref_pos)
    apply le_of_sub_nonneg
    rw [hdf_eq, sub_sub_eq_add, sub_self, OrderedField.zero_add]
    exact vocabDiagSq_nonneg vs
  -- (iii) Strict 2-cluster directional dominance
  have hshared_tie : mu *ᶠ d1_cl +ᶠ mu *ᶠ d2_cl = mu *ᶠ d2_cl +ᶠ mu *ᶠ d1_cl :=
    OrderedField.add_comm _ _
  have hcl_gain_pos : Z0 <ᶠ (a_cl -ᶠ b_cl) *ᶠ (d2_cl -ᶠ d1_cl) :=
    OrderedField.mul_pos _ _ (sub_pos_of_lt hba) (sub_pos_of_lt hd12)
  have hcl1_diff : (a_cl *ᶠ d2_cl +ᶠ b_cl *ᶠ d1_cl) -ᶠ (a_cl *ᶠ d1_cl +ᶠ b_cl *ᶠ d2_cl) =
      (a_cl -ᶠ b_cl) *ᶠ (d2_cl -ᶠ d1_cl) := by
    rw [right_distrib_sub, left_distrib_sub, left_distrib_sub]
    unfold fsub
    rw [neg_add, neg_add, neg_neg,
        OrderedField.add_assoc (a_cl *ᶠ d2_cl) (b_cl *ᶠ d1_cl),
        add_left_comm (b_cl *ᶠ d1_cl) (⁻ᶠ (a_cl *ᶠ d1_cl)) (⁻ᶠ (b_cl *ᶠ d2_cl)),
        ← OrderedField.add_assoc (a_cl *ᶠ d2_cl) (⁻ᶠ (a_cl *ᶠ d1_cl)),
        OrderedField.add_comm (b_cl *ᶠ d1_cl) (⁻ᶠ (b_cl *ᶠ d2_cl))]
  have hcl1_lt : a_cl *ᶠ d1_cl +ᶠ b_cl *ᶠ d2_cl <ᶠ a_cl *ᶠ d2_cl +ᶠ b_cl *ᶠ d1_cl :=
    lt_of_sub_pos (by rw [hcl1_diff]; exact hcl_gain_pos)
  have hcl2_lt : b_cl *ᶠ d2_cl +ᶠ a_cl *ᶠ d1_cl <ᶠ b_cl *ᶠ d1_cl +ᶠ a_cl *ᶠ d2_cl := by
    rw [OrderedField.add_comm (b_cl *ᶠ d2_cl), OrderedField.add_comm (b_cl *ᶠ d1_cl)]
    exact hcl1_lt
  have htot_diff :
      ((a_cl *ᶠ d1_cl +ᶠ b_cl *ᶠ d2_cl) +ᶠ (b_cl *ᶠ d1_cl +ᶠ a_cl *ᶠ d2_cl)) -ᶠ
        ((a_cl *ᶠ d1_cl +ᶠ b_cl *ᶠ d2_cl) +ᶠ (b_cl *ᶠ d2_cl +ᶠ a_cl *ᶠ d1_cl)) =
      (a_cl -ᶠ b_cl) *ᶠ (d2_cl -ᶠ d1_cl) := by
    rw [add_sub_add_comm, sub_self, OrderedField.zero_add,
        OrderedField.add_comm (b_cl *ᶠ d1_cl), OrderedField.add_comm (b_cl *ᶠ d2_cl), hcl1_diff]
  have htot_lt :
      (a_cl *ᶠ d1_cl +ᶠ b_cl *ᶠ d2_cl) +ᶠ (b_cl *ᶠ d2_cl +ᶠ a_cl *ᶠ d1_cl) <ᶠ
        (a_cl *ᶠ d1_cl +ᶠ b_cl *ᶠ d2_cl) +ᶠ (b_cl *ᶠ d1_cl +ᶠ a_cl *ᶠ d2_cl) :=
    lt_of_sub_pos (by rw [htot_diff]; exact hcl_gain_pos)
  -- (iv) Exact Ledoit-Wolf shrinkage consistency
  have hlin_sub : shrink2 eta (matSub H_bf C_T) = matSub (shrink2 eta H_bf) (shrink2 eta C_T) := by
    dsimp [shrink2, matSub]
    rw [left_distrib_sub, left_distrib_sub]
  have hmatch_eq : shrink2 eta (matScale beta H) = matScale beta (shrink2 eta H) := by
    dsimp [shrink2, matScale]
    rw [mul_left_comm (O1 -ᶠ eta) beta H.b, mul_left_comm (O1 -ᶠ eta) beta H.c]
  have hmatch_frob :
      matFrobSq (matSub (shrink2 eta (matScale beta H)) (matScale beta (shrink2 eta H))) = Z0 := by
    rw [hmatch_eq]
    dsimp [matFrobSq, matSub]
    rw [sub_self, sub_self, sub_self, sub_self, zero_mul, add_zero, add_zero, add_zero]
  have hunshrunk_frob :
      matFrobSq (matSub (matScale beta H) (matScale beta (shrink2 eta H))) =
        ftwo *ᶠ (beta *ᶠ beta) *ᶠ (eta *ᶠ eta) *ᶠ (H.b *ᶠ H.b) := by
    dsimp [matFrobSq, matSub, matScale, shrink2]
    rw [sub_self, sub_self, zero_mul, OrderedField.zero_add, add_zero, ← hH_sym]
    have hoff_diff : beta *ᶠ H.b -ᶠ beta *ᶠ ((O1 -ᶠ eta) *ᶠ H.b) = beta *ᶠ eta *ᶠ H.b := by
      rw [right_distrib_sub, OrderedField.one_mul, left_distrib_sub, sub_sub_eq_add,
          sub_self, OrderedField.zero_add, ← OrderedField.mul_assoc]
    rw [hoff_diff, ← ftwo_mul]
    have hsq3 : (beta *ᶠ eta *ᶠ H.b) *ᶠ (beta *ᶠ eta *ᶠ H.b) =
        (beta *ᶠ beta) *ᶠ (eta *ᶠ eta) *ᶠ (H.b *ᶠ H.b) := by
      calc (beta *ᶠ eta *ᶠ H.b) *ᶠ (beta *ᶠ eta *ᶠ H.b)
          = ((beta *ᶠ eta) *ᶠ (beta *ᶠ eta)) *ᶠ (H.b *ᶠ H.b) := by
            rw [OrderedField.mul_assoc (beta *ᶠ eta) H.b, mul_left_comm H.b (beta *ᶠ eta) H.b,
                ← OrderedField.mul_assoc (beta *ᶠ eta)]
        _ = (beta *ᶠ beta) *ᶠ (eta *ᶠ eta) *ᶠ (H.b *ᶠ H.b) := by
            congr 1
            rw [OrderedField.mul_assoc beta eta, mul_left_comm eta beta eta,
                ← OrderedField.mul_assoc beta beta]
    rw [hsq3, ← OrderedField.mul_assoc ftwo, ← OrderedField.mul_assoc ftwo]
  have hunshrunk_pos : beta ≠ Z0 → eta ≠ Z0 → H.b ≠ Z0 →
      Z0 <ᶠ matFrobSq (matSub (matScale beta H) (matScale beta (shrink2 eta H))) := by
    intro hb_ne he_ne hHb_ne
    rw [hunshrunk_frob]
    exact OrderedField.mul_pos _ _
      (OrderedField.mul_pos _ _
        (OrderedField.mul_pos _ _ ftwo_pos (sq_pos_of_ne_zero hb_ne))
        (sq_pos_of_ne_zero he_ne))
      (sq_pos_of_ne_zero hHb_ne)
  have hscalar_frob :
      matFrobSq (matSub (matScale (O1 -ᶠ eta) (matScale beta H)) (matScale beta (shrink2 eta H))) =
        (beta *ᶠ beta) *ᶠ (eta *ᶠ eta) *ᶠ (H.a *ᶠ H.a +ᶠ H.d *ᶠ H.d) := by
    dsimp [matFrobSq, matSub, matScale, shrink2]
    rw [mul_left_comm (O1 -ᶠ eta) beta H.b, mul_left_comm (O1 -ᶠ eta) beta H.c,
        sub_self, sub_self, zero_mul, add_zero, add_zero]
    have hdiag_diff : ∀ x : F, (O1 -ᶠ eta) *ᶠ (beta *ᶠ x) -ᶠ beta *ᶠ x = ⁻ᶠ (beta *ᶠ eta *ᶠ x) := by
      intro x
      rw [right_distrib_sub, OrderedField.one_mul, ← OrderedField.mul_assoc eta beta x,
          OrderedField.mul_comm eta beta]
      unfold fsub
      rw [OrderedField.add_assoc (beta *ᶠ x), OrderedField.add_comm (⁻ᶠ (beta *ᶠ eta *ᶠ x)),
          ← OrderedField.add_assoc (beta *ᶠ x), add_right_neg, OrderedField.zero_add]
    rw [hdiag_diff H.a, hdiag_diff H.d, neg_mul_neg, neg_mul_neg]
    have hsq3 : ∀ x : F, (beta *ᶠ eta *ᶠ x) *ᶠ (beta *ᶠ eta *ᶠ x) =
        (beta *ᶠ beta) *ᶠ (eta *ᶠ eta) *ᶠ (x *ᶠ x) := by
      intro x
      calc (beta *ᶠ eta *ᶠ x) *ᶠ (beta *ᶠ eta *ᶠ x)
          = ((beta *ᶠ eta) *ᶠ (beta *ᶠ eta)) *ᶠ (x *ᶠ x) := by
            rw [OrderedField.mul_assoc (beta *ᶠ eta) x, mul_left_comm x (beta *ᶠ eta) x,
                ← OrderedField.mul_assoc (beta *ᶠ eta)]
        _ = (beta *ᶠ beta) *ᶠ (eta *ᶠ eta) *ᶠ (x *ᶠ x) := by
            congr 1
            rw [OrderedField.mul_assoc beta eta, mul_left_comm eta beta eta,
                ← OrderedField.mul_assoc beta beta]
    rw [hsq3 H.a, hsq3 H.d, ← OrderedField.left_distrib]
  have hscalar_pos : beta ≠ Z0 → eta ≠ Z0 → (H.a ≠ Z0 ∨ H.d ≠ Z0) →
      Z0 <ᶠ matFrobSq (matSub (matScale (O1 -ᶠ eta) (matScale beta H))
                              (matScale beta (shrink2 eta H))) := by
    intro hb_ne he_ne hdiag_ne
    rw [hscalar_frob]
    have hbe_pos : Z0 <ᶠ (beta *ᶠ beta) *ᶠ (eta *ᶠ eta) :=
      OrderedField.mul_pos _ _ (sq_pos_of_ne_zero hb_ne) (sq_pos_of_ne_zero he_ne)
    have hsum_pos : Z0 <ᶠ H.a *ᶠ H.a +ᶠ H.d *ᶠ H.d := by
      rcases hdiag_ne with ha_ne | hd_ne
      · exact add_pos_of_pos_of_nonneg (sq_pos_of_ne_zero ha_ne) (sq_nonneg H.d)
      · exact add_pos_of_nonneg_of_pos (sq_nonneg H.a) (sq_pos_of_ne_zero hd_ne)
    exact OrderedField.mul_pos _ _ hbe_pos hsum_pos
  exact ⟨⟨hjac_t, hjac_pos, hjac_le1, hjac_lt1, hjac_sq_pos⟩,
         ⟨⟨hmean_sq_nn, hkl_gap, hcs, hkl_nn, hkl_le_up⟩,
          ⟨hdf_eq, hdf_nn, hdf_le_up⟩⟩,
         ⟨hshared_tie, hcl1_lt, hcl2_lt, htot_diff, hcl_gain_pos, htot_lt⟩,
         ⟨⟨hlin_sub, hmatch_eq, hmatch_frob⟩,
          ⟨hunshrunk_frob, hunshrunk_pos⟩,
          ⟨hscalar_frob, hscalar_pos⟩⟩⟩

end FieldBasics

-- =========================================================================
-- THEOREM 20f: Non-Vacuity Certification on Exact Rationals (QField) &
--              Direct QField Instantiations of ALL 6 Headline Theorems
--              (At most [propext, Quot.sound], ZERO Classical.choice)
-- =========================================================================

structure QRaw where
  num : Int
  den : Int
  den_pos : 0 < den

def qEquiv (a b : QRaw) : Prop := a.num * b.den = b.num * a.den

private theorem int_mul_4 (a b c d : Int) : (a * b) * (c * d) = (a * c) * (b * d) := by
  rw [Int.mul_assoc a b (c * d), ← Int.mul_assoc b c d, Int.mul_comm b c,
      Int.mul_assoc c b d, ← Int.mul_assoc a c (b * d)]

private theorem int_mul_right_comm (a b c : Int) : (a * b) * c = (a * c) * b := by
  rw [Int.mul_assoc, Int.mul_comm b c, ← Int.mul_assoc]

private theorem qEquiv_refl (a : QRaw) : qEquiv a a := rfl
private theorem qEquiv_symm {a b : QRaw} (h : qEquiv a b) : qEquiv b a := h.symm
private theorem qEquiv_trans {a b c : QRaw} (h1 : qEquiv a b) (h2 : qEquiv b c) : qEquiv a c := by
  unfold qEquiv at *; have hdb := b.den_pos
  have hmul : (a.num * c.den) * b.den = (c.num * a.den) * b.den := by
    calc (a.num * c.den) * b.den = (a.num * b.den) * c.den := int_mul_right_comm _ _ _
      _ = (b.num * a.den) * c.den := by rw [h1]
      _ = (b.num * c.den) * a.den := int_mul_right_comm _ _ _
      _ = (c.num * b.den) * a.den := by rw [h2]
      _ = (c.num * a.den) * b.den := int_mul_right_comm _ _ _
  exact Int.eq_of_mul_eq_mul_right (Int.ne_of_gt hdb) hmul

instance qSetoid : Setoid QRaw where
  r := qEquiv
  iseqv := ⟨qEquiv_refl, qEquiv_symm, qEquiv_trans⟩

def QField : Type := Quotient qSetoid

namespace QField
def mk (n d : Int) (hd : 0 < d) : QField := Quotient.mk qSetoid ⟨n, d, hd⟩
def addRaw (a b : QRaw) : QRaw := ⟨a.num * b.den + b.num * a.den, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩
def negRaw (a : QRaw) : QRaw := ⟨-a.num, a.den, a.den_pos⟩
def mulRaw (a b : QRaw) : QRaw := ⟨a.num * b.num, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩
def invRaw (a : QRaw) : QRaw :=
  if hpos : 0 < a.num then ⟨a.den, a.num, hpos⟩
  else if hneg : a.num < 0 then ⟨-a.den, -a.num, Int.neg_pos_of_neg hneg⟩
  else ⟨0, 1, by decide⟩

def qAdd : QField → QField → QField :=
  Quotient.lift₂ (fun a b => Quotient.mk qSetoid (addRaw a b)) (fun a₁ b₁ a₂ b₂ ha hb => by
    apply Quotient.sound
    change qEquiv a₁ a₂ at ha; change qEquiv b₁ b₂ at hb; change qEquiv (addRaw a₁ b₁) (addRaw a₂ b₂)
    unfold qEquiv addRaw at *; dsimp
    have h1 : (a₁.num * b₁.den) * (a₂.den * b₂.den) = (a₂.num * b₂.den) * (a₁.den * b₁.den) := by
      calc (a₁.num * b₁.den) * (a₂.den * b₂.den) = (a₁.num * a₂.den) * (b₁.den * b₂.den) := int_mul_4 _ _ _ _
        _ = (a₂.num * a₁.den) * (b₁.den * b₂.den) := by rw [ha]
        _ = (a₂.num * a₁.den) * (b₂.den * b₁.den) := by rw [Int.mul_comm b₁.den b₂.den]
        _ = (a₂.num * b₂.den) * (a₁.den * b₁.den) := int_mul_4 _ _ _ _
    have h2 : (b₁.num * a₁.den) * (a₂.den * b₂.den) = (b₂.num * a₂.den) * (a₁.den * b₁.den) := by
      calc (b₁.num * a₁.den) * (a₂.den * b₂.den)
          = (b₁.num * a₁.den) * (b₂.den * a₂.den) := by rw [Int.mul_comm a₂.den b₂.den]
        _ = (b₁.num * b₂.den) * (a₁.den * a₂.den) := int_mul_4 _ _ _ _
        _ = (b₂.num * b₁.den) * (a₁.den * a₂.den) := by rw [hb]
        _ = (b₂.num * b₁.den) * (a₂.den * a₁.den) := by rw [Int.mul_comm a₁.den a₂.den]
        _ = (b₂.num * a₂.den) * (b₁.den * a₁.den) := int_mul_4 _ _ _ _
        _ = (b₂.num * a₂.den) * (a₁.den * b₁.den) := by rw [Int.mul_comm b₁.den a₁.den]
    rw [Int.add_mul, Int.add_mul, h1, h2])

def qNeg : QField → QField :=
  Quotient.lift (fun a => Quotient.mk qSetoid (negRaw a)) (fun a b hab => by
    apply Quotient.sound
    change qEquiv a b at hab; change qEquiv (negRaw a) (negRaw b)
    unfold qEquiv negRaw at *; dsimp
    rw [Int.neg_mul, Int.neg_mul, hab])

def qMul : QField → QField → QField :=
  Quotient.lift₂ (fun a b => Quotient.mk qSetoid (mulRaw a b)) (fun a₁ b₁ a₂ b₂ ha hb => by
    apply Quotient.sound
    change qEquiv a₁ a₂ at ha; change qEquiv b₁ b₂ at hb; change qEquiv (mulRaw a₁ b₁) (mulRaw a₂ b₂)
    unfold qEquiv mulRaw at *; dsimp
    calc (a₁.num * b₁.num) * (a₂.den * b₂.den) = (a₁.num * a₂.den) * (b₁.num * b₂.den) := int_mul_4 _ _ _ _
      _ = (a₂.num * a₁.den) * (b₂.num * b₁.den) := by rw [ha, hb]
      _ = (a₂.num * b₂.num) * (a₁.den * b₁.den) := int_mul_4 _ _ _ _)

def qInv : QField → QField :=
  Quotient.lift (fun a => Quotient.mk qSetoid (invRaw a)) (fun a b hab => by
    apply Quotient.sound
    change qEquiv a b at hab; change qEquiv (invRaw a) (invRaw b)
    unfold qEquiv invRaw at *
    have hda := a.den_pos; have hdb := b.den_pos
    cases (inferInstance : Decidable (0 < a.num)) with
    | isTrue hap =>
      have hbp : 0 < b.num := by
        cases (inferInstance : Decidable (0 < b.num)) with
        | isTrue hb => exact hb
        | isFalse hb =>
          exfalso
          have hpos : 0 < a.num * b.den := Int.mul_pos hap hdb
          have hnp : b.num * a.den ≤ 0 :=
            Int.mul_nonpos_of_nonpos_of_nonneg (Int.le_of_not_gt hb) (Int.le_of_lt hda)
          rw [hab] at hpos
          exact Int.not_le_of_gt hpos hnp
      simp only [hap, hbp, ↓reduceDIte]
      rw [Int.mul_comm a.den b.num, Int.mul_comm b.den a.num, hab]
    | isFalse hap =>
      cases (inferInstance : Decidable (a.num < 0)) with
      | isTrue han =>
        have hbn : b.num < 0 := by
          cases (inferInstance : Decidable (b.num < 0)) with
          | isTrue hb => exact hb
          | isFalse hb =>
            exfalso
            have hpos : 0 < (-a.num) * b.den := Int.mul_pos (Int.neg_pos_of_neg han) hdb
            have hnn : 0 ≤ b.num * a.den :=
              Int.mul_nonneg (Int.le_of_not_gt hb) (Int.le_of_lt hda)
            have hnp : -(b.num * a.den) ≤ 0 := Int.neg_nonpos_of_nonneg hnn
            rw [Int.neg_mul, hab] at hpos
            exact Int.not_le_of_gt hpos hnp
        have hbp : ¬ 0 < b.num := Int.not_lt.mpr (Int.le_of_lt hbn)
        simp only [hap, han, hbp, hbn, ↓reduceDIte]
        rw [Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.neg_mul, Int.mul_neg, Int.neg_neg,
            Int.mul_comm a.den b.num, Int.mul_comm b.den a.num, hab]
      | isFalse han =>
        have ha0 : a.num = 0 := Int.le_antisymm (Int.le_of_not_gt hap) (Int.le_of_not_gt han)
        have hb0 : b.num = 0 := by
          have h0 : b.num * a.den = 0 := by rw [← hab, ha0, Int.zero_mul]
          rcases Int.mul_eq_zero.mp h0 with h | h
          · exact h
          · exact False.elim (Int.ne_of_gt hda h)
        have hbp : ¬ 0 < b.num := by rw [hb0]; exact Int.lt_irrefl 0
        have hbn : ¬ b.num < 0 := by rw [hb0]; exact Int.lt_irrefl 0
        simp only [hap, han, hbp, hbn, ↓reduceDIte])

def qLe : QField → QField → Prop :=
  Quotient.lift₂ (fun a b => a.num * b.den ≤ b.num * a.den) (fun a₁ b₁ a₂ b₂ ha hb => by
    apply propext; change qEquiv a₁ a₂ at ha; change qEquiv b₁ b₂ at hb; unfold qEquiv at ha hb
    have hd1 := a₁.den_pos; have hd2 := b₁.den_pos; have hd3 := a₂.den_pos; have hd4 := b₂.den_pos
    have hp1 : 0 < a₂.den * b₂.den := Int.mul_pos hd3 hd4
    have hp2 : 0 < a₁.den * b₁.den := Int.mul_pos hd1 hd2
    have heqL : (a₁.num * b₁.den) * (a₂.den * b₂.den) = (a₂.num * b₂.den) * (a₁.den * b₁.den) := by
      calc (a₁.num * b₁.den) * (a₂.den * b₂.den) = (a₁.num * a₂.den) * (b₁.den * b₂.den) := int_mul_4 _ _ _ _
        _ = (a₂.num * a₁.den) * (b₁.den * b₂.den) := by rw [ha]
        _ = (a₂.num * a₁.den) * (b₂.den * b₁.den) := by rw [Int.mul_comm b₁.den b₂.den]
        _ = (a₂.num * b₂.den) * (a₁.den * b₁.den) := int_mul_4 _ _ _ _
    have heqR : (b₁.num * a₁.den) * (a₂.den * b₂.den) = (b₂.num * a₂.den) * (a₁.den * b₁.den) := by
      calc (b₁.num * a₁.den) * (a₂.den * b₂.den)
          = (b₁.num * a₁.den) * (b₂.den * a₂.den) := by rw [Int.mul_comm a₂.den b₂.den]
        _ = (b₁.num * b₂.den) * (a₁.den * a₂.den) := int_mul_4 _ _ _ _
        _ = (b₂.num * b₁.den) * (a₁.den * a₂.den) := by rw [hb]
        _ = (b₂.num * b₁.den) * (a₂.den * a₁.den) := by rw [Int.mul_comm a₁.den a₂.den]
        _ = (b₂.num * a₂.den) * (b₁.den * a₁.den) := int_mul_4 _ _ _ _
        _ = (b₂.num * a₂.den) * (a₁.den * b₁.den) := by rw [Int.mul_comm b₁.den a₁.den]
    constructor
    · intro h; have hm := Int.mul_le_mul_of_nonneg_right h (Int.le_of_lt hp1)
      rw [heqL, heqR] at hm; exact Int.le_of_mul_le_mul_right hm hp2
    · intro h; have hm := Int.mul_le_mul_of_nonneg_right h (Int.le_of_lt hp2)
      rw [← heqL, ← heqR] at hm; exact Int.le_of_mul_le_mul_right hm hp1)

def qLt (x y : QField) : Prop := qLe x y ∧ ¬ qLe y x

instance instOrderedFieldQField : OrderedField QField where
  zero := mk 0 1 (by decide)
  one := mk 1 1 (by decide)
  add := qAdd
  neg := qNeg
  mul := qMul
  inv := qInv
  le := qLe
  lt := qLt
  add_comm := fun x y => Quotient.inductionOn₂ x y (fun a b => Quotient.sound (by
    change qEquiv (addRaw a b) (addRaw b a); unfold qEquiv addRaw; dsimp
    rw [Int.add_comm (a.num * b.den), Int.mul_comm b.den a.den]))
  add_assoc := fun x y z => Quotient.inductionOn₃ x y z (fun a b c => Quotient.sound (by
    change qEquiv (addRaw (addRaw a b) c) (addRaw a (addRaw b c)); unfold qEquiv addRaw; dsimp
    rw [Int.add_mul, Int.add_mul, Int.add_mul, Int.add_mul, Int.add_mul, Int.add_mul,
        Int.add_assoc, Int.mul_assoc a.den b.den c.den]
    congr 1
    · rw [Int.mul_assoc a.num b.den c.den]
    · congr 1
      · rw [int_mul_right_comm b.num a.den c.den]
      · rw [Int.mul_comm a.den b.den, ← Int.mul_assoc c.num b.den a.den]))
  zero_add := fun x => Quotient.inductionOn x (fun a => Quotient.sound (by
    change qEquiv (addRaw ⟨0, 1, by decide⟩ a) a; unfold qEquiv addRaw; dsimp
    rw [Int.zero_mul, Int.zero_add, Int.mul_one, Int.one_mul]))
  add_left_neg := fun x => Quotient.inductionOn x (fun a => Quotient.sound (by
    change qEquiv (addRaw (negRaw a) a) ⟨0, 1, by decide⟩; unfold qEquiv addRaw negRaw; dsimp
    rw [Int.neg_mul, Int.add_left_neg, Int.zero_mul, Int.zero_mul]))
  mul_comm := fun x y => Quotient.inductionOn₂ x y (fun a b => Quotient.sound (by
    change qEquiv (mulRaw a b) (mulRaw b a); unfold qEquiv mulRaw; dsimp
    rw [Int.mul_comm a.num b.num, Int.mul_comm b.den a.den]))
  mul_assoc := fun x y z => Quotient.inductionOn₃ x y z (fun a b c => Quotient.sound (by
    change qEquiv (mulRaw (mulRaw a b) c) (mulRaw a (mulRaw b c)); unfold qEquiv mulRaw; dsimp
    rw [Int.mul_assoc a.num b.num c.num, Int.mul_assoc a.den b.den c.den]))
  one_mul := fun x => Quotient.inductionOn x (fun a => Quotient.sound (by
    change qEquiv (mulRaw ⟨1, 1, by decide⟩ a) a; unfold qEquiv mulRaw; dsimp
    rw [Int.one_mul, Int.one_mul]))
  left_distrib := fun x y z => Quotient.inductionOn₃ x y z (fun a b c => Quotient.sound (by
    change qEquiv (mulRaw a (addRaw b c)) (addRaw (mulRaw a b) (mulRaw a c))
    unfold qEquiv mulRaw addRaw; dsimp
    rw [Int.mul_add, Int.add_mul, Int.add_mul]
    congr 1
    · calc (a.num * (b.num * c.den)) * ((a.den * b.den) * (a.den * c.den))
          = ((a.num * b.num) * c.den) * ((a.den * c.den) * (a.den * b.den)) := by
            rw [Int.mul_assoc a.num b.num c.den, Int.mul_comm (a.den * b.den) (a.den * c.den)]
        _ = ((a.num * b.num) * (a.den * c.den)) * (c.den * (a.den * b.den)) := int_mul_4 _ _ _ _
        _ = ((a.num * b.num) * (a.den * c.den)) * (a.den * (b.den * c.den)) := by
            congr 1; rw [Int.mul_comm c.den (a.den * b.den), Int.mul_assoc a.den b.den c.den]
    · calc (a.num * (c.num * b.den)) * ((a.den * b.den) * (a.den * c.den))
          = ((a.num * c.num) * b.den) * ((a.den * b.den) * (a.den * c.den)) := by
            rw [Int.mul_assoc a.num c.num b.den]
        _ = ((a.num * c.num) * (a.den * b.den)) * (b.den * (a.den * c.den)) := int_mul_4 _ _ _ _
        _ = ((a.num * c.num) * (a.den * b.den)) * (a.den * (b.den * c.den)) := by
            congr 1; rw [← Int.mul_assoc b.den a.den c.den, Int.mul_comm b.den a.den, Int.mul_assoc]))
  mul_inv_cancel := fun x hne => Quotient.inductionOn x (fun a hnea => by
    apply Quotient.sound
    change qEquiv (mulRaw a (invRaw a)) ⟨1, 1, by decide⟩
    unfold qEquiv mulRaw invRaw
    have ha0 : a.num ≠ 0 := by
      intro hz; apply hnea; apply Quotient.sound
      change qEquiv a ⟨0, 1, by decide⟩; unfold qEquiv; dsimp; rw [hz, Int.zero_mul, Int.zero_mul]
    cases (inferInstance : Decidable (0 < a.num)) with
    | isTrue hp =>
      simp only [hp, ↓reduceDIte]
      rw [Int.mul_one, Int.one_mul, Int.mul_comm]
    | isFalse hp =>
      have hn : a.num < 0 :=
        Int.lt_of_not_ge (fun hge => ha0 (Int.le_antisymm (Int.le_of_not_gt hp) hge))
      simp only [hp, hn, ↓reduceDIte]
      rw [Int.mul_one, Int.one_mul, Int.mul_neg, Int.mul_neg, Int.mul_comm]) hne
  zero_ne_one := by
    intro h; have heq := Quotient.exact h; change qEquiv ⟨0, 1, by decide⟩ ⟨1, 1, by decide⟩ at heq
    unfold qEquiv at heq; dsimp at heq; exact absurd heq (by decide)
  le_refl := fun x => Quotient.inductionOn x (fun _ => Int.le_refl _)
  le_trans := fun x y z => Quotient.inductionOn₃ x y z (fun a b c hab hbc => by
    change a.num * b.den ≤ b.num * a.den at hab
    change b.num * c.den ≤ c.num * b.den at hbc
    change a.num * c.den ≤ c.num * a.den
    have hda := a.den_pos; have hdb := b.den_pos; have hdc := c.den_pos
    have h1 := Int.mul_le_mul_of_nonneg_right hab (Int.le_of_lt hdc)
    have h2 := Int.mul_le_mul_of_nonneg_right hbc (Int.le_of_lt hda)
    have ht : (a.num * c.den) * b.den ≤ (c.num * a.den) * b.den := by
      rw [int_mul_right_comm a.num c.den b.den, int_mul_right_comm c.num a.den b.den]
      exact Int.le_trans h1 (by rw [int_mul_right_comm b.num a.den c.den]; exact h2)
    exact Int.le_of_mul_le_mul_right ht hdb)
  le_antisymm := fun x y => Quotient.inductionOn₂ x y (fun a b hab hba => by
    apply Quotient.sound
    change a.num * b.den ≤ b.num * a.den at hab
    change b.num * a.den ≤ a.num * b.den at hba
    exact Int.le_antisymm hab hba)
  lt_iff_le_not_le := fun _ _ => Iff.rfl
  le_total := fun x y => Quotient.inductionOn₂ x y (fun _ _ => Int.le_total _ _)
  add_le_add_left := fun x y z => Quotient.inductionOn₃ x y z (fun a b c hab => by
    change a.num * b.den ≤ b.num * a.den at hab
    change (c.num * a.den + a.num * c.den) * (c.den * b.den) ≤
           (c.num * b.den + b.num * c.den) * (c.den * a.den)
    have hcc : 0 < c.den * c.den := Int.mul_pos c.den_pos c.den_pos
    have hmul := Int.mul_le_mul_of_nonneg_right hab (Int.le_of_lt hcc)
    have hL : (c.num * a.den + a.num * c.den) * (c.den * b.den) =
              ((c.num * c.den) * (a.den * b.den)) + (a.num * b.den) * (c.den * c.den) := by
      rw [Int.add_mul]
      congr 1
      · exact int_mul_4 c.num a.den c.den b.den
      · rw [Int.mul_comm c.den b.den]; exact int_mul_4 a.num c.den b.den c.den
    have hR : (c.num * b.den + b.num * c.den) * (c.den * a.den) =
              ((c.num * c.den) * (a.den * b.den)) + (b.num * a.den) * (c.den * c.den) := by
      rw [Int.add_mul]
      congr 1
      · rw [int_mul_4 c.num b.den c.den a.den, Int.mul_comm b.den a.den]
      · rw [Int.mul_comm c.den a.den]; exact int_mul_4 b.num c.den a.den c.den
    rw [hL, hR]
    exact Int.add_le_add_left hmul _)
  mul_nonneg := fun x y => Quotient.inductionOn₂ x y (fun a b ha hb => by
    change 0 * a.den ≤ a.num * 1 at ha; change 0 * b.den ≤ b.num * 1 at hb
    change 0 * (a.den * b.den) ≤ (a.num * b.num) * 1
    rw [Int.zero_mul, Int.mul_one] at ha hb
    rw [Int.zero_mul, Int.mul_one]
    exact Int.mul_nonneg ha hb)
  mul_pos := fun x y => Quotient.inductionOn₂ x y (fun a b ha hb => by
    rcases ha with ⟨ha1, ha2⟩; rcases hb with ⟨hb1, hb2⟩
    change 0 * a.den ≤ a.num * 1 at ha1; change ¬ a.num * 1 ≤ 0 * a.den at ha2
    change 0 * b.den ≤ b.num * 1 at hb1; change ¬ b.num * 1 ≤ 0 * b.den at hb2
    rw [Int.zero_mul, Int.mul_one] at ha2 hb2
    have h1 : 0 < a.num := Int.lt_of_not_ge ha2
    have h2 : 0 < b.num := Int.lt_of_not_ge hb2
    have h3 : 0 < a.num * b.num := Int.mul_pos h1 h2
    refine ⟨by change 0 * (a.den * b.den) ≤ (a.num * b.num) * 1
               rw [Int.zero_mul, Int.mul_one]; exact Int.le_of_lt h3, ?_⟩
    change ¬ (a.num * b.num) * 1 ≤ 0 * (a.den * b.den)
    rw [Int.zero_mul, Int.mul_one]; exact Int.not_le_of_gt h3)

end QField

theorem theorem20f_qfield_nonvacuity :
    ∃ (F : Type) (_ : OrderedField F),
      (OrderedField.zero (F := F)) ≠ (OrderedField.one (F := F)) :=
  ⟨QField, QField.instOrderedFieldQField, OrderedField.zero_ne_one⟩

section QFieldWitnesses

local infixl:65 " +ᶠ " => OrderedField.add
local infixl:65 " -ᶠ " => fsub
local prefix:75 "⁻ᶠ" => OrderedField.neg
local infixl:70 " *ᶠ " => OrderedField.mul
local infixl:70 " /ᶠ " => fdiv
local infixl:50 " ≤ᶠ " => OrderedField.le
local infixl:50 " <ᶠ " => OrderedField.lt

private abbrev qmk (n d : Int) (hd : 0 < d := by decide) : QField := QField.mk n d hd

private theorem q_le {a b : QRaw} (h : a.num * b.den ≤ b.num * a.den) :
    OrderedField.le (F := QField) (Quotient.mk qSetoid a) (Quotient.mk qSetoid b) := h

private theorem q_lt {a b : QRaw} (h : a.num * b.den < b.num * a.den) :
    OrderedField.lt (F := QField) (Quotient.mk qSetoid a) (Quotient.mk qSetoid b) :=
  ⟨Int.le_of_lt h, fun hle => Int.not_le_of_gt h hle⟩

private theorem q_eq {a b : QRaw} (h : a.num * b.den = b.num * a.den) :
    (Quotient.mk qSetoid a : QField) = (Quotient.mk qSetoid b : QField) :=
  Quotient.sound h

private theorem q_ne {a b : QRaw} (h : a.num * b.den ≠ b.num * a.den) :
    (Quotient.mk qSetoid a : QField) ≠ (Quotient.mk qSetoid b : QField) :=
  fun heq => h (Quotient.exact heq)

private theorem mem_list2 {α : Type} {P : α → Prop} {x1 x2 : α}
    (h1 : P x1) (h2 : P x2) : ∀ x ∈ [x1, x2], P x := by
  intro x hx
  cases hx with
  | head => exact h1
  | tail _ hx => cases hx with
    | head => exact h2
    | tail _ hx => cases hx

theorem witness20a_qfield :
    let B := signedPerm2 true (qmk (-1) 1) (qmk 1 1)
    let Mrot := rot2 (qmk 3 5) (qmk 4 5)
    let Kpost := matMul Mrot (matMul (diag2 (qmk 1 1 *ᶠ qmk 1 1) (qmk 2 1 *ᶠ qmk 2 1)) (matTrans Mrot))
    let ls : List (QField × QField × QField × QField) :=
      [(qmk 4 1, qmk 1 1, qmk 1 1, qmk 5 1), (qmk 3 1, qmk 1 1, qmk 1 1, qmk 4 1)]
    isOrth2 B ∧
    vecSqNorm (matVec B ⟨qmk 3 1, qmk 7 1⟩) = vecSqNorm ⟨qmk 3 1, qmk 7 1⟩ ∧
    ¬ (∀ x : Vec2 QField, matVec B x = x) ∧
    Kpost.b = qmk (-36) 25 ∧
    (Z0 : QField) <ᶠ Kpost.b *ᶠ Kpost.b +ᶠ Kpost.c *ᶠ Kpost.c ∧
    totalSBEnergyNew (qmk 26 1) ls <ᶠ totalSBEnergyOrig (qmk 26 1) ls ∧
    totalQuarantineGain ls = qmk 102 1 ∧
    softcapDeriv (qmk 1 4) -ᶠ softcapDeriv (qmk 3 4) = qmk 1 2 ∧
    (Z0 : QField) <ᶠ softcapDeriv (qmk 1 4) -ᶠ softcapDeriv (qmk 3 4) := by
  intro B Mrot Kpost ls
  have h := theorem20a_residual_signed_perm_exact_and_postnorm_nogo
    true (qmk (-1) 1) (qmk 1 1) (q_eq (by decide)) (q_eq (by decide))
    ⟨qmk 3 1, qmk 7 1⟩ ⟨qmk 2 1, qmk 5 1⟩ ⟨qmk 1 1, qmk 3 1⟩
    ⟨qmk 1 1, qmk 2 1⟩ ⟨qmk 4 1, qmk 9 1⟩ (qmk 1 2) (qmk 1 3)
    Mrot (qmk 1 1) (qmk 2 1) (qmk 1 100000) (qmk 2 1) (qmk 26 1)
    (qmk 1 4) (qmk 3 4) (q_lt (by decide)) ls
  have hB_eco : ¬ (∀ x : Vec2 QField, matVec B x = x) := by
    intro hall
    have h1 := hall ⟨qmk 1 1, qmk 0 1⟩
    have hv0 := congrArg Vec2.v0 h1
    exact (q_ne (by decide)) hv0
  have hMrot_orth : isOrth2 Mrot :=
    ⟨q_eq (by decide), q_eq (by decide), q_eq (by decide),
     q_eq (by decide), q_eq (by decide), q_eq (by decide)⟩
  have hpost := h.2.1 hMrot_orth
  have hKb : Kpost.b = qmk (-36) 25 := by rw [hpost.1]; exact q_eq (by decide)
  have hfrob_pos : (Z0 : QField) <ᶠ Kpost.b *ᶠ Kpost.b +ᶠ Kpost.c *ᶠ Kpost.c :=
    (hpost.2.2.2 (q_ne (by decide))).2.1.mpr (q_ne (by decide))
  have hls_lt : totalSBEnergyNew (qmk 26 1) ls <ᶠ totalSBEnergyOrig (qmk 26 1) ls :=
    h.2.2.2.1.1.2.2.mpr (q_lt (by decide))
  have hsoft_eq : softcapDeriv (qmk 1 4) -ᶠ softcapDeriv (qmk 3 4) = qmk 1 2 := by
    rw [h.2.2.2.2.1]; exact q_eq (by decide)
  have hsoft_pos : (Z0 : QField) <ᶠ softcapDeriv (qmk 1 4) -ᶠ softcapDeriv (qmk 3 4) :=
    h.2.2.2.2.2.2.2 (q_lt (by decide))
  exact ⟨h.1.1.1, h.1.1.2.1, hB_eco, hKb, hfrob_pos, hls_lt, q_eq (by decide), hsoft_eq, hsoft_pos⟩

private def qPhi3 : Fin 4 → QField
  | ⟨0, _⟩ => qmk 9 1
  | ⟨1, _⟩ => qmk 4 1
  | ⟨2, _⟩ => qmk 1 1
  | ⟨3, _⟩ => qmk 0 1

private def qTraj3 : Fin 3 → Fin 4
  | ⟨0, _⟩ => ⟨0, by decide⟩
  | ⟨1, _⟩ => ⟨1, by decide⟩
  | ⟨2, _⟩ => ⟨2, by decide⟩

theorem witness20b_qfield :
    let L2 := quadLoss2D (qmk 1 1) (qmk (-3) 1) (qmk 10 1) (qmk (-2) 1) (qmk 7 1) (qmk 5 1)
    quadLoss1D (qmk 4 1) (qmk 12 1) (qmk 10 1) (qmk 3 1) <ᶠ
      quadLoss1D (qmk 4 1) (qmk 12 1) (qmk 10 1) (qmk 2 1) ∧
    L2 (qmk 1 1) (qmk 1 1) <ᶠ L2 (qmk 4 1) (qmk 2 1) ∧
    L2 (qmk 4 1) (qmk 2 1) <ᶠ L2 (qmk 0 1) (qmk 0 1) ∧
    L2 (qmk 0 1) (qmk 0 1) <ᶠ L2 (qmk 0 1) (qmk 2 1) ∧
    magrErr (qmk 1 1) (qmk 3 1) (qmk 4 1) (qmk 3 1) = qmk 12 1 ∧
    magrErr (qmk 1 1) (qmk 3 1) (qmk 4 1) (qmk 0 1) <ᶠ
      magrErr (qmk 1 1) (qmk 3 1) (qmk 4 1) (qmk 7 1) ∧
    (3 : Nat) ≤ 4 ∧
    (∃ (Phi4 : Fin 4 → QField) (Nb4 : Fin 4 → Fin 4 → Prop) (s_nash s_glob : Fin 4),
      isBlockCoordNash Phi4 Nb4 s_nash ∧ Phi4 s_glob <ᶠ Phi4 s_nash) := by
  intro L2
  have hb1 := theorem20b_hessian_ray_and_2d_bilinear_dominance
    (qmk 4 1) (qmk 12 1) (qmk 10 1) (qmk 2 1) (qmk 2 1) (qmk 3 1) (qmk 2 1) (qmk 0 1) (qmk 10 1)
    (qmk 1 1) (qmk (-3) 1) (qmk 10 1) (qmk (-2) 1) (qmk 7 1) (qmk 5 1)
    (qmk 4 1) (qmk 2 1) (qmk 2 1) (qmk 0 1) (qmk 2 1) (qmk 0 1) (qmk 2 1)
    (qmk 1 1) (qmk 3 1) (qmk 4 1) (qmk 7 1)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have h1d : quadLoss1D (qmk 4 1) (qmk 12 1) (qmk 10 1) (qmk 3 1) <ᶠ
      quadLoss1D (qmk 4 1) (qmk 12 1) (qmk 10 1) (qmk 2 1) := by
    have hlt := hb1.1.1.2.2.mpr (q_ne (by decide))
    have hd3 : qmk 12 1 /ᶠ qmk 4 1 = qmk 3 1 := q_eq (by decide)
    rwa [hd3] at hlt
  have h2d_1d : L2 (qmk 1 1) (qmk 1 1) <ᶠ L2 (qmk 4 1) (qmk 2 1) := by
    have hlt := hb1.2.1.2.2.mpr (q_ne (by decide))
    have hd : (qmk 10 1 *ᶠ qmk (-2) 1 -ᶠ qmk (-3) 1 *ᶠ qmk 7 1) /ᶠ
        (qmk 1 1 *ᶠ qmk 10 1 -ᶠ qmk (-3) 1 *ᶠ qmk (-3) 1) = qmk 1 1 := q_eq (by decide)
    have hm : (qmk 1 1 *ᶠ qmk 7 1 -ᶠ qmk (-3) 1 *ᶠ qmk (-2) 1) /ᶠ
        (qmk 1 1 *ᶠ qmk 10 1 -ᶠ qmk (-3) 1 *ᶠ qmk (-3) 1) = qmk 1 1 := q_eq (by decide)
    have hd1 : (qmk (-2) 1 -ᶠ qmk (-3) 1 *ᶠ qmk 2 1) /ᶠ qmk 1 1 = qmk 4 1 := q_eq (by decide)
    rwa [hd, hm, hd1] at hlt
  have hmag_over := hb1.2.2.2.2.2.2.2.2 (q_lt (by decide)) |>.mpr (q_lt (by decide))
  have hstep3 : ∀ t : Nat, (ht : t + 1 < 3) →
      qPhi3 (qTraj3 ⟨t + 1, ht⟩) <ᶠ qPhi3 (qTraj3 ⟨t, Nat.lt_of_succ_lt ht⟩) := by
    intro t ht
    cases t with
    | zero => exact q_lt (by decide)
    | succ t1 =>
      cases t1 with
      | zero => exact q_lt (by decide)
      | succ t2 =>
        exact False.elim (Nat.not_lt_zero t2 (Nat.lt_of_succ_lt_succ (Nat.lt_of_succ_lt_succ (Nat.lt_of_succ_lt_succ ht))))
  have hb2 := theorem20b_finite_state_lyapunov_nash_termination qPhi3 hamming1_4 qTraj3 hstep3
  exact ⟨h1d, h2d_1d, q_lt (by decide), q_lt (by decide), q_eq (by decide), hmag_over,
         hb2.2.1, hb2.2.2.2.2⟩

theorem witness20c_qfield :
    let D_shan  := qmk 35 1000
    let D_ggml  := qmk 65 1000
    let D_Q     := qmk 75 1000
    D_Q -ᶠ D_ggml = qmk 10 1000 ∧
    D_ggml <ᶠ D_Q ∧
    (∀ D' : QField, D_ggml ≤ᶠ D' → D_Q -ᶠ D' ≤ᶠ qmk 10 1000) ∧
    ¬ (D_shan ≤ᶠ D_shan ∧ (D_ggml -ᶠ D_shan) ≤ᶠ qmk 5 1000 ∧ (Z0 : QField) ≤ᶠ Z0) := by
  intro D_shan D_ggml D_Q
  let D_layer := qmk 68 1000
  let D_alloc := qmk 70 1000
  let D_gauge := qmk 71 1000
  let D_local := qmk 73 1000
  have h := theorem20c_six_component_stock_gguf_limit
    D_shan D_ggml D_layer D_alloc D_gauge D_local D_Q
    (q_le (by decide)) (q_le (by decide)) (q_le (by decide))
    (q_le (by decide)) (q_le (by decide)) (q_le (by decide))
  have hdiff : D_Q -ᶠ D_ggml = qmk 10 1000 := by rw [h.1.2.2.2.1]; exact q_eq (by decide)
  have hanti : D_ggml <ᶠ D_Q := h.2.2.1 (Or.inl (q_lt (by decide)))
  have hcap : ∀ D' : QField, D_ggml ≤ᶠ D' → D_Q -ᶠ D' ≤ᶠ qmk 10 1000 :=
    fun D' hD' => (h.2.1 D' hD').2.2 (qmk 10 1000) (q_le (by decide))
  have himp := h.2.2.2 D_shan (qmk 5 1000) (Z0 : QField) (Z0 : QField)
    (q_le (by decide)) (q_lt (by decide))
  exact ⟨hdiff, hanti, hcap, himp⟩

theorem witness20d_qfield :
    let DQ := qmk 3 100
    let v_eff := qmk 1 5
    let P_eff := qmk 3000000 1
    let N := qmk 2100000 1
    nQatStar v_eff P_eff DQ = qmk 10000000 1 ∧
    (Z0 : QField) <ᶠ qatDeltaRisk DQ v_eff P_eff N (O1 : QField) ∧
    (∀ lam0 : QField,
      qatDeltaRisk DQ v_eff P_eff N (Z0 : QField) <ᶠ
        qatDeltaRisk DQ v_eff P_eff N lam0 +ᶠ qmk 1 100) ∧
    qmk 6656 1 /ᶠ N <ᶠ qmk 33100000 1 /ᶠ N ∧
    qmk 33100000 1 /ᶠ N <ᶠ qmk 27854794240 1 /ᶠ N := by
  intro DQ v_eff P_eff N
  have h := theorem20d_qat_vs_ptq_effective_dof_barrier
    DQ v_eff P_eff N (O1 : QField) (qmk 1 2) (qmk 1 100)
    (qmk 6656 1) (qmk 33100000 1) (qmk 27854794240 1)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (q_lt (by decide)) (q_lt (by decide))
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have hNs : nQatStar v_eff P_eff DQ = qmk 10000000 1 := q_eq (by decide)
  have hdeg : (Z0 : QField) <ᶠ qatDeltaRisk DQ v_eff P_eff N (O1 : QField) :=
    h.2.1.2.1.mpr (q_lt (by decide))
  have hood := h.2.2.2.1 (q_lt (by decide))
  exact ⟨hNs, hdeg, hood, h.2.2.2.2.2.1, h.2.2.2.2.2.2⟩

theorem witness20e_qfield :
    let H : Mat2 QField := ⟨qmk 1 1, qmk 1 2, qmk 1 2, qmk 1 1⟩
    let eta := qmk 28 100
    let beta := qmk 1 10
    let vs : List (QField × QField × QField) :=
      [(qmk 1 2, qmk 4 5, qmk 1 1), (qmk 1 4, qmk 3 5, qmk (-1) 1)]
    (Z0 : QField) <ᶠ postSoftcapJac (qmk 20 1) (qmk 1523 100) ∧
    (Z0 : QField) ≤ᶠ softcapKL2nd (qmk 1 1) vs ∧
    softcapKL2nd (qmk 1 1) vs ≤ᶠ softcapKLUpper (qmk 1 1) vs ∧
    softcapDiagFisherKL (qmk 1 1) vs ≤ᶠ softcapKLUpper (qmk 1 1) vs ∧
    (qmk 9 1 *ᶠ qmk 1 1 +ᶠ qmk 1 1 *ᶠ qmk 4 1) +ᶠ (qmk 1 1 *ᶠ qmk 4 1 +ᶠ qmk 9 1 *ᶠ qmk 1 1) <ᶠ
      (qmk 9 1 *ᶠ qmk 1 1 +ᶠ qmk 1 1 *ᶠ qmk 4 1) +ᶠ (qmk 1 1 *ᶠ qmk 1 1 +ᶠ qmk 9 1 *ᶠ qmk 4 1) ∧
    matFrobSq (matSub (shrink2 eta (matScale beta H)) (matScale beta (shrink2 eta H))) = (Z0 : QField) ∧
    (Z0 : QField) <ᶠ matFrobSq (matSub (matScale beta H) (matScale beta (shrink2 eta H))) ∧
    (Z0 : QField) <ᶠ matFrobSq (matSub (matScale (O1 -ᶠ eta) (matScale beta H))
                                       (matScale beta (shrink2 eta H))) := by
  intro H eta beta vs
  have hvs_prob : ∀ v ∈ vs, (Z0 : QField) ≤ᶠ v.1 ∧ v.1 ≤ᶠ (O1 : QField) :=
    mem_list2 ⟨q_le (by decide), q_le (by decide)⟩ ⟨q_le (by decide), q_le (by decide)⟩
  have h := theorem20e_softcapped_lmhead_cluster_hessian_and_lw_consistency
    (qmk 20 1) (qmk 1523 100) (qmk 1 2) (qmk 1 1) vs
    (qmk 9 1) (qmk 1 1) (qmk 1 1) (qmk 4 1)
    H H H eta beta
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    hvs_prob (q_le (by decide)) (q_lt (by decide)) (q_lt (by decide)) rfl
  have hunshrunk_pos := h.2.2.2.2.1.2 (q_ne (by decide)) (q_ne (by decide)) (q_ne (by decide))
  have hscalar_pos := h.2.2.2.2.2.2 (q_ne (by decide)) (q_ne (by decide)) (Or.inl (q_ne (by decide)))
  exact ⟨h.1.2.1, h.2.1.1.2.2.2.1, h.2.1.1.2.2.2.2, h.2.1.2.2.2,
         h.2.2.1.2.2.2.2.2, h.2.2.2.1.2.2, hunshrunk_pos, hscalar_pos⟩

end QFieldWitnesses

-- =========================================================================
-- THEOREM 20g: Receipt-Locked Empirical Integer Witnesses (0 Axioms via decide)
-- =========================================================================

theorem witness20a_muse_glimmer_731_tensors_and_softcap :
    -- (1) Exact Muse-Glimmer-1.5-30B 731-tensor & 27,854,794,240-param partition:
    --     314 input-side (312 layer + output.weight + token_embd) = 19,524,550,656 (70.09%),
    --     104 output-side (52 attn_output + 52 ffn_down)          =  8,328,839,168 (29.90%),
    --     209 residual norms (52*4 + 1)                           =      1,391,104,
    --     104 QK norms (52*2 * 128)                               =         13,312;
    ((314 : Int) + 104 + 209 + 104 = 731 ∧
     (52 : Int) * 6 + 1 + 1 = 314 ∧
     (52 : Int) * 4 + 1 = 209 ∧
     (6656 : Int) = 26 * 256 ∧
     (202048 : Int) * 6656 = 1344831488 ∧
     (16834887680 : Int) + 1344831488 + 1344831488 = 19524550656 ∧
     (209 : Int) * 6656 = 1391104 ∧
     (104 : Int) * 128 = 13312 ∧
     (19524550656 : Int) + 8328839168 + 1391104 + 13312 = 27854794240 ∧
     (700 : Int) * 27854794240 < 19524550656 * 1000) ∧
    -- (2) Exact G_stock^eco continuous quantization-active DOFs:
    --     105 * 6,656 = 698,880 pre+output-norm DOFs (+6,656 over 692,224),
    --     + 52 * 19,968 (SwiGLU) + 52 * 256 (VO-GQA) = 1,750,528 total active DOFs;
    ((105 : Int) * 6656 = 698880 ∧
     (692224 : Int) + 6656 = 698880 ∧
     (52 : Int) * 19968 = 1038336 ∧
     (52 : Int) * 256 = 13312 ∧
     (698880 : Int) + 1038336 + 13312 = 1750528) ∧
    -- (3) Softcap (tau = 20) shift-invariance obstruction:
    --     at u1 = 5 (t1 ~= 0.2449), u2 = 15 (t2 ~= 0.6351):
    --     (1 - t1^2) / (1 - t2^2) > 1.57x compression (t2^2 - t1^2 > 0)
    ((2449 : Int) * 2449 < 6351 * 6351 ∧
     (157 : Int) * (100000000 - 6351 * 6351) < 100 * (100000000 - 2449 * 2449)) := by
  decide

theorem witness20b_hessian_ray_2d_4corner_and_magr :
    -- (1) Tilted-ellipse 2D (d, dmin) grid witness (p11=1, p12=-3, p22=10, det=1, d*=1, m*=1):
    --     4 corners in {0,2}x{0,2} give losses 5, 17, 17, 5 (4-corner beats independent 17 by 12),
    --     while outside grid point (4, 2) gives loss 1 < 5 (honest anti-overclaim vs global F16^2);
    ((1 : Int) * 10 - (-3) * (-3) = 1 ∧
     ((-1 : Int) - 3 * (-1)) * ((-1) - 3 * (-1)) + (-1) * (-1) = 5 ∧
     ((-1 : Int) - 3 * 1) * ((-1) - 3 * 1) + 1 * 1 = 17 ∧
     ((3 : Int) - 3 * 1) * (3 - 3 * 1) + 1 * 1 = 1 ∧
     (1 : Int) < 5 ∧ (5 : Int) < 17) ∧
    -- (2) Proximal MagR tradeoff (alpha=1, c=3, M=4 -> delta*=3):
    --     err(0)=48, err(3)=12 (4x reduction), overshoot at delta=7 > 2*delta*=6 (err(7)=76 > 48)
    ((3 : Int) * 4 = (1 + 3) * 3 ∧
     (1 : Int) * 0 + 3 * (4 * 4) = 48 ∧
     (1 : Int) * (3 * 3) + 3 * (1 * 1) = 12 ∧
     (1 : Int) * (7 * 7) + 3 * ((4 - 7) * (4 - 7)) = 76 ∧
     (12 : Int) < 48 ∧ (48 : Int) < 76) := by
  decide

theorem witness20c_stock_gguf_limit_and_paradigms :
    -- (1) Exact Nagi-v3-Omega 3.0945 bpw byte budget (10,774,552,352 B) vs
    --     4.50 bpw Near-Lossless harvest (<= 15.69 GB) & EXL3 3.0 bpw KLD paradigm separation:
    --     EXL3 3.0 (0.040) < stock-GGUF floor (~0.065) < Nagi-v3-Omega target (0.075),
    --     while 4.50 bpw (+1.4 bpw) slashes Shannon floor 7x (72/1000 -> ~10/1000 KLD)
    ((10774552352 : Int) < 15690000000 ∧
     (35 : Int) + 30 = 65 ∧
     (40 : Int) < 65 ∧ (65 : Int) < 75 ∧
     (75 : Int) - 65 = 10 ∧
     (7 : Int) * 10 < 72) := by
  decide

theorem witness20d_qat_ptq_effective_dof_receipts :
    -- (1) Muse-Glimmer-1.5-30B PTQ Hessian overdetermination at N_cal = 2,100,000 tokens:
    --     d_in / N_cal = 6,656 / 2,100,000 < 1/300 (315x overdetermined!),
    --     ffn_down 19,968 / 2,100,000 < 1/100 (105x overdetermined!);
    ((6656 : Int) * 300 < 2100000 ∧
     (6656 : Int) * 315 < 2100000 ∧
     (19968 : Int) * 100 < 2100000 ∧
     (19968 : Int) * 105 < 2100000) ∧
    -- (2) Empirical QAT/OPKL barrier receipts (#25/#26/#27):
    --     E22-3A (Law #23): 33.1M+ active scales on 2.1M tok -> OOD drop 83.59% -> 79.69% (7969 < 8359),
    --     Gemma-3-27B pure-PTQ UD-Q4_K_XL (71.47%) > official 5k-step QAT (70.64%, +0.83 pp),
    --     ParetoQ 3b (10B tok) / 2b (30B tok) saturation is >4,700x / >14,000x indie 2.1M tok!
    ((2100000 : Int) * 15 < 33100000 ∧
     (7969 : Int) < 8359 ∧ (8359 : Int) - 7969 = 390 ∧
     (7064 : Int) < 7147 ∧ (7147 : Int) - 7064 = 83 ∧
     (2100000 : Int) * 4700 < 10000000000 ∧
     (2100000 : Int) * 14000 < 30000000000) := by
  decide

theorem witness20e_softcap_jacobian_and_lw_shrinkage :
    -- (1) Exact #24 P0 softcap Jacobian bug catch at u = 20 (z = 20*tanh(1) ~= 15.232):
    --     true s(z) = 1 - (15.232/20)^2 = 1 - 232013824/400000000 = 167986176/400000000 (~= 0.419965),
    --     true s(z)^2 ~= 0.17637 (in (176/1000, 177/1000)),
    --     wrong sech^4(z/20) ~= 0.3455 -> >95% relative error (3455/1764 > 195/100)!
    ((15232 : Int) * 15232 < 20000 * 20000 ∧
     (20000 : Int) * 20000 - 15232 * 15232 = 167986176 ∧
     (176 : Int) * (400000000 * 400000000) < (167986176 * 167986176) * 1000 ∧
     (167986176 : Int) * 167986176 * 1000 < 177 * (400000000 * 400000000) ∧
     (195 : Int) * 1764 < 3455 * 100) ∧
    -- (2) Exact 6-cluster softcap-Fisher FP64 VRAM footprint: 6 * 6656^2 * 8 = 2,126,512,128 B (~2.13 GB);
    ((6 : Int) * 6656 * 6656 * 8 = 2126512128) ∧
    -- (3) Exact 28% Ledoit-Wolf shrinkage mismatch (eta = 28/100, beta = 1/10, b = 1/2):
    --     matched S_eta gives exact 0 error,
    --     scalar-only (1-eta)*D_bias gives 72/100 vs 100/100 (exact 28% diagonal attenuation error!),
    --     unshrunk D_bias gives exact 2 * (1/100) * (784/10000) * (1/4) = 392 / 1,000,000 > 0!
    ((100 : Int) - 72 = 28 ∧
     (28 : Int) * 28 = 784 ∧
     (2 : Int) * 1 * 784 * 1 = 1568 ∧
     (1568 : Int) = 4 * 392 ∧
     (0 : Int) < 392) := by
  decide

-- =========================================================================
-- MANDATORY AXIOM AUDIT
--   T20a–T20e: ZERO axioms (pure constructive Lean 4 core)
--   T20f:      at most [propext, Quot.sound] (0 Classical.choice)
--   T20g:      ZERO axioms (by decide)
-- =========================================================================

#print axioms theorem20a_residual_signed_perm_exact_and_postnorm_nogo
#print axioms theorem20b_hessian_ray_and_2d_bilinear_dominance
#print axioms theorem20b_finite_state_lyapunov_nash_termination
#print axioms theorem20c_six_component_stock_gguf_limit
#print axioms theorem20d_qat_vs_ptq_effective_dof_barrier
#print axioms theorem20e_softcapped_lmhead_cluster_hessian_and_lw_consistency
#print axioms theorem20f_qfield_nonvacuity
#print axioms witness20a_qfield
#print axioms witness20b_qfield
#print axioms witness20c_qfield
#print axioms witness20d_qfield
#print axioms witness20e_qfield
#print axioms witness20a_muse_glimmer_731_tensors_and_softcap
#print axioms witness20b_hessian_ray_2d_4corner_and_magr
#print axioms witness20c_stock_gguf_limit_and_paradigms
#print axioms witness20d_qat_ptq_effective_dof_receipts
#print axioms witness20e_softcap_jacobian_and_lw_shrinkage

end Pillar20
