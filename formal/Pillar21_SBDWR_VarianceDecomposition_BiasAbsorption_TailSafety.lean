/-
  Pillar21_SBDWR_VarianceDecomposition_BiasAbsorption_TailSafety.lean
  Formal Verification of Pillar XXI — Nagi-SBDWR (Statistical-Based Dead Weight Reduction):
  Variance Decomposition, Exact Bias Absorption & Centered-Covariance Loewner Dominance,
  Conditional Schur-Complement Projection vs. FLAP & Zero-Bias Sink Projection for bias=False,
  Deep-Horizon Mean vs. Median Compounding & Sparse Specialist Catastrophe,
  Multi-Domain Minimax Variance & Exact Fourth-Moment Kurtosis Tail-Safety Guard, and
  Joint SBDWR Bit-Reallocation Rate-Distortion & Centered vs. Uncentered Allocation Inversion:

    T21a. `theorem21a_variance_absorption_and_loewner_dominance`:
          (i)   Exact bias-variance constant-folding identity over an arbitrary finite
                weighted distribution `ds : List (F × F)` (`Σ p_i = 1`):
                `mseDist ds c = varDist ds + (meanDist ds - c)^2 ≥ varDist ds`,
                exact equality iff `c = meanDist ds` (unique L2 optimal constant),
                exact second-moment split `secondMomDist ds = varDist ds + (meanDist ds)^2`,
                and exact bias-absorption output MSE `foldedErrDist ds w b c = w^2 * (varDist ds + (meanDist ds - c)^2)`;
          (ii)  Exact Dead-Variance Zero-Error Collapse: when `varDist ds = 0` (including any
                constant channel `∀ (p, x) ∈ ds, x = mu`), even if `mu ≠ 0` and `w ≠ 0` so uncentered
                Wanda/imatrix assigns strictly positive importance `w^2 * H = w^2 * mu^2 > 0`,
                zeroing `w → 0` and absorbing `b' = b + w*mu` achieves exact `0` distortion
                (`foldedErrDist ds w b mu = 0 < w^2 * secondMomDist ds`);
          (iii) Exact Centered-Covariance Loewner Dominance: for any 2D weight error `e = (e1, e2)`,
                symmetric uncentered second-moment `H`, mean `mu = (mu1, mu2)`, and centered covariance
                `Sigma = H - mu*mu^T`,
                `quad2 Sigma e = quad2 H e - (e1*mu1 + e2*mu2)^2 ≤ quad2 H e`,
                with strict inequality iff `e1*mu1 + e2*mu2 ≠ 0`.

    T21b. `theorem21b_conditional_schur_variance_and_biasfree_sink_projection`:
          (i)   Conditional Schur-Complement Dominance over Marginal Variance (strictly beats FLAP!):
                for 2-channel covariance `[[s_KK, s_KS], [s_KS, s_SS]]` (`s_KK > 0`, `det = s_KK*s_SS - s_KS^2 ≥ 0`),
                optimal affine predictor `a* = s_KS / s_KK`, `c* = mu_S - a* * mu_K` achieves
                conditional Schur variance `v_cond = s_SS - s_KS^2 / s_KK = det / s_KK ≥ 0`,
                exact completion-of-squares excess `s_KK * (a - a*)^2 + (mu_S - a*mu_K - c)^2 ≥ 0`,
                strict dominance over FLAP marginal constant-folding (`v_cond < s_SS ↔ s_KS ≠ 0`),
                and exact zero-error collapse `v_cond = 0 ↔ det = 0` even when `s_SS > 0`;
          (ii)  Zero-Bias Sink Projection (Bias-Free Stock-GGUF Cure!): when `bias=False` forbids
                adding a bias tensor, projecting `w_S * mu_S` onto an uncorrelated kept sink channel
                `x_0` (`mu_0 ≠ 0`, `s_0 ≥ 0`) via `w_0' = w_0 + w_S * (mu_S / mu_0)` cancels 100% of
                static DC bias (`0` mean error), yielding MSE `w_S^2 * (s_S + (mu_S/mu_0)^2 * s_0)`
                vs uncompensated pruning `w_S^2 * (s_S + mu_S^2)`, strictly dominating uncompensated
                pruning iff `s_0 < mu_0^2` (i.e., `CV_0^2 = s_0 / mu_0^2 < 1`), and recovering exact
                bias-enabled optimum `w_S^2 * s_S` whenever `s_0 = 0`.

    T21c. `theorem21c_mean_vs_median_horizon_compounding_and_sparse_catastrophe`:
          (i)   Deep-Horizon Bias-vs-Variance Crossover (`L*`): across `L > 0` residual layers,
                `E_mean(L) = L * v_mean` vs biased folding `E_med(L) = L * v_med + L^2 * delta^2`
                (`delta ≠ 0`), exact difference `L * (L * delta^2 - (v_mean - v_med)) = L * delta^2 * (L - L*)`,
                exact iff `E_med(L) > E_mean(L) ↔ L * delta^2 > v_mean - v_med ↔ L > L*` where
                `L* = (v_mean - v_med) / delta^2`: even when median beats mean per layer
                (`v_med < v_mean`), deep networks (`L > L*`) strictly explode under biased folding;
          (ii)  Rare-Support / Sparse Specialist Catastrophe (two-point Bernoulli mixture
                `P(x = a) = p`, `P(x = 0) = 1 - p`, `p ∈ (0, 1)`, `a ≠ 0`):
                exact `mu = p*a`, `v = p*(1-p)*a^2`, active-token conditional error under `c = 0` is `a^2`,
                exact amplification ratio `a^2 / v = 1 / (p*(1-p)) > 1/p` exceeding any bound `M > 0`
                for `p < 1/M`; mean-folding (`c = p*a`) incurs strictly positive distortion `p^2*a^2 > 0`
                on inactive tokens vs `0` for `c = 0`, with exact global L2 gap `E_zero - E_mean = (p*a)^2 > 0`.

    T21d. `theorem21d_minimax_domain_variance_and_kurtosis_tail_guard`:
          (i)   Multi-Domain Minimax Variance Bound over arbitrary finite domain mixtures `doms : List (F × F)`:
                if a rare domain `(pi_rare, v_rare)` (`0 < pi_rare < 1`, `v_rare > 0`) is mixed with
                zero-variance domains, `v_pool = pi_rare * v_rare` underestimates `v_rare` by exact
                factor `1 / pi_rare > 1` (falsifying pooled-only gating whenever
                `pi_rare * w^2 * v_rare ≤ tau < w^2 * v_rare`), whereas enforcing per-domain max guard
                `∀ (pi, v) ∈ doms, w^2 * v ≤ tau` uniformly guarantees `w^2 * pooledVar doms ≤ tau`
                over the entire probability simplex;
          (ii)  Exact Fourth-Moment Kurtosis Blowup on Sparse Specialist (`P(x = a) = p`, `P(x = 0) = 1 - p`,
                `0 < p < 1`, `a ≠ 0`):
                exact `E[(x - mu)^4] = p*(1-p)*(1 - 3*p + 3*p^2)*a^4`,
                exact standardized kurtosis
                `kappa = (1 - 3*p + 3*p^2) / (p*(1-p)) = 1/(p*(1-p)) - 3 = (1 - 2*p)^2 / (p*(1-p)) + 1`,
                strictly exceeding any threshold `K ≥ 0` whenever `p < 1 / (K + 3)`,
                PLUS constructive proof that for ANY `(tau_2 > 0, tau_inf > 0)` there exists a sparse
                specialist passing `v ≤ tau_2` while violating `a^2 > tau_inf`, establishing necessity
                of joint `(var_max ≤ tau_2 ∧ peak_tail ≤ tau_inf)` safety gating.

    T21e. `theorem21e_sbdwr_bit_reallocation_and_centered_allocation_dominance`:
          (i)   Joint SBDWR Pruning + Mixed-Precision Rate-Distortion Bit Reallocation:
                folding channel `S` (`v_S ≥ 0`, baseline distortion factor `r_S`) and reallocating its
                freed bits `b_S` to upgrade channel `K` (`v_K > 0`, `r_new < r_old`, exact bitrate
                conservation `0 + (b_K + b_S) = b_S + b_K`) strictly beats baseline
                `w_S^2 * v_S * r_S + w_K^2 * v_K * r_old` iff
                `w_S^2 * v_S * (1 - r_S) < w_K^2 * v_K * (r_old - r_new)` (and beats ideal unpruned
                `w_K^2 * v_K * r_old` iff `w_S^2 * v_S < w_K^2 * v_K * (r_old - r_new)`), giving a
                guaranteed free lunch whenever `v_S = 0`;
          (ii)  Centered vs. Uncentered Bit-Allocation Inversion: for equal-weight channels
                (`w1^2 = w2^2 > 0`) with `H2 = mu2^2 + v2 < mu1^2 + v1 = H1` yet `v1 < v2`
                (forcing `mu1^2 - mu2^2 > v2 - v1 > 0`), the uncentered Wanda/imatrix/GPTQ choice
                assigning `r_hi < r_lo` to channel 1 strictly wins the miscalibrated uncentered proxy
                (`U_uncent < U_cent`) while strictly losing true centered distortion (`D_cent < D_uncent`)
                by exact wasted distortion `w1^2 * (v2 - v1) * (r_lo - r_hi) > 0`.

    T21f. `theorem21f_qfield_nonvacuity` & direct `QField` instantiations (`witness21a_qfield`..`witness21e_qfield`)
          of ALL 5 headline theorems (`[propext, Quot.sound]` only, `0 Classical.choice`).

    T21g. Concrete integer/rational witnesses (`witness21a_...`..`witness21e_...` via `by decide`, `0` axioms)
          verifying dead-variance zero-error collapse, 2D Loewner dominance, collinear Schur zero-error
          dominance over FLAP, `CV_0^2 < 1` vs `CV_0^2 > 1` sink projection, `L* = 16` deep-horizon
          crossover at `L = 52` & `L = 64`, `p = 1/100` (`kappa = 9703/99 > 98`) and `p = 1/1000`
          (`kappa = 997003/999 > 998`) kurtosis blowup, 50x rare-domain underestimation, and
          SBDWR bit-reallocation & centered-allocation dominance.

  Zero external dependencies (pure Lean 4.37.1 core), zero `sorry`, zero `admit`,
  zero custom axioms, ZERO axioms in ALL abstract theorems (`T21a–T21e`),
  ZERO `Classical.choice` in ALL `QField` instantiations (`T21f`),
  and ZERO axioms in ALL concrete witnesses (`T21g`).
-/

set_option linter.unusedVariables true

namespace Pillar21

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
def fpow4 (a : F) : F := OrderedField.mul (OrderedField.mul a a) (OrderedField.mul a a)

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

private theorem sub_add_eq_sub_sub (a b c : F) : a -ᶠ (b +ᶠ c) = (a -ᶠ b) -ᶠ c := by
  unfold fsub; rw [neg_add, OrderedField.add_assoc]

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

private theorem fthree_mul (a : F) : fthree *ᶠ a = a +ᶠ a +ᶠ a := by
  unfold fthree; rw [right_distrib, ftwo_mul, OrderedField.one_mul]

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

private theorem mul_sq_eq (a b : F) : (a *ᶠ b) *ᶠ (a *ᶠ b) = (a *ᶠ a) *ᶠ (b *ᶠ b) := by
  rw [OrderedField.mul_assoc a b, mul_left_comm b a b, ← OrderedField.mul_assoc a a]

private theorem fpow4_mul (a b : F) : fpow4 (a *ᶠ b) = fpow4 a *ᶠ fpow4 b := by
  unfold fpow4
  rw [mul_sq_eq a b, mul_sq_eq (a *ᶠ a) (b *ᶠ b)]

private theorem fpow4_neg (a : F) : fpow4 (⁻ᶠ a) = fpow4 a := by
  unfold fpow4; rw [neg_mul_neg]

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

private theorem sq_pos_iff_ne_zero (a : F) : Z0 <ᶠ a *ᶠ a ↔ a ≠ Z0 := by
  constructor
  · intro h ha; rw [ha, mul_zero] at h; exact lt_irrefl Z0 h
  · exact sq_pos_of_ne_zero

private theorem zero_lt_one : (Z0 : F) <ᶠ O1 := by
  have hle : (Z0 : F) ≤ᶠ O1 := by have hsq := sq_nonneg (O1 : F); rw [mul_one] at hsq; exact hsq
  exact lt_of_le_of_ne hle OrderedField.zero_ne_one

private theorem ftwo_pos : (Z0 : F) <ᶠ ftwo := add_pos zero_lt_one zero_lt_one

private theorem fthree_pos : (Z0 : F) <ᶠ fthree := add_pos ftwo_pos zero_lt_one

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

private theorem div_self {a : F} (ha : a ≠ Z0) : a /ᶠ a = O1 :=
  OrderedField.mul_inv_cancel a ha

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

private theorem mul_div_mul_right {a b c : F} (hb : b ≠ Z0) (hc : c ≠ Z0) :
    (a *ᶠ c) /ᶠ (b *ᶠ c) = a /ᶠ b := by
  apply mul_right_cancel (mul_ne_zero hb hc)
  rw [div_mul_cancel (mul_ne_zero hb hc), ← OrderedField.mul_assoc, div_mul_cancel hb]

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

private theorem inv_lt_inv_of_pos {a b : F} (ha : Z0 <ᶠ a) (h : a <ᶠ b) :
    O1 /ᶠ b <ᶠ O1 /ᶠ a := by
  have hb : Z0 <ᶠ b := lt_trans ha h
  apply (div_lt_iff_lt_mul hb).mpr
  rw [div_mul_eq_mul_div, OrderedField.one_mul]
  apply (lt_div_iff_mul_lt ha).mpr
  rwa [OrderedField.one_mul]

-- =========================================================================
-- Discrete Weighted Distribution, 2D Symmetric Quadratic & Bernoulli Helpers
-- =========================================================================

def sumProb : List (F × F) → F
  | [] => Z0
  | (p, _) :: rest => p +ᶠ sumProb rest

def meanDist : List (F × F) → F
  | [] => Z0
  | (p, x) :: rest => p *ᶠ x +ᶠ meanDist rest

def secondMomDist : List (F × F) → F
  | [] => Z0
  | (p, x) :: rest => p *ᶠ (x *ᶠ x) +ᶠ secondMomDist rest

def mseDistAux (c : F) : List (F × F) → F
  | [] => Z0
  | (p, x) :: rest => p *ᶠ ((x -ᶠ c) *ᶠ (x -ᶠ c)) +ᶠ mseDistAux c rest

def mseDist (ds : List (F × F)) (c : F) : F := mseDistAux c ds

def varDist (ds : List (F × F)) : F := mseDistAux (meanDist ds) ds

def foldedErrDistAux (w b c : F) : List (F × F) → F
  | [] => Z0
  | (p, x) :: rest =>
      let err := (w *ᶠ x +ᶠ b) -ᶠ (b +ᶠ w *ᶠ c)
      p *ᶠ (err *ᶠ err) +ᶠ foldedErrDistAux w b c rest

def foldedErrDist (ds : List (F × F)) (w b c : F) : F := foldedErrDistAux w b c ds

def fourthCentralAux (mu : F) : List (F × F) → F
  | [] => Z0
  | (p, x) :: rest => p *ᶠ fpow4 (x -ᶠ mu) +ᶠ fourthCentralAux mu rest

def fourthCentralDist (ds : List (F × F)) : F := fourthCentralAux (meanDist ds) ds

structure Vec2 (F : Type) where
  v0 : F
  v1 : F

structure Sym2 (F : Type) where
  a11 : F
  a12 : F
  a22 : F

def quad2 (M : Sym2 F) (e : Vec2 F) : F :=
  M.a11 *ᶠ (e.v0 *ᶠ e.v0) +ᶠ ftwo *ᶠ M.a12 *ᶠ (e.v0 *ᶠ e.v1) +ᶠ M.a22 *ᶠ (e.v1 *ᶠ e.v1)

def centeredCov2 (H : Sym2 F) (mu : Vec2 F) : Sym2 F :=
  ⟨H.a11 -ᶠ mu.v0 *ᶠ mu.v0,
   H.a12 -ᶠ mu.v0 *ᶠ mu.v1,
   H.a22 -ᶠ mu.v1 *ᶠ mu.v1⟩

def bernoulliDist (p a : F) : List (F × F) := [(p, a), (O1 -ᶠ p, Z0)]

private theorem mseDistAux_shift (mu c : F) :
    ∀ ds : List (F × F),
      mseDistAux c ds =
        mseDistAux mu ds +ᶠ ftwo *ᶠ (mu -ᶠ c) *ᶠ (meanDist ds -ᶠ sumProb ds *ᶠ mu) +ᶠ
        sumProb ds *ᶠ ((mu -ᶠ c) *ᶠ (mu -ᶠ c))
  | [] => by
    dsimp [mseDistAux, meanDist, sumProb]
    rw [zero_mul, sub_self, mul_zero, zero_mul, add_zero, add_zero]
  | (p, x) :: rest => by
    have ih := mseDistAux_shift mu c rest
    dsimp [mseDistAux, meanDist, sumProb]
    have hsplit : x -ᶠ c = (x -ᶠ mu) +ᶠ (mu -ᶠ c) := by
      unfold fsub
      rw [OrderedField.add_assoc x (⁻ᶠ mu), ← OrderedField.add_assoc (⁻ᶠ mu) mu,
          OrderedField.add_left_neg, OrderedField.zero_add]
    have hsq : p *ᶠ ((x -ᶠ c) *ᶠ (x -ᶠ c)) =
        p *ᶠ ((x -ᶠ mu) *ᶠ (x -ᶠ mu)) +ᶠ
        ftwo *ᶠ (mu -ᶠ c) *ᶠ (p *ᶠ x -ᶠ p *ᶠ mu) +ᶠ
        p *ᶠ ((mu -ᶠ c) *ᶠ (mu -ᶠ c)) := by
      rw [hsplit, sq_add_expand, OrderedField.left_distrib, OrderedField.left_distrib]
      congr 1; congr 1
      calc p *ᶠ (ftwo *ᶠ (x -ᶠ mu) *ᶠ (mu -ᶠ c))
          = (ftwo *ᶠ (mu -ᶠ c)) *ᶠ (p *ᶠ (x -ᶠ mu)) := by
            rw [OrderedField.mul_assoc ftwo (x -ᶠ mu) (mu -ᶠ c),
                OrderedField.mul_comm (x -ᶠ mu) (mu -ᶠ c),
                ← OrderedField.mul_assoc ftwo (mu -ᶠ c) (x -ᶠ mu),
                mul_left_comm p (ftwo *ᶠ (mu -ᶠ c)) (x -ᶠ mu)]
        _ = ftwo *ᶠ (mu -ᶠ c) *ᶠ (p *ᶠ x -ᶠ p *ᶠ mu) := by rw [left_distrib_sub p x mu]
    rw [hsq, ih, right_distrib p (sumProb rest) mu, add_sub_add_comm,
        OrderedField.left_distrib (ftwo *ᶠ (mu -ᶠ c)),
        right_distrib p (sumProb rest) ((mu -ᶠ c) *ᶠ (mu -ᶠ c))]
    -- Regroup (A1 + B1 + C1) + (A2 + B2 + C2) = (A1 + A2) + (B1 + B2) + (C1 + C2)
    have hgroup : ∀ A1 B1 C1 A2 B2 C2 : F,
        (A1 +ᶠ B1 +ᶠ C1) +ᶠ (A2 +ᶠ B2 +ᶠ C2) = (A1 +ᶠ A2) +ᶠ (B1 +ᶠ B2) +ᶠ (C1 +ᶠ C2) := by
      intro A1 B1 C1 A2 B2 C2
      calc (A1 +ᶠ B1 +ᶠ C1) +ᶠ (A2 +ᶠ B2 +ᶠ C2)
          = ((A1 +ᶠ B1) +ᶠ (A2 +ᶠ B2)) +ᶠ (C1 +ᶠ C2) := by
            rw [OrderedField.add_assoc (A1 +ᶠ B1) C1,
                add_left_comm C1 (A2 +ᶠ B2) C2, ← OrderedField.add_assoc (A1 +ᶠ B1)]
        _ = (A1 +ᶠ A2) +ᶠ (B1 +ᶠ B2) +ᶠ (C1 +ᶠ C2) := by
            congr 1
            rw [OrderedField.add_assoc A1 B1, add_left_comm B1 A2 B2, ← OrderedField.add_assoc A1]
    exact hgroup _ _ _ _ _ _

private theorem mseDist_eq_var_add_sq {ds : List (F × F)} (hsum : sumProb ds = O1) (c : F) :
    mseDist ds c = varDist ds +ᶠ (meanDist ds -ᶠ c) *ᶠ (meanDist ds -ᶠ c) := by
  unfold mseDist varDist
  rw [mseDistAux_shift (meanDist ds) c ds, hsum, OrderedField.one_mul, OrderedField.one_mul,
      sub_self, mul_zero, add_zero]

private theorem mseDist_zero_eq_secondMom :
    ∀ ds : List (F × F), mseDist ds Z0 = secondMomDist ds
  | [] => rfl
  | (p, x) :: rest => by
    unfold mseDist; dsimp [mseDistAux, secondMomDist]
    rw [sub_zero]
    exact congrArg (p *ᶠ (x *ᶠ x) +ᶠ ·) (mseDist_zero_eq_secondMom rest)

private theorem secondMom_eq_var_add_mean_sq {ds : List (F × F)} (hsum : sumProb ds = O1) :
    secondMomDist ds = varDist ds +ᶠ meanDist ds *ᶠ meanDist ds := by
  rw [← mseDist_zero_eq_secondMom, mseDist_eq_var_add_sq hsum Z0, sub_zero]

private theorem mseDistAux_nonneg (c : F) :
    ∀ ds : List (F × F), (∀ px ∈ ds, Z0 ≤ᶠ px.1) → Z0 ≤ᶠ mseDistAux c ds
  | [], _ => OrderedField.le_refl Z0
  | (p, x) :: rest, h => by
    have hhd := h (p, x) (List.Mem.head rest)
    have htl := mseDistAux_nonneg c rest (fun y hy => h y (List.Mem.tail _ hy))
    dsimp [mseDistAux]
    exact add_nonneg (OrderedField.mul_nonneg p ((x -ᶠ c) *ᶠ (x -ᶠ c)) hhd (sq_nonneg _)) htl

private theorem foldedErrDist_eq (w b c : F) :
    ∀ ds : List (F × F), foldedErrDist ds w b c = (w *ᶠ w) *ᶠ mseDist ds c
  | [] => by unfold foldedErrDist mseDist; dsimp [foldedErrDistAux, mseDistAux]; rw [mul_zero]
  | (p, x) :: rest => by
    have ih := foldedErrDist_eq w b c rest
    unfold foldedErrDist mseDist at ih ⊢
    dsimp [foldedErrDistAux, mseDistAux]
    have herr : (w *ᶠ x +ᶠ b) -ᶠ (b +ᶠ w *ᶠ c) = w *ᶠ (x -ᶠ c) := by
      rw [OrderedField.add_comm b (w *ᶠ c), add_sub_add_comm, sub_self, add_zero, ← left_distrib_sub]
    rw [herr, mul_sq_eq, OrderedField.left_distrib, ih]
    congr 1
    rw [mul_left_comm p (w *ᶠ w) ((x -ᶠ c) *ᶠ (x -ᶠ c))]

private theorem meanDist_const (mu : F) :
    ∀ ds : List (F × F), (∀ px ∈ ds, px.2 = mu) → meanDist ds = sumProb ds *ᶠ mu
  | [], _ => by dsimp [meanDist, sumProb]; rw [zero_mul]
  | (p, x) :: rest, hconst => by
    have hhd : x = mu := hconst (p, x) (List.Mem.head rest)
    have htl := meanDist_const mu rest (fun y hy => hconst y (List.Mem.tail _ hy))
    dsimp [meanDist, sumProb]
    rw [hhd, htl, right_distrib]

private theorem mseDistAux_const (mu : F) :
    ∀ ds : List (F × F), (∀ px ∈ ds, px.2 = mu) → mseDistAux mu ds = Z0
  | [], _ => rfl
  | (p, x) :: rest, hconst => by
    have hhd : x = mu := hconst (p, x) (List.Mem.head rest)
    have htl := mseDistAux_const mu rest (fun y hy => hconst y (List.Mem.tail _ hy))
    dsimp [mseDistAux]
    rw [hhd, sub_self, mul_zero, mul_zero, htl, add_zero]

-- =========================================================================
-- THEOREM 21a: Exact Bias-Variance Constant Folding, Dead-Variance
--              Zero-Error Collapse & Centered-Covariance Loewner Dominance
-- =========================================================================

theorem theorem21a_variance_absorption_and_loewner_dominance
    (ds : List (F × F))
    (hsum : sumProb ds = O1)
    (hprob_nn : ∀ px ∈ ds, Z0 ≤ᶠ px.1)
    (w b c : F)
    (H : Sym2 F) (mu_vec e : Vec2 F) :
    let mu := meanDist ds
    let var := varDist ds
    let Sigma := centeredCov2 H mu_vec
    let dot_em := e.v0 *ᶠ mu_vec.v0 +ᶠ e.v1 *ᶠ mu_vec.v1
    -- (i) Exact bias-variance constant-folding identity + unique L2 optimality of c = mu
    (Z0 ≤ᶠ var ∧
     mseDist ds c = var +ᶠ (mu -ᶠ c) *ᶠ (mu -ᶠ c) ∧
     secondMomDist ds = var +ᶠ mu *ᶠ mu ∧
     var ≤ᶠ mseDist ds c ∧
     (mseDist ds c = var ↔ (mu -ᶠ c) *ᶠ (mu -ᶠ c) = Z0) ∧
     ((c = mu ∨ c ≠ mu) → (mseDist ds c = var ↔ c = mu)) ∧
     (var <ᶠ mseDist ds c ↔ c ≠ mu) ∧
     foldedErrDist ds w b c = (w *ᶠ w) *ᶠ (var +ᶠ (mu -ᶠ c) *ᶠ (mu -ᶠ c)) ∧
     foldedErrDist ds w b mu = (w *ᶠ w) *ᶠ var) ∧
    -- (ii) Exact Dead-Variance Zero-Error Collapse (even when uncentered Wanda/imatrix > 0!)
    ((var = Z0 →
       foldedErrDist ds w b mu = Z0 ∧
       secondMomDist ds = mu *ᶠ mu ∧
       foldedErrDist ds w b Z0 = (w *ᶠ w) *ᶠ (mu *ᶠ mu) ∧
       (w ≠ Z0 → mu ≠ Z0 →
         Z0 <ᶠ (w *ᶠ w) *ᶠ secondMomDist ds ∧
         foldedErrDist ds w b mu <ᶠ foldedErrDist ds w b Z0)) ∧
     (∀ mu_c : F, (∀ px ∈ ds, px.2 = mu_c) → mu = mu_c ∧ var = Z0)) ∧
    -- (iii) Exact 2D Centered-Covariance Loewner Dominance (Sigma = H - mu*mu^T)
    (quad2 Sigma e = quad2 H e -ᶠ dot_em *ᶠ dot_em ∧
     quad2 Sigma e ≤ᶠ quad2 H e ∧
     (quad2 Sigma e <ᶠ quad2 H e ↔ dot_em ≠ Z0) ∧
     (quad2 Sigma e = quad2 H e ↔ dot_em *ᶠ dot_em = Z0) ∧
     ((dot_em = Z0 ∨ dot_em ≠ Z0) → (quad2 Sigma e = quad2 H e ↔ dot_em = Z0))) := by
  intro mu var Sigma dot_em
  -- (i)
  have hvar_nn : Z0 ≤ᶠ var := mseDistAux_nonneg mu ds hprob_nn
  have hmse : mseDist ds c = var +ᶠ (mu -ᶠ c) *ᶠ (mu -ᶠ c) := mseDist_eq_var_add_sq hsum c
  have hsec : secondMomDist ds = var +ᶠ mu *ᶠ mu := secondMom_eq_var_add_mean_sq hsum
  have hvar_le : var ≤ᶠ mseDist ds c := by
    rw [hmse]
    have h1 := OrderedField.add_le_add_left Z0 ((mu -ᶠ c) *ᶠ (mu -ᶠ c)) var (sq_nonneg _)
    rwa [add_zero] at h1
  have heq_sq_iff : mseDist ds c = var ↔ (mu -ᶠ c) *ᶠ (mu -ᶠ c) = Z0 := by
    rw [hmse]
    constructor
    · intro h
      exact add_left_cancel (by rw [add_zero]; exact h)
    · intro h; rw [h, add_zero]
  have hlt_iff : var <ᶠ mseDist ds c ↔ c ≠ mu := by
    constructor
    · intro hlt heq
      rw [hmse, heq, sub_self, mul_zero, add_zero] at hlt
      exact lt_irrefl var hlt
    · intro hne
      rw [hmse]
      have hsub_ne : mu -ᶠ c ≠ Z0 := fun h0 => hne ((sub_eq_zero_iff mu c).mp h0).symm
      have h1 := add_lt_add_left (sq_pos_of_ne_zero hsub_ne) var
      rwa [add_zero] at h1
  have heq_iff : (c = mu ∨ c ≠ mu) → (mseDist ds c = var ↔ c = mu) := by
    intro hdec
    constructor
    · intro heq
      rcases hdec with hc | hne
      · exact hc
      · exact False.elim (ne_of_lt (hlt_iff.mpr hne) heq.symm)
    · intro hc; rw [hmse, hc, sub_self, mul_zero, add_zero]
  have hfold_c : foldedErrDist ds w b c = (w *ᶠ w) *ᶠ (var +ᶠ (mu -ᶠ c) *ᶠ (mu -ᶠ c)) := by
    rw [foldedErrDist_eq, hmse]
  have hfold_mu : foldedErrDist ds w b mu = (w *ᶠ w) *ᶠ var := by
    rw [foldedErrDist_eq, mseDist_eq_var_add_sq hsum mu, sub_self, mul_zero, add_zero]
  -- (ii)
  have hdead : var = Z0 →
      foldedErrDist ds w b mu = Z0 ∧
      secondMomDist ds = mu *ᶠ mu ∧
      foldedErrDist ds w b Z0 = (w *ᶠ w) *ᶠ (mu *ᶠ mu) ∧
      (w ≠ Z0 → mu ≠ Z0 →
        Z0 <ᶠ (w *ᶠ w) *ᶠ secondMomDist ds ∧
        foldedErrDist ds w b mu <ᶠ foldedErrDist ds w b Z0) := by
    intro hvar0
    have hf0 : foldedErrDist ds w b mu = Z0 := by rw [hfold_mu, hvar0, mul_zero]
    have hs0 : secondMomDist ds = mu *ᶠ mu := by rw [hsec, hvar0, OrderedField.zero_add]
    have hfz : foldedErrDist ds w b Z0 = (w *ᶠ w) *ᶠ (mu *ᶠ mu) := by
      rw [foldedErrDist_eq, mseDist_zero_eq_secondMom, hs0]
    refine ⟨hf0, hs0, hfz, fun hw hmu => ?_⟩
    have hpos : Z0 <ᶠ (w *ᶠ w) *ᶠ (mu *ᶠ mu) :=
      OrderedField.mul_pos _ _ (sq_pos_of_ne_zero hw) (sq_pos_of_ne_zero hmu)
    exact ⟨by rw [hs0]; exact hpos, by rw [hf0, hfz]; exact hpos⟩
  have hconst_zero : ∀ mu_c : F, (∀ px ∈ ds, px.2 = mu_c) → mu = mu_c ∧ var = Z0 := by
    intro mu_c hconst
    have hmu_eq : mu = mu_c := by
      change meanDist ds = mu_c
      rw [meanDist_const mu_c ds hconst, hsum, OrderedField.one_mul]
    have hv0 : var = Z0 := by
      change mseDistAux mu ds = Z0
      rw [hmu_eq]; exact mseDistAux_const mu_c ds hconst
    exact ⟨hmu_eq, hv0⟩
  -- (iii)
  have hquad_eq : quad2 Sigma e = quad2 H e -ᶠ dot_em *ᶠ dot_em := by
    dsimp [quad2, Sigma, centeredCov2, dot_em]
    rw [right_distrib_sub, right_distrib_sub,
        left_distrib_sub ftwo, right_distrib_sub (ftwo *ᶠ H.a12),
        sq_add_expand, mul_sq_eq, mul_sq_eq]
    have hcross : ftwo *ᶠ (mu_vec.v0 *ᶠ mu_vec.v1) *ᶠ (e.v0 *ᶠ e.v1) =
        ftwo *ᶠ (e.v0 *ᶠ mu_vec.v0) *ᶠ (e.v1 *ᶠ mu_vec.v1) := by
      calc ftwo *ᶠ (mu_vec.v0 *ᶠ mu_vec.v1) *ᶠ (e.v0 *ᶠ e.v1)
          = ftwo *ᶠ ((mu_vec.v0 *ᶠ mu_vec.v1) *ᶠ (e.v0 *ᶠ e.v1)) := OrderedField.mul_assoc _ _ _
        _ = ftwo *ᶠ ((e.v0 *ᶠ mu_vec.v0) *ᶠ (e.v1 *ᶠ mu_vec.v1)) := by
            congr 1
            rw [OrderedField.mul_assoc mu_vec.v0 mu_vec.v1,
                mul_left_comm mu_vec.v1 e.v0 e.v1,
                ← OrderedField.mul_assoc mu_vec.v0 e.v0,
                OrderedField.mul_comm mu_vec.v0 e.v0,
                OrderedField.mul_comm mu_vec.v1 e.v1]
        _ = ftwo *ᶠ (e.v0 *ᶠ mu_vec.v0) *ᶠ (e.v1 *ᶠ mu_vec.v1) := (OrderedField.mul_assoc _ _ _).symm
    have h1 : (mu_vec.v0 *ᶠ mu_vec.v0) *ᶠ (e.v0 *ᶠ e.v0) = (e.v0 *ᶠ e.v0) *ᶠ (mu_vec.v0 *ᶠ mu_vec.v0) :=
      OrderedField.mul_comm _ _
    have h2 : (mu_vec.v1 *ᶠ mu_vec.v1) *ᶠ (e.v1 *ᶠ e.v1) = (e.v1 *ᶠ e.v1) *ᶠ (mu_vec.v1 *ᶠ mu_vec.v1) :=
      OrderedField.mul_comm _ _
    rw [h1, h2, hcross, add_sub_add_comm, add_sub_add_comm]
  have hquad_le : quad2 Sigma e ≤ᶠ quad2 H e := by
    apply le_of_sub_nonneg
    rw [hquad_eq, sub_sub_eq_add, sub_self, OrderedField.zero_add]
    exact sq_nonneg dot_em
  have hquad_lt_iff : quad2 Sigma e <ᶠ quad2 H e ↔ dot_em ≠ Z0 := by
    constructor
    · intro hlt h0
      rw [hquad_eq, h0, mul_zero, sub_zero] at hlt
      exact lt_irrefl (quad2 H e) hlt
    · intro hne
      apply lt_of_sub_pos
      rw [hquad_eq, sub_sub_eq_add, sub_self, OrderedField.zero_add]
      exact sq_pos_of_ne_zero hne
  have hquad_eq_sq_iff : quad2 Sigma e = quad2 H e ↔ dot_em *ᶠ dot_em = Z0 := by
    rw [hquad_eq]
    constructor
    · intro h
      have hsub0 : quad2 H e -ᶠ (quad2 H e -ᶠ dot_em *ᶠ dot_em) = Z0 := by
        rw [h, sub_self]
      rwa [sub_sub_eq_add, sub_self, OrderedField.zero_add] at hsub0
    · intro h; rw [h, sub_zero]
  have hquad_eq_iff : (dot_em = Z0 ∨ dot_em ≠ Z0) → (quad2 Sigma e = quad2 H e ↔ dot_em = Z0) := by
    intro hdec
    constructor
    · intro heq
      rcases hdec with h0 | hne
      · exact h0
      · exact False.elim (ne_of_lt (hquad_lt_iff.mpr hne) heq)
    · intro h0; rw [hquad_eq, h0, mul_zero, sub_zero]
  exact ⟨⟨hvar_nn, hmse, hsec, hvar_le, heq_sq_iff, heq_iff, hlt_iff, hfold_c, hfold_mu⟩,
         ⟨hdead, hconst_zero⟩,
         ⟨hquad_eq, hquad_le, hquad_lt_iff, hquad_eq_sq_iff, hquad_eq_iff⟩⟩

-- =========================================================================
-- THEOREM 21b: Conditional Schur-Complement Dominance over FLAP &
--              Zero-Bias Sink Projection (CV_0^2 < 1 Exact IFF)
-- =========================================================================

def schurCondVar (s_KK s_KS s_SS : F) : F :=
  s_SS -ᶠ (s_KS *ᶠ s_KS) /ᶠ s_KK

def affinePredMSE (s_KK s_KS s_SS mu_K mu_S a c : F) : F :=
  (s_SS -ᶠ ftwo *ᶠ a *ᶠ s_KS +ᶠ (a *ᶠ a) *ᶠ s_KK) +ᶠ
    (mu_S -ᶠ a *ᶠ mu_K -ᶠ c) *ᶠ (mu_S -ᶠ a *ᶠ mu_K -ᶠ c)

def sinkProjMSE (w_S s_S mu_S s_0 mu_0 : F) : F :=
  (w_S *ᶠ w_S) *ᶠ (s_S +ᶠ ((mu_S /ᶠ mu_0) *ᶠ (mu_S /ᶠ mu_0)) *ᶠ s_0)

def uncompPruneMSE (w_S s_S mu_S : F) : F :=
  (w_S *ᶠ w_S) *ᶠ (s_S +ᶠ mu_S *ᶠ mu_S)

theorem theorem21b_conditional_schur_variance_and_biasfree_sink_projection
    (s_KK s_KS s_SS mu_K mu_S a c : F)
    (hsKK_pos : Z0 <ᶠ s_KK)
    (hdet_nn : Z0 ≤ᶠ s_KK *ᶠ s_SS -ᶠ s_KS *ᶠ s_KS)
    (w_S s_S s_0 mu_0 : F)
    (hmu0_ne : mu_0 ≠ Z0) :
    let a_star := s_KS /ᶠ s_KK
    let c_star := mu_S -ᶠ a_star *ᶠ mu_K
    let det := s_KK *ᶠ s_SS -ᶠ s_KS *ᶠ s_KS
    let v_cond := schurCondVar s_KK s_KS s_SS
    let dc_err := w_S *ᶠ mu_S -ᶠ (w_S *ᶠ (mu_S /ᶠ mu_0)) *ᶠ mu_0
    let E_sink := sinkProjMSE w_S s_S mu_S s_0 mu_0
    let E_uncomp := uncompPruneMSE w_S s_S mu_S
    -- (i) Conditional Schur-Complement Dominance over FLAP marginal variance
    ((v_cond = det /ᶠ s_KK ∧
      Z0 ≤ᶠ v_cond ∧
      affinePredMSE s_KK s_KS s_SS mu_K mu_S a c =
        v_cond +ᶠ s_KK *ᶠ ((a -ᶠ a_star) *ᶠ (a -ᶠ a_star)) +ᶠ
        (mu_S -ᶠ a *ᶠ mu_K -ᶠ c) *ᶠ (mu_S -ᶠ a *ᶠ mu_K -ᶠ c) ∧
      affinePredMSE s_KK s_KS s_SS mu_K mu_S a_star c_star = v_cond ∧
      v_cond ≤ᶠ affinePredMSE s_KK s_KS s_SS mu_K mu_S a c) ∧
     (affinePredMSE s_KK s_KS s_SS mu_K mu_S Z0 mu_S = s_SS ∧
      s_SS -ᶠ v_cond = (s_KS *ᶠ s_KS) /ᶠ s_KK ∧
      v_cond ≤ᶠ s_SS ∧
      (v_cond <ᶠ s_SS ↔ s_KS ≠ Z0) ∧
      (v_cond = Z0 ↔ det = Z0) ∧
      (det = Z0 → Z0 <ᶠ s_SS → v_cond = Z0 ∧ v_cond <ᶠ s_SS))) ∧
    -- (ii) Zero-Bias Sink Projection (Bias-Free Stock-GGUF Cure: CV_0^2 < 1 exact iff!)
    (dc_err = Z0 ∧
     E_uncomp -ᶠ E_sink = (w_S *ᶠ w_S) *ᶠ ((mu_S /ᶠ mu_0) *ᶠ (mu_S /ᶠ mu_0)) *ᶠ (mu_0 *ᶠ mu_0 -ᶠ s_0) ∧
     E_uncomp -ᶠ E_sink = (w_S *ᶠ w_S) *ᶠ (mu_S *ᶠ mu_S) *ᶠ (O1 -ᶠ s_0 /ᶠ (mu_0 *ᶠ mu_0)) ∧
     (s_0 = Z0 → E_sink = (w_S *ᶠ w_S) *ᶠ s_S) ∧
     (w_S ≠ Z0 → mu_S ≠ Z0 →
       (E_sink <ᶠ E_uncomp ↔ s_0 <ᶠ mu_0 *ᶠ mu_0) ∧
       (E_sink <ᶠ E_uncomp ↔ s_0 /ᶠ (mu_0 *ᶠ mu_0) <ᶠ O1) ∧
       (E_uncomp <ᶠ E_sink ↔ mu_0 *ᶠ mu_0 <ᶠ s_0))) := by
  intro a_star c_star det v_cond dc_err E_sink E_uncomp
  have hsKK_ne : s_KK ≠ Z0 := (ne_of_lt hsKK_pos).symm
  -- (i) Conditional Schur complement
  have hv_det : v_cond = det /ᶠ s_KK := by
    dsimp [v_cond, schurCondVar, det]
    rw [← div_sub_div_same, OrderedField.mul_comm s_KK s_SS,
        ← mul_div_assoc s_SS s_KK s_KK, div_self hsKK_ne, mul_one]
  have hv_nn : Z0 ≤ᶠ v_cond := by
    rw [hv_det]; exact div_nonneg hdet_nn hsKK_pos
  have hcomp_quad :
      s_SS -ᶠ ftwo *ᶠ a *ᶠ s_KS +ᶠ (a *ᶠ a) *ᶠ s_KK =
        v_cond +ᶠ s_KK *ᶠ ((a -ᶠ a_star) *ᶠ (a -ᶠ a_star)) := by
    dsimp [v_cond, schurCondVar, a_star]
    rw [sq_sub_expand, OrderedField.left_distrib, left_distrib_sub,
        OrderedField.mul_comm s_KK (a *ᶠ a)]
    have hmid : s_KK *ᶠ (ftwo *ᶠ a *ᶠ (s_KS /ᶠ s_KK)) = ftwo *ᶠ a *ᶠ s_KS := by
      calc s_KK *ᶠ (ftwo *ᶠ a *ᶠ (s_KS /ᶠ s_KK))
          = (ftwo *ᶠ a) *ᶠ (s_KK *ᶠ (s_KS /ᶠ s_KK)) := mul_left_comm _ _ _
        _ = ftwo *ᶠ a *ᶠ s_KS := by rw [mul_div_cancel hsKK_ne]
    have hlast : s_KK *ᶠ ((s_KS /ᶠ s_KK) *ᶠ (s_KS /ᶠ s_KK)) = (s_KS *ᶠ s_KS) /ᶠ s_KK := by
      rw [div_mul_div hsKK_ne hsKK_ne, mul_div_assoc,
          OrderedField.mul_comm s_KK (s_KS *ᶠ s_KS),
          mul_div_mul_right hsKK_ne hsKK_ne]
    rw [hmid, hlast]
    unfold fsub
    rw [OrderedField.add_assoc s_SS (⁻ᶠ ((s_KS *ᶠ s_KS) /ᶠ s_KK)),
        OrderedField.add_comm ((a *ᶠ a) *ᶠ s_KK +ᶠ ⁻ᶠ (ftwo *ᶠ a *ᶠ s_KS)) ((s_KS *ᶠ s_KS) /ᶠ s_KK),
        ← OrderedField.add_assoc (⁻ᶠ ((s_KS *ᶠ s_KS) /ᶠ s_KK)) ((s_KS *ᶠ s_KS) /ᶠ s_KK),
        OrderedField.add_left_neg, OrderedField.zero_add,
        OrderedField.add_comm ((a *ᶠ a) *ᶠ s_KK) (⁻ᶠ (ftwo *ᶠ a *ᶠ s_KS)),
        ← OrderedField.add_assoc s_SS]
  have haffine_eq :
      affinePredMSE s_KK s_KS s_SS mu_K mu_S a c =
        v_cond +ᶠ s_KK *ᶠ ((a -ᶠ a_star) *ᶠ (a -ᶠ a_star)) +ᶠ
        (mu_S -ᶠ a *ᶠ mu_K -ᶠ c) *ᶠ (mu_S -ᶠ a *ᶠ mu_K -ᶠ c) := by
    unfold affinePredMSE
    rw [hcomp_quad]
  have haffine_opt : affinePredMSE s_KK s_KS s_SS mu_K mu_S a_star c_star = v_cond := by
    unfold affinePredMSE
    have hq : s_SS -ᶠ ftwo *ᶠ a_star *ᶠ s_KS +ᶠ (a_star *ᶠ a_star) *ᶠ s_KK = v_cond := by
      have h1 := hcomp_quad
      -- directly instantiate the exact completion at a = a_star
      dsimp [v_cond, schurCondVar, a_star]
      have hmid : ftwo *ᶠ (s_KS /ᶠ s_KK) *ᶠ s_KS = ftwo *ᶠ ((s_KS *ᶠ s_KS) /ᶠ s_KK) := by
        rw [OrderedField.mul_assoc ftwo, div_mul_eq_mul_div, mul_div_assoc]
      have hlast : ((s_KS /ᶠ s_KK) *ᶠ (s_KS /ᶠ s_KK)) *ᶠ s_KK = (s_KS *ᶠ s_KS) /ᶠ s_KK := by
        rw [div_mul_div hsKK_ne hsKK_ne, div_mul_eq_mul_div, mul_div_mul_right hsKK_ne hsKK_ne]
      rw [hmid, hlast, ftwo_mul]
      unfold fsub
      rw [neg_add, OrderedField.add_assoc s_SS, OrderedField.add_assoc (⁻ᶠ ((s_KS *ᶠ s_KS) /ᶠ s_KK)),
          OrderedField.add_left_neg, add_zero]
    rw [hq]
    dsimp [c_star]
    rw [sub_self, mul_zero, add_zero]
  have haffine_le : v_cond ≤ᶠ affinePredMSE s_KK s_KS s_SS mu_K mu_S a c := by
    rw [haffine_eq, OrderedField.add_assoc]
    have hex_nn : Z0 ≤ᶠ s_KK *ᶠ ((a -ᶠ a_star) *ᶠ (a -ᶠ a_star)) +ᶠ
        (mu_S -ᶠ a *ᶠ mu_K -ᶠ c) *ᶠ (mu_S -ᶠ a *ᶠ mu_K -ᶠ c) :=
      add_nonneg (OrderedField.mul_nonneg s_KK _ (le_of_lt hsKK_pos) (sq_nonneg _)) (sq_nonneg _)
    have h1 := OrderedField.add_le_add_left Z0 _ v_cond hex_nn
    rwa [add_zero] at h1
  have hflap : affinePredMSE s_KK s_KS s_SS mu_K mu_S Z0 mu_S = s_SS := by
    unfold affinePredMSE
    rw [mul_zero, zero_mul, sub_zero, zero_mul, zero_mul, add_zero,
        zero_mul, sub_zero, sub_self, mul_zero, add_zero]
  have hflap_gap : s_SS -ᶠ v_cond = (s_KS *ᶠ s_KS) /ᶠ s_KK := by
    dsimp [v_cond, schurCondVar]
    rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
  have hv_le_sSS : v_cond ≤ᶠ s_SS := by
    apply le_of_sub_nonneg
    rw [hflap_gap]
    exact div_nonneg (sq_nonneg s_KS) hsKK_pos
  have hv_lt_sSS_iff : v_cond <ᶠ s_SS ↔ s_KS ≠ Z0 := by
    constructor
    · intro hlt h0
      have hgap : s_SS -ᶠ v_cond = Z0 := by rw [hflap_gap, h0, mul_zero, zero_div]
      exact ne_of_lt hlt ((sub_eq_zero_iff s_SS v_cond).mp hgap).symm
    · intro hne
      apply lt_of_sub_pos
      rw [hflap_gap]
      exact div_pos (sq_pos_of_ne_zero hne) hsKK_pos
  have hv_zero_iff : v_cond = Z0 ↔ det = Z0 := by
    rw [hv_det]
    constructor
    · intro h
      have hm := congrArg (· *ᶠ s_KK) h
      rwa [div_mul_cancel hsKK_ne, zero_mul] at hm
    · intro h; rw [h, zero_div]
  have hcollinear : det = Z0 → Z0 <ᶠ s_SS → v_cond = Z0 ∧ v_cond <ᶠ s_SS := by
    intro hdet0 hsSS_pos
    have hv0 : v_cond = Z0 := hv_zero_iff.mpr hdet0
    exact ⟨hv0, by rw [hv0]; exact hsSS_pos⟩
  -- (ii) Zero-bias sink projection
  have hdc_zero : dc_err = Z0 := by
    dsimp [dc_err]
    rw [OrderedField.mul_assoc w_S, div_mul_cancel hmu0_ne, sub_self]
  have hmu0_sq_pos : Z0 <ᶠ mu_0 *ᶠ mu_0 := sq_pos_of_ne_zero hmu0_ne
  have hmu0_sq_ne : mu_0 *ᶠ mu_0 ≠ Z0 := (ne_of_lt hmu0_sq_pos).symm
  have hratio_sq : (mu_S /ᶠ mu_0) *ᶠ (mu_S /ᶠ mu_0) = (mu_S *ᶠ mu_S) /ᶠ (mu_0 *ᶠ mu_0) :=
    div_mul_div hmu0_ne hmu0_ne
  have hdiff1 :
      E_uncomp -ᶠ E_sink =
        (w_S *ᶠ w_S) *ᶠ ((mu_S /ᶠ mu_0) *ᶠ (mu_S /ᶠ mu_0)) *ᶠ (mu_0 *ᶠ mu_0 -ᶠ s_0) := by
    dsimp [E_uncomp, E_sink, uncompPruneMSE, sinkProjMSE]
    rw [← left_distrib_sub, add_sub_add_comm, sub_self, OrderedField.zero_add,
        OrderedField.mul_assoc (w_S *ᶠ w_S)]
    congr 1
    rw [left_distrib_sub, hratio_sq, div_mul_cancel hmu0_sq_ne]
  have hdiff2 :
      E_uncomp -ᶠ E_sink =
        (w_S *ᶠ w_S) *ᶠ (mu_S *ᶠ mu_S) *ᶠ (O1 -ᶠ s_0 /ᶠ (mu_0 *ᶠ mu_0)) := by
    rw [hdiff1, hratio_sq, OrderedField.mul_assoc (w_S *ᶠ w_S),
        OrderedField.mul_assoc (w_S *ᶠ w_S)]
    congr 1
    rw [div_mul_eq_mul_div, ← mul_div_assoc]
    congr 1
    rw [← div_sub_div_same, div_self hmu0_sq_ne]
  have hs0_zero : s_0 = Z0 → E_sink = (w_S *ᶠ w_S) *ᶠ s_S := by
    intro hs0
    dsimp [E_sink, sinkProjMSE]
    rw [hs0, mul_zero, add_zero]
  have hcv_iff : w_S ≠ Z0 → mu_S ≠ Z0 →
      (E_sink <ᶠ E_uncomp ↔ s_0 <ᶠ mu_0 *ᶠ mu_0) ∧
      (E_sink <ᶠ E_uncomp ↔ s_0 /ᶠ (mu_0 *ᶠ mu_0) <ᶠ O1) ∧
      (E_uncomp <ᶠ E_sink ↔ mu_0 *ᶠ mu_0 <ᶠ s_0) := by
    intro hwS hmuS
    have hcoeff_pos : Z0 <ᶠ (w_S *ᶠ w_S) *ᶠ ((mu_S /ᶠ mu_0) *ᶠ (mu_S /ᶠ mu_0)) := by
      rw [hratio_sq]
      exact OrderedField.mul_pos _ _ (sq_pos_of_ne_zero hwS)
        (div_pos (sq_pos_of_ne_zero hmuS) hmu0_sq_pos)
    have hiff1 : E_sink <ᶠ E_uncomp ↔ s_0 <ᶠ mu_0 *ᶠ mu_0 := by
      constructor
      · intro hlt
        have hpos : Z0 <ᶠ E_uncomp -ᶠ E_sink := sub_pos_of_lt hlt
        rw [hdiff1] at hpos
        have hpos2 : Z0 <ᶠ mu_0 *ᶠ mu_0 -ᶠ s_0 := by
          rw [← mul_zero ((w_S *ᶠ w_S) *ᶠ ((mu_S /ᶠ mu_0) *ᶠ (mu_S /ᶠ mu_0)))] at hpos
          exact (scale_lt_iff hcoeff_pos).mp hpos
        exact lt_of_sub_pos hpos2
      · intro hlt
        apply lt_of_sub_pos
        rw [hdiff1]
        exact OrderedField.mul_pos _ _ hcoeff_pos (sub_pos_of_lt hlt)
    have hiff2 : E_sink <ᶠ E_uncomp ↔ s_0 /ᶠ (mu_0 *ᶠ mu_0) <ᶠ O1 :=
      Iff.trans hiff1
        ⟨fun h => (div_lt_iff_lt_mul hmu0_sq_pos).mpr (by rwa [OrderedField.one_mul]),
         fun h => by have h1 := (div_lt_iff_lt_mul hmu0_sq_pos).mp h; rwa [OrderedField.one_mul] at h1⟩
    have hiff3 : E_uncomp <ᶠ E_sink ↔ mu_0 *ᶠ mu_0 <ᶠ s_0 := by
      have hneg : E_sink -ᶠ E_uncomp =
          (w_S *ᶠ w_S) *ᶠ ((mu_S /ᶠ mu_0) *ᶠ (mu_S /ᶠ mu_0)) *ᶠ (s_0 -ᶠ mu_0 *ᶠ mu_0) := by
        rw [← neg_sub E_uncomp E_sink, hdiff1, ← mul_neg, neg_sub]
      constructor
      · intro hlt
        have hpos : Z0 <ᶠ E_sink -ᶠ E_uncomp := sub_pos_of_lt hlt
        rw [hneg] at hpos
        have hpos2 : Z0 <ᶠ s_0 -ᶠ mu_0 *ᶠ mu_0 := by
          rw [← mul_zero ((w_S *ᶠ w_S) *ᶠ ((mu_S /ᶠ mu_0) *ᶠ (mu_S /ᶠ mu_0)))] at hpos
          exact (scale_lt_iff hcoeff_pos).mp hpos
        exact lt_of_sub_pos hpos2
      · intro hlt
        apply lt_of_sub_pos
        rw [hneg]
        exact OrderedField.mul_pos _ _ hcoeff_pos (sub_pos_of_lt hlt)
    exact ⟨hiff1, hiff2, hiff3⟩
  exact ⟨⟨⟨hv_det, hv_nn, haffine_eq, haffine_opt, haffine_le⟩,
          ⟨hflap, hflap_gap, hv_le_sSS, hv_lt_sSS_iff, hv_zero_iff, hcollinear⟩⟩,
         ⟨hdc_zero, hdiff1, hdiff2, hs0_zero, hcv_iff⟩⟩

-- =========================================================================
-- THEOREM 21c: Deep-Horizon Bias-vs-Variance Crossover (L*) &
--              Rare-Support / Sparse Specialist Catastrophe
-- =========================================================================

def horizonMeanErr (L v_mean : F) : F := L *ᶠ v_mean
def horizonMedErr (L v_med delta : F) : F := L *ᶠ v_med +ᶠ (L *ᶠ L) *ᶠ (delta *ᶠ delta)
def crossoverDepth (v_mean v_med delta : F) : F := (v_mean -ᶠ v_med) /ᶠ (delta *ᶠ delta)

private theorem bernoulli_sumProb (p a : F) : sumProb (bernoulliDist p a) = O1 := by
  dsimp [bernoulliDist, sumProb]
  rw [add_zero, OrderedField.add_comm, sub_add_cancel]

private theorem bernoulli_mean (p a : F) : meanDist (bernoulliDist p a) = p *ᶠ a := by
  dsimp [bernoulliDist, meanDist]
  rw [mul_zero, add_zero, add_zero]

private theorem bernoulli_var (p a : F) :
    varDist (bernoulliDist p a) = p *ᶠ (O1 -ᶠ p) *ᶠ (a *ᶠ a) := by
  unfold varDist
  rw [bernoulli_mean]
  dsimp [bernoulliDist, mseDistAux]
  rw [add_zero, zero_sub, neg_mul_neg]
  have ha1 : a -ᶠ p *ᶠ a = (O1 -ᶠ p) *ᶠ a := by
    rw [right_distrib_sub, OrderedField.one_mul]
  rw [ha1, mul_sq_eq, mul_sq_eq]
  calc p *ᶠ (((O1 -ᶠ p) *ᶠ (O1 -ᶠ p)) *ᶠ (a *ᶠ a)) +ᶠ (O1 -ᶠ p) *ᶠ ((p *ᶠ p) *ᶠ (a *ᶠ a))
      = (p *ᶠ ((O1 -ᶠ p) *ᶠ (O1 -ᶠ p)) +ᶠ (O1 -ᶠ p) *ᶠ (p *ᶠ p)) *ᶠ (a *ᶠ a) := by
        rw [← OrderedField.mul_assoc p, ← OrderedField.mul_assoc (O1 -ᶠ p), ← right_distrib]
    _ = p *ᶠ (O1 -ᶠ p) *ᶠ (a *ᶠ a) := by
        congr 1
        rw [← OrderedField.mul_assoc p (O1 -ᶠ p) (O1 -ᶠ p),
            ← OrderedField.mul_assoc (O1 -ᶠ p) p p,
            OrderedField.mul_comm (O1 -ᶠ p) p,
            ← OrderedField.left_distrib (p *ᶠ (O1 -ᶠ p)),
            sub_add_cancel, mul_one]

theorem theorem21c_mean_vs_median_horizon_compounding_and_sparse_catastrophe
    (L v_mean v_med delta : F)
    (hL_pos : Z0 <ᶠ L)
    (hdelta_ne : delta ≠ Z0)
    (p a : F)
    (hp_pos : Z0 <ᶠ p)
    (hp_lt1 : p <ᶠ O1)
    (ha_ne : a ≠ Z0) :
    let E_mean := horizonMeanErr L v_mean
    let E_med := horizonMedErr L v_med delta
    let L_star := crossoverDepth v_mean v_med delta
    let ds := bernoulliDist p a
    let mu := meanDist ds
    let v := varDist ds
    let active_err_zero := (a -ᶠ Z0) *ᶠ (a -ᶠ Z0)
    let inactive_err_mean := (Z0 -ᶠ mu) *ᶠ (Z0 -ᶠ mu)
    let inactive_err_zero := ((Z0 : F) -ᶠ Z0) *ᶠ (Z0 -ᶠ Z0)
    -- (i) Deep-Horizon Bias-vs-Variance Crossover (L*)
    (E_med -ᶠ E_mean = L *ᶠ (L *ᶠ (delta *ᶠ delta) -ᶠ (v_mean -ᶠ v_med)) ∧
     E_med -ᶠ E_mean = L *ᶠ (delta *ᶠ delta) *ᶠ (L -ᶠ L_star) ∧
     (E_mean <ᶠ E_med ↔ v_mean -ᶠ v_med <ᶠ L *ᶠ (delta *ᶠ delta)) ∧
     (E_mean <ᶠ E_med ↔ L_star <ᶠ L) ∧
     (E_med = E_mean ↔ L = L_star) ∧
     (E_med <ᶠ E_mean ↔ L <ᶠ L_star)) ∧
    -- (ii) Rare-Support / Sparse Specialist Catastrophe (Two-Point Bernoulli Mixture)
    (sumProb ds = O1 ∧
     mu = p *ᶠ a ∧
     v = p *ᶠ (O1 -ᶠ p) *ᶠ (a *ᶠ a) ∧
     Z0 <ᶠ v ∧
     active_err_zero = a *ᶠ a ∧
     active_err_zero /ᶠ v = O1 /ᶠ (p *ᶠ (O1 -ᶠ p)) ∧
     O1 /ᶠ p <ᶠ active_err_zero /ᶠ v ∧
     (∀ M : F, Z0 <ᶠ M → p <ᶠ O1 /ᶠ M → M <ᶠ active_err_zero /ᶠ v) ∧
     inactive_err_mean = (p *ᶠ p) *ᶠ (a *ᶠ a) ∧
     Z0 <ᶠ inactive_err_mean ∧
     inactive_err_zero = Z0 ∧
     mseDist ds Z0 -ᶠ mseDist ds mu = (p *ᶠ a) *ᶠ (p *ᶠ a) ∧
     Z0 <ᶠ mseDist ds Z0 -ᶠ mseDist ds mu) := by
  intro E_mean E_med L_star ds mu v active_err_zero inactive_err_mean inactive_err_zero
  have hd2_pos : Z0 <ᶠ delta *ᶠ delta := sq_pos_of_ne_zero hdelta_ne
  have hd2_ne : delta *ᶠ delta ≠ Z0 := (ne_of_lt hd2_pos).symm
  -- (i) Deep-horizon crossover
  have hdiff1 : E_med -ᶠ E_mean = L *ᶠ (L *ᶠ (delta *ᶠ delta) -ᶠ (v_mean -ᶠ v_med)) := by
    dsimp [E_med, E_mean, horizonMedErr, horizonMeanErr]
    rw [left_distrib_sub, left_distrib_sub, sub_sub_eq_add,
        ← OrderedField.mul_assoc L L (delta *ᶠ delta)]
    unfold fsub
    rw [OrderedField.add_comm (L *ᶠ v_med), OrderedField.add_assoc,
        OrderedField.add_comm (L *ᶠ v_med) (⁻ᶠ (L *ᶠ v_mean)),
        ← OrderedField.add_assoc]
  have hdiff2 : E_med -ᶠ E_mean = L *ᶠ (delta *ᶠ delta) *ᶠ (L -ᶠ L_star) := by
    rw [hdiff1, OrderedField.mul_assoc L (delta *ᶠ delta)]
    congr 1
    rw [left_distrib_sub (delta *ᶠ delta), OrderedField.mul_comm (delta *ᶠ delta) L]
    congr 1
    dsimp [L_star, crossoverDepth]
    exact (mul_div_cancel hd2_ne).symm
  have hLd2_pos : Z0 <ᶠ L *ᶠ (delta *ᶠ delta) := OrderedField.mul_pos L (delta *ᶠ delta) hL_pos hd2_pos
  have hiff_raw : E_mean <ᶠ E_med ↔ v_mean -ᶠ v_med <ᶠ L *ᶠ (delta *ᶠ delta) := by
    constructor
    · intro hlt
      have hpos : Z0 <ᶠ E_med -ᶠ E_mean := sub_pos_of_lt hlt
      rw [hdiff1, ← mul_zero L] at hpos
      exact lt_of_sub_pos ((scale_lt_iff hL_pos).mp hpos)
    · intro hlt
      apply lt_of_sub_pos
      rw [hdiff1]
      exact OrderedField.mul_pos L _ hL_pos (sub_pos_of_lt hlt)
  have hiff_Lstar : E_mean <ᶠ E_med ↔ L_star <ᶠ L := by
    constructor
    · intro hlt
      have hpos : Z0 <ᶠ E_med -ᶠ E_mean := sub_pos_of_lt hlt
      rw [hdiff2, ← mul_zero (L *ᶠ (delta *ᶠ delta))] at hpos
      exact lt_of_sub_pos ((scale_lt_iff hLd2_pos).mp hpos)
    · intro hlt
      apply lt_of_sub_pos
      rw [hdiff2]
      exact OrderedField.mul_pos _ _ hLd2_pos (sub_pos_of_lt hlt)
  have heq_Lstar : E_med = E_mean ↔ L = L_star := by
    constructor
    · intro heq
      have h0 : E_med -ᶠ E_mean = Z0 := (sub_eq_zero_iff E_med E_mean).mpr heq
      rw [hdiff2] at h0
      have hsub0 : L -ᶠ L_star = Z0 :=
        mul_left_cancel (ne_of_lt hLd2_pos).symm (by rw [mul_zero]; exact h0)
      exact (sub_eq_zero_iff L L_star).mp hsub0
    · intro heq
      apply (sub_eq_zero_iff E_med E_mean).mp
      rw [hdiff2, heq, sub_self, mul_zero]
  have hlt_Lstar : E_med <ᶠ E_mean ↔ L <ᶠ L_star := by
    have hrev : E_mean -ᶠ E_med = L *ᶠ (delta *ᶠ delta) *ᶠ (L_star -ᶠ L) := by
      rw [← neg_sub E_med E_mean, hdiff2, ← mul_neg, neg_sub]
    constructor
    · intro hlt
      have hpos : Z0 <ᶠ E_mean -ᶠ E_med := sub_pos_of_lt hlt
      rw [hrev, ← mul_zero (L *ᶠ (delta *ᶠ delta))] at hpos
      exact lt_of_sub_pos ((scale_lt_iff hLd2_pos).mp hpos)
    · intro hlt
      apply lt_of_sub_pos
      rw [hrev]
      exact OrderedField.mul_pos _ _ hLd2_pos (sub_pos_of_lt hlt)
  -- (ii) Sparse specialist Bernoulli mixture
  have hsum_b : sumProb ds = O1 := bernoulli_sumProb p a
  have hmu_b : mu = p *ᶠ a := bernoulli_mean p a
  have hv_b : v = p *ᶠ (O1 -ᶠ p) *ᶠ (a *ᶠ a) := bernoulli_var p a
  have h1mp_pos : Z0 <ᶠ O1 -ᶠ p := sub_pos_of_lt hp_lt1
  have hp1mp_pos : Z0 <ᶠ p *ᶠ (O1 -ᶠ p) := OrderedField.mul_pos p (O1 -ᶠ p) hp_pos h1mp_pos
  have ha2_pos : Z0 <ᶠ a *ᶠ a := sq_pos_of_ne_zero ha_ne
  have hv_pos : Z0 <ᶠ v := by rw [hv_b]; exact OrderedField.mul_pos _ _ hp1mp_pos ha2_pos
  have hact : active_err_zero = a *ᶠ a := by dsimp [active_err_zero]; rw [sub_zero]
  have hratio : active_err_zero /ᶠ v = O1 /ᶠ (p *ᶠ (O1 -ᶠ p)) := by
    calc active_err_zero /ᶠ v
        = (O1 *ᶠ (a *ᶠ a)) /ᶠ (p *ᶠ (O1 -ᶠ p) *ᶠ (a *ᶠ a)) := by
            rw [hact, hv_b, OrderedField.one_mul]
      _ = O1 /ᶠ (p *ᶠ (O1 -ᶠ p)) :=
            mul_div_mul_right (ne_of_lt hp1mp_pos).symm (ne_of_lt ha2_pos).symm
  have hp1mp_lt_p : p *ᶠ (O1 -ᶠ p) <ᶠ p := by
    have h1 : O1 -ᶠ p <ᶠ O1 := by
      apply lt_of_sub_pos
      rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
      exact hp_pos
    have hm := mul_lt_mul_of_pos_left h1 hp_pos
    rwa [mul_one] at hm
  have hratio_gt_invp : O1 /ᶠ p <ᶠ active_err_zero /ᶠ v := by
    rw [hratio]
    exact inv_lt_inv_of_pos hp1mp_pos hp1mp_lt_p
  have hblowup : ∀ M : F, Z0 <ᶠ M → p <ᶠ O1 /ᶠ M → M <ᶠ active_err_zero /ᶠ v := by
    intro M hM_pos hp_small
    have hM_lt_invp : M <ᶠ O1 /ᶠ p := by
      apply (lt_div_iff_mul_lt hp_pos).mpr
      rw [OrderedField.mul_comm]
      exact (lt_div_iff_mul_lt hM_pos).mp hp_small
    exact lt_trans hM_lt_invp hratio_gt_invp
  have hinact_mean : inactive_err_mean = (p *ᶠ p) *ᶠ (a *ᶠ a) := by
    dsimp [inactive_err_mean]
    rw [hmu_b, zero_sub, neg_mul_neg, mul_sq_eq]
  have hinact_mean_pos : Z0 <ᶠ inactive_err_mean := by
    rw [hinact_mean]
    exact OrderedField.mul_pos _ _ (sq_pos_of_ne_zero (ne_of_lt hp_pos).symm) ha2_pos
  have hinact_zero : inactive_err_zero = Z0 := by
    dsimp [inactive_err_zero]; rw [sub_self, mul_zero]
  have hgap : mseDist ds Z0 -ᶠ mseDist ds mu = (p *ᶠ a) *ᶠ (p *ᶠ a) := by
    have h0 := mseDist_eq_var_add_sq hsum_b Z0
    have hm := mseDist_eq_var_add_sq hsum_b mu
    rw [h0, hm, sub_self, mul_zero, add_zero, sub_zero,
        OrderedField.add_comm (varDist ds), add_sub_cancel, bernoulli_mean]
  have hgap_pos : Z0 <ᶠ mseDist ds Z0 -ᶠ mseDist ds mu := by
    rw [hgap]
    exact sq_pos_of_ne_zero (mul_ne_zero (ne_of_lt hp_pos).symm ha_ne)
  exact ⟨⟨hdiff1, hdiff2, hiff_raw, hiff_Lstar, heq_Lstar, hlt_Lstar⟩,
         ⟨hsum_b, hmu_b, hv_b, hv_pos, hact, hratio, hratio_gt_invp, hblowup,
          hinact_mean, hinact_mean_pos, hinact_zero, hgap, hgap_pos⟩⟩

-- =========================================================================
-- THEOREM 21d: Multi-Domain Minimax Variance Bound &
--              Exact Fourth-Moment Kurtosis Tail-Safety Guard
-- =========================================================================

def sumDomainWeights : List (F × F) → F
  | [] => Z0
  | (pi_c, _) :: rest => pi_c +ᶠ sumDomainWeights rest

def pooledDomainVar : List (F × F) → F
  | [] => Z0
  | (pi_c, v_c) :: rest => pi_c *ᶠ v_c +ᶠ pooledDomainVar rest

def weightedScaledDomainVar (w : F) : List (F × F) → F
  | [] => Z0
  | (pi_c, v_c) :: rest => pi_c *ᶠ ((w *ᶠ w) *ᶠ v_c) +ᶠ weightedScaledDomainVar w rest

private theorem weightedScaledDomainVar_eq (w : F) :
    ∀ doms : List (F × F), weightedScaledDomainVar w doms = (w *ᶠ w) *ᶠ pooledDomainVar doms
  | [] => by dsimp [weightedScaledDomainVar, pooledDomainVar]; rw [mul_zero]
  | (pi_c, v_c) :: rest => by
    dsimp [weightedScaledDomainVar, pooledDomainVar]
    rw [weightedScaledDomainVar_eq w rest, OrderedField.left_distrib,
        mul_left_comm pi_c (w *ᶠ w) v_c]

private theorem weightedScaledDomainVar_le_mul_tau (w tau : F) :
    ∀ doms : List (F × F),
      (∀ d ∈ doms, Z0 ≤ᶠ d.1 ∧ (w *ᶠ w) *ᶠ d.2 ≤ᶠ tau) →
      weightedScaledDomainVar w doms ≤ᶠ sumDomainWeights doms *ᶠ tau
  | [], _ => by dsimp [weightedScaledDomainVar, sumDomainWeights]; rw [zero_mul]; exact OrderedField.le_refl Z0
  | (pi_c, v_c) :: rest, h => by
    have hhd := h (pi_c, v_c) (List.Mem.head rest)
    have htl := weightedScaledDomainVar_le_mul_tau w tau rest (fun d hd => h d (List.Mem.tail _ hd))
    dsimp [weightedScaledDomainVar, sumDomainWeights]
    dsimp at hhd
    rw [right_distrib]
    exact add_le_add (mul_le_mul_of_nonneg_left hhd.2 hhd.1) htl

private theorem pooledDomainVar_zero_of_all_zero :
    ∀ doms : List (F × F), (∀ d ∈ doms, d.2 = Z0) → pooledDomainVar doms = Z0
  | [], _ => rfl
  | (pi_c, v_c) :: rest, h => by
    have hhd : v_c = Z0 := h (pi_c, v_c) (List.Mem.head rest)
    have htl := pooledDomainVar_zero_of_all_zero rest (fun d hd => h d (List.Mem.tail _ hd))
    dsimp [pooledDomainVar]
    rw [hhd, mul_zero, htl, add_zero]

private theorem cube_sum_one_sub (p : F) :
    (O1 -ᶠ p) *ᶠ (O1 -ᶠ p) *ᶠ (O1 -ᶠ p) +ᶠ p *ᶠ p *ᶠ p =
      O1 -ᶠ fthree *ᶠ p +ᶠ fthree *ᶠ (p *ᶠ p) := by
  -- Use u^3 + v^3 = (u + v) * (u^2 - u*v + v^2) with u = 1 - p, v = p (u + v = 1)
  have hcube : ∀ u v : F,
      u *ᶠ u *ᶠ u +ᶠ v *ᶠ v *ᶠ v = (u +ᶠ v) *ᶠ (u *ᶠ u -ᶠ u *ᶠ v +ᶠ v *ᶠ v) := by
    intro u v
    rw [right_distrib, OrderedField.left_distrib, left_distrib_sub,
        OrderedField.left_distrib, left_distrib_sub,
        ← OrderedField.mul_assoc u u u, ← OrderedField.mul_assoc u u v,
        ← OrderedField.mul_assoc u v v, ← OrderedField.mul_assoc v u u,
        ← OrderedField.mul_assoc v u v, ← OrderedField.mul_assoc v v v]
    have hvu2 : v *ᶠ u *ᶠ u = u *ᶠ u *ᶠ v := by
      rw [OrderedField.mul_comm v u, OrderedField.mul_assoc u v u,
          OrderedField.mul_comm v u, ← OrderedField.mul_assoc u u v]
    have hvuv : v *ᶠ u *ᶠ v = u *ᶠ v *ᶠ v := by
      rw [OrderedField.mul_comm v u]
    rw [hvu2, hvuv]
    unfold fsub
    symm
    have hcancel : ∀ A B C D : F,
        ((A +ᶠ ⁻ᶠ B) +ᶠ C) +ᶠ ((B +ᶠ ⁻ᶠ C) +ᶠ D) = A +ᶠ D := by
      intro A B C D
      calc ((A +ᶠ ⁻ᶠ B) +ᶠ C) +ᶠ ((B +ᶠ ⁻ᶠ C) +ᶠ D)
          = (((A +ᶠ ⁻ᶠ B) +ᶠ C) +ᶠ (B +ᶠ ⁻ᶠ C)) +ᶠ D := (OrderedField.add_assoc _ _ _).symm
        _ = ((A +ᶠ ⁻ᶠ B) +ᶠ (B +ᶠ (C +ᶠ ⁻ᶠ C))) +ᶠ D := by
            congr 1
            rw [OrderedField.add_assoc (A +ᶠ ⁻ᶠ B) C (B +ᶠ ⁻ᶠ C),
                add_left_comm C B (⁻ᶠ C)]
        _ = (A +ᶠ (⁻ᶠ B +ᶠ B)) +ᶠ D := by
            rw [add_right_neg C, add_zero B, OrderedField.add_assoc A (⁻ᶠ B) B]
        _ = A +ᶠ D := by rw [OrderedField.add_left_neg B, add_zero A]
    exact hcancel (u *ᶠ u *ᶠ u) (u *ᶠ u *ᶠ v) (u *ᶠ v *ᶠ v) (v *ᶠ v *ᶠ v)
  rw [hcube (O1 -ᶠ p) p, sub_add_cancel, OrderedField.one_mul,
      sq_sub_expand, mul_one, mul_one, right_distrib_sub, OrderedField.one_mul,
      sub_sub_eq_add, ftwo_mul, fthree_mul p, fthree_mul (p *ᶠ p)]
  unfold fsub
  rw [neg_add, neg_add (p +ᶠ p) p, neg_add p p]
  have hrearr : ∀ A B C D : F,
      (((A +ᶠ B) +ᶠ C) +ᶠ D) +ᶠ C +ᶠ C = (A +ᶠ (B +ᶠ D)) +ᶠ ((C +ᶠ C) +ᶠ C) := by
    intro A B C D
    calc (((A +ᶠ B) +ᶠ C) +ᶠ D) +ᶠ C +ᶠ C
        = (((A +ᶠ B) +ᶠ (D +ᶠ C)) +ᶠ C) +ᶠ C := by
          rw [OrderedField.add_assoc (A +ᶠ B) C D, OrderedField.add_comm C D]
      _ = ((A +ᶠ (B +ᶠ D)) +ᶠ C) +ᶠ C +ᶠ C := by
          rw [← OrderedField.add_assoc (A +ᶠ B) D C, OrderedField.add_assoc A B D]
      _ = (A +ᶠ (B +ᶠ D)) +ᶠ ((C +ᶠ C) +ᶠ C) := by
          rw [OrderedField.add_assoc (A +ᶠ (B +ᶠ D)) C C,
              OrderedField.add_assoc (A +ᶠ (B +ᶠ D)) (C +ᶠ C) C]
  exact hrearr O1 (⁻ᶠ p +ᶠ ⁻ᶠ p) (p *ᶠ p) (⁻ᶠ p)

private theorem bernoulli_fourthCentral (p a : F) :
    fourthCentralDist (bernoulliDist p a) =
      p *ᶠ (O1 -ᶠ p) *ᶠ (O1 -ᶠ fthree *ᶠ p +ᶠ fthree *ᶠ (p *ᶠ p)) *ᶠ fpow4 a := by
  unfold fourthCentralDist
  rw [bernoulli_mean]
  dsimp [bernoulliDist, fourthCentralAux]
  rw [add_zero, zero_sub, fpow4_neg]
  have ha1 : a -ᶠ p *ᶠ a = (O1 -ᶠ p) *ᶠ a := by
    rw [right_distrib_sub, OrderedField.one_mul]
  rw [ha1, fpow4_mul, fpow4_mul,
      ← OrderedField.mul_assoc p (fpow4 (O1 -ᶠ p)),
      ← OrderedField.mul_assoc (O1 -ᶠ p) (fpow4 p),
      ← right_distrib]
  congr 1
  have hf4_split : ∀ u : F, fpow4 u = u *ᶠ (u *ᶠ u *ᶠ u) := by
    intro u; unfold fpow4
    rw [OrderedField.mul_assoc u u (u *ᶠ u), ← OrderedField.mul_assoc u u u]
  rw [hf4_split (O1 -ᶠ p), hf4_split p,
      ← OrderedField.mul_assoc p (O1 -ᶠ p),
      ← OrderedField.mul_assoc (O1 -ᶠ p) p,
      OrderedField.mul_comm (O1 -ᶠ p) p,
      ← OrderedField.left_distrib (p *ᶠ (O1 -ᶠ p)),
      cube_sum_one_sub p]

theorem theorem21d_minimax_domain_variance_and_kurtosis_tail_guard
    (doms rest_zero : List (F × F))
    (w tau : F)
    (pi_rare v_rare : F)
    (hpi_pos : Z0 <ᶠ pi_rare)
    (hpi_lt1 : pi_rare <ᶠ O1)
    (hvrare_pos : Z0 <ᶠ v_rare)
    (p a : F)
    (hp_pos : Z0 <ᶠ p)
    (hp_lt1 : p <ᶠ O1)
    (ha_ne : a ≠ Z0) :
    let ds := bernoulliDist p a
    let v := varDist ds
    let m4 := fourthCentralDist ds
    let kappa := m4 /ᶠ (v *ᶠ v)
    let mix_rare := (pi_rare, v_rare) :: rest_zero
    -- (i) Multi-Domain Minimax Variance Bound & Rare-Domain Underestimation
    (((sumDomainWeights doms = O1 →
       (∀ d ∈ doms, Z0 ≤ᶠ d.1 ∧ (w *ᶠ w) *ᶠ d.2 ≤ᶠ tau) →
       weightedScaledDomainVar w doms ≤ᶠ tau ∧
       (w *ᶠ w) *ᶠ pooledDomainVar doms ≤ᶠ tau)) ∧
     ((∀ d ∈ rest_zero, d.2 = Z0) →
       pooledDomainVar mix_rare = pi_rare *ᶠ v_rare ∧
       v_rare /ᶠ pooledDomainVar mix_rare = O1 /ᶠ pi_rare ∧
       O1 <ᶠ v_rare /ᶠ pooledDomainVar mix_rare ∧
       pooledDomainVar mix_rare <ᶠ v_rare ∧
       (pi_rare *ᶠ ((w *ᶠ w) *ᶠ v_rare) ≤ᶠ tau → tau <ᶠ (w *ᶠ w) *ᶠ v_rare →
         (w *ᶠ w) *ᶠ pooledDomainVar mix_rare ≤ᶠ tau ∧ tau <ᶠ (w *ᶠ w) *ᶠ v_rare))) ∧
    -- (ii) Exact Fourth-Moment Kurtosis Blowup & Necessity of Joint (var_max, peak_tail) Gate
    (m4 = p *ᶠ (O1 -ᶠ p) *ᶠ (O1 -ᶠ fthree *ᶠ p +ᶠ fthree *ᶠ (p *ᶠ p)) *ᶠ fpow4 a ∧
     kappa = (O1 -ᶠ fthree *ᶠ p +ᶠ fthree *ᶠ (p *ᶠ p)) /ᶠ (p *ᶠ (O1 -ᶠ p)) ∧
     kappa = O1 /ᶠ (p *ᶠ (O1 -ᶠ p)) -ᶠ fthree ∧
     kappa = ((O1 -ᶠ ftwo *ᶠ p) *ᶠ (O1 -ᶠ ftwo *ᶠ p)) /ᶠ (p *ᶠ (O1 -ᶠ p)) +ᶠ O1 ∧
     O1 ≤ᶠ kappa ∧
     (∀ K : F, Z0 ≤ᶠ K → p <ᶠ O1 /ᶠ (K +ᶠ fthree) → K <ᶠ kappa) ∧
     (∀ tau_2 tau_inf : F, Z0 <ᶠ tau_2 → Z0 <ᶠ tau_inf →
       ∃ p_s a_s : F,
         Z0 <ᶠ p_s ∧ p_s <ᶠ O1 ∧ a_s ≠ Z0 ∧
         varDist (bernoulliDist p_s a_s) <ᶠ tau_2 ∧
         tau_inf <ᶠ a_s *ᶠ a_s)) := by
  intro ds v m4 kappa mix_rare
  -- (i) Minimax domain variance
  have hminimax : sumDomainWeights doms = O1 →
      (∀ d ∈ doms, Z0 ≤ᶠ d.1 ∧ (w *ᶠ w) *ᶠ d.2 ≤ᶠ tau) →
      weightedScaledDomainVar w doms ≤ᶠ tau ∧
      (w *ᶠ w) *ᶠ pooledDomainVar doms ≤ᶠ tau := by
    intro hsum hdoms
    have hle := weightedScaledDomainVar_le_mul_tau w tau doms hdoms
    rw [hsum, OrderedField.one_mul] at hle
    exact ⟨hle, by rw [← weightedScaledDomainVar_eq]; exact hle⟩
  have hrare : (∀ d ∈ rest_zero, d.2 = Z0) →
      pooledDomainVar mix_rare = pi_rare *ᶠ v_rare ∧
      v_rare /ᶠ pooledDomainVar mix_rare = O1 /ᶠ pi_rare ∧
      O1 <ᶠ v_rare /ᶠ pooledDomainVar mix_rare ∧
      pooledDomainVar mix_rare <ᶠ v_rare ∧
      (pi_rare *ᶠ ((w *ᶠ w) *ᶠ v_rare) ≤ᶠ tau → tau <ᶠ (w *ᶠ w) *ᶠ v_rare →
        (w *ᶠ w) *ᶠ pooledDomainVar mix_rare ≤ᶠ tau ∧ tau <ᶠ (w *ᶠ w) *ᶠ v_rare) := by
    intro hrest0
    have hpool : pooledDomainVar mix_rare = pi_rare *ᶠ v_rare := by
      dsimp [mix_rare, pooledDomainVar]
      rw [pooledDomainVar_zero_of_all_zero rest_zero hrest0, add_zero]
    have hratio : v_rare /ᶠ pooledDomainVar mix_rare = O1 /ᶠ pi_rare := by
      calc v_rare /ᶠ pooledDomainVar mix_rare
          = (O1 *ᶠ v_rare) /ᶠ (pi_rare *ᶠ v_rare) := by rw [hpool, OrderedField.one_mul]
        _ = O1 /ᶠ pi_rare :=
            mul_div_mul_right (ne_of_lt hpi_pos).symm (ne_of_lt hvrare_pos).symm
    have hgt1 : O1 <ᶠ v_rare /ᶠ pooledDomainVar mix_rare := by
      rw [hratio]
      apply (lt_div_iff_mul_lt hpi_pos).mpr
      rwa [OrderedField.one_mul]
    have hpool_lt : pooledDomainVar mix_rare <ᶠ v_rare := by
      rw [hpool]
      have hm := mul_lt_mul_of_pos_right hpi_lt1 hvrare_pos
      rwa [OrderedField.one_mul] at hm
    refine ⟨hpool, hratio, hgt1, hpool_lt, fun hpass hviol => ?_⟩
    rw [hpool, mul_left_comm (w *ᶠ w) pi_rare v_rare]
    exact ⟨hpass, hviol⟩
  -- (ii) Fourth-moment kurtosis blowup
  have h1mp_pos : Z0 <ᶠ O1 -ᶠ p := sub_pos_of_lt hp_lt1
  have hq_pos : Z0 <ᶠ p *ᶠ (O1 -ᶠ p) := OrderedField.mul_pos p (O1 -ᶠ p) hp_pos h1mp_pos
  have hq_ne : p *ᶠ (O1 -ᶠ p) ≠ Z0 := (ne_of_lt hq_pos).symm
  have ha2_pos : Z0 <ᶠ a *ᶠ a := sq_pos_of_ne_zero ha_ne
  have ha4_pos : Z0 <ᶠ fpow4 a := OrderedField.mul_pos _ _ ha2_pos ha2_pos
  have ha4_ne : fpow4 a ≠ Z0 := (ne_of_lt ha4_pos).symm
  have hm4 : m4 = p *ᶠ (O1 -ᶠ p) *ᶠ (O1 -ᶠ fthree *ᶠ p +ᶠ fthree *ᶠ (p *ᶠ p)) *ᶠ fpow4 a :=
    bernoulli_fourthCentral p a
  have hv2 : v *ᶠ v = ((p *ᶠ (O1 -ᶠ p)) *ᶠ (p *ᶠ (O1 -ᶠ p))) *ᶠ fpow4 a := by
    dsimp [v]
    rw [bernoulli_var, mul_sq_eq]; rfl
  have hkappa1 : kappa = (O1 -ᶠ fthree *ᶠ p +ᶠ fthree *ᶠ (p *ᶠ p)) /ᶠ (p *ᶠ (O1 -ᶠ p)) := by
    dsimp [kappa]
    rw [hm4, hv2, mul_div_mul_right (mul_ne_zero hq_ne hq_ne) ha4_ne,
        OrderedField.mul_comm (p *ᶠ (O1 -ᶠ p)) (O1 -ᶠ fthree *ᶠ p +ᶠ fthree *ᶠ (p *ᶠ p)),
        mul_div_mul_right hq_ne hq_ne]
  have hnum_id1 : O1 -ᶠ fthree *ᶠ p +ᶠ fthree *ᶠ (p *ᶠ p) = O1 -ᶠ fthree *ᶠ (p *ᶠ (O1 -ᶠ p)) := by
    rw [left_distrib_sub p O1 p, mul_one, left_distrib_sub fthree p (p *ᶠ p), sub_sub_eq_add]
  have hkappa2 : kappa = O1 /ᶠ (p *ᶠ (O1 -ᶠ p)) -ᶠ fthree := by
    rw [hkappa1, hnum_id1, ← div_sub_div_same,
        OrderedField.mul_comm fthree (p *ᶠ (O1 -ᶠ p)),
        ← mul_div_assoc, mul_div_cancel hq_ne]
  have hnum_id2 : O1 -ᶠ fthree *ᶠ p +ᶠ fthree *ᶠ (p *ᶠ p) =
      (O1 -ᶠ ftwo *ᶠ p) *ᶠ (O1 -ᶠ ftwo *ᶠ p) +ᶠ p *ᶠ (O1 -ᶠ p) := by
    rw [sq_sub_expand, mul_one, mul_one, mul_sq_eq, left_distrib_sub p O1 p, mul_one]
    have h4 : (ftwo : F) *ᶠ ftwo = fthree +ᶠ O1 := by
      unfold fthree ftwo
      rw [right_distrib, OrderedField.one_mul, ← OrderedField.add_assoc]
    have h22 : ftwo *ᶠ (ftwo *ᶠ p) = fthree *ᶠ p +ᶠ p := by
      rw [← OrderedField.mul_assoc, h4, right_distrib, OrderedField.one_mul]
    rw [h22, h4, right_distrib fthree O1 (p *ᶠ p), OrderedField.one_mul]
    unfold fsub
    calc (O1 +ᶠ ⁻ᶠ (fthree *ᶠ p)) +ᶠ fthree *ᶠ (p *ᶠ p)
        = (O1 +ᶠ (⁻ᶠ (fthree *ᶠ p) +ᶠ (⁻ᶠ p +ᶠ p))) +ᶠ
          (fthree *ᶠ (p *ᶠ p) +ᶠ (p *ᶠ p +ᶠ ⁻ᶠ (p *ᶠ p))) := by
          rw [OrderedField.add_left_neg, add_zero, add_right_neg, add_zero]
      _ = ((O1 +ᶠ ⁻ᶠ (fthree *ᶠ p +ᶠ p)) +ᶠ (fthree *ᶠ (p *ᶠ p) +ᶠ p *ᶠ p)) +ᶠ
          (p +ᶠ ⁻ᶠ (p *ᶠ p)) := by
          rw [neg_add (fthree *ᶠ p) p,
              ← OrderedField.add_assoc (⁻ᶠ (fthree *ᶠ p)) (⁻ᶠ p) p,
              ← OrderedField.add_assoc O1 (⁻ᶠ (fthree *ᶠ p) +ᶠ ⁻ᶠ p) p,
              OrderedField.add_assoc (O1 +ᶠ (⁻ᶠ (fthree *ᶠ p) +ᶠ ⁻ᶠ p)) p,
              OrderedField.add_comm p (fthree *ᶠ (p *ᶠ p) +ᶠ (p *ᶠ p +ᶠ ⁻ᶠ (p *ᶠ p))),
              ← OrderedField.add_assoc (fthree *ᶠ (p *ᶠ p)) (p *ᶠ p) (⁻ᶠ (p *ᶠ p)),
              OrderedField.add_assoc (fthree *ᶠ (p *ᶠ p) +ᶠ p *ᶠ p) (⁻ᶠ (p *ᶠ p)) p,
              OrderedField.add_comm (⁻ᶠ (p *ᶠ p)) p,
              ← OrderedField.add_assoc (O1 +ᶠ (⁻ᶠ (fthree *ᶠ p) +ᶠ ⁻ᶠ p))]
  have hkappa3 : kappa = ((O1 -ᶠ ftwo *ᶠ p) *ᶠ (O1 -ᶠ ftwo *ᶠ p)) /ᶠ (p *ᶠ (O1 -ᶠ p)) +ᶠ O1 := by
    rw [hkappa1, hnum_id2, ← div_add_div_same, div_self hq_ne]
  have hkappa_ge1 : O1 ≤ᶠ kappa := by
    rw [hkappa3]
    have h1 := add_le_add_right (div_nonneg (sq_nonneg (O1 -ᶠ ftwo *ᶠ p)) hq_pos) O1
    rwa [OrderedField.zero_add] at h1
  have hkappa_blowup : ∀ K : F, Z0 ≤ᶠ K → p <ᶠ O1 /ᶠ (K +ᶠ fthree) → K <ᶠ kappa := by
    intro K hK_nn hp_small
    have hK3_pos : Z0 <ᶠ K +ᶠ fthree := add_pos_of_nonneg_of_pos hK_nn fthree_pos
    have hq_lt_p : p *ᶠ (O1 -ᶠ p) <ᶠ p := by
      have h1 : O1 -ᶠ p <ᶠ O1 := by
        apply lt_of_sub_pos
        rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
        exact hp_pos
      have hm := mul_lt_mul_of_pos_left h1 hp_pos
      rwa [mul_one] at hm
    have hq_small : p *ᶠ (O1 -ᶠ p) <ᶠ O1 /ᶠ (K +ᶠ fthree) := lt_trans hq_lt_p hp_small
    have hinv_gt : K +ᶠ fthree <ᶠ O1 /ᶠ (p *ᶠ (O1 -ᶠ p)) := by
      apply (lt_div_iff_mul_lt hq_pos).mpr
      rw [OrderedField.mul_comm]
      exact (lt_div_iff_mul_lt hK3_pos).mp hq_small
    rw [hkappa2]
    have hsub := add_lt_add_right hinv_gt (⁻ᶠ fthree)
    change (K +ᶠ fthree) -ᶠ fthree <ᶠ O1 /ᶠ (p *ᶠ (O1 -ᶠ p)) -ᶠ fthree at hsub
    rwa [add_sub_cancel] at hsub
  have hjoint_nec : ∀ tau_2 tau_inf : F, Z0 <ᶠ tau_2 → Z0 <ᶠ tau_inf →
      ∃ p_s a_s : F,
        Z0 <ᶠ p_s ∧ p_s <ᶠ O1 ∧ a_s ≠ Z0 ∧
        varDist (bernoulliDist p_s a_s) <ᶠ tau_2 ∧
        tau_inf <ᶠ a_s *ᶠ a_s := by
    intro tau_2 tau_inf ht2 hti
    let a_s : F := tau_inf +ᶠ O1
    have ha_s_pos : Z0 <ᶠ a_s := add_pos hti zero_lt_one
    have ha_s_ne : a_s ≠ Z0 := (ne_of_lt ha_s_pos).symm
    have ha_s_sq_pos : Z0 <ᶠ a_s *ᶠ a_s := sq_pos_of_ne_zero ha_s_ne
    have ha_s_sq_gt : tau_inf <ᶠ a_s *ᶠ a_s := by
      dsimp [a_s]
      rw [sq_add_expand, mul_one, mul_one, ftwo_mul, OrderedField.add_assoc (tau_inf *ᶠ tau_inf)]
      apply lt_of_sub_pos
      have hsub : ((tau_inf *ᶠ tau_inf) +ᶠ ((tau_inf +ᶠ tau_inf) +ᶠ O1)) -ᶠ tau_inf =
          (tau_inf *ᶠ tau_inf) +ᶠ (tau_inf +ᶠ O1) := by
        rw [OrderedField.add_assoc tau_inf tau_inf O1, OrderedField.add_comm tau_inf (tau_inf +ᶠ O1),
            ← OrderedField.add_assoc (tau_inf *ᶠ tau_inf) (tau_inf +ᶠ O1) tau_inf, add_sub_cancel]
      rw [hsub]
      exact add_pos (sq_pos_of_ne_zero (ne_of_lt hti).symm) (add_pos hti zero_lt_one)
    let denom : F := tau_2 +ᶠ a_s *ᶠ a_s
    have hden_pos : Z0 <ᶠ denom := add_pos ht2 ha_s_sq_pos
    let p_s : F := tau_2 /ᶠ denom
    have hp_s_pos : Z0 <ᶠ p_s := div_pos ht2 hden_pos
    have hp_s_lt1 : p_s <ᶠ O1 := by
      dsimp [p_s, denom]
      apply (div_lt_iff_lt_mul hden_pos).mpr
      rw [OrderedField.one_mul]
      have h1 := add_lt_add_left ha_s_sq_pos tau_2
      rwa [add_zero] at h1
    have hv_s_lt : varDist (bernoulliDist p_s a_s) <ᶠ tau_2 := by
      rw [bernoulli_var]
      have h1mp_lt1 : O1 -ᶠ p_s <ᶠ O1 := by
        apply lt_of_sub_pos
        rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
        exact hp_s_pos
      have hp1mp_lt_p : p_s *ᶠ (O1 -ᶠ p_s) <ᶠ p_s := by
        have hm := mul_lt_mul_of_pos_left h1mp_lt1 hp_s_pos
        rwa [mul_one] at hm
      have hstep1 : p_s *ᶠ (O1 -ᶠ p_s) *ᶠ (a_s *ᶠ a_s) <ᶠ p_s *ᶠ (a_s *ᶠ a_s) :=
        mul_lt_mul_of_pos_right hp1mp_lt_p ha_s_sq_pos
      have hstep2 : p_s *ᶠ (a_s *ᶠ a_s) <ᶠ tau_2 := by
        change (tau_2 /ᶠ denom) *ᶠ (a_s *ᶠ a_s) <ᶠ tau_2
        rw [div_mul_eq_mul_div]
        apply (div_lt_iff_lt_mul hden_pos).mpr
        change tau_2 *ᶠ (a_s *ᶠ a_s) <ᶠ tau_2 *ᶠ (tau_2 +ᶠ a_s *ᶠ a_s)
        rw [OrderedField.left_distrib tau_2 tau_2 (a_s *ᶠ a_s)]
        have h1 := add_lt_add_right (OrderedField.mul_pos tau_2 tau_2 ht2 ht2) (tau_2 *ᶠ (a_s *ᶠ a_s))
        rwa [OrderedField.zero_add] at h1
      exact lt_trans hstep1 hstep2
    exact ⟨p_s, a_s, hp_s_pos, hp_s_lt1, ha_s_ne, hv_s_lt, ha_s_sq_gt⟩
  exact ⟨⟨hminimax, hrare⟩,
         ⟨hm4, hkappa1, hkappa2, hkappa3, hkappa_ge1, hkappa_blowup, hjoint_nec⟩⟩

-- =========================================================================
-- THEOREM 21e: Joint SBDWR Bit-Reallocation Rate-Distortion &
--              Centered vs. Uncentered Bit-Allocation Inversion
-- =========================================================================

def rdBaseDist (w_S v_S r_S w_K v_K r_old : F) : F :=
  (w_S *ᶠ w_S) *ᶠ v_S *ᶠ r_S +ᶠ (w_K *ᶠ w_K) *ᶠ v_K *ᶠ r_old

def rdSbdwrDist (w_S v_S w_K v_K r_new : F) : F :=
  (w_S *ᶠ w_S) *ᶠ v_S +ᶠ (w_K *ᶠ w_K) *ᶠ v_K *ᶠ r_new

def twoChanDist (w_sq c1 c2 r1 r2 : F) : F :=
  w_sq *ᶠ c1 *ᶠ r1 +ᶠ w_sq *ᶠ c2 *ᶠ r2

theorem theorem21e_sbdwr_bit_reallocation_and_centered_allocation_dominance
    (w_S v_S r_S w_K v_K r_old r_new b_S b_K : F)
    (hvS_nn : Z0 ≤ᶠ v_S)
    (hvK_pos : Z0 <ᶠ v_K)
    (hr_drop : r_new <ᶠ r_old)
    (w1 w2 mu1 mu2 v1 v2 r_hi r_lo : F)
    (hw_eq : w1 *ᶠ w1 = w2 *ᶠ w2)
    (hw1_ne : w1 ≠ Z0)
    (hH_inv : mu2 *ᶠ mu2 +ᶠ v2 <ᶠ mu1 *ᶠ mu1 +ᶠ v1)
    (hv_ord : v1 <ᶠ v2)
    (hr_ord : r_hi <ᶠ r_lo) :
    let D_base := rdBaseDist w_S v_S r_S w_K v_K r_old
    let D_ideal := (w_K *ᶠ w_K) *ᶠ v_K *ᶠ r_old
    let D_sbdwr := rdSbdwrDist w_S v_S w_K v_K r_new
    let H1 := mu1 *ᶠ mu1 +ᶠ v1
    let H2 := mu2 *ᶠ mu2 +ᶠ v2
    let D_uncent := twoChanDist (w1 *ᶠ w1) v1 v2 r_hi r_lo
    let D_cent := twoChanDist (w1 *ᶠ w1) v1 v2 r_lo r_hi
    let U_uncent := twoChanDist (w1 *ᶠ w1) H1 H2 r_hi r_lo
    let U_cent := twoChanDist (w1 *ᶠ w1) H1 H2 r_lo r_hi
    -- (i) Joint SBDWR Pruning + Mixed-Precision Rate-Distortion Bit Reallocation
    (Z0 +ᶠ (b_K +ᶠ b_S) = b_S +ᶠ b_K ∧
     D_base -ᶠ D_sbdwr =
       (w_K *ᶠ w_K) *ᶠ v_K *ᶠ (r_old -ᶠ r_new) -ᶠ (w_S *ᶠ w_S) *ᶠ v_S *ᶠ (O1 -ᶠ r_S) ∧
     (D_sbdwr <ᶠ D_base ↔
       (w_S *ᶠ w_S) *ᶠ v_S *ᶠ (O1 -ᶠ r_S) <ᶠ (w_K *ᶠ w_K) *ᶠ v_K *ᶠ (r_old -ᶠ r_new)) ∧
     (D_sbdwr <ᶠ D_ideal ↔
       (w_S *ᶠ w_S) *ᶠ v_S <ᶠ (w_K *ᶠ w_K) *ᶠ v_K *ᶠ (r_old -ᶠ r_new)) ∧
     (v_S = Z0 → w_K ≠ Z0 →
       D_sbdwr <ᶠ D_ideal ∧
       (Z0 ≤ᶠ r_S → D_sbdwr <ᶠ D_base) ∧
       D_ideal -ᶠ D_sbdwr = (w_K *ᶠ w_K) *ᶠ v_K *ᶠ (r_old -ᶠ r_new))) ∧
    -- (ii) Centered vs. Uncentered Bit-Allocation Inversion (Goodhart Proxy Inversion!)
    (v2 -ᶠ v1 <ᶠ mu1 *ᶠ mu1 -ᶠ mu2 *ᶠ mu2 ∧
     mu2 *ᶠ mu2 <ᶠ mu1 *ᶠ mu1 ∧
     D_uncent -ᶠ D_cent = (w1 *ᶠ w1) *ᶠ (v2 -ᶠ v1) *ᶠ (r_lo -ᶠ r_hi) ∧
     D_cent <ᶠ D_uncent ∧
     U_cent -ᶠ U_uncent = (w1 *ᶠ w1) *ᶠ (H1 -ᶠ H2) *ᶠ (r_lo -ᶠ r_hi) ∧
     U_uncent <ᶠ U_cent ∧
     (w2 *ᶠ w2) *ᶠ v1 *ᶠ r_lo +ᶠ (w2 *ᶠ w2) *ᶠ v2 *ᶠ r_hi <ᶠ
       (w2 *ᶠ w2) *ᶠ v1 *ᶠ r_hi +ᶠ (w2 *ᶠ w2) *ᶠ v2 *ᶠ r_lo) := by
  intro D_base D_ideal D_sbdwr H1 H2 D_uncent D_cent U_uncent U_cent
  -- (i) Bit reallocation
  have hbits : Z0 +ᶠ (b_K +ᶠ b_S) = b_S +ᶠ b_K := by
    rw [OrderedField.zero_add, OrderedField.add_comm]
  have hbase_diff :
      D_base -ᶠ D_sbdwr =
        (w_K *ᶠ w_K) *ᶠ v_K *ᶠ (r_old -ᶠ r_new) -ᶠ (w_S *ᶠ w_S) *ᶠ v_S *ᶠ (O1 -ᶠ r_S) := by
    dsimp [D_base, D_sbdwr, rdBaseDist, rdSbdwrDist]
    rw [add_sub_add_comm, ← left_distrib_sub ((w_K *ᶠ w_K) *ᶠ v_K),
        left_distrib_sub ((w_S *ᶠ w_S) *ᶠ v_S) O1 r_S, mul_one,
        OrderedField.add_comm]
    unfold fsub
    rw [neg_add, neg_neg, OrderedField.add_comm (⁻ᶠ ((w_S *ᶠ w_S) *ᶠ v_S))]
  have hiff_base :
      D_sbdwr <ᶠ D_base ↔
        (w_S *ᶠ w_S) *ᶠ v_S *ᶠ (O1 -ᶠ r_S) <ᶠ (w_K *ᶠ w_K) *ᶠ v_K *ᶠ (r_old -ᶠ r_new) := by
    constructor
    · intro hlt
      have hpos : Z0 <ᶠ D_base -ᶠ D_sbdwr := sub_pos_of_lt hlt
      rw [hbase_diff] at hpos
      exact lt_of_sub_pos hpos
    · intro hlt
      apply lt_of_sub_pos
      rw [hbase_diff]
      exact sub_pos_of_lt hlt
  have hideal_diff :
      D_ideal -ᶠ D_sbdwr =
        (w_K *ᶠ w_K) *ᶠ v_K *ᶠ (r_old -ᶠ r_new) -ᶠ (w_S *ᶠ w_S) *ᶠ v_S := by
    have h0 : D_ideal = rdBaseDist w_S v_S Z0 w_K v_K r_old := by
      dsimp [D_ideal, rdBaseDist]; rw [mul_zero, OrderedField.zero_add]
    have h1 : rdBaseDist w_S v_S Z0 w_K v_K r_old -ᶠ D_sbdwr =
        (w_K *ᶠ w_K) *ᶠ v_K *ᶠ (r_old -ᶠ r_new) -ᶠ (w_S *ᶠ w_S) *ᶠ v_S *ᶠ (O1 -ᶠ Z0) := by
      dsimp [rdBaseDist, D_sbdwr, rdSbdwrDist]
      rw [add_sub_add_comm, ← left_distrib_sub ((w_K *ᶠ w_K) *ᶠ v_K),
          sub_zero, mul_one, mul_zero, zero_sub, OrderedField.add_comm]
      rfl
    rw [h0, h1, sub_zero, mul_one]
  have hiff_ideal :
      D_sbdwr <ᶠ D_ideal ↔
        (w_S *ᶠ w_S) *ᶠ v_S <ᶠ (w_K *ᶠ w_K) *ᶠ v_K *ᶠ (r_old -ᶠ r_new) := by
    constructor
    · intro hlt
      have hpos : Z0 <ᶠ D_ideal -ᶠ D_sbdwr := sub_pos_of_lt hlt
      rw [hideal_diff] at hpos
      exact lt_of_sub_pos hpos
    · intro hlt
      apply lt_of_sub_pos
      rw [hideal_diff]
      exact sub_pos_of_lt hlt
  have hfreelunch : v_S = Z0 → w_K ≠ Z0 →
      D_sbdwr <ᶠ D_ideal ∧
      (Z0 ≤ᶠ r_S → D_sbdwr <ᶠ D_base) ∧
      D_ideal -ᶠ D_sbdwr = (w_K *ᶠ w_K) *ᶠ v_K *ᶠ (r_old -ᶠ r_new) := by
    intro hvS0 hwK
    have hgain_pos : Z0 <ᶠ (w_K *ᶠ w_K) *ᶠ v_K *ᶠ (r_old -ᶠ r_new) :=
      OrderedField.mul_pos _ _
        (OrderedField.mul_pos _ _ (sq_pos_of_ne_zero hwK) hvK_pos)
        (sub_pos_of_lt hr_drop)
    have hlt_id : D_sbdwr <ᶠ D_ideal := by
      apply hiff_ideal.mpr
      rw [hvS0, mul_zero]
      exact hgain_pos
    have hlt_base : Z0 ≤ᶠ r_S → D_sbdwr <ᶠ D_base := by
      intro _
      apply hiff_base.mpr
      rw [hvS0, mul_zero, zero_mul]
      exact hgain_pos
    have hdiff_id : D_ideal -ᶠ D_sbdwr = (w_K *ᶠ w_K) *ᶠ v_K *ᶠ (r_old -ᶠ r_new) := by
      rw [hideal_diff, hvS0, mul_zero, sub_zero]
    exact ⟨hlt_id, hlt_base, hdiff_id⟩
  -- (ii) Centered vs. uncentered allocation inversion
  have h_unused_vS_guard : Z0 ≤ᶠ (w_S *ᶠ w_S) *ᶠ v_S :=
    OrderedField.mul_nonneg _ _ (sq_nonneg w_S) hvS_nn
  have _ := h_unused_vS_guard
  have hdc_gap : v2 -ᶠ v1 <ᶠ mu1 *ᶠ mu1 -ᶠ mu2 *ᶠ mu2 := by
    apply lt_of_sub_pos
    have h1 : (mu1 *ᶠ mu1 -ᶠ mu2 *ᶠ mu2) -ᶠ (v2 -ᶠ v1) = (mu1 *ᶠ mu1 +ᶠ v1) -ᶠ (mu2 *ᶠ mu2 +ᶠ v2) := by
      rw [add_sub_add_comm, sub_sub_eq_add]
      unfold fsub
      rw [OrderedField.add_assoc (mu1 *ᶠ mu1 +ᶠ ⁻ᶠ (mu2 *ᶠ mu2)),
          OrderedField.add_comm (⁻ᶠ v2) v1]
    rw [h1]
    exact sub_pos_of_lt hH_inv
  have hmu_lt : mu2 *ᶠ mu2 <ᶠ mu1 *ᶠ mu1 :=
    lt_of_sub_pos (lt_trans (sub_pos_of_lt hv_ord) hdc_gap)
  have htwo_diff : ∀ c1 c2 : F,
      twoChanDist (w1 *ᶠ w1) c1 c2 r_hi r_lo -ᶠ twoChanDist (w1 *ᶠ w1) c1 c2 r_lo r_hi =
        (w1 *ᶠ w1) *ᶠ (c2 -ᶠ c1) *ᶠ (r_lo -ᶠ r_hi) := by
    intro c1 c2
    dsimp [twoChanDist]
    rw [add_sub_add_comm, ← left_distrib_sub ((w1 *ᶠ w1) *ᶠ c1),
        ← left_distrib_sub ((w1 *ᶠ w1) *ᶠ c2),
        OrderedField.add_comm, ← neg_sub r_lo r_hi, mul_neg]
    change (w1 *ᶠ w1) *ᶠ c2 *ᶠ (r_lo -ᶠ r_hi) -ᶠ (w1 *ᶠ w1) *ᶠ c1 *ᶠ (r_lo -ᶠ r_hi) = _
    rw [← right_distrib_sub, ← left_distrib_sub]
  have hD_diff : D_uncent -ᶠ D_cent = (w1 *ᶠ w1) *ᶠ (v2 -ᶠ v1) *ᶠ (r_lo -ᶠ r_hi) :=
    htwo_diff v1 v2
  have hD_lt : D_cent <ᶠ D_uncent := by
    apply lt_of_sub_pos
    rw [hD_diff]
    exact OrderedField.mul_pos _ _
      (OrderedField.mul_pos _ _ (sq_pos_of_ne_zero hw1_ne) (sub_pos_of_lt hv_ord))
      (sub_pos_of_lt hr_ord)
  have hU_diff : U_cent -ᶠ U_uncent = (w1 *ᶠ w1) *ᶠ (H1 -ᶠ H2) *ᶠ (r_lo -ᶠ r_hi) := by
    have h1 := htwo_diff H1 H2
    rw [← neg_sub U_uncent U_cent, h1, ← neg_mul ((w1 *ᶠ w1) *ᶠ (H2 -ᶠ H1)),
        ← mul_neg (w1 *ᶠ w1), neg_sub]
  have hU_lt : U_uncent <ᶠ U_cent := by
    apply lt_of_sub_pos
    rw [hU_diff]
    exact OrderedField.mul_pos _ _
      (OrderedField.mul_pos _ _ (sq_pos_of_ne_zero hw1_ne) (sub_pos_of_lt hH_inv))
      (sub_pos_of_lt hr_ord)
  have hD_lt_w2 :
      (w2 *ᶠ w2) *ᶠ v1 *ᶠ r_lo +ᶠ (w2 *ᶠ w2) *ᶠ v2 *ᶠ r_hi <ᶠ
        (w2 *ᶠ w2) *ᶠ v1 *ᶠ r_hi +ᶠ (w2 *ᶠ w2) *ᶠ v2 *ᶠ r_lo := by
    rw [← hw_eq]; exact hD_lt
  exact ⟨⟨hbits, hbase_diff, hiff_base, hiff_ideal, hfreelunch⟩,
         ⟨hdc_gap, hmu_lt, hD_diff, hD_lt, hU_diff, hU_lt, hD_lt_w2⟩⟩

end FieldBasics

-- =========================================================================
-- THEOREM 21f: Non-Vacuity Certification on Exact Rationals (QField) &
--              Direct QField Instantiations of ALL 5 Headline Theorems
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

theorem theorem21f_qfield_nonvacuity :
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

private theorem mem_list1 {α : Type} {P : α → Prop} {x1 : α}
    (h1 : P x1) : ∀ x ∈ [x1], P x := by
  intro x hx
  cases hx with
  | head => exact h1
  | tail _ hx => cases hx

private theorem mem_list2 {α : Type} {P : α → Prop} {x1 x2 : α}
    (h1 : P x1) (h2 : P x2) : ∀ x ∈ [x1, x2], P x := by
  intro x hx
  cases hx with
  | head => exact h1
  | tail _ hx => cases hx with
    | head => exact h2
    | tail _ hx => cases hx

theorem witness21a_qfield :
    let ds : List (QField × QField) := [(qmk 1 2, qmk 10 1), (qmk 1 2, qmk 10 1)]
    let H : Sym2 QField := ⟨qmk 104 1, qmk 100 1, qmk 101 1⟩
    let mu_vec : Vec2 QField := ⟨qmk 10 1, qmk 10 1⟩
    let e : Vec2 QField := ⟨qmk 1 1, qmk 1 1⟩
    meanDist ds = qmk 10 1 ∧
    varDist ds = (Z0 : QField) ∧
    foldedErrDist ds (qmk 2 1) (qmk 3 1) (qmk 10 1) = (Z0 : QField) ∧
    foldedErrDist ds (qmk 2 1) (qmk 3 1) (Z0 : QField) = qmk 400 1 ∧
    foldedErrDist ds (qmk 2 1) (qmk 3 1) (qmk 10 1) <ᶠ
      foldedErrDist ds (qmk 2 1) (qmk 3 1) (Z0 : QField) ∧
    quad2 (centeredCov2 H mu_vec) e = qmk 5 1 ∧
    quad2 (centeredCov2 H mu_vec) e <ᶠ quad2 H e := by
  intro ds H mu_vec e
  have h := theorem21a_variance_absorption_and_loewner_dominance
    ds (q_eq (by decide)) (mem_list2 (q_le (by decide)) (q_le (by decide)))
    (qmk 2 1) (qmk 3 1) (Z0 : QField) H mu_vec e
  have hconst := h.2.1.2 (qmk 10 1) (mem_list2 rfl rfl)
  have hdead := h.2.1.1 hconst.2
  have hdead_strict := hdead.2.2.2 (q_ne (by decide)) (by rw [hconst.1]; exact q_ne (by decide))
  have hfold0 : foldedErrDist ds (qmk 2 1) (qmk 3 1) (qmk 10 1) = (Z0 : QField) := by
    rw [← hconst.1]; exact hdead.1
  have hfoldz : foldedErrDist ds (qmk 2 1) (qmk 3 1) (Z0 : QField) = qmk 400 1 := by
    rw [hdead.2.2.1, hconst.1]; exact q_eq (by decide)
  have hfold_lt : foldedErrDist ds (qmk 2 1) (qmk 3 1) (qmk 10 1) <ᶠ
      foldedErrDist ds (qmk 2 1) (qmk 3 1) (Z0 : QField) := by
    rw [← hconst.1]; exact hdead_strict.2
  have hloew_lt : quad2 (centeredCov2 H mu_vec) e <ᶠ quad2 H e :=
    h.2.2.2.2.1.mpr (q_ne (by decide))
  exact ⟨hconst.1, hconst.2, hfold0, hfoldz, hfold_lt, q_eq (by decide), hloew_lt⟩

theorem witness21b_qfield :
    schurCondVar (qmk 4 1) (qmk 6 1) (qmk 9 1) = (Z0 : QField) ∧
    schurCondVar (qmk 4 1) (qmk 6 1) (qmk 9 1) <ᶠ qmk 9 1 ∧
    sinkProjMSE (qmk 2 1) (qmk 1 1) (qmk 5 1) (qmk 1 1) (qmk 10 1) = qmk 5 1 ∧
    sinkProjMSE (qmk 2 1) (qmk 1 1) (qmk 5 1) (qmk 1 1) (qmk 10 1) <ᶠ
      uncompPruneMSE (qmk 2 1) (qmk 1 1) (qmk 5 1) ∧
    uncompPruneMSE (qmk 2 1) (qmk 1 1) (qmk 5 1) <ᶠ
      sinkProjMSE (qmk 2 1) (qmk 1 1) (qmk 5 1) (qmk 4 1) (qmk 1 1) := by
  have h1 := theorem21b_conditional_schur_variance_and_biasfree_sink_projection
    (qmk 4 1) (qmk 6 1) (qmk 9 1) (qmk 2 1) (qmk 5 1) (qmk 1 1) (qmk 0 1)
    (q_lt (by decide)) (q_le (by decide))
    (qmk 2 1) (qmk 1 1) (qmk 1 1) (qmk 10 1) (q_ne (by decide))
  have hcol := h1.1.2.2.2.2.2.2 (q_eq (by decide)) (q_lt (by decide))
  have hsink := (h1.2.2.2.2.2 (q_ne (by decide)) (q_ne (by decide))).1.mpr (q_lt (by decide))
  have h2 := theorem21b_conditional_schur_variance_and_biasfree_sink_projection
    (qmk 4 1) (qmk 6 1) (qmk 9 1) (qmk 2 1) (qmk 5 1) (qmk 1 1) (qmk 0 1)
    (q_lt (by decide)) (q_le (by decide))
    (qmk 2 1) (qmk 1 1) (qmk 4 1) (qmk 1 1) (q_ne (by decide))
  have hnoisy := (h2.2.2.2.2.2 (q_ne (by decide)) (q_ne (by decide))).2.2.mpr (q_lt (by decide))
  exact ⟨hcol.1, hcol.2, q_eq (by decide), hsink, hnoisy⟩

theorem witness21c_qfield :
    let ds := bernoulliDist (qmk 1 100) (qmk 10 1)
    crossoverDepth (qmk 10 1) (qmk 6 1) (qmk 1 2) = qmk 16 1 ∧
    horizonMeanErr (qmk 52 1) (qmk 10 1) <ᶠ horizonMedErr (qmk 52 1) (qmk 6 1) (qmk 1 2) ∧
    horizonMedErr (qmk 1 1) (qmk 6 1) (qmk 1 2) <ᶠ horizonMeanErr (qmk 1 1) (qmk 10 1) ∧
    varDist ds = qmk 99 100 ∧
    qmk 100 1 <ᶠ ((qmk 10 1 -ᶠ (Z0 : QField)) *ᶠ (qmk 10 1 -ᶠ (Z0 : QField))) /ᶠ varDist ds ∧
    mseDist ds (Z0 : QField) -ᶠ mseDist ds (meanDist ds) = qmk 1 100 := by
  intro ds
  have h52 := theorem21c_mean_vs_median_horizon_compounding_and_sparse_catastrophe
    (qmk 52 1) (qmk 10 1) (qmk 6 1) (qmk 1 2) (q_lt (by decide)) (q_ne (by decide))
    (qmk 1 100) (qmk 10 1) (q_lt (by decide)) (q_lt (by decide)) (q_ne (by decide))
  have h1 := theorem21c_mean_vs_median_horizon_compounding_and_sparse_catastrophe
    (qmk 1 1) (qmk 10 1) (qmk 6 1) (qmk 1 2) (q_lt (by decide)) (q_ne (by decide))
    (qmk 1 100) (qmk 10 1) (q_lt (by decide)) (q_lt (by decide)) (q_ne (by decide))
  have hcross : crossoverDepth (qmk 10 1) (qmk 6 1) (qmk 1 2) = qmk 16 1 := q_eq (by decide)
  have h52_lt : horizonMeanErr (qmk 52 1) (qmk 10 1) <ᶠ horizonMedErr (qmk 52 1) (qmk 6 1) (qmk 1 2) :=
    h52.1.2.2.2.1.mpr (by rw [hcross]; exact q_lt (by decide))
  have h1_lt : horizonMedErr (qmk 1 1) (qmk 6 1) (qmk 1 2) <ᶠ horizonMeanErr (qmk 1 1) (qmk 10 1) :=
    h1.1.2.2.2.2.2.mpr (by rw [hcross]; exact q_lt (by decide))
  have hv_eq : varDist ds = qmk 99 100 := by rw [h52.2.2.2.1]; exact q_eq (by decide)
  have hrat_gt : qmk 100 1 <ᶠ
      ((qmk 10 1 -ᶠ (Z0 : QField)) *ᶠ (qmk 10 1 -ᶠ (Z0 : QField))) /ᶠ varDist ds := by
    have hinv := h52.2.2.2.2.2.2.2.1
    have h100 : (O1 : QField) /ᶠ qmk 1 100 = qmk 100 1 := q_eq (by decide)
    rwa [h100] at hinv
  have hgap : mseDist ds (Z0 : QField) -ᶠ mseDist ds (meanDist ds) = qmk 1 100 := by
    rw [h52.2.2.2.2.2.2.2.2.2.2.2.2.1]; exact q_eq (by decide)
  exact ⟨hcross, h52_lt, h1_lt, hv_eq, hrat_gt, hgap⟩

theorem witness21d_qfield :
    let doms : List (QField × QField) := [(qmk 1 50, qmk 1 2), (qmk 49 50, qmk 1 4)]
    let rest0 : List (QField × QField) := [(qmk 49 50, (Z0 : QField))]
    let ds := bernoulliDist (qmk 1 100) (qmk 1 1)
    let kappa := fourthCentralDist ds /ᶠ (varDist ds *ᶠ varDist ds)
    (qmk 1 1 *ᶠ qmk 1 1) *ᶠ pooledDomainVar doms ≤ᶠ qmk 1 1 ∧
    pooledDomainVar ((qmk 1 50, qmk 25 1) :: rest0) = qmk 1 2 ∧
    qmk 25 1 /ᶠ pooledDomainVar ((qmk 1 50, qmk 25 1) :: rest0) = qmk 50 1 ∧
    kappa = qmk 9703 99 ∧
    qmk 98 1 <ᶠ kappa ∧
    (∃ p_s a_s : QField,
      (Z0 : QField) <ᶠ p_s ∧ p_s <ᶠ (O1 : QField) ∧ a_s ≠ (Z0 : QField) ∧
      varDist (bernoulliDist p_s a_s) <ᶠ qmk 1 100 ∧
      qmk 100 1 <ᶠ a_s *ᶠ a_s) := by
  intro doms rest0 ds kappa
  have h := theorem21d_minimax_domain_variance_and_kurtosis_tail_guard
    doms rest0 (qmk 1 1) (qmk 1 1) (qmk 1 50) (qmk 25 1)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (qmk 1 100) (qmk 1 1) (q_lt (by decide)) (q_lt (by decide)) (q_ne (by decide))
  have hmm := h.1.1 (q_eq (by decide))
    (mem_list2 ⟨q_le (by decide), q_le (by decide)⟩ ⟨q_le (by decide), q_le (by decide)⟩)
  have hr := h.1.2 (mem_list1 rfl)
  have hpool : pooledDomainVar ((qmk 1 50, qmk 25 1) :: rest0) = qmk 1 2 := by
    rw [hr.1]; exact q_eq (by decide)
  have hrat : qmk 25 1 /ᶠ pooledDomainVar ((qmk 1 50, qmk 25 1) :: rest0) = qmk 50 1 := by
    rw [hr.2.1]; exact q_eq (by decide)
  have hkap : kappa = qmk 9703 99 := by dsimp [kappa, ds]; rw [h.2.2.1]; exact q_eq (by decide)
  have hkap98 : qmk 98 1 <ᶠ kappa := by rw [hkap]; exact q_lt (by decide)
  have hsep := h.2.2.2.2.2.2.2 (qmk 1 100) (qmk 100 1) (q_lt (by decide)) (q_lt (by decide))
  exact ⟨hmm.2, hpool, hrat, hkap, hkap98, hsep⟩

theorem witness21e_qfield :
    rdSbdwrDist (qmk 1 1) (qmk 1 10) (qmk 1 1) (qmk 4 1) (qmk 1 16) <ᶠ
      rdBaseDist (qmk 1 1) (qmk 1 10) (qmk 1 16) (qmk 1 1) (qmk 4 1) (qmk 1 4) ∧
    twoChanDist (qmk 1 1 *ᶠ qmk 1 1) (qmk 1 1) (qmk 9 1) (qmk 1 4) (qmk 1 16) <ᶠ
      twoChanDist (qmk 1 1 *ᶠ qmk 1 1) (qmk 1 1) (qmk 9 1) (qmk 1 16) (qmk 1 4) ∧
    twoChanDist (qmk 1 1 *ᶠ qmk 1 1) (qmk 10 1 *ᶠ qmk 10 1 +ᶠ qmk 1 1)
        ((Z0 : QField) *ᶠ (Z0 : QField) +ᶠ qmk 9 1) (qmk 1 16) (qmk 1 4) <ᶠ
      twoChanDist (qmk 1 1 *ᶠ qmk 1 1) (qmk 10 1 *ᶠ qmk 10 1 +ᶠ qmk 1 1)
        ((Z0 : QField) *ᶠ (Z0 : QField) +ᶠ qmk 9 1) (qmk 1 4) (qmk 1 16) := by
  have h := theorem21e_sbdwr_bit_reallocation_and_centered_allocation_dominance
    (qmk 1 1) (qmk 1 10) (qmk 1 16) (qmk 1 1) (qmk 4 1) (qmk 1 4) (qmk 1 16)
    (qmk 2 1) (qmk 2 1)
    (q_le (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (qmk 1 1) (qmk 1 1) (qmk 10 1) (Z0 : QField) (qmk 1 1) (qmk 9 1) (qmk 1 16) (qmk 1 4)
    rfl (q_ne (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have hre := h.1.2.2.1.mpr (q_lt (by decide))
  exact ⟨hre, h.2.2.2.2.1, h.2.2.2.2.2.2.1⟩

end QFieldWitnesses

-- =========================================================================
-- THEOREM 21g: Concrete Integer/Rational Witnesses (0 Axioms via decide)
-- =========================================================================

theorem witness21a_dead_variance_and_loewner :
    -- (1) Dead-variance zero-error collapse (mu=10, var=0, w=2):
    --     Wanda/imatrix uncentered importance w^2*H = 4*100 = 400 > 0,
    --     SBDWR mean-absorption (b' = b + 20) achieves exact 0 < 400;
    ((2 : Int) * 2 * (10 * 10) = 400 ∧
     (0 : Int) < 400 ∧
     -- Non-zero variance constant folding: x in {8, 12} (p=1/2,1/2), mu=10, var=4:
     -- mse(0) = 104 = 4 + 100 vs mse(10) = 4 (26x distortion reduction!);
     (8 * 8 + 12 * 12) = 2 * 104 ∧
     (4 : Int) + 10 * 10 = 104 ∧
     (26 : Int) * 4 = 104) ∧
    -- (2) 2D Centered-Covariance Loewner dominance:
    --     H = [[104, 100], [100, 101]], mu = (10, 10), Sigma = [[4, 0], [0, 1]], e = (1, 1):
    --     quad(e, H) = 405, (e . mu)^2 = 400, quad(e, Sigma) = 5 = 405 - 400 (81x smaller!)
    ((104 : Int) + 2 * 100 + 101 = 405 ∧
     (10 + 10 : Int) * (10 + 10) = 400 ∧
     (405 : Int) - 400 = 5 ∧
     (81 : Int) * 5 = 405) := by
  decide

theorem witness21b_schur_collinear_and_sink_cv :
    -- (1) Exact collinearity zero-error collapse over FLAP:
    --     s_KK = 4, s_KS = 6, s_SS = 9 -> det = 4*9 - 6^2 = 0, v_cond = 9 - 36/4 = 0 < 9 = s_SS;
    --     Partial correlation: s_KK = 4, s_KS = 4, s_SS = 5 -> v_cond = 5 - 16/4 = 1 < 5 (5x drop);
    ((4 : Int) * 9 - 6 * 6 = 0 ∧
     (9 : Int) * 4 - 6 * 6 = 0 ∧
     (0 : Int) < 9 ∧
     (4 : Int) * 5 - 4 * 4 = 4 ∧
     (1 : Int) * 4 = 4 ∧ (1 : Int) < 5) ∧
    -- (2) Zero-bias sink projection (bias=False, w_S=2, s_S=1, mu_S=5 -> E_uncomp = 4*(1+25) = 104):
    --     Stable sink (mu_0=10, s_0=1 -> CV_0^2 = 1/100 < 1): E_sink = 4*(1 + 25/100) = 5 < 104 (20.8x drop);
    --     Noisy non-sink (mu_0=1, s_0=4 -> CV_0^2 = 4 > 1): E_sink = 4*(1 + 100) = 404 > 104 (+300 worse!)
    ((4 : Int) * (1 + 25) = 104 ∧
     (1 : Int) < 10 * 10 ∧
     (4 : Int) * (100 + 25 * 1) = 5 * 100 ∧
     (5 : Int) < 104 ∧
     (1 : Int) * 1 < 4 ∧
     (4 : Int) * (1 + 25 * 4) = 404 ∧
     (104 : Int) < 404) := by
  decide

theorem witness21c_horizon_crossover_and_sparse_specialist :
    -- (1) Deep-horizon bias-vs-variance crossover (v_mean=10, v_med=6, delta=1/2 -> delta^2 = 1/4):
    --     Crossover depth L* = (10 - 6)/(1/4) = 16 layers;
    --     L=1:  E_med(1) = 25/4 < 40/4 = E_mean(1) (median wins single-layer!);
    --     L=16: E_med(16) = 16*6 + 256/4 = 160 = E_mean(16) (exact crossover!);
    --     L=52: E_med(52) = 312 + 676 = 988 > 520 = E_mean(52) (Muse-Glimmer 52-layer explosion!);
    --     L=64: E_med(64) = 384 + 1024 = 1408 > 640 = E_mean(64) (2.2x explosion!);
    (((10 : Int) - 6) * 4 = 16 ∧
     (6 : Int) * 4 + 1 < 10 * 4 ∧
     (16 : Int) * 6 * 4 + 16 * 16 = 16 * 10 * 4 ∧
     (52 : Int) * 6 * 4 + 52 * 52 = 988 * 4 ∧
     (520 : Int) < 988 ∧
     (64 : Int) * 6 * 4 + 64 * 64 = 1408 * 4 ∧
     (640 : Int) < 1408) ∧
    -- (2) Sparse specialist catastrophe (p = 1/100, a = 10 -> mu = 1/10, v = 99/100, a^2 = 100):
    --     Amplification ratio a^2 / v = 10000 / 99 > 100 = 1/p;
    --     Exact global L2 gap mse(0) - mse(mu) = 100/100 - 99/100 = 1/100 = (p*a)^2
    ((1 : Int) * 99 * 100 = 99 * 100 ∧
     (100 : Int) * 99 < 10000 ∧
     (100 : Int) - 99 = 1) := by
  decide

theorem witness21d_minimax_domain_and_kurtosis_blowup :
    -- (1) Multi-domain underestimation: pi_code = 1/50 (v_code = 25), pi_chat = 49/50 (v_chat = 0):
    --     v_pool = 25/50 = 1/2 <= tau = 1 (global gate passes!), while v_code = 25 = 50 * v_pool;
    ((25 : Int) * 2 = 50 ∧
     (1 : Int) < 2 ∧
     (50 : Int) * 1 = 2 * 25) ∧
    -- (2) Exact fourth-moment kurtosis blowup on sparse specialist:
    --     p = 1/100:  1 - 3p + 3p^2 = 9703/10000, p*(1-p) = 99/10000,
    --                 kappa = 9703 / 99 = 98 + 1/99 > 98 (and > 32 * 3 Gaussian!),
    --                 and 9703 + 3*99 = 10000 = 1 / (p*(1-p)) scaled by 99;
    --     p = 1/1000: 1 - 3p + 3p^2 = 997003/1000000, p*(1-p) = 999/1000000,
    --                 kappa = 997003 / 999 = 998 + 1/999 > 998!
    ((10000 : Int) - 3 * 100 + 3 = 9703 ∧
     (9703 : Int) + 3 * 99 = 10000 ∧
     (98 : Int) * 99 + 1 = 9703 ∧
     (98 : Int) * 99 < 9703 ∧
     (32 : Int) * 3 * 99 < 9703 ∧
     (1000000 : Int) - 3 * 1000 + 3 = 997003 ∧
     (997003 : Int) + 3 * 999 = 1000000 ∧
     (998 : Int) * 999 + 1 = 997003 ∧
     (998 : Int) * 999 < 997003) := by
  decide

theorem witness21e_bit_reallocation_and_allocation_inversion :
    -- (1) Joint SBDWR pruning + bit reallocation (w_S=w_K=1, v_S=1/10, r_S=1/16, v_K=4, r_old=1/4, r_new=1/16):
    --     Bitrate conserved: 0 + (2 + 2) = 2 + 2 = 4 bits;
    --     D_base = 161/160 vs D_sbdwr = 56/160 -> exact drop 105/160 > 0 (2.875x lower distortion!);
    ((0 : Int) + (2 + 2) = 2 + 2 ∧
     (1 : Int) + 4 * 40 = 161 ∧
     (16 : Int) + 4 * 10 = 56 ∧
     (161 : Int) - 56 = 105 ∧
     (56 : Int) < 161) ∧
    -- (2) Centered vs. uncentered bit-allocation inversion (w1=w2=1, r_hi=1/16, r_lo=1/4):
    --     ch1: mu1=10, v1=1 -> H1 = 101; ch2: mu2=0, v2=9 -> H2 = 9 (H2 < H1 yet v1 < v2!);
    --     Wanda/imatrix centered distortion: 1*(1/16) + 9*(4/16) = 37/16;
    --     Nagi-SBDWR centered distortion:    1*(4/16) + 9*(1/16) = 13/16;
    --     Exact wasted distortion: (37 - 13)/16 = 24/16 = (9 - 1)*(4 - 1)/16 > 0!
    ((10 : Int) * 10 + 1 = 101 ∧
     (0 : Int) * 0 + 9 = 9 ∧
     (9 : Int) < 101 ∧ (1 : Int) < 9 ∧
     (1 : Int) * 1 + 9 * 4 = 37 ∧
     (1 : Int) * 4 + 9 * 1 = 13 ∧
     (37 : Int) - 13 = (9 - 1) * (4 - 1) ∧
     (13 : Int) < 37) := by
  decide

-- =========================================================================
-- MANDATORY AXIOM AUDIT
--   T21a–T21e: ZERO axioms (pure constructive Lean 4 core)
--   T21f:      at most [propext, Quot.sound] (0 Classical.choice)
--   T21g:      ZERO axioms (by decide)
-- =========================================================================

#print axioms theorem21a_variance_absorption_and_loewner_dominance
#print axioms theorem21b_conditional_schur_variance_and_biasfree_sink_projection
#print axioms theorem21c_mean_vs_median_horizon_compounding_and_sparse_catastrophe
#print axioms theorem21d_minimax_domain_variance_and_kurtosis_tail_guard
#print axioms theorem21e_sbdwr_bit_reallocation_and_centered_allocation_dominance
#print axioms theorem21f_qfield_nonvacuity
#print axioms witness21a_qfield
#print axioms witness21b_qfield
#print axioms witness21c_qfield
#print axioms witness21d_qfield
#print axioms witness21e_qfield
#print axioms witness21a_dead_variance_and_loewner
#print axioms witness21b_schur_collinear_and_sink_cv
#print axioms witness21c_horizon_crossover_and_sparse_specialist
#print axioms witness21d_minimax_domain_and_kurtosis_blowup
#print axioms witness21e_bit_reallocation_and_allocation_inversion

end Pillar21
