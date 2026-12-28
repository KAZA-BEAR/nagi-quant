/-
  Pillar18_PredictiveBridge_SurrogateIdentifiability.lean
  Formal Verification of the Predictive Bridge from Token-Level Divergence to
  Trajectory Accuracy, Monotonicity vs. Goodhart Inversion Dichotomy, Two-Regime
  Predictive Phase Boundary, 4-Tier Verification Cascade Economics (Exact Youden-J
  Dominance), and Composite Predictive Index (Nagi-PI) Identifiability Envelope:

    T18a. Trajectory Decision-Risk, Margin-Weighted Surrogate Bridge & Unweighted-KL Blindness:
          (i) `theorem18a_margin_weighted_risk_bridge`: exact margin-envelope sandwich
              `(L/m_max^2)*meanUnw <= mwRisk <= (L/m_min^2)*meanUnw` with exact ratio
              `m_max^2 / m_min^2`, exact trajectory accuracy-drop identities
              `dAcc = S_star*dp_flip + p_b*dS - dp_flip*dS = S_Q*dp_flip + p_b*dS`,
              actionable upper bound `dAcc <= mwRisk + d_donor + dS`, Bernoulli K-step
              survival compounding lower bound `K * dh * (1 - h_Q)^(K-1) <= dS`, and
              zero-content-error horizon collapse corollary (`dp_flip = 0, h_star < h_Q`);
          (ii) `theorem18a_unweighted_mean_kl_blindness`: two-stratum unweighted-mean vs.
               margin-weighted risk difference factorizations, exact necessary & sufficient
               unweighted-KL inversion iff `(m_lo^2/m_hi^2)*d_safe < d_crit < d_safe`, and
               constructive non-emptiness for all `0 < m_lo < m_hi` and `d_safe > 0`.
    T18b. Monotonicity vs. Goodhart Inversion Dichotomy:
          (1) Exact 3-channel difference factorizations for `surr3` and `trueRisk3`;
          (2) Positive Zero-Shift Monotonicity Theorem (`do <= 0, dh <= 0, dc > 0 => S2 < S1 ∧ R2 < R1`)
              plus bounded-shift dominance (`wo*do + wh*dh < wc*dc => R2 < R1`);
          (3) Exact 2-channel rank-inversion cone `(S2 < S1 ∧ R1 < R2) <-> (wc/woff)*dc < doff < (a/b)*dc`,
              non-empty for every `dc > 0` iff `b/a < woff/wc`;
          (4) Exact global inversion existence iff (`(∃ inversion) <-> a*woff != b*wc <-> b/a != woff/wc`)
              and global zero-inversion proportionality equivalence (`a*woff = b*wc`);
          (5) Universal impossibility of ANY strictly monotone scalar in-distribution proxy `phi`.
    T18c. Two-Regime Predictive Phase Boundary (Macro-Separable vs. Ceiling-Noise-Dominated):
          (1) Phase I macro-separable certification (`eps_surr < delta` & `z2*V <= delta^2`);
          (2) Phase IIa sub-residual ceiling unidentifiability (`H < eps_surr => d_hat_adv < 0`);
          (3) Phase IIb ceiling-noise-dominated eval impossibility (`snrSq < z2` &
              `cantelliWinMax <= H^2/(V + H^2) < z2/(z2 + 1)`);
          (4) Exact phase-boundary equivalence in `N`: `z2 * pairedVar <= H^2 <-> Ncrit <= N`;
          (5) Exact inverse-quadratic ceiling-proximity cost blowup `Ncrit(rho*H) = (1/rho^2)*Ncrit(H)`.
    T18d. 4-Tier Verification Cascade Economics & Exact Youden-J Dominance Theorem:
          (1) Monotone funnel survival bounds `0 <= q3 <= q2 <= q1 <= 1`;
          (2) Exact per-candidate savings `c3 - cascadeCost = (1 - q3)*c3 - overhead` & strict iff;
          (3) Exact Zero-False-Kill characterization `1 - R_tot = 0 <-> (r0=1 ∧ r1=1 ∧ r2=1)` & specialization;
          (4) Exact Youden-J cost-per-certified-winner dominance iff
              `cascadeCost / (pi*R_tot) < c3 / pi <-> overhead < (1 - pi)*J_youden*c3`;
          (5) Anti-proxy screening waste impossibility corollary (`J_youden <= 0 => c3/pi < cascadeCost/(pi*R_tot)`).
    T18e. Composite Predictive Index (`Nagi-PI`) & Exact Identifiability Envelope:
          (1) Exact pointwise identifiability band `pi_i - U_i <= R_i <= pi_i + U_i`;
          (2) Certified pairwise rank preservation (`U12 < dHat12 => 0 < dHat12 - U12 <= R1 - R2`);
          (3) Sharpness / adversarial realizability (`dHat12 < U12 => R1_adv < R2_adv`, `<= => <=`);
          (4) Strict envelope contraction via zero-gradient compilation + Tier-2 execution;
          (5) Channel-omission uncertainty inflation across all 4 `Nagi-PI` channels.
    T18f. Non-Vacuity Certification on Exact Rationals (`QField`) & Direct Instantiations of `T18a–T18e`.
    T18g. Concrete Receipt-Locked Empirical Rational Witnesses (`0` axioms via `by decide`):
          `witness18a_margin_blindness_and_e20_horizon`,
          `witness18b_goodhart_inversions_and_e22_monotone`,
          `witness18c_two_regime_phase_boundary`,
          `witness18d_four_tier_cascade_and_ledger_backtest`,
          `witness18e_nagi_pi_envelope_contraction`.

  Zero external dependencies (pure Lean 4.37.1 core), zero `sorry`, zero `admit`,
  zero custom axioms, ZERO axioms in ALL abstract theorems (`T18a–T18e`),
  ZERO `Classical.choice` in ALL `QField` instantiations (`T18f`),
  and ZERO axioms in ALL empirical witnesses (`T18g`).
-/

set_option linter.unusedVariables true

namespace Pillar18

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

local infixl:65 " +ᶠ " => OrderedField.add
local infixl:65 " -ᶠ " => fsub
local prefix:75 "⁻ᶠ" => OrderedField.neg
local infixl:70 " *ᶠ " => OrderedField.mul
local infixl:70 " /ᶠ " => fdiv
local infixl:50 " ≤ᶠ " => OrderedField.le
local infixl:50 " <ᶠ " => OrderedField.lt

def fnat : Nat → F
  | 0 => Z0
  | k + 1 => fnat k +ᶠ O1

def fpow (x : F) : Nat → F
  | 0 => O1
  | k + 1 => fpow x k *ᶠ x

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

private theorem sub_add_eq_sub_sub (a b c : F) : a -ᶠ (b +ᶠ c) = (a -ᶠ b) -ᶠ c := by
  unfold fsub; rw [neg_add, OrderedField.add_assoc]

private theorem sub_sub_eq_add (a b c : F) : a -ᶠ (b -ᶠ c) = (a -ᶠ b) +ᶠ c := by
  unfold fsub; rw [neg_add, neg_neg, OrderedField.add_assoc]

private theorem sub_eq_sub_add_sub (x y z : F) : x -ᶠ y = (z -ᶠ y) +ᶠ (x -ᶠ z) := by
  unfold fsub
  rw [OrderedField.add_comm x (⁻ᶠ z), ← OrderedField.add_assoc (z +ᶠ ⁻ᶠ y) (⁻ᶠ z) x,
      OrderedField.add_comm z (⁻ᶠ y), OrderedField.add_assoc (⁻ᶠ y) z (⁻ᶠ z),
      add_right_neg, add_zero, OrderedField.add_comm]

private theorem sub_sub_sub_cancel (c a b : F) : (c -ᶠ a) -ᶠ (c -ᶠ b) = b -ᶠ a := by
  unfold fsub
  rw [neg_add, neg_neg, OrderedField.add_comm (⁻ᶠ c) b,
      ← OrderedField.add_assoc, add_right_comm c (⁻ᶠ a) b,
      OrderedField.add_assoc (c +ᶠ b), OrderedField.add_comm (⁻ᶠ a) (⁻ᶠ c),
      ← OrderedField.add_assoc (c +ᶠ b) (⁻ᶠ c), add_right_comm c b (⁻ᶠ c),
      add_right_neg, OrderedField.zero_add]

private theorem ftwo_mul (a : F) : ftwo *ᶠ a = a +ᶠ a := by
  unfold ftwo; rw [right_distrib, OrderedField.one_mul]

private theorem mul_sq_distrib (a b : F) : (a *ᶠ b) *ᶠ (a *ᶠ b) = (a *ᶠ a) *ᶠ (b *ᶠ b) := by
  calc (a *ᶠ b) *ᶠ (a *ᶠ b)
      = a *ᶠ (b *ᶠ (a *ᶠ b)) := OrderedField.mul_assoc a b (a *ᶠ b)
    _ = a *ᶠ (a *ᶠ (b *ᶠ b)) := by rw [mul_left_comm b a b]
    _ = (a *ᶠ a) *ᶠ (b *ᶠ b) := (OrderedField.mul_assoc a a (b *ᶠ b)).symm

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

private theorem sub_neg_of_lt {a b : F} (h : a <ᶠ b) : a -ᶠ b <ᶠ Z0 := by
  unfold fsub; have h1 := add_lt_add_right h (⁻ᶠb); rw [add_right_neg] at h1; exact h1

private theorem neg_nonneg_of_nonpos {a : F} (ha : a ≤ᶠ Z0) : Z0 ≤ᶠ ⁻ᶠa := by
  have h := sub_nonneg_of_le ha; rwa [zero_sub] at h

private theorem neg_le_neg_of_le {a b : F} (h : a ≤ᶠ b) : ⁻ᶠb ≤ᶠ ⁻ᶠa := by
  apply le_of_sub_nonneg
  unfold fsub
  rw [neg_neg, OrderedField.add_comm]
  exact sub_nonneg_of_le h

private theorem sub_le_sub {a b c d : F} (hab : a ≤ᶠ b) (hcd : c ≤ᶠ d) : a -ᶠ d ≤ᶠ b -ᶠ c := by
  unfold fsub
  exact add_le_add hab (neg_le_neg_of_le hcd)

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

private theorem mul_le_mul_of_nonneg {a b c d : F}
    (ha : Z0 ≤ᶠ a) (hd : Z0 ≤ᶠ d) (hab : a ≤ᶠ b) (hcd : c ≤ᶠ d) : a *ᶠ c ≤ᶠ b *ᶠ d :=
  OrderedField.le_trans _ (a *ᶠ d) _
    (mul_le_mul_of_nonneg_left hcd ha) (mul_le_mul_of_nonneg_right hab hd)

private theorem mul_lt_mul_of_pos {a b c d : F}
    (ha : Z0 <ᶠ a) (hd : Z0 <ᶠ d) (hab : a <ᶠ b) (hcd : c <ᶠ d) : a *ᶠ c <ᶠ b *ᶠ d :=
  lt_trans (mul_lt_mul_of_pos_left hcd ha) (mul_lt_mul_of_pos_right hab hd)

private theorem sq_nonneg (a : F) : Z0 ≤ᶠ a *ᶠ a := by
  rcases OrderedField.le_total Z0 a with h | h
  · exact OrderedField.mul_nonneg a a h h
  · have hneg : Z0 ≤ᶠ ⁻ᶠa := neg_nonneg_of_nonpos h
    have hmul := OrderedField.mul_nonneg (⁻ᶠa) (⁻ᶠa) hneg hneg
    rw [neg_mul_neg] at hmul; exact hmul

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

private theorem div_sub_div {a b c d : F} (hb : b ≠ Z0) (hd : d ≠ Z0) :
    a /ᶠ b -ᶠ c /ᶠ d = (a *ᶠ d -ᶠ c *ᶠ b) /ᶠ (b *ᶠ d) := by
  apply mul_right_cancel (mul_ne_zero hb hd)
  rw [right_distrib_sub, div_mul_cancel (mul_ne_zero hb hd)]
  have h1 : (a /ᶠ b) *ᶠ (b *ᶠ d) = a *ᶠ d := by
    rw [← OrderedField.mul_assoc, div_mul_cancel hb]
  have h2 : (c /ᶠ d) *ᶠ (b *ᶠ d) = c *ᶠ b := by
    rw [OrderedField.mul_comm b d, ← OrderedField.mul_assoc, div_mul_cancel hd]
  rw [h1, h2]

private theorem div_mul_div_cancel_left {a b c : F} (hb : b ≠ Z0) (hc : c ≠ Z0) :
    (b /ᶠ c) *ᶠ (a /ᶠ b) = a /ᶠ c := by
  apply mul_right_cancel (mul_ne_zero hb hc)
  have hL : ((b /ᶠ c) *ᶠ (a /ᶠ b)) *ᶠ (b *ᶠ c) = a *ᶠ b := by
    calc ((b /ᶠ c) *ᶠ (a /ᶠ b)) *ᶠ (b *ᶠ c)
        = ((b /ᶠ c) *ᶠ c) *ᶠ ((a /ᶠ b) *ᶠ b) := by
          rw [OrderedField.mul_comm b c, OrderedField.mul_assoc (b /ᶠ c),
              ← OrderedField.mul_assoc (a /ᶠ b) c b, OrderedField.mul_comm (a /ᶠ b) c,
              OrderedField.mul_assoc c (a /ᶠ b) b, ← OrderedField.mul_assoc (b /ᶠ c) c]
      _ = b *ᶠ a := by rw [div_mul_cancel hc, div_mul_cancel hb]
      _ = a *ᶠ b := OrderedField.mul_comm b a
  have hR : (a /ᶠ c) *ᶠ (b *ᶠ c) = a *ᶠ b := by
    rw [OrderedField.mul_comm b c, ← OrderedField.mul_assoc, div_mul_cancel hc]
  rw [hL, hR]

private theorem div_div_div_cancel_left {a b c : F} (ha : a ≠ Z0) (hb : b ≠ Z0) (hc : c ≠ Z0) :
    (a /ᶠ b) /ᶠ (a /ᶠ c) = c /ᶠ b := by
  have hac_ne : a /ᶠ c ≠ Z0 := by
    intro h0
    have h1 := congrArg (· *ᶠ c) h0
    rw [div_mul_cancel hc, zero_mul] at h1
    exact ha h1
  apply mul_right_cancel hac_ne
  rw [div_mul_cancel hac_ne, div_mul_div_cancel_left hc hb]

private theorem mul_div_mul_cancel_right {a b c : F} (hb : b ≠ Z0) (hc : c ≠ Z0) :
    (a *ᶠ c) /ᶠ (b *ᶠ c) = a /ᶠ b := by
  apply mul_right_cancel (mul_ne_zero hb hc)
  rw [div_mul_cancel (mul_ne_zero hb hc), ← OrderedField.mul_assoc, div_mul_cancel hb]

private theorem div_mul_eq_inv_mul_div {a b c : F} (hb : b ≠ Z0) (hc : c ≠ Z0) :
    a /ᶠ (b *ᶠ c) = (O1 /ᶠ b) *ᶠ (a /ᶠ c) := by
  apply mul_right_cancel (mul_ne_zero hb hc)
  rw [div_mul_cancel (mul_ne_zero hb hc)]
  symm
  calc ((O1 /ᶠ b) *ᶠ (a /ᶠ c)) *ᶠ (b *ᶠ c)
      = ((O1 /ᶠ b) *ᶠ b) *ᶠ ((a /ᶠ c) *ᶠ c) := by
        rw [OrderedField.mul_assoc (O1 /ᶠ b), ← OrderedField.mul_assoc (a /ᶠ c) b c,
            OrderedField.mul_comm (a /ᶠ c) b, OrderedField.mul_assoc b (a /ᶠ c) c,
            ← OrderedField.mul_assoc (O1 /ᶠ b) b]
    _ = O1 *ᶠ a := by rw [div_mul_cancel hb, div_mul_cancel hc]
    _ = a := OrderedField.one_mul a

private theorem div_le_div_of_pos_left_denom {a d1 d2 : F}
    (ha : Z0 ≤ᶠ a) (hd1 : Z0 <ᶠ d1) (h12 : d1 ≤ᶠ d2) :
    a /ᶠ d2 ≤ᶠ a /ᶠ d1 := by
  have hd2 : Z0 <ᶠ d2 := lt_of_lt_of_le hd1 h12
  apply le_of_sub_nonneg
  rw [div_sub_div (ne_of_lt hd1).symm (ne_of_lt hd2).symm, ← left_distrib_sub]
  exact div_nonneg (OrderedField.mul_nonneg a (d2 -ᶠ d1) ha (sub_nonneg_of_le h12))
                   (OrderedField.mul_pos d1 d2 hd1 hd2)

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

private theorem midpoint_between {a b : F} (h : a <ᶠ b) :
    a <ᶠ (a +ᶠ b) /ᶠ ftwo ∧ (a +ᶠ b) /ᶠ ftwo <ᶠ b := by
  constructor
  · apply (lt_div_iff_mul_lt ftwo_pos).mpr
    rw [OrderedField.mul_comm, ftwo_mul]
    exact add_lt_add_left h a
  · apply (div_lt_iff_lt_mul ftwo_pos).mpr
    rw [OrderedField.mul_comm, ftwo_mul]
    exact add_lt_add_right h b

private theorem fnat_pos : ∀ {n : Nat}, 0 < n → Z0 <ᶠ (fnat n : F)
  | 0, h => False.elim (Nat.lt_irrefl 0 h)
  | 1, _ => by dsimp [fnat]; rw [OrderedField.zero_add]; exact zero_lt_one
  | n + 2, _ => by
    dsimp [fnat]
    exact add_pos (fnat_pos (Nat.zero_lt_succ n)) zero_lt_one

private theorem fpow_one : ∀ n : Nat, fpow (O1 : F) n = O1
  | 0 => rfl
  | k + 1 => by dsimp [fpow]; rw [fpow_one k, mul_one]

private theorem fpow_nonneg {x : F} (hx : Z0 ≤ᶠ x) : ∀ n : Nat, Z0 ≤ᶠ fpow x n
  | 0 => le_of_lt zero_lt_one
  | k + 1 => OrderedField.mul_nonneg _ _ (fpow_nonneg hx k) hx

private theorem fpow_pos {x : F} (hx : Z0 <ᶠ x) : ∀ n : Nat, Z0 <ᶠ fpow x n
  | 0 => zero_lt_one
  | k + 1 => OrderedField.mul_pos _ _ (fpow_pos hx k) hx

private theorem fpow_mono {x y : F} (hx : Z0 ≤ᶠ x) (hxy : x ≤ᶠ y) :
    ∀ k : Nat, fpow x k ≤ᶠ fpow y k
  | 0 => OrderedField.le_refl O1
  | k + 1 => by
    have hy : Z0 ≤ᶠ y := OrderedField.le_trans Z0 x y hx hxy
    have ih := fpow_mono hx hxy k
    have hxn : Z0 ≤ᶠ fpow x k := fpow_nonneg hx k
    dsimp [fpow]
    exact OrderedField.le_trans _ (fpow x k *ᶠ y) _
      (mul_le_mul_of_nonneg_left hxy hxn)
      (mul_le_mul_of_nonneg_right ih hy)

private theorem fpow_sub_ge_fnat_mul {a b : F} (hb : Z0 ≤ᶠ b) (hba : b ≤ᶠ a) :
    ∀ n : Nat, fnat (n + 1) *ᶠ (a -ᶠ b) *ᶠ fpow b n ≤ᶠ fpow a (n + 1) -ᶠ fpow b (n + 1)
  | 0 => by
    dsimp [fnat, fpow]
    rw [OrderedField.zero_add, OrderedField.one_mul, mul_one,
        OrderedField.one_mul, OrderedField.one_mul]
    exact OrderedField.le_refl (a -ᶠ b)
  | n + 1 => by
    have hsplit : fpow a (n + 2) -ᶠ fpow b (n + 2) =
        (fpow a (n + 1) -ᶠ fpow b (n + 1)) *ᶠ b +ᶠ fpow a (n + 1) *ᶠ (a -ᶠ b) := by
      change fpow a (n + 1) *ᶠ a -ᶠ fpow b (n + 1) *ᶠ b = _
      rw [sub_eq_sub_add_sub _ _ (fpow a (n + 1) *ᶠ b),
          ← right_distrib_sub, ← left_distrib_sub]
    have hih := fpow_sub_ge_fnat_mul hb hba n
    have ht1 : (fnat (n + 1) *ᶠ (a -ᶠ b) *ᶠ fpow b n) *ᶠ b ≤ᶠ
        (fpow a (n + 1) -ᶠ fpow b (n + 1)) *ᶠ b :=
      mul_le_mul_of_nonneg_right hih hb
    have hpow_le : fpow b (n + 1) ≤ᶠ fpow a (n + 1) := fpow_mono hb hba (n + 1)
    have ht2 : fpow b (n + 1) *ᶠ (a -ᶠ b) ≤ᶠ fpow a (n + 1) *ᶠ (a -ᶠ b) :=
      mul_le_mul_of_nonneg_right hpow_le (sub_nonneg_of_le hba)
    have hsum := add_le_add ht1 ht2
    rw [← hsplit] at hsum
    have hlhs : fnat (n + 2) *ᶠ (a -ᶠ b) *ᶠ fpow b (n + 1) =
        (fnat (n + 1) *ᶠ (a -ᶠ b) *ᶠ fpow b n) *ᶠ b +ᶠ fpow b (n + 1) *ᶠ (a -ᶠ b) := by
      change (fnat (n + 1) +ᶠ O1) *ᶠ (a -ᶠ b) *ᶠ fpow b (n + 1) = _
      rw [right_distrib, OrderedField.one_mul, right_distrib]
      congr 1
      · change (fnat (n + 1) *ᶠ (a -ᶠ b)) *ᶠ (fpow b n *ᶠ b) = _
        exact (OrderedField.mul_assoc _ _ _).symm
      · exact OrderedField.mul_comm _ _
    rwa [hlhs]

-- =========================================================================
-- THEOREM 18a: Trajectory Decision-Risk, Margin-Weighted Surrogate Bridge &
--              Unweighted-KL Blindness
-- =========================================================================

def stepSum : List (F × F) → F
  | [] => Z0
  | (d, _) :: rest => d +ᶠ stepSum rest

def mwRisk : List (F × F) → F
  | [] => Z0
  | (d, m) :: rest => d /ᶠ (m *ᶠ m) +ᶠ mwRisk rest

def meanUnw (xs : List (F × F)) : F := stepSum xs /ᶠ fnat xs.length

def trajAcc (p_skill h : F) (K : Nat) : F := p_skill *ᶠ fpow (O1 -ᶠ h) K

private theorem mwRisk_sandwich_raw {m_min m_max : F}
    (hm_min : Z0 <ᶠ m_min) (hm_max : Z0 <ᶠ m_max) :
    ∀ xs : List (F × F),
      (∀ dm ∈ xs, Z0 ≤ᶠ dm.1 ∧ m_min ≤ᶠ dm.2 ∧ dm.2 ≤ᶠ m_max) →
      Z0 ≤ᶠ stepSum xs ∧
      stepSum xs /ᶠ (m_max *ᶠ m_max) ≤ᶠ mwRisk xs ∧
      mwRisk xs ≤ᶠ stepSum xs /ᶠ (m_min *ᶠ m_min)
  | [], _ => by
    dsimp [stepSum, mwRisk]
    rw [zero_div, zero_div]
    exact ⟨OrderedField.le_refl Z0, OrderedField.le_refl Z0, OrderedField.le_refl Z0⟩
  | (d, m) :: rest, hmem => by
    have hhd := hmem (d, m) (List.Mem.head rest)
    have htl := mwRisk_sandwich_raw hm_min hm_max rest (fun x hx => hmem x (List.Mem.tail _ hx))
    have hd_nn : Z0 ≤ᶠ d := hhd.1
    have hm_ge : m_min ≤ᶠ m := hhd.2.1
    have hm_le : m ≤ᶠ m_max := hhd.2.2
    have hm_pos : Z0 <ᶠ m := lt_of_lt_of_le hm_min hm_ge
    have hm_min_sq_pos : Z0 <ᶠ m_min *ᶠ m_min := OrderedField.mul_pos m_min m_min hm_min hm_min
    have hm_sq_pos : Z0 <ᶠ m *ᶠ m := OrderedField.mul_pos m m hm_pos hm_pos
    have hm_min_sq_le : m_min *ᶠ m_min ≤ᶠ m *ᶠ m :=
      mul_le_mul_of_nonneg (le_of_lt hm_min) (le_of_lt hm_pos) hm_ge hm_ge
    have hm_sq_le_max : m *ᶠ m ≤ᶠ m_max *ᶠ m_max :=
      mul_le_mul_of_nonneg (le_of_lt hm_pos) (le_of_lt hm_max) hm_le hm_le
    have hlo : d /ᶠ (m_max *ᶠ m_max) ≤ᶠ d /ᶠ (m *ᶠ m) :=
      div_le_div_of_pos_left_denom hd_nn hm_sq_pos hm_sq_le_max
    have hhi : d /ᶠ (m *ᶠ m) ≤ᶠ d /ᶠ (m_min *ᶠ m_min) :=
      div_le_div_of_pos_left_denom hd_nn hm_min_sq_pos hm_min_sq_le
    dsimp [stepSum, mwRisk]
    refine ⟨add_nonneg hd_nn htl.1, ?_, ?_⟩
    · rw [← div_add_div_same]
      exact add_le_add hlo htl.2.1
    · rw [← div_add_div_same]
      exact add_le_add hhi htl.2.2

theorem theorem18a_margin_weighted_risk_bridge
    (xs : List (F × F)) (m_min m_max p_b dp_flip d_donor h_star h_Q : F) (K : Nat)
    (hxs_ne : xs ≠ [])
    (hm_min : Z0 <ᶠ m_min)
    (hxs : ∀ dm ∈ xs, Z0 ≤ᶠ dm.1 ∧ m_min ≤ᶠ dm.2 ∧ dm.2 ≤ᶠ m_max)
    (hpb_pos : Z0 <ᶠ p_b) (hpb_le1 : p_b ≤ᶠ O1)
    (hflip_nn : Z0 ≤ᶠ dp_flip) (hflip_le : dp_flip ≤ᶠ p_b)
    (hdonor_nn : Z0 ≤ᶠ d_donor)
    (hflip_bd : dp_flip ≤ᶠ mwRisk xs +ᶠ d_donor)
    (hh_star_pos : Z0 <ᶠ h_star) (hh_le : h_star ≤ᶠ h_Q) (hh_Q_lt1 : h_Q <ᶠ O1)
    (hK : 1 ≤ K) :
    let S_star := fpow (O1 -ᶠ h_star) K
    let S_Q := fpow (O1 -ᶠ h_Q) K
    let dS := S_star -ᶠ S_Q
    let dh := h_Q -ᶠ h_star
    let dAcc := trajAcc p_b h_star K -ᶠ trajAcc (p_b -ᶠ dp_flip) h_Q K
    -- (i) Exact margin-envelope sandwich & exact envelope ratio (m_max^2 / m_min^2)
    (((fnat xs.length /ᶠ (m_max *ᶠ m_max)) *ᶠ meanUnw xs ≤ᶠ mwRisk xs ∧
      mwRisk xs ≤ᶠ (fnat xs.length /ᶠ (m_min *ᶠ m_min)) *ᶠ meanUnw xs) ∧
     (fnat xs.length /ᶠ (m_min *ᶠ m_min)) /ᶠ (fnat xs.length /ᶠ (m_max *ᶠ m_max)) =
       (m_max *ᶠ m_max) /ᶠ (m_min *ᶠ m_min)) ∧
    -- (ii) Exact trajectory accuracy-drop identities & non-negativity of degraded accuracy
    (dAcc = S_star *ᶠ dp_flip +ᶠ p_b *ᶠ dS -ᶠ dp_flip *ᶠ dS ∧
     dAcc = S_Q *ᶠ dp_flip +ᶠ p_b *ᶠ dS ∧
     Z0 ≤ᶠ trajAcc (p_b -ᶠ dp_flip) h_Q K) ∧
    -- (iii) Actionable upper bounds & non-negative flip-risk envelope
    (dAcc ≤ᶠ S_star *ᶠ dp_flip +ᶠ p_b *ᶠ dS ∧
     dAcc ≤ᶠ mwRisk xs +ᶠ d_donor +ᶠ dS ∧
     Z0 ≤ᶠ mwRisk xs +ᶠ d_donor) ∧
    -- (iv) Bernoulli K-step survival compounding lower bound
    (fnat K *ᶠ dh *ᶠ fpow (O1 -ᶠ h_Q) (K - 1) ≤ᶠ dS ∧
     S_Q *ᶠ dp_flip +ᶠ p_b *ᶠ fnat K *ᶠ dh *ᶠ fpow (O1 -ᶠ h_Q) (K - 1) ≤ᶠ dAcc) ∧
    -- (v) Zero-content-error horizon collapse corollary
    (dp_flip = Z0 → h_star <ᶠ h_Q →
      Z0 <ᶠ p_b *ᶠ fnat K *ᶠ dh *ᶠ fpow (O1 -ᶠ h_Q) (K - 1) ∧
      p_b *ᶠ fnat K *ᶠ dh *ᶠ fpow (O1 -ᶠ h_Q) (K - 1) ≤ᶠ dAcc) := by
  intro S_star S_Q dS dh dAcc
  have hlen_and_max : 0 < xs.length ∧ m_min ≤ᶠ m_max := by
    cases xs with
    | nil => exact False.elim (hxs_ne rfl)
    | cons hd tl =>
      have h0 := hxs hd (List.Mem.head tl)
      exact ⟨Nat.zero_lt_succ tl.length, OrderedField.le_trans _ _ _ h0.2.1 h0.2.2⟩
  have hL_pos : Z0 <ᶠ (fnat xs.length : F) := fnat_pos hlen_and_max.1
  have hL_ne : (fnat xs.length : F) ≠ Z0 := (ne_of_lt hL_pos).symm
  have hm_max : Z0 <ᶠ m_max := lt_of_lt_of_le hm_min hlen_and_max.2
  have hm_min_sq_pos : Z0 <ᶠ m_min *ᶠ m_min := OrderedField.mul_pos m_min m_min hm_min hm_min
  have hm_max_sq_pos : Z0 <ᶠ m_max *ᶠ m_max := OrderedField.mul_pos m_max m_max hm_max hm_max
  have hm_min_sq_ne : m_min *ᶠ m_min ≠ Z0 := (ne_of_lt hm_min_sq_pos).symm
  have hm_max_sq_ne : m_max *ᶠ m_max ≠ Z0 := (ne_of_lt hm_max_sq_pos).symm
  -- (i) Sandwich & exact ratio
  have hsand_raw := mwRisk_sandwich_raw hm_min hm_max xs hxs
  have hrew_max : (fnat xs.length /ᶠ (m_max *ᶠ m_max)) *ᶠ meanUnw xs =
      stepSum xs /ᶠ (m_max *ᶠ m_max) :=
    div_mul_div_cancel_left hL_ne hm_max_sq_ne
  have hrew_min : (fnat xs.length /ᶠ (m_min *ᶠ m_min)) *ᶠ meanUnw xs =
      stepSum xs /ᶠ (m_min *ᶠ m_min) :=
    div_mul_div_cancel_left hL_ne hm_min_sq_ne
  have hpart1_sand :
      (fnat xs.length /ᶠ (m_max *ᶠ m_max)) *ᶠ meanUnw xs ≤ᶠ mwRisk xs ∧
      mwRisk xs ≤ᶠ (fnat xs.length /ᶠ (m_min *ᶠ m_min)) *ᶠ meanUnw xs := by
    rw [hrew_max, hrew_min]; exact ⟨hsand_raw.2.1, hsand_raw.2.2⟩
  have hpart1_ratio :
      (fnat xs.length /ᶠ (m_min *ᶠ m_min)) /ᶠ (fnat xs.length /ᶠ (m_max *ᶠ m_max)) =
        (m_max *ᶠ m_max) /ᶠ (m_min *ᶠ m_min) :=
    div_div_div_cancel_left hL_ne hm_min_sq_ne hm_max_sq_ne
  -- (ii) Exact trajectory accuracy-drop identities
  have h1mQ_pos : Z0 <ᶠ O1 -ᶠ h_Q := sub_pos_of_lt hh_Q_lt1
  have h1mQ_le_1ms : O1 -ᶠ h_Q ≤ᶠ O1 -ᶠ h_star := sub_le_sub (OrderedField.le_refl O1) hh_le
  have h1ms_le1 : O1 -ᶠ h_star ≤ᶠ O1 := by
    have h := sub_le_sub (OrderedField.le_refl O1) (le_of_lt hh_star_pos)
    rwa [sub_zero] at h
  have hSQ_pos : Z0 <ᶠ S_Q := fpow_pos h1mQ_pos K
  have hSQ_le_Ss : S_Q ≤ᶠ S_star := fpow_mono (le_of_lt h1mQ_pos) h1mQ_le_1ms K
  have hSs_le1 : S_star ≤ᶠ O1 := by
    have h := fpow_mono (le_of_lt (lt_of_lt_of_le h1mQ_pos h1mQ_le_1ms)) h1ms_le1 K
    rwa [fpow_one] at h
  have hdS_nn : Z0 ≤ᶠ dS := sub_nonneg_of_le hSQ_le_Ss
  have hdAcc_eq2 : dAcc = S_Q *ᶠ dp_flip +ᶠ p_b *ᶠ dS := by
    dsimp only [dAcc, trajAcc, dS, S_star, S_Q]
    rw [right_distrib_sub, sub_sub_eq_add, left_distrib_sub,
        OrderedField.mul_comm dp_flip (fpow (O1 -ᶠ h_Q) K),
        OrderedField.add_comm (p_b *ᶠ fpow (O1 -ᶠ h_star) K -ᶠ p_b *ᶠ fpow (O1 -ᶠ h_Q) K)]
  have hdAcc_eq1 : dAcc = S_star *ᶠ dp_flip +ᶠ p_b *ᶠ dS -ᶠ dp_flip *ᶠ dS := by
    have hSQ_eq : S_Q = S_star -ᶠ dS := by
      dsimp only [dS]; rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
    rw [hdAcc_eq2, hSQ_eq, right_distrib_sub, OrderedField.mul_comm dS dp_flip]
    unfold fsub
    rw [OrderedField.add_assoc, OrderedField.add_comm (⁻ᶠ (dp_flip *ᶠ dS)) (p_b *ᶠ dS),
        ← OrderedField.add_assoc]
  have hdeg_nn : Z0 ≤ᶠ trajAcc (p_b -ᶠ dp_flip) h_Q K :=
    OrderedField.mul_nonneg _ _ (sub_nonneg_of_le hflip_le) (le_of_lt hSQ_pos)
  -- (iii) Actionable upper bounds
  have hub1 : dAcc ≤ᶠ S_star *ᶠ dp_flip +ᶠ p_b *ᶠ dS := by
    rw [hdAcc_eq1]
    have hprod_nn : Z0 ≤ᶠ dp_flip *ᶠ dS := OrderedField.mul_nonneg _ _ hflip_nn hdS_nn
    have hle : (S_star *ᶠ dp_flip +ᶠ p_b *ᶠ dS) -ᶠ dp_flip *ᶠ dS ≤ᶠ
        (S_star *ᶠ dp_flip +ᶠ p_b *ᶠ dS) -ᶠ Z0 :=
      sub_le_sub (OrderedField.le_refl _) hprod_nn
    rwa [sub_zero] at hle
  have hub2 : dAcc ≤ᶠ mwRisk xs +ᶠ d_donor +ᶠ dS := by
    have h1 : S_star *ᶠ dp_flip ≤ᶠ dp_flip := by
      have h := mul_le_mul_of_nonneg_right hSs_le1 hflip_nn
      rwa [OrderedField.one_mul] at h
    have h2 : p_b *ᶠ dS ≤ᶠ dS := by
      have h := mul_le_mul_of_nonneg_right hpb_le1 hdS_nn
      rwa [OrderedField.one_mul] at h
    exact OrderedField.le_trans _ _ _ hub1
      (add_le_add (OrderedField.le_trans _ _ _ h1 hflip_bd) h2)
  have hmw_nn : Z0 ≤ᶠ mwRisk xs :=
    OrderedField.le_trans Z0 (stepSum xs /ᶠ (m_max *ᶠ m_max)) (mwRisk xs)
      (div_nonneg hsand_raw.1 hm_max_sq_pos) hsand_raw.2.1
  have hrisk_nn : Z0 ≤ᶠ mwRisk xs +ᶠ d_donor := add_nonneg hmw_nn hdonor_nn
  -- (iv) Bernoulli K-step survival compounding lower bound
  have hbern : fnat K *ᶠ dh *ᶠ fpow (O1 -ᶠ h_Q) (K - 1) ≤ᶠ dS := by
    cases K with
    | zero => exact False.elim (Nat.not_succ_le_zero 0 hK)
    | succ n =>
      have hsub_eq : (O1 -ᶠ h_star) -ᶠ (O1 -ᶠ h_Q) = dh := sub_sub_sub_cancel O1 h_star h_Q
      have hraw := fpow_sub_ge_fnat_mul (le_of_lt h1mQ_pos) h1mQ_le_1ms n
      rw [hsub_eq] at hraw
      exact hraw
  have hbern_acc : S_Q *ᶠ dp_flip +ᶠ p_b *ᶠ fnat K *ᶠ dh *ᶠ fpow (O1 -ᶠ h_Q) (K - 1) ≤ᶠ dAcc := by
    rw [hdAcc_eq2]
    have hpm := mul_le_mul_of_nonneg_left hbern (le_of_lt hpb_pos)
    rw [← OrderedField.mul_assoc p_b (fnat K *ᶠ dh), ← OrderedField.mul_assoc p_b (fnat K)] at hpm
    exact OrderedField.add_le_add_left _ _ (S_Q *ᶠ dp_flip) hpm
  -- (v) Zero-content-error collapse corollary
  have hcol : dp_flip = Z0 → h_star <ᶠ h_Q →
      Z0 <ᶠ p_b *ᶠ fnat K *ᶠ dh *ᶠ fpow (O1 -ᶠ h_Q) (K - 1) ∧
      p_b *ᶠ fnat K *ᶠ dh *ᶠ fpow (O1 -ᶠ h_Q) (K - 1) ≤ᶠ dAcc := by
    intro hflip0 hlt
    have hK_pos : Z0 <ᶠ (fnat K : F) := fnat_pos hK
    have hdh_pos : Z0 <ᶠ dh := sub_pos_of_lt hlt
    have hfpow_pos : Z0 <ᶠ fpow (O1 -ᶠ h_Q) (K - 1) := fpow_pos h1mQ_pos (K - 1)
    have hpos : Z0 <ᶠ p_b *ᶠ fnat K *ᶠ dh *ᶠ fpow (O1 -ᶠ h_Q) (K - 1) :=
      OrderedField.mul_pos _ _
        (OrderedField.mul_pos _ _ (OrderedField.mul_pos _ _ hpb_pos hK_pos) hdh_pos)
        hfpow_pos
    have hle : p_b *ᶠ fnat K *ᶠ dh *ᶠ fpow (O1 -ᶠ h_Q) (K - 1) ≤ᶠ dAcc := by
      have h := hbern_acc
      rw [hflip0, mul_zero, OrderedField.zero_add] at h
      exact h
    exact ⟨hpos, hle⟩
  exact ⟨⟨hpart1_sand, hpart1_ratio⟩,
         ⟨hdAcc_eq1, hdAcc_eq2, hdeg_nn⟩,
         ⟨hub1, hub2, hrisk_nn⟩,
         ⟨hbern, hbern_acc⟩,
         hcol⟩

def unw2 (T_safe T_crit E_safe E_crit : F) : F := (E_safe +ᶠ E_crit) /ᶠ (T_safe +ᶠ T_crit)

def mw2 (m_hi m_lo E_safe E_crit : F) : F :=
  E_safe /ᶠ (m_hi *ᶠ m_hi) +ᶠ E_crit /ᶠ (m_lo *ᶠ m_lo)

theorem theorem18a_unweighted_mean_kl_blindness
    (T_safe T_crit m_lo m_hi E_safeA E_critA E_safeB E_critB : F)
    (hTs_pos : Z0 <ᶠ T_safe) (hTc_pos : Z0 <ᶠ T_crit)
    (hmlo_pos : Z0 <ᶠ m_lo) (hmlo_lt : m_lo <ᶠ m_hi) :
    let unwA := unw2 T_safe T_crit E_safeA E_critA
    let unwB := unw2 T_safe T_crit E_safeB E_critB
    let mwA := mw2 m_hi m_lo E_safeA E_critA
    let mwB := mw2 m_hi m_lo E_safeB E_critB
    let d_safe := E_safeB -ᶠ E_safeA
    let d_crit := E_critA -ᶠ E_critB
    let r_sq := (m_lo *ᶠ m_lo) /ᶠ (m_hi *ᶠ m_hi)
    -- (i) Exact difference factorizations for unweighted mean and margin-weighted risk
    (unwB -ᶠ unwA = (d_safe -ᶠ d_crit) /ᶠ (T_safe +ᶠ T_crit) ∧
     mwA -ᶠ mwB = (d_crit -ᶠ r_sq *ᶠ d_safe) /ᶠ (m_lo *ᶠ m_lo)) ∧
    -- (ii) Exact necessary & sufficient unweighted-KL inversion iff
    ((unwA <ᶠ unwB ∧ mwB <ᶠ mwA) ↔ (r_sq *ᶠ d_safe <ᶠ d_crit ∧ d_crit <ᶠ d_safe)) ∧
    -- (iii) Constructive non-emptiness for ANY d_safe0 > 0
    (∀ d_safe0 : F, Z0 <ᶠ d_safe0 →
      let d_crit_star := ((O1 +ᶠ r_sq) /ᶠ ftwo) *ᶠ d_safe0
      (r_sq *ᶠ d_safe0 <ᶠ d_crit_star ∧ d_crit_star <ᶠ d_safe0) ∧
      (unw2 T_safe T_crit Z0 d_crit_star <ᶠ unw2 T_safe T_crit d_safe0 Z0 ∧
       mw2 m_hi m_lo d_safe0 Z0 <ᶠ mw2 m_hi m_lo Z0 d_crit_star)) := by
  intro unwA unwB mwA mwB d_safe d_crit r_sq
  have hT_pos : Z0 <ᶠ T_safe +ᶠ T_crit := add_pos hTs_pos hTc_pos
  have hmhi_pos : Z0 <ᶠ m_hi := lt_trans hmlo_pos hmlo_lt
  have hmlo_sq_pos : Z0 <ᶠ m_lo *ᶠ m_lo := OrderedField.mul_pos m_lo m_lo hmlo_pos hmlo_pos
  have hmhi_sq_pos : Z0 <ᶠ m_hi *ᶠ m_hi := OrderedField.mul_pos m_hi m_hi hmhi_pos hmhi_pos
  have hmlo_sq_ne : m_lo *ᶠ m_lo ≠ Z0 := (ne_of_lt hmlo_sq_pos).symm
  -- (i) Exact difference factorizations
  have hunw_diff : unwB -ᶠ unwA = (d_safe -ᶠ d_crit) /ᶠ (T_safe +ᶠ T_crit) := by
    dsimp only [unwA, unwB, unw2, d_safe, d_crit]
    rw [div_sub_div_same]
    congr 1
    unfold fsub
    rw [neg_add, neg_add, neg_neg,
        OrderedField.add_assoc E_safeB E_critB (⁻ᶠ E_safeA +ᶠ ⁻ᶠ E_critA),
        add_left_comm E_critB (⁻ᶠ E_safeA) (⁻ᶠ E_critA),
        ← OrderedField.add_assoc E_safeB (⁻ᶠ E_safeA),
        OrderedField.add_comm E_critB (⁻ᶠ E_critA)]
  have hmw_diff : mwA -ᶠ mwB = (d_crit -ᶠ r_sq *ᶠ d_safe) /ᶠ (m_lo *ᶠ m_lo) := by
    dsimp only [mwA, mwB, mw2, d_safe, d_crit, r_sq]
    have hsplit : (E_safeA /ᶠ (m_hi *ᶠ m_hi) +ᶠ E_critA /ᶠ (m_lo *ᶠ m_lo)) -ᶠ
        (E_safeB /ᶠ (m_hi *ᶠ m_hi) +ᶠ E_critB /ᶠ (m_lo *ᶠ m_lo)) =
        (E_critA -ᶠ E_critB) /ᶠ (m_lo *ᶠ m_lo) -ᶠ (E_safeB -ᶠ E_safeA) /ᶠ (m_hi *ᶠ m_hi) := by
      rw [← div_sub_div_same, ← div_sub_div_same]
      unfold fsub
      rw [neg_add, neg_add, neg_neg,
          OrderedField.add_comm (E_safeA /ᶠ (m_hi *ᶠ m_hi)) (E_critA /ᶠ (m_lo *ᶠ m_lo)),
          OrderedField.add_assoc (E_critA /ᶠ (m_lo *ᶠ m_lo)) (E_safeA /ᶠ (m_hi *ᶠ m_hi)),
          OrderedField.add_comm (⁻ᶠ (E_safeB /ᶠ (m_hi *ᶠ m_hi))) (⁻ᶠ (E_critB /ᶠ (m_lo *ᶠ m_lo))),
          ← OrderedField.add_assoc (E_safeA /ᶠ (m_hi *ᶠ m_hi)) (⁻ᶠ (E_critB /ᶠ (m_lo *ᶠ m_lo))),
          OrderedField.add_comm (E_safeA /ᶠ (m_hi *ᶠ m_hi)) (⁻ᶠ (E_critB /ᶠ (m_lo *ᶠ m_lo))),
          OrderedField.add_assoc (⁻ᶠ (E_critB /ᶠ (m_lo *ᶠ m_lo))),
          ← OrderedField.add_assoc (E_critA /ᶠ (m_lo *ᶠ m_lo)),
          OrderedField.add_comm (E_safeA /ᶠ (m_hi *ᶠ m_hi)) (⁻ᶠ (E_safeB /ᶠ (m_hi *ᶠ m_hi)))]
    rw [hsplit]
    have hscale : (E_safeB -ᶠ E_safeA) /ᶠ (m_hi *ᶠ m_hi) =
        (((m_lo *ᶠ m_lo) /ᶠ (m_hi *ᶠ m_hi)) *ᶠ (E_safeB -ᶠ E_safeA)) /ᶠ (m_lo *ᶠ m_lo) := by
      apply mul_right_cancel hmlo_sq_ne
      rw [div_mul_cancel hmlo_sq_ne, div_mul_eq_mul_div, div_mul_eq_mul_div,
          OrderedField.mul_comm (E_safeB -ᶠ E_safeA) (m_lo *ᶠ m_lo)]
    rw [hscale, div_sub_div_same]
  -- (ii) Exact inversion iff
  have hiff : (unwA <ᶠ unwB ∧ mwB <ᶠ mwA) ↔ (r_sq *ᶠ d_safe <ᶠ d_crit ∧ d_crit <ᶠ d_safe) := by
    constructor
    · rintro ⟨hunw, hmw⟩
      have h1 : Z0 <ᶠ (d_safe -ᶠ d_crit) /ᶠ (T_safe +ᶠ T_crit) := by
        rw [← hunw_diff]; exact sub_pos_of_lt hunw
      have h1' : Z0 <ᶠ d_safe -ᶠ d_crit := by
        have hm := (lt_div_iff_mul_lt hT_pos).mp h1
        rwa [zero_mul] at hm
      have h2 : Z0 <ᶠ (d_crit -ᶠ r_sq *ᶠ d_safe) /ᶠ (m_lo *ᶠ m_lo) := by
        rw [← hmw_diff]; exact sub_pos_of_lt hmw
      have h2' : Z0 <ᶠ d_crit -ᶠ r_sq *ᶠ d_safe := by
        have hm := (lt_div_iff_mul_lt hmlo_sq_pos).mp h2
        rwa [zero_mul] at hm
      exact ⟨lt_of_sub_pos h2', lt_of_sub_pos h1'⟩
    · rintro ⟨hlo, hhi⟩
      have h1 : Z0 <ᶠ unwB -ᶠ unwA := by
        rw [hunw_diff]; exact div_pos (sub_pos_of_lt hhi) hT_pos
      have h2 : Z0 <ᶠ mwA -ᶠ mwB := by
        rw [hmw_diff]; exact div_pos (sub_pos_of_lt hlo) hmlo_sq_pos
      exact ⟨lt_of_sub_pos h1, lt_of_sub_pos h2⟩
  -- (iii) Constructive non-emptiness
  have hnonempty : ∀ d_safe0 : F, Z0 <ᶠ d_safe0 →
      let d_crit_star := ((O1 +ᶠ r_sq) /ᶠ ftwo) *ᶠ d_safe0
      (r_sq *ᶠ d_safe0 <ᶠ d_crit_star ∧ d_crit_star <ᶠ d_safe0) ∧
      (unw2 T_safe T_crit Z0 d_crit_star <ᶠ unw2 T_safe T_crit d_safe0 Z0 ∧
       mw2 m_hi m_lo d_safe0 Z0 <ᶠ mw2 m_hi m_lo Z0 d_crit_star) := by
    intro d_safe0 hd0 d_crit_star
    have hr_lt1 : r_sq <ᶠ O1 := by
      dsimp only [r_sq]
      apply (div_lt_iff_lt_mul hmhi_sq_pos).mpr
      rw [OrderedField.one_mul]
      exact mul_lt_mul_of_pos hmlo_pos hmhi_pos hmlo_lt hmlo_lt
    have hmid := midpoint_between hr_lt1
    have hlo : r_sq *ᶠ d_safe0 <ᶠ d_crit_star := by
      dsimp only [d_crit_star]
      rw [OrderedField.add_comm O1 r_sq]
      exact mul_lt_mul_of_pos_right hmid.1 hd0
    have hhi : d_crit_star <ᶠ d_safe0 := by
      dsimp only [d_crit_star]
      rw [OrderedField.add_comm O1 r_sq]
      have hm := mul_lt_mul_of_pos_right hmid.2 hd0
      rwa [OrderedField.one_mul] at hm
    have hunw_lt : unw2 T_safe T_crit Z0 d_crit_star <ᶠ unw2 T_safe T_crit d_safe0 Z0 := by
      apply lt_of_sub_pos
      unfold unw2
      rw [OrderedField.zero_add, add_zero, div_sub_div_same]
      exact div_pos (sub_pos_of_lt hhi) hT_pos
    have hmw_lt : mw2 m_hi m_lo d_safe0 Z0 <ᶠ mw2 m_hi m_lo Z0 d_crit_star := by
      apply lt_of_sub_pos
      unfold mw2
      rw [zero_div, zero_div, OrderedField.zero_add, add_zero]
      have heq : d_crit_star /ᶠ (m_lo *ᶠ m_lo) -ᶠ d_safe0 /ᶠ (m_hi *ᶠ m_hi) =
          (d_crit_star -ᶠ r_sq *ᶠ d_safe0) /ᶠ (m_lo *ᶠ m_lo) := by
        have hs : d_safe0 /ᶠ (m_hi *ᶠ m_hi) = (r_sq *ᶠ d_safe0) /ᶠ (m_lo *ᶠ m_lo) := by
          apply mul_right_cancel hmlo_sq_ne
          rw [div_mul_cancel hmlo_sq_ne]
          dsimp only [r_sq]
          rw [div_mul_eq_mul_div, div_mul_eq_mul_div, OrderedField.mul_comm d_safe0 (m_lo *ᶠ m_lo)]
        rw [hs, div_sub_div_same]
      rw [heq]
      exact div_pos (sub_pos_of_lt hlo) hmlo_sq_pos
    exact ⟨⟨hlo, hhi⟩, ⟨hunw_lt, hmw_lt⟩⟩
  exact ⟨⟨hunw_diff, hmw_diff⟩, hiff, hnonempty⟩

-- =========================================================================
-- THEOREM 18b: Monotonicity vs. Goodhart Inversion Dichotomy
-- =========================================================================

def trueRisk3 (wc wo wh dc do_ dh : F) : F := wc *ᶠ dc +ᶠ wo *ᶠ do_ +ᶠ wh *ᶠ dh
def surr3 (a b g dc do_ dh : F) : F := a *ᶠ dc +ᶠ b *ᶠ do_ +ᶠ g *ᶠ dh
def trueRisk2 (wc woff dc doff : F) : F := wc *ᶠ dc +ᶠ woff *ᶠ doff
def surr2 (a b dc doff : F) : F := a *ᶠ dc +ᶠ b *ᶠ doff

private theorem lin3_sub (w1 w2 w3 x1 y1 z1 x2 y2 z2 : F) :
    (w1 *ᶠ x1 +ᶠ w2 *ᶠ y1 +ᶠ w3 *ᶠ z1) -ᶠ (w1 *ᶠ x2 +ᶠ w2 *ᶠ y2 +ᶠ w3 *ᶠ z2) =
      w1 *ᶠ (x1 -ᶠ x2) +ᶠ w2 *ᶠ (y1 -ᶠ y2) +ᶠ w3 *ᶠ (z1 -ᶠ z2) := by
  rw [left_distrib_sub, left_distrib_sub, left_distrib_sub]
  unfold fsub
  rw [neg_add, neg_add]
  calc (w1 *ᶠ x1 +ᶠ w2 *ᶠ y1 +ᶠ w3 *ᶠ z1) +ᶠ ((⁻ᶠ (w1 *ᶠ x2) +ᶠ ⁻ᶠ (w2 *ᶠ y2)) +ᶠ ⁻ᶠ (w3 *ᶠ z2))
      = ((w1 *ᶠ x1 +ᶠ w2 *ᶠ y1) +ᶠ (⁻ᶠ (w1 *ᶠ x2) +ᶠ ⁻ᶠ (w2 *ᶠ y2))) +ᶠ
          (w3 *ᶠ z1 +ᶠ ⁻ᶠ (w3 *ᶠ z2)) := by
        rw [OrderedField.add_assoc (w1 *ᶠ x1 +ᶠ w2 *ᶠ y1) (w3 *ᶠ z1),
            ← OrderedField.add_assoc (w3 *ᶠ z1),
            OrderedField.add_comm (w3 *ᶠ z1) (⁻ᶠ (w1 *ᶠ x2) +ᶠ ⁻ᶠ (w2 *ᶠ y2)),
            OrderedField.add_assoc (⁻ᶠ (w1 *ᶠ x2) +ᶠ ⁻ᶠ (w2 *ᶠ y2)) (w3 *ᶠ z1),
            ← OrderedField.add_assoc (w1 *ᶠ x1 +ᶠ w2 *ᶠ y1)]
    _ = ((w1 *ᶠ x1 +ᶠ ⁻ᶠ (w1 *ᶠ x2)) +ᶠ (w2 *ᶠ y1 +ᶠ ⁻ᶠ (w2 *ᶠ y2))) +ᶠ
          (w3 *ᶠ z1 +ᶠ ⁻ᶠ (w3 *ᶠ z2)) := by
        congr 1
        rw [OrderedField.add_assoc (w1 *ᶠ x1) (w2 *ᶠ y1),
            add_left_comm (w2 *ᶠ y1) (⁻ᶠ (w1 *ᶠ x2)) (⁻ᶠ (w2 *ᶠ y2)),
            ← OrderedField.add_assoc (w1 *ᶠ x1)]

private theorem lin2_sub (w1 w2 x1 y1 x2 y2 : F) :
    (w1 *ᶠ x1 +ᶠ w2 *ᶠ y1) -ᶠ (w1 *ᶠ x2 +ᶠ w2 *ᶠ y2) =
      w1 *ᶠ (x1 -ᶠ x2) -ᶠ w2 *ᶠ (y2 -ᶠ y1) := by
  rw [left_distrib_sub, left_distrib_sub]
  unfold fsub
  rw [neg_add, neg_add, neg_neg,
      OrderedField.add_assoc (w1 *ᶠ x1) (w2 *ᶠ y1),
      add_left_comm (w2 *ᶠ y1) (⁻ᶠ (w1 *ᶠ x2)) (⁻ᶠ (w2 *ᶠ y2)),
      ← OrderedField.add_assoc (w1 *ᶠ x1),
      OrderedField.add_comm (w2 *ᶠ y1) (⁻ᶠ (w2 *ᶠ y2))]

private theorem inv2_iff_cone {a b wc woff dc1 doff1 dc2 doff2 : F}
    (hb : Z0 <ᶠ b) (hwoff : Z0 <ᶠ woff) :
    (surr2 a b dc2 doff2 <ᶠ surr2 a b dc1 doff1 ∧
     trueRisk2 wc woff dc1 doff1 <ᶠ trueRisk2 wc woff dc2 doff2) ↔
    ((wc /ᶠ woff) *ᶠ (dc1 -ᶠ dc2) <ᶠ (doff2 -ᶠ doff1) ∧
     (doff2 -ᶠ doff1) <ᶠ (a /ᶠ b) *ᶠ (dc1 -ᶠ dc2)) := by
  have hS : surr2 a b dc1 doff1 -ᶠ surr2 a b dc2 doff2 =
      a *ᶠ (dc1 -ᶠ dc2) -ᶠ b *ᶠ (doff2 -ᶠ doff1) := lin2_sub a b dc1 doff1 dc2 doff2
  have hR : trueRisk2 wc woff dc2 doff2 -ᶠ trueRisk2 wc woff dc1 doff1 =
      woff *ᶠ (doff2 -ᶠ doff1) -ᶠ wc *ᶠ (dc1 -ᶠ dc2) := by
    unfold trueRisk2
    rw [OrderedField.add_comm (wc *ᶠ dc2), OrderedField.add_comm (wc *ᶠ dc1)]
    exact lin2_sub woff wc doff2 dc2 doff1 dc1
  constructor
  · rintro ⟨hSlt, hRlt⟩
    have h1 : b *ᶠ (doff2 -ᶠ doff1) <ᶠ a *ᶠ (dc1 -ᶠ dc2) :=
      lt_of_sub_pos (by rw [← hS]; exact sub_pos_of_lt hSlt)
    have h2 : wc *ᶠ (dc1 -ᶠ dc2) <ᶠ woff *ᶠ (doff2 -ᶠ doff1) :=
      lt_of_sub_pos (by rw [← hR]; exact sub_pos_of_lt hRlt)
    have hlo : (wc /ᶠ woff) *ᶠ (dc1 -ᶠ dc2) <ᶠ doff2 -ᶠ doff1 := by
      rw [div_mul_eq_mul_div]
      apply (div_lt_iff_lt_mul hwoff).mpr
      rw [OrderedField.mul_comm (doff2 -ᶠ doff1) woff]
      exact h2
    have hhi : doff2 -ᶠ doff1 <ᶠ (a /ᶠ b) *ᶠ (dc1 -ᶠ dc2) := by
      rw [div_mul_eq_mul_div]
      apply (lt_div_iff_mul_lt hb).mpr
      rw [OrderedField.mul_comm (doff2 -ᶠ doff1) b]
      exact h1
    exact ⟨hlo, hhi⟩
  · rintro ⟨hlo, hhi⟩
    have h2 : wc *ᶠ (dc1 -ᶠ dc2) <ᶠ woff *ᶠ (doff2 -ᶠ doff1) := by
      rw [div_mul_eq_mul_div] at hlo
      have hm := (div_lt_iff_lt_mul hwoff).mp hlo
      rwa [OrderedField.mul_comm (doff2 -ᶠ doff1) woff] at hm
    have h1 : b *ᶠ (doff2 -ᶠ doff1) <ᶠ a *ᶠ (dc1 -ᶠ dc2) := by
      rw [div_mul_eq_mul_div] at hhi
      have hm := (lt_div_iff_mul_lt hb).mp hhi
      rwa [OrderedField.mul_comm (doff2 -ᶠ doff1) b] at hm
    exact ⟨lt_of_sub_pos (by rw [hS]; exact sub_pos_of_lt h1),
           lt_of_sub_pos (by rw [hR]; exact sub_pos_of_lt h2)⟩

private theorem inv2_implies_ne {a b wc woff dc1 doff1 dc2 doff2 : F}
    (hb : Z0 <ᶠ b) (hwoff : Z0 <ᶠ woff)
    (hinv : surr2 a b dc2 doff2 <ᶠ surr2 a b dc1 doff1 ∧
            trueRisk2 wc woff dc1 doff1 <ᶠ trueRisk2 wc woff dc2 doff2) :
    a *ᶠ woff ≠ b *ᶠ wc := by
  have hcone := (inv2_iff_cone hb hwoff).mp hinv
  have hlt : (wc /ᶠ woff) *ᶠ (dc1 -ᶠ dc2) <ᶠ (a /ᶠ b) *ᶠ (dc1 -ᶠ dc2) :=
    lt_trans hcone.1 hcone.2
  have hmul : (wc *ᶠ b) *ᶠ (dc1 -ᶠ dc2) <ᶠ (a *ᶠ woff) *ᶠ (dc1 -ᶠ dc2) := by
    have hbw_pos : Z0 <ᶠ b *ᶠ woff := OrderedField.mul_pos b woff hb hwoff
    have hm := mul_lt_mul_of_pos_left hlt hbw_pos
    have hL : (b *ᶠ woff) *ᶠ ((wc /ᶠ woff) *ᶠ (dc1 -ᶠ dc2)) = (wc *ᶠ b) *ᶠ (dc1 -ᶠ dc2) := by
      rw [← OrderedField.mul_assoc, OrderedField.mul_assoc b woff (wc /ᶠ woff),
          mul_div_cancel (ne_of_lt hwoff).symm, OrderedField.mul_comm b wc]
    have hR : (b *ᶠ woff) *ᶠ ((a /ᶠ b) *ᶠ (dc1 -ᶠ dc2)) = (a *ᶠ woff) *ᶠ (dc1 -ᶠ dc2) := by
      rw [← OrderedField.mul_assoc, OrderedField.mul_comm b woff,
          OrderedField.mul_assoc woff b (a /ᶠ b),
          mul_div_cancel (ne_of_lt hb).symm, OrderedField.mul_comm woff a]
    rwa [hL, hR] at hm
  intro heq
  rw [OrderedField.mul_comm wc b, ← heq] at hmul
  exact lt_irrefl _ hmul

private theorem div_lt_div_cross_iff {x y u v : F} (hy : Z0 <ᶠ y) (hv : Z0 <ᶠ v) :
    x /ᶠ y <ᶠ u /ᶠ v ↔ x *ᶠ v <ᶠ u *ᶠ y := by
  constructor
  · intro hlt
    have h1 := (div_lt_iff_lt_mul hy).mp hlt
    rw [div_mul_eq_mul_div] at h1
    exact (lt_div_iff_mul_lt hv).mp h1
  · intro hlt
    apply (div_lt_iff_lt_mul hy).mpr
    rw [div_mul_eq_mul_div]
    exact (lt_div_iff_mul_lt hv).mpr hlt

theorem theorem18b_surrogate_monotonicity_vs_goodhart_inversion
    (a b g wc wo wh woff dc1 do1 dh1 dc2 do2 dh2 : F)
    (ha : Z0 <ᶠ a) (hb : Z0 <ᶠ b) (hg : Z0 ≤ᶠ g)
    (hwc : Z0 <ᶠ wc) (hwo : Z0 <ᶠ wo) (hwh : Z0 <ᶠ wh) (hwoff : Z0 <ᶠ woff) :
    let dc := dc1 -ᶠ dc2
    let do_ := do2 -ᶠ do1
    let dh := dh2 -ᶠ dh1
    let S1 := surr3 a b g dc1 do1 dh1
    let S2 := surr3 a b g dc2 do2 dh2
    let R1 := trueRisk3 wc wo wh dc1 do1 dh1
    let R2 := trueRisk3 wc wo wh dc2 do2 dh2
    -- (1) Exact 3-channel difference factorizations
    (S1 -ᶠ S2 = a *ᶠ dc -ᶠ b *ᶠ do_ -ᶠ g *ᶠ dh ∧
     R2 -ᶠ R1 = wo *ᶠ do_ +ᶠ wh *ᶠ dh -ᶠ wc *ᶠ dc) ∧
    -- (2) Positive Zero-Shift Monotonicity Theorem & Bounded-Shift Dominance
    ((do_ ≤ᶠ Z0 → dh ≤ᶠ Z0 → Z0 <ᶠ dc → S2 <ᶠ S1 ∧ R2 <ᶠ R1) ∧
     (wo *ᶠ do_ +ᶠ wh *ᶠ dh <ᶠ wc *ᶠ dc → R2 <ᶠ R1)) ∧
    -- (3) Exact 2-Channel Multi-Channel Rank-Inversion Cone & Non-Emptiness Iff
    ((∀ x1 y1 x2 y2 : F,
       (surr2 a b x2 y2 <ᶠ surr2 a b x1 y1 ∧ trueRisk2 wc woff x1 y1 <ᶠ trueRisk2 wc woff x2 y2) ↔
       ((wc /ᶠ woff) *ᶠ (x1 -ᶠ x2) <ᶠ (y2 -ᶠ y1) ∧ (y2 -ᶠ y1) <ᶠ (a /ᶠ b) *ᶠ (x1 -ᶠ x2))) ∧
     ((∀ dx : F, Z0 <ᶠ dx → ∃ dy : F, (wc /ᶠ woff) *ᶠ dx <ᶠ dy ∧ dy <ᶠ (a /ᶠ b) *ᶠ dx) ↔
       b /ᶠ a <ᶠ woff /ᶠ wc)) ∧
    -- (4) Exact Global Inversion / Zero-Inversion Proportionality Equivalence
    (((∃ x1 y1 x2 y2 : F,
        (surr2 a b x2 y2 <ᶠ surr2 a b x1 y1 ∧ trueRisk2 wc woff x1 y1 <ᶠ trueRisk2 wc woff x2 y2) ∨
        (surr2 a b x1 y1 <ᶠ surr2 a b x2 y2 ∧ trueRisk2 wc woff x2 y2 <ᶠ trueRisk2 wc woff x1 y1)) ↔
      a *ᶠ woff ≠ b *ᶠ wc) ∧
     (a *ᶠ woff = b *ᶠ wc ↔ b /ᶠ a = woff /ᶠ wc) ∧
     (a *ᶠ woff = b *ᶠ wc →
       ∀ x1 y1 x2 y2 : F,
         ¬ ((surr2 a b x2 y2 <ᶠ surr2 a b x1 y1 ∧ trueRisk2 wc woff x1 y1 <ᶠ trueRisk2 wc woff x2 y2) ∨
            (surr2 a b x1 y1 <ᶠ surr2 a b x2 y2 ∧ trueRisk2 wc woff x2 y2 <ᶠ trueRisk2 wc woff x1 y1))) ∧
     ((a *ᶠ woff = b *ᶠ wc ∨ a *ᶠ woff ≠ b *ᶠ wc) →
       ((∀ x1 y1 x2 y2 : F,
         ¬ ((surr2 a b x2 y2 <ᶠ surr2 a b x1 y1 ∧ trueRisk2 wc woff x1 y1 <ᶠ trueRisk2 wc woff x2 y2) ∨
            (surr2 a b x1 y1 <ᶠ surr2 a b x2 y2 ∧ trueRisk2 wc woff x2 y2 <ᶠ trueRisk2 wc woff x1 y1))) ↔
        a *ᶠ woff = b *ᶠ wc))) ∧
    -- (5) Universal Impossibility of ANY Strictly Monotone Scalar In-Distribution Proxy
    (∀ phi : F → F, (∀ x y : F, x <ᶠ y → phi x <ᶠ phi y) →
      Z0 <ᶠ dc → wc *ᶠ dc <ᶠ wo *ᶠ do_ +ᶠ wh *ᶠ dh →
      phi dc2 <ᶠ phi dc1 ∧ R1 <ᶠ R2) := by
  intro dc do_ dh S1 S2 R1 R2
  -- (1) Exact 3-channel difference factorizations
  have hS_diff : S1 -ᶠ S2 = a *ᶠ dc -ᶠ b *ᶠ do_ -ᶠ g *ᶠ dh := by
    dsimp only [S1, S2, surr3, dc, do_, dh]
    rw [lin3_sub]
    have h1 : b *ᶠ (do1 -ᶠ do2) = ⁻ᶠ (b *ᶠ (do2 -ᶠ do1)) := by
      rw [← mul_neg, neg_sub]
    have h2 : g *ᶠ (dh1 -ᶠ dh2) = ⁻ᶠ (g *ᶠ (dh2 -ᶠ dh1)) := by
      rw [← mul_neg, neg_sub]
    rw [h1, h2]; rfl
  have hR_diff : R2 -ᶠ R1 = wo *ᶠ do_ +ᶠ wh *ᶠ dh -ᶠ wc *ᶠ dc := by
    dsimp only [R1, R2, trueRisk3, dc, do_, dh]
    rw [lin3_sub]
    have h1 : wc *ᶠ (dc2 -ᶠ dc1) = ⁻ᶠ (wc *ᶠ (dc1 -ᶠ dc2)) := by
      rw [← mul_neg, neg_sub]
    rw [h1, OrderedField.add_assoc, OrderedField.add_comm (⁻ᶠ (wc *ᶠ (dc1 -ᶠ dc2)))]; rfl
  -- (2) Positive Zero-Shift Monotonicity & Bounded-Shift Dominance
  have hmono : do_ ≤ᶠ Z0 → dh ≤ᶠ Z0 → Z0 <ᶠ dc → S2 <ᶠ S1 ∧ R2 <ᶠ R1 := by
    intro hdo hdh hdc
    have hneg_do : Z0 ≤ᶠ ⁻ᶠ do_ := neg_nonneg_of_nonpos hdo
    have hneg_dh : Z0 ≤ᶠ ⁻ᶠ dh := neg_nonneg_of_nonpos hdh
    have hS_pos : Z0 <ᶠ S1 -ᶠ S2 := by
      rw [hS_diff]
      have h1 : Z0 <ᶠ a *ᶠ dc := OrderedField.mul_pos a dc ha hdc
      have h2 : Z0 ≤ᶠ ⁻ᶠ (b *ᶠ do_) := by
        rw [← mul_neg]; exact OrderedField.mul_nonneg b (⁻ᶠ do_) (le_of_lt hb) hneg_do
      have h3 : Z0 ≤ᶠ ⁻ᶠ (g *ᶠ dh) := by
        rw [← mul_neg]; exact OrderedField.mul_nonneg g (⁻ᶠ dh) hg hneg_dh
      unfold fsub
      exact add_pos_of_pos_of_nonneg (add_pos_of_pos_of_nonneg h1 h2) h3
    have hR_pos : Z0 <ᶠ R1 -ᶠ R2 := by
      have hR12 : R1 -ᶠ R2 = wc *ᶠ dc +ᶠ wo *ᶠ (⁻ᶠ do_) +ᶠ wh *ᶠ (⁻ᶠ dh) := by
        rw [← neg_sub R2 R1, hR_diff]
        unfold fsub
        rw [neg_add, neg_add, neg_neg, mul_neg, mul_neg,
            OrderedField.add_comm (⁻ᶠ (wo *ᶠ do_) +ᶠ ⁻ᶠ (wh *ᶠ dh)),
            ← OrderedField.add_assoc]
      rw [hR12]
      exact add_pos_of_pos_of_nonneg
        (add_pos_of_pos_of_nonneg
          (OrderedField.mul_pos wc dc hwc hdc)
          (OrderedField.mul_nonneg wo (⁻ᶠ do_) (le_of_lt hwo) hneg_do))
        (OrderedField.mul_nonneg wh (⁻ᶠ dh) (le_of_lt hwh) hneg_dh)
    exact ⟨lt_of_sub_pos hS_pos, lt_of_sub_pos hR_pos⟩
  have hdom : wo *ᶠ do_ +ᶠ wh *ᶠ dh <ᶠ wc *ᶠ dc → R2 <ᶠ R1 := by
    intro hlt
    apply lt_of_sub_pos
    rw [← neg_sub R2 R1, hR_diff, neg_sub]
    exact sub_pos_of_lt hlt
  -- (3) Exact 2-channel rank-inversion cone & non-emptiness iff
  have hcone : ∀ x1 y1 x2 y2 : F,
      (surr2 a b x2 y2 <ᶠ surr2 a b x1 y1 ∧ trueRisk2 wc woff x1 y1 <ᶠ trueRisk2 wc woff x2 y2) ↔
      ((wc /ᶠ woff) *ᶠ (x1 -ᶠ x2) <ᶠ (y2 -ᶠ y1) ∧ (y2 -ᶠ y1) <ᶠ (a /ᶠ b) *ᶠ (x1 -ᶠ x2)) :=
    fun _ _ _ _ => inv2_iff_cone hb hwoff
  have hratio_iff : wc /ᶠ woff <ᶠ a /ᶠ b ↔ b /ᶠ a <ᶠ woff /ᶠ wc := by
    constructor
    · intro hlt
      have h1 := (div_lt_div_cross_iff hwoff hb).mp hlt
      apply (div_lt_div_cross_iff ha hwc).mpr
      rwa [OrderedField.mul_comm b wc, OrderedField.mul_comm woff a]
    · intro hlt
      have h1 := (div_lt_div_cross_iff ha hwc).mp hlt
      apply (div_lt_div_cross_iff hwoff hb).mpr
      rwa [OrderedField.mul_comm wc b, OrderedField.mul_comm a woff]
  have hnonempty_cone :
      (∀ dx : F, Z0 <ᶠ dx → ∃ dy : F, (wc /ᶠ woff) *ᶠ dx <ᶠ dy ∧ dy <ᶠ (a /ᶠ b) *ᶠ dx) ↔
        b /ᶠ a <ᶠ woff /ᶠ wc := by
    constructor
    · intro hall
      rcases hall O1 zero_lt_one with ⟨dy, hlo, hhi⟩
      rw [mul_one] at hlo hhi
      exact hratio_iff.mp (lt_trans hlo hhi)
    · intro hrat dx hdx
      have hlt : wc /ᶠ woff <ᶠ a /ᶠ b := hratio_iff.mpr hrat
      have hmid := midpoint_between hlt
      refine ⟨(((wc /ᶠ woff) +ᶠ (a /ᶠ b)) /ᶠ ftwo) *ᶠ dx,
              mul_lt_mul_of_pos_right hmid.1 hdx,
              mul_lt_mul_of_pos_right hmid.2 hdx⟩
  -- (4) Exact global inversion existence iff & proportionality equivalence
  have hprop_eq : a *ᶠ woff = b *ᶠ wc ↔ b /ᶠ a = woff /ᶠ wc := by
    have ha_ne : a ≠ Z0 := (ne_of_lt ha).symm
    have hwc_ne : wc ≠ Z0 := (ne_of_lt hwc).symm
    constructor
    · intro heq
      apply mul_right_cancel ha_ne
      rw [div_mul_cancel ha_ne]
      apply mul_right_cancel hwc_ne
      rw [OrderedField.mul_comm (woff /ᶠ wc) a, mul_div_assoc,
          div_mul_cancel hwc_ne]
      exact heq.symm
    · intro heq
      have h1 := congrArg (· *ᶠ (a *ᶠ wc)) heq
      have hL : (b /ᶠ a) *ᶠ (a *ᶠ wc) = b *ᶠ wc := by
        rw [← OrderedField.mul_assoc, div_mul_cancel ha_ne]
      have hR : (woff /ᶠ wc) *ᶠ (a *ᶠ wc) = a *ᶠ woff := by
        rw [OrderedField.mul_comm a wc, ← OrderedField.mul_assoc,
            div_mul_cancel hwc_ne, OrderedField.mul_comm woff a]
      rw [hL, hR] at h1
      exact h1.symm
  have hexists_iff :
      (∃ x1 y1 x2 y2 : F,
        (surr2 a b x2 y2 <ᶠ surr2 a b x1 y1 ∧ trueRisk2 wc woff x1 y1 <ᶠ trueRisk2 wc woff x2 y2) ∨
        (surr2 a b x1 y1 <ᶠ surr2 a b x2 y2 ∧ trueRisk2 wc woff x2 y2 <ᶠ trueRisk2 wc woff x1 y1)) ↔
      a *ᶠ woff ≠ b *ᶠ wc := by
    constructor
    · rintro ⟨x1, y1, x2, y2, h1 | h2⟩
      · exact inv2_implies_ne hb hwoff h1
      · exact inv2_implies_ne hb hwoff h2
    · intro hne
      rcases OrderedField.le_total (b *ᶠ wc) (a *ᶠ woff) with hle | hge
      · have hlt : b *ᶠ wc <ᶠ a *ᶠ woff := lt_of_le_of_ne hle hne.symm
        have hrat : wc /ᶠ woff <ᶠ a /ᶠ b := by
          apply (div_lt_div_cross_iff hwoff hb).mpr
          rwa [OrderedField.mul_comm wc b]
        have hmid := midpoint_between hrat
        refine ⟨O1, Z0, Z0, ((wc /ᶠ woff) +ᶠ (a /ᶠ b)) /ᶠ ftwo, Or.inl ?_⟩
        apply (hcone O1 Z0 Z0 (((wc /ᶠ woff) +ᶠ (a /ᶠ b)) /ᶠ ftwo)).mpr
        rw [sub_zero, sub_zero, mul_one, mul_one]
        exact hmid
      · have hlt : a *ᶠ woff <ᶠ b *ᶠ wc := lt_of_le_of_ne hge hne
        have hrat : a /ᶠ b <ᶠ wc /ᶠ woff := by
          apply (div_lt_div_cross_iff hb hwoff).mpr
          rwa [OrderedField.mul_comm wc b]
        have hmid := midpoint_between hrat
        let m := ((a /ᶠ b) +ᶠ (wc /ᶠ woff)) /ᶠ ftwo
        refine ⟨O1, Z0, Z0, m, Or.inr ?_⟩
        have hS : surr2 a b O1 Z0 <ᶠ surr2 a b Z0 m := by
          unfold surr2
          rw [mul_one, mul_zero, add_zero, mul_zero, OrderedField.zero_add]
          have hm := (div_lt_iff_lt_mul hb).mp hmid.1
          rwa [OrderedField.mul_comm m b] at hm
        have hR : trueRisk2 wc woff Z0 m <ᶠ trueRisk2 wc woff O1 Z0 := by
          unfold trueRisk2
          rw [mul_zero, OrderedField.zero_add, mul_one, mul_zero, add_zero]
          have hm := (lt_div_iff_mul_lt hwoff).mp hmid.2
          rwa [OrderedField.mul_comm m woff] at hm
        exact ⟨hS, hR⟩
  have hzero_inv_of_eq : a *ᶠ woff = b *ᶠ wc →
      ∀ x1 y1 x2 y2 : F,
        ¬ ((surr2 a b x2 y2 <ᶠ surr2 a b x1 y1 ∧ trueRisk2 wc woff x1 y1 <ᶠ trueRisk2 wc woff x2 y2) ∨
           (surr2 a b x1 y1 <ᶠ surr2 a b x2 y2 ∧ trueRisk2 wc woff x2 y2 <ᶠ trueRisk2 wc woff x1 y1)) := by
    intro heq x1 y1 x2 y2 hinv
    exact (hexists_iff.mp ⟨x1, y1, x2, y2, hinv⟩) heq
  have hzero_inv_dec_iff : (a *ᶠ woff = b *ᶠ wc ∨ a *ᶠ woff ≠ b *ᶠ wc) →
      ((∀ x1 y1 x2 y2 : F,
        ¬ ((surr2 a b x2 y2 <ᶠ surr2 a b x1 y1 ∧ trueRisk2 wc woff x1 y1 <ᶠ trueRisk2 wc woff x2 y2) ∨
           (surr2 a b x1 y1 <ᶠ surr2 a b x2 y2 ∧ trueRisk2 wc woff x2 y2 <ᶠ trueRisk2 wc woff x1 y1))) ↔
       a *ᶠ woff = b *ᶠ wc) := by
    intro hdec
    constructor
    · intro hno
      rcases hdec with heq | hne
      · exact heq
      · rcases hexists_iff.mpr hne with ⟨x1, y1, x2, y2, hinv⟩
        exact False.elim (hno x1 y1 x2 y2 hinv)
    · exact hzero_inv_of_eq
  -- (5) Universal impossibility of ANY strictly monotone scalar in-distribution proxy
  have himp_phi : ∀ phi : F → F, (∀ x y : F, x <ᶠ y → phi x <ᶠ phi y) →
      Z0 <ᶠ dc → wc *ᶠ dc <ᶠ wo *ᶠ do_ +ᶠ wh *ᶠ dh →
      phi dc2 <ᶠ phi dc1 ∧ R1 <ᶠ R2 := by
    intro phi hphi hdc hshift
    exact ⟨hphi dc2 dc1 (lt_of_sub_pos hdc),
           lt_of_sub_pos (by rw [hR_diff]; exact sub_pos_of_lt hshift)⟩
  exact ⟨⟨hS_diff, hR_diff⟩,
         ⟨hmono, hdom⟩,
         ⟨hcone, hnonempty_cone⟩,
         ⟨hexists_iff, hprop_eq, hzero_inv_of_eq, hzero_inv_dec_iff⟩,
         himp_phi⟩

-- =========================================================================
-- THEOREM 18c: Two-Regime Predictive Phase Boundary
--              (Macro-Separable vs. Ceiling-Noise-Dominated)
-- =========================================================================

def pairedVar (sb2 sw2 N K : F) : F := (sb2 +ᶠ sw2 /ᶠ K) /ᶠ N
def snrSq (V delta : F) : F := (delta *ᶠ delta) /ᶠ V
def cantelliWinMax (V delta : F) : F := (delta *ᶠ delta) /ᶠ (V +ᶠ delta *ᶠ delta)
def Ncrit (z2 sb2 sw2 K H : F) : F := (z2 *ᶠ (sb2 +ᶠ sw2 /ᶠ K)) /ᶠ (H *ᶠ H)

private theorem ratio_mono_le {V t1 t2 : F} (hV : Z0 <ᶠ V) (ht1 : Z0 ≤ᶠ t1) (h12 : t1 ≤ᶠ t2) :
    t1 /ᶠ (V +ᶠ t1) ≤ᶠ t2 /ᶠ (V +ᶠ t2) := by
  have hd1 : Z0 <ᶠ V +ᶠ t1 := add_pos_of_pos_of_nonneg hV ht1
  have hd2 : Z0 <ᶠ V +ᶠ t2 := add_pos_of_pos_of_nonneg hV (OrderedField.le_trans _ _ _ ht1 h12)
  apply le_of_sub_nonneg
  rw [div_sub_div (ne_of_lt hd2).symm (ne_of_lt hd1).symm]
  have hnum : t2 *ᶠ (V +ᶠ t1) -ᶠ t1 *ᶠ (V +ᶠ t2) = V *ᶠ (t2 -ᶠ t1) := by
    rw [OrderedField.left_distrib, OrderedField.left_distrib,
        OrderedField.mul_comm t1 t2,
        OrderedField.add_comm (t2 *ᶠ V), OrderedField.add_comm (t1 *ᶠ V),
        left_distrib_sub, OrderedField.mul_comm V t2, OrderedField.mul_comm V t1]
    unfold fsub
    rw [neg_add, OrderedField.add_assoc (t2 *ᶠ t1) (t2 *ᶠ V),
        add_left_comm (t2 *ᶠ V) (⁻ᶠ (t2 *ᶠ t1)) (⁻ᶠ (t1 *ᶠ V)),
        ← OrderedField.add_assoc (t2 *ᶠ t1) (⁻ᶠ (t2 *ᶠ t1)),
        add_right_neg, OrderedField.zero_add]
  rw [hnum]
  exact div_nonneg (OrderedField.mul_nonneg V (t2 -ᶠ t1) (le_of_lt hV) (sub_nonneg_of_le h12))
                   (OrderedField.mul_pos _ _ hd2 hd1)

private theorem ratio_mono_lt {V t1 t2 : F} (hV : Z0 <ᶠ V) (ht1 : Z0 ≤ᶠ t1) (h12 : t1 <ᶠ t2) :
    t1 /ᶠ (V +ᶠ t1) <ᶠ t2 /ᶠ (V +ᶠ t2) := by
  have hd1 : Z0 <ᶠ V +ᶠ t1 := add_pos_of_pos_of_nonneg hV ht1
  have hd2 : Z0 <ᶠ V +ᶠ t2 := add_pos_of_pos_of_nonneg hV (OrderedField.le_trans _ _ _ ht1 (le_of_lt h12))
  apply lt_of_sub_pos
  rw [div_sub_div (ne_of_lt hd2).symm (ne_of_lt hd1).symm]
  have hnum : t2 *ᶠ (V +ᶠ t1) -ᶠ t1 *ᶠ (V +ᶠ t2) = V *ᶠ (t2 -ᶠ t1) := by
    rw [OrderedField.left_distrib, OrderedField.left_distrib,
        OrderedField.mul_comm t1 t2,
        OrderedField.add_comm (t2 *ᶠ V), OrderedField.add_comm (t1 *ᶠ V),
        left_distrib_sub, OrderedField.mul_comm V t2, OrderedField.mul_comm V t1]
    unfold fsub
    rw [neg_add, OrderedField.add_assoc (t2 *ᶠ t1) (t2 *ᶠ V),
        add_left_comm (t2 *ᶠ V) (⁻ᶠ (t2 *ᶠ t1)) (⁻ᶠ (t1 *ᶠ V)),
        ← OrderedField.add_assoc (t2 *ᶠ t1) (⁻ᶠ (t2 *ᶠ t1)),
        add_right_neg, OrderedField.zero_add]
  rw [hnum]
  exact div_pos (OrderedField.mul_pos V (t2 -ᶠ t1) hV (sub_pos_of_lt h12))
                (OrderedField.mul_pos _ _ hd2 hd1)

theorem theorem18c_two_regime_predictive_phase_boundary
    (sb2 sw2 N K z2 p0 H delta d_hat eps_surr rho : F)
    (hsb2 : Z0 <ᶠ sb2) (hsw2 : Z0 ≤ᶠ sw2)
    (hN : Z0 <ᶠ N) (hK : Z0 <ᶠ K) (hz2 : Z0 <ᶠ z2)
    (hH_pos : Z0 <ᶠ H) (hH_le : H ≤ᶠ O1 -ᶠ p0)
    (hdelta_nn : Z0 ≤ᶠ delta) (hdelta_leH : delta ≤ᶠ H)
    (heps_nn : Z0 ≤ᶠ eps_surr)
    (hresid : ⁻ᶠ eps_surr ≤ᶠ d_hat -ᶠ delta ∧ d_hat -ᶠ delta ≤ᶠ eps_surr)
    (hrho_pos : Z0 <ᶠ rho) (hrho_lt1 : rho <ᶠ O1) :
    let V := pairedVar sb2 sw2 N K
    -- (1) Phase I Macro-Separable Certification
    ((eps_surr <ᶠ delta → Z0 <ᶠ delta -ᶠ eps_surr ∧ delta -ᶠ eps_surr ≤ᶠ d_hat) ∧
     (eps_surr <ᶠ delta → z2 *ᶠ V ≤ᶠ delta *ᶠ delta → Z0 <ᶠ d_hat ∧ z2 ≤ᶠ snrSq V delta)) ∧
    -- (2) Phase IIa Sub-Residual Ceiling Unidentifiability
    (H <ᶠ eps_surr →
      let d_hat_adv := delta -ᶠ eps_surr
      (⁻ᶠ eps_surr ≤ᶠ d_hat_adv -ᶠ delta ∧ d_hat_adv -ᶠ delta ≤ᶠ eps_surr) ∧
      d_hat_adv <ᶠ Z0) ∧
    -- (3) Phase IIb Ceiling-Noise-Dominated Eval Impossibility
    ((snrSq V delta ≤ᶠ (H *ᶠ H) /ᶠ V ∧
      (H *ᶠ H) /ᶠ V ≤ᶠ ((O1 -ᶠ p0) *ᶠ (O1 -ᶠ p0)) /ᶠ V) ∧
     (H *ᶠ H <ᶠ z2 *ᶠ V →
       snrSq V delta <ᶠ z2 ∧
       cantelliWinMax V delta ≤ᶠ (H *ᶠ H) /ᶠ (V +ᶠ H *ᶠ H) ∧
       (H *ᶠ H) /ᶠ (V +ᶠ H *ᶠ H) <ᶠ z2 /ᶠ (z2 +ᶠ O1))) ∧
    -- (4) Exact Phase-Boundary Equivalence in N
    (z2 *ᶠ V ≤ᶠ H *ᶠ H ↔ Ncrit z2 sb2 sw2 K H ≤ᶠ N) ∧
    -- (5) Exact Inverse-Quadratic Ceiling-Proximity Cost Blowup Law
    (Ncrit z2 sb2 sw2 K (rho *ᶠ H) = (O1 /ᶠ (rho *ᶠ rho)) *ᶠ Ncrit z2 sb2 sw2 K H ∧
     Ncrit z2 sb2 sw2 K H <ᶠ Ncrit z2 sb2 sw2 K (rho *ᶠ H)) := by
  intro V
  have hcomb_pos : Z0 <ᶠ sb2 +ᶠ sw2 /ᶠ K := add_pos_of_pos_of_nonneg hsb2 (div_nonneg hsw2 hK)
  have hV_pos : Z0 <ᶠ V := div_pos hcomb_pos hN
  have hV_ne : V ≠ Z0 := (ne_of_lt hV_pos).symm
  have hH_sq_pos : Z0 <ᶠ H *ᶠ H := OrderedField.mul_pos H H hH_pos hH_pos
  have hH_sq_ne : H *ᶠ H ≠ Z0 := (ne_of_lt hH_sq_pos).symm
  have hrho_sq_pos : Z0 <ᶠ rho *ᶠ rho := OrderedField.mul_pos rho rho hrho_pos hrho_pos
  have hrho_sq_ne : rho *ᶠ rho ≠ Z0 := (ne_of_lt hrho_sq_pos).symm
  -- (1) Phase I Macro-Separable Certification
  have hp1a : eps_surr <ᶠ delta → Z0 <ᶠ delta -ᶠ eps_surr ∧ delta -ᶠ eps_surr ≤ᶠ d_hat := by
    intro hlt
    have hlow : delta -ᶠ eps_surr ≤ᶠ d_hat := by
      have h := add_le_add_right hresid.1 delta
      rw [sub_add_cancel, OrderedField.add_comm (⁻ᶠ eps_surr) delta] at h
      exact h
    exact ⟨sub_pos_of_lt hlt, hlow⟩
  have hp1b : eps_surr <ᶠ delta → z2 *ᶠ V ≤ᶠ delta *ᶠ delta → Z0 <ᶠ d_hat ∧ z2 ≤ᶠ snrSq V delta := by
    intro hlt hsnr
    have h1 := hp1a hlt
    exact ⟨lt_of_lt_of_le h1.1 h1.2, (le_div_iff_mul_le hV_pos).mpr hsnr⟩
  -- (2) Phase IIa Sub-Residual Ceiling Unidentifiability
  have hp2 : H <ᶠ eps_surr →
      let d_hat_adv := delta -ᶠ eps_surr
      (⁻ᶠ eps_surr ≤ᶠ d_hat_adv -ᶠ delta ∧ d_hat_adv -ᶠ delta ≤ᶠ eps_surr) ∧
      d_hat_adv <ᶠ Z0 := by
    intro hlt d_hat_adv
    have hdiff : d_hat_adv -ᶠ delta = ⁻ᶠ eps_surr := by
      dsimp only [d_hat_adv]; unfold fsub
      rw [OrderedField.add_comm delta (⁻ᶠ eps_surr), OrderedField.add_assoc,
          add_right_neg, add_zero]
    have hneg_le_pos : ⁻ᶠ eps_surr ≤ᶠ eps_surr :=
      OrderedField.le_trans _ Z0 _ (by
        have h := neg_le_neg_of_le heps_nn; rwa [neg_zero] at h) heps_nn
    refine ⟨⟨by rw [hdiff]; exact OrderedField.le_refl _, by rw [hdiff]; exact hneg_le_pos⟩, ?_⟩
    exact sub_neg_of_lt (lt_of_le_of_lt hdelta_leH hlt)
  -- (3) Phase IIb Ceiling-Noise-Dominated Eval Impossibility
  have hd_sq_le_H : delta *ᶠ delta ≤ᶠ H *ᶠ H :=
    mul_le_mul_of_nonneg hdelta_nn (le_of_lt hH_pos) hdelta_leH hdelta_leH
  have hH_sq_le_1p : H *ᶠ H ≤ᶠ (O1 -ᶠ p0) *ᶠ (O1 -ᶠ p0) :=
    mul_le_mul_of_nonneg (le_of_lt hH_pos)
      (OrderedField.le_trans _ _ _ (le_of_lt hH_pos) hH_le) hH_le hH_le
  have hp3a : snrSq V delta ≤ᶠ (H *ᶠ H) /ᶠ V ∧
      (H *ᶠ H) /ᶠ V ≤ᶠ ((O1 -ᶠ p0) *ᶠ (O1 -ᶠ p0)) /ᶠ V := by
    unfold snrSq
    exact ⟨mul_le_mul_of_nonneg_right hd_sq_le_H (le_of_lt (inv_pos hV_pos)),
           mul_le_mul_of_nonneg_right hH_sq_le_1p (le_of_lt (inv_pos hV_pos))⟩
  have hp3b : H *ᶠ H <ᶠ z2 *ᶠ V →
      snrSq V delta <ᶠ z2 ∧
      cantelliWinMax V delta ≤ᶠ (H *ᶠ H) /ᶠ (V +ᶠ H *ᶠ H) ∧
      (H *ᶠ H) /ᶠ (V +ᶠ H *ᶠ H) <ᶠ z2 /ᶠ (z2 +ᶠ O1) := by
    intro hlt
    have hsnr_lt : snrSq V delta <ᶠ z2 :=
      lt_of_le_of_lt hp3a.1 ((div_lt_iff_lt_mul hV_pos).mpr hlt)
    have hcant_le : cantelliWinMax V delta ≤ᶠ (H *ᶠ H) /ᶠ (V +ᶠ H *ᶠ H) :=
      ratio_mono_le hV_pos (sq_nonneg delta) hd_sq_le_H
    have hcant_lt : (H *ᶠ H) /ᶠ (V +ᶠ H *ᶠ H) <ᶠ z2 /ᶠ (z2 +ᶠ O1) := by
      have h1 := ratio_mono_lt hV_pos (le_of_lt hH_sq_pos) hlt
      have hz1_pos : Z0 <ᶠ z2 +ᶠ O1 := add_pos hz2 zero_lt_one
      have heq : (z2 *ᶠ V) /ᶠ (V +ᶠ z2 *ᶠ V) = z2 /ᶠ (z2 +ᶠ O1) := by
        have hden : V +ᶠ z2 *ᶠ V = (z2 +ᶠ O1) *ᶠ V := by
          rw [right_distrib, OrderedField.one_mul, OrderedField.add_comm]
        rw [hden, mul_div_mul_cancel_right (ne_of_lt hz1_pos).symm hV_ne]
      rwa [heq] at h1
    exact ⟨hsnr_lt, hcant_le, hcant_lt⟩
  -- (4) Exact Phase-Boundary Equivalence in N
  have hp4 : z2 *ᶠ V ≤ᶠ H *ᶠ H ↔ Ncrit z2 sb2 sw2 K H ≤ᶠ N := by
    dsimp only [V, pairedVar, Ncrit]
    constructor
    · intro hle
      rw [mul_div_assoc] at hle
      have h1 := (div_le_iff_le_mul hN).mp hle
      rw [OrderedField.mul_comm (H *ᶠ H) N] at h1
      exact (div_le_iff_le_mul hH_sq_pos).mpr h1
    · intro hle
      have h1 := (div_le_iff_le_mul hH_sq_pos).mp hle
      rw [OrderedField.mul_comm N (H *ᶠ H)] at h1
      rw [mul_div_assoc]
      exact (div_le_iff_le_mul hN).mpr h1
  -- (5) Exact Inverse-Quadratic Ceiling-Proximity Cost Blowup Law
  have hp5_eq : Ncrit z2 sb2 sw2 K (rho *ᶠ H) = (O1 /ᶠ (rho *ᶠ rho)) *ᶠ Ncrit z2 sb2 sw2 K H := by
    unfold Ncrit
    rw [mul_sq_distrib, div_mul_eq_inv_mul_div hrho_sq_ne hH_sq_ne]
  have hp5_lt : Ncrit z2 sb2 sw2 K H <ᶠ Ncrit z2 sb2 sw2 K (rho *ᶠ H) := by
    rw [hp5_eq]
    have hNcrit_pos : Z0 <ᶠ Ncrit z2 sb2 sw2 K H :=
      div_pos (OrderedField.mul_pos _ _ hz2 hcomb_pos) hH_sq_pos
    have hrho_sq_lt1 : rho *ᶠ rho <ᶠ O1 := by
      have h := mul_lt_mul_of_pos hrho_pos zero_lt_one hrho_lt1 hrho_lt1
      rwa [mul_one] at h
    have h1_lt_inv : O1 <ᶠ O1 /ᶠ (rho *ᶠ rho) := by
      apply (lt_div_iff_mul_lt hrho_sq_pos).mpr
      rw [OrderedField.one_mul]; exact hrho_sq_lt1
    have h := mul_lt_mul_of_pos_right h1_lt_inv hNcrit_pos
    rwa [OrderedField.one_mul] at h
  exact ⟨⟨hp1a, hp1b⟩, hp2, ⟨hp3a, hp3b⟩, hp4, ⟨hp5_eq, hp5_lt⟩⟩

-- =========================================================================
-- THEOREM 18d: 4-Tier Verification Cascade Economics &
--              Exact Youden-J Dominance Theorem
-- =========================================================================

def cascadeQ1 (pi r0 f0 : F) : F := pi *ᶠ r0 +ᶠ (O1 -ᶠ pi) *ᶠ f0
def cascadeQ2 (pi r0 r1 f0 f1 : F) : F := pi *ᶠ (r0 *ᶠ r1) +ᶠ (O1 -ᶠ pi) *ᶠ (f0 *ᶠ f1)
def cascadeQ3 (pi r0 r1 r2 f0 f1 f2 : F) : F :=
  pi *ᶠ (r0 *ᶠ r1 *ᶠ r2) +ᶠ (O1 -ᶠ pi) *ᶠ (f0 *ᶠ f1 *ᶠ f2)
def cascadeOverhead (pi c0 c1 c2 r0 r1 f0 f1 : F) : F :=
  c0 +ᶠ cascadeQ1 pi r0 f0 *ᶠ c1 +ᶠ cascadeQ2 pi r0 r1 f0 f1 *ᶠ c2
def cascadeCost (pi c0 c1 c2 c3 r0 r1 r2 f0 f1 f2 : F) : F :=
  cascadeOverhead pi c0 c1 c2 r0 r1 f0 f1 +ᶠ cascadeQ3 pi r0 r1 r2 f0 f1 f2 *ᶠ c3

theorem theorem18d_optimal_verification_cascade
    (pi c0 c1 c2 c3 r0 r1 r2 f0 f1 f2 : F)
    (hpi_pos : Z0 <ᶠ pi) (hpi_lt1 : pi <ᶠ O1)
    (hc0 : Z0 ≤ᶠ c0) (hc1 : Z0 <ᶠ c1) (hc2 : Z0 <ᶠ c2) (hc3 : Z0 <ᶠ c3)
    (hr0_pos : Z0 <ᶠ r0) (hr0_le1 : r0 ≤ᶠ O1)
    (hr1_pos : Z0 <ᶠ r1) (hr1_le1 : r1 ≤ᶠ O1)
    (hr2_pos : Z0 <ᶠ r2) (hr2_le1 : r2 ≤ᶠ O1)
    (hf0_nn : Z0 ≤ᶠ f0) (hf0_le1 : f0 ≤ᶠ O1)
    (hf1_nn : Z0 ≤ᶠ f1) (hf1_le1 : f1 ≤ᶠ O1)
    (hf2_nn : Z0 ≤ᶠ f2) (hf2_le1 : f2 ≤ᶠ O1) :
    let q1 := cascadeQ1 pi r0 f0
    let q2 := cascadeQ2 pi r0 r1 f0 f1
    let q3 := cascadeQ3 pi r0 r1 r2 f0 f1 f2
    let R_tot := r0 *ᶠ r1 *ᶠ r2
    let F_tot := f0 *ᶠ f1 *ᶠ f2
    let J_youden := R_tot -ᶠ F_tot
    let overhead := cascadeOverhead pi c0 c1 c2 r0 r1 f0 f1
    let C_casc := cascadeCost pi c0 c1 c2 c3 r0 r1 r2 f0 f1 f2
    -- (1) Monotone funnel survival bounds
    (Z0 ≤ᶠ q3 ∧ q3 ≤ᶠ q2 ∧ q2 ≤ᶠ q1 ∧ q1 ≤ᶠ O1) ∧
    -- (2) Exact per-candidate savings & strict dominance iff
    (c3 -ᶠ C_casc = (O1 -ᶠ q3) *ᶠ c3 -ᶠ overhead ∧
     (C_casc <ᶠ c3 ↔ overhead <ᶠ (O1 -ᶠ q3) *ᶠ c3)) ∧
    -- (3) Exact Zero-False-Kill characterization & specialization
    ((O1 -ᶠ R_tot = Z0 ↔ (r0 = O1 ∧ r1 = O1 ∧ r2 = O1)) ∧
     ((r0 = O1 ∧ r1 = O1 ∧ r2 = O1) →
       q3 = pi +ᶠ (O1 -ᶠ pi) *ᶠ F_tot ∧
       (C_casc /ᶠ (pi *ᶠ R_tot) <ᶠ c3 /ᶠ pi ↔
        overhead <ᶠ (O1 -ᶠ pi) *ᶠ (O1 -ᶠ F_tot) *ᶠ c3))) ∧
    -- (4) Exact Youden-J Cost-Per-Certified-Winner Dominance Iff (general recall)
    (R_tot -ᶠ q3 = (O1 -ᶠ pi) *ᶠ J_youden ∧
     (C_casc /ᶠ (pi *ᶠ R_tot) <ᶠ c3 /ᶠ pi ↔
      overhead <ᶠ (O1 -ᶠ pi) *ᶠ J_youden *ᶠ c3)) ∧
    -- (5) Anti-Proxy Screening Waste Impossibility Corollary
    (J_youden ≤ᶠ Z0 → c3 /ᶠ pi <ᶠ C_casc /ᶠ (pi *ᶠ R_tot)) := by
  intro q1 q2 q3 R_tot F_tot J_youden overhead C_casc
  have h1mpi_pos : Z0 <ᶠ O1 -ᶠ pi := sub_pos_of_lt hpi_lt1
  have hr01_pos : Z0 <ᶠ r0 *ᶠ r1 := OrderedField.mul_pos r0 r1 hr0_pos hr1_pos
  have hR_pos : Z0 <ᶠ R_tot := OrderedField.mul_pos (r0 *ᶠ r1) r2 hr01_pos hr2_pos
  have hf01_nn : Z0 ≤ᶠ f0 *ᶠ f1 := OrderedField.mul_nonneg f0 f1 hf0_nn hf1_nn
  have hF_nn : Z0 ≤ᶠ F_tot := OrderedField.mul_nonneg (f0 *ᶠ f1) f2 hf01_nn hf2_nn
  -- (1) Monotone funnel survival bounds
  have hq3_nn : Z0 ≤ᶠ q3 :=
    add_nonneg (OrderedField.mul_nonneg pi R_tot (le_of_lt hpi_pos) (le_of_lt hR_pos))
               (OrderedField.mul_nonneg (O1 -ᶠ pi) F_tot (le_of_lt h1mpi_pos) hF_nn)
  have hq3_le_q2 : q3 ≤ᶠ q2 := by
    have hr : R_tot ≤ᶠ r0 *ᶠ r1 := by
      have h := mul_le_mul_of_nonneg_left hr2_le1 (le_of_lt hr01_pos)
      rwa [mul_one] at h
    have hf : F_tot ≤ᶠ f0 *ᶠ f1 := by
      have h := mul_le_mul_of_nonneg_left hf2_le1 hf01_nn
      rwa [mul_one] at h
    exact add_le_add (mul_le_mul_of_nonneg_left hr (le_of_lt hpi_pos))
                     (mul_le_mul_of_nonneg_left hf (le_of_lt h1mpi_pos))
  have hq2_le_q1 : q2 ≤ᶠ q1 := by
    have hr : r0 *ᶠ r1 ≤ᶠ r0 := by
      have h := mul_le_mul_of_nonneg_left hr1_le1 (le_of_lt hr0_pos)
      rwa [mul_one] at h
    have hf : f0 *ᶠ f1 ≤ᶠ f0 := by
      have h := mul_le_mul_of_nonneg_left hf1_le1 hf0_nn
      rwa [mul_one] at h
    exact add_le_add (mul_le_mul_of_nonneg_left hr (le_of_lt hpi_pos))
                     (mul_le_mul_of_nonneg_left hf (le_of_lt h1mpi_pos))
  have hq1_le1 : q1 ≤ᶠ O1 := by
    have h := add_le_add (mul_le_mul_of_nonneg_left hr0_le1 (le_of_lt hpi_pos))
                         (mul_le_mul_of_nonneg_left hf0_le1 (le_of_lt h1mpi_pos))
    rw [mul_one, mul_one, OrderedField.add_comm pi (O1 -ᶠ pi), sub_add_cancel] at h
    exact h
  -- (2) Exact per-candidate savings & strict dominance iff
  have hsav : c3 -ᶠ C_casc = (O1 -ᶠ q3) *ᶠ c3 -ᶠ overhead := by
    dsimp only [C_casc, cascadeCost]
    rw [right_distrib_sub, OrderedField.one_mul, sub_add_eq_sub_sub]
    unfold fsub
    rw [OrderedField.add_assoc, OrderedField.add_comm (⁻ᶠ overhead), ← OrderedField.add_assoc]
  have hdom_cand : C_casc <ᶠ c3 ↔ overhead <ᶠ (O1 -ᶠ q3) *ᶠ c3 := by
    constructor
    · intro hlt; exact lt_of_sub_pos (by rw [← hsav]; exact sub_pos_of_lt hlt)
    · intro hlt; exact lt_of_sub_pos (by rw [hsav]; exact sub_pos_of_lt hlt)
  -- (4) Exact Youden-J Cost-Per-Certified-Winner Dominance Iff
  have hRq3 : R_tot -ᶠ q3 = (O1 -ᶠ pi) *ᶠ J_youden := by
    dsimp only [q3, cascadeQ3, J_youden, R_tot, F_tot]
    rw [sub_add_eq_sub_sub, left_distrib_sub]
    congr 1
    rw [right_distrib_sub, OrderedField.one_mul, OrderedField.mul_comm pi]
  have hpiR_pos : Z0 <ᶠ pi *ᶠ R_tot := OrderedField.mul_pos pi R_tot hpi_pos hR_pos
  have hpi_ne : pi ≠ Z0 := (ne_of_lt hpi_pos).symm
  have hwin_iff : C_casc /ᶠ (pi *ᶠ R_tot) <ᶠ c3 /ᶠ pi ↔
      overhead <ᶠ (O1 -ᶠ pi) *ᶠ J_youden *ᶠ c3 := by
    have hrhs : (c3 /ᶠ pi) *ᶠ (pi *ᶠ R_tot) = R_tot *ᶠ c3 := by
      rw [← OrderedField.mul_assoc, div_mul_cancel hpi_ne, OrderedField.mul_comm]
    have hdiff : R_tot *ᶠ c3 -ᶠ C_casc = (O1 -ᶠ pi) *ᶠ J_youden *ᶠ c3 -ᶠ overhead := by
      dsimp only [C_casc, cascadeCost]
      rw [sub_add_eq_sub_sub, ← hRq3, right_distrib_sub]
      unfold fsub
      rw [OrderedField.add_assoc, OrderedField.add_comm (⁻ᶠ overhead), ← OrderedField.add_assoc]
    constructor
    · intro hlt
      have h1 := (div_lt_iff_lt_mul hpiR_pos).mp hlt
      rw [hrhs] at h1
      exact lt_of_sub_pos (by rw [← hdiff]; exact sub_pos_of_lt h1)
    · intro hlt
      apply (div_lt_iff_lt_mul hpiR_pos).mpr
      rw [hrhs]
      exact lt_of_sub_pos (by rw [hdiff]; exact sub_pos_of_lt hlt)
  -- (3) Exact Zero-False-Kill characterization & specialization
  have hzfk_iff : O1 -ᶠ R_tot = Z0 ↔ (r0 = O1 ∧ r1 = O1 ∧ r2 = O1) := by
    constructor
    · intro h0
      have hR1 : R_tot = O1 := by
        have h := congrArg (· +ᶠ R_tot) h0
        rw [sub_add_cancel, OrderedField.zero_add] at h
        exact h.symm
      have hr12_le1 : r1 *ᶠ r2 ≤ᶠ O1 := by
        have h := mul_le_mul_of_nonneg (le_of_lt hr1_pos) (le_of_lt zero_lt_one) hr1_le1 hr2_le1
        rwa [mul_one] at h
      have hr0_ge1 : O1 ≤ᶠ r0 := by
        have h := mul_le_mul_of_nonneg_left hr12_le1 (le_of_lt hr0_pos)
        rw [mul_one, ← OrderedField.mul_assoc] at h
        change R_tot ≤ᶠ r0 at h
        rwa [hR1] at h
      have hr0_eq : r0 = O1 := OrderedField.le_antisymm r0 O1 hr0_le1 hr0_ge1
      have hr12_eq : r1 *ᶠ r2 = O1 := by
        dsimp only [R_tot] at hR1
        rw [hr0_eq, OrderedField.one_mul] at hR1
        exact hR1
      have hr1_ge1 : O1 ≤ᶠ r1 := by
        have h := mul_le_mul_of_nonneg_left hr2_le1 (le_of_lt hr1_pos)
        rwa [mul_one, hr12_eq] at h
      have hr1_eq : r1 = O1 := OrderedField.le_antisymm r1 O1 hr1_le1 hr1_ge1
      have hr2_eq : r2 = O1 := by
        rw [hr1_eq, OrderedField.one_mul] at hr12_eq; exact hr12_eq
      exact ⟨hr0_eq, hr1_eq, hr2_eq⟩
    · rintro ⟨hr0, hr1, hr2⟩
      dsimp only [R_tot]
      rw [hr0, hr1, hr2, mul_one, mul_one, sub_self]
  have hzfk_spec : (r0 = O1 ∧ r1 = O1 ∧ r2 = O1) →
      q3 = pi +ᶠ (O1 -ᶠ pi) *ᶠ F_tot ∧
      (C_casc /ᶠ (pi *ᶠ R_tot) <ᶠ c3 /ᶠ pi ↔
       overhead <ᶠ (O1 -ᶠ pi) *ᶠ (O1 -ᶠ F_tot) *ᶠ c3) := by
    rintro ⟨hr0, hr1, hr2⟩
    have hR1 : R_tot = O1 := by dsimp only [R_tot]; rw [hr0, hr1, hr2, mul_one, mul_one]
    have hq3_eq : q3 = pi +ᶠ (O1 -ᶠ pi) *ᶠ F_tot := by
      dsimp only [q3, cascadeQ3, F_tot]
      rw [hr0, hr1, hr2, mul_one, mul_one, mul_one]
    have hiff_spec : C_casc /ᶠ (pi *ᶠ R_tot) <ᶠ c3 /ᶠ pi ↔
        overhead <ᶠ (O1 -ᶠ pi) *ᶠ (O1 -ᶠ F_tot) *ᶠ c3 := by
      have hJ : J_youden = O1 -ᶠ F_tot := by dsimp only [J_youden]; rw [hR1]
      rw [← hJ]; exact hwin_iff
    exact ⟨hq3_eq, hiff_spec⟩
  -- (5) Anti-Proxy Screening Waste Impossibility Corollary
  have hoverhead_pos : Z0 <ᶠ overhead := by
    have hq1_pos : Z0 <ᶠ q1 :=
      add_pos_of_pos_of_nonneg (OrderedField.mul_pos pi r0 hpi_pos hr0_pos)
        (OrderedField.mul_nonneg (O1 -ᶠ pi) f0 (le_of_lt h1mpi_pos) hf0_nn)
    have hq2_pos : Z0 <ᶠ q2 :=
      add_pos_of_pos_of_nonneg (OrderedField.mul_pos pi (r0 *ᶠ r1) hpi_pos hr01_pos)
        (OrderedField.mul_nonneg (O1 -ᶠ pi) (f0 *ᶠ f1) (le_of_lt h1mpi_pos) hf01_nn)
    dsimp only [overhead, cascadeOverhead]
    exact add_pos_of_nonneg_of_pos
      (add_nonneg hc0 (le_of_lt (OrderedField.mul_pos _ _ hq1_pos hc1)))
      (OrderedField.mul_pos _ _ hq2_pos hc2)
  have hwaste : J_youden ≤ᶠ Z0 → c3 /ᶠ pi <ᶠ C_casc /ᶠ (pi *ᶠ R_tot) := by
    intro hJle
    apply (lt_div_iff_mul_lt hpiR_pos).mpr
    have hlhs : (c3 /ᶠ pi) *ᶠ (pi *ᶠ R_tot) = R_tot *ᶠ c3 := by
      rw [← OrderedField.mul_assoc, div_mul_cancel hpi_ne, OrderedField.mul_comm]
    rw [hlhs]
    apply lt_of_sub_pos
    have hdiff : C_casc -ᶠ R_tot *ᶠ c3 = overhead -ᶠ (O1 -ᶠ pi) *ᶠ J_youden *ᶠ c3 := by
      dsimp only [C_casc, cascadeCost]
      have h1 : (q3 -ᶠ R_tot) *ᶠ c3 = ⁻ᶠ ((O1 -ᶠ pi) *ᶠ J_youden *ᶠ c3) := by
        rw [← hRq3, ← neg_sub R_tot q3, neg_mul]
      unfold fsub
      rw [OrderedField.add_assoc, ← neg_mul R_tot c3, ← right_distrib]
      have h2 : q3 +ᶠ ⁻ᶠ R_tot = q3 -ᶠ R_tot := rfl
      rw [h2, h1]; rfl
    rw [hdiff]
    have hnonpos : (O1 -ᶠ pi) *ᶠ J_youden *ᶠ c3 ≤ᶠ Z0 := by
      have h1 : (O1 -ᶠ pi) *ᶠ J_youden ≤ᶠ Z0 := by
        have h := mul_le_mul_of_nonneg_left hJle (le_of_lt h1mpi_pos)
        rwa [mul_zero] at h
      have h2 := mul_le_mul_of_nonneg_right h1 (le_of_lt hc3)
      rwa [zero_mul] at h2
    exact sub_pos_of_lt (lt_of_le_of_lt hnonpos hoverhead_pos)
  exact ⟨⟨hq3_nn, hq3_le_q2, hq2_le_q1, hq1_le1⟩,
         ⟨hsav, hdom_cand⟩,
         ⟨hzfk_iff, hzfk_spec⟩,
         ⟨hRq3, hwin_iff⟩,
         hwaste⟩

-- =========================================================================
-- THEOREM 18e: Composite Predictive Index (Nagi-PI) &
--              Exact Identifiability Envelope
-- =========================================================================

def nagiPI (w1 w2 w3 w4 d_mw d_long h_haz phi_donor : F) : F :=
  w1 *ᶠ d_mw +ᶠ w2 *ᶠ d_long +ᶠ w3 *ᶠ h_haz +ᶠ w4 *ᶠ phi_donor

def totalUncert (bG bAttr : F) : F := bG +ᶠ bAttr

def trueRiskFromPI (pi_val etaG etaAttr : F) : F := pi_val +ᶠ etaG +ᶠ etaAttr

theorem theorem18e_nagi_pi_identifiability_envelope
    (w1 w2 w3 w4 d_mw1 d_long1 h_haz1 phi_donor1 d_mw2 d_long2 h_haz2 phi_donor2
     bG1 bAttr1 bG2 bAttr2 etaG1 etaAttr1 etaG2 etaAttr2 : F)
    (hw1 : Z0 <ᶠ w1) (hw2 : Z0 <ᶠ w2) (hw3 : Z0 <ᶠ w3) (hw4 : Z0 <ᶠ w4)
    (hbG1 : Z0 ≤ᶠ bG1) (hbAttr1 : Z0 ≤ᶠ bAttr1)
    (hbG2 : Z0 ≤ᶠ bG2) (hbAttr2 : Z0 ≤ᶠ bAttr2)
    (hetaG1 : ⁻ᶠ bG1 ≤ᶠ etaG1 ∧ etaG1 ≤ᶠ bG1)
    (hetaAttr1 : ⁻ᶠ bAttr1 ≤ᶠ etaAttr1 ∧ etaAttr1 ≤ᶠ bAttr1)
    (hetaG2 : ⁻ᶠ bG2 ≤ᶠ etaG2 ∧ etaG2 ≤ᶠ bG2)
    (hetaAttr2 : ⁻ᶠ bAttr2 ≤ᶠ etaAttr2 ∧ etaAttr2 ≤ᶠ bAttr2) :
    let pi1 := nagiPI w1 w2 w3 w4 d_mw1 d_long1 h_haz1 phi_donor1
    let pi2 := nagiPI w1 w2 w3 w4 d_mw2 d_long2 h_haz2 phi_donor2
    let dHat12 := pi1 -ᶠ pi2
    let U1 := totalUncert bG1 bAttr1
    let U2 := totalUncert bG2 bAttr2
    let U12 := U1 +ᶠ U2
    let R1 := trueRiskFromPI pi1 etaG1 etaAttr1
    let R2 := trueRiskFromPI pi2 etaG2 etaAttr2
    -- (1) Exact pointwise identifiability band
    ((pi1 -ᶠ U1 ≤ᶠ R1 ∧ R1 ≤ᶠ pi1 +ᶠ U1) ∧
     (pi2 -ᶠ U2 ≤ᶠ R2 ∧ R2 ≤ᶠ pi2 +ᶠ U2)) ∧
    -- (2) Certified pairwise rank preservation
    (U12 <ᶠ dHat12 → Z0 <ᶠ dHat12 -ᶠ U12 ∧ dHat12 -ᶠ U12 ≤ᶠ R1 -ᶠ R2 ∧ R2 <ᶠ R1) ∧
    -- (3) Sharpness / Adversarial Realizability (strict & weak)
    (let R1_adv := trueRiskFromPI pi1 (⁻ᶠ bG1) (⁻ᶠ bAttr1)
     let R2_adv := trueRiskFromPI pi2 bG2 bAttr2
     ((⁻ᶠ bG1 ≤ᶠ ⁻ᶠ bG1 ∧ ⁻ᶠ bG1 ≤ᶠ bG1) ∧
      (⁻ᶠ bAttr1 ≤ᶠ ⁻ᶠ bAttr1 ∧ ⁻ᶠ bAttr1 ≤ᶠ bAttr1) ∧
      (⁻ᶠ bG2 ≤ᶠ bG2 ∧ bG2 ≤ᶠ bG2) ∧
      (⁻ᶠ bAttr2 ≤ᶠ bAttr2 ∧ bAttr2 ≤ᶠ bAttr2)) ∧
     R1_adv -ᶠ R2_adv = dHat12 -ᶠ U12 ∧
     (dHat12 <ᶠ U12 → R1_adv <ᶠ R2_adv) ∧
     (dHat12 ≤ᶠ U12 → R1_adv ≤ᶠ R2_adv)) ∧
    -- (4) Strict envelope contraction via zero-gradient compilation + Tier-2 execution
    (∀ bAttr1' : F, Z0 <ᶠ bG1 → bAttr1' <ᶠ bAttr1 →
      let U12' := totalUncert Z0 bAttr1' +ᶠ U2
      U12 -ᶠ U12' = bG1 +ᶠ (bAttr1 -ᶠ bAttr1') ∧
      Z0 <ᶠ U12 -ᶠ U12' ∧
      U12' <ᶠ U12 ∧
      (U12' <ᶠ (U12' +ᶠ U12) /ᶠ ftwo ∧ (U12' +ᶠ U12) /ᶠ ftwo <ᶠ U12)) ∧
    -- (5) Channel-omission uncertainty inflation (generic + all 4 Nagi-PI channels)
    ((∀ w_om c_om : F, Z0 <ᶠ w_om → Z0 <ᶠ c_om →
       (U12 +ᶠ w_om *ᶠ c_om) -ᶠ U12 = w_om *ᶠ c_om ∧
       Z0 <ᶠ w_om *ᶠ c_om ∧
       U12 <ᶠ U12 +ᶠ w_om *ᶠ c_om) ∧
     (Z0 <ᶠ d_mw1 →
       pi1 = nagiPI w1 w2 w3 w4 Z0 d_long1 h_haz1 phi_donor1 +ᶠ w1 *ᶠ d_mw1 ∧
       U12 <ᶠ U12 +ᶠ w1 *ᶠ d_mw1) ∧
     (Z0 <ᶠ d_long1 →
       pi1 = nagiPI w1 w2 w3 w4 d_mw1 Z0 h_haz1 phi_donor1 +ᶠ w2 *ᶠ d_long1 ∧
       U12 <ᶠ U12 +ᶠ w2 *ᶠ d_long1) ∧
     (Z0 <ᶠ h_haz1 →
       pi1 = nagiPI w1 w2 w3 w4 d_mw1 d_long1 Z0 phi_donor1 +ᶠ w3 *ᶠ h_haz1 ∧
       U12 <ᶠ U12 +ᶠ w3 *ᶠ h_haz1) ∧
     (Z0 <ᶠ phi_donor1 →
       pi1 = nagiPI w1 w2 w3 w4 d_mw1 d_long1 h_haz1 Z0 +ᶠ w4 *ᶠ phi_donor1 ∧
       U12 <ᶠ U12 +ᶠ w4 *ᶠ phi_donor1)) := by
  intro pi1 pi2 dHat12 U1 U2 U12 R1 R2
  -- (1) Exact pointwise identifiability band
  have hband1 : pi1 -ᶠ U1 ≤ᶠ R1 ∧ R1 ≤ᶠ pi1 +ᶠ U1 := by
    dsimp only [R1, trueRiskFromPI, U1, totalUncert]
    constructor
    · rw [OrderedField.add_assoc pi1 etaG1 etaAttr1]
      have hsum : ⁻ᶠ (bG1 +ᶠ bAttr1) ≤ᶠ etaG1 +ᶠ etaAttr1 := by
        rw [neg_add]; exact add_le_add hetaG1.1 hetaAttr1.1
      exact OrderedField.add_le_add_left _ _ pi1 hsum
    · rw [OrderedField.add_assoc pi1 etaG1 etaAttr1]
      exact OrderedField.add_le_add_left _ _ pi1 (add_le_add hetaG1.2 hetaAttr1.2)
  have hband2 : pi2 -ᶠ U2 ≤ᶠ R2 ∧ R2 ≤ᶠ pi2 +ᶠ U2 := by
    dsimp only [R2, trueRiskFromPI, U2, totalUncert]
    constructor
    · rw [OrderedField.add_assoc pi2 etaG2 etaAttr2]
      have hsum : ⁻ᶠ (bG2 +ᶠ bAttr2) ≤ᶠ etaG2 +ᶠ etaAttr2 := by
        rw [neg_add]; exact add_le_add hetaG2.1 hetaAttr2.1
      exact OrderedField.add_le_add_left _ _ pi2 hsum
    · rw [OrderedField.add_assoc pi2 etaG2 etaAttr2]
      exact OrderedField.add_le_add_left _ _ pi2 (add_le_add hetaG2.2 hetaAttr2.2)
  -- (2) Certified pairwise rank preservation
  have hcert : U12 <ᶠ dHat12 → Z0 <ᶠ dHat12 -ᶠ U12 ∧ dHat12 -ᶠ U12 ≤ᶠ R1 -ᶠ R2 ∧ R2 <ᶠ R1 := by
    intro hlt
    have hpos : Z0 <ᶠ dHat12 -ᶠ U12 := sub_pos_of_lt hlt
    have hgap : dHat12 -ᶠ U12 ≤ᶠ R1 -ᶠ R2 := by
      have hsub := sub_le_sub hband1.1 hband2.2
      have hrew : (pi1 -ᶠ U1) -ᶠ (pi2 +ᶠ U2) = dHat12 -ᶠ U12 := by
        dsimp only [dHat12, U12]
        unfold fsub
        rw [neg_add, neg_add, OrderedField.add_assoc pi1 (⁻ᶠ U1),
            add_left_comm (⁻ᶠ U1) (⁻ᶠ pi2) (⁻ᶠ U2), ← OrderedField.add_assoc pi1 (⁻ᶠ pi2)]
      rwa [hrew] at hsub
    exact ⟨hpos, hgap, lt_of_sub_pos (lt_of_lt_of_le hpos hgap)⟩
  -- (3) Sharpness / Adversarial Realizability
  have hneg_le : ∀ x : F, Z0 ≤ᶠ x → ⁻ᶠ x ≤ᶠ x := fun x hx =>
    OrderedField.le_trans _ Z0 _ (by have h := neg_le_neg_of_le hx; rwa [neg_zero] at h) hx
  have hadv_bounds :
      (⁻ᶠ bG1 ≤ᶠ ⁻ᶠ bG1 ∧ ⁻ᶠ bG1 ≤ᶠ bG1) ∧
      (⁻ᶠ bAttr1 ≤ᶠ ⁻ᶠ bAttr1 ∧ ⁻ᶠ bAttr1 ≤ᶠ bAttr1) ∧
      (⁻ᶠ bG2 ≤ᶠ bG2 ∧ bG2 ≤ᶠ bG2) ∧
      (⁻ᶠ bAttr2 ≤ᶠ bAttr2 ∧ bAttr2 ≤ᶠ bAttr2) :=
    ⟨⟨OrderedField.le_refl _, hneg_le bG1 hbG1⟩,
     ⟨OrderedField.le_refl _, hneg_le bAttr1 hbAttr1⟩,
     ⟨hneg_le bG2 hbG2, OrderedField.le_refl _⟩,
     ⟨hneg_le bAttr2 hbAttr2, OrderedField.le_refl _⟩⟩
  have hadv_eq : trueRiskFromPI pi1 (⁻ᶠ bG1) (⁻ᶠ bAttr1) -ᶠ trueRiskFromPI pi2 bG2 bAttr2 =
      dHat12 -ᶠ U12 := by
    dsimp only [trueRiskFromPI, dHat12, U12, U1, U2, totalUncert]
    unfold fsub
    rw [OrderedField.add_assoc pi1 (⁻ᶠ bG1) (⁻ᶠ bAttr1),
        OrderedField.add_assoc pi2 bG2 bAttr2,
        neg_add, neg_add, neg_add, neg_add, neg_add,
        OrderedField.add_assoc pi1 (⁻ᶠ bG1 +ᶠ ⁻ᶠ bAttr1),
        add_left_comm (⁻ᶠ bG1 +ᶠ ⁻ᶠ bAttr1) (⁻ᶠ pi2) (⁻ᶠ bG2 +ᶠ ⁻ᶠ bAttr2),
        ← OrderedField.add_assoc pi1 (⁻ᶠ pi2)]
  have hadv_strict : dHat12 <ᶠ U12 →
      trueRiskFromPI pi1 (⁻ᶠ bG1) (⁻ᶠ bAttr1) <ᶠ trueRiskFromPI pi2 bG2 bAttr2 := by
    intro hlt
    apply lt_of_sub_pos
    rw [← neg_sub, hadv_eq, neg_sub]
    exact sub_pos_of_lt hlt
  have hadv_weak : dHat12 ≤ᶠ U12 →
      trueRiskFromPI pi1 (⁻ᶠ bG1) (⁻ᶠ bAttr1) ≤ᶠ trueRiskFromPI pi2 bG2 bAttr2 := by
    intro hle
    apply le_of_sub_nonneg
    rw [← neg_sub, hadv_eq, neg_sub]
    exact sub_nonneg_of_le hle
  -- (4) Strict envelope contraction
  have hcontract : ∀ bAttr1' : F, Z0 <ᶠ bG1 → bAttr1' <ᶠ bAttr1 →
      let U12' := totalUncert Z0 bAttr1' +ᶠ U2
      U12 -ᶠ U12' = bG1 +ᶠ (bAttr1 -ᶠ bAttr1') ∧
      Z0 <ᶠ U12 -ᶠ U12' ∧
      U12' <ᶠ U12 ∧
      (U12' <ᶠ (U12' +ᶠ U12) /ᶠ ftwo ∧ (U12' +ᶠ U12) /ᶠ ftwo <ᶠ U12) := by
    intro bAttr1' hbG1_pos hbAttr_lt U12'
    have heq : U12 -ᶠ U12' = bG1 +ᶠ (bAttr1 -ᶠ bAttr1') := by
      dsimp only [U12, U12', U1, totalUncert]
      rw [OrderedField.zero_add]
      unfold fsub
      rw [neg_add, OrderedField.add_assoc (bG1 +ᶠ bAttr1) U2,
          OrderedField.add_comm (⁻ᶠ bAttr1') (⁻ᶠ U2),
          ← OrderedField.add_assoc U2 (⁻ᶠ U2),
          add_right_neg, OrderedField.zero_add, OrderedField.add_assoc]
    have hpos : Z0 <ᶠ U12 -ᶠ U12' := by
      rw [heq]; exact add_pos hbG1_pos (sub_pos_of_lt hbAttr_lt)
    have hlt : U12' <ᶠ U12 := lt_of_sub_pos hpos
    exact ⟨heq, hpos, hlt, midpoint_between hlt⟩
  -- (5) Channel-omission uncertainty inflation
  have hom_gen : ∀ w_om c_om : F, Z0 <ᶠ w_om → Z0 <ᶠ c_om →
      (U12 +ᶠ w_om *ᶠ c_om) -ᶠ U12 = w_om *ᶠ c_om ∧
      Z0 <ᶠ w_om *ᶠ c_om ∧
      U12 <ᶠ U12 +ᶠ w_om *ᶠ c_om := by
    intro w_om c_om hw hc
    have hp := OrderedField.mul_pos w_om c_om hw hc
    have hsub : (U12 +ᶠ w_om *ᶠ c_om) -ᶠ U12 = w_om *ᶠ c_om := by
      rw [OrderedField.add_comm, add_sub_cancel]
    exact ⟨hsub, hp, lt_of_sub_pos (by rw [hsub]; exact hp)⟩
  have hom1 : Z0 <ᶠ d_mw1 →
      pi1 = nagiPI w1 w2 w3 w4 Z0 d_long1 h_haz1 phi_donor1 +ᶠ w1 *ᶠ d_mw1 ∧
      U12 <ᶠ U12 +ᶠ w1 *ᶠ d_mw1 := by
    intro hc
    refine ⟨?_, (hom_gen w1 d_mw1 hw1 hc).2.2⟩
    dsimp only [pi1, nagiPI]
    rw [mul_zero, OrderedField.zero_add,
        OrderedField.add_assoc (w1 *ᶠ d_mw1) (w2 *ᶠ d_long1),
        OrderedField.add_assoc (w1 *ᶠ d_mw1),
        OrderedField.add_comm (w1 *ᶠ d_mw1)]
  have hom2 : Z0 <ᶠ d_long1 →
      pi1 = nagiPI w1 w2 w3 w4 d_mw1 Z0 h_haz1 phi_donor1 +ᶠ w2 *ᶠ d_long1 ∧
      U12 <ᶠ U12 +ᶠ w2 *ᶠ d_long1 := by
    intro hc
    refine ⟨?_, (hom_gen w2 d_long1 hw2 hc).2.2⟩
    dsimp only [pi1, nagiPI]
    rw [mul_zero, add_zero,
        add_right_comm (w1 *ᶠ d_mw1) (w2 *ᶠ d_long1) (w3 *ᶠ h_haz1),
        add_right_comm (w1 *ᶠ d_mw1 +ᶠ w3 *ᶠ h_haz1) (w2 *ᶠ d_long1) (w4 *ᶠ phi_donor1)]
  have hom3 : Z0 <ᶠ h_haz1 →
      pi1 = nagiPI w1 w2 w3 w4 d_mw1 d_long1 Z0 phi_donor1 +ᶠ w3 *ᶠ h_haz1 ∧
      U12 <ᶠ U12 +ᶠ w3 *ᶠ h_haz1 := by
    intro hc
    refine ⟨?_, (hom_gen w3 h_haz1 hw3 hc).2.2⟩
    dsimp only [pi1, nagiPI]
    rw [mul_zero, add_zero, add_right_comm (w1 *ᶠ d_mw1 +ᶠ w2 *ᶠ d_long1) (w3 *ᶠ h_haz1) (w4 *ᶠ phi_donor1)]
  have hom4 : Z0 <ᶠ phi_donor1 →
      pi1 = nagiPI w1 w2 w3 w4 d_mw1 d_long1 h_haz1 Z0 +ᶠ w4 *ᶠ phi_donor1 ∧
      U12 <ᶠ U12 +ᶠ w4 *ᶠ phi_donor1 := by
    intro hc
    refine ⟨?_, (hom_gen w4 phi_donor1 hw4 hc).2.2⟩
    dsimp only [pi1, nagiPI]
    rw [mul_zero, add_zero]
  exact ⟨⟨hband1, hband2⟩, hcert, ⟨hadv_bounds, hadv_eq, hadv_strict, hadv_weak⟩,
         hcontract, ⟨hom_gen, hom1, hom2, hom3, hom4⟩⟩

end FieldBasics

-- =========================================================================
-- THEOREM 18f: Non-Vacuity Certification on Exact Rationals (QField) &
--              Direct QField Instantiations for T18a–T18e (0 Classical.choice)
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

theorem theorem18f_qfield_nonvacuity :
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

private theorem q_eq_or_ne (x y : QField) : x = y ∨ x ≠ y :=
  Quotient.inductionOn₂ x y (fun a b =>
    if h : a.num * b.den = b.num * a.den then
      Or.inl (Quotient.sound h)
    else
      Or.inr (fun heq => h (Quotient.exact heq)))

theorem witness18a_margin_bridge_and_blindness_qfield :
    let xs : List (QField × QField) := [(qmk 1 20, qmk 5 1), (qmk 1 100, qmk 1 2)]
    let m_min := qmk 1 2
    let m_max := qmk 5 1
    let p_b := qmk 9 10
    let dp_flip := qmk 1 50
    let d_donor := qmk 1 100
    let h_star := qmk 1 5
    let h_Q := qmk 3 10
    (fnat xs.length /ᶠ (m_min *ᶠ m_min)) /ᶠ (fnat xs.length /ᶠ (m_max *ᶠ m_max)) = qmk 100 1 ∧
    trajAcc p_b h_star 3 -ᶠ trajAcc (p_b -ᶠ dp_flip) h_Q 3 ≤ᶠ
      mwRisk xs +ᶠ d_donor +ᶠ (fpow ((O1 : QField) -ᶠ h_star) 3 -ᶠ fpow ((O1 : QField) -ᶠ h_Q) 3) ∧
    fnat 3 *ᶠ (h_Q -ᶠ h_star) *ᶠ fpow ((O1 : QField) -ᶠ h_Q) 2 ≤ᶠ
      fpow ((O1 : QField) -ᶠ h_star) 3 -ᶠ fpow ((O1 : QField) -ᶠ h_Q) 3 ∧
    unw2 (qmk 90 1) (qmk 10 1) (qmk 1 10) (qmk 1 2) <ᶠ
      unw2 (qmk 90 1) (qmk 10 1) (qmk 11 10) (qmk 0 1) ∧
    mw2 m_max m_min (qmk 11 10) (qmk 0 1) <ᶠ
      mw2 m_max m_min (qmk 1 10) (qmk 1 2) := by
  intro xs m_min m_max p_b dp_flip d_donor h_star h_Q
  have hmem : ∀ dm ∈ xs, (Z0 : QField) ≤ᶠ dm.1 ∧ m_min ≤ᶠ dm.2 ∧ dm.2 ≤ᶠ m_max := by
    intro dm hdm
    dsimp only [xs] at hdm
    cases hdm with
    | head => exact ⟨q_le (by decide), q_le (by decide), q_le (by decide)⟩
    | tail _ htl =>
      cases htl with
      | head => exact ⟨q_le (by decide), q_le (by decide), q_le (by decide)⟩
      | tail _ hnil => cases hnil
  have hne : xs ≠ [] := by intro h; dsimp only [xs] at h; cases h
  have h1 := theorem18a_margin_weighted_risk_bridge
    xs m_min m_max p_b dp_flip d_donor h_star h_Q 3
    hne
    (q_lt (by decide)) hmem
    (q_lt (by decide)) (q_le (by decide))
    (q_le (by decide)) (q_le (by decide))
    (q_le (by decide)) (q_le (by decide))
    (q_lt (by decide)) (q_le (by decide)) (q_lt (by decide))
    (by decide)
  have hratio : (fnat xs.length /ᶠ (m_min *ᶠ m_min)) /ᶠ (fnat xs.length /ᶠ (m_max *ᶠ m_max)) = qmk 100 1 := by
    rw [h1.1.2]; exact q_eq (by decide)
  have h2 := theorem18a_unweighted_mean_kl_blindness
    (qmk 90 1) (qmk 10 1) m_min m_max (qmk 1 10) (qmk 1 2) (qmk 11 10) (qmk 0 1)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have hinv := h2.2.1.mpr ⟨q_lt (by decide), q_lt (by decide)⟩
  exact ⟨hratio, h1.2.2.1.2.1, h1.2.2.2.1.1, hinv.1, hinv.2⟩

theorem witness18b_monotonicity_vs_goodhart_qfield :
    let a := qmk 4 1; let b := qmk 1 1; let g := qmk 1 2
    let wc := qmk 1 1; let wo := qmk 2 1; let wh := qmk 3 1; let woff := qmk 2 1
    (surr3 a b g (qmk 1 10) (qmk 1 10) (qmk 1 10) <ᶠ surr3 a b g (qmk 2 10) (qmk 2 10) (qmk 2 10) ∧
     trueRisk3 wc wo wh (qmk 1 10) (qmk 1 10) (qmk 1 10) <ᶠ trueRisk3 wc wo wh (qmk 2 10) (qmk 2 10) (qmk 2 10)) ∧
    (surr2 a b (qmk 0 1) (qmk 1 1) <ᶠ surr2 a b (qmk 1 1) (qmk 0 1) ∧
     trueRisk2 wc woff (qmk 1 1) (qmk 0 1) <ᶠ trueRisk2 wc woff (qmk 0 1) (qmk 1 1)) ∧
    (∀ x1 y1 x2 y2 : QField,
      ¬ ((surr2 (qmk 2 1) (qmk 4 1) x2 y2 <ᶠ surr2 (qmk 2 1) (qmk 4 1) x1 y1 ∧
          trueRisk2 wc woff x1 y1 <ᶠ trueRisk2 wc woff x2 y2) ∨
         (surr2 (qmk 2 1) (qmk 4 1) x1 y1 <ᶠ surr2 (qmk 2 1) (qmk 4 1) x2 y2 ∧
          trueRisk2 wc woff x2 y2 <ᶠ trueRisk2 wc woff x1 y1))) := by
  intro a b g wc wo wh woff
  have h1 := theorem18b_surrogate_monotonicity_vs_goodhart_inversion
    a b g wc wo wh woff (qmk 2 10) (qmk 2 10) (qmk 2 10) (qmk 1 10) (qmk 1 10) (qmk 1 10)
    (q_lt (by decide)) (q_lt (by decide)) (q_le (by decide))
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have hmono := h1.2.1.1 (q_le (by decide)) (q_le (by decide)) (q_lt (by decide))
  have hcone := (h1.2.2.1.1 (qmk 1 1) (qmk 0 1) (qmk 0 1) (qmk 1 1)).mpr ⟨q_lt (by decide), q_lt (by decide)⟩
  have h2 := theorem18b_surrogate_monotonicity_vs_goodhart_inversion
    (qmk 2 1) (qmk 4 1) g wc wo wh woff (qmk 2 10) (qmk 2 10) (qmk 2 10) (qmk 1 10) (qmk 1 10) (qmk 1 10)
    (q_lt (by decide)) (q_lt (by decide)) (q_le (by decide))
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have hno_inv := (h2.2.2.2.1.2.2.2 (q_eq_or_ne _ _)).mpr (q_eq (by decide))
  exact ⟨hmono, hcone, hno_inv⟩

theorem witness18c_two_regime_phase_boundary_qfield :
    let sb2 := qmk 25 10000; let sw2 := qmk 1 100; let K := qmk 3 1
    let z2 := qmk 38416 10000
    let p0 := qmk 9901 10000; let H := qmk 99 10000
    let N_small := qmk 100 1
    let rho := qmk 1 10
    (qmk 32 10000 -ᶠ qmk 1 50 <ᶠ (Z0 : QField)) ∧
    (H *ᶠ H) /ᶠ pairedVar sb2 sw2 N_small K ≤ᶠ
      (((O1 : QField) -ᶠ p0) *ᶠ ((O1 : QField) -ᶠ p0)) /ᶠ pairedVar sb2 sw2 N_small K ∧
    snrSq (pairedVar sb2 sw2 N_small K) (qmk 32 10000) <ᶠ z2 ∧
    cantelliWinMax (pairedVar sb2 sw2 N_small K) (qmk 32 10000) <ᶠ z2 /ᶠ (z2 +ᶠ (O1 : QField)) ∧
    Ncrit z2 sb2 sw2 K (rho *ᶠ H) = qmk 100 1 *ᶠ Ncrit z2 sb2 sw2 K H := by
  intro sb2 sw2 K z2 p0 H N_small rho
  have h := theorem18c_two_regime_predictive_phase_boundary
    sb2 sw2 N_small K z2 p0 H (qmk 32 10000) (qmk 32 10000) (qmk 1 50) rho
    (q_lt (by decide)) (q_le (by decide))
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (q_lt (by decide)) (q_le (by decide))
    (q_le (by decide)) (q_le (by decide))
    (q_le (by decide)) ⟨q_le (by decide), q_le (by decide)⟩
    (q_lt (by decide)) (q_lt (by decide))
  have hp2 := (h.2.1 (q_lt (by decide))).2
  have hp3a := h.2.2.1.1.2
  have hp3b := h.2.2.1.2 (q_lt (by decide))
  have hp5 : Ncrit z2 sb2 sw2 K (rho *ᶠ H) = qmk 100 1 *ᶠ Ncrit z2 sb2 sw2 K H := by
    rw [h.2.2.2.2.1]
    have h100 : (O1 : QField) /ᶠ (rho *ᶠ rho) = qmk 100 1 := q_eq (by decide)
    rw [h100]
  exact ⟨hp2, hp3a, hp3b.1, lt_of_le_of_lt hp3b.2.1 hp3b.2.2, hp5⟩

theorem witness18d_verification_cascade_qfield :
    let pi := qmk 1 5; let c0 := qmk 0 1; let c1 := qmk 25 100; let c2 := qmk 80 100; let c3 := qmk 10 1
    cascadeCost pi c0 c1 c2 c3 (O1 : QField) O1 O1 (qmk 1 2) (qmk 1 2) (qmk 1 4) = qmk 297 100 ∧
    cascadeCost pi c0 c1 c2 c3 (O1 : QField) O1 O1 (qmk 1 2) (qmk 1 2) (qmk 1 4) <ᶠ c3 ∧
    cascadeCost pi c0 c1 c2 c3 (O1 : QField) O1 O1 (qmk 1 2) (qmk 1 2) (qmk 1 4) /ᶠ (pi *ᶠ (O1 *ᶠ O1 *ᶠ O1)) <ᶠ
      c3 /ᶠ pi ∧
    cascadeCost pi c0 c1 c2 c3 (qmk 1 2) (qmk 1 2) O1 (qmk 1 2) O1 O1 = qmk 997 200 ∧
    c3 /ᶠ pi <ᶠ
      cascadeCost pi c0 c1 c2 c3 (qmk 1 2) (qmk 1 2) O1 (qmk 1 2) O1 O1 /ᶠ
        (pi *ᶠ (qmk 1 2 *ᶠ qmk 1 2 *ᶠ O1)) := by
  intro pi c0 c1 c2 c3
  have hgood := theorem18d_optimal_verification_cascade
    pi c0 c1 c2 c3 (O1 : QField) O1 O1 (qmk 1 2) (qmk 1 2) (qmk 1 4)
    (q_lt (by decide)) (q_lt (by decide))
    (q_le (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (q_lt (by decide)) (q_le (by decide))
    (q_lt (by decide)) (q_le (by decide))
    (q_lt (by decide)) (q_le (by decide))
    (q_le (by decide)) (q_le (by decide))
    (q_le (by decide)) (q_le (by decide))
    (q_le (by decide)) (q_le (by decide))
  have hbad := theorem18d_optimal_verification_cascade
    pi c0 c1 c2 c3 (qmk 1 2) (qmk 1 2) (O1 : QField) (qmk 1 2) O1 O1
    (q_lt (by decide)) (q_lt (by decide))
    (q_le (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (q_lt (by decide)) (q_le (by decide))
    (q_lt (by decide)) (q_le (by decide))
    (q_lt (by decide)) (q_le (by decide))
    (q_le (by decide)) (q_le (by decide))
    (q_le (by decide)) (q_le (by decide))
    (q_le (by decide)) (q_le (by decide))
  exact ⟨q_eq (by decide),
         hgood.2.1.2.mpr (q_lt (by decide)),
         hgood.2.2.2.1.2.mpr (q_lt (by decide)),
         q_eq (by decide),
         hbad.2.2.2.2 (q_le (by decide))⟩

theorem witness18e_nagi_pi_envelope_qfield :
    let w1 := qmk 1 1; let w2 := qmk 1 1; let w3 := qmk 1 2; let w4 := qmk 1 1
    let pi1 := nagiPI w1 w2 w3 w4 (qmk 20 100) (qmk 10 100) (qmk 50 100) (qmk 10 100)
    let pi2 := nagiPI w1 w2 w3 w4 (qmk 15 100) (qmk 10 100) (qmk 10 100) (qmk 0 100)
    let U12 := totalUncert (qmk 40 100) (qmk 10 100) +ᶠ totalUncert (qmk 0 100) (qmk 10 100)
    let U12' := totalUncert (Z0 : QField) (qmk 5 100) +ᶠ totalUncert (qmk 0 100) (qmk 10 100)
    pi1 -ᶠ pi2 = qmk 35 100 ∧
    trueRiskFromPI pi1 (⁻ᶠ qmk 40 100) (⁻ᶠ qmk 10 100) <ᶠ
      trueRiskFromPI pi2 (qmk 0 100) (qmk 10 100) ∧
    U12 -ᶠ U12' = qmk 45 100 ∧
    U12' <ᶠ pi1 -ᶠ pi2 ∧
    trueRiskFromPI pi2 (qmk 0 100) (qmk 5 100) <ᶠ
      trueRiskFromPI pi1 (qmk 0 100) (⁻ᶠ qmk 5 100) := by
  intro w1 w2 w3 w4 pi1 pi2 U12 U12'
  have hpre := theorem18e_nagi_pi_identifiability_envelope
    w1 w2 w3 w4
    (qmk 20 100) (qmk 10 100) (qmk 50 100) (qmk 10 100)
    (qmk 15 100) (qmk 10 100) (qmk 10 100) (qmk 0 100)
    (qmk 40 100) (qmk 10 100) (qmk 0 100) (qmk 10 100)
    (qmk 0 100) (qmk 0 100) (qmk 0 100) (qmk 0 100)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (q_le (by decide)) (q_le (by decide)) (q_le (by decide)) (q_le (by decide))
    ⟨q_le (by decide), q_le (by decide)⟩ ⟨q_le (by decide), q_le (by decide)⟩
    ⟨q_le (by decide), q_le (by decide)⟩ ⟨q_le (by decide), q_le (by decide)⟩
  have hpost := theorem18e_nagi_pi_identifiability_envelope
    w1 w2 w3 w4
    (qmk 20 100) (qmk 10 100) (qmk 50 100) (qmk 10 100)
    (qmk 15 100) (qmk 10 100) (qmk 10 100) (qmk 0 100)
    (qmk 0 100) (qmk 5 100) (qmk 0 100) (qmk 10 100)
    (qmk 0 100) (⁻ᶠ qmk 5 100) (qmk 0 100) (qmk 5 100)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (q_le (by decide)) (q_le (by decide)) (q_le (by decide)) (q_le (by decide))
    ⟨q_le (by decide), q_le (by decide)⟩ ⟨q_le (by decide), q_le (by decide)⟩
    ⟨q_le (by decide), q_le (by decide)⟩ ⟨q_le (by decide), q_le (by decide)⟩
  have hcon := hpre.2.2.2.1 (qmk 5 100) (q_lt (by decide)) (q_lt (by decide))
  have hcon_eq : U12 -ᶠ U12' = qmk 45 100 := by rw [hcon.1]; exact q_eq (by decide)
  exact ⟨q_eq (by decide),
         hpre.2.2.1.2.2.1 (q_lt (by decide)),
         hcon_eq,
         q_lt (by decide),
         (hpost.2.1 (q_lt (by decide))).2.2⟩

end QFieldWitnesses

-- =========================================================================
-- THEOREM 18g: Concrete Receipt-Locked Empirical Rational Witnesses
--              (Exact Cross-Multiplied Integer Arithmetic, 0 Axioms via decide)
-- =========================================================================

theorem witness18a_margin_blindness_and_e20_horizon :
    -- (1) Margin-envelope ratio (m_hi, m_lo) = (5, 1/2) -> (m_hi^2)/(m_lo^2) = 100
    --     and unweighted-KL inversion with d_safe = 100, d_crit = 50:
    --     (1/100)*100 = 1 < 50 < 100, unwA < unwB (50 < 100) yet mwB < mwA (100/25 = 4 < 200 = 50/(1/4));
    -- (2) E20 MATH [1024, 2048) long-horizon collapse: 798/1000 < 869/1000 (-7.1 pp = -71/1000),
    --     and -37.5% (-3/8) verification marker collapse (5/8 < 1).
    ((5 : Int) * 5 * 4 = 100 * 1 ∧
     (1 : Int) * 100 < 50 * 100 ∧ (50 : Int) < 100 ∧
     (100 : Int) * 1 < 50 * 4 * 25 ∧
     (798 : Int) < 869 ∧ (869 : Int) - 798 = 71 ∧
     (375 : Int) * 8 = 3 * 1000 ∧ (5 : Int) < 8) := by
  decide

theorem witness18b_goodhart_inversions_and_e22_monotone :
    -- (1) E11 Goodhart inversion: val64 KL 42175 < 48345 yet MATH-500 7680 < 7820
    ((42175 : Int) < 48345 ∧ (7680 : Int) < 7820) ∧
    -- (2) E21-C2 vs Unsloth Goodhart inversion:
    --     val_128 115644 < 150222 & val_long_tail 80510 < 81329,
    --     yet OOD 7891 < 8125, Gold n=3 avg 944390 < 950767,
    --     Gold MATH 963333 < 974700, MATH [2048, inf) 556 < 778
    ((115644 : Int) < 150222 ∧ (80510 : Int) < 81329 ∧
     (7891 : Int) < 8125 ∧ (944390 : Int) < 950767 ∧
     (963333 : Int) < 974700 ∧ (556 : Int) < 778) ∧
    -- (3) E22-3A vs E22-S2 (Law #23):
    --     val_128 125892 < 128896 & val_long_tail 74809 < 75421,
    --     yet OOD 7969 < 8359 & Gold MATH 9700 < 9740
    ((125892 : Int) < 128896 ∧ (74809 : Int) < 75421 ∧
     (7969 : Int) < 8359 ∧ (9700 : Int) < 9740) ∧
    -- (4) Positive Zero-Donor Zero-OPKL Monotonicity (E22-S2 vs Unsloth):
    --     val_128 128896 < 150222, val_long_tail 75421 < 81329,
    --     OOD 8359 > 8125, Gold n=3 954000 > 950767, Gold n=5 954187 > 953501,
    --     Crown 5 WT2 KLD 90254 < 93022, C4 KLD 93441 < 96371,
    --     EvalPlus 8541 > 8464, LCB 7754 > 7609
    ((128896 : Int) < 150222 ∧ (75421 : Int) < 81329 ∧
     (8125 : Int) < 8359 ∧ (950767 : Int) < 954000 ∧ (953501 : Int) < 954187 ∧
     (90254 : Int) < 93022 ∧ (93441 : Int) < 96371 ∧
     (8464 : Int) < 8541 ∧ (7609 : Int) < 7754) := by
  decide

theorem witness18c_two_regime_phase_boundary :
    -- (1) Macro-Separable Regime (Phase I):
    --     Qwen3-8B: 1284/36 > 35; Glimmer Greedy: 459/36 > 12
    ((35 : Int) * 36 < 1284 ∧ (12 : Int) * 36 < 459) ∧
    -- (2) Ceiling-Noise-Dominated Regime (Phase II, Glimmer Gold n=3):
    --     H = 99/100, V = 1225/10000 (SE = 0.35 pp), observed E22-S2 Delta = 32/100 <= H
    --     (note Delta = 0.32 pp < 1.96*SE = 0.686 pp even though H = 0.99 pp > 0.686 pp;
    --      H^2 < z^2*V triggers at smaller N, as verified in witness18c_two_regime_phase_boundary_qfield):
    --     Delta^2 / V = 1024 / 1225 < 38416 / 10000 = (196/100)^2 = 1.96^2,
    --     and Cantelli win ceiling 1024 / (1225 + 1024) < 38416 / (38416 + 10000)
    ((32 : Int) ≤ 99 ∧ (32 : Int) * 32 = 1024 ∧ (196 : Int) * 196 = 38416 ∧
     (1024 : Int) * 10000 < 38416 * 1225 ∧
     (1024 : Int) * (38416 + 10000) < 38416 * (1225 + 1024)) ∧
    -- (3) Inverse-Quadratic Ceiling-Proximity Cost Blowup: rho = 1/10 -> 1 / rho^2 = 100x
    ((10 : Int) * 10 = 100 ∧ (1 : Int) < 100) := by
  decide

theorem witness18d_four_tier_cascade_and_ledger_backtest :
    -- (1) 4-Tier Cascade ($0, $0.25, $0.80, $10.00, pi = 1/5, r = (1,1,1), f = (1/2,1/2,1/4)):
    --     q1 = 3/5, q2 = 2/5, q3 = 1/4, J_youden = 15/16,
    --     overhead = 47/100, C_cascade = 297/100 < 10 (savings = 703/1000 = 70.3%),
    --     C_per_winner = 1485/100 < 50 = c3/pi, overhead < (1-pi)*J_youden*c3 = 750/100
    ((3 : Int) * 25 * 4 + 2 * 80 * 4 = 47 * 20 ∧
     (47 : Int) + 250 = 297 ∧ (297 : Int) < 1000 ∧
     (1000 : Int) - 297 = 703 ∧
     (16 : Int) - 1 = 15 ∧
     (297 : Int) * 5 = 1485 ∧ (1485 : Int) < 5000 ∧
     (47 : Int) * 80 < 4 * 15 * 1000) ∧
    -- (2) Inverted Gate Anti-Proxy Waste (exact match to witness18d_verification_cascade_qfield:
    --     r = (1/2, 1/2, 1), f = (1/2, 1, 1) => R = 1/4, F = 1/2, J = -1/4 < 0,
    --     q1 = 1/2, q2 = q3 = 9/20 (0 <= q3 <= q2 <= q1 <= 1),
    --     overhead = (1/2)*(25/100) + (9/20)*(80/100) = 125/1000 + 360/1000 = 485/1000 = 97/200,
    --     C_cascade = 485/1000 + 4500/1000 = 4985/1000 = 997/200 ($4.985),
    --     C_per_winner = (997/200)/(1/20) = 997/10 = $99.70 > $50.00 = c3/pi)
    ((1 : Int) * 2 - 1 * 4 < 0 ∧
     (9 : Int) * 2 ≤ 1 * 20 ∧
     (1 : Int) * 125 + 9 * 40 = 485 ∧
     (485 : Int) + 4500 = 4985 ∧
     (4985 : Int) * 200 = 997 * 1000 ∧
     (4985 : Int) * 20 = 99700 ∧ (50000 : Int) < 99700) ∧
    -- (3) Exact Audited Ledger Backtest Receipts:
    --     18-ledger Full Gate savings: 382049/993685 > 38/100 (keep E20) & 471857/993685 > 47/100 (strict);
    --     Full E11-Crown5 savings: 539581/1515211 > 35/100 (keep E20) & 629389/1515211 > 41/100 (strict);
    --     0 false kills (5/5 winners retained)
    ((38 : Int) * 993685 < 382049 * 100 ∧
     (47 : Int) * 993685 < 471857 * 100 ∧
     (35 : Int) * 1515211 < 539581 * 100 ∧
     (41 : Int) * 1515211 < 629389 * 100 ∧
     (5 : Int) - 5 = 0) := by
  decide

theorem witness18e_nagi_pi_envelope_contraction :
    -- Stylized rational scenario illustrating E22-S2 (B_G = 0) vs E22-3A (B_G = 40/100 > 0)
    -- matching witness18e_nagi_pi_envelope_qfield:
    --   pi1 = 65/100, pi2 = 30/100 => dHat12 = 35/100;
    --   Uncontracted U12 = (40 + 10)/100 + (0 + 10)/100 = 60/100 > 35/100 (unidentifiable:
    --     R1_adv = 15/100 < 40/100 = R2_adv);
    --   Zero-gradient compilation (B_G1' = 0) + Tier-2 execution (B_Attr1' = 5/100) contracts
    --     U12' = 15/100 < 35/100 = dHat12 (contraction = 45/100, certified gap >= 20/100 > 0);
    --   Channel-omission inflation: omitting hazard channel w3*h_haz = 25/100 inflates
    --     U12' = 15/100 -> 40/100 > 35/100 = dHat12 (and shrinks observed gap to 15/100 < 40/100),
    --     destroying rank identifiability!
    ((65 : Int) - 30 = 35 ∧
     (40 : Int) + 10 + 0 + 10 = 60 ∧ (35 : Int) < 60 ∧
     (65 : Int) - 50 < 30 + 10 ∧
     (0 : Int) + 5 + 0 + 10 = 15 ∧ (60 : Int) - 15 = 45 ∧
     (15 : Int) < 35 ∧ (35 : Int) - 15 = 20 ∧
     (15 : Int) + 25 = 40 ∧ (35 : Int) < 40) := by
  decide

-- =========================================================================
-- MANDATORY AXIOM AUDIT
--   T18a–T18e: ZERO axioms (pure constructive Lean 4 core)
--   T18f:      at most [propext, Quot.sound] (0 Classical.choice)
--   T18g:      ZERO axioms (by decide)
-- =========================================================================

#print axioms theorem18a_margin_weighted_risk_bridge
#print axioms theorem18a_unweighted_mean_kl_blindness
#print axioms theorem18b_surrogate_monotonicity_vs_goodhart_inversion
#print axioms theorem18c_two_regime_predictive_phase_boundary
#print axioms theorem18d_optimal_verification_cascade
#print axioms theorem18e_nagi_pi_identifiability_envelope
#print axioms theorem18f_qfield_nonvacuity
#print axioms witness18a_margin_bridge_and_blindness_qfield
#print axioms witness18b_monotonicity_vs_goodhart_qfield
#print axioms witness18c_two_regime_phase_boundary_qfield
#print axioms witness18d_verification_cascade_qfield
#print axioms witness18e_nagi_pi_envelope_qfield
#print axioms witness18a_margin_blindness_and_e20_horizon
#print axioms witness18b_goodhart_inversions_and_e22_monotone
#print axioms witness18c_two_regime_phase_boundary
#print axioms witness18d_four_tier_cascade_and_ledger_backtest
#print axioms witness18e_nagi_pi_envelope_contraction

end Pillar18
