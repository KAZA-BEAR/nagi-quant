/-
  Pillar22_SBDWR_ShermanMorrison_BlockSchur_InPlace_Quant.lean
  Formal Verification of Pillar XXII — Nagi-SBDWR In-Place Stock-GGUF Quantization:
  Sherman-Morrison MMSE Multi-Sink Shrinkage, Block-Schur Sink-Last Exact Completion &
  Simultaneous DC + Cross-Covariance Absorption, Stock Re-Quantization Activation
  Boundary Law (#30), and Anti-PermPack Superblock Range Blowup Law (#29):

    T22a. `theorem22a_sherman_morrison_mmse_sink_shrinkage`:
          Over any `OrderedField F`, for any `alpha > 0`, `b : F`, and arbitrary shrinkage `gamma : F`,
          with zero-bias multi-sink risk `R(gamma) = (1 - gamma)^2 * b^2 + (gamma^2 * b^2) / alpha`
          and Sherman-Morrison optimal shrinkage `gamma* = alpha / (1 + alpha)`:
          (a) Exact square-completion identity:
              `R(gamma) = b^2 / (1 + alpha) + ((1 + alpha) / alpha) * (gamma - gamma*)^2 * b^2`;
          (b) Global lower bound `b^2 / (1 + alpha) <= R(gamma)` for all `gamma`, achieved with
              equality at `gamma = gamma*` (strictly beaten iff `gamma ≠ gamma*` when `b ≠ 0`);
          (c) Unconditional dominance over zero-bias (`gamma = 0`):
              `R(0) - R(gamma*) = (alpha / (1 + alpha)) * b^2 >= 0` (strict `>` when `b ≠ 0`);
          (d) Unconditional dominance over unshrunk multi-sink (`gamma = 1`):
              `R(1) - R(gamma*) = (1 / (alpha * (1 + alpha))) * b^2 >= 0` (strict `>` when `b ≠ 0`),
              proving `R(gamma*) < R(0) < R(1)` in the low-SNR blowup regime `0 < alpha < 1` where
              unshrunk `R(1) = b^2 / alpha > b^2 = R(0)` explodes.

    T22b. `theorem22b_block_schur_sink_last_exact_completion`:
          Over any `OrderedField F`, for a 2-block partition `(S, R)` (`H_SS > 0`, `H_RR`,
          cross-term `H_RS`, fixed body quantization error `dR`, candidate sink error `dS = qS - wS`,
          exact Block-Schur residual target `dS_star = -(dR * H_RS) / H_SS`, shifted continuous
          sink target `wS_star = wS - (dR * H_RS) / H_SS`):
          (a) Exact quadratic completion:
              `dS^2 * H_SS + 2 * dS * dR * H_RS + dR^2 * H_RR`
              `= (dS - dS_star)^2 * H_SS + dR^2 * (H_RR - H_RS^2 / H_SS)`
              with `(qS - wS) - dS_star = qS - wS_star`;
          (b) Exact Schur-complement dominance: global minimum at `dS = dS_star` with
              `MSE(dS_star) = dR^2 * (H_RR - H_RS^2 / H_SS) <= dR^2 * H_RR`, strictly reducing
              body error by `dR^2 * H_RS^2 / H_SS >= 0` (`>` iff `dR ≠ 0 ∧ H_RS ≠ 0`), AND exact
              2-component (`DC + cov`) split `H_RS = s_RS + mu_R * mu_S` proving `dS_star`
              decomposes additively as `dS_cov + dS_dc`, annihilates both cross-moments
              simultaneously, strictly beats DC-only projection by `dR^2 * s_RS^2 / H_SS`, and
              strictly beats cov-only projection by `dR^2 * (mu_R * mu_S)^2 / H_SS`.

    T22c. `theorem22c_stock_requant_activation_boundary_law` (Boundary Law #30):
          Formalizes why stock re-quantized `Q3c/Q3d` beats `Q1_H` iff body centering + Schur
          gain exceeds discrete sink re-quantization overhead `delta_S_req >= 0`:
          with `E_H = E_body_H` and `E_Q3 = (E_body_H - G_center_schur) + delta_S_req`:
          (i)  Exact iff `E_Q3 < E_H <-> delta_S_req < G_center_schur` (plus tie/loss iff and
               necessary positivity `G_center_schur > 0`);
          (ii) Monotone SNR scaling law: for `G_center_schur = c_dc * E_body_H` and
               `delta_S_req = eps_grid * S_sink`, `E_Q3 < E_H <-> eps_grid * S_sink < c_dc * E_body_H`
               (critical DC-share and body-error thresholds, strict monotonicity of absolute and
               relative gains in `E_body_H` and `c_dc`), explaining why 2-bit `IQ2_XXS` high-DC/
               high-corr layers win `-5.6%..-10.9%` while 4-bit `IQ4_XS` or low-DC `dcTr ~ 3%`
               mid layers favor `Q1_H`.

    T22d. `theorem22d_anti_permpack_superblock_range_law` (Boundary Law #29):
          Formalizes why sorting columns by activation-weighted importance `sigma_j * |w_j|`
          can strictly increase block-scaled GGML quantization MSE across 2-block superblocks
          of 2 weights where each block's step error scales with `max_w_in_block^2`:
          (i)  Forced `sigma * |w|` collision (1 large-`|w|` low-`sigma` + 1 small-`|w|` high-`sigma`
               + 2 background small-`|w|` low-`sigma`): `sigma * |w|` sorting deterministically
               pairs `(w_hi, sigma_lo)` with `(w_lo, sigma_hi)`, incurring exact excess MSE
               `c_q * (w_hi^2 - w_lo^2) * (sigma_hi^2 - sigma_lo^2) > 0` (exact
               `c_q * (w_hi^2 - w_lo^2) * sigma_hi^2` when `sigma_lo = 0`);
          (ii) Homogeneous `|w|` superblock dominance (2 large-`|w|` + 2 small-`|w|`): pairing
               `(w_hi, sigma_lo)` with `(w_lo, sigma_hi)` incurs exact excess MSE
               `c_q * (w_hi^2 - w_lo^2) * (sigma_hi^2 + sigma_lo^2) >= c_q * (w_hi^2 - w_lo^2) * sigma_hi^2 > 0`,
               triggered by `sigma * |w|` sorting whenever `sigma_lo * w_hi < sigma_hi * w_lo`.

    T22e. `theorem22e_qfield_nonvacuity` & direct `QField` instantiations
          (`witness22a_qfield`..`witness22d_qfield`) of ALL 4 headline theorems
          (`[propext, Quot.sound]` only, `0 Classical.choice`).

    T22f. Concrete integer/rational witnesses (`witness22a_...`..`witness22d_...` via `by decide`,
          `0` axioms) grounded in `Muse-Glimmer-1.5-30B` measurements: `alpha = 74` high-SNR
          shrinkage (`-98.67%` DC drop), `alpha = 1/2` blowup cure (`R(1) = 2 > 1 = R(0) > 2/3 = R(gamma*)`),
          Block-Schur simultaneous DC + cov absorption, `L12 attn_output IQ2_XXS` `-10.9%` & `-5.6%`
          wins vs `dcTr = 3%` & 4-bit `IQ4_XS` reversal, and Anti-PermPack `> +10%` range blowup.

  Zero external dependencies (pure Lean 4.37.1 core), zero `sorry`, zero `admit`,
  zero custom axioms, ZERO axioms in ALL abstract theorems (`T22a–T22d`),
  ZERO `Classical.choice` in ALL `QField` instantiations (`T22e`),
  and ZERO axioms in ALL concrete witnesses (`T22f`).
-/

set_option linter.unusedVariables true

namespace Pillar22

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

private theorem add_sub_cancel_left (a b : F) : (a +ᶠ b) -ᶠ a = b := by
  rw [OrderedField.add_comm a b, add_sub_cancel]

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

private theorem add_sub_assoc (a b c : F) : a +ᶠ (b -ᶠ c) = (a +ᶠ b) -ᶠ c := by
  unfold fsub; exact (OrderedField.add_assoc a b (⁻ᶠ c)).symm

private theorem sub_add_comm (a b c : F) : (a -ᶠ b) +ᶠ c = (a +ᶠ c) -ᶠ b := by
  unfold fsub; exact add_right_comm a (⁻ᶠ b) c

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

private theorem sq_sub_expand (u v : F) :
    (u -ᶠ v) *ᶠ (u -ᶠ v) = u *ᶠ u -ᶠ ftwo *ᶠ u *ᶠ v +ᶠ v *ᶠ v := by
  rw [right_distrib_sub, left_distrib_sub, left_distrib_sub, OrderedField.mul_comm v u,
      ftwo_mul, right_distrib]
  unfold fsub
  rw [neg_add, neg_neg, neg_add, OrderedField.add_assoc (u *ᶠ u),
      ← OrderedField.add_assoc (⁻ᶠ (u *ᶠ v)) (⁻ᶠ (u *ᶠ v)),
      ← OrderedField.add_assoc]

private theorem sq_sub_sq (a b : F) : a *ᶠ a -ᶠ b *ᶠ b = (a -ᶠ b) *ᶠ (a +ᶠ b) := by
  rw [right_distrib_sub, OrderedField.left_distrib, OrderedField.left_distrib,
      OrderedField.mul_comm b a, sub_add_eq_sub_sub, add_sub_cancel]

private theorem mul_sq_eq (a b : F) : (a *ᶠ b) *ᶠ (a *ᶠ b) = (a *ᶠ a) *ᶠ (b *ᶠ b) := by
  rw [OrderedField.mul_assoc a b, mul_left_comm b a b, ← OrderedField.mul_assoc a a]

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

private theorem neg_div (a b : F) : (⁻ᶠ a) /ᶠ b = ⁻ᶠ (a /ᶠ b) := by
  unfold fdiv; exact neg_mul a (OrderedField.inv b)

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

private theorem inv_lt_inv_of_pos {a b : F} (ha : Z0 <ᶠ a) (h : a <ᶠ b) :
    O1 /ᶠ b <ᶠ O1 /ᶠ a := by
  have hb : Z0 <ᶠ b := lt_trans ha h
  apply (div_lt_iff_lt_mul hb).mpr
  rw [div_mul_eq_mul_div, OrderedField.one_mul]
  apply (lt_div_iff_mul_lt ha).mpr
  rwa [OrderedField.one_mul]

private theorem div_lt_div_of_pos_left {a b c : F} (ha : Z0 <ᶠ a) (hb : Z0 <ᶠ b) (hbc : b <ᶠ c) :
    a /ᶠ c <ᶠ a /ᶠ b := by
  have hinv : O1 /ᶠ c <ᶠ O1 /ᶠ b := inv_lt_inv_of_pos hb hbc
  have hm := mul_lt_mul_of_pos_left hinv ha
  rwa [mul_div_assoc, mul_div_assoc, mul_one] at hm

-- =========================================================================
-- Core Definitions for Pillar XXII
-- =========================================================================

/-- Zero-bias multi-sink projection risk `R(gamma) = (1 - gamma)^2 * b^2 + (gamma^2 * b^2) / alpha`. -/
def multiSinkRisk (alpha b gamma : F) : F :=
  ((O1 -ᶠ gamma) *ᶠ (O1 -ᶠ gamma)) *ᶠ (b *ᶠ b) +ᶠ ((gamma *ᶠ gamma) *ᶠ (b *ᶠ b)) /ᶠ alpha

/-- Optimal Sherman-Morrison MMSE sink shrinkage `gamma* = alpha / (1 + alpha)`. -/
def smOptShrink (alpha : F) : F :=
  alpha /ᶠ (O1 +ᶠ alpha)

/-- 2-block quantization MSE `dS^2 * H_SS + 2 * dS * dR * H_RS + dR^2 * H_RR`. -/
def block2MSE (H_SS H_RS H_RR dS dR : F) : F :=
  (dS *ᶠ dS) *ᶠ H_SS +ᶠ ftwo *ᶠ dS *ᶠ dR *ᶠ H_RS +ᶠ (dR *ᶠ dR) *ᶠ H_RR

/-- Exact Block-Schur sink-last residual target `dS_star = -(dR * H_RS) / H_SS`. -/
def blockSchurTarget (H_SS H_RS dR : F) : F :=
  (⁻ᶠ (dR *ᶠ H_RS)) /ᶠ H_SS

/-- Continuous Block-Schur shifted sink weight target `wS_star = wS - (dR * H_RS) / H_SS`. -/
def shiftedSinkWeight (wS H_SS H_RS dR : F) : F :=
  wS -ᶠ (dR *ᶠ H_RS) /ᶠ H_SS

/-- Schur complement diagonal `H_RR - H_RS^2 / H_SS`. -/
def schurCompDiag (H_SS H_RS H_RR : F) : F :=
  H_RR -ᶠ (H_RS *ᶠ H_RS) /ᶠ H_SS

/-- Stock re-quantized Q3c/Q3d layer error `(E_body_H - G_center_schur) + delta_S_req`. -/
def stockRequantErr (E_body_H G_center_schur delta_S_req : F) : F :=
  (E_body_H -ᶠ G_center_schur) +ᶠ delta_S_req

/-- Single 2-weight superblock weighted quantization MSE `c_q * w_max^2 * (s1^2 + s2^2)`. -/
def superblockMSE (c_q w_max s1 s2 : F) : F :=
  c_q *ᶠ (w_max *ᶠ w_max) *ᶠ (s1 *ᶠ s1 +ᶠ s2 *ᶠ s2)

/-- Two-superblock (2 weights/block) total weighted quantization MSE. -/
def twoBlockMSE (c_q w_max1 s1a s1b w_max2 s2a s2b : F) : F :=
  superblockMSE c_q w_max1 s1a s1b +ᶠ superblockMSE c_q w_max2 s2a s2b

-- =========================================================================
-- THEOREM 22a: Sherman-Morrison MMSE Multi-Sink Shrinkage
-- =========================================================================

private theorem sm_scalar_complete (alpha g : F) (halpha : Z0 <ᶠ alpha) :
    (O1 -ᶠ g) *ᶠ (O1 -ᶠ g) +ᶠ (g *ᶠ g) /ᶠ alpha =
    O1 /ᶠ (O1 +ᶠ alpha) +ᶠ
      ((O1 +ᶠ alpha) /ᶠ alpha) *ᶠ ((g -ᶠ smOptShrink alpha) *ᶠ (g -ᶠ smOptShrink alpha)) := by
  let p := O1 +ᶠ alpha
  have hp_pos : Z0 <ᶠ p := add_pos zero_lt_one halpha
  have ha_ne : alpha ≠ Z0 := (ne_of_lt halpha).symm
  have hp_ne : p ≠ Z0 := (ne_of_lt hp_pos).symm
  have hap_ne : alpha *ᶠ p ≠ Z0 := mul_ne_zero ha_ne hp_ne
  apply mul_right_cancel hap_ne
  have hLHS1 : ((O1 -ᶠ g) *ᶠ (O1 -ᶠ g) +ᶠ (g *ᶠ g) /ᶠ alpha) *ᶠ alpha =
      p *ᶠ (g *ᶠ g) -ᶠ ftwo *ᶠ g *ᶠ alpha +ᶠ alpha := by
    rw [right_distrib, div_mul_cancel ha_ne, sq_sub_expand O1 g,
        mul_one O1, mul_one ftwo, right_distrib, right_distrib_sub, OrderedField.one_mul]
    have hg : (g *ᶠ g) *ᶠ alpha +ᶠ g *ᶠ g = p *ᶠ (g *ᶠ g) := by
      dsimp [p]
      rw [right_distrib, OrderedField.one_mul, OrderedField.mul_comm alpha (g *ᶠ g),
          OrderedField.add_comm]
    calc ((alpha -ᶠ ftwo *ᶠ g *ᶠ alpha) +ᶠ (g *ᶠ g) *ᶠ alpha) +ᶠ g *ᶠ g
        = (alpha -ᶠ ftwo *ᶠ g *ᶠ alpha) +ᶠ ((g *ᶠ g) *ᶠ alpha +ᶠ g *ᶠ g) :=
          OrderedField.add_assoc _ _ _
      _ = (alpha -ᶠ ftwo *ᶠ g *ᶠ alpha) +ᶠ p *ᶠ (g *ᶠ g) := by rw [hg]
      _ = p *ᶠ (g *ᶠ g) +ᶠ (alpha -ᶠ ftwo *ᶠ g *ᶠ alpha) := OrderedField.add_comm _ _
      _ = (p *ᶠ (g *ᶠ g) +ᶠ alpha) -ᶠ ftwo *ᶠ g *ᶠ alpha := add_sub_assoc _ _ _
      _ = (p *ᶠ (g *ᶠ g) -ᶠ ftwo *ᶠ g *ᶠ alpha) +ᶠ alpha := (sub_add_comm _ _ _).symm
  have hLHS : ((O1 -ᶠ g) *ᶠ (O1 -ᶠ g) +ᶠ (g *ᶠ g) /ᶠ alpha) *ᶠ (alpha *ᶠ p) =
      (p *ᶠ p) *ᶠ (g *ᶠ g) -ᶠ ftwo *ᶠ (p *ᶠ g) *ᶠ alpha +ᶠ alpha *ᶠ p := by
    rw [← OrderedField.mul_assoc, hLHS1, right_distrib, right_distrib_sub]
    congr 1
    · congr 1
      · rw [mul_right_comm p (g *ᶠ g) p]
      · rw [mul_right_comm (ftwo *ᶠ g) alpha p, OrderedField.mul_assoc ftwo g p,
            OrderedField.mul_comm g p, ← OrderedField.mul_assoc ftwo p g]
  have hRHS_t1 : (O1 /ᶠ p) *ᶠ (alpha *ᶠ p) = alpha := by
    rw [OrderedField.mul_comm alpha p, ← OrderedField.mul_assoc,
        div_mul_cancel hp_ne, OrderedField.one_mul]
  have hpu : p *ᶠ (g -ᶠ smOptShrink alpha) = p *ᶠ g -ᶠ alpha := by
    dsimp [smOptShrink, p]
    rw [left_distrib_sub, mul_div_cancel hp_ne]
  have hRHS_t2 :
      (((p /ᶠ alpha) *ᶠ ((g -ᶠ smOptShrink alpha) *ᶠ (g -ᶠ smOptShrink alpha))) *ᶠ (alpha *ᶠ p)) =
      (p *ᶠ p) *ᶠ (g *ᶠ g) -ᶠ ftwo *ᶠ (p *ᶠ g) *ᶠ alpha +ᶠ alpha *ᶠ alpha := by
    let u := g -ᶠ smOptShrink alpha
    have hfactor : ((p /ᶠ alpha) *ᶠ (u *ᶠ u)) *ᶠ (alpha *ᶠ p) = (p *ᶠ p) *ᶠ (u *ᶠ u) := by
      calc ((p /ᶠ alpha) *ᶠ (u *ᶠ u)) *ᶠ (alpha *ᶠ p)
          = (((p /ᶠ alpha) *ᶠ alpha) *ᶠ p) *ᶠ (u *ᶠ u) := by
            rw [mul_right_comm (p /ᶠ alpha) (u *ᶠ u) (alpha *ᶠ p),
                ← OrderedField.mul_assoc (p /ᶠ alpha) alpha p,
                mul_right_comm ((p /ᶠ alpha) *ᶠ alpha) p (u *ᶠ u)]
        _ = (p *ᶠ p) *ᶠ (u *ᶠ u) := by rw [div_mul_cancel ha_ne]
    calc ((p /ᶠ alpha) *ᶠ (u *ᶠ u)) *ᶠ (alpha *ᶠ p)
        = (p *ᶠ p) *ᶠ (u *ᶠ u) := hfactor
      _ = (p *ᶠ u) *ᶠ (p *ᶠ u) := (mul_sq_eq p u).symm
      _ = (p *ᶠ g -ᶠ alpha) *ᶠ (p *ᶠ g -ᶠ alpha) := by rw [hpu]
      _ = (p *ᶠ g) *ᶠ (p *ᶠ g) -ᶠ ftwo *ᶠ (p *ᶠ g) *ᶠ alpha +ᶠ alpha *ᶠ alpha := sq_sub_expand _ _
      _ = (p *ᶠ p) *ᶠ (g *ᶠ g) -ᶠ ftwo *ᶠ (p *ᶠ g) *ᶠ alpha +ᶠ alpha *ᶠ alpha := by rw [mul_sq_eq]
  have hRHS :
      (O1 /ᶠ p +ᶠ (p /ᶠ alpha) *ᶠ ((g -ᶠ smOptShrink alpha) *ᶠ (g -ᶠ smOptShrink alpha))) *ᶠ
        (alpha *ᶠ p) =
      (p *ᶠ p) *ᶠ (g *ᶠ g) -ᶠ ftwo *ᶠ (p *ᶠ g) *ᶠ alpha +ᶠ alpha *ᶠ p := by
    rw [right_distrib, hRHS_t1, hRHS_t2]
    have ha_p : alpha *ᶠ alpha +ᶠ alpha = alpha *ᶠ p := by
      dsimp [p]
      rw [OrderedField.left_distrib, mul_one, OrderedField.add_comm]
    rw [OrderedField.add_comm alpha, OrderedField.add_assoc, ha_p]
  exact hLHS.trans hRHS.symm

private theorem multiSinkRisk_sq_complete (alpha b g : F) (halpha : Z0 <ᶠ alpha) :
    multiSinkRisk alpha b g =
    (b *ᶠ b) /ᶠ (O1 +ᶠ alpha) +ᶠ
      ((O1 +ᶠ alpha) /ᶠ alpha) *ᶠ ((g -ᶠ smOptShrink alpha) *ᶠ (g -ᶠ smOptShrink alpha)) *ᶠ
        (b *ᶠ b) := by
  unfold multiSinkRisk
  calc ((O1 -ᶠ g) *ᶠ (O1 -ᶠ g)) *ᶠ (b *ᶠ b) +ᶠ ((g *ᶠ g) *ᶠ (b *ᶠ b)) /ᶠ alpha
      = ((O1 -ᶠ g) *ᶠ (O1 -ᶠ g) +ᶠ (g *ᶠ g) /ᶠ alpha) *ᶠ (b *ᶠ b) := by
        rw [right_distrib, div_mul_eq_mul_div]
    _ = (O1 /ᶠ (O1 +ᶠ alpha) +ᶠ
          ((O1 +ᶠ alpha) /ᶠ alpha) *ᶠ ((g -ᶠ smOptShrink alpha) *ᶠ (g -ᶠ smOptShrink alpha))) *ᶠ
          (b *ᶠ b) := by
        rw [sm_scalar_complete alpha g halpha]
    _ = (b *ᶠ b) /ᶠ (O1 +ᶠ alpha) +ᶠ
          ((O1 +ᶠ alpha) /ᶠ alpha) *ᶠ ((g -ᶠ smOptShrink alpha) *ᶠ (g -ᶠ smOptShrink alpha)) *ᶠ
            (b *ᶠ b) := by
        rw [right_distrib, div_mul_eq_mul_div, OrderedField.one_mul]

theorem theorem22a_sherman_morrison_mmse_sink_shrinkage
    (alpha b gamma : F)
    (halpha : Z0 <ᶠ alpha) :
    let gStar := smOptShrink alpha
    let R_g := multiSinkRisk alpha b gamma
    let R_opt := multiSinkRisk alpha b gStar
    let R_zero := multiSinkRisk alpha b Z0
    let R_one := multiSinkRisk alpha b O1
    -- (a) Exact square-completion identity
    (R_g = (b *ᶠ b) /ᶠ (O1 +ᶠ alpha) +ᶠ
           ((O1 +ᶠ alpha) /ᶠ alpha) *ᶠ ((gamma -ᶠ gStar) *ᶠ (gamma -ᶠ gStar)) *ᶠ (b *ᶠ b)) ∧
    -- (b) Global lower bound, exact attainment at gamma*, and strictness off gamma*
    ((∀ g : F, (b *ᶠ b) /ᶠ (O1 +ᶠ alpha) ≤ᶠ multiSinkRisk alpha b g) ∧
     R_opt = (b *ᶠ b) /ᶠ (O1 +ᶠ alpha) ∧
     (b ≠ Z0 → (R_opt <ᶠ R_g ↔ gamma ≠ gStar))) ∧
    -- (c) Unconditional dominance over zero-bias (gamma = 0)
    (R_zero = b *ᶠ b ∧
     R_zero -ᶠ R_opt = (alpha /ᶠ (O1 +ᶠ alpha)) *ᶠ (b *ᶠ b) ∧
     Z0 ≤ᶠ R_zero -ᶠ R_opt ∧
     R_opt ≤ᶠ R_zero ∧
     (b ≠ Z0 → Z0 <ᶠ R_zero -ᶠ R_opt ∧ R_opt <ᶠ R_zero)) ∧
    -- (d) Unconditional dominance over unshrunk multi-sink (gamma = 1) + blowup cure for alpha < 1
    (R_one = (b *ᶠ b) /ᶠ alpha ∧
     R_one -ᶠ R_opt = (O1 /ᶠ (alpha *ᶠ (O1 +ᶠ alpha))) *ᶠ (b *ᶠ b) ∧
     Z0 ≤ᶠ R_one -ᶠ R_opt ∧
     R_opt ≤ᶠ R_one ∧
     (b ≠ Z0 → Z0 <ᶠ R_one -ᶠ R_opt ∧ R_opt <ᶠ R_one) ∧
     (alpha <ᶠ O1 → b ≠ Z0 → R_opt <ᶠ R_zero ∧ R_zero <ᶠ R_one)) := by
  intro gStar R_g R_opt R_zero R_one
  have h1pa_pos : Z0 <ᶠ O1 +ᶠ alpha := add_pos zero_lt_one halpha
  have ha_ne : alpha ≠ Z0 := (ne_of_lt halpha).symm
  have h1pa_ne : O1 +ᶠ alpha ≠ Z0 := (ne_of_lt h1pa_pos).symm
  have hratio_pos : Z0 <ᶠ (O1 +ᶠ alpha) /ᶠ alpha := div_pos h1pa_pos halpha
  -- (a) Exact square completion
  have ha_comp : R_g = (b *ᶠ b) /ᶠ (O1 +ᶠ alpha) +ᶠ
      ((O1 +ᶠ alpha) /ᶠ alpha) *ᶠ ((gamma -ᶠ gStar) *ᶠ (gamma -ᶠ gStar)) *ᶠ (b *ᶠ b) :=
    multiSinkRisk_sq_complete alpha b gamma halpha
  -- (b) Global lower bound & achievement
  have hb_lb : ∀ g : F, (b *ᶠ b) /ᶠ (O1 +ᶠ alpha) ≤ᶠ multiSinkRisk alpha b g := by
    intro g
    rw [multiSinkRisk_sq_complete alpha b g halpha]
    have hex_nn : Z0 ≤ᶠ ((O1 +ᶠ alpha) /ᶠ alpha) *ᶠ ((g -ᶠ gStar) *ᶠ (g -ᶠ gStar)) *ᶠ (b *ᶠ b) :=
      OrderedField.mul_nonneg _ _
        (OrderedField.mul_nonneg _ _ (le_of_lt hratio_pos) (sq_nonneg (g -ᶠ gStar)))
        (sq_nonneg b)
    have hle := OrderedField.add_le_add_left Z0 _ ((b *ᶠ b) /ᶠ (O1 +ᶠ alpha)) hex_nn
    rwa [add_zero] at hle
  have hb_opt : R_opt = (b *ᶠ b) /ᶠ (O1 +ᶠ alpha) := by
    dsimp [R_opt]
    rw [multiSinkRisk_sq_complete alpha b gStar halpha, sub_self, mul_zero,
        mul_zero, zero_mul, add_zero]
  have hb_strict : b ≠ Z0 → (R_opt <ᶠ R_g ↔ gamma ≠ gStar) := by
    intro hb_ne
    constructor
    · intro hlt heq
      have hsame : R_g = R_opt := by dsimp [R_g, R_opt]; rw [heq]
      rw [hsame] at hlt
      exact lt_irrefl R_opt hlt
    · intro hne
      have hd_ne : gamma -ᶠ gStar ≠ Z0 := fun h0 => hne ((sub_eq_zero_iff gamma gStar).mp h0)
      have hex_pos : Z0 <ᶠ ((O1 +ᶠ alpha) /ᶠ alpha) *ᶠ ((gamma -ᶠ gStar) *ᶠ (gamma -ᶠ gStar)) *ᶠ (b *ᶠ b) :=
        OrderedField.mul_pos _ _
          (OrderedField.mul_pos _ _ hratio_pos (sq_pos_of_ne_zero hd_ne))
          (sq_pos_of_ne_zero hb_ne)
      rw [hb_opt, ha_comp]
      have h1 := add_lt_add_left hex_pos ((b *ᶠ b) /ᶠ (O1 +ᶠ alpha))
      rwa [add_zero] at h1
  -- (c) Dominance over zero-bias (gamma = 0)
  have hc_zero : R_zero = b *ᶠ b := by
    dsimp [R_zero, multiSinkRisk]
    rw [sub_zero, mul_one, OrderedField.one_mul, mul_zero, zero_mul, zero_div, add_zero]
  have hc_diff : R_zero -ᶠ R_opt = (alpha /ᶠ (O1 +ᶠ alpha)) *ᶠ (b *ᶠ b) := by
    rw [hc_zero, hb_opt]
    apply mul_right_cancel h1pa_ne
    rw [right_distrib_sub, div_mul_cancel h1pa_ne,
        mul_right_comm (alpha /ᶠ (O1 +ᶠ alpha)) (b *ᶠ b) (O1 +ᶠ alpha),
        div_mul_cancel h1pa_ne,
        OrderedField.mul_comm (b *ᶠ b) (O1 +ᶠ alpha), right_distrib,
        OrderedField.one_mul, OrderedField.mul_comm alpha (b *ᶠ b),
        add_sub_cancel_left]
  have hc_nn : Z0 ≤ᶠ R_zero -ᶠ R_opt := by
    rw [hc_diff]
    exact OrderedField.mul_nonneg _ _ (le_of_lt (div_pos halpha h1pa_pos)) (sq_nonneg b)
  have hc_le : R_opt ≤ᶠ R_zero := le_of_sub_nonneg hc_nn
  have hc_strict : b ≠ Z0 → Z0 <ᶠ R_zero -ᶠ R_opt ∧ R_opt <ᶠ R_zero := by
    intro hb_ne
    have hpos : Z0 <ᶠ R_zero -ᶠ R_opt := by
      rw [hc_diff]
      exact OrderedField.mul_pos _ _ (div_pos halpha h1pa_pos) (sq_pos_of_ne_zero hb_ne)
    exact ⟨hpos, lt_of_sub_pos hpos⟩
  -- (d) Dominance over unshrunk multi-sink (gamma = 1) + blowup cure for alpha < 1
  have hd_one : R_one = (b *ᶠ b) /ᶠ alpha := by
    dsimp [R_one, multiSinkRisk]
    rw [sub_self, mul_zero, zero_mul, OrderedField.zero_add, mul_one, OrderedField.one_mul]
  have hden_pos : Z0 <ᶠ alpha *ᶠ (O1 +ᶠ alpha) := OrderedField.mul_pos alpha (O1 +ᶠ alpha) halpha h1pa_pos
  have hden_ne : alpha *ᶠ (O1 +ᶠ alpha) ≠ Z0 := (ne_of_lt hden_pos).symm
  have hd_diff : R_one -ᶠ R_opt = (O1 /ᶠ (alpha *ᶠ (O1 +ᶠ alpha))) *ᶠ (b *ᶠ b) := by
    rw [hd_one, hb_opt]
    apply mul_right_cancel hden_ne
    rw [right_distrib_sub,
        mul_right_comm (O1 /ᶠ (alpha *ᶠ (O1 +ᶠ alpha))) (b *ᶠ b) (alpha *ᶠ (O1 +ᶠ alpha)),
        div_mul_cancel hden_ne, OrderedField.one_mul]
    have ht1 : ((b *ᶠ b) /ᶠ alpha) *ᶠ (alpha *ᶠ (O1 +ᶠ alpha)) = (b *ᶠ b) *ᶠ (O1 +ᶠ alpha) := by
      rw [← OrderedField.mul_assoc, div_mul_cancel ha_ne]
    have ht2 : ((b *ᶠ b) /ᶠ (O1 +ᶠ alpha)) *ᶠ (alpha *ᶠ (O1 +ᶠ alpha)) = (b *ᶠ b) *ᶠ alpha := by
      rw [OrderedField.mul_comm alpha (O1 +ᶠ alpha), ← OrderedField.mul_assoc, div_mul_cancel h1pa_ne]
    rw [ht1, ht2, OrderedField.left_distrib, mul_one, add_sub_cancel]
  have hd_nn : Z0 ≤ᶠ R_one -ᶠ R_opt := by
    rw [hd_diff]
    exact OrderedField.mul_nonneg _ _ (le_of_lt (div_pos zero_lt_one hden_pos)) (sq_nonneg b)
  have hd_le : R_opt ≤ᶠ R_one := le_of_sub_nonneg hd_nn
  have hd_strict : b ≠ Z0 → Z0 <ᶠ R_one -ᶠ R_opt ∧ R_opt <ᶠ R_one := by
    intro hb_ne
    have hpos : Z0 <ᶠ R_one -ᶠ R_opt := by
      rw [hd_diff]
      exact OrderedField.mul_pos _ _ (div_pos zero_lt_one hden_pos) (sq_pos_of_ne_zero hb_ne)
    exact ⟨hpos, lt_of_sub_pos hpos⟩
  have hd_blowup : alpha <ᶠ O1 → b ≠ Z0 → R_opt <ᶠ R_zero ∧ R_zero <ᶠ R_one := by
    intro hlt1 hb_ne
    refine ⟨(hc_strict hb_ne).2, ?_⟩
    rw [hc_zero, hd_one]
    apply (lt_div_iff_mul_lt halpha).mpr
    have hm := mul_lt_mul_of_pos_left hlt1 (sq_pos_of_ne_zero hb_ne)
    rwa [mul_one] at hm
  exact ⟨ha_comp, ⟨hb_lb, hb_opt, hb_strict⟩, ⟨hc_zero, hc_diff, hc_nn, hc_le, hc_strict⟩,
         ⟨hd_one, hd_diff, hd_nn, hd_le, hd_strict, hd_blowup⟩⟩

-- =========================================================================
-- THEOREM 22b: Block-Schur Sink-Last Exact Completion & DC+Cov Absorption
-- =========================================================================

private theorem block2MSE_complete (H_SS H_RS H_RR dS dR : F) (hSS_ne : H_SS ≠ Z0) :
    block2MSE H_SS H_RS H_RR dS dR =
    ((dS -ᶠ blockSchurTarget H_SS H_RS dR) *ᶠ (dS -ᶠ blockSchurTarget H_SS H_RS dR)) *ᶠ H_SS +ᶠ
      (dR *ᶠ dR) *ᶠ schurCompDiag H_SS H_RS H_RR := by
  let dS_star := blockSchurTarget H_SS H_RS dR
  have hstar_mul : dS_star *ᶠ H_SS = ⁻ᶠ (dR *ᶠ H_RS) := by
    dsimp [dS_star, blockSchurTarget]
    exact div_mul_cancel hSS_ne
  have hstar_sq_mul : (dS_star *ᶠ dS_star) *ᶠ H_SS = (dR *ᶠ dR) *ᶠ ((H_RS *ᶠ H_RS) /ᶠ H_SS) := by
    calc (dS_star *ᶠ dS_star) *ᶠ H_SS
        = dS_star *ᶠ (dS_star *ᶠ H_SS) := OrderedField.mul_assoc _ _ _
      _ = ((⁻ᶠ (dR *ᶠ H_RS)) /ᶠ H_SS) *ᶠ (⁻ᶠ (dR *ᶠ H_RS)) := by
          rw [hstar_mul]; rfl
      _ = ((⁻ᶠ (dR *ᶠ H_RS)) *ᶠ (⁻ᶠ (dR *ᶠ H_RS))) /ᶠ H_SS := div_mul_eq_mul_div _ _ _
      _ = ((dR *ᶠ H_RS) *ᶠ (dR *ᶠ H_RS)) /ᶠ H_SS := by rw [neg_mul_neg]
      _ = ((dR *ᶠ dR) *ᶠ (H_RS *ᶠ H_RS)) /ᶠ H_SS := by rw [mul_sq_eq]
      _ = (dR *ᶠ dR) *ᶠ ((H_RS *ᶠ H_RS) /ᶠ H_SS) := (mul_div_assoc _ _ _).symm
  have hcross : (ftwo *ᶠ dS *ᶠ dS_star) *ᶠ H_SS = ⁻ᶠ (ftwo *ᶠ dS *ᶠ dR *ᶠ H_RS) := by
    calc (ftwo *ᶠ dS *ᶠ dS_star) *ᶠ H_SS
        = (ftwo *ᶠ dS) *ᶠ (dS_star *ᶠ H_SS) := OrderedField.mul_assoc _ _ _
      _ = (ftwo *ᶠ dS) *ᶠ (⁻ᶠ (dR *ᶠ H_RS)) := by rw [hstar_mul]
      _ = ⁻ᶠ ((ftwo *ᶠ dS) *ᶠ (dR *ᶠ H_RS)) := mul_neg _ _
      _ = ⁻ᶠ (ftwo *ᶠ dS *ᶠ dR *ᶠ H_RS) := by rw [← OrderedField.mul_assoc (ftwo *ᶠ dS) dR H_RS]
  have hcomp_rhs :
      ((dS -ᶠ dS_star) *ᶠ (dS -ᶠ dS_star)) *ᶠ H_SS +ᶠ (dR *ᶠ dR) *ᶠ schurCompDiag H_SS H_RS H_RR =
      block2MSE H_SS H_RS H_RR dS dR := by
    dsimp [schurCompDiag, block2MSE]
    rw [sq_sub_expand dS dS_star, right_distrib, right_distrib_sub,
        hcross, hstar_sq_mul, left_distrib_sub (dR *ᶠ dR)]
    have hneg_sub : (dS *ᶠ dS) *ᶠ H_SS -ᶠ (⁻ᶠ (ftwo *ᶠ dS *ᶠ dR *ᶠ H_RS)) =
        (dS *ᶠ dS) *ᶠ H_SS +ᶠ ftwo *ᶠ dS *ᶠ dR *ᶠ H_RS := by
      unfold fsub; rw [neg_neg]
    rw [hneg_sub]
    let A := (dS *ᶠ dS) *ᶠ H_SS +ᶠ ftwo *ᶠ dS *ᶠ dR *ᶠ H_RS
    let B := (dR *ᶠ dR) *ᶠ ((H_RS *ᶠ H_RS) /ᶠ H_SS)
    let C := (dR *ᶠ dR) *ᶠ H_RR
    calc (A +ᶠ B) +ᶠ (C -ᶠ B)
        = ((A +ᶠ B) +ᶠ C) -ᶠ B := add_sub_assoc _ _ _
      _ = ((A +ᶠ C) +ᶠ B) -ᶠ B := by rw [add_right_comm A B C]
      _ = A +ᶠ C := add_sub_cancel _ _
  exact hcomp_rhs.symm

theorem theorem22b_block_schur_sink_last_exact_completion
    (H_SS H_RS H_RR wS qS dR : F)
    (hSS_pos : Z0 <ᶠ H_SS) :
    let dS := qS -ᶠ wS
    let dS_star := blockSchurTarget H_SS H_RS dR
    let wS_star := shiftedSinkWeight wS H_SS H_RS dR
    let S_comp := schurCompDiag H_SS H_RS H_RR
    -- (a) Exact quadratic completion & shifted-weight equivalence
    (dS -ᶠ dS_star = qS -ᶠ wS_star ∧
     wS_star -ᶠ wS = dS_star ∧
     block2MSE H_SS H_RS H_RR dS dR =
       ((dS -ᶠ dS_star) *ᶠ (dS -ᶠ dS_star)) *ᶠ H_SS +ᶠ (dR *ᶠ dR) *ᶠ S_comp ∧
     block2MSE H_SS H_RS H_RR dS dR =
       ((qS -ᶠ wS_star) *ᶠ (qS -ᶠ wS_star)) *ᶠ H_SS +ᶠ (dR *ᶠ dR) *ᶠ S_comp) ∧
    -- (b) Exact Schur-complement dominance & 2-component (DC + cov) split
    ((∀ dS' : F, (dR *ᶠ dR) *ᶠ S_comp ≤ᶠ block2MSE H_SS H_RS H_RR dS' dR) ∧
     block2MSE H_SS H_RS H_RR dS_star dR = (dR *ᶠ dR) *ᶠ S_comp ∧
     block2MSE H_SS H_RS H_RR Z0 dR = (dR *ᶠ dR) *ᶠ H_RR ∧
     block2MSE H_SS H_RS H_RR Z0 dR -ᶠ block2MSE H_SS H_RS H_RR dS_star dR =
       (dR *ᶠ dR) *ᶠ ((H_RS *ᶠ H_RS) /ᶠ H_SS) ∧
     Z0 ≤ᶠ (dR *ᶠ dR) *ᶠ ((H_RS *ᶠ H_RS) /ᶠ H_SS) ∧
     block2MSE H_SS H_RS H_RR dS_star dR ≤ᶠ (dR *ᶠ dR) *ᶠ H_RR ∧
     (block2MSE H_SS H_RS H_RR dS_star dR <ᶠ (dR *ᶠ dR) *ᶠ H_RR ↔ dR ≠ Z0 ∧ H_RS ≠ Z0) ∧
     (∀ s_RS mu_R mu_S : F, H_RS = s_RS +ᶠ mu_R *ᶠ mu_S →
       let dS_cov := blockSchurTarget H_SS s_RS dR
       let dS_dc := blockSchurTarget H_SS (mu_R *ᶠ mu_S) dR
       dS_star = dS_cov +ᶠ dS_dc ∧
       dS_star *ᶠ H_SS +ᶠ dR *ᶠ (s_RS +ᶠ mu_R *ᶠ mu_S) = Z0 ∧
       block2MSE H_SS H_RS H_RR dS_dc dR -ᶠ block2MSE H_SS H_RS H_RR dS_star dR =
         ((dR *ᶠ dR) *ᶠ (s_RS *ᶠ s_RS)) /ᶠ H_SS ∧
       block2MSE H_SS H_RS H_RR dS_cov dR -ᶠ block2MSE H_SS H_RS H_RR dS_star dR =
         ((dR *ᶠ dR) *ᶠ ((mu_R *ᶠ mu_S) *ᶠ (mu_R *ᶠ mu_S))) /ᶠ H_SS ∧
       (dR ≠ Z0 → s_RS ≠ Z0 →
         block2MSE H_SS H_RS H_RR dS_star dR <ᶠ block2MSE H_SS H_RS H_RR dS_dc dR) ∧
       (dR ≠ Z0 → mu_R ≠ Z0 → mu_S ≠ Z0 →
         block2MSE H_SS H_RS H_RR dS_star dR <ᶠ block2MSE H_SS H_RS H_RR dS_cov dR))) := by
  intro dS dS_star wS_star S_comp
  have hSS_ne : H_SS ≠ Z0 := (ne_of_lt hSS_pos).symm
  -- (a) Exact quadratic completion
  have hdS_eq : dS -ᶠ dS_star = qS -ᶠ wS_star := by
    dsimp [dS, dS_star, wS_star, blockSchurTarget, shiftedSinkWeight]
    rw [neg_div, sub_sub_eq_add]
    unfold fsub
    rw [neg_neg, OrderedField.add_assoc]
  have hwS_diff : wS_star -ᶠ wS = dS_star := by
    dsimp [wS_star, dS_star, shiftedSinkWeight, blockSchurTarget]
    rw [neg_div]
    unfold fsub
    rw [add_right_comm, add_right_neg, OrderedField.zero_add]
  have hcomp : block2MSE H_SS H_RS H_RR dS dR =
      ((dS -ᶠ dS_star) *ᶠ (dS -ᶠ dS_star)) *ᶠ H_SS +ᶠ (dR *ᶠ dR) *ᶠ S_comp :=
    block2MSE_complete H_SS H_RS H_RR dS dR hSS_ne
  have hcomp_q : block2MSE H_SS H_RS H_RR dS dR =
      ((qS -ᶠ wS_star) *ᶠ (qS -ᶠ wS_star)) *ᶠ H_SS +ᶠ (dR *ᶠ dR) *ᶠ S_comp := by
    rw [hcomp, hdS_eq]
  -- (b) Schur-complement dominance
  have hlb : ∀ dS' : F, (dR *ᶠ dR) *ᶠ S_comp ≤ᶠ block2MSE H_SS H_RS H_RR dS' dR := by
    intro dS'
    rw [block2MSE_complete H_SS H_RS H_RR dS' dR hSS_ne]
    have hnn : Z0 ≤ᶠ ((dS' -ᶠ dS_star) *ᶠ (dS' -ᶠ dS_star)) *ᶠ H_SS :=
      OrderedField.mul_nonneg _ _ (sq_nonneg _) (le_of_lt hSS_pos)
    have hle := add_le_add_right hnn ((dR *ᶠ dR) *ᶠ S_comp)
    rwa [OrderedField.zero_add] at hle
  have hopt : block2MSE H_SS H_RS H_RR dS_star dR = (dR *ᶠ dR) *ᶠ S_comp := by
    rw [block2MSE_complete H_SS H_RS H_RR dS_star dR hSS_ne, sub_self, mul_zero,
        zero_mul, OrderedField.zero_add]
  have hzero : block2MSE H_SS H_RS H_RR Z0 dR = (dR *ᶠ dR) *ᶠ H_RR := by
    unfold block2MSE
    rw [mul_zero, zero_mul, mul_zero, zero_mul, zero_mul, OrderedField.zero_add,
        OrderedField.zero_add]
  have hred : block2MSE H_SS H_RS H_RR Z0 dR -ᶠ block2MSE H_SS H_RS H_RR dS_star dR =
      (dR *ᶠ dR) *ᶠ ((H_RS *ᶠ H_RS) /ᶠ H_SS) := by
    rw [hzero, hopt]
    dsimp [S_comp, schurCompDiag]
    rw [left_distrib_sub, sub_sub_eq_add, sub_self, OrderedField.zero_add]
  have hred_nn : Z0 ≤ᶠ (dR *ᶠ dR) *ᶠ ((H_RS *ᶠ H_RS) /ᶠ H_SS) :=
    OrderedField.mul_nonneg _ _ (sq_nonneg dR) (div_nonneg (sq_nonneg H_RS) hSS_pos)
  have hdom : block2MSE H_SS H_RS H_RR dS_star dR ≤ᶠ (dR *ᶠ dR) *ᶠ H_RR := by
    apply le_of_sub_nonneg
    rw [← hzero, hred]
    exact hred_nn
  have hstrict_iff :
      block2MSE H_SS H_RS H_RR dS_star dR <ᶠ (dR *ᶠ dR) *ᶠ H_RR ↔ dR ≠ Z0 ∧ H_RS ≠ Z0 := by
    constructor
    · intro hlt
      constructor
      · intro hdR0
        have heq : block2MSE H_SS H_RS H_RR dS_star dR = (dR *ᶠ dR) *ᶠ H_RR := by
          rw [hopt, hdR0, mul_zero, zero_mul, zero_mul]
        rw [heq] at hlt; exact lt_irrefl _ hlt
      · intro hRS0
        have heq : block2MSE H_SS H_RS H_RR dS_star dR = (dR *ᶠ dR) *ᶠ H_RR := by
          rw [hopt]; dsimp [S_comp, schurCompDiag]
          rw [hRS0, mul_zero, zero_div, sub_zero]
        rw [heq] at hlt; exact lt_irrefl _ hlt
    · intro ⟨hdR_ne, hRS_ne⟩
      apply lt_of_sub_pos
      rw [← hzero, hred]
      exact OrderedField.mul_pos _ _ (sq_pos_of_ne_zero hdR_ne)
        (div_pos (sq_pos_of_ne_zero hRS_ne) hSS_pos)
  -- 2-component (DC + cov) split
  have hsplit_law :
      ∀ s_RS mu_R mu_S : F, H_RS = s_RS +ᶠ mu_R *ᶠ mu_S →
        let dS_cov := blockSchurTarget H_SS s_RS dR
        let dS_dc := blockSchurTarget H_SS (mu_R *ᶠ mu_S) dR
        dS_star = dS_cov +ᶠ dS_dc ∧
        dS_star *ᶠ H_SS +ᶠ dR *ᶠ (s_RS +ᶠ mu_R *ᶠ mu_S) = Z0 ∧
        block2MSE H_SS H_RS H_RR dS_dc dR -ᶠ block2MSE H_SS H_RS H_RR dS_star dR =
          ((dR *ᶠ dR) *ᶠ (s_RS *ᶠ s_RS)) /ᶠ H_SS ∧
        block2MSE H_SS H_RS H_RR dS_cov dR -ᶠ block2MSE H_SS H_RS H_RR dS_star dR =
          ((dR *ᶠ dR) *ᶠ ((mu_R *ᶠ mu_S) *ᶠ (mu_R *ᶠ mu_S))) /ᶠ H_SS ∧
        (dR ≠ Z0 → s_RS ≠ Z0 →
          block2MSE H_SS H_RS H_RR dS_star dR <ᶠ block2MSE H_SS H_RS H_RR dS_dc dR) ∧
        (dR ≠ Z0 → mu_R ≠ Z0 → mu_S ≠ Z0 →
          block2MSE H_SS H_RS H_RR dS_star dR <ᶠ block2MSE H_SS H_RS H_RR dS_cov dR) := by
    intro s_RS mu_R mu_S hsplit dS_cov dS_dc
    have hadd : dS_star = dS_cov +ᶠ dS_dc := by
      dsimp [dS_star, dS_cov, dS_dc, blockSchurTarget]
      rw [hsplit, OrderedField.left_distrib, neg_add, div_add_div_same]
    have hnorm : dS_star *ᶠ H_SS +ᶠ dR *ᶠ (s_RS +ᶠ mu_R *ᶠ mu_S) = Z0 := by
      dsimp [dS_star, blockSchurTarget]
      rw [div_mul_cancel hSS_ne, hsplit, OrderedField.add_left_neg]
    have hsq_div : ∀ x : F, (((⁻ᶠ (dR *ᶠ x)) /ᶠ H_SS) *ᶠ ((⁻ᶠ (dR *ᶠ x)) /ᶠ H_SS)) *ᶠ H_SS =
        ((dR *ᶠ dR) *ᶠ (x *ᶠ x)) /ᶠ H_SS := by
      intro x
      calc (((⁻ᶠ (dR *ᶠ x)) /ᶠ H_SS) *ᶠ ((⁻ᶠ (dR *ᶠ x)) /ᶠ H_SS)) *ᶠ H_SS
          = ((⁻ᶠ (dR *ᶠ x)) /ᶠ H_SS) *ᶠ (((⁻ᶠ (dR *ᶠ x)) /ᶠ H_SS) *ᶠ H_SS) :=
            OrderedField.mul_assoc _ _ _
        _ = ((⁻ᶠ (dR *ᶠ x)) /ᶠ H_SS) *ᶠ (⁻ᶠ (dR *ᶠ x)) := by rw [div_mul_cancel hSS_ne]
        _ = ((⁻ᶠ (dR *ᶠ x)) *ᶠ (⁻ᶠ (dR *ᶠ x))) /ᶠ H_SS := div_mul_eq_mul_div _ _ _
        _ = ((dR *ᶠ x) *ᶠ (dR *ᶠ x)) /ᶠ H_SS := by rw [neg_mul_neg]
        _ = ((dR *ᶠ dR) *ᶠ (x *ᶠ x)) /ᶠ H_SS := by rw [mul_sq_eq]
    have hdc_gap :
        block2MSE H_SS H_RS H_RR dS_dc dR -ᶠ block2MSE H_SS H_RS H_RR dS_star dR =
        ((dR *ᶠ dR) *ᶠ (s_RS *ᶠ s_RS)) /ᶠ H_SS := by
      rw [block2MSE_complete H_SS H_RS H_RR dS_dc dR hSS_ne, hopt, add_sub_cancel]
      have hsub : dS_dc -ᶠ dS_star = ⁻ᶠ dS_cov := by
        rw [hadd, OrderedField.add_comm dS_cov dS_dc, sub_add_eq_sub_sub, sub_self, zero_sub]
      rw [hsub, neg_mul_neg]
      exact hsq_div s_RS
    have hcov_gap :
        block2MSE H_SS H_RS H_RR dS_cov dR -ᶠ block2MSE H_SS H_RS H_RR dS_star dR =
        ((dR *ᶠ dR) *ᶠ ((mu_R *ᶠ mu_S) *ᶠ (mu_R *ᶠ mu_S))) /ᶠ H_SS := by
      rw [block2MSE_complete H_SS H_RS H_RR dS_cov dR hSS_ne, hopt, add_sub_cancel]
      have hsub : dS_cov -ᶠ dS_star = ⁻ᶠ dS_dc := by
        rw [hadd, sub_add_eq_sub_sub, sub_self, zero_sub]
      rw [hsub, neg_mul_neg]
      exact hsq_div (mu_R *ᶠ mu_S)
    have hdc_lt : dR ≠ Z0 → s_RS ≠ Z0 →
        block2MSE H_SS H_RS H_RR dS_star dR <ᶠ block2MSE H_SS H_RS H_RR dS_dc dR := by
      intro hdR_ne hs_ne
      apply lt_of_sub_pos
      rw [hdc_gap]
      exact div_pos (OrderedField.mul_pos _ _ (sq_pos_of_ne_zero hdR_ne) (sq_pos_of_ne_zero hs_ne)) hSS_pos
    have hcov_lt : dR ≠ Z0 → mu_R ≠ Z0 → mu_S ≠ Z0 →
        block2MSE H_SS H_RS H_RR dS_star dR <ᶠ block2MSE H_SS H_RS H_RR dS_cov dR := by
      intro hdR_ne hmuR_ne hmuS_ne
      apply lt_of_sub_pos
      rw [hcov_gap]
      exact div_pos
        (OrderedField.mul_pos _ _ (sq_pos_of_ne_zero hdR_ne)
          (sq_pos_of_ne_zero (mul_ne_zero hmuR_ne hmuS_ne)))
        hSS_pos
    exact ⟨hadd, hnorm, hdc_gap, hcov_gap, hdc_lt, hcov_lt⟩
  exact ⟨⟨hdS_eq, hwS_diff, hcomp, hcomp_q⟩,
         ⟨hlb, hopt, hzero, hred, hred_nn, hdom, hstrict_iff, hsplit_law⟩⟩

-- =========================================================================
-- THEOREM 22c: Stock Re-Quantization Activation Boundary Law (#30)
-- =========================================================================

theorem theorem22c_stock_requant_activation_boundary_law
    (E_body_H G_center_schur delta_S_req : F)
    (hdelta_nn : Z0 ≤ᶠ delta_S_req)
    (c_dc eps_grid S_sink : F) :
    let E_H := E_body_H
    let E_Q3 := stockRequantErr E_body_H G_center_schur delta_S_req
    let E_Q3_snr := stockRequantErr E_body_H (c_dc *ᶠ E_body_H) (eps_grid *ᶠ S_sink)
    -- (i) Exact Boundary Law #30
    (E_H -ᶠ E_Q3 = G_center_schur -ᶠ delta_S_req ∧
     (E_Q3 <ᶠ E_H ↔ delta_S_req <ᶠ G_center_schur) ∧
     (E_Q3 = E_H ↔ delta_S_req = G_center_schur) ∧
     (E_H <ᶠ E_Q3 ↔ G_center_schur <ᶠ delta_S_req) ∧
     (E_Q3 <ᶠ E_H → Z0 <ᶠ G_center_schur) ∧
     (delta_S_req = Z0 → (E_Q3 <ᶠ E_H ↔ Z0 <ᶠ G_center_schur))) ∧
    -- (ii) Monotone SNR / Bitwidth Scaling Law (G = c_dc * E_body, delta = eps_grid * S_sink)
    ((E_Q3_snr <ᶠ E_H ↔ eps_grid *ᶠ S_sink <ᶠ c_dc *ᶠ E_body_H) ∧
     (E_H <ᶠ E_Q3_snr ↔ c_dc *ᶠ E_body_H <ᶠ eps_grid *ᶠ S_sink) ∧
     (Z0 <ᶠ E_body_H → (E_Q3_snr <ᶠ E_H ↔ (eps_grid *ᶠ S_sink) /ᶠ E_body_H <ᶠ c_dc)) ∧
     (Z0 <ᶠ c_dc → (E_Q3_snr <ᶠ E_H ↔ (eps_grid *ᶠ S_sink) /ᶠ c_dc <ᶠ E_body_H)) ∧
     (∀ E_body_2 : F, Z0 <ᶠ c_dc → E_body_H <ᶠ E_body_2 →
       E_H -ᶠ E_Q3_snr <ᶠ
         E_body_2 -ᶠ stockRequantErr E_body_2 (c_dc *ᶠ E_body_2) (eps_grid *ᶠ S_sink)) ∧
     (∀ E_body_2 : F, Z0 <ᶠ E_body_H → E_body_H <ᶠ E_body_2 → Z0 <ᶠ eps_grid *ᶠ S_sink →
       (E_H -ᶠ E_Q3_snr) /ᶠ E_body_H <ᶠ
         (E_body_2 -ᶠ stockRequantErr E_body_2 (c_dc *ᶠ E_body_2) (eps_grid *ᶠ S_sink)) /ᶠ E_body_2) ∧
     (∀ c_dc_2 : F, Z0 <ᶠ E_body_H → c_dc <ᶠ c_dc_2 →
       (E_H -ᶠ E_Q3_snr) /ᶠ E_body_H <ᶠ
         (E_body_H -ᶠ stockRequantErr E_body_H (c_dc_2 *ᶠ E_body_H) (eps_grid *ᶠ S_sink)) /ᶠ E_body_H)) := by
  intro E_H E_Q3 E_Q3_snr
  have hnet_aux : ∀ E G d : F, E -ᶠ stockRequantErr E G d = G -ᶠ d := by
    intro E G d
    unfold stockRequantErr
    rw [sub_add_eq_sub_sub, sub_sub_eq_add, sub_self, OrderedField.zero_add]
  have hnet : E_H -ᶠ E_Q3 = G_center_schur -ᶠ delta_S_req := hnet_aux E_body_H G_center_schur delta_S_req
  have hiff_lt : E_Q3 <ᶠ E_H ↔ delta_S_req <ᶠ G_center_schur := by
    constructor
    · intro hlt
      apply lt_of_sub_pos
      rw [← hnet]; exact sub_pos_of_lt hlt
    · intro hlt
      apply lt_of_sub_pos
      rw [hnet]; exact sub_pos_of_lt hlt
  have hiff_eq : E_Q3 = E_H ↔ delta_S_req = G_center_schur := by
    constructor
    · intro heq
      have h0 : E_H -ᶠ E_Q3 = Z0 := by rw [heq, sub_self]
      rw [hnet] at h0
      exact ((sub_eq_zero_iff G_center_schur delta_S_req).mp h0).symm
    · intro heq
      have h0 : E_H -ᶠ E_Q3 = Z0 := by rw [hnet, heq, sub_self]
      exact ((sub_eq_zero_iff E_H E_Q3).mp h0).symm
  have hiff_gt : E_H <ᶠ E_Q3 ↔ G_center_schur <ᶠ delta_S_req := by
    have hrev : E_Q3 -ᶠ E_H = delta_S_req -ᶠ G_center_schur := by
      rw [← neg_sub E_H E_Q3, hnet, neg_sub]
    constructor
    · intro hlt
      apply lt_of_sub_pos
      rw [← hrev]; exact sub_pos_of_lt hlt
    · intro hlt
      apply lt_of_sub_pos
      rw [hrev]; exact sub_pos_of_lt hlt
  have hnec_pos : E_Q3 <ᶠ E_H → Z0 <ᶠ G_center_schur := fun hlt =>
    lt_of_le_of_lt hdelta_nn (hiff_lt.mp hlt)
  have hzero_ovh : delta_S_req = Z0 → (E_Q3 <ᶠ E_H ↔ Z0 <ᶠ G_center_schur) := by
    intro h0
    exact hiff_lt.trans ⟨fun h => by rwa [h0] at h, fun h => by rwa [h0]⟩
  -- (ii) SNR / Bitwidth scaling
  have hnet_snr : ∀ E c : F, E -ᶠ stockRequantErr E (c *ᶠ E) (eps_grid *ᶠ S_sink) =
      c *ᶠ E -ᶠ eps_grid *ᶠ S_sink := fun E c => hnet_aux E (c *ᶠ E) (eps_grid *ᶠ S_sink)
  have hsnr_lt : E_Q3_snr <ᶠ E_H ↔ eps_grid *ᶠ S_sink <ᶠ c_dc *ᶠ E_body_H := by
    constructor
    · intro hlt; apply lt_of_sub_pos; rw [← hnet_snr E_body_H c_dc]; exact sub_pos_of_lt hlt
    · intro hlt; apply lt_of_sub_pos; rw [hnet_snr E_body_H c_dc]; exact sub_pos_of_lt hlt
  have hsnr_gt : E_H <ᶠ E_Q3_snr ↔ c_dc *ᶠ E_body_H <ᶠ eps_grid *ᶠ S_sink := by
    have hrev : E_Q3_snr -ᶠ E_H = eps_grid *ᶠ S_sink -ᶠ c_dc *ᶠ E_body_H := by
      rw [← neg_sub E_H E_Q3_snr, hnet_snr E_body_H c_dc, neg_sub]
    constructor
    · intro hlt; apply lt_of_sub_pos; rw [← hrev]; exact sub_pos_of_lt hlt
    · intro hlt; apply lt_of_sub_pos; rw [hrev]; exact sub_pos_of_lt hlt
  have hcrit_dc : Z0 <ᶠ E_body_H → (E_Q3_snr <ᶠ E_H ↔ (eps_grid *ᶠ S_sink) /ᶠ E_body_H <ᶠ c_dc) := by
    intro hE_pos
    exact hsnr_lt.trans (div_lt_iff_lt_mul hE_pos).symm
  have hcrit_E : Z0 <ᶠ c_dc → (E_Q3_snr <ᶠ E_H ↔ (eps_grid *ᶠ S_sink) /ᶠ c_dc <ᶠ E_body_H) := by
    intro hc_pos
    exact hsnr_lt.trans
      ⟨fun h => (div_lt_iff_lt_mul hc_pos).mpr (by rwa [OrderedField.mul_comm E_body_H c_dc]),
       fun h => by have h1 := (div_lt_iff_lt_mul hc_pos).mp h; rwa [OrderedField.mul_comm E_body_H c_dc] at h1⟩
  have hmono_abs : ∀ E_body_2 : F, Z0 <ᶠ c_dc → E_body_H <ᶠ E_body_2 →
      E_H -ᶠ E_Q3_snr <ᶠ
        E_body_2 -ᶠ stockRequantErr E_body_2 (c_dc *ᶠ E_body_2) (eps_grid *ᶠ S_sink) := by
    intro E2 hc_pos hlt
    rw [hnet_snr E_body_H c_dc, hnet_snr E2 c_dc]
    exact add_lt_add_right (mul_lt_mul_of_pos_left hlt hc_pos) (⁻ᶠ (eps_grid *ᶠ S_sink))
  have hrel_id : ∀ E c : F, E ≠ Z0 →
      (E -ᶠ stockRequantErr E (c *ᶠ E) (eps_grid *ᶠ S_sink)) /ᶠ E =
        c -ᶠ (eps_grid *ᶠ S_sink) /ᶠ E := by
    intro E c hE_ne
    have hce : (c *ᶠ E) /ᶠ E = c := by
      unfold fdiv
      rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel E hE_ne, mul_one]
    rw [hnet_snr E c, ← div_sub_div_same, hce]
  have hmono_rel_E : ∀ E_body_2 : F, Z0 <ᶠ E_body_H → E_body_H <ᶠ E_body_2 → Z0 <ᶠ eps_grid *ᶠ S_sink →
      (E_H -ᶠ E_Q3_snr) /ᶠ E_body_H <ᶠ
        (E_body_2 -ᶠ stockRequantErr E_body_2 (c_dc *ᶠ E_body_2) (eps_grid *ᶠ S_sink)) /ᶠ E_body_2 := by
    intro E2 hE1_pos hlt hd_pos
    have hE2_pos : Z0 <ᶠ E2 := lt_trans hE1_pos hlt
    rw [hrel_id E_body_H c_dc (ne_of_lt hE1_pos).symm,
        hrel_id E2 c_dc (ne_of_lt hE2_pos).symm]
    have hdiv : (eps_grid *ᶠ S_sink) /ᶠ E2 <ᶠ (eps_grid *ᶠ S_sink) /ᶠ E_body_H :=
      div_lt_div_of_pos_left hd_pos hE1_pos hlt
    have hneg_lt : ⁻ᶠ ((eps_grid *ᶠ S_sink) /ᶠ E_body_H) <ᶠ ⁻ᶠ ((eps_grid *ᶠ S_sink) /ᶠ E2) := by
      apply lt_of_sub_pos
      unfold fsub
      rw [neg_neg, OrderedField.add_comm]
      exact sub_pos_of_lt hdiv
    exact add_lt_add_left hneg_lt c_dc
  have hmono_rel_dc : ∀ c_dc_2 : F, Z0 <ᶠ E_body_H → c_dc <ᶠ c_dc_2 →
      (E_H -ᶠ E_Q3_snr) /ᶠ E_body_H <ᶠ
        (E_body_H -ᶠ stockRequantErr E_body_H (c_dc_2 *ᶠ E_body_H) (eps_grid *ᶠ S_sink)) /ᶠ E_body_H := by
    intro c2 hE_pos hlt
    rw [hrel_id E_body_H c_dc (ne_of_lt hE_pos).symm,
        hrel_id E_body_H c2 (ne_of_lt hE_pos).symm]
    exact add_lt_add_right hlt (⁻ᶠ ((eps_grid *ᶠ S_sink) /ᶠ E_body_H))
  exact ⟨⟨hnet, hiff_lt, hiff_eq, hiff_gt, hnec_pos, hzero_ovh⟩,
         ⟨hsnr_lt, hsnr_gt, hcrit_dc, hcrit_E, hmono_abs, hmono_rel_E, hmono_rel_dc⟩⟩

-- =========================================================================
-- THEOREM 22d: Anti-PermPack Superblock Range Blowup Law (#29)
-- =========================================================================

theorem theorem22d_anti_permpack_superblock_range_law
    (c_q w_lo w_hi sigma_lo sigma_hi : F)
    (hc_pos : Z0 <ᶠ c_q)
    (hw_nn : Z0 ≤ᶠ w_lo)
    (hw_lt : w_lo <ᶠ w_hi)
    (hs_nn : Z0 ≤ᶠ sigma_lo)
    (hs_lt : sigma_lo <ᶠ sigma_hi) :
    -- Model B (1 large-|w| low-sigma + 1 small-|w| high-sigma + 2 background small-|w| low-sigma)
    let E_permpack := twoBlockMSE c_q w_hi sigma_lo sigma_hi w_lo sigma_lo sigma_lo
    let E_isolated := twoBlockMSE c_q w_hi sigma_lo sigma_lo w_lo sigma_hi sigma_lo
    -- Model A (2 large-|w| + 2 small-|w|: homogeneous |w| vs cross-paired / importance-inverted)
    let E_hom := twoBlockMSE c_q w_hi sigma_hi sigma_lo w_lo sigma_hi sigma_lo
    let E_cross := twoBlockMSE c_q w_hi sigma_lo sigma_hi w_hi sigma_hi sigma_lo
    let E_sort_inv := twoBlockMSE c_q w_hi sigma_hi sigma_hi w_hi sigma_lo sigma_lo
    -- Core positivity of the superblock range-gap factors
    (Z0 <ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi) ∧
     Z0 <ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi -ᶠ sigma_lo *ᶠ sigma_lo)) ∧
    -- (i) Forced `sigma * |w|` collision (Model B): exact excess `(w_hi^2 - w_lo^2) * (sigma_hi^2 - sigma_lo^2)`
    ((Z0 <ᶠ sigma_lo →
       sigma_lo *ᶠ w_lo <ᶠ sigma_lo *ᶠ w_hi ∧
       (Z0 <ᶠ w_lo → sigma_lo *ᶠ w_lo <ᶠ sigma_hi *ᶠ w_lo)) ∧
     E_permpack -ᶠ E_isolated =
       c_q *ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi -ᶠ sigma_lo *ᶠ sigma_lo) ∧
     E_isolated <ᶠ E_permpack ∧
     (sigma_lo = Z0 →
       E_permpack -ᶠ E_isolated =
         c_q *ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi))) ∧
    -- (ii) Homogeneous `|w|` superblock dominance (Model A): exact excess `(w_hi^2 - w_lo^2) * (sigma_hi^2 + sigma_lo^2)`
    (E_cross = E_sort_inv ∧
     E_cross -ᶠ E_hom =
       c_q *ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi +ᶠ sigma_lo *ᶠ sigma_lo) ∧
     c_q *ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi) ≤ᶠ E_cross -ᶠ E_hom ∧
     E_hom <ᶠ E_cross ∧
     E_hom <ᶠ E_sort_inv ∧
     (sigma_lo = Z0 →
       E_cross -ᶠ E_hom =
         c_q *ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi)) ∧
     (Z0 <ᶠ w_lo → Z0 <ᶠ sigma_lo → sigma_lo *ᶠ w_hi <ᶠ sigma_hi *ᶠ w_lo →
       sigma_lo *ᶠ w_lo <ᶠ sigma_lo *ᶠ w_hi ∧
       sigma_lo *ᶠ w_hi <ᶠ sigma_hi *ᶠ w_lo ∧
       sigma_hi *ᶠ w_lo <ᶠ sigma_hi *ᶠ w_hi)) := by
  intro E_permpack E_isolated E_hom E_cross E_sort_inv
  have hw_hi_pos : Z0 <ᶠ w_hi := lt_of_le_of_lt hw_nn hw_lt
  have hs_hi_pos : Z0 <ᶠ sigma_hi := lt_of_le_of_lt hs_nn hs_lt
  have hdw2_pos : Z0 <ᶠ w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo := by
    rw [sq_sub_sq]
    exact OrderedField.mul_pos _ _ (sub_pos_of_lt hw_lt) (add_pos_of_pos_of_nonneg hw_hi_pos hw_nn)
  have hds2_pos : Z0 <ᶠ sigma_hi *ᶠ sigma_hi -ᶠ sigma_lo *ᶠ sigma_lo := by
    rw [sq_sub_sq]
    exact OrderedField.mul_pos _ _ (sub_pos_of_lt hs_lt) (add_pos_of_pos_of_nonneg hs_hi_pos hs_nn)
  have hs_hi2_pos : Z0 <ᶠ sigma_hi *ᶠ sigma_hi := OrderedField.mul_pos _ _ hs_hi_pos hs_hi_pos
  have hpos_core1 : Z0 <ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi) :=
    OrderedField.mul_pos _ _ hdw2_pos hs_hi2_pos
  have hpos_core2 :
      Z0 <ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi -ᶠ sigma_lo *ᶠ sigma_lo) :=
    OrderedField.mul_pos _ _ hdw2_pos hds2_pos
  -- (i) Model B: Forced `sigma * |w|` collision
  have htrig_B : Z0 <ᶠ sigma_lo →
      sigma_lo *ᶠ w_lo <ᶠ sigma_lo *ᶠ w_hi ∧
      (Z0 <ᶠ w_lo → sigma_lo *ᶠ w_lo <ᶠ sigma_hi *ᶠ w_lo) := by
    intro hs_lo_pos
    exact ⟨mul_lt_mul_of_pos_left hw_lt hs_lo_pos,
           fun hw_lo_pos => mul_lt_mul_of_pos_right hs_lt hw_lo_pos⟩
  have hdiff_B :
      E_permpack -ᶠ E_isolated =
      c_q *ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi -ᶠ sigma_lo *ᶠ sigma_lo) := by
    dsimp [E_permpack, E_isolated, twoBlockMSE, superblockMSE]
    have hA : (sigma_lo *ᶠ sigma_lo +ᶠ sigma_hi *ᶠ sigma_hi) -ᶠ
        (sigma_lo *ᶠ sigma_lo +ᶠ sigma_lo *ᶠ sigma_lo) =
        sigma_hi *ᶠ sigma_hi -ᶠ sigma_lo *ᶠ sigma_lo := by
      rw [add_sub_add_comm, sub_self, OrderedField.zero_add]
    have hB : (sigma_lo *ᶠ sigma_lo +ᶠ sigma_lo *ᶠ sigma_lo) -ᶠ
        (sigma_hi *ᶠ sigma_hi +ᶠ sigma_lo *ᶠ sigma_lo) =
        ⁻ᶠ (sigma_hi *ᶠ sigma_hi -ᶠ sigma_lo *ᶠ sigma_lo) := by
      rw [add_sub_add_comm, sub_self, add_zero, neg_sub]
    calc (c_q *ᶠ (w_hi *ᶠ w_hi) *ᶠ (sigma_lo *ᶠ sigma_lo +ᶠ sigma_hi *ᶠ sigma_hi) +ᶠ
            c_q *ᶠ (w_lo *ᶠ w_lo) *ᶠ (sigma_lo *ᶠ sigma_lo +ᶠ sigma_lo *ᶠ sigma_lo)) -ᶠ
          (c_q *ᶠ (w_hi *ᶠ w_hi) *ᶠ (sigma_lo *ᶠ sigma_lo +ᶠ sigma_lo *ᶠ sigma_lo) +ᶠ
            c_q *ᶠ (w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi +ᶠ sigma_lo *ᶠ sigma_lo))
        = (c_q *ᶠ (w_hi *ᶠ w_hi) *ᶠ (sigma_lo *ᶠ sigma_lo +ᶠ sigma_hi *ᶠ sigma_hi) -ᶠ
            c_q *ᶠ (w_hi *ᶠ w_hi) *ᶠ (sigma_lo *ᶠ sigma_lo +ᶠ sigma_lo *ᶠ sigma_lo)) +ᶠ
          (c_q *ᶠ (w_lo *ᶠ w_lo) *ᶠ (sigma_lo *ᶠ sigma_lo +ᶠ sigma_lo *ᶠ sigma_lo) -ᶠ
            c_q *ᶠ (w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi +ᶠ sigma_lo *ᶠ sigma_lo)) :=
          add_sub_add_comm _ _ _ _
      _ = c_q *ᶠ (w_hi *ᶠ w_hi) *ᶠ (sigma_hi *ᶠ sigma_hi -ᶠ sigma_lo *ᶠ sigma_lo) +ᶠ
          c_q *ᶠ (w_lo *ᶠ w_lo) *ᶠ (⁻ᶠ (sigma_hi *ᶠ sigma_hi -ᶠ sigma_lo *ᶠ sigma_lo)) := by
          rw [← left_distrib_sub, ← left_distrib_sub, hA, hB]
      _ = c_q *ᶠ (w_hi *ᶠ w_hi) *ᶠ (sigma_hi *ᶠ sigma_hi -ᶠ sigma_lo *ᶠ sigma_lo) -ᶠ
          c_q *ᶠ (w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi -ᶠ sigma_lo *ᶠ sigma_lo) := by
          rw [mul_neg]; rfl
      _ = (c_q *ᶠ (w_hi *ᶠ w_hi) -ᶠ c_q *ᶠ (w_lo *ᶠ w_lo)) *ᶠ
            (sigma_hi *ᶠ sigma_hi -ᶠ sigma_lo *ᶠ sigma_lo) := (right_distrib_sub _ _ _).symm
      _ = c_q *ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ
            (sigma_hi *ᶠ sigma_hi -ᶠ sigma_lo *ᶠ sigma_lo) := by rw [← left_distrib_sub]
  have hlt_B : E_isolated <ᶠ E_permpack := by
    apply lt_of_sub_pos
    rw [hdiff_B, OrderedField.mul_assoc]
    exact OrderedField.mul_pos _ _ hc_pos hpos_core2
  have hzero_B : sigma_lo = Z0 →
      E_permpack -ᶠ E_isolated =
      c_q *ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi) := by
    intro hs0; rw [hdiff_B, hs0, mul_zero, sub_zero]
  -- (ii) Model A: Homogeneous `|w|` superblock dominance
  have heq_A : E_cross = E_sort_inv := by
    dsimp [E_cross, E_sort_inv, twoBlockMSE, superblockMSE]
    rw [← OrderedField.left_distrib, ← OrderedField.left_distrib]
    congr 1
    calc (sigma_lo *ᶠ sigma_lo +ᶠ sigma_hi *ᶠ sigma_hi) +ᶠ
          (sigma_hi *ᶠ sigma_hi +ᶠ sigma_lo *ᶠ sigma_lo)
        = (sigma_hi *ᶠ sigma_hi +ᶠ sigma_lo *ᶠ sigma_lo) +ᶠ
          (sigma_hi *ᶠ sigma_hi +ᶠ sigma_lo *ᶠ sigma_lo) := by
          rw [OrderedField.add_comm (sigma_lo *ᶠ sigma_lo) (sigma_hi *ᶠ sigma_hi)]
      _ = (sigma_hi *ᶠ sigma_hi +ᶠ sigma_hi *ᶠ sigma_hi) +ᶠ
          (sigma_lo *ᶠ sigma_lo +ᶠ sigma_lo *ᶠ sigma_lo) := by
          rw [OrderedField.add_assoc, add_left_comm (sigma_lo *ᶠ sigma_lo) (sigma_hi *ᶠ sigma_hi),
              ← OrderedField.add_assoc]
  have hdiff_A :
      E_cross -ᶠ E_hom =
      c_q *ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi +ᶠ sigma_lo *ᶠ sigma_lo) := by
    dsimp [E_cross, E_hom, twoBlockMSE, superblockMSE]
    rw [OrderedField.add_comm (sigma_lo *ᶠ sigma_lo) (sigma_hi *ᶠ sigma_hi),
        add_sub_add_comm, sub_self, OrderedField.zero_add,
        ← right_distrib_sub, ← left_distrib_sub]
  have hlb_A :
      c_q *ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi) ≤ᶠ E_cross -ᶠ E_hom := by
    rw [hdiff_A, OrderedField.left_distrib]
    have hnn : Z0 ≤ᶠ c_q *ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ (sigma_lo *ᶠ sigma_lo) :=
      OrderedField.mul_nonneg _ _
        (OrderedField.mul_nonneg _ _ (le_of_lt hc_pos) (le_of_lt hdw2_pos))
        (sq_nonneg sigma_lo)
    have hle := OrderedField.add_le_add_left Z0 _
      (c_q *ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi)) hnn
    rwa [add_zero] at hle
  have hlt_A : E_hom <ᶠ E_cross := by
    apply lt_of_sub_pos
    exact lt_of_lt_of_le (by rw [OrderedField.mul_assoc]; exact OrderedField.mul_pos _ _ hc_pos hpos_core1) hlb_A
  have hlt_inv : E_hom <ᶠ E_sort_inv := by rw [← heq_A]; exact hlt_A
  have hzero_A : sigma_lo = Z0 →
      E_cross -ᶠ E_hom =
      c_q *ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ (sigma_hi *ᶠ sigma_hi) := by
    intro hs0; rw [hdiff_A, hs0, mul_zero, add_zero]
  have htrig_A : Z0 <ᶠ w_lo → Z0 <ᶠ sigma_lo → sigma_lo *ᶠ w_hi <ᶠ sigma_hi *ᶠ w_lo →
      sigma_lo *ᶠ w_lo <ᶠ sigma_lo *ᶠ w_hi ∧
      sigma_lo *ᶠ w_hi <ᶠ sigma_hi *ᶠ w_lo ∧
      sigma_hi *ᶠ w_lo <ᶠ sigma_hi *ᶠ w_hi := by
    intro _ hs_lo_pos hmid
    exact ⟨mul_lt_mul_of_pos_left hw_lt hs_lo_pos, hmid, mul_lt_mul_of_pos_left hw_lt hs_hi_pos⟩
  exact ⟨⟨hpos_core1, hpos_core2⟩,
         ⟨htrig_B, hdiff_B, hlt_B, hzero_B⟩,
         ⟨heq_A, hdiff_A, hlb_A, hlt_A, hlt_inv, hzero_A, htrig_A⟩⟩

end FieldBasics

-- =========================================================================
-- THEOREM 22e: Non-Vacuity Certification on Exact Rationals (QField) &
--              Direct QField Instantiations of ALL 4 Headline Theorems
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

theorem theorem22e_qfield_nonvacuity :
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

theorem witness22a_qfield :
    -- (1) Muse-Glimmer high-SNR multi-sink (alpha = 74, b = 1):
    --     gamma* = 74/75, R(gamma*) = 1/75 < 1/74 = R(1) < 1 = R(0)
    smOptShrink (qmk 74 1) = qmk 74 75 ∧
    multiSinkRisk (qmk 74 1) (qmk 1 1) (smOptShrink (qmk 74 1)) = qmk 1 75 ∧
    multiSinkRisk (qmk 74 1) (qmk 1 1) (smOptShrink (qmk 74 1)) <ᶠ
      multiSinkRisk (qmk 74 1) (qmk 1 1) (O1 : QField) ∧
    multiSinkRisk (qmk 74 1) (qmk 1 1) (O1 : QField) <ᶠ
      multiSinkRisk (qmk 74 1) (qmk 1 1) (Z0 : QField) ∧
    -- (2) Low-SNR blowup cure (alpha = 1/2, b = 1):
    --     gamma* = 1/3, R(gamma*) = 2/3 < 1 = R(0) < 2 = R(1)
    smOptShrink (qmk 1 2) = qmk 1 3 ∧
    multiSinkRisk (qmk 1 2) (qmk 1 1) (smOptShrink (qmk 1 2)) = qmk 2 3 ∧
    multiSinkRisk (qmk 1 2) (qmk 1 1) (smOptShrink (qmk 1 2)) <ᶠ
      multiSinkRisk (qmk 1 2) (qmk 1 1) (Z0 : QField) ∧
    multiSinkRisk (qmk 1 2) (qmk 1 1) (Z0 : QField) <ᶠ
      multiSinkRisk (qmk 1 2) (qmk 1 1) (O1 : QField) := by
  have h74 := theorem22a_sherman_morrison_mmse_sink_shrinkage
    (qmk 74 1) (qmk 1 1) (O1 : QField) (q_lt (by decide))
  have h74_opt : multiSinkRisk (qmk 74 1) (qmk 1 1) (smOptShrink (qmk 74 1)) = qmk 1 75 := by
    rw [h74.2.1.2.1]; exact q_eq (by decide)
  have h74_lt1 : multiSinkRisk (qmk 74 1) (qmk 1 1) (smOptShrink (qmk 74 1)) <ᶠ
      multiSinkRisk (qmk 74 1) (qmk 1 1) (O1 : QField) :=
    (h74.2.2.2.2.2.2.2.1 (q_ne (by decide))).2
  have h74_1lt0 : multiSinkRisk (qmk 74 1) (qmk 1 1) (O1 : QField) <ᶠ
      multiSinkRisk (qmk 74 1) (qmk 1 1) (Z0 : QField) := by
    rw [h74.2.2.2.1, h74.2.2.1.1]; exact q_lt (by decide)
  have hhalf := theorem22a_sherman_morrison_mmse_sink_shrinkage
    (qmk 1 2) (qmk 1 1) (O1 : QField) (q_lt (by decide))
  have hhalf_opt : multiSinkRisk (qmk 1 2) (qmk 1 1) (smOptShrink (qmk 1 2)) = qmk 2 3 := by
    rw [hhalf.2.1.2.1]; exact q_eq (by decide)
  have hblow := hhalf.2.2.2.2.2.2.2.2 (q_lt (by decide)) (q_ne (by decide))
  exact ⟨q_eq (by decide), h74_opt, h74_lt1, h74_1lt0,
         q_eq (by decide), hhalf_opt, hblow.1, hblow.2⟩

theorem witness22b_qfield :
    -- H_SS = 10, H_RR = 20, s_RS = 4, mu_R = 2, mu_S = 3 -> H_RS = 10, dR = 1, wS = 5, qS = 21/5
    let dS_star := blockSchurTarget (qmk 10 1) (qmk 10 1) (qmk 1 1)
    let dS_dc := blockSchurTarget (qmk 10 1) (qmk 2 1 *ᶠ qmk 3 1) (qmk 1 1)
    let dS_cov := blockSchurTarget (qmk 10 1) (qmk 4 1) (qmk 1 1)
    dS_star = qmk (-1) 1 ∧
    block2MSE (qmk 10 1) (qmk 10 1) (qmk 20 1) dS_star (qmk 1 1) = qmk 10 1 ∧
    block2MSE (qmk 10 1) (qmk 10 1) (qmk 20 1) dS_star (qmk 1 1) <ᶠ
      (qmk 1 1 *ᶠ qmk 1 1) *ᶠ qmk 20 1 ∧
    block2MSE (qmk 10 1) (qmk 10 1) (qmk 20 1) dS_star (qmk 1 1) <ᶠ
      block2MSE (qmk 10 1) (qmk 10 1) (qmk 20 1) dS_dc (qmk 1 1) ∧
    block2MSE (qmk 10 1) (qmk 10 1) (qmk 20 1) dS_star (qmk 1 1) <ᶠ
      block2MSE (qmk 10 1) (qmk 10 1) (qmk 20 1) dS_cov (qmk 1 1) ∧
    block2MSE (qmk 10 1) (qmk 10 1) (qmk 20 1) (qmk 21 5 -ᶠ qmk 5 1) (qmk 1 1) = qmk 52 5 := by
  intro dS_star dS_dc dS_cov
  have h := theorem22b_block_schur_sink_last_exact_completion
    (qmk 10 1) (qmk 10 1) (qmk 20 1) (qmk 5 1) (qmk 21 5) (qmk 1 1) (q_lt (by decide))
  have hopt_val : block2MSE (qmk 10 1) (qmk 10 1) (qmk 20 1) dS_star (qmk 1 1) = qmk 10 1 := by
    rw [h.2.2.1]; exact q_eq (by decide)
  have hdom_strict : block2MSE (qmk 10 1) (qmk 10 1) (qmk 20 1) dS_star (qmk 1 1) <ᶠ
      (qmk 1 1 *ᶠ qmk 1 1) *ᶠ qmk 20 1 :=
    h.2.2.2.2.2.2.2.1.mpr ⟨q_ne (by decide), q_ne (by decide)⟩
  have hsp := h.2.2.2.2.2.2.2.2 (qmk 4 1) (qmk 2 1) (qmk 3 1) (q_eq (by decide))
  have hdc_lt := hsp.2.2.2.2.1 (q_ne (by decide)) (q_ne (by decide))
  have hcov_lt := hsp.2.2.2.2.2 (q_ne (by decide)) (q_ne (by decide)) (q_ne (by decide))
  have hq_val : block2MSE (qmk 10 1) (qmk 10 1) (qmk 20 1) (qmk 21 5 -ᶠ qmk 5 1) (qmk 1 1) = qmk 52 5 := by
    rw [h.1.2.2.2]; exact q_eq (by decide)
  exact ⟨q_eq (by decide), hopt_val, hdom_strict, hdc_lt, hcov_lt, hq_val⟩

theorem witness22c_qfield :
    -- (1) L12 attn_output IQ2_XXS (-10.9%): E_body=1000, c_dc=139/1000, eps_grid=3/100, S_sink=1000
    stockRequantErr (qmk 1000 1) (qmk 139 1000 *ᶠ qmk 1000 1) (qmk 3 100 *ᶠ qmk 1000 1) = qmk 891 1 ∧
    stockRequantErr (qmk 1000 1) (qmk 139 1000 *ᶠ qmk 1000 1) (qmk 3 100 *ᶠ qmk 1000 1) <ᶠ qmk 1000 1 ∧
    -- (2) Low-DC mid layer (dcTr = 3%): E_body=1000, c_dc=3/100, eps_grid=45/1000, S_sink=1000 -> favors Q1_H
    qmk 1000 1 <ᶠ
      stockRequantErr (qmk 1000 1) (qmk 3 100 *ᶠ qmk 1000 1) (qmk 45 1000 *ᶠ qmk 1000 1) ∧
    -- (3) 4-bit IQ4_XS reversal (E_body=100, same c_dc=139/1000, fixed delta=30) -> favors Q1_H
    qmk 100 1 <ᶠ
      stockRequantErr (qmk 100 1) (qmk 139 1000 *ᶠ qmk 100 1) (qmk 3 100 *ᶠ qmk 1000 1) := by
  have h1 := theorem22c_stock_requant_activation_boundary_law
    (qmk 1000 1) (qmk 139 1) (qmk 30 1) (q_le (by decide))
    (qmk 139 1000) (qmk 3 100) (qmk 1000 1)
  have hwin : stockRequantErr (qmk 1000 1) (qmk 139 1000 *ᶠ qmk 1000 1) (qmk 3 100 *ᶠ qmk 1000 1) <ᶠ
      qmk 1000 1 := h1.2.1.mpr (q_lt (by decide))
  have h2 := theorem22c_stock_requant_activation_boundary_law
    (qmk 1000 1) (qmk 30 1) (qmk 45 1) (q_le (by decide))
    (qmk 3 100) (qmk 45 1000) (qmk 1000 1)
  have hlowdc : qmk 1000 1 <ᶠ
      stockRequantErr (qmk 1000 1) (qmk 3 100 *ᶠ qmk 1000 1) (qmk 45 1000 *ᶠ qmk 1000 1) :=
    h2.2.2.1.mpr (q_lt (by decide))
  have h3 := theorem22c_stock_requant_activation_boundary_law
    (qmk 100 1) (qmk 139 10) (qmk 30 1) (q_le (by decide))
    (qmk 139 1000) (qmk 3 100) (qmk 1000 1)
  have h4bit : qmk 100 1 <ᶠ
      stockRequantErr (qmk 100 1) (qmk 139 1000 *ᶠ qmk 100 1) (qmk 3 100 *ᶠ qmk 1000 1) :=
    h3.2.2.1.mpr (q_lt (by decide))
  exact ⟨q_eq (by decide), hwin, hlowdc, h4bit⟩

theorem witness22d_qfield :
    -- Anti-PermPack (c_q = 1, w_lo = 4, w_hi = 5, sigma_lo = 2, sigma_hi = 3):
    -- Model B: E_isolated = 408 < 453 = E_permpack (+11.03% > +10% blowup!)
    -- Model A: E_hom = 533 < 650 = E_cross = E_sort_inv (+21.95% > +10% blowup!)
    twoBlockMSE (qmk 1 1) (qmk 5 1) (qmk 2 1) (qmk 2 1) (qmk 4 1) (qmk 3 1) (qmk 2 1) = qmk 408 1 ∧
    twoBlockMSE (qmk 1 1) (qmk 5 1) (qmk 2 1) (qmk 3 1) (qmk 4 1) (qmk 2 1) (qmk 2 1) = qmk 453 1 ∧
    twoBlockMSE (qmk 1 1) (qmk 5 1) (qmk 2 1) (qmk 2 1) (qmk 4 1) (qmk 3 1) (qmk 2 1) <ᶠ
      twoBlockMSE (qmk 1 1) (qmk 5 1) (qmk 2 1) (qmk 3 1) (qmk 4 1) (qmk 2 1) (qmk 2 1) ∧
    twoBlockMSE (qmk 1 1) (qmk 5 1) (qmk 3 1) (qmk 2 1) (qmk 4 1) (qmk 3 1) (qmk 2 1) = qmk 533 1 ∧
    twoBlockMSE (qmk 1 1) (qmk 5 1) (qmk 2 1) (qmk 3 1) (qmk 5 1) (qmk 3 1) (qmk 2 1) = qmk 650 1 ∧
    twoBlockMSE (qmk 1 1) (qmk 5 1) (qmk 3 1) (qmk 2 1) (qmk 4 1) (qmk 3 1) (qmk 2 1) <ᶠ
      twoBlockMSE (qmk 1 1) (qmk 5 1) (qmk 2 1) (qmk 3 1) (qmk 5 1) (qmk 3 1) (qmk 2 1) := by
  have h := theorem22d_anti_permpack_superblock_range_law
    (qmk 1 1) (qmk 4 1) (qmk 5 1) (qmk 2 1) (qmk 3 1)
    (q_lt (by decide)) (q_le (by decide)) (q_lt (by decide)) (q_le (by decide)) (q_lt (by decide))
  exact ⟨q_eq (by decide), q_eq (by decide), h.2.1.2.2.1,
         q_eq (by decide), q_eq (by decide), h.2.2.2.2.2.1⟩

end QFieldWitnesses

-- =========================================================================
-- THEOREM 22f: Concrete Integer/Rational Witnesses (0 Axioms via decide)
--              Grounded in Muse-Glimmer-1.5-30B Empirical Regimes
-- =========================================================================

theorem witness22a_sherman_morrison_mmse :
    -- (1) Muse-Glimmer high-SNR multi-sink (alpha = 74, b = 1):
    --     gamma* = 74/75, R(0) = 1, R(1) = 1/74, R(gamma*) = 1/75:
    --     R(0) - R(gamma*) = 74/75 (> 98.6% DC reduction), R(1) - R(gamma*) = 1/5550 > 0;
    ((74 : Int) + 1 = 75 ∧
     (74 : Int) * 75 = 5550 ∧
     (75 : Int) - 74 = 1 ∧
     (74 : Int) * 1000 > 986 * 75 ∧
     (1 : Int) * 74 < 1 * 75) ∧
    -- (2) Low-SNR blowup cure (alpha = 1/2, b = 1):
    --     gamma* = (1/2)/(3/2) = 1/3, R(0) = 1, R(1) = 2 (2x blowup!), R(gamma*) = 2/3 (-33.3%!):
    --     R(0) - R(gamma*) = 1/3, R(1) - R(gamma*) = 4/3, R(gamma*) < R(0) < R(1)
    ((2 : Int) < 3 ∧
     (3 : Int) < 6 ∧
     (3 : Int) - 2 = 1 ∧
     (6 : Int) - 2 = 4 ∧
     -- Exact square-completion check at gamma = 1:
     -- R(1) = 2 = 2/3 + ((3/2)/(1/2)) * (1 - 1/3)^2 = 2/3 + 3 * (4/9) = 6/3
     (2 : Int) * 3 + 3 * 4 = 2 * 9) := by
  decide

theorem witness22b_block_schur_dc_cov :
    -- H_SS = 10, H_RR = 20, s_RS = 4, mu_R = 2, mu_S = 3 -> H_RS = 4 + 6 = 10, dR = 1:
    -- Zero sink update:  MSE(0) = 20
    -- Optimal Block-Schur (dS* = -1 = -2/5 - 3/5): MSE(dS*) = 20 - 100/10 = 10 (-50%!)
    -- DC-only update (dS_dc = -3/5):  MSE = 10 + 16/10 = 58/5 > 10 (misses cov term 8/5!)
    -- Cov-only update (dS_cov = -2/5): MSE = 10 + 36/10 = 68/5 > 10 (misses DC term 18/5!)
    -- Discrete re-quant sink (qS - wS* = 1/5): MSE = 10 + 10/25 = 52/5 < 20 (overhead 2/5!)
    ((4 : Int) + 2 * 3 = 10 ∧
     (20 : Int) * 10 - 10 * 10 = 10 * 10 ∧
     (10 : Int) < 20 ∧
     (10 : Int) * 5 + 8 = 58 ∧ (50 : Int) < 58 ∧
     (10 : Int) * 5 + 18 = 68 ∧ (50 : Int) < 68 ∧
     (10 : Int) * 5 + 2 = 52 ∧ (52 : Int) < 20 * 5) := by
  decide

theorem witness22c_stock_requant_boundary :
    -- (1) Muse-Glimmer L12 attn_output IQ2_XXS (-10.9% win):
    --     E_body = 1000, G_center_schur = 139 (13.9%), delta_S_req = 30 (3.0%) -> E_Q3 = 891 (-10.9%)
    ((1000 : Int) - 139 + 30 = 891 ∧
     (1000 : Int) - 891 = 109 ∧
     (30 : Int) < 139 ∧
     (891 : Int) < 1000) ∧
    -- (2) Moderate 2-bit IQ2_XXS win (-5.6%): G = 86, delta_S_req = 30 -> E_Q3 = 944 (-5.6%)
    ((1000 : Int) - 86 + 30 = 944 ∧
     (1000 : Int) - 944 = 56 ∧
     (944 : Int) < 1000) ∧
    -- (3) Low-DC mid layer (dcTr = 3% -> G = 30 < 45 = delta_S_req): E_Q3 = 1015 > 1000 (Q1_H wins!)
    --     4-bit IQ4_XS (E_body = 100, c_dc = 13.9% -> G = 13.9 < 30): E_Q3 = 116.1 > 100 (Q1_H wins!)
    ((1000 : Int) - 30 + 45 = 1015 ∧
     (1000 : Int) < 1015 ∧
     (139 : Int) < 30 * 10 ∧
     (100 : Int) * 10 - 139 + 300 = 1161 ∧
     (1000 : Int) < 1161) := by
  decide

theorem witness22d_anti_permpack_range_blowup :
    -- Anti-PermPack (c_q = 1, w_lo = 4, w_hi = 5, sigma_lo = 2, sigma_hi = 3):
    -- Importance ordering triggers BOTH Model B (8 < 10, 8 < 12) and Model A (8 < 10 < 12 < 15):
    ((2 : Int) * 4 < 2 * 5 ∧
     (2 : Int) * 5 < 3 * 4 ∧
     (3 : Int) * 4 < 3 * 5) ∧
    -- Model B forced collision: E_iso = 408, E_permpack = 453, excess = (25-16)*(9-4) = 45 (> +10%!)
    ((2 : Int) * 25 * 4 + 16 * (9 + 4) = 408 ∧
     (25 : Int) * (9 + 4) + 2 * 16 * 4 = 453 ∧
     (453 : Int) - 408 = (25 - 16) * (9 - 4) ∧
     (11 : Int) * 408 < 10 * 453) ∧
    -- Model A homogeneous vs cross-paired: E_hom = 533, E_cross = 650, excess = 9*13 = 117 (+21.95% > +10%!)
    -- Special sigma_lo = 0 case: excess = (25 - 16) * 9 = 81;
    -- High-precision 2-weight example (w_lo = 9, w_hi = 10): 200/181 = +10.50% (> +10%!)
    (((25 : Int) + 16) * (9 + 4) = 533 ∧
     (2 : Int) * 25 * (9 + 4) = 650 ∧
     (650 : Int) - 533 = (25 - 16) * (9 + 4) ∧
     (11 : Int) * 533 < 10 * 650 ∧
     (25 - 16 : Int) * 9 = 81 ∧
     (11 : Int) * (100 + 81) < 10 * (2 * 100)) := by
  decide

-- =========================================================================
-- MANDATORY AXIOM AUDIT
--   T22a–T22d: ZERO axioms (pure constructive Lean 4 core)
--   T22e:      at most [propext, Quot.sound] (0 Classical.choice)
--   T22f:      ZERO axioms (by decide)
-- =========================================================================

#print axioms theorem22a_sherman_morrison_mmse_sink_shrinkage
#print axioms theorem22b_block_schur_sink_last_exact_completion
#print axioms theorem22c_stock_requant_activation_boundary_law
#print axioms theorem22d_anti_permpack_superblock_range_law
#print axioms theorem22e_qfield_nonvacuity
#print axioms witness22a_qfield
#print axioms witness22b_qfield
#print axioms witness22c_qfield
#print axioms witness22d_qfield
#print axioms witness22a_sherman_morrison_mmse
#print axioms witness22b_block_schur_dc_cov
#print axioms witness22c_stock_requant_boundary
#print axioms witness22d_anti_permpack_range_blowup

end Pillar22
