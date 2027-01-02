/-
  Pillar25_V4_Frontier_Sim_Limits.lean
  Formal Verification of Pillar XXV — Nagi V4 Frontier Headroom, Minimax Waterbed Cure,
  Zero-GPU Simulator (`Nagi-Sim`) Identifiability & Joint Rate-Width-Codec Limits
  (`Muse-Glimmer-1.5-30B` 2/3/4-Bit & General `L`-Layer Transformers):

    T25a. `theorem25a_five_channel_frontier_headroom_and_lattice_wall`:
          Over any constructive `OrderedField F` and arbitrary layer count `L` (`0` axioms):
          (1) First-principles channel derivations:
              - Exact square-completion of `T24g` OOD shrinkage loss
                `oodShrinkLoss e0 c s η - (e0 - c^2/(c + s)) = (c + s)(η - η*)^2 ≥ 0`
                (strictly `> 0 ↔ η ≠ s/(c + s)`, quantifying `E23 4.492` `η = 0.28` OOD gap);
              - Exact `Law #30` oracle VCQ split
                `G_vcq - fmax 0 (G_vcq - δ_req) = fmin G_vcq δ_req`, partitioning continuous
                oracle gain `G_vcq` into stock-reducible headroom `fmax 0 (G_vcq - δ_req) ≥ 0`
                plus codec-locked sink residue `fmin G_vcq δ_req ≥ 0`;
          (2) Exact 5-channel `Fin L` frontier separation `D_curr = D_wall + H_stock`
              (`H_stock ≥ 0`, separating irreducible lattice floor `D_wall = Σ_l w_l d_lat,l`
              from reducible allocation, gauge, shrinkage/OOD, stock-VCQ sink, and tail/guard
              channels), exact attainability at `(0, 0, η*, 0, 0)`, and universal stock floor
              `D_wall ≤ D'` & gain ceiling `D_curr - D' ≤ H_stock` for every stock build `D'`;
          (3) Exact `> ε` stock-headroom vs mandatory codec-crossing `iff` criterion:
              `(∃ valid stock build D', D_curr - D' > ε) ↔ H_stock > ε`, and contrapositive
              wall law: when `H_stock ≤ ε`, achieving `D_curr - D_beyond > ε` mathematically
              mandates piercing `D_beyond < D_wall` (changing codec, bitrate, or width);
          (4) Exact Zador `n`-D lattice hierarchy (`G_∞ < G_Leech < G_E8 < G_scalar`) and
              universal fixed-rate vector-quantization relative gain ceiling
              `(D_lat(G_code) - D_Shan(G_∞)) / D_lat(G_code) = (G_code - G_∞) / G_code < 1`.

    T25b. `theorem25b_minimax_multidomain_curvature_vs_waterbed` (Curing Law #26 Waterbed):
          Over any constructive `OrderedField F` (`0 sqrt`, `0` axioms):
          (1) Exact completion-of-squares for `λ`-weighted multi-domain quadratic Hessian
              objective `J_λ(x) = (1 - λ) L_1(x) + λ L_2(x)` around closed-form minimizer
              `x*(λ) = ((1 - λ) h_1 θ_1 + λ h_2 θ_2) / ((1 - λ) h_1 + λ h_2)` and exact
              per-domain displacements `x*(λ) - θ_1`, `x*(λ) - θ_2`;
          (2) Exact bidirectional simultaneous-improvement `iff` & closed-form minimax cure:
              `(∃ x, L_1(x) < L_1^base ∧ L_2(x) < L_2^base) ↔ θ_2 - θ_1 < R_1 + R_2`,
              constructively achieved by closed-form minimax Hessian weight
              `λ_mm = (h_1 R_1) / (h_1 R_1 + h_2 R_2) ∈ (0, 1)` yielding
              `x*(λ_mm) = (R_2 θ_1 + R_1 θ_2) / (R_1 + R_2)` and equalized strict contraction
              `(L_1(x*(λ_mm)) - e_1)/(h_1 R_1^2) = ((θ_2 - θ_1)/(R_1 + R_2))^2 = (L_2(x*(λ_mm)) - e_2)/(h_2 R_2^2) < 1`;
          (3) Exact `E23 L0..L5` FineWeb guard-rejection threshold: even when simultaneous
              improvement is feasible (`R_1 < θ_2 - θ_1 < R_1 + R_2`), over-concentrating
              weight on Domain 2 triggers strict Domain-1 regression `L_1(x*(λ)) > L_1^base`
              iff `λ > λ_crit = (h_1 R_1) / (h_1 R_1 + h_2 (θ_2 - θ_1 - R_1))`;
          (4) Zero-sum Pareto waterbed impossibility (`θ_2 - θ_1 ≥ R_1 + R_2`, where any
              `L_2(x) < L_2^base` forces `L_1(x) > L_1^base`) plus general `Fin D` simplex
              Pareto waterbed theorem over `D` domains.

    T25c. `theorem25c_nagi_sim_rank_preservation_and_canary_gate` (Question 2 — `Nagi-Sim`):
          Over any constructive `OrderedField F` and arbitrary `L`-layer trunk (`0` axioms):
          (1) `Fin L` Tier-1 additive surrogate `S_sim = Σ_l g_l q_l` plus 3 non-additive
              deployed error channels (`|η_inter| ≤ ε_inter`, `|η_tail| ≤ ε_tail`,
              `|η_hor| ≤ ε_hor`) satisfies `|L_true - S_sim| ≤ ε_surr = ε_inter + ε_tail + ε_hor`;
          (2) Exact universal rank-preservation `iff` & explicit inversion counterexample:
              - Sufficient margin `S(B) - S(A) > 2 ε_surr` guarantees `L_true(A) < L_true(B)`
                with certified gain `L_true(B) - L_true(A) ≥ (S(B) - S(A)) - 2 ε_surr > 0`;
              - Sharp converse: whenever `0 < S(B) - S(A) < 2 ε_surr`, explicit valid 3-channel
                residuals satisfy `S(A) < S(B)` yet `L_true(B) < L_true(A)` (strict rank
                inversion), yielding `(∀ valid L_A, L_B, L_A < L_B) ↔ 2 ε_surr < S(B) - S(A)`;
          (3) Pareto-frontier unidentifiability: when incumbent `B` sits within remaining
              headroom `H_stock ≤ 2 ε_surr` of `D_wall`, NO stock candidate `S(A) ≥ D_wall`
              can satisfy `S(B) - S(A) > 2 ε_surr` without shrinking `ε_surr`;
          (4) 3-Tier `Nagi-Sim` cascade envelope contraction (`2 ε_tier2 < 2 ε_tier1 < 2 ε_tier0`),
              proving why a `$1.50` Tier-2 GPU canary unlocks certification in the frontier
              band `2 ε_tier2 < H_stock ≤ 2 ε_tier1` where zero-GPU Tier-1 is blind.

    T25d. `theorem25d_joint_rate_width_codec_v4_dominance` (Question 3 — `P17` + `P19`):
          Over any constructive `OrderedField F` (`0` axioms):
          (1) Exact equal-byte-budget conservation laws:
              - `P17` high-precision sink lane (`ϕ_S` at `b_0 + Δb_hi`, `1 - ϕ_S` at
                `b_0 - (ϕ_S/(1 - ϕ_S)) Δb_hi`) preserves exact average bitrate `b_0` & row bits;
              - `P19` uniform `QK_K = 256`-aligned width pruning (`d_kept = 256(N - k)` at
                upgraded bitrate `b_kept = (N/(N - k)) b_0 > b_0`) preserves exact total row
                bits `d_kept * b_kept = (256 N) * b_0`, exact `Nat` `256`-divisibility (`0%`
                silent fallback), and exact FLOP reduction fraction `k / N > 0`;
          (2) Exact `P17` vs `Law #30`-gated Stock 2-Bit crossover `iff`:
              `D_stock - D_P17 = fmin G_vcq δ_req0 - (δ_req_hi + ΔE_fund)`, so
              `D_P17 < D_stock ↔ δ_req_hi + ΔE_fund < fmin G_vcq δ_req0` (rescuing `E25`
              tail-rejected layers where `G_vcq ≤ δ_req0` iff `δ_req_hi + ΔE_fund < G_vcq`);
          (3) Exact `P19` vs Stock 2-Bit crossover `iff` (`100%` stock `llama.cpp` + faster `tok/s`):
              `D_P19 < D_stock ↔ E_prune + δ_req_kept < ΔQ_rate + fmin G_vcq δ_req0`;
          (4) Exact `P19` vs `P17` V4 Track-A/Track-B dominance crossover `iff`:
              `D_P19 < D_P17 ↔ E_prune + δ_req_kept < ΔQ_rate + δ_req_hi + ΔE_fund`
              (and `D_P17 < D_P19` under the reverse strict inequality when SwiGLU `Law #27`
              conditional pruning variance `E_prune` exceeds rate-upgrade gain).

    T25e. `theorem25e_qfield_nonvacuity` & direct `QField` instantiations
          (`witness25a_qfield`..`witness25d_qfield`, `witness25g_qfield`) of ALL 5 headline
          V4 theorems (`[propext, Quot.sound]` only, `0 Classical.choice`).

    T25f. Concrete integer/rational empirical witnesses (`by decide`, `0` axioms) locked to
          `Muse-Glimmer-1.5-30B` (`E22-S2`, `E23`, `E24`, `E25`) & `E27` receipts.

    T25g. `theorem25g_p18_centered_vo_range_homogenization` & `witness25g_qfield`
          (Exact Closed-Form Solution to Open Problem `P18` inside `G_stock^eco`, `0` axioms):
          Proves exact bilinear `V ↔ O` output invariance, exact scale-invariance of
          output-projected row-wise `W_V` (`Q4_K/Q8_0`) quantization variance, and exact
          unique global optimality of range-homogenizing sink gauge `s_S* = M_R / M_S` on
          `E_{W_O}(s_S) = c_q (fmax (s_S M_S) M_R)^2 (Σ_R + H_S / s_S^2)` over all `s_S > 0`,
          quantifying `E25`'s uncentered `s_uncent > M_R / M_S` superblock excess
          `c_q ((s_uncent M_S)^2 - M_R^2) Σ_R > 0`.

  Zero external dependencies (pure Lean 4.37.1 core), zero `sorry`, zero `admit`,
  zero custom axioms, ZERO axioms in ALL abstract theorems (`T25a–T25d, T25g`),
  ZERO `Classical.choice` in ALL `QField` instantiations (`T25e, witness25g_qfield`),
  and ZERO axioms in ALL concrete empirical witnesses (`T25f`).
-/

set_option linter.unusedVariables true

namespace Pillar25

class OrderedField (F : Type) where
  zero : F
  one : F
  add : F → F → F
  neg : F → F
  mul : F → F → F
  inv : F → F
  lt : F → F → Prop
  le : F → F → Prop
  decLe : ∀ a b : F, Decidable (le a b)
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

instance instDecidableOrderedLe {F : Type} [OrderedField F] (a b : F) :
    Decidable (OrderedField.le a b) :=
  OrderedField.decLe a b

instance instDecidableOrderedLt {F : Type} [OrderedField F] (a b : F) :
    Decidable (OrderedField.lt a b) :=
  match OrderedField.decLe a b, OrderedField.decLe b a with
  | isTrue hab, isFalse hnba =>
    isTrue ((OrderedField.lt_iff_le_not_le a b).mpr ⟨hab, hnba⟩)
  | isFalse hnab, _ =>
    isFalse (fun hlt => hnab ((OrderedField.lt_iff_le_not_le a b).mp hlt).1)
  | _, isTrue hba =>
    isFalse (fun hlt => ((OrderedField.lt_iff_le_not_le a b).mp hlt).2 hba)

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

def fabs (x : F) : F := if Z0 ≤ᶠ x then x else ⁻ᶠ x
def fmin (a b : F) : F := if a <ᶠ b then a else b
def fmax (a b : F) : F := if a <ᶠ b then b else a

-- -------------------------------------------------------------------------
-- Core Constructive Algebraic & Order Lemmas (All `private`, 0 Axioms)
-- -------------------------------------------------------------------------

private theorem ite_pos {P : Prop} [Decidable P] {α : Type} (h : P) (a b : α) :
    (if P then a else b) = a := by
  split
  · rfl
  · rename_i hn; exact False.elim (hn h)

private theorem ite_neg {P : Prop} [Decidable P] {α : Type} (h : ¬ P) (a b : α) :
    (if P then a else b) = b := by
  split
  · rename_i hp; exact False.elim (h hp)
  · rfl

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

private theorem add_sub_assoc (a b c : F) : a +ᶠ (b -ᶠ c) = (a +ᶠ b) -ᶠ c := by
  unfold fsub; exact (OrderedField.add_assoc a b (⁻ᶠ c)).symm

private theorem add_sub_add_comm (a b c d : F) :
    (a +ᶠ b) -ᶠ (c +ᶠ d) = (a -ᶠ c) +ᶠ (b -ᶠ d) := by
  unfold fsub
  rw [neg_add, OrderedField.add_assoc a b, add_left_comm b (⁻ᶠ c) (⁻ᶠ d),
      ← OrderedField.add_assoc a (⁻ᶠ c)]

private theorem add_add_add_comm (a b c d : F) :
    (a +ᶠ b) +ᶠ (c +ᶠ d) = (a +ᶠ c) +ᶠ (b +ᶠ d) := by
  rw [OrderedField.add_assoc a b, add_left_comm b c d, ← OrderedField.add_assoc a c]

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

private theorem sq_sub_comm (u v : F) : (u -ᶠ v) *ᶠ (u -ᶠ v) = (v -ᶠ u) *ᶠ (v -ᶠ u) := by
  rw [← neg_sub v u, neg_mul_neg]

private theorem sq_sub_sq (a b : F) : a *ᶠ a -ᶠ b *ᶠ b = (a -ᶠ b) *ᶠ (a +ᶠ b) := by
  rw [right_distrib_sub, OrderedField.left_distrib, OrderedField.left_distrib,
      OrderedField.mul_comm b a, sub_add_eq_sub_sub, add_sub_cancel]

private theorem le_of_lt {a b : F} (h : a <ᶠ b) : a ≤ᶠ b :=
  (OrderedField.lt_iff_le_not_le a b).mp h |>.1

private theorem not_le_of_lt {a b : F} (h : a <ᶠ b) : ¬ b ≤ᶠ a :=
  (OrderedField.lt_iff_le_not_le a b).mp h |>.2

private theorem not_lt_of_ge {a b : F} (h : b ≤ᶠ a) : ¬ a <ᶠ b :=
  fun hlt => not_le_of_lt hlt h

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

private theorem le_of_not_lt {a b : F} (h : ¬ a <ᶠ b) : b ≤ᶠ a := by
  rcases OrderedField.le_total b a with hba | hab
  · exact hba
  · by_cases hba : b ≤ᶠ a
    · exact hba
    · exact False.elim (h ((OrderedField.lt_iff_le_not_le a b).mpr ⟨hab, hba⟩))

private theorem add_le_add_right {a b : F} (h : a ≤ᶠ b) (c : F) : a +ᶠ c ≤ᶠ b +ᶠ c := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact OrderedField.add_le_add_left a b c h

private theorem add_le_add {a b c d : F} (h1 : a ≤ᶠ b) (h2 : c ≤ᶠ d) : a +ᶠ c ≤ᶠ b +ᶠ d :=
  OrderedField.le_trans _ _ _ (add_le_add_right h1 c) (OrderedField.add_le_add_left c d b h2)

private theorem neg_le_neg {a b : F} (h : a ≤ᶠ b) : ⁻ᶠb ≤ᶠ ⁻ᶠa := by
  have h1 := add_le_add_right h (⁻ᶠa +ᶠ ⁻ᶠb)
  rwa [← OrderedField.add_assoc a (⁻ᶠa) (⁻ᶠb), add_right_neg, OrderedField.zero_add,
       add_left_comm b (⁻ᶠa) (⁻ᶠb), add_right_neg, add_zero] at h1

private theorem sub_le_sub {a b c d : F} (h1 : a ≤ᶠ b) (h2 : c ≤ᶠ d) : a -ᶠ d ≤ᶠ b -ᶠ c :=
  add_le_add h1 (neg_le_neg h2)

private theorem add_nonneg {a b : F} (ha : Z0 ≤ᶠ a) (hb : Z0 ≤ᶠ b) : Z0 ≤ᶠ a +ᶠ b := by
  have h := add_le_add ha hb; rwa [add_zero] at h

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

private theorem add_lt_add {a b c d : F} (h1 : a <ᶠ b) (h2 : c <ᶠ d) : a +ᶠ c <ᶠ b +ᶠ d :=
  lt_trans (add_lt_add_right h1 c) (add_lt_add_left h2 b)

private theorem add_pos {a b : F} (ha : Z0 <ᶠ a) (hb : Z0 <ᶠ b) : Z0 <ᶠ a +ᶠ b := by
  have h := add_lt_add_left hb a; rw [add_zero] at h; exact lt_trans ha h

private theorem add_pos_of_pos_of_nonneg {a b : F} (ha : Z0 <ᶠ a) (hb : Z0 ≤ᶠ b) : Z0 <ᶠ a +ᶠ b := by
  have h := OrderedField.add_le_add_left Z0 b a hb; rw [add_zero] at h; exact lt_of_lt_of_le ha h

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

private theorem sub_pos_iff {a b : F} : Z0 <ᶠ a -ᶠ b ↔ b <ᶠ a :=
  ⟨lt_of_sub_pos, sub_pos_of_lt⟩

private theorem neg_pos_of_neg {a : F} (ha : a <ᶠ Z0) : Z0 <ᶠ ⁻ᶠa := by
  have h := sub_pos_of_lt ha; rwa [zero_sub] at h

private theorem neg_nonneg_of_nonpos {a : F} (ha : a ≤ᶠ Z0) : Z0 ≤ᶠ ⁻ᶠa := by
  have h := sub_nonneg_of_le ha; rwa [zero_sub] at h

private theorem mul_lt_mul_of_pos_left {a b c : F} (h : a <ᶠ b) (hc : Z0 <ᶠ c) : c *ᶠ a <ᶠ c *ᶠ b := by
  apply lt_of_sub_pos; rw [← left_distrib_sub]
  exact OrderedField.mul_pos c (b -ᶠ a) hc (sub_pos_of_lt h)

private theorem mul_lt_mul_of_pos_right {a b c : F} (h : a <ᶠ b) (hc : Z0 <ᶠ c) : a *ᶠ c <ᶠ b *ᶠ c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_lt_mul_of_pos_left h hc

private theorem mul_le_mul_of_nonneg_left {a b c : F} (h : a ≤ᶠ b) (hc : Z0 ≤ᶠ c) : c *ᶠ a ≤ᶠ c *ᶠ b := by
  apply le_of_sub_nonneg; rw [← left_distrib_sub]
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

private theorem zero_lt_two : (Z0 : F) <ᶠ ftwo := add_pos zero_lt_one zero_lt_one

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

private theorem div_mul_cancel {a b : F} (hb : b ≠ Z0) : (a /ᶠ b) *ᶠ b = a := by
  unfold fdiv
  rw [OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv b) b,
      OrderedField.mul_inv_cancel b hb, mul_one]

private theorem mul_div_cancel {a b : F} (hb : b ≠ Z0) : b *ᶠ (a /ᶠ b) = a := by
  rw [OrderedField.mul_comm, div_mul_cancel hb]

private theorem div_self {a : F} (ha : a ≠ Z0) : a /ᶠ a = O1 := by
  unfold fdiv; exact OrderedField.mul_inv_cancel a ha

private theorem div_mul_eq_mul_div (a b c : F) : (a /ᶠ b) *ᶠ c = (a *ᶠ c) /ᶠ b := by
  unfold fdiv; exact mul_right_comm a (OrderedField.inv b) c

private theorem mul_div_assoc (a b c : F) : a *ᶠ (b /ᶠ c) = (a *ᶠ b) /ᶠ c := by
  unfold fdiv; exact (OrderedField.mul_assoc a b (OrderedField.inv c)).symm

private theorem div_add_div_same (a b c : F) : a /ᶠ c +ᶠ b /ᶠ c = (a +ᶠ b) /ᶠ c := by
  unfold fdiv; exact (right_distrib a b (OrderedField.inv c)).symm

private theorem div_sub_div_same (a b c : F) : a /ᶠ c -ᶠ b /ᶠ c = (a -ᶠ b) /ᶠ c := by
  unfold fdiv; exact (right_distrib_sub a b (OrderedField.inv c)).symm

private theorem div_mul_div (a b c d : F) (hb : b ≠ Z0) (hd : d ≠ Z0) :
    (a /ᶠ b) *ᶠ (c /ᶠ d) = (a *ᶠ c) /ᶠ (b *ᶠ d) := by
  have hbd : b *ᶠ d ≠ Z0 := mul_ne_zero hb hd
  apply mul_right_cancel hbd
  rw [div_mul_cancel hbd]
  calc ((a /ᶠ b) *ᶠ (c /ᶠ d)) *ᶠ (b *ᶠ d)
      = ((a /ᶠ b) *ᶠ b) *ᶠ ((c /ᶠ d) *ᶠ d) := by
        rw [OrderedField.mul_assoc (a /ᶠ b) (c /ᶠ d) (b *ᶠ d),
            ← OrderedField.mul_assoc (c /ᶠ d) b d,
            OrderedField.mul_comm (c /ᶠ d) b,
            OrderedField.mul_assoc b (c /ᶠ d) d,
            ← OrderedField.mul_assoc (a /ᶠ b) b ((c /ᶠ d) *ᶠ d)]
    _ = a *ᶠ c := by rw [div_mul_cancel hb, div_mul_cancel hd]

private theorem div_lt_iff_lt_mul {a b c : F} (hb : Z0 <ᶠ b) :
    a /ᶠ b <ᶠ c ↔ a <ᶠ c *ᶠ b := by
  have hb_ne : b ≠ Z0 := (ne_of_lt hb).symm
  constructor
  · intro hlt; have hm := mul_lt_mul_of_pos_right hlt hb; rwa [div_mul_cancel hb_ne] at hm
  · intro hlt
    have hm := mul_lt_mul_of_pos_right hlt (inv_pos hb)
    change a /ᶠ b <ᶠ (c *ᶠ b) *ᶠ OrderedField.inv b at hm
    rwa [OrderedField.mul_assoc, OrderedField.mul_inv_cancel b hb_ne, mul_one] at hm

private theorem lt_div_iff_mul_lt {a b c : F} (hc : Z0 <ᶠ c) :
    a <ᶠ b /ᶠ c ↔ a *ᶠ c <ᶠ b := by
  have hc_ne : c ≠ Z0 := (ne_of_lt hc).symm
  constructor
  · intro hlt; have hm := mul_lt_mul_of_pos_right hlt hc; rwa [div_mul_cancel hc_ne] at hm
  · intro hlt
    have hm := mul_lt_mul_of_pos_right hlt (inv_pos hc)
    change (a *ᶠ c) *ᶠ OrderedField.inv c <ᶠ b /ᶠ c at hm
    rwa [OrderedField.mul_assoc, OrderedField.mul_inv_cancel c hc_ne, mul_one] at hm

private theorem mul_pos_iff_pos_of_pos_left {a b : F} (ha : Z0 <ᶠ a) :
    Z0 <ᶠ a *ᶠ b ↔ Z0 <ᶠ b := by
  constructor
  · intro h
    have hm := mul_lt_mul_of_pos_left h (inv_pos ha)
    rw [mul_zero, ← OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv a) a,
        OrderedField.mul_inv_cancel a (ne_of_lt ha).symm, OrderedField.one_mul] at hm
    exact hm
  · intro hb; exact OrderedField.mul_pos a b ha hb

private theorem mul_lt_mul_left_iff {a b c : F} (hc : Z0 <ᶠ c) :
    c *ᶠ a <ᶠ c *ᶠ b ↔ a <ᶠ b := by
  constructor
  · intro h
    have hpos : Z0 <ᶠ c *ᶠ (b -ᶠ a) := by rw [left_distrib_sub]; exact sub_pos_of_lt h
    exact lt_of_sub_pos ((mul_pos_iff_pos_of_pos_left hc).mp hpos)
  · intro h; exact mul_lt_mul_of_pos_left h hc

private theorem sq_lt_sq_of_nonneg {a b : F} (ha : Z0 ≤ᶠ a) (h : a <ᶠ b) :
    a *ᶠ a <ᶠ b *ᶠ b := by
  apply lt_of_sub_pos
  rw [sq_sub_sq]
  exact OrderedField.mul_pos _ _ (sub_pos_of_lt h) (add_pos_of_pos_of_nonneg (lt_of_le_of_lt ha h) ha)

-- -------------------------------------------------------------------------
-- Constructive `fabs`, `fmin`, `fmax` & Finite Sums (`sumFin`, 0 Axioms)
-- -------------------------------------------------------------------------

private theorem fabs_of_nonneg {x : F} (hx : Z0 ≤ᶠ x) : fabs x = x := by
  unfold fabs; exact ite_pos hx x (⁻ᶠ x)

private theorem fabs_neg_of_nonneg {x : F} (hx : Z0 ≤ᶠ x) : fabs (⁻ᶠ x) = x := by
  unfold fabs
  by_cases hnx : Z0 ≤ᶠ ⁻ᶠ x
  · rw [ite_pos hnx]
    have hx0 : x ≤ᶠ Z0 := by
      have h1 := neg_le_neg hnx; rwa [neg_neg, neg_zero] at h1
    have heq : x = Z0 := OrderedField.le_antisymm x Z0 hx0 hx
    rw [heq, neg_zero]
  · rw [ite_neg hnx, neg_neg]

private theorem fabs_nonneg (x : F) : Z0 ≤ᶠ fabs x := by
  unfold fabs
  by_cases hx : Z0 ≤ᶠ x
  · rw [ite_pos hx]; exact hx
  · rw [ite_neg hx]
    rcases OrderedField.le_total x Z0 with hle | hge
    · exact neg_nonneg_of_nonpos hle
    · exact False.elim (hx hge)

private theorem fabs_sq (x : F) : fabs x *ᶠ fabs x = x *ᶠ x := by
  unfold fabs
  by_cases hx : Z0 ≤ᶠ x
  · rw [ite_pos hx]
  · rw [ite_neg hx]; exact neg_mul_neg x x

private theorem self_le_fabs (x : F) : x ≤ᶠ fabs x := by
  unfold fabs
  by_cases hx : Z0 ≤ᶠ x
  · rw [ite_pos hx]; exact OrderedField.le_refl x
  · rw [ite_neg hx]
    rcases OrderedField.le_total x Z0 with hle | hge
    · exact OrderedField.le_trans x Z0 (⁻ᶠ x) hle (neg_nonneg_of_nonpos hle)
    · exact False.elim (hx hge)

private theorem neg_le_fabs (x : F) : ⁻ᶠ x ≤ᶠ fabs x := by
  unfold fabs
  by_cases hx : Z0 ≤ᶠ x
  · rw [ite_pos hx]
    have hnx : ⁻ᶠ x ≤ᶠ Z0 := by
      have h1 := neg_le_neg hx; rwa [neg_zero] at h1
    exact OrderedField.le_trans (⁻ᶠ x) Z0 x hnx hx
  · rw [ite_neg hx]; exact OrderedField.le_refl (⁻ᶠ x)

private theorem fabs_add_le (u v : F) : fabs (u +ᶠ v) ≤ᶠ fabs u +ᶠ fabs v := by
  unfold fabs
  by_cases huv : Z0 ≤ᶠ u +ᶠ v
  · rw [ite_pos huv]; exact add_le_add (self_le_fabs u) (self_le_fabs v)
  · rw [ite_neg huv, neg_add]; exact add_le_add (neg_le_fabs u) (neg_le_fabs v)

private theorem fabs_le_iff (x b : F) : fabs x ≤ᶠ b ↔ (⁻ᶠ b ≤ᶠ x ∧ x ≤ᶠ b) := by
  constructor
  · intro h
    refine ⟨?_, OrderedField.le_trans x (fabs x) b (self_le_fabs x) h⟩
    have h1 : ⁻ᶠ x ≤ᶠ b := OrderedField.le_trans (⁻ᶠ x) (fabs x) b (neg_le_fabs x) h
    have h2 := neg_le_neg h1; rwa [neg_neg] at h2
  · rintro ⟨hlo, hhi⟩
    unfold fabs
    by_cases hx : Z0 ≤ᶠ x
    · rw [ite_pos hx]; exact hhi
    · rw [ite_neg hx]
      have h1 := neg_le_neg hlo; rwa [neg_neg] at h1

private theorem fabs_lt_fabs_iff_sq_lt_sq (u v : F) :
    fabs u <ᶠ fabs v ↔ u *ᶠ u <ᶠ v *ᶠ v := by
  constructor
  · intro h
    have hsq := sq_lt_sq_of_nonneg (fabs_nonneg u) h
    rwa [fabs_sq u, fabs_sq v] at hsq
  · intro hsq
    rw [← fabs_sq u, ← fabs_sq v] at hsq
    rcases OrderedField.le_total (fabs v) (fabs u) with hvu | huv
    · have h1 : fabs v *ᶠ fabs v ≤ᶠ fabs v *ᶠ fabs u :=
        mul_le_mul_of_nonneg_left hvu (fabs_nonneg v)
      have h2 : fabs v *ᶠ fabs u ≤ᶠ fabs u *ᶠ fabs u :=
        mul_le_mul_of_nonneg_right hvu (fabs_nonneg u)
      exact False.elim (not_le_of_lt hsq (OrderedField.le_trans _ _ _ h1 h2))
    · by_cases hvu : fabs v ≤ᶠ fabs u
      · have heq : fabs u = fabs v := OrderedField.le_antisymm _ _ huv hvu
        rw [heq] at hsq; exact False.elim (lt_irrefl _ hsq)
      · exact (OrderedField.lt_iff_le_not_le (fabs u) (fabs v)).mpr ⟨huv, hvu⟩

private theorem sub_fmin_eq_fmax_zero (a b : F) :
    b -ᶠ fmin a b = fmax Z0 (b -ᶠ a) := by
  unfold fmin fmax
  by_cases h : a <ᶠ b
  · have hpos : Z0 <ᶠ b -ᶠ a := sub_pos_of_lt h
    rw [ite_pos h, ite_pos hpos]
  · have hnpos : ¬ Z0 <ᶠ b -ᶠ a := fun hp => h (lt_of_sub_pos hp)
    rw [ite_neg h, ite_neg hnpos, sub_self]

private theorem sub_fmax_zero_sub_eq_fmin (G d : F) :
    G -ᶠ fmax Z0 (G -ᶠ d) = fmin G d := by
  unfold fmax fmin
  by_cases h : Z0 <ᶠ G -ᶠ d
  · have hd_lt : d <ᶠ G := lt_of_sub_pos h
    have hnot : ¬ G <ᶠ d := not_lt_of_ge (le_of_lt hd_lt)
    rw [ite_pos h, ite_neg hnot, sub_sub_eq_add, sub_self, OrderedField.zero_add]
  · rw [ite_neg h, sub_zero]
    have hle : G ≤ᶠ d := le_of_not_lt (fun hdg => h (sub_pos_of_lt hdg))
    by_cases hlt : G <ᶠ d
    · rw [ite_pos hlt]
    · rw [ite_neg hlt]; exact OrderedField.le_antisymm G d hle (le_of_not_lt hlt)

private theorem zero_le_fmax_zero (x : F) : Z0 ≤ᶠ fmax Z0 x := by
  unfold fmax
  by_cases h : Z0 <ᶠ x
  · rw [ite_pos h]; exact le_of_lt h
  · rw [ite_neg h]; exact OrderedField.le_refl Z0

private theorem fmin_nonneg {a b : F} (ha : Z0 ≤ᶠ a) (hb : Z0 ≤ᶠ b) : Z0 ≤ᶠ fmin a b := by
  unfold fmin
  by_cases h : a <ᶠ b
  · rw [ite_pos h]; exact ha
  · rw [ite_neg h]; exact hb

def sumFin : ∀ {k : Nat}, (Fin k → F) → F
  | 0, _ => Z0
  | _ + 1, f => sumFin (fun i => f i.castSucc) +ᶠ f (Fin.last _)

def sumFinExcept {k : Nat} (skip : Fin k) (f : Fin k → F) : F :=
  sumFin (fun j => if j = skip then Z0 else f j)

private theorem sumFin_congr : ∀ {k : Nat} {f g : Fin k → F}, (∀ i, f i = g i) → sumFin f = sumFin g
  | 0, _, _, _ => rfl
  | _ + 1, _, _, h => by
    dsimp [sumFin]
    rw [sumFin_congr (fun i => h i.castSucc), h (Fin.last _)]

private theorem sumFin_zero : ∀ {k : Nat}, sumFin (fun _ : Fin k => (Z0 : F)) = Z0
  | 0 => rfl
  | _ + 1 => by dsimp [sumFin]; rw [sumFin_zero, add_zero]

private theorem sumFin_add : ∀ {k : Nat} (f g : Fin k → F),
    sumFin (fun i => f i +ᶠ g i) = sumFin f +ᶠ sumFin g
  | 0, _, _ => (add_zero Z0).symm
  | _ + 1, f, g => by
    dsimp [sumFin]
    rw [sumFin_add (fun i => f i.castSucc) (fun i => g i.castSucc), add_add_add_comm]

private theorem sumFin_sub : ∀ {k : Nat} (f g : Fin k → F),
    sumFin (fun i => f i -ᶠ g i) = sumFin f -ᶠ sumFin g
  | 0, _, _ => (sub_self Z0).symm
  | _ + 1, f, g => by
    dsimp [sumFin]
    rw [sumFin_sub (fun i => f i.castSucc) (fun i => g i.castSucc), add_sub_add_comm]

private theorem sumFin_mul_left : ∀ {k : Nat} (c : F) (f : Fin k → F),
    sumFin (fun i => c *ᶠ f i) = c *ᶠ sumFin f
  | 0, c, _ => (mul_zero c).symm
  | _ + 1, c, f => by
    dsimp [sumFin]
    rw [sumFin_mul_left c (fun i => f i.castSucc), OrderedField.left_distrib]

private theorem sumFin_nonneg : ∀ {k : Nat} {f : Fin k → F},
    (∀ i, Z0 ≤ᶠ f i) → Z0 ≤ᶠ sumFin f
  | 0, _, _ => OrderedField.le_refl Z0
  | _ + 1, _, h => add_nonneg (sumFin_nonneg (fun i => h i.castSucc)) (h (Fin.last _))

private theorem sumFin_le_sumFin : ∀ {k : Nat} {f g : Fin k → F},
    (∀ i, f i ≤ᶠ g i) → sumFin f ≤ᶠ sumFin g
  | 0, _, _, _ => OrderedField.le_refl Z0
  | _ + 1, _, _, h => add_le_add (sumFin_le_sumFin (fun i => h i.castSucc)) (h (Fin.last _))

private theorem sumFin_single : ∀ {k : Nat} (i : Fin k) (c : F),
    sumFin (fun j : Fin k => if j = i then c else Z0) = c
  | 0, i, _ => Fin.elim0 i
  | k + 1, i, c => by
    dsimp [sumFin]
    by_cases hlast : Fin.last k = i
    · have hprev : ∀ j : Fin k, (if j.castSucc = i then c else Z0) = Z0 := by
        intro j
        have hne : j.castSucc ≠ i := by
          intro heq
          have hv : j.val = k := congrArg Fin.val (heq.trans hlast.symm)
          exact Nat.ne_of_lt j.isLt hv
        exact ite_neg hne c Z0
      rw [sumFin_congr hprev, sumFin_zero, OrderedField.zero_add, ite_pos hlast]
    · have hilt : i.val < k :=
        Nat.lt_of_le_of_ne (Nat.le_of_lt_succ i.isLt) (fun heq => hlast (Fin.ext heq.symm))
      let i' : Fin k := ⟨i.val, hilt⟩
      have hprev : ∀ j : Fin k, (if j.castSucc = i then c else Z0) = (if j = i' then c else Z0) := by
        intro j
        by_cases hj : j = i'
        · subst hj
          have h1 : i'.castSucc = i := Fin.ext rfl
          rw [ite_pos h1, ite_pos rfl]
        · have h1 : j.castSucc ≠ i :=
            fun heq => hj (Fin.ext (congrArg (fun x : Fin (k + 1) => x.val) heq))
          rw [ite_neg h1, ite_neg hj]
      rw [sumFin_congr hprev, sumFin_single i' c, ite_neg hlast, add_zero]

private theorem sumFin_split_at {k : Nat} (i : Fin k) (f : Fin k → F) :
    sumFin f = sumFinExcept i f +ᶠ f i := by
  unfold sumFinExcept
  have h1 : sumFin (fun j : Fin k => (if j = i then Z0 else f j) +ᶠ (if j = i then f i else Z0)) =
      sumFin f := by
    apply sumFin_congr
    intro j
    by_cases hj : j = i
    · subst hj; rw [ite_pos rfl, ite_pos rfl, OrderedField.zero_add]
    · rw [ite_neg hj, ite_neg hj, add_zero]
  rw [← h1, sumFin_add, sumFin_single i (f i)]

private theorem sumFin_pos_of_nonneg_of_pos {k : Nat} {f : Fin k → F}
    (hnn : ∀ i, Z0 ≤ᶠ f i) (i₀ : Fin k) (hpos : Z0 <ᶠ f i₀) :
    Z0 <ᶠ sumFin f := by
  rw [sumFin_split_at i₀ f]
  have hex : Z0 ≤ᶠ sumFinExcept i₀ f := by
    unfold sumFinExcept
    apply sumFin_nonneg; intro j
    by_cases hj : j = i₀
    · rw [ite_pos hj]; exact OrderedField.le_refl Z0
    · rw [ite_neg hj]; exact hnn j
  exact add_pos_of_nonneg_of_pos hex hpos

-- =========================================================================
-- SECTION 1 (T25a): Exact 5-Channel Frontier Headroom Decomposition,
--                   Stock-GGUF Lattice Wall `iff` Criterion & Zador Hierarchy
-- =========================================================================

/-- `T24g` bitrate-adaptive OOD correlation-shrinkage loss (`e0 - 2(1-η)c + (1-η)^2(c+s)`). -/
def oodShrinkLossV4 (e0 c s eta : F) : F :=
  (e0 -ᶠ (O1 -ᶠ eta) *ᶠ (ftwo *ᶠ c)) +ᶠ ((O1 -ᶠ eta) *ᶠ (O1 -ᶠ eta)) *ᶠ (c +ᶠ s)

/-- Closed-form optimal bitrate-adaptive OOD shrinkage `η* = s / (c + s)` (`Law #35`). -/
def optEtaV4 (c s : F) : F := s /ᶠ (c +ᶠ s)

/-- Reducible OOD shrinkage channel excess `(c + s) (η - η*)^2 ≥ 0`. -/
def oodShrinkChannelExcess (c s eta : F) : F :=
  (c +ᶠ s) *ᶠ ((eta -ᶠ optEtaV4 c s) *ᶠ (eta -ᶠ optEtaV4 c s))

/-- 5 reducible stock-GGUF channels per layer:
    (1) KKT allocation `d_alloc`, (2) `G_stock^eco` / `P18` gauge `d_gauge`,
    (3) `T24g` OOD shrinkage excess `oodShrinkChannelExcess c s eta`,
    (4) stock-reducible VCQ sink gain `d_sink`, (5) guard/tail mismatch `d_tail`. -/
def fiveChannelLayerExcess (d_alloc d_gauge c s eta d_sink d_tail : F) : F :=
  d_alloc +ᶠ d_gauge +ᶠ oodShrinkChannelExcess c s eta +ᶠ d_sink +ᶠ d_tail

/-- Total `L`-layer frontier distortion separating lattice floor `d_lat` and 5 reducible channels. -/
def frontierTotalLoss {L : Nat}
    (w d_lat d_alloc d_gauge c s eta d_sink d_tail : Fin L → F) : F :=
  sumFin (fun l =>
    w l *ᶠ (d_lat l +ᶠ
      fiveChannelLayerExcess (d_alloc l) (d_gauge l) (c l) (s l) (eta l) (d_sink l) (d_tail l)))

/-- Irreducible Stock-GGUF Lattice Wall `D_wall = Σ_l w_l d_lat,l`. -/
def stockLatticeWall {L : Nat} (w d_lat : Fin L → F) : F :=
  sumFin (fun l => w l *ᶠ d_lat l)

/-- Total reducible 5-channel Stock-GGUF headroom `H_stock`. -/
def stockReducibleHeadroom {L : Nat}
    (w d_alloc d_gauge c s eta d_sink d_tail : Fin L → F) : F :=
  sumFin (fun l =>
    w l *ᶠ fiveChannelLayerExcess (d_alloc l) (d_gauge l) (c l) (s l) (eta l) (d_sink l) (d_tail l))

/-- Zador `n`-D lattice distortion floor `Σ_l w_l (G_code * r_l)` at rate factor `r_l`. -/
def zadorLatticeFloor {L : Nat} (w r : Fin L → F) (G_code : F) : F :=
  sumFin (fun l => w l *ᶠ (G_code *ᶠ r l))

private theorem oodShrinkLossV4_complete_sq (e0 c s eta : F) (hc : Z0 <ᶠ c) (hs : Z0 <ᶠ s) :
    oodShrinkLossV4 e0 c s eta -ᶠ (e0 -ᶠ (c *ᶠ c) /ᶠ (c +ᶠ s)) =
    oodShrinkChannelExcess c s eta := by
  have hcs_pos : Z0 <ᶠ c +ᶠ s := add_pos hc hs
  have hcs_ne : c +ᶠ s ≠ Z0 := (ne_of_lt hcs_pos).symm
  unfold oodShrinkLossV4 oodShrinkChannelExcess optEtaV4
  have h1m : O1 -ᶠ eta = (c /ᶠ (c +ᶠ s)) -ᶠ (eta -ᶠ s /ᶠ (c +ᶠ s)) := by
    have hsum : c /ᶠ (c +ᶠ s) +ᶠ s /ᶠ (c +ᶠ s) = O1 := by
      rw [div_add_div_same, div_self hcs_ne]
    calc O1 -ᶠ eta
        = (c /ᶠ (c +ᶠ s) +ᶠ s /ᶠ (c +ᶠ s)) -ᶠ eta := by rw [hsum]
      _ = (c /ᶠ (c +ᶠ s)) -ᶠ (eta -ᶠ s /ᶠ (c +ᶠ s)) := by
        unfold fsub
        rw [neg_add, neg_neg, OrderedField.add_assoc (c /ᶠ (c +ᶠ s)),
            OrderedField.add_comm (s /ᶠ (c +ᶠ s)) (⁻ᶠ eta)]
  let u := eta -ᶠ s /ᶠ (c +ᶠ s)
  change ((e0 -ᶠ (O1 -ᶠ eta) *ᶠ (ftwo *ᶠ c)) +ᶠ ((O1 -ᶠ eta) *ᶠ (O1 -ᶠ eta)) *ᶠ (c +ᶠ s)) -ᶠ
      (e0 -ᶠ (c *ᶠ c) /ᶠ (c +ᶠ s)) = (c +ᶠ s) *ᶠ (u *ᶠ u)
  have h1mu : O1 -ᶠ eta = (c /ᶠ (c +ᶠ s)) -ᶠ u := h1m
  have hexp1 : ((O1 -ᶠ eta) *ᶠ (O1 -ᶠ eta)) *ᶠ (c +ᶠ s) =
      (((c *ᶠ c) /ᶠ (c +ᶠ s)) -ᶠ u *ᶠ (ftwo *ᶠ c)) +ᶠ (c +ᶠ s) *ᶠ (u *ᶠ u) := by
    rw [h1mu, sq_sub_expand (c /ᶠ (c +ᶠ s)) u,
        right_distrib _ (u *ᶠ u) (c +ᶠ s),
        right_distrib_sub ((c /ᶠ (c +ᶠ s)) *ᶠ (c /ᶠ (c +ᶠ s)))
          (ftwo *ᶠ (c /ᶠ (c +ᶠ s)) *ᶠ u) (c +ᶠ s),
        OrderedField.mul_comm (u *ᶠ u) (c +ᶠ s)]
    have hsq1 : ((c /ᶠ (c +ᶠ s)) *ᶠ (c /ᶠ (c +ᶠ s))) *ᶠ (c +ᶠ s) = (c *ᶠ c) /ᶠ (c +ᶠ s) := by
      rw [OrderedField.mul_assoc, div_mul_cancel hcs_ne, div_mul_eq_mul_div]
    have hmid : (ftwo *ᶠ (c /ᶠ (c +ᶠ s)) *ᶠ u) *ᶠ (c +ᶠ s) = u *ᶠ (ftwo *ᶠ c) := by
      calc (ftwo *ᶠ (c /ᶠ (c +ᶠ s)) *ᶠ u) *ᶠ (c +ᶠ s)
          = (ftwo *ᶠ u) *ᶠ ((c /ᶠ (c +ᶠ s)) *ᶠ (c +ᶠ s)) := by
            rw [OrderedField.mul_assoc ftwo (c /ᶠ (c +ᶠ s)) u,
                OrderedField.mul_comm (c /ᶠ (c +ᶠ s)) u,
                ← OrderedField.mul_assoc ftwo u (c /ᶠ (c +ᶠ s)),
                OrderedField.mul_assoc (ftwo *ᶠ u) (c /ᶠ (c +ᶠ s)) (c +ᶠ s)]
        _ = (ftwo *ᶠ u) *ᶠ c := by rw [div_mul_cancel hcs_ne]
        _ = u *ᶠ (ftwo *ᶠ c) := by
            rw [OrderedField.mul_comm ftwo u, OrderedField.mul_assoc]
    rw [hsq1, hmid]
  have hexp2 : (O1 -ᶠ eta) *ᶠ (ftwo *ᶠ c) =
      ((c *ᶠ c) /ᶠ (c +ᶠ s) +ᶠ (c *ᶠ c) /ᶠ (c +ᶠ s)) -ᶠ u *ᶠ (ftwo *ᶠ c) := by
    rw [h1mu, right_distrib_sub (c /ᶠ (c +ᶠ s)) u (ftwo *ᶠ c)]
    congr 1
    rw [div_mul_eq_mul_div, OrderedField.mul_comm c (ftwo *ᶠ c), OrderedField.mul_assoc,
        ftwo_mul, div_add_div_same]
  rw [hexp1, hexp2]
  let q := (c *ᶠ c) /ᶠ (c +ᶠ s)
  let m := u *ᶠ (ftwo *ᶠ c)
  let r := (c +ᶠ s) *ᶠ (u *ᶠ u)
  change ((e0 -ᶠ ((q +ᶠ q) -ᶠ m)) +ᶠ ((q -ᶠ m) +ᶠ r)) -ᶠ (e0 -ᶠ q) = r
  have hstep1 : e0 -ᶠ ((q +ᶠ q) -ᶠ m) = (e0 -ᶠ q) -ᶠ (q -ᶠ m) := by
    unfold fsub
    rw [neg_add, neg_neg, neg_add, neg_add, neg_neg,
        OrderedField.add_assoc e0 (⁻ᶠ q) (⁻ᶠ q +ᶠ m),
        ← OrderedField.add_assoc (⁻ᶠ q) (⁻ᶠ q) m]
  rw [hstep1]
  calc (((e0 -ᶠ q) -ᶠ (q -ᶠ m)) +ᶠ ((q -ᶠ m) +ᶠ r)) -ᶠ (e0 -ᶠ q)
      = ((((e0 -ᶠ q) -ᶠ (q -ᶠ m)) +ᶠ (q -ᶠ m)) +ᶠ r) -ᶠ (e0 -ᶠ q) := by
        rw [← OrderedField.add_assoc ((e0 -ᶠ q) -ᶠ (q -ᶠ m)) (q -ᶠ m) r]
    _ = ((e0 -ᶠ q) +ᶠ r) -ᶠ (e0 -ᶠ q) := by rw [sub_add_cancel]
    _ = r := by rw [OrderedField.add_comm (e0 -ᶠ q) r, add_sub_cancel]

/-- **T25a — Exact 5-Channel Frontier Headroom Decomposition & Lattice Wall Criterion (`0` Axioms).** -/
theorem theorem25a_five_channel_frontier_headroom_and_lattice_wall
    {L : Nat}
    (w d_lat d_alloc d_gauge c s eta d_sink d_tail : Fin L → F)
    (hw_pos : ∀ l, Z0 <ᶠ w l)
    (halloc_nn : ∀ l, Z0 ≤ᶠ d_alloc l)
    (hgauge_nn : ∀ l, Z0 ≤ᶠ d_gauge l)
    (hc_pos : ∀ l, Z0 <ᶠ c l)
    (hs_pos : ∀ l, Z0 <ᶠ s l)
    (hsink_nn : ∀ l, Z0 ≤ᶠ d_sink l)
    (htail_nn : ∀ l, Z0 ≤ᶠ d_tail l)
    (e0 G_vcq delta_req eps : F)
    (hG_nn : Z0 ≤ᶠ G_vcq)
    (hdreq_nn : Z0 ≤ᶠ delta_req)
    (r : Fin L → F) (hr_nn : ∀ l, Z0 ≤ᶠ r l) (l_act : Fin L) (hr_act : Z0 <ᶠ r l_act)
    (G_inf G_leech G_e8 G_scalar : F)
    (hGinf_pos : Z0 <ᶠ G_inf)
    (hG_lt1 : G_inf <ᶠ G_leech) (hG_lt2 : G_leech <ᶠ G_e8) (hG_lt3 : G_e8 <ᶠ G_scalar) :
    let D_curr := frontierTotalLoss w d_lat d_alloc d_gauge c s eta d_sink d_tail
    let D_wall := stockLatticeWall w d_lat
    let H_stock := stockReducibleHeadroom w d_alloc d_gauge c s eta d_sink d_tail
    -- (1) First-principles OOD-shrinkage & Law-#30 VCQ sink channel derivations
    ((∀ l : Fin L,
        oodShrinkLossV4 e0 (c l) (s l) (eta l) -ᶠ
          (e0 -ᶠ ((c l) *ᶠ (c l)) /ᶠ (c l +ᶠ s l)) =
          oodShrinkChannelExcess (c l) (s l) (eta l) ∧
        Z0 ≤ᶠ oodShrinkChannelExcess (c l) (s l) (eta l) ∧
        (Z0 <ᶠ oodShrinkChannelExcess (c l) (s l) (eta l) ↔ eta l ≠ optEtaV4 (c l) (s l))) ∧
     G_vcq -ᶠ fmax Z0 (G_vcq -ᶠ delta_req) = fmin G_vcq delta_req ∧
     Z0 ≤ᶠ fmax Z0 (G_vcq -ᶠ delta_req) ∧
     Z0 ≤ᶠ fmin G_vcq delta_req) ∧
    -- (2) Exact 5-channel `Fin L` frontier separation, attainability & universal stock floor
    (D_curr = D_wall +ᶠ H_stock ∧
     Z0 ≤ᶠ H_stock ∧
     frontierTotalLoss w d_lat (fun _ => Z0) (fun _ => Z0) c s
       (fun l => optEtaV4 (c l) (s l)) (fun _ => Z0) (fun _ => Z0) = D_wall ∧
     (∀ da' dg' eta' ds' dt' : Fin L → F,
       (∀ l, Z0 ≤ᶠ da' l ∧ Z0 ≤ᶠ dg' l ∧ Z0 ≤ᶠ ds' l ∧ Z0 ≤ᶠ dt' l) →
       let D' := frontierTotalLoss w d_lat da' dg' c s eta' ds' dt'
       D_wall ≤ᶠ D' ∧ D_curr -ᶠ D' ≤ᶠ H_stock)) ∧
    -- (3) Exact `> eps` Stock-GGUF Headroom `iff` Criterion & Mandatory Codec-Crossing Law
    (((∃ da' dg' eta' ds' dt' : Fin L → F,
         (∀ l, Z0 ≤ᶠ da' l ∧ Z0 ≤ᶠ dg' l ∧ Z0 ≤ᶠ ds' l ∧ Z0 ≤ᶠ dt' l) ∧
         eps <ᶠ D_curr -ᶠ frontierTotalLoss w d_lat da' dg' c s eta' ds' dt') ↔
       eps <ᶠ H_stock) ∧
     (H_stock ≤ᶠ eps →
       ∀ D_beyond : F, eps <ᶠ D_curr -ᶠ D_beyond → D_beyond <ᶠ D_wall)) ∧
    -- (4) Exact Zador `n`-D Lattice Hierarchy & Universal Fixed-Rate VQ Ceiling `< 1`
    (zadorLatticeFloor w r G_inf <ᶠ zadorLatticeFloor w r G_leech ∧
     zadorLatticeFloor w r G_leech <ᶠ zadorLatticeFloor w r G_e8 ∧
     zadorLatticeFloor w r G_e8 <ᶠ zadorLatticeFloor w r G_scalar ∧
     (zadorLatticeFloor w r G_e8 -ᶠ zadorLatticeFloor w r G_inf) /ᶠ
       zadorLatticeFloor w r G_e8 = (G_e8 -ᶠ G_inf) /ᶠ G_e8 ∧
     (G_e8 -ᶠ G_inf) /ᶠ G_e8 <ᶠ O1) := by
  intro D_curr D_wall H_stock
  have hsh_nn : ∀ l (et : F), Z0 ≤ᶠ oodShrinkChannelExcess (c l) (s l) et := by
    intro l et
    unfold oodShrinkChannelExcess
    exact OrderedField.mul_nonneg _ _ (le_of_lt (add_pos (hc_pos l) (hs_pos l))) (sq_nonneg _)
  -- (1) Channel derivations
  have hpart1_sh : ∀ l : Fin L,
      oodShrinkLossV4 e0 (c l) (s l) (eta l) -ᶠ
        (e0 -ᶠ ((c l) *ᶠ (c l)) /ᶠ (c l +ᶠ s l)) =
        oodShrinkChannelExcess (c l) (s l) (eta l) ∧
      Z0 ≤ᶠ oodShrinkChannelExcess (c l) (s l) (eta l) ∧
      (Z0 <ᶠ oodShrinkChannelExcess (c l) (s l) (eta l) ↔ eta l ≠ optEtaV4 (c l) (s l)) := by
    intro l
    have hcs_pos : Z0 <ᶠ c l +ᶠ s l := add_pos (hc_pos l) (hs_pos l)
    refine ⟨oodShrinkLossV4_complete_sq e0 (c l) (s l) (eta l) (hc_pos l) (hs_pos l),
            hsh_nn l (eta l), ?_⟩
    unfold oodShrinkChannelExcess
    refine (mul_pos_iff_pos_of_pos_left hcs_pos).trans ⟨?_, ?_⟩
    · intro hpos heq
      rw [heq, sub_self, mul_zero] at hpos
      exact lt_irrefl Z0 hpos
    · intro hne
      apply sq_pos_of_ne_zero
      intro h0
      have h1 := congrArg (· +ᶠ optEtaV4 (c l) (s l)) h0
      rw [sub_add_cancel, OrderedField.zero_add] at h1
      exact hne h1
  -- (2) 5-Channel `Fin L` Frontier Separation
  have hsplit : D_curr = D_wall +ᶠ H_stock := by
    dsimp [D_curr, D_wall, H_stock, frontierTotalLoss, stockLatticeWall, stockReducibleHeadroom]
    rw [← sumFin_add]
    apply sumFin_congr; intro l
    exact OrderedField.left_distrib (w l) (d_lat l) _
  have hex_nn : ∀ l,
      Z0 ≤ᶠ w l *ᶠ fiveChannelLayerExcess (d_alloc l) (d_gauge l) (c l) (s l) (eta l) (d_sink l) (d_tail l) := by
    intro l
    apply OrderedField.mul_nonneg _ _ (le_of_lt (hw_pos l))
    unfold fiveChannelLayerExcess
    exact add_nonneg
      (add_nonneg (add_nonneg (add_nonneg (halloc_nn l) (hgauge_nn l)) (hsh_nn l (eta l))) (hsink_nn l))
      (htail_nn l)
  have hH_nn : Z0 ≤ᶠ H_stock := sumFin_nonneg hex_nn
  have hattain :
      frontierTotalLoss w d_lat (fun _ => Z0) (fun _ => Z0) c s
        (fun l => optEtaV4 (c l) (s l)) (fun _ => Z0) (fun _ => Z0) = D_wall := by
    dsimp [D_wall, frontierTotalLoss, stockLatticeWall]
    apply sumFin_congr; intro l
    unfold fiveChannelLayerExcess oodShrinkChannelExcess
    rw [sub_self, mul_zero, mul_zero, OrderedField.zero_add, add_zero, add_zero, add_zero, add_zero]
  have hfloor : ∀ da' dg' eta' ds' dt' : Fin L → F,
      (∀ l, Z0 ≤ᶠ da' l ∧ Z0 ≤ᶠ dg' l ∧ Z0 ≤ᶠ ds' l ∧ Z0 ≤ᶠ dt' l) →
      let D' := frontierTotalLoss w d_lat da' dg' c s eta' ds' dt'
      D_wall ≤ᶠ D' ∧ D_curr -ᶠ D' ≤ᶠ H_stock := by
    intro da' dg' eta' ds' dt' hnn' D'
    have hD'_eq : D' = D_wall +ᶠ stockReducibleHeadroom w da' dg' c s eta' ds' dt' := by
      dsimp [D', D_wall, frontierTotalLoss, stockLatticeWall, stockReducibleHeadroom]
      rw [← sumFin_add]
      apply sumFin_congr; intro l
      exact OrderedField.left_distrib (w l) (d_lat l) _
    have hH'_nn : Z0 ≤ᶠ stockReducibleHeadroom w da' dg' c s eta' ds' dt' := by
      apply sumFin_nonneg; intro l
      rcases hnn' l with ⟨h1, h2, h3, h4⟩
      apply OrderedField.mul_nonneg _ _ (le_of_lt (hw_pos l))
      unfold fiveChannelLayerExcess
      exact add_nonneg (add_nonneg (add_nonneg (add_nonneg h1 h2) (hsh_nn l (eta' l))) h3) h4
    have hle_wall : D_wall ≤ᶠ D' := by
      rw [hD'_eq]
      have h1 := OrderedField.add_le_add_left Z0 _ D_wall hH'_nn
      rwa [add_zero] at h1
    have hgain_le : D_curr -ᶠ D' ≤ᶠ H_stock := by
      have h1 : D_curr -ᶠ D' ≤ᶠ D_curr -ᶠ D_wall :=
        sub_le_sub (OrderedField.le_refl D_curr) hle_wall
      have h2 : D_curr -ᶠ D_wall = H_stock := by
        rw [hsplit, OrderedField.add_comm D_wall H_stock, add_sub_cancel]
      rwa [h2] at h1
    exact ⟨hle_wall, hgain_le⟩
  -- (3) Exact `> eps` Stock Headroom `iff` & Mandatory Codec-Crossing Law
  have hiff_eps :
      (∃ da' dg' eta' ds' dt' : Fin L → F,
        (∀ l, Z0 ≤ᶠ da' l ∧ Z0 ≤ᶠ dg' l ∧ Z0 ≤ᶠ ds' l ∧ Z0 ≤ᶠ dt' l) ∧
        eps <ᶠ D_curr -ᶠ frontierTotalLoss w d_lat da' dg' c s eta' ds' dt') ↔
      eps <ᶠ H_stock := by
    constructor
    · rintro ⟨da', dg', eta', ds', dt', hnn', hgt⟩
      exact lt_of_lt_of_le hgt (hfloor da' dg' eta' ds' dt' hnn').2
    · intro hgt
      refine ⟨(fun _ => Z0), (fun _ => Z0), (fun l => optEtaV4 (c l) (s l)),
              (fun _ => Z0), (fun _ => Z0), ?_, ?_⟩
      · intro _; exact ⟨OrderedField.le_refl Z0, OrderedField.le_refl Z0,
                        OrderedField.le_refl Z0, OrderedField.le_refl Z0⟩
      · rw [hattain, hsplit, OrderedField.add_comm D_wall H_stock, add_sub_cancel]
        exact hgt
  have hcodec_cross : H_stock ≤ᶠ eps →
      ∀ D_beyond : F, eps <ᶠ D_curr -ᶠ D_beyond → D_beyond <ᶠ D_wall := by
    intro hle D_beyond hgt
    have h1 : H_stock <ᶠ D_curr -ᶠ D_beyond := lt_of_le_of_lt hle hgt
    rw [hsplit] at h1
    have h2 : (D_wall +ᶠ H_stock) -ᶠ D_beyond -ᶠ H_stock = D_wall -ᶠ D_beyond := by
      unfold fsub
      rw [OrderedField.add_assoc (D_wall +ᶠ H_stock) (⁻ᶠ D_beyond) (⁻ᶠ H_stock),
          OrderedField.add_comm (⁻ᶠ D_beyond) (⁻ᶠ H_stock),
          ← OrderedField.add_assoc (D_wall +ᶠ H_stock) (⁻ᶠ H_stock) (⁻ᶠ D_beyond),
          OrderedField.add_assoc D_wall H_stock (⁻ᶠ H_stock),
          add_right_neg, add_zero]
    apply lt_of_sub_pos
    rw [← h2]
    exact sub_pos_of_lt h1
  -- (4) Exact Zador `n`-D Lattice Hierarchy
  have hzador_fac : ∀ G_c : F, zadorLatticeFloor w r G_c = G_c *ᶠ sumFin (fun l => w l *ᶠ r l) := by
    intro G_c
    unfold zadorLatticeFloor
    rw [← sumFin_mul_left]
    apply sumFin_congr; intro l
    exact mul_left_comm (w l) G_c (r l)
  have hwr_pos : Z0 <ᶠ sumFin (fun l => w l *ᶠ r l) := by
    apply sumFin_pos_of_nonneg_of_pos
    · intro l; exact OrderedField.mul_nonneg _ _ (le_of_lt (hw_pos l)) (hr_nn l)
    · exact OrderedField.mul_pos _ _ (hw_pos l_act) hr_act
  have hwr_ne : sumFin (fun l => w l *ᶠ r l) ≠ Z0 := (ne_of_lt hwr_pos).symm
  have hz1 : zadorLatticeFloor w r G_inf <ᶠ zadorLatticeFloor w r G_leech := by
    rw [hzador_fac G_inf, hzador_fac G_leech]
    exact mul_lt_mul_of_pos_right hG_lt1 hwr_pos
  have hz2 : zadorLatticeFloor w r G_leech <ᶠ zadorLatticeFloor w r G_e8 := by
    rw [hzador_fac G_leech, hzador_fac G_e8]
    exact mul_lt_mul_of_pos_right hG_lt2 hwr_pos
  have hz3 : zadorLatticeFloor w r G_e8 <ᶠ zadorLatticeFloor w r G_scalar := by
    rw [hzador_fac G_e8, hzador_fac G_scalar]
    exact mul_lt_mul_of_pos_right hG_lt3 hwr_pos
  have hGe8_pos : Z0 <ᶠ G_e8 := lt_trans (lt_trans hGinf_pos hG_lt1) hG_lt2
  have hGe8_ne : G_e8 ≠ Z0 := (ne_of_lt hGe8_pos).symm
  have hz_rel :
      (zadorLatticeFloor w r G_e8 -ᶠ zadorLatticeFloor w r G_inf) /ᶠ
        zadorLatticeFloor w r G_e8 = (G_e8 -ᶠ G_inf) /ᶠ G_e8 := by
    rw [hzador_fac G_e8, hzador_fac G_inf, ← right_distrib_sub]
    have hden_ne : G_e8 *ᶠ sumFin (fun l => w l *ᶠ r l) ≠ Z0 := mul_ne_zero hGe8_ne hwr_ne
    apply mul_right_cancel hden_ne
    rw [div_mul_cancel hden_ne, ← OrderedField.mul_assoc, div_mul_cancel hGe8_ne]
  have hz_lt1 : (G_e8 -ᶠ G_inf) /ᶠ G_e8 <ᶠ O1 := by
    apply (div_lt_iff_lt_mul hGe8_pos).mpr
    rw [OrderedField.one_mul]
    apply lt_of_sub_pos
    have hsub : G_e8 -ᶠ (G_e8 -ᶠ G_inf) = G_inf := by
      rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
    rw [hsub]; exact hGinf_pos
  exact ⟨⟨hpart1_sh, sub_fmax_zero_sub_eq_fmin G_vcq delta_req,
          zero_le_fmax_zero _, fmin_nonneg hG_nn hdreq_nn⟩,
         ⟨hsplit, hH_nn, hattain, hfloor⟩,
         ⟨hiff_eps, hcodec_cross⟩,
         ⟨hz1, hz2, hz3, hz_rel, hz_lt1⟩⟩

-- =========================================================================
-- SECTION 2 (T25b): Minimax Multi-Domain Curvature Feasibility vs.
--                   Zero-Sum Pareto Waterbed (Curing Law #26 / `E23 L0..L5`)
-- =========================================================================

/-- Per-domain quadratic Hessian distortion `e_d + h_d (x - θ_d)^2`. -/
def domQuadLoss (e h theta x : F) : F :=
  e +ᶠ h *ᶠ ((x -ᶠ theta) *ᶠ (x -ᶠ theta))

/-- Baseline domain distortion `e_d + h_d R_d^2` with permissible conflict radius `R_d > 0`. -/
def domBaseLoss (e h R : F) : F :=
  e +ᶠ h *ᶠ (R *ᶠ R)

/-- `λ`-weighted 2-domain Hessian objective `(1 - λ) L_1(x) + λ L_2(x)`. -/
def mixedDomainObj (e1 h1 t1 e2 h2 t2 lam x : F) : F :=
  (O1 -ᶠ lam) *ᶠ domQuadLoss e1 h1 t1 x +ᶠ lam *ᶠ domQuadLoss e2 h2 t2 x

/-- Closed-form minimizer `x*(λ) = ((1 - λ) h_1 θ_1 + λ h_2 θ_2) / ((1 - λ) h_1 + λ h_2)`. -/
def optMixedX (h1 t1 h2 t2 lam : F) : F :=
  ((O1 -ᶠ lam) *ᶠ h1 *ᶠ t1 +ᶠ lam *ᶠ h2 *ᶠ t2) /ᶠ ((O1 -ᶠ lam) *ᶠ h1 +ᶠ lam *ᶠ h2)

/-- Closed-form minimax Hessian weight `λ_mm = (h_1 R_1) / (h_1 R_1 + h_2 R_2) ∈ (0, 1)`. -/
def minimaxLambda (h1 R1 h2 R2 : F) : F :=
  (h1 *ᶠ R1) /ᶠ (h1 *ᶠ R1 +ᶠ h2 *ᶠ R2)

/-- Critical Domain-1 guard-rejection threshold `λ_crit` (`E23 L0..L5` FineWeb mechanism). -/
def critLambda1 (h1 R1 h2 dt : F) : F :=
  (h1 *ᶠ R1) /ᶠ (h1 *ᶠ R1 +ᶠ h2 *ᶠ (dt -ᶠ R1))

/-- **T25b — Minimax Multi-Domain Curvature Feasibility vs. Law #26 Waterbed (`0` Axioms).** -/
theorem theorem25b_minimax_multidomain_curvature_vs_waterbed
    (e1 h1 t1 R1 e2 h2 t2 R2 : F)
    (hh1 : Z0 <ᶠ h1) (hh2 : Z0 <ᶠ h2)
    (hR1 : Z0 <ᶠ R1) (hR2 : Z0 <ᶠ R2)
    (ht_lt : t1 <ᶠ t2) :
    let dt := t2 -ᶠ t1
    let lam_mm := minimaxLambda h1 R1 h2 R2
    let x_mm := optMixedX h1 t1 h2 t2 lam_mm
    -- (1) Exact completion-of-squares & per-domain displacement formulas for any `λ ∈ [0, 1]`
    (∀ lam x : F, Z0 ≤ᶠ lam → lam ≤ᶠ O1 →
      let H_lam := (O1 -ᶠ lam) *ᶠ h1 +ᶠ lam *ᶠ h2
      let x_s := optMixedX h1 t1 h2 t2 lam
      Z0 <ᶠ H_lam ∧
      x_s -ᶠ t1 = (lam *ᶠ h2 *ᶠ dt) /ᶠ H_lam ∧
      x_s -ᶠ t2 = ⁻ᶠ (((O1 -ᶠ lam) *ᶠ h1 *ᶠ dt) /ᶠ H_lam) ∧
      mixedDomainObj e1 h1 t1 e2 h2 t2 lam x -ᶠ mixedDomainObj e1 h1 t1 e2 h2 t2 lam x_s =
        H_lam *ᶠ ((x -ᶠ x_s) *ᶠ (x -ᶠ x_s))) ∧
    -- (2) Exact bidirectional simultaneous-improvement `iff` & closed-form `λ_mm` minimax cure
    (Z0 <ᶠ lam_mm ∧ lam_mm <ᶠ O1 ∧
     x_mm = (R2 *ᶠ t1 +ᶠ R1 *ᶠ t2) /ᶠ (R1 +ᶠ R2) ∧
     (domQuadLoss e1 h1 t1 x_mm -ᶠ e1) /ᶠ (h1 *ᶠ (R1 *ᶠ R1)) =
       (dt /ᶠ (R1 +ᶠ R2)) *ᶠ (dt /ᶠ (R1 +ᶠ R2)) ∧
     (domQuadLoss e2 h2 t2 x_mm -ᶠ e2) /ᶠ (h2 *ᶠ (R2 *ᶠ R2)) =
       (dt /ᶠ (R1 +ᶠ R2)) *ᶠ (dt /ᶠ (R1 +ᶠ R2)) ∧
     ((∃ x : F,
         domQuadLoss e1 h1 t1 x <ᶠ domBaseLoss e1 h1 R1 ∧
         domQuadLoss e2 h2 t2 x <ᶠ domBaseLoss e2 h2 R2) ↔
      dt <ᶠ R1 +ᶠ R2) ∧
     (dt <ᶠ R1 +ᶠ R2 →
       domQuadLoss e1 h1 t1 x_mm <ᶠ domBaseLoss e1 h1 R1 ∧
       domQuadLoss e2 h2 t2 x_mm <ᶠ domBaseLoss e2 h2 R2)) ∧
    -- (3) Exact `E23 L0..L5` FineWeb Guard-Rejection Threshold (`R1 < dt < R1 + R2`)
    (R1 <ᶠ dt → ∀ lam : F, Z0 ≤ᶠ lam → lam ≤ᶠ O1 →
      (domBaseLoss e1 h1 R1 <ᶠ domQuadLoss e1 h1 t1 (optMixedX h1 t1 h2 t2 lam) ↔
       critLambda1 h1 R1 h2 dt <ᶠ lam)) ∧
    -- (4) Zero-Sum Pareto Waterbed Impossibility (`R1 + R2 ≤ dt` & General `Fin D` Simplex)
    ((R1 +ᶠ R2 ≤ᶠ dt →
       ∀ x : F,
         domQuadLoss e2 h2 t2 x <ᶠ domBaseLoss e2 h2 R2 →
         domBaseLoss e1 h1 R1 <ᶠ domQuadLoss e1 h1 t1 x) ∧
     (∀ {D : Nat} (pi L_base L_cand : Fin D → F) (d0 : Fin D),
       (∀ d, Z0 <ᶠ pi d) →
       sumFin (fun d => pi d *ᶠ L_base d) ≤ᶠ sumFin (fun d => pi d *ᶠ L_cand d) →
       L_cand d0 <ᶠ L_base d0 →
       ¬ (∀ d : Fin D, L_cand d ≤ᶠ L_base d))) := by
  intro dt lam_mm x_mm
  have hdt_pos : Z0 <ᶠ dt := sub_pos_of_lt ht_lt
  have hR12_pos : Z0 <ᶠ R1 +ᶠ R2 := add_pos hR1 hR2
  have hR12_ne : R1 +ᶠ R2 ≠ Z0 := (ne_of_lt hR12_pos).symm
  -- Helper: domain strict win iff `fabs (x - theta) < R`
  have hdom_lt_iff : ∀ (e h theta R x : F), Z0 <ᶠ h → Z0 <ᶠ R →
      (domQuadLoss e h theta x <ᶠ domBaseLoss e h R ↔ fabs (x -ᶠ theta) <ᶠ R) := by
    intro e h theta R x hh hR
    unfold domQuadLoss domBaseLoss
    have h1 : e +ᶠ h *ᶠ ((x -ᶠ theta) *ᶠ (x -ᶠ theta)) <ᶠ e +ᶠ h *ᶠ (R *ᶠ R) ↔
        h *ᶠ ((x -ᶠ theta) *ᶠ (x -ᶠ theta)) <ᶠ h *ᶠ (R *ᶠ R) := by
      constructor
      · intro hlt
        have hm := add_lt_add_left hlt (⁻ᶠ e)
        rwa [← OrderedField.add_assoc, ← OrderedField.add_assoc,
             OrderedField.add_left_neg, OrderedField.zero_add, OrderedField.zero_add] at hm
      · intro hlt; exact add_lt_add_left hlt e
    have h2 : (x -ᶠ theta) *ᶠ (x -ᶠ theta) <ᶠ R *ᶠ R ↔ fabs (x -ᶠ theta) <ᶠ R := by
      have hf := (fabs_lt_fabs_iff_sq_lt_sq (x -ᶠ theta) R).symm
      rwa [fabs_of_nonneg (le_of_lt hR)] at hf
    exact h1.trans ((mul_lt_mul_left_iff hh).trans h2)
  -- (1) Exact completion-of-squares for `mixedDomainObj`
  have hpart1 : ∀ lam x : F, Z0 ≤ᶠ lam → lam ≤ᶠ O1 →
      let H_lam := (O1 -ᶠ lam) *ᶠ h1 +ᶠ lam *ᶠ h2
      let x_s := optMixedX h1 t1 h2 t2 lam
      Z0 <ᶠ H_lam ∧
      x_s -ᶠ t1 = (lam *ᶠ h2 *ᶠ dt) /ᶠ H_lam ∧
      x_s -ᶠ t2 = ⁻ᶠ (((O1 -ᶠ lam) *ᶠ h1 *ᶠ dt) /ᶠ H_lam) ∧
      mixedDomainObj e1 h1 t1 e2 h2 t2 lam x -ᶠ mixedDomainObj e1 h1 t1 e2 h2 t2 lam x_s =
        H_lam *ᶠ ((x -ᶠ x_s) *ᶠ (x -ᶠ x_s)) := by
    intro lam x hlam0 hlam1 H_lam x_s
    have h1mlam_nn : Z0 ≤ᶠ O1 -ᶠ lam := sub_nonneg_of_le hlam1
    have hH_pos : Z0 <ᶠ H_lam := by
      by_cases hlp : Z0 <ᶠ lam
      · exact add_pos_of_nonneg_of_pos
          (OrderedField.mul_nonneg _ _ h1mlam_nn (le_of_lt hh1))
          (OrderedField.mul_pos _ _ hlp hh2)
      · have hz : lam = Z0 := OrderedField.le_antisymm lam Z0 (le_of_not_lt hlp) hlam0
        dsimp [H_lam]; rw [hz, sub_zero, OrderedField.one_mul, zero_mul, add_zero]; exact hh1
    have hH_ne : H_lam ≠ Z0 := (ne_of_lt hH_pos).symm
    have hxs_t1 : x_s -ᶠ t1 = (lam *ᶠ h2 *ᶠ dt) /ᶠ H_lam := by
      apply mul_right_cancel hH_ne
      rw [right_distrib_sub, div_mul_cancel hH_ne]
      dsimp [x_s, optMixedX, H_lam, dt]
      rw [div_mul_cancel hH_ne, OrderedField.mul_comm t1 ((O1 -ᶠ lam) *ᶠ h1 +ᶠ lam *ᶠ h2),
          right_distrib, left_distrib_sub]
      calc ((O1 -ᶠ lam) *ᶠ h1 *ᶠ t1 +ᶠ lam *ᶠ h2 *ᶠ t2) -ᶠ
            ((O1 -ᶠ lam) *ᶠ h1 *ᶠ t1 +ᶠ lam *ᶠ h2 *ᶠ t1)
          = ((O1 -ᶠ lam) *ᶠ h1 *ᶠ t1 -ᶠ (O1 -ᶠ lam) *ᶠ h1 *ᶠ t1) +ᶠ
            (lam *ᶠ h2 *ᶠ t2 -ᶠ lam *ᶠ h2 *ᶠ t1) := add_sub_add_comm _ _ _ _
        _ = lam *ᶠ h2 *ᶠ t2 -ᶠ lam *ᶠ h2 *ᶠ t1 := by rw [sub_self, OrderedField.zero_add]
    have hxs_t2 : x_s -ᶠ t2 = ⁻ᶠ (((O1 -ᶠ lam) *ᶠ h1 *ᶠ dt) /ᶠ H_lam) := by
      apply mul_right_cancel hH_ne
      rw [right_distrib_sub, neg_mul, div_mul_cancel hH_ne]
      dsimp [x_s, optMixedX, H_lam, dt]
      rw [div_mul_cancel hH_ne, OrderedField.mul_comm t2 ((O1 -ᶠ lam) *ᶠ h1 +ᶠ lam *ᶠ h2),
          right_distrib, left_distrib_sub, neg_sub]
      calc ((O1 -ᶠ lam) *ᶠ h1 *ᶠ t1 +ᶠ lam *ᶠ h2 *ᶠ t2) -ᶠ
            ((O1 -ᶠ lam) *ᶠ h1 *ᶠ t2 +ᶠ lam *ᶠ h2 *ᶠ t2)
          = ((O1 -ᶠ lam) *ᶠ h1 *ᶠ t1 -ᶠ (O1 -ᶠ lam) *ᶠ h1 *ᶠ t2) +ᶠ
            (lam *ᶠ h2 *ᶠ t2 -ᶠ lam *ᶠ h2 *ᶠ t2) := add_sub_add_comm _ _ _ _
        _ = (O1 -ᶠ lam) *ᶠ h1 *ᶠ t1 -ᶠ (O1 -ᶠ lam) *ᶠ h1 *ᶠ t2 := by rw [sub_self, add_zero]
    -- First-order stationarity `(1 - lam) h1 (x_s - t1) + lam h2 (x_s - t2) = 0`
    have hstat : (O1 -ᶠ lam) *ᶠ h1 *ᶠ (x_s -ᶠ t1) +ᶠ lam *ᶠ h2 *ᶠ (x_s -ᶠ t2) = Z0 := by
      rw [hxs_t1, hxs_t2, mul_neg, mul_div_assoc, mul_div_assoc]
      have hnum_eq : ((O1 -ᶠ lam) *ᶠ h1) *ᶠ (lam *ᶠ h2 *ᶠ dt) =
          (lam *ᶠ h2) *ᶠ ((O1 -ᶠ lam) *ᶠ h1 *ᶠ dt) := by
        rw [← OrderedField.mul_assoc ((O1 -ᶠ lam) *ᶠ h1) (lam *ᶠ h2) dt,
            OrderedField.mul_comm ((O1 -ᶠ lam) *ᶠ h1) (lam *ᶠ h2),
            OrderedField.mul_assoc (lam *ᶠ h2) ((O1 -ᶠ lam) *ᶠ h1) dt]
      rw [hnum_eq]
      exact add_right_neg _
    have hcomp :
        mixedDomainObj e1 h1 t1 e2 h2 t2 lam x -ᶠ mixedDomainObj e1 h1 t1 e2 h2 t2 lam x_s =
        H_lam *ᶠ ((x -ᶠ x_s) *ᶠ (x -ᶠ x_s)) := by
      let u := x -ᶠ x_s
      have hxt : ∀ t : F, (x -ᶠ t) *ᶠ (x -ᶠ t) -ᶠ (x_s -ᶠ t) *ᶠ (x_s -ᶠ t) =
          u *ᶠ u +ᶠ ftwo *ᶠ u *ᶠ (x_s -ᶠ t) := by
        intro t
        have hx_split : x -ᶠ t = u +ᶠ (x_s -ᶠ t) := by
          dsimp [u]; unfold fsub
          rw [OrderedField.add_assoc x (⁻ᶠ x_s) (x_s +ᶠ ⁻ᶠ t),
              ← OrderedField.add_assoc (⁻ᶠ x_s) x_s (⁻ᶠ t),
              OrderedField.add_left_neg, OrderedField.zero_add]
        rw [hx_split, right_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
            OrderedField.mul_comm (x_s -ᶠ t) u, ftwo_mul, right_distrib,
            OrderedField.add_assoc (u *ᶠ u),
            ← OrderedField.add_assoc (u *ᶠ (x_s -ᶠ t)) (u *ᶠ (x_s -ᶠ t)),
            ← OrderedField.add_assoc, add_sub_cancel]
      unfold mixedDomainObj domQuadLoss
      rw [add_sub_add_comm, ← left_distrib_sub, ← left_distrib_sub]
      have hd_sub : ∀ e h t : F, (e +ᶠ h *ᶠ ((x -ᶠ t) *ᶠ (x -ᶠ t))) -ᶠ
          (e +ᶠ h *ᶠ ((x_s -ᶠ t) *ᶠ (x_s -ᶠ t))) =
          h *ᶠ (u *ᶠ u +ᶠ ftwo *ᶠ u *ᶠ (x_s -ᶠ t)) := by
        intro e h t
        rw [add_sub_add_comm, sub_self, OrderedField.zero_add, ← left_distrib_sub, hxt t]
      rw [hd_sub e1 h1 t1, hd_sub e2 h2 t2,
          ← OrderedField.mul_assoc (O1 -ᶠ lam) h1,
          ← OrderedField.mul_assoc lam h2,
          OrderedField.left_distrib ((O1 -ᶠ lam) *ᶠ h1),
          OrderedField.left_distrib (lam *ᶠ h2),
          add_add_add_comm, ← right_distrib ((O1 -ᶠ lam) *ᶠ h1) (lam *ᶠ h2) (u *ᶠ u)]
      have hcross_zero :
          ((O1 -ᶠ lam) *ᶠ h1) *ᶠ (ftwo *ᶠ u *ᶠ (x_s -ᶠ t1)) +ᶠ
          (lam *ᶠ h2) *ᶠ (ftwo *ᶠ u *ᶠ (x_s -ᶠ t2)) = Z0 := by
        have hrew : ∀ a b : F, a *ᶠ (ftwo *ᶠ u *ᶠ b) = (ftwo *ᶠ u) *ᶠ (a *ᶠ b) := by
          intro a b
          rw [← OrderedField.mul_assoc a (ftwo *ᶠ u) b,
              OrderedField.mul_comm a (ftwo *ᶠ u), OrderedField.mul_assoc]
        rw [hrew ((O1 -ᶠ lam) *ᶠ h1) (x_s -ᶠ t1),
            hrew (lam *ᶠ h2) (x_s -ᶠ t2),
            ← OrderedField.left_distrib (ftwo *ᶠ u), hstat, mul_zero]
      rw [hcross_zero, add_zero]
    exact ⟨hH_pos, hxs_t1, hxs_t2, hcomp⟩
  -- (2) Closed-form minimax weight `lam_mm` & bidirectional feasibility `iff`
  have hh1R1 : Z0 <ᶠ h1 *ᶠ R1 := OrderedField.mul_pos h1 R1 hh1 hR1
  have hh2R2 : Z0 <ᶠ h2 *ᶠ R2 := OrderedField.mul_pos h2 R2 hh2 hR2
  have hDmm_pos : Z0 <ᶠ h1 *ᶠ R1 +ᶠ h2 *ᶠ R2 := add_pos hh1R1 hh2R2
  have hDmm_ne : h1 *ᶠ R1 +ᶠ h2 *ᶠ R2 ≠ Z0 := (ne_of_lt hDmm_pos).symm
  have hlam_mm_pos : Z0 <ᶠ lam_mm := div_pos hh1R1 hDmm_pos
  have hlam_mm_lt1 : lam_mm <ᶠ O1 := by
    dsimp [lam_mm, minimaxLambda]
    apply (div_lt_iff_lt_mul hDmm_pos).mpr
    rw [OrderedField.one_mul]
    have h1 := add_lt_add_left hh2R2 (h1 *ᶠ R1)
    rwa [add_zero] at h1
  have h1mlam_mm : O1 -ᶠ lam_mm = (h2 *ᶠ R2) /ᶠ (h1 *ᶠ R1 +ᶠ h2 *ᶠ R2) := by
    dsimp [lam_mm, minimaxLambda]
    rw [← div_self hDmm_ne, div_sub_div_same, OrderedField.add_comm (h1 *ᶠ R1) (h2 *ᶠ R2),
        add_sub_cancel]
  have hxmm_eq : x_mm = (R2 *ᶠ t1 +ᶠ R1 *ᶠ t2) /ᶠ (R1 +ᶠ R2) := by
    dsimp [x_mm, optMixedX]
    rw [h1mlam_mm]
    dsimp [lam_mm, minimaxLambda]
    let c_fac := (h1 *ᶠ h2) /ᶠ (h1 *ᶠ R1 +ᶠ h2 *ᶠ R2)
    have hc_ne : c_fac ≠ Z0 :=
      (ne_of_lt (div_pos (OrderedField.mul_pos h1 h2 hh1 hh2) hDmm_pos)).symm
    have h1f : ((h2 *ᶠ R2) /ᶠ (h1 *ᶠ R1 +ᶠ h2 *ᶠ R2)) *ᶠ h1 = c_fac *ᶠ R2 := by
      dsimp [c_fac]
      rw [div_mul_eq_mul_div, div_mul_eq_mul_div]
      congr 1
      rw [OrderedField.mul_comm h2 R2, OrderedField.mul_assoc R2 h2 h1,
          OrderedField.mul_comm h2 h1, OrderedField.mul_comm R2 (h1 *ᶠ h2)]
    have h2f : ((h1 *ᶠ R1) /ᶠ (h1 *ᶠ R1 +ᶠ h2 *ᶠ R2)) *ᶠ h2 = c_fac *ᶠ R1 := by
      dsimp [c_fac]
      rw [div_mul_eq_mul_div, div_mul_eq_mul_div]
      congr 1
      rw [OrderedField.mul_assoc h1 R1 h2, OrderedField.mul_comm R1 h2,
          ← OrderedField.mul_assoc h1 h2 R1]
    rw [h1f, h2f, OrderedField.mul_assoc c_fac R2 t1, OrderedField.mul_assoc c_fac R1 t2,
        ← OrderedField.left_distrib c_fac (R2 *ᶠ t1) (R1 *ᶠ t2),
        ← OrderedField.left_distrib c_fac R2 R1, OrderedField.add_comm R2 R1]
    have hden2 : c_fac *ᶠ (R1 +ᶠ R2) ≠ Z0 := mul_ne_zero hc_ne hR12_ne
    apply mul_right_cancel hden2
    rw [div_mul_cancel hden2, OrderedField.mul_comm c_fac (R1 +ᶠ R2),
        ← OrderedField.mul_assoc, div_mul_cancel hR12_ne, OrderedField.mul_comm]
  have hxmm_t1 : x_mm -ᶠ t1 = (R1 *ᶠ dt) /ᶠ (R1 +ᶠ R2) := by
    rw [hxmm_eq]
    apply mul_right_cancel hR12_ne
    rw [right_distrib_sub, div_mul_cancel hR12_ne, div_mul_cancel hR12_ne,
        OrderedField.left_distrib t1 R1 R2, OrderedField.mul_comm t1 R2,
        OrderedField.mul_comm t1 R1, OrderedField.add_comm (R1 *ᶠ t1) (R2 *ᶠ t1),
        add_sub_add_comm, sub_self, OrderedField.zero_add, ← left_distrib_sub]
  have hxmm_t2 : x_mm -ᶠ t2 = ⁻ᶠ ((R2 *ᶠ dt) /ᶠ (R1 +ᶠ R2)) := by
    rw [hxmm_eq]
    apply mul_right_cancel hR12_ne
    rw [right_distrib_sub, neg_mul, div_mul_cancel hR12_ne, div_mul_cancel hR12_ne,
        OrderedField.left_distrib t2 R1 R2, OrderedField.mul_comm t2 R1,
        OrderedField.mul_comm t2 R2, OrderedField.add_comm (R1 *ᶠ t2) (R2 *ᶠ t2),
        add_sub_add_comm, sub_self, add_zero, left_distrib_sub, neg_sub]
  have hrel1 : (domQuadLoss e1 h1 t1 x_mm -ᶠ e1) /ᶠ (h1 *ᶠ (R1 *ᶠ R1)) =
      (dt /ᶠ (R1 +ᶠ R2)) *ᶠ (dt /ᶠ (R1 +ᶠ R2)) := by
    unfold domQuadLoss
    rw [OrderedField.add_comm e1, add_sub_cancel, hxmm_t1]
    have h1R1_ne : h1 *ᶠ (R1 *ᶠ R1) ≠ Z0 :=
      mul_ne_zero (ne_of_lt hh1).symm (mul_ne_zero (ne_of_lt hR1).symm (ne_of_lt hR1).symm)
    have hrew : (R1 *ᶠ dt) /ᶠ (R1 +ᶠ R2) = R1 *ᶠ (dt /ᶠ (R1 +ᶠ R2)) :=
      (mul_div_assoc R1 dt (R1 +ᶠ R2)).symm
    rw [hrew]
    let rho := dt /ᶠ (R1 +ᶠ R2)
    have hsq : (R1 *ᶠ rho) *ᶠ (R1 *ᶠ rho) = (R1 *ᶠ R1) *ᶠ (rho *ᶠ rho) := by
      rw [OrderedField.mul_assoc R1 rho, mul_left_comm rho R1 rho, ← OrderedField.mul_assoc R1 R1]
    rw [hsq, ← OrderedField.mul_assoc h1 (R1 *ᶠ R1) (rho *ᶠ rho)]
    apply mul_right_cancel h1R1_ne
    rw [div_mul_cancel h1R1_ne, OrderedField.mul_comm]
  have hrel2 : (domQuadLoss e2 h2 t2 x_mm -ᶠ e2) /ᶠ (h2 *ᶠ (R2 *ᶠ R2)) =
      (dt /ᶠ (R1 +ᶠ R2)) *ᶠ (dt /ᶠ (R1 +ᶠ R2)) := by
    unfold domQuadLoss
    rw [OrderedField.add_comm e2, add_sub_cancel, hxmm_t2, neg_mul_neg]
    have h2R2_ne : h2 *ᶠ (R2 *ᶠ R2) ≠ Z0 :=
      mul_ne_zero (ne_of_lt hh2).symm (mul_ne_zero (ne_of_lt hR2).symm (ne_of_lt hR2).symm)
    have hrew : (R2 *ᶠ dt) /ᶠ (R1 +ᶠ R2) = R2 *ᶠ (dt /ᶠ (R1 +ᶠ R2)) :=
      (mul_div_assoc R2 dt (R1 +ᶠ R2)).symm
    rw [hrew]
    let rho := dt /ᶠ (R1 +ᶠ R2)
    have hsq : (R2 *ᶠ rho) *ᶠ (R2 *ᶠ rho) = (R2 *ᶠ R2) *ᶠ (rho *ᶠ rho) := by
      rw [OrderedField.mul_assoc R2 rho, mul_left_comm rho R2 rho, ← OrderedField.mul_assoc R2 R2]
    rw [hsq, ← OrderedField.mul_assoc h2 (R2 *ᶠ R2) (rho *ᶠ rho)]
    apply mul_right_cancel h2R2_ne
    rw [div_mul_cancel h2R2_ne, OrderedField.mul_comm]
  have hmm_wins : dt <ᶠ R1 +ᶠ R2 →
      domQuadLoss e1 h1 t1 x_mm <ᶠ domBaseLoss e1 h1 R1 ∧
      domQuadLoss e2 h2 t2 x_mm <ᶠ domBaseLoss e2 h2 R2 := by
    intro hfeas
    have hrho_pos : Z0 <ᶠ dt /ᶠ (R1 +ᶠ R2) := div_pos hdt_pos hR12_pos
    have hrho_lt1 : dt /ᶠ (R1 +ᶠ R2) <ᶠ O1 := by
      apply (div_lt_iff_lt_mul hR12_pos).mpr
      rwa [OrderedField.one_mul]
    constructor
    · apply (hdom_lt_iff e1 h1 t1 R1 x_mm hh1 hR1).mpr
      rw [hxmm_t1, ← mul_div_assoc R1 dt (R1 +ᶠ R2),
          fabs_of_nonneg (le_of_lt (OrderedField.mul_pos _ _ hR1 hrho_pos))]
      have hm := mul_lt_mul_of_pos_left hrho_lt1 hR1
      rwa [mul_one] at hm
    · apply (hdom_lt_iff e2 h2 t2 R2 x_mm hh2 hR2).mpr
      rw [hxmm_t2, ← mul_div_assoc R2 dt (R1 +ᶠ R2),
          fabs_neg_of_nonneg (le_of_lt (OrderedField.mul_pos _ _ hR2 hrho_pos))]
      have hm := mul_lt_mul_of_pos_left hrho_lt1 hR2
      rwa [mul_one] at hm
  have hfeas_iff :
      (∃ x : F,
        domQuadLoss e1 h1 t1 x <ᶠ domBaseLoss e1 h1 R1 ∧
        domQuadLoss e2 h2 t2 x <ᶠ domBaseLoss e2 h2 R2) ↔
      dt <ᶠ R1 +ᶠ R2 := by
    constructor
    · rintro ⟨x, hx1, hx2⟩
      have hf1 : fabs (x -ᶠ t1) <ᶠ R1 := (hdom_lt_iff e1 h1 t1 R1 x hh1 hR1).mp hx1
      have hf2 : fabs (x -ᶠ t2) <ᶠ R2 := (hdom_lt_iff e2 h2 t2 R2 x hh2 hR2).mp hx2
      have hb1 : x -ᶠ t1 <ᶠ R1 := lt_of_le_of_lt (self_le_fabs _) hf1
      have hb2 : t2 -ᶠ x <ᶠ R2 := by
        rw [← neg_sub x t2]
        exact lt_of_le_of_lt (neg_le_fabs _) hf2
      have hsum : (x -ᶠ t1) +ᶠ (t2 -ᶠ x) = dt := by
        dsimp [dt]; unfold fsub
        rw [OrderedField.add_comm t2 (⁻ᶠ x),
            OrderedField.add_assoc x (⁻ᶠ t1) (⁻ᶠ x +ᶠ t2),
            add_left_comm (⁻ᶠ t1) (⁻ᶠ x) t2,
            ← OrderedField.add_assoc x (⁻ᶠ x) (⁻ᶠ t1 +ᶠ t2),
            add_right_neg, OrderedField.zero_add, OrderedField.add_comm]
      rw [← hsum]
      exact add_lt_add hb1 hb2
    · intro hfeas; exact ⟨x_mm, hmm_wins hfeas⟩
  -- (3) Exact `E23 L0..L5` FineWeb Guard-Rejection Threshold (`R1 < dt`)
  have hpart3 : R1 <ᶠ dt → ∀ lam : F, Z0 ≤ᶠ lam → lam ≤ᶠ O1 →
      (domBaseLoss e1 h1 R1 <ᶠ domQuadLoss e1 h1 t1 (optMixedX h1 t1 h2 t2 lam) ↔
       critLambda1 h1 R1 h2 dt <ᶠ lam) := by
    intro hR1_lt lam hlam0 hlam1
    rcases hpart1 lam Z0 hlam0 hlam1 with ⟨hH_pos, hxs_t1, _, _⟩
    let H_lam := (O1 -ᶠ lam) *ᶠ h1 +ᶠ lam *ᶠ h2
    have hdisp_nn : Z0 ≤ᶠ optMixedX h1 t1 h2 t2 lam -ᶠ t1 := by
      rw [hxs_t1]
      exact div_nonneg
        (OrderedField.mul_nonneg _ _
          (OrderedField.mul_nonneg _ _ hlam0 (le_of_lt hh2)) (le_of_lt hdt_pos))
        hH_pos
    have hreg_iff1 :
        domBaseLoss e1 h1 R1 <ᶠ domQuadLoss e1 h1 t1 (optMixedX h1 t1 h2 t2 lam) ↔
        R1 <ᶠ optMixedX h1 t1 h2 t2 lam -ᶠ t1 := by
      unfold domBaseLoss domQuadLoss
      have h_iff1 : e1 +ᶠ h1 *ᶠ (R1 *ᶠ R1) <ᶠ
          e1 +ᶠ h1 *ᶠ ((optMixedX h1 t1 h2 t2 lam -ᶠ t1) *ᶠ (optMixedX h1 t1 h2 t2 lam -ᶠ t1)) ↔
          R1 *ᶠ R1 <ᶠ (optMixedX h1 t1 h2 t2 lam -ᶠ t1) *ᶠ (optMixedX h1 t1 h2 t2 lam -ᶠ t1) := by
        constructor
        · intro hlt
          have hm := add_lt_add_left hlt (⁻ᶠ e1)
          rw [← OrderedField.add_assoc, ← OrderedField.add_assoc,
              OrderedField.add_left_neg, OrderedField.zero_add, OrderedField.zero_add] at hm
          exact (mul_lt_mul_left_iff hh1).mp hm
        · intro hlt
          exact add_lt_add_left ((mul_lt_mul_left_iff hh1).mpr hlt) e1
      have h_iff2 : R1 *ᶠ R1 <ᶠ (optMixedX h1 t1 h2 t2 lam -ᶠ t1) *ᶠ (optMixedX h1 t1 h2 t2 lam -ᶠ t1) ↔
          R1 <ᶠ optMixedX h1 t1 h2 t2 lam -ᶠ t1 := by
        have hf := (fabs_lt_fabs_iff_sq_lt_sq R1 (optMixedX h1 t1 h2 t2 lam -ᶠ t1)).symm
        rwa [fabs_of_nonneg (le_of_lt hR1), fabs_of_nonneg hdisp_nn] at hf
      exact h_iff1.trans h_iff2
    have hden_crit : Z0 <ᶠ h1 *ᶠ R1 +ᶠ h2 *ᶠ (dt -ᶠ R1) :=
      add_pos hh1R1 (OrderedField.mul_pos h2 (dt -ᶠ R1) hh2 (sub_pos_of_lt hR1_lt))
    -- Algebra: `R1 * H_lam < lam * h2 * dt ↔ h1 * R1 < lam * (h1 * R1 + h2 * (dt - R1))`
    have hlin_eq : (lam *ᶠ h2 *ᶠ dt) -ᶠ R1 *ᶠ H_lam =
        lam *ᶠ (h1 *ᶠ R1 +ᶠ h2 *ᶠ (dt -ᶠ R1)) -ᶠ h1 *ᶠ R1 := by
      dsimp [H_lam]
      rw [OrderedField.left_distrib R1, right_distrib_sub O1 lam h1, OrderedField.one_mul,
          OrderedField.left_distrib lam (h1 *ᶠ R1) (h2 *ᶠ (dt -ᶠ R1)),
          left_distrib_sub h2 dt R1, left_distrib_sub lam (h2 *ᶠ dt) (h2 *ᶠ R1),
          left_distrib_sub R1 h1 (lam *ᶠ h1)]
      have hm1 : R1 *ᶠ (lam *ᶠ h1) = lam *ᶠ (h1 *ᶠ R1) := by
        rw [mul_left_comm R1 lam h1, OrderedField.mul_comm R1 h1]
      have hm2 : R1 *ᶠ (lam *ᶠ h2) = lam *ᶠ (h2 *ᶠ R1) := by
        rw [mul_left_comm R1 lam h2, OrderedField.mul_comm R1 h2]
      have hm3 : lam *ᶠ h2 *ᶠ dt = lam *ᶠ (h2 *ᶠ dt) := OrderedField.mul_assoc lam h2 dt
      rw [hm1, hm2, hm3, OrderedField.mul_comm R1 h1]
      let A := lam *ᶠ (h2 *ᶠ dt)
      let B := h1 *ᶠ R1
      let C := lam *ᶠ (h1 *ᶠ R1)
      let K := lam *ᶠ (h2 *ᶠ R1)
      change A -ᶠ ((B -ᶠ C) +ᶠ K) = (C +ᶠ (A -ᶠ K)) -ᶠ B
      unfold fsub
      rw [neg_add, neg_add, neg_neg,
          OrderedField.add_comm (⁻ᶠ B) C,
          OrderedField.add_assoc C (⁻ᶠ B) (⁻ᶠ K),
          OrderedField.add_comm (⁻ᶠ B) (⁻ᶠ K),
          add_left_comm A C (⁻ᶠ K +ᶠ ⁻ᶠ B),
          ← OrderedField.add_assoc A (⁻ᶠ K) (⁻ᶠ B),
          ← OrderedField.add_assoc C (A +ᶠ ⁻ᶠ K) (⁻ᶠ B)]
    have hstep_div : R1 <ᶠ optMixedX h1 t1 h2 t2 lam -ᶠ t1 ↔ R1 *ᶠ H_lam <ᶠ lam *ᶠ h2 *ᶠ dt := by
      rw [hxs_t1]; exact lt_div_iff_mul_lt hH_pos
    have hstep_lin : R1 *ᶠ H_lam <ᶠ lam *ᶠ h2 *ᶠ dt ↔
        h1 *ᶠ R1 <ᶠ lam *ᶠ (h1 *ᶠ R1 +ᶠ h2 *ᶠ (dt -ᶠ R1)) := by
      constructor
      · intro hlt; apply lt_of_sub_pos; rw [← hlin_eq]; exact sub_pos_of_lt hlt
      · intro hlt; apply lt_of_sub_pos; rw [hlin_eq]; exact sub_pos_of_lt hlt
    have hstep_crit : h1 *ᶠ R1 <ᶠ lam *ᶠ (h1 *ᶠ R1 +ᶠ h2 *ᶠ (dt -ᶠ R1)) ↔
        critLambda1 h1 R1 h2 dt <ᶠ lam := by
      unfold critLambda1; exact (div_lt_iff_lt_mul hden_crit).symm
    exact hreg_iff1.trans (hstep_div.trans (hstep_lin.trans hstep_crit))
  -- (4) Zero-Sum Pareto Waterbed (`R1 + R2 ≤ dt` & General `Fin D` Simplex)
  have hwater2 : R1 +ᶠ R2 ≤ᶠ dt →
      ∀ x : F,
        domQuadLoss e2 h2 t2 x <ᶠ domBaseLoss e2 h2 R2 →
        domBaseLoss e1 h1 R1 <ᶠ domQuadLoss e1 h1 t1 x := by
    intro hle x hx2
    by_cases hwin1 : domQuadLoss e1 h1 t1 x ≤ᶠ domBaseLoss e1 h1 R1
    · -- Derive `t2 - x < R2` and `x - t1 ≤ R1`, giving `dt < R1 + R2`, contradiction!
      have hf2 : fabs (x -ᶠ t2) <ᶠ R2 := (hdom_lt_iff e2 h2 t2 R2 x hh2 hR2).mp hx2
      have hb2 : t2 -ᶠ x <ᶠ R2 := by
        rw [← neg_sub x t2]; exact lt_of_le_of_lt (neg_le_fabs _) hf2
      have hsq1 : (x -ᶠ t1) *ᶠ (x -ᶠ t1) ≤ᶠ R1 *ᶠ R1 := by
        unfold domQuadLoss domBaseLoss at hwin1
        have hm := OrderedField.add_le_add_left _ _ (⁻ᶠ e1) hwin1
        rw [← OrderedField.add_assoc, ← OrderedField.add_assoc,
            OrderedField.add_left_neg, OrderedField.zero_add, OrderedField.zero_add] at hm
        have hm2 := mul_le_mul_of_nonneg_left hm (le_of_lt (inv_pos hh1))
        rwa [← OrderedField.mul_assoc (OrderedField.inv h1) h1 ((x -ᶠ t1) *ᶠ (x -ᶠ t1)),
             ← OrderedField.mul_assoc (OrderedField.inv h1) h1 (R1 *ᶠ R1),
             OrderedField.mul_comm (OrderedField.inv h1) h1,
             OrderedField.mul_inv_cancel h1 (ne_of_lt hh1).symm,
             OrderedField.one_mul, OrderedField.one_mul] at hm2
      have hb1 : x -ᶠ t1 ≤ᶠ R1 := by
        by_cases hgt : R1 <ᶠ x -ᶠ t1
        · have hsq_gt := sq_lt_sq_of_nonneg (le_of_lt hR1) hgt
          exact False.elim (not_le_of_lt hsq_gt hsq1)
        · exact le_of_not_lt hgt
      have hsum : (x -ᶠ t1) +ᶠ (t2 -ᶠ x) = dt := by
        dsimp [dt]; unfold fsub
        rw [OrderedField.add_comm t2 (⁻ᶠ x),
            OrderedField.add_assoc x (⁻ᶠ t1) (⁻ᶠ x +ᶠ t2),
            add_left_comm (⁻ᶠ t1) (⁻ᶠ x) t2,
            ← OrderedField.add_assoc x (⁻ᶠ x) (⁻ᶠ t1 +ᶠ t2),
            add_right_neg, OrderedField.zero_add, OrderedField.add_comm]
      have hdt_lt : dt <ᶠ R1 +ᶠ R2 := by
        rw [← hsum]
        exact lt_of_le_of_lt (add_le_add_right hb1 (t2 -ᶠ x)) (add_lt_add_left hb2 R1)
      exact False.elim (not_le_of_lt hdt_lt hle)
    · exact lt_of_le_of_ne (le_of_not_lt (fun h => hwin1 (le_of_lt h)))
        (fun heq => hwin1 (by rw [heq]; exact OrderedField.le_refl _))
  have hwaterD : ∀ {D : Nat} (pi L_base L_cand : Fin D → F) (d0 : Fin D),
      (∀ d, Z0 <ᶠ pi d) →
      sumFin (fun d => pi d *ᶠ L_base d) ≤ᶠ sumFin (fun d => pi d *ᶠ L_cand d) →
      L_cand d0 <ᶠ L_base d0 →
      ¬ (∀ d : Fin D, L_cand d ≤ᶠ L_base d) := by
    intro D pi L_base L_cand d0 hpi hpareto hstrict hall_le
    have hpos_sum : Z0 <ᶠ sumFin (fun d => pi d *ᶠ (L_base d -ᶠ L_cand d)) := by
      apply sumFin_pos_of_nonneg_of_pos
      · intro d
        exact OrderedField.mul_nonneg _ _ (le_of_lt (hpi d)) (sub_nonneg_of_le (hall_le d))
      · exact OrderedField.mul_pos _ _ (hpi d0) (sub_pos_of_lt hstrict)
    have hrew : sumFin (fun d => pi d *ᶠ (L_base d -ᶠ L_cand d)) =
        sumFin (fun d => pi d *ᶠ L_base d) -ᶠ sumFin (fun d => pi d *ᶠ L_cand d) := by
      rw [← sumFin_sub]
      apply sumFin_congr; intro d
      exact left_distrib_sub (pi d) (L_base d) (L_cand d)
    rw [hrew] at hpos_sum
    exact not_le_of_lt (lt_of_sub_pos hpos_sum) hpareto
  exact ⟨hpart1,
         ⟨hlam_mm_pos, hlam_mm_lt1, hxmm_eq, hrel1, hrel2, hfeas_iff, hmm_wins⟩,
         hpart3,
         ⟨hwater2, hwaterD⟩⟩

-- =========================================================================
-- SECTION 3 (T25c): Simulator Surrogate Rank-Preservation, Sharp Inversion
--                   Counterexample & `$1.50` Tier-2 Canary Frontier Gate
-- =========================================================================

/-- Tier-1 `Nagi-Sim` additive 2nd-order layerwise surrogate `Σ_l g_l q_l`. -/
def tier1Surrogate {L : Nat} (g q : Fin L → F) : F :=
  sumFin (fun l => g l *ᶠ q l)

/-- True end-to-end deployed loss `S_sim + η_inter + η_tail + η_hor`. -/
def deployedTrueLoss (S eta_inter eta_tail eta_hor : F) : F :=
  S +ᶠ eta_inter +ᶠ eta_tail +ᶠ eta_hor

/-- Total 3-channel surrogate uncertainty envelope `ε_surr = ε_inter + ε_tail + ε_hor`. -/
def surrEnvelope (eps_inter eps_tail eps_hor : F) : F :=
  eps_inter +ᶠ eps_tail +ᶠ eps_hor

/-- Valid 3-channel deployed residual realization predicate. -/
def isValidResidual (eps_inter eps_tail eps_hor eta_inter eta_tail eta_hor : F) : Prop :=
  fabs eta_inter ≤ᶠ eps_inter ∧ fabs eta_tail ≤ᶠ eps_tail ∧ fabs eta_hor ≤ᶠ eps_hor

/-- **T25c — `Nagi-Sim` Rank-Preservation `iff` & `$1.50` Canary Frontier Gate (`0` Axioms).** -/
theorem theorem25c_nagi_sim_rank_preservation_and_canary_gate
    {L : Nat}
    (g qA qB : Fin L → F)
    (eps_inter eps_tail eps_hor : F)
    (he_int : Z0 ≤ᶠ eps_inter) (he_tail : Z0 ≤ᶠ eps_tail) (he_hor : Z0 ≤ᶠ eps_hor)
    (D_wall H_stock eps_codec eps_canary eps_hor_zopkl : F)
    (he_cod : Z0 <ᶠ eps_codec)
    (he_can : eps_canary <ᶠ eps_inter +ᶠ eps_tail)
    (he_zop : eps_hor_zopkl ≤ᶠ eps_hor) :
    let S_A := tier1Surrogate g qA
    let S_B := tier1Surrogate g qB
    let eps_surr := surrEnvelope eps_inter eps_tail eps_hor
    let eps_tier0 := eps_codec +ᶠ eps_surr
    let eps_tier1 := eps_surr
    let eps_tier2 := eps_canary +ᶠ eps_hor_zopkl
    -- (1) Pointwise 3-channel deployed error envelope
    (∀ S ei et eh : F, isValidResidual eps_inter eps_tail eps_hor ei et eh →
      fabs (deployedTrueLoss S ei et eh -ᶠ S) ≤ᶠ eps_surr ∧
      S -ᶠ eps_surr ≤ᶠ deployedTrueLoss S ei et eh ∧
      deployedTrueLoss S ei et eh ≤ᶠ S +ᶠ eps_surr) ∧
    -- (2) Certified rank preservation + gain floor (`margin > 2 * eps_surr`),
    --     constructive multi-channel inversion counterexample (`0 < margin < 2 * eps_surr`),
    --     and exact universal `iff`
    ((ftwo *ᶠ eps_surr <ᶠ S_B -ᶠ S_A →
       ∀ eiA etA ehA eiB etB ehB : F,
         isValidResidual eps_inter eps_tail eps_hor eiA etA ehA →
         isValidResidual eps_inter eps_tail eps_hor eiB etB ehB →
         deployedTrueLoss S_A eiA etA ehA <ᶠ deployedTrueLoss S_B eiB etB ehB ∧
         (S_B -ᶠ S_A) -ᶠ ftwo *ᶠ eps_surr ≤ᶠ
           deployedTrueLoss S_B eiB etB ehB -ᶠ deployedTrueLoss S_A eiA etA ehA) ∧
     (S_A <ᶠ S_B → S_B -ᶠ S_A <ᶠ ftwo *ᶠ eps_surr →
       isValidResidual eps_inter eps_tail eps_hor eps_inter eps_tail eps_hor ∧
       isValidResidual eps_inter eps_tail eps_hor (⁻ᶠ eps_inter) (⁻ᶠ eps_tail) (⁻ᶠ eps_hor) ∧
       S_A <ᶠ S_B ∧
       deployedTrueLoss S_B (⁻ᶠ eps_inter) (⁻ᶠ eps_tail) (⁻ᶠ eps_hor) <ᶠ
         deployedTrueLoss S_A eps_inter eps_tail eps_hor) ∧
     ((∀ eiA etA ehA eiB etB ehB : F,
         isValidResidual eps_inter eps_tail eps_hor eiA etA ehA →
         isValidResidual eps_inter eps_tail eps_hor eiB etB ehB →
         deployedTrueLoss S_A eiA etA ehA <ᶠ deployedTrueLoss S_B eiB etB ehB) ↔
      ftwo *ᶠ eps_surr <ᶠ S_B -ᶠ S_A)) ∧
    -- (3) Pareto-frontier unidentifiability (`H_stock ≤ 2 * eps_surr` blocks ALL stock candidates)
    (D_wall ≤ᶠ S_A → S_B ≤ᶠ D_wall +ᶠ H_stock → H_stock ≤ᶠ ftwo *ᶠ eps_surr →
      ¬ (ftwo *ᶠ eps_surr <ᶠ S_B -ᶠ S_A)) ∧
    -- (4) 3-Tier `Nagi-Sim` cascade contraction & `$1.50` Tier-2 Canary frontier unlock
    (ftwo *ᶠ eps_tier2 <ᶠ ftwo *ᶠ eps_tier1 ∧
     ftwo *ᶠ eps_tier1 <ᶠ ftwo *ᶠ eps_tier0 ∧
     (ftwo *ᶠ eps_tier2 <ᶠ S_B -ᶠ S_A → S_B -ᶠ S_A ≤ᶠ ftwo *ᶠ eps_tier1 →
       ¬ (ftwo *ᶠ eps_tier1 <ᶠ S_B -ᶠ S_A) ∧
       (∀ L_A L_B : F,
          fabs (L_A -ᶠ S_A) ≤ᶠ eps_tier2 →
          fabs (L_B -ᶠ S_B) ≤ᶠ eps_tier2 →
          L_A <ᶠ L_B))) := by
  intro S_A S_B eps_surr eps_tier0 eps_tier1 eps_tier2
  -- (1) Pointwise 3-channel envelope
  have hband : ∀ S ei et eh : F, isValidResidual eps_inter eps_tail eps_hor ei et eh →
      fabs (deployedTrueLoss S ei et eh -ᶠ S) ≤ᶠ eps_surr ∧
      S -ᶠ eps_surr ≤ᶠ deployedTrueLoss S ei et eh ∧
      deployedTrueLoss S ei et eh ≤ᶠ S +ᶠ eps_surr := by
    intro S ei et eh ⟨hi, ht, hh⟩
    have hdiff : deployedTrueLoss S ei et eh -ᶠ S = (ei +ᶠ et) +ᶠ eh := by
      unfold deployedTrueLoss
      rw [OrderedField.add_assoc S ei et, OrderedField.add_assoc S (ei +ᶠ et) eh,
          OrderedField.add_comm S ((ei +ᶠ et) +ᶠ eh), add_sub_cancel]
    have habs : fabs (deployedTrueLoss S ei et eh -ᶠ S) ≤ᶠ eps_surr := by
      rw [hdiff]
      have h12 : fabs ((ei +ᶠ et) +ᶠ eh) ≤ᶠ (fabs ei +ᶠ fabs et) +ᶠ fabs eh :=
        OrderedField.le_trans _ _ _ (fabs_add_le (ei +ᶠ et) eh)
          (add_le_add_right (fabs_add_le ei et) (fabs eh))
      exact OrderedField.le_trans _ _ _ h12 (add_le_add (add_le_add hi ht) hh)
    rcases (fabs_le_iff (deployedTrueLoss S ei et eh -ᶠ S) eps_surr).mp habs with ⟨hlo, hhi⟩
    have h1 : S -ᶠ eps_surr ≤ᶠ deployedTrueLoss S ei et eh := by
      have hm := add_le_add_right hlo S
      rw [sub_add_cancel, OrderedField.add_comm (⁻ᶠ eps_surr) S] at hm
      exact hm
    have h2 : deployedTrueLoss S ei et eh ≤ᶠ S +ᶠ eps_surr := by
      have hm := add_le_add_right hhi S
      rwa [sub_add_cancel, OrderedField.add_comm eps_surr S] at hm
    exact ⟨habs, h1, h2⟩
  -- Helper: general `|L_A - S_A| ≤ e ∧ |L_B - S_B| ≤ e ∧ 2e < S_B - S_A → L_A < L_B`
  have hgen_cert : ∀ (e L_A L_B : F),
      fabs (L_A -ᶠ S_A) ≤ᶠ e → fabs (L_B -ᶠ S_B) ≤ᶠ e →
      ftwo *ᶠ e <ᶠ S_B -ᶠ S_A →
      L_A <ᶠ L_B ∧ (S_B -ᶠ S_A) -ᶠ ftwo *ᶠ e ≤ᶠ L_B -ᶠ L_A := by
    intro e L_A L_B ha hb hmarg
    rcases (fabs_le_iff (L_A -ᶠ S_A) e).mp ha with ⟨_, ha_hi⟩
    rcases (fabs_le_iff (L_B -ᶠ S_B) e).mp hb with ⟨hb_lo, _⟩
    have hLA_le : L_A ≤ᶠ S_A +ᶠ e := by
      have hm := add_le_add_right ha_hi S_A
      rwa [sub_add_cancel, OrderedField.add_comm e S_A] at hm
    have hLB_ge : S_B -ᶠ e ≤ᶠ L_B := by
      have hm := add_le_add_right hb_lo S_B
      rw [sub_add_cancel, OrderedField.add_comm (⁻ᶠ e) S_B] at hm
      exact hm
    have hdiff_ge : (S_B -ᶠ e) -ᶠ (S_A +ᶠ e) ≤ᶠ L_B -ᶠ L_A :=
      sub_le_sub hLB_ge hLA_le
    have hrew : (S_B -ᶠ e) -ᶠ (S_A +ᶠ e) = (S_B -ᶠ S_A) -ᶠ ftwo *ᶠ e := by
      rw [ftwo_mul]; unfold fsub
      rw [neg_add, neg_add, OrderedField.add_assoc S_B (⁻ᶠ e) (⁻ᶠ S_A +ᶠ ⁻ᶠ e),
          add_left_comm (⁻ᶠ e) (⁻ᶠ S_A) (⁻ᶠ e),
          ← OrderedField.add_assoc S_B (⁻ᶠ S_A) (⁻ᶠ e +ᶠ ⁻ᶠ e)]
    rw [hrew] at hdiff_ge
    have hpos : Z0 <ᶠ L_B -ᶠ L_A := lt_of_lt_of_le (sub_pos_of_lt hmarg) hdiff_ge
    exact ⟨lt_of_sub_pos hpos, hdiff_ge⟩
  -- (2) Rank preservation, adversarial realization & universal `iff`
  have hval_pos : isValidResidual eps_inter eps_tail eps_hor eps_inter eps_tail eps_hor :=
    ⟨by rw [fabs_of_nonneg he_int]; exact OrderedField.le_refl _,
     by rw [fabs_of_nonneg he_tail]; exact OrderedField.le_refl _,
     by rw [fabs_of_nonneg he_hor]; exact OrderedField.le_refl _⟩
  have hval_neg :
      isValidResidual eps_inter eps_tail eps_hor (⁻ᶠ eps_inter) (⁻ᶠ eps_tail) (⁻ᶠ eps_hor) :=
    ⟨by rw [fabs_neg_of_nonneg he_int]; exact OrderedField.le_refl _,
     by rw [fabs_neg_of_nonneg he_tail]; exact OrderedField.le_refl _,
     by rw [fabs_neg_of_nonneg he_hor]; exact OrderedField.le_refl _⟩
  have hadv_diff :
      deployedTrueLoss S_B (⁻ᶠ eps_inter) (⁻ᶠ eps_tail) (⁻ᶠ eps_hor) -ᶠ
        deployedTrueLoss S_A eps_inter eps_tail eps_hor =
      (S_B -ᶠ S_A) -ᶠ ftwo *ᶠ eps_surr := by
    unfold deployedTrueLoss
    dsimp [eps_surr, surrEnvelope]
    rw [ftwo_mul]
    have hB : S_B +ᶠ ⁻ᶠ eps_inter +ᶠ ⁻ᶠ eps_tail +ᶠ ⁻ᶠ eps_hor =
        S_B -ᶠ ((eps_inter +ᶠ eps_tail) +ᶠ eps_hor) := by
      unfold fsub
      rw [neg_add, neg_add, OrderedField.add_assoc S_B (⁻ᶠ eps_inter) (⁻ᶠ eps_tail),
          OrderedField.add_assoc S_B (⁻ᶠ eps_inter +ᶠ ⁻ᶠ eps_tail) (⁻ᶠ eps_hor)]
    have hA : S_A +ᶠ eps_inter +ᶠ eps_tail +ᶠ eps_hor =
        S_A +ᶠ ((eps_inter +ᶠ eps_tail) +ᶠ eps_hor) := by
      rw [OrderedField.add_assoc S_A eps_inter eps_tail,
          OrderedField.add_assoc S_A (eps_inter +ᶠ eps_tail) eps_hor]
    rw [hB, hA]
    have hsub_e : ∀ (a b e : F), (a -ᶠ e) -ᶠ (b +ᶠ e) = (a -ᶠ b) -ᶠ (e +ᶠ e) := by
      intro a b e; unfold fsub
      rw [neg_add b e, neg_add e e, OrderedField.add_assoc a (⁻ᶠ e) (⁻ᶠ b +ᶠ ⁻ᶠ e),
          add_left_comm (⁻ᶠ e) (⁻ᶠ b) (⁻ᶠ e), ← OrderedField.add_assoc a (⁻ᶠ b) (⁻ᶠ e +ᶠ ⁻ᶠ e)]
    exact hsub_e S_B S_A ((eps_inter +ᶠ eps_tail) +ᶠ eps_hor)
  have hcert_fwd : ftwo *ᶠ eps_surr <ᶠ S_B -ᶠ S_A →
      ∀ eiA etA ehA eiB etB ehB : F,
        isValidResidual eps_inter eps_tail eps_hor eiA etA ehA →
        isValidResidual eps_inter eps_tail eps_hor eiB etB ehB →
        deployedTrueLoss S_A eiA etA ehA <ᶠ deployedTrueLoss S_B eiB etB ehB ∧
        (S_B -ᶠ S_A) -ᶠ ftwo *ᶠ eps_surr ≤ᶠ
          deployedTrueLoss S_B eiB etB ehB -ᶠ deployedTrueLoss S_A eiA etA ehA := by
    intro hmarg eiA etA ehA eiB etB ehB hvA hvB
    exact hgen_cert eps_surr _ _ (hband S_A eiA etA ehA hvA).1 (hband S_B eiB etB ehB hvB).1 hmarg
  have hinv_ce : S_A <ᶠ S_B → S_B -ᶠ S_A <ᶠ ftwo *ᶠ eps_surr →
      isValidResidual eps_inter eps_tail eps_hor eps_inter eps_tail eps_hor ∧
      isValidResidual eps_inter eps_tail eps_hor (⁻ᶠ eps_inter) (⁻ᶠ eps_tail) (⁻ᶠ eps_hor) ∧
      S_A <ᶠ S_B ∧
      deployedTrueLoss S_B (⁻ᶠ eps_inter) (⁻ᶠ eps_tail) (⁻ᶠ eps_hor) <ᶠ
        deployedTrueLoss S_A eps_inter eps_tail eps_hor := by
    intro hSA_lt hlt_2e
    refine ⟨hval_pos, hval_neg, hSA_lt, ?_⟩
    apply lt_of_sub_pos
    rw [← neg_sub (deployedTrueLoss S_B _ _ _) (deployedTrueLoss S_A _ _ _),
        hadv_diff, neg_sub]
    exact sub_pos_of_lt hlt_2e
  have huniv_iff :
      (∀ eiA etA ehA eiB etB ehB : F,
         isValidResidual eps_inter eps_tail eps_hor eiA etA ehA →
         isValidResidual eps_inter eps_tail eps_hor eiB etB ehB →
         deployedTrueLoss S_A eiA etA ehA <ᶠ deployedTrueLoss S_B eiB etB ehB) ↔
      ftwo *ᶠ eps_surr <ᶠ S_B -ᶠ S_A := by
    constructor
    · intro hall
      have hinst := hall eps_inter eps_tail eps_hor
        (⁻ᶠ eps_inter) (⁻ᶠ eps_tail) (⁻ᶠ eps_hor) hval_pos hval_neg
      have hpos : Z0 <ᶠ (S_B -ᶠ S_A) -ᶠ ftwo *ᶠ eps_surr := by
        rw [← hadv_diff]; exact sub_pos_of_lt hinst
      exact lt_of_sub_pos hpos
    · intro hmarg eiA etA ehA eiB etB ehB hvA hvB
      exact (hcert_fwd hmarg eiA etA ehA eiB etB ehB hvA hvB).1
  -- (3) Pareto-frontier unidentifiability
  have hpareto_blind : D_wall ≤ᶠ S_A → S_B ≤ᶠ D_wall +ᶠ H_stock → H_stock ≤ᶠ ftwo *ᶠ eps_surr →
      ¬ (ftwo *ᶠ eps_surr <ᶠ S_B -ᶠ S_A) := by
    intro hSA_ge hSB_le hH_le
    have hdiff_le : S_B -ᶠ S_A ≤ᶠ (D_wall +ᶠ H_stock) -ᶠ D_wall := sub_le_sub hSB_le hSA_ge
    rw [OrderedField.add_comm D_wall H_stock, add_sub_cancel] at hdiff_le
    exact not_lt_of_ge (OrderedField.le_trans _ _ _ hdiff_le hH_le)
  -- (4) 3-Tier `Nagi-Sim` cascade contraction
  have ht2_lt_t1 : ftwo *ᶠ eps_tier2 <ᶠ ftwo *ᶠ eps_tier1 := by
    apply mul_lt_mul_of_pos_left _ zero_lt_two
    dsimp [eps_tier2, eps_tier1, eps_surr, surrEnvelope]
    exact lt_of_lt_of_le (add_lt_add_right he_can eps_hor_zopkl)
      (OrderedField.add_le_add_left _ _ (eps_inter +ᶠ eps_tail) he_zop)
  have ht1_lt_t0 : ftwo *ᶠ eps_tier1 <ᶠ ftwo *ᶠ eps_tier0 := by
    apply mul_lt_mul_of_pos_left _ zero_lt_two
    dsimp [eps_tier0, eps_tier1]
    have h1 := add_lt_add_right he_cod eps_surr
    rwa [OrderedField.zero_add] at h1
  have hcanary_unlock :
      ftwo *ᶠ eps_tier2 <ᶠ S_B -ᶠ S_A → S_B -ᶠ S_A ≤ᶠ ftwo *ᶠ eps_tier1 →
      ¬ (ftwo *ᶠ eps_tier1 <ᶠ S_B -ᶠ S_A) ∧
      (∀ L_A L_B : F,
         fabs (L_A -ᶠ S_A) ≤ᶠ eps_tier2 →
         fabs (L_B -ᶠ S_B) ≤ᶠ eps_tier2 →
         L_A <ᶠ L_B) := by
    intro hgt2 hle1
    refine ⟨not_lt_of_ge hle1, ?_⟩
    intro L_A L_B ha hb
    exact (hgen_cert eps_tier2 L_A L_B ha hb hgt2).1
  exact ⟨hband, ⟨hcert_fwd, hinv_ce, huniv_iff⟩, hpareto_blind,
         ⟨ht2_lt_t1, ht1_lt_t0, hcanary_unlock⟩⟩

-- =========================================================================
-- SECTION 4 (T25d): Joint Rate-Width-Codec V4 Limit Dominance (`P17` + `P19`)
--                   at Strictly Equal Total Byte Budget
-- =========================================================================

/-- `P17` zero-extra-byte average bitrate: sink fraction `ϕ_S` gets `b_0 + Δb_hi` funded by
    body fraction `1 - ϕ_S` at `b_0 - (ϕ_S/(1 - ϕ_S)) Δb_hi`. -/
def p17AvgBitrate (phi_S b0 db_hi : F) : F :=
  phi_S *ᶠ (b0 +ᶠ db_hi) +ᶠ (O1 -ᶠ phi_S) *ᶠ (b0 -ᶠ ((phi_S /ᶠ (O1 -ᶠ phi_S)) *ᶠ db_hi))

/-- `P19` `256`-aligned pruned width `256 * (N - k)`. -/
def p19KeptWidth (qk256 N_sb k_sb : F) : F :=
  qk256 *ᶠ (N_sb -ᶠ k_sb)

/-- `P19` equal-byte upgraded bitrate `b_kept = (N / (N - k)) * b_0`. -/
def p19KeptBitrate (N_sb k_sb b0 : F) : F :=
  (N_sb /ᶠ (N_sb -ᶠ k_sb)) *ᶠ b0

/-- (i) Law-#30-gated Stock 2-Bit `Nagi-VCQ` distortion `min(E_H, E_H - G_vcq + δ_req0)`. -/
def lossStock2Bit (E_H G_vcq delta_req0 : F) : F :=
  fmin E_H (E_H -ᶠ G_vcq +ᶠ delta_req0)

/-- (ii) `P17` High-Precision Sink-Lane distortion `E_H - G_vcq + δ_req_hi + ΔE_fund`. -/
def lossP17SinkLane (E_H G_vcq delta_req_hi dE_fund : F) : F :=
  (E_H -ᶠ G_vcq) +ᶠ delta_req_hi +ᶠ dE_fund

/-- (iii) `P19` `256`-Aligned Width-Rate Co-Design distortion `(E_H - G_vcq - ΔQ_rate) + δ_req_kept + E_prune`. -/
def lossP19WidthRate (E_H G_vcq dQ_rate delta_req_kept E_prune : F) : F :=
  (E_H -ᶠ G_vcq -ᶠ dQ_rate) +ᶠ delta_req_kept +ᶠ E_prune

/-- **T25d — Joint Rate-Width-Codec V4 Limit Dominance (`Law #30` vs `P17` vs `P19`, `0` Axioms).** -/
theorem theorem25d_joint_rate_width_codec_v4_dominance
    (qk256 N_sb k_sb b0 phi_S db_hi : F)
    (hqk_pos : Z0 <ᶠ qk256)
    (hk_pos : Z0 <ᶠ k_sb) (hk_lt_N : k_sb <ᶠ N_sb)
    (hb0_pos : Z0 <ᶠ b0)
    (hphi_lt1 : phi_S <ᶠ O1)
    (E_H G_vcq delta_req0 delta_req_hi dE_fund dQ_rate delta_req_kept E_prune : F) :
    let d_full := qk256 *ᶠ N_sb
    let d_kept := p19KeptWidth qk256 N_sb k_sb
    let b_kept := p19KeptBitrate N_sb k_sb b0
    let bits_stock := d_full *ᶠ b0
    let D_stock := lossStock2Bit E_H G_vcq delta_req0
    let D_P17 := lossP17SinkLane E_H G_vcq delta_req_hi dE_fund
    let D_P19 := lossP19WidthRate E_H G_vcq dQ_rate delta_req_kept E_prune
    -- (1) Exact Equal-Byte Conservation Laws & `QK_K = 256` Superblock Alignment (`0%` Silent Fallback)
    (p17AvgBitrate phi_S b0 db_hi = b0 ∧
     d_full *ᶠ p17AvgBitrate phi_S b0 db_hi = bits_stock ∧
     b0 <ᶠ b_kept ∧
     d_kept <ᶠ d_full ∧
     (d_full -ᶠ d_kept) /ᶠ d_full = k_sb /ᶠ N_sb ∧
     d_kept *ᶠ b_kept = bits_stock ∧
     d_kept /ᶠ qk256 = N_sb -ᶠ k_sb ∧
     Z0 <ᶠ d_kept) ∧
    -- (2) Exact `P17` High-Precision Sink Lane vs `Law #30`-Gated Stock 2-Bit Crossover `iff`
    (D_stock = E_H -ᶠ fmax Z0 (G_vcq -ᶠ delta_req0) ∧
     D_stock -ᶠ D_P17 = fmin G_vcq delta_req0 -ᶠ (delta_req_hi +ᶠ dE_fund) ∧
     (D_P17 <ᶠ D_stock ↔ delta_req_hi +ᶠ dE_fund <ᶠ fmin G_vcq delta_req0) ∧
     (G_vcq ≤ᶠ delta_req0 →
       D_stock = E_H ∧ (D_P17 <ᶠ E_H ↔ delta_req_hi +ᶠ dE_fund <ᶠ G_vcq))) ∧
    -- (3) Exact `P19` `256`-Aligned Width-Rate vs Stock 2-Bit Crossover `iff`
    (D_stock -ᶠ D_P19 =
       (dQ_rate +ᶠ fmin G_vcq delta_req0) -ᶠ (E_prune +ᶠ delta_req_kept) ∧
     (D_P19 <ᶠ D_stock ↔
       E_prune +ᶠ delta_req_kept <ᶠ dQ_rate +ᶠ fmin G_vcq delta_req0)) ∧
    -- (4) Exact `P19` vs `P17` Track-A / Track-B Regime Dominance Crossover `iff`
    (D_P17 -ᶠ D_P19 =
       (dQ_rate +ᶠ delta_req_hi +ᶠ dE_fund) -ᶠ (E_prune +ᶠ delta_req_kept) ∧
     (D_P19 <ᶠ D_P17 ↔
       E_prune +ᶠ delta_req_kept <ᶠ dQ_rate +ᶠ delta_req_hi +ᶠ dE_fund) ∧
     (D_P17 <ᶠ D_P19 ↔
       dQ_rate +ᶠ delta_req_hi +ᶠ dE_fund <ᶠ E_prune +ᶠ delta_req_kept)) ∧
    -- (5) Bitrate-Scaling `P19` 2-Bit-Win / 3-Bit-Reversal Law (`E24` Glimmer `prune_1024`):
    --     Bitrate-invariant pruning residual `E_prune` vs decaying rate gain `dD_rate(b)`
    (∀ D_stock_2b D_stock_3b dD_rate_2b dD_rate_3b : F,
       dD_rate_3b <ᶠ E_prune → E_prune <ᶠ dD_rate_2b →
       (D_stock_2b -ᶠ dD_rate_2b +ᶠ E_prune) <ᶠ D_stock_2b ∧
       D_stock_3b <ᶠ (D_stock_3b -ᶠ dD_rate_3b +ᶠ E_prune)) := by
  intro d_full d_kept b_kept bits_stock D_stock D_P17 D_P19
  have h1mphi_ne : O1 -ᶠ phi_S ≠ Z0 := (ne_of_lt (sub_pos_of_lt hphi_lt1)).symm
  have hN_pos : Z0 <ᶠ N_sb := lt_trans hk_pos hk_lt_N
  have hN_ne : N_sb ≠ Z0 := (ne_of_lt hN_pos).symm
  have hNk_pos : Z0 <ᶠ N_sb -ᶠ k_sb := sub_pos_of_lt hk_lt_N
  have hNk_ne : N_sb -ᶠ k_sb ≠ Z0 := (ne_of_lt hNk_pos).symm
  have hqk_ne : qk256 ≠ Z0 := (ne_of_lt hqk_pos).symm
  -- (1) Equal-byte conservation & `256`-alignment
  have hp17_rate : p17AvgBitrate phi_S b0 db_hi = b0 := by
    unfold p17AvgBitrate
    rw [OrderedField.left_distrib phi_S b0 db_hi,
        left_distrib_sub (O1 -ᶠ phi_S) b0 _,
        ← OrderedField.mul_assoc (O1 -ᶠ phi_S) (phi_S /ᶠ (O1 -ᶠ phi_S)) db_hi,
        mul_div_cancel h1mphi_ne,
        right_distrib_sub O1 phi_S b0, OrderedField.one_mul]
    calc (phi_S *ᶠ b0 +ᶠ phi_S *ᶠ db_hi) +ᶠ ((b0 -ᶠ phi_S *ᶠ b0) -ᶠ phi_S *ᶠ db_hi)
        = (phi_S *ᶠ b0 +ᶠ (b0 -ᶠ phi_S *ᶠ b0)) +ᶠ (phi_S *ᶠ db_hi -ᶠ phi_S *ᶠ db_hi) := by
          unfold fsub
          exact add_add_add_comm (phi_S *ᶠ b0) (phi_S *ᶠ db_hi)
            (b0 +ᶠ ⁻ᶠ (phi_S *ᶠ b0)) (⁻ᶠ (phi_S *ᶠ db_hi))
      _ = b0 := by
          rw [sub_self, add_zero, OrderedField.add_comm (phi_S *ᶠ b0), sub_add_cancel]
  have hp17_bits : d_full *ᶠ p17AvgBitrate phi_S b0 db_hi = bits_stock := by
    rw [hp17_rate]
  have hb_kept_gt : b0 <ᶠ b_kept := by
    dsimp [b_kept, p19KeptBitrate]
    have hrat_gt1 : O1 <ᶠ N_sb /ᶠ (N_sb -ᶠ k_sb) := by
      apply (lt_div_iff_mul_lt hNk_pos).mpr
      rw [OrderedField.one_mul]
      apply lt_of_sub_pos
      have hsub : N_sb -ᶠ (N_sb -ᶠ k_sb) = k_sb := by
        rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
      rw [hsub]; exact hk_pos
    have hm := mul_lt_mul_of_pos_right hrat_gt1 hb0_pos
    rwa [OrderedField.one_mul] at hm
  have hd_kept_lt : d_kept <ᶠ d_full := by
    dsimp [d_kept, d_full, p19KeptWidth]
    apply mul_lt_mul_of_pos_left _ hqk_pos
    apply lt_of_sub_pos
    have hsub : N_sb -ᶠ (N_sb -ᶠ k_sb) = k_sb := by
      rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
    rw [hsub]; exact hk_pos
  have hflop_frac : (d_full -ᶠ d_kept) /ᶠ d_full = k_sb /ᶠ N_sb := by
    dsimp [d_full, d_kept, p19KeptWidth]
    rw [← left_distrib_sub qk256 N_sb (N_sb -ᶠ k_sb)]
    have hsub : N_sb -ᶠ (N_sb -ᶠ k_sb) = k_sb := by
      rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
    rw [hsub]
    have hd_ne : qk256 *ᶠ N_sb ≠ Z0 := mul_ne_zero hqk_ne hN_ne
    apply mul_right_cancel hd_ne
    rw [div_mul_cancel hd_ne, mul_left_comm (k_sb /ᶠ N_sb) qk256 N_sb, div_mul_cancel hN_ne]
  have hp19_bits : d_kept *ᶠ b_kept = bits_stock := by
    dsimp [d_kept, b_kept, bits_stock, d_full, p19KeptWidth, p19KeptBitrate]
    rw [OrderedField.mul_assoc qk256 (N_sb -ᶠ k_sb) ((N_sb /ᶠ (N_sb -ᶠ k_sb)) *ᶠ b0),
        ← OrderedField.mul_assoc (N_sb -ᶠ k_sb) (N_sb /ᶠ (N_sb -ᶠ k_sb)) b0,
        mul_div_cancel hNk_ne, OrderedField.mul_assoc]
  have hqk_div : d_kept /ᶠ qk256 = N_sb -ᶠ k_sb := by
    dsimp [d_kept, p19KeptWidth]
    rw [OrderedField.mul_comm qk256 (N_sb -ᶠ k_sb)]
    apply mul_right_cancel hqk_ne
    rw [div_mul_cancel hqk_ne]
  have hd_kept_pos : Z0 <ᶠ d_kept := OrderedField.mul_pos _ _ hqk_pos hNk_pos
  -- (2) Stock 2-Bit canonical form & `P17` crossover
  have hDstock_eq : D_stock = E_H -ᶠ fmax Z0 (G_vcq -ᶠ delta_req0) := by
    dsimp [D_stock, lossStock2Bit]
    have h1 := sub_fmin_eq_fmax_zero (E_H -ᶠ G_vcq +ᶠ delta_req0) E_H
    -- `E_H - fmin (E_H - G + d) E_H = fmax 0 (E_H - (E_H - G + d))`
    have hcomm_min : ∀ u v : F, fmin u v = fmin v u := by
      intro u v; unfold fmin
      by_cases huv : u <ᶠ v
      · rw [ite_pos huv, ite_neg (not_lt_of_ge (le_of_lt huv))]
      · rw [ite_neg huv]
        by_cases hvu : v <ᶠ u
        · rw [ite_pos hvu]
        · rw [ite_neg hvu]; exact OrderedField.le_antisymm v u (le_of_not_lt huv) (le_of_not_lt hvu)
    rw [hcomm_min E_H (E_H -ᶠ G_vcq +ᶠ delta_req0)]
    have hsub_inner : E_H -ᶠ (E_H -ᶠ G_vcq +ᶠ delta_req0) = G_vcq -ᶠ delta_req0 := by
      rw [sub_add_eq_sub_sub, sub_sub_eq_add, sub_self, OrderedField.zero_add]
    rw [hsub_inner] at h1
    -- `E_H - fmin ... = fmax 0 (G - d)` => `fmin ... = E_H - fmax 0 (G - d)`
    have h2 := congrArg (E_H -ᶠ ·) h1
    rwa [sub_sub_eq_add, sub_self, OrderedField.zero_add] at h2
  have halg1 : ∀ (e m g c : F), (e -ᶠ m) -ᶠ ((e -ᶠ g) +ᶠ c) = (g -ᶠ m) -ᶠ c := by
    intro e m g c; unfold fsub
    rw [neg_add (e +ᶠ ⁻ᶠ g) c, neg_add e (⁻ᶠ g), neg_neg g,
        ← OrderedField.add_assoc (e +ᶠ ⁻ᶠ m) (⁻ᶠ e +ᶠ g) (⁻ᶠ c)]
    congr 1
    rw [add_add_add_comm e (⁻ᶠ m) (⁻ᶠ e) g, add_right_neg, OrderedField.zero_add,
        OrderedField.add_comm (⁻ᶠ m) g]
  have hdiff_p17 : D_stock -ᶠ D_P17 = fmin G_vcq delta_req0 -ᶠ (delta_req_hi +ᶠ dE_fund) := by
    rw [hDstock_eq]
    dsimp [D_P17, lossP17SinkLane]
    rw [OrderedField.add_assoc (E_H -ᶠ G_vcq) delta_req_hi dE_fund,
        halg1 E_H (fmax Z0 (G_vcq -ᶠ delta_req0)) G_vcq (delta_req_hi +ᶠ dE_fund),
        sub_fmax_zero_sub_eq_fmin G_vcq delta_req0]
  have hp17_iff : D_P17 <ᶠ D_stock ↔ delta_req_hi +ᶠ dE_fund <ᶠ fmin G_vcq delta_req0 :=
    sub_pos_iff.symm.trans (by rw [hdiff_p17]; exact sub_pos_iff)
  have hp17_rej : G_vcq ≤ᶠ delta_req0 →
      D_stock = E_H ∧ (D_P17 <ᶠ E_H ↔ delta_req_hi +ᶠ dE_fund <ᶠ G_vcq) := by
    intro hle
    have hnpos : ¬ Z0 <ᶠ G_vcq -ᶠ delta_req0 :=
      fun hp => not_le_of_lt (lt_of_sub_pos hp) hle
    have hfmax0 : fmax Z0 (G_vcq -ᶠ delta_req0) = Z0 := by
      unfold fmax; exact ite_neg hnpos (G_vcq -ᶠ delta_req0) Z0
    have hDs_EH : D_stock = E_H := by rw [hDstock_eq, hfmax0, sub_zero]
    have hfmin_G : fmin G_vcq delta_req0 = G_vcq := by
      rw [← sub_fmax_zero_sub_eq_fmin G_vcq delta_req0, hfmax0, sub_zero]
    refine ⟨hDs_EH, ?_⟩
    rw [← hDs_EH, ← hfmin_G]
    exact hp17_iff
  -- (3) `P19` vs Stock 2-Bit crossover
  have hdiff_p19 : D_stock -ᶠ D_P19 =
      (dQ_rate +ᶠ fmin G_vcq delta_req0) -ᶠ (E_prune +ᶠ delta_req_kept) := by
    rw [hDstock_eq]
    dsimp [D_P19, lossP19WidthRate]
    rw [OrderedField.add_assoc (E_H -ᶠ G_vcq -ᶠ dQ_rate) delta_req_kept E_prune,
        OrderedField.add_comm delta_req_kept E_prune,
        ← sub_add_eq_sub_sub E_H G_vcq dQ_rate,
        halg1 E_H (fmax Z0 (G_vcq -ᶠ delta_req0)) (G_vcq +ᶠ dQ_rate) (E_prune +ᶠ delta_req_kept),
        OrderedField.add_comm G_vcq dQ_rate,
        ← add_sub_assoc dQ_rate G_vcq (fmax Z0 (G_vcq -ᶠ delta_req0)),
        sub_fmax_zero_sub_eq_fmin G_vcq delta_req0]
  have hp19_stock_iff : D_P19 <ᶠ D_stock ↔
      E_prune +ᶠ delta_req_kept <ᶠ dQ_rate +ᶠ fmin G_vcq delta_req0 :=
    sub_pos_iff.symm.trans (by rw [hdiff_p19]; exact sub_pos_iff)
  -- (4) `P19` vs `P17` crossover
  have hdiff_17_19 : D_P17 -ᶠ D_P19 =
      (dQ_rate +ᶠ delta_req_hi +ᶠ dE_fund) -ᶠ (E_prune +ᶠ delta_req_kept) := by
    dsimp [D_P17, D_P19, lossP17SinkLane, lossP19WidthRate]
    have halg3 : ∀ (b c q k : F), (b +ᶠ c) -ᶠ ((b -ᶠ q) +ᶠ k) = (q +ᶠ c) -ᶠ k := by
      intro b c q k
      have hb1 : b +ᶠ c = b -ᶠ (⁻ᶠ c) := by unfold fsub; rw [neg_neg]
      have hb2 : q +ᶠ c = q -ᶠ (⁻ᶠ c) := by unfold fsub; rw [neg_neg]
      rw [hb1, hb2]
      exact halg1 b (⁻ᶠ c) q k
    rw [OrderedField.add_assoc (E_H -ᶠ G_vcq) delta_req_hi dE_fund,
        OrderedField.add_assoc (E_H -ᶠ G_vcq -ᶠ dQ_rate) delta_req_kept E_prune,
        OrderedField.add_comm delta_req_kept E_prune,
        halg3 (E_H -ᶠ G_vcq) (delta_req_hi +ᶠ dE_fund) dQ_rate (E_prune +ᶠ delta_req_kept),
        ← OrderedField.add_assoc dQ_rate delta_req_hi dE_fund]
  have hp19_lt_p17 : D_P19 <ᶠ D_P17 ↔
      E_prune +ᶠ delta_req_kept <ᶠ dQ_rate +ᶠ delta_req_hi +ᶠ dE_fund :=
    sub_pos_iff.symm.trans (by rw [hdiff_17_19]; exact sub_pos_iff)
  have hp17_lt_p19 : D_P17 <ᶠ D_P19 ↔
      dQ_rate +ᶠ delta_req_hi +ᶠ dE_fund <ᶠ E_prune +ᶠ delta_req_kept :=
    sub_pos_iff.symm.trans (by rw [← neg_sub D_P17 D_P19, hdiff_17_19, neg_sub]; exact sub_pos_iff)
  have hp19_bitrate_rev : ∀ D_stock_2b D_stock_3b dD_rate_2b dD_rate_3b : F,
      dD_rate_3b <ᶠ E_prune → E_prune <ᶠ dD_rate_2b →
      (D_stock_2b -ᶠ dD_rate_2b +ᶠ E_prune) <ᶠ D_stock_2b ∧
      D_stock_3b <ᶠ (D_stock_3b -ᶠ dD_rate_3b +ᶠ E_prune) := by
    intro D2 D3 dR2 dR3 hd3_lt hE_lt
    have hsub2 : D2 -ᶠ (D2 -ᶠ dR2 +ᶠ E_prune) = dR2 -ᶠ E_prune := by
      rw [sub_add_eq_sub_sub, sub_sub_eq_add, sub_self, OrderedField.zero_add]
    have hsub3 : (D3 -ᶠ dR3 +ᶠ E_prune) -ᶠ D3 = E_prune -ᶠ dR3 := by
      rw [← neg_sub D3 (D3 -ᶠ dR3 +ᶠ E_prune), sub_add_eq_sub_sub, sub_sub_eq_add,
          sub_self, OrderedField.zero_add, neg_sub]
    exact ⟨lt_of_sub_pos (by rw [hsub2]; exact sub_pos_of_lt hE_lt),
           lt_of_sub_pos (by rw [hsub3]; exact sub_pos_of_lt hd3_lt)⟩
  exact ⟨⟨hp17_rate, hp17_bits, hb_kept_gt, hd_kept_lt, hflop_frac, hp19_bits,
          hqk_div, hd_kept_pos⟩,
         ⟨hDstock_eq, hdiff_p17, hp17_iff, hp17_rej⟩,
         ⟨hdiff_p19, hp19_stock_iff⟩,
         ⟨hdiff_17_19, hp19_lt_p17, hp17_lt_p19⟩,
         hp19_bitrate_rev⟩

-- =========================================================================
-- SECTION 4B (T25g): Closed-Form Solution to Open Problem `P18` —
--                    Joint `V ↔ O` Centered Range Homogenization (`G_stock^eco`)
-- =========================================================================

/-- Shared 256-col `W_O` superblock MSE under sink gauge `s_S > 0`:
    `c_q * (max(s_S * M_S, M_R))^2 * (Σ_R + H_S / s_S^2)`. -/
def voSuperblockMSE (c_q M_S M_R Sig_R H_S s_S : F) : F :=
  c_q *ᶠ ((fmax (s_S *ᶠ M_S) M_R) *ᶠ (fmax (s_S *ᶠ M_S) M_R)) *ᶠ
    (Sig_R +ᶠ H_S /ᶠ (s_S *ᶠ s_S))

/-- Optimal `P18` range-homogenizing sink gauge `s_S* = M_R / M_S`. -/
def optVOSinkScale (M_S M_R : F) : F := M_R /ᶠ M_S

/-- **T25g — Closed-Form Solution to Open Problem `P18` (`G_stock^eco`, `0` Axioms).** -/
theorem theorem25g_p18_centered_vo_range_homogenization
    (w_o w_v c_v c_q M_S M_R Sig_R H_S s_S : F)
    (hs_pos : Z0 <ᶠ s_S)
    (hcq_pos : Z0 <ᶠ c_q)
    (hMS_pos : Z0 <ᶠ M_S) (hMR_pos : Z0 <ᶠ M_R)
    (hSig_pos : Z0 <ᶠ Sig_R) (hHS_nn : Z0 ≤ᶠ H_S) :
    let s_star := optVOSinkScale M_S M_R
    -- (1) Exact bilinear `V ↔ O` output invariance & row-wise `W_V` (`Q4_K/Q8_0`) noise invariance
    ((s_S *ᶠ w_o) *ᶠ (w_v /ᶠ s_S) = w_o *ᶠ w_v ∧
     ((s_S *ᶠ w_o) *ᶠ (s_S *ᶠ w_o)) *ᶠ (c_v *ᶠ ((w_v /ᶠ s_S) *ᶠ (w_v /ᶠ s_S))) =
       c_v *ᶠ ((w_o *ᶠ w_v) *ᶠ (w_o *ᶠ w_v))) ∧
    -- (2) Unique global optimality of `s_S* = M_R / M_S` on `voSuperblockMSE` over ALL `s_S > 0`
    (Z0 <ᶠ s_star ∧
     voSuperblockMSE c_q M_S M_R Sig_R H_S s_star =
       c_q *ᶠ (M_R *ᶠ M_R) *ᶠ Sig_R +ᶠ c_q *ᶠ (M_S *ᶠ M_S) *ᶠ H_S ∧
     voSuperblockMSE c_q M_S M_R Sig_R H_S s_star ≤ᶠ
       voSuperblockMSE c_q M_S M_R Sig_R H_S s_S ∧
     (s_star <ᶠ s_S →
       voSuperblockMSE c_q M_S M_R Sig_R H_S s_S -ᶠ
         voSuperblockMSE c_q M_S M_R Sig_R H_S s_star =
         c_q *ᶠ ((s_S *ᶠ M_S) *ᶠ (s_S *ᶠ M_S) -ᶠ M_R *ᶠ M_R) *ᶠ Sig_R ∧
       voSuperblockMSE c_q M_S M_R Sig_R H_S s_star <ᶠ
         voSuperblockMSE c_q M_S M_R Sig_R H_S s_S) ∧
     (s_S <ᶠ s_star → Z0 <ᶠ H_S →
       voSuperblockMSE c_q M_S M_R Sig_R H_S s_star <ᶠ
         voSuperblockMSE c_q M_S M_R Sig_R H_S s_S)) := by
  intro s_star
  have hs_ne : s_S ≠ Z0 := (ne_of_lt hs_pos).symm
  have hMS_ne : M_S ≠ Z0 := (ne_of_lt hMS_pos).symm
  have hs_star_pos : Z0 <ᶠ s_star := div_pos hMR_pos hMS_pos
  have hs_star_ne : s_star ≠ Z0 := (ne_of_lt hs_star_pos).symm
  -- (1) Bilinear output & row-wise `W_V` quantization invariance
  have hbilin : (s_S *ᶠ w_o) *ᶠ (w_v /ᶠ s_S) = w_o *ᶠ w_v := by
    calc (s_S *ᶠ w_o) *ᶠ (w_v /ᶠ s_S)
        = w_o *ᶠ (s_S *ᶠ (w_v /ᶠ s_S)) := by
          rw [OrderedField.mul_comm s_S w_o, OrderedField.mul_assoc]
      _ = w_o *ᶠ w_v := by rw [mul_div_cancel hs_ne]
  have hwv_inv :
      ((s_S *ᶠ w_o) *ᶠ (s_S *ᶠ w_o)) *ᶠ (c_v *ᶠ ((w_v /ᶠ s_S) *ᶠ (w_v /ᶠ s_S))) =
        c_v *ᶠ ((w_o *ᶠ w_v) *ᶠ (w_o *ᶠ w_v)) := by
    calc ((s_S *ᶠ w_o) *ᶠ (s_S *ᶠ w_o)) *ᶠ (c_v *ᶠ ((w_v /ᶠ s_S) *ᶠ (w_v /ᶠ s_S)))
        = c_v *ᶠ (((s_S *ᶠ w_o) *ᶠ (s_S *ᶠ w_o)) *ᶠ ((w_v /ᶠ s_S) *ᶠ (w_v /ᶠ s_S))) :=
          mul_left_comm _ c_v _
      _ = c_v *ᶠ (((s_S *ᶠ w_o) *ᶠ (w_v /ᶠ s_S)) *ᶠ ((s_S *ᶠ w_o) *ᶠ (w_v /ᶠ s_S))) := by
          congr 1
          rw [OrderedField.mul_assoc (s_S *ᶠ w_o) (s_S *ᶠ w_o),
              mul_left_comm (s_S *ᶠ w_o) (w_v /ᶠ s_S) (w_v /ᶠ s_S),
              ← OrderedField.mul_assoc (s_S *ᶠ w_o) (w_v /ᶠ s_S)]
      _ = c_v *ᶠ ((w_o *ᶠ w_v) *ᶠ (w_o *ᶠ w_v)) := by rw [hbilin]
  -- (2) `voSuperblockMSE` evaluation at `s_star = M_R / M_S`
  have hs_star_MS : s_star *ᶠ M_S = M_R := div_mul_cancel hMS_ne
  have hfmax_self : ∀ u : F, fmax u u = u := by
    intro u; unfold fmax; exact ite_neg (lt_irrefl u) u u
  have hMR2_div_sstar2 : (M_R *ᶠ M_R) *ᶠ (H_S /ᶠ (s_star *ᶠ s_star)) = (M_S *ᶠ M_S) *ᶠ H_S := by
    have hs2_ne : s_star *ᶠ s_star ≠ Z0 := mul_ne_zero hs_star_ne hs_star_ne
    apply mul_right_cancel hs2_ne
    rw [OrderedField.mul_assoc (M_R *ᶠ M_R) (H_S /ᶠ (s_star *ᶠ s_star)) (s_star *ᶠ s_star),
        div_mul_cancel hs2_ne]
    have hMR2 : M_R *ᶠ M_R = (M_S *ᶠ M_S) *ᶠ (s_star *ᶠ s_star) := by
      rw [← hs_star_MS, OrderedField.mul_assoc s_star M_S,
          mul_left_comm M_S s_star M_S, ← OrderedField.mul_assoc s_star s_star,
          OrderedField.mul_comm (s_star *ᶠ s_star) (M_S *ᶠ M_S)]
    rw [hMR2, mul_right_comm (M_S *ᶠ M_S) (s_star *ᶠ s_star) H_S]
  have hval_star :
      voSuperblockMSE c_q M_S M_R Sig_R H_S s_star =
        c_q *ᶠ (M_R *ᶠ M_R) *ᶠ Sig_R +ᶠ c_q *ᶠ (M_S *ᶠ M_S) *ᶠ H_S := by
    unfold voSuperblockMSE
    rw [hs_star_MS, hfmax_self M_R, OrderedField.left_distrib,
        OrderedField.mul_assoc c_q (M_R *ᶠ M_R) (H_S /ᶠ (s_star *ᶠ s_star)),
        hMR2_div_sstar2, ← OrderedField.mul_assoc c_q (M_S *ᶠ M_S) H_S]
  -- Upper branch `s_star ≤ s_S` (`M_R ≤ s_S * M_S`)
  have hupper_val : s_star ≤ᶠ s_S →
      voSuperblockMSE c_q M_S M_R Sig_R H_S s_S =
        c_q *ᶠ ((s_S *ᶠ M_S) *ᶠ (s_S *ᶠ M_S)) *ᶠ Sig_R +ᶠ c_q *ᶠ (M_S *ᶠ M_S) *ᶠ H_S := by
    intro hge
    have hMR_le : M_R ≤ᶠ s_S *ᶠ M_S := by
      rw [← hs_star_MS]; exact mul_le_mul_of_nonneg_right hge (le_of_lt hMS_pos)
    have hfmax_hi : fmax (s_S *ᶠ M_S) M_R = s_S *ᶠ M_S := by
      unfold fmax; exact ite_neg (not_lt_of_ge hMR_le) M_R (s_S *ᶠ M_S)
    have hcancel_s : ((s_S *ᶠ M_S) *ᶠ (s_S *ᶠ M_S)) *ᶠ (H_S /ᶠ (s_S *ᶠ s_S)) =
        (M_S *ᶠ M_S) *ᶠ H_S := by
      have hs2_ne : s_S *ᶠ s_S ≠ Z0 := mul_ne_zero hs_ne hs_ne
      have hsq : (s_S *ᶠ M_S) *ᶠ (s_S *ᶠ M_S) = (M_S *ᶠ M_S) *ᶠ (s_S *ᶠ s_S) := by
        rw [OrderedField.mul_assoc s_S M_S, mul_left_comm M_S s_S M_S,
            ← OrderedField.mul_assoc s_S s_S, OrderedField.mul_comm (s_S *ᶠ s_S)]
      rw [hsq, OrderedField.mul_assoc (M_S *ᶠ M_S), mul_div_cancel hs2_ne]
    unfold voSuperblockMSE
    rw [hfmax_hi, OrderedField.left_distrib,
        OrderedField.mul_assoc c_q ((s_S *ᶠ M_S) *ᶠ (s_S *ᶠ M_S)) (H_S /ᶠ (s_S *ᶠ s_S)),
        hcancel_s, ← OrderedField.mul_assoc c_q (M_S *ᶠ M_S) H_S]
  -- Lower branch `s_S < s_star` (`s_S * M_S < M_R`)
  have hlower_val : s_S <ᶠ s_star →
      voSuperblockMSE c_q M_S M_R Sig_R H_S s_S =
        c_q *ᶠ (M_R *ᶠ M_R) *ᶠ Sig_R +ᶠ
          c_q *ᶠ (M_R *ᶠ M_R) *ᶠ (H_S /ᶠ (s_S *ᶠ s_S)) := by
    intro hlt
    have hMS_lt : s_S *ᶠ M_S <ᶠ M_R := by
      rw [← hs_star_MS]; exact mul_lt_mul_of_pos_right hlt hMS_pos
    have hfmax_lo : fmax (s_S *ᶠ M_S) M_R = M_R := by
      unfold fmax; exact ite_pos hMS_lt M_R (s_S *ᶠ M_S)
    unfold voSuperblockMSE
    rw [hfmax_lo, OrderedField.left_distrib]
  have hgt_branch : s_star <ᶠ s_S →
      voSuperblockMSE c_q M_S M_R Sig_R H_S s_S -ᶠ
        voSuperblockMSE c_q M_S M_R Sig_R H_S s_star =
        c_q *ᶠ ((s_S *ᶠ M_S) *ᶠ (s_S *ᶠ M_S) -ᶠ M_R *ᶠ M_R) *ᶠ Sig_R ∧
      voSuperblockMSE c_q M_S M_R Sig_R H_S s_star <ᶠ
        voSuperblockMSE c_q M_S M_R Sig_R H_S s_S := by
    intro hgt
    have hdiff :
        voSuperblockMSE c_q M_S M_R Sig_R H_S s_S -ᶠ
          voSuperblockMSE c_q M_S M_R Sig_R H_S s_star =
          c_q *ᶠ ((s_S *ᶠ M_S) *ᶠ (s_S *ᶠ M_S) -ᶠ M_R *ᶠ M_R) *ᶠ Sig_R := by
      rw [hupper_val (le_of_lt hgt), hval_star, add_sub_add_comm, sub_self, add_zero,
          ← right_distrib_sub, ← left_distrib_sub]
    have hMR_lt : M_R <ᶠ s_S *ᶠ M_S := by
      rw [← hs_star_MS]; exact mul_lt_mul_of_pos_right hgt hMS_pos
    have hsq_pos : Z0 <ᶠ (s_S *ᶠ M_S) *ᶠ (s_S *ᶠ M_S) -ᶠ M_R *ᶠ M_R :=
      sub_pos_of_lt (sq_lt_sq_of_nonneg (le_of_lt hMR_pos) hMR_lt)
    refine ⟨hdiff, lt_of_sub_pos ?_⟩
    rw [hdiff]
    exact OrderedField.mul_pos _ _ (OrderedField.mul_pos _ _ hcq_pos hsq_pos) hSig_pos
  have hlt_branch : s_S <ᶠ s_star →
      Z0 ≤ᶠ voSuperblockMSE c_q M_S M_R Sig_R H_S s_S -ᶠ
        voSuperblockMSE c_q M_S M_R Sig_R H_S s_star ∧
      (Z0 <ᶠ H_S →
        voSuperblockMSE c_q M_S M_R Sig_R H_S s_star <ᶠ
          voSuperblockMSE c_q M_S M_R Sig_R H_S s_S) := by
    intro hlt
    have hs2_lt : s_S *ᶠ s_S <ᶠ s_star *ᶠ s_star := sq_lt_sq_of_nonneg (le_of_lt hs_pos) hlt
    have hs2_pos : Z0 <ᶠ s_S *ᶠ s_S := OrderedField.mul_pos _ _ hs_pos hs_pos
    have hss2_pos : Z0 <ᶠ s_star *ᶠ s_star := OrderedField.mul_pos _ _ hs_star_pos hs_star_pos
    have hinv_diff_pos : Z0 <ᶠ OrderedField.inv (s_S *ᶠ s_S) -ᶠ OrderedField.inv (s_star *ᶠ s_star) := by
      have hprod_pos : Z0 <ᶠ (s_S *ᶠ s_S) *ᶠ (s_star *ᶠ s_star) :=
        OrderedField.mul_pos _ _ hs2_pos hss2_pos
      apply (mul_pos_iff_pos_of_pos_left hprod_pos).mp
      rw [left_distrib_sub]
      have hc1 : ((s_S *ᶠ s_S) *ᶠ (s_star *ᶠ s_star)) *ᶠ OrderedField.inv (s_S *ᶠ s_S) =
          s_star *ᶠ s_star := by
        rw [OrderedField.mul_comm (s_S *ᶠ s_S), OrderedField.mul_assoc,
            OrderedField.mul_inv_cancel _ (ne_of_lt hs2_pos).symm, mul_one]
      have hc2 : ((s_S *ᶠ s_S) *ᶠ (s_star *ᶠ s_star)) *ᶠ OrderedField.inv (s_star *ᶠ s_star) =
          s_S *ᶠ s_S := by
        rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel _ (ne_of_lt hss2_pos).symm, mul_one]
      rw [hc1, hc2]
      exact sub_pos_of_lt hs2_lt
    have hdiff_lo :
        voSuperblockMSE c_q M_S M_R Sig_R H_S s_S -ᶠ
          voSuperblockMSE c_q M_S M_R Sig_R H_S s_star =
        (c_q *ᶠ (M_R *ᶠ M_R)) *ᶠ (H_S *ᶠ
          (OrderedField.inv (s_S *ᶠ s_S) -ᶠ OrderedField.inv (s_star *ᶠ s_star))) := by
      rw [hlower_val hlt, hval_star,
          OrderedField.mul_assoc c_q (M_S *ᶠ M_S) H_S,
          ← hMR2_div_sstar2,
          ← OrderedField.mul_assoc c_q (M_R *ᶠ M_R) (H_S /ᶠ (s_star *ᶠ s_star)),
          add_sub_add_comm, sub_self, OrderedField.zero_add, ← left_distrib_sub]
      unfold fdiv
      rw [← left_distrib_sub]
    have hcqMR2_pos : Z0 <ᶠ c_q *ᶠ (M_R *ᶠ M_R) :=
      OrderedField.mul_pos _ _ hcq_pos (OrderedField.mul_pos _ _ hMR_pos hMR_pos)
    refine ⟨?_, ?_⟩
    · rw [hdiff_lo]
      exact OrderedField.mul_nonneg _ _ (le_of_lt hcqMR2_pos)
        (OrderedField.mul_nonneg _ _ hHS_nn (le_of_lt hinv_diff_pos))
    · intro hHS_pos
      apply lt_of_sub_pos
      rw [hdiff_lo]
      exact OrderedField.mul_pos _ _ hcqMR2_pos
        (OrderedField.mul_pos _ _ hHS_pos hinv_diff_pos)
  have hglobal_le :
      voSuperblockMSE c_q M_S M_R Sig_R H_S s_star ≤ᶠ
        voSuperblockMSE c_q M_S M_R Sig_R H_S s_S := by
    by_cases hlt : s_S <ᶠ s_star
    · exact le_of_sub_nonneg (hlt_branch hlt).1
    · have hge : s_star ≤ᶠ s_S := le_of_not_lt hlt
      by_cases hgt : s_star <ᶠ s_S
      · exact le_of_lt (hgt_branch hgt).2
      · have heq : s_star = s_S := OrderedField.le_antisymm _ _ hge (le_of_not_lt hgt)
        rw [heq]; exact OrderedField.le_refl _
  exact ⟨⟨hbilin, hwv_inv⟩,
         ⟨hs_star_pos, hval_star, hglobal_le, hgt_branch, fun hlt hHS => (hlt_branch hlt).2 hHS⟩⟩

end FieldBasics

-- =========================================================================
-- SECTION 5 (T25e): Constructive Rational `OrderedField` (`QField`, 0 `Classical.choice`)
--                   & Direct Non-Vacuity Instantiations of `T25a–T25d`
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

private theorem decide_congr_bool {P Q : Prop} [dp : Decidable P] [dq : Decidable Q] (h : P ↔ Q) :
    @decide P dp = @decide Q dq := by
  cases dp with
  | isFalse hnp =>
    cases dq with
    | isFalse _ => rfl
    | isTrue hq => exact False.elim (hnp (h.mpr hq))
  | isTrue hp =>
    cases dq with
    | isFalse hnq => exact False.elim (hnq (h.mp hp))
    | isTrue _ => rfl

private theorem decide_true_iff_prop (P : Prop) [dp : Decidable P] : P ↔ @decide P dp = true := by
  cases dp with
  | isFalse hnp => exact ⟨fun hp => False.elim (hnp hp), fun h => Bool.noConfusion h⟩
  | isTrue hp => exact ⟨fun _ => rfl, fun _ => hp⟩

namespace QField
def mk (n d : Int) (hd : 0 < d) : QField := Quotient.mk qSetoid ⟨n, d, hd⟩
def addRaw (a b : QRaw) : QRaw :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩
def negRaw (a : QRaw) : QRaw := ⟨-a.num, a.den, a.den_pos⟩
def mulRaw (a b : QRaw) : QRaw :=
  ⟨a.num * b.num, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩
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
      calc (a₁.num * b₁.den) * (a₂.den * b₂.den)
          = (a₁.num * a₂.den) * (b₁.den * b₂.den) := int_mul_4 _ _ _ _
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
    calc (a₁.num * b₁.num) * (a₂.den * b₂.den)
        = (a₁.num * a₂.den) * (b₁.num * b₂.den) := int_mul_4 _ _ _ _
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

private theorem qLe_congr_raw {a₁ b₁ a₂ b₂ : QRaw} (ha : qEquiv a₁ a₂) (hb : qEquiv b₁ b₂) :
    (a₁.num * b₁.den ≤ b₁.num * a₁.den) ↔ (a₂.num * b₂.den ≤ b₂.num * a₂.den) := by
  unfold qEquiv at ha hb
  have hd1 := a₁.den_pos; have hd2 := b₁.den_pos; have hd3 := a₂.den_pos; have hd4 := b₂.den_pos
  have hp1 : 0 < a₂.den * b₂.den := Int.mul_pos hd3 hd4
  have hp2 : 0 < a₁.den * b₁.den := Int.mul_pos hd1 hd2
  have heqL : (a₁.num * b₁.den) * (a₂.den * b₂.den) = (a₂.num * b₂.den) * (a₁.den * b₁.den) := by
    calc (a₁.num * b₁.den) * (a₂.den * b₂.den)
        = (a₁.num * a₂.den) * (b₁.den * b₂.den) := int_mul_4 _ _ _ _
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
    rw [← heqL, ← heqR] at hm; exact Int.le_of_mul_le_mul_right hm hp1

def qLe : QField → QField → Prop :=
  Quotient.lift₂ (fun a b => a.num * b.den ≤ b.num * a.den)
    (fun _ _ _ _ ha hb => propext (qLe_congr_raw ha hb))

def qLeBool : QField → QField → Bool :=
  Quotient.lift₂ (fun a b => decide (a.num * b.den ≤ b.num * a.den))
    (fun _ _ _ _ ha hb => decide_congr_bool (qLe_congr_raw ha hb))

private theorem qLe_iff_qLeBool (x y : QField) : qLe x y ↔ qLeBool x y = true :=
  Quotient.inductionOn₂ x y (fun a b => decide_true_iff_prop (a.num * b.den ≤ b.num * a.den))

def qDecLe (x y : QField) : Decidable (qLe x y) :=
  match h : qLeBool x y with
  | true => isTrue ((qLe_iff_qLeBool x y).mpr h)
  | false => isFalse (fun hle => Bool.noConfusion (((qLe_iff_qLeBool x y).mp hle).symm.trans h))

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
  decLe := qDecLe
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

theorem theorem25e_qfield_nonvacuity :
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

/-- Direct `QField` instantiation of `T25a` (`0 Classical.choice`). -/
theorem witness25a_qfield :
    let w : Fin 2 → QField := fun _ => qmk 1 1
    let d_lat : Fin 2 → QField := fun l => if l.val = 0 then qmk 50 1000 else qmk 40 1000
    let d_alloc : Fin 2 → QField := fun l => if l.val = 0 then qmk 8 1000 else qmk 4 1000
    let d_gauge : Fin 2 → QField := fun _ => qmk 2 1000
    let c_vec : Fin 2 → QField := fun _ => qmk 38 1000
    let s_vec : Fin 2 → QField := fun _ => qmk 62 1000
    -- `E23` 4-bit suboptimal `η = 28/100` vs `η* = 62/100` -> per-layer shrinkage excess `1444/125000`
    let eta_vec : Fin 2 → QField := fun _ => qmk 28 100
    let d_sink : Fin 2 → QField := fun l => if l.val = 0 then qmk 5 1000 else Z0
    let d_tail : Fin 2 → QField := fun l => if l.val = 0 then qmk 4 1000 else Z0
    let r_vec : Fin 2 → QField := fun _ => qmk 1 1
    -- (1) Exact `D_wall = 90/1000`, `H_stock > 40/1000`, and `D_curr = D_wall + H_stock`
    stockLatticeWall w d_lat = qmk 90 1000 ∧
    qmk 40 1000 <ᶠ stockReducibleHeadroom w d_alloc d_gauge c_vec s_vec eta_vec d_sink d_tail ∧
    frontierTotalLoss w d_lat d_alloc d_gauge c_vec s_vec eta_vec d_sink d_tail =
      stockLatticeWall w d_lat +ᶠ
        stockReducibleHeadroom w d_alloc d_gauge c_vec s_vec eta_vec d_sink d_tail ∧
    -- (2) Mandatory codec-crossing when target `eps = 60/1000 ≥ H_stock`: any `D_beyond` with
    --     `60/1000 < D_curr - D_beyond` strictly pierces `D_beyond < D_wall`
    (∀ D_beyond : QField,
       qmk 60 1000 <ᶠ
         frontierTotalLoss w d_lat d_alloc d_gauge c_vec s_vec eta_vec d_sink d_tail -ᶠ D_beyond →
       D_beyond <ᶠ stockLatticeWall w d_lat) ∧
    -- (3) Exact Zador `n`-D lattice hierarchy (`G_∞ = 5855/100000 < G_24 = 6577/100000 < G_8 = 7168/100000 < G_1 = 1/12`)
    --     and universal E8-to-Shannon fixed-rate ceiling `(7168 - 5855)/7168 = 1313/7168 < 1` (`18.32%` max!)
    zadorLatticeFloor w r_vec (qmk 5855 100000) <ᶠ zadorLatticeFloor w r_vec (qmk 6577 100000) ∧
    zadorLatticeFloor w r_vec (qmk 6577 100000) <ᶠ zadorLatticeFloor w r_vec (qmk 7168 100000) ∧
    zadorLatticeFloor w r_vec (qmk 7168 100000) <ᶠ zadorLatticeFloor w r_vec (qmk 1 12) ∧
    (zadorLatticeFloor w r_vec (qmk 7168 100000) -ᶠ zadorLatticeFloor w r_vec (qmk 5855 100000)) /ᶠ
      zadorLatticeFloor w r_vec (qmk 7168 100000) = qmk 1313 7168 ∧
    qmk 1313 7168 <ᶠ (O1 : QField) := by
  intro w d_lat d_alloc d_gauge c_vec s_vec eta_vec d_sink d_tail r_vec
  have hw : ∀ l : Fin 2, (Z0 : QField) <ᶠ w l := fun _ => q_lt (by decide)
  have halloc : ∀ l : Fin 2, (Z0 : QField) ≤ᶠ d_alloc l := by
    intro l; dsimp [d_alloc]; by_cases h0 : l.val = 0
    · rw [ite_pos h0]; exact q_le (by decide)
    · rw [ite_neg h0]; exact q_le (by decide)
  have hgauge : ∀ l : Fin 2, (Z0 : QField) ≤ᶠ d_gauge l := fun _ => q_le (by decide)
  have hc : ∀ l : Fin 2, (Z0 : QField) <ᶠ c_vec l := fun _ => q_lt (by decide)
  have hs : ∀ l : Fin 2, (Z0 : QField) <ᶠ s_vec l := fun _ => q_lt (by decide)
  have hsink : ∀ l : Fin 2, (Z0 : QField) ≤ᶠ d_sink l := by
    intro l; dsimp [d_sink]; by_cases h0 : l.val = 0
    · rw [ite_pos h0]; exact q_le (by decide)
    · rw [ite_neg h0]; exact q_le (by decide)
  have htail : ∀ l : Fin 2, (Z0 : QField) ≤ᶠ d_tail l := by
    intro l; dsimp [d_tail]; by_cases h0 : l.val = 0
    · rw [ite_pos h0]; exact q_le (by decide)
    · rw [ite_neg h0]; exact q_le (by decide)
  have hr_nn : ∀ l : Fin 2, (Z0 : QField) ≤ᶠ r_vec l := fun _ => q_le (by decide)
  have h := theorem25a_five_channel_frontier_headroom_and_lattice_wall
    w d_lat d_alloc d_gauge c_vec s_vec eta_vec d_sink d_tail
    hw halloc hgauge hc hs hsink htail
    (qmk 1 1) (qmk 8 1000) (qmk 3 1000) (qmk 60 1000)
    (q_le (by decide)) (q_le (by decide))
    r_vec hr_nn ⟨0, by decide⟩ (q_lt (by decide))
    (qmk 5855 100000) (qmk 6577 100000) (qmk 7168 100000) (qmk 1 12)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have hz_rel :
      (zadorLatticeFloor w r_vec (qmk 7168 100000) -ᶠ zadorLatticeFloor w r_vec (qmk 5855 100000)) /ᶠ
        zadorLatticeFloor w r_vec (qmk 7168 100000) = qmk 1313 7168 := by
    rw [h.2.2.2.2.2.2.1]; exact q_eq (by decide)
  exact ⟨q_eq (by decide), q_lt (by decide), h.2.1.1,
         h.2.2.1.2 (q_le (by decide)),
         h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, hz_rel, q_lt (by decide)⟩

/-- Direct `QField` instantiation of `T25b` (Curing Law #26 Waterbed, `0 Classical.choice`). -/
theorem witness25b_qfield :
    -- Concrete 2-domain layer (`θ_1 = 0` FineWeb, `θ_2 = 10` Harmony Math, `h_1 = 2, h_2 = 1`):
    -- (A) Feasible orthogonal-gain regime (`R_1 = 6, R_2 = 6` -> `dt = 10 < 12 = R_1 + R_2`):
    --     - Minimax weight `λ_mm = 12 / (12 + 6) = 2/3` yields `x_mm = 5` and strict win on BOTH domains!
    --     - Critical FineWeb rejection threshold `λ_crit = 12 / (12 + 4) = 3/4`:
    --       over-concentrated Softcap-Fisher `λ_sf = 9/10 > 3/4` strictly regresses Domain 1 (`E23 L0..L5`)!
    minimaxLambda (qmk 2 1) (qmk 6 1) (qmk 1 1) (qmk 6 1) = qmk 2 3 ∧
    optMixedX (qmk 2 1) (Z0 : QField) (qmk 1 1) (qmk 10 1)
      (minimaxLambda (qmk 2 1) (qmk 6 1) (qmk 1 1) (qmk 6 1)) = qmk 5 1 ∧
    domQuadLoss (qmk 1 1) (qmk 2 1) (Z0 : QField)
      (optMixedX (qmk 2 1) (Z0 : QField) (qmk 1 1) (qmk 10 1)
        (minimaxLambda (qmk 2 1) (qmk 6 1) (qmk 1 1) (qmk 6 1))) <ᶠ
      domBaseLoss (qmk 1 1) (qmk 2 1) (qmk 6 1) ∧
    domQuadLoss (qmk 1 1) (qmk 1 1) (qmk 10 1)
      (optMixedX (qmk 2 1) (Z0 : QField) (qmk 1 1) (qmk 10 1)
        (minimaxLambda (qmk 2 1) (qmk 6 1) (qmk 1 1) (qmk 6 1))) <ᶠ
      domBaseLoss (qmk 1 1) (qmk 1 1) (qmk 6 1) ∧
    critLambda1 (qmk 2 1) (qmk 6 1) (qmk 1 1) (qmk 10 1) = qmk 3 4 ∧
    domBaseLoss (qmk 1 1) (qmk 2 1) (qmk 6 1) <ᶠ
      domQuadLoss (qmk 1 1) (qmk 2 1) (Z0 : QField)
        (optMixedX (qmk 2 1) (Z0 : QField) (qmk 1 1) (qmk 10 1) (qmk 9 10)) ∧
    -- (B) Zero-sum Pareto waterbed regime (`R_1 = 4, R_2 = 6` -> `R_1 + R_2 = 10 = dt`):
    --     simultaneous strict improvement is IMPOSSIBLE (`¬ ∃ x, L_1(x) < L_1^base ∧ L_2(x) < L_2^base`)!
    ¬ (∃ x : QField,
         domQuadLoss (qmk 1 1) (qmk 2 1) (Z0 : QField) x <ᶠ domBaseLoss (qmk 1 1) (qmk 2 1) (qmk 4 1) ∧
         domQuadLoss (qmk 1 1) (qmk 1 1) (qmk 10 1) x <ᶠ domBaseLoss (qmk 1 1) (qmk 1 1) (qmk 6 1)) := by
  have h_feas := theorem25b_minimax_multidomain_curvature_vs_waterbed
    (qmk 1 1) (qmk 2 1) (Z0 : QField) (qmk 6 1)
    (qmk 1 1) (qmk 1 1) (qmk 10 1) (qmk 6 1)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have h_wb := theorem25b_minimax_multidomain_curvature_vs_waterbed
    (qmk 1 1) (qmk 2 1) (Z0 : QField) (qmk 4 1)
    (qmk 1 1) (qmk 1 1) (qmk 10 1) (qmk 6 1)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have hwins := h_feas.2.1.2.2.2.2.2.2 (q_lt (by decide))
  have hsf_reg :
      domBaseLoss (qmk 1 1) (qmk 2 1) (qmk 6 1) <ᶠ
        domQuadLoss (qmk 1 1) (qmk 2 1) (Z0 : QField)
          (optMixedX (qmk 2 1) (Z0 : QField) (qmk 1 1) (qmk 10 1) (qmk 9 10)) :=
    (h_feas.2.2.1 (q_lt (by decide)) (qmk 9 10) (q_le (by decide)) (q_le (by decide))).mpr
      (q_lt (by decide))
  have hno_sim :
      ¬ (∃ x : QField,
           domQuadLoss (qmk 1 1) (qmk 2 1) (Z0 : QField) x <ᶠ domBaseLoss (qmk 1 1) (qmk 2 1) (qmk 4 1) ∧
           domQuadLoss (qmk 1 1) (qmk 1 1) (qmk 10 1) x <ᶠ domBaseLoss (qmk 1 1) (qmk 1 1) (qmk 6 1)) := by
    intro hex
    have hlt := h_wb.2.1.2.2.2.2.2.1.mp hex
    exact not_le_of_lt hlt (q_le (by decide))
  exact ⟨q_eq (by decide), q_eq (by decide), hwins.1, hwins.2,
         q_eq (by decide), hsf_reg, hno_sim⟩

/-- Direct `QField` instantiation of `T25c` (`Nagi-Sim` Rank-Preservation & `$1.50` Canary Gate, `0 Classical.choice`). -/
theorem witness25c_qfield :
    let g2 : Fin 2 → QField := fun _ => qmk 1 1
    -- Case 1 (Macro-separable win: `S_A = 140/1000 < S_B = 214/1000`, `eps_surr = 25/1000`):
    -- Margin `74/1000 > 2 * 25/1000 = 50/1000` -> certified true rank preservation `L_A < L_B`!
    let qA_far : Fin 2 → QField := fun l => if l.val = 0 then qmk 70 1000 else qmk 70 1000
    let qB_inc : Fin 2 → QField := fun l => if l.val = 0 then qmk 114 1000 else qmk 100 1000
    -- Case 2 (Near-frontier candidate: `S_A' = 190/1000 < S_B = 214/1000`, margin `24/1000 < 50/1000`):
    -- Tier-1 (`2*eps_1 = 50/1000`) has an explicit valid inversion `L_B_adv < L_A'_adv`,
    -- whereas `$1.50` Tier-2 Canary (`eps_2 = 8/1000`, `2*eps_2 = 16/1000 < 24/1000`) certifies `L_A' < L_B`!
    let qA_near : Fin 2 → QField := fun l => if l.val = 0 then qmk 95 1000 else qmk 95 1000
    -- (1) Far candidate certified by zero-GPU Tier-1 (`0` GPU dollars!)
    (∀ eiA etA ehA eiB etB ehB : QField,
       isValidResidual (qmk 10 1000) (qmk 10 1000) (qmk 5 1000) eiA etA ehA →
       isValidResidual (qmk 10 1000) (qmk 10 1000) (qmk 5 1000) eiB etB ehB →
       deployedTrueLoss (tier1Surrogate g2 qA_far) eiA etA ehA <ᶠ
         deployedTrueLoss (tier1Surrogate g2 qB_inc) eiB etB ehB) ∧
    -- (2) Near-frontier inversion counterexample under zero-GPU Tier-1 (`S_A' < S_B` yet `L_B < L_A'`)
    (tier1Surrogate g2 qA_near <ᶠ tier1Surrogate g2 qB_inc ∧
     deployedTrueLoss (tier1Surrogate g2 qB_inc) (⁻ᶠ qmk 10 1000) (⁻ᶠ qmk 10 1000) (⁻ᶠ qmk 5 1000) <ᶠ
       deployedTrueLoss (tier1Surrogate g2 qA_near) (qmk 10 1000) (qmk 10 1000) (qmk 5 1000)) ∧
    -- (3) `$1.50` Tier-2 Canary shrinks `2*eps` (`16/1000 < 24/1000 ≤ 50/1000`) & unlocks certification!
    (ftwo *ᶠ (qmk 6 1000 +ᶠ qmk 2 1000) <ᶠ
       ftwo *ᶠ surrEnvelope (qmk 10 1000) (qmk 10 1000) (qmk 5 1000) ∧
     ∀ L_A L_B : QField,
       fabs (L_A -ᶠ tier1Surrogate g2 qA_near) ≤ᶠ (qmk 6 1000 +ᶠ qmk 2 1000) →
       fabs (L_B -ᶠ tier1Surrogate g2 qB_inc) ≤ᶠ (qmk 6 1000 +ᶠ qmk 2 1000) →
       L_A <ᶠ L_B) := by
  intro g2 qA_far qB_inc qA_near
  have h_far := theorem25c_nagi_sim_rank_preservation_and_canary_gate
    g2 qA_far qB_inc
    (qmk 10 1000) (qmk 10 1000) (qmk 5 1000)
    (q_le (by decide)) (q_le (by decide)) (q_le (by decide))
    (qmk 120 1000) (qmk 94 1000) (qmk 15 1000) (qmk 6 1000) (qmk 2 1000)
    (q_lt (by decide)) (q_lt (by decide)) (q_le (by decide))
  have h_near := theorem25c_nagi_sim_rank_preservation_and_canary_gate
    g2 qA_near qB_inc
    (qmk 10 1000) (qmk 10 1000) (qmk 5 1000)
    (q_le (by decide)) (q_le (by decide)) (q_le (by decide))
    (qmk 180 1000) (qmk 34 1000) (qmk 15 1000) (qmk 6 1000) (qmk 2 1000)
    (q_lt (by decide)) (q_lt (by decide)) (q_le (by decide))
  have hcert_far := h_far.2.1.2.2.mpr (q_lt (by decide))
  have hinv_near := h_near.2.1.2.1 (q_lt (by decide)) (q_lt (by decide))
  have hcan_near := h_near.2.2.2.2.2 (q_lt (by decide)) (q_le (by decide))
  exact ⟨hcert_far, ⟨hinv_near.2.2.1, hinv_near.2.2.2⟩, ⟨h_near.2.2.2.1, hcan_near.2⟩⟩

/-- Direct `QField` instantiation of `T25d` (`Law #30` vs `P17` vs `P19` at Equal Bytes, `0 Classical.choice`). -/
theorem witness25d_qfield :
    -- `Muse-Glimmer-1.5-30B` FFN geometry: `d_ff = 256 * 78 = 19,968`, `k = 6` (`1,536` cols pruned -> `18,432`),
    -- `b_0 = 238/100` bpw (`Nagi-VCQ 2.38 bpw`), `ϕ_S = 1/8` (`32/256` sink lane), `Δb_hi = 2` bits:
    -- (1) Exact equal-byte conservation (`p17AvgBitrate = 238/100`, `d_kept * b_kept = d_full * b_0`)
    --     & `b_kept = (78/72) * 2.38 = 13/12 * 2.38 = 1547/600 > 238/100` + `256`-divisibility!
    p17AvgBitrate (qmk 1 8) (qmk 238 100) (qmk 2 1) = qmk 238 100 ∧
    p19KeptBitrate (qmk 78 1) (qmk 6 1) (qmk 238 100) = qmk 1547 600 ∧
    qmk 238 100 <ᶠ p19KeptBitrate (qmk 78 1) (qmk 6 1) (qmk 238 100) ∧
    p19KeptWidth (qmk 256 1) (qmk 78 1) (qmk 6 1) *ᶠ
      p19KeptBitrate (qmk 78 1) (qmk 6 1) (qmk 238 100) =
      (qmk 256 1 *ᶠ qmk 78 1) *ᶠ qmk 238 100 ∧
    p19KeptWidth (qmk 256 1) (qmk 78 1) (qmk 6 1) /ᶠ qmk 256 1 = qmk 72 1 ∧
    -- (2) `E25 L04` tail-rejected FFN layer (`E_H = 100, G_vcq = 7, δ_req0 = 9` -> `D_stock = 100`):
    --     `P17` (`δ_req_hi = 1, ΔE_fund = 1` -> `D_P17 = 95 < 100`) rescues `-5.0%` net gain!
    lossStock2Bit (qmk 100 1) (qmk 7 1) (qmk 9 1) = qmk 100 1 ∧
    lossP17SinkLane (qmk 100 1) (qmk 7 1) (qmk 1 1) (qmk 1 1) = qmk 95 1 ∧
    lossP17SinkLane (qmk 100 1) (qmk 7 1) (qmk 1 1) (qmk 1 1) <ᶠ
      lossStock2Bit (qmk 100 1) (qmk 7 1) (qmk 9 1) ∧
    -- (3) Bidirectional `P19` vs `P17` crossover (`ΔQ_rate = 8, δ_req_kept = 2`):
    --     - Low conditional Schur tail (`L00`: `E_prune = 4`): `D_P19 = 91 < D_P17 = 95 < D_stock = 100` (`P19` wins!)
    --     - SwiGLU full-rank mid-layer (`Law #27`: `E_prune = 12`): `D_P17 = 95 < D_P19 = 99` (`P17` wins!)
    lossP19WidthRate (qmk 100 1) (qmk 7 1) (qmk 8 1) (qmk 2 1) (qmk 4 1) <ᶠ
      lossP17SinkLane (qmk 100 1) (qmk 7 1) (qmk 1 1) (qmk 1 1) ∧
    lossP17SinkLane (qmk 100 1) (qmk 7 1) (qmk 1 1) (qmk 1 1) <ᶠ
      lossP19WidthRate (qmk 100 1) (qmk 7 1) (qmk 8 1) (qmk 2 1) (qmk 12 1) ∧
    -- (4) Real `E24` Glimmer `prune_1024` 2-bit-win / 3-bit-reversal (`E_prune = 62/10000`,
    --     `dD_rate_2b = 109/10000 > 62/10000` [`0.152 * 0.072 = 0.010944`, net `-6.58%`],
    --     `dD_rate_3b = 44/10000 < 62/10000`):
    (qmk 720 10000 -ᶠ qmk 109 10000 +ᶠ qmk 62 10000) <ᶠ qmk 720 10000 ∧
    qmk 187 10000 <ᶠ (qmk 187 10000 -ᶠ qmk 44 10000 +ᶠ qmk 62 10000) := by
  have h_low := theorem25d_joint_rate_width_codec_v4_dominance
    (qmk 256 1) (qmk 78 1) (qmk 6 1) (qmk 238 100) (qmk 1 8) (qmk 2 1)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (qmk 100 1) (qmk 7 1) (qmk 9 1) (qmk 1 1) (qmk 1 1) (qmk 8 1) (qmk 2 1) (qmk 4 1)
  have h_high := theorem25d_joint_rate_width_codec_v4_dominance
    (qmk 256 1) (qmk 78 1) (qmk 6 1) (qmk 238 100) (qmk 1 8) (qmk 2 1)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (qmk 100 1) (qmk 7 1) (qmk 9 1) (qmk 1 1) (qmk 1 1) (qmk 8 1) (qmk 2 1) (qmk 12 1)
  have h_e24 := theorem25d_joint_rate_width_codec_v4_dominance
    (qmk 256 1) (qmk 78 1) (qmk 4 1) (qmk 220 100) (qmk 1 8) (qmk 2 1)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (qmk 720 10000) (qmk 50 10000) (qmk 60 10000) (qmk 5 10000) (qmk 5 10000)
    (qmk 109 10000) (qmk 10 10000) (qmk 62 10000)
  have hrej := h_low.2.1.2.2.2 (q_le (by decide))
  have hp17_win :
      lossP17SinkLane (qmk 100 1) (qmk 7 1) (qmk 1 1) (qmk 1 1) <ᶠ
        lossStock2Bit (qmk 100 1) (qmk 7 1) (qmk 9 1) := by
    rw [hrej.1]; exact hrej.2.mpr (q_lt (by decide))
  have hdiv72 : p19KeptWidth (qmk 256 1) (qmk 78 1) (qmk 6 1) /ᶠ qmk 256 1 = qmk 72 1 := by
    rw [h_low.1.2.2.2.2.2.2.1]; exact q_eq (by decide)
  have hrev23 := h_e24.2.2.2.2 (qmk 720 10000) (qmk 187 10000)
    (qmk 109 10000) (qmk 44 10000) (q_lt (by decide)) (q_lt (by decide))
  exact ⟨h_low.1.1, q_eq (by decide), h_low.1.2.2.1, h_low.1.2.2.2.2.2.1, hdiv72,
         hrej.1, q_eq (by decide), hp17_win,
         h_low.2.2.2.1.2.1.mpr (q_lt (by decide)),
         h_high.2.2.2.1.2.2.mpr (q_lt (by decide)),
         hrev23.1, hrev23.2⟩

/-- Direct `QField` instantiation of `T25g` (Open Problem `P18` Solution, `0 Classical.choice`). -/
theorem witness25g_qfield :
    -- `E25` 2-bit `W_O` superblock (`M_S = 2, M_R = 1` -> `s_S* = 1/2`, `Σ_R = 10, H_S = 1, c_q = 1`):
    -- `E25` uncentered `s_uncent = 4/3 ≈ 1.33` inflates MSE to `676/9 = 75.11`,
    -- `s = 1` gives `44`, `s = 1/4` gives `26`, while `P18` `s_S* = 1/2` achieves global min `14`!
    optVOSinkScale (qmk 2 1) (qmk 1 1) = qmk 1 2 ∧
    voSuperblockMSE (qmk 1 1) (qmk 2 1) (qmk 1 1) (qmk 10 1) (qmk 1 1)
      (optVOSinkScale (qmk 2 1) (qmk 1 1)) = qmk 14 1 ∧
    voSuperblockMSE (qmk 1 1) (qmk 2 1) (qmk 1 1) (qmk 10 1) (qmk 1 1) (qmk 4 3) = qmk 676 9 ∧
    voSuperblockMSE (qmk 1 1) (qmk 2 1) (qmk 1 1) (qmk 10 1) (qmk 1 1)
      (optVOSinkScale (qmk 2 1) (qmk 1 1)) <ᶠ
      voSuperblockMSE (qmk 1 1) (qmk 2 1) (qmk 1 1) (qmk 10 1) (qmk 1 1) (qmk 4 3) ∧
    voSuperblockMSE (qmk 1 1) (qmk 2 1) (qmk 1 1) (qmk 10 1) (qmk 1 1)
      (optVOSinkScale (qmk 2 1) (qmk 1 1)) <ᶠ
      voSuperblockMSE (qmk 1 1) (qmk 2 1) (qmk 1 1) (qmk 10 1) (qmk 1 1) (qmk 1 4) := by
  have h_hi := theorem25g_p18_centered_vo_range_homogenization
    (qmk 3 1) (qmk 5 1) (qmk 1 100) (qmk 1 1) (qmk 2 1) (qmk 1 1) (qmk 10 1) (qmk 1 1) (qmk 4 3)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (q_lt (by decide)) (q_le (by decide))
  have h_lo := theorem25g_p18_centered_vo_range_homogenization
    (qmk 3 1) (qmk 5 1) (qmk 1 100) (qmk 1 1) (qmk 2 1) (qmk 1 1) (qmk 10 1) (qmk 1 1) (qmk 1 4)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (q_lt (by decide)) (q_le (by decide))
  have hval_opt :
      voSuperblockMSE (qmk 1 1) (qmk 2 1) (qmk 1 1) (qmk 10 1) (qmk 1 1)
        (optVOSinkScale (qmk 2 1) (qmk 1 1)) = qmk 14 1 := by
    rw [h_hi.2.2.1]; exact q_eq (by decide)
  exact ⟨q_eq (by decide), hval_opt, q_eq (by decide),
         (h_hi.2.2.2.2.1 (q_lt (by decide))).2,
         h_lo.2.2.2.2.2 (q_lt (by decide)) (q_lt (by decide))⟩

end QFieldWitnesses

-- =========================================================================
-- SECTION 6 (T25f): Concrete Integer/Rational Witnesses (`by decide`, 0 Axioms)
--                   Locked to `Muse-Glimmer-1.5-30B` (`E22–E25`) & `E27` Receipts
-- =========================================================================

theorem witness25f_glimmer_headroom_and_zador_wall :
    -- (1) Glimmer 4-bit (`Nagi-v3-Omega 14.57 GiB`, `4.492 bpw`):
    --     WT2 PPL `6.7686` vs BF16 `6.7090` (`Δ = 0.0596` PPL = `+0.89%`, already `3.18x` closer than
    --     Unsloth `6.8984` `Δ = 0.1894`); fixing `η = 0.28 -> 0.62` (`Law #35`) targets Code max-KL
    --     (`14.36` vs `8.66`) & OOD variance rather than WT2 PPL (`0.0596` ceiling!)
    ((67686 - 67090 : Int) = 596 ∧
     (68984 - 67090 : Int) = 1894 ∧
     (1894 : Int) * 100 > 317 * 596 ∧
     (62 - 28 : Int) * (62 - 28) = 1156 ∧
     (1436 : Int) > 866) ∧
    -- (2) Zador `n`-D Lattice Constants (scaled by `600,000`):
    --     `G_1 = 1/12 = 50000/600000 > G_8 (E8) = 43008/600000 > G_24 (Leech) = 39462/600000 > G_∞ = 35130/600000`
    --     - Max possible Leech-24D gain over `IQ2_XXS` E8-8D at fixed rate: `(7168 - 6577)/7168 = 8.245% < 8.3%`!
    --     - Max possible infinite-D Shannon VQ gain over E8-8D at fixed rate: `(7168 - 5855)/7168 = 18.318% < 18.4%`!
    ((35130 : Int) < 39462 ∧ (39462 : Int) < 43008 ∧ (43008 : Int) < 50000 ∧
     (7168 - 6577 : Int) * 1000 < 83 * 7168 ∧
     (7168 - 5855 : Int) * 1000 < 184 * 7168) := by
  decide

theorem witness25f_e23_l0_l5_waterbed_and_minimax_cure :
    -- (1) Real `E23 omega_3p095` telemetry (`theory/06_NAGI_V3_OMEGA_EMPIRICAL_CLOSURE.md`):
    --     Won `374/417` (`89.69%`) matrices & `-19.2%` Harmony Math KL, yet rejected `6/6` early `L0..L5`
    --     attention layers (`L01 ov_ratio = 3805/10000` yet `domain_0` FineWeb `5763 > 5724`) and lost
    --     EvalPlus (`8361 < 8541`, `-1.80 pp`) + WT2 KLD (`9819 > 9025`, `+8.8%`)
    ((374 : Int) * 10000 > 8968 * 417 ∧
     (3805 : Int) < 10000 ∧
     (5763 : Int) > 5724 ∧
     (8541 - 8361 : Int) = 180 ∧
     (9819 : Int) > 9025) ∧
    -- (2) `T25b` Minimax Cure vs Unbalanced Softcap-Fisher (`λ_mm = 2/3 < λ_crit = 3/4 < λ_sf = 9/10`):
    --     At `x*(2/3) = 5`: `L_1(5) = 51 < 73 = L_1^base` AND `L_2(5) = 26 < 37 = L_2^base`;
    --     At `x*(9/10) = 90/11`: `L_1(90/11) = 1 + 2*(90/11)^2 = 16321/121 > 73 = 8833/121` (Domain-0 REJECTS!)
    ((2 : Int) * 4 < 3 * 3 ∧ (3 : Int) * 10 < 9 * 4 ∧
     (1 + 2 * 25 : Int) < 1 + 2 * 36 ∧
     (1 + 1 * 25 : Int) < 1 + 1 * 36 ∧
     (121 + 2 * 8100 : Int) > 73 * 121) := by
  decide

theorem witness25f_nagi_sim_canary_identifiability :
    -- (1) `T25c` 3-Tier `Nagi-Sim` Cascade thresholds (`2*ε_0 = 80/1000 > 2*ε_1 = 50/1000 > 2*ε_2 = 16/1000`):
    --     - Macro win (`ΔS = 74/1000`, e.g. `E25 Nagi-VCQ` vs `AtomicChat` `val_128` `0.3375 - 0.2144 = 0.1231`):
    --       `1231 > 74 > 50` -> zero-GPU Tier-1 strictly certifies win (`$0.00` GPU)!
    --     - Near-frontier Glimmer 3-bit (`ΔS = 24/1000 ∈ (16/1000, 50/1000]`):
    --       Tier-1 uncertified (`24 ≤ 50`, inversion counterexample `214 - 25 = 189 < 215 = 190 + 25`),
    --       `$1.50` Tier-2 Canary strictly certifies (`24 > 16`, guaranteed `L_B - L_A ≥ 8/1000 > 0`)!
    --     - Sub-noise 4-bit PPL chase (`ΔS = 10/1000 ≤ 16/1000`): uncertifiable even after Tier-2 -> SKIP!
    ((16 : Int) < 50 ∧ (50 : Int) < 80 ∧
     (3375 - 2144 : Int) = 1231 ∧ (1231 : Int) > 50 ∧
     (74 : Int) > 50 ∧
     (16 : Int) < 24 ∧ (24 : Int) ≤ 50 ∧
     (214 - 25 : Int) < (190 + 25) ∧
     (10 : Int) ≤ 16) := by
  decide

theorem witness25f_p17_p19_equal_byte_crossovers :
    -- (1) `Muse-Glimmer-1.5-30B` exact `QK_K = 256` dimensions (`d_model = 6656 = 256*26`, `d_ff = 19968 = 256*78`)
    --     & `E25` rejected-layer inventory (`44 - 35 = 9` `attn_out` + `13 - 8 = 5` `ffn_down` = `14` MSE-winning
    --     layers blocked solely by `Law #30` 2-bit sink re-quantization tail spikes, incl. `L04 -7.47%` & `L00 -3.43%`)
    ((256 : Int) * 26 = 6656 ∧
     (256 : Int) * 78 = 19968 ∧
     (256 * (78 - 6) : Nat) % 256 = 0 ∧
     (44 - 35 : Int) = 9 ∧ (13 - 8 : Int) = 5 ∧ (9 + 5 : Int) = 14 ∧
     (747 : Int) > 343) ∧
    -- (2) `P17` 4-bit sink lane on `1/8` (`32/256`) sub-blocks: `+1` bit on `1/8` = `+0.125 bpw` uncompensated
    --     (or `0` net bytes when funded by `-1/7 ≈ -0.143 bpw` across `7/8` body), rescuing `D_P17 = 95 < 100 = D_stock`,
    --     while `P19` (`0.152 * 0.072 = 0.010944 ≈ 109/10000 > 62/10000` 2-bit win vs `44/10000 < 62/10000` 3-bit reversal;
    --     `E_prune = 4 -> 91 < 95` vs SwiGLU `Law #27` `E_prune = 12 -> 99 > 95`) exhibits exact crossover!
    ((1 : Int) * 1000 = 125 * 8 ∧
     (152 : Int) * 72 = 10944 ∧
     (44 : Int) < 62 ∧ (62 : Int) < 109 ∧
     (95 : Int) < 100 ∧
     (91 : Int) < 95 ∧
     (95 : Int) < 99) := by
  decide

-- =========================================================================
-- MANDATORY AXIOM AUDIT
--   T25a–T25d:        ZERO axioms (pure constructive Lean 4.37.1 core)
--   T25e QField:      [propext, Quot.sound] only (0 Classical.choice)
--   T25f receipts:    ZERO axioms (by decide)
-- =========================================================================

#print axioms theorem25a_five_channel_frontier_headroom_and_lattice_wall
#print axioms theorem25b_minimax_multidomain_curvature_vs_waterbed
#print axioms theorem25c_nagi_sim_rank_preservation_and_canary_gate
#print axioms theorem25d_joint_rate_width_codec_v4_dominance
#print axioms theorem25g_p18_centered_vo_range_homogenization
#print axioms theorem25e_qfield_nonvacuity
#print axioms witness25a_qfield
#print axioms witness25b_qfield
#print axioms witness25c_qfield
#print axioms witness25d_qfield
#print axioms witness25g_qfield
#print axioms witness25f_glimmer_headroom_and_zador_wall
#print axioms witness25f_e23_l0_l5_waterbed_and_minimax_cure
#print axioms witness25f_nagi_sim_canary_identifiability
#print axioms witness25f_p17_p19_equal_byte_crossovers

end Pillar25
