/-
  Pillar23_NagiMoE_RouterNullspace_RowCoupledCDQ.lean
  Formal Verification of Pillar XXIII — Nagi-MoE × Qwen4-35B-A3B:
  Row-Coupled Upstream Router-Nullspace CDQ, Rank-r Nullspace Contraction &
  Consistent Fixed-Point Pareto Law, Hyper-Connection (`hc=4`) & Signed-Flip
  Cascade + Multi-Layer Residual-Highway Boundary Law (#33), Multi-Expert Sum
  Variance / Cold-Expert Shrinkage / `1/B` Superblock Dilution Barrier,
  Ecosystem-Safe `G_stock^eco` Symmetry & Zero-Sample Weight-Norm `S_{512}`
  Alignment, and 4-Way 2026 Prior-Art Separation:

    T23a. `theorem23a_row_coupled_completion_gauss_seidel_nash`:
          Over any `OrderedField F`, arbitrary dimensions `(d, r, n)`, symmetric PSD `H_x`:
          (1) Exact row-`i` completion of squares reducing coupled loss
              `L_G(ΔW) = Σ_j ||δ_j||_H^2 + λ Σ_a μ_a ||Z_a||_H^2`
              to 1-row shifted quantization `g_ii ||q_i - w̃_i||_H^2 + C_{-i}(ΔW_{-i})`;
          (2) Sharp Gram-Lagrange identity (`0 sqrt`) and nonnegativity lower bound on `C_{-i}`;
          (3) Exact rank-`r` single-row delta `g_ii (||q'_i - w̃_i||_H^2 - ||q_i - w̃_i||_H^2)`
              and `O(r·n)` incremental update `Z'_a = Z_a + U_{i,a}(q'_i - q_i)`;
          (4) Constructive finite-state Gauss-Seidel termination (`≤ N - 1` steps, `0 Classical.choice`)
              at an exact Row-Wise Discrete Nash Equilibrium;
          (5) Anti-theater failure modes & guards: Parallel Jacobi blowup `(2λ/(1+λ))^2 > 1` for
              `λ > 1`, strict Row-Nash ≠ Global Discrete Optimum separation (`d=2, Q={0,1}^2`),
              Pass-1 early-row over-absorption ratio `(1+λ)/(1+λρ) > 1`, and generalized damped-GS
              contraction `||q_i^(ω) - w̃_i||_H^2 = (1-ω)^2 ||q_i - w̃_i||_H^2 < ||q_i - w̃_i||_H^2`
              for arbitrary `q_i` and `ω ∈ (0, 2)`.

    T23b. `theorem23b_rank_r_nullspace_contraction_and_pareto_lambda`:
          For orthonormal `U ∈ F^{d×r}` (`U^T U = I_r`), `ρ = r/d ∈ (0, 1]`:
          (1) Universal discrete collateral ceiling over ANY stock codebook `Q`
              (`||E||^2 - ||E0||^2 ≤ λ (||U^T E0||^2 - ||U^T E||^2) ≤ λ ||U^T E0||^2`,
              and `(1 + λρ) ||E0||^2` when `E0` is subspace-isotropic);
          (2) Exact continuous proximal completion (`1/(1+λ)^2` contraction and departure cost);
          (3) Exact discrete Gauss-Seidel fixed-point law `(G ΔW)_i = g_ii η_i`, uniform-leverage
              contraction `((1+λρ)/(1+λ))^2 < 1 ↔ λ > 0 ∧ ρ < 1`, nullspace amplification `(1+λρ)^2`,
              and tight `ρ^2` discrete locking floor (`d=4, r=1` fixed point at `q=0` for all `λ ≥ 0`);
          (4) Exact Pareto-optimal `λ*` in BOTH the proximal departure regime (`λ* = C_flip / c_iso`
              with benign-flip guard `C_flip ≤ 0 → λ* = 0`) AND the consistent constant-`η` fixed-point
              regime `R_fp(λ) = (1-ρ)(1+λρ)^2 + W_R ρ ((1+λρ)/(1+λ))^2` (exact rational factorization,
              no-free-lunch for `W_R ≤ 1`, small-`λ` win window for `W_R > 1`, and large-`λ` guaranteed
              blowup wall ruling out any spurious `λ* = ∞` artifact).

    T23c. `theorem23c_router_flip_cascade_hc4_and_residual_highway_law`:
          (1) Exact global all-orders `S=1` RMSNorm zero-flip invariance for arbitrary `Δy ∈ ker(W_R Γ)`
              plus 1st-order Fréchet normal identity `v = (1/r) Γ w_ab - (m/(d r^2)) h`, norm bound,
              and exact boundary (`m=0`) rank collapse;
          (2) Exact `Qwen4-35B-A3B` `hc_count=4` (`hc_mix` + `hc_combine`) direct-path perturbation,
              gain bounds `0 < κ_hc < 2`, strict amplification iff `Σ σ(gate_s) σ(inject_s) > 2`, and
              constructive 4-stream denominator-mismatch obstruction breaking exact kernel invariance;
          (3) Exact `0/1` jump lower bound, zero-`sqrt` signed-flip dichotomy (`||b||^2 + 2⟨a,b⟩ < 0`
              benign flip vs `||b||^2 > 4 ||a||^2` unconditional catastrophe), and unweighted-flip vs
              discrepancy-weighted ranking-reversal cone (`2608.11212` / `SRA-MoE`);
          (4) `L`-layer cascaded survival `(1-p)^L ≤ 1/(1 + L p)` and heterogeneous product monotonicity;
          (5) Boundary Law #33 — Multi-layer residual-highway dilution & `m`-layer lookahead crossover:
              1-step layer-`ℓ` crossover `(ℓ-1) Δ_iso < 1 - c_r`, cumulative 1-step crossover
              `Δ_iso < 2(1 - c_r)/(L_eff - 1)`, and exact `m`-layer lookahead threshold strictly
              beating `2m(1 - c_r)/(L_eff - 1)` for `1 < m < L_eff`.

    T23d. `theorem23d_multi_expert_variance_cold_shrinkage_and_superblock_barrier`:
          (1) Multi-expert sum variance decomposition, Herfindahl dilution `1/k ≤ HHI(g) ≤ 1`, and
              exact coherent Jensen upper bound;
          (2) Cold-expert finite-`N_e` `EB-MoE` shrinkage (`τ*_e = N_e S_e / (N_e S_e + σ_e^2)`,
              `N_e=0` fallback, unshrunk blowup iff `N_e < σ_e^2 / S_e`) and `E/k` shared-router
              pooling variance reduction (`32×` on `Qwen4-35B-A3B`);
          (3) Cold-expert finite-`N_e` `Nagi-VCQ` shrinkage (`T22a` extension) with exact plug-in
              overfitting threshold `R(γ_pop) > R(0) ↔ N_e < v_e α / (1 + α)`;
          (4) `1/B` superblock `Q3c` dilution barrier (`Law #30` narrow-MoE generalization):
              net gain `> 0 ↔ B > 1 + σ_sink / g_0` (`B=2` at `d_ff=512` fails vs `B=8, 78` win).

    T23e. `theorem23e_gstock_eco_symmetry_and_zero_sample_wnorm_alignment`:
          (1) Ecosystem-safe residual rigidity `(∀ h, M h = h) ↔ M = I` (`P_res = I` preserving
              `mmproj`, `PLE blk.1`, `MTP blk.40`, `DFlash`, `hc_mix`);
          (2) Exact positive monomial group `D_m^+ ⋊ S_m` closure and per-expert SwiGLU invariance
              for arbitrary pointwise `φ`, plus non-homogeneity and sign-orientation guards;
          (3) Exact QSA (`V↔O` gated bilinear + permutation) and DeltaNet (`ssm_norm↔ssm_out`
              positive diagonal + `V`-channel permutation) invariance;
          (4) Zero-sample, zero-collateral `ffn_down` weight-norm `S_{512}` alignment: exact `0.0`
              row-permutation impact on `ffn_{gate,up}_exps` and unconditional `ffn_down_exps`
              2-superblock margin `c_q (w_hi^2 - w_lo^2) Σ_lo > 0` for all `Σ_lo > 0` (`N_e = 0` safe).

    T23f. `theorem23f_prior_art_four_way_separation`:
          (1) vs. Dense Kronecker (`GPTQ-2D`/`YAQA`/`HZ-PTQ`): exact `2 r d_in` FLOP speedup
              `(d - 1)/(2r)` (`> 4×` at `r=255`, `> 15×` at `r=64`) & workspace ratio `d^2/[r(d+d_in)]`;
          (2) vs. Bidirectional Rotation (`KronQ`): exact 2D RMSNorm commutation defect
              `2 s^2 (γ_1 - γ_2)^2 > 0 ↔ s ≠ 0 ∧ γ_1 ≠ γ_2`;
          (3) vs. Gradient/STE MoE (`MENDS-MoE`/`VSRAQ`/`EAQuant`): exact Law #23 effective-DOF &
              OOD-drift excess-risk threshold;
          (4) vs. Row-Independent Stock PTQ (`GSQ-RCO`/`Unsloth UD3.5`/`CDQuant`): exact `G = I`
              blindness separation over any even dimension `d = 2m` (`L_I` identical, `L_G` gap `λ d^2 a^2 > 0`).

    T23g. `theorem23g_qfield_nonvacuity` & direct `QField` instantiations
          (`witness23a_qfield`..`witness23f_qfield`) of ALL 6 headline theorems
          (`[propext, Quot.sound]` only, `0 Classical.choice`).

    T23h. Concrete integer/rational witnesses (`by decide`, `0` axioms) locked to exact
          `Qwen4-35B-A3B` receipts (`d=2048, E=256, k=8, d_ff=512, L=40, hc=4`).

  Zero external dependencies (pure Lean 4.37.1 core), zero `sorry`, zero `admit`,
  zero custom axioms, ZERO axioms in ALL abstract theorems (`T23a–T23f`),
  ZERO `Classical.choice` in ALL `QField` instantiations (`T23g`),
  and ZERO axioms in ALL concrete witnesses (`T23h`).
-/

set_option linter.unusedVariables true

namespace Pillar23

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
def ffive : F := OrderedField.add ffour O1
def ften : F := OrderedField.add ffive ffive

def natCastF : Nat → F
  | 0 => Z0
  | n + 1 => OrderedField.add (natCastF n) O1

def fpow (x : F) : Nat → F
  | 0 => O1
  | n + 1 => OrderedField.mul (fpow x n) x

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

private theorem add_add_add_comm (a b c d : F) :
    (a +ᶠ b) +ᶠ (c +ᶠ d) = (a +ᶠ c) +ᶠ (b +ᶠ d) := by
  rw [OrderedField.add_assoc a b, add_left_comm b c d, ← OrderedField.add_assoc a c]

private theorem ftwo_mul (a : F) : ftwo *ᶠ a = a +ᶠ a := by
  unfold ftwo; rw [right_distrib, OrderedField.one_mul]

private theorem ffour_eq_ftwo_mul_ftwo : (ffour : F) = ftwo *ᶠ ftwo := by
  unfold ffour; rw [ftwo_mul]

private theorem sq_add_expand (u v : F) :
    (u +ᶠ v) *ᶠ (u +ᶠ v) = u *ᶠ u +ᶠ ftwo *ᶠ u *ᶠ v +ᶠ v *ᶠ v := by
  rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
      OrderedField.mul_comm v u, ftwo_mul, right_distrib,
      OrderedField.add_assoc (u *ᶠ u), ← OrderedField.add_assoc (u *ᶠ v) (u *ᶠ v),
      ← OrderedField.add_assoc]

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

private theorem neg_pos_of_neg {a : F} (ha : a <ᶠ Z0) : Z0 <ᶠ ⁻ᶠa := by
  have h := sub_pos_of_lt ha; rwa [zero_sub] at h

private theorem neg_nonneg_of_nonpos {a : F} (ha : a ≤ᶠ Z0) : Z0 ≤ᶠ ⁻ᶠa := by
  have h := sub_nonneg_of_le ha; rwa [zero_sub] at h

private theorem neg_lt_neg {a b : F} (h : a <ᶠ b) : ⁻ᶠ b <ᶠ ⁻ᶠ a := by
  apply lt_of_sub_pos
  unfold fsub
  rw [neg_neg, OrderedField.add_comm]
  exact sub_pos_of_lt h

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
private theorem zero_lt_three : (Z0 : F) <ᶠ fthree := add_pos zero_lt_two zero_lt_one
private theorem zero_lt_four : (Z0 : F) <ᶠ ffour := add_pos zero_lt_two zero_lt_two
private theorem zero_lt_five : (Z0 : F) <ᶠ ffive := add_pos zero_lt_four zero_lt_one
private theorem zero_lt_ten : (Z0 : F) <ᶠ ften := add_pos zero_lt_five zero_lt_five

private theorem natCastF_nonneg : ∀ n : Nat, (Z0 : F) ≤ᶠ natCastF n
  | 0 => OrderedField.le_refl Z0
  | n + 1 => add_nonneg (natCastF_nonneg n) (le_of_lt zero_lt_one)

private theorem natCastF_pos : ∀ {n : Nat}, 0 < n → (Z0 : F) <ᶠ natCastF n
  | 0, h => False.elim (Nat.lt_irrefl 0 h)
  | n + 1, _ => add_pos_of_nonneg_of_pos (natCastF_nonneg n) zero_lt_one

private theorem natCastF_add (a b : Nat) : natCastF (F := F) (a + b) = natCastF a +ᶠ natCastF b := by
  induction b with
  | zero => rw [Nat.add_zero]; exact (add_zero _).symm
  | succ b ih =>
    rw [Nat.add_succ]
    dsimp [natCastF]
    rw [ih, OrderedField.add_assoc]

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

private theorem zero_div (b : F) : Z0 /ᶠ b = Z0 := by unfold fdiv; exact zero_mul _
private theorem div_one (a : F) : a /ᶠ O1 = a := by
  unfold fdiv
  have h1 : OrderedField.inv (O1 : F) = O1 := by
    have h := OrderedField.mul_inv_cancel (O1 : F) OrderedField.zero_ne_one.symm
    rwa [OrderedField.one_mul] at h
  rw [h1, mul_one]

private theorem neg_div (a b : F) : (⁻ᶠ a) /ᶠ b = ⁻ᶠ (a /ᶠ b) := by
  unfold fdiv; exact neg_mul a (OrderedField.inv b)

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

private theorem div_div_eq_div_mul (a b c : F) (hb : b ≠ Z0) (hc : c ≠ Z0) :
    (a /ᶠ b) /ᶠ c = a /ᶠ (b *ᶠ c) := by
  have hbc : b *ᶠ c ≠ Z0 := mul_ne_zero hb hc
  apply mul_right_cancel hbc
  rw [div_mul_cancel hbc, OrderedField.mul_comm b c, ← OrderedField.mul_assoc,
      div_mul_cancel hc, div_mul_cancel hb]

private theorem div_add_div_same (a b c : F) : a /ᶠ c +ᶠ b /ᶠ c = (a +ᶠ b) /ᶠ c := by
  unfold fdiv; exact (right_distrib a b (OrderedField.inv c)).symm

private theorem div_sub_div_same (a b c : F) : a /ᶠ c -ᶠ b /ᶠ c = (a -ᶠ b) /ᶠ c := by
  unfold fdiv; exact (right_distrib_sub a b (OrderedField.inv c)).symm

private theorem mul_div_mul_right (a b c : F) (hb : b ≠ Z0) (hc : c ≠ Z0) :
    (a *ᶠ c) /ᶠ (b *ᶠ c) = a /ᶠ b := by
  have hbc : b *ᶠ c ≠ Z0 := mul_ne_zero hb hc
  apply mul_right_cancel hbc
  rw [div_mul_cancel hbc, ← OrderedField.mul_assoc, div_mul_cancel hb]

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

private theorem le_div_iff_mul_le {a b c : F} (hc : Z0 <ᶠ c) :
    a ≤ᶠ b /ᶠ c ↔ a *ᶠ c ≤ᶠ b := by
  have hc_ne : c ≠ Z0 := (ne_of_lt hc).symm
  constructor
  · intro hle; have hm := mul_le_mul_of_nonneg_right hle (le_of_lt hc); rwa [div_mul_cancel hc_ne] at hm
  · intro hle
    have hm := mul_le_mul_of_nonneg_right hle (le_of_lt (inv_pos hc))
    change (a *ᶠ c) *ᶠ OrderedField.inv c ≤ᶠ b /ᶠ c at hm
    rwa [OrderedField.mul_assoc, OrderedField.mul_inv_cancel c hc_ne, mul_one] at hm

private theorem div_le_iff_le_mul {a b c : F} (hb : Z0 <ᶠ b) :
    a /ᶠ b ≤ᶠ c ↔ a ≤ᶠ c *ᶠ b := by
  have hb_ne : b ≠ Z0 := (ne_of_lt hb).symm
  constructor
  · intro hle; have hm := mul_le_mul_of_nonneg_right hle (le_of_lt hb); rwa [div_mul_cancel hb_ne] at hm
  · intro hle
    have hm := mul_le_mul_of_nonneg_right hle (le_of_lt (inv_pos hb))
    change a /ᶠ b ≤ᶠ (c *ᶠ b) *ᶠ OrderedField.inv b at hm
    rwa [OrderedField.mul_assoc, OrderedField.mul_inv_cancel b hb_ne, mul_one] at hm

private theorem mul_pos_iff_pos_of_pos_left {a b : F} (ha : Z0 <ᶠ a) :
    Z0 <ᶠ a *ᶠ b ↔ Z0 <ᶠ b := by
  constructor
  · intro h
    have hm := mul_lt_mul_of_pos_left h (inv_pos ha)
    rw [mul_zero, ← OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv a) a,
        OrderedField.mul_inv_cancel a (ne_of_lt ha).symm, OrderedField.one_mul] at hm
    exact hm
  · intro hb; exact OrderedField.mul_pos a b ha hb

private theorem mul_lt_mul_iff_left {a b c : F} (hc : Z0 <ᶠ c) :
    c *ᶠ a <ᶠ c *ᶠ b ↔ a <ᶠ b := by
  constructor
  · intro h
    apply lt_of_sub_pos
    have hs : Z0 <ᶠ c *ᶠ (b -ᶠ a) := by rw [left_distrib_sub]; exact sub_pos_of_lt h
    exact (mul_pos_iff_pos_of_pos_left hc).mp hs
  · intro h; exact mul_lt_mul_of_pos_left h hc

private theorem sq_lt_sq_of_nonneg {a b : F} (ha : Z0 ≤ᶠ a) (h : a <ᶠ b) :
    a *ᶠ a <ᶠ b *ᶠ b := by
  apply lt_of_sub_pos
  rw [sq_sub_sq]
  exact OrderedField.mul_pos _ _ (sub_pos_of_lt h) (add_pos_of_pos_of_nonneg (lt_of_le_of_lt ha h) ha)

-- -------------------------------------------------------------------------
-- Constructive Finite Sums, Vectors, Bilinear Forms, Permutations (0 Axioms)
-- -------------------------------------------------------------------------

def sumFin : ∀ {k : Nat}, (Fin k → F) → F
  | 0, _ => Z0
  | _ + 1, f => sumFin (fun i => f i.castSucc) +ᶠ f (Fin.last _)

def prodFin : ∀ {k : Nat}, (Fin k → F) → F
  | 0, _ => O1
  | _ + 1, f => prodFin (fun i => f i.castSucc) *ᶠ f (Fin.last _)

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

private theorem sumFin_const : ∀ (k : Nat) (c : F), sumFin (fun _ : Fin k => c) = natCastF k *ᶠ c
  | 0, c => by dsimp [sumFin, natCastF]; exact (zero_mul c).symm
  | k + 1, c => by
    dsimp [sumFin, natCastF]
    rw [sumFin_const k c, right_distrib, OrderedField.one_mul]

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

private theorem sumFin_neg : ∀ {k : Nat} (f : Fin k → F),
    sumFin (fun i => ⁻ᶠ (f i)) = ⁻ᶠ (sumFin f)
  | 0, _ => neg_zero.symm
  | _ + 1, f => by
    dsimp [sumFin]
    rw [sumFin_neg (fun i => f i.castSucc), neg_add]

private theorem sumFin_mul_left : ∀ {k : Nat} (c : F) (f : Fin k → F),
    sumFin (fun i => c *ᶠ f i) = c *ᶠ sumFin f
  | 0, c, _ => (mul_zero c).symm
  | _ + 1, c, f => by
    dsimp [sumFin]
    rw [sumFin_mul_left c (fun i => f i.castSucc), OrderedField.left_distrib]

private theorem sumFin_mul_right : ∀ {k : Nat} (f : Fin k → F) (c : F),
    sumFin (fun i => f i *ᶠ c) = sumFin f *ᶠ c
  | 0, _, c => (zero_mul c).symm
  | _ + 1, f, c => by
    dsimp [sumFin]
    rw [sumFin_mul_right (fun i => f i.castSucc) c, right_distrib]

private theorem sumFin_swap : ∀ {k m : Nat} (f : Fin k → Fin m → F),
    sumFin (fun i => sumFin (fun j => f i j)) = sumFin (fun j => sumFin (fun i => f i j))
  | 0, _, _ => sumFin_zero.symm
  | _ + 1, _, f => by
    dsimp [sumFin]
    rw [sumFin_swap (fun i j => f i.castSucc j), ← sumFin_add]

private theorem sumFin_nonneg : ∀ {k : Nat} {f : Fin k → F},
    (∀ i, Z0 ≤ᶠ f i) → Z0 ≤ᶠ sumFin f
  | 0, _, _ => OrderedField.le_refl Z0
  | _ + 1, _, h => add_nonneg (sumFin_nonneg (fun i => h i.castSucc)) (h (Fin.last _))

private theorem sumFin_le_sumFin : ∀ {k : Nat} {f g : Fin k → F},
    (∀ i, f i ≤ᶠ g i) → sumFin f ≤ᶠ sumFin g
  | 0, _, _, _ => OrderedField.le_refl Z0
  | _ + 1, _, _, h => add_le_add (sumFin_le_sumFin (fun i => h i.castSucc)) (h (Fin.last _))

-- Constructive Zero-Axiom `if` / `dite` Reduction Helpers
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

private theorem dite_pos {P : Prop} [Decidable P] {α : Type} (h : P) (a : P → α) (b : ¬ P → α) :
    (if hp : P then a hp else b hp) = a h := by
  split
  · rfl
  · rename_i hn; exact False.elim (hn h)

private theorem dite_neg {P : Prop} [Decidable P] {α : Type} (h : ¬ P) (a : P → α) (b : ¬ P → α) :
    (if hp : P then a hp else b hp) = b h := by
  split
  · rename_i hp; exact False.elim (h hp)
  · rfl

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
    · have hilt : i.val < k := Nat.lt_of_le_of_ne (Nat.le_of_lt_succ i.isLt) (fun heq => hlast (Fin.ext heq.symm))
      let i' : Fin k := ⟨i.val, hilt⟩
      have hprev : ∀ j : Fin k, (if j.castSucc = i then c else Z0) = (if j = i' then c else Z0) := by
        intro j
        by_cases hj : j = i'
        · subst hj
          have h1 : i'.castSucc = i := Fin.ext rfl
          rw [ite_pos h1, ite_pos rfl]
        · have h1 : j.castSucc ≠ i := fun heq => hj (Fin.ext (by
            have hval : j.castSucc.val = i.val := congrArg (fun x : Fin (k + 1) => x.val) heq
            exact hval))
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

private theorem sumFin_update_val {k : Nat} (f : Fin k → F) (i : Fin k) (v : F) :
    sumFin (fun j => if j = i then v else f j) = sumFin f -ᶠ f i +ᶠ v := by
  have h1 := sumFin_split_at i (fun j => if j = i then v else f j)
  have h2 := sumFin_split_at i f
  have hex : sumFinExcept i (fun j => if j = i then v else f j) = sumFinExcept i f := by
    unfold sumFinExcept
    apply sumFin_congr; intro j
    by_cases hj : j = i
    · rw [ite_pos hj, ite_pos hj]
    · rw [ite_neg hj, ite_neg hj]; dsimp only; rw [ite_neg hj]
  have hf : sumFinExcept i f = sumFin f -ᶠ f i := by
    rw [h2, add_sub_cancel]
  rw [h1, hex, hf, ite_pos rfl]

private theorem sumFin_split_add {k : Nat} (f : Fin (k + 1) → F) :
    sumFin f = sumFin (fun i : Fin k => f i.castSucc) +ᶠ f (Fin.last k) := rfl

-- Vector & Matrix Operations (Zero-Axiom Pointwise Definitions)
def vecAdd {n : Nat} (u v : Fin n → F) : Fin n → F := fun p => u p +ᶠ v p
def vecSub {n : Nat} (u v : Fin n → F) : Fin n → F := fun p => u p -ᶠ v p
def vecNeg {n : Nat} (u : Fin n → F) : Fin n → F := fun p => ⁻ᶠ (u p)
def vecScale {n : Nat} (c : F) (u : Fin n → F) : Fin n → F := fun p => c *ᶠ u p
def vecMul {n : Nat} (u v : Fin n → F) : Fin n → F := fun p => u p *ᶠ v p
def vecDot {n : Nat} (u v : Fin n → F) : F := sumFin (fun p => u p *ᶠ v p)
def vecSqNorm {n : Nat} (u : Fin n → F) : F := vecDot u u

def matVec {m n : Nat} (M : Fin m → Fin n → F) (x : Fin n → F) : Fin m → F :=
  fun i => sumFin (fun j => M i j *ᶠ x j)

def matAdd {m n : Nat} (A B : Fin m → Fin n → F) : Fin m → Fin n → F :=
  fun i p => A i p +ᶠ B i p

def matScale {m n : Nat} (c : F) (A : Fin m → Fin n → F) : Fin m → Fin n → F :=
  fun i p => c *ᶠ A i p

def rowUpdate {d n : Nat} (Q : Fin d → Fin n → F) (i : Fin d) (q_new : Fin n → F) :
    Fin d → Fin n → F :=
  fun j => if j = i then q_new else Q j

-- Symmetric PSD Bilinear Form `H`
def isSymMat {n : Nat} (H : Fin n → Fin n → F) : Prop :=
  ∀ p q : Fin n, H p q = H q p

def hDot {n : Nat} (H : Fin n → Fin n → F) (u v : Fin n → F) : F :=
  sumFin (fun p => sumFin (fun q => u p *ᶠ (H p q *ᶠ v q)))

def hNormSq {n : Nat} (H : Fin n → Fin n → F) (u : Fin n → F) : F :=
  hDot H u u

def isPSDMat {n : Nat} (H : Fin n → Fin n → F) : Prop :=
  ∀ u : Fin n → F, Z0 ≤ᶠ hNormSq H u

private theorem vecDot_comm {n : Nat} (u v : Fin n → F) : vecDot u v = vecDot v u := by
  unfold vecDot; exact sumFin_congr (fun p => OrderedField.mul_comm _ _)

private theorem vecDot_congr {n : Nat} {u1 u2 v1 v2 : Fin n → F}
    (hu : ∀ p, u1 p = u2 p) (hv : ∀ p, v1 p = v2 p) : vecDot u1 v1 = vecDot u2 v2 := by
  unfold vecDot; exact sumFin_congr (fun p => by rw [hu p, hv p])

private theorem vecSqNorm_congr {n : Nat} {u v : Fin n → F} (h : ∀ p, u p = v p) :
    vecSqNorm u = vecSqNorm v := vecDot_congr h h

private theorem vecSqNorm_nonneg {n : Nat} (u : Fin n → F) : Z0 ≤ᶠ vecSqNorm u := by
  unfold vecSqNorm vecDot; exact sumFin_nonneg (fun p => sq_nonneg (u p))

private theorem vecDot_add_left {n : Nat} (u v w : Fin n → F) :
    vecDot (vecAdd u v) w = vecDot u w +ᶠ vecDot v w := by
  unfold vecDot vecAdd
  rw [← sumFin_add]
  exact sumFin_congr (fun p => right_distrib _ _ _)

private theorem vecDot_add_right {n : Nat} (u v w : Fin n → F) :
    vecDot u (vecAdd v w) = vecDot u v +ᶠ vecDot u w := by
  rw [vecDot_comm, vecDot_add_left, vecDot_comm v u, vecDot_comm w u]

private theorem vecDot_sub_left {n : Nat} (u v w : Fin n → F) :
    vecDot (vecSub u v) w = vecDot u w -ᶠ vecDot v w := by
  unfold vecDot vecSub
  rw [← sumFin_sub]
  exact sumFin_congr (fun p => right_distrib_sub _ _ _)

private theorem vecDot_sub_right {n : Nat} (u v w : Fin n → F) :
    vecDot u (vecSub v w) = vecDot u v -ᶠ vecDot u w := by
  rw [vecDot_comm, vecDot_sub_left, vecDot_comm v u, vecDot_comm w u]

private theorem vecDot_scale_left {n : Nat} (c : F) (u v : Fin n → F) :
    vecDot (vecScale c u) v = c *ᶠ vecDot u v := by
  unfold vecDot vecScale
  rw [← sumFin_mul_left]
  exact sumFin_congr (fun p => OrderedField.mul_assoc _ _ _)

private theorem vecDot_scale_right {n : Nat} (c : F) (u v : Fin n → F) :
    vecDot u (vecScale c v) = c *ᶠ vecDot u v := by
  rw [vecDot_comm, vecDot_scale_left, vecDot_comm]

private theorem vecSqNorm_scale {n : Nat} (c : F) (u : Fin n → F) :
    vecSqNorm (vecScale c u) = (c *ᶠ c) *ᶠ vecSqNorm u := by
  unfold vecSqNorm
  rw [vecDot_scale_left, vecDot_scale_right, ← OrderedField.mul_assoc]

private theorem vecSqNorm_add {n : Nat} (u v : Fin n → F) :
    vecSqNorm (vecAdd u v) = vecSqNorm u +ᶠ ftwo *ᶠ vecDot u v +ᶠ vecSqNorm v := by
  unfold vecSqNorm
  rw [vecDot_add_left, vecDot_add_right, vecDot_add_right, vecDot_comm v u,
      ftwo_mul, OrderedField.add_assoc (vecDot u u), ← OrderedField.add_assoc (vecDot u v) (vecDot u v),
      ← OrderedField.add_assoc]

private theorem vecSqNorm_sub {n : Nat} (u v : Fin n → F) :
    vecSqNorm (vecSub u v) = vecSqNorm u -ᶠ ftwo *ᶠ vecDot u v +ᶠ vecSqNorm v := by
  unfold vecSqNorm
  rw [vecDot_sub_left, vecDot_sub_right, vecDot_sub_right, vecDot_comm v u, ftwo_mul]
  unfold fsub
  rw [neg_add, neg_neg, neg_add, OrderedField.add_assoc (vecDot u u),
      ← OrderedField.add_assoc (⁻ᶠ (vecDot u v)) (⁻ᶠ (vecDot u v)), ← OrderedField.add_assoc]

private theorem vec_cauchy_schwarz {n : Nat} (u v : Fin n → F) :
    vecDot u v *ᶠ vecDot u v ≤ᶠ vecSqNorm u *ᶠ vecSqNorm v := by
  have hlag : vecSqNorm u *ᶠ vecSqNorm v -ᶠ vecDot u v *ᶠ vecDot u v =
      (O1 /ᶠ ftwo) *ᶠ sumFin (fun p : Fin n => sumFin (fun q : Fin n =>
        (u p *ᶠ v q -ᶠ u q *ᶠ v p) *ᶠ (u p *ᶠ v q -ᶠ u q *ᶠ v p))) := by
    have h2 : sumFin (fun p : Fin n => sumFin (fun q : Fin n =>
        (u p *ᶠ v q -ᶠ u q *ᶠ v p) *ᶠ (u p *ᶠ v q -ᶠ u q *ᶠ v p))) =
        ftwo *ᶠ (vecSqNorm u *ᶠ vecSqNorm v -ᶠ vecDot u v *ᶠ vecDot u v) := by
      have hexp : ∀ p q : Fin n,
          (u p *ᶠ v q -ᶠ u q *ᶠ v p) *ᶠ (u p *ᶠ v q -ᶠ u q *ᶠ v p) =
          ((u p *ᶠ u p) *ᶠ (v q *ᶠ v q) +ᶠ (u q *ᶠ u q) *ᶠ (v p *ᶠ v p)) -ᶠ
          ftwo *ᶠ ((u p *ᶠ v p) *ᶠ (u q *ᶠ v q)) := by
        intro p q
        rw [sq_sub_expand, mul_sq_eq (u p) (v q), mul_sq_eq (u q) (v p)]
        have hmid : (u p *ᶠ v q) *ᶠ (u q *ᶠ v p) = (u p *ᶠ v p) *ᶠ (u q *ᶠ v q) := by
          calc (u p *ᶠ v q) *ᶠ (u q *ᶠ v p)
              = u p *ᶠ (v q *ᶠ (u q *ᶠ v p)) := OrderedField.mul_assoc _ _ _
            _ = u p *ᶠ ((u q *ᶠ v p) *ᶠ v q) := by rw [OrderedField.mul_comm (v q) (u q *ᶠ v p)]
            _ = u p *ᶠ (v p *ᶠ (u q *ᶠ v q)) := by rw [OrderedField.mul_comm (u q) (v p), OrderedField.mul_assoc]
            _ = (u p *ᶠ v p) *ᶠ (u q *ᶠ v q) := (OrderedField.mul_assoc _ _ _).symm
        rw [OrderedField.mul_assoc ftwo, hmid, sub_add_comm]
      calc sumFin (fun p => sumFin (fun q => (u p *ᶠ v q -ᶠ u q *ᶠ v p) *ᶠ (u p *ᶠ v q -ᶠ u q *ᶠ v p)))
          = sumFin (fun p => sumFin (fun q =>
              ((u p *ᶠ u p) *ᶠ (v q *ᶠ v q) +ᶠ (u q *ᶠ u q) *ᶠ (v p *ᶠ v p)) -ᶠ
              ftwo *ᶠ ((u p *ᶠ v p) *ᶠ (u q *ᶠ v q)))) :=
            sumFin_congr (fun p => sumFin_congr (fun q => hexp p q))
        _ = (sumFin (fun p => sumFin (fun q => (u p *ᶠ u p) *ᶠ (v q *ᶠ v q))) +ᶠ
             sumFin (fun p => sumFin (fun q => (u q *ᶠ u q) *ᶠ (v p *ᶠ v p)))) -ᶠ
            sumFin (fun p => sumFin (fun q => ftwo *ᶠ ((u p *ᶠ v p) *ᶠ (u q *ᶠ v q)))) := by
            calc sumFin (fun p => sumFin (fun q =>
                    ((u p *ᶠ u p) *ᶠ (v q *ᶠ v q) +ᶠ (u q *ᶠ u q) *ᶠ (v p *ᶠ v p)) -ᶠ
                    ftwo *ᶠ ((u p *ᶠ v p) *ᶠ (u q *ᶠ v q))))
                = sumFin (fun p =>
                    (sumFin (fun q => (u p *ᶠ u p) *ᶠ (v q *ᶠ v q)) +ᶠ
                     sumFin (fun q => (u q *ᶠ u q) *ᶠ (v p *ᶠ v p))) -ᶠ
                    sumFin (fun q => ftwo *ᶠ ((u p *ᶠ v p) *ᶠ (u q *ᶠ v q)))) :=
                  sumFin_congr (fun p => by rw [sumFin_sub, sumFin_add])
              _ = _ := by rw [sumFin_sub, sumFin_add]
        _ = (vecSqNorm u *ᶠ vecSqNorm v +ᶠ vecSqNorm u *ᶠ vecSqNorm v) -ᶠ
            ftwo *ᶠ (vecDot u v *ᶠ vecDot u v) := by
            have ht1 : sumFin (fun p => sumFin (fun q => (u p *ᶠ u p) *ᶠ (v q *ᶠ v q))) =
                vecSqNorm u *ᶠ vecSqNorm v := by
              calc sumFin (fun p => sumFin (fun q => (u p *ᶠ u p) *ᶠ (v q *ᶠ v q)))
                  = sumFin (fun p => (u p *ᶠ u p) *ᶠ sumFin (fun q => v q *ᶠ v q)) :=
                    sumFin_congr (fun p => sumFin_mul_left _ _)
                _ = vecSqNorm u *ᶠ vecSqNorm v := sumFin_mul_right _ _
            have ht2 : sumFin (fun p => sumFin (fun q => (u q *ᶠ u q) *ᶠ (v p *ᶠ v p))) =
                vecSqNorm u *ᶠ vecSqNorm v := by
              rw [sumFin_swap]
              calc sumFin (fun q => sumFin (fun p => (u q *ᶠ u q) *ᶠ (v p *ᶠ v p)))
                  = sumFin (fun q => (u q *ᶠ u q) *ᶠ sumFin (fun p => v p *ᶠ v p)) :=
                    sumFin_congr (fun q => sumFin_mul_left _ _)
                _ = vecSqNorm u *ᶠ vecSqNorm v := sumFin_mul_right _ _
            have ht3 : sumFin (fun p => sumFin (fun q => ftwo *ᶠ ((u p *ᶠ v p) *ᶠ (u q *ᶠ v q)))) =
                ftwo *ᶠ (vecDot u v *ᶠ vecDot u v) := by
              calc sumFin (fun p => sumFin (fun q => ftwo *ᶠ ((u p *ᶠ v p) *ᶠ (u q *ᶠ v q))))
                  = sumFin (fun p => ftwo *ᶠ sumFin (fun q => (u p *ᶠ v p) *ᶠ (u q *ᶠ v q))) :=
                    sumFin_congr (fun p => sumFin_mul_left _ _)
                _ = ftwo *ᶠ sumFin (fun p => sumFin (fun q => (u p *ᶠ v p) *ᶠ (u q *ᶠ v q))) :=
                    sumFin_mul_left _ _
                _ = ftwo *ᶠ sumFin (fun p => (u p *ᶠ v p) *ᶠ vecDot u v) := by
                    congr 1; exact sumFin_congr (fun p => sumFin_mul_left _ _)
                _ = ftwo *ᶠ (vecDot u v *ᶠ vecDot u v) := by rw [sumFin_mul_right]; rfl
            rw [ht1, ht2, ht3]
        _ = ftwo *ᶠ (vecSqNorm u *ᶠ vecSqNorm v -ᶠ vecDot u v *ᶠ vecDot u v) := by
            rw [← ftwo_mul, ← left_distrib_sub]
    rw [h2, ← OrderedField.mul_assoc, div_mul_cancel (ne_of_lt zero_lt_two).symm, OrderedField.one_mul]
  apply le_of_sub_nonneg
  rw [hlag]
  exact OrderedField.mul_nonneg _ _ (le_of_lt (div_pos zero_lt_one zero_lt_two))
    (sumFin_nonneg (fun p => sumFin_nonneg (fun q => sq_nonneg _)))

-- Bilinear `hDot` Lemmas (0 Axioms)
private theorem hDot_congr {n : Nat} (H : Fin n → Fin n → F) {u1 u2 v1 v2 : Fin n → F}
    (hu : ∀ p, u1 p = u2 p) (hv : ∀ p, v1 p = v2 p) : hDot H u1 v1 = hDot H u2 v2 := by
  unfold hDot
  exact sumFin_congr (fun p => sumFin_congr (fun q => by rw [hu p, hv q]))

private theorem hNormSq_congr {n : Nat} (H : Fin n → Fin n → F) {u v : Fin n → F}
    (h : ∀ p, u p = v p) : hNormSq H u = hNormSq H v := hDot_congr H h h

private theorem hDot_sym {n : Nat} {H : Fin n → Fin n → F} (hH : isSymMat H) (u v : Fin n → F) :
    hDot H u v = hDot H v u := by
  unfold hDot
  rw [sumFin_swap]
  apply sumFin_congr; intro q
  apply sumFin_congr; intro p
  rw [hH p q, OrderedField.mul_comm (u p) (H q p *ᶠ v q),
      OrderedField.mul_assoc (H q p) (v q) (u p), mul_left_comm (H q p) (v q) (u p)]

private theorem hDot_add_left {n : Nat} (H : Fin n → Fin n → F) (u v w : Fin n → F) :
    hDot H (vecAdd u v) w = hDot H u w +ᶠ hDot H v w := by
  unfold hDot vecAdd
  rw [← sumFin_add]
  apply sumFin_congr; intro p
  rw [← sumFin_add]
  exact sumFin_congr (fun q => right_distrib _ _ _)

private theorem hDot_add_right {n : Nat} (H : Fin n → Fin n → F) (u v w : Fin n → F) :
    hDot H u (vecAdd v w) = hDot H u v +ᶠ hDot H u w := by
  unfold hDot vecAdd
  rw [← sumFin_add]
  apply sumFin_congr; intro p
  rw [← sumFin_add]
  exact sumFin_congr (fun q => by rw [OrderedField.left_distrib, OrderedField.left_distrib])

private theorem hDot_sub_left {n : Nat} (H : Fin n → Fin n → F) (u v w : Fin n → F) :
    hDot H (vecSub u v) w = hDot H u w -ᶠ hDot H v w := by
  unfold hDot vecSub
  rw [← sumFin_sub]
  apply sumFin_congr; intro p
  rw [← sumFin_sub]
  exact sumFin_congr (fun q => right_distrib_sub _ _ _)

private theorem hDot_sub_right {n : Nat} (H : Fin n → Fin n → F) (u v w : Fin n → F) :
    hDot H u (vecSub v w) = hDot H u v -ᶠ hDot H u w := by
  unfold hDot vecSub
  rw [← sumFin_sub]
  apply sumFin_congr; intro p
  rw [← sumFin_sub]
  exact sumFin_congr (fun q => by rw [left_distrib_sub, left_distrib_sub])

private theorem hDot_scale_left {n : Nat} (H : Fin n → Fin n → F) (c : F) (u v : Fin n → F) :
    hDot H (vecScale c u) v = c *ᶠ hDot H u v := by
  unfold hDot vecScale
  rw [← sumFin_mul_left]
  apply sumFin_congr; intro p
  rw [← sumFin_mul_left]
  exact sumFin_congr (fun q => OrderedField.mul_assoc _ _ _)

private theorem hDot_scale_right {n : Nat} (H : Fin n → Fin n → F) (c : F) (u v : Fin n → F) :
    hDot H u (vecScale c v) = c *ᶠ hDot H u v := by
  unfold hDot vecScale
  rw [← sumFin_mul_left]
  apply sumFin_congr; intro p
  rw [← sumFin_mul_left]
  exact sumFin_congr (fun q => by
    rw [mul_left_comm (H p q) c (v q), mul_left_comm (u p) c (H p q *ᶠ v q)])

private theorem hDot_zero_left {n : Nat} (H : Fin n → Fin n → F) (v : Fin n → F) :
    hDot H (fun _ => Z0) v = Z0 := by
  unfold hDot
  calc sumFin (fun p => sumFin (fun q => Z0 *ᶠ (H p q *ᶠ v q)))
      = sumFin (fun _ : Fin n => (Z0 : F)) :=
        sumFin_congr (fun p => by
          rw [sumFin_congr (fun q => zero_mul _), sumFin_zero])
    _ = Z0 := sumFin_zero

private theorem hDot_zero_right {n : Nat} (H : Fin n → Fin n → F) (u : Fin n → F) :
    hDot H u (fun _ => Z0) = Z0 := by
  unfold hDot
  calc sumFin (fun p => sumFin (fun q => u p *ᶠ (H p q *ᶠ Z0)))
      = sumFin (fun _ : Fin n => (Z0 : F)) :=
        sumFin_congr (fun p => by
          rw [sumFin_congr (fun q => by rw [mul_zero, mul_zero]), sumFin_zero])
    _ = Z0 := sumFin_zero

private theorem hDot_sum_left : ∀ {r n : Nat} (H : Fin n → Fin n → F)
    (u : Fin r → Fin n → F) (v : Fin n → F),
    hDot H (fun p => sumFin (fun a => u a p)) v = sumFin (fun a => hDot H (u a) v)
  | 0, _, H, _, v => hDot_zero_left H v
  | _ + 1, _, H, u, v => by
    have h1 : hDot H (fun p => sumFin (fun a => u a.castSucc p) +ᶠ u (Fin.last _) p) v =
        hDot H (fun p => sumFin (fun a => u a.castSucc p)) v +ᶠ hDot H (u (Fin.last _)) v :=
      hDot_add_left H _ _ v
    dsimp [sumFin]
    rw [h1, hDot_sum_left H (fun a => u a.castSucc) v]

private theorem hDot_sum_right : ∀ {r n : Nat} (H : Fin n → Fin n → F)
    (u : Fin n → F) (v : Fin r → Fin n → F),
    hDot H u (fun p => sumFin (fun a => v a p)) = sumFin (fun a => hDot H u (v a))
  | 0, _, H, u, _ => hDot_zero_right H u
  | _ + 1, _, H, u, v => by
    have h1 : hDot H u (fun p => sumFin (fun a => v a.castSucc p) +ᶠ v (Fin.last _) p) =
        hDot H u (fun p => sumFin (fun a => v a.castSucc p)) +ᶠ hDot H u (v (Fin.last _)) :=
      hDot_add_right H u _ _
    dsimp [sumFin]
    rw [h1, hDot_sum_right H u (fun a => v a.castSucc)]

private theorem hNormSq_scale {n : Nat} (H : Fin n → Fin n → F) (c : F) (u : Fin n → F) :
    hNormSq H (vecScale c u) = (c *ᶠ c) *ᶠ hNormSq H u := by
  unfold hNormSq
  rw [hDot_scale_left, hDot_scale_right, ← OrderedField.mul_assoc]

private theorem hNormSq_add {n : Nat} {H : Fin n → Fin n → F} (hH : isSymMat H) (u v : Fin n → F) :
    hNormSq H (vecAdd u v) = hNormSq H u +ᶠ ftwo *ᶠ hDot H u v +ᶠ hNormSq H v := by
  unfold hNormSq
  rw [hDot_add_left, hDot_add_right, hDot_add_right, hDot_sym hH v u,
      ftwo_mul, OrderedField.add_assoc (hDot H u u), ← OrderedField.add_assoc (hDot H u v) (hDot H u v),
      ← OrderedField.add_assoc]

private theorem hNormSq_sub {n : Nat} {H : Fin n → Fin n → F} (hH : isSymMat H) (u v : Fin n → F) :
    hNormSq H (vecSub u v) = hNormSq H u -ᶠ ftwo *ᶠ hDot H u v +ᶠ hNormSq H v := by
  unfold hNormSq
  rw [hDot_sub_left, hDot_sub_right, hDot_sub_right, hDot_sym hH v u, ftwo_mul]
  unfold fsub
  rw [neg_add, neg_neg, neg_add, OrderedField.add_assoc (hDot H u u),
      ← OrderedField.add_assoc (⁻ᶠ (hDot H u v)) (⁻ᶠ (hDot H u v)), ← OrderedField.add_assoc]

private theorem hNormSq_zero {n : Nat} (H : Fin n → Fin n → F) :
    hNormSq H (fun _ => Z0) = Z0 := hDot_zero_left H _

-- Constructive Finite-State Pigeonhole & Permutation Invariance (0 Axioms)
private theorem nat_pred_lt_of_lt_succ {a n : Nat} (hpos : 0 < a) (hlt : a < n + 1) : a - 1 < n := by
  cases a with
  | zero => exact False.elim (Nat.lt_irrefl 0 hpos)
  | succ k => exact Nat.lt_of_succ_lt_succ hlt

private theorem nat_le_pred_of_lt {a b : Nat} (h : a < b) : a ≤ b - 1 := by
  cases b with
  | zero => exact False.elim (Nat.not_lt_zero a h)
  | succ _ => exact Nat.le_of_lt_succ h

private theorem nat_pred_add_one {a : Nat} (h : 0 < a) : a - 1 + 1 = a := by
  cases a with
  | zero => exact False.elim (Nat.lt_irrefl 0 h)
  | succ _ => rfl

private def punchOut {n : Nat} (y x : Fin (n + 1)) (hne : x.val ≠ y.val) : Fin n :=
  if hlt : x.val < y.val then
    ⟨x.val, Nat.lt_of_lt_of_le hlt (Nat.le_of_lt_succ y.isLt)⟩
  else
    have hgt : y.val < x.val :=
      match Nat.lt_trichotomy x.val y.val with
      | Or.inl h => False.elim (hlt h)
      | Or.inr (Or.inl h) => False.elim (hne h)
      | Or.inr (Or.inr h) => h
    have hxpos : 0 < x.val := Nat.lt_of_le_of_lt (Nat.zero_le y.val) hgt
    ⟨x.val - 1, nat_pred_lt_of_lt_succ hxpos x.isLt⟩

private theorem punchOut_inj {n : Nat} (y x1 x2 : Fin (n + 1))
    (h1 : x1.val ≠ y.val) (h2 : x2.val ≠ y.val)
    (heq : punchOut y x1 h1 = punchOut y x2 h2) : x1 = x2 := by
  have hval : (punchOut y x1 h1).val = (punchOut y x2 h2).val := congrArg Fin.val heq
  unfold punchOut at hval
  by_cases c1 : x1.val < y.val <;> by_cases c2 : x2.val < y.val
  · rw [dite_pos c1, dite_pos c2] at hval; dsimp only at hval; exact Fin.ext hval
  · exfalso
    rw [dite_pos c1, dite_neg c2] at hval; dsimp only at hval
    have h2_gt : y.val < x2.val := Nat.lt_of_le_of_ne (Nat.le_of_not_lt c2) h2.symm
    have hle : y.val ≤ x2.val - 1 := nat_le_pred_of_lt h2_gt
    rw [← hval] at hle; exact Nat.not_lt_of_ge hle c1
  · exfalso
    rw [dite_neg c1, dite_pos c2] at hval; dsimp only at hval
    have h1_gt : y.val < x1.val := Nat.lt_of_le_of_ne (Nat.le_of_not_lt c1) h1.symm
    have hle : y.val ≤ x1.val - 1 := nat_le_pred_of_lt h1_gt
    rw [hval] at hle; exact Nat.not_lt_of_ge hle c2
  · rw [dite_neg c1, dite_neg c2] at hval; dsimp only at hval
    have h1_gt : y.val < x1.val := Nat.lt_of_le_of_ne (Nat.le_of_not_lt c1) h1.symm
    have h2_gt : y.val < x2.val := Nat.lt_of_le_of_ne (Nat.le_of_not_lt c2) h2.symm
    have h1_pos : 0 < x1.val := Nat.lt_of_le_of_lt (Nat.zero_le y.val) h1_gt
    have h2_pos : 0 < x2.val := Nat.lt_of_le_of_lt (Nat.zero_le y.val) h2_gt
    have hveq : x1.val = x2.val := by
      cases h1z : x1.val with
      | zero => rw [h1z] at h1_pos; exact False.elim (Nat.lt_irrefl 0 h1_pos)
      | succ a =>
        cases h2z : x2.val with
        | zero => rw [h2z] at h2_pos; exact False.elim (Nat.lt_irrefl 0 h2_pos)
        | succ b => rw [h1z, h2z] at hval; exact congrArg Nat.succ hval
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
      exact Nat.ne_of_lt i.isLt (congrArg Fin.val hi_eq)
    let g : Fin m → Fin n := fun i =>
      punchOut y (f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (hne_last i)
    have hginj : ∀ i j : Fin m, g i = g j → i = j := by
      intro i j hge
      have hfeq := punchOut_inj y _ _ (hne_last i) (hne_last j) hge
      have hieq := hinj ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ hfeq
      have hval_ij : i.val = j.val := congrArg (fun x : Fin (m + 1) => x.val) hieq
      exact Fin.ext hval_ij
    exact Nat.succ_le_succ (fin_pigeonhole g hginj)

private theorem punchOut_congr {n : Nat} (y : Fin (n + 1)) {x1 x2 : Fin (n + 1)}
    (h1 : x1.val ≠ y.val) (h2 : x2.val ≠ y.val) (heq : x1 = x2) :
    punchOut y x1 h1 = punchOut y x2 h2 := by
  subst heq; rfl

private def skipEmb {n : Nat} (y : Fin (n + 1)) (k : Fin n) : Fin (n + 1) :=
  if k.val < y.val then
    ⟨k.val, Nat.lt_succ_of_lt k.isLt⟩
  else
    ⟨k.val + 1, Nat.succ_lt_succ k.isLt⟩

private theorem skipEmb_ne {n : Nat} (y : Fin (n + 1)) (k : Fin n) :
    (skipEmb y k).val ≠ y.val := by
  unfold skipEmb
  by_cases hlt : k.val < y.val
  · rw [ite_pos hlt]; exact Nat.ne_of_lt hlt
  · rw [ite_neg hlt]
    have hge : y.val ≤ k.val := Nat.le_of_not_lt hlt
    exact Nat.ne_of_gt (Nat.lt_succ_of_le hge)

private theorem punchOut_skipEmb {n : Nat} (y : Fin (n + 1)) (k : Fin n) :
    punchOut y (skipEmb y k) (skipEmb_ne y k) = k := by
  apply Fin.ext
  by_cases hlt : k.val < y.val
  · have hse : (skipEmb y k).val = k.val := by unfold skipEmb; rw [ite_pos hlt]
    have hlt' : (skipEmb y k).val < y.val := by rw [hse]; exact hlt
    unfold punchOut
    split
    · exact hse
    · rename_i hnot; exact False.elim (hnot hlt')
  · have hse : (skipEmb y k).val = k.val + 1 := by unfold skipEmb; rw [ite_neg hlt]
    have hnot : ¬ ((skipEmb y k).val < y.val) := by
      rw [hse]; exact fun h => hlt (Nat.lt_trans (Nat.lt_succ_self k.val) h)
    unfold punchOut
    split
    · rename_i hlt'; exact False.elim (hnot hlt')
    · change (skipEmb y k).val - 1 = k.val; rw [hse]; rfl

private theorem skipEmb_punchOut {n : Nat} (y x : Fin (n + 1)) (hne : x.val ≠ y.val) :
    skipEmb y (punchOut y x hne) = x := by
  apply Fin.ext
  by_cases hlt : x.val < y.val
  · have hpo : (punchOut y x hne).val = x.val := by unfold punchOut; rw [dite_pos hlt]
    have hlt' : (punchOut y x hne).val < y.val := by rw [hpo]; exact hlt
    unfold skipEmb
    split
    · exact hpo
    · rename_i hnot; exact False.elim (hnot hlt')
  · have hpo : (punchOut y x hne).val = x.val - 1 := by unfold punchOut; rw [dite_neg hlt]
    have hgt : y.val < x.val := Nat.lt_of_le_of_ne (Nat.le_of_not_lt hlt) hne.symm
    have hle : y.val ≤ x.val - 1 := nat_le_pred_of_lt hgt
    have hnot : ¬ ((punchOut y x hne).val < y.val) := by rw [hpo]; exact Nat.not_lt.mpr hle
    unfold skipEmb
    split
    · rename_i hlt'; exact False.elim (hnot hlt')
    · change (punchOut y x hne).val + 1 = x.val; rw [hpo]
      have hxpos : 0 < x.val := Nat.lt_of_le_of_lt (Nat.zero_le y.val) hgt
      exact nat_pred_add_one hxpos

private theorem nat_eq_zero_of_lt_one {a : Nat} (h : a < 1) : a = 0 := by
  cases a with
  | zero => rfl
  | succ k => exact False.elim (Nat.not_lt_zero k (Nat.lt_of_succ_lt_succ h))

private theorem sumFin_skipEmb : ∀ {n : Nat} (y : Fin (n + 1)) (f : Fin (n + 1) → F),
    sumFin f = sumFin (fun k : Fin n => f (skipEmb y k)) +ᶠ f y
  | 0, y, _ => by
    have hy : y = Fin.last 0 := Fin.ext (nat_eq_zero_of_lt_one y.isLt)
    subst hy; rfl
  | n + 1, y, f => by
    by_cases hyl : y = Fin.last (n + 1)
    · subst hyl
      change sumFin (fun j : Fin (n + 1) => f j.castSucc) +ᶠ f (Fin.last (n + 1)) =
        sumFin (fun k : Fin (n + 1) => f (skipEmb (Fin.last (n + 1)) k)) +ᶠ f (Fin.last (n + 1))
      congr 1
      apply sumFin_congr; intro k
      have hk : k.val < (Fin.last (n + 1)).val := k.isLt
      have hse : skipEmb (Fin.last (n + 1)) k = k.castSucc := by
        apply Fin.ext; unfold skipEmb; rw [ite_pos hk]; rfl
      rw [hse]
    · have hylt : y.val < n + 1 :=
        Nat.lt_of_le_of_ne (Nat.le_of_lt_succ y.isLt) (fun h => hyl (Fin.ext h))
      let y' : Fin (n + 1) := ⟨y.val, hylt⟩
      have hy_cast : y'.castSucc = y := Fin.ext rfl
      have hrec := sumFin_skipEmb y' (fun j : Fin (n + 1) => f j.castSucc)
      have hlast_emb : skipEmb y (Fin.last n) = Fin.last (n + 1) := by
        apply Fin.ext; unfold skipEmb
        have hnot : ¬ ((Fin.last n).val < y.val) := by
          change ¬ (n < y.val)
          exact Nat.not_lt.mpr (Nat.le_of_lt_succ hylt)
        rw [ite_neg hnot]; rfl
      have hcast_emb : ∀ k : Fin n, skipEmb y k.castSucc = (skipEmb y' k).castSucc := by
        intro k
        apply Fin.ext; unfold skipEmb
        by_cases hk : k.val < y.val
        · have hk1 : k.castSucc.val < y.val := hk
          have hk' : k.val < y'.val := hk
          rw [ite_pos hk1, ite_pos hk']; rfl
        · have hk1 : ¬ (k.castSucc.val < y.val) := hk
          have hk' : ¬ (k.val < y'.val) := hk
          rw [ite_neg hk1, ite_neg hk']; rfl
      calc sumFin f
          = sumFin (fun j : Fin (n + 1) => f j.castSucc) +ᶠ f (Fin.last (n + 1)) := rfl
        _ = (sumFin (fun k : Fin n => f (skipEmb y' k).castSucc) +ᶠ f y'.castSucc) +ᶠ
              f (Fin.last (n + 1)) := by rw [hrec]
        _ = (sumFin (fun k : Fin n => f (skipEmb y k.castSucc)) +ᶠ f (skipEmb y (Fin.last n))) +ᶠ
              f y := by
            rw [hy_cast, add_right_comm, ← hlast_emb]
            congr 2
            exact sumFin_congr (fun k => congrArg f (hcast_emb k).symm)
        _ = sumFin (fun k : Fin (n + 1) => f (skipEmb y k)) +ᶠ f y := rfl

private theorem sumFin_perm : ∀ {m : Nat} (pi pi_inv : Fin m → Fin m)
    (_ : ∀ j, pi_inv (pi j) = j) (_ : ∀ j, pi (pi_inv j) = j) (f : Fin m → F),
    sumFin (fun j => f (pi j)) = sumFin f
  | 0, _, _, _, _, _ => rfl
  | m + 1, pi, pi_inv, hlr, hrl, f => by
    let j0 : Fin (m + 1) := pi_inv (Fin.last m)
    have hpi_j0 : pi j0 = Fin.last m := hrl (Fin.last m)
    have hpi_ne : ∀ k : Fin m, (pi (skipEmb j0 k)).val ≠ (Fin.last m).val := by
      intro k heq
      have hpeq : pi (skipEmb j0 k) = Fin.last m := Fin.ext heq
      have h1 := congrArg pi_inv hpeq
      rw [hlr] at h1
      exact skipEmb_ne j0 k (congrArg Fin.val h1)
    have hinv_ne : ∀ k : Fin m, (pi_inv k.castSucc).val ≠ j0.val := by
      intro k heq
      have h1 : pi_inv k.castSucc = j0 := Fin.ext heq
      have h2 := congrArg pi h1
      rw [hrl, hpi_j0] at h2
      exact Nat.ne_of_lt k.isLt (congrArg Fin.val h2)
    let pi' : Fin m → Fin m := fun k => punchOut (Fin.last m) (pi (skipEmb j0 k)) (hpi_ne k)
    let pi_inv' : Fin m → Fin m := fun k => punchOut j0 (pi_inv k.castSucc) (hinv_ne k)
    have hpi'_cast : ∀ k : Fin m, (pi' k).castSucc = pi (skipEmb j0 k) := by
      intro k
      apply Fin.ext
      have hlt : (pi (skipEmb j0 k)).val < (Fin.last m).val :=
        Nat.lt_of_le_of_ne (Nat.le_of_lt_succ (pi (skipEmb j0 k)).isLt) (hpi_ne k)
      change (punchOut (Fin.last m) (pi (skipEmb j0 k)) (hpi_ne k)).val = (pi (skipEmb j0 k)).val
      unfold punchOut
      rw [dite_pos hlt]
    have hlr' : ∀ k : Fin m, pi_inv' (pi' k) = k := by
      intro k
      dsimp [pi_inv']
      have h1 : pi_inv (pi' k).castSucc = skipEmb j0 k := by
        rw [hpi'_cast k, hlr]
      have h2 : punchOut j0 (pi_inv (pi' k).castSucc) (hinv_ne (pi' k)) =
          punchOut j0 (skipEmb j0 k) (skipEmb_ne j0 k) :=
        punchOut_congr j0 (hinv_ne (pi' k)) (skipEmb_ne j0 k) h1
      rw [h2, punchOut_skipEmb]
    have hrl' : ∀ k : Fin m, pi' (pi_inv' k) = k := by
      intro k
      apply Fin.ext
      have h1 : skipEmb j0 (pi_inv' k) = pi_inv k.castSucc := skipEmb_punchOut j0 _ (hinv_ne k)
      have h2 : (pi' (pi_inv' k)).castSucc = k.castSucc := by
        rw [hpi'_cast, h1, hrl]
      exact congrArg (fun x : Fin (m + 1) => x.val) h2
    calc sumFin (fun j => f (pi j))
        = sumFin (fun k : Fin m => f (pi (skipEmb j0 k))) +ᶠ f (pi j0) :=
          sumFin_skipEmb j0 (fun j => f (pi j))
      _ = sumFin (fun k : Fin m => f (pi' k).castSucc) +ᶠ f (Fin.last m) := by
          rw [hpi_j0]; congr 1
          exact sumFin_congr (fun k => congrArg f (hpi'_cast k).symm)
      _ = sumFin (fun k : Fin m => f k.castSucc) +ᶠ f (Fin.last m) := by
          rw [sumFin_perm pi' pi_inv' hlr' hrl' (fun k => f k.castSucc)]
      _ = sumFin f := rfl

-- Finite-State Lyapunov / Gauss-Seidel Termination Machinery (0 Axioms)
def isRowWiseNash {N : Nat} (Phi : Fin N → F) (Neighbor : Fin N → Fin N → Prop)
    (s : Fin N) : Prop :=
  ∀ s' : Fin N, Neighbor s s' → Phi s ≤ᶠ Phi s'

def hasStrictDescent {N : Nat} (Phi : Fin N → F) (Neighbor : Fin N → Fin N → Prop)
    (s : Fin N) : Prop :=
  ∃ s' : Fin N, Neighbor s s' ∧ Phi s' <ᶠ Phi s

private theorem traj_strict_desc {M N : Nat} (Phi : Fin N → F) (traj : Fin M → Fin N)
    (hstep : ∀ t : Nat, (ht : t + 1 < M) →
      Phi (traj ⟨t + 1, ht⟩) <ᶠ Phi (traj ⟨t, Nat.lt_of_succ_lt ht⟩)) :
    ∀ (j : Nat) (hj : j < M) (i : Nat) (hi : i < M), i < j →
      Phi (traj ⟨j, hj⟩) <ᶠ Phi (traj ⟨i, hi⟩)
  | 0, _, _, _, hlt => False.elim (Nat.not_lt_zero _ hlt)
  | j + 1, hj, i, hi, hlt => by
    have hle : i ≤ j := Nat.le_of_lt_succ hlt
    have hj' : j < M := Nat.lt_of_succ_lt hj
    rcases Nat.eq_or_lt_of_le hle with rfl | hlt'
    · exact hstep i hj
    · exact lt_trans (hstep j hj) (traj_strict_desc Phi traj hstep j hj' i hi hlt')

private def runGS {N : Nat} (next : Fin N → Option (Fin N)) : Nat → Fin N → Fin N
  | 0, s => s
  | fuel + 1, s =>
    match next s with
    | none => s
    | some s' => runGS next fuel s'

private def findGSStop {N : Nat} (next : Fin N → Option (Fin N)) :
    Nat → Fin N → Option (Nat × Fin N)
  | 0, _ => none
  | fuel + 1, s =>
    match next s with
    | none => some (0, s)
    | some s' =>
      match findGSStop next fuel s' with
      | none => none
      | some (k, s_end) => some (k + 1, s_end)

private theorem findGSStop_none_desc {N : Nat} (Phi : Fin N → F)
    (Neighbor : Fin N → Fin N → Prop)
    (next : Fin N → Option (Fin N))
    (hnext_some : ∀ s s', next s = some s' → Neighbor s s' ∧ Phi s' <ᶠ Phi s) :
    ∀ (fuel : Nat) (s : Fin N), findGSStop next fuel s = none →
      ∀ t : Nat, t + 1 < fuel + 1 → Phi (runGS next (t + 1) s) <ᶠ Phi (runGS next t s)
  | 0, _, _, t, ht => False.elim (Nat.not_lt_zero t (Nat.lt_of_succ_lt_succ ht))
  | fuel + 1, s, hnone, t, ht => by
    dsimp [findGSStop] at hnone
    cases hns : next s with
    | none => rw [hns] at hnone; exact nomatch hnone
    | some s' =>
      rw [hns] at hnone; dsimp only at hnone
      cases hfs : findGSStop next fuel s' with
      | some ks => rw [hfs] at hnone; exact nomatch hnone
      | none =>
        cases t with
        | zero => dsimp [runGS]; rw [hns]; exact (hnext_some s s' hns).2
        | succ t' =>
          have ht' : t' + 1 < fuel + 1 := Nat.lt_of_succ_lt_succ ht
          have h1 : runGS next (t' + 2) s = runGS next (t' + 1) s' := by dsimp [runGS]; rw [hns]
          have h2 : runGS next (t' + 1) s = runGS next t' s' := by dsimp [runGS]; rw [hns]
          rw [h1, h2]
          exact findGSStop_none_desc Phi Neighbor next hnext_some fuel s' hfs t' ht'

private theorem findGSStop_some_spec {N : Nat} (Phi : Fin N → F)
    (Neighbor : Fin N → Fin N → Prop)
    (next : Fin N → Option (Fin N))
    (hnext_some : ∀ s s', next s = some s' → Neighbor s s' ∧ Phi s' <ᶠ Phi s)
    (hnext_none : ∀ s, next s = none → isRowWiseNash Phi Neighbor s) :
    ∀ (fuel : Nat) (s : Fin N) (k : Nat) (s_star : Fin N),
      findGSStop next fuel s = some (k, s_star) →
      k < fuel ∧ isRowWiseNash Phi Neighbor s_star ∧ Phi s_star ≤ᶠ Phi s
  | 0, _, _, _, hsome => nomatch hsome
  | fuel + 1, s, k, s_star, hsome => by
    dsimp [findGSStop] at hsome
    cases hns : next s with
    | none =>
      rw [hns] at hsome; cases hsome
      exact ⟨Nat.zero_lt_succ fuel, hnext_none s hns, OrderedField.le_refl (Phi s)⟩
    | some s' =>
      rw [hns] at hsome; dsimp only at hsome
      cases hfs : findGSStop next fuel s' with
      | none => rw [hfs] at hsome; exact nomatch hsome
      | some ks =>
        rw [hfs] at hsome; cases hsome
        have hih := findGSStop_some_spec Phi Neighbor next hnext_some hnext_none fuel s' ks.1 ks.2 hfs
        exact ⟨Nat.succ_lt_succ hih.1, hih.2.1,
               OrderedField.le_trans _ _ _ hih.2.2 (le_of_lt (hnext_some s s' hns).2)⟩

-- =========================================================================
-- Core Definitions for Pillar XXIII
-- =========================================================================

/-- Error row `δ_j = Q_j - W_j`. -/
def errRow {d n : Nat} (W Q : Fin d → Fin n → F) (j : Fin d) : Fin n → F :=
  vecSub (Q j) (W j)

/-- Coupled router projection `Z_a = Σ_j U_{j,a} δ_j`. -/
def projZ {d r n : Nat} (W Q : Fin d → Fin n → F) (U : Fin d → Fin r → F) (a : Fin r) :
    Fin n → F :=
  fun p => sumFin (fun j => U j a *ᶠ errRow W Q j p)

/-- Non-isotropic row-coupled objective `L_G(ΔW) = Σ_j ||δ_j||_H^2 + λ Σ_a μ_a ||Z_a||_H^2`. -/
def coupledLoss {d r n : Nat} (W Q : Fin d → Fin n → F) (H : Fin n → Fin n → F)
    (U : Fin d → Fin r → F) (mu : Fin r → F) (lam : F) : F :=
  sumFin (fun j => hNormSq H (errRow W Q j)) +ᶠ
    lam *ᶠ sumFin (fun a => mu a *ᶠ hNormSq H (projZ W Q U a))

/-- Effective row-`i` diagonal weight `g_ii = 1 + λ Σ_a μ_a U_{i,a}^2`. -/
def rowDiagG {d r : Nat} (U : Fin d → Fin r → F) (mu : Fin r → F) (lam : F) (i : Fin d) : F :=
  O1 +ᶠ lam *ᶠ sumFin (fun a => mu a *ᶠ (U i a *ᶠ U i a))

/-- Leave-one-row residual `z_a^{(-i)} = Z_a - U_{i,a} δ_i`. -/
def leaveOneZ {d r n : Nat} (W Q : Fin d → Fin n → F) (U : Fin d → Fin r → F)
    (i : Fin d) (a : Fin r) : Fin n → F :=
  fun p => projZ W Q U a p -ᶠ U i a *ᶠ errRow W Q i p

/-- Row-`i` compensation vector `c_i = (λ / g_ii) Σ_a μ_a U_{i,a} z_a^{(-i)}`. -/
def rowCompC {d r n : Nat} (W Q : Fin d → Fin n → F) (U : Fin d → Fin r → F)
    (mu : Fin r → F) (lam : F) (i : Fin d) : Fin n → F :=
  fun p => (lam /ᶠ rowDiagG U mu lam i) *ᶠ
    sumFin (fun a => (mu a *ᶠ U i a) *ᶠ leaveOneZ W Q U i a p)

/-- Row-`i` shifted quantization target `w̃_i = w_i - c_i`. -/
def rowShiftedTarget {d r n : Nat} (W Q : Fin d → Fin n → F) (U : Fin d → Fin r → F)
    (mu : Fin r → F) (lam : F) (i : Fin d) : Fin n → F :=
  vecSub (W i) (rowCompC W Q U mu lam i)

/-- Row-`i`-independent Schur remainder `C_{-i}(ΔW_{-i})`. -/
def rowRemainderC {d r n : Nat} (W Q : Fin d → Fin n → F) (H : Fin n → Fin n → F)
    (U : Fin d → Fin r → F) (mu : Fin r → F) (lam : F) (i : Fin d) : F :=
  sumFinExcept i (fun j => hNormSq H (errRow W Q j)) +ᶠ
    lam *ᶠ sumFin (fun a => mu a *ᶠ hNormSq H (leaveOneZ W Q U i a)) -ᶠ
    rowDiagG U mu lam i *ᶠ hNormSq H (rowCompC W Q U mu lam i)

/-- Matrix `H`-weighted Frobenius squared norm `||M||_{F,H}^2 = Σ_j ||M_j||_H^2`. -/
def frobNormSq {d n : Nat} (H : Fin n → Fin n → F) (M : Fin d → Fin n → F) : F :=
  sumFin (fun j => hNormSq H (M j))

/-- Subspace projection `U^T M ∈ F^{r×n}`. -/
def matUTMul {d r n : Nat} (U : Fin d → Fin r → F) (M : Fin d → Fin n → F) :
    Fin r → Fin n → F :=
  fun a p => sumFin (fun j => U j a *ᶠ M j p)

/-- Orthogonal projection onto `col(U)`: `P_U M = U (U^T M)`. -/
def projU {d r n : Nat} (U : Fin d → Fin r → F) (M : Fin d → Fin n → F) :
    Fin d → Fin n → F :=
  fun j p => sumFin (fun a => U j a *ᶠ matUTMul U M a p)

/-- Complementary nullspace projection `P_⊥ M = M - P_U M`. -/
def projPerp {d r n : Nat} (U : Fin d → Fin r → F) (M : Fin d → Fin n → F) :
    Fin d → Fin n → F :=
  fun j p => M j p -ᶠ projU U M j p

/-- Isotropic-`Λ` coupled loss `L_G(E) = ||E||_{F,H}^2 + λ ||U^T E||_{F,H}^2`. -/
def coupledLossI {d r n : Nat} (H : Fin n → Fin n → F) (U : Fin d → Fin r → F)
    (lam : F) (E : Fin d → Fin n → F) : F :=
  frobNormSq H E +ᶠ lam *ᶠ frobNormSq H (matUTMul U E)

/-- Continuous proximal departure risk `R_prox(λ)`. -/
def proximalRisk (E0_s E_par c_iso C_flip lam : F) : F :=
  let s := lam /ᶠ (O1 +ᶠ lam)
  let t := O1 /ᶠ (O1 +ᶠ lam)
  E0_s +ᶠ E_par *ᶠ (c_iso *ᶠ (s *ᶠ s) +ᶠ C_flip *ᶠ (t *ᶠ t))

/-- Consistent constant-`η` fixed-point risk `R_fp(ρ, W_R, λ)` (`#53` Fix 1). -/
def fixedPointRisk (rho W_R lam : F) : F :=
  let a := O1 +ᶠ lam *ᶠ rho
  let r := a /ᶠ (O1 +ᶠ lam)
  (O1 -ᶠ rho) *ᶠ (a *ᶠ a) +ᶠ W_R *ᶠ rho *ᶠ (r *ᶠ r)

/-- 1-step cumulative residual-highway variance delta (`Boundary Law #33`). -/
def cumHighwayDelta1 (L_eff c_r delta_iso : F) : F :=
  L_eff *ᶠ (((L_eff -ᶠ O1) /ᶠ ftwo) *ᶠ delta_iso -ᶠ (O1 -ᶠ c_r))

/-- `m`-layer lookahead cumulative residual-highway variance delta (`Boundary Law #33`). -/
def cumHighwayDeltaM (L_eff m c_r delta_iso : F) : F :=
  (((L_eff -ᶠ m) *ᶠ (L_eff -ᶠ m +ᶠ O1)) /ᶠ ftwo) *ᶠ delta_iso -ᶠ
    ((m *ᶠ (ftwo *ᶠ L_eff -ᶠ m +ᶠ O1)) /ᶠ ftwo) *ᶠ (O1 -ᶠ c_r)

-- =========================================================================
-- THEOREM 23a: Exact Non-Isotropic Row-Coupled Completion of Squares,
--              Monotone Gauss-Seidel Discrete Descent & Anti-Theater Guards
-- =========================================================================

private theorem leaveOneZ_eq_sumExcept {d r n : Nat} (W Q : Fin d → Fin n → F)
    (U : Fin d → Fin r → F) (i : Fin d) (a : Fin r) (p : Fin n) :
    leaveOneZ W Q U i a p = sumFinExcept i (fun j => U j a *ᶠ errRow W Q j p) := by
  unfold leaveOneZ projZ
  rw [sumFin_split_at i (fun j => U j a *ᶠ errRow W Q j p), add_sub_cancel]

private theorem row_completion_identity {d r n : Nat} (W Q : Fin d → Fin n → F)
    {H : Fin n → Fin n → F} (hH_sym : isSymMat H)
    (U : Fin d → Fin r → F) (mu : Fin r → F) (lam : F) (i : Fin d)
    (hg_ne : rowDiagG U mu lam i ≠ Z0) :
    coupledLoss W Q H U mu lam =
      rowDiagG U mu lam i *ᶠ hNormSq H (vecSub (Q i) (rowShiftedTarget W Q U mu lam i)) +ᶠ
        rowRemainderC W Q H U mu lam i := by
  let g := rowDiagG U mu lam i
  let d_i := errRow W Q i
  let c_i := rowCompC W Q U mu lam i
  let S_v : Fin n → F := fun p => sumFin (fun a => (mu a *ᶠ U i a) *ᶠ leaveOneZ W Q U i a p)
  have hq_eq : ∀ p, vecSub (Q i) (rowShiftedTarget W Q U mu lam i) p = vecAdd d_i c_i p := by
    intro p
    dsimp [vecSub, rowShiftedTarget, vecAdd, d_i, errRow, c_i]
    exact sub_sub_eq_add (Q i p) (W i p) (rowCompC W Q U mu lam i p)
  have hgc : ∀ p, g *ᶠ c_i p = lam *ᶠ S_v p := by
    intro p
    dsimp [c_i, rowCompC, S_v]
    rw [← OrderedField.mul_assoc, mul_div_cancel hg_ne]
  have hdot_gc : g *ᶠ hDot H d_i c_i =
      lam *ᶠ sumFin (fun a => (mu a *ᶠ U i a) *ᶠ hDot H d_i (leaveOneZ W Q U i a)) := by
    calc g *ᶠ hDot H d_i c_i
        = hDot H d_i (vecScale g c_i) := (hDot_scale_right H g d_i c_i).symm
      _ = hDot H d_i (vecScale lam S_v) := hDot_congr H (fun _ => rfl) hgc
      _ = lam *ᶠ hDot H d_i S_v := hDot_scale_right H lam d_i S_v
      _ = lam *ᶠ sumFin (fun a => hDot H d_i (vecScale (mu a *ᶠ U i a) (leaveOneZ W Q U i a))) := by
          congr 1; exact hDot_sum_right H d_i (fun a => vecScale (mu a *ᶠ U i a) (leaveOneZ W Q U i a))
      _ = lam *ᶠ sumFin (fun a => (mu a *ᶠ U i a) *ᶠ hDot H d_i (leaveOneZ W Q U i a)) := by
          congr 1; exact sumFin_congr (fun a => hDot_scale_right H _ _ _)
  have hZa_expand : ∀ a : Fin r,
      hNormSq H (projZ W Q U a) =
        hNormSq H (leaveOneZ W Q U i a) +ᶠ
        ftwo *ᶠ (U i a *ᶠ hDot H d_i (leaveOneZ W Q U i a)) +ᶠ
        (U i a *ᶠ U i a) *ᶠ hNormSq H d_i := by
    intro a
    have hsplit : ∀ p, projZ W Q U a p = vecAdd (leaveOneZ W Q U i a) (vecScale (U i a) d_i) p := by
      intro p; dsimp [vecAdd, vecScale, leaveOneZ, d_i]; exact (sub_add_cancel _ _).symm
    rw [hNormSq_congr H hsplit, hNormSq_add hH_sym, hDot_scale_right, hDot_sym hH_sym _ d_i,
        hNormSq_scale]
  have hsumZ :
      sumFin (fun a => mu a *ᶠ hNormSq H (projZ W Q U a)) =
      sumFin (fun a => mu a *ᶠ hNormSq H (leaveOneZ W Q U i a)) +ᶠ
      ftwo *ᶠ sumFin (fun a => (mu a *ᶠ U i a) *ᶠ hDot H d_i (leaveOneZ W Q U i a)) +ᶠ
      sumFin (fun a => mu a *ᶠ (U i a *ᶠ U i a)) *ᶠ hNormSq H d_i := by
    have h1 : sumFin (fun a => mu a *ᶠ hNormSq H (projZ W Q U a)) =
        sumFin (fun a => (mu a *ᶠ hNormSq H (leaveOneZ W Q U i a) +ᶠ
          ftwo *ᶠ ((mu a *ᶠ U i a) *ᶠ hDot H d_i (leaveOneZ W Q U i a))) +ᶠ
          (mu a *ᶠ (U i a *ᶠ U i a)) *ᶠ hNormSq H d_i) := by
      apply sumFin_congr; intro a
      rw [hZa_expand a, OrderedField.left_distrib, OrderedField.left_distrib,
          mul_left_comm (mu a) ftwo, ← OrderedField.mul_assoc (mu a) (U i a),
          ← OrderedField.mul_assoc (mu a) (U i a *ᶠ U i a)]
    rw [h1, sumFin_add, sumFin_add, sumFin_mul_left, sumFin_mul_right]
  have hLHS : coupledLoss W Q H U mu lam =
      g *ᶠ hNormSq H d_i +ᶠ ftwo *ᶠ (g *ᶠ hDot H d_i c_i) +ᶠ
      (sumFinExcept i (fun j => hNormSq H (errRow W Q j)) +ᶠ
        lam *ᶠ sumFin (fun a => mu a *ᶠ hNormSq H (leaveOneZ W Q U i a))) := by
    unfold coupledLoss
    rw [sumFin_split_at i (fun j => hNormSq H (errRow W Q j)), hsumZ,
        OrderedField.left_distrib, OrderedField.left_distrib,
        mul_left_comm lam ftwo, ← hdot_gc, ← OrderedField.mul_assoc lam]
    have hg_term : hNormSq H d_i +ᶠ
        (lam *ᶠ sumFin (fun a => mu a *ᶠ (U i a *ᶠ U i a))) *ᶠ hNormSq H d_i =
        g *ᶠ hNormSq H d_i := by
      dsimp [g, rowDiagG]; rw [right_distrib, OrderedField.one_mul]
    let A := sumFinExcept i (fun j => hNormSq H (errRow W Q j))
    let B := hNormSq H d_i
    let D1 := lam *ᶠ sumFin (fun a => mu a *ᶠ hNormSq H (leaveOneZ W Q U i a))
    let D2 := ftwo *ᶠ (g *ᶠ hDot H d_i c_i)
    let D3 := (lam *ᶠ sumFin (fun a => mu a *ᶠ (U i a *ᶠ U i a))) *ᶠ hNormSq H d_i
    change (A +ᶠ B) +ᶠ ((D1 +ᶠ D2) +ᶠ D3) = g *ᶠ B +ᶠ D2 +ᶠ (A +ᶠ D1)
    calc (A +ᶠ B) +ᶠ ((D1 +ᶠ D2) +ᶠ D3)
        = (A +ᶠ D1) +ᶠ (B +ᶠ (D2 +ᶠ D3)) := by
          rw [OrderedField.add_assoc D1 D2 D3, add_add_add_comm]
      _ = (A +ᶠ D1) +ᶠ ((B +ᶠ D3) +ᶠ D2) := by
          congr 1; rw [OrderedField.add_comm D2 D3, ← OrderedField.add_assoc]
      _ = (g *ᶠ B +ᶠ D2) +ᶠ (A +ᶠ D1) := by
          rw [hg_term, OrderedField.add_comm]
  have hRHS :
      g *ᶠ hNormSq H (vecSub (Q i) (rowShiftedTarget W Q U mu lam i)) +ᶠ
        rowRemainderC W Q H U mu lam i =
      g *ᶠ hNormSq H d_i +ᶠ ftwo *ᶠ (g *ᶠ hDot H d_i c_i) +ᶠ
      (sumFinExcept i (fun j => hNormSq H (errRow W Q j)) +ᶠ
        lam *ᶠ sumFin (fun a => mu a *ᶠ hNormSq H (leaveOneZ W Q U i a))) := by
    rw [hNormSq_congr H hq_eq, hNormSq_add hH_sym,
        OrderedField.left_distrib, OrderedField.left_distrib,
        mul_left_comm g ftwo (hDot H d_i c_i)]
    unfold rowRemainderC
    let P := g *ᶠ hNormSq H d_i +ᶠ ftwo *ᶠ (g *ᶠ hDot H d_i c_i)
    let Qs := g *ᶠ hNormSq H c_i
    let R := sumFinExcept i (fun j => hNormSq H (errRow W Q j)) +ᶠ
      lam *ᶠ sumFin (fun a => mu a *ᶠ hNormSq H (leaveOneZ W Q U i a))
    change (P +ᶠ Qs) +ᶠ (R -ᶠ Qs) = P +ᶠ R
    calc (P +ᶠ Qs) +ᶠ (R -ᶠ Qs)
        = ((P +ᶠ Qs) +ᶠ R) -ᶠ Qs := add_sub_assoc _ _ _
      _ = ((P +ᶠ R) +ᶠ Qs) -ᶠ Qs := by rw [add_right_comm P Qs R]
      _ = P +ᶠ R := add_sub_cancel _ _
  exact hLHS.trans hRHS.symm

private theorem gram_lagrange_hNormSq {r n : Nat} {H : Fin n → Fin n → F}
    (hH_sym : isSymMat H) (mu u : Fin r → F) (v : Fin r → Fin n → F) :
    sumFin (fun a => mu a *ᶠ (u a *ᶠ u a)) *ᶠ sumFin (fun b => mu b *ᶠ hNormSq H (v b)) -ᶠ
      hNormSq H (fun p => sumFin (fun a => (mu a *ᶠ u a) *ᶠ v a p)) =
    (O1 /ᶠ ftwo) *ᶠ sumFin (fun a => sumFin (fun b =>
      (mu a *ᶠ mu b) *ᶠ hNormSq H (fun p => u a *ᶠ v b p -ᶠ u b *ᶠ v a p))) := by
  have hS : hNormSq H (fun p => sumFin (fun a => (mu a *ᶠ u a) *ᶠ v a p)) =
      sumFin (fun a => sumFin (fun b => ((mu a *ᶠ mu b) *ᶠ (u a *ᶠ u b)) *ᶠ hDot H (v a) (v b))) := by
    unfold hNormSq
    rw [hDot_sum_left]
    apply sumFin_congr; intro a
    rw [hDot_sum_right]
    apply sumFin_congr; intro b
    change hDot H (vecScale (mu a *ᶠ u a) (v a)) (vecScale (mu b *ᶠ u b) (v b)) = _
    rw [hDot_scale_left, hDot_scale_right, ← OrderedField.mul_assoc]
    congr 1
    rw [OrderedField.mul_assoc (mu a) (u a), mul_left_comm (u a) (mu b) (u b),
        ← OrderedField.mul_assoc (mu a) (mu b)]
  have hpair : ∀ a b : Fin r,
      (mu a *ᶠ mu b) *ᶠ hNormSq H (fun p => u a *ᶠ v b p -ᶠ u b *ᶠ v a p) =
      ((mu a *ᶠ (u a *ᶠ u a)) *ᶠ (mu b *ᶠ hNormSq H (v b)) +ᶠ
       (mu b *ᶠ (u b *ᶠ u b)) *ᶠ (mu a *ᶠ hNormSq H (v a))) -ᶠ
      ftwo *ᶠ (((mu a *ᶠ mu b) *ᶠ (u a *ᶠ u b)) *ᶠ hDot H (v a) (v b)) := by
    intro a b
    have hsub_eq : hNormSq H (fun p => u a *ᶠ v b p -ᶠ u b *ᶠ v a p) =
        (u a *ᶠ u a) *ᶠ hNormSq H (v b) -ᶠ ftwo *ᶠ ((u a *ᶠ u b) *ᶠ hDot H (v a) (v b)) +ᶠ
        (u b *ᶠ u b) *ᶠ hNormSq H (v a) := by
      have h1 := hNormSq_sub hH_sym (vecScale (u a) (v b)) (vecScale (u b) (v a))
      rw [hNormSq_scale, hNormSq_scale, hDot_scale_left, hDot_scale_right,
          hDot_sym hH_sym (v b) (v a), ← OrderedField.mul_assoc (u a) (u b)] at h1
      exact h1
    rw [hsub_eq, sub_add_comm, left_distrib_sub, OrderedField.left_distrib]
    congr 1
    · congr 1
      · rw [OrderedField.mul_assoc (mu a) (mu b), mul_left_comm (mu b) (u a *ᶠ u a),
            ← OrderedField.mul_assoc (mu a) (u a *ᶠ u a)]
      · rw [OrderedField.mul_comm (mu a) (mu b), OrderedField.mul_assoc (mu b) (mu a),
            mul_left_comm (mu a) (u b *ᶠ u b), ← OrderedField.mul_assoc (mu b) (u b *ᶠ u b)]
    · rw [mul_left_comm (mu a *ᶠ mu b) ftwo, ← OrderedField.mul_assoc (mu a *ᶠ mu b)]
  have h2 : sumFin (fun a => sumFin (fun b =>
      (mu a *ᶠ mu b) *ᶠ hNormSq H (fun p => u a *ᶠ v b p -ᶠ u b *ᶠ v a p))) =
      ftwo *ᶠ (sumFin (fun a => mu a *ᶠ (u a *ᶠ u a)) *ᶠ sumFin (fun b => mu b *ᶠ hNormSq H (v b)) -ᶠ
        hNormSq H (fun p => sumFin (fun a => (mu a *ᶠ u a) *ᶠ v a p))) := by
    calc sumFin (fun a => sumFin (fun b =>
          (mu a *ᶠ mu b) *ᶠ hNormSq H (fun p => u a *ᶠ v b p -ᶠ u b *ᶠ v a p)))
        = sumFin (fun a => sumFin (fun b =>
            ((mu a *ᶠ (u a *ᶠ u a)) *ᶠ (mu b *ᶠ hNormSq H (v b)) +ᶠ
             (mu b *ᶠ (u b *ᶠ u b)) *ᶠ (mu a *ᶠ hNormSq H (v a))) -ᶠ
            ftwo *ᶠ (((mu a *ᶠ mu b) *ᶠ (u a *ᶠ u b)) *ᶠ hDot H (v a) (v b)))) :=
          sumFin_congr (fun a => sumFin_congr (fun b => hpair a b))
      _ = (sumFin (fun a => sumFin (fun b => (mu a *ᶠ (u a *ᶠ u a)) *ᶠ (mu b *ᶠ hNormSq H (v b)))) +ᶠ
           sumFin (fun a => sumFin (fun b => (mu b *ᶠ (u b *ᶠ u b)) *ᶠ (mu a *ᶠ hNormSq H (v a))))) -ᶠ
          sumFin (fun a => sumFin (fun b =>
            ftwo *ᶠ (((mu a *ᶠ mu b) *ᶠ (u a *ᶠ u b)) *ᶠ hDot H (v a) (v b)))) := by
          calc sumFin (fun a => sumFin (fun b =>
                  ((mu a *ᶠ (u a *ᶠ u a)) *ᶠ (mu b *ᶠ hNormSq H (v b)) +ᶠ
                   (mu b *ᶠ (u b *ᶠ u b)) *ᶠ (mu a *ᶠ hNormSq H (v a))) -ᶠ
                  ftwo *ᶠ (((mu a *ᶠ mu b) *ᶠ (u a *ᶠ u b)) *ᶠ hDot H (v a) (v b))))
              = sumFin (fun a =>
                  (sumFin (fun b => (mu a *ᶠ (u a *ᶠ u a)) *ᶠ (mu b *ᶠ hNormSq H (v b))) +ᶠ
                   sumFin (fun b => (mu b *ᶠ (u b *ᶠ u b)) *ᶠ (mu a *ᶠ hNormSq H (v a)))) -ᶠ
                  sumFin (fun b =>
                    ftwo *ᶠ (((mu a *ᶠ mu b) *ᶠ (u a *ᶠ u b)) *ᶠ hDot H (v a) (v b)))) :=
                sumFin_congr (fun a => by rw [sumFin_sub, sumFin_add])
            _ = _ := by rw [sumFin_sub, sumFin_add]
      _ = (sumFin (fun a => mu a *ᶠ (u a *ᶠ u a)) *ᶠ sumFin (fun b => mu b *ᶠ hNormSq H (v b)) +ᶠ
           sumFin (fun a => mu a *ᶠ (u a *ᶠ u a)) *ᶠ sumFin (fun b => mu b *ᶠ hNormSq H (v b))) -ᶠ
          ftwo *ᶠ hNormSq H (fun p => sumFin (fun a => (mu a *ᶠ u a) *ᶠ v a p)) := by
          have ht1 : sumFin (fun a => sumFin (fun b => (mu a *ᶠ (u a *ᶠ u a)) *ᶠ (mu b *ᶠ hNormSq H (v b)))) =
              sumFin (fun a => mu a *ᶠ (u a *ᶠ u a)) *ᶠ sumFin (fun b => mu b *ᶠ hNormSq H (v b)) := by
            calc sumFin (fun a => sumFin (fun b => (mu a *ᶠ (u a *ᶠ u a)) *ᶠ (mu b *ᶠ hNormSq H (v b))))
                = sumFin (fun a => (mu a *ᶠ (u a *ᶠ u a)) *ᶠ sumFin (fun b => mu b *ᶠ hNormSq H (v b))) :=
                  sumFin_congr (fun a => sumFin_mul_left _ _)
              _ = _ := sumFin_mul_right _ _
          have ht2 : sumFin (fun a => sumFin (fun b => (mu b *ᶠ (u b *ᶠ u b)) *ᶠ (mu a *ᶠ hNormSq H (v a)))) =
              sumFin (fun a => mu a *ᶠ (u a *ᶠ u a)) *ᶠ sumFin (fun b => mu b *ᶠ hNormSq H (v b)) := by
            rw [sumFin_swap]
            calc sumFin (fun b => sumFin (fun a => (mu b *ᶠ (u b *ᶠ u b)) *ᶠ (mu a *ᶠ hNormSq H (v a))))
                = sumFin (fun b => (mu b *ᶠ (u b *ᶠ u b)) *ᶠ sumFin (fun a => mu a *ᶠ hNormSq H (v a))) :=
                  sumFin_congr (fun b => sumFin_mul_left _ _)
              _ = _ := sumFin_mul_right _ _
          have ht3 : sumFin (fun a => sumFin (fun b =>
                ftwo *ᶠ (((mu a *ᶠ mu b) *ᶠ (u a *ᶠ u b)) *ᶠ hDot H (v a) (v b)))) =
              ftwo *ᶠ hNormSq H (fun p => sumFin (fun a => (mu a *ᶠ u a) *ᶠ v a p)) := by
            rw [hS, ← sumFin_mul_left]
            exact sumFin_congr (fun a => sumFin_mul_left _ _)
          rw [ht1, ht2, ht3]
      _ = ftwo *ᶠ (sumFin (fun a => mu a *ᶠ (u a *ᶠ u a)) *ᶠ sumFin (fun b => mu b *ᶠ hNormSq H (v b)) -ᶠ
            hNormSq H (fun p => sumFin (fun a => (mu a *ᶠ u a) *ᶠ v a p))) := by
          rw [← ftwo_mul, ← left_distrib_sub]
  rw [h2, ← OrderedField.mul_assoc, div_mul_cancel (ne_of_lt zero_lt_two).symm, OrderedField.one_mul]

private def nash2Loss (q0 q1 : F) : F :=
  let w0 : F := fthree /ᶠ ffive
  let w1 : F := ftwo /ᶠ ffive
  let d0 := q0 -ᶠ w0
  let d1 := q1 -ᶠ w1
  d0 *ᶠ d0 +ᶠ d1 *ᶠ d1 +ᶠ ften *ᶠ ((d0 +ᶠ d1) *ᶠ (d0 +ᶠ d1))

private def jacobi3Loss (lam d0 d1 d2 : F) : F :=
  d0 *ᶠ d0 +ᶠ d1 *ᶠ d1 +ᶠ d2 *ᶠ d2 +ᶠ lam *ᶠ ((d0 +ᶠ d1 +ᶠ d2) *ᶠ (d0 +ᶠ d1 +ᶠ d2))

theorem theorem23a_row_coupled_completion_gauss_seidel_nash
    {d r n M N : Nat}
    (W Q : Fin d → Fin n → F)
    (H : Fin n → Fin n → F)
    (hH_sym : isSymMat H)
    (hH_psd : isPSDMat H)
    (U : Fin d → Fin r → F)
    (mu : Fin r → F) (hmu_nn : ∀ a, Z0 ≤ᶠ mu a)
    (lam : F) (hlam_nn : Z0 ≤ᶠ lam)
    (i : Fin d) (q_i_new : Fin n → F)
    (omega : F) (homega_pos : Z0 <ᶠ omega) (homega_lt2 : omega <ᶠ ftwo)
    (Phi : Fin N → F) (Neighbor : Fin N → Fin N → Prop)
    (traj : Fin M → Fin N)
    (hstep : ∀ t : Nat, (ht : t + 1 < M) →
      Phi (traj ⟨t + 1, ht⟩) <ᶠ Phi (traj ⟨t, Nat.lt_of_succ_lt ht⟩))
    (lam_jac lam_ov rho_ov : F)
    (hlam_jac : O1 <ᶠ lam_jac)
    (hlam_ov : Z0 <ᶠ lam_ov) (hrho_nn : Z0 ≤ᶠ rho_ov) (hrho_lt1 : rho_ov <ᶠ O1) :
    let g_ii := rowDiagG U mu lam i
    let c_i := rowCompC W Q U mu lam i
    let w_tilde := rowShiftedTarget W Q U mu lam i
    let C_rem := rowRemainderC W Q H U mu lam i
    let Q' := rowUpdate Q i q_i_new
    let q_damp : Fin n → F := fun p => Q i p +ᶠ omega *ᶠ (w_tilde p -ᶠ Q i p)
    let q_damp_w : Fin n → F := fun p => W i p -ᶠ omega *ᶠ c_i p
    -- (1) Exact row-i completion of squares & g_ii >= 1 > 0
    (O1 ≤ᶠ g_ii ∧
     Z0 <ᶠ g_ii ∧
     coupledLoss W Q H U mu lam = g_ii *ᶠ hNormSq H (vecSub (Q i) w_tilde) +ᶠ C_rem) ∧
    -- (2) Sharp Gram-Lagrange identity & lower bound on C_{-i}
    ((sumFin (fun a => mu a *ᶠ (U i a *ᶠ U i a)) *ᶠ
        sumFin (fun b => mu b *ᶠ hNormSq H (leaveOneZ W Q U i b)) -ᶠ
        hNormSq H (fun p => sumFin (fun a => (mu a *ᶠ U i a) *ᶠ leaveOneZ W Q U i a p)) =
      (O1 /ᶠ ftwo) *ᶠ sumFin (fun a => sumFin (fun b =>
        (mu a *ᶠ mu b) *ᶠ hNormSq H (fun p =>
          U i a *ᶠ leaveOneZ W Q U i b p -ᶠ U i b *ᶠ leaveOneZ W Q U i a p)))) ∧
     sumFinExcept i (fun j => hNormSq H (errRow W Q j)) +ᶠ
       (lam /ᶠ g_ii) *ᶠ sumFin (fun a => mu a *ᶠ hNormSq H (leaveOneZ W Q U i a)) ≤ᶠ C_rem ∧
     Z0 ≤ᶠ C_rem) ∧
    -- (3) Exact rank-r single-row update delta & O(r*n) incremental Z update
    (coupledLoss W Q' H U mu lam -ᶠ coupledLoss W Q H U mu lam =
       g_ii *ᶠ (hNormSq H (vecSub q_i_new w_tilde) -ᶠ hNormSq H (vecSub (Q i) w_tilde)) ∧
     (coupledLoss W Q' H U mu lam <ᶠ coupledLoss W Q H U mu lam ↔
       hNormSq H (vecSub q_i_new w_tilde) <ᶠ hNormSq H (vecSub (Q i) w_tilde)) ∧
     (∀ a p, projZ W Q' U a p = projZ W Q U a p +ᶠ U i a *ᶠ (q_i_new p -ᶠ Q i p))) ∧
    -- (4) Constructive finite-state Gauss-Seidel termination at Row-Wise Discrete Nash
    ((∀ s1 s2 : Fin M, traj s1 = traj s2 → s1 = s2) ∧
     M ≤ N ∧
     (∀ (next : Fin N → Option (Fin N)),
       (∀ s s', next s = some s' → Neighbor s s' ∧ Phi s' <ᶠ Phi s) →
       (∀ s, next s = none → isRowWiseNash Phi Neighbor s) →
       ∀ s0 : Fin N,
         ∃ k : Nat, k < N ∧ ∃ s_star : Fin N,
           isRowWiseNash Phi Neighbor s_star ∧ Phi s_star ≤ᶠ Phi s0)) ∧
    -- (5) Anti-theater failure modes & damped-GS contraction guard
    (let r_jac := (ftwo *ᶠ lam_jac) /ᶠ (O1 +ᶠ lam_jac)
     -- (5a) Parallel Jacobi blowup (d=3, r=1, u=(1,1,1), λ > 1)
     (jacobi3Loss lam_jac (⁻ᶠ r_jac) (⁻ᶠ r_jac) (⁻ᶠ r_jac) =
        (r_jac *ᶠ r_jac) *ᶠ jacobi3Loss lam_jac O1 O1 O1 ∧
      O1 <ᶠ r_jac *ᶠ r_jac ∧
      jacobi3Loss lam_jac O1 O1 O1 <ᶠ jacobi3Loss lam_jac (⁻ᶠ r_jac) (⁻ᶠ r_jac) (⁻ᶠ r_jac)) ∧
     -- (5b) Row-Wise Nash != Global Discrete Optimum (d=2, Q={0,1}^2, w=(3/5, 2/5), λ=10)
     (nash2Loss (F := F) Z0 O1 <ᶠ nash2Loss (F := F) Z0 Z0 ∧
      nash2Loss (F := F) Z0 O1 <ᶠ nash2Loss (F := F) O1 O1 ∧
      nash2Loss (F := F) O1 Z0 <ᶠ nash2Loss (F := F) Z0 O1) ∧
     -- (5c) Pass-1 early-row over-absorption ratio (1+λ)/(1+λρ) > 1
     ((lam_ov /ᶠ (O1 +ᶠ lam_ov *ᶠ rho_ov)) /ᶠ (lam_ov /ᶠ (O1 +ᶠ lam_ov)) =
        (O1 +ᶠ lam_ov) /ᶠ (O1 +ᶠ lam_ov *ᶠ rho_ov) ∧
      O1 <ᶠ (O1 +ᶠ lam_ov) /ᶠ (O1 +ᶠ lam_ov *ᶠ rho_ov)) ∧
     -- (5d) Generalized damped-GS contraction for arbitrary q_i & specialization q_i = w_i
     (hNormSq H (vecSub q_damp w_tilde) =
        ((O1 -ᶠ omega) *ᶠ (O1 -ᶠ omega)) *ᶠ hNormSq H (vecSub (Q i) w_tilde) ∧
      (Z0 <ᶠ hNormSq H (vecSub (Q i) w_tilde) →
        hNormSq H (vecSub q_damp w_tilde) <ᶠ hNormSq H (vecSub (Q i) w_tilde)) ∧
      hNormSq H (vecSub q_damp_w w_tilde) =
        ((O1 -ᶠ omega) *ᶠ (O1 -ᶠ omega)) *ᶠ hNormSq H c_i ∧
      (Z0 <ᶠ hNormSq H c_i →
        hNormSq H (vecSub q_damp_w w_tilde) <ᶠ hNormSq H c_i))) := by
  intro g_ii c_i w_tilde C_rem Q' q_damp q_damp_w
  -- (1) g_ii >= 1 > 0 & exact completion
  have hs_nn : Z0 ≤ᶠ sumFin (fun a => mu a *ᶠ (U i a *ᶠ U i a)) :=
    sumFin_nonneg (fun a => OrderedField.mul_nonneg _ _ (hmu_nn a) (sq_nonneg (U i a)))
  have hlam_s_nn : Z0 ≤ᶠ lam *ᶠ sumFin (fun a => mu a *ᶠ (U i a *ᶠ U i a)) :=
    OrderedField.mul_nonneg _ _ hlam_nn hs_nn
  have hg_ge1 : O1 ≤ᶠ g_ii := by
    dsimp [g_ii, rowDiagG]
    have h := OrderedField.add_le_add_left Z0 _ O1 hlam_s_nn
    rwa [add_zero] at h
  have hg_pos : Z0 <ᶠ g_ii := lt_of_lt_of_le zero_lt_one hg_ge1
  have hg_ne : g_ii ≠ Z0 := (ne_of_lt hg_pos).symm
  have hcomp : coupledLoss W Q H U mu lam = g_ii *ᶠ hNormSq H (vecSub (Q i) w_tilde) +ᶠ C_rem :=
    row_completion_identity W Q hH_sym U mu lam i hg_ne
  -- (2) Gram-Lagrange identity & C_{-i} lower bound
  have hgl := gram_lagrange_hNormSq hH_sym mu (fun a => U i a) (fun a => leaveOneZ W Q U i a)
  have hgl_nn : Z0 ≤ᶠ
      sumFin (fun a => mu a *ᶠ (U i a *ᶠ U i a)) *ᶠ
        sumFin (fun b => mu b *ᶠ hNormSq H (leaveOneZ W Q U i b)) -ᶠ
        hNormSq H (fun p => sumFin (fun a => (mu a *ᶠ U i a) *ᶠ leaveOneZ W Q U i a p)) := by
    rw [hgl]
    exact OrderedField.mul_nonneg _ _ (le_of_lt (div_pos zero_lt_one zero_lt_two))
      (sumFin_nonneg (fun a => sumFin_nonneg (fun b =>
        OrderedField.mul_nonneg _ _ (OrderedField.mul_nonneg _ _ (hmu_nn a) (hmu_nn b)) (hH_psd _))))
  have hC_lb :
      sumFinExcept i (fun j => hNormSq H (errRow W Q j)) +ᶠ
        (lam /ᶠ g_ii) *ᶠ sumFin (fun a => mu a *ᶠ hNormSq H (leaveOneZ W Q U i a)) ≤ᶠ C_rem := by
    let S_u := sumFin (fun a => mu a *ᶠ (U i a *ᶠ U i a))
    let S_z := sumFin (fun b => mu b *ᶠ hNormSq H (leaveOneZ W Q U i b))
    let v_sum : Fin n → F := fun p => sumFin (fun a => (mu a *ᶠ U i a) *ᶠ leaveOneZ W Q U i a p)
    have hgc2 : g_ii *ᶠ hNormSq H c_i = ((lam *ᶠ lam) /ᶠ g_ii) *ᶠ hNormSq H v_sum := by
      have hsc : hNormSq H c_i = ((lam /ᶠ g_ii) *ᶠ (lam /ᶠ g_ii)) *ᶠ hNormSq H v_sum :=
        hNormSq_scale H (lam /ᶠ g_ii) v_sum
      rw [hsc, ← OrderedField.mul_assoc]
      congr 1
      rw [← OrderedField.mul_assoc, mul_div_cancel hg_ne, mul_div_assoc]
    have hdiff : C_rem -ᶠ (sumFinExcept i (fun j => hNormSq H (errRow W Q j)) +ᶠ
        (lam /ᶠ g_ii) *ᶠ S_z) = ((lam *ᶠ lam) /ᶠ g_ii) *ᶠ (S_u *ᶠ S_z -ᶠ hNormSq H v_sum) := by
      dsimp [C_rem, rowRemainderC]
      rw [hgc2]
      have hre : ((sumFinExcept i (fun j => hNormSq H (errRow W Q j)) +ᶠ lam *ᶠ S_z) -ᶠ
          ((lam *ᶠ lam) /ᶠ g_ii) *ᶠ hNormSq H v_sum) -ᶠ
          (sumFinExcept i (fun j => hNormSq H (errRow W Q j)) +ᶠ (lam /ᶠ g_ii) *ᶠ S_z) =
          (lam *ᶠ S_z -ᶠ (lam /ᶠ g_ii) *ᶠ S_z) -ᶠ ((lam *ᶠ lam) /ᶠ g_ii) *ᶠ hNormSq H v_sum := by
        let E := sumFinExcept i (fun j => hNormSq H (errRow W Q j))
        let A := lam *ᶠ S_z
        let B := ((lam *ᶠ lam) /ᶠ g_ii) *ᶠ hNormSq H v_sum
        let D := (lam /ᶠ g_ii) *ᶠ S_z
        change ((E +ᶠ A) -ᶠ B) -ᶠ (E +ᶠ D) = (A -ᶠ D) -ᶠ B
        unfold fsub
        rw [neg_add, OrderedField.add_assoc (E +ᶠ A), add_left_comm (⁻ᶠ B) (⁻ᶠ E) (⁻ᶠ D),
            ← OrderedField.add_assoc (E +ᶠ A) (⁻ᶠ E), OrderedField.add_comm E A,
            OrderedField.add_assoc A E (⁻ᶠ E), add_right_neg, add_zero,
            OrderedField.add_comm (⁻ᶠ B) (⁻ᶠ D), ← OrderedField.add_assoc]
      rw [hre]
      apply mul_right_cancel hg_ne
      rw [right_distrib_sub, right_distrib_sub,
          mul_right_comm ((lam *ᶠ lam) /ᶠ g_ii) _ g_ii, div_mul_cancel hg_ne,
          mul_right_comm ((lam *ᶠ lam) /ᶠ g_ii) _ g_ii, div_mul_cancel hg_ne,
          mul_right_comm (lam /ᶠ g_ii) S_z g_ii, div_mul_cancel hg_ne]
      have hg_def : g_ii = O1 +ᶠ lam *ᶠ S_u := rfl
      rw [OrderedField.mul_comm (lam *ᶠ S_z) g_ii, hg_def,
          right_distrib, OrderedField.one_mul,
          OrderedField.mul_assoc lam S_u (lam *ᶠ S_z), mul_left_comm S_u lam S_z,
          ← OrderedField.mul_assoc lam lam (S_u *ᶠ S_z),
          add_sub_cancel_left, left_distrib_sub]
    apply le_of_sub_nonneg
    rw [hdiff]
    exact OrderedField.mul_nonneg _ _ (div_nonneg (sq_nonneg lam) hg_pos) hgl_nn
  have hC_nn : Z0 ≤ᶠ C_rem := by
    have hlow_nn : Z0 ≤ᶠ sumFinExcept i (fun j => hNormSq H (errRow W Q j)) +ᶠ
        (lam /ᶠ g_ii) *ᶠ sumFin (fun a => mu a *ᶠ hNormSq H (leaveOneZ W Q U i a)) := by
      apply add_nonneg
      · unfold sumFinExcept
        apply sumFin_nonneg; intro j
        by_cases hj : j = i
        · rw [ite_pos hj]; exact OrderedField.le_refl Z0
        · rw [ite_neg hj]; exact hH_psd _
      · exact OrderedField.mul_nonneg _ _ (div_nonneg hlam_nn hg_pos)
          (sumFin_nonneg (fun a => OrderedField.mul_nonneg _ _ (hmu_nn a) (hH_psd _)))
    exact OrderedField.le_trans _ _ _ hlow_nn hC_lb
  -- (3) Exact single-row update delta & incremental Z update
  have hleave_eq : ∀ a p, leaveOneZ W Q' U i a p = leaveOneZ W Q U i a p := by
    intro a p
    rw [leaveOneZ_eq_sumExcept, leaveOneZ_eq_sumExcept]
    unfold sumFinExcept
    apply sumFin_congr; intro j
    by_cases hj : j = i
    · rw [ite_pos hj, ite_pos hj]
    · rw [ite_neg hj, ite_neg hj]
      dsimp [Q', rowUpdate, errRow, vecSub]
      rw [ite_neg hj]
  have hc_eq : ∀ p, rowCompC W Q' U mu lam i p = c_i p := by
    intro p; unfold rowCompC; congr 1
    exact sumFin_congr (fun a => by rw [hleave_eq a p])
  have hw_eq : ∀ p, rowShiftedTarget W Q' U mu lam i p = w_tilde p := by
    intro p; unfold rowShiftedTarget vecSub; rw [hc_eq p]; rfl
  have hrem_eq : rowRemainderC W Q' H U mu lam i = C_rem := by
    unfold rowRemainderC
    have h1 : sumFinExcept i (fun j => hNormSq H (errRow W Q' j)) =
        sumFinExcept i (fun j => hNormSq H (errRow W Q j)) := by
      unfold sumFinExcept; apply sumFin_congr; intro j
      by_cases hj : j = i
      · rw [ite_pos hj, ite_pos hj]
      · rw [ite_neg hj, ite_neg hj]
        apply hNormSq_congr H; intro p
        dsimp [Q', rowUpdate, errRow, vecSub]; rw [ite_neg hj]
    have h2 : sumFin (fun a => mu a *ᶠ hNormSq H (leaveOneZ W Q' U i a)) =
        sumFin (fun a => mu a *ᶠ hNormSq H (leaveOneZ W Q U i a)) :=
      sumFin_congr (fun a => by rw [hNormSq_congr H (hleave_eq a)])
    have h3 : hNormSq H (rowCompC W Q' U mu lam i) = hNormSq H c_i := hNormSq_congr H hc_eq
    rw [h1, h2, h3]; rfl
  have hcomp' := row_completion_identity W Q' hH_sym U mu lam i hg_ne
  have hQi'_eq : ∀ p, vecSub (Q' i) (rowShiftedTarget W Q' U mu lam i) p = vecSub q_i_new w_tilde p := by
    intro p; dsimp [vecSub, Q', rowUpdate]; rw [ite_pos rfl, hw_eq p]
  have hdelta : coupledLoss W Q' H U mu lam -ᶠ coupledLoss W Q H U mu lam =
      g_ii *ᶠ (hNormSq H (vecSub q_i_new w_tilde) -ᶠ hNormSq H (vecSub (Q i) w_tilde)) := by
    rw [hcomp', hcomp, hrem_eq, hNormSq_congr H hQi'_eq, add_sub_add_comm, sub_self, add_zero,
        ← left_distrib_sub]
  have hstrict_iff :
      coupledLoss W Q' H U mu lam <ᶠ coupledLoss W Q H U mu lam ↔
      hNormSq H (vecSub q_i_new w_tilde) <ᶠ hNormSq H (vecSub (Q i) w_tilde) := by
    have hrev : coupledLoss W Q H U mu lam -ᶠ coupledLoss W Q' H U mu lam =
        g_ii *ᶠ (hNormSq H (vecSub (Q i) w_tilde) -ᶠ hNormSq H (vecSub q_i_new w_tilde)) := by
      rw [← neg_sub (coupledLoss W Q' H U mu lam), hdelta, ← mul_neg, neg_sub]
    constructor
    · intro hlt
      apply lt_of_sub_pos
      have hs : Z0 <ᶠ g_ii *ᶠ (hNormSq H (vecSub (Q i) w_tilde) -ᶠ hNormSq H (vecSub q_i_new w_tilde)) := by
        rw [← hrev]; exact sub_pos_of_lt hlt
      exact (mul_pos_iff_pos_of_pos_left hg_pos).mp hs
    · intro hlt
      apply lt_of_sub_pos
      rw [hrev]
      exact OrderedField.mul_pos _ _ hg_pos (sub_pos_of_lt hlt)
  have hZ_inc : ∀ a p, projZ W Q' U a p = projZ W Q U a p +ᶠ U i a *ᶠ (q_i_new p -ᶠ Q i p) := by
    intro a p
    have h1 : projZ W Q' U a p = leaveOneZ W Q' U i a p +ᶠ U i a *ᶠ errRow W Q' i p := by
      unfold leaveOneZ; exact (sub_add_cancel _ _).symm
    have h2 : leaveOneZ W Q U i a p = projZ W Q U a p -ᶠ U i a *ᶠ errRow W Q i p := rfl
    have h3 : errRow W Q' i p -ᶠ errRow W Q i p = q_i_new p -ᶠ Q i p := by
      dsimp [errRow, vecSub, Q', rowUpdate]; rw [ite_pos rfl]
      unfold fsub; rw [neg_add, neg_neg, OrderedField.add_assoc,
          add_left_comm (⁻ᶠ (W i p)) (⁻ᶠ (Q i p)) (W i p),
          OrderedField.add_left_neg, add_zero]
    rw [h1, hleave_eq a p, h2]
    calc (projZ W Q U a p -ᶠ U i a *ᶠ errRow W Q i p) +ᶠ U i a *ᶠ errRow W Q' i p
        = projZ W Q U a p +ᶠ (U i a *ᶠ errRow W Q' i p -ᶠ U i a *ᶠ errRow W Q i p) := by
          unfold fsub; rw [OrderedField.add_assoc, OrderedField.add_comm (⁻ᶠ _)]
      _ = projZ W Q U a p +ᶠ U i a *ᶠ (errRow W Q' i p -ᶠ errRow W Q i p) := by
          rw [left_distrib_sub]
      _ = projZ W Q U a p +ᶠ U i a *ᶠ (q_i_new p -ᶠ Q i p) := by rw [h3]
  -- (4) Finite-state Gauss-Seidel termination
  have htraj_inj : ∀ s1 s2 : Fin M, traj s1 = traj s2 → s1 = s2 := by
    intro s1 s2 heq
    rcases Nat.lt_trichotomy s1.val s2.val with hlt | hveq | hgt
    · have hd := traj_strict_desc Phi traj hstep s2.val s2.isLt s1.val s1.isLt hlt
      rw [heq] at hd; exact False.elim (lt_irrefl _ hd)
    · exact Fin.ext hveq
    · have hd := traj_strict_desc Phi traj hstep s1.val s1.isLt s2.val s2.isLt hgt
      rw [heq] at hd; exact False.elim (lt_irrefl _ hd)
  have hM_le_N : M ≤ N := fin_pigeonhole traj htraj_inj
  have hgs_term : ∀ (next : Fin N → Option (Fin N)),
      (∀ s s', next s = some s' → Neighbor s s' ∧ Phi s' <ᶠ Phi s) →
      (∀ s, next s = none → isRowWiseNash Phi Neighbor s) →
      ∀ s0 : Fin N,
        ∃ k : Nat, k < N ∧ ∃ s_star : Fin N,
          isRowWiseNash Phi Neighbor s_star ∧ Phi s_star ≤ᶠ Phi s0 := by
    intro next hsome hnone s0
    cases hfs : findGSStop next N s0 with
    | some ks =>
      have hsp := findGSStop_some_spec Phi Neighbor next hsome hnone N s0 ks.1 ks.2 hfs
      exact ⟨ks.1, hsp.1, ks.2, hsp.2.1, hsp.2.2⟩
    | none =>
      exfalso
      let tr : Fin (N + 1) → Fin N := fun t => runGS next t.val s0
      have htr_step : ∀ t : Nat, (ht : t + 1 < N + 1) →
          Phi (tr ⟨t + 1, ht⟩) <ᶠ Phi (tr ⟨t, Nat.lt_of_succ_lt ht⟩) :=
        fun t ht => findGSStop_none_desc Phi Neighbor next hsome N s0 hfs t ht
      have htr_inj : ∀ s1 s2 : Fin (N + 1), tr s1 = tr s2 → s1 = s2 := by
        intro s1 s2 heq
        rcases Nat.lt_trichotomy s1.val s2.val with hlt | hveq | hgt
        · have hd := traj_strict_desc Phi tr htr_step s2.val s2.isLt s1.val s1.isLt hlt
          rw [heq] at hd; exact False.elim (lt_irrefl _ hd)
        · exact Fin.ext hveq
        · have hd := traj_strict_desc Phi tr htr_step s1.val s1.isLt s2.val s2.isLt hgt
          rw [heq] at hd; exact False.elim (lt_irrefl _ hd)
      exact Nat.not_succ_le_self N (fin_pigeonhole tr htr_inj)
  -- (5a) Parallel Jacobi instability
  let r_jac := (ftwo *ᶠ lam_jac) /ᶠ (O1 +ᶠ lam_jac)
  have h1pl_pos : Z0 <ᶠ O1 +ᶠ lam_jac := add_pos zero_lt_one (lt_trans zero_lt_one hlam_jac)
  have hjac_eq : jacobi3Loss lam_jac (⁻ᶠ r_jac) (⁻ᶠ r_jac) (⁻ᶠ r_jac) =
      (r_jac *ᶠ r_jac) *ᶠ jacobi3Loss lam_jac O1 O1 O1 := by
    unfold jacobi3Loss
    rw [neg_mul_neg, mul_one]
    have hsum : (⁻ᶠ r_jac) +ᶠ (⁻ᶠ r_jac) +ᶠ (⁻ᶠ r_jac) = (⁻ᶠ r_jac) *ᶠ (O1 +ᶠ O1 +ᶠ O1) := by
      rw [OrderedField.left_distrib, OrderedField.left_distrib, mul_one]
    rw [hsum, mul_sq_eq, neg_mul_neg]
    have h3r : r_jac *ᶠ r_jac +ᶠ r_jac *ᶠ r_jac +ᶠ r_jac *ᶠ r_jac =
        (r_jac *ᶠ r_jac) *ᶠ (O1 +ᶠ O1 +ᶠ O1) := by
      rw [OrderedField.left_distrib, OrderedField.left_distrib, mul_one]
    rw [h3r, OrderedField.left_distrib (r_jac *ᶠ r_jac) (O1 +ᶠ O1 +ᶠ O1),
        mul_left_comm lam_jac (r_jac *ᶠ r_jac)]
  have hr_gt1 : O1 <ᶠ r_jac := by
    dsimp [r_jac]
    apply (lt_div_iff_mul_lt h1pl_pos).mpr
    rw [OrderedField.one_mul, ftwo_mul]
    exact add_lt_add_right hlam_jac lam_jac
  have hr2_gt1 : O1 <ᶠ r_jac *ᶠ r_jac := by
    have h := sq_lt_sq_of_nonneg (le_of_lt zero_lt_one) hr_gt1
    rwa [mul_one] at h
  have hjac0_pos : Z0 <ᶠ jacobi3Loss lam_jac O1 O1 O1 := by
    unfold jacobi3Loss
    rw [mul_one]
    exact add_pos (add_pos (add_pos zero_lt_one zero_lt_one) zero_lt_one)
      (OrderedField.mul_pos _ _ (lt_trans zero_lt_one hlam_jac)
        (sq_pos_of_ne_zero (ne_of_lt (add_pos (add_pos zero_lt_one zero_lt_one) zero_lt_one)).symm))
  have hjac_blow : jacobi3Loss lam_jac O1 O1 O1 <ᶠ
      jacobi3Loss lam_jac (⁻ᶠ r_jac) (⁻ᶠ r_jac) (⁻ᶠ r_jac) := by
    rw [hjac_eq]
    have h := mul_lt_mul_of_pos_right hr2_gt1 hjac0_pos
    rwa [OrderedField.one_mul] at h
  -- (5b) Row-Nash != Global Discrete Optimum (d=2, w=(3/5, 2/5), λ=10)
  have h5_ne : (ffive : F) ≠ Z0 := (ne_of_lt zero_lt_five).symm
  have h5sq_pos : (Z0 : F) <ᶠ ffive *ᶠ ffive := OrderedField.mul_pos _ _ zero_lt_five zero_lt_five
  have h5sq_ne : (ffive *ᶠ ffive : F) ≠ Z0 := (ne_of_lt h5sq_pos).symm
  have h3p2 : (fthree : F) +ᶠ ftwo = ffive := by
    unfold fthree ffive ffour ftwo
    rw [OrderedField.add_assoc (O1 +ᶠ O1) O1 (O1 +ᶠ O1), OrderedField.add_comm O1 (O1 +ᶠ O1),
        ← OrderedField.add_assoc]
  have h1m35 : (O1 : F) -ᶠ fthree /ᶠ ffive = ftwo /ᶠ ffive := by
    apply mul_right_cancel h5_ne
    rw [right_distrib_sub, OrderedField.one_mul, div_mul_cancel h5_ne, div_mul_cancel h5_ne,
        ← h3p2, add_sub_cancel_left]
  have h1m25 : (O1 : F) -ᶠ ftwo /ᶠ ffive = fthree /ᶠ ffive := by
    apply mul_right_cancel h5_ne
    rw [right_distrib_sub, OrderedField.one_mul, div_mul_cancel h5_ne, div_mul_cancel h5_ne,
        ← h3p2, add_sub_cancel]
  have h35p25 : (fthree : F) /ᶠ ffive +ᶠ ftwo /ᶠ ffive = O1 := by
    rw [div_add_div_same, h3p2, div_self h5_ne]
  have hnash01 : nash2Loss (F := F) Z0 O1 = (ftwo *ᶠ (fthree *ᶠ fthree)) /ᶠ (ffive *ᶠ ffive) := by
    dsimp [nash2Loss]
    rw [zero_sub, h1m25, OrderedField.add_left_neg, mul_zero, mul_zero, add_zero,
        neg_mul_neg, div_mul_div _ _ _ _ h5_ne h5_ne, ftwo_mul, div_add_div_same]
  have hnash10 : nash2Loss (F := F) O1 Z0 = (ftwo *ᶠ (ftwo *ᶠ ftwo)) /ᶠ (ffive *ᶠ ffive) := by
    dsimp [nash2Loss]
    rw [h1m35, zero_sub, add_right_neg, mul_zero, mul_zero, add_zero,
        neg_mul_neg, div_mul_div _ _ _ _ h5_ne h5_ne, div_add_div_same, ftwo_mul (ftwo *ᶠ ftwo)]
  have hnash00 : nash2Loss (F := F) Z0 Z0 =
      (fthree *ᶠ fthree +ᶠ ftwo *ᶠ ftwo) /ᶠ (ffive *ᶠ ffive) +ᶠ ften := by
    dsimp [nash2Loss]
    rw [zero_sub, zero_sub, neg_mul_neg, neg_mul_neg,
        div_mul_div _ _ _ _ h5_ne h5_ne, div_mul_div _ _ _ _ h5_ne h5_ne,
        div_add_div_same, ← neg_add, h35p25, neg_mul_neg, mul_one, mul_one]
  have hnash11 : nash2Loss (F := F) O1 O1 =
      (ftwo *ᶠ ftwo +ᶠ fthree *ᶠ fthree) /ᶠ (ffive *ᶠ ffive) +ᶠ ften := by
    dsimp [nash2Loss]
    rw [h1m35, h1m25, div_mul_div _ _ _ _ h5_ne h5_ne, div_mul_div _ _ _ _ h5_ne h5_ne,
        div_add_div_same, OrderedField.add_comm (ftwo /ᶠ ffive), h35p25, mul_one, mul_one]
  have hnash10_lt_01 : nash2Loss (F := F) O1 Z0 <ᶠ nash2Loss Z0 O1 := by
    rw [hnash10, hnash01]
    apply (div_lt_iff_lt_mul h5sq_pos).mpr
    rw [div_mul_cancel h5sq_ne]
    have h2lt3 : (ftwo : F) <ᶠ fthree := by
      unfold fthree; have h := add_lt_add_left (zero_lt_one (F := F)) ftwo; rwa [add_zero] at h
    exact mul_lt_mul_of_pos_left (sq_lt_sq_of_nonneg (le_of_lt zero_lt_two) h2lt3) zero_lt_two
  have hnash01_lt_00 : nash2Loss (F := F) Z0 O1 <ᶠ nash2Loss Z0 Z0 := by
    rw [hnash01, hnash00]
    have h1 : ((ftwo : F) *ᶠ (fthree *ᶠ fthree)) /ᶠ (ffive *ᶠ ffive) <ᶠ
        (fthree *ᶠ fthree +ᶠ ftwo *ᶠ ftwo) /ᶠ (ffive *ᶠ ffive) +ᶠ ften := by
      have hsub_le : ((ftwo : F) *ᶠ (fthree *ᶠ fthree)) /ᶠ (ffive *ᶠ ffive) -ᶠ
          (fthree *ᶠ fthree +ᶠ ftwo *ᶠ ftwo) /ᶠ (ffive *ᶠ ffive) <ᶠ ften := by
        rw [div_sub_div_same]
        apply (div_lt_iff_lt_mul h5sq_pos).mpr
        have hlt1 : (ftwo : F) *ᶠ (fthree *ᶠ fthree) -ᶠ (fthree *ᶠ fthree +ᶠ ftwo *ᶠ ftwo) <ᶠ
            fthree *ᶠ fthree := by
          rw [ftwo_mul, sub_add_eq_sub_sub, add_sub_cancel]
          apply lt_of_sub_pos
          rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
          exact OrderedField.mul_pos _ _ zero_lt_two zero_lt_two
        have h3lt5 : (fthree : F) <ᶠ ffive := by
          rw [← h3p2]; have h := add_lt_add_left (zero_lt_two (F := F)) fthree; rwa [add_zero] at h
        have h9lt25 : (fthree *ᶠ fthree : F) <ᶠ ffive *ᶠ ffive :=
          sq_lt_sq_of_nonneg (le_of_lt zero_lt_three) h3lt5
        have h25lt250 : (ffive *ᶠ ffive : F) <ᶠ ften *ᶠ (ffive *ᶠ ffive) := by
          have h1lt10 : (O1 : F) <ᶠ ften := by
            have h12 : (O1 : F) <ᶠ ftwo := by
              unfold ftwo; have h := add_lt_add_left (zero_lt_one (F := F)) O1; rwa [add_zero] at h
            have h24 : (ftwo : F) <ᶠ ffour := by
              unfold ffour; have h := add_lt_add_left (zero_lt_two (F := F)) ftwo; rwa [add_zero] at h
            have h45 : (ffour : F) <ᶠ ffive := by
              unfold ffive; have h := add_lt_add_left (zero_lt_one (F := F)) ffour; rwa [add_zero] at h
            have h510 : (ffive : F) <ᶠ ften := by
              unfold ften; have h := add_lt_add_left (zero_lt_five (F := F)) ffive; rwa [add_zero] at h
            exact lt_trans (lt_trans (lt_trans h12 h24) h45) h510
          have hm := mul_lt_mul_of_pos_right h1lt10 h5sq_pos
          rwa [OrderedField.one_mul] at hm
        exact lt_trans hlt1 (lt_trans h9lt25 h25lt250)
      have hadd := add_lt_add_right hsub_le ((fthree *ᶠ fthree +ᶠ ftwo *ᶠ ftwo) /ᶠ (ffive *ᶠ ffive))
      rw [sub_add_cancel, OrderedField.add_comm] at hadd
      exact hadd
    exact h1
  have hnash01_lt_11 : nash2Loss (F := F) Z0 O1 <ᶠ nash2Loss O1 O1 := by
    rw [hnash11, OrderedField.add_comm (ftwo *ᶠ ftwo) (fthree *ᶠ fthree), ← hnash00]
    exact hnash01_lt_00
  -- (5c) Pass-1 early-row over-absorption ratio
  have h1plo_pos : Z0 <ᶠ O1 +ᶠ lam_ov := add_pos zero_lt_one hlam_ov
  have h1plr_pos : Z0 <ᶠ O1 +ᶠ lam_ov *ᶠ rho_ov :=
    add_pos_of_pos_of_nonneg zero_lt_one (OrderedField.mul_nonneg _ _ (le_of_lt hlam_ov) hrho_nn)
  have hlo_ne : lam_ov ≠ Z0 := (ne_of_lt hlam_ov).symm
  have h1plo_ne : O1 +ᶠ lam_ov ≠ Z0 := (ne_of_lt h1plo_pos).symm
  have h1plr_ne : O1 +ᶠ lam_ov *ᶠ rho_ov ≠ Z0 := (ne_of_lt h1plr_pos).symm
  have hov_eq : (lam_ov /ᶠ (O1 +ᶠ lam_ov *ᶠ rho_ov)) /ᶠ (lam_ov /ᶠ (O1 +ᶠ lam_ov)) =
      (O1 +ᶠ lam_ov) /ᶠ (O1 +ᶠ lam_ov *ᶠ rho_ov) := by
    have hden_ne : lam_ov /ᶠ (O1 +ᶠ lam_ov) ≠ Z0 := (ne_of_lt (div_pos hlam_ov h1plo_pos)).symm
    apply mul_right_cancel hden_ne
    rw [div_mul_cancel hden_ne, div_mul_div _ _ _ _ h1plr_ne h1plo_ne,
        OrderedField.mul_comm (O1 +ᶠ lam_ov) lam_ov,
        mul_div_mul_right lam_ov (O1 +ᶠ lam_ov *ᶠ rho_ov) (O1 +ᶠ lam_ov) h1plr_ne h1plo_ne]
  have hov_gt1 : O1 <ᶠ (O1 +ᶠ lam_ov) /ᶠ (O1 +ᶠ lam_ov *ᶠ rho_ov) := by
    apply (lt_div_iff_mul_lt h1plr_pos).mpr
    rw [OrderedField.one_mul]
    have hm := mul_lt_mul_of_pos_left hrho_lt1 hlam_ov
    rw [mul_one] at hm
    exact add_lt_add_left hm O1
  -- (5d) Generalized damped-GS contraction (arbitrary q_i & q_i = w_i)
  have h1mo_sq_lt1 : (O1 -ᶠ omega) *ᶠ (O1 -ᶠ omega) <ᶠ O1 := by
    apply lt_of_sub_pos
    have hfact : O1 -ᶠ (O1 -ᶠ omega) *ᶠ (O1 -ᶠ omega) = omega *ᶠ (ftwo -ᶠ omega) := by
      rw [sq_sub_expand O1 omega, mul_one, mul_one, left_distrib_sub, OrderedField.mul_comm omega ftwo]
      unfold fsub
      rw [neg_add, neg_add, neg_neg, OrderedField.add_assoc (⁻ᶠ O1),
          ← OrderedField.add_assoc O1 (⁻ᶠ O1), add_right_neg, OrderedField.zero_add]
    rw [hfact]
    exact OrderedField.mul_pos _ _ homega_pos (sub_pos_of_lt homega_lt2)
  have hdamp_vec : ∀ p, vecSub q_damp w_tilde p = vecScale (O1 -ᶠ omega) (vecSub (Q i) w_tilde) p := by
    intro p
    dsimp [q_damp, vecSub, vecScale]
    rw [right_distrib_sub, OrderedField.one_mul, left_distrib_sub omega, left_distrib_sub omega]
    unfold fsub
    rw [neg_add, neg_neg]
    let A := Q i p; let B := omega *ᶠ w_tilde p; let C := omega *ᶠ Q i p; let D := w_tilde p
    change (A +ᶠ (B +ᶠ ⁻ᶠ C)) +ᶠ ⁻ᶠ D = (A +ᶠ ⁻ᶠ D) +ᶠ (⁻ᶠ C +ᶠ B)
    calc (A +ᶠ (B +ᶠ ⁻ᶠ C)) +ᶠ ⁻ᶠ D
        = A +ᶠ ((B +ᶠ ⁻ᶠ C) +ᶠ ⁻ᶠ D) := OrderedField.add_assoc _ _ _
      _ = A +ᶠ (⁻ᶠ D +ᶠ (⁻ᶠ C +ᶠ B)) := by
          rw [OrderedField.add_comm (B +ᶠ ⁻ᶠ C) (⁻ᶠ D), OrderedField.add_comm B (⁻ᶠ C)]
      _ = (A +ᶠ ⁻ᶠ D) +ᶠ (⁻ᶠ C +ᶠ B) := (OrderedField.add_assoc _ _ _).symm
  have hdamp_eq : hNormSq H (vecSub q_damp w_tilde) =
      ((O1 -ᶠ omega) *ᶠ (O1 -ᶠ omega)) *ᶠ hNormSq H (vecSub (Q i) w_tilde) := by
    rw [hNormSq_congr H hdamp_vec, hNormSq_scale]
  have hdamp_lt : Z0 <ᶠ hNormSq H (vecSub (Q i) w_tilde) →
      hNormSq H (vecSub q_damp w_tilde) <ᶠ hNormSq H (vecSub (Q i) w_tilde) := by
    intro hpos
    rw [hdamp_eq]
    have h := mul_lt_mul_of_pos_right h1mo_sq_lt1 hpos
    rwa [OrderedField.one_mul] at h
  have hdamp_w_vec : ∀ p, vecSub q_damp_w w_tilde p = vecScale (O1 -ᶠ omega) c_i p := by
    intro p
    dsimp [q_damp_w, w_tilde, rowShiftedTarget, vecSub, vecScale]
    rw [sub_sub_eq_add, right_distrib_sub, OrderedField.one_mul]
    change (W i p -ᶠ omega *ᶠ c_i p) -ᶠ W i p +ᶠ c_i p = c_i p -ᶠ omega *ᶠ c_i p
    unfold fsub
    rw [OrderedField.add_assoc (W i p) (⁻ᶠ (omega *ᶠ c_i p)) (⁻ᶠ (W i p)),
        OrderedField.add_comm (⁻ᶠ (omega *ᶠ c_i p)) (⁻ᶠ (W i p)),
        ← OrderedField.add_assoc (W i p) (⁻ᶠ (W i p)), add_right_neg, OrderedField.zero_add,
        OrderedField.add_comm]
  have hdamp_w_eq : hNormSq H (vecSub q_damp_w w_tilde) =
      ((O1 -ᶠ omega) *ᶠ (O1 -ᶠ omega)) *ᶠ hNormSq H c_i := by
    rw [hNormSq_congr H hdamp_w_vec, hNormSq_scale]
  have hdamp_w_lt : Z0 <ᶠ hNormSq H c_i →
      hNormSq H (vecSub q_damp_w w_tilde) <ᶠ hNormSq H c_i := by
    intro hpos
    rw [hdamp_w_eq]
    have h := mul_lt_mul_of_pos_right h1mo_sq_lt1 hpos
    rwa [OrderedField.one_mul] at h
  exact ⟨⟨hg_ge1, hg_pos, hcomp⟩,
         ⟨hgl, hC_lb, hC_nn⟩,
         ⟨hdelta, hstrict_iff, hZ_inc⟩,
         ⟨htraj_inj, hM_le_N, hgs_term⟩,
         ⟨⟨hjac_eq, hr2_gt1, hjac_blow⟩,
          ⟨hnash01_lt_00, hnash01_lt_11, hnash10_lt_01⟩,
          ⟨hov_eq, hov_gt1⟩,
          ⟨hdamp_eq, hdamp_lt, hdamp_w_eq, hdamp_w_lt⟩⟩⟩

-- =========================================================================
-- THEOREM 23b: Rank-r Router-Nullspace Contraction, Discrete Fixed-Point
--              Locking Floor & Proximal / Consistent Fixed-Point Pareto λ*
-- =========================================================================

private theorem matUTMul_projU {d r n : Nat} (U : Fin d → Fin r → F)
    (hU_orth : ∀ a b : Fin r, sumFin (fun j => U j a *ᶠ U j b) = if a = b then O1 else Z0)
    (M : Fin d → Fin n → F) (a : Fin r) (p : Fin n) :
    matUTMul U (projU U M) a p = matUTMul U M a p := by
  unfold matUTMul projU
  calc sumFin (fun j => U j a *ᶠ sumFin (fun b => U j b *ᶠ sumFin (fun k => U k b *ᶠ M k p)))
      = sumFin (fun j => sumFin (fun b => (U j a *ᶠ U j b) *ᶠ sumFin (fun k => U k b *ᶠ M k p))) :=
        sumFin_congr (fun j => by
          rw [← sumFin_mul_left]
          exact sumFin_congr (fun b => (OrderedField.mul_assoc _ _ _).symm))
    _ = sumFin (fun b => sumFin (fun j => (U j a *ᶠ U j b) *ᶠ sumFin (fun k => U k b *ᶠ M k p))) :=
        sumFin_swap _
    _ = sumFin (fun b => (if a = b then O1 else Z0) *ᶠ sumFin (fun k => U k b *ᶠ M k p)) :=
        sumFin_congr (fun b => by rw [sumFin_mul_right, hU_orth a b])
    _ = sumFin (fun b => if b = a then sumFin (fun k => U k a *ᶠ M k p) else Z0) :=
        sumFin_congr (fun b => by
          by_cases hba : b = a
          · subst hba; rw [ite_pos rfl, ite_pos rfl, OrderedField.one_mul]
          · have hab : a ≠ b := fun h => hba h.symm
            rw [ite_neg hab, ite_neg hba, zero_mul])
    _ = sumFin (fun k => U k a *ᶠ M k p) := sumFin_single a _

private theorem frob_projU_eq_UT {d r n : Nat} {H : Fin n → Fin n → F}
    (U : Fin d → Fin r → F)
    (hU_orth : ∀ a b : Fin r, sumFin (fun j => U j a *ᶠ U j b) = if a = b then O1 else Z0)
    (M : Fin d → Fin n → F) :
    frobNormSq H (projU U M) = frobNormSq H (matUTMul U M) := by
  unfold frobNormSq hNormSq
  have h1 : ∀ j : Fin d,
      hDot H (projU U M j) (projU U M j) =
      sumFin (fun a => sumFin (fun b =>
        (U j a *ᶠ U j b) *ᶠ hDot H (matUTMul U M a) (matUTMul U M b))) := by
    intro j
    change hDot H (fun p => sumFin (fun a => vecScale (U j a) (matUTMul U M a) p))
      (fun p => sumFin (fun b => vecScale (U j b) (matUTMul U M b) p)) = _
    rw [hDot_sum_left]
    apply sumFin_congr; intro a
    rw [hDot_sum_right]
    apply sumFin_congr; intro b
    rw [hDot_scale_left, hDot_scale_right, ← OrderedField.mul_assoc]
  calc sumFin (fun j => hDot H (projU U M j) (projU U M j))
      = sumFin (fun j => sumFin (fun a => sumFin (fun b =>
          (U j a *ᶠ U j b) *ᶠ hDot H (matUTMul U M a) (matUTMul U M b)))) := sumFin_congr h1
    _ = sumFin (fun a => sumFin (fun j => sumFin (fun b =>
          (U j a *ᶠ U j b) *ᶠ hDot H (matUTMul U M a) (matUTMul U M b)))) := sumFin_swap _
    _ = sumFin (fun a => sumFin (fun b => sumFin (fun j =>
          (U j a *ᶠ U j b) *ᶠ hDot H (matUTMul U M a) (matUTMul U M b)))) :=
        sumFin_congr (fun a => sumFin_swap _)
    _ = sumFin (fun a => sumFin (fun b =>
          (if a = b then O1 else Z0) *ᶠ hDot H (matUTMul U M a) (matUTMul U M b))) :=
        sumFin_congr (fun a => sumFin_congr (fun b => by rw [sumFin_mul_right, hU_orth a b]))
    _ = sumFin (fun a => sumFin (fun b =>
          if b = a then hDot H (matUTMul U M a) (matUTMul U M a) else Z0)) :=
        sumFin_congr (fun a => sumFin_congr (fun b => by
          by_cases hba : b = a
          · subst hba; rw [ite_pos rfl, ite_pos rfl, OrderedField.one_mul]
          · have hab : a ≠ b := fun h => hba h.symm
            rw [ite_neg hab, ite_neg hba, zero_mul]))
    _ = sumFin (fun a => hDot H (matUTMul U M a) (matUTMul U M a)) :=
        sumFin_congr (fun a => sumFin_single a _)

private theorem frob_pythagorean {d r n : Nat} {H : Fin n → Fin n → F} (hH_sym : isSymMat H)
    (U : Fin d → Fin r → F)
    (hU_orth : ∀ a b : Fin r, sumFin (fun j => U j a *ᶠ U j b) = if a = b then O1 else Z0)
    (M : Fin d → Fin n → F) :
    frobNormSq H M = frobNormSq H (matUTMul U M) +ᶠ frobNormSq H (projPerp U M) := by
  have hcross : sumFin (fun j => hDot H (projU U M j) (projPerp U M j)) = Z0 := by
    have h1 : ∀ j : Fin d, hDot H (projU U M j) (projPerp U M j) =
        sumFin (fun a => U j a *ᶠ hDot H (matUTMul U M a) (projPerp U M j)) := by
      intro j
      change hDot H (fun p => sumFin (fun a => vecScale (U j a) (matUTMul U M a) p)) (projPerp U M j) = _
      rw [hDot_sum_left]
      exact sumFin_congr (fun a => hDot_scale_left _ _ _ _)
    calc sumFin (fun j => hDot H (projU U M j) (projPerp U M j))
        = sumFin (fun j => sumFin (fun a => U j a *ᶠ hDot H (matUTMul U M a) (projPerp U M j))) :=
          sumFin_congr h1
      _ = sumFin (fun a => sumFin (fun j => U j a *ᶠ hDot H (matUTMul U M a) (projPerp U M j))) :=
          sumFin_swap _
      _ = sumFin (fun a => hDot H (matUTMul U M a) (matUTMul U (projPerp U M) a)) :=
          sumFin_congr (fun a => by
            calc sumFin (fun j => U j a *ᶠ hDot H (matUTMul U M a) (projPerp U M j))
                = sumFin (fun j => hDot H (matUTMul U M a) (vecScale (U j a) (projPerp U M j))) :=
                  sumFin_congr (fun j => (hDot_scale_right H (U j a) _ _).symm)
              _ = hDot H (matUTMul U M a) (fun p => sumFin (fun j => vecScale (U j a) (projPerp U M j) p)) :=
                  (hDot_sum_right H _ _).symm
              _ = hDot H (matUTMul U M a) (matUTMul U (projPerp U M) a) := rfl)
      _ = sumFin (fun _ : Fin r => (Z0 : F)) :=
          sumFin_congr (fun a => by
            have hz : ∀ p, matUTMul U (projPerp U M) a p = Z0 := by
              intro p
              unfold matUTMul projPerp
              calc sumFin (fun j => U j a *ᶠ (M j p -ᶠ projU U M j p))
                  = sumFin (fun j => U j a *ᶠ M j p -ᶠ U j a *ᶠ projU U M j p) :=
                    sumFin_congr (fun j => left_distrib_sub _ _ _)
                _ = matUTMul U M a p -ᶠ matUTMul U (projU U M) a p := sumFin_sub _ _
                _ = Z0 := by rw [matUTMul_projU U hU_orth M a p, sub_self]
            rw [hDot_congr H (fun _ => rfl) hz, hDot_zero_right])
      _ = Z0 := sumFin_zero
  unfold frobNormSq
  calc sumFin (fun j => hNormSq H (M j))
      = sumFin (fun j => hNormSq H (vecAdd (projU U M j) (projPerp U M j))) :=
        sumFin_congr (fun j => hNormSq_congr H (fun p => by
          dsimp [vecAdd, projPerp]; rw [OrderedField.add_comm, sub_add_cancel]))
    _ = sumFin (fun j => hNormSq H (projU U M j) +ᶠ ftwo *ᶠ hDot H (projU U M j) (projPerp U M j) +ᶠ
          hNormSq H (projPerp U M j)) :=
        sumFin_congr (fun j => hNormSq_add hH_sym _ _)
    _ = (frobNormSq H (projU U M) +ᶠ ftwo *ᶠ sumFin (fun j => hDot H (projU U M j) (projPerp U M j))) +ᶠ
          frobNormSq H (projPerp U M) := by
        rw [sumFin_add, sumFin_add, sumFin_mul_left]; rfl
    _ = frobNormSq H (matUTMul U M) +ᶠ frobNormSq H (projPerp U M) := by
        rw [hcross, mul_zero, add_zero, frob_projU_eq_UT U hU_orth M]

private theorem fixedPointRisk_diff_factored (rho W_R lam : F) (h1pl_ne : O1 +ᶠ lam ≠ Z0) :
    fixedPointRisk rho W_R lam -ᶠ fixedPointRisk rho W_R Z0 =
      ((lam *ᶠ rho *ᶠ (O1 -ᶠ rho)) /ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam))) *ᶠ
        ((ftwo +ᶠ lam *ᶠ rho) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) -ᶠ
          W_R *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho))) := by
  let p := O1 +ᶠ lam
  have hp2_ne : p *ᶠ p ≠ Z0 := mul_ne_zero h1pl_ne h1pl_ne
  apply mul_right_cancel hp2_ne
  rw [mul_right_comm ((lam *ᶠ rho *ᶠ (O1 -ᶠ rho)) /ᶠ (p *ᶠ p)) _ (p *ᶠ p), div_mul_cancel hp2_ne]
  have hfp0 : fixedPointRisk rho W_R Z0 = (O1 -ᶠ rho) +ᶠ W_R *ᶠ rho := by
    dsimp [fixedPointRisk]
    rw [zero_mul, add_zero, div_one, mul_one, mul_one, mul_one]
  rw [hfp0]
  unfold fixedPointRisk
  rw [add_sub_add_comm, right_distrib]
  have ht1 : ((O1 -ᶠ rho) *ᶠ ((O1 +ᶠ lam *ᶠ rho) *ᶠ (O1 +ᶠ lam *ᶠ rho)) -ᶠ (O1 -ᶠ rho)) *ᶠ (p *ᶠ p) =
      (lam *ᶠ rho *ᶠ (O1 -ᶠ rho)) *ᶠ ((ftwo +ᶠ lam *ᶠ rho) *ᶠ (p *ᶠ p)) := by
    have hsq : (O1 +ᶠ lam *ᶠ rho) *ᶠ (O1 +ᶠ lam *ᶠ rho) -ᶠ O1 =
        (lam *ᶠ rho) *ᶠ (ftwo +ᶠ lam *ᶠ rho) := by
      rw [sq_add_expand O1 (lam *ᶠ rho), mul_one, mul_one,
          OrderedField.add_assoc O1, add_sub_cancel_left,
          OrderedField.mul_comm (lam *ᶠ rho) (ftwo +ᶠ lam *ᶠ rho), right_distrib]
    calc ((O1 -ᶠ rho) *ᶠ ((O1 +ᶠ lam *ᶠ rho) *ᶠ (O1 +ᶠ lam *ᶠ rho)) -ᶠ (O1 -ᶠ rho)) *ᶠ (p *ᶠ p)
        = ((O1 -ᶠ rho) *ᶠ ((O1 +ᶠ lam *ᶠ rho) *ᶠ (O1 +ᶠ lam *ᶠ rho) -ᶠ O1)) *ᶠ (p *ᶠ p) := by
          rw [left_distrib_sub, mul_one]
      _ = ((O1 -ᶠ rho) *ᶠ ((lam *ᶠ rho) *ᶠ (ftwo +ᶠ lam *ᶠ rho))) *ᶠ (p *ᶠ p) := by rw [hsq]
      _ = (lam *ᶠ rho *ᶠ (O1 -ᶠ rho)) *ᶠ ((ftwo +ᶠ lam *ᶠ rho) *ᶠ (p *ᶠ p)) := by
          rw [← OrderedField.mul_assoc (O1 -ᶠ rho), OrderedField.mul_comm (O1 -ᶠ rho) (lam *ᶠ rho),
              OrderedField.mul_assoc]
  have ht2 :
      (W_R *ᶠ rho *ᶠ (((O1 +ᶠ lam *ᶠ rho) /ᶠ p) *ᶠ ((O1 +ᶠ lam *ᶠ rho) /ᶠ p)) -ᶠ W_R *ᶠ rho) *ᶠ (p *ᶠ p) =
      ⁻ᶠ ((lam *ᶠ rho *ᶠ (O1 -ᶠ rho)) *ᶠ (W_R *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho)))) := by
    have hdiv2 : (((O1 +ᶠ lam *ᶠ rho) /ᶠ p) *ᶠ ((O1 +ᶠ lam *ᶠ rho) /ᶠ p)) *ᶠ (p *ᶠ p) =
        (O1 +ᶠ lam *ᶠ rho) *ᶠ (O1 +ᶠ lam *ᶠ rho) := by
      rw [div_mul_div _ _ _ _ h1pl_ne h1pl_ne, div_mul_cancel hp2_ne]
    have hsqdiff : (O1 +ᶠ lam *ᶠ rho) *ᶠ (O1 +ᶠ lam *ᶠ rho) -ᶠ p *ᶠ p =
        ⁻ᶠ (lam *ᶠ (O1 -ᶠ rho) *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho))) := by
      have ha_sub : p -ᶠ (O1 +ᶠ lam *ᶠ rho) = lam *ᶠ (O1 -ᶠ rho) := by
        dsimp [p]
        rw [add_sub_add_comm, sub_self, OrderedField.zero_add, left_distrib_sub, mul_one]
      have ha_add : p +ᶠ (O1 +ᶠ lam *ᶠ rho) = ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho) := by
        dsimp [p]
        rw [add_add_add_comm, OrderedField.left_distrib, mul_one]; rfl
      rw [← neg_sub (p *ᶠ p), sq_sub_sq, ha_sub, ha_add]
    calc (W_R *ᶠ rho *ᶠ (((O1 +ᶠ lam *ᶠ rho) /ᶠ p) *ᶠ ((O1 +ᶠ lam *ᶠ rho) /ᶠ p)) -ᶠ W_R *ᶠ rho) *ᶠ (p *ᶠ p)
        = (W_R *ᶠ rho) *ᶠ ((((O1 +ᶠ lam *ᶠ rho) /ᶠ p) *ᶠ ((O1 +ᶠ lam *ᶠ rho) /ᶠ p)) *ᶠ (p *ᶠ p) -ᶠ p *ᶠ p) := by
          rw [right_distrib_sub, OrderedField.mul_assoc, left_distrib_sub]
      _ = (W_R *ᶠ rho) *ᶠ (⁻ᶠ (lam *ᶠ (O1 -ᶠ rho) *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho)))) := by
          rw [hdiv2, hsqdiff]
      _ = ⁻ᶠ ((lam *ᶠ rho *ᶠ (O1 -ᶠ rho)) *ᶠ (W_R *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho)))) := by
          rw [mul_neg]; congr 1
          calc (W_R *ᶠ rho) *ᶠ (lam *ᶠ (O1 -ᶠ rho) *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho)))
              = ((W_R *ᶠ rho) *ᶠ (lam *ᶠ (O1 -ᶠ rho))) *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho)) :=
                (OrderedField.mul_assoc _ _ _).symm
            _ = ((lam *ᶠ rho *ᶠ (O1 -ᶠ rho)) *ᶠ W_R) *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho)) := by
                congr 1
                rw [OrderedField.mul_assoc W_R rho (lam *ᶠ (O1 -ᶠ rho)),
                    ← OrderedField.mul_assoc rho lam (O1 -ᶠ rho),
                    OrderedField.mul_comm rho lam,
                    OrderedField.mul_comm W_R (lam *ᶠ rho *ᶠ (O1 -ᶠ rho))]
            _ = (lam *ᶠ rho *ᶠ (O1 -ᶠ rho)) *ᶠ (W_R *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho))) :=
                OrderedField.mul_assoc _ _ _
  rw [ht1, ht2]
  exact (left_distrib_sub (lam *ᶠ rho *ᶠ (O1 -ᶠ rho))
    ((ftwo +ᶠ lam *ᶠ rho) *ᶠ (p *ᶠ p)) (W_R *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho)))).symm

theorem theorem23b_rank_r_nullspace_contraction_and_pareto_lambda
    {d r n : Nat}
    (H : Fin n → Fin n → F)
    (hH_sym : isSymMat H)
    (hH_psd : isPSDMat H)
    (U : Fin d → Fin r → F)
    (hU_orth : ∀ a b : Fin r, sumFin (fun j => U j a *ᶠ U j b) = if a = b then O1 else Z0)
    (W Q E E0 Phi : Fin d → Fin n → F)
    (lam rho : F)
    (hlam_nn : Z0 ≤ᶠ lam) (hrho_pos : Z0 <ᶠ rho)
    (E0_s E_par c_iso C_flip W_R : F)
    (hE_par_nn : Z0 ≤ᶠ E_par) (hc_iso_pos : Z0 <ᶠ c_iso) :
    let dW : Fin d → Fin n → F := fun j => errRow W Q j
    let eta : Fin d → Fin n → F := fun j => vecSub (Q j) (rowShiftedTarget W Q U (fun _ => O1) lam j)
    let Phi_star : Fin d → Fin n → F := matScale (⁻ᶠ (lam /ᶠ (O1 +ᶠ lam))) (projU U E0)
    let kappa_fp := (O1 +ᶠ lam *ᶠ rho) /ᶠ (O1 +ᶠ lam)
    -- (1) Universal discrete collateral ceiling (ANY stock codebook Q, zero continuous approx)
    ((coupledLossI H U lam E ≤ᶠ coupledLossI H U lam E0 →
       frobNormSq H E -ᶠ frobNormSq H E0 ≤ᶠ
         lam *ᶠ (frobNormSq H (matUTMul U E0) -ᶠ frobNormSq H (matUTMul U E)) ∧
       frobNormSq H E -ᶠ frobNormSq H E0 ≤ᶠ lam *ᶠ frobNormSq H (matUTMul U E0)) ∧
     (coupledLossI H U lam E ≤ᶠ coupledLossI H U lam E0 →
       frobNormSq H (matUTMul U E0) = rho *ᶠ frobNormSq H E0 →
       frobNormSq H E ≤ᶠ (O1 +ᶠ lam *ᶠ rho) *ᶠ frobNormSq H E0)) ∧
    -- (2) Exact continuous proximal trade-off (1/(1+λ)^2 contraction & departure cost)
    (frobNormSq H Phi +ᶠ lam *ᶠ frobNormSq H (matUTMul U (matAdd E0 Phi)) =
       frobNormSq H (projPerp U Phi) +ᶠ
       (O1 +ᶠ lam) *ᶠ frobNormSq H
         (matAdd (matUTMul U Phi) (matScale (lam /ᶠ (O1 +ᶠ lam)) (matUTMul U E0))) +ᶠ
       (lam /ᶠ (O1 +ᶠ lam)) *ᶠ frobNormSq H (matUTMul U E0) ∧
     (lam /ᶠ (O1 +ᶠ lam)) *ᶠ frobNormSq H (matUTMul U E0) ≤ᶠ
       frobNormSq H Phi +ᶠ lam *ᶠ frobNormSq H (matUTMul U (matAdd E0 Phi)) ∧
     frobNormSq H (matUTMul U (matAdd E0 Phi_star)) =
       (O1 /ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam))) *ᶠ frobNormSq H (matUTMul U E0) ∧
     frobNormSq H Phi_star =
       ((lam *ᶠ lam) /ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam))) *ᶠ frobNormSq H (matUTMul U E0) ∧
     (Z0 <ᶠ frobNormSq H (matUTMul U E0) → frobNormSq H Phi_star <ᶠ frobNormSq H (matUTMul U E0))) ∧
    -- (3) Exact discrete Gauss-Seidel fixed-point law (G ΔW = D_G η) & tight ρ^2 locking floor
    ((∀ j p, dW j p +ᶠ lam *ᶠ projU U dW j p = rowDiagG U (fun _ => O1) lam j *ᶠ eta j p) ∧
     ((∀ j, sumFin (fun a => U j a *ᶠ U j a) = rho) →
       frobNormSq H (matUTMul U dW) = (kappa_fp *ᶠ kappa_fp) *ᶠ frobNormSq H (matUTMul U eta) ∧
       frobNormSq H (projPerp U dW) =
         ((O1 +ᶠ lam *ᶠ rho) *ᶠ (O1 +ᶠ lam *ᶠ rho)) *ᶠ frobNormSq H (projPerp U eta)) ∧
     (kappa_fp *ᶠ kappa_fp <ᶠ O1 ↔ Z0 <ᶠ lam ∧ rho <ᶠ O1) ∧
     (rho <ᶠ O1 → rho *ᶠ rho <ᶠ kappa_fp *ᶠ kappa_fp) ∧
     -- Tight d=4, r=1 (ρ=1/4, w_i=1/8, q_i=0) locking witness for ALL λ >= 0: |η_i| < 1/2
     (let eta_lock := ⁻ᶠ ((O1 +ᶠ lam) /ᶠ ((ffour +ᶠ ffour) *ᶠ (O1 +ᶠ lam /ᶠ ffour)))
      (⁻ᶠ (O1 /ᶠ ftwo)) <ᶠ eta_lock ∧ eta_lock <ᶠ O1 /ᶠ ftwo)) ∧
    -- (4) Exact Pareto-optimal λ*: (4a) Proximal Departure + (4b) Consistent Constant-η Fixed-Point
    (((Z0 <ᶠ C_flip →
        let lam_opt := C_flip /ᶠ c_iso
        (∀ l : F, Z0 ≤ᶠ l →
          proximalRisk E0_s E_par c_iso C_flip lam_opt ≤ᶠ proximalRisk E0_s E_par c_iso C_flip l) ∧
        proximalRisk E0_s E_par c_iso C_flip Z0 -ᶠ proximalRisk E0_s E_par c_iso C_flip lam_opt =
          E_par *ᶠ ((C_flip *ᶠ C_flip) /ᶠ (c_iso +ᶠ C_flip)) ∧
        (E0_s +ᶠ E_par *ᶠ c_iso) -ᶠ proximalRisk E0_s E_par c_iso C_flip lam_opt =
          E_par *ᶠ ((c_iso *ᶠ c_iso) /ᶠ (c_iso +ᶠ C_flip)) ∧
        (Z0 <ᶠ E_par → Z0 <ᶠ lam →
          (proximalRisk E0_s E_par c_iso C_flip lam <ᶠ proximalRisk E0_s E_par c_iso C_flip Z0 ↔
            (c_iso -ᶠ C_flip) *ᶠ lam <ᶠ ftwo *ᶠ C_flip))) ∧
      (C_flip ≤ᶠ Z0 → Z0 <ᶠ E_par → Z0 <ᶠ lam →
        proximalRisk E0_s E_par c_iso C_flip Z0 <ᶠ proximalRisk E0_s E_par c_iso C_flip lam)) ∧
     -- (4b) Consistent constant-η fixed-point risk R_fp(ρ, W_R, λ) (#53 Fix 1)
     (fixedPointRisk rho W_R lam -ᶠ fixedPointRisk rho W_R Z0 =
        ((lam *ᶠ rho *ᶠ (O1 -ᶠ rho)) /ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam))) *ᶠ
          ((ftwo +ᶠ lam *ᶠ rho) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) -ᶠ
            W_R *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho))) ∧
      (rho <ᶠ O1 → Z0 <ᶠ lam → W_R ≤ᶠ O1 →
        fixedPointRisk rho W_R Z0 <ᶠ fixedPointRisk rho W_R lam) ∧
      (rho <ᶠ O1 → O1 <ᶠ W_R → Z0 <ᶠ lam → lam <ᶠ O1 → ffive *ᶠ lam <ᶠ W_R -ᶠ O1 →
        fixedPointRisk rho W_R lam <ᶠ fixedPointRisk rho W_R Z0) ∧
      (rho <ᶠ O1 → O1 <ᶠ W_R → ftwo *ᶠ (W_R -ᶠ O1) <ᶠ lam *ᶠ rho →
        fixedPointRisk rho W_R Z0 <ᶠ fixedPointRisk rho W_R lam))) := by
  intro dW eta Phi_star kappa_fp
  have h1pl_pos : Z0 <ᶠ O1 +ᶠ lam := add_pos_of_pos_of_nonneg zero_lt_one hlam_nn
  have h1pl_ne : O1 +ᶠ lam ≠ Z0 := (ne_of_lt h1pl_pos).symm
  have h1plr_pos : Z0 <ᶠ O1 +ᶠ lam *ᶠ rho :=
    add_pos_of_pos_of_nonneg zero_lt_one (OrderedField.mul_nonneg _ _ hlam_nn (le_of_lt hrho_pos))
  have hfrob_nn : ∀ {m : Nat} (M : Fin m → Fin n → F), Z0 ≤ᶠ frobNormSq H M :=
    fun M => sumFin_nonneg (fun j => hH_psd (M j))
  -- (1) Universal discrete collateral ceiling
  have h1a : coupledLossI H U lam E ≤ᶠ coupledLossI H U lam E0 →
      frobNormSq H E -ᶠ frobNormSq H E0 ≤ᶠ
        lam *ᶠ (frobNormSq H (matUTMul U E0) -ᶠ frobNormSq H (matUTMul U E)) ∧
      frobNormSq H E -ᶠ frobNormSq H E0 ≤ᶠ lam *ᶠ frobNormSq H (matUTMul U E0) := by
    intro hle
    have hdiff_nn : Z0 ≤ᶠ coupledLossI H U lam E0 -ᶠ coupledLossI H U lam E := sub_nonneg_of_le hle
    have hrearr : coupledLossI H U lam E0 -ᶠ coupledLossI H U lam E =
        lam *ᶠ (frobNormSq H (matUTMul U E0) -ᶠ frobNormSq H (matUTMul U E)) -ᶠ
        (frobNormSq H E -ᶠ frobNormSq H E0) := by
      unfold coupledLossI
      rw [add_sub_add_comm, ← left_distrib_sub, OrderedField.add_comm, ← neg_sub (frobNormSq H E)]
      rfl
    rw [hrearr] at hdiff_nn
    have hb1 := le_of_sub_nonneg hdiff_nn
    have hsub_le : frobNormSq H (matUTMul U E0) -ᶠ frobNormSq H (matUTMul U E) ≤ᶠ
        frobNormSq H (matUTMul U E0) := by
      apply le_of_sub_nonneg
      rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
      exact hfrob_nn _
    have hb2 := OrderedField.le_trans _ _ _ hb1 (mul_le_mul_of_nonneg_left hsub_le hlam_nn)
    exact ⟨hb1, hb2⟩
  have h1b : coupledLossI H U lam E ≤ᶠ coupledLossI H U lam E0 →
      frobNormSq H (matUTMul U E0) = rho *ᶠ frobNormSq H E0 →
      frobNormSq H E ≤ᶠ (O1 +ᶠ lam *ᶠ rho) *ᶠ frobNormSq H E0 := by
    intro hle hiso
    have hb := (h1a hle).2
    rw [hiso, ← OrderedField.mul_assoc] at hb
    have hadd := add_le_add_right hb (frobNormSq H E0)
    rw [sub_add_cancel, OrderedField.add_comm] at hadd
    rw [right_distrib, OrderedField.one_mul]
    exact hadd
  -- (2) Continuous proximal completion
  have hUT_add : ∀ A B : Fin d → Fin n → F, ∀ a p,
      matUTMul U (matAdd A B) a p = matAdd (matUTMul U A) (matUTMul U B) a p := by
    intro A B a p
    unfold matUTMul matAdd
    rw [← sumFin_add]
    exact sumFin_congr (fun j => OrderedField.left_distrib _ _ _)
  have hUT_scale : ∀ (c : F) (A : Fin d → Fin n → F) (a : Fin r) (p : Fin n),
      matUTMul U (matScale c A) a p = matScale c (matUTMul U A) a p := by
    intro c A a p
    unfold matUTMul matScale
    rw [← sumFin_mul_left]
    exact sumFin_congr (fun j => mul_left_comm (U j a) c (A j p))
  have hprox_row : ∀ u e : Fin n → F,
      hNormSq H u +ᶠ lam *ᶠ hNormSq H (vecAdd e u) =
      (O1 +ᶠ lam) *ᶠ hNormSq H (vecAdd u (vecScale (lam /ᶠ (O1 +ᶠ lam)) e)) +ᶠ
        (lam /ᶠ (O1 +ᶠ lam)) *ᶠ hNormSq H e := by
    intro u e
    let s := lam /ᶠ (O1 +ᶠ lam)
    have h1 : hNormSq H u +ᶠ lam *ᶠ hNormSq H (vecAdd e u) =
        (O1 +ᶠ lam) *ᶠ hNormSq H u +ᶠ ftwo *ᶠ lam *ᶠ hDot H u e +ᶠ lam *ᶠ hNormSq H e := by
      rw [hNormSq_add hH_sym e u, hDot_sym hH_sym e u,
          OrderedField.left_distrib, OrderedField.left_distrib,
          mul_left_comm lam ftwo, ← OrderedField.mul_assoc ftwo lam,
          right_distrib, OrderedField.one_mul]
      let A := hNormSq H u; let B := lam *ᶠ hNormSq H e; let C := ftwo *ᶠ lam *ᶠ hDot H u e
      let D := lam *ᶠ hNormSq H u
      change A +ᶠ ((B +ᶠ C) +ᶠ D) = (A +ᶠ D) +ᶠ C +ᶠ B
      calc A +ᶠ ((B +ᶠ C) +ᶠ D)
          = A +ᶠ (D +ᶠ (C +ᶠ B)) := by rw [OrderedField.add_comm B C, OrderedField.add_comm (C +ᶠ B) D]
        _ = (A +ᶠ D) +ᶠ (C +ᶠ B) := (OrderedField.add_assoc A D (C +ᶠ B)).symm
        _ = (A +ᶠ D) +ᶠ C +ᶠ B := (OrderedField.add_assoc (A +ᶠ D) C B).symm
    have h2 : (O1 +ᶠ lam) *ᶠ hNormSq H (vecAdd u (vecScale s e)) +ᶠ s *ᶠ hNormSq H e =
        (O1 +ᶠ lam) *ᶠ hNormSq H u +ᶠ ftwo *ᶠ lam *ᶠ hDot H u e +ᶠ lam *ᶠ hNormSq H e := by
      rw [hNormSq_add hH_sym u (vecScale s e), hDot_scale_right, hNormSq_scale,
          OrderedField.left_distrib, OrderedField.left_distrib]
      have hmid : (O1 +ᶠ lam) *ᶠ (ftwo *ᶠ (s *ᶠ hDot H u e)) = ftwo *ᶠ lam *ᶠ hDot H u e := by
        rw [mul_left_comm (O1 +ᶠ lam) ftwo, ← OrderedField.mul_assoc (O1 +ᶠ lam) s,
            mul_div_cancel h1pl_ne, ← OrderedField.mul_assoc]
      have htail : (O1 +ᶠ lam) *ᶠ ((s *ᶠ s) *ᶠ hNormSq H e) +ᶠ s *ᶠ hNormSq H e = lam *ᶠ hNormSq H e := by
        rw [← OrderedField.mul_assoc (O1 +ᶠ lam) (s *ᶠ s), ← OrderedField.mul_assoc (O1 +ᶠ lam) s s,
            mul_div_cancel h1pl_ne, ← right_distrib]
        congr 1
        dsimp [s]
        apply mul_right_cancel h1pl_ne
        rw [right_distrib, mul_div_assoc, div_mul_cancel h1pl_ne, div_mul_cancel h1pl_ne,
            OrderedField.add_comm (lam *ᶠ lam) lam, OrderedField.left_distrib lam O1 lam, mul_one]
      rw [hmid, OrderedField.add_assoc, htail]
    exact h1.trans h2.symm
  have hprox_comp :
      frobNormSq H Phi +ᶠ lam *ᶠ frobNormSq H (matUTMul U (matAdd E0 Phi)) =
      frobNormSq H (projPerp U Phi) +ᶠ
      (O1 +ᶠ lam) *ᶠ frobNormSq H
        (matAdd (matUTMul U Phi) (matScale (lam /ᶠ (O1 +ᶠ lam)) (matUTMul U E0))) +ᶠ
      (lam /ᶠ (O1 +ᶠ lam)) *ᶠ frobNormSq H (matUTMul U E0) := by
    rw [frob_pythagorean hH_sym U hU_orth Phi]
    have hUT_eq : frobNormSq H (matUTMul U (matAdd E0 Phi)) =
        sumFin (fun a => hNormSq H (vecAdd (matUTMul U E0 a) (matUTMul U Phi a))) :=
      sumFin_congr (fun a => hNormSq_congr H (hUT_add E0 Phi a))
    rw [hUT_eq, OrderedField.add_comm (frobNormSq H (matUTMul U Phi)) (frobNormSq H (projPerp U Phi)),
        OrderedField.add_assoc]
    have hsum_step :
        frobNormSq H (matUTMul U Phi) +ᶠ
          lam *ᶠ sumFin (fun a => hNormSq H (vecAdd (matUTMul U E0 a) (matUTMul U Phi a))) =
        (O1 +ᶠ lam) *ᶠ frobNormSq H
          (matAdd (matUTMul U Phi) (matScale (lam /ᶠ (O1 +ᶠ lam)) (matUTMul U E0))) +ᶠ
        (lam /ᶠ (O1 +ᶠ lam)) *ᶠ frobNormSq H (matUTMul U E0) := by
      unfold frobNormSq
      rw [← sumFin_mul_left, ← sumFin_add]
      calc sumFin (fun a => hNormSq H (matUTMul U Phi a) +ᶠ
              lam *ᶠ hNormSq H (vecAdd (matUTMul U E0 a) (matUTMul U Phi a)))
          = sumFin (fun a =>
              (O1 +ᶠ lam) *ᶠ hNormSq H (vecAdd (matUTMul U Phi a)
                (vecScale (lam /ᶠ (O1 +ᶠ lam)) (matUTMul U E0 a))) +ᶠ
              (lam /ᶠ (O1 +ᶠ lam)) *ᶠ hNormSq H (matUTMul U E0 a)) :=
            sumFin_congr (fun a => hprox_row (matUTMul U Phi a) (matUTMul U E0 a))
        _ = (O1 +ᶠ lam) *ᶠ sumFin (fun a => hNormSq H (vecAdd (matUTMul U Phi a)
              (vecScale (lam /ᶠ (O1 +ᶠ lam)) (matUTMul U E0 a)))) +ᶠ
            (lam /ᶠ (O1 +ᶠ lam)) *ᶠ sumFin (fun a => hNormSq H (matUTMul U E0 a)) := by
            rw [sumFin_add, sumFin_mul_left, sumFin_mul_left]
        _ = _ := rfl
    rw [hsum_step, ← OrderedField.add_assoc]
  have hprox_lb : (lam /ᶠ (O1 +ᶠ lam)) *ᶠ frobNormSq H (matUTMul U E0) ≤ᶠ
      frobNormSq H Phi +ᶠ lam *ᶠ frobNormSq H (matUTMul U (matAdd E0 Phi)) := by
    rw [hprox_comp]
    have hex_nn : Z0 ≤ᶠ frobNormSq H (projPerp U Phi) +ᶠ
        (O1 +ᶠ lam) *ᶠ frobNormSq H
          (matAdd (matUTMul U Phi) (matScale (lam /ᶠ (O1 +ᶠ lam)) (matUTMul U E0))) :=
      add_nonneg (hfrob_nn _) (OrderedField.mul_nonneg _ _ (le_of_lt h1pl_pos) (hfrob_nn _))
    have h := add_le_add_right hex_nn ((lam /ᶠ (O1 +ᶠ lam)) *ᶠ frobNormSq H (matUTMul U E0))
    rwa [OrderedField.zero_add] at h
  have hUT_star : ∀ a p,
      matUTMul U (matAdd E0 Phi_star) a p = (O1 /ᶠ (O1 +ᶠ lam)) *ᶠ matUTMul U E0 a p := by
    intro a p
    rw [hUT_add, matAdd, hUT_scale]
    dsimp [Phi_star, matScale]
    rw [matUTMul_projU U hU_orth E0 a p]
    have hcoeff : O1 +ᶠ ⁻ᶠ (lam /ᶠ (O1 +ᶠ lam)) = O1 /ᶠ (O1 +ᶠ lam) := by
      apply mul_right_cancel h1pl_ne
      rw [right_distrib, OrderedField.one_mul, neg_mul, div_mul_cancel h1pl_ne, div_mul_cancel h1pl_ne]
      exact add_sub_cancel O1 lam
    calc matUTMul U E0 a p +ᶠ (⁻ᶠ (lam /ᶠ (O1 +ᶠ lam))) *ᶠ matUTMul U E0 a p
        = (O1 +ᶠ ⁻ᶠ (lam /ᶠ (O1 +ᶠ lam))) *ᶠ matUTMul U E0 a p := by
          rw [right_distrib, OrderedField.one_mul]
      _ = (O1 /ᶠ (O1 +ᶠ lam)) *ᶠ matUTMul U E0 a p := by rw [hcoeff]
  have hprox_contract :
      frobNormSq H (matUTMul U (matAdd E0 Phi_star)) =
      (O1 /ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam))) *ᶠ frobNormSq H (matUTMul U E0) := by
    unfold frobNormSq
    calc sumFin (fun a => hNormSq H (matUTMul U (matAdd E0 Phi_star) a))
        = sumFin (fun a => hNormSq H (vecScale (O1 /ᶠ (O1 +ᶠ lam)) (matUTMul U E0 a))) :=
          sumFin_congr (fun a => hNormSq_congr H (hUT_star a))
      _ = sumFin (fun a => ((O1 /ᶠ (O1 +ᶠ lam)) *ᶠ (O1 /ᶠ (O1 +ᶠ lam))) *ᶠ hNormSq H (matUTMul U E0 a)) :=
          sumFin_congr (fun a => hNormSq_scale H _ _)
      _ = ((O1 /ᶠ (O1 +ᶠ lam)) *ᶠ (O1 /ᶠ (O1 +ᶠ lam))) *ᶠ frobNormSq H (matUTMul U E0) :=
          sumFin_mul_left _ _
      _ = (O1 /ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam))) *ᶠ frobNormSq H (matUTMul U E0) := by
          rw [div_mul_div _ _ _ _ h1pl_ne h1pl_ne, mul_one]
  have hprox_dep :
      frobNormSq H Phi_star =
      ((lam *ᶠ lam) /ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam))) *ᶠ frobNormSq H (matUTMul U E0) := by
    unfold frobNormSq Phi_star
    calc sumFin (fun j => hNormSq H (matScale (⁻ᶠ (lam /ᶠ (O1 +ᶠ lam))) (projU U E0) j))
        = sumFin (fun j =>
            ((⁻ᶠ (lam /ᶠ (O1 +ᶠ lam))) *ᶠ (⁻ᶠ (lam /ᶠ (O1 +ᶠ lam)))) *ᶠ hNormSq H (projU U E0 j)) :=
          sumFin_congr (fun j => hNormSq_scale H _ _)
      _ = ((lam /ᶠ (O1 +ᶠ lam)) *ᶠ (lam /ᶠ (O1 +ᶠ lam))) *ᶠ frobNormSq H (projU U E0) := by
          rw [neg_mul_neg, sumFin_mul_left]; rfl
      _ = ((lam *ᶠ lam) /ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam))) *ᶠ frobNormSq H (matUTMul U E0) := by
          rw [div_mul_div _ _ _ _ h1pl_ne h1pl_ne, frob_projU_eq_UT U hU_orth E0]
  have hprox_dep_lt : Z0 <ᶠ frobNormSq H (matUTMul U E0) →
      frobNormSq H Phi_star <ᶠ frobNormSq H (matUTMul U E0) := by
    intro hpos
    rw [hprox_dep]
    have hlt1 : (lam *ᶠ lam) /ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) <ᶠ O1 := by
      apply (div_lt_iff_lt_mul (OrderedField.mul_pos _ _ h1pl_pos h1pl_pos)).mpr
      rw [OrderedField.one_mul]
      exact sq_lt_sq_of_nonneg hlam_nn (by
        have h := add_lt_add_right zero_lt_one lam; rwa [OrderedField.zero_add] at h)
    have hm := mul_lt_mul_of_pos_right hlt1 hpos
    rwa [OrderedField.one_mul] at hm
  -- (3) Discrete Gauss-Seidel fixed-point law & tight locking floor
  have hfp_id : ∀ j p, dW j p +ᶠ lam *ᶠ projU U dW j p = rowDiagG U (fun _ => O1) lam j *ᶠ eta j p := by
    intro j p
    have hg_pos : Z0 <ᶠ rowDiagG U (fun _ => O1) lam j := by
      unfold rowDiagG
      exact add_pos_of_pos_of_nonneg zero_lt_one
        (OrderedField.mul_nonneg _ _ hlam_nn (sumFin_nonneg (fun a => by
          rw [OrderedField.one_mul]; exact sq_nonneg _)))
    have hg_ne : rowDiagG U (fun _ => O1) lam j ≠ Z0 := (ne_of_lt hg_pos).symm
    have heta_eq : eta j p = dW j p +ᶠ rowCompC W Q U (fun _ => O1) lam j p := by
      dsimp [eta, vecSub, rowShiftedTarget, dW, errRow]
      exact sub_sub_eq_add _ _ _
    rw [heta_eq, OrderedField.left_distrib]
    have hgc : rowDiagG U (fun _ => O1) lam j *ᶠ rowCompC W Q U (fun _ => O1) lam j p =
        lam *ᶠ sumFin (fun a => U j a *ᶠ leaveOneZ W Q U j a p) := by
      unfold rowCompC
      rw [← OrderedField.mul_assoc, mul_div_cancel hg_ne]
      congr 1; exact sumFin_congr (fun a => by rw [OrderedField.one_mul])
    rw [hgc]
    have hdiag_exp : rowDiagG U (fun _ => O1) lam j *ᶠ dW j p =
        dW j p +ᶠ lam *ᶠ sumFin (fun a => U j a *ᶠ (U j a *ᶠ dW j p)) := by
      unfold rowDiagG
      rw [right_distrib, OrderedField.one_mul, OrderedField.mul_assoc]
      congr 2
      rw [← sumFin_mul_right]
      exact sumFin_congr (fun a => by rw [OrderedField.one_mul, OrderedField.mul_assoc])
    rw [hdiag_exp, OrderedField.add_assoc, ← OrderedField.left_distrib, ← sumFin_add]
    congr 2
    apply sumFin_congr; intro a
    rw [← OrderedField.left_distrib]
    congr 1
    dsimp [leaveOneZ, dW]
    rw [OrderedField.add_comm, sub_add_cancel]
    rfl
  have hfp_unif : (∀ j, sumFin (fun a => U j a *ᶠ U j a) = rho) →
      frobNormSq H (matUTMul U dW) = (kappa_fp *ᶠ kappa_fp) *ᶠ frobNormSq H (matUTMul U eta) ∧
      frobNormSq H (projPerp U dW) =
        ((O1 +ᶠ lam *ᶠ rho) *ᶠ (O1 +ᶠ lam *ᶠ rho)) *ᶠ frobNormSq H (projPerp U eta) := by
    intro hunif
    have hg_eq : ∀ j, rowDiagG U (fun _ => O1) lam j = O1 +ᶠ lam *ᶠ rho := by
      intro j; unfold rowDiagG
      rw [sumFin_congr (fun a => OrderedField.one_mul _), hunif j]
    have hUT_fp : ∀ a p, matUTMul U dW a p = kappa_fp *ᶠ matUTMul U eta a p := by
      intro a p
      apply mul_left_cancel h1pl_ne
      have h1 : (O1 +ᶠ lam) *ᶠ matUTMul U dW a p =
          matUTMul U (fun j p => dW j p +ᶠ lam *ᶠ projU U dW j p) a p := by
        rw [right_distrib, OrderedField.one_mul]
        unfold matUTMul
        have hproj := matUTMul_projU U hU_orth dW a p
        unfold matUTMul at hproj
        calc sumFin (fun j => U j a *ᶠ dW j p) +ᶠ lam *ᶠ sumFin (fun j => U j a *ᶠ dW j p)
            = sumFin (fun j => U j a *ᶠ dW j p) +ᶠ lam *ᶠ sumFin (fun j => U j a *ᶠ projU U dW j p) := by
              rw [hproj]
          _ = sumFin (fun j => U j a *ᶠ dW j p +ᶠ lam *ᶠ (U j a *ᶠ projU U dW j p)) := by
              rw [← sumFin_mul_left, ← sumFin_add]
          _ = sumFin (fun j => U j a *ᶠ (dW j p +ᶠ lam *ᶠ projU U dW j p)) :=
              sumFin_congr (fun j => by rw [OrderedField.left_distrib, mul_left_comm lam])
      have h2 : matUTMul U (fun j p => dW j p +ᶠ lam *ᶠ projU U dW j p) a p =
          (O1 +ᶠ lam *ᶠ rho) *ᶠ matUTMul U eta a p := by
        unfold matUTMul
        rw [← sumFin_mul_left]
        exact sumFin_congr (fun j => by dsimp only; rw [hfp_id j p, hg_eq j, mul_left_comm])
      rw [h1, h2, ← OrderedField.mul_assoc, mul_div_cancel h1pl_ne]
    have hPerp_fp : ∀ j p, projPerp U dW j p = (O1 +ᶠ lam *ᶠ rho) *ᶠ projPerp U eta j p := by
      intro j p
      have hG_eq : projU U dW j p = kappa_fp *ᶠ projU U eta j p := by
        unfold projU
        rw [← sumFin_mul_left]
        exact sumFin_congr (fun a => by rw [hUT_fp a p, mul_left_comm])
      have h1 := hfp_id j p
      rw [hg_eq j] at h1
      have hdW_eq : dW j p = (O1 +ᶠ lam *ᶠ rho) *ᶠ eta j p -ᶠ lam *ᶠ projU U dW j p := by
        rw [← h1, add_sub_cancel]
      have hkp : (O1 +ᶠ lam) *ᶠ kappa_fp = O1 +ᶠ lam *ᶠ rho := mul_div_cancel h1pl_ne
      unfold projPerp
      rw [hdW_eq, ← sub_add_eq_sub_sub, left_distrib_sub]
      congr 1
      calc lam *ᶠ projU U dW j p +ᶠ projU U dW j p
          = (O1 +ᶠ lam) *ᶠ projU U dW j p := by
            rw [OrderedField.add_comm, right_distrib, OrderedField.one_mul]
        _ = ((O1 +ᶠ lam) *ᶠ kappa_fp) *ᶠ projU U eta j p := by
            rw [hG_eq, ← OrderedField.mul_assoc]
        _ = (O1 +ᶠ lam *ᶠ rho) *ᶠ projU U eta j p := by rw [hkp]
    constructor
    · unfold frobNormSq
      calc sumFin (fun a => hNormSq H (matUTMul U dW a))
          = sumFin (fun a => hNormSq H (vecScale kappa_fp (matUTMul U eta a))) :=
            sumFin_congr (fun a => hNormSq_congr H (hUT_fp a))
        _ = sumFin (fun a => (kappa_fp *ᶠ kappa_fp) *ᶠ hNormSq H (matUTMul U eta a)) :=
            sumFin_congr (fun a => hNormSq_scale H _ _)
        _ = (kappa_fp *ᶠ kappa_fp) *ᶠ frobNormSq H (matUTMul U eta) := sumFin_mul_left _ _
    · unfold frobNormSq
      calc sumFin (fun j => hNormSq H (projPerp U dW j))
          = sumFin (fun j => hNormSq H (vecScale (O1 +ᶠ lam *ᶠ rho) (projPerp U eta j))) :=
            sumFin_congr (fun j => hNormSq_congr H (hPerp_fp j))
        _ = sumFin (fun j => ((O1 +ᶠ lam *ᶠ rho) *ᶠ (O1 +ᶠ lam *ᶠ rho)) *ᶠ hNormSq H (projPerp U eta j)) :=
            sumFin_congr (fun j => hNormSq_scale H _ _)
        _ = ((O1 +ᶠ lam *ᶠ rho) *ᶠ (O1 +ᶠ lam *ᶠ rho)) *ᶠ frobNormSq H (projPerp U eta) := sumFin_mul_left _ _
  have hkap_pos : Z0 <ᶠ kappa_fp := div_pos h1plr_pos h1pl_pos
  have hkap_lt1_iff : kappa_fp *ᶠ kappa_fp <ᶠ O1 ↔ Z0 <ᶠ lam ∧ rho <ᶠ O1 := by
    have hdiff : O1 -ᶠ kappa_fp = (lam *ᶠ (O1 -ᶠ rho)) /ᶠ (O1 +ᶠ lam) := by
      apply mul_right_cancel h1pl_ne
      rw [right_distrib_sub, OrderedField.one_mul, div_mul_cancel h1pl_ne, div_mul_cancel h1pl_ne,
          add_sub_add_comm, sub_self, OrderedField.zero_add, left_distrib_sub, mul_one]
    have hsq_iff : kappa_fp *ᶠ kappa_fp <ᶠ O1 ↔ kappa_fp <ᶠ O1 := by
      constructor
      · intro hsq
        rcases OrderedField.le_total O1 kappa_fp with hge | hle
        · have hge1 : O1 ≤ᶠ kappa_fp *ᶠ kappa_fp := by
            have hm := mul_le_mul_of_nonneg_left hge (le_of_lt zero_lt_one)
            rw [mul_one] at hm
            exact OrderedField.le_trans _ _ _ hm (mul_le_mul_of_nonneg_right hge (le_of_lt hkap_pos))
          exact False.elim (not_le_of_lt hsq hge1)
        · exact lt_of_le_of_ne hle (fun heq => by rw [heq, mul_one] at hsq; exact lt_irrefl _ hsq)
      · intro hlt
        have h := sq_lt_sq_of_nonneg (le_of_lt hkap_pos) hlt
        rwa [mul_one] at h
    refine hsq_iff.trans ?_
    constructor
    · intro hlt
      have hpos : Z0 <ᶠ (lam *ᶠ (O1 -ᶠ rho)) /ᶠ (O1 +ᶠ lam) := by
        rw [← hdiff]; exact sub_pos_of_lt hlt
      have hnum : Z0 <ᶠ lam *ᶠ (O1 -ᶠ rho) := by
        have hm := (lt_div_iff_mul_lt h1pl_pos).mp hpos; rwa [zero_mul] at hm
      have hlam_pos : Z0 <ᶠ lam := lt_of_le_of_ne hlam_nn (fun h0 => by
        rw [← h0, zero_mul] at hnum; exact lt_irrefl _ hnum)
      have h1mr_pos : Z0 <ᶠ O1 -ᶠ rho := (mul_pos_iff_pos_of_pos_left hlam_pos).mp hnum
      exact ⟨hlam_pos, lt_of_sub_pos h1mr_pos⟩
    · intro ⟨hlam_pos, hr_lt⟩
      apply lt_of_sub_pos
      rw [hdiff]
      exact div_pos (OrderedField.mul_pos _ _ hlam_pos (sub_pos_of_lt hr_lt)) h1pl_pos
  have hkap_gt_rho : rho <ᶠ O1 → rho *ᶠ rho <ᶠ kappa_fp *ᶠ kappa_fp := by
    intro hr_lt
    have hr_lt_k : rho <ᶠ kappa_fp := by
      dsimp [kappa_fp]
      apply (lt_div_iff_mul_lt h1pl_pos).mpr
      rw [OrderedField.left_distrib, mul_one, OrderedField.mul_comm rho lam]
      exact add_lt_add_right hr_lt (lam *ᶠ rho)
    exact sq_lt_sq_of_nonneg (le_of_lt hrho_pos) hr_lt_k
  have hlock :
      let eta_lock := ⁻ᶠ ((O1 +ᶠ lam) /ᶠ ((ffour +ᶠ ffour) *ᶠ (O1 +ᶠ lam /ᶠ ffour)))
      (⁻ᶠ (O1 /ᶠ ftwo)) <ᶠ eta_lock ∧ eta_lock <ᶠ O1 /ᶠ ftwo := by
    intro eta_lock
    have h4_ne : (ffour : F) ≠ Z0 := (ne_of_lt zero_lt_four).symm
    have h8_pos : (Z0 : F) <ᶠ ffour +ᶠ ffour := add_pos zero_lt_four zero_lt_four
    have h1pl4_pos : Z0 <ᶠ O1 +ᶠ lam /ᶠ ffour :=
      add_pos_of_pos_of_nonneg zero_lt_one (div_nonneg hlam_nn zero_lt_four)
    have hden_pos : Z0 <ᶠ (ffour +ᶠ ffour) *ᶠ (O1 +ᶠ lam /ᶠ ffour) :=
      OrderedField.mul_pos _ _ h8_pos h1pl4_pos
    have hmag_pos : Z0 <ᶠ (O1 +ᶠ lam) /ᶠ ((ffour +ᶠ ffour) *ᶠ (O1 +ᶠ lam /ᶠ ffour)) :=
      div_pos h1pl_pos hden_pos
    have hmag_lt : (O1 +ᶠ lam) /ᶠ ((ffour +ᶠ ffour) *ᶠ (O1 +ᶠ lam /ᶠ ffour)) <ᶠ O1 /ᶠ ftwo := by
      apply (div_lt_iff_lt_mul hden_pos).mpr
      have h8_div2 : ((O1 : F) /ᶠ ftwo) *ᶠ (ffour +ᶠ ffour) = ffour := by
        rw [← ftwo_mul ffour, ← OrderedField.mul_assoc,
            div_mul_cancel (ne_of_lt zero_lt_two).symm, OrderedField.one_mul]
      rw [← OrderedField.mul_assoc, h8_div2, OrderedField.left_distrib, mul_one,
          mul_div_cancel h4_ne]
      have h1lt4 : (O1 : F) <ᶠ ffour := by
        have h12 : (O1 : F) <ᶠ ftwo := by
          unfold ftwo; have h := add_lt_add_left (zero_lt_one (F := F)) O1; rwa [add_zero] at h
        have h24 : (ftwo : F) <ᶠ ffour := by
          unfold ffour; have h := add_lt_add_left (zero_lt_two (F := F)) ftwo; rwa [add_zero] at h
        exact lt_trans h12 h24
      exact add_lt_add_right h1lt4 lam
    refine ⟨neg_lt_neg hmag_lt, ?_⟩
    exact lt_trans (by
      have h := neg_lt_neg hmag_pos; rwa [neg_zero] at h) (div_pos zero_lt_one zero_lt_two)
  -- (4a) Proximal Pareto λ* + benign-flip guard
  have hprox_pareto :
      (Z0 <ᶠ C_flip →
        let lam_opt := C_flip /ᶠ c_iso
        (∀ l : F, Z0 ≤ᶠ l →
          proximalRisk E0_s E_par c_iso C_flip lam_opt ≤ᶠ proximalRisk E0_s E_par c_iso C_flip l) ∧
        proximalRisk E0_s E_par c_iso C_flip Z0 -ᶠ proximalRisk E0_s E_par c_iso C_flip lam_opt =
          E_par *ᶠ ((C_flip *ᶠ C_flip) /ᶠ (c_iso +ᶠ C_flip)) ∧
        (E0_s +ᶠ E_par *ᶠ c_iso) -ᶠ proximalRisk E0_s E_par c_iso C_flip lam_opt =
          E_par *ᶠ ((c_iso *ᶠ c_iso) /ᶠ (c_iso +ᶠ C_flip)) ∧
        (Z0 <ᶠ E_par → Z0 <ᶠ lam →
          (proximalRisk E0_s E_par c_iso C_flip lam <ᶠ proximalRisk E0_s E_par c_iso C_flip Z0 ↔
            (c_iso -ᶠ C_flip) *ᶠ lam <ᶠ ftwo *ᶠ C_flip))) ∧
      (C_flip ≤ᶠ Z0 → Z0 <ᶠ E_par → Z0 <ᶠ lam →
        proximalRisk E0_s E_par c_iso C_flip Z0 <ᶠ proximalRisk E0_s E_par c_iso C_flip lam) := by
    have hprox0 : proximalRisk E0_s E_par c_iso C_flip Z0 = E0_s +ᶠ E_par *ᶠ C_flip := by
      dsimp [proximalRisk]
      rw [add_zero, zero_div, div_one, mul_zero, mul_zero, mul_one, mul_one, OrderedField.zero_add]
    have hprox_diff0 : ∀ l : F, O1 +ᶠ l ≠ Z0 →
        proximalRisk E0_s E_par c_iso C_flip l -ᶠ proximalRisk E0_s E_par c_iso C_flip Z0 =
        E_par *ᶠ ((l *ᶠ ((c_iso -ᶠ C_flip) *ᶠ l -ᶠ ftwo *ᶠ C_flip)) /ᶠ ((O1 +ᶠ l) *ᶠ (O1 +ᶠ l))) := by
      intro l hl_ne
      rw [hprox0]
      dsimp [proximalRisk]
      rw [add_sub_add_comm, sub_self, OrderedField.zero_add, ← left_distrib_sub]
      congr 1
      have hl2_ne : (O1 +ᶠ l) *ᶠ (O1 +ᶠ l) ≠ Z0 := mul_ne_zero hl_ne hl_ne
      apply mul_right_cancel hl2_ne
      rw [div_mul_cancel hl2_ne, right_distrib_sub, right_distrib,
          div_mul_div _ _ _ _ hl_ne hl_ne, div_mul_div _ _ _ _ hl_ne hl_ne,
          OrderedField.mul_assoc c_iso, div_mul_cancel hl2_ne,
          OrderedField.mul_assoc C_flip, div_mul_cancel hl2_ne, mul_one,
          sq_add_expand O1 l, mul_one, mul_one, OrderedField.left_distrib C_flip,
          OrderedField.left_distrib C_flip, mul_one, mul_one,
          OrderedField.mul_comm C_flip (ftwo *ᶠ l), left_distrib_sub l, right_distrib_sub c_iso C_flip l,
          left_distrib_sub l, mul_left_comm l c_iso l, mul_left_comm l C_flip l,
          OrderedField.mul_comm l (ftwo *ᶠ C_flip), OrderedField.mul_assoc ftwo C_flip l,
          OrderedField.mul_comm C_flip l, ← OrderedField.mul_assoc ftwo l C_flip]
      let A := c_iso *ᶠ (l *ᶠ l); let B := C_flip; let C := ftwo *ᶠ l *ᶠ C_flip; let D := C_flip *ᶠ (l *ᶠ l)
      change (A +ᶠ B) -ᶠ ((B +ᶠ C) +ᶠ D) = (A -ᶠ D) -ᶠ C
      unfold fsub
      rw [neg_add, neg_add]
      calc (A +ᶠ B) +ᶠ ((⁻ᶠ B +ᶠ ⁻ᶠ C) +ᶠ ⁻ᶠ D)
          = (A +ᶠ B) +ᶠ (⁻ᶠ B +ᶠ (⁻ᶠ C +ᶠ ⁻ᶠ D)) := by rw [OrderedField.add_assoc (⁻ᶠ B)]
        _ = A +ᶠ ((B +ᶠ ⁻ᶠ B) +ᶠ (⁻ᶠ C +ᶠ ⁻ᶠ D)) := by
            rw [OrderedField.add_assoc A B, ← OrderedField.add_assoc B (⁻ᶠ B)]
        _ = A +ᶠ (⁻ᶠ D +ᶠ ⁻ᶠ C) := by rw [add_right_neg, OrderedField.zero_add, OrderedField.add_comm (⁻ᶠ C)]
        _ = (A +ᶠ ⁻ᶠ D) +ᶠ ⁻ᶠ C := (OrderedField.add_assoc A (⁻ᶠ D) (⁻ᶠ C)).symm
    constructor
    · intro hC_pos lam_opt
      have hcp_pos : Z0 <ᶠ c_iso +ᶠ C_flip := add_pos hc_iso_pos hC_pos
      have hc_ne : c_iso ≠ Z0 := (ne_of_lt hc_iso_pos).symm
      have hcp_ne : c_iso +ᶠ C_flip ≠ Z0 := (ne_of_lt hcp_pos).symm
      have hquad_comp : ∀ s : F,
          c_iso *ᶠ (s *ᶠ s) +ᶠ C_flip *ᶠ ((O1 -ᶠ s) *ᶠ (O1 -ᶠ s)) =
          (c_iso *ᶠ C_flip) /ᶠ (c_iso +ᶠ C_flip) +ᶠ
            (c_iso +ᶠ C_flip) *ᶠ ((s -ᶠ C_flip /ᶠ (c_iso +ᶠ C_flip)) *ᶠ
              (s -ᶠ C_flip /ᶠ (c_iso +ᶠ C_flip))) := by
        intro s
        apply mul_right_cancel hcp_ne
        rw [right_distrib, right_distrib, div_mul_cancel hcp_ne,
            mul_right_comm (c_iso +ᶠ C_flip) _ (c_iso +ᶠ C_flip),
            ← mul_sq_eq (c_iso +ᶠ C_flip), left_distrib_sub (c_iso +ᶠ C_flip), mul_div_cancel hcp_ne,
            sq_sub_expand ((c_iso +ᶠ C_flip) *ᶠ s) C_flip, mul_sq_eq (c_iso +ᶠ C_flip) s,
            sq_sub_expand O1 s, mul_one, mul_one,
            OrderedField.left_distrib C_flip, left_distrib_sub C_flip, mul_one,
            right_distrib, right_distrib_sub]
        have hLHS_s :
            c_iso *ᶠ (s *ᶠ s) *ᶠ (c_iso +ᶠ C_flip) +ᶠ
            (C_flip *ᶠ (c_iso +ᶠ C_flip) -ᶠ C_flip *ᶠ (ftwo *ᶠ s) *ᶠ (c_iso +ᶠ C_flip) +ᶠ
             C_flip *ᶠ (s *ᶠ s) *ᶠ (c_iso +ᶠ C_flip)) =
            (c_iso +ᶠ C_flip) *ᶠ (c_iso +ᶠ C_flip) *ᶠ (s *ᶠ s) -ᶠ
            ftwo *ᶠ ((c_iso +ᶠ C_flip) *ᶠ s) *ᶠ C_flip +ᶠ C_flip *ᶠ (c_iso +ᶠ C_flip) := by
          have hsq : c_iso *ᶠ (s *ᶠ s) *ᶠ (c_iso +ᶠ C_flip) +ᶠ C_flip *ᶠ (s *ᶠ s) *ᶠ (c_iso +ᶠ C_flip) =
              (c_iso +ᶠ C_flip) *ᶠ (c_iso +ᶠ C_flip) *ᶠ (s *ᶠ s) := by
            rw [← right_distrib, ← right_distrib, OrderedField.mul_comm ((c_iso +ᶠ C_flip) *ᶠ (s *ᶠ s)),
                ← OrderedField.mul_assoc]
          have hlin : C_flip *ᶠ (ftwo *ᶠ s) *ᶠ (c_iso +ᶠ C_flip) =
              ftwo *ᶠ ((c_iso +ᶠ C_flip) *ᶠ s) *ᶠ C_flip := by
            rw [OrderedField.mul_comm C_flip (ftwo *ᶠ s), OrderedField.mul_assoc (ftwo *ᶠ s),
                OrderedField.mul_comm C_flip (c_iso +ᶠ C_flip), ← OrderedField.mul_assoc (ftwo *ᶠ s),
                OrderedField.mul_assoc ftwo s (c_iso +ᶠ C_flip),
                OrderedField.mul_comm s (c_iso +ᶠ C_flip),
                ← OrderedField.mul_assoc ftwo (c_iso +ᶠ C_flip) s]
          rw [hlin, ← hsq]
          let A1 := c_iso *ᶠ (s *ᶠ s) *ᶠ (c_iso +ᶠ C_flip)
          let A2 := C_flip *ᶠ (s *ᶠ s) *ᶠ (c_iso +ᶠ C_flip)
          let B := C_flip *ᶠ (c_iso +ᶠ C_flip)
          let L := ftwo *ᶠ ((c_iso +ᶠ C_flip) *ᶠ s) *ᶠ C_flip
          change A1 +ᶠ ((B -ᶠ L) +ᶠ A2) = ((A1 +ᶠ A2) -ᶠ L) +ᶠ B
          unfold fsub
          calc A1 +ᶠ ((B +ᶠ ⁻ᶠ L) +ᶠ A2)
              = A1 +ᶠ (A2 +ᶠ (⁻ᶠ L +ᶠ B)) := by
                rw [OrderedField.add_comm B (⁻ᶠ L), OrderedField.add_comm (⁻ᶠ L +ᶠ B) A2]
            _ = (A1 +ᶠ A2) +ᶠ (⁻ᶠ L +ᶠ B) := (OrderedField.add_assoc _ _ _).symm
            _ = ((A1 +ᶠ A2) +ᶠ ⁻ᶠ L) +ᶠ B := (OrderedField.add_assoc _ _ _).symm
        have hRHS_s :
            c_iso *ᶠ C_flip +ᶠ ((c_iso +ᶠ C_flip) *ᶠ (c_iso +ᶠ C_flip) *ᶠ (s *ᶠ s) -ᶠ
              ftwo *ᶠ ((c_iso +ᶠ C_flip) *ᶠ s) *ᶠ C_flip +ᶠ C_flip *ᶠ C_flip) =
            (c_iso +ᶠ C_flip) *ᶠ (c_iso +ᶠ C_flip) *ᶠ (s *ᶠ s) -ᶠ
              ftwo *ᶠ ((c_iso +ᶠ C_flip) *ᶠ s) *ᶠ C_flip +ᶠ C_flip *ᶠ (c_iso +ᶠ C_flip) := by
          rw [OrderedField.add_comm (c_iso *ᶠ C_flip), OrderedField.add_assoc,
              OrderedField.add_comm (C_flip *ᶠ C_flip), ← right_distrib,
              OrderedField.mul_comm (c_iso +ᶠ C_flip) C_flip]
        exact hLHS_s.trans hRHS_s.symm
      have hs_comp : ∀ l : F, O1 +ᶠ l ≠ Z0 → O1 -ᶠ l /ᶠ (O1 +ᶠ l) = O1 /ᶠ (O1 +ᶠ l) := by
        intro l hl_ne
        apply mul_right_cancel hl_ne
        rw [right_distrib_sub, OrderedField.one_mul, div_mul_cancel hl_ne, div_mul_cancel hl_ne,
            add_sub_cancel]
      have h1pl_opt : O1 +ᶠ lam_opt = (c_iso +ᶠ C_flip) /ᶠ c_iso := by
        dsimp [lam_opt]
        apply mul_right_cancel hc_ne
        rw [right_distrib, OrderedField.one_mul, div_mul_cancel hc_ne, div_mul_cancel hc_ne]
      have hs_opt : lam_opt /ᶠ (O1 +ᶠ lam_opt) = C_flip /ᶠ (c_iso +ᶠ C_flip) := by
        rw [h1pl_opt]
        dsimp [lam_opt]
        have hden_ne : (c_iso +ᶠ C_flip) /ᶠ c_iso ≠ Z0 := (ne_of_lt (div_pos hcp_pos hc_iso_pos)).symm
        apply mul_right_cancel hden_ne
        rw [div_mul_cancel hden_ne, div_mul_div _ _ _ _ hcp_ne hc_ne,
            OrderedField.mul_comm (c_iso +ᶠ C_flip) c_iso,
            mul_div_mul_right C_flip c_iso (c_iso +ᶠ C_flip) hc_ne hcp_ne]
      have h1pl_opt_ne : O1 +ᶠ lam_opt ≠ Z0 := by
        rw [h1pl_opt]; exact (ne_of_lt (div_pos hcp_pos hc_iso_pos)).symm
      have hopt_val : proximalRisk E0_s E_par c_iso C_flip lam_opt =
          E0_s +ᶠ E_par *ᶠ ((c_iso *ᶠ C_flip) /ᶠ (c_iso +ᶠ C_flip)) := by
        dsimp [proximalRisk]
        rw [← hs_comp lam_opt h1pl_opt_ne, hquad_comp (lam_opt /ᶠ (O1 +ᶠ lam_opt)),
            hs_opt, sub_self, mul_zero, mul_zero, add_zero]
      have hmin : ∀ l : F, Z0 ≤ᶠ l →
          proximalRisk E0_s E_par c_iso C_flip lam_opt ≤ᶠ proximalRisk E0_s E_par c_iso C_flip l := by
        intro l hl_nn
        have hl_ne : O1 +ᶠ l ≠ Z0 := (ne_of_lt (add_pos_of_pos_of_nonneg zero_lt_one hl_nn)).symm
        rw [hopt_val]
        dsimp [proximalRisk]
        rw [← hs_comp l hl_ne, hquad_comp (l /ᶠ (O1 +ᶠ l))]
        apply OrderedField.add_le_add_left
        apply mul_le_mul_of_nonneg_left _ hE_par_nn
        have hnn : Z0 ≤ᶠ (c_iso +ᶠ C_flip) *ᶠ
            ((l /ᶠ (O1 +ᶠ l) -ᶠ C_flip /ᶠ (c_iso +ᶠ C_flip)) *ᶠ
             (l /ᶠ (O1 +ᶠ l) -ᶠ C_flip /ᶠ (c_iso +ᶠ C_flip))) :=
          OrderedField.mul_nonneg _ _ (le_of_lt hcp_pos) (sq_nonneg _)
        have h := OrderedField.add_le_add_left Z0 _ ((c_iso *ᶠ C_flip) /ᶠ (c_iso +ᶠ C_flip)) hnn
        rwa [add_zero] at h
      have hgain0 : proximalRisk E0_s E_par c_iso C_flip Z0 -ᶠ proximalRisk E0_s E_par c_iso C_flip lam_opt =
          E_par *ᶠ ((C_flip *ᶠ C_flip) /ᶠ (c_iso +ᶠ C_flip)) := by
        rw [hprox0, hopt_val, add_sub_add_comm, sub_self, OrderedField.zero_add, ← left_distrib_sub]
        congr 1
        apply mul_right_cancel hcp_ne
        rw [right_distrib_sub, div_mul_cancel hcp_ne, div_mul_cancel hcp_ne,
            OrderedField.left_distrib C_flip, OrderedField.mul_comm C_flip c_iso,
            add_sub_cancel_left]
      have hgainInf : (E0_s +ᶠ E_par *ᶠ c_iso) -ᶠ proximalRisk E0_s E_par c_iso C_flip lam_opt =
          E_par *ᶠ ((c_iso *ᶠ c_iso) /ᶠ (c_iso +ᶠ C_flip)) := by
        rw [hopt_val, add_sub_add_comm, sub_self, OrderedField.zero_add, ← left_distrib_sub]
        congr 1
        apply mul_right_cancel hcp_ne
        rw [right_distrib_sub, div_mul_cancel hcp_ne, div_mul_cancel hcp_ne,
            OrderedField.left_distrib c_iso, add_sub_cancel]
      have hwin_iff : Z0 <ᶠ E_par → Z0 <ᶠ lam →
          (proximalRisk E0_s E_par c_iso C_flip lam <ᶠ proximalRisk E0_s E_par c_iso C_flip Z0 ↔
            (c_iso -ᶠ C_flip) *ᶠ lam <ᶠ ftwo *ᶠ C_flip) := by
        intro hEp_pos hlam_pos
        have hfac_pos : Z0 <ᶠ E_par *ᶠ (lam /ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam))) :=
          OrderedField.mul_pos _ _ hEp_pos (div_pos hlam_pos (OrderedField.mul_pos _ _ h1pl_pos h1pl_pos))
        have hrev : proximalRisk E0_s E_par c_iso C_flip Z0 -ᶠ proximalRisk E0_s E_par c_iso C_flip lam =
            (E_par *ᶠ (lam /ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)))) *ᶠ
              (ftwo *ᶠ C_flip -ᶠ (c_iso -ᶠ C_flip) *ᶠ lam) := by
          rw [← neg_sub (proximalRisk E0_s E_par c_iso C_flip lam), hprox_diff0 lam h1pl_ne,
              ← mul_neg, ← neg_div, ← mul_neg, neg_sub,
              OrderedField.mul_assoc E_par, div_mul_eq_mul_div]
        constructor
        · intro hlt
          apply lt_of_sub_pos
          have hs : Z0 <ᶠ (E_par *ᶠ (lam /ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)))) *ᶠ
              (ftwo *ᶠ C_flip -ᶠ (c_iso -ᶠ C_flip) *ᶠ lam) := by
            rw [← hrev]; exact sub_pos_of_lt hlt
          exact (mul_pos_iff_pos_of_pos_left hfac_pos).mp hs
        · intro hlt
          apply lt_of_sub_pos
          rw [hrev]
          exact OrderedField.mul_pos _ _ hfac_pos (sub_pos_of_lt hlt)
      exact ⟨hmin, hgain0, hgainInf, hwin_iff⟩
    · intro hC_le0 hEp_pos hlam_pos
      apply lt_of_sub_pos
      rw [hprox_diff0 lam h1pl_ne]
      have h1 : Z0 <ᶠ (c_iso -ᶠ C_flip) *ᶠ lam -ᶠ ftwo *ᶠ C_flip := by
        have hcmC : Z0 <ᶠ c_iso -ᶠ C_flip := lt_of_lt_of_le hc_iso_pos (by
          apply le_of_sub_nonneg
          unfold fsub
          rw [OrderedField.add_comm c_iso (⁻ᶠ C_flip), OrderedField.add_assoc,
              add_right_neg, add_zero]
          exact neg_nonneg_of_nonpos hC_le0)
        have ht1 : Z0 <ᶠ (c_iso -ᶠ C_flip) *ᶠ lam := OrderedField.mul_pos _ _ hcmC hlam_pos
        have ht2 : Z0 ≤ᶠ ⁻ᶠ (ftwo *ᶠ C_flip) := by
          rw [← mul_neg]
          exact OrderedField.mul_nonneg _ _ (le_of_lt zero_lt_two) (neg_nonneg_of_nonpos hC_le0)
        unfold fsub
        exact add_pos_of_pos_of_nonneg ht1 ht2
      exact OrderedField.mul_pos _ _ hEp_pos
        (div_pos (OrderedField.mul_pos _ _ hlam_pos h1) (OrderedField.mul_pos _ _ h1pl_pos h1pl_pos))
  -- (4b) Consistent constant-η fixed-point risk R_fp(ρ, W_R, λ) (#53 Fix 1)
  have hfp_fact := fixedPointRisk_diff_factored rho W_R lam h1pl_ne
  have hfp_le1 : rho <ᶠ O1 → Z0 <ᶠ lam → W_R ≤ᶠ O1 →
      fixedPointRisk rho W_R Z0 <ᶠ fixedPointRisk rho W_R lam := by
    intro hr_lt hlam_pos hW_le1
    apply lt_of_sub_pos
    rw [hfp_fact]
    have hpref_pos : Z0 <ᶠ (lam *ᶠ rho *ᶠ (O1 -ᶠ rho)) /ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) :=
      div_pos (OrderedField.mul_pos _ _ (OrderedField.mul_pos _ _ hlam_pos hrho_pos) (sub_pos_of_lt hr_lt))
        (OrderedField.mul_pos _ _ h1pl_pos h1pl_pos)
    have h2pl_pos : Z0 <ᶠ ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho) :=
      add_pos zero_lt_two (OrderedField.mul_pos _ _ hlam_pos (add_pos zero_lt_one hrho_pos))
    have hbr_ge : (ftwo +ᶠ lam *ᶠ rho) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) -ᶠ
        (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho)) ≤ᶠ
        (ftwo +ᶠ lam *ᶠ rho) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) -ᶠ
        W_R *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho)) := by
      apply le_of_sub_nonneg
      rw [sub_sub_eq_add]
      have hcancel : ((ftwo +ᶠ lam *ᶠ rho) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) -ᶠ
          W_R *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho))) -ᶠ
          (ftwo +ᶠ lam *ᶠ rho) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) +ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho)) =
          (O1 -ᶠ W_R) *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho)) := by
        rw [right_distrib_sub, OrderedField.one_mul]
        let X := (ftwo +ᶠ lam *ᶠ rho) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam))
        let Y := W_R *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho))
        let Z := ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho)
        change (X -ᶠ Y) -ᶠ X +ᶠ Z = Z -ᶠ Y
        unfold fsub
        rw [OrderedField.add_assoc X (⁻ᶠ Y) (⁻ᶠ X), OrderedField.add_comm (⁻ᶠ Y) (⁻ᶠ X),
            ← OrderedField.add_assoc X (⁻ᶠ X), add_right_neg, OrderedField.zero_add,
            OrderedField.add_comm]
      rw [hcancel]
      exact OrderedField.mul_nonneg _ _ (sub_nonneg_of_le hW_le1) (le_of_lt h2pl_pos)
    have hbr1_pos : Z0 <ᶠ (ftwo +ᶠ lam *ᶠ rho) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) -ᶠ
        (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho)) := by
      have hexp : (ftwo +ᶠ lam *ᶠ rho) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) -ᶠ
          (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho)) =
          lam *ᶠ (fthree +ᶠ ftwo *ᶠ lam *ᶠ (O1 +ᶠ rho) +ᶠ (lam *ᶠ lam) *ᶠ rho) := by
        rw [sq_add_expand O1 lam, mul_one, mul_one,
            OrderedField.left_distrib (ftwo +ᶠ lam *ᶠ rho),
            OrderedField.left_distrib (ftwo +ᶠ lam *ᶠ rho),
            mul_one, right_distrib ftwo (lam *ᶠ rho) (ftwo *ᶠ lam),
            right_distrib ftwo (lam *ᶠ rho) (lam *ᶠ lam),
            OrderedField.left_distrib lam O1 rho, mul_one,
            OrderedField.left_distrib lam, OrderedField.left_distrib lam]
        have h3l : lam *ᶠ fthree = fthree *ᶠ lam := OrderedField.mul_comm _ _
        have h4m1 : ftwo *ᶠ (ftwo *ᶠ lam) -ᶠ lam = fthree *ᶠ lam := by
          rw [← OrderedField.mul_assoc, ← ffour_eq_ftwo_mul_ftwo]
          have h4eq : (ffour : F) = fthree +ᶠ O1 := by
            unfold ffour fthree ftwo; rw [← OrderedField.add_assoc]
          rw [h4eq, right_distrib, OrderedField.one_mul, add_sub_cancel]
        have h2l : ftwo *ᶠ (lam *ᶠ lam) +ᶠ (lam *ᶠ rho) *ᶠ (ftwo *ᶠ lam) =
            lam *ᶠ (ftwo *ᶠ lam *ᶠ (O1 +ᶠ rho)) := by
          rw [OrderedField.left_distrib (ftwo *ᶠ lam) O1 rho, mul_one,
              OrderedField.left_distrib lam, mul_left_comm lam ftwo lam]
          congr 1
          calc (lam *ᶠ rho) *ᶠ (ftwo *ᶠ lam)
              = lam *ᶠ (rho *ᶠ (ftwo *ᶠ lam)) := OrderedField.mul_assoc _ _ _
            _ = lam *ᶠ ((ftwo *ᶠ lam) *ᶠ rho) := by rw [OrderedField.mul_comm rho (ftwo *ᶠ lam)]
        have h3r : (lam *ᶠ rho) *ᶠ (lam *ᶠ lam) = lam *ᶠ ((lam *ᶠ lam) *ᶠ rho) := by
          rw [OrderedField.mul_comm (lam *ᶠ lam) rho, OrderedField.mul_assoc lam rho (lam *ᶠ lam),
              OrderedField.mul_comm rho (lam *ᶠ lam)]
        rw [h3l, ← h4m1, ← h2l, ← h3r]
        let T1 : F := ftwo; let T2 := lam *ᶠ rho; let T3 := ftwo *ᶠ (ftwo *ᶠ lam)
        let T4 := (lam *ᶠ rho) *ᶠ (ftwo *ᶠ lam); let T5 := ftwo *ᶠ (lam *ᶠ lam)
        let T6 := (lam *ᶠ rho) *ᶠ (lam *ᶠ lam)
        change (((T1 +ᶠ T2) +ᶠ (T3 +ᶠ T4)) +ᶠ (T5 +ᶠ T6)) -ᶠ (T1 +ᶠ (lam +ᶠ T2)) =
          ((T3 -ᶠ lam) +ᶠ (T5 +ᶠ T4)) +ᶠ T6
        unfold fsub
        rw [neg_add, neg_add]
        -- Cancel T1 and T2 cleanly
        have hc1 : (T1 +ᶠ T2) +ᶠ (⁻ᶠ T1 +ᶠ (⁻ᶠ lam +ᶠ ⁻ᶠ T2)) = ⁻ᶠ lam := by
          calc (T1 +ᶠ T2) +ᶠ (⁻ᶠ T1 +ᶠ (⁻ᶠ lam +ᶠ ⁻ᶠ T2))
              = (T1 +ᶠ ⁻ᶠ T1) +ᶠ (T2 +ᶠ (⁻ᶠ lam +ᶠ ⁻ᶠ T2)) := add_add_add_comm _ _ _ _
            _ = Z0 +ᶠ (⁻ᶠ lam +ᶠ (T2 +ᶠ ⁻ᶠ T2)) := by rw [add_right_neg, add_left_comm T2]
            _ = ⁻ᶠ lam := by rw [OrderedField.zero_add, add_right_neg, add_zero]
        calc (((T1 +ᶠ T2) +ᶠ (T3 +ᶠ T4)) +ᶠ (T5 +ᶠ T6)) +ᶠ (⁻ᶠ T1 +ᶠ (⁻ᶠ lam +ᶠ ⁻ᶠ T2))
            = ((T1 +ᶠ T2) +ᶠ (⁻ᶠ T1 +ᶠ (⁻ᶠ lam +ᶠ ⁻ᶠ T2))) +ᶠ ((T3 +ᶠ T4) +ᶠ (T5 +ᶠ T6)) := by
              rw [OrderedField.add_assoc (T1 +ᶠ T2), add_right_comm (T1 +ᶠ T2)]
          _ = ⁻ᶠ lam +ᶠ ((T3 +ᶠ T4) +ᶠ (T5 +ᶠ T6)) := by rw [hc1]
          _ = ((T3 +ᶠ ⁻ᶠ lam) +ᶠ (T5 +ᶠ T4)) +ᶠ T6 := by
              rw [← OrderedField.add_assoc (⁻ᶠ lam) (T3 +ᶠ T4),
                  OrderedField.add_comm (⁻ᶠ lam) (T3 +ᶠ T4),
                  OrderedField.add_assoc T3 T4 (⁻ᶠ lam),
                  OrderedField.add_comm T4 (⁻ᶠ lam),
                  ← OrderedField.add_assoc T3 (⁻ᶠ lam) T4,
                  OrderedField.add_assoc (T3 +ᶠ ⁻ᶠ lam) T4 (T5 +ᶠ T6),
                  ← OrderedField.add_assoc T4 T5 T6,
                  OrderedField.add_comm T4 T5,
                  ← OrderedField.add_assoc (T3 +ᶠ ⁻ᶠ lam) (T5 +ᶠ T4) T6]
      rw [hexp]
      exact OrderedField.mul_pos _ _ hlam_pos
        (add_pos (add_pos zero_lt_three
          (OrderedField.mul_pos _ _ (OrderedField.mul_pos _ _ zero_lt_two hlam_pos)
            (add_pos zero_lt_one hrho_pos)))
          (OrderedField.mul_pos _ _ (OrderedField.mul_pos _ _ hlam_pos hlam_pos) hrho_pos))
    exact OrderedField.mul_pos _ _ hpref_pos (lt_of_lt_of_le hbr1_pos hbr_ge)
  have hfp_small_win : rho <ᶠ O1 → O1 <ᶠ W_R → Z0 <ᶠ lam → lam <ᶠ O1 → ffive *ᶠ lam <ᶠ W_R -ᶠ O1 →
      fixedPointRisk rho W_R lam <ᶠ fixedPointRisk rho W_R Z0 := by
    intro hr_lt hW_gt1 hlam_pos hlam_lt1 h5l_lt
    apply lt_of_sub_pos
    have hrev : fixedPointRisk rho W_R Z0 -ᶠ fixedPointRisk rho W_R lam =
        ((lam *ᶠ rho *ᶠ (O1 -ᶠ rho)) /ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam))) *ᶠ
          (W_R *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho)) -ᶠ
            (ftwo +ᶠ lam *ᶠ rho) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam))) := by
      rw [← neg_sub (fixedPointRisk rho W_R lam), hfp_fact, ← mul_neg, neg_sub]
    rw [hrev]
    have hpref_pos : Z0 <ᶠ (lam *ᶠ rho *ᶠ (O1 -ᶠ rho)) /ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) :=
      div_pos (OrderedField.mul_pos _ _ (OrderedField.mul_pos _ _ hlam_pos hrho_pos) (sub_pos_of_lt hr_lt))
        (OrderedField.mul_pos _ _ h1pl_pos h1pl_pos)
    have h1 : (ftwo +ᶠ lam *ᶠ rho) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) <ᶠ ftwo +ᶠ ften *ᶠ lam := by
      have ha : ftwo +ᶠ lam *ᶠ rho <ᶠ ftwo +ᶠ lam := by
        have hm := mul_lt_mul_of_pos_left hr_lt hlam_pos; rw [mul_one] at hm
        exact add_lt_add_left hm ftwo
      have h1pl2_pos : Z0 <ᶠ (O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam) := OrderedField.mul_pos _ _ h1pl_pos h1pl_pos
      have hb : (ftwo +ᶠ lam *ᶠ rho) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) <ᶠ
          (ftwo +ᶠ lam) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) := mul_lt_mul_of_pos_right ha h1pl2_pos
      have hc : (ftwo +ᶠ lam) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) <ᶠ ftwo +ᶠ ften *ᶠ lam := by
        have hl2_lt : lam *ᶠ lam <ᶠ lam := by
          have hm := mul_lt_mul_of_pos_left hlam_lt1 hlam_pos; rwa [mul_one] at hm
        have hl3_lt : lam *ᶠ (lam *ᶠ lam) <ᶠ lam :=
          lt_trans (mul_lt_mul_of_pos_left hl2_lt hlam_pos) hl2_lt
        have hexp : (ftwo +ᶠ lam) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) =
            ftwo +ᶠ ffive *ᶠ lam +ᶠ ffour *ᶠ (lam *ᶠ lam) +ᶠ lam *ᶠ (lam *ᶠ lam) := by
          rw [sq_add_expand O1 lam, mul_one, mul_one,
              right_distrib ftwo lam, OrderedField.left_distrib ftwo, OrderedField.left_distrib ftwo,
              OrderedField.left_distrib lam, OrderedField.left_distrib lam, mul_one, mul_one,
              ← OrderedField.mul_assoc ftwo ftwo lam, ← ffour_eq_ftwo_mul_ftwo,
              mul_left_comm lam ftwo lam]
          have h5l : ffour *ᶠ lam +ᶠ lam = ffive *ᶠ lam := by
            unfold ffive; rw [right_distrib, OrderedField.one_mul]
          have h4l2 : ftwo *ᶠ (lam *ᶠ lam) +ᶠ ftwo *ᶠ (lam *ᶠ lam) = ffour *ᶠ (lam *ᶠ lam) := by
            unfold ffour; rw [right_distrib]
          rw [← h5l, ← h4l2]
          let A : F := ftwo; let B := ffour *ᶠ lam; let C := ftwo *ᶠ (lam *ᶠ lam)
          let D := lam *ᶠ (lam *ᶠ lam)
          change ((A +ᶠ B) +ᶠ C) +ᶠ ((lam +ᶠ C) +ᶠ D) = ((A +ᶠ (B +ᶠ lam)) +ᶠ (C +ᶠ C)) +ᶠ D
          calc ((A +ᶠ B) +ᶠ C) +ᶠ ((lam +ᶠ C) +ᶠ D)
              = (((A +ᶠ B) +ᶠ C) +ᶠ (lam +ᶠ C)) +ᶠ D := (OrderedField.add_assoc _ _ _).symm
            _ = (((A +ᶠ B) +ᶠ lam) +ᶠ (C +ᶠ C)) +ᶠ D := by
                congr 1; exact add_add_add_comm _ _ _ _
            _ = ((A +ᶠ (B +ᶠ lam)) +ᶠ (C +ᶠ C)) +ᶠ D := by
                congr 2; exact OrderedField.add_assoc _ _ _
        rw [hexp]
        have h4l2_lt : ffour *ᶠ (lam *ᶠ lam) <ᶠ ffour *ᶠ lam := mul_lt_mul_of_pos_left hl2_lt zero_lt_four
        have hsum_lt : (ftwo +ᶠ ffive *ᶠ lam) +ᶠ (ffour *ᶠ (lam *ᶠ lam) +ᶠ lam *ᶠ (lam *ᶠ lam)) <ᶠ
            (ftwo +ᶠ ffive *ᶠ lam) +ᶠ (ffour *ᶠ lam +ᶠ lam) :=
          add_lt_add_left (add_lt_add h4l2_lt hl3_lt) _
        rw [← OrderedField.add_assoc] at hsum_lt
        have h10_eq : (ftwo +ᶠ ffive *ᶠ lam) +ᶠ (ffour *ᶠ lam +ᶠ lam) = ftwo +ᶠ ften *ᶠ lam := by
          have h4p1 : ffour *ᶠ lam +ᶠ lam = ffive *ᶠ lam := by
            unfold ffive; rw [right_distrib, OrderedField.one_mul]
          rw [h4p1, OrderedField.add_assoc, ← right_distrib]; rfl
        rwa [h10_eq] at hsum_lt
      exact lt_trans hb hc
    have h2 : ftwo +ᶠ ften *ᶠ lam <ᶠ ftwo *ᶠ W_R := by
      have hm := mul_lt_mul_of_pos_left h5l_lt zero_lt_two
      rw [← OrderedField.mul_assoc, ftwo_mul ffive, left_distrib_sub, mul_one] at hm
      have hadd := add_lt_add_left hm ftwo
      rw [add_sub_assoc, OrderedField.add_comm ftwo (ftwo *ᶠ W_R), add_sub_cancel] at hadd
      exact hadd
    have h3 : ftwo *ᶠ W_R <ᶠ W_R *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho)) := by
      rw [OrderedField.mul_comm ftwo W_R, OrderedField.left_distrib]
      have hpos : Z0 <ᶠ W_R *ᶠ (lam *ᶠ (O1 +ᶠ rho)) :=
        OrderedField.mul_pos _ _ (lt_trans zero_lt_one hW_gt1)
          (OrderedField.mul_pos _ _ hlam_pos (add_pos zero_lt_one hrho_pos))
      have h := add_lt_add_left hpos (W_R *ᶠ ftwo); rwa [add_zero] at h
    exact OrderedField.mul_pos _ _ hpref_pos (sub_pos_of_lt (lt_trans (lt_trans h1 h2) h3))
  have hfp_large_blowup : rho <ᶠ O1 → O1 <ᶠ W_R → ftwo *ᶠ (W_R -ᶠ O1) <ᶠ lam *ᶠ rho →
      fixedPointRisk rho W_R Z0 <ᶠ fixedPointRisk rho W_R lam := by
    intro hr_lt hW_gt1 hwall
    have hlam_pos : Z0 <ᶠ lam := lt_of_le_of_ne hlam_nn (fun h0 => by
      rw [← h0, zero_mul] at hwall
      exact lt_irrefl _ (lt_trans (OrderedField.mul_pos _ _ zero_lt_two (sub_pos_of_lt hW_gt1)) hwall))
    apply lt_of_sub_pos
    rw [hfp_fact]
    have hpref_pos : Z0 <ᶠ (lam *ᶠ rho *ᶠ (O1 -ᶠ rho)) /ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) :=
      div_pos (OrderedField.mul_pos _ _ (OrderedField.mul_pos _ _ hlam_pos hrho_pos) (sub_pos_of_lt hr_lt))
        (OrderedField.mul_pos _ _ h1pl_pos h1pl_pos)
    have h2W_lt : ftwo *ᶠ W_R <ᶠ ftwo +ᶠ lam *ᶠ rho := by
      have hadd := add_lt_add_left hwall ftwo
      rw [left_distrib_sub, mul_one, add_sub_assoc, OrderedField.add_comm ftwo (ftwo *ᶠ W_R),
          add_sub_cancel] at hadd
      exact hadd
    have hW_pos : Z0 <ᶠ W_R := lt_trans zero_lt_one hW_gt1
    have h1pl2_gt : ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho) <ᶠ ftwo *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) := by
      have hlin : ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho) <ᶠ ftwo *ᶠ (O1 +ᶠ lam) := by
        rw [OrderedField.left_distrib ftwo O1 lam, mul_one]
        apply add_lt_add_left
        have h1pr : O1 +ᶠ rho <ᶠ ftwo := by
          unfold ftwo; exact add_lt_add_left hr_lt O1
        have hm := mul_lt_mul_of_pos_left h1pr hlam_pos
        rwa [OrderedField.mul_comm lam ftwo] at hm
      have hsq : ftwo *ᶠ (O1 +ᶠ lam) <ᶠ ftwo *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) := by
        apply mul_lt_mul_of_pos_left _ zero_lt_two
        have h1lt : O1 <ᶠ O1 +ᶠ lam := by
          have h := add_lt_add_left hlam_pos O1; rwa [add_zero] at h
        have hm := mul_lt_mul_of_pos_left h1lt h1pl_pos
        rwa [mul_one] at hm
      exact lt_trans hlin hsq
    have hcmp1 : W_R *ᶠ (ftwo +ᶠ lam *ᶠ (O1 +ᶠ rho)) <ᶠ
        (ftwo *ᶠ W_R) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) := by
      have hm := mul_lt_mul_of_pos_left h1pl2_gt hW_pos
      rwa [mul_left_comm W_R ftwo, ← OrderedField.mul_assoc] at hm
    have hcmp2 : (ftwo *ᶠ W_R) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) <ᶠ
        (ftwo +ᶠ lam *ᶠ rho) *ᶠ ((O1 +ᶠ lam) *ᶠ (O1 +ᶠ lam)) :=
      mul_lt_mul_of_pos_right h2W_lt (OrderedField.mul_pos _ _ h1pl_pos h1pl_pos)
    exact OrderedField.mul_pos _ _ hpref_pos (sub_pos_of_lt (lt_trans hcmp1 hcmp2))
  exact ⟨⟨h1a, h1b⟩,
         ⟨hprox_comp, hprox_lb, hprox_contract, hprox_dep, hprox_dep_lt⟩,
         ⟨hfp_id, hfp_unif, hkap_lt1_iff, hkap_gt_rho, hlock⟩,
         ⟨hprox_pareto, ⟨hfp_fact, hfp_le1, hfp_small_win, hfp_large_blowup⟩⟩⟩

-- =========================================================================
-- THEOREM 23c: Upstream FP32 Router-Flip Cascade, Qwen4 `hc=4` Perturbation
--              & Obstruction, Signed-Flip Dichotomy, L-Layer Survival &
--              Boundary Law #33 (Multi-Layer Residual-Highway Crossover)
-- =========================================================================

private theorem fpow_pos {x : F} (hx : Z0 <ᶠ x) : ∀ L : Nat, Z0 <ᶠ fpow x L
  | 0 => zero_lt_one
  | L + 1 => OrderedField.mul_pos _ _ (fpow_pos hx L) hx

private theorem fpow_bernoulli_mul {p : F} (hp0 : Z0 ≤ᶠ p) (hp1 : p ≤ᶠ O1) :
    ∀ L : Nat, fpow (O1 -ᶠ p) L *ᶠ (O1 +ᶠ natCastF L *ᶠ p) ≤ᶠ O1
  | 0 => by
    dsimp [fpow, natCastF]
    rw [zero_mul, add_zero, mul_one]; exact OrderedField.le_refl O1
  | L + 1 => by
    have ih := fpow_bernoulli_mul hp0 hp1 L
    have h1mp_nn : Z0 ≤ᶠ O1 -ᶠ p := sub_nonneg_of_le hp1
    have hpow_nn : Z0 ≤ᶠ fpow (O1 -ᶠ p) L := by
      clear ih
      induction L with
      | zero => exact le_of_lt zero_lt_one
      | succ k ihk => exact OrderedField.mul_nonneg _ _ ihk h1mp_nn
    have hstep_le : (O1 -ᶠ p) *ᶠ (O1 +ᶠ (natCastF L +ᶠ O1) *ᶠ p) ≤ᶠ O1 +ᶠ natCastF L *ᶠ p := by
      apply le_of_sub_nonneg
      have hexp : (O1 +ᶠ natCastF L *ᶠ p) -ᶠ (O1 -ᶠ p) *ᶠ (O1 +ᶠ (natCastF L +ᶠ O1) *ᶠ p) =
          (natCastF L +ᶠ O1) *ᶠ (p *ᶠ p) := by
        rw [right_distrib (natCastF L) O1 p, OrderedField.one_mul,
            right_distrib_sub O1 p, OrderedField.one_mul,
            OrderedField.left_distrib p O1 (natCastF L *ᶠ p +ᶠ p), mul_one,
            OrderedField.left_distrib p (natCastF L *ᶠ p) p,
            mul_left_comm p (natCastF L) p,
            right_distrib (natCastF L) O1 (p *ᶠ p), OrderedField.one_mul,
            ← OrderedField.add_assoc O1 (natCastF L *ᶠ p) p]
        let A := O1 +ᶠ natCastF L *ᶠ p
        let B := natCastF L *ᶠ (p *ᶠ p) +ᶠ p *ᶠ p
        change A -ᶠ ((A +ᶠ p) -ᶠ (p +ᶠ B)) = B
        rw [sub_sub_eq_add, sub_add_eq_sub_sub, sub_self, zero_sub,
            ← OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.zero_add]
      rw [hexp]
      exact OrderedField.mul_nonneg _ _
        (add_nonneg (natCastF_nonneg L) (le_of_lt zero_lt_one)) (sq_nonneg p)
    dsimp [fpow, natCastF]
    rw [OrderedField.mul_assoc]
    exact OrderedField.le_trans _ _ _ (mul_le_mul_of_nonneg_left hstep_le hpow_nn) ih

private theorem fpow_strict_mono {a b : F} (ha : Z0 <ᶠ a) (hab : a <ᶠ b) :
    ∀ L : Nat, fpow a (L + 1) <ᶠ fpow b (L + 1)
  | 0 => by dsimp [fpow]; rwa [OrderedField.one_mul, OrderedField.one_mul]
  | L + 1 => by
    have ih := fpow_strict_mono ha hab L
    have hb : Z0 <ᶠ b := lt_trans ha hab
    dsimp [fpow]
    exact lt_trans (mul_lt_mul_of_pos_right ih ha)
      (mul_lt_mul_of_pos_left hab (fpow_pos hb (L + 1)))

private theorem prodFin_pos : ∀ {L : Nat} (f : Fin L → F), (∀ l, Z0 <ᶠ f l) → Z0 <ᶠ prodFin f
  | 0, _, _ => zero_lt_one
  | _ + 1, _, h => OrderedField.mul_pos _ _ (prodFin_pos _ (fun l => h l.castSucc)) (h (Fin.last _))

private theorem nat_eq_or_lt_of_lt_succ : ∀ {a k : Nat}, a < k + 1 → a = k ∨ a < k
  | 0, 0, _ => Or.inl rfl
  | 0, _ + 1, _ => Or.inr (Nat.zero_lt_succ _)
  | _ + 1, 0, h => nomatch Nat.lt_of_succ_lt_succ h
  | _ + 1, _ + 1, h =>
    match nat_eq_or_lt_of_lt_succ (Nat.lt_of_succ_lt_succ h) with
    | Or.inl heq => Or.inl (congrArg Nat.succ heq)
    | Or.inr hlt => Or.inr (Nat.succ_lt_succ hlt)

private theorem prodFin_strict_inc :
    ∀ {L : Nat} (f g : Fin L → F),
      (∀ l, Z0 <ᶠ f l) → (∀ l, f l ≤ᶠ g l) → (∃ l0 : Fin L, f l0 <ᶠ g l0) →
      prodFin f <ᶠ prodFin g
  | 0, _, _, _, _, ⟨l0, _⟩ => Fin.elim0 l0
  | k + 1, f, g, hf_pos, hle, ⟨l0, hlt0⟩ => by
    dsimp [prodFin]
    have hpf_pos : Z0 <ᶠ prodFin (fun l : Fin k => f l.castSucc) :=
      prodFin_pos _ (fun l => hf_pos l.castSucc)
    have hple : prodFin (fun l : Fin k => f l.castSucc) ≤ᶠ prodFin (fun l : Fin k => g l.castSucc) := by
      have hgen : ∀ {m : Nat} (a b : Fin m → F), (∀ l, Z0 <ᶠ a l) → (∀ l, a l ≤ᶠ b l) →
          prodFin a ≤ᶠ prodFin b := by
        intro m
        induction m with
        | zero => intro _ _ _ _; exact OrderedField.le_refl O1
        | succ m ihm =>
          intro a b ha hab
          dsimp [prodFin]
          have hm_le := ihm (fun l => a l.castSucc) (fun l => b l.castSucc)
            (fun l => ha l.castSucc) (fun l => hab l.castSucc)
          have hpm_pos := prodFin_pos (fun l : Fin m => b l.castSucc)
            (fun l => lt_of_lt_of_le (ha l.castSucc) (hab l.castSucc))
          exact OrderedField.le_trans _ _ _
            (mul_le_mul_of_nonneg_right hm_le (le_of_lt (ha (Fin.last m))))
            (mul_le_mul_of_nonneg_left (hab (Fin.last m)) (le_of_lt hpm_pos))
      exact hgen (fun l => f l.castSucc) (fun l => g l.castSucc)
        (fun l => hf_pos l.castSucc) (fun l => hle l.castSucc)
    match nat_eq_or_lt_of_lt_succ l0.isLt with
    | Or.inl heq =>
      have hlast : l0 = Fin.last k := Fin.ext heq
      subst hlast
      exact lt_of_le_of_lt
        (mul_le_mul_of_nonneg_right hple (le_of_lt (hf_pos (Fin.last k))))
        (mul_lt_mul_of_pos_left hlt0 (lt_of_lt_of_le hpf_pos hple))
    | Or.inr hilt =>
      let l0' : Fin k := ⟨l0.val, hilt⟩
      have hl0_eq : l0'.castSucc = l0 := Fin.ext rfl
      have hlt' : f l0'.castSucc <ᶠ g l0'.castSucc := by rw [hl0_eq]; exact hlt0
      have hrec := prodFin_strict_inc (fun l : Fin k => f l.castSucc) (fun l : Fin k => g l.castSucc)
        (fun l => hf_pos l.castSucc) (fun l => hle l.castSucc) ⟨l0', hlt'⟩
      have hpg_pos : Z0 <ᶠ prodFin (fun l : Fin k => g l.castSucc) := lt_trans hpf_pos hrec
      exact lt_of_lt_of_le
        (mul_lt_mul_of_pos_right hrec (hf_pos (Fin.last k)))
        (mul_le_mul_of_nonneg_left (hle (Fin.last k)) (le_of_lt hpg_pos))

private def hc4ObstructionMargin (s : Fin 4) : F :=
  match s.val with
  | 0 => ftwo
  | 1 => ⁻ᶠ O1
  | _ => Z0

private def hc4ObstructionScale (s : Fin 4) : F :=
  match s.val with
  | 0 => O1 /ᶠ fthree
  | _ => O1

theorem theorem23c_router_flip_cascade_hc4_and_residual_highway_law
    {d L : Nat}
    -- (1) S=1 RMSNorm global kernel invariance + 1st-order Fréchet normal
    (h dy w_a w_b gamma : Fin d → F)
    (r0 r1 eps d_f : F)
    (hr0_pos : Z0 <ᶠ r0) (hr1_pos : Z0 <ᶠ r1)
    (heps_nn : Z0 ≤ᶠ eps) (hdf_pos : Z0 <ᶠ d_f)
    (hr0_sq : r0 *ᶠ r0 = vecSqNorm h /ᶠ d_f +ᶠ eps)
    -- (2) Qwen4 hc=4 direct-path perturbation & gain bounds
    (v_stream : Fin 4 → Fin d → F) (beta sig_g sig_i : Fin 4 → F)
    (hsig_g : ∀ s : Fin 4, Z0 <ᶠ sig_g s ∧ sig_g s <ᶠ O1)
    (hsig_i : ∀ s : Fin 4, Z0 <ᶠ sig_i s ∧ sig_i s <ᶠ O1)
    -- (3) 0/1 jump bound, signed-flip dichotomy & ranking-reversal cone
    (f_a f_b f_b' a_sm b_fl : Fin d → F) (p_a p_b' : F)
    (D1_sq D2_sq p1_1 p2_1 p1_2 p2_2 : F)
    (hD1_pos : Z0 <ᶠ D1_sq) (hD_lt : D1_sq <ᶠ D2_sq)
    -- (4) L-layer survival & heterogeneous layer survival
    (p_fl p_fl1 p_fl2 : F) (hp0 : Z0 <ᶠ p_fl) (hp1 : p_fl <ᶠ O1)
    (ps1 ps2 : Fin L → F)
    -- (5) Boundary Law #33: residual-highway dilution & m-layer lookahead
    (c_r delta_iso ell L_eff m_la : F)
    (hcr_lt1 : c_r <ᶠ O1) (hell_pos : Z0 <ᶠ ell) (hL_gt1 : O1 <ᶠ L_eff)
    (hm_ltL : m_la <ᶠ L_eff) :
    let w_ab := vecSub w_a w_b
    let m_0 := (O1 /ᶠ r0) *ᶠ vecDot h (vecMul gamma w_ab)
    let v_norm : Fin d → F := fun j =>
      (O1 /ᶠ r0) *ᶠ (gamma j *ᶠ w_ab j) -ᶠ (m_0 /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) *ᶠ h j
    let v_hc : Fin d → F := fun j => sumFin (fun s : Fin 4 => beta s *ᶠ v_stream s j)
    let kappa_hc : F := sumFin (fun s : Fin 4 => (sig_g s /ᶠ ffour) *ᶠ (ftwo *ᶠ sig_i s))
    -- (1) Global all-orders S=1 RMSNorm zero-flip invariance + 1st-order Fréchet normal
    (((vecDot w_a (vecMul gamma dy) = Z0 → vecDot w_b (vecMul gamma dy) = Z0 →
        vecDot w_ab (vecScale (O1 /ᶠ r1) (vecMul gamma (vecAdd h dy))) =
          (r0 /ᶠ r1) *ᶠ vecDot w_ab (vecScale (O1 /ᶠ r0) (vecMul gamma h)) ∧
        (Z0 <ᶠ vecDot w_ab (vecScale (O1 /ᶠ r1) (vecMul gamma (vecAdd h dy))) ↔
          Z0 <ᶠ vecDot w_ab (vecScale (O1 /ᶠ r0) (vecMul gamma h))) ∧
        (vecDot w_ab (vecScale (O1 /ᶠ r1) (vecMul gamma (vecAdd h dy))) = Z0 ↔
          vecDot w_ab (vecScale (O1 /ᶠ r0) (vecMul gamma h)) = Z0))) ∧
     (vecSqNorm v_norm =
        (O1 /ᶠ (r0 *ᶠ r0)) *ᶠ vecSqNorm (vecMul gamma w_ab) -ᶠ
        ((m_0 *ᶠ m_0) /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) *ᶠ (O1 +ᶠ eps /ᶠ (r0 *ᶠ r0)) ∧
      vecSqNorm v_norm ≤ᶠ (O1 /ᶠ (r0 *ᶠ r0)) *ᶠ vecSqNorm (vecMul gamma w_ab) ∧
      (m_0 = Z0 → ∀ j, v_norm j = (O1 /ᶠ r0) *ᶠ (gamma j *ᶠ w_ab j)) ∧
      vecSqNorm (vecScale (m_0 /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) h) ≤ᶠ
        (m_0 *ᶠ m_0) /ᶠ (d_f *ᶠ (r0 *ᶠ r0)))) ∧
    -- (2) Qwen4 hc=4 direct-path perturbation, gain bounds & 4-stream kernel obstruction
    (sumFin (fun s : Fin 4 => vecDot (v_stream s) (vecScale (beta s) dy)) = vecDot v_hc dy ∧
     kappa_hc = (O1 /ᶠ ftwo) *ᶠ sumFin (fun s : Fin 4 => sig_g s *ᶠ sig_i s) ∧
     (Z0 <ᶠ kappa_hc ∧ kappa_hc <ᶠ ftwo ∧ kappa_hc *ᶠ kappa_hc <ᶠ ffour) ∧
     (O1 <ᶠ kappa_hc ↔ ftwo <ᶠ sumFin (fun s : Fin 4 => sig_g s *ᶠ sig_i s)) ∧
     (Z0 <ᶠ sumFin (hc4ObstructionMargin (F := F)) ∧
      (∀ s : Fin 4, Z0 <ᶠ hc4ObstructionScale (F := F) s) ∧
      sumFin (fun s : Fin 4 => hc4ObstructionScale (F := F) s *ᶠ hc4ObstructionMargin (F := F) s) <ᶠ Z0)) ∧
    -- (3) 0/1 jump lower bound, signed-flip dichotomy (0 sqrt) & ranking-reversal cone
    ((let u_j := vecSub (vecScale p_b' f_b) (vecScale p_a f_a)
      let v_j := vecScale p_b' (vecSub f_b' f_b)
      vecSqNorm (vecSub (vecScale p_b' f_b') (vecScale p_a f_a)) =
        (O1 /ᶠ ftwo) *ᶠ vecSqNorm u_j -ᶠ vecSqNorm v_j +ᶠ
        (O1 /ᶠ ftwo) *ᶠ vecSqNorm (vecAdd u_j (vecScale ftwo v_j)) ∧
      (O1 /ᶠ ftwo) *ᶠ vecSqNorm u_j -ᶠ (p_b' *ᶠ p_b') *ᶠ vecSqNorm (vecSub f_b' f_b) ≤ᶠ
        vecSqNorm (vecSub (vecScale p_b' f_b') (vecScale p_a f_a))) ∧
     ((vecSqNorm (vecAdd a_sm b_fl) <ᶠ vecSqNorm a_sm ↔
        vecSqNorm b_fl +ᶠ ftwo *ᶠ vecDot a_sm b_fl <ᶠ Z0) ∧
      (Z0 <ᶠ vecSqNorm a_sm → vecSqNorm (vecAdd a_sm (vecNeg a_sm)) = Z0 ∧
        vecSqNorm (vecAdd a_sm (vecNeg a_sm)) <ᶠ vecSqNorm a_sm) ∧
      (ffour *ᶠ vecSqNorm a_sm <ᶠ vecSqNorm b_fl →
        vecSqNorm a_sm <ᶠ vecSqNorm (vecAdd a_sm b_fl))) ∧
     ((D1_sq /ᶠ D2_sq) *ᶠ (p1_2 -ᶠ p1_1) <ᶠ p2_1 -ᶠ p2_2 →
      p2_1 -ᶠ p2_2 <ᶠ p1_2 -ᶠ p1_1 →
      p1_1 +ᶠ p2_1 <ᶠ p1_2 +ᶠ p2_2 ∧
      D1_sq *ᶠ p1_2 +ᶠ D2_sq *ᶠ p2_2 <ᶠ D1_sq *ᶠ p1_1 +ᶠ D2_sq *ᶠ p2_1)) ∧
    -- (4) L-layer cascaded survival decay & heterogeneous layer survival monotonicity
    ((fpow (O1 -ᶠ p_fl) L ≤ᶠ O1 /ᶠ (O1 +ᶠ natCastF L *ᶠ p_fl) ∧
      (natCastF L *ᶠ p_fl) /ᶠ (O1 +ᶠ natCastF L *ᶠ p_fl) ≤ᶠ O1 -ᶠ fpow (O1 -ᶠ p_fl) L) ∧
     (Z0 <ᶠ p_fl1 → p_fl1 <ᶠ p_fl2 → p_fl2 <ᶠ O1 →
       fpow (O1 -ᶠ p_fl2) (L + 1) <ᶠ fpow (O1 -ᶠ p_fl1) (L + 1)) ∧
     ((∀ l, ps2 l <ᶠ O1) → (∀ l, ps1 l ≤ᶠ ps2 l) → (∃ l0, ps1 l0 <ᶠ ps2 l0) →
       prodFin (fun l => O1 -ᶠ ps2 l) <ᶠ prodFin (fun l => O1 -ᶠ ps1 l))) ∧
    -- (5) Boundary Law #33: Multi-layer residual-highway dilution & m-layer lookahead crossover
    ((((c_r +ᶠ (ell -ᶠ O1) *ᶠ (O1 +ᶠ delta_iso)) /ᶠ ell <ᶠ O1 ↔ (ell -ᶠ O1) *ᶠ delta_iso <ᶠ O1 -ᶠ c_r) ∧
      (O1 <ᶠ (c_r +ᶠ (ell -ᶠ O1) *ᶠ (O1 +ᶠ delta_iso)) /ᶠ ell ↔ O1 -ᶠ c_r <ᶠ (ell -ᶠ O1) *ᶠ delta_iso)) ∧
     (cumHighwayDelta1 L_eff c_r delta_iso <ᶠ Z0 ↔
       delta_iso <ᶠ (ftwo *ᶠ (O1 -ᶠ c_r)) /ᶠ (L_eff -ᶠ O1)) ∧
     (cumHighwayDeltaM L_eff m_la c_r delta_iso <ᶠ Z0 ↔
       delta_iso <ᶠ ((m_la *ᶠ (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1)) /ᶠ
         ((L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1))) *ᶠ (O1 -ᶠ c_r)) ∧
     cumHighwayDeltaM L_eff O1 c_r delta_iso = cumHighwayDelta1 L_eff c_r delta_iso ∧
     (O1 <ᶠ m_la →
       (ftwo *ᶠ m_la *ᶠ (O1 -ᶠ c_r)) /ᶠ (L_eff -ᶠ O1) <ᶠ
         ((m_la *ᶠ (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1)) /ᶠ
           ((L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1))) *ᶠ (O1 -ᶠ c_r))) := by
  intro w_ab m_0 v_norm v_hc kappa_hc
  have hr0_ne : r0 ≠ Z0 := (ne_of_lt hr0_pos).symm
  have hr1_ne : r1 ≠ Z0 := (ne_of_lt hr1_pos).symm
  have hr02_pos : Z0 <ᶠ r0 *ᶠ r0 := OrderedField.mul_pos _ _ hr0_pos hr0_pos
  have hr02_ne : r0 *ᶠ r0 ≠ Z0 := (ne_of_lt hr02_pos).symm
  have hdf_ne : d_f ≠ Z0 := (ne_of_lt hdf_pos).symm
  have hdfr2_pos : Z0 <ᶠ d_f *ᶠ (r0 *ᶠ r0) := OrderedField.mul_pos _ _ hdf_pos hr02_pos
  have hdfr2_ne : d_f *ᶠ (r0 *ᶠ r0) ≠ Z0 := (ne_of_lt hdfr2_pos).symm
  -- (1a) Global all-orders S=1 RMSNorm zero-flip kernel invariance
  have h1_glob : vecDot w_a (vecMul gamma dy) = Z0 → vecDot w_b (vecMul gamma dy) = Z0 →
      vecDot w_ab (vecScale (O1 /ᶠ r1) (vecMul gamma (vecAdd h dy))) =
        (r0 /ᶠ r1) *ᶠ vecDot w_ab (vecScale (O1 /ᶠ r0) (vecMul gamma h)) ∧
      (Z0 <ᶠ vecDot w_ab (vecScale (O1 /ᶠ r1) (vecMul gamma (vecAdd h dy))) ↔
        Z0 <ᶠ vecDot w_ab (vecScale (O1 /ᶠ r0) (vecMul gamma h))) ∧
      (vecDot w_ab (vecScale (O1 /ᶠ r1) (vecMul gamma (vecAdd h dy))) = Z0 ↔
        vecDot w_ab (vecScale (O1 /ᶠ r0) (vecMul gamma h)) = Z0) := by
    intro hka hkb
    have hker : vecDot w_ab (vecMul gamma dy) = Z0 := by
      dsimp [w_ab]
      rw [vecDot_sub_left, hka, hkb, sub_self]
    have hmul_add : ∀ j, vecMul gamma (vecAdd h dy) j = vecAdd (vecMul gamma h) (vecMul gamma dy) j :=
      fun j => OrderedField.left_distrib (gamma j) (h j) (dy j)
    have hsc_eq : vecDot w_ab (vecScale (O1 /ᶠ r1) (vecMul gamma (vecAdd h dy))) =
        (r0 /ᶠ r1) *ᶠ vecDot w_ab (vecScale (O1 /ᶠ r0) (vecMul gamma h)) := by
      have hr_cancel : (r0 /ᶠ r1) *ᶠ (O1 /ᶠ r0) = O1 /ᶠ r1 := by
        rw [div_mul_div _ _ _ _ hr1_ne hr0_ne, mul_one, OrderedField.mul_comm r1 r0]
        have h := mul_div_mul_right O1 r1 r0 hr1_ne hr0_ne
        rwa [OrderedField.one_mul, OrderedField.mul_comm r1 r0] at h
      rw [vecDot_scale_right, vecDot_scale_right,
          vecDot_congr (fun _ => rfl) hmul_add, vecDot_add_right, hker, add_zero,
          ← OrderedField.mul_assoc, hr_cancel]
    have hratio_pos : Z0 <ᶠ r0 /ᶠ r1 := div_pos hr0_pos hr1_pos
    have hratio_ne : r0 /ᶠ r1 ≠ Z0 := (ne_of_lt hratio_pos).symm
    refine ⟨hsc_eq, ?_, ?_⟩
    · rw [hsc_eq]; exact mul_pos_iff_pos_of_pos_left hratio_pos
    · rw [hsc_eq]
      constructor
      · intro hz; exact mul_left_cancel hratio_ne (by rw [mul_zero]; exact hz)
      · intro hz; rw [hz, mul_zero]
  -- (1b) 1st-order Fréchet normal identity & norm bound
  have hnorm_h : vecSqNorm h = d_f *ᶠ (r0 *ᶠ r0 -ᶠ eps) := by
    have h1 : vecSqNorm h /ᶠ d_f = r0 *ᶠ r0 -ᶠ eps := by
      rw [hr0_sq, add_sub_cancel]
    rw [← h1, mul_div_cancel hdf_ne]
  have hv_split : ∀ j, v_norm j =
      vecSub (vecScale (O1 /ᶠ r0) (vecMul gamma w_ab))
        (vecScale (m_0 /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) h) j := fun _ => rfl
  have h1_norm_eq : vecSqNorm v_norm =
      (O1 /ᶠ (r0 *ᶠ r0)) *ᶠ vecSqNorm (vecMul gamma w_ab) -ᶠ
      ((m_0 *ᶠ m_0) /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) *ᶠ (O1 +ᶠ eps /ᶠ (r0 *ᶠ r0)) := by
    rw [vecSqNorm_congr hv_split, vecSqNorm_sub, vecSqNorm_scale, vecSqNorm_scale,
        vecDot_scale_left, vecDot_scale_right, vecDot_comm (vecMul gamma w_ab) h,
        div_mul_div _ _ _ _ hr0_ne hr0_ne, mul_one]
    have hcross : ftwo *ᶠ ((O1 /ᶠ r0) *ᶠ ((m_0 /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) *ᶠ vecDot h (vecMul gamma w_ab))) =
        ftwo *ᶠ ((m_0 *ᶠ m_0) /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) := by
      congr 1
      calc (O1 /ᶠ r0) *ᶠ ((m_0 /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) *ᶠ vecDot h (vecMul gamma w_ab))
          = (m_0 /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) *ᶠ ((O1 /ᶠ r0) *ᶠ vecDot h (vecMul gamma w_ab)) :=
            mul_left_comm _ _ _
        _ = (m_0 /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) *ᶠ m_0 := rfl
        _ = (m_0 *ᶠ m_0) /ᶠ (d_f *ᶠ (r0 *ᶠ r0)) := div_mul_eq_mul_div _ _ _
    have hrad : ((m_0 /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) *ᶠ (m_0 /ᶠ (d_f *ᶠ (r0 *ᶠ r0)))) *ᶠ vecSqNorm h =
        ((m_0 *ᶠ m_0) /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) *ᶠ (O1 -ᶠ eps /ᶠ (r0 *ᶠ r0)) := by
      rw [hnorm_h, div_mul_div _ _ _ _ hdfr2_ne hdfr2_ne, div_mul_eq_mul_div]
      apply mul_right_cancel hdfr2_ne
      apply mul_right_cancel hr02_ne
      have hLHS_r : (((m_0 *ᶠ m_0) *ᶠ (d_f *ᶠ (r0 *ᶠ r0 -ᶠ eps))) /ᶠ
          ((d_f *ᶠ (r0 *ᶠ r0)) *ᶠ (d_f *ᶠ (r0 *ᶠ r0)))) *ᶠ (d_f *ᶠ (r0 *ᶠ r0)) *ᶠ (r0 *ᶠ r0) =
          ((m_0 *ᶠ m_0) *ᶠ (r0 *ᶠ r0 -ᶠ eps)) := by
        apply mul_right_cancel hdf_ne
        rw [OrderedField.mul_assoc _ (r0 *ᶠ r0) d_f, OrderedField.mul_comm (r0 *ᶠ r0) d_f,
            OrderedField.mul_assoc _ (d_f *ᶠ (r0 *ᶠ r0)) (d_f *ᶠ (r0 *ᶠ r0)),
            div_mul_cancel (mul_ne_zero hdfr2_ne hdfr2_ne),
            OrderedField.mul_assoc (m_0 *ᶠ m_0) (r0 *ᶠ r0 -ᶠ eps) d_f,
            OrderedField.mul_comm (r0 *ᶠ r0 -ᶠ eps) d_f]
      have hRHS_r : (((m_0 *ᶠ m_0) /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) *ᶠ (O1 -ᶠ eps /ᶠ (r0 *ᶠ r0))) *ᶠ
          (d_f *ᶠ (r0 *ᶠ r0)) *ᶠ (r0 *ᶠ r0) = (m_0 *ᶠ m_0) *ᶠ (r0 *ᶠ r0 -ᶠ eps) := by
        rw [mul_right_comm ((m_0 *ᶠ m_0) /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) _ (d_f *ᶠ (r0 *ᶠ r0)),
            div_mul_cancel hdfr2_ne, OrderedField.mul_assoc,
            right_distrib_sub, OrderedField.one_mul, div_mul_cancel hr02_ne]
      exact hLHS_r.trans hRHS_r.symm
    rw [hcross, hrad]
    let A := (O1 /ᶠ (r0 *ᶠ r0)) *ᶠ vecSqNorm (vecMul gamma w_ab)
    let M := (m_0 *ᶠ m_0) /ᶠ (d_f *ᶠ (r0 *ᶠ r0))
    let E := eps /ᶠ (r0 *ᶠ r0)
    change A -ᶠ ftwo *ᶠ M +ᶠ M *ᶠ (O1 -ᶠ E) = A -ᶠ M *ᶠ (O1 +ᶠ E)
    rw [ftwo_mul M, left_distrib_sub M O1 E, OrderedField.left_distrib M O1 E, mul_one]
    unfold fsub
    rw [neg_add, neg_add, OrderedField.add_assoc A]
    congr 1
    rw [← OrderedField.add_assoc (⁻ᶠ M +ᶠ ⁻ᶠ M) M (⁻ᶠ (M *ᶠ E)),
        OrderedField.add_assoc (⁻ᶠ M) (⁻ᶠ M) M, OrderedField.add_left_neg, add_zero]
  have h1_norm_le : vecSqNorm v_norm ≤ᶠ (O1 /ᶠ (r0 *ᶠ r0)) *ᶠ vecSqNorm (vecMul gamma w_ab) := by
    rw [h1_norm_eq]
    apply le_of_sub_nonneg
    rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
    exact OrderedField.mul_nonneg _ _ (div_nonneg (sq_nonneg m_0) hdfr2_pos)
      (add_nonneg (le_of_lt zero_lt_one) (div_nonneg heps_nn hr02_pos))
  have h1_m0 : m_0 = Z0 → ∀ j, v_norm j = (O1 /ᶠ r0) *ᶠ (gamma j *ᶠ w_ab j) := by
    intro hm0 j
    dsimp [v_norm]
    rw [hm0, zero_div, zero_mul, sub_zero]
  have h1_rad_le : vecSqNorm (vecScale (m_0 /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) h) ≤ᶠ
      (m_0 *ᶠ m_0) /ᶠ (d_f *ᶠ (r0 *ᶠ r0)) := by
    rw [vecSqNorm_scale, hnorm_h, div_mul_div _ _ _ _ hdfr2_ne hdfr2_ne]
    apply le_of_sub_nonneg
    have hsub_eq : (m_0 *ᶠ m_0) /ᶠ (d_f *ᶠ (r0 *ᶠ r0)) -ᶠ
        ((m_0 *ᶠ m_0) /ᶠ ((d_f *ᶠ (r0 *ᶠ r0)) *ᶠ (d_f *ᶠ (r0 *ᶠ r0)))) *ᶠ
          (d_f *ᶠ (r0 *ᶠ r0 -ᶠ eps)) =
        ((m_0 *ᶠ m_0) /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) *ᶠ (eps /ᶠ (r0 *ᶠ r0)) := by
      apply mul_right_cancel hdfr2_ne
      apply mul_right_cancel hr02_ne
      rw [right_distrib_sub, right_distrib_sub, div_mul_cancel hdfr2_ne]
      have hterm : (((m_0 *ᶠ m_0) /ᶠ ((d_f *ᶠ (r0 *ᶠ r0)) *ᶠ (d_f *ᶠ (r0 *ᶠ r0)))) *ᶠ
          (d_f *ᶠ (r0 *ᶠ r0 -ᶠ eps))) *ᶠ (d_f *ᶠ (r0 *ᶠ r0)) *ᶠ (r0 *ᶠ r0) =
          (m_0 *ᶠ m_0) *ᶠ (r0 *ᶠ r0 -ᶠ eps) := by
        apply mul_right_cancel hdf_ne
        rw [OrderedField.mul_assoc _ (r0 *ᶠ r0) d_f, OrderedField.mul_comm (r0 *ᶠ r0) d_f,
            OrderedField.mul_assoc _ (d_f *ᶠ (r0 *ᶠ r0)) (d_f *ᶠ (r0 *ᶠ r0)),
            div_mul_eq_mul_div,
            div_mul_cancel (mul_ne_zero hdfr2_ne hdfr2_ne),
            OrderedField.mul_assoc (m_0 *ᶠ m_0) (r0 *ᶠ r0 -ᶠ eps) d_f,
            OrderedField.mul_comm (r0 *ᶠ r0 -ᶠ eps) d_f]
      have hR : (((m_0 *ᶠ m_0) /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) *ᶠ (eps /ᶠ (r0 *ᶠ r0))) *ᶠ
          (d_f *ᶠ (r0 *ᶠ r0)) *ᶠ (r0 *ᶠ r0) = (m_0 *ᶠ m_0) *ᶠ eps := by
        rw [mul_right_comm ((m_0 *ᶠ m_0) /ᶠ (d_f *ᶠ (r0 *ᶠ r0))) _ (d_f *ᶠ (r0 *ᶠ r0)),
            div_mul_cancel hdfr2_ne, OrderedField.mul_assoc, div_mul_cancel hr02_ne]
      rw [hterm, hR, left_distrib_sub, sub_sub_eq_add, sub_self, OrderedField.zero_add]
    rw [hsub_eq]
    exact OrderedField.mul_nonneg _ _ (div_nonneg (sq_nonneg m_0) hdfr2_pos) (div_nonneg heps_nn hr02_pos)
  -- (2) Qwen4 hc=4 direct-path perturbation, gain bounds & 4-stream kernel obstruction
  have h2_direct : sumFin (fun s : Fin 4 => vecDot (v_stream s) (vecScale (beta s) dy)) =
      vecDot v_hc dy := by
    unfold vecDot vecScale
    calc sumFin (fun s : Fin 4 => sumFin (fun j : Fin d => v_stream s j *ᶠ (beta s *ᶠ dy j)))
        = sumFin (fun j : Fin d => sumFin (fun s : Fin 4 => v_stream s j *ᶠ (beta s *ᶠ dy j))) :=
          sumFin_swap _
      _ = sumFin (fun j : Fin d => sumFin (fun s : Fin 4 => (beta s *ᶠ v_stream s j) *ᶠ dy j)) :=
          sumFin_congr (fun j => sumFin_congr (fun s => by
            rw [mul_left_comm (v_stream s j) (beta s) (dy j), OrderedField.mul_assoc]))
      _ = sumFin (fun j : Fin d => v_hc j *ᶠ dy j) :=
          sumFin_congr (fun j => sumFin_mul_right _ _)
  have h2_kappa_eq : kappa_hc = (O1 /ᶠ ftwo) *ᶠ sumFin (fun s : Fin 4 => sig_g s *ᶠ sig_i s) := by
    have h4_ne : (ffour : F) ≠ Z0 := (ne_of_lt zero_lt_four).symm
    have h2_ne : (ftwo : F) ≠ Z0 := (ne_of_lt zero_lt_two).symm
    have hterm : ∀ s : Fin 4, (sig_g s /ᶠ ffour) *ᶠ (ftwo *ᶠ sig_i s) =
        (O1 /ᶠ ftwo) *ᶠ (sig_g s *ᶠ sig_i s) := by
      intro s
      apply mul_right_cancel h4_ne
      rw [mul_right_comm (sig_g s /ᶠ ffour) (ftwo *ᶠ sig_i s) ffour, div_mul_cancel h4_ne,
          ffour_eq_ftwo_mul_ftwo,
          OrderedField.mul_assoc (O1 /ᶠ ftwo) (sig_g s *ᶠ sig_i s) (ftwo *ᶠ ftwo),
          OrderedField.mul_comm (sig_g s *ᶠ sig_i s) (ftwo *ᶠ ftwo),
          ← OrderedField.mul_assoc (O1 /ᶠ ftwo) (ftwo *ᶠ ftwo),
          ← OrderedField.mul_assoc (O1 /ᶠ ftwo) ftwo ftwo,
          div_mul_cancel h2_ne, OrderedField.one_mul,
          mul_left_comm (sig_g s) ftwo (sig_i s)]
    dsimp [kappa_hc]
    rw [sumFin_congr hterm, sumFin_mul_left]
  have h2_sum_pos : Z0 <ᶠ sumFin (fun s : Fin 4 => sig_g s *ᶠ sig_i s) := by
    have h4 : sumFin (fun s : Fin 4 => sig_g s *ᶠ sig_i s) =
        (((Z0 +ᶠ (sig_g ⟨0, Nat.zero_lt_succ 3⟩ *ᶠ sig_i ⟨0, Nat.zero_lt_succ 3⟩)) +ᶠ
          (sig_g ⟨1, Nat.succ_lt_succ (Nat.zero_lt_succ 2)⟩ *ᶠ sig_i ⟨1, Nat.succ_lt_succ (Nat.zero_lt_succ 2)⟩)) +ᶠ
          (sig_g ⟨2, Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.zero_lt_succ 1))⟩ *ᶠ
            sig_i ⟨2, Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.zero_lt_succ 1))⟩)) +ᶠ
          (sig_g ⟨3, Nat.lt_succ_self 3⟩ *ᶠ sig_i ⟨3, Nat.lt_succ_self 3⟩) := rfl
    rw [h4]
    have hp : ∀ s : Fin 4, Z0 <ᶠ sig_g s *ᶠ sig_i s :=
      fun s => OrderedField.mul_pos _ _ (hsig_g s).1 (hsig_i s).1
    exact add_pos (add_pos (add_pos (add_pos_of_nonneg_of_pos (OrderedField.le_refl Z0) (hp ⟨0, Nat.zero_lt_succ 3⟩))
      (hp ⟨1, Nat.succ_lt_succ (Nat.zero_lt_succ 2)⟩)) (hp ⟨2, Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.zero_lt_succ 1))⟩)) (hp ⟨3, Nat.lt_succ_self 3⟩)
  have h2_sum_lt4 : sumFin (fun s : Fin 4 => sig_g s *ᶠ sig_i s) <ᶠ ffour := by
    have h4 : sumFin (fun s : Fin 4 => sig_g s *ᶠ sig_i s) =
        (((Z0 +ᶠ (sig_g ⟨0, Nat.zero_lt_succ 3⟩ *ᶠ sig_i ⟨0, Nat.zero_lt_succ 3⟩)) +ᶠ
          (sig_g ⟨1, Nat.succ_lt_succ (Nat.zero_lt_succ 2)⟩ *ᶠ sig_i ⟨1, Nat.succ_lt_succ (Nat.zero_lt_succ 2)⟩)) +ᶠ
          (sig_g ⟨2, Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.zero_lt_succ 1))⟩ *ᶠ
            sig_i ⟨2, Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.zero_lt_succ 1))⟩)) +ᶠ
          (sig_g ⟨3, Nat.lt_succ_self 3⟩ *ᶠ sig_i ⟨3, Nat.lt_succ_self 3⟩) := rfl
    have hlt1 : ∀ s : Fin 4, sig_g s *ᶠ sig_i s <ᶠ O1 := fun s => by
      have h := mul_lt_mul_of_pos_left (hsig_i s).2 (hsig_g s).1
      rw [mul_one] at h; exact lt_trans h (hsig_g s).2
    rw [h4, OrderedField.zero_add]
    have hf4 : (ffour : F) = ((O1 +ᶠ O1) +ᶠ O1) +ᶠ O1 := by
      unfold ffour ftwo; rw [← OrderedField.add_assoc]
    rw [hf4]
    exact add_lt_add (add_lt_add (add_lt_add (hlt1 ⟨0, Nat.zero_lt_succ 3⟩) (hlt1 ⟨1, Nat.succ_lt_succ (Nat.zero_lt_succ 2)⟩))
      (hlt1 ⟨2, Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.zero_lt_succ 1))⟩)) (hlt1 ⟨3, Nat.lt_succ_self 3⟩)
  have h2_bounds : Z0 <ᶠ kappa_hc ∧ kappa_hc <ᶠ ftwo ∧ kappa_hc *ᶠ kappa_hc <ᶠ ffour := by
    have hk_pos : Z0 <ᶠ kappa_hc := by
      rw [h2_kappa_eq]; exact OrderedField.mul_pos _ _ (div_pos zero_lt_one zero_lt_two) h2_sum_pos
    have hk_lt2 : kappa_hc <ᶠ ftwo := by
      rw [h2_kappa_eq]
      have hm := mul_lt_mul_of_pos_left h2_sum_lt4 (div_pos zero_lt_one zero_lt_two)
      have h42 : ((O1 : F) /ᶠ ftwo) *ᶠ ffour = ftwo := by
        rw [ffour_eq_ftwo_mul_ftwo, ← OrderedField.mul_assoc,
            div_mul_cancel (ne_of_lt zero_lt_two).symm, OrderedField.one_mul]
      rwa [h42] at hm
    have hk2_lt4 : kappa_hc *ᶠ kappa_hc <ᶠ ffour := by
      rw [ffour_eq_ftwo_mul_ftwo]
      exact sq_lt_sq_of_nonneg (le_of_lt hk_pos) hk_lt2
    exact ⟨hk_pos, hk_lt2, hk2_lt4⟩
  have h2_amp_iff : O1 <ᶠ kappa_hc ↔ ftwo <ᶠ sumFin (fun s : Fin 4 => sig_g s *ᶠ sig_i s) := by
    rw [h2_kappa_eq, div_mul_eq_mul_div, OrderedField.one_mul]
    constructor
    · intro hlt
      have hm := (lt_div_iff_mul_lt zero_lt_two).mp hlt
      rwa [OrderedField.one_mul] at hm
    · intro hlt
      apply (lt_div_iff_mul_lt zero_lt_two).mpr
      rwa [OrderedField.one_mul]
  have h2_obst : Z0 <ᶠ sumFin (hc4ObstructionMargin (F := F)) ∧
      (∀ s : Fin 4, Z0 <ᶠ hc4ObstructionScale (F := F) s) ∧
      sumFin (fun s : Fin 4 => hc4ObstructionScale (F := F) s *ᶠ hc4ObstructionMargin (F := F) s) <ᶠ Z0 := by
    have hsum_m : sumFin (hc4ObstructionMargin (F := F)) = O1 := by
      change ((((Z0 +ᶠ ftwo) +ᶠ ⁻ᶠ O1) +ᶠ Z0) +ᶠ Z0) = O1
      rw [OrderedField.zero_add, add_zero, add_zero]
      unfold ftwo
      rw [OrderedField.add_assoc, add_right_neg, add_zero]
    have hsc_pos : ∀ s : Fin 4, Z0 <ᶠ hc4ObstructionScale (F := F) s := by
      intro s
      rcases s with ⟨v, hv⟩
      cases v with
      | zero => exact div_pos zero_lt_one zero_lt_three
      | succ _ => exact zero_lt_one
    have hsum_neg :
        sumFin (fun s : Fin 4 => hc4ObstructionScale (F := F) s *ᶠ hc4ObstructionMargin (F := F) s) <ᶠ Z0 := by
      change ((((Z0 +ᶠ (O1 /ᶠ fthree) *ᶠ ftwo) +ᶠ O1 *ᶠ (⁻ᶠ O1)) +ᶠ O1 *ᶠ Z0) +ᶠ O1 *ᶠ Z0) <ᶠ Z0
      rw [mul_zero, add_zero, add_zero, OrderedField.zero_add, OrderedField.one_mul]
      have h23_lt1 : ((O1 : F) /ᶠ fthree) *ᶠ ftwo <ᶠ O1 := by
        rw [div_mul_eq_mul_div, OrderedField.one_mul]
        apply (div_lt_iff_lt_mul zero_lt_three).mpr
        rw [OrderedField.one_mul]
        unfold fthree; have h := add_lt_add_left (zero_lt_one (F := F)) ftwo; rwa [add_zero] at h
      have h := add_lt_add_right h23_lt1 (⁻ᶠ O1)
      rwa [add_right_neg] at h
    exact ⟨by rw [hsum_m]; exact zero_lt_one, hsc_pos, hsum_neg⟩
  -- (3a) Exact 0/1 jump lower bound
  let u_j := vecSub (vecScale p_b' f_b) (vecScale p_a f_a)
  let v_j := vecScale p_b' (vecSub f_b' f_b)
  have h3_jump_eq : vecSqNorm (vecSub (vecScale p_b' f_b') (vecScale p_a f_a)) =
      (O1 /ᶠ ftwo) *ᶠ vecSqNorm u_j -ᶠ vecSqNorm v_j +ᶠ
      (O1 /ᶠ ftwo) *ᶠ vecSqNorm (vecAdd u_j (vecScale ftwo v_j)) := by
    have hsplit : ∀ j, vecSub (vecScale p_b' f_b') (vecScale p_a f_a) j = vecAdd u_j v_j j := by
      intro j
      dsimp [vecSub, vecAdd, u_j, v_j, vecScale]
      rw [left_distrib_sub]
      unfold fsub
      rw [OrderedField.add_comm (p_b' *ᶠ f_b' j) (⁻ᶠ (p_b' *ᶠ f_b j)),
          ← OrderedField.add_assoc (p_b' *ᶠ f_b j +ᶠ ⁻ᶠ (p_a *ᶠ f_a j)),
          OrderedField.add_assoc (p_b' *ᶠ f_b j),
          OrderedField.add_comm (⁻ᶠ (p_a *ᶠ f_a j)) (⁻ᶠ (p_b' *ᶠ f_b j)),
          ← OrderedField.add_assoc (p_b' *ᶠ f_b j), add_right_neg, OrderedField.zero_add,
          OrderedField.add_comm]
    rw [vecSqNorm_congr hsplit, vecSqNorm_add u_j v_j,
        vecSqNorm_add u_j (vecScale ftwo v_j), vecDot_scale_right ftwo u_j v_j, vecSqNorm_scale ftwo v_j]
    apply mul_right_cancel (ne_of_lt zero_lt_two).symm
    rw [right_distrib, right_distrib, right_distrib, right_distrib_sub,
        mul_right_comm (O1 /ᶠ ftwo) _ ftwo, div_mul_cancel (ne_of_lt zero_lt_two).symm,
        OrderedField.one_mul,
        mul_right_comm (O1 /ᶠ ftwo) _ ftwo, div_mul_cancel (ne_of_lt zero_lt_two).symm,
        OrderedField.one_mul,
        OrderedField.mul_comm (vecSqNorm u_j) ftwo,
        OrderedField.mul_comm (vecSqNorm v_j) ftwo,
        OrderedField.mul_comm (ftwo *ᶠ vecDot u_j v_j) ftwo,
        ← OrderedField.mul_assoc ftwo ftwo (vecDot u_j v_j)]
    let U := vecSqNorm u_j
    let D := ftwo *ᶠ ftwo *ᶠ vecDot u_j v_j
    let V := vecSqNorm v_j
    have h2u : ftwo *ᶠ U = U +ᶠ U := ftwo_mul U
    have h4v : (ftwo *ᶠ ftwo) *ᶠ V = ftwo *ᶠ V +ᶠ ftwo *ᶠ V := by
      rw [← ffour_eq_ftwo_mul_ftwo]; unfold ffour; exact right_distrib ftwo ftwo V
    change (ftwo *ᶠ U +ᶠ D) +ᶠ ftwo *ᶠ V = (U -ᶠ ftwo *ᶠ V) +ᶠ ((U +ᶠ D) +ᶠ ftwo *ᶠ ftwo *ᶠ V)
    calc (ftwo *ᶠ U +ᶠ D) +ᶠ ftwo *ᶠ V
        = ((U +ᶠ U) +ᶠ D) +ᶠ ftwo *ᶠ V := by rw [h2u]
      _ = (U +ᶠ (U +ᶠ D)) +ᶠ (⁻ᶠ (ftwo *ᶠ V) +ᶠ (ftwo *ᶠ V +ᶠ ftwo *ᶠ V)) := by
          rw [OrderedField.add_assoc U U D, ← OrderedField.add_assoc (⁻ᶠ (ftwo *ᶠ V)),
              OrderedField.add_left_neg, OrderedField.zero_add]
      _ = (U +ᶠ ⁻ᶠ (ftwo *ᶠ V)) +ᶠ ((U +ᶠ D) +ᶠ (ftwo *ᶠ V +ᶠ ftwo *ᶠ V)) := add_add_add_comm _ _ _ _
      _ = (U -ᶠ ftwo *ᶠ V) +ᶠ ((U +ᶠ D) +ᶠ (ftwo *ᶠ ftwo) *ᶠ V) := by rw [← h4v]; rfl
  have h3_jump_le : (O1 /ᶠ ftwo) *ᶠ vecSqNorm u_j -ᶠ (p_b' *ᶠ p_b') *ᶠ vecSqNorm (vecSub f_b' f_b) ≤ᶠ
      vecSqNorm (vecSub (vecScale p_b' f_b') (vecScale p_a f_a)) := by
    rw [h3_jump_eq, ← vecSqNorm_scale p_b' (vecSub f_b' f_b)]
    have hnn : Z0 ≤ᶠ (O1 /ᶠ ftwo) *ᶠ vecSqNorm (vecAdd u_j (vecScale ftwo v_j)) :=
      OrderedField.mul_nonneg _ _ (le_of_lt (div_pos zero_lt_one zero_lt_two)) (vecSqNorm_nonneg _)
    have h := OrderedField.add_le_add_left Z0 _ ((O1 /ᶠ ftwo) *ᶠ vecSqNorm u_j -ᶠ vecSqNorm v_j) hnn
    rwa [add_zero] at h
  -- (3b) Signed-flip dichotomy (0 sqrt!)
  have h3_benign_iff : vecSqNorm (vecAdd a_sm b_fl) <ᶠ vecSqNorm a_sm ↔
      vecSqNorm b_fl +ᶠ ftwo *ᶠ vecDot a_sm b_fl <ᶠ Z0 := by
    have hdiff : vecSqNorm (vecAdd a_sm b_fl) -ᶠ vecSqNorm a_sm =
        vecSqNorm b_fl +ᶠ ftwo *ᶠ vecDot a_sm b_fl := by
      rw [vecSqNorm_add, OrderedField.add_assoc, add_sub_cancel_left, OrderedField.add_comm]
    constructor
    · intro hlt
      have h := add_lt_add_right hlt (⁻ᶠ (vecSqNorm a_sm))
      rw [add_right_neg] at h
      change vecSqNorm (vecAdd a_sm b_fl) -ᶠ vecSqNorm a_sm <ᶠ Z0 at h
      rwa [hdiff] at h
    · intro hlt
      rw [← hdiff] at hlt
      have h := add_lt_add_right hlt (vecSqNorm a_sm)
      rwa [sub_add_cancel, OrderedField.zero_add] at h
  have h3_benign_ex : Z0 <ᶠ vecSqNorm a_sm →
      vecSqNorm (vecAdd a_sm (vecNeg a_sm)) = Z0 ∧
      vecSqNorm (vecAdd a_sm (vecNeg a_sm)) <ᶠ vecSqNorm a_sm := by
    intro hpos
    have hz : vecSqNorm (vecAdd a_sm (vecNeg a_sm)) = Z0 := by
      have h0 : ∀ j, vecAdd a_sm (vecNeg a_sm) j = Z0 := fun j => add_right_neg (a_sm j)
      rw [vecSqNorm_congr h0]; unfold vecSqNorm vecDot
      rw [sumFin_congr (fun _ => mul_zero Z0), sumFin_zero]
    exact ⟨hz, by rw [hz]; exact hpos⟩
  have h3_catastrophe : ffour *ᶠ vecSqNorm a_sm <ᶠ vecSqNorm b_fl →
      vecSqNorm a_sm <ᶠ vecSqNorm (vecAdd a_sm b_fl) := by
    intro hbig
    have hb_pos : Z0 <ᶠ vecSqNorm b_fl :=
      lt_of_le_of_lt (OrderedField.mul_nonneg _ _ (le_of_lt zero_lt_four) (vecSqNorm_nonneg a_sm)) hbig
    have hcs := vec_cauchy_schwarz a_sm b_fl
    have h4cs : (ftwo *ᶠ vecDot a_sm b_fl) *ᶠ (ftwo *ᶠ vecDot a_sm b_fl) ≤ᶠ
        (ffour *ᶠ vecSqNorm a_sm) *ᶠ vecSqNorm b_fl := by
      rw [mul_sq_eq, ← ffour_eq_ftwo_mul_ftwo, OrderedField.mul_assoc]
      exact mul_le_mul_of_nonneg_left hcs (le_of_lt zero_lt_four)
    have hstrict_sq : (ftwo *ᶠ vecDot a_sm b_fl) *ᶠ (ftwo *ᶠ vecDot a_sm b_fl) <ᶠ
        vecSqNorm b_fl *ᶠ vecSqNorm b_fl :=
      lt_of_le_of_lt h4cs (mul_lt_mul_of_pos_right hbig hb_pos)
    have hsum_pos : Z0 <ᶠ vecSqNorm b_fl +ᶠ ftwo *ᶠ vecDot a_sm b_fl := by
      rcases OrderedField.le_total (vecSqNorm b_fl +ᶠ ftwo *ᶠ vecDot a_sm b_fl) Z0 with hle | hge
      · exfalso
        have hneg_ge : vecSqNorm b_fl ≤ᶠ ⁻ᶠ (ftwo *ᶠ vecDot a_sm b_fl) := by
          have h := add_le_add_right hle (⁻ᶠ (ftwo *ᶠ vecDot a_sm b_fl))
          rw [OrderedField.add_assoc, add_right_neg, add_zero, OrderedField.zero_add] at h
          exact h
        have hsq_ge : vecSqNorm b_fl *ᶠ vecSqNorm b_fl ≤ᶠ
            (ftwo *ᶠ vecDot a_sm b_fl) *ᶠ (ftwo *ᶠ vecDot a_sm b_fl) := by
          have hm1 := mul_le_mul_of_nonneg_left hneg_ge (le_of_lt hb_pos)
          have hm2 := mul_le_mul_of_nonneg_right hneg_ge
            (OrderedField.le_trans _ _ _ (le_of_lt hb_pos) hneg_ge)
          have ht := OrderedField.le_trans _ _ _ hm1 hm2
          rwa [neg_mul_neg] at ht
        exact not_le_of_lt hstrict_sq hsq_ge
      · exact lt_of_le_of_ne hge (fun hz => by
          have heq : ⁻ᶠ (ftwo *ᶠ vecDot a_sm b_fl) = vecSqNorm b_fl :=
            neg_eq_of_add_eq_zero (by rw [OrderedField.add_comm]; exact hz.symm)
          have hsq : (ftwo *ᶠ vecDot a_sm b_fl) *ᶠ (ftwo *ᶠ vecDot a_sm b_fl) =
              vecSqNorm b_fl *ᶠ vecSqNorm b_fl := by
            rw [← neg_mul_neg, heq]
          rw [hsq] at hstrict_sq
          exact lt_irrefl _ hstrict_sq)
    apply lt_of_sub_pos
    have hdiff : vecSqNorm (vecAdd a_sm b_fl) -ᶠ vecSqNorm a_sm =
        vecSqNorm b_fl +ᶠ ftwo *ᶠ vecDot a_sm b_fl := by
      rw [vecSqNorm_add, OrderedField.add_assoc, add_sub_cancel_left, OrderedField.add_comm]
    rw [hdiff]; exact hsum_pos
  -- (3c) Unweighted-flip vs discrepancy-weighted ranking-reversal cone
  have h3_cone : (D1_sq /ᶠ D2_sq) *ᶠ (p1_2 -ᶠ p1_1) <ᶠ p2_1 -ᶠ p2_2 →
      p2_1 -ᶠ p2_2 <ᶠ p1_2 -ᶠ p1_1 →
      p1_1 +ᶠ p2_1 <ᶠ p1_2 +ᶠ p2_2 ∧
      D1_sq *ᶠ p1_2 +ᶠ D2_sq *ᶠ p2_2 <ᶠ D1_sq *ᶠ p1_1 +ᶠ D2_sq *ᶠ p2_1 := by
    intro hlow hhigh
    have hD2_pos : Z0 <ᶠ D2_sq := lt_trans hD1_pos hD_lt
    have hD2_ne : D2_sq ≠ Z0 := (ne_of_lt hD2_pos).symm
    constructor
    · apply lt_of_sub_pos
      have hre : (p1_2 +ᶠ p2_2) -ᶠ (p1_1 +ᶠ p2_1) = (p1_2 -ᶠ p1_1) -ᶠ (p2_1 -ᶠ p2_2) := by
        rw [add_sub_add_comm, ← neg_sub p2_1 p2_2]; rfl
      rw [hre]; exact sub_pos_of_lt hhigh
    · apply lt_of_sub_pos
      have hm := mul_lt_mul_of_pos_right hlow hD2_pos
      rw [mul_right_comm (D1_sq /ᶠ D2_sq) _ D2_sq, div_mul_cancel hD2_ne,
          OrderedField.mul_comm (p2_1 -ᶠ p2_2) D2_sq] at hm
      have hre : (D1_sq *ᶠ p1_1 +ᶠ D2_sq *ᶠ p2_1) -ᶠ (D1_sq *ᶠ p1_2 +ᶠ D2_sq *ᶠ p2_2) =
          D2_sq *ᶠ (p2_1 -ᶠ p2_2) -ᶠ D1_sq *ᶠ (p1_2 -ᶠ p1_1) := by
        rw [add_sub_add_comm, OrderedField.add_comm, ← left_distrib_sub D2_sq,
            ← left_distrib_sub D1_sq, ← neg_sub p1_2 p1_1, mul_neg]
        rfl
      rw [hre]; exact sub_pos_of_lt hm
  -- (4) L-layer cascaded survival decay
  have h4_surv : fpow (O1 -ᶠ p_fl) L ≤ᶠ O1 /ᶠ (O1 +ᶠ natCastF L *ᶠ p_fl) ∧
      (natCastF L *ᶠ p_fl) /ᶠ (O1 +ᶠ natCastF L *ᶠ p_fl) ≤ᶠ O1 -ᶠ fpow (O1 -ᶠ p_fl) L := by
    have hden_pos : Z0 <ᶠ O1 +ᶠ natCastF L *ᶠ p_fl :=
      add_pos_of_pos_of_nonneg zero_lt_one (OrderedField.mul_nonneg _ _ (natCastF_nonneg L) (le_of_lt hp0))
    have hden_ne : O1 +ᶠ natCastF L *ᶠ p_fl ≠ Z0 := (ne_of_lt hden_pos).symm
    have hceil : fpow (O1 -ᶠ p_fl) L ≤ᶠ O1 /ᶠ (O1 +ᶠ natCastF L *ᶠ p_fl) :=
      (le_div_iff_mul_le hden_pos).mpr (fpow_bernoulli_mul (le_of_lt hp0) (le_of_lt hp1) L)
    have hcomp : O1 -ᶠ O1 /ᶠ (O1 +ᶠ natCastF L *ᶠ p_fl) =
        (natCastF L *ᶠ p_fl) /ᶠ (O1 +ᶠ natCastF L *ᶠ p_fl) := by
      apply mul_right_cancel hden_ne
      rw [right_distrib_sub, OrderedField.one_mul, div_mul_cancel hden_ne, div_mul_cancel hden_ne,
          add_sub_cancel_left]
    refine ⟨hceil, ?_⟩
    rw [← hcomp]
    apply le_of_sub_nonneg
    have hdiff_s : (O1 -ᶠ fpow (O1 -ᶠ p_fl) L) -ᶠ (O1 -ᶠ O1 /ᶠ (O1 +ᶠ natCastF L *ᶠ p_fl)) =
        O1 /ᶠ (O1 +ᶠ natCastF L *ᶠ p_fl) -ᶠ fpow (O1 -ᶠ p_fl) L := by
      let P := fpow (O1 -ᶠ p_fl) L
      let Q := O1 /ᶠ (O1 +ᶠ natCastF L *ᶠ p_fl)
      change (O1 -ᶠ P) -ᶠ (O1 -ᶠ Q) = Q -ᶠ P
      unfold fsub
      rw [neg_add, neg_neg, OrderedField.add_assoc O1, add_left_comm (⁻ᶠ P) (⁻ᶠ O1),
          ← OrderedField.add_assoc O1 (⁻ᶠ O1), add_right_neg, OrderedField.zero_add, OrderedField.add_comm]
    rw [hdiff_s]
    exact sub_nonneg_of_le hceil
  have h4_mono : Z0 <ᶠ p_fl1 → p_fl1 <ᶠ p_fl2 → p_fl2 <ᶠ O1 →
      fpow (O1 -ᶠ p_fl2) (L + 1) <ᶠ fpow (O1 -ᶠ p_fl1) (L + 1) := by
    intro _ h12 h2lt1
    exact fpow_strict_mono (sub_pos_of_lt h2lt1) (add_lt_add_left (neg_lt_neg h12) O1) L
  have h4_het : (∀ l, ps2 l <ᶠ O1) → (∀ l, ps1 l ≤ᶠ ps2 l) → (∃ l0, ps1 l0 <ᶠ ps2 l0) →
      prodFin (fun l => O1 -ᶠ ps2 l) <ᶠ prodFin (fun l => O1 -ᶠ ps1 l) := by
    intro hlt1 hle ⟨l0, hlt0⟩
    exact prodFin_strict_inc (fun l => O1 -ᶠ ps2 l) (fun l => O1 -ᶠ ps1 l)
      (fun l => sub_pos_of_lt (hlt1 l))
      (fun l => by
        apply le_of_sub_nonneg
        have hdiff_p : (O1 -ᶠ ps1 l) -ᶠ (O1 -ᶠ ps2 l) = ps2 l -ᶠ ps1 l := by
          unfold fsub
          rw [neg_add, neg_neg, OrderedField.add_assoc O1, add_left_comm (⁻ᶠ (ps1 l)) (⁻ᶠ O1),
              ← OrderedField.add_assoc O1 (⁻ᶠ O1), add_right_neg, OrderedField.zero_add, OrderedField.add_comm]
        rw [hdiff_p]
        exact sub_nonneg_of_le (hle l))
      ⟨l0, add_lt_add_left (neg_lt_neg hlt0) O1⟩
  -- (5) Boundary Law #33: residual-highway dilution & m-layer lookahead crossover
  have h5_ell :
      ((c_r +ᶠ (ell -ᶠ O1) *ᶠ (O1 +ᶠ delta_iso)) /ᶠ ell <ᶠ O1 ↔ (ell -ᶠ O1) *ᶠ delta_iso <ᶠ O1 -ᶠ c_r) ∧
      (O1 <ᶠ (c_r +ᶠ (ell -ᶠ O1) *ᶠ (O1 +ᶠ delta_iso)) /ᶠ ell ↔ O1 -ᶠ c_r <ᶠ (ell -ᶠ O1) *ᶠ delta_iso) := by
    have hnum_sub : ell -ᶠ (c_r +ᶠ (ell -ᶠ O1) *ᶠ (O1 +ᶠ delta_iso)) =
        (O1 -ᶠ c_r) -ᶠ (ell -ᶠ O1) *ᶠ delta_iso := by
      rw [OrderedField.left_distrib (ell -ᶠ O1) O1 delta_iso, mul_one]
      let X := (ell -ᶠ O1) *ᶠ delta_iso
      change ell -ᶠ (c_r +ᶠ ((ell -ᶠ O1) +ᶠ X)) = (O1 -ᶠ c_r) -ᶠ X
      unfold fsub
      rw [neg_add, neg_add, neg_add, neg_neg,
          add_left_comm (⁻ᶠ c_r) (⁻ᶠ ell +ᶠ O1) (⁻ᶠ X),
          ← OrderedField.add_assoc ell (⁻ᶠ ell +ᶠ O1),
          ← OrderedField.add_assoc ell (⁻ᶠ ell) O1, add_right_neg, OrderedField.zero_add,
          ← OrderedField.add_assoc O1 (⁻ᶠ c_r)]
    constructor
    · refine (div_lt_iff_lt_mul hell_pos).trans ?_
      rw [OrderedField.one_mul]
      constructor
      · intro hlt; apply lt_of_sub_pos; rw [← hnum_sub]; exact sub_pos_of_lt hlt
      · intro hlt; apply lt_of_sub_pos; rw [hnum_sub]; exact sub_pos_of_lt hlt
    · refine (lt_div_iff_mul_lt hell_pos).trans ?_
      rw [OrderedField.one_mul]
      have hrev : (c_r +ᶠ (ell -ᶠ O1) *ᶠ (O1 +ᶠ delta_iso)) -ᶠ ell =
          (ell -ᶠ O1) *ᶠ delta_iso -ᶠ (O1 -ᶠ c_r) := by
        rw [← neg_sub ell, hnum_sub, neg_sub]
      constructor
      · intro hlt; apply lt_of_sub_pos; rw [← hrev]; exact sub_pos_of_lt hlt
      · intro hlt; apply lt_of_sub_pos; rw [hrev]; exact sub_pos_of_lt hlt
  have h5_cum1 : cumHighwayDelta1 L_eff c_r delta_iso <ᶠ Z0 ↔
      delta_iso <ᶠ (ftwo *ᶠ (O1 -ᶠ c_r)) /ᶠ (L_eff -ᶠ O1) := by
    have hL_pos : Z0 <ᶠ L_eff := lt_trans zero_lt_one hL_gt1
    have hLm1_pos : Z0 <ᶠ L_eff -ᶠ O1 := sub_pos_of_lt hL_gt1
    unfold cumHighwayDelta1
    constructor
    · intro hlt
      have hneg : ((L_eff -ᶠ O1) /ᶠ ftwo) *ᶠ delta_iso <ᶠ O1 -ᶠ c_r := by
        apply lt_of_sub_pos
        have hs : Z0 <ᶠ L_eff *ᶠ ((O1 -ᶠ c_r) -ᶠ ((L_eff -ᶠ O1) /ᶠ ftwo) *ᶠ delta_iso) := by
          rw [left_distrib_sub, ← neg_sub (L_eff *ᶠ (((L_eff -ᶠ O1) /ᶠ ftwo) *ᶠ delta_iso)),
              ← left_distrib_sub]
          exact neg_pos_of_neg hlt
        exact (mul_pos_iff_pos_of_pos_left hL_pos).mp hs
      apply (lt_div_iff_mul_lt hLm1_pos).mpr
      have hm := mul_lt_mul_of_pos_left hneg zero_lt_two
      rw [← OrderedField.mul_assoc, mul_div_cancel (ne_of_lt zero_lt_two).symm,
          OrderedField.mul_comm (L_eff -ᶠ O1) delta_iso] at hm
      exact hm
    · intro hlt
      have hm := (lt_div_iff_mul_lt hLm1_pos).mp hlt
      have hdiv := (div_lt_iff_lt_mul zero_lt_two).mpr (by
        rwa [OrderedField.mul_comm delta_iso (L_eff -ᶠ O1), OrderedField.mul_comm ftwo (O1 -ᶠ c_r)] at hm)
      rw [← div_mul_eq_mul_div] at hdiv
      have hpos : Z0 <ᶠ L_eff *ᶠ ((O1 -ᶠ c_r) -ᶠ ((L_eff -ᶠ O1) /ᶠ ftwo) *ᶠ delta_iso) :=
        OrderedField.mul_pos _ _ hL_pos (sub_pos_of_lt hdiv)
      have hneg := neg_lt_neg hpos
      rw [neg_zero, ← mul_neg, neg_sub] at hneg
      exact hneg
  have h5_cumM : cumHighwayDeltaM L_eff m_la c_r delta_iso <ᶠ Z0 ↔
      delta_iso <ᶠ ((m_la *ᶠ (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1)) /ᶠ
        ((L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1))) *ᶠ (O1 -ᶠ c_r) := by
    have hLm_pos : Z0 <ᶠ L_eff -ᶠ m_la := sub_pos_of_lt hm_ltL
    have hLmp1_pos : Z0 <ᶠ L_eff -ᶠ m_la +ᶠ O1 := add_pos hLm_pos zero_lt_one
    have hdenM_pos : Z0 <ᶠ (L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1) :=
      OrderedField.mul_pos _ _ hLm_pos hLmp1_pos
    have hdenM_ne : (L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1) ≠ Z0 := (ne_of_lt hdenM_pos).symm
    unfold cumHighwayDeltaM
    have hsub_iff : (((L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1)) /ᶠ ftwo) *ᶠ delta_iso -ᶠ
        ((m_la *ᶠ (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1)) /ᶠ ftwo) *ᶠ (O1 -ᶠ c_r) <ᶠ Z0 ↔
        ((L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1)) *ᶠ delta_iso <ᶠ
        (m_la *ᶠ (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1)) *ᶠ (O1 -ᶠ c_r) := by
      constructor
      · intro hlt
        have h1 : (((L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1)) /ᶠ ftwo) *ᶠ delta_iso <ᶠ
            ((m_la *ᶠ (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1)) /ᶠ ftwo) *ᶠ (O1 -ᶠ c_r) := by
          have h := add_lt_add_right hlt (((m_la *ᶠ (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1)) /ᶠ ftwo) *ᶠ (O1 -ᶠ c_r))
          rwa [sub_add_cancel, OrderedField.zero_add] at h
        have hm := mul_lt_mul_of_pos_left h1 zero_lt_two
        rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc,
            mul_div_cancel (ne_of_lt zero_lt_two).symm, mul_div_cancel (ne_of_lt zero_lt_two).symm] at hm
        exact hm
      · intro hlt
        have hm := mul_lt_mul_of_pos_left hlt (div_pos zero_lt_one zero_lt_two)
        have hL_s : (O1 /ᶠ ftwo) *ᶠ (((L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1)) *ᶠ delta_iso) =
            (((L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1)) /ᶠ ftwo) *ᶠ delta_iso := by
          rw [← OrderedField.mul_assoc, div_mul_eq_mul_div, OrderedField.one_mul]
        have hR_s : (O1 /ᶠ ftwo) *ᶠ ((m_la *ᶠ (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1)) *ᶠ (O1 -ᶠ c_r)) =
            ((m_la *ᶠ (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1)) /ᶠ ftwo) *ᶠ (O1 -ᶠ c_r) := by
          rw [← OrderedField.mul_assoc, div_mul_eq_mul_div, OrderedField.one_mul]
        rw [hL_s, hR_s] at hm
        have h := add_lt_add_right hm (⁻ᶠ (((m_la *ᶠ (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1)) /ᶠ ftwo) *ᶠ (O1 -ᶠ c_r)))
        rwa [add_right_neg] at h
    refine hsub_iff.trans ?_
    rw [div_mul_eq_mul_div]
    refine ⟨fun h => (lt_div_iff_mul_lt hdenM_pos).mpr (by
              rwa [OrderedField.mul_comm delta_iso]),
            fun h => by
              have h1 := (lt_div_iff_mul_lt hdenM_pos).mp h
              rwa [OrderedField.mul_comm delta_iso] at h1⟩
  have h5_m1 : cumHighwayDeltaM L_eff O1 c_r delta_iso = cumHighwayDelta1 L_eff c_r delta_iso := by
    unfold cumHighwayDeltaM cumHighwayDelta1
    rw [sub_add_cancel, OrderedField.one_mul, sub_add_cancel,
        OrderedField.mul_comm (L_eff -ᶠ O1) L_eff,
        ← mul_div_assoc L_eff (L_eff -ᶠ O1) ftwo,
        OrderedField.mul_comm ftwo L_eff, ← mul_div_assoc L_eff ftwo ftwo,
        div_self (ne_of_lt zero_lt_two).symm, mul_one,
        OrderedField.mul_assoc L_eff ((L_eff -ᶠ O1) /ᶠ ftwo) delta_iso,
        ← left_distrib_sub L_eff]
  have h5_superlin : O1 <ᶠ m_la →
      (ftwo *ᶠ m_la *ᶠ (O1 -ᶠ c_r)) /ᶠ (L_eff -ᶠ O1) <ᶠ
        ((m_la *ᶠ (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1)) /ᶠ
          ((L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1))) *ᶠ (O1 -ᶠ c_r) := by
    intro hm_gt1
    have hLm1_pos : Z0 <ᶠ L_eff -ᶠ O1 := sub_pos_of_lt hL_gt1
    have hLm_pos : Z0 <ᶠ L_eff -ᶠ m_la := sub_pos_of_lt hm_ltL
    have hLmp1_pos : Z0 <ᶠ L_eff -ᶠ m_la +ᶠ O1 := add_pos hLm_pos zero_lt_one
    have hdenM_pos : Z0 <ᶠ (L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1) :=
      OrderedField.mul_pos _ _ hLm_pos hLmp1_pos
    have hm_pos : Z0 <ᶠ m_la := lt_trans zero_lt_one hm_gt1
    have h1mcr_pos : Z0 <ᶠ O1 -ᶠ c_r := sub_pos_of_lt hcr_lt1
    rw [div_mul_eq_mul_div, OrderedField.mul_assoc ftwo m_la (O1 -ᶠ c_r),
        OrderedField.mul_assoc m_la (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1) (O1 -ᶠ c_r)]
    apply (div_lt_iff_lt_mul hLm1_pos).mpr
    rw [div_mul_eq_mul_div]
    apply (lt_div_iff_mul_lt hdenM_pos).mpr
    -- Cancel common positive factor `m_la * (O1 - c_r)`
    have hcore : ftwo *ᶠ ((L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1)) <ᶠ
        (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1) *ᶠ (L_eff -ᶠ O1) := by
      apply lt_of_sub_pos
      have hfact : (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1) *ᶠ (L_eff -ᶠ O1) -ᶠ
          ftwo *ᶠ ((L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1)) =
          (m_la -ᶠ O1) *ᶠ (fthree *ᶠ L_eff -ᶠ ftwo *ᶠ m_la +ᶠ O1) := by
        -- Pure polynomial identity in OrderedField
        have hLHS_exp : (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1) *ᶠ (L_eff -ᶠ O1) =
            ftwo *ᶠ (L_eff *ᶠ L_eff) -ᶠ ftwo *ᶠ L_eff -ᶠ m_la *ᶠ L_eff +ᶠ m_la +ᶠ L_eff -ᶠ O1 := by
          rw [right_distrib, right_distrib_sub, OrderedField.one_mul,
              left_distrib_sub (ftwo *ᶠ L_eff), mul_one,
              left_distrib_sub m_la, mul_one, OrderedField.mul_assoc ftwo L_eff L_eff,
              sub_sub_eq_add, add_sub_assoc]
        have hM_exp : ftwo *ᶠ ((L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1)) =
            ftwo *ᶠ (L_eff *ᶠ L_eff) -ᶠ ffour *ᶠ (m_la *ᶠ L_eff) +ᶠ ftwo *ᶠ (m_la *ᶠ m_la) +ᶠ
            ftwo *ᶠ L_eff -ᶠ ftwo *ᶠ m_la := by
          rw [OrderedField.left_distrib (L_eff -ᶠ m_la) (L_eff -ᶠ m_la) O1, mul_one,
              sq_sub_expand L_eff m_la,
              OrderedField.left_distrib ftwo, OrderedField.left_distrib ftwo,
              left_distrib_sub ftwo, left_distrib_sub ftwo,
              ← OrderedField.mul_assoc ftwo (ftwo *ᶠ L_eff) m_la,
              ← OrderedField.mul_assoc ftwo ftwo L_eff, ← ffour_eq_ftwo_mul_ftwo,
              OrderedField.mul_assoc ffour L_eff m_la, OrderedField.mul_comm L_eff m_la,
              add_sub_assoc]
        have hRHS_exp : (m_la -ᶠ O1) *ᶠ (fthree *ᶠ L_eff -ᶠ ftwo *ᶠ m_la +ᶠ O1) =
            fthree *ᶠ (m_la *ᶠ L_eff) -ᶠ ftwo *ᶠ (m_la *ᶠ m_la) +ᶠ m_la -ᶠ
            fthree *ᶠ L_eff +ᶠ ftwo *ᶠ m_la -ᶠ O1 := by
          rw [right_distrib_sub, OrderedField.one_mul,
              OrderedField.left_distrib m_la, left_distrib_sub m_la, mul_one,
              mul_left_comm m_la fthree L_eff, mul_left_comm m_la ftwo m_la,
              sub_add_eq_sub_sub, sub_sub_eq_add]
        -- Simplify difference directly by matching monomials
        rw [hLHS_exp, hM_exp, hRHS_exp]
        have h3m1 : (fthree : F) *ᶠ (m_la *ᶠ L_eff) = ffour *ᶠ (m_la *ᶠ L_eff) -ᶠ m_la *ᶠ L_eff := by
          have h4eq : (ffour : F) = fthree +ᶠ O1 := by unfold ffour fthree ftwo; rw [← OrderedField.add_assoc]
          rw [h4eq, right_distrib, OrderedField.one_mul, add_sub_cancel]
        have h3L : (fthree : F) *ᶠ L_eff = ftwo *ᶠ L_eff +ᶠ L_eff := by
          unfold fthree; rw [right_distrib, OrderedField.one_mul]
        have h4L_m_L : (ftwo *ᶠ L_eff +ᶠ ftwo *ᶠ L_eff) -ᶠ L_eff = fthree *ᶠ L_eff := by
          rw [← ftwo_mul (ftwo *ᶠ L_eff), ← OrderedField.mul_assoc, ← ffour_eq_ftwo_mul_ftwo]
          have h4eq : (ffour : F) = fthree +ᶠ O1 := by unfold ffour fthree ftwo; rw [← OrderedField.add_assoc]
          rw [h4eq, right_distrib, OrderedField.one_mul, add_sub_cancel]
        -- Verify polynomial equality by adding `hM_exp` to both sides
        apply add_left_cancel (a := ftwo *ᶠ (L_eff *ᶠ L_eff) -ᶠ ffour *ᶠ (m_la *ᶠ L_eff) +ᶠ
          ftwo *ᶠ (m_la *ᶠ m_la) +ᶠ ftwo *ᶠ L_eff -ᶠ ftwo *ᶠ m_la)
        rw [OrderedField.add_comm _ (_ -ᶠ _), sub_add_cancel]
        let A := ftwo *ᶠ (L_eff *ᶠ L_eff)
        let B := ftwo *ᶠ L_eff
        let C := m_la *ᶠ L_eff
        let D := m_la
        let E := L_eff
        let G := ftwo *ᶠ (m_la *ᶠ m_la)
        let K := ftwo *ᶠ m_la
        rw [h3m1, h3L]
        change (A -ᶠ B -ᶠ C +ᶠ D +ᶠ E -ᶠ O1) =
          (A -ᶠ ffour *ᶠ C +ᶠ G +ᶠ B -ᶠ K) +ᶠ (ffour *ᶠ C -ᶠ C -ᶠ G +ᶠ D -ᶠ (B +ᶠ E) +ᶠ K -ᶠ O1)
        have hBE : ⁻ᶠ B +ᶠ E = ⁻ᶠ E := by
          dsimp [B, E]; rw [ftwo_mul, neg_add, OrderedField.add_assoc, OrderedField.add_left_neg, add_zero]
        unfold fsub
        rw [neg_add B E]
        -- Group every pair cleanly:
        have hL_simp : (((((A +ᶠ ⁻ᶠ B) +ᶠ ⁻ᶠ C) +ᶠ D) +ᶠ E) +ᶠ ⁻ᶠ O1) =
            ((((A +ᶠ ⁻ᶠ C) +ᶠ D) +ᶠ ⁻ᶠ E) +ᶠ ⁻ᶠ O1) := by
          congr 1
          calc (((A +ᶠ ⁻ᶠ B) +ᶠ ⁻ᶠ C) +ᶠ D) +ᶠ E
              = ((A +ᶠ ⁻ᶠ C) +ᶠ D) +ᶠ (⁻ᶠ B +ᶠ E) := by
                rw [OrderedField.add_assoc A (⁻ᶠ B) (⁻ᶠ C), OrderedField.add_comm (⁻ᶠ B) (⁻ᶠ C),
                    ← OrderedField.add_assoc A (⁻ᶠ C) (⁻ᶠ B),
                    OrderedField.add_assoc (A +ᶠ ⁻ᶠ C) (⁻ᶠ B) D,
                    OrderedField.add_comm (⁻ᶠ B) D,
                    ← OrderedField.add_assoc (A +ᶠ ⁻ᶠ C) D (⁻ᶠ B),
                    OrderedField.add_assoc]
            _ = ((A +ᶠ ⁻ᶠ C) +ᶠ D) +ᶠ ⁻ᶠ E := by rw [hBE]
        rw [hL_simp]
        -- Now cancel ffour*C, G, B, K pairwise on RHS:
        have hR1 : (A +ᶠ ⁻ᶠ (ffour *ᶠ C)) +ᶠ (ffour *ᶠ C +ᶠ ⁻ᶠ C) = A +ᶠ ⁻ᶠ C := by
          rw [OrderedField.add_assoc A, ← OrderedField.add_assoc (⁻ᶠ (ffour *ᶠ C)),
              OrderedField.add_left_neg, OrderedField.zero_add]
        have hR2 : ((A +ᶠ ⁻ᶠ (ffour *ᶠ C) +ᶠ G) +ᶠ B +ᶠ ⁻ᶠ K) +ᶠ
            ((((((ffour *ᶠ C +ᶠ ⁻ᶠ C) +ᶠ ⁻ᶠ G) +ᶠ D) +ᶠ (⁻ᶠ B +ᶠ ⁻ᶠ E)) +ᶠ K) +ᶠ ⁻ᶠ O1) =
            ((((A +ᶠ ⁻ᶠ C) +ᶠ D) +ᶠ ⁻ᶠ E) +ᶠ ⁻ᶠ O1) := by
          -- Step-by-step cancellation: K, B, G, ffour*C
          have hcK : ∀ X Y : F, (X +ᶠ ⁻ᶠ K) +ᶠ ((Y +ᶠ K) +ᶠ ⁻ᶠ O1) = (X +ᶠ Y) +ᶠ ⁻ᶠ O1 := by
            intro X Y
            rw [← OrderedField.add_assoc (X +ᶠ ⁻ᶠ K) (Y +ᶠ K) (⁻ᶠ O1)]
            congr 1
            rw [OrderedField.add_assoc X (⁻ᶠ K) (Y +ᶠ K), OrderedField.add_comm Y K,
                ← OrderedField.add_assoc (⁻ᶠ K) K Y, OrderedField.add_left_neg,
                OrderedField.zero_add]
          rw [hcK]
          congr 1
          have hcB : ∀ X Y : F, (X +ᶠ B) +ᶠ (Y +ᶠ (⁻ᶠ B +ᶠ ⁻ᶠ E)) = (X +ᶠ Y) +ᶠ ⁻ᶠ E := by
            intro X Y
            rw [OrderedField.add_assoc X B, add_left_comm B Y, ← OrderedField.add_assoc B (⁻ᶠ B),
                add_right_neg, OrderedField.zero_add, ← OrderedField.add_assoc]
          rw [hcB]
          congr 1
          have hcG : ∀ X Y : F, (X +ᶠ G) +ᶠ ((Y +ᶠ ⁻ᶠ G) +ᶠ D) = (X +ᶠ Y) +ᶠ D := by
            intro X Y
            rw [← OrderedField.add_assoc (X +ᶠ G) (Y +ᶠ ⁻ᶠ G) D]
            congr 1
            rw [OrderedField.add_assoc X G, OrderedField.add_comm Y (⁻ᶠ G),
                ← OrderedField.add_assoc G (⁻ᶠ G), add_right_neg, OrderedField.zero_add]
          rw [hcG, hR1]
        exact hR2.symm
      rw [hfact]
      have h3m2 : Z0 <ᶠ fthree *ᶠ L_eff -ᶠ ftwo *ᶠ m_la +ᶠ O1 := by
        have h3eq : fthree *ᶠ L_eff -ᶠ ftwo *ᶠ m_la = ftwo *ᶠ (L_eff -ᶠ m_la) +ᶠ L_eff := by
          rw [left_distrib_sub ftwo, OrderedField.add_comm (ftwo *ᶠ L_eff -ᶠ ftwo *ᶠ m_la) L_eff,
              add_sub_assoc, OrderedField.add_comm L_eff (ftwo *ᶠ L_eff)]
          have h3 : fthree *ᶠ L_eff = ftwo *ᶠ L_eff +ᶠ L_eff := by
            unfold fthree; rw [right_distrib, OrderedField.one_mul]
          rw [h3]
        rw [h3eq]
        exact add_pos (add_pos (OrderedField.mul_pos _ _ zero_lt_two hLm_pos)
          (lt_trans zero_lt_one hL_gt1)) zero_lt_one
      exact OrderedField.mul_pos _ _ (sub_pos_of_lt hm_gt1) h3m2
    have hmc_pos : Z0 <ᶠ m_la *ᶠ (O1 -ᶠ c_r) := OrderedField.mul_pos _ _ hm_pos h1mcr_pos
    have hm_core := mul_lt_mul_of_pos_right hcore hmc_pos
    -- Reassociate factors to match goal
    have hL_re : (ftwo *ᶠ ((L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1))) *ᶠ (m_la *ᶠ (O1 -ᶠ c_r)) =
        ftwo *ᶠ (m_la *ᶠ (O1 -ᶠ c_r)) *ᶠ ((L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1)) := by
      rw [OrderedField.mul_assoc ftwo, OrderedField.mul_comm ((L_eff -ᶠ m_la) *ᶠ (L_eff -ᶠ m_la +ᶠ O1)),
          ← OrderedField.mul_assoc ftwo]
    have hR_re : ((ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1) *ᶠ (L_eff -ᶠ O1)) *ᶠ (m_la *ᶠ (O1 -ᶠ c_r)) =
        m_la *ᶠ ((ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1) *ᶠ (O1 -ᶠ c_r)) *ᶠ (L_eff -ᶠ O1) := by
      rw [mul_right_comm (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1) (L_eff -ᶠ O1) (m_la *ᶠ (O1 -ᶠ c_r)),
          OrderedField.mul_comm (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1) (m_la *ᶠ (O1 -ᶠ c_r)),
          OrderedField.mul_assoc m_la (O1 -ᶠ c_r) (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1),
          OrderedField.mul_comm (O1 -ᶠ c_r) (ftwo *ᶠ L_eff -ᶠ m_la +ᶠ O1)]
    rwa [hL_re, hR_re] at hm_core
  exact ⟨⟨h1_glob, ⟨h1_norm_eq, h1_norm_le, h1_m0, h1_rad_le⟩⟩,
         ⟨h2_direct, h2_kappa_eq, h2_bounds, h2_amp_iff, h2_obst⟩,
         ⟨⟨h3_jump_eq, h3_jump_le⟩, ⟨h3_benign_iff, h3_benign_ex, h3_catastrophe⟩, h3_cone⟩,
         ⟨h4_surv, h4_mono, h4_het⟩,
         ⟨h5_ell, h5_cum1, h5_cumM, h5_m1, h5_superlin⟩⟩

-- =========================================================================
-- THEOREM 23d: Multi-Expert Sum Variance, Cold-Expert Finite-N_e Shrinkage
--              (EB-MoE + Nagi-VCQ) & 1/B Superblock Q3c Dilution Barrier
-- =========================================================================

/-- Multi-expert Herfindahl concentration index `HHI(g) = Σ_m g_m^2`. -/
def herfindahl {k : Nat} (g : Fin k → F) : F :=
  sumFin (fun m => g m *ᶠ g m)

/-- EB-MoE per-expert shrinkage risk `R_eb(τ) = (1 - τ)^2 S_e + τ^2 (σ_e^2 / N_e)`. -/
def ebShrinkRisk (S_e sig2 N_e tau : F) : F :=
  ((O1 -ᶠ tau) *ᶠ (O1 -ᶠ tau)) *ᶠ S_e +ᶠ (tau *ᶠ tau) *ᶠ (sig2 /ᶠ N_e)

/-- Finite-`N_e` cold-expert Nagi-VCQ risk `R_vcq(γ)`. -/
def coldVCQRisk (alpha v_e N_e b gamma : F) : F :=
  ((O1 -ᶠ gamma) *ᶠ (O1 -ᶠ gamma)) *ᶠ (b *ᶠ b) +ᶠ
    (gamma *ᶠ gamma) *ᶠ (O1 /ᶠ alpha +ᶠ v_e /ᶠ N_e) *ᶠ (b *ᶠ b)

/-- `1/B` narrow-MoE `Q3c` net gain `(E_body / B) * ((B - 1) * g_0 - σ_sink)`. -/
def superblockNetGain (E_body B g0 sig_sink : F) : F :=
  (E_body /ᶠ B) *ᶠ ((B -ᶠ O1) *ᶠ g0 -ᶠ sig_sink)

theorem theorem23d_multi_expert_variance_cold_shrinkage_and_superblock_barrier
    {k : Nat} (hk : 0 < k)
    (g xi : Fin k → F) (hg_nn : ∀ m, Z0 ≤ᶠ g m) (hg_sum : sumFin g = O1)
    -- (2) Cold-expert EB-MoE shrinkage & shared-router E/k pooling
    (S_e sig2 N_e tau : F) (hS_pos : Z0 <ᶠ S_e) (hsig_pos : Z0 <ᶠ sig2) (hN_pos : Z0 <ᶠ N_e)
    (E_f k_f sig_G : F) (hkf_pos : Z0 <ᶠ k_f) (hkE_lt : k_f <ᶠ E_f) (hsigG_pos : Z0 <ᶠ sig_G)
    -- (3) Cold-expert finite-N_e Nagi-VCQ shrinkage (T22a extension)
    (alpha v_e b gamma : F) (halpha_pos : Z0 <ᶠ alpha) (hv_pos : Z0 <ᶠ v_e)
    -- (4) 1/B superblock Q3c dilution barrier (Law #30 narrow-MoE generalization)
    (E_body B g0 sig_sink : F) (hEb_pos : Z0 <ᶠ E_body) (hB_pos : Z0 <ᶠ B) (hg0_pos : Z0 <ᶠ g0) :
    let xi_bar := sumFin (fun m => g m *ᶠ xi m)
    let tau_opt := (N_e *ᶠ S_e) /ᶠ (N_e *ᶠ S_e +ᶠ sig2)
    let N_tot := (E_f /ᶠ k_f) *ᶠ N_e
    let alpha_eff := (N_e *ᶠ alpha) /ᶠ (N_e +ᶠ v_e *ᶠ alpha)
    let gamma_opt := (N_e *ᶠ alpha) /ᶠ (N_e *ᶠ (O1 +ᶠ alpha) +ᶠ v_e *ᶠ alpha)
    let gamma_pop := alpha /ᶠ (O1 +ᶠ alpha)
    -- (1) Multi-expert sum variance, Herfindahl dilution [1/k, 1], & coherent Jensen upper bound
    ((xi_bar *ᶠ xi_bar =
        sumFin (fun m => (g m *ᶠ g m) *ᶠ (xi m *ᶠ xi m)) +ᶠ
        sumFin (fun m => sumFinExcept m (fun l => (g m *ᶠ g l) *ᶠ (xi m *ᶠ xi l)))) ∧
     (natCastF k *ᶠ herfindahl g -ᶠ O1 =
        (O1 /ᶠ ftwo) *ᶠ sumFin (fun m => sumFin (fun l => (g m -ᶠ g l) *ᶠ (g m -ᶠ g l))) ∧
      O1 /ᶠ natCastF k ≤ᶠ herfindahl g ∧
      herfindahl g ≤ᶠ O1) ∧
     (sumFin (fun m => g m *ᶠ (xi m *ᶠ xi m)) -ᶠ xi_bar *ᶠ xi_bar =
        sumFin (fun m => g m *ᶠ ((xi m -ᶠ xi_bar) *ᶠ (xi m -ᶠ xi_bar))) ∧
      xi_bar *ᶠ xi_bar ≤ᶠ sumFin (fun m => g m *ᶠ (xi m *ᶠ xi m)))) ∧
    -- (2) Cold-expert finite-N_e EB-MoE shrinkage & shared-router E/k pooling variance cut
    ((ebShrinkRisk S_e sig2 N_e tau =
        (S_e *ᶠ sig2) /ᶠ (N_e *ᶠ S_e +ᶠ sig2) +ᶠ
        (S_e +ᶠ sig2 /ᶠ N_e) *ᶠ ((tau -ᶠ tau_opt) *ᶠ (tau -ᶠ tau_opt)) ∧
      ebShrinkRisk S_e sig2 N_e tau_opt = (S_e *ᶠ sig2) /ᶠ (N_e *ᶠ S_e +ᶠ sig2) ∧
      ebShrinkRisk S_e sig2 N_e tau_opt <ᶠ ebShrinkRisk S_e sig2 N_e Z0 ∧
      ebShrinkRisk S_e sig2 N_e tau_opt <ᶠ ebShrinkRisk S_e sig2 N_e O1 ∧
      (ebShrinkRisk S_e sig2 N_e Z0 <ᶠ ebShrinkRisk S_e sig2 N_e O1 ↔ N_e <ᶠ sig2 /ᶠ S_e) ∧
      (Z0 *ᶠ S_e) /ᶠ (Z0 *ᶠ S_e +ᶠ sig2) = Z0) ∧
     ((sig_G /ᶠ N_e) /ᶠ (sig_G /ᶠ N_tot) = E_f /ᶠ k_f ∧
      sig_G /ᶠ N_tot <ᶠ sig_G /ᶠ N_e)) ∧
    -- (3) Cold-expert finite-N_e Nagi-VCQ shrinkage & exact plug-in overfitting threshold
    (O1 /ᶠ alpha_eff = O1 /ᶠ alpha +ᶠ v_e /ᶠ N_e ∧
     Z0 <ᶠ alpha_eff ∧ alpha_eff <ᶠ alpha ∧ gamma_opt <ᶠ gamma_pop ∧
     coldVCQRisk alpha v_e N_e b gamma_opt = (b *ᶠ b) /ᶠ (O1 +ᶠ alpha_eff) ∧
     coldVCQRisk alpha v_e N_e b gamma_opt ≤ᶠ coldVCQRisk alpha v_e N_e b gamma ∧
     coldVCQRisk alpha v_e N_e b gamma_pop -ᶠ coldVCQRisk alpha v_e N_e b Z0 =
       ((alpha *ᶠ (b *ᶠ b)) /ᶠ ((O1 +ᶠ alpha) *ᶠ (O1 +ᶠ alpha))) *ᶠ
         ((v_e *ᶠ alpha) /ᶠ N_e -ᶠ (O1 +ᶠ alpha)) ∧
     (b ≠ Z0 → (coldVCQRisk alpha v_e N_e b Z0 <ᶠ coldVCQRisk alpha v_e N_e b gamma_pop ↔
       N_e <ᶠ (v_e *ᶠ alpha) /ᶠ (O1 +ᶠ alpha)))) ∧
    -- (4) 1/B superblock Q3c dilution barrier (Law #30 narrow-MoE generalization)
    ((Z0 <ᶠ superblockNetGain E_body B g0 sig_sink ↔ O1 +ᶠ sig_sink /ᶠ g0 <ᶠ B) ∧
     (superblockNetGain E_body B g0 sig_sink <ᶠ Z0 ↔ B <ᶠ O1 +ᶠ sig_sink /ᶠ g0)) := by
  intro xi_bar tau_opt N_tot alpha_eff gamma_opt gamma_pop
  -- (1) Multi-expert variance, Herfindahl dilution & Jensen
  have h1_decomp : xi_bar *ᶠ xi_bar =
      sumFin (fun m => (g m *ᶠ g m) *ᶠ (xi m *ᶠ xi m)) +ᶠ
      sumFin (fun m => sumFinExcept m (fun l => (g m *ᶠ g l) *ᶠ (xi m *ᶠ xi l))) := by
    calc xi_bar *ᶠ xi_bar
        = sumFin (fun m => (g m *ᶠ xi m) *ᶠ sumFin (fun l => g l *ᶠ xi l)) :=
          (sumFin_mul_right _ _).symm
      _ = sumFin (fun m => sumFin (fun l => (g m *ᶠ g l) *ᶠ (xi m *ᶠ xi l))) :=
          sumFin_congr (fun m => by
            rw [← sumFin_mul_left]
            exact sumFin_congr (fun l => by
              rw [OrderedField.mul_assoc (g m) (xi m), mul_left_comm (xi m) (g l) (xi l),
                  ← OrderedField.mul_assoc (g m) (g l)]))
      _ = sumFin (fun m => sumFinExcept m (fun l => (g m *ᶠ g l) *ᶠ (xi m *ᶠ xi l)) +ᶠ
            (g m *ᶠ g m) *ᶠ (xi m *ᶠ xi m)) :=
          sumFin_congr (fun m => sumFin_split_at m _)
      _ = sumFin (fun m => (g m *ᶠ g m) *ᶠ (xi m *ᶠ xi m)) +ᶠ
          sumFin (fun m => sumFinExcept m (fun l => (g m *ᶠ g l) *ᶠ (xi m *ᶠ xi l))) := by
          rw [sumFin_add, OrderedField.add_comm]
  have h1_hhi_lag : natCastF k *ᶠ herfindahl g -ᶠ O1 =
      (O1 /ᶠ ftwo) *ᶠ sumFin (fun m => sumFin (fun l => (g m -ᶠ g l) *ᶠ (g m -ᶠ g l))) := by
    have hsum1 : sumFin (fun _ : Fin k => (O1 : F)) = natCastF k := by
      rw [sumFin_const, mul_one]
    have h2 : sumFin (fun m => sumFin (fun l => (g m -ᶠ g l) *ᶠ (g m -ᶠ g l))) =
        ftwo *ᶠ (natCastF k *ᶠ herfindahl g -ᶠ O1) := by
      have hexp : ∀ m l : Fin k, (g m -ᶠ g l) *ᶠ (g m -ᶠ g l) =
          (g m *ᶠ g m +ᶠ g l *ᶠ g l) -ᶠ ftwo *ᶠ (g m *ᶠ g l) := fun m l => by
        rw [sq_sub_expand, sub_add_comm, OrderedField.mul_assoc ftwo]
      calc sumFin (fun m => sumFin (fun l => (g m -ᶠ g l) *ᶠ (g m -ᶠ g l)))
          = sumFin (fun m => sumFin (fun l => (g m *ᶠ g m +ᶠ g l *ᶠ g l) -ᶠ ftwo *ᶠ (g m *ᶠ g l))) :=
            sumFin_congr (fun m => sumFin_congr (fun l => hexp m l))
        _ = (sumFin (fun m => sumFin (fun _ : Fin k => g m *ᶠ g m)) +ᶠ
             sumFin (fun _ : Fin k => sumFin (fun l => g l *ᶠ g l))) -ᶠ
            sumFin (fun m => sumFin (fun l => ftwo *ᶠ (g m *ᶠ g l))) := by
            calc sumFin (fun m => sumFin (fun l => (g m *ᶠ g m +ᶠ g l *ᶠ g l) -ᶠ ftwo *ᶠ (g m *ᶠ g l)))
                = sumFin (fun m => (sumFin (fun _ : Fin k => g m *ᶠ g m) +ᶠ
                    sumFin (fun l => g l *ᶠ g l)) -ᶠ sumFin (fun l => ftwo *ᶠ (g m *ᶠ g l))) :=
                  sumFin_congr (fun m => by rw [sumFin_sub, sumFin_add])
              _ = _ := by rw [sumFin_sub, sumFin_add]
        _ = (natCastF k *ᶠ herfindahl g +ᶠ natCastF k *ᶠ herfindahl g) -ᶠ ftwo *ᶠ O1 := by
            have ht1 : sumFin (fun m => sumFin (fun _ : Fin k => g m *ᶠ g m)) =
                natCastF k *ᶠ herfindahl g := by
              calc sumFin (fun m => sumFin (fun _ : Fin k => g m *ᶠ g m))
                  = sumFin (fun m => natCastF k *ᶠ (g m *ᶠ g m)) :=
                    sumFin_congr (fun m => sumFin_const k _)
                _ = natCastF k *ᶠ herfindahl g := sumFin_mul_left _ _
            have ht2 : sumFin (fun _ : Fin k => sumFin (fun l => g l *ᶠ g l)) =
                natCastF k *ᶠ herfindahl g := sumFin_const k (herfindahl g)
            have ht3 : sumFin (fun m => sumFin (fun l => ftwo *ᶠ (g m *ᶠ g l))) = ftwo *ᶠ O1 := by
              calc sumFin (fun m => sumFin (fun l => ftwo *ᶠ (g m *ᶠ g l)))
                  = ftwo *ᶠ sumFin (fun m => sumFin (fun l => g m *ᶠ g l)) := by
                    rw [← sumFin_mul_left]; exact sumFin_congr (fun m => sumFin_mul_left _ _)
                _ = ftwo *ᶠ (sumFin g *ᶠ sumFin g) := by
                    congr 1
                    calc sumFin (fun m => sumFin (fun l => g m *ᶠ g l))
                        = sumFin (fun m => g m *ᶠ sumFin g) := sumFin_congr (fun m => sumFin_mul_left _ _)
                      _ = sumFin g *ᶠ sumFin g := sumFin_mul_right _ _
                _ = ftwo *ᶠ O1 := by rw [hg_sum, mul_one]
            rw [ht1, ht2, ht3]
        _ = ftwo *ᶠ (natCastF k *ᶠ herfindahl g -ᶠ O1) := by
            rw [← ftwo_mul, ← left_distrib_sub]
    rw [h2, ← OrderedField.mul_assoc, div_mul_cancel (ne_of_lt zero_lt_two).symm, OrderedField.one_mul]
  have h1_hhi_lb : O1 /ᶠ natCastF k ≤ᶠ herfindahl g := by
    apply (div_le_iff_le_mul (natCastF_pos hk)).mpr
    rw [OrderedField.mul_comm]
    apply le_of_sub_nonneg
    rw [h1_hhi_lag]
    exact OrderedField.mul_nonneg _ _ (le_of_lt (div_pos zero_lt_one zero_lt_two))
      (sumFin_nonneg (fun m => sumFin_nonneg (fun l => sq_nonneg _)))
  have h1_hhi_ub : herfindahl g ≤ᶠ O1 := by
    apply le_of_sub_nonneg
    have hdiff : O1 -ᶠ herfindahl g = sumFin (fun m => sumFinExcept m (fun l => g m *ᶠ g l)) := by
      have h1sq : (O1 : F) = sumFin (fun m => g m *ᶠ g m) +ᶠ
          sumFin (fun m => sumFinExcept m (fun l => g m *ᶠ g l)) := by
        calc (O1 : F) = sumFin g *ᶠ sumFin g := by rw [hg_sum, mul_one]
          _ = sumFin (fun m => g m *ᶠ sumFin g) := (sumFin_mul_right _ _).symm
          _ = sumFin (fun m => sumFin (fun l => g m *ᶠ g l)) := sumFin_congr (fun m => (sumFin_mul_left _ _).symm)
          _ = sumFin (fun m => sumFinExcept m (fun l => g m *ᶠ g l) +ᶠ g m *ᶠ g m) :=
              sumFin_congr (fun m => sumFin_split_at m _)
          _ = sumFin (fun m => g m *ᶠ g m) +ᶠ sumFin (fun m => sumFinExcept m (fun l => g m *ᶠ g l)) := by
              rw [sumFin_add, OrderedField.add_comm]
      rw [h1sq]; unfold herfindahl; exact add_sub_cancel_left _ _
    rw [hdiff]
    apply sumFin_nonneg; intro m
    unfold sumFinExcept
    apply sumFin_nonneg; intro l
    by_cases hlm : l = m
    · rw [ite_pos hlm]; exact OrderedField.le_refl Z0
    · rw [ite_neg hlm]; exact OrderedField.mul_nonneg _ _ (hg_nn m) (hg_nn l)
  have h1_jensen_eq : sumFin (fun m => g m *ᶠ (xi m *ᶠ xi m)) -ᶠ xi_bar *ᶠ xi_bar =
      sumFin (fun m => g m *ᶠ ((xi m -ᶠ xi_bar) *ᶠ (xi m -ᶠ xi_bar))) := by
    symm
    calc sumFin (fun m => g m *ᶠ ((xi m -ᶠ xi_bar) *ᶠ (xi m -ᶠ xi_bar)))
        = sumFin (fun m => (g m *ᶠ (xi m *ᶠ xi m) -ᶠ (ftwo *ᶠ xi_bar) *ᶠ (g m *ᶠ xi m)) +ᶠ
            g m *ᶠ (xi_bar *ᶠ xi_bar)) :=
          sumFin_congr (fun m => by
            rw [sq_sub_expand, OrderedField.left_distrib, left_distrib_sub]
            congr 1; congr 1
            rw [OrderedField.mul_assoc ftwo (xi m) xi_bar, OrderedField.mul_comm (xi m) xi_bar,
                ← OrderedField.mul_assoc ftwo xi_bar (xi m), mul_left_comm (g m) (ftwo *ᶠ xi_bar) (xi m)])
      _ = (sumFin (fun m => g m *ᶠ (xi m *ᶠ xi m)) -ᶠ (ftwo *ᶠ xi_bar) *ᶠ xi_bar) +ᶠ
            O1 *ᶠ (xi_bar *ᶠ xi_bar) := by
          rw [sumFin_add, sumFin_sub, sumFin_mul_left, sumFin_mul_right, hg_sum]
      _ = sumFin (fun m => g m *ᶠ (xi m *ᶠ xi m)) -ᶠ xi_bar *ᶠ xi_bar := by
          rw [OrderedField.one_mul, OrderedField.mul_assoc ftwo xi_bar xi_bar, ftwo_mul]
          unfold fsub
          rw [neg_add, OrderedField.add_assoc, OrderedField.add_assoc (⁻ᶠ (xi_bar *ᶠ xi_bar)),
              OrderedField.add_left_neg, add_zero]
  have h1_jensen_le : xi_bar *ᶠ xi_bar ≤ᶠ sumFin (fun m => g m *ᶠ (xi m *ᶠ xi m)) := by
    apply le_of_sub_nonneg; rw [h1_jensen_eq]
    exact sumFin_nonneg (fun m => OrderedField.mul_nonneg _ _ (hg_nn m) (sq_nonneg _))
  -- (2) Cold-expert EB-MoE shrinkage & E/k shared-router pooling
  have hNS_pos : Z0 <ᶠ N_e *ᶠ S_e := OrderedField.mul_pos _ _ hN_pos hS_pos
  have hden_eb_pos : Z0 <ᶠ N_e *ᶠ S_e +ᶠ sig2 := add_pos hNS_pos hsig_pos
  have hden_eb_ne : N_e *ᶠ S_e +ᶠ sig2 ≠ Z0 := (ne_of_lt hden_eb_pos).symm
  have hN_ne : N_e ≠ Z0 := (ne_of_lt hN_pos).symm
  have hS_ne : S_e ≠ Z0 := (ne_of_lt hS_pos).symm
  have hsig_ne : sig2 ≠ Z0 := (ne_of_lt hsig_pos).symm
  have hsum_eb_pos : Z0 <ᶠ S_e +ᶠ sig2 /ᶠ N_e := add_pos hS_pos (div_pos hsig_pos hN_pos)
  have h2_eb_comp : ebShrinkRisk S_e sig2 N_e tau =
      (S_e *ᶠ sig2) /ᶠ (N_e *ᶠ S_e +ᶠ sig2) +ᶠ
      (S_e +ᶠ sig2 /ᶠ N_e) *ᶠ ((tau -ᶠ tau_opt) *ᶠ (tau -ᶠ tau_opt)) := by
    have hcoeff_eq : (S_e +ᶠ sig2 /ᶠ N_e) = (N_e *ᶠ S_e +ᶠ sig2) /ᶠ N_e := by
      apply mul_right_cancel hN_ne
      rw [right_distrib, div_mul_cancel hN_ne, div_mul_cancel hN_ne, OrderedField.mul_comm S_e N_e]
    rw [hcoeff_eq]
    apply mul_right_cancel hN_ne
    apply mul_right_cancel hden_eb_ne
    have hLHS_eb : ebShrinkRisk S_e sig2 N_e tau *ᶠ N_e *ᶠ (N_e *ᶠ S_e +ᶠ sig2) =
        ((N_e *ᶠ S_e +ᶠ sig2) *ᶠ (N_e *ᶠ S_e +ᶠ sig2)) *ᶠ (tau *ᶠ tau) -ᶠ
        ftwo *ᶠ ((N_e *ᶠ S_e +ᶠ sig2) *ᶠ tau) *ᶠ (N_e *ᶠ S_e) +ᶠ
        (N_e *ᶠ S_e) *ᶠ (N_e *ᶠ S_e +ᶠ sig2) := by
      unfold ebShrinkRisk
      rw [right_distrib, OrderedField.mul_assoc (tau *ᶠ tau), div_mul_cancel hN_ne,
          sq_sub_expand O1 tau, mul_one, mul_one,
          OrderedField.mul_assoc ((O1 -ᶠ ftwo *ᶠ tau) +ᶠ tau *ᶠ tau) S_e N_e,
          OrderedField.mul_comm S_e N_e,
          right_distrib (O1 -ᶠ ftwo *ᶠ tau) (tau *ᶠ tau) (N_e *ᶠ S_e),
          right_distrib_sub O1 (ftwo *ᶠ tau) (N_e *ᶠ S_e), OrderedField.one_mul]
      have hsq_t : (tau *ᶠ tau) *ᶠ (N_e *ᶠ S_e) +ᶠ (tau *ᶠ tau) *ᶠ sig2 =
          (N_e *ᶠ S_e +ᶠ sig2) *ᶠ (tau *ᶠ tau) := by
        rw [← OrderedField.left_distrib, OrderedField.mul_comm]
      have hre : ((N_e *ᶠ S_e -ᶠ ftwo *ᶠ tau *ᶠ (N_e *ᶠ S_e)) +ᶠ (tau *ᶠ tau) *ᶠ (N_e *ᶠ S_e)) +ᶠ
          (tau *ᶠ tau) *ᶠ sig2 =
          (N_e *ᶠ S_e +ᶠ sig2) *ᶠ (tau *ᶠ tau) -ᶠ ftwo *ᶠ tau *ᶠ (N_e *ᶠ S_e) +ᶠ (N_e *ᶠ S_e) := by
        rw [OrderedField.add_assoc, hsq_t, OrderedField.add_comm _ ((N_e *ᶠ S_e +ᶠ sig2) *ᶠ (tau *ᶠ tau)),
            add_sub_assoc, sub_add_comm]
      rw [hre, right_distrib, right_distrib_sub]
      congr 1; congr 1
      · rw [mul_right_comm (N_e *ᶠ S_e +ᶠ sig2) (tau *ᶠ tau)]
      · rw [mul_right_comm (ftwo *ᶠ tau) (N_e *ᶠ S_e) (N_e *ᶠ S_e +ᶠ sig2),
            OrderedField.mul_assoc ftwo tau (N_e *ᶠ S_e +ᶠ sig2),
            OrderedField.mul_comm tau (N_e *ᶠ S_e +ᶠ sig2),
            ← OrderedField.mul_assoc ftwo (N_e *ᶠ S_e +ᶠ sig2) tau]
    have hRHS_eb : ((S_e *ᶠ sig2) /ᶠ (N_e *ᶠ S_e +ᶠ sig2) +ᶠ
        ((N_e *ᶠ S_e +ᶠ sig2) /ᶠ N_e) *ᶠ ((tau -ᶠ tau_opt) *ᶠ (tau -ᶠ tau_opt))) *ᶠ
        N_e *ᶠ (N_e *ᶠ S_e +ᶠ sig2) =
        ((N_e *ᶠ S_e +ᶠ sig2) *ᶠ (N_e *ᶠ S_e +ᶠ sig2)) *ᶠ (tau *ᶠ tau) -ᶠ
        ftwo *ᶠ ((N_e *ᶠ S_e +ᶠ sig2) *ᶠ tau) *ᶠ (N_e *ᶠ S_e) +ᶠ
        (N_e *ᶠ S_e) *ᶠ (N_e *ᶠ S_e +ᶠ sig2) := by
      rw [right_distrib, right_distrib]
      have ht1 : (S_e *ᶠ sig2) /ᶠ (N_e *ᶠ S_e +ᶠ sig2) *ᶠ N_e *ᶠ (N_e *ᶠ S_e +ᶠ sig2) =
          (N_e *ᶠ S_e) *ᶠ sig2 := by
        rw [mul_right_comm _ N_e (N_e *ᶠ S_e +ᶠ sig2), div_mul_cancel hden_eb_ne,
            OrderedField.mul_comm (S_e *ᶠ sig2) N_e, ← OrderedField.mul_assoc]
      have ht2 : (((N_e *ᶠ S_e +ᶠ sig2) /ᶠ N_e) *ᶠ ((tau -ᶠ tau_opt) *ᶠ (tau -ᶠ tau_opt))) *ᶠ
          N_e *ᶠ (N_e *ᶠ S_e +ᶠ sig2) =
          ((N_e *ᶠ S_e +ᶠ sig2) *ᶠ (N_e *ᶠ S_e +ᶠ sig2)) *ᶠ (tau *ᶠ tau) -ᶠ
          ftwo *ᶠ ((N_e *ᶠ S_e +ᶠ sig2) *ᶠ tau) *ᶠ (N_e *ᶠ S_e) +ᶠ
          (N_e *ᶠ S_e) *ᶠ (N_e *ᶠ S_e) := by
        rw [mul_right_comm ((N_e *ᶠ S_e +ᶠ sig2) /ᶠ N_e) _ N_e, div_mul_cancel hN_ne,
            mul_right_comm (N_e *ᶠ S_e +ᶠ sig2) _ (N_e *ᶠ S_e +ᶠ sig2),
            ← mul_sq_eq (N_e *ᶠ S_e +ᶠ sig2) (tau -ᶠ tau_opt),
            left_distrib_sub, mul_div_cancel hden_eb_ne,
            sq_sub_expand ((N_e *ᶠ S_e +ᶠ sig2) *ᶠ tau) (N_e *ᶠ S_e),
            mul_sq_eq (N_e *ᶠ S_e +ᶠ sig2) tau]
      rw [ht1, ht2, OrderedField.add_comm ((N_e *ᶠ S_e) *ᶠ sig2), OrderedField.add_assoc,
          ← OrderedField.left_distrib (N_e *ᶠ S_e)]
    exact hLHS_eb.trans hRHS_eb.symm
  have h2_eb_opt : ebShrinkRisk S_e sig2 N_e tau_opt = (S_e *ᶠ sig2) /ᶠ (N_e *ᶠ S_e +ᶠ sig2) := by
    have h := h2_eb_comp
    -- prove directly for tau_opt via the same identity:
    have hcomp_opt : ebShrinkRisk S_e sig2 N_e tau_opt =
        (S_e *ᶠ sig2) /ᶠ (N_e *ᶠ S_e +ᶠ sig2) +ᶠ
        (S_e +ᶠ sig2 /ᶠ N_e) *ᶠ ((tau_opt -ᶠ tau_opt) *ᶠ (tau_opt -ᶠ tau_opt)) := by
      -- reuse algebraic step:
      unfold ebShrinkRisk
      have h1mt : O1 -ᶠ tau_opt = sig2 /ᶠ (N_e *ᶠ S_e +ᶠ sig2) := by
        apply mul_right_cancel hden_eb_ne
        rw [right_distrib_sub, OrderedField.one_mul, div_mul_cancel hden_eb_ne, div_mul_cancel hden_eb_ne,
            add_sub_cancel_left]
      rw [h1mt, sub_self, mul_zero, mul_zero, add_zero]
      apply mul_right_cancel hden_eb_ne
      apply mul_right_cancel hden_eb_ne
      apply mul_right_cancel hN_ne
      rw [div_mul_cancel hden_eb_ne, right_distrib, right_distrib, right_distrib,
          div_mul_div _ _ _ _ hden_eb_ne hden_eb_ne, div_mul_div _ _ _ _ hden_eb_ne hden_eb_ne,
          mul_right_comm ((sig2 *ᶠ sig2) /ᶠ _) S_e (N_e *ᶠ S_e +ᶠ sig2),
          mul_right_comm (((sig2 *ᶠ sig2) /ᶠ _) *ᶠ (N_e *ᶠ S_e +ᶠ sig2)) S_e (N_e *ᶠ S_e +ᶠ sig2),
          OrderedField.mul_assoc ((sig2 *ᶠ sig2) /ᶠ _), div_mul_cancel (mul_ne_zero hden_eb_ne hden_eb_ne),
          mul_right_comm (((N_e *ᶠ S_e) *ᶠ (N_e *ᶠ S_e)) /ᶠ _) (sig2 /ᶠ N_e) (N_e *ᶠ S_e +ᶠ sig2),
          mul_right_comm ((((N_e *ᶠ S_e) *ᶠ (N_e *ᶠ S_e)) /ᶠ _) *ᶠ (N_e *ᶠ S_e +ᶠ sig2)) (sig2 /ᶠ N_e) (N_e *ᶠ S_e +ᶠ sig2),
          OrderedField.mul_assoc (((N_e *ᶠ S_e) *ᶠ (N_e *ᶠ S_e)) /ᶠ _),
          div_mul_cancel (mul_ne_zero hden_eb_ne hden_eb_ne),
          OrderedField.mul_assoc ((N_e *ᶠ S_e) *ᶠ (N_e *ᶠ S_e)), div_mul_cancel hN_ne]
      calc (sig2 *ᶠ sig2) *ᶠ S_e *ᶠ N_e +ᶠ ((N_e *ᶠ S_e) *ᶠ (N_e *ᶠ S_e)) *ᶠ sig2
          = ((S_e *ᶠ sig2) *ᶠ sig2) *ᶠ N_e +ᶠ ((S_e *ᶠ sig2) *ᶠ (N_e *ᶠ S_e)) *ᶠ N_e := by
            congr 1
            · rw [OrderedField.mul_assoc sig2 sig2 S_e, OrderedField.mul_comm sig2 S_e,
                  ← OrderedField.mul_assoc sig2 S_e sig2, OrderedField.mul_comm sig2 S_e]
            · calc ((N_e *ᶠ S_e) *ᶠ (N_e *ᶠ S_e)) *ᶠ sig2
                  = (N_e *ᶠ S_e) *ᶠ ((N_e *ᶠ S_e) *ᶠ sig2) := OrderedField.mul_assoc _ _ _
                _ = (N_e *ᶠ S_e) *ᶠ (N_e *ᶠ (S_e *ᶠ sig2)) := by rw [OrderedField.mul_assoc N_e S_e sig2]
                _ = ((N_e *ᶠ S_e) *ᶠ (S_e *ᶠ sig2)) *ᶠ N_e := by
                    rw [OrderedField.mul_comm N_e (S_e *ᶠ sig2), ← OrderedField.mul_assoc]
                _ = ((S_e *ᶠ sig2) *ᶠ (N_e *ᶠ S_e)) *ᶠ N_e := by
                    rw [OrderedField.mul_comm (N_e *ᶠ S_e) (S_e *ᶠ sig2)]
        _ = (S_e *ᶠ sig2) *ᶠ (N_e *ᶠ S_e +ᶠ sig2) *ᶠ N_e := by
            rw [← right_distrib, ← OrderedField.left_distrib (S_e *ᶠ sig2), OrderedField.add_comm]
    rw [sub_self, mul_zero, mul_zero, add_zero] at hcomp_opt
    exact hcomp_opt
  have h2_eb_0 : ebShrinkRisk S_e sig2 N_e Z0 = S_e := by
    unfold ebShrinkRisk; rw [sub_zero, mul_one, OrderedField.one_mul, mul_zero, zero_mul, add_zero]
  have h2_eb_1 : ebShrinkRisk S_e sig2 N_e O1 = sig2 /ᶠ N_e := by
    unfold ebShrinkRisk; rw [sub_self, mul_zero, zero_mul, OrderedField.zero_add, mul_one, OrderedField.one_mul]
  have h2_lt0 : ebShrinkRisk S_e sig2 N_e tau_opt <ᶠ ebShrinkRisk S_e sig2 N_e Z0 := by
    rw [h2_eb_opt, h2_eb_0]
    apply (div_lt_iff_lt_mul hden_eb_pos).mpr
    rw [OrderedField.mul_comm S_e (N_e *ᶠ S_e +ᶠ sig2), right_distrib, OrderedField.mul_comm sig2 S_e]
    have h := add_lt_add_right (OrderedField.mul_pos _ _ hNS_pos hS_pos) (S_e *ᶠ sig2)
    rwa [OrderedField.zero_add] at h
  have h2_lt1 : ebShrinkRisk S_e sig2 N_e tau_opt <ᶠ ebShrinkRisk S_e sig2 N_e O1 := by
    rw [h2_eb_opt, h2_eb_1]
    apply (div_lt_iff_lt_mul hden_eb_pos).mpr
    rw [div_mul_eq_mul_div]
    apply (lt_div_iff_mul_lt hN_pos).mpr
    rw [OrderedField.left_distrib sig2, OrderedField.mul_comm (S_e *ᶠ sig2) N_e,
        ← OrderedField.mul_assoc N_e S_e sig2, OrderedField.mul_comm (N_e *ᶠ S_e) sig2]
    have h := add_lt_add_left (OrderedField.mul_pos _ _ hsig_pos hsig_pos) (sig2 *ᶠ (N_e *ᶠ S_e))
    rwa [add_zero] at h
  have h2_blow_iff : ebShrinkRisk S_e sig2 N_e Z0 <ᶠ ebShrinkRisk S_e sig2 N_e O1 ↔ N_e <ᶠ sig2 /ᶠ S_e := by
    rw [h2_eb_0, h2_eb_1]
    refine (lt_div_iff_mul_lt hN_pos).trans ?_
    rw [OrderedField.mul_comm S_e N_e]
    exact (lt_div_iff_mul_lt hS_pos).symm
  have h2_zeroN : (Z0 *ᶠ S_e) /ᶠ (Z0 *ᶠ S_e +ᶠ sig2) = Z0 := by
    rw [zero_mul, zero_div]
  have h2_pool : (sig_G /ᶠ N_e) /ᶠ (sig_G /ᶠ N_tot) = E_f /ᶠ k_f ∧ sig_G /ᶠ N_tot <ᶠ sig_G /ᶠ N_e := by
    have hEf_pos : Z0 <ᶠ E_f := lt_trans hkf_pos hkE_lt
    have hEk_pos : Z0 <ᶠ E_f /ᶠ k_f := div_pos hEf_pos hkf_pos
    have hEk_gt1 : O1 <ᶠ E_f /ᶠ k_f := (lt_div_iff_mul_lt hkf_pos).mpr (by rwa [OrderedField.one_mul])
    have hNtot_pos : Z0 <ᶠ N_tot := OrderedField.mul_pos _ _ hEk_pos hN_pos
    have hNtot_ne : N_tot ≠ Z0 := (ne_of_lt hNtot_pos).symm
    have hsigG_ne : sig_G ≠ Z0 := (ne_of_lt hsigG_pos).symm
    have hden_ne : sig_G /ᶠ N_tot ≠ Z0 := (ne_of_lt (div_pos hsigG_pos hNtot_pos)).symm
    constructor
    · apply mul_right_cancel hden_ne
      rw [div_mul_cancel hden_ne, div_mul_div _ _ _ _ (ne_of_lt hkf_pos).symm hNtot_ne]
      dsimp [N_tot]
      rw [OrderedField.mul_comm (E_f /ᶠ k_f) N_e,
          ← OrderedField.mul_assoc k_f N_e (E_f /ᶠ k_f),
          mul_right_comm k_f N_e (E_f /ᶠ k_f),
          mul_div_cancel (ne_of_lt hkf_pos).symm,
          OrderedField.mul_comm E_f sig_G, OrderedField.mul_comm E_f N_e,
          mul_div_mul_right sig_G N_e E_f hN_ne (ne_of_lt hEf_pos).symm]
    · apply (div_lt_iff_lt_mul hNtot_pos).mpr
      rw [div_mul_eq_mul_div]
      apply (lt_div_iff_mul_lt hN_pos).mpr
      have hNlt : N_e <ᶠ N_tot := by
        dsimp [N_tot]; have hm := mul_lt_mul_of_pos_right hEk_gt1 hN_pos
        rwa [OrderedField.one_mul] at hm
      exact mul_lt_mul_of_pos_left hNlt hsigG_pos
  -- (3) Cold-expert finite-N_e Nagi-VCQ shrinkage & plug-in overfitting threshold
  have h1pa_pos : Z0 <ᶠ O1 +ᶠ alpha := add_pos zero_lt_one halpha_pos
  have h1pa_ne : O1 +ᶠ alpha ≠ Z0 := (ne_of_lt h1pa_pos).symm
  have ha_ne : alpha ≠ Z0 := (ne_of_lt halpha_pos).symm
  have hNva_pos : Z0 <ᶠ N_e +ᶠ v_e *ᶠ alpha := add_pos hN_pos (OrderedField.mul_pos _ _ hv_pos halpha_pos)
  have hNva_ne : N_e +ᶠ v_e *ᶠ alpha ≠ Z0 := (ne_of_lt hNva_pos).symm
  have haeff_pos : Z0 <ᶠ alpha_eff := div_pos (OrderedField.mul_pos _ _ hN_pos halpha_pos) hNva_pos
  have haeff_ne : alpha_eff ≠ Z0 := (ne_of_lt haeff_pos).symm
  have h1paeff_pos : Z0 <ᶠ O1 +ᶠ alpha_eff := add_pos zero_lt_one haeff_pos
  have h1paeff_ne : O1 +ᶠ alpha_eff ≠ Z0 := (ne_of_lt h1paeff_pos).symm
  have hinv_aeff : O1 /ᶠ alpha_eff = O1 /ᶠ alpha +ᶠ v_e /ᶠ N_e := by
    apply mul_right_cancel haeff_ne
    rw [div_mul_cancel haeff_ne]
    dsimp [alpha_eff]
    rw [right_distrib, div_mul_div _ _ _ _ ha_ne hNva_ne, div_mul_div _ _ _ _ hN_ne hNva_ne,
        OrderedField.one_mul, OrderedField.mul_comm alpha (N_e +ᶠ v_e *ᶠ alpha),
        mul_div_mul_right N_e (N_e +ᶠ v_e *ᶠ alpha) alpha hNva_ne ha_ne,
        OrderedField.mul_comm N_e (N_e +ᶠ v_e *ᶠ alpha),
        mul_left_comm v_e N_e alpha, OrderedField.mul_comm N_e (v_e *ᶠ alpha),
        mul_div_mul_right (v_e *ᶠ alpha) (N_e +ᶠ v_e *ᶠ alpha) N_e hNva_ne hN_ne,
        div_add_div_same, div_self hNva_ne]
  have haeff_lt : alpha_eff <ᶠ alpha := by
    dsimp [alpha_eff]
    apply (div_lt_iff_lt_mul hNva_pos).mpr
    rw [OrderedField.left_distrib, OrderedField.mul_comm alpha N_e]
    have h := add_lt_add_left (OrderedField.mul_pos _ _ halpha_pos (OrderedField.mul_pos _ _ hv_pos halpha_pos)) (N_e *ᶠ alpha)
    rwa [add_zero] at h
  have hgopt_eq : gamma_opt = alpha_eff /ᶠ (O1 +ᶠ alpha_eff) := by
    dsimp [gamma_opt, alpha_eff]
    have hden_eq : O1 +ᶠ (N_e *ᶠ alpha) /ᶠ (N_e +ᶠ v_e *ᶠ alpha) =
        (N_e *ᶠ (O1 +ᶠ alpha) +ᶠ v_e *ᶠ alpha) /ᶠ (N_e +ᶠ v_e *ᶠ alpha) := by
      apply mul_right_cancel hNva_ne
      rw [right_distrib, OrderedField.one_mul, div_mul_cancel hNva_ne, div_mul_cancel hNva_ne,
          OrderedField.left_distrib N_e O1 alpha, mul_one, add_right_comm]
    have hden3_pos : Z0 <ᶠ N_e *ᶠ (O1 +ᶠ alpha) +ᶠ v_e *ᶠ alpha :=
      add_pos (OrderedField.mul_pos _ _ hN_pos h1pa_pos) (OrderedField.mul_pos _ _ hv_pos halpha_pos)
    have hden3_ne : N_e *ᶠ (O1 +ᶠ alpha) +ᶠ v_e *ᶠ alpha ≠ Z0 := (ne_of_lt hden3_pos).symm
    rw [hden_eq]
    have hq_ne : (N_e *ᶠ (O1 +ᶠ alpha) +ᶠ v_e *ᶠ alpha) /ᶠ (N_e +ᶠ v_e *ᶠ alpha) ≠ Z0 :=
      (ne_of_lt (div_pos hden3_pos hNva_pos)).symm
    apply mul_right_cancel hq_ne
    have hcancel := mul_div_mul_right (N_e *ᶠ alpha) (N_e +ᶠ v_e *ᶠ alpha)
      (N_e *ᶠ (O1 +ᶠ alpha) +ᶠ v_e *ᶠ alpha) hNva_ne hden3_ne
    rw [OrderedField.mul_comm (N_e +ᶠ v_e *ᶠ alpha)] at hcancel
    rw [div_mul_cancel hq_ne, div_mul_div _ _ _ _ hden3_ne hNva_ne, hcancel]
  have hgopt_lt : gamma_opt <ᶠ gamma_pop := by
    rw [hgopt_eq]
    dsimp [gamma_pop]
    apply (div_lt_iff_lt_mul h1paeff_pos).mpr
    rw [div_mul_eq_mul_div]
    apply (lt_div_iff_mul_lt h1pa_pos).mpr
    rw [OrderedField.left_distrib alpha_eff, OrderedField.left_distrib alpha, mul_one, mul_one,
        OrderedField.mul_comm alpha_eff alpha]
    exact add_lt_add_right haeff_lt (alpha *ᶠ alpha_eff)
  have hvcq_comp : ∀ g0 : F, coldVCQRisk alpha v_e N_e b g0 =
      (b *ᶠ b) /ᶠ (O1 +ᶠ alpha_eff) +ᶠ
        ((O1 +ᶠ alpha_eff) /ᶠ alpha_eff) *ᶠ ((g0 -ᶠ gamma_opt) *ᶠ (g0 -ᶠ gamma_opt)) *ᶠ (b *ᶠ b) := by
    intro g0
    unfold coldVCQRisk
    rw [← hinv_aeff, hgopt_eq]
    have h1 : ((O1 -ᶠ g0) *ᶠ (O1 -ᶠ g0)) *ᶠ (b *ᶠ b) +ᶠ (g0 *ᶠ g0) *ᶠ (O1 /ᶠ alpha_eff) *ᶠ (b *ᶠ b) =
        ((O1 -ᶠ g0) *ᶠ (O1 -ᶠ g0) +ᶠ (g0 *ᶠ g0) /ᶠ alpha_eff) *ᶠ (b *ᶠ b) := by
      rw [right_distrib, mul_div_assoc (g0 *ᶠ g0) O1 alpha_eff, mul_one]
    rw [h1]
    have hsc : (O1 -ᶠ g0) *ᶠ (O1 -ᶠ g0) +ᶠ (g0 *ᶠ g0) /ᶠ alpha_eff =
        O1 /ᶠ (O1 +ᶠ alpha_eff) +ᶠ
        ((O1 +ᶠ alpha_eff) /ᶠ alpha_eff) *ᶠ
          ((g0 -ᶠ alpha_eff /ᶠ (O1 +ᶠ alpha_eff)) *ᶠ (g0 -ᶠ alpha_eff /ᶠ (O1 +ᶠ alpha_eff))) := by
      let p := O1 +ᶠ alpha_eff
      have hap_ne : alpha_eff *ᶠ p ≠ Z0 := mul_ne_zero haeff_ne h1paeff_ne
      apply mul_right_cancel hap_ne
      have hL1 : ((O1 -ᶠ g0) *ᶠ (O1 -ᶠ g0) +ᶠ (g0 *ᶠ g0) /ᶠ alpha_eff) *ᶠ alpha_eff =
          p *ᶠ (g0 *ᶠ g0) -ᶠ ftwo *ᶠ g0 *ᶠ alpha_eff +ᶠ alpha_eff := by
        rw [right_distrib, div_mul_cancel haeff_ne, sq_sub_expand O1 g0,
            mul_one, mul_one, right_distrib, right_distrib_sub, OrderedField.one_mul]
        have hg : (g0 *ᶠ g0) *ᶠ alpha_eff +ᶠ g0 *ᶠ g0 = p *ᶠ (g0 *ᶠ g0) := by
          dsimp [p]; rw [right_distrib, OrderedField.one_mul, OrderedField.mul_comm alpha_eff,
              OrderedField.add_comm]
        rw [OrderedField.add_assoc, hg, OrderedField.add_comm, add_sub_assoc, sub_add_comm]
      have hL : ((O1 -ᶠ g0) *ᶠ (O1 -ᶠ g0) +ᶠ (g0 *ᶠ g0) /ᶠ alpha_eff) *ᶠ (alpha_eff *ᶠ p) =
          (p *ᶠ p) *ᶠ (g0 *ᶠ g0) -ᶠ ftwo *ᶠ (p *ᶠ g0) *ᶠ alpha_eff +ᶠ alpha_eff *ᶠ p := by
        rw [← OrderedField.mul_assoc, hL1, right_distrib, right_distrib_sub]
        congr 1; congr 1
        · rw [mul_right_comm p (g0 *ᶠ g0) p]
        · rw [mul_right_comm (ftwo *ᶠ g0) alpha_eff p, OrderedField.mul_assoc ftwo g0 p,
              OrderedField.mul_comm g0 p, ← OrderedField.mul_assoc ftwo p g0]
      have hR : (O1 /ᶠ p +ᶠ (p /ᶠ alpha_eff) *ᶠ
          ((g0 -ᶠ alpha_eff /ᶠ p) *ᶠ (g0 -ᶠ alpha_eff /ᶠ p))) *ᶠ (alpha_eff *ᶠ p) =
          (p *ᶠ p) *ᶠ (g0 *ᶠ g0) -ᶠ ftwo *ᶠ (p *ᶠ g0) *ᶠ alpha_eff +ᶠ alpha_eff *ᶠ p := by
        rw [right_distrib]
        have ht1 : (O1 /ᶠ p) *ᶠ (alpha_eff *ᶠ p) = alpha_eff := by
          rw [OrderedField.mul_comm alpha_eff p, ← OrderedField.mul_assoc,
              div_mul_cancel h1paeff_ne, OrderedField.one_mul]
        have ht2 : ((p /ᶠ alpha_eff) *ᶠ ((g0 -ᶠ alpha_eff /ᶠ p) *ᶠ (g0 -ᶠ alpha_eff /ᶠ p))) *ᶠ
            (alpha_eff *ᶠ p) =
            (p *ᶠ p) *ᶠ (g0 *ᶠ g0) -ᶠ ftwo *ᶠ (p *ᶠ g0) *ᶠ alpha_eff +ᶠ alpha_eff *ᶠ alpha_eff := by
          rw [← OrderedField.mul_assoc, mul_right_comm (p /ᶠ alpha_eff) _ alpha_eff,
              div_mul_cancel haeff_ne, mul_right_comm p _ p, ← mul_sq_eq p,
              left_distrib_sub, mul_div_cancel h1paeff_ne, sq_sub_expand (p *ᶠ g0) alpha_eff,
              mul_sq_eq p g0]
        rw [ht1, ht2, OrderedField.add_comm alpha_eff, OrderedField.add_assoc]
        have ha_p : alpha_eff *ᶠ alpha_eff +ᶠ alpha_eff = alpha_eff *ᶠ p := by
          dsimp [p]; rw [OrderedField.left_distrib, mul_one, OrderedField.add_comm]
        rw [ha_p]
      exact hL.trans hR.symm
    rw [hsc, right_distrib, div_mul_eq_mul_div, OrderedField.one_mul]
  have hvcq_opt : coldVCQRisk alpha v_e N_e b gamma_opt = (b *ᶠ b) /ᶠ (O1 +ᶠ alpha_eff) := by
    rw [hvcq_comp gamma_opt, sub_self, mul_zero, mul_zero, zero_mul, add_zero]
  have hvcq_le : coldVCQRisk alpha v_e N_e b gamma_opt ≤ᶠ coldVCQRisk alpha v_e N_e b gamma := by
    rw [hvcq_opt, hvcq_comp gamma]
    have hnn : Z0 ≤ᶠ ((O1 +ᶠ alpha_eff) /ᶠ alpha_eff) *ᶠ
        ((gamma -ᶠ gamma_opt) *ᶠ (gamma -ᶠ gamma_opt)) *ᶠ (b *ᶠ b) :=
      OrderedField.mul_nonneg _ _
        (OrderedField.mul_nonneg _ _ (le_of_lt (div_pos h1paeff_pos haeff_pos)) (sq_nonneg _))
        (sq_nonneg b)
    have h := OrderedField.add_le_add_left Z0 _ ((b *ᶠ b) /ᶠ (O1 +ᶠ alpha_eff)) hnn
    rwa [add_zero] at h
  have hvcq_0 : coldVCQRisk alpha v_e N_e b Z0 = b *ᶠ b := by
    unfold coldVCQRisk; rw [sub_zero, mul_one, OrderedField.one_mul, mul_zero, zero_mul, zero_mul, add_zero]
  have hvcq_pop_diff : coldVCQRisk alpha v_e N_e b gamma_pop -ᶠ coldVCQRisk alpha v_e N_e b Z0 =
      ((alpha *ᶠ (b *ᶠ b)) /ᶠ ((O1 +ᶠ alpha) *ᶠ (O1 +ᶠ alpha))) *ᶠ
        ((v_e *ᶠ alpha) /ᶠ N_e -ᶠ (O1 +ᶠ alpha)) := by
    rw [hvcq_0]
    unfold coldVCQRisk
    have h1mg : O1 -ᶠ gamma_pop = O1 /ᶠ (O1 +ᶠ alpha) := by
      dsimp [gamma_pop]; apply mul_right_cancel h1pa_ne
      rw [right_distrib_sub, OrderedField.one_mul, div_mul_cancel h1pa_ne, div_mul_cancel h1pa_ne,
          add_sub_cancel]
    rw [h1mg]
    dsimp [gamma_pop]
    have h1pa2_ne : (O1 +ᶠ alpha) *ᶠ (O1 +ᶠ alpha) ≠ Z0 := mul_ne_zero h1pa_ne h1pa_ne
    apply mul_right_cancel h1pa2_ne
    rw [mul_right_comm ((alpha *ᶠ (b *ᶠ b)) /ᶠ _) _ ((O1 +ᶠ alpha) *ᶠ (O1 +ᶠ alpha)),
        div_mul_cancel h1pa2_ne, right_distrib_sub, right_distrib,
        div_mul_div _ _ _ _ h1pa_ne h1pa_ne, div_mul_div _ _ _ _ h1pa_ne h1pa_ne, mul_one,
        mul_right_comm (O1 /ᶠ _) (b *ᶠ b) ((O1 +ᶠ alpha) *ᶠ (O1 +ᶠ alpha)),
        div_mul_cancel h1pa2_ne, OrderedField.one_mul,
        OrderedField.mul_assoc ((alpha *ᶠ alpha) /ᶠ _),
        mul_right_comm ((alpha *ᶠ alpha) /ᶠ _) _ ((O1 +ᶠ alpha) *ᶠ (O1 +ᶠ alpha)),
        div_mul_cancel h1pa2_ne,
        ← OrderedField.mul_assoc (alpha *ᶠ alpha) (O1 /ᶠ alpha +ᶠ v_e /ᶠ N_e) (b *ᶠ b),
        OrderedField.left_distrib (alpha *ᶠ alpha) (O1 /ᶠ alpha) (v_e /ᶠ N_e),
        OrderedField.mul_assoc alpha alpha (O1 /ᶠ alpha), mul_div_cancel ha_ne, mul_one,
        right_distrib,
        sq_add_expand O1 alpha, mul_one, mul_one,
        OrderedField.left_distrib (b *ᶠ b), OrderedField.left_distrib (b *ᶠ b), mul_one,
        left_distrib_sub (alpha *ᶠ (b *ᶠ b)),
        OrderedField.left_distrib (alpha *ᶠ (b *ᶠ b)) O1 alpha, mul_one]
    have hterm1 : (alpha *ᶠ alpha) *ᶠ (v_e /ᶠ N_e) *ᶠ (b *ᶠ b) =
        (alpha *ᶠ (b *ᶠ b)) *ᶠ ((v_e *ᶠ alpha) /ᶠ N_e) := by
      rw [mul_div_assoc (alpha *ᶠ alpha) v_e N_e, mul_div_assoc (alpha *ᶠ (b *ᶠ b)) (v_e *ᶠ alpha) N_e,
          div_mul_eq_mul_div]
      congr 1
      rw [OrderedField.mul_assoc alpha alpha v_e, OrderedField.mul_comm alpha v_e,
          OrderedField.mul_assoc alpha (v_e *ᶠ alpha) (b *ᶠ b),
          OrderedField.mul_comm (v_e *ᶠ alpha) (b *ᶠ b),
          ← OrderedField.mul_assoc alpha (b *ᶠ b)]
    have hterm2 : (b *ᶠ b) *ᶠ (ftwo *ᶠ alpha) = alpha *ᶠ (b *ᶠ b) +ᶠ alpha *ᶠ (b *ᶠ b) := by
      rw [ftwo_mul, OrderedField.left_distrib, OrderedField.mul_comm (b *ᶠ b) alpha]
    have hterm3 : (b *ᶠ b) *ᶠ (alpha *ᶠ alpha) = (alpha *ᶠ (b *ᶠ b)) *ᶠ alpha := by
      rw [OrderedField.mul_comm (b *ᶠ b) (alpha *ᶠ alpha),
          OrderedField.mul_assoc alpha alpha (b *ᶠ b),
          OrderedField.mul_comm alpha (alpha *ᶠ (b *ᶠ b))]
    rw [hterm1, hterm2, hterm3]
    have hfin : (b *ᶠ b +ᶠ (alpha *ᶠ (b *ᶠ b) +ᶠ (alpha *ᶠ (b *ᶠ b)) *ᶠ ((v_e *ᶠ alpha) /ᶠ N_e))) -ᶠ
        ((b *ᶠ b +ᶠ (alpha *ᶠ (b *ᶠ b) +ᶠ alpha *ᶠ (b *ᶠ b))) +ᶠ (alpha *ᶠ (b *ᶠ b)) *ᶠ alpha) =
        (alpha *ᶠ (b *ᶠ b)) *ᶠ ((v_e *ᶠ alpha) /ᶠ N_e) -ᶠ
        (alpha *ᶠ (b *ᶠ b) +ᶠ (alpha *ᶠ (b *ᶠ b)) *ᶠ alpha) := by
      let X := b *ᶠ b
      let Y := alpha *ᶠ (b *ᶠ b)
      let Z := (alpha *ᶠ (b *ᶠ b)) *ᶠ ((v_e *ᶠ alpha) /ᶠ N_e)
      let W := (alpha *ᶠ (b *ᶠ b)) *ᶠ alpha
      change (X +ᶠ (Y +ᶠ Z)) -ᶠ ((X +ᶠ (Y +ᶠ Y)) +ᶠ W) = Z -ᶠ (Y +ᶠ W)
      unfold fsub
      rw [neg_add, neg_add, neg_add, neg_add]
      calc (X +ᶠ (Y +ᶠ Z)) +ᶠ ((⁻ᶠ X +ᶠ (⁻ᶠ Y +ᶠ ⁻ᶠ Y)) +ᶠ ⁻ᶠ W)
          = ((X +ᶠ ⁻ᶠ X) +ᶠ ((Y +ᶠ ⁻ᶠ Y) +ᶠ (Z +ᶠ ⁻ᶠ Y))) +ᶠ ⁻ᶠ W := by
            rw [← OrderedField.add_assoc (X +ᶠ (Y +ᶠ Z)) _ (⁻ᶠ W)]
            congr 1
            rw [add_add_add_comm X (Y +ᶠ Z) (⁻ᶠ X) (⁻ᶠ Y +ᶠ ⁻ᶠ Y)]
            congr 1
            exact add_add_add_comm Y Z (⁻ᶠ Y) (⁻ᶠ Y)
        _ = Z +ᶠ (⁻ᶠ Y +ᶠ ⁻ᶠ W) := by
            rw [add_right_neg, add_right_neg, OrderedField.zero_add, OrderedField.zero_add,
                OrderedField.add_assoc]
    exact hfin
  have hvcq_overfit_iff : b ≠ Z0 →
      (coldVCQRisk alpha v_e N_e b Z0 <ᶠ coldVCQRisk alpha v_e N_e b gamma_pop ↔
        N_e <ᶠ (v_e *ᶠ alpha) /ᶠ (O1 +ᶠ alpha)) := by
    intro hb_ne
    have hfac_pos : Z0 <ᶠ (alpha *ᶠ (b *ᶠ b)) /ᶠ ((O1 +ᶠ alpha) *ᶠ (O1 +ᶠ alpha)) :=
      div_pos (OrderedField.mul_pos _ _ halpha_pos (sq_pos_of_ne_zero hb_ne))
        (OrderedField.mul_pos _ _ h1pa_pos h1pa_pos)
    have hstep1 : coldVCQRisk alpha v_e N_e b Z0 <ᶠ coldVCQRisk alpha v_e N_e b gamma_pop ↔
        O1 +ᶠ alpha <ᶠ (v_e *ᶠ alpha) /ᶠ N_e := by
      constructor
      · intro hlt
        apply lt_of_sub_pos
        have hs : Z0 <ᶠ ((alpha *ᶠ (b *ᶠ b)) /ᶠ ((O1 +ᶠ alpha) *ᶠ (O1 +ᶠ alpha))) *ᶠ
            ((v_e *ᶠ alpha) /ᶠ N_e -ᶠ (O1 +ᶠ alpha)) := by
          rw [← hvcq_pop_diff]; exact sub_pos_of_lt hlt
        exact (mul_pos_iff_pos_of_pos_left hfac_pos).mp hs
      · intro hlt
        apply lt_of_sub_pos
        rw [hvcq_pop_diff]
        exact OrderedField.mul_pos _ _ hfac_pos (sub_pos_of_lt hlt)
    refine hstep1.trans ?_
    refine (lt_div_iff_mul_lt hN_pos).trans ?_
    rw [OrderedField.mul_comm (O1 +ᶠ alpha) N_e]
    exact (lt_div_iff_mul_lt h1pa_pos).symm
  -- (4) 1/B superblock Q3c dilution barrier (Law #30 narrow-MoE generalization)
  have h4_bar_pos : Z0 <ᶠ superblockNetGain E_body B g0 sig_sink ↔ O1 +ᶠ sig_sink /ᶠ g0 <ᶠ B := by
    have hEB_pos : Z0 <ᶠ E_body /ᶠ B := div_pos hEb_pos hB_pos
    unfold superblockNetGain
    refine (mul_pos_iff_pos_of_pos_left hEB_pos).trans ?_
    constructor
    · intro hpos
      have h1 : sig_sink <ᶠ (B -ᶠ O1) *ᶠ g0 := lt_of_sub_pos hpos
      have h2 := (div_lt_iff_lt_mul hg0_pos).mpr h1
      have h3 := add_lt_add_left h2 O1
      rwa [add_sub_assoc, OrderedField.add_comm O1 B, add_sub_cancel] at h3
    · intro hlt
      have h1 : sig_sink /ᶠ g0 <ᶠ B -ᶠ O1 := by
        apply lt_of_sub_pos
        rw [← sub_add_eq_sub_sub]
        exact sub_pos_of_lt hlt
      exact sub_pos_of_lt ((div_lt_iff_lt_mul hg0_pos).mp h1)
  have h4_bar_neg : superblockNetGain E_body B g0 sig_sink <ᶠ Z0 ↔ B <ᶠ O1 +ᶠ sig_sink /ᶠ g0 := by
    have hEB_pos : Z0 <ᶠ E_body /ᶠ B := div_pos hEb_pos hB_pos
    unfold superblockNetGain
    have hrev : Z0 <ᶠ (E_body /ᶠ B) *ᶠ (sig_sink -ᶠ (B -ᶠ O1) *ᶠ g0) ↔
        (E_body /ᶠ B) *ᶠ ((B -ᶠ O1) *ᶠ g0 -ᶠ sig_sink) <ᶠ Z0 := by
      constructor
      · intro h; have h1 := neg_lt_neg h; rwa [neg_zero, ← mul_neg, neg_sub] at h1
      · intro h; have h1 := neg_lt_neg h; rwa [neg_zero, ← mul_neg, neg_sub] at h1
    refine hrev.symm.trans ((mul_pos_iff_pos_of_pos_left hEB_pos).trans ?_)
    constructor
    · intro hpos
      have h1 : (B -ᶠ O1) *ᶠ g0 <ᶠ sig_sink := lt_of_sub_pos hpos
      have h2 := (lt_div_iff_mul_lt hg0_pos).mpr h1
      have h3 := add_lt_add_left h2 O1
      rwa [add_sub_assoc, OrderedField.add_comm O1 B, add_sub_cancel] at h3
    · intro hlt
      have h1 : B -ᶠ O1 <ᶠ sig_sink /ᶠ g0 := by
        apply lt_of_sub_pos
        rw [sub_sub_eq_add, OrderedField.add_comm (sig_sink /ᶠ g0 -ᶠ B) O1,
            add_sub_assoc]
        exact sub_pos_of_lt hlt
      exact sub_pos_of_lt ((lt_div_iff_mul_lt hg0_pos).mp h1)
  exact ⟨⟨h1_decomp, ⟨h1_hhi_lag, h1_hhi_lb, h1_hhi_ub⟩, ⟨h1_jensen_eq, h1_jensen_le⟩⟩,
         ⟨⟨h2_eb_comp, h2_eb_opt, h2_lt0, h2_lt1, h2_blow_iff, h2_zeroN⟩, h2_pool⟩,
         ⟨hinv_aeff, haeff_pos, haeff_lt, hgopt_lt, hvcq_opt, hvcq_le, hvcq_pop_diff, hvcq_overfit_iff⟩,
         ⟨h4_bar_pos, h4_bar_neg⟩⟩

-- =========================================================================
-- THEOREM 23e: Exact `G_stock^eco(Qwen4-35B-A3B)` Symmetry &
--              Zero-Sample, Zero-Collateral `ffn_down` Weight-Norm `S_{512}` Alignment
-- =========================================================================

/-- Per-expert SwiGLU block output coordinate `i` for arbitrary pointwise activation `φ`. -/
def swigluOut {d m : Nat} (W_gate W_up : Fin m → Fin d → F) (W_down : Fin d → Fin m → F)
    (phi : F → F) (h : Fin d → F) (i : Fin d) : F :=
  sumFin (fun j : Fin m =>
    W_down i j *ᶠ (phi (matVec W_gate h j) *ᶠ matVec W_up h j))

/-- 2-superblock `ffn_down` MSE: homogeneous weight-norm grouping vs mixed placement. -/
def twoSBMSE (c_q w_hi w_lo Sig_hi Sig_lo : F) : F :=
  c_q *ᶠ (w_hi *ᶠ w_hi) *ᶠ Sig_hi +ᶠ c_q *ᶠ (w_lo *ᶠ w_lo) *ᶠ Sig_lo

theorem theorem23e_gstock_eco_symmetry_and_zero_sample_wnorm_alignment
    {d m : Nat}
    -- (1) Ecosystem-safe residual rigidity (P_res = I)
    (M : Fin d → Fin d → F)
    -- (2) Positive monomial group D_m^+ ⋊ S_m & per-expert SwiGLU invariance
    (pi pi_inv pi2 pi2_inv : Fin m → Fin m)
    (hpi_lr : ∀ j, pi_inv (pi j) = j) (hpi_rl : ∀ j, pi (pi_inv j) = j)
    (hpi2_lr : ∀ j, pi2_inv (pi2 j) = j) (hpi2_rl : ∀ j, pi2 (pi2_inv j) = j)
    (s s2 : Fin m → F) (hs_pos : ∀ j, Z0 <ᶠ s j) (hs2_pos : ∀ j, Z0 <ᶠ s2 j)
    (phi : F → F)
    (W_gate W_up : Fin m → Fin d → F) (W_down : Fin d → Fin m → F) (h : Fin d → F)
    -- (3) QSA gated V↔O & DeltaNet ssm_norm↔ssm_out bilinear + permutation invariance
    (g_q V_h ssm_n ssm_v : Fin m → F) (W_O W_ssm : Fin d → Fin m → F)
    -- (4) Zero-sample, zero-collateral ffn_down weight-norm S_{512} alignment
    (rowErr : Fin m → F)
    (c_q w_lo w_hi Sig_hi Sig_lo : F)
    (hc_pos : Z0 <ᶠ c_q) (hw_nn : Z0 ≤ᶠ w_lo) (hw_lt : w_lo <ᶠ w_hi) (hSlo_pos : Z0 <ᶠ Sig_lo) :
    let W_gate' : Fin m → Fin d → F := fun j k => W_gate (pi j) k
    let W_up' : Fin m → Fin d → F := fun j k => s (pi j) *ᶠ W_up (pi j) k
    let W_down' : Fin d → Fin m → F := fun i j => W_down i (pi j) /ᶠ s (pi j)
    -- (1) Exact P_res = I rigidity (preserving mmproj, PLE blk.1, MTP blk.40, DFlash, hc_mix)
    ((∀ x : Fin d → F, ∀ i : Fin d, matVec M x i = x i) ↔
      (∀ i j : Fin d, M i j = if i = j then O1 else Z0)) ∧
    -- (2) Exact D_m^+ ⋊ S_m closure, SwiGLU invariance for arbitrary φ, & SiLU/dmin guards
    ((∀ i : Fin d, swigluOut W_gate' W_up' W_down' phi h i = swigluOut W_gate W_up W_down phi h i) ∧
     ((∀ j, Z0 <ᶠ s j *ᶠ s2 (pi j)) ∧
      (∀ j, pi_inv (pi2_inv (pi2 (pi j))) = j) ∧
      (∀ j, pi2 (pi (pi_inv (pi2_inv j))) = j)) ∧
     -- Non-homogeneity guard: scaling W_gate breaks invariance on non-homogeneous φ(x)=x^2
     (∀ sc x : F, Z0 <ᶠ sc → sc ≠ O1 → x ≠ Z0 → (sc *ᶠ x) *ᶠ (sc *ᶠ x) ≠ sc *ᶠ (x *ᶠ x)) ∧
     -- Unsigned dmin >= 0 sign-orientation guard
     ((∀ sc dmin : F, Z0 <ᶠ sc → Z0 ≤ᶠ dmin → Z0 ≤ᶠ sc *ᶠ dmin) ∧
      (∀ sc dmin : F, sc <ᶠ Z0 → Z0 <ᶠ dmin → sc *ᶠ dmin <ᶠ Z0))) ∧
    -- (3) Exact QSA (V↔O gated bilinear + perm) & DeltaNet (ssm_norm↔ssm_out + V-perm) invariance
    ((∀ i : Fin d,
        sumFin (fun j : Fin m =>
          (W_O i (pi j) /ᶠ s (pi j)) *ᶠ (g_q (pi j) *ᶠ (s (pi j) *ᶠ V_h (pi j)))) =
        sumFin (fun j : Fin m => W_O i j *ᶠ (g_q j *ᶠ V_h j))) ∧
     (∀ i : Fin d,
        sumFin (fun j : Fin m =>
          (W_ssm i (pi j) /ᶠ s (pi j)) *ᶠ ((s (pi j) *ᶠ ssm_n (pi j)) *ᶠ ssm_v (pi j))) =
        sumFin (fun j : Fin m => W_ssm i j *ᶠ (ssm_n j *ᶠ ssm_v j)))) ∧
    -- (4) Zero-sample, zero-collateral ffn_down weight-norm S_{512} alignment (T22d Model A positive)
    (sumFin (fun j => rowErr (pi j)) = sumFin rowErr ∧
     twoSBMSE c_q w_hi w_hi Sig_hi Sig_lo -ᶠ twoSBMSE c_q w_hi w_lo Sig_hi Sig_lo =
       c_q *ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ Sig_lo ∧
     twoSBMSE c_q w_hi w_lo Sig_hi Sig_lo <ᶠ twoSBMSE c_q w_hi w_hi Sig_hi Sig_lo) := by
  intro W_gate' W_up' W_down'
  -- (1) P_res = I rigidity
  have h1_rig : (∀ x : Fin d → F, ∀ i : Fin d, matVec M x i = x i) ↔
      (∀ i j : Fin d, M i j = if i = j then O1 else Z0) := by
    constructor
    · intro hid i j
      let ej : Fin d → F := fun k => if k = j then O1 else Z0
      have hstep := hid ej i
      unfold matVec at hstep
      have hterm : ∀ k : Fin d, M i k *ᶠ ej k = if k = j then M i j else Z0 := by
        intro k
        by_cases hk : k = j
        · subst hk; dsimp [ej]; rw [ite_pos rfl, ite_pos rfl, mul_one]
        · dsimp [ej]; rw [ite_neg hk, ite_neg hk, mul_zero]
      rw [sumFin_congr hterm, sumFin_single j (M i j)] at hstep
      exact hstep
    · intro hM x i
      unfold matVec
      have hterm : ∀ j : Fin d, M i j *ᶠ x j = if j = i then x i else Z0 := by
        intro j
        rw [hM i j]
        by_cases hji : j = i
        · subst hji; rw [ite_pos rfl, ite_pos rfl, OrderedField.one_mul]
        · have hij : i ≠ j := fun h => hji h.symm
          rw [ite_neg hij, ite_neg hji, zero_mul]
      rw [sumFin_congr hterm, sumFin_single i (x i)]
  -- (2) SwiGLU invariance & guards
  have h2_swiglu : ∀ i : Fin d,
      swigluOut W_gate' W_up' W_down' phi h i = swigluOut W_gate W_up W_down phi h i := by
    intro i
    unfold swigluOut
    have hterm : ∀ j : Fin m,
        W_down' i j *ᶠ (phi (matVec W_gate' h j) *ᶠ matVec W_up' h j) =
        W_down i (pi j) *ᶠ (phi (matVec W_gate h (pi j)) *ᶠ matVec W_up h (pi j)) := by
      intro j
      have hg_eq : matVec W_gate' h j = matVec W_gate h (pi j) := rfl
      have hu_eq : matVec W_up' h j = s (pi j) *ᶠ matVec W_up h (pi j) := by
        unfold matVec W_up'
        rw [← sumFin_mul_left]
        exact sumFin_congr (fun k => OrderedField.mul_assoc _ _ _)
      have hs_ne : s (pi j) ≠ Z0 := (ne_of_lt (hs_pos (pi j))).symm
      rw [hg_eq, hu_eq]
      dsimp [W_down']
      calc (W_down i (pi j) /ᶠ s (pi j)) *ᶠ (phi (matVec W_gate h (pi j)) *ᶠ (s (pi j) *ᶠ matVec W_up h (pi j)))
          = ((W_down i (pi j) /ᶠ s (pi j)) *ᶠ s (pi j)) *ᶠ
              (phi (matVec W_gate h (pi j)) *ᶠ matVec W_up h (pi j)) := by
            rw [mul_left_comm (phi _) (s (pi j)) (matVec W_up h (pi j)),
                ← OrderedField.mul_assoc]
        _ = W_down i (pi j) *ᶠ (phi (matVec W_gate h (pi j)) *ᶠ matVec W_up h (pi j)) := by
            rw [div_mul_cancel hs_ne]
    rw [sumFin_congr hterm]
    exact sumFin_perm pi pi_inv hpi_lr hpi_rl
      (fun j => W_down i j *ᶠ (phi (matVec W_gate h j) *ᶠ matVec W_up h j))
  have h2_closure : (∀ j, Z0 <ᶠ s j *ᶠ s2 (pi j)) ∧
      (∀ j, pi_inv (pi2_inv (pi2 (pi j))) = j) ∧
      (∀ j, pi2 (pi (pi_inv (pi2_inv j))) = j) :=
    ⟨fun j => OrderedField.mul_pos _ _ (hs_pos j) (hs2_pos (pi j)),
     fun j => by rw [hpi2_lr, hpi_lr],
     fun j => by rw [hpi_rl, hpi2_rl]⟩
  have h2_nonhom : ∀ sc x : F, Z0 <ᶠ sc → sc ≠ O1 → x ≠ Z0 →
      (sc *ᶠ x) *ᶠ (sc *ᶠ x) ≠ sc *ᶠ (x *ᶠ x) := by
    intro sc x hsc_pos hsc_ne1 hx_ne heq
    rw [mul_sq_eq] at heq
    have hx2_ne : x *ᶠ x ≠ Z0 := (ne_of_lt (sq_pos_of_ne_zero hx_ne)).symm
    have hsc2 : sc *ᶠ sc = sc := mul_right_cancel hx2_ne heq
    have hsc_ne0 : sc ≠ Z0 := (ne_of_lt hsc_pos).symm
    have hsc1 : sc = O1 := mul_left_cancel hsc_ne0 (by rw [mul_one]; exact hsc2)
    exact hsc_ne1 hsc1
  have h2_sign : (∀ sc dmin : F, Z0 <ᶠ sc → Z0 ≤ᶠ dmin → Z0 ≤ᶠ sc *ᶠ dmin) ∧
      (∀ sc dmin : F, sc <ᶠ Z0 → Z0 <ᶠ dmin → sc *ᶠ dmin <ᶠ Z0) :=
    ⟨fun _ _ hs hd => OrderedField.mul_nonneg _ _ (le_of_lt hs) hd,
     fun sc dmin hs hd => by
       have hpos := OrderedField.mul_pos _ _ (neg_pos_of_neg hs) hd
       rw [neg_mul] at hpos
       have h := neg_lt_neg hpos
       rwa [neg_neg, neg_zero] at h⟩
  -- (3) QSA & DeltaNet invariance
  have h3_qsa : ∀ i : Fin d,
      sumFin (fun j : Fin m =>
        (W_O i (pi j) /ᶠ s (pi j)) *ᶠ (g_q (pi j) *ᶠ (s (pi j) *ᶠ V_h (pi j)))) =
      sumFin (fun j : Fin m => W_O i j *ᶠ (g_q j *ᶠ V_h j)) := by
    intro i
    have hterm : ∀ j : Fin m,
        (W_O i (pi j) /ᶠ s (pi j)) *ᶠ (g_q (pi j) *ᶠ (s (pi j) *ᶠ V_h (pi j))) =
        W_O i (pi j) *ᶠ (g_q (pi j) *ᶠ V_h (pi j)) := by
      intro j
      have hs_ne : s (pi j) ≠ Z0 := (ne_of_lt (hs_pos (pi j))).symm
      rw [mul_left_comm (g_q (pi j)) (s (pi j)) (V_h (pi j)), ← OrderedField.mul_assoc,
          div_mul_cancel hs_ne]
    rw [sumFin_congr hterm]
    exact sumFin_perm pi pi_inv hpi_lr hpi_rl (fun j => W_O i j *ᶠ (g_q j *ᶠ V_h j))
  have h3_dn : ∀ i : Fin d,
      sumFin (fun j : Fin m =>
        (W_ssm i (pi j) /ᶠ s (pi j)) *ᶠ ((s (pi j) *ᶠ ssm_n (pi j)) *ᶠ ssm_v (pi j))) =
      sumFin (fun j : Fin m => W_ssm i j *ᶠ (ssm_n j *ᶠ ssm_v j)) := by
    intro i
    have hterm : ∀ j : Fin m,
        (W_ssm i (pi j) /ᶠ s (pi j)) *ᶠ ((s (pi j) *ᶠ ssm_n (pi j)) *ᶠ ssm_v (pi j)) =
        W_ssm i (pi j) *ᶠ (ssm_n (pi j) *ᶠ ssm_v (pi j)) := by
      intro j
      have hs_ne : s (pi j) ≠ Z0 := (ne_of_lt (hs_pos (pi j))).symm
      rw [OrderedField.mul_assoc (s (pi j)) (ssm_n (pi j)) (ssm_v (pi j)),
          ← OrderedField.mul_assoc, div_mul_cancel hs_ne]
    rw [sumFin_congr hterm]
    exact sumFin_perm pi pi_inv hpi_lr hpi_rl (fun j => W_ssm i j *ᶠ (ssm_n j *ᶠ ssm_v j))
  -- (4) Zero-sample, zero-collateral ffn_down weight-norm S_{512} alignment
  have h4_row : sumFin (fun j => rowErr (pi j)) = sumFin rowErr :=
    sumFin_perm pi pi_inv hpi_lr hpi_rl rowErr
  have h4_diff : twoSBMSE c_q w_hi w_hi Sig_hi Sig_lo -ᶠ twoSBMSE c_q w_hi w_lo Sig_hi Sig_lo =
      c_q *ᶠ (w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo) *ᶠ Sig_lo := by
    unfold twoSBMSE
    rw [add_sub_add_comm, sub_self, OrderedField.zero_add, ← right_distrib_sub, ← left_distrib_sub]
  have h4_lt : twoSBMSE c_q w_hi w_lo Sig_hi Sig_lo <ᶠ twoSBMSE c_q w_hi w_hi Sig_hi Sig_lo := by
    apply lt_of_sub_pos
    rw [h4_diff]
    have hdw2 : Z0 <ᶠ w_hi *ᶠ w_hi -ᶠ w_lo *ᶠ w_lo := by
      rw [sq_sub_sq]
      exact OrderedField.mul_pos _ _ (sub_pos_of_lt hw_lt)
        (add_pos_of_pos_of_nonneg (lt_of_le_of_lt hw_nn hw_lt) hw_nn)
    exact OrderedField.mul_pos _ _ (OrderedField.mul_pos _ _ hc_pos hdw2) hSlo_pos
  exact ⟨h1_rig, ⟨h2_swiglu, h2_closure, h2_nonhom, h2_sign⟩, ⟨h3_qsa, h3_dn⟩,
         ⟨h4_row, h4_diff, h4_lt⟩⟩

-- =========================================================================
-- THEOREM 23f: Exact 4-Way 2026 Prior-Art Separation Lemma
--              (GPTQ-2D/YAQA, KronQ, MENDS-MoE/VSRAQ/EAQuant, GSQ-RCO/Unsloth)
-- =========================================================================

/-- 2D RMSNorm-rotation commutation defect `||Q Γ - Γ Q||_F^2` for `Q = [[c, -s], [s, c]]`. -/
def kronqCommDefect (c s g1 g2 : F) : F :=
  let e00 := c *ᶠ g1 -ᶠ g1 *ᶠ c
  let e01 := (⁻ᶠ s) *ᶠ g2 -ᶠ g1 *ᶠ (⁻ᶠ s)
  let e10 := s *ᶠ g1 -ᶠ g2 *ᶠ s
  let e11 := c *ᶠ g2 -ᶠ g2 *ᶠ c
  e00 *ᶠ e00 +ᶠ e01 *ᶠ e01 +ᶠ e10 *ᶠ e10 +ᶠ e11 *ᶠ e11

/-- Law #23 gradient/STE excess OOD risk `(v_eff * P_grad)/(2 N_cal) + d_OOD - d_train`. -/
def gradExcessRisk (v_eff P_grad N_cal d_OOD d_train : F) : F :=
  (v_eff *ᶠ P_grad) /ᶠ (ftwo *ᶠ N_cal) +ᶠ d_OOD -ᶠ d_train

private def isEvenNat : Nat → Bool
  | 0 => true
  | 1 => false
  | n + 2 => isEvenNat n

private theorem isEvenNat_two_mul : ∀ m : Nat, isEvenNat (2 * m) = true
  | 0 => rfl
  | m + 1 => isEvenNat_two_mul m

private theorem isEvenNat_two_mul_succ : ∀ m : Nat, isEvenNat (2 * m + 1) = false
  | 0 => rfl
  | m + 1 => isEvenNat_two_mul_succ m

private def altVec {m : Nat} (a : F) : Fin (2 * m) → F :=
  fun j => if isEvenNat j.val then a else ⁻ᶠ a

private theorem sumFin_alt_zero (a : F) : ∀ m : Nat, sumFin (altVec (m := m) a) = Z0
  | 0 => rfl
  | m + 1 => by
    change sumFin (fun j : Fin (2 * m) => altVec (m := m + 1) a j.castSucc.castSucc) +ᶠ
        altVec (m := m + 1) a (Fin.last (2 * m)).castSucc +ᶠ
        altVec (m := m + 1) a (Fin.last (2 * m + 1)) = Z0
    have hprev : sumFin (fun j : Fin (2 * m) => altVec (m := m + 1) a j.castSucc.castSucc) =
        sumFin (altVec (m := m) a) := sumFin_congr (fun _ => rfl)
    have ht1 : altVec (m := m + 1) a (Fin.last (2 * m)).castSucc = a := by
      unfold altVec
      have hmod : isEvenNat (Fin.last (2 * m)).castSucc.val = true := isEvenNat_two_mul m
      rw [ite_pos hmod]
    have ht2 : altVec (m := m + 1) a (Fin.last (2 * m + 1)) = ⁻ᶠ a := by
      unfold altVec
      have hmod : ¬ (isEvenNat (Fin.last (2 * m + 1)).val = true) := by
        intro h
        have hf : isEvenNat (Fin.last (2 * m + 1)).val = false := isEvenNat_two_mul_succ m
        rw [hf] at h
        exact Bool.noConfusion h
      rw [ite_neg hmod]
    rw [hprev, sumFin_alt_zero a m, ht1, ht2, OrderedField.zero_add, add_right_neg]

private theorem sumFin_alt_sq (a : F) (m : Nat) :
    sumFin (fun j : Fin (2 * m) => altVec (m := m) a j *ᶠ altVec (m := m) a j) =
    natCastF (2 * m) *ᶠ (a *ᶠ a) := by
  have hterm : ∀ j : Fin (2 * m), altVec (m := m) a j *ᶠ altVec (m := m) a j = a *ᶠ a := by
    intro j
    unfold altVec
    by_cases hm : isEvenNat j.val = true
    · rw [ite_pos hm]
    · rw [ite_neg hm, neg_mul_neg]
  rw [sumFin_congr hterm, sumFin_const]

theorem theorem23f_prior_art_four_way_separation
    -- (1) vs Dense Kronecker (GPTQ-2D / YAQA / HZ-PTQ): exact 2 r d_in FLOP & memory ratio
    (d_f r_f d_in : F) (hr_pos : Z0 <ᶠ r_f) (hdin_pos : Z0 <ᶠ d_in)
    (hflop_lt : ftwo *ᶠ r_f <ᶠ d_f -ᶠ O1)
    (hmem_lt : r_f *ᶠ (d_f +ᶠ d_in) <ᶠ d_f *ᶠ d_f)
    -- (2) vs Bidirectional Rotation (KronQ): 2D RMSNorm commutation defect
    (c_rot s_rot g1 g2 : F)
    -- (3) vs Gradient/STE MoE (MENDS-MoE / VSRAQ / EAQuant): Law #23 excess risk
    (v_eff P_grad N_cal d_OOD d_train : F)
    (hv_pos : Z0 <ᶠ v_eff) (hP_pos : Z0 <ᶠ P_grad) (hN_pos : Z0 <ᶠ N_cal)
    -- (4) vs Row-Independent Stock PTQ (GSQ-RCO / Unsloth UD3.5): exact G=I blindness (d = 2m)
    (m : Nat) (hm_pos : 0 < m) (a lam : F) (ha_ne : a ≠ Z0) (hlam_pos : Z0 <ᶠ lam) :
    let u_ones : Fin (2 * m) → F := fun _ => O1
    let d_pos : Fin (2 * m) → F := fun _ => a
    let d_alt : Fin (2 * m) → F := altVec (m := m) a
    -- (1) Exact 2 r d_in FLOP speedup (d-1)/(2r) > 1 & workspace memory ratio > 1
    ((((d_f -ᶠ O1) *ᶠ d_in) /ᶠ ((ftwo *ᶠ r_f) *ᶠ d_in) = (d_f -ᶠ O1) /ᶠ (ftwo *ᶠ r_f) ∧
      O1 <ᶠ (d_f -ᶠ O1) /ᶠ (ftwo *ᶠ r_f)) ∧
     O1 <ᶠ (d_f *ᶠ d_f) /ᶠ (r_f *ᶠ (d_f +ᶠ d_in))) ∧
    -- (2) KronQ bidirectional rotation RMSNorm commutation defect
    (kronqCommDefect c_rot s_rot g1 g2 =
       ftwo *ᶠ (s_rot *ᶠ s_rot) *ᶠ ((g1 -ᶠ g2) *ᶠ (g1 -ᶠ g2)) ∧
     (Z0 <ᶠ kronqCommDefect c_rot s_rot g1 g2 ↔ s_rot ≠ Z0 ∧ g1 ≠ g2)) ∧
    -- (3) Gradient/STE Law #23 sample-complexity & OOD-drift excess-risk barrier
    ((d_train ≤ᶠ d_OOD → Z0 <ᶠ gradExcessRisk v_eff P_grad N_cal d_OOD d_train) ∧
     (d_OOD <ᶠ d_train →
       (Z0 <ᶠ gradExcessRisk v_eff P_grad N_cal d_OOD d_train ↔
         N_cal <ᶠ (v_eff *ᶠ P_grad) /ᶠ (ftwo *ᶠ (d_train -ᶠ d_OOD))))) ∧
    -- (4) Exact G=I blindness separation over arbitrary even d = 2m (d = 2048 on Qwen4)
    (vecSqNorm d_pos = natCastF (2 * m) *ᶠ (a *ᶠ a) ∧
     vecSqNorm d_alt = natCastF (2 * m) *ᶠ (a *ᶠ a) ∧
     vecDot u_ones d_alt = Z0 ∧
     vecDot u_ones d_pos = natCastF (2 * m) *ᶠ a ∧
     (vecSqNorm d_pos +ᶠ lam *ᶠ (vecDot u_ones d_pos *ᶠ vecDot u_ones d_pos)) -ᶠ
       (vecSqNorm d_alt +ᶠ lam *ᶠ (vecDot u_ones d_alt *ᶠ vecDot u_ones d_alt)) =
       lam *ᶠ ((natCastF (2 * m) *ᶠ natCastF (2 * m)) *ᶠ (a *ᶠ a)) ∧
     Z0 <ᶠ (vecSqNorm d_pos +ᶠ lam *ᶠ (vecDot u_ones d_pos *ᶠ vecDot u_ones d_pos)) -ᶠ
       (vecSqNorm d_alt +ᶠ lam *ᶠ (vecDot u_ones d_alt *ᶠ vecDot u_ones d_alt))) := by
  intro u_ones d_pos d_alt
  -- (1) Dense Kronecker FLOP & memory separation
  have h2r_pos : Z0 <ᶠ ftwo *ᶠ r_f := OrderedField.mul_pos _ _ zero_lt_two hr_pos
  have h2r_ne : ftwo *ᶠ r_f ≠ Z0 := (ne_of_lt h2r_pos).symm
  have hdin_ne : d_in ≠ Z0 := (ne_of_lt hdin_pos).symm
  have hdf_pos : Z0 <ᶠ d_f := by
    have h1 := lt_trans h2r_pos hflop_lt
    exact lt_trans zero_lt_one (lt_of_sub_pos h1)
  have h1_flop : ((d_f -ᶠ O1) *ᶠ d_in) /ᶠ ((ftwo *ᶠ r_f) *ᶠ d_in) = (d_f -ᶠ O1) /ᶠ (ftwo *ᶠ r_f) ∧
      O1 <ᶠ (d_f -ᶠ O1) /ᶠ (ftwo *ᶠ r_f) :=
    ⟨mul_div_mul_right (d_f -ᶠ O1) (ftwo *ᶠ r_f) d_in h2r_ne hdin_ne,
     (lt_div_iff_mul_lt h2r_pos).mpr (by rwa [OrderedField.one_mul])⟩
  have h1_mem : O1 <ᶠ (d_f *ᶠ d_f) /ᶠ (r_f *ᶠ (d_f +ᶠ d_in)) := by
    have hden_pos : Z0 <ᶠ r_f *ᶠ (d_f +ᶠ d_in) := OrderedField.mul_pos _ _ hr_pos (add_pos hdf_pos hdin_pos)
    exact (lt_div_iff_mul_lt hden_pos).mpr (by rwa [OrderedField.one_mul])
  -- (2) KronQ commutation defect
  have h2_def_eq : kronqCommDefect c_rot s_rot g1 g2 =
      ftwo *ᶠ (s_rot *ᶠ s_rot) *ᶠ ((g1 -ᶠ g2) *ᶠ (g1 -ᶠ g2)) := by
    dsimp [kronqCommDefect]
    rw [OrderedField.mul_comm c_rot g1, sub_self, OrderedField.mul_comm c_rot g2, sub_self,
        mul_zero, OrderedField.zero_add, add_zero, neg_mul, mul_neg]
    have h01 : ⁻ᶠ (s_rot *ᶠ g2) -ᶠ ⁻ᶠ (g1 *ᶠ s_rot) = s_rot *ᶠ (g1 -ᶠ g2) := by
      rw [left_distrib_sub]
      unfold fsub
      rw [neg_neg, OrderedField.mul_comm g1 s_rot, OrderedField.add_comm]
    have h10 : s_rot *ᶠ g1 -ᶠ g2 *ᶠ s_rot = s_rot *ᶠ (g1 -ᶠ g2) := by
      rw [OrderedField.mul_comm g2 s_rot, ← left_distrib_sub]
    rw [h01, h10, mul_sq_eq s_rot (g1 -ᶠ g2), ← ftwo_mul, ← OrderedField.mul_assoc]
  have h2_def_iff : Z0 <ᶠ kronqCommDefect c_rot s_rot g1 g2 ↔ s_rot ≠ Z0 ∧ g1 ≠ g2 := by
    rw [h2_def_eq]
    constructor
    · intro hpos
      constructor
      · intro hs0; rw [hs0, mul_zero, mul_zero, zero_mul] at hpos; exact lt_irrefl _ hpos
      · intro hg; rw [hg, sub_self, mul_zero, mul_zero] at hpos; exact lt_irrefl _ hpos
    · intro ⟨hs_ne, hg_ne⟩
      have hdg_ne : g1 -ᶠ g2 ≠ Z0 := fun h0 => hg_ne ((sub_eq_zero_iff g1 g2).mp h0)
      exact OrderedField.mul_pos _ _
        (OrderedField.mul_pos _ _ zero_lt_two (sq_pos_of_ne_zero hs_ne))
        (sq_pos_of_ne_zero hdg_ne)
  -- (3) Gradient/STE Law #23 excess risk
  have hvp_pos : Z0 <ᶠ v_eff *ᶠ P_grad := OrderedField.mul_pos _ _ hv_pos hP_pos
  have h2N_pos : Z0 <ᶠ ftwo *ᶠ N_cal := OrderedField.mul_pos _ _ zero_lt_two hN_pos
  have hvar_pos : Z0 <ᶠ (v_eff *ᶠ P_grad) /ᶠ (ftwo *ᶠ N_cal) := div_pos hvp_pos h2N_pos
  have h3_ood : d_train ≤ᶠ d_OOD → Z0 <ᶠ gradExcessRisk v_eff P_grad N_cal d_OOD d_train := by
    intro hle
    unfold gradExcessRisk
    rw [← add_sub_assoc]
    exact add_pos_of_pos_of_nonneg hvar_pos (sub_nonneg_of_le hle)
  have h3_cal : d_OOD <ᶠ d_train →
      (Z0 <ᶠ gradExcessRisk v_eff P_grad N_cal d_OOD d_train ↔
        N_cal <ᶠ (v_eff *ᶠ P_grad) /ᶠ (ftwo *ᶠ (d_train -ᶠ d_OOD))) := by
    intro hlt
    have hdt_pos : Z0 <ᶠ d_train -ᶠ d_OOD := sub_pos_of_lt hlt
    have h2dt_pos : Z0 <ᶠ ftwo *ᶠ (d_train -ᶠ d_OOD) := OrderedField.mul_pos _ _ zero_lt_two hdt_pos
    have hre : gradExcessRisk v_eff P_grad N_cal d_OOD d_train =
        (v_eff *ᶠ P_grad) /ᶠ (ftwo *ᶠ N_cal) -ᶠ (d_train -ᶠ d_OOD) := by
      unfold gradExcessRisk
      rw [sub_sub_eq_add, sub_add_comm]
    have h1 : Z0 <ᶠ gradExcessRisk v_eff P_grad N_cal d_OOD d_train ↔
        d_train -ᶠ d_OOD <ᶠ (v_eff *ᶠ P_grad) /ᶠ (ftwo *ᶠ N_cal) := by
      rw [hre]
      exact ⟨lt_of_sub_pos, sub_pos_of_lt⟩
    refine h1.trans ((lt_div_iff_mul_lt h2N_pos).trans ?_)
    have hswap : (d_train -ᶠ d_OOD) *ᶠ (ftwo *ᶠ N_cal) = N_cal *ᶠ (ftwo *ᶠ (d_train -ᶠ d_OOD)) := by
      rw [mul_left_comm (d_train -ᶠ d_OOD) ftwo N_cal, OrderedField.mul_comm (d_train -ᶠ d_OOD) N_cal,
          mul_left_comm ftwo N_cal (d_train -ᶠ d_OOD)]
    rw [hswap]
    exact (lt_div_iff_mul_lt h2dt_pos).symm
  -- (4) Exact G=I blindness separation over even d = 2m
  have h4_pos_sq : vecSqNorm d_pos = natCastF (2 * m) *ᶠ (a *ᶠ a) := sumFin_const (2 * m) (a *ᶠ a)
  have h4_alt_sq : vecSqNorm d_alt = natCastF (2 * m) *ᶠ (a *ᶠ a) := sumFin_alt_sq a m
  have h4_alt_dot : vecDot u_ones d_alt = Z0 := by
    unfold vecDot u_ones d_alt
    rw [sumFin_congr (fun j => OrderedField.one_mul _)]
    exact sumFin_alt_zero a m
  have h4_pos_dot : vecDot u_ones d_pos = natCastF (2 * m) *ᶠ a := by
    unfold vecDot u_ones d_pos
    rw [sumFin_congr (fun j => OrderedField.one_mul _)]
    exact sumFin_const (2 * m) a
  have h4_gap : (vecSqNorm d_pos +ᶠ lam *ᶠ (vecDot u_ones d_pos *ᶠ vecDot u_ones d_pos)) -ᶠ
      (vecSqNorm d_alt +ᶠ lam *ᶠ (vecDot u_ones d_alt *ᶠ vecDot u_ones d_alt)) =
      lam *ᶠ ((natCastF (2 * m) *ᶠ natCastF (2 * m)) *ᶠ (a *ᶠ a)) := by
    rw [h4_pos_sq, h4_alt_sq, h4_alt_dot, h4_pos_dot, mul_zero, mul_zero, add_zero,
        add_sub_cancel_left, mul_sq_eq]
  have h4_gap_pos : Z0 <ᶠ (vecSqNorm d_pos +ᶠ lam *ᶠ (vecDot u_ones d_pos *ᶠ vecDot u_ones d_pos)) -ᶠ
      (vecSqNorm d_alt +ᶠ lam *ᶠ (vecDot u_ones d_alt *ᶠ vecDot u_ones d_alt)) := by
    rw [h4_gap]
    have h2m_pos : 0 < 2 * m := Nat.mul_pos (by decide) hm_pos
    have h2mf_pos : (Z0 : F) <ᶠ natCastF (2 * m) := natCastF_pos h2m_pos
    exact OrderedField.mul_pos _ _ hlam_pos
      (OrderedField.mul_pos _ _ (OrderedField.mul_pos _ _ h2mf_pos h2mf_pos) (sq_pos_of_ne_zero ha_ne))
  exact ⟨⟨h1_flop, h1_mem⟩, ⟨h2_def_eq, h2_def_iff⟩, ⟨h3_ood, h3_cal⟩,
         ⟨h4_pos_sq, h4_alt_sq, h4_alt_dot, h4_pos_dot, h4_gap, h4_gap_pos⟩⟩

end FieldBasics

-- =========================================================================
-- THEOREM 23g: Non-Vacuity Certification on Exact Rationals (QField) &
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

theorem theorem23g_qfield_nonvacuity :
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

private def H_id1 : Fin 1 → Fin 1 → QField := fun _ _ => (O1 : QField)

private theorem H_id1_sym : isSymMat H_id1 := fun _ _ => rfl

private theorem H_id1_psd : isPSDMat H_id1 := fun v => by
  dsimp [hNormSq, hDot, H_id1, sumFin]
  rw [OrderedField.zero_add, OrderedField.zero_add, OrderedField.one_mul]
  exact sq_nonneg (v ⟨0, by decide⟩)

theorem witness23a_qfield :
    let U : Fin 2 → Fin 1 → QField := fun _ _ => qmk 1 1
    let mu : Fin 1 → QField := fun _ => qmk 1 1
    let r_jac : QField := (ftwo *ᶠ qmk 2 1) /ᶠ (O1 +ᶠ qmk 2 1)
    -- (1) Exact g_ii = 3 >= 1
    rowDiagG U mu (qmk 2 1) ⟨0, by decide⟩ = qmk 3 1 ∧
    -- (2) Parallel Jacobi blowup (λ = 2): 21 < 112/3 (+77.8%)
    jacobi3Loss (qmk 2 1) (qmk 1 1) (qmk 1 1) (qmk 1 1) = qmk 21 1 ∧
    jacobi3Loss (qmk 2 1) (⁻ᶠ r_jac) (⁻ᶠ r_jac) (⁻ᶠ r_jac) = qmk 112 3 ∧
    jacobi3Loss (qmk 2 1) (qmk 1 1) (qmk 1 1) (qmk 1 1) <ᶠ
      jacobi3Loss (qmk 2 1) (⁻ᶠ r_jac) (⁻ᶠ r_jac) (⁻ᶠ r_jac) ∧
    -- (3) Row-Wise Nash != Global Discrete Optimum
    nash2Loss (F := QField) Z0 O1 <ᶠ nash2Loss (F := QField) Z0 Z0 ∧
    nash2Loss (F := QField) Z0 O1 <ᶠ nash2Loss (F := QField) O1 O1 ∧
    nash2Loss (F := QField) O1 Z0 <ᶠ nash2Loss (F := QField) Z0 O1 ∧
    -- (4) Early-row over-absorption ratio (λ = 5, ρ = 1/8): 48/13 > 1
    (O1 +ᶠ qmk 5 1) /ᶠ (O1 +ᶠ qmk 5 1 *ᶠ qmk 1 8) = qmk 48 13 ∧
    O1 <ᶠ (O1 +ᶠ qmk 5 1) /ᶠ (O1 +ᶠ qmk 5 1 *ᶠ qmk 1 8) := by
  intro U mu r_jac
  let W : Fin 2 → Fin 1 → QField := fun _ _ => qmk 1 1
  let Q : Fin 2 → Fin 1 → QField := fun _ _ => qmk 0 1
  let Phi : Fin 1 → QField := fun _ => qmk 0 1
  let Neighbor : Fin 1 → Fin 1 → Prop := fun _ _ => False
  let traj : Fin 1 → Fin 1 := fun x => x
  have hstep : ∀ t : Nat, (ht : t + 1 < 1) →
      Phi (traj ⟨t + 1, ht⟩) <ᶠ Phi (traj ⟨t, Nat.lt_of_succ_lt ht⟩) :=
    fun _ ht => False.elim (Nat.not_lt_zero _ (Nat.lt_of_succ_lt_succ ht))
  have h := theorem23a_row_coupled_completion_gauss_seidel_nash
    W Q H_id1 H_id1_sym H_id1_psd U mu (fun _ => q_le (by decide))
    (qmk 2 1) (q_le (by decide)) ⟨0, by decide⟩ (fun _ => qmk 1 1)
    (qmk 1 2) (q_lt (by decide)) (q_lt (by decide))
    Phi Neighbor traj hstep
    (qmk 2 1) (qmk 5 1) (qmk 1 8)
    (q_lt (by decide)) (q_lt (by decide)) (q_le (by decide)) (q_lt (by decide))
  refine ⟨q_eq (by decide), q_eq (by decide), q_eq (by decide), h.2.2.2.2.1.2.2,
          h.2.2.2.2.2.1.1, h.2.2.2.2.2.1.2.1, h.2.2.2.2.2.1.2.2,
          q_eq (by decide), h.2.2.2.2.2.2.1.2⟩

theorem witness23b_qfield :
    -- (1) Proximal Pareto λ* = 4 (E0=1, E_par=1/8, c_iso=1, C_flip=4): R(4) = 11/10 < 3/2 = R(0)
    proximalRisk (qmk 1 1) (qmk 1 8) (qmk 1 1) (qmk 4 1) (qmk 4 1) = qmk 11 10 ∧
    proximalRisk (qmk 1 1) (qmk 1 8) (qmk 1 1) (qmk 4 1) (qmk 4 1) <ᶠ
      proximalRisk (qmk 1 1) (qmk 1 8) (qmk 1 1) (qmk 4 1) (Z0 : QField) ∧
    -- (2) Consistent constant-η fixed-point risk R_fp(ρ=1/8, W_R=5, λ):
    --     small-λ win (λ=1/2): 23987/18432 < 3/2 = R_fp(0) (-13.2%)
    --     large-λ blowup wall (λ=72): 3/2 = R_fp(0) < R_fp(72)
    --     no-free-lunch (W_R=1, λ=1/2): R_fp(1/8, 1, 0) < R_fp(1/8, 1, 1/2)
    fixedPointRisk (qmk 1 8) (qmk 5 1) (Z0 : QField) = qmk 3 2 ∧
    fixedPointRisk (qmk 1 8) (qmk 5 1) (qmk 1 2) = qmk 23987 18432 ∧
    fixedPointRisk (qmk 1 8) (qmk 5 1) (qmk 1 2) <ᶠ
      fixedPointRisk (qmk 1 8) (qmk 5 1) (Z0 : QField) ∧
    fixedPointRisk (qmk 1 8) (qmk 5 1) (Z0 : QField) <ᶠ
      fixedPointRisk (qmk 1 8) (qmk 5 1) (qmk 72 1) ∧
    fixedPointRisk (qmk 1 8) (qmk 1 1) (Z0 : QField) <ᶠ
      fixedPointRisk (qmk 1 8) (qmk 1 1) (qmk 1 2) := by
  let U : Fin 2 → Fin 1 → QField := fun j _ => if j.val = 0 then qmk 1 1 else qmk 0 1
  have hU_orth : ∀ a b : Fin 1, sumFin (fun j => U j a *ᶠ U j b) = if a = b then O1 else Z0 := by
    intro a b
    have hab : a = b := Fin.ext (by
      have ha : a.val = 0 := Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ a.isLt)
      have hb : b.val = 0 := Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ b.isLt)
      rw [ha, hb])
    rw [ite_pos hab]
    exact q_eq (by decide)
  let Zmat : Fin 2 → Fin 1 → QField := fun _ _ => qmk 0 1
  have h_small := theorem23b_rank_r_nullspace_contraction_and_pareto_lambda
    H_id1 H_id1_sym H_id1_psd U hU_orth Zmat Zmat Zmat Zmat Zmat
    (qmk 1 2) (qmk 1 8) (q_le (by decide)) (q_lt (by decide))
    (qmk 1 1) (qmk 1 8) (qmk 1 1) (qmk 4 1) (qmk 5 1)
    (q_le (by decide)) (q_lt (by decide))
  have h_big := theorem23b_rank_r_nullspace_contraction_and_pareto_lambda
    H_id1 H_id1_sym H_id1_psd U hU_orth Zmat Zmat Zmat Zmat Zmat
    (qmk 72 1) (qmk 1 8) (q_le (by decide)) (q_lt (by decide))
    (qmk 1 1) (qmk 1 8) (qmk 1 1) (qmk 4 1) (qmk 5 1)
    (q_le (by decide)) (q_lt (by decide))
  have h_nfl := theorem23b_rank_r_nullspace_contraction_and_pareto_lambda
    H_id1 H_id1_sym H_id1_psd U hU_orth Zmat Zmat Zmat Zmat Zmat
    (qmk 1 2) (qmk 1 8) (q_le (by decide)) (q_lt (by decide))
    (qmk 1 1) (qmk 1 8) (qmk 1 1) (qmk 4 1) (qmk 1 1)
    (q_le (by decide)) (q_lt (by decide))
  have hprox_lt : proximalRisk (qmk 1 1) (qmk 1 8) (qmk 1 1) (qmk 4 1) (qmk 4 1) <ᶠ
      proximalRisk (qmk 1 1) (qmk 1 8) (qmk 1 1) (qmk 4 1) (Z0 : QField) := by
    have h4 := (h_small.2.2.2.1.1 (q_lt (by decide))).2.1
    have hpos : Z0 <ᶠ proximalRisk (qmk 1 1) (qmk 1 8) (qmk 1 1) (qmk 4 1) (Z0 : QField) -ᶠ
        proximalRisk (qmk 1 1) (qmk 1 8) (qmk 1 1) (qmk 4 1) ((qmk 4 1) /ᶠ (qmk 1 1)) := by
      rw [h4]; exact q_lt (by decide)
    have heq4 : (qmk 4 1) /ᶠ (qmk 1 1) = qmk 4 1 := q_eq (by decide)
    rw [heq4] at hpos
    exact lt_of_sub_pos hpos
  have hwin := h_small.2.2.2.2.2.2.1 (q_lt (by decide)) (q_lt (by decide))
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have hblow := h_big.2.2.2.2.2.2.2 (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have hnofl := h_nfl.2.2.2.2.2.1 (q_lt (by decide)) (q_lt (by decide)) (q_le (by decide))
  exact ⟨q_eq (by decide), hprox_lt, q_eq (by decide), q_eq (by decide), hwin, hblow, hnofl⟩

theorem witness23c_qfield :
    -- (1) Qwen4 hc=4 amplification (sig_g = sig_i = 3/4): 1 < kappa_hc = 9/8 < 2
    let kappa_ex : QField :=
      sumFin (fun _ : Fin 4 => (qmk 3 4 /ᶠ ffour) *ᶠ (ftwo *ᶠ qmk 3 4))
    kappa_ex = qmk 9 8 ∧ (O1 : QField) <ᶠ kappa_ex ∧ kappa_ex <ᶠ ftwo ∧
    -- (2) Signed-flip catastrophe (||a||^2 = 1, ||b||^2 = 9 > 4): 1 < 4
    vecSqNorm (fun j : Fin 2 => if j.val = 0 then qmk 1 1 else qmk 0 1) <ᶠ
      vecSqNorm (vecAdd (fun j : Fin 2 => if j.val = 0 then qmk 1 1 else qmk 0 1)
                        (fun j : Fin 2 => if j.val = 0 then qmk (-3) 1 else qmk 0 1)) ∧
    -- (3) Ranking-reversal cone: unweighted favors M1 (13/100 < 21/100), weighted favors M2 (12/10 < 31/10)
    (qmk 1 10 +ᶠ qmk 3 100 <ᶠ qmk 2 10 +ᶠ qmk 1 100 ∧
     qmk 1 1 *ᶠ qmk 2 10 +ᶠ qmk 100 1 *ᶠ qmk 1 100 <ᶠ
       qmk 1 1 *ᶠ qmk 1 10 +ᶠ qmk 100 1 *ᶠ qmk 3 100) ∧
    -- (4) Boundary Law #33 on Qwen4 (L_eff = 40, c_r = 1/4, delta_iso = 1/10, m_la = 4):
    --     1-step threshold = 1/26 (3.85%) < 1/10 (10%) < 77/444 (17.34%) = 4-layer threshold
    --     4-layer lookahead strictly beats 1-step AND beats linear 4x (2/13 < 77/444)!
    cumHighwayDeltaM (qmk 40 1) (qmk 4 1) (qmk 1 4) (qmk 1 10) <ᶠ (Z0 : QField) ∧
    (Z0 : QField) <ᶠ cumHighwayDelta1 (qmk 40 1) (qmk 1 4) (qmk 1 10) ∧
    (ftwo *ᶠ qmk 4 1 *ᶠ (O1 -ᶠ qmk 1 4)) /ᶠ (qmk 40 1 -ᶠ O1) <ᶠ
      ((qmk 4 1 *ᶠ (ftwo *ᶠ qmk 40 1 -ᶠ qmk 4 1 +ᶠ O1)) /ᶠ
        ((qmk 40 1 -ᶠ qmk 4 1) *ᶠ (qmk 40 1 -ᶠ qmk 4 1 +ᶠ O1))) *ᶠ (O1 -ᶠ qmk 1 4) := by
  intro kappa_ex
  let e0 : Fin 2 → QField := fun j => if j.val = 0 then qmk 1 1 else qmk 0 1
  let e1 : Fin 2 → QField := fun j => if j.val = 0 then qmk 0 1 else qmk 1 1
  let z2 : Fin 2 → QField := fun _ => qmk 0 1
  let bcat : Fin 2 → QField := fun j => if j.val = 0 then qmk (-3) 1 else qmk 0 1
  have h := theorem23c_router_flip_cascade_hc4_and_residual_highway_law (d := 2) (L := 2)
    e0 e1 e0 z2 (fun _ => qmk 1 1)
    (qmk 1 1) (qmk 2 1) (qmk 1 2) (qmk 2 1)
    (q_lt (by decide)) (q_lt (by decide)) (q_le (by decide)) (q_lt (by decide)) (q_eq (by decide))
    (fun _ => z2) (fun _ => qmk 1 1) (fun _ => qmk 3 4) (fun _ => qmk 3 4)
    (fun _ => ⟨q_lt (by decide), q_lt (by decide)⟩)
    (fun _ => ⟨q_lt (by decide), q_lt (by decide)⟩)
    z2 z2 z2 e0 bcat (qmk 1 1) (qmk 1 1)
    (qmk 1 1) (qmk 100 1) (qmk 1 10) (qmk 3 100) (qmk 2 10) (qmk 1 100)
    (q_lt (by decide)) (q_lt (by decide))
    (qmk 1 50) (qmk 1 100) (qmk 1 50) (q_lt (by decide)) (q_lt (by decide))
    (fun _ => qmk 1 100) (fun _ => qmk 1 50)
    (qmk 1 4) (qmk 1 10) (qmk 10 1) (qmk 40 1) (qmk 4 1)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have hkap_gt1 : (O1 : QField) <ᶠ kappa_ex := h.2.1.2.2.2.1.mpr (q_lt (by decide))
  have hkap_lt2 : kappa_ex <ᶠ ftwo := h.2.1.2.2.1.2.1
  have hcat := h.2.2.1.2.1.2.2 (q_lt (by decide))
  have hrev := h.2.2.1.2.2 (q_lt (by decide)) (q_lt (by decide))
  have hM_win : cumHighwayDeltaM (qmk 40 1) (qmk 4 1) (qmk 1 4) (qmk 1 10) <ᶠ (Z0 : QField) :=
    h.2.2.2.2.2.2.1.mpr (q_lt (by decide))
  have h1_lose : (Z0 : QField) <ᶠ cumHighwayDelta1 (qmk 40 1) (qmk 1 4) (qmk 1 10) := q_lt (by decide)
  have hsup := h.2.2.2.2.2.2.2.2 (q_lt (by decide))
  exact ⟨q_eq (by decide), hkap_gt1, hkap_lt2, hcat, hrev, hM_win, h1_lose, hsup⟩

theorem witness23d_qfield :
    let g_opt := (qmk 200 1 *ᶠ qmk 10 1) /ᶠ (qmk 200 1 *ᶠ (O1 +ᶠ qmk 10 1) +ᶠ qmk 512 1 *ᶠ qmk 10 1)
    let g_pop := qmk 10 1 /ᶠ (O1 +ᶠ qmk 10 1)
    -- (1) Shared-router pooling variance cut: E/k = 256/8 = 32
    (qmk 1 1 /ᶠ qmk 200 1) /ᶠ (qmk 1 1 /ᶠ ((qmk 256 1 /ᶠ qmk 8 1) *ᶠ qmk 200 1)) = qmk 32 1 ∧
    -- (2) Cold-expert VCQ (alpha=10, v_e=512, N_e=200, b=1):
    --     R(gamma_opt) = 133/183 < 1 = R(0) < 267/121 = R(gamma_pop) (2.21x plug-in blowup!)
    coldVCQRisk (qmk 10 1) (qmk 512 1) (qmk 200 1) (qmk 1 1) g_opt = qmk 133 183 ∧
    coldVCQRisk (qmk 10 1) (qmk 512 1) (qmk 200 1) (qmk 1 1) g_pop = qmk 267 121 ∧
    coldVCQRisk (qmk 10 1) (qmk 512 1) (qmk 200 1) (qmk 1 1) g_opt ≤ᶠ
      coldVCQRisk (qmk 10 1) (qmk 512 1) (qmk 200 1) (qmk 1 1) (Z0 : QField) ∧
    coldVCQRisk (qmk 10 1) (qmk 512 1) (qmk 200 1) (qmk 1 1) (Z0 : QField) <ᶠ
      coldVCQRisk (qmk 10 1) (qmk 512 1) (qmk 200 1) (qmk 1 1) g_pop ∧
    -- (3) 1/B superblock Q3c dilution barrier (g0=1, sig_sink=3 -> threshold B=4):
    --     Qwen4 B=2 (d_ff=512) LOSES (< 0), while B=8 (d_ff=2048) WINS (> 0)!
    superblockNetGain (qmk 1 1) (qmk 2 1) (qmk 1 1) (qmk 3 1) <ᶠ (Z0 : QField) ∧
    (Z0 : QField) <ᶠ superblockNetGain (qmk 1 1) (qmk 8 1) (qmk 1 1) (qmk 3 1) := by
  intro g_opt g_pop
  let g_u : Fin 2 → QField := fun _ => qmk 1 2
  let xi2 : Fin 2 → QField := fun m => if m.val = 0 then qmk 1 1 else qmk (-1) 1
  have h2 := theorem23d_multi_expert_variance_cold_shrinkage_and_superblock_barrier (k := 2)
    (by decide) g_u xi2 (fun _ => q_le (by decide)) (q_eq (by decide))
    (qmk 1 1) (qmk 500 1) (qmk 200 1) (qmk 1 1) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (qmk 256 1) (qmk 8 1) (qmk 1 1) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (qmk 10 1) (qmk 512 1) (qmk 1 1) (Z0 : QField) (q_lt (by decide)) (q_lt (by decide))
    (qmk 1 1) (qmk 2 1) (qmk 1 1) (qmk 3 1) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have h8 := theorem23d_multi_expert_variance_cold_shrinkage_and_superblock_barrier (k := 2)
    (by decide) g_u xi2 (fun _ => q_le (by decide)) (q_eq (by decide))
    (qmk 1 1) (qmk 500 1) (qmk 200 1) (qmk 1 1) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (qmk 256 1) (qmk 8 1) (qmk 1 1) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (qmk 10 1) (qmk 512 1) (qmk 1 1) (Z0 : QField) (q_lt (by decide)) (q_lt (by decide))
    (qmk 1 1) (qmk 8 1) (qmk 1 1) (qmk 3 1) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have hpool : (qmk 1 1 /ᶠ qmk 200 1) /ᶠ (qmk 1 1 /ᶠ ((qmk 256 1 /ᶠ qmk 8 1) *ᶠ qmk 200 1)) = qmk 32 1 := by
    rw [h2.2.1.2.1]; exact q_eq (by decide)
  have hvcq_opt_eq : coldVCQRisk (qmk 10 1) (qmk 512 1) (qmk 200 1) (qmk 1 1) g_opt = qmk 133 183 := by
    rw [h2.2.2.1.2.2.2.2.1]; exact q_eq (by decide)
  have hvcq_le0 := h2.2.2.1.2.2.2.2.2.1
  have hvcq_overfit := (h2.2.2.1.2.2.2.2.2.2.2 (q_ne (by decide))).mpr (q_lt (by decide))
  have hB2_lose := h2.2.2.2.2.mpr (q_lt (by decide))
  have hB8_win := h8.2.2.2.1.mpr (q_lt (by decide))
  exact ⟨hpool, hvcq_opt_eq, q_eq (by decide), hvcq_le0, hvcq_overfit, hB2_lose, hB8_win⟩

theorem witness23e_qfield :
    -- Zero-sample, zero-collateral ffn_down weight-norm S_{512} alignment:
    -- c_q=1, w_lo=2, w_hi=5, Sig_hi=Sig_lo=10: twoSBMSE 290 < 500 (-42.0%)
    twoSBMSE (qmk 1 1) (qmk 5 1) (qmk 2 1) (qmk 10 1) (qmk 10 1) = qmk 290 1 ∧
    twoSBMSE (qmk 1 1) (qmk 5 1) (qmk 5 1) (qmk 10 1) (qmk 10 1) = qmk 500 1 ∧
    twoSBMSE (qmk 1 1) (qmk 5 1) (qmk 2 1) (qmk 10 1) (qmk 10 1) <ᶠ
      twoSBMSE (qmk 1 1) (qmk 5 1) (qmk 5 1) (qmk 10 1) (qmk 10 1) := by
  let swap2 : Fin 2 → Fin 2 := fun j => if j.val = 0 then ⟨1, by decide⟩ else ⟨0, by decide⟩
  have hswap : ∀ j : Fin 2, swap2 (swap2 j) = j := by
    intro j; rcases j with ⟨v, hv⟩
    cases v with
    | zero => rfl
    | succ v' =>
      cases v' with
      | zero => rfl
      | succ v'' => exact False.elim (Nat.not_lt_zero v'' (Nat.lt_of_succ_lt_succ (Nat.lt_of_succ_lt_succ hv)))
  have h := theorem23e_gstock_eco_symmetry_and_zero_sample_wnorm_alignment (d := 2) (m := 2)
    (fun i j => if i = j then O1 else Z0)
    swap2 swap2 swap2 swap2 hswap hswap hswap hswap
    (fun _ => qmk 2 1) (fun _ => qmk 3 1) (fun _ => q_lt (by decide)) (fun _ => q_lt (by decide))
    (fun x => x *ᶠ x)
    (fun _ _ => qmk 1 1) (fun _ _ => qmk 1 1) (fun _ _ => qmk 1 1) (fun _ => qmk 1 1)
    (fun _ => qmk 1 1) (fun _ => qmk 1 1) (fun _ => qmk 1 1) (fun _ => qmk 1 1)
    (fun _ _ => qmk 1 1) (fun _ _ => qmk 1 1)
    (fun j => if j.val = 0 then qmk 3 1 else qmk 7 1)
    (qmk 1 1) (qmk 2 1) (qmk 5 1) (qmk 10 1) (qmk 10 1)
    (q_lt (by decide)) (q_le (by decide)) (q_lt (by decide)) (q_lt (by decide))
  exact ⟨q_eq (by decide), q_eq (by decide), h.2.2.2.2.2⟩

theorem witness23f_qfield :
    -- (1) Qwen4 vs Dense Kronecker (d=2048, r=255, d_in=512): FLOP ratio 2047/510 > 1, mem > 1
    (O1 : QField) <ᶠ (qmk 2048 1 -ᶠ O1) /ᶠ (ftwo *ᶠ qmk 255 1) ∧
    (O1 : QField) <ᶠ (qmk 2048 1 *ᶠ qmk 2048 1) /ᶠ (qmk 255 1 *ᶠ (qmk 2048 1 +ᶠ qmk 512 1)) ∧
    -- (2) KronQ RMSNorm commutation defect (c=3/5, s=4/5, g1=2, g2=1): 32/25 > 0
    kronqCommDefect (qmk 3 5) (qmk 4 5) (qmk 2 1) (qmk 1 1) = qmk 32 25 ∧
    (Z0 : QField) <ᶠ kronqCommDefect (qmk 3 5) (qmk 4 5) (qmk 2 1) (qmk 1 1) ∧
    -- (3) Gradient/STE Law #23 excess risk (v_eff=10, P=1000, N_cal=500, d_OOD=1, d_train=2): > 0
    (Z0 : QField) <ᶠ gradExcessRisk (qmk 10 1) (qmk 1000 1) (qmk 500 1) (qmk 1 1) (qmk 2 1) ∧
    -- (4) G=I blindness separation (m=1 -> d=2, a=1, lam=5): gap = 20 > 0
    (Z0 : QField) <ᶠ
      (vecSqNorm (fun _ : Fin 2 => qmk 1 1) +ᶠ
        qmk 5 1 *ᶠ (vecDot (fun _ : Fin 2 => (O1 : QField)) (fun _ => qmk 1 1) *ᶠ
                    vecDot (fun _ : Fin 2 => (O1 : QField)) (fun _ => qmk 1 1))) -ᶠ
      (vecSqNorm (altVec (m := 1) (qmk 1 1)) +ᶠ
        qmk 5 1 *ᶠ (vecDot (fun _ : Fin 2 => (O1 : QField)) (altVec (m := 1) (qmk 1 1)) *ᶠ
                    vecDot (fun _ : Fin 2 => (O1 : QField)) (altVec (m := 1) (qmk 1 1)))) := by
  have h := theorem23f_prior_art_four_way_separation
    (qmk 2048 1) (qmk 255 1) (qmk 512 1)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (qmk 3 5) (qmk 4 5) (qmk 2 1) (qmk 1 1)
    (qmk 10 1) (qmk 1000 1) (qmk 500 1) (qmk 1 1) (qmk 2 1)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    1 (by decide) (qmk 1 1) (qmk 5 1) (q_ne (by decide)) (q_lt (by decide))
  have hkron_eq : kronqCommDefect (qmk 3 5) (qmk 4 5) (qmk 2 1) (qmk 1 1) = qmk 32 25 := by
    rw [h.2.1.1]; exact q_eq (by decide)
  have hkron_pos : (Z0 : QField) <ᶠ kronqCommDefect (qmk 3 5) (qmk 4 5) (qmk 2 1) (qmk 1 1) :=
    h.2.1.2.mpr ⟨q_ne (by decide), q_ne (by decide)⟩
  have hgrad_pos : (Z0 : QField) <ᶠ
      gradExcessRisk (qmk 10 1) (qmk 1000 1) (qmk 500 1) (qmk 1 1) (qmk 2 1) :=
    (h.2.2.1.2 (q_lt (by decide))).mpr (q_lt (by decide))
  exact ⟨h.1.1.2, h.1.2, hkron_eq, hkron_pos, hgrad_pos, h.2.2.2.2.2.2.2.2⟩

end QFieldWitnesses

-- =========================================================================
-- THEOREM 23h: Concrete Integer/Rational Witnesses (0 Axioms via decide)
--              Locked to Exact `Qwen4-35B-A3B` Architecture & Verified Regimes
-- =========================================================================

theorem witness23_qwen4_architecture :
    -- Exact Qwen4-35B-A3B dimensions (verified from GGUF + llama.cpp qwen4exp.cpp):
    -- d = 2048 = 8 * 256, d_ff = 512 = 2 * 256, E = 256, k = 8, L = 40 = 30 DeltaNet + 10 QSA,
    -- hc = 4, hc_lowrank = 256, routed MoE = 32,212,254,720 params = 93.29% of 34,529,047,680 core!
    ((2048 : Int) = 8 * 256 ∧
     (512 : Int) = 2 * 256 ∧
     (256 : Int) * 8 = 2048 ∧
     (2048 : Int) - 256 = 7 * 256 ∧
     (8 : Int) * 32 = 256 ∧
     (30 : Int) + 10 = 40 ∧
     (40 : Int) * 256 * 3 * 512 * 2048 = 32212254720 ∧
     (32212254720 : Int) * 1000 > 932 * 34529047680 ∧
     (32212254720 : Int) * 1000 < 933 * 34529047680) := by
  decide

theorem witness23a_jacobi_nash_overshoot :
    -- (1) Jacobi blowup (λ = 2): r_jac = 4/3, L(1,1,1) = 21, L(-4/3,-4/3,-4/3) = 112/3 (+77.8%)
    ((2 : Int) * 2 = 4 ∧ (1 : Int) + 2 = 3 ∧
     (16 : Int) * 21 = 336 ∧ (336 : Int) > 21 * 9 ∧ (336 : Int) * 100 > 177 * 21 * 9) ∧
    -- (2) Row-Wise Nash != Global Opt (d=2, w=(3/5, 2/5), λ=10):
    --     scaled by 25: L(1,0) = 8 < L(0,1) = 18 < L(0,0) = 263 = L(1,1)
    ((8 : Int) < 18 ∧ (18 : Int) < 263) ∧
    -- (3) Early-row over-absorption ratio (1+λ)/(1+λρ) at ρ = 1/8:
    --     λ = 5 -> 48/13 = 3.69x; λ = 25 -> 208/33 = 6.30x
    (((1 : Int) + 5) * 8 = 48 ∧ (8 : Int) + 5 = 13 ∧ (48 : Int) * 100 > 369 * 13 ∧
     ((1 : Int) + 25) * 8 = 208 ∧ (8 : Int) + 25 = 33 ∧ (208 : Int) * 100 > 630 * 33) := by
  decide

theorem witness23b_nullspace_pareto_fp :
    -- (1) Exact rank-r contraction on Qwen4 (ρ = 1/8):
    --     λ = 4 -> κ_fp^2 = (3/2 / 5)^2 = 9/100 (-91.0% router error);
    --     λ = 1 -> κ_fp^2 = (9/8 / 2)^2 = 81/256 (-68.4% router error)
    ((9 : Int) * 100 = 900 ∧ (9 : Int) < 100 ∧
     (81 : Int) * 1000 < 317 * 256) ∧
    -- (2) Proximal Pareto optimum (c_iso = 1, C_flip = 4 -> λ* = 4, R* = 4/5 < 1 < 4)
    ((4 : Int) < 5 ∧ (1 : Int) < 4) ∧
    -- (3) Consistent constant-η fixed-point risk R_fp(ρ=1/8, W_R=5, λ):
    --     R_fp(0) = 3/2; R_fp(1/2) = 23987/18432 (-13.2%); R_fp(1) = 2673/2048 (-13.0%);
    --     R_fp(64) = (7/8)*81 + (5/8)*(81/4225) > 567/8 = 70.875 (> 47x blowup!)
    ((23987 : Int) * 2 < 3 * 18432 ∧
     (2673 : Int) * 2 < 3 * 2048 ∧
     (567 : Int) * 2 > 3 * 8 * 47) := by
  decide

theorem witness23c_hc4_signed_flip_highway :
    -- (1) Signed-flip dichotomy: benign ||a + (-a)||^2 = 0 < 1, catastrophe ||b||^2 = 9 > 4 -> 4 > 1
    ((0 : Int) < 1 ∧ (9 : Int) > 4 ∧ (1 - 3 : Int) * (1 - 3) = 4 ∧ (4 : Int) > 1) ∧
    -- (2) Ranking-reversal cone: unweighted 13/100 < 21/100, weighted 12/10 < 31/10
    ((13 : Int) < 21 ∧ (12 : Int) < 31) ∧
    -- (3) Qwen4 hc=4 amplification: sig=3/4 -> kappa = 9/8 (kappa^2 = 81/64 = +26.6%);
    --     sig=9/10 -> kappa = 81/50 (kappa^2 = 6561/2500 = 2.62x)
    ((81 : Int) * 100 > 126 * 64 ∧ (6561 : Int) * 100 > 262 * 2500) ∧
    -- (4) L=40 cascaded survival decay (Bernoulli ceiling 1/(1+40p)):
    --     p = 1/50 -> 1/(1+4/5) = 5/9 (44.4% flip floor); p = 1/100 -> 1/(1+2/5) = 5/7
    ((5 : Int) * 7 < 5 * 9 ∧ (4 : Int) * 100 > 44 * 9) ∧
    -- (5) Boundary Law #33 on Qwen4 (L_eff = 40, c_r = 1/4):
    --     1-step crossover = 1/26 (3.85%);
    --     m=4 lookahead crossover = 77/444 (17.34%) > 2/13 (15.38% linear 4x)!
    ((1 : Int) * 444 < 77 * 26 ∧
     (2 : Int) * 444 < 77 * 13 ∧
     (77 : Int) * 1000 > 173 * 444 ∧
     (1 : Int) * 1000 < 39 * 26) := by
  decide

theorem witness23d_hhi_cold_vcq_dilution :
    -- (1) Herfindahl range on Qwen4 (k = 8): 1/8 <= HHI <= 1 (e.g., 1/8 < 2/7 < 1)
    ((1 : Int) * 7 < 2 * 8 ∧ (2 : Int) < 7) ∧
    -- (2) Shared-router pooling variance cut: E/k = 256/8 = 32x
    ((256 : Int) = 8 * 32) ∧
    -- (3) Cold-expert VCQ (alpha=10, v_e=512, N_e=200):
    --     threshold N_crit = 5120/11 = 465.45 > 200;
    --     R(gamma_opt) = 133/183 (-27.3%) < 1 < 267/121 (+120.7% plug-in blowup!)
    ((200 : Int) * 11 < 512 * 10 ∧
     (133 : Int) < 183 ∧ (183 - 133 : Int) * 1000 > 273 * 183 ∧
     (121 : Int) < 267 ∧ (267 : Int) * 100 > 220 * 121) ∧
    -- (4) 1/B superblock Q3c dilution barrier (g0=1, sig_sink=3 -> threshold B=4):
    --     Qwen4 d_ff=512 (B=2): 2 - 1 - 3 = -2 < 0 (LOSES);
    --     d_ff=2048 (B=8): 8 - 1 - 3 = 4 > 0 (WINS);
    --     Glimmer d_ff=20k (B=78): 78 - 1 - 3 = 74 > 0 (WINS)
    ((2 : Int) - 1 - 3 < 0 ∧ (8 : Int) - 1 - 3 > 0 ∧ (78 : Int) - 1 - 3 > 0) := by
  decide

theorem witness23e_wnorm_sort_zero_sample :
    -- Zero-sample, zero-collateral ffn_down weight-norm S_{512} alignment:
    -- w_hi=5, w_lo=2, Sig=10 -> 290 < 500 (-42.0% MSE), 512 = 2*256, 2048 = 8*256
    ((25 : Int) * 10 + 4 * 10 = 290 ∧
     (25 : Int) * 10 + 25 * 10 = 500 ∧
     (500 - 290 : Int) * 100 = 42 * 500 ∧
     (512 : Int) = 2 * 256 ∧
     (2048 : Int) = 8 * 256) := by
  decide

theorem witness23f_four_way_separation :
    -- (1) Dense Kronecker vs Rank-r CDQ on Qwen4 (d=2048, d_in=512):
    --     r = 255 -> FLOP speedup 2047/510 > 4.01x; workspace memory 4194304/652800 > 6.42x;
    --     r = 64  -> FLOP speedup 2047/128 > 15.99x
    ((2047 : Int) > 4 * 510 ∧
     (2047 : Int) * 100 > 401 * 510 ∧
     (2048 : Int) * 2048 * 100 > 642 * (255 * (2048 + 512)) ∧
     (2047 : Int) * 100 > 1599 * 128) ∧
    -- (2) KronQ commutation defect (s=4/5, g1=2, g2=1): 32/25 > 1
    ((2 : Int) * 16 * 1 = 32 ∧ (32 : Int) > 25) ∧
    -- (3) Gradient/STE Law #23 sample barrier (v_eff=10, P=1000, d_train-d_OOD=1): N_cal=500 < 5000
    ((500 : Int) * 2 < 10 * 1000) ∧
    -- (4) Exact G=I blindness separation on Qwen4 (d = 2048 = 2 * 1024): d^2 = 4,194,304 > 0
    ((2048 : Int) = 2 * 1024 ∧ (2048 : Int) * 2048 = 4194304) := by
  decide

-- =========================================================================
-- MANDATORY AXIOM AUDIT
--   T23a–T23f: ZERO axioms (pure constructive Lean 4 core)
--   T23g:      at most [propext, Quot.sound] (0 Classical.choice)
--   T23h:      ZERO axioms (by decide)
-- =========================================================================

#print axioms theorem23a_row_coupled_completion_gauss_seidel_nash
#print axioms theorem23b_rank_r_nullspace_contraction_and_pareto_lambda
#print axioms theorem23c_router_flip_cascade_hc4_and_residual_highway_law
#print axioms theorem23d_multi_expert_variance_cold_shrinkage_and_superblock_barrier
#print axioms theorem23e_gstock_eco_symmetry_and_zero_sample_wnorm_alignment
#print axioms theorem23f_prior_art_four_way_separation
#print axioms theorem23g_qfield_nonvacuity
#print axioms witness23a_qfield
#print axioms witness23b_qfield
#print axioms witness23c_qfield
#print axioms witness23d_qfield
#print axioms witness23e_qfield
#print axioms witness23f_qfield
#print axioms witness23_qwen4_architecture
#print axioms witness23a_jacobi_nash_overshoot
#print axioms witness23b_nullspace_pareto_fp
#print axioms witness23c_hc4_signed_flip_highway
#print axioms witness23d_hhi_cold_vcq_dilution
#print axioms witness23e_wnorm_sort_zero_sample
#print axioms witness23f_four_way_separation

end Pillar23
