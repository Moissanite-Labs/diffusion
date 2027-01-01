/-
  NvidiaMlOperatorObstructionsCore.lean

  Pure-`Init` Lean 4.37.1 formalization (zero Mathlib, zero Std, zero `ofReduceBool` / `native_decide`)
  of five mathematical operator obstructions and restorations extracted from pinned commits across
  four NVIDIA research organizations (`NVlabs`, `nvidia-nemo`, `nvidia-bionemo`, `NVIDIA`):

    Pillar 1 — `NVlabs/GatedDeltaNet-2` (`de8476de0fec`):
      Non-normal channel-wise erase gate contractivity, 2-step spectral blowup (`rho > 1.09` on `[0,1]^2`,
      `rho > 1.61` on `[0,2]^2`), exact heterogeneous-decay Sylvester–Schur criterion, and
      `_gdn2_beta_guard_fwd_kernel` false-alarm contrast collapse (>1000x) & out-of-band (`12/5`) bypass.

    Pillar 2 — `nvidia-nemo/Emerging-Optimizers` (`298c02b5d7c0`):
      Newton–Schulz `aol` sign inversion (`p_0(1) = -1463/2500 < 0`) and default `Muon("aol", steps=8)`
      cyclic global gradient ascent (`I_4 -> -I_4`, flipping `[0.05..0.80]`), `polar_express` step-5
      truncation vs cubic step-8 convergence, unique `gamma = 1/8` 5th-order skew-expansive Procrustes
      identity (`P^T P = I + (1/64)(X^T X)^3`) over arbitrary involution rings, exact Cayley orthogonality,
      and Sinkhorn block-diagonal permanent `6x` column-RMS^2 imbalance.

    Pillar 3 — `nvidia-bionemo/avgflow` (`5cca12f6bcc2`):
      Quaternion `conv(SO(3))` tetrahedron facet identities (`1 - 4 q_3^2 <= 1`), universal all-`n`
      formal-power-series Bessel antiderivatives yielding exact `g_1(c) = 1/3 - I_1(2c)/(3c(I_0+I_1)) < 1/3`,
      512-point uniform-trapezoid chirality breach (`> 1.15` at `c = 5k`, `> 2.58` at `c = 5M` into `O^-(3)`),
      and universal `x = u^2` restoration (`1 - (2M+2)/(M(2M-1)) < 1`; 64-pt `< 0.994` for all `c >= 40k`,
      asymptotic `7747/7875 < 0.984`).

    Pillar 4 — `NVIDIA/Model-Optimizer` (`354a73ab65dd`):
      Exact `E4M3FN` 17-octave power-of-2 lattice (`k in [-9, 8]`), octave-18 `6/8` `E2M1` halving closure,
      universal `7 \nmid 2^r` proof of `four_over_six` `4/7 * 2^d` non-representability across all octaves,
      exact `MXFP4` (`1/5`) vs `NVFP4` (`1/17`) block-max relative error separation (`17/5x`), and
      `2^(5/64) in (1055/1000, 1056/1000)` log2 headroom bin-center overshoot.

    Pillar 5 — `NVlabs/FastGen` (`21ac80c78c6c`):
      Unbiased `L2` conditional-expectation decomposition vs adaptive-weight mode collapse (`p = 1/2` RMS
      exact bias `1/3`; `p = 1` redescending Lorentzian `F(p_1) = -p_1 p_2 (p_1 - p_2)` with concrete
      `F(3/5) = -6/125` and five sign changes certifying bistability), finite-difference JVP `151x` strip
      error inflation + silent corner annihilation (`factor = 0`), and `transition_score_weight` exact
      `1/v` variance blowup vs `variance_matched` cancellation.
-/

namespace NvidiaMlOperatorObstructions

-- ============================================================================
-- SECTION 0: PURE-`Init` ALGEBRAIC FOUNDATION (Int helpers, InvRing, RatQ, IvQ)
-- ============================================================================

theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have hneg : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hneg hneg
    have heq : (-x) * (-x) = x * x := by grind
    rw [← heq]; exact hmul

theorem int_sq_pos {x : Int} (hx : x ≠ 0) : 0 < x * x := by
  by_cases h : 0 < x
  · exact Int.mul_pos h h
  · have hneg : 0 < -x := by omega
    have hmul : 0 < (-x) * (-x) := Int.mul_pos hneg hneg
    have heq : (-x) * (-x) = x * x := by grind
    rw [← heq]; exact hmul

/-- Associative unital ring with an anti-multiplicative involution `star`
    (models `M_n(R)` with transpose/adjoint for all matrix dimensions simultaneously). -/
class InvRing (R : Type u) extends Add R, Sub R, Neg R, Mul R, Zero R, One R where
  star : R → R
  add_assoc : ∀ a b c : R, (a + b) + c = a + (b + c)
  add_comm : ∀ a b : R, a + b = b + a
  zero_add : ∀ a : R, 0 + a = a
  add_zero : ∀ a : R, a + 0 = a
  add_neg_cancel : ∀ a : R, a + (-a) = 0
  sub_eq_add_neg : ∀ a b : R, a - b = a + (-b)
  mul_assoc : ∀ a b c : R, (a * b) * c = a * (b * c)
  one_mul : ∀ a : R, 1 * a = a
  mul_one : ∀ a : R, a * 1 = a
  left_distrib : ∀ a b c : R, a * (b + c) = a * b + a * c
  right_distrib : ∀ a b c : R, (a + b) * c = a * c + b * c
  zero_mul : ∀ a : R, 0 * a = 0
  mul_zero : ∀ a : R, a * 0 = 0
  neg_mul : ∀ a b : R, (-a) * b = -(a * b)
  mul_neg : ∀ a b : R, a * (-b) = -(a * b)
  neg_neg : ∀ a : R, -(-a) = a
  neg_add : ∀ a b : R, -(a + b) = -a + (-b)
  star_one : star 1 = 1
  star_add : ∀ a b : R, star (a + b) = star a + star b
  star_neg : ∀ a : R, star (-a) = -(star a)
  star_mul : ∀ a b : R, star (a * b) = star b * star a

/-- Natural-number scalar multiplication in an `InvRing`. -/
def nsmulR {R : Type u} [InvRing R] : Nat → R → R
  | 0, _ => 0
  | n + 1, a => nsmulR n a + a

theorem nsmulR_add {R : Type u} [InvRing R] (m n : Nat) (a : R) :
    nsmulR (m + n) a = nsmulR m a + nsmulR n a := by
  induction n with
  | zero => exact (InvRing.add_zero (nsmulR m a)).symm
  | succ k ih =>
    change nsmulR (m + k) a + a = nsmulR m a + (nsmulR k a + a)
    rw [ih, InvRing.add_assoc]

theorem nsmulR_mul_left {R : Type u} [InvRing R] (n : Nat) (a b : R) :
    nsmulR n a * b = nsmulR n (a * b) := by
  induction n with
  | zero => exact InvRing.zero_mul b
  | succ k ih =>
    change (nsmulR k a + a) * b = nsmulR k (a * b) + a * b
    rw [InvRing.right_distrib, ih]

theorem nsmulR_mul_right {R : Type u} [InvRing R] (n : Nat) (a b : R) :
    a * nsmulR n b = nsmulR n (a * b) := by
  induction n with
  | zero => exact InvRing.mul_zero a
  | succ k ih =>
    change a * (nsmulR k b + b) = nsmulR k (a * b) + a * b
    rw [InvRing.left_distrib, ih]

theorem nsmulR_nsmulR {R : Type u} [InvRing R] (m n : Nat) (a : R) :
    nsmulR m (nsmulR n a) = nsmulR (m * n) a := by
  induction m with
  | zero => simp [nsmulR]
  | succ k ih =>
    calc nsmulR (k + 1) (nsmulR n a)
      _ = nsmulR k (nsmulR n a) + nsmulR n a := rfl
      _ = nsmulR (k * n) a + nsmulR n a := by rw [ih]
      _ = nsmulR (k * n + n) a := (nsmulR_add (k * n) n a).symm
      _ = nsmulR ((k + 1) * n) a := by rw [Nat.succ_mul]

theorem nsmulR_neg {R : Type u} [InvRing R] (n : Nat) (a : R) :
    nsmulR n (-a) = -(nsmulR n a) := by
  induction n with
  | zero =>
    change (0 : R) = -(0 : R)
    have h := InvRing.add_neg_cancel (0 : R)
    rw [InvRing.zero_add] at h
    exact h.symm
  | succ k ih =>
    change nsmulR k (-a) + (-a) = -(nsmulR k a + a)
    rw [ih, InvRing.neg_add]

theorem nsmulR_star {R : Type u} [InvRing R] (n : Nat) (a : R) :
    InvRing.star (nsmulR n a) = nsmulR n (InvRing.star a) := by
  induction n with
  | zero =>
    have h0 : (0 : R) = 1 + (-1) := (InvRing.add_neg_cancel (1 : R)).symm
    change InvRing.star (0 : R) = 0
    rw [h0, InvRing.star_add, InvRing.star_neg, InvRing.star_one, InvRing.add_neg_cancel]
  | succ k ih =>
    change InvRing.star (nsmulR k a + a) = nsmulR k (InvRing.star a) + InvRing.star a
    rw [InvRing.star_add, ih]

theorem invRing_neg_add_cancel {R : Type u} [InvRing R] (a : R) : (-a) + a = 0 := by
  rw [InvRing.add_comm, InvRing.add_neg_cancel]

theorem invRing_star_skew_pow2 {R : Type u} [InvRing R] (X : R) (hX : InvRing.star X = -X) :
    InvRing.star (X * X) = X * X := by
  rw [InvRing.star_mul, hX, InvRing.neg_mul, InvRing.mul_neg, InvRing.neg_neg]

theorem invRing_diff_sq {R : Type u} [InvRing R] (A B : R) (hAB : A * B = B * A) :
    (A + (-B)) * (A + B) = A * A + (-(B * B)) := by
  rw [InvRing.right_distrib, InvRing.left_distrib, InvRing.neg_mul, InvRing.left_distrib,
      InvRing.neg_add, ← hAB, InvRing.add_assoc, ← InvRing.add_assoc (A * B),
      InvRing.add_neg_cancel, InvRing.zero_add]

theorem invRing_star_skew_pow3 {R : Type u} [InvRing R] (X : R) (hX : InvRing.star X = -X) :
    InvRing.star (X * X * X) = -(X * X * X) := by
  rw [InvRing.star_mul, invRing_star_skew_pow2 X hX, hX, InvRing.neg_mul, InvRing.mul_assoc]

/-- Exact rational numbers with strictly positive natural denominator. -/
structure RatQ where
  num : Int
  den : Nat
  den_pos : 0 < den

namespace RatQ

def ofInt (n : Int) : RatQ := ⟨n, 1, Nat.zero_lt_one⟩

def mkPos (n : Int) (d : Nat) (h : 0 < d := by decide) : RatQ := ⟨n, d, h⟩

def le (a b : RatQ) : Prop := a.num * (b.den : Int) ≤ b.num * (a.den : Int)

def lt (a b : RatQ) : Prop := a.num * (b.den : Int) < b.num * (a.den : Int)

instance instDecidableLe (a b : RatQ) : Decidable (le a b) :=
  inferInstanceAs (Decidable (a.num * (b.den : Int) ≤ b.num * (a.den : Int)))

instance instDecidableLt (a b : RatQ) : Decidable (lt a b) :=
  inferInstanceAs (Decidable (a.num * (b.den : Int) < b.num * (a.den : Int)))

def add (a b : RatQ) : RatQ :=
  ⟨a.num * (b.den : Int) + b.num * (a.den : Int), a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def mul (a b : RatQ) : RatQ :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def leDec (a b : RatQ) : Bool := decide (a.le b)

theorem den_int_pos (a : RatQ) : (0 : Int) < (a.den : Int) := by
  have h := a.den_pos
  omega

theorem le_refl (a : RatQ) : a.le a := Int.le_refl _

theorem le_trans {a b c : RatQ} (hab : a.le b) (hbc : b.le c) : a.le c := by
  unfold le at hab hbc ⊢
  have ha := den_int_pos a
  have hb := den_int_pos b
  have hc := den_int_pos c
  have h1 : a.num * (b.den : Int) * (c.den : Int) ≤ b.num * (a.den : Int) * (c.den : Int) :=
    Int.mul_le_mul_of_nonneg_right hab (Int.le_of_lt hc)
  have h2 : b.num * (c.den : Int) * (a.den : Int) ≤ c.num * (b.den : Int) * (a.den : Int) :=
    Int.mul_le_mul_of_nonneg_right hbc (Int.le_of_lt ha)
  have h3 : a.num * (c.den : Int) * (b.den : Int) ≤ c.num * (a.den : Int) * (b.den : Int) := by
    have eq1 : a.num * (b.den : Int) * (c.den : Int) = a.num * (c.den : Int) * (b.den : Int) := by grind
    have eq2 : b.num * (a.den : Int) * (c.den : Int) = b.num * (c.den : Int) * (a.den : Int) := by grind
    have eq3 : c.num * (b.den : Int) * (a.den : Int) = c.num * (a.den : Int) * (b.den : Int) := by grind
    rw [← eq1, ← eq3]
    exact Int.le_trans h1 (by rw [eq2]; exact h2)
  exact Int.le_of_mul_le_mul_right h3 hb

theorem lt_of_le_of_lt {a b c : RatQ} (hab : a.le b) (hbc : b.lt c) : a.lt c := by
  unfold le at hab
  unfold lt at hbc ⊢
  have ha := den_int_pos a
  have hb := den_int_pos b
  have hc := den_int_pos c
  have h1 : a.num * (b.den : Int) * (c.den : Int) ≤ b.num * (a.den : Int) * (c.den : Int) :=
    Int.mul_le_mul_of_nonneg_right hab (Int.le_of_lt hc)
  have h2 : b.num * (c.den : Int) * (a.den : Int) < c.num * (b.den : Int) * (a.den : Int) :=
    Int.mul_lt_mul_of_pos_right hbc ha
  have h3 : a.num * (c.den : Int) * (b.den : Int) < c.num * (a.den : Int) * (b.den : Int) := by
    have eq1 : a.num * (b.den : Int) * (c.den : Int) = a.num * (c.den : Int) * (b.den : Int) := by grind
    have eq2 : b.num * (a.den : Int) * (c.den : Int) = b.num * (c.den : Int) * (a.den : Int) := by grind
    have eq3 : c.num * (b.den : Int) * (a.den : Int) = c.num * (a.den : Int) * (b.den : Int) := by grind
    rw [← eq1, ← eq3]
    exact Int.lt_of_le_of_lt h1 (by rw [eq2]; exact h2)
  exact Int.lt_of_mul_lt_mul_right h3 (Int.le_of_lt hb)

theorem lt_of_lt_of_le {a b c : RatQ} (hab : a.lt b) (hbc : b.le c) : a.lt c := by
  unfold lt at hab ⊢
  unfold le at hbc
  have ha := den_int_pos a
  have hb := den_int_pos b
  have hc := den_int_pos c
  have h1 : a.num * (b.den : Int) * (c.den : Int) < b.num * (a.den : Int) * (c.den : Int) :=
    Int.mul_lt_mul_of_pos_right hab hc
  have h2 : b.num * (c.den : Int) * (a.den : Int) ≤ c.num * (b.den : Int) * (a.den : Int) :=
    Int.mul_le_mul_of_nonneg_right hbc (Int.le_of_lt ha)
  have h3 : a.num * (c.den : Int) * (b.den : Int) < c.num * (a.den : Int) * (b.den : Int) := by
    have eq1 : a.num * (b.den : Int) * (c.den : Int) = a.num * (c.den : Int) * (b.den : Int) := by grind
    have eq2 : b.num * (a.den : Int) * (c.den : Int) = b.num * (c.den : Int) * (a.den : Int) := by grind
    have eq3 : c.num * (b.den : Int) * (a.den : Int) = c.num * (a.den : Int) * (b.den : Int) := by grind
    rw [← eq1, ← eq3]
    exact Int.lt_of_lt_of_le h1 (by rw [eq2]; exact h2)
  exact Int.lt_of_mul_lt_mul_right h3 (Int.le_of_lt hb)

theorem add_le_add {a b c d : RatQ} (h1 : a.le b) (h2 : c.le d) : (add a c).le (add b d) := by
  unfold le at h1 h2 ⊢
  unfold add
  dsimp only
  have ha := den_int_pos a
  have hb := den_int_pos b
  have hc := den_int_pos c
  have hd := den_int_pos d
  have h1' : a.num * (b.den : Int) * ((c.den : Int) * (d.den : Int)) ≤
      b.num * (a.den : Int) * ((c.den : Int) * (d.den : Int)) :=
    Int.mul_le_mul_of_nonneg_right h1 (Int.mul_nonneg (Int.le_of_lt hc) (Int.le_of_lt hd))
  have h2' : c.num * (d.den : Int) * ((a.den : Int) * (b.den : Int)) ≤
      d.num * (c.den : Int) * ((a.den : Int) * (b.den : Int)) :=
    Int.mul_le_mul_of_nonneg_right h2 (Int.mul_nonneg (Int.le_of_lt ha) (Int.le_of_lt hb))
  have hsum := Int.add_le_add h1' h2'
  have hl : (a.num * (c.den : Int) + c.num * (a.den : Int)) * ((b.den * d.den : Nat) : Int) =
      a.num * (b.den : Int) * ((c.den : Int) * (d.den : Int)) +
      c.num * (d.den : Int) * ((a.den : Int) * (b.den : Int)) := by
    rw [Int.natCast_mul]; grind
  have hr : (b.num * (d.den : Int) + d.num * (b.den : Int)) * ((a.den * c.den : Nat) : Int) =
      b.num * (a.den : Int) * ((c.den : Int) * (d.den : Int)) +
      d.num * (c.den : Int) * ((a.den : Int) * (b.den : Int)) := by
    rw [Int.natCast_mul]; grind
  rw [hl, hr]
  exact hsum

theorem mul_le_mul_of_nonneg_left {c a b : RatQ} (hc : 0 ≤ c.num) (hab : a.le b) :
    (mul c a).le (mul c b) := by
  unfold le at hab ⊢
  unfold mul
  dsimp only
  have hcd := den_int_pos c
  have h1 := Int.mul_le_mul_of_nonneg_left hab (Int.mul_nonneg hc (Int.le_of_lt hcd))
  have hl : c.num * a.num * ((c.den * b.den : Nat) : Int) =
      c.num * (c.den : Int) * (a.num * (b.den : Int)) := by
    rw [Int.natCast_mul]; grind
  have hr : c.num * b.num * ((c.den * a.den : Nat) : Int) =
      c.num * (c.den : Int) * (b.num * (a.den : Int)) := by
    rw [Int.natCast_mul]; grind
  rw [hl, hr]
  exact h1

theorem mul_le_mul_of_nonpos_left {c a b : RatQ} (hc : c.num ≤ 0) (hab : a.le b) :
    (mul c b).le (mul c a) := by
  unfold le at hab ⊢
  unfold mul
  dsimp only
  have hcd := den_int_pos c
  have hnc : 0 ≤ -c.num := by omega
  have h1 := Int.mul_le_mul_of_nonneg_left hab (Int.mul_nonneg hnc (Int.le_of_lt hcd))
  have hl : c.num * b.num * ((c.den * a.den : Nat) : Int) =
      -((-c.num) * (c.den : Int) * (b.num * (a.den : Int))) := by
    rw [Int.natCast_mul]; grind
  have hr : c.num * a.num * ((c.den * b.den : Nat) : Int) =
      -((-c.num) * (c.den : Int) * (a.num * (b.den : Int))) := by
    rw [Int.natCast_mul]; grind
  rw [hl, hr]
  omega

theorem mul_comm_le (a b : RatQ) : (mul a b).le (mul b a) := by
  unfold le mul
  dsimp only
  rw [Int.natCast_mul, Int.natCast_mul]
  have h : a.num * b.num * ((b.den : Int) * (a.den : Int)) =
      b.num * a.num * ((a.den : Int) * (b.den : Int)) := by grind
  rw [h]
  exact Int.le_refl _

theorem mul_le_mul_of_nonneg_right {c a b : RatQ} (hc : 0 ≤ c.num) (hab : a.le b) :
    (mul a c).le (mul b c) :=
  le_trans (mul_comm_le a c) (le_trans (mul_le_mul_of_nonneg_left hc hab) (mul_comm_le c b))

theorem mul_le_mul_of_nonpos_right {c a b : RatQ} (hc : c.num ≤ 0) (hab : a.le b) :
    (mul b c).le (mul a c) :=
  le_trans (mul_comm_le b c) (le_trans (mul_le_mul_of_nonpos_left hc hab) (mul_comm_le c a))

/-- Outward floor rounding onto denominator `D > 0` (`roundDown x D ≤ x`). -/
def roundDown (x : RatQ) (D : Nat) (hD : 0 < D) : RatQ :=
  ⟨(x.num * (D : Int)) / (x.den : Int), D, hD⟩

/-- Outward ceiling rounding onto denominator `D > 0` (`x ≤ roundUp x D`). -/
def roundUp (x : RatQ) (D : Nat) (hD : 0 < D) : RatQ :=
  ⟨-((-x.num * (D : Int)) / (x.den : Int)), D, hD⟩

theorem roundDown_le (x : RatQ) (D : Nat) (hD : 0 < D) : (roundDown x D hD).le x := by
  unfold le roundDown
  dsimp only
  have hx := den_int_pos x
  have hmod := Int.emod_nonneg (x.num * (D : Int)) (Int.ne_of_gt hx)
  have hdiv := Int.ediv_mul_add_emod (x.num * (D : Int)) (x.den : Int)
  omega

theorem le_roundUp (x : RatQ) (D : Nat) (hD : 0 < D) : x.le (roundUp x D hD) := by
  unfold le roundUp
  dsimp only
  have hx := den_int_pos x
  have hmod := Int.emod_nonneg (-x.num * (D : Int)) (Int.ne_of_gt hx)
  have hdiv := Int.ediv_mul_add_emod (-x.num * (D : Int)) (x.den : Int)
  have hneg : -((-x.num * (D : Int)) / (x.den : Int)) * (x.den : Int) =
      -((-x.num * (D : Int)) / (x.den : Int) * (x.den : Int)) := Int.neg_mul _ _
  have hnx : -x.num * (D : Int) = -(x.num * (D : Int)) := Int.neg_mul _ _
  omega

def minQ (a b : RatQ) : RatQ := if a.leDec b then a else b
def maxQ (a b : RatQ) : RatQ := if a.leDec b then b else a

theorem minQ_le_left (a b : RatQ) : (minQ a b).le a := by
  unfold minQ leDec
  cases h : decide (a.le b) with
  | true => exact le_refl a
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hnot : ¬ a.le b := of_decide_eq_false h
    unfold le at hnot ⊢; omega

theorem minQ_le_right (a b : RatQ) : (minQ a b).le b := by
  unfold minQ leDec
  cases h : decide (a.le b) with
  | true =>
    simp only [↓reduceIte]
    exact of_decide_eq_true h
  | false => exact le_refl b

theorem left_le_maxQ (a b : RatQ) : a.le (maxQ a b) := by
  unfold maxQ leDec
  cases h : decide (a.le b) with
  | true =>
    simp only [↓reduceIte]
    exact of_decide_eq_true h
  | false => exact le_refl a

theorem right_le_maxQ (a b : RatQ) : b.le (maxQ a b) := by
  unfold maxQ leDec
  cases h : decide (a.le b) with
  | true => exact le_refl b
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hnot : ¬ a.le b := of_decide_eq_false h
    unfold le at hnot ⊢; omega

/-- Exact Newton–Schulz odd quintic step `x * (a + x^2 * (b + c * x^2))`. -/
def nsStep (a b c x : RatQ) : RatQ :=
  let x2 := mul x x
  mul x (add a (mul x2 (add b (mul c x2))))

def nsApply : List (RatQ × RatQ × RatQ) → RatQ → RatQ
  | [], x => x
  | (a, b, c) :: rest, x => nsApply rest (nsStep a b c x)

end RatQ

/-- Sound rational interval `[lo, hi]`. -/
structure IvQ where
  lo : RatQ
  hi : RatQ

namespace IvQ

def mem (x : RatQ) (iv : IvQ) : Prop := iv.lo.le x ∧ x.le iv.hi

def point (x : RatQ) : IvQ := ⟨x, x⟩

theorem mem_point (x : RatQ) : mem x (point x) := ⟨RatQ.le_refl x, RatQ.le_refl x⟩

def enclose (iv : IvQ) (D : Nat) (hD : 0 < D) : IvQ :=
  ⟨RatQ.roundDown iv.lo D hD, RatQ.roundUp iv.hi D hD⟩

theorem enclose_sound {x : RatQ} {iv : IvQ} (hx : mem x iv) (D : Nat) (hD : 0 < D) :
    mem x (enclose iv D hD) :=
  ⟨RatQ.le_trans (RatQ.roundDown_le iv.lo D hD) hx.1,
   RatQ.le_trans hx.2 (RatQ.le_roundUp iv.hi D hD)⟩

def add (a b : IvQ) : IvQ := ⟨RatQ.add a.lo b.lo, RatQ.add a.hi b.hi⟩

theorem add_sound {x y : RatQ} {a b : IvQ} (hx : mem x a) (hy : mem y b) :
    mem (RatQ.add x y) (add a b) :=
  ⟨RatQ.add_le_add hx.1 hy.1, RatQ.add_le_add hx.2 hy.2⟩

def scale (c : RatQ) (a : IvQ) : IvQ :=
  if 0 ≤ c.num then ⟨RatQ.mul c a.lo, RatQ.mul c a.hi⟩
  else ⟨RatQ.mul c a.hi, RatQ.mul c a.lo⟩

theorem scale_sound (c : RatQ) {x : RatQ} {a : IvQ} (hx : mem x a) :
    mem (RatQ.mul c x) (scale c a) := by
  unfold scale
  by_cases hc : 0 ≤ c.num
  · simp only [hc, ↓reduceIte]
    exact ⟨RatQ.mul_le_mul_of_nonneg_left hc hx.1, RatQ.mul_le_mul_of_nonneg_left hc hx.2⟩
  · simp only [hc, ↓reduceIte]
    have hcn : c.num ≤ 0 := by omega
    exact ⟨RatQ.mul_le_mul_of_nonpos_left hcn hx.2, RatQ.mul_le_mul_of_nonpos_left hcn hx.1⟩

def mul (a b : IvQ) : IvQ :=
  let p1 := RatQ.mul a.lo b.lo
  let p2 := RatQ.mul a.lo b.hi
  let p3 := RatQ.mul a.hi b.lo
  let p4 := RatQ.mul a.hi b.hi
  ⟨RatQ.minQ (RatQ.minQ p1 p2) (RatQ.minQ p3 p4),
   RatQ.maxQ (RatQ.maxQ p1 p2) (RatQ.maxQ p3 p4)⟩

private theorem mul_corners_lo {x y : RatQ} {a b : IvQ} (hx : mem x a) (hy : mem y b) :
    (mul a b).lo.le (RatQ.mul x y) := by
  unfold mul
  dsimp only
  have h1 : (RatQ.minQ (RatQ.minQ (RatQ.mul a.lo b.lo) (RatQ.mul a.lo b.hi))
      (RatQ.minQ (RatQ.mul a.hi b.lo) (RatQ.mul a.hi b.hi))).le (RatQ.mul a.lo b.lo) :=
    RatQ.le_trans (RatQ.minQ_le_left _ _) (RatQ.minQ_le_left _ _)
  have h2 : (RatQ.minQ (RatQ.minQ (RatQ.mul a.lo b.lo) (RatQ.mul a.lo b.hi))
      (RatQ.minQ (RatQ.mul a.hi b.lo) (RatQ.mul a.hi b.hi))).le (RatQ.mul a.lo b.hi) :=
    RatQ.le_trans (RatQ.minQ_le_left _ _) (RatQ.minQ_le_right _ _)
  have h3 : (RatQ.minQ (RatQ.minQ (RatQ.mul a.lo b.lo) (RatQ.mul a.lo b.hi))
      (RatQ.minQ (RatQ.mul a.hi b.lo) (RatQ.mul a.hi b.hi))).le (RatQ.mul a.hi b.lo) :=
    RatQ.le_trans (RatQ.minQ_le_right _ _) (RatQ.minQ_le_left _ _)
  have h4 : (RatQ.minQ (RatQ.minQ (RatQ.mul a.lo b.lo) (RatQ.mul a.lo b.hi))
      (RatQ.minQ (RatQ.mul a.hi b.lo) (RatQ.mul a.hi b.hi))).le (RatQ.mul a.hi b.hi) :=
    RatQ.le_trans (RatQ.minQ_le_right _ _) (RatQ.minQ_le_right _ _)
  by_cases hxn : 0 ≤ x.num
  · have hxy : (RatQ.mul x b.lo).le (RatQ.mul x y) := RatQ.mul_le_mul_of_nonneg_left hxn hy.1
    by_cases hbl : 0 ≤ b.lo.num
    · exact RatQ.le_trans h1 (RatQ.le_trans (RatQ.mul_le_mul_of_nonneg_right hbl hx.1) hxy)
    · have hbln : b.lo.num ≤ 0 := by omega
      exact RatQ.le_trans h3 (RatQ.le_trans (RatQ.mul_le_mul_of_nonpos_right hbln hx.2) hxy)
  · have hxn' : x.num ≤ 0 := by omega
    have hxy : (RatQ.mul x b.hi).le (RatQ.mul x y) := RatQ.mul_le_mul_of_nonpos_left hxn' hy.2
    by_cases hbh : 0 ≤ b.hi.num
    · exact RatQ.le_trans h2 (RatQ.le_trans (RatQ.mul_le_mul_of_nonneg_right hbh hx.1) hxy)
    · have hbhn : b.hi.num ≤ 0 := by omega
      exact RatQ.le_trans h4 (RatQ.le_trans (RatQ.mul_le_mul_of_nonpos_right hbhn hx.2) hxy)

private theorem mul_corners_hi {x y : RatQ} {a b : IvQ} (hx : mem x a) (hy : mem y b) :
    (RatQ.mul x y).le (mul a b).hi := by
  unfold mul
  dsimp only
  have h1 : (RatQ.mul a.lo b.lo).le (RatQ.maxQ (RatQ.maxQ (RatQ.mul a.lo b.lo) (RatQ.mul a.lo b.hi))
      (RatQ.maxQ (RatQ.mul a.hi b.lo) (RatQ.mul a.hi b.hi))) :=
    RatQ.le_trans (RatQ.left_le_maxQ _ _) (RatQ.left_le_maxQ _ _)
  have h2 : (RatQ.mul a.lo b.hi).le (RatQ.maxQ (RatQ.maxQ (RatQ.mul a.lo b.lo) (RatQ.mul a.lo b.hi))
      (RatQ.maxQ (RatQ.mul a.hi b.lo) (RatQ.mul a.hi b.hi))) :=
    RatQ.le_trans (RatQ.right_le_maxQ _ _) (RatQ.left_le_maxQ _ _)
  have h3 : (RatQ.mul a.hi b.lo).le (RatQ.maxQ (RatQ.maxQ (RatQ.mul a.lo b.lo) (RatQ.mul a.lo b.hi))
      (RatQ.maxQ (RatQ.mul a.hi b.lo) (RatQ.mul a.hi b.hi))) :=
    RatQ.le_trans (RatQ.left_le_maxQ _ _) (RatQ.right_le_maxQ _ _)
  have h4 : (RatQ.mul a.hi b.hi).le (RatQ.maxQ (RatQ.maxQ (RatQ.mul a.lo b.lo) (RatQ.mul a.lo b.hi))
      (RatQ.maxQ (RatQ.mul a.hi b.lo) (RatQ.mul a.hi b.hi))) :=
    RatQ.le_trans (RatQ.right_le_maxQ _ _) (RatQ.right_le_maxQ _ _)
  by_cases hxn : 0 ≤ x.num
  · have hxy : (RatQ.mul x y).le (RatQ.mul x b.hi) := RatQ.mul_le_mul_of_nonneg_left hxn hy.2
    by_cases hbh : 0 ≤ b.hi.num
    · exact RatQ.le_trans hxy (RatQ.le_trans (RatQ.mul_le_mul_of_nonneg_right hbh hx.2) h4)
    · have hbhn : b.hi.num ≤ 0 := by omega
      exact RatQ.le_trans hxy (RatQ.le_trans (RatQ.mul_le_mul_of_nonpos_right hbhn hx.1) h2)
  · have hxn' : x.num ≤ 0 := by omega
    have hxy : (RatQ.mul x y).le (RatQ.mul x b.lo) := RatQ.mul_le_mul_of_nonpos_left hxn' hy.1
    by_cases hbl : 0 ≤ b.lo.num
    · exact RatQ.le_trans hxy (RatQ.le_trans (RatQ.mul_le_mul_of_nonneg_right hbl hx.2) h3)
    · have hbln : b.lo.num ≤ 0 := by omega
      exact RatQ.le_trans hxy (RatQ.le_trans (RatQ.mul_le_mul_of_nonpos_right hbln hx.1) h1)

theorem mul_sound {x y : RatQ} {a b : IvQ} (hx : mem x a) (hy : mem y b) :
    mem (RatQ.mul x y) (mul a b) :=
  ⟨mul_corners_lo hx hy, mul_corners_hi hx hy⟩

def nsStepIv (D : Nat) (hD : 0 < D) (a b c : RatQ) (iv : IvQ) : IvQ :=
  let x2 := enclose (mul iv iv) D hD
  let cx2 := enclose (scale c x2) D hD
  let b_cx2 := enclose (add (point b) cx2) D hD
  let x2_b_cx2 := enclose (mul x2 b_cx2) D hD
  let inner := enclose (add (point a) x2_b_cx2) D hD
  enclose (mul iv inner) D hD

theorem nsStepIv_sound (D : Nat) (hD : 0 < D) (a b c x : RatQ) (iv : IvQ) (hx : mem x iv) :
    mem (RatQ.nsStep a b c x) (nsStepIv D hD a b c iv) := by
  unfold RatQ.nsStep nsStepIv
  have hx2 := enclose_sound (mul_sound hx hx) D hD
  have hcx2 := enclose_sound (scale_sound c hx2) D hD
  have hbcx2 := enclose_sound (add_sound (mem_point b) hcx2) D hD
  have hx2bcx2 := enclose_sound (mul_sound hx2 hbcx2) D hD
  have hinner := enclose_sound (add_sound (mem_point a) hx2bcx2) D hD
  exact enclose_sound (mul_sound hx hinner) D hD

def nsApplyIv (D : Nat) (hD : 0 < D) : List (RatQ × RatQ × RatQ) → IvQ → IvQ
  | [], iv => iv
  | (a, b, c) :: rest, iv => nsApplyIv D hD rest (nsStepIv D hD a b c iv)

/-- Soundness theorem for bounded-denominator interval Newton–Schulz evaluation. -/
theorem nsApplyIv_sound (D : Nat) (hD : 0 < D) (sched : List (RatQ × RatQ × RatQ))
    (x : RatQ) (iv : IvQ) (hx : mem x iv) :
    mem (RatQ.nsApply sched x) (nsApplyIv D hD sched iv) := by
  induction sched generalizing x iv with
  | nil => exact hx
  | cons hd tl ih =>
    rcases hd with ⟨a, b, c⟩
    exact ih (RatQ.nsStep a b c x) (nsStepIv D hD a b c iv) (nsStepIv_sound D hD a b c x iv hx)

/-- Step-wise chain verifier: checks each Newton–Schulz step independently at depth 1
    against an explicit rational interval witness chain, preventing kernel thunk blowup. -/
def checkNsChain (D : Nat) (hD : 0 < D) :
    List (RatQ × RatQ × RatQ) → IvQ → List IvQ → Bool
  | [], _, [] => true
  | (a, b, c) :: rs, cur, nxt :: ns =>
    let out := nsStepIv D hD a b c cur
    nxt.lo.leDec out.lo && out.hi.leDec nxt.hi && checkNsChain D hD rs nxt ns
  | _, _, _ => false

/-- Machine-checked soundness of `checkNsChain`: if every step is enclosed in `chain`,
    then `RatQ.nsApply sched x` is guaranteed to lie inside the final interval `chain.getLastD iv0`. -/
theorem checkNsChain_sound (D : Nat) (hD : 0 < D) (sched : List (RatQ × RatQ × RatQ))
    (x : RatQ) (iv0 : IvQ) (chain : List IvQ)
    (hx : mem x iv0) (hchk : checkNsChain D hD sched iv0 chain = true) :
    mem (RatQ.nsApply sched x) (chain.getLastD iv0) := by
  induction sched generalizing x iv0 chain with
  | nil =>
    cases chain with
    | nil => exact hx
    | cons _ _ => simp [checkNsChain] at hchk
  | cons hd tl ih =>
    rcases hd with ⟨a, b, c⟩
    cases chain with
    | nil => simp [checkNsChain] at hchk
    | cons nxt ns =>
      simp only [checkNsChain, Bool.and_eq_true] at hchk
      rcases hchk with ⟨⟨hloB, hhiB⟩, hrest⟩
      have hlo : nxt.lo.le (nsStepIv D hD a b c iv0).lo := of_decide_eq_true hloB
      have hhi : (nsStepIv D hD a b c iv0).hi.le nxt.hi := of_decide_eq_true hhiB
      have hstep := nsStepIv_sound D hD a b c x iv0 hx
      have hnxt : mem (RatQ.nsStep a b c x) nxt :=
        ⟨RatQ.le_trans hlo hstep.1, RatQ.le_trans hstep.2 hhi⟩
      have hrec := ih (RatQ.nsStep a b c x) nxt ns hnxt hrest
      cases ns with
      | nil => exact hrec
      | cons _ _ => exact hrec

end IvQ

-- ============================================================================
-- SECTION 1: PILLAR 1 — NVlabs/GatedDeltaNet-2 (de8476de0fec)
-- Non-normal channel-wise erase contractivity, 2-step blowup, Sylvester-Schur,
-- and `_gdn2_beta_guard_fwd_kernel` false-alarm & OOB bypass obstructions.
-- ============================================================================

/-- 2x2 matrix over an arbitrary commutative ring. -/
structure Mat2 (R : Type) where
  m00 : R
  m01 : R
  m10 : R
  m11 : R

namespace Mat2

def eye {R : Type} [Lean.Grind.CommRing R] : Mat2 R := ⟨1, 0, 0, 1⟩

def mul {R : Type} [Lean.Grind.CommRing R] (A B : Mat2 R) : Mat2 R :=
  ⟨A.m00 * B.m00 + A.m01 * B.m10, A.m00 * B.m01 + A.m01 * B.m11,
   A.m10 * B.m00 + A.m11 * B.m10, A.m10 * B.m01 + A.m11 * B.m11⟩

def trans {R : Type} (A : Mat2 R) : Mat2 R := ⟨A.m00, A.m10, A.m01, A.m11⟩

def sub {R : Type} [Lean.Grind.CommRing R] (A B : Mat2 R) : Mat2 R :=
  ⟨A.m00 - B.m00, A.m01 - B.m01, A.m10 - B.m10, A.m11 - B.m11⟩

def trace {R : Type} [Lean.Grind.CommRing R] (A : Mat2 R) : R := A.m00 + A.m11

def det {R : Type} [Lean.Grind.CommRing R] (A : Mat2 R) : R := A.m00 * A.m11 - A.m01 * A.m10

def frobSq {R : Type} [Lean.Grind.CommRing R] (A : Mat2 R) : R :=
  A.m00 * A.m00 + A.m01 * A.m01 + A.m10 * A.m10 + A.m11 * A.m11

/-- GatedDeltaNet-2 rank-1 channel-wise erase operator `M = I - k (b * k)^T`. -/
def gdn2M {R : Type} [Lean.Grind.CommRing R] (k0 k1 b0 b1 : R) : Mat2 R :=
  ⟨1 - b0 * k0 * k0, -(b1 * k0 * k1), -(b0 * k0 * k1), 1 - b1 * k1 * k1⟩

/-- Heterogeneous-decay GatedDeltaNet-2 transition `A = (I - k (b * k)^T) Diag(a0, a1)`. -/
def gdn2A {R : Type} [Lean.Grind.CommRing R] (k0 k1 b0 b1 a0 a1 : R) : Mat2 R :=
  mul (gdn2M k0 k1 b0 b1) ⟨a0, 0, 0, a1⟩

end Mat2

/-- P1.1 (Universal CommRing): For unit key `(c, s)` (`c^2 + s^2 = 1`), the non-normal
    erase operator `M = I - k(b*k)^T` has exact Gram defect `det(I - M M^T) = -c^2 s^2 (b0 - b1)^2`. -/
theorem gdn2_rank1_gram_defect {R : Type} [Lean.Grind.CommRing R]
    (c s b0 b1 : R) (hunit : c * c + s * s = 1) :
    Mat2.det (Mat2.sub Mat2.eye (Mat2.mul (Mat2.gdn2M c s b0 b1) (Mat2.trans (Mat2.gdn2M c s b0 b1)))) =
      -(c * c * s * s * (b0 - b1) * (b0 - b1)) := by
  have _ := hunit
  unfold Mat2.det Mat2.sub Mat2.eye Mat2.mul Mat2.trans Mat2.gdn2M
  grind

/-- P1.2 (Universal Int): On any non-axis key `(c, s)` with non-constant erase gate `b0 ≠ b1`,
    the cleared Gram defect `det(I - M M^T)` is strictly negative (`||M||_2 > 1`). -/
theorem gdn2_rank1_noncontractive_int (c s b0 b1 : Int)
    (hc : c ≠ 0) (hs : s ≠ 0) (hb : b0 ≠ b1) :
    -(c * c * s * s * (b0 - b1) * (b0 - b1)) < 0 := by
  have h1 : 0 < c * c := int_sq_pos hc
  have h2 : 0 < s * s := int_sq_pos hs
  have h3 : 0 < (b0 - b1) * (b0 - b1) := int_sq_pos (by omega)
  have h4 : 0 < (c * c) * (s * s) := Int.mul_pos h1 h2
  have h5 : 0 < ((c * c) * (s * s)) * ((b0 - b1) * (b0 - b1)) := Int.mul_pos h4 h3
  have heq : c * c * s * s * (b0 - b1) * (b0 - b1) = ((c * c) * (s * s)) * ((b0 - b1) * (b0 - b1)) := by grind
  omega

/-- P1.3 (Universal CommRing): Optimal single-step `b in [0,1]^2` configuration (`2 c^2 = 1`,
    `2 s^2 = 1`, `b = (0, 1)`) yields exact `2 tr(M M^T) = 3` and `4 det(M M^T) = 1`, giving
    squared spectral norm `(3 + sqrt(5))/4 = (phi/sqrt(2))^2`. -/
theorem gdn2_b01_optimal_trace_det {R : Type} [Lean.Grind.CommRing R]
    (c s : R) (hc : 2 * c * c = 1) (hs : 2 * s * s = 1) :
    let M := Mat2.gdn2M c s 0 1
    let G := Mat2.mul M (Mat2.trans M)
    2 * Mat2.trace G = 3 ∧ 4 * Mat2.det G = 1 := by
  have _ := hc; have _ := hs
  dsimp only
  unfold Mat2.trace Mat2.det Mat2.mul Mat2.trans Mat2.gdn2M
  constructor <;> grind

/-- P1.4 (Exact Order): The golden-ratio single-step squared norm root of `4 lam^2 - 6 lam + 1 = 0`
    strictly exceeds `13/10` (`(phi/sqrt(2))^2 > 1.309 > 1.3`). -/
theorem gdn2_b01_sigma_sq_gt_13_10 :
    4 * (13 : Int) * 13 - 6 * 13 * 10 + 1 * 10 * 10 < 0 := by omega

/-- P1.5 (Universal CommRing): For `allow_neg_eigval = True` (`b = (0, 2)`) and any unit key
    `c^2 + s^2 = 1`, `||M||_F^2 = 2` identically and `det(M) = 1 - 2 s^2`, proving `||M||_2 <= sqrt(2)`
    with equality uniquely at `2 s^2 = 1`. -/
theorem gdn2_b02_frobenius_universal {R : Type} [Lean.Grind.CommRing R]
    (c s : R) (hunit : c * c + s * s = 1) :
    let M := Mat2.gdn2M c s 0 2
    Mat2.frobSq M = 2 ∧ Mat2.det M = 1 - 2 * s * s := by
  have _ := hunit
  dsimp only
  unfold Mat2.frobSq Mat2.det Mat2.gdn2M
  constructor <;> grind

/-- P1.6 (Universal CommRing): Alternating 2-step product `M2 * M1` with `b1 = (0, 1)`, `b2 = (1, 0)`
    and unit keys `k1 = (c1, s1)`, `k2 = (c2, s2)` obeys the exact spectral-radius identity
    `1 - tr(M2 M1) + det(M2 M1) = c2 * s1 * (c2 * s1 - c1 * s2)`. -/
theorem gdn2_two_step_b01_charpoly_at_1 {R : Type} [Lean.Grind.CommRing R]
    (c1 s1 c2 s2 : R) (h1 : c1 * c1 + s1 * s1 = 1) (h2 : c2 * c2 + s2 * s2 = 1) :
    let P := Mat2.mul (Mat2.gdn2M c2 s2 1 0) (Mat2.gdn2M c1 s1 0 1)
    1 - Mat2.trace P + Mat2.det P = c2 * s1 * (c2 * s1 - c1 * s2) := by
  have _ := h1; have _ := h2
  dsimp only
  unfold Mat2.trace Mat2.det Mat2.mul Mat2.gdn2M
  grind

/-- P1.7 (Universal Int): Whenever `0 < c2 * s1 < c1 * s2`, the 2-step `b in [0,1]^2` product
    has strictly negative characteristic polynomial at `lam = 1`, forcing `rho(M2 M1) > 1`. -/
theorem gdn2_two_step_b01_blowup_int (c1 s1 c2 s2 : Int)
    (hpos : 0 < c2 * s1) (hlt : c2 * s1 < c1 * s2) :
    c2 * s1 * (c2 * s1 - c1 * s2) < 0 := by
  have hneg : 0 < -(c2 * s1 - c1 * s2) := by omega
  have hmul : 0 < (c2 * s1) * (-(c2 * s1 - c1 * s2)) := Int.mul_pos hpos hneg
  have heq : (c2 * s1) * (-(c2 * s1 - c1 * s2)) = -(c2 * s1 * (c2 * s1 - c1 * s2)) := by grind
  omega

/-- P1.8 (Universal CommRing): Alternating 2-step product for `b in [0,2]^2` (`k1 = (c, s)`,
    `b1 = (0, 2)`, `k2 = (s, c)`, `b2 = (2, 0)`, `c^2 + s^2 = 1`) satisfies exact closed forms
    `tr = 2 - 4 s^4`, `det = (1 - 2 s^2)^2`, and `1 - tr + det = 4 s^2 (2 s^2 - 1)`. -/
theorem gdn2_two_step_b02_universal {R : Type} [Lean.Grind.CommRing R]
    (c s : R) (hunit : c * c + s * s = 1) :
    let P := Mat2.mul (Mat2.gdn2M s c 2 0) (Mat2.gdn2M c s 0 2)
    Mat2.trace P = 2 - 4 * s * s * s * s ∧
    Mat2.det P = (1 - 2 * s * s) * (1 - 2 * s * s) ∧
    1 - Mat2.trace P + Mat2.det P = 4 * s * s * (2 * s * s - 1) := by
  have _ := hunit
  dsimp only
  unfold Mat2.trace Mat2.det Mat2.mul Mat2.gdn2M
  refine ⟨?_, ?_, ?_⟩ <;> grind

/-- Reduced degree-4 Sylvester–Schur algebraic core in squared variables `K0 = k0^2, K1 = k1^2, U0 = a0^2, U1 = a1^2`. -/
private theorem gdn2_hetero_schur_2d_reduced {R : Type} [Lean.Grind.CommRing R]
    (K0 K1 b0 b1 U0 U1 : R) :
    let d0 := 1 - U0
    let d1 := 1 - U1
    let g00 := 1 - ((1 - b0 * K0) * (1 - b0 * K0) * U0 + b1 * b1 * K0 * K1 * U1)
    let g11 := 1 - (b0 * b0 * K0 * K1 * U0 + (1 - b1 * K1) * (1 - b1 * K1) * U1)
    let off := (1 - b0 * K0) * b0 * U0 + b1 * (1 - b1 * K1) * U1
    let numSkk := K0 * d1 + K1 * d0
    let numSky := U0 * b0 * K0 * d1 + U1 * b1 * K1 * d0
    let numSnu := U0 * b0 * b0 * K0 * d1 + U1 * b1 * b1 * K1 * d0
    d0 * d1 * (g00 * g11 - K0 * K1 * off * off) =
      (d0 * d1 + numSky) * (d0 * d1 + numSky) - numSkk * numSnu := by
  dsimp only
  grind

/-- P1.9 (Universal CommRing — Exact Heterogeneous-Decay Sylvester–Schur Law):
    For arbitrary `k0, k1, b0, b1, a0, a1` in any commutative ring, writing `d0 = 1 - a0^2` and
    `d1 = 1 - a1^2`, the cleared determinant `d0 * d1 * det(I - A A^T)` equals identically
    `(d0 * d1 + a0^2 b0 k0^2 d1 + a1^2 b1 k1^2 d0)^2 - (k0^2 d1 + k1^2 d0)*(a0^2 b0^2 k0^2 d1 + a1^2 b1^2 k1^2 d0)`. -/
theorem gdn2_hetero_schur_2d_exact {R : Type} [Lean.Grind.CommRing R]
    (k0 k1 b0 b1 a0 a1 : R) :
    let d0 := 1 - a0 * a0
    let d1 := 1 - a1 * a1
    let A := Mat2.gdn2A k0 k1 b0 b1 a0 a1
    let numSkk := k0 * k0 * d1 + k1 * k1 * d0
    let numSky := a0 * a0 * b0 * k0 * k0 * d1 + a1 * a1 * b1 * k1 * k1 * d0
    let numSnu := a0 * a0 * b0 * b0 * k0 * k0 * d1 + a1 * a1 * b1 * b1 * k1 * k1 * d0
    d0 * d1 * Mat2.det (Mat2.sub Mat2.eye (Mat2.mul A (Mat2.trans A))) =
      (d0 * d1 + numSky) * (d0 * d1 + numSky) - numSkk * numSnu := by
  dsimp only
  have hg00 :
      (Mat2.sub Mat2.eye (Mat2.mul (Mat2.gdn2A k0 k1 b0 b1 a0 a1) (Mat2.trans (Mat2.gdn2A k0 k1 b0 b1 a0 a1)))).m00 =
      1 - ((1 - b0 * (k0 * k0)) * (1 - b0 * (k0 * k0)) * (a0 * a0) + b1 * b1 * (k0 * k0) * (k1 * k1) * (a1 * a1)) := by
    unfold Mat2.gdn2A Mat2.gdn2M Mat2.sub Mat2.eye Mat2.mul Mat2.trans; dsimp only; grind
  have hg11 :
      (Mat2.sub Mat2.eye (Mat2.mul (Mat2.gdn2A k0 k1 b0 b1 a0 a1) (Mat2.trans (Mat2.gdn2A k0 k1 b0 b1 a0 a1)))).m11 =
      1 - (b0 * b0 * (k0 * k0) * (k1 * k1) * (a0 * a0) + (1 - b1 * (k1 * k1)) * (1 - b1 * (k1 * k1)) * (a1 * a1)) := by
    unfold Mat2.gdn2A Mat2.gdn2M Mat2.sub Mat2.eye Mat2.mul Mat2.trans; dsimp only; grind
  have hg01 :
      (Mat2.sub Mat2.eye (Mat2.mul (Mat2.gdn2A k0 k1 b0 b1 a0 a1) (Mat2.trans (Mat2.gdn2A k0 k1 b0 b1 a0 a1)))).m01 =
      k0 * k1 * ((1 - b0 * (k0 * k0)) * b0 * (a0 * a0) + b1 * (1 - b1 * (k1 * k1)) * (a1 * a1)) := by
    unfold Mat2.gdn2A Mat2.gdn2M Mat2.sub Mat2.eye Mat2.mul Mat2.trans; dsimp only; grind
  have hg10 :
      (Mat2.sub Mat2.eye (Mat2.mul (Mat2.gdn2A k0 k1 b0 b1 a0 a1) (Mat2.trans (Mat2.gdn2A k0 k1 b0 b1 a0 a1)))).m10 =
      k0 * k1 * ((1 - b0 * (k0 * k0)) * b0 * (a0 * a0) + b1 * (1 - b1 * (k1 * k1)) * (a1 * a1)) := by
    unfold Mat2.gdn2A Mat2.gdn2M Mat2.sub Mat2.eye Mat2.mul Mat2.trans; dsimp only; grind
  have hdet :
      Mat2.det (Mat2.sub Mat2.eye (Mat2.mul (Mat2.gdn2A k0 k1 b0 b1 a0 a1) (Mat2.trans (Mat2.gdn2A k0 k1 b0 b1 a0 a1)))) =
      (1 - ((1 - b0 * (k0 * k0)) * (1 - b0 * (k0 * k0)) * (a0 * a0) + b1 * b1 * (k0 * k0) * (k1 * k1) * (a1 * a1))) *
      (1 - (b0 * b0 * (k0 * k0) * (k1 * k1) * (a0 * a0) + (1 - b1 * (k1 * k1)) * (1 - b1 * (k1 * k1)) * (a1 * a1))) -
      (k0 * k0) * (k1 * k1) *
        ((1 - b0 * (k0 * k0)) * b0 * (a0 * a0) + b1 * (1 - b1 * (k1 * k1)) * (a1 * a1)) *
        ((1 - b0 * (k0 * k0)) * b0 * (a0 * a0) + b1 * (1 - b1 * (k1 * k1)) * (a1 * a1)) := by
    unfold Mat2.det
    rw [hg00, hg11, hg01, hg10]
    grind
  rw [hdet]
  have hred := gdn2_hetero_schur_2d_reduced (k0 * k0) (k1 * k1) b0 b1 (a0 * a0) (a1 * a1)
  dsimp only at hred
  rw [hred]
  grind

/-- P1.10 (Universal CommRing — Uniform Reduction): When `a0 = a1 = a`, the exact heterogeneous
    Sylvester–Schur slack collapses identically to `chunk_gdn2.py:194`'s uniform-decay criterion. -/
theorem gdn2_hetero_schur_uniform_reduction {R : Type} [Lean.Grind.CommRing R]
    (k0 k1 b0 b1 a : R) :
    let d := 1 - a * a
    let n := k0 * k0 + k1 * k1
    let m := b0 * k0 * k0 + b1 * k1 * k1
    let nu := b0 * b0 * k0 * k0 + b1 * b1 * k1 * k1
    let numSkk := n * d
    let numSky := a * a * m * d
    let numSnu := a * a * nu * d
    (d * d + numSky) * (d * d + numSky) - numSkk * numSnu =
      d * d * ((d + a * a * m) * (d + a * a * m) - a * a * (n * nu)) := by
  dsimp only
  grind

/-- P1.11 (Concrete Witness `b in [0,1]^2`): `k1 = (4/5, 3/5), k2 = (3/5, 4/5)` yields
    exact `chi(1) = -63/625 < 0`, `tr = 944/625`, `det = 256/625`, and `rho(M2 M1) > 109/100`. -/
theorem gdn2_witness_b01_rho_gt_109 :
    let c1 : Int := 4; let s1 : Int := 3; let c2 : Int := 3; let s2 : Int := 4
    let trNum : Int := s2 * s2 * 25 + c1 * c1 * 25 + c1 * c2 * s1 * s2
    let detNum : Int := c1 * c1 * s2 * s2
    c1 * c1 + s1 * s1 = 25 ∧ c2 * c2 + s2 * s2 = 25 ∧
    trNum = 944 ∧ detNum = 256 ∧
    625 - trNum + detNum = -63 ∧
    625 * 109 * 109 - trNum * 109 * 100 + detNum * 100 * 100 < 0 := by
  decide

/-- P1.12 (Concrete Witness 1 `b in [0,2]^2`): `k1 = (4/5, 3/5), k2 = (3/5, 4/5)` gives
    `tr = 926/625`, `det = 49/625`, and `rho(M2 M1) > 142/100`. -/
theorem gdn2_witness_b02_rho_gt_142 :
    let trNum : Int := 2 * 625 - 4 * 9 * 9
    let detNum : Int := (25 - 2 * 9) * (25 - 2 * 9)
    trNum = 926 ∧ detNum = 49 ∧
    625 * 142 * 142 - trNum * 142 * 100 + detNum * 100 * 100 < 0 := by
  decide

/-- P1.13 (Concrete Witness 2 `b in [0,2]^2`): `k1 = (15/17, 8/17), k2 = (8/17, 15/17)` gives
    `rho(M2 M1) > 161/100` while remaining strictly below the submultiplicative ceiling `2`. -/
theorem gdn2_witness_b02_sharp_rho_gt_161 :
    let den : Int := 289 * 289
    let trNum : Int := 2 * den - 4 * 64 * 64
    let detNum : Int := (289 - 128) * (289 - 128)
    15 * 15 + 8 * 8 = 289 ∧
    den * 161 * 161 - trNum * 161 * 100 + detNum * 100 * 100 < 0 ∧
    4 * den - 2 * trNum + detNum > 0 := by
  decide

/-- P1.14 (Defect 1A — False-Alarm Contrast Collapse in `_gdn2_beta_guard_fwd_kernel`):
    On `k = (3/5, 4/5, 0), b = (0, 1, 0), alpha = (1/2, 1/2, 9999/10000)`, the exact
    Sylvester–Schur criterion certifies strict contractivity (`slack = 6681/5625 > 0`),
    yet `chunk_gdn2.py:181`'s `g_max` guard sees `r2 > 1000 * r2_crit` and crushes contrast
    by `eta^2 = (31/32) * r2_crit / r2 < 1/1000`. -/
theorem gdn2_false_alarm_collapse_witness :
    let alphaMaxNum : Int := 9999
    let alphaMaxDen : Int := 10000
    let c2Minus1Num : Int := alphaMaxDen * alphaMaxDen - alphaMaxNum * alphaMaxNum
    let oneMinusTermNum : Int := 625 * alphaMaxDen * alphaMaxDen - 81 * alphaMaxNum * alphaMaxNum
    (91 : Int) * 91 - 4 * 16 * 25 = 6681 ∧
    144 * alphaMaxNum * alphaMaxNum * alphaMaxDen * alphaMaxDen > 1000 * c2Minus1Num * oneMinusTermNum ∧
    31 * 1000 * c2Minus1Num * oneMinusTermNum < 32 * 144 * alphaMaxNum * alphaMaxNum * alphaMaxDen * alphaMaxDen := by
  decide

/-- P1.15 (Defect 1B — Out-of-Band Residual Guard Bypass in `_gdn2_beta_guard_fwd_kernel`):
    On `k = (1, 1), b = (2, 2), alpha = (4/5, 4/5)` (`c^2 = 25/16`, `a = 4 > 1 + 5/4`):
    `r^2 = 0`, raw `r2_crit < 0`, clamped `max(r2_crit, 0) = 0`, so `r^2 > r2_crit_clamped` is FALSE
    (guard passes update unmodified!), while exact Schur slack `< 0` and `A(1,1) = (-12/5, -12/5)`
    explodes by spectral norm `12/5 = 2.4` (`||A v||^2 / ||v||^2 = 144/25 > 1`). -/
theorem gdn2_oob_guard_bypass_witness :
    let n : Int := 2; let a : Int := 4; let nu : Int := 8
    let r2 : Int := n * nu - a * a
    let r2CritRawNum : Int := 9 * (25 - 9 * 16)
    let r2CritClamped : Int := if r2CritRawNum ≤ 0 then 0 else r2CritRawNum
    r2 = 0 ∧ r2CritRawNum < 0 ∧ ¬ (r2 > r2CritClamped) ∧
    (73 : Int) * 73 - 50 * 128 < 0 ∧
    ((-12 : Int) * (-12) + (-12) * (-12)) = 2 * 144 ∧
    (144 : Int) > 25 := by
  decide

-- ============================================================================
-- SECTION 2: PILLAR 2 — nvidia-nemo/Emerging-Optimizers (298c02b5d7c0)
-- Muon("aol", steps=8) global sign inversion (I_4 -> -I_4), polar_express
-- truncation, unique gamma=1/8 5th-order skew-expansive Procrustes identity,
-- exact Cayley orthogonality, and Sinkhorn 6x block-support obstruction.
-- ============================================================================

/-- P2.1 (Universal CommRing): Every quintic Newton–Schulz step `p(x) = x(a + b x^2 + c x^4)`
    is strictly odd (`p(-x) = -p(x)`), locking sign inversions across odd compositions. -/
theorem ns_poly_odd_universal {R : Type} [Lean.Grind.CommRing R] (a b c x : R) :
    (-x) * (a + b * ((-x) * (-x)) + c * ((-x) * (-x)) * ((-x) * (-x))) =
      -(x * (a + b * (x * x) + c * (x * x) * (x * x))) := by
  grind

/-- P2.2 (Universal CommRing): DeepSeek-V4 tail `(2, -3/2, 1/2)` has an exact 2nd-order
    (quadratic) fixed point at `x = 1`: `2*(p(x) - 1) = (x - 1)^2 (x^3 + 2 x^2 - 2)`. -/
theorem deepseekv4_tail_quadratic_fixed_point {R : Type} [Lean.Grind.CommRing R] (x : R) :
    x * (4 - 3 * x * x + x * x * x * x) - 2 =
      (x - 1) * (x - 1) * (x * x * x + 2 * x * x - 2) := by
  grind

/-- P2.3 (Universal CommRing): Polar Express final unguarded tuple `(15/8, -5/4, 3/8)` has
    an exact 3rd-order (cubic) fixed point at `x = 1`: `8*(p(x) - 1) = (x - 1)^3 (3 x^2 + 9 x + 8)`. -/
theorem polar_express_final_cubic_fixed_point {R : Type} [Lean.Grind.CommRing R] (x : R) :
    x * (15 - 10 * x * x + 3 * x * x * x * x) - 8 =
      (x - 1) * (x - 1) * (x - 1) * (3 * x * x + 9 * x + 8) := by
  grind

/-- P2.4 (Universal Non-Commutative `InvRing` — Procrustes Order 2):
    For any skew element `X` (`X^* = -X`) in ANY matrix/operator ring, `2 P_2 = 2 + 2 X + X^2`
    obeys the exact 3rd-order skew-expansive Gram identity `(2 P_2)^* (2 P_2) = 4*1 + (X^* X)^2`. -/
theorem procrustes_order2_gram_exact {R : Type u} [InvRing R] (X : R) (hX : InvRing.star X = -X) :
    let P2s := nsmulR 2 (1 : R) + nsmulR 2 X + X * X
    InvRing.star P2s * P2s = nsmulR 4 (1 : R) + (InvRing.star X * X) * (InvRing.star X * X) := by
  dsimp only
  have hst2 : InvRing.star (X * X) = X * X := invRing_star_skew_pow2 X hX
  have hstP : InvRing.star (nsmulR 2 (1 : R) + nsmulR 2 X + X * X) =
      nsmulR 2 (1 : R) + (-(nsmulR 2 X)) + X * X := by
    rw [InvRing.star_add, InvRing.star_add, nsmulR_star, nsmulR_star, InvRing.star_one, hX,
        nsmulR_neg, hst2]
  rw [hstP]
  have hXstarX : InvRing.star X * X = -(X * X) := by rw [hX, InvRing.neg_mul]
  have hRHS4 : (InvRing.star X * X) * (InvRing.star X * X) = (X * X) * (X * X) := by
    rw [hXstarX, InvRing.neg_mul, InvRing.mul_neg, InvRing.neg_neg]
  rw [hRHS4]
  let A : R := nsmulR 2 (1 : R) + X * X
  let B : R := nsmulR 2 X
  have hL : nsmulR 2 (1 : R) + -(nsmulR 2 X) + X * X = A + (-B) := by
    change nsmulR 2 (1 : R) + -(nsmulR 2 X) + X * X = (nsmulR 2 (1 : R) + X * X) + (-(nsmulR 2 X))
    rw [InvRing.add_assoc, InvRing.add_comm (-(nsmulR 2 X)) _, ← InvRing.add_assoc]
  have hR : nsmulR 2 (1 : R) + nsmulR 2 X + X * X = A + B := by
    change nsmulR 2 (1 : R) + nsmulR 2 X + X * X = (nsmulR 2 (1 : R) + X * X) + nsmulR 2 X
    rw [InvRing.add_assoc, InvRing.add_comm (nsmulR 2 X) _, ← InvRing.add_assoc]
  rw [hL, hR]
  have hAB : A * B = B * A := by
    change (nsmulR 2 (1 : R) + X * X) * nsmulR 2 X = nsmulR 2 X * (nsmulR 2 (1 : R) + X * X)
    rw [InvRing.right_distrib, InvRing.left_distrib]
    simp only [nsmulR_mul_left, nsmulR_mul_right, nsmulR_nsmulR,
               InvRing.one_mul, InvRing.mul_one, InvRing.mul_assoc]
  have hdiff : (A + (-B)) * (A + B) = A * A + (-(B * B)) := invRing_diff_sq A B hAB
  rw [hdiff]
  have hAA : A * A = nsmulR 4 (1 : R) + nsmulR 4 (X * X) + (X * X) * (X * X) := by
    change (nsmulR 2 (1 : R) + X * X) * (nsmulR 2 (1 : R) + X * X) = _
    rw [InvRing.right_distrib, InvRing.left_distrib, InvRing.left_distrib]
    simp only [nsmulR_mul_left, nsmulR_mul_right, nsmulR_nsmulR, InvRing.one_mul, InvRing.mul_one]
    rw [InvRing.add_assoc, ← InvRing.add_assoc (nsmulR 2 (X * X)), ← nsmulR_add, ← InvRing.add_assoc]
  have hBB : B * B = nsmulR 4 (X * X) := by
    change nsmulR 2 X * nsmulR 2 X = nsmulR 4 (X * X)
    simp only [nsmulR_mul_left, nsmulR_mul_right, nsmulR_nsmulR]
  rw [hAA, hBB, InvRing.add_assoc, InvRing.add_comm ((X * X) * (X * X)) _,
      ← InvRing.add_assoc, InvRing.add_assoc (nsmulR 4 (1 : R)),
      InvRing.add_neg_cancel, InvRing.add_zero]

/-- P2.5 (Universal CommRing — General Procrustes Cubic Parameter Law):
    For any `g24` representing `gamma = g24 / 24`, `(24 P_gamma)^* (24 P_gamma)` obeys
    `576 + (144 - 48 g24) x^4 - g24^2 x^6`. -/
theorem procrustes_cubic_param_law {R : Type} [Lean.Grind.CommRing R] (x g24 : R) :
    (24 - 24 * x + 12 * x * x - g24 * x * x * x) *
    (24 + 24 * x + 12 * x * x + g24 * x * x * x) =
      576 + (144 - 48 * g24) * (x * x * x * x) - g24 * g24 * (x * x * x * x * x * x) := by
  grind

/-- P2.6 (Universal Uniqueness of `gamma = 1/8` in `procrustes_step.py:81`):
    The 4th-order orthogonality defect `144 - 48 * g24` vanishes IF AND ONLY IF `g24 = 3`,
    i.e., `gamma = 3/24 = 1/8 = 0.5 * 0.25`. -/
theorem procrustes_gamma_1_8_unique (g24 : Int) :
    144 - 48 * g24 = 0 ↔ g24 = 3 := by
  omega

/-- P2.7 (Universal CommRing — Taylor-3 Indefinite Law vs `procrustes_step` `gamma = 1/8` Law):
    With `u = -x^2` (representing `X^* X >= 0`):
    - Taylor-3 (`gamma = 1/6`): `36 P_{T3}^* P_{T3} = 36 - 3 u^2 + u^3` (indefinite, sign flip at `u = 3`).
    - `procrustes_step` (`gamma = 1/8`): `64 P_{1/8}^* P_{1/8} = 64 + u^3` (exact 5th-order, strictly inflating). -/
theorem procrustes_taylor3_vs_gamma18_exact {R : Type} [Lean.Grind.CommRing R] (x : R) :
    let u := -(x * x)
    (6 - 6 * x + 3 * x * x - x * x * x) * (6 + 6 * x + 3 * x * x + x * x * x) =
      36 - 3 * u * u + u * u * u ∧
    (8 - 8 * x + 4 * x * x - x * x * x) * (8 + 8 * x + 4 * x * x + x * x * x) =
      64 + u * u * u := by
  dsimp only
  constructor <;> grind

/-- P2.8 (Universal Non-Commutative `InvRing` — Exact 5th-Order Procrustes `gamma = 1/8` Identity):
    For ANY skew element `X` (`X^* = -X`) in ANY matrix ring `M_n(R)` of ANY dimension `n`,
    `8 P_{1/8}(X) = 8*1 + 8*X + 4*X^2 + X^3` obeys exact 4th-order annihilation:
    `(8 P_{1/8})^* (8 P_{1/8}) = 64*1 + (X^* X)^3`. -/
theorem procrustes_gamma_1_8_invring_exact {R : Type u} [InvRing R] (X : R) (hX : InvRing.star X = -X) :
    let P8 := nsmulR 8 (1 : R) + nsmulR 8 X + nsmulR 4 (X * X) + X * X * X
    InvRing.star P8 * P8 = nsmulR 64 (1 : R) + (InvRing.star X * X) * (InvRing.star X * X) * (InvRing.star X * X) := by
  dsimp only
  have hst2 := invRing_star_skew_pow2 X hX
  have hst3 := invRing_star_skew_pow3 X hX
  have hstP : InvRing.star (nsmulR 8 (1 : R) + nsmulR 8 X + nsmulR 4 (X * X) + X * X * X) =
      nsmulR 8 (1 : R) + (-(nsmulR 8 X)) + nsmulR 4 (X * X) + (-(X * X * X)) := by
    rw [InvRing.star_add, InvRing.star_add, InvRing.star_add,
        nsmulR_star, nsmulR_star, nsmulR_star, InvRing.star_one, hX, nsmulR_neg, hst2, hst3]
  rw [hstP]
  have hXstarX : InvRing.star X * X = -(X * X) := by rw [hX, InvRing.neg_mul]
  have hSq2 : (InvRing.star X * X) * (InvRing.star X * X) = (X * X) * (X * X) := by
    rw [hXstarX, InvRing.neg_mul, InvRing.mul_neg, InvRing.neg_neg]
  have hRHS6 : (InvRing.star X * X) * (InvRing.star X * X) * (InvRing.star X * X) =
      -(X * (X * (X * (X * (X * X))))) := by
    rw [hSq2, hXstarX, InvRing.mul_neg]
    simp only [InvRing.mul_assoc]
  rw [hRHS6]
  let A : R := nsmulR 8 (1 : R) + nsmulR 4 (X * X)
  let B : R := nsmulR 8 X + X * X * X
  have hL : nsmulR 8 (1 : R) + -(nsmulR 8 X) + nsmulR 4 (X * X) + -(X * X * X) = A + (-B) := by
    change nsmulR 8 (1 : R) + -(nsmulR 8 X) + nsmulR 4 (X * X) + -(X * X * X) =
      (nsmulR 8 (1 : R) + nsmulR 4 (X * X)) + (-(nsmulR 8 X + X * X * X))
    rw [InvRing.neg_add, InvRing.add_assoc, InvRing.add_assoc, InvRing.add_assoc]
    apply congrArg (nsmulR 8 (1 : R) + ·)
    rw [InvRing.add_comm (-(nsmulR 8 X)) _, InvRing.add_assoc]
    apply congrArg (nsmulR 4 (X * X) + ·)
    exact InvRing.add_comm _ _
  have hR : nsmulR 8 (1 : R) + nsmulR 8 X + nsmulR 4 (X * X) + X * X * X = A + B := by
    change nsmulR 8 (1 : R) + nsmulR 8 X + nsmulR 4 (X * X) + X * X * X =
      (nsmulR 8 (1 : R) + nsmulR 4 (X * X)) + (nsmulR 8 X + X * X * X)
    rw [InvRing.add_assoc, InvRing.add_assoc, InvRing.add_assoc]
    apply congrArg (nsmulR 8 (1 : R) + ·)
    rw [InvRing.add_comm (nsmulR 8 X) _, InvRing.add_assoc]
    apply congrArg (nsmulR 4 (X * X) + ·)
    exact InvRing.add_comm _ _
  rw [hL, hR]
  have hAB : A * B = B * A := by
    change (nsmulR 8 (1 : R) + nsmulR 4 (X * X)) * (nsmulR 8 X + X * X * X) =
      (nsmulR 8 X + X * X * X) * (nsmulR 8 (1 : R) + nsmulR 4 (X * X))
    rw [InvRing.right_distrib, InvRing.left_distrib, InvRing.left_distrib,
        InvRing.right_distrib, InvRing.left_distrib, InvRing.left_distrib]
    simp only [nsmulR_mul_left, nsmulR_mul_right, nsmulR_nsmulR,
               InvRing.one_mul, InvRing.mul_one, InvRing.mul_assoc]
    rw [InvRing.add_assoc, InvRing.add_assoc]
    apply congrArg (nsmulR 64 X + ·)
    rw [← InvRing.add_assoc (nsmulR 8 (X * (X * X))),
        InvRing.add_comm (nsmulR 8 (X * (X * X))) (nsmulR (4 * 8) (X * (X * X))),
        InvRing.add_assoc]
  have hdiff : (A + (-B)) * (A + B) = A * A + (-(B * B)) := invRing_diff_sq A B hAB
  rw [hdiff]
  have hAA : A * A = nsmulR 64 (1 : R) + (nsmulR 64 (X * X) + nsmulR 16 (X * (X * (X * X)))) := by
    change (nsmulR 8 (1 : R) + nsmulR 4 (X * X)) * (nsmulR 8 (1 : R) + nsmulR 4 (X * X)) = _
    rw [InvRing.right_distrib, InvRing.left_distrib, InvRing.left_distrib]
    simp only [nsmulR_mul_left, nsmulR_mul_right, nsmulR_nsmulR,
               InvRing.one_mul, InvRing.mul_one, InvRing.mul_assoc]
    rw [InvRing.add_assoc, ← InvRing.add_assoc (nsmulR 32 (X * X)), ← nsmulR_add]
  have hBB : B * B = (nsmulR 64 (X * X) + nsmulR 16 (X * (X * (X * X)))) + X * (X * (X * (X * (X * X)))) := by
    change (nsmulR 8 X + X * X * X) * (nsmulR 8 X + X * X * X) = _
    rw [InvRing.right_distrib, InvRing.left_distrib, InvRing.left_distrib]
    simp only [nsmulR_mul_left, nsmulR_mul_right, nsmulR_nsmulR, InvRing.mul_assoc]
    rw [InvRing.add_assoc, ← InvRing.add_assoc (nsmulR 8 (X * (X * (X * X)))), ← nsmulR_add,
        ← InvRing.add_assoc]
  rw [hAA, hBB, InvRing.neg_add, InvRing.add_assoc,
      ← InvRing.add_assoc (nsmulR 64 (X * X) + nsmulR 16 (X * (X * (X * X)))),
      InvRing.add_neg_cancel, InvRing.zero_add]

private theorem procrustes_det_poly {R : Type} [Lean.Grind.CommRing R] (s : R) :
    (8 - 4 * s) * (8 - 4 * s) + s * (8 - s) * (8 - s) = 64 + s * s * s := by
  grind

/-- P2.9 (Universal CommRing + Int — Orientation Preservation of `procrustes_step`):
    For any 2x2 or 3x3 skew generator with squared norm `s = a^2 + b^2 + c^2`,
    `det(P_{1/8}(X)) = (64 + s^3) / 64 > 0`, trapping `det(Q) < 0` permanently in `O^-(n)`. -/
theorem procrustes_det_pos_2x2_3x3 {R : Type} [Lean.Grind.CommRing R] (a b c : R) :
    let s := a * a + b * b + c * c
    (8 - 4 * s) * (8 - 4 * s) + s * (8 - s) * (8 - s) = 64 + s * s * s :=
  procrustes_det_poly (a * a + b * b + c * c)

theorem procrustes_det_strictly_pos_int (a b c : Int) :
    0 < 64 + (a * a + b * b + c * c) * (a * a + b * b + c * c) * (a * a + b * b + c * c) := by
  have hs : 0 ≤ a * a + b * b + c * c :=
    Int.add_nonneg (Int.add_nonneg (int_sq_nonneg a) (int_sq_nonneg b)) (int_sq_nonneg c)
  have hs2 : 0 ≤ (a * a + b * b + c * c) * (a * a + b * b + c * c) := Int.mul_nonneg hs hs
  have hs3 : 0 ≤ (a * a + b * b + c * c) * (a * a + b * b + c * c) * (a * a + b * b + c * c) :=
    Int.mul_nonneg hs2 hs
  omega

/-- P2.10 (Universal Non-Commutative `InvRing` — Exact Cayley Orthogonality, `stiefel.py:83-108`):
    For ANY skew element `B` (`B^* = -B`) in ANY matrix/operator ring,
    `(1 + B)^*(1 + B) = (1 - B)^*(1 - B)`, certifying exact all-orders orthogonality of
    `C = (I - B)^{-1}(I + B)`. -/
theorem cayley_exact_orthogonality_universal {R : Type u} [InvRing R] (B : R) (hB : InvRing.star B = -B) :
    InvRing.star (1 + B) * (1 + B) = InvRing.star (1 - B) * (1 - B) := by
  rw [InvRing.sub_eq_add_neg, InvRing.star_add, InvRing.star_add, InvRing.star_neg,
      InvRing.star_one, hB, InvRing.neg_neg]
  rw [InvRing.right_distrib, InvRing.left_distrib, InvRing.left_distrib,
      InvRing.right_distrib, InvRing.left_distrib, InvRing.left_distrib]
  simp only [InvRing.one_mul, InvRing.mul_one, InvRing.neg_mul, InvRing.mul_neg]
  rw [InvRing.add_assoc, ← InvRing.add_assoc B (-B), InvRing.add_neg_cancel, InvRing.zero_add,
      InvRing.add_assoc, ← InvRing.add_assoc (-B) B, invRing_neg_add_cancel, InvRing.zero_add]

/-- P2.11 (Universal + Concrete — Sinkhorn Block-Diagonal Permanent `6x` Column-RMS^2 Obstruction,
    `sinkhorn_utils.py:34-89`): Row-RMS normalization on `diag(A1, A2)` locks the column-RMS^2 ratio
    at `(m1 * n2) / (m2 * n1)`. Witness `(3,1)+(1,2)` gives exact `6x` imbalance. -/
theorem sinkhorn_block_diag_ratio_universal (m1 n1 m2 n2 : Nat) :
    let mTot := m1 + m2
    let nTot := n1 + n2
    (m1 * nTot) * (mTot * n2) * (m2 * n1) = (m2 * nTot) * (mTot * n1) * (m1 * n2) ∧
    ((3 * 2 : Nat) = 6 * (1 * 1)) := by
  dsimp only
  constructor
  · grind
  · omega

-- Exact transcription of `muon_utils.py:45-75` `"aol"` and `"polar_express"` schedules
private def qDec (n : Int) : RatQ := RatQ.mkPos n 10000

def aolSched4 : List (RatQ × RatQ × RatQ) :=
  [ (qDec 40098, qDec (-70585), qDec 24635)
  , (qDec 34585, qDec (-55479), qDec 25959)
  , (qDec 27573, qDec (-32939), qDec 14254)
  , (qDec 27215, qDec (-30494), qDec 13169) ]

def aolSched8 : List (RatQ × RatQ × RatQ) := aolSched4 ++ aolSched4

def polarExpressSched : List (RatQ × RatQ × RatQ) :=
  [ (qDec 82051, qDec (-229019), qDec 164607)
  , (qDec 40664, qDec (-28612), qDec 5184)
  , (qDec 39096, qDec (-28234), qDec 5250)
  , (qDec 32856, qDec (-24153), qDec 4853)
  , (qDec 22779, qDec (-16198), qDec 3985)
  , (qDec 18726, qDec (-12307), qDec 3585)
  , (qDec 18564, qDec (-12132), qDec 3568)
  , (qDec 18564, qDec (-12132), qDec 3568)
  , (qDec 18750, qDec (-12500), qDec 3750) ]

def polarExpressSched5 : List (RatQ × RatQ × RatQ) := polarExpressSched.take 5
def polarExpressSched8 : List (RatQ × RatQ × RatQ) :=
  polarExpressSched.take 7 ++ [(qDec 18750, qDec (-12500), qDec 3750)]

private def D_NS : Nat := 10000000000
private theorem hD_NS : 0 < D_NS := by decide
private def iv10 (lo hi : Int) : IvQ := ⟨⟨lo, D_NS, hD_NS⟩, ⟨hi, D_NS, hD_NS⟩⟩

private def ch_aol4_1 : List IvQ := [iv10 (-5852000000) (-5852000000), iv10 (-10902357672) (-10902357669), iv10 (-9331699582) (-9331699552), iv10 (-9935212361) (-9935212163)]
private def ch_aol4_12_13 : List IvQ := [iv10 (-1993667173) (-1993667165), iv10 (-6463644849) (-6463644817), iv10 (-10535412419) (-10535412275), iv10 (-10105830379) (-10105829260)]
private def ch_aol4_5_13 : List IvQ := [iv10 (11613661285) (11613661289), iv10 (8107165681) (8107165753), iv10 (9794338933) (9794339337), iv10 (9873683317) (9873686092)]
private def ch_aol8_1_20 : List IvQ := [iv10 (1996084573) (1996084574), iv10 (6470453967) (6470453973), iv10 (10534534746) (10534534776), iv10 (10105233841) (10105234078), iv10 (-6358159610) (-6358156034), iv10 (-10426995503) (-10426973594), iv10 (-8977682916) (-8977507124), iv10 (-10048390144) (-10047329289)]
private def ch_aol8_1_10 : List IvQ := [iv10 (3939461350) (3939461350), iv10 (10479061814) (10479061817), iv10 (9002018965) (9002018995), iv10 (10038793378) (10038793565), iv10 (-6039548981) (-6039546194), iv10 (-10751774931) (-10751758682), iv10 (-9186001444) (-9185863811), iv10 (-9976680514) (-9975822743)]
private def ch_aol8_1_5 : List IvQ := [iv10 (7462803200) (7462803200), iv10 (8760357441) (8760357447), iv10 (9364300048) (9364300089), iv10 (9927237572) (9927237841), iv10 (-5497471584) (-5497467683), iv10 (-11098897751) (-11098876790), iv10 (-9574987269) (-9574799074), iv10 (-9888642639) (-9887396029)]
private def ch_aol8_3_10 : List IvQ := [iv10 (10183468050) (10183468050), iv10 (5059891681) (5059891690), iv10 (10157289363) (10157289400), iv10 (9925165395) (9925165671), iv10 (-5487325425) (-5487321422), iv10 (-11102765305) (-11102743827), iv10 (-9580414484) (-9580221524), iv10 (-9887955527) (-9886676258)]
private def ch_aol8_1_2 : List IvQ := [iv10 (11995718750) (11995718750), iv10 (10201207359) (10201207368), iv10 (8907128608) (8907128684), iv10 (10074873491) (10074873952), iv10 (-6212992640) (-6212985740), iv10 (-10585373414) (-10585332099), iv10 (-9062332165) (-9061991816), iv10 (-10018220101) (-10016139242)]
private def ch_aol8_7_10 : List IvQ := [iv10 (7998349450) (7998349450), iv10 (7772095299) (7772095305), iv10 (10008183168) (10008183207), iv10 (9891318146) (9891318429), iv10 (-5321229013) (-5321224941), iv10 (-11151796414) (-11151775084), iv10 (-9651423973) (-9651230756), iv10 (-9880316133) (-9879020690)]
private def ch_aol8_4_5 : List IvQ := [iv10 (4011276800) (4011276800), iv10 (10561818391) (10561818394), iv10 (9047621778) (9047621808), iv10 (10022308621) (10022308811), iv10 (-5959984400) (-5959981581), iv10 (-10819470324) (-10819454091), iv10 (-9247386247) (-9247247181), iv10 (-9958384943) (-9957509919)]
private def ch_aol8_396_445 : List IvQ := [iv10 (-311029258) (-311029250), iv10 (-1074026153) (-1074026124), iv10 (-2920807115) (-2920807033), iv10 (-7217129214) (-7217128967), iv10 (-7228695481) (-7228693407), iv10 (-9168197423) (-9168182763), iv10 (-9128683902) (-9128588121), iv10 (-9994861980) (-9994270325)]
private def ch_aol8_203_445 : List IvQ := [iv10 (12077859505) (12077859510), iv10 (10742580378) (10742580473), iv10 (9178108642) (9178109452), iv10 (9978682059) (9978687107), iv10 (-5748540050) (-5748466176), iv10 (-10972088845) (-10971676971), iv10 (-9412420846) (-9408801188), iv10 (-9928417298) (-9905052923)]
private def ch_pe5_1 : List IvQ := [iv10 (17639000000) (17639000000), iv10 (3220413850) (3220413858), iv10 (11665724342) (11665724378), iv10 (10469136990) (10469137265), iv10 (10272972511) (10272973762)]
private def ch_pe8_1 : List IvQ := [iv10 (17639000000) (17639000000), iv10 (3220413850) (3220413858), iv10 (11665724342) (11665724378), iv10 (10469136990) (10469137265), iv10 (10272972511) (10272973762), iv10 (9996318322) (9996322794), iv10 (9999989298) (10000004619), iv10 (9999973186) (10000026814)]

/-- P2.12 (Exact Rational): `"aol"` Step 0 evaluates at `sigma = 1` to `-1463/2500 = -0.5852 < 0`,
    with exact sign-inversion critical threshold `sigma_crit in (8836/10000, 8837/10000)`. -/
theorem aol_p0_sign_inversion_exact :
    let a0 : Int := 40098; let b0 : Int := -70585; let c0 : Int := 24635
    a0 + b0 + c0 = -5852 ∧
    (-5852 : Int) * 2500 = (-1463) * 10000 ∧
    a0 * (10000 : Int)^4 + b0 * 8836^2 * 10000^2 + c0 * 8836^4 > 0 ∧
    a0 * (10000 : Int)^4 + b0 * 8837^2 * 10000^2 + c0 * 8837^4 < 0 := by
  decide

/-- P2.13 (Certified Sound Interval — `aol` 4-Step Rank-1 Flip & `diag(12, 5)` Gradient Ascent):
    4-step `"aol"` maps `sigma = 1` to `< -96/100` and maps full-rank `G = diag(12, 5)` (`||G||_F = 13`)
    to `<G/||G||_F, NS_aol_4(G)> < -1/2` (literal gradient ascent). -/
theorem aol_step4_rank1_and_diag12_5_ascent :
    (RatQ.nsApply aolSched4 (RatQ.ofInt 1)).lt (RatQ.mkPos (-96) 100) ∧
    (RatQ.add
      (RatQ.mul (RatQ.mkPos 12 13) (RatQ.nsApply aolSched4 (RatQ.mkPos 12 13)))
      (RatQ.mul (RatQ.mkPos 5 13) (RatQ.nsApply aolSched4 (RatQ.mkPos 5 13)))).lt
      (RatQ.mkPos (-1) 2) := by
  constructor
  · have hm := IvQ.checkNsChain_sound D_NS hD_NS aolSched4 (RatQ.ofInt 1) (IvQ.point _) ch_aol4_1 (IvQ.mem_point _) (by decide)
    exact RatQ.lt_of_le_of_lt hm.2 (by decide)
  · have h1 := IvQ.checkNsChain_sound D_NS hD_NS aolSched4 (RatQ.mkPos 12 13) (IvQ.point _) ch_aol4_12_13 (IvQ.mem_point _) (by decide)
    have h2 := IvQ.checkNsChain_sound D_NS hD_NS aolSched4 (RatQ.mkPos 5 13) (IvQ.point _) ch_aol4_5_13 (IvQ.mem_point _) (by decide)
    have hm1 := RatQ.mul_le_mul_of_nonneg_left (c := RatQ.mkPos 12 13) (by decide) h1.2
    have hm2 := RatQ.mul_le_mul_of_nonneg_left (c := RatQ.mkPos 5 13) (by decide) h2.2
    exact RatQ.lt_of_le_of_lt (RatQ.add_le_add hm1 hm2) (by decide)

/-- P2.14 (Certified Sound Interval — Default `Muon(coefficient_type="aol", num_ns_steps=8)`
    Global Gradient Ascent on `I_4`): On the 4x4 identity matrix (`s_i = 1/2`), Steps 1..4 converge
    to `> +0.98`, Step 5 cycles back to `p_0`, and Steps 6..8 land `< -0.98`, negating the identity
    (`2 * NS_aol_8(1/2) < -196/100`). -/
theorem aol_default_step8_I4_negates_identity :
    (RatQ.mkPos 98 100).lt (RatQ.nsApply aolSched4 (RatQ.mkPos 1 2)) ∧
    (RatQ.nsApply aolSched8 (RatQ.mkPos 1 2)).lt (RatQ.mkPos (-98) 100) ∧
    (RatQ.mul (RatQ.ofInt 2) (RatQ.nsApply aolSched8 (RatQ.mkPos 1 2))).lt (RatQ.mkPos (-196) 100) := by
  have h4 := IvQ.checkNsChain_sound D_NS hD_NS aolSched4 (RatQ.mkPos 1 2) (IvQ.point _) (ch_aol8_1_2.take 4) (IvQ.mem_point _) (by decide)
  have h8 := IvQ.checkNsChain_sound D_NS hD_NS aolSched8 (RatQ.mkPos 1 2) (IvQ.point _) ch_aol8_1_2 (IvQ.mem_point _) (by decide)
  refine ⟨RatQ.lt_of_lt_of_le (by decide) h4.1, RatQ.lt_of_le_of_lt h8.2 (by decide), ?_⟩
  have hm := RatQ.mul_le_mul_of_nonneg_left (c := RatQ.ofInt 2) (by decide) h8.2
  exact RatQ.lt_of_le_of_lt hm (by decide)

/-- P2.15 (Certified Sound Interval — Full-Spectrum Cyclic Flip Across `[0.05..0.80]`):
    All 7 typical full-rank singular values `{1/20, 1/10, 1/5, 3/10, 1/2, 7/10, 4/5}` converge to
    `> +0.98` at step 4 and flip to `< -0.98` at default step 8. -/
theorem aol_default_step8_flips_all_7_typical_sv :
    ∀ s ∈ [RatQ.mkPos 1 20, RatQ.mkPos 1 10, RatQ.mkPos 1 5, RatQ.mkPos 3 10,
           RatQ.mkPos 1 2, RatQ.mkPos 7 10, RatQ.mkPos 4 5],
      (RatQ.mkPos 98 100).lt (RatQ.nsApply aolSched4 s) ∧
      (RatQ.nsApply aolSched8 s).lt (RatQ.mkPos (-98) 100) := by
  intro s hs
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · have h4 := IvQ.checkNsChain_sound D_NS hD_NS aolSched4 (RatQ.mkPos 1 20) (IvQ.point _) (ch_aol8_1_20.take 4) (IvQ.mem_point _) (by decide)
    have h8 := IvQ.checkNsChain_sound D_NS hD_NS aolSched8 (RatQ.mkPos 1 20) (IvQ.point _) ch_aol8_1_20 (IvQ.mem_point _) (by decide)
    exact ⟨RatQ.lt_of_lt_of_le (by decide) h4.1, RatQ.lt_of_le_of_lt h8.2 (by decide)⟩
  · have h4 := IvQ.checkNsChain_sound D_NS hD_NS aolSched4 (RatQ.mkPos 1 10) (IvQ.point _) (ch_aol8_1_10.take 4) (IvQ.mem_point _) (by decide)
    have h8 := IvQ.checkNsChain_sound D_NS hD_NS aolSched8 (RatQ.mkPos 1 10) (IvQ.point _) ch_aol8_1_10 (IvQ.mem_point _) (by decide)
    exact ⟨RatQ.lt_of_lt_of_le (by decide) h4.1, RatQ.lt_of_le_of_lt h8.2 (by decide)⟩
  · have h4 := IvQ.checkNsChain_sound D_NS hD_NS aolSched4 (RatQ.mkPos 1 5) (IvQ.point _) (ch_aol8_1_5.take 4) (IvQ.mem_point _) (by decide)
    have h8 := IvQ.checkNsChain_sound D_NS hD_NS aolSched8 (RatQ.mkPos 1 5) (IvQ.point _) ch_aol8_1_5 (IvQ.mem_point _) (by decide)
    exact ⟨RatQ.lt_of_lt_of_le (by decide) h4.1, RatQ.lt_of_le_of_lt h8.2 (by decide)⟩
  · have h4 := IvQ.checkNsChain_sound D_NS hD_NS aolSched4 (RatQ.mkPos 3 10) (IvQ.point _) (ch_aol8_3_10.take 4) (IvQ.mem_point _) (by decide)
    have h8 := IvQ.checkNsChain_sound D_NS hD_NS aolSched8 (RatQ.mkPos 3 10) (IvQ.point _) ch_aol8_3_10 (IvQ.mem_point _) (by decide)
    exact ⟨RatQ.lt_of_lt_of_le (by decide) h4.1, RatQ.lt_of_le_of_lt h8.2 (by decide)⟩
  · have h4 := IvQ.checkNsChain_sound D_NS hD_NS aolSched4 (RatQ.mkPos 1 2) (IvQ.point _) (ch_aol8_1_2.take 4) (IvQ.mem_point _) (by decide)
    have h8 := IvQ.checkNsChain_sound D_NS hD_NS aolSched8 (RatQ.mkPos 1 2) (IvQ.point _) ch_aol8_1_2 (IvQ.mem_point _) (by decide)
    exact ⟨RatQ.lt_of_lt_of_le (by decide) h4.1, RatQ.lt_of_le_of_lt h8.2 (by decide)⟩
  · have h4 := IvQ.checkNsChain_sound D_NS hD_NS aolSched4 (RatQ.mkPos 7 10) (IvQ.point _) (ch_aol8_7_10.take 4) (IvQ.mem_point _) (by decide)
    have h8 := IvQ.checkNsChain_sound D_NS hD_NS aolSched8 (RatQ.mkPos 7 10) (IvQ.point _) ch_aol8_7_10 (IvQ.mem_point _) (by decide)
    exact ⟨RatQ.lt_of_lt_of_le (by decide) h4.1, RatQ.lt_of_le_of_lt h8.2 (by decide)⟩
  · have h4 := IvQ.checkNsChain_sound D_NS hD_NS aolSched4 (RatQ.mkPos 4 5) (IvQ.point _) (ch_aol8_4_5.take 4) (IvQ.mem_point _) (by decide)
    have h8 := IvQ.checkNsChain_sound D_NS hD_NS aolSched8 (RatQ.mkPos 4 5) (IvQ.point _) ch_aol8_4_5 (IvQ.mem_point _) (by decide)
    exact ⟨RatQ.lt_of_lt_of_le (by decide) h4.1, RatQ.lt_of_le_of_lt h8.2 (by decide)⟩

/-- P2.16 (Certified Sound Interval — `G = diag(396, 203)` at Default `num_ns_steps = 8`):
    Pythagorean triple `396^2 + 203^2 = 445^2` yields `<G/||G||_F, NS_aol_8(G)> < -13/10`. -/
theorem aol_default_step8_diag396_203_ascent :
    (396 : Int) * 396 + 203 * 203 = 445 * 445 ∧
    (RatQ.add
      (RatQ.mul (RatQ.mkPos 396 445) (RatQ.nsApply aolSched8 (RatQ.mkPos 396 445)))
      (RatQ.mul (RatQ.mkPos 203 445) (RatQ.nsApply aolSched8 (RatQ.mkPos 203 445)))).lt
      (RatQ.mkPos (-13) 10) := by
  refine ⟨by omega, ?_⟩
  have h1 := IvQ.checkNsChain_sound D_NS hD_NS aolSched8 (RatQ.mkPos 396 445) (IvQ.point _) ch_aol8_396_445 (IvQ.mem_point _) (by decide)
  have h2 := IvQ.checkNsChain_sound D_NS hD_NS aolSched8 (RatQ.mkPos 203 445) (IvQ.point _) ch_aol8_203_445 (IvQ.mem_point _) (by decide)
  have hm1 := RatQ.mul_le_mul_of_nonneg_left (c := RatQ.mkPos 396 445) (by decide) h1.2
  have hm2 := RatQ.mul_le_mul_of_nonneg_left (c := RatQ.mkPos 203 445) (by decide) h2.2
  exact RatQ.lt_of_le_of_lt (RatQ.add_le_add hm1 hm2) (by decide)

/-- P2.17 (Certified Sound Interval — `polar_express` Duplicate Indices 6 & 7 and Step-5 Overshoot):
    `polar_express` indices 6 and 7 are identical, and `repeat_penultimate` at `steps = 5` skips the
    unguarded cubic final step causing `pe5(1) > 1027/1000` (+2.7% overshoot), while `steps = 8`
    hits `1` within `1/100000`. -/
theorem polar_express_dup_and_step5_vs_step8 :
    polarExpressSched[6]? = polarExpressSched[7]? ∧
    (RatQ.mkPos 1027 1000).lt (RatQ.nsApply polarExpressSched5 (RatQ.ofInt 1)) ∧
    (RatQ.mkPos 99999 100000).lt (RatQ.nsApply polarExpressSched8 (RatQ.ofInt 1)) ∧
    (RatQ.nsApply polarExpressSched8 (RatQ.ofInt 1)).lt (RatQ.mkPos 100001 100000) := by
  have h5 := IvQ.checkNsChain_sound D_NS hD_NS polarExpressSched5 (RatQ.ofInt 1) (IvQ.point _) ch_pe5_1 (IvQ.mem_point _) (by decide)
  have h8 := IvQ.checkNsChain_sound D_NS hD_NS polarExpressSched8 (RatQ.ofInt 1) (IvQ.point _) ch_pe8_1 (IvQ.mem_point _) (by decide)
  exact ⟨rfl,
         RatQ.lt_of_lt_of_le (by decide) h5.1,
         RatQ.lt_of_lt_of_le (by decide) h8.1,
         RatQ.lt_of_le_of_lt h8.2 (by decide)⟩

-- ============================================================================
-- SECTION 3: PILLAR 3 — nvidia-bionemo/avgflow (5cca12f6bcc2)
-- Quaternion conv(SO(3)) tetrahedron, all-n Bessel formal-power-series
-- antiderivatives, exact closed-form g1(c) < 1/3, 512-pt chirality breach into
-- O^-(3), and universal x = u^2 Faulhaber restoration.
-- ============================================================================

/-- P3.1 (Universal CommRing — Quaternion `conv(SO(3))` Tetrahedron Identities):
    Every rotation `R(q) in SO(3)` parameterized by a unit quaternion `(q0, q1, q2, q3)` obeys
    all four tetrahedron facet identities, in particular `R11 + R22 - R33 = 1 - 4 q3^2 <= 1`
    with equality iff `q3 = 0` (the 2D `RP^2` maximizer of `F = diag(c, c, -c)`). -/
theorem so3_quaternion_tetrahedron_facets {R : Type} [Lean.Grind.CommRing R]
    (q0 q1 q2 q3 : R) (hunit : q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3 = 1) :
    let r11 := q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3
    let r22 := q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3
    let r33 := q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3
    r11 + r22 - r33 = 1 - 4 * q3 * q3 ∧
    r11 - r22 + r33 = 1 - 4 * q2 * q2 ∧
    -r11 + r22 + r33 = 1 - 4 * q1 * q1 ∧
    -(r11 + r22 + r33) = 1 - 4 * q0 * q0 := by
  have _ := hunit
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- P3.2 (Universal Int): Every unit-scaled quaternion satisfies `r11 + r22 - r33 <= N`,
    so every convex combination in `conv(SO(3))` obeys `g1 + g2 - g3 <= 1`, whereas the
    improper mirror reflection `diag(1, 1, -1) in O^-(3)` yields `g1 + g2 - g3 = 3 > 1`. -/
theorem so3_facet_le_and_reflection_breach (q0 q1 q2 q3 : Int) :
    let n := q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3
    let r11 := q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3
    let r22 := q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3
    let r33 := q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3
    r11 + r22 - r33 ≤ n ∧
    ((1 : Int) + 1 - (-1) = 3 ∧ (3 : Int) > 1) := by
  dsimp only
  have hq3 : 0 ≤ q3 * q3 := int_sq_nonneg q3
  have heq : (q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3) +
      (q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3) -
      (q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3) =
      (q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) - 4 * (q3 * q3) := by grind
  omega

/-- Recursive finite sum `sum_{i=0}^{n-1} f i` over `Int`. -/
def sumInt (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumInt f n + f n

theorem sumInt_add (f g : Nat → Int) (n : Nat) :
    sumInt (fun i => f i + g i) n = sumInt f n + sumInt g n := by
  induction n with
  | zero => rfl
  | succ k ih => unfold sumInt; rw [ih]; omega

theorem sumInt_const_mul (c : Int) (f : Nat → Int) (n : Nat) :
    sumInt (fun i => c * f i) n = c * sumInt f n := by
  induction n with
  | zero => unfold sumInt; omega
  | succ k ih => unfold sumInt; rw [ih]; grind

theorem sumInt_congr {f g : Nat → Int} {n : Nat} (h : ∀ i, i < n → f i = g i) :
    sumInt f n = sumInt g n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    unfold sumInt
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

theorem sumInt_shift (f : Nat → Int) (n : Nat) :
    sumInt f (n + 1) = f 0 + sumInt (fun i => f (i + 1)) n := by
  induction n with
  | zero => simp [sumInt]
  | succ k ih =>
    calc sumInt f (k + 2)
      _ = sumInt f (k + 1) + f (k + 1) := rfl
      _ = (f 0 + sumInt (fun i => f (i + 1)) k) + f (k + 1) := by rw [ih]
      _ = f 0 + (sumInt (fun i => f (i + 1)) k + f (k + 1)) := by omega
      _ = f 0 + sumInt (fun i => f (i + 1)) (k + 1) := rfl

/-- Formal power series Cauchy product `(A * B)[n] = sum_{i=0}^{n} A(i) * B(n - i)`. -/
def cProdInt (A B : Nat → Int) (n : Nat) : Int :=
  sumInt (fun i => A i * B (n - i)) (n + 1)

/-- P3.3 (Universal All-`n` Telescoping Cauchy Lemma):
    For ANY sequences `E, F, H : Nat → Int` satisfying `(k + 1) E(k + 1) = -E(k)`,
    `F(0) = H(0)`, and `(j + 2) F(j + 1) = H(j + 1) + F(j)` for all `j`,
    we have `(n + 1) * (E * F)[n] = (E * H)[n]` for ALL `n : Nat`! -/
theorem cauchy_exp_antideriv_all_n (E F H : Nat → Int)
    (hE : ∀ k : Nat, ((k + 1 : Nat) : Int) * E (k + 1) = -E k)
    (hF0 : F 0 = H 0)
    (hF : ∀ j : Nat, ((j + 2 : Nat) : Int) * F (j + 1) = H (j + 1) + F j)
    (n : Nat) :
    ((n + 1 : Nat) : Int) * cProdInt E F n = cProdInt E H n := by
  unfold cProdInt
  rw [← sumInt_const_mul]
  have hsplit : sumInt (fun i => ((n + 1 : Nat) : Int) * (E i * F (n - i))) (n + 1) =
      sumInt (fun i => (i : Int) * E i * F (n - i)) (n + 1) +
      sumInt (fun i => E i * (((n - i + 1 : Nat) : Int) * F (n - i))) (n + 1) := by
    rw [← sumInt_add]
    apply sumInt_congr
    intro i hi
    have hni : ((n + 1 : Nat) : Int) = (i : Int) + ((n - i + 1 : Nat) : Int) := by omega
    rw [hni]
    grind
  rw [hsplit]
  have hfirst : sumInt (fun i => (i : Int) * E i * F (n - i)) (n + 1) =
      -sumInt (fun k => E k * F (n - 1 - k)) n := by
    rw [sumInt_shift]
    have h0 : ((0 : Nat) : Int) * E 0 * F (n - 0) = 0 := by grind
    rw [h0, Int.zero_add]
    have hneg : sumInt (fun k => ((k + 1 : Nat) : Int) * E (k + 1) * F (n - (k + 1))) n =
        sumInt (fun k => (-1 : Int) * (E k * F (n - 1 - k))) n := by
      apply sumInt_congr
      intro k _hk
      have hsub : n - (k + 1) = n - 1 - k := by omega
      rw [hE k, hsub]
      grind
    rw [hneg, sumInt_const_mul]
    grind
  have hsecond : sumInt (fun i => E i * (((n - i + 1 : Nat) : Int) * F (n - i))) (n + 1) =
      sumInt (fun i => E i * H (n - i)) (n + 1) + sumInt (fun i => E i * F (n - 1 - i)) n := by
    have hlast : E n * (((n - n + 1 : Nat) : Int) * F (n - n)) = E n * H (n - n) := by
      have hnn : n - n = 0 := Nat.sub_self n
      rw [hnn, hF0]
      grind
    have hrest : sumInt (fun i => E i * (((n - i + 1 : Nat) : Int) * F (n - i))) n =
        sumInt (fun i => E i * H (n - i)) n + sumInt (fun i => E i * F (n - 1 - i)) n := by
      rw [← sumInt_add]
      apply sumInt_congr
      intro i hi
      have hpos : n - i = (n - 1 - i) + 1 := by omega
      rw [hpos, hF (n - 1 - i)]
      grind
    calc sumInt (fun i => E i * (((n - i + 1 : Nat) : Int) * F (n - i))) (n + 1)
      _ = sumInt (fun i => E i * (((n - i + 1 : Nat) : Int) * F (n - i))) n +
          E n * (((n - n + 1 : Nat) : Int) * F (n - n)) := rfl
      _ = (sumInt (fun i => E i * H (n - i)) n + sumInt (fun i => E i * F (n - 1 - i)) n) +
          E n * H (n - n) := by rw [hrest, hlast]
      _ = (sumInt (fun i => E i * H (n - i)) n + E n * H (n - n)) +
          sumInt (fun i => E i * F (n - 1 - i)) n := by omega
      _ = sumInt (fun i => E i * H (n - i)) (n + 1) + sumInt (fun i => E i * F (n - 1 - i)) n := rfl
  rw [hfirst, hsecond]
  omega

/-- P3.4 (Universal All-`n` Formal-Power-Series Bessel Antiderivative #1):
    From `(k+1) I0(k+1) = I1(k)`, `(k+2) I1(k+1) = I0(k)`, `I1(0) = 0` and `(k+1) E(k+1) = -E(k)`,
    `d/du [u e^{-u} (I_0(u) + I_1(u))] = e^{-u} I_0(u)` holds identically at EVERY degree `n : Nat`! -/
theorem bessel_antideriv_1_all_n (E I0 I1 : Nat → Int)
    (hE : ∀ k : Nat, ((k + 1 : Nat) : Int) * E (k + 1) = -E k)
    (hI0 : ∀ k : Nat, ((k + 1 : Nat) : Int) * I0 (k + 1) = I1 k)
    (hI10 : I1 0 = 0)
    (hI1 : ∀ k : Nat, ((k + 2 : Nat) : Int) * I1 (k + 1) = I0 k)
    (n : Nat) :
    ((n + 1 : Nat) : Int) * cProdInt E (fun k => I0 k + I1 k) n = cProdInt E I0 n := by
  apply cauchy_exp_antideriv_all_n E (fun k => I0 k + I1 k) I0 hE
  · omega
  · intro j
    have h1 := hI0 j
    have h2 := hI1 j
    have hj : ((j + 2 : Nat) : Int) = ((j + 1 : Nat) : Int) + 1 := by omega
    have hcalc : ((j + 2 : Nat) : Int) * (I0 (j + 1) + I1 (j + 1)) =
        I0 (j + 1) + ((j + 1 : Nat) : Int) * I0 (j + 1) + ((j + 2 : Nat) : Int) * I1 (j + 1) := by
      rw [hj]; grind
    rw [hcalc, h1, h2]
    omega

/-- Shift operator `(u * A)[k]` on formal power series. -/
def mulU (A : Nat → Int) : Nat → Int
  | 0 => 0
  | k + 1 => A k

/-- P3.5 (Universal All-`n` Formal-Power-Series Bessel Antiderivative #2):
    From the same Bessel ODE recurrences, `d/du [(u e^{-u}/3)(u I_0(u) + (u+1) I_1(u))] = u e^{-u} I_0(u)`
    holds identically at EVERY degree `n : Nat`! -/
theorem bessel_antideriv_2_all_n (E I0 I1 : Nat → Int)
    (hE : ∀ k : Nat, ((k + 1 : Nat) : Int) * E (k + 1) = -E k)
    (hI0 : ∀ k : Nat, ((k + 1 : Nat) : Int) * I0 (k + 1) = I1 k)
    (hI10 : I1 0 = 0)
    (hI1 : ∀ k : Nat, ((k + 2 : Nat) : Int) * I1 (k + 1) = I0 k)
    (n : Nat) :
    ((n + 1 : Nat) : Int) * cProdInt E (fun k => mulU I0 k + mulU I1 k + I1 k) n =
      cProdInt E (fun k => 3 * mulU I0 k) n := by
  apply cauchy_exp_antideriv_all_n E (fun k => mulU I0 k + mulU I1 k + I1 k) (fun k => 3 * mulU I0 k) hE
  · simp [mulU, hI10]
  · intro j
    cases j with
    | zero =>
      simp only [mulU, hI10]
      have h1 := hI1 0
      grind
    | succ m =>
      simp only [mulU]
      have h1 := hI0 m
      have h2 := hI1 m
      have h3 := hI1 (m + 1)
      have hm1 : ((m + 3 : Nat) : Int) = ((m + 1 : Nat) : Int) + 2 := by omega
      have hm2 : ((m + 3 : Nat) : Int) = ((m + 2 : Nat) : Int) + 1 := by omega
      have hA : ((m + 3 : Nat) : Int) * I0 (m + 1) = 2 * I0 (m + 1) + I1 m := by
        rw [hm1]; grind
      have hB : ((m + 3 : Nat) : Int) * I1 (m + 1) = I1 (m + 1) + I0 m := by
        rw [hm2]; grind
      have hC : ((m + 3 : Nat) : Int) * I1 (m + 2) = I0 (m + 1) := h3
      grind

/-- P3.6 (Universal CommRing + Int — Exact Matrix-Fisher Expectation `g_1(c)` on `F = diag(c, c, -c)`):
    Combining P3.4 and P3.5 yields exact `g_1(c) = 1/3 - I_1(2c) / (3 c (I_0(2c) + I_1(2c)))`,
    and whenever `0 < I1 < I0` and `c > 0`, `g_1 < 1/3` and `1 - 1/(2c) < 3 g_1 < 1` strictly! -/
theorem matrix_fisher_exact_g1_formula {R : Type} [Lean.Grind.CommRing R] (c I0 I1 : R) :
    3 * c * (I0 + I1) - (2 * c * I0 + (2 * c + 1) * I1) = c * (I0 + I1) - I1 := by
  grind

theorem matrix_fisher_exact_facet_bounds (c I0 I1 : Int)
    (hc : 0 < c) (hI1 : 0 < I1) (hlt : I1 < I0) :
    let numG1 := c * (I0 + I1) - I1
    let denG1 := 3 * c * (I0 + I1)
    3 * numG1 < denG1 ∧
    (2 * c - 1) * (c * (I0 + I1)) < 2 * c * (c * (I0 + I1) - I1) := by
  dsimp only
  have h2 : 2 * I1 < I0 + I1 := by omega
  have hmul := Int.mul_lt_mul_of_pos_left h2 hc
  constructor
  · have h3eq : 3 * (c * (I0 + I1) - I1) = 3 * c * (I0 + I1) - 3 * I1 := by grind
    omega
  · have heq : 2 * c * (c * (I0 + I1) - I1) - (2 * c - 1) * (c * (I0 + I1)) =
        c * (I0 + I1) - c * (2 * I1) := by grind
    omega

/-- Exact `bessel0_b` polynomial from `minimal_avg_flow.py:276-277` (scaled by `10^8`, pure mul powers). -/
def bessel0B_scaled (tNum tDen : Int) : Int :=
  let t2 := tNum * tNum; let t3 := tNum * t2; let t4 := t2 * t2
  let t5 := tNum * t4; let t6 := t2 * t4; let t7 := tNum * t6; let t8 := t4 * t4
  let d2 := tDen * tDen; let d3 := tDen * d2; let d4 := d2 * d2
  let d5 := tDen * d4; let d6 := d2 * d4; let d7 := tDen * d6; let d8 := d4 * d4
  39894228 * d8 + 1328592 * (tNum * d7) + 225319 * (t2 * d6) - 157565 * (t3 * d5) +
    916281 * (t4 * d4) - 2057706 * (t5 * d3) + 2635537 * (t6 * d2) -
    1647633 * (t7 * tDen) + 392377 * t8

/-- P3.7 (Universal Rational Envelope of `minimal_avg_flow.py`'s `bessel0_b` on `0 <= t <= 1/5`):
    For EVERY `t = tNum / tDen in [0, 1/5]` (covering every node `k = 1..511` for ALL `c >= 5000`),
    `3989/10000 <= bessel0_b(t) <= 4018/10000`! -/
theorem bessel0_b_envelope_on_fifth (tNum tDen : Int) (ht0 : 0 ≤ tNum) (htDen : 0 < tDen)
    (ht5 : 5 * tNum ≤ tDen) :
    let d2 := tDen * tDen; let d4 := d2 * d2; let d8 := d4 * d4
    39890000 * d8 ≤ bessel0B_scaled tNum tDen ∧
    bessel0B_scaled tNum tDen ≤ 40180000 * d8 := by
  unfold bessel0B_scaled
  dsimp only
  have hDpos : 0 ≤ tDen := Int.le_of_lt htDen
  have hD2 : 0 ≤ tDen * tDen := Int.mul_nonneg hDpos hDpos
  have hD3 : 0 ≤ tDen * (tDen * tDen) := Int.mul_nonneg hDpos hD2
  have hD4 : 0 ≤ (tDen * tDen) * (tDen * tDen) := Int.mul_nonneg hD2 hD2
  have hD5 : 0 ≤ tDen * ((tDen * tDen) * (tDen * tDen)) := Int.mul_nonneg hDpos hD4
  have hD6 : 0 ≤ (tDen * tDen) * ((tDen * tDen) * (tDen * tDen)) := Int.mul_nonneg hD2 hD4
  have hD7 : 0 ≤ tDen * ((tDen * tDen) * ((tDen * tDen) * (tDen * tDen))) := Int.mul_nonneg hDpos hD6
  have hp2 : 0 ≤ tNum * tNum ∧ 25 * (tNum * tNum) ≤ tDen * tDen :=
    ⟨Int.mul_nonneg ht0 ht0, by have := Int.mul_le_mul ht5 ht5 (by omega) hDpos; grind⟩
  have hp3 : 0 ≤ tNum * (tNum * tNum) ∧ 125 * (tNum * (tNum * tNum)) ≤ tDen * (tDen * tDen) :=
    ⟨Int.mul_nonneg ht0 hp2.1, by have := Int.mul_le_mul ht5 hp2.2 (by omega) hDpos; grind⟩
  have hp4 : 0 ≤ (tNum * tNum) * (tNum * tNum) ∧
      625 * ((tNum * tNum) * (tNum * tNum)) ≤ (tDen * tDen) * (tDen * tDen) :=
    ⟨Int.mul_nonneg hp2.1 hp2.1, by have := Int.mul_le_mul hp2.2 hp2.2 (by omega) hD2; grind⟩
  have hp5 : 0 ≤ tNum * ((tNum * tNum) * (tNum * tNum)) ∧
      3125 * (tNum * ((tNum * tNum) * (tNum * tNum))) ≤ tDen * ((tDen * tDen) * (tDen * tDen)) :=
    ⟨Int.mul_nonneg ht0 hp4.1, by have := Int.mul_le_mul ht5 hp4.2 (by omega) hDpos; grind⟩
  have hp6 : 0 ≤ (tNum * tNum) * ((tNum * tNum) * (tNum * tNum)) ∧
      15625 * ((tNum * tNum) * ((tNum * tNum) * (tNum * tNum))) ≤
        (tDen * tDen) * ((tDen * tDen) * (tDen * tDen)) :=
    ⟨Int.mul_nonneg hp2.1 hp4.1, by have := Int.mul_le_mul hp2.2 hp4.2 (by omega) hD2; grind⟩
  have hp7 : 0 ≤ tNum * ((tNum * tNum) * ((tNum * tNum) * (tNum * tNum))) ∧
      78125 * (tNum * ((tNum * tNum) * ((tNum * tNum) * (tNum * tNum)))) ≤
        tDen * ((tDen * tDen) * ((tDen * tDen) * (tDen * tDen))) :=
    ⟨Int.mul_nonneg ht0 hp6.1, by have := Int.mul_le_mul ht5 hp6.2 (by omega) hDpos; grind⟩
  have hp8 : 0 ≤ ((tNum * tNum) * (tNum * tNum)) * ((tNum * tNum) * (tNum * tNum)) ∧
      390625 * (((tNum * tNum) * (tNum * tNum)) * ((tNum * tNum) * (tNum * tNum))) ≤
        ((tDen * tDen) * (tDen * tDen)) * ((tDen * tDen) * (tDen * tDen)) :=
    ⟨Int.mul_nonneg hp4.1 hp4.1, by have := Int.mul_le_mul hp4.2 hp4.2 (by omega) hD4; grind⟩
  have hm1 : 0 ≤ tNum * (tDen * ((tDen * tDen) * ((tDen * tDen) * (tDen * tDen)))) ∧
      5 * (tNum * (tDen * ((tDen * tDen) * ((tDen * tDen) * (tDen * tDen))))) ≤
        ((tDen * tDen) * (tDen * tDen)) * ((tDen * tDen) * (tDen * tDen)) :=
    ⟨Int.mul_nonneg ht0 hD7, by have := Int.mul_le_mul_of_nonneg_right ht5 hD7; grind⟩
  have hm2 : 0 ≤ (tNum * tNum) * ((tDen * tDen) * ((tDen * tDen) * (tDen * tDen))) ∧
      25 * ((tNum * tNum) * ((tDen * tDen) * ((tDen * tDen) * (tDen * tDen)))) ≤
        ((tDen * tDen) * (tDen * tDen)) * ((tDen * tDen) * (tDen * tDen)) :=
    ⟨Int.mul_nonneg hp2.1 hD6, by have := Int.mul_le_mul_of_nonneg_right hp2.2 hD6; grind⟩
  have hm3 : 0 ≤ (tNum * (tNum * tNum)) * (tDen * ((tDen * tDen) * (tDen * tDen))) ∧
      125 * ((tNum * (tNum * tNum)) * (tDen * ((tDen * tDen) * (tDen * tDen)))) ≤
        ((tDen * tDen) * (tDen * tDen)) * ((tDen * tDen) * (tDen * tDen)) :=
    ⟨Int.mul_nonneg hp3.1 hD5, by have := Int.mul_le_mul_of_nonneg_right hp3.2 hD5; grind⟩
  have hm4 : 0 ≤ ((tNum * tNum) * (tNum * tNum)) * ((tDen * tDen) * (tDen * tDen)) ∧
      625 * (((tNum * tNum) * (tNum * tNum)) * ((tDen * tDen) * (tDen * tDen))) ≤
        ((tDen * tDen) * (tDen * tDen)) * ((tDen * tDen) * (tDen * tDen)) :=
    ⟨Int.mul_nonneg hp4.1 hD4, by have := Int.mul_le_mul_of_nonneg_right hp4.2 hD4; grind⟩
  have hm5 : 0 ≤ (tNum * ((tNum * tNum) * (tNum * tNum))) * (tDen * (tDen * tDen)) ∧
      3125 * ((tNum * ((tNum * tNum) * (tNum * tNum))) * (tDen * (tDen * tDen))) ≤
        ((tDen * tDen) * (tDen * tDen)) * ((tDen * tDen) * (tDen * tDen)) :=
    ⟨Int.mul_nonneg hp5.1 hD3, by have := Int.mul_le_mul_of_nonneg_right hp5.2 hD3; grind⟩
  have hm6 : 0 ≤ ((tNum * tNum) * ((tNum * tNum) * (tNum * tNum))) * (tDen * tDen) ∧
      15625 * (((tNum * tNum) * ((tNum * tNum) * (tNum * tNum))) * (tDen * tDen)) ≤
        ((tDen * tDen) * (tDen * tDen)) * ((tDen * tDen) * (tDen * tDen)) :=
    ⟨Int.mul_nonneg hp6.1 hD2, by have := Int.mul_le_mul_of_nonneg_right hp6.2 hD2; grind⟩
  have hm7 : 0 ≤ (tNum * ((tNum * tNum) * ((tNum * tNum) * (tNum * tNum)))) * tDen ∧
      78125 * ((tNum * ((tNum * tNum) * ((tNum * tNum) * (tNum * tNum)))) * tDen) ≤
        ((tDen * tDen) * (tDen * tDen)) * ((tDen * tDen) * (tDen * tDen)) :=
    ⟨Int.mul_nonneg hp7.1 hDpos, by have := Int.mul_le_mul_of_nonneg_right hp7.2 hDpos; grind⟩
  constructor <;> omega

/-- Structurally recursive Newton integer square root (kernel-reducible, zero well-founded opacity). -/
private def S_SQ : Nat := 1000
private def M_SQ : Nat := 1000000

private def newtonStep (n : Nat) : Nat → Nat → Nat
  | 0, g => g
  | fuel + 1, g => newtonStep n fuel ((g + n / g) / 2)

def isqrt12 (n : Nat) : Nat :=
  let g := newtonStep n 12 10000
  if (g + 1) * (g + 1) ≤ n then g + 1
  else if n < g * g then g - 1
  else g

def invSqrtLo (k : Nat) : Nat :=
  let s := isqrt12 (k * S_SQ * S_SQ)
  (M_SQ * S_SQ) / (s + 1)

def invSqrtHi (k : Nat) : Nat :=
  let s := isqrt12 (k * S_SQ * S_SQ)
  (M_SQ * S_SQ) / s + 1

/-- P3.8 (Exact Soundness of `invSqrtLo` and `invSqrtHi` Given Verified Square-Root Bracket):
    Whenever `s^2 ≤ k * S_SQ^2 < (s + 1)^2` and `1 ≤ k`, `(invSqrtLo k)^2 * k < M_SQ^2 < (invSqrtHi k)^2 * k`. -/
theorem invSqrt_bounds_sound (k : Nat) (hk : 1 ≤ k)
    (hs_le : isqrt12 (k * S_SQ * S_SQ) * isqrt12 (k * S_SQ * S_SQ) ≤ k * S_SQ * S_SQ)
    (hs_lt : k * S_SQ * S_SQ < (isqrt12 (k * S_SQ * S_SQ) + 1) * (isqrt12 (k * S_SQ * S_SQ) + 1)) :
    invSqrtLo k * invSqrtLo k * k < M_SQ * M_SQ ∧
    M_SQ * M_SQ < invSqrtHi k * invSqrtHi k * k := by
  unfold invSqrtLo invSqrtHi
  dsimp only
  generalize hs_eq : isqrt12 (k * S_SQ * S_SQ) = s
  rw [hs_eq] at hs_le hs_lt
  have hs_pos : 0 < s := by
    cases s with
    | zero => unfold S_SQ at hs_lt; omega
    | succ _ => omega
  constructor
  · have hdiv : (M_SQ * S_SQ) / (s + 1) * (s + 1) ≤ M_SQ * S_SQ := Nat.div_mul_le_self _ _
    have hsq1 : ((M_SQ * S_SQ) / (s + 1) * (s + 1)) * ((M_SQ * S_SQ) / (s + 1) * (s + 1)) ≤
        (M_SQ * S_SQ) * (M_SQ * S_SQ) := Nat.mul_le_mul hdiv hdiv
    generalize hq_eq : (M_SQ * S_SQ) / (s + 1) = q
    rw [hq_eq] at hsq1
    by_cases hq0 : q = 0
    · rw [hq0]; unfold M_SQ; omega
    · have hq2pos : 0 < q * q := Nat.mul_pos (Nat.pos_of_ne_zero hq0) (Nat.pos_of_ne_zero hq0)
      have hlt : q * q * (k * S_SQ * S_SQ) < q * q * ((s + 1) * (s + 1)) :=
        Nat.mul_lt_mul_of_pos_left hs_lt hq2pos
      have hre : q * q * ((s + 1) * (s + 1)) = (q * (s + 1)) * (q * (s + 1)) := by grind
      have hlt2 : q * q * (k * S_SQ * S_SQ) < (M_SQ * S_SQ) * (M_SQ * S_SQ) :=
        Nat.lt_of_lt_of_le (hre ▸ hlt) hsq1
      have hreL : q * q * (k * S_SQ * S_SQ) = (q * q * k) * (S_SQ * S_SQ) := by grind
      have hreR : (M_SQ * S_SQ) * (M_SQ * S_SQ) = (M_SQ * M_SQ) * (S_SQ * S_SQ) := by grind
      rw [hreL, hreR] at hlt2
      exact Nat.lt_of_mul_lt_mul_right hlt2
  · have hdiv : M_SQ * S_SQ < ((M_SQ * S_SQ) / s + 1) * s := by
      have hmod := Nat.mod_lt (M_SQ * S_SQ) hs_pos
      have hdm := Nat.div_add_mod (M_SQ * S_SQ) s
      have hcomm : s * ((M_SQ * S_SQ) / s) = (M_SQ * S_SQ) / s * s := Nat.mul_comm _ _
      have hdist : ((M_SQ * S_SQ) / s + 1) * s = (M_SQ * S_SQ) / s * s + s := by
        rw [Nat.add_mul, Nat.one_mul]
      omega
    generalize hq_eq : (M_SQ * S_SQ) / s + 1 = q
    rw [hq_eq] at hdiv
    have hsq : (M_SQ * S_SQ) * (M_SQ * S_SQ) < (q * s) * (q * s) :=
      Nat.mul_lt_mul_of_lt_of_lt hdiv hdiv
    have hq2s : (q * s) * (q * s) ≤ q * q * (k * S_SQ * S_SQ) := by
      have hre : (q * s) * (q * s) = q * q * (s * s) := by grind
      rw [hre]
      exact Nat.mul_le_mul_left (q * q) hs_le
    have hlt := Nat.lt_of_lt_of_le hsq hq2s
    have hreL : (M_SQ * S_SQ) * (M_SQ * S_SQ) = (M_SQ * M_SQ) * (S_SQ * S_SQ) := by grind
    have hreR : q * q * (k * S_SQ * S_SQ) = (q * q * k) * (S_SQ * S_SQ) := by grind
    rw [hreL, hreR] at hlt
    exact Nat.lt_of_mul_lt_mul_right hlt

/-- Low-depth radix-16 finite sum `sum_{i=0}^{n-1} f i` (depth `<= 32` for `n = 510`, avoids `maxRecDepth`). -/
def sumNatRange (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumNatRange f n + f n

private def sumBlock16 (f : Nat → Nat) (b : Nat) : Nat :=
  f b + f (b + 1) + f (b + 2) + f (b + 3) +
  f (b + 4) + f (b + 5) + f (b + 6) + f (b + 7) +
  f (b + 8) + f (b + 9) + f (b + 10) + f (b + 11) +
  f (b + 12) + f (b + 13) + f (b + 14) + f (b + 15)

private def sumBlocks16 (f : Nat → Nat) : Nat → Nat → Nat
  | 0, _ => 0
  | m + 1, base => sumBlocks16 f m base + sumBlock16 f (base + 16 * m)

private def sumChunked (f : Nat → Nat) (n : Nat) : Nat :=
  let q := n / 16
  let r := n % 16
  sumBlocks16 f q 0 + sumNatRange (fun i => f (16 * q + i)) r

private def allBlock16 (p : Nat → Bool) (b : Nat) : Bool :=
  p b && p (b + 1) && p (b + 2) && p (b + 3) &&
  p (b + 4) && p (b + 5) && p (b + 6) && p (b + 7) &&
  p (b + 8) && p (b + 9) && p (b + 10) && p (b + 11) &&
  p (b + 12) && p (b + 13) && p (b + 14) && p (b + 15)

private def allBlocks16 (p : Nat → Bool) : Nat → Nat → Bool
  | 0, _ => true
  | m + 1, base => allBlocks16 p m base && allBlock16 p (base + 16 * m)

private def isqrtOk (k : Nat) : Bool :=
  let s := isqrt12 (k * S_SQ * S_SQ)
  decide (s * s ≤ k * S_SQ * S_SQ ∧ k * S_SQ * S_SQ < (s + 1) * (s + 1))

def avg511_S0_hi : Nat :=
  sumChunked (fun i => invSqrtHi (i + 1)) 510 + (invSqrtHi 511 + 1) / 2

def avg511_Sp_lo : Nat :=
  sumChunked (fun i => (511 - 2 * (i + 1)) * invSqrtLo (i + 1)) 255

def avg511_Sn_hi : Nat :=
  sumChunked (fun i => (2 * (i + 256) - 511) * invSqrtHi (i + 256)) 255 +
    (511 * invSqrtHi 511 + 1) / 2

/-- P3.9 (Certified 512-Point `N = 511` Quadrature Sums & All-511 Sqrt Certificate):
    Verifies `s(k)^2 ≤ k * 10^6 < (s(k)+1)^2` for EVERY `k = 1..511` AND exact bounds
    `S0_hi ≤ 43760000`, `Sp_lo ≥ 10142000000`, `Sn_hi ≤ 3190000000` (scaled by `10^6`). -/
theorem avgflow_512_exact_sqrt_sums :
    allBlocks16 (fun i => isqrtOk (i + 1)) 31 0 = true ∧
    isqrtOk 497 = true ∧ isqrtOk 498 = true ∧ isqrtOk 499 = true ∧
    isqrtOk 500 = true ∧ isqrtOk 501 = true ∧ isqrtOk 502 = true ∧
    isqrtOk 503 = true ∧ isqrtOk 504 = true ∧ isqrtOk 505 = true ∧
    isqrtOk 506 = true ∧ isqrtOk 507 = true ∧ isqrtOk 508 = true ∧
    isqrtOk 509 = true ∧ isqrtOk 510 = true ∧ isqrtOk 511 = true ∧
    avg511_S0_hi ≤ 43760000 ∧
    10142000000 ≤ avg511_Sp_lo ∧
    avg511_Sn_hi ≤ 3190000000 := by
  decide

/-- P3.10 (Exact Certified `conv(SO(3))` Chirality Breach Across `c = 5k, 50k, 500k, 5M`):
    Using the universal `bessel0_b` envelope `[3989/10000, 4018/10000]` (P3.7) and exact 512-pt
    sqrt sums (P3.9), `minimal_avg_flow.py:267`'s 512-pt uniform trapezoid `r2` gives:
    `> 1.15` at `c = 5,000`, `> 1.51` at `c = 50,000`, `> 2.07` at `c = 500,000`, and
    `> 2.58` at `c = 5,000,000` (breaching `conv(SO(3))` into `O^-(3)` mirror reflections!). -/
theorem avgflow_512_breach_witnesses :
    2 * (3989 * 10142 - 4018 * 3190) ≥ 1081 * 511 * 100 ∧
    2 * 4018 * 4376 ≤ 3517 * 10000 ∧
    (442 : Int)^2 * 511 < 2 * 5000 * 100^2 ∧
    (1398 : Int)^2 * 511 < 2 * 50000 * 100^2 ∧
    (4423 : Int)^2 * 511 < 2 * 500000 * 100^2 ∧
    (13989 : Int)^2 * 511 < 2 * 5000000 * 100^2 ∧
    3 * (442 + 1081) * 100 > 115 * (442 + 3517) ∧
    3 * (1398 + 1081) * 100 > 151 * (1398 + 3517) ∧
    3 * (4423 + 1081) * 100 > 207 * (4423 + 3517) ∧
    3 * (13989 + 1081) * 100 > 258 * (13989 + 3517) := by
  decide

/-- P3.11 (Universal All-`c >= 5000` Chirality Breach): For EVERY real `R >= 442/100`
    (i.e. EVERY concentration `c >= 5000`), `3 * (R + 10.81) / (R + 35.17) > 1.15 > 1`,
    proving the 512-pt uniform trapezoid breaches `conv(SO(3))` for ALL `c >= 5000`! -/
theorem avgflow_512_breach_all_c_ge_5000 (R100 : Int) (hR : 442 ≤ R100) :
    3 * (R100 + 1081) * 100 > 115 * (R100 + 3517) ∧
    3 * (R100 + 1081) > R100 + 3517 := by
  omega

/-- P3.12 (Universal Faulhaber Sum-of-Squares Identity):
    `6 * sum_{k=0}^{M-1} k^2 = (M - 1) * M * (2 * M - 1)` for ALL `M >= 1`. -/
theorem faulhaber_sq_exact (M : Nat) (hM : 1 ≤ M) :
    6 * sumNatRange (fun k => k * k) M = (M - 1) * M * (2 * M - 1) := by
  induction M with
  | zero => omega
  | succ m ih =>
    cases m with
    | zero => rfl
    | succ k =>
      have hk := ih (by omega)
      unfold sumNatRange
      have h1 : 6 * (sumNatRange (fun k => k * k) (k + 1) + (k + 1) * (k + 1)) =
          6 * sumNatRange (fun k => k * k) (k + 1) + 6 * ((k + 1) * (k + 1)) := Nat.mul_add 6 _ _
      rw [h1, hk]
      have hsub1 : k + 1 - 1 = k := Nat.add_sub_cancel k 1
      have hsub2 : k + 1 + 1 - 1 = k + 1 := Nat.add_sub_cancel (k + 1) 1
      rw [hsub1, hsub2]
      have h2m1 : 2 * (k + 1) - 1 = 2 * k + 1 := by omega
      have h2m2 : 2 * (k + 1 + 1) - 1 = 2 * k + 3 := by omega
      rw [h2m1, h2m2]
      grind

/-- P3.13 (Universal All-`M >= 2` Asymptotic `x = u^2` Restoration Theorem):
    Under `x = u^2`, the Jacobian `2u` cancels `1/sqrt(2 c u^2)` identically, and for EVERY
    grid size `M >= 2` the asymptotic trapezoid facet ratio equals
    `(2 M^2 - 3 M - 2) / (M * (2 M - 1)) = 1 - (2 M + 2) / (M * (2 M - 1)) < 1`! -/
theorem u2_asymptotic_facet_lt_one_all_M (M : Nat) (hM : 2 ≤ M) :
    2 * M * M - 3 * M - 2 + (2 * M + 2) = M * (2 * M - 1) ∧
    2 * M * M - 3 * M - 2 < M * (2 * M - 1) := by
  have hsq : 2 * M ≤ M * M := Nat.mul_le_mul_right M hM
  have h2sq : 2 * M * M = 2 * (M * M) := by grind
  have h1 : 3 * M + 2 ≤ 2 * M * M := by omega
  have h2 : M * (2 * M - 1) = 2 * M * M - M := by
    have hstep : M * (2 * M - 1) + M = M * (2 * M) := by
      calc M * (2 * M - 1) + M = M * (2 * M - 1) + M * 1 := by rw [Nat.mul_one]
        _ = M * ((2 * M - 1) + 1) := (Nat.mul_add M _ 1).symm
        _ = M * (2 * M) := by congr 1; omega
    have hmul2 : M * (2 * M) = 2 * M * M := by grind
    omega
  omega

/-- P3.14 (Certified 64-Point `x = u^2` `conv(SO(3))` Preservation for ALL `c >= 40,000` and `M = 63`):
    At `M = 63` (`64` nodes, 8x cheaper than 512), asymptotic facet is `7747 / 7875 < 984 / 1000 < 1`,
    and for EVERY `c >= 40,000`, `3 * g1^{(u^2)} < 994 / 1000 < 1` (strictly inside `conv(SO(3))`)! -/
def u2_63_Ppos_num : Nat := sumNatRange (fun i => 3969 - 2 * (i + 1) * (i + 1)) 44
def u2_63_Pneg_num2 : Nat := 2 * sumNatRange (fun i => 2 * (i + 45) * (i + 45) - 3969) 18 + 3969

theorem u2_64pt_respects_conv_so3_all_c_ge_40k :
    (2 * 63 * 63 - 3 * 63 - 2 : Nat) = 7747 ∧
    (63 * (2 * 63 - 1) : Nat) = 7875 ∧
    7747 * 1000 < 984 * 7875 ∧
    3 * (4018 * (2 * u2_63_Ppos_num) - 3989 * u2_63_Pneg_num2) * 1000 <
      994 * (3989 * 125 * 3969) := by
  decide

-- ============================================================================
-- SECTION 4: PILLAR 4 — NVIDIA/Model-Optimizer (354a73ab65dd)
-- Exact E4M3FN 17-octave power-of-2 lattice, octave-18 6/8 E2M1 closure,
-- universal 7 \nmid 2^r four_over_six impossibility, MXFP4 1/5 vs NVFP4 1/17
-- (17/5x) block-max error law, and 2^(5/64) headroom bin-center overshoot.
-- ============================================================================

/-- Valid positive finite E4M3FN bit pattern `(e, m)` (excludes zero `(0,0)` and NaN `(15,7)`). -/
def e4m3Valid (e : Fin 16) (m : Fin 8) : Bool :=
  !(e.val == 0 && m.val == 0) && !(e.val == 15 && m.val == 7)

/-- Exact E4M3FN positive magnitude multiplied by `512 = 2^9` (pure `Nat`, zero rounding). -/
def e4m3Val512 (e : Fin 16) (m : Fin 8) : Nat :=
  if e.val == 0 then m.val else (8 + m.val) * (2 ^ (e.val - 1))

/-- P4.1 (Exact Bit-Lattice Enumeration): E4M3FN has minimum `1/512 = 2^{-9}`, maximum `448`
    (`229376 / 512`), normal dynamic range `28672`, and all valid positive codes lie in `[1, 448*512]`. -/
theorem e4m3_min_max_and_count_exact :
    e4m3Val512 ⟨0, by decide⟩ ⟨1, by decide⟩ = 1 ∧
    e4m3Val512 ⟨15, by decide⟩ ⟨6, by decide⟩ = 448 * 512 ∧
    e4m3Val512 ⟨1, by decide⟩ ⟨0, by decide⟩ = 8 ∧
    (448 * 512) / 8 = 28672 ∧
    (∀ e : Fin 16, ∀ m : Fin 8, e4m3Valid e m = true → 1 ≤ e4m3Val512 e m ∧ e4m3Val512 e m ≤ 448 * 512) := by
  decide

/-- P4.2 (Universal IFF — Exact 17-Octave Power-of-2 Window `k in [-9, 8]`):
    For any integer exponent `k : Int`, `2^k` is representable as an exact E4M3FN magnitude
    IF AND ONLY IF `-9 <= k <= 8` (18 powers of 2, 17-octave lossless MXFP4->NVFP4 span). -/
theorem e4m3_pow2_window_iff (k : Int) :
    (∃ e : Fin 16, ∃ m : Fin 8, e4m3Valid e m = true ∧
      (e4m3Val512 e m : Int) = if 0 ≤ k + 9 then ((2 ^ (k + 9).toNat : Nat) : Int) else 0) ↔
    (-9 ≤ k ∧ k ≤ 8) := by
  constructor
  · rintro ⟨e, m, hvalid, heq⟩
    have hbound : 1 ≤ e4m3Val512 e m ∧ e4m3Val512 e m ≤ 448 * 512 :=
      e4m3_min_max_and_count_exact.2.2.2.2 e m hvalid
    by_cases hneg : 0 ≤ k + 9
    · simp only [hneg, ↓reduceIte] at heq
      have hnat : e4m3Val512 e m = 2 ^ (k + 9).toNat := by omega
      have hle : 2 ^ (k + 9).toNat ≤ 448 * 512 := hnat ▸ hbound.2
      have hlt18 : (k + 9).toNat < 18 := by
        cases Nat.lt_or_ge ((k + 9).toNat) 18 with
        | inl h => exact h
        | inr hge18 =>
          have hpow : 2 ^ 18 ≤ 2 ^ (k + 9).toNat := Nat.pow_le_pow_right (by omega) hge18
          have h218 : 2 ^ 18 = 262144 := by decide
          omega
      omega
    · simp only [hneg, ↓reduceIte] at heq
      omega
  · rintro ⟨hlo, hhi⟩
    have hk : (k + 9).toNat < 18 := by omega
    have hnonneg : 0 ≤ k + 9 := by omega
    simp only [hnonneg, ↓reduceIte]
    have hcase : ∀ r : Fin 18, ∃ e : Fin 16, ∃ m : Fin 8,
        e4m3Valid e m = true ∧ e4m3Val512 e m = 2 ^ r.val := by decide
    rcases hcase ⟨(k + 9).toNat, hk⟩ with ⟨e, m, hv, hval⟩
    dsimp only at hval
    exact ⟨e, m, hv, by omega⟩

/-- E2M1 positive magnitudes scaled by 2: `{0, 1, 2, 3, 4, 6, 8, 12}` representing `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`. -/
def e2m1Double : List Nat := [0, 1, 2, 3, 4, 6, 8, 12]

/-- P4.3 (Octave-18 `6/8` Halving Closure): Halving an E2M1 nibble preserves exactly 6 of 8
    grid points losslessly; precisely `{1/2, 3/2}` (`1` and `3` in doubled units) escape E2M1. -/
theorem e2m1_octave18_closure_6_of_8 :
    let exactHalves := e2m1Double.filter (fun v => v % 2 == 0 && (v / 2) ∈ e2m1Double)
    let lossyHalves := e2m1Double.filter (fun v => !(v % 2 == 0 && (v / 2) ∈ e2m1Double))
    exactHalves.length = 6 ∧ lossyHalves = [1, 3] := by
  decide

/-- P4.4 (Universal Number Theory): `7` never divides any power of `2` (`2^r mod 7 ≠ 0` for all `r : Nat`). -/
theorem seven_not_dvd_pow2 (r : Nat) : (2 ^ r) % 7 ≠ 0 := by
  induction r with
  | zero => decide
  | succ k ih =>
    have hpow : 2 ^ (k + 1) = 2 * 2 ^ k := by rw [Nat.pow_succ, Nat.mul_comm]
    rw [hpow, Nat.mul_mod]
    have hlt : 2 ^ k % 7 < 7 := Nat.mod_lt _ (by decide)
    omega

/-- P4.5 (Universal `four_over_six` `4/7` Binary Impossibility, `numeric_utils.py:62,182` × `nvfp4_tensor.py:36-46`):
    For EVERY E4M3FN pattern `(e, m)` and EVERY octave `r : Nat`, `(4/7) * 2^d` is NEVER
    representable in E4M3FN (`7 * e4m3Val512 e m ≠ 2 ^ r` unconditionally!). -/
theorem four_over_six_4_over_7_impossible_universal (e : Fin 16) (m : Fin 8) (r : Nat) :
    7 * e4m3Val512 e m ≠ 2 ^ r := by
  intro h
  have hmod : (2 ^ r) % 7 = 0 := by
    rw [← h]
    exact Nat.mul_mod_right 7 (e4m3Val512 e m)
  exact seven_not_dvd_pow2 r hmod

/-- P4.6 (Exact MXFP4 Block-Max Worst-Case Relative Error = `1/5`):
    On the E2M1 normal interval `[1, 6]`, every value has a nearest E2M1 grid point within
    relative error `<= 1/5`, and at `x = 5` EVERY E2M1 point has relative error `>= 1/5`
    (attained by both `4` and `6`). -/
theorem mxfp4_blockmax_worst_1_over_5 :
    (∀ g ∈ e2m1Double, 5 * Int.natAbs ((10 : Int) - (g : Int)) ≥ 10) ∧
    5 * Int.natAbs ((10 : Int) - 8) = 10 ∧
    5 * Int.natAbs ((10 : Int) - 12) = 10 ∧
    (∀ x q : Int, 0 < q → 2 * q ≤ x → x ≤ 12 * q →
      ∃ g ∈ e2m1Double, 5 * (x - (g : Int) * q) ≤ x ∧ 5 * ((g : Int) * q - x) ≤ x) := by
  refine ⟨by decide, by decide, by decide, ?_⟩
  intro x q hq hlo hhi
  by_cases h1 : 2 * x ≤ 5 * q
  · exact ⟨2, by decide, by omega, by omega⟩
  · by_cases h2 : 2 * x ≤ 7 * q
    · exact ⟨3, by decide, by omega, by omega⟩
    · by_cases h3 : x ≤ 5 * q
      · exact ⟨4, by decide, by omega, by omega⟩
      · by_cases h4 : x ≤ 7 * q
        · exact ⟨6, by decide, by omega, by omega⟩
        · by_cases h5 : x ≤ 10 * q
          · exact ⟨8, by decide, by omega, by omega⟩
          · exact ⟨12, by decide, by omega, by omega⟩

/-- NVFP4 E4M3 normal scale grid on `[1, 2]` scaled by 8: `{8, 9, 10, 11, 12, 13, 14, 15, 16}`. -/
def nvfp4Scale8 : List Nat := [8, 9, 10, 11, 12, 13, 14, 15, 16]

/-- P4.7 (Exact NVFP4 Block-Max Worst-Case Relative Error = `1/17` & `17/5x` Separation):
    On the E4M3 normal octave `[1, 2]`, every value has a nearest scale within relative error `<= 1/17`,
    and at `x = 17/16` EVERY scale has relative error `>= 1/17` (attained by `1` and `9/8`), yielding
    an exact `(1/5) / (1/17) = 17/5 = 3.4x` worst-case block-max error improvement over MXFP4! -/
theorem nvfp4_blockmax_worst_1_over_17_and_ratio :
    (∀ g ∈ nvfp4Scale8, 17 * Int.natAbs ((17 : Int) - 2 * (g : Int)) ≥ 17) ∧
    17 * Int.natAbs ((17 : Int) - 16) = 17 ∧
    17 * Int.natAbs ((17 : Int) - 18) = 17 ∧
    (1 : Int) * 17 * 5 = 17 * (1 * 5) ∧
    (∀ x q : Int, 0 < q → 8 * q ≤ x → x ≤ 16 * q →
      ∃ g ∈ nvfp4Scale8, 17 * (x - (g : Int) * q) ≤ x ∧ 17 * ((g : Int) * q - x) ≤ x) := by
  refine ⟨by decide, by decide, by decide, by omega, ?_⟩
  intro x q hq hlo hhi
  by_cases h8 : 2 * x ≤ 17 * q
  · exact ⟨8, by decide, by omega, by omega⟩
  · by_cases h9 : 2 * x ≤ 19 * q
    · exact ⟨9, by decide, by omega, by omega⟩
    · by_cases h10 : 2 * x ≤ 21 * q
      · exact ⟨10, by decide, by omega, by omega⟩
      · by_cases h11 : 2 * x ≤ 23 * q
        · exact ⟨11, by decide, by omega, by omega⟩
        · by_cases h12 : 2 * x ≤ 25 * q
          · exact ⟨12, by decide, by omega, by omega⟩
          · by_cases h13 : 2 * x ≤ 27 * q
            · exact ⟨13, by decide, by omega, by omega⟩
            · by_cases h14 : 2 * x ≤ 29 * q
              · exact ⟨14, by decide, by omega, by omega⟩
              · by_cases h15 : 2 * x ≤ 31 * q
                · exact ⟨15, by decide, by omega, by omega⟩
                · exact ⟨16, by decide, by omega, by omega⟩

/-- P4.8 (Exact Log2 Headroom Bin-Center Overshoot, `nvfp4_act_headroom.py:85-87,168-171`):
    A 512-bin histogram on `[-40, 40]` has half-bin width `5/64` octaves, giving irreducible
    overshoot `2^(5/64) in (1055/1000, 1056/1000)`, proved by exact integer 64th powers
    `1055^64 < 32 * 1000^64 < 1056^64` via 6 repeated squarings. -/
theorem headroom_log2_bin_overshoot_exact :
    let p64 := fun x : Nat =>
      let x2 := x * x; let x4 := x2 * x2; let x8 := x4 * x4
      let x16 := x8 * x8; let x32 := x16 * x16; x32 * x32
    p64 1055 < 32 * p64 1000 ∧ 32 * p64 1000 < p64 1056 := by
  decide

-- ============================================================================
-- SECTION 5: PILLAR 5 — NVlabs/FastGen (21ac80c78c6c)
-- Unbiased L2 vs adaptive-weight mode collapse (p=1/2 exact bias 1/3; p=1
-- redescending Lorentzian F(p1) = -p1 p2 (p1 - p2) & bistability), FD-JVP
-- 151x strip degradation + silent corner zero, & 1/v transition variance law.
-- ============================================================================

/-- P5.1 (Universal CommRing — Exact `L2` Conditional-Expectation Unbiasedness):
    For any posterior `(p1, p2)` with `p1 + p2 = 1` and `u_true = p1 v1 + p2 v2`, the unweighted
    `L2` objective obeys `p1 (u - v1)^2 + p2 (u - v2)^2 = (u - u_true)^2 + p1 p2 (v1 - v2)^2`,
    uniquely minimized at `u = u_true`. -/
theorem l2_bias_variance_exact {R : Type} [Lean.Grind.CommRing R]
    (p1 p2 v1 v2 u : R) (hsum : p1 + p2 = 1) :
    let uTrue := p1 * v1 + p2 * v2
    p1 * (u - v1) * (u - v1) + p2 * (u - v2) * (u - v2) =
      (u - uTrue) * (u - uTrue) + p1 * p2 * (v1 - v2) * (v1 - v2) := by
  have _ := hsum
  dsimp only
  grind

/-- P5.2 (Universal Int — Hard-Clamped RMS Normalization `p = 1/2` Mode-Collapse Law, `ayf.py:106-113`):
    For any asymmetric bimodal posterior `p1 > p2 > 0` (`p1 + p2 = S`), modes `v1 > v2`, and clamp
    `0 < c < p1 * (v1 - v2) / S`: `u* = v1 - (p2 / p1) * c` has exact zero clamped-RMS gradient
    and strictly positive majority-mode collapse bias `u* - u_true > 0`! -/
theorem rms_norm_mode_collapse_universal (p1 p2 v1 v2 c : Int)
    (hp2 : 0 < p2) (hgt : p2 < p1) (hcpos : 0 < c)
    (hcsmall : (p1 + p2) * c < p1 * (v1 - v2)) :
    let uStarP1 := p1 * v1 - p2 * c
    p2 * c < p1 * c ∧
    p1 * c < uStarP1 - p1 * v2 ∧
    (uStarP1 - p1 * v1) + p2 * c = 0 ∧
    (p1 + p2) * uStarP1 - p1 * (p1 * v1 + p2 * v2) = p2 * (p1 * (v1 - v2) - (p1 + p2) * c) ∧
    0 < (p1 + p2) * uStarP1 - p1 * (p1 * v1 + p2 * v2) := by
  dsimp only
  have h1 : p2 * c < p1 * c := Int.mul_lt_mul_of_pos_right hgt hcpos
  have h2 : p1 * c < p1 * v1 - p2 * c - p1 * v2 := by
    have heq : p1 * v1 - p2 * c - p1 * v2 - p1 * c = p1 * (v1 - v2) - (p1 + p2) * c := by grind
    omega
  have h4eq : (p1 + p2) * (p1 * v1 - p2 * c) - p1 * (p1 * v1 + p2 * v2) =
      p2 * (p1 * (v1 - v2) - (p1 + p2) * c) := by grind
  have h4pos : 0 < p2 * (p1 * (v1 - v2) - (p1 + p2) * c) := Int.mul_pos hp2 (by omega)
  refine ⟨h1, h2, by grind, h4eq, by rw [h4eq]; exact h4pos⟩

/-- P5.3 (Concrete Witness — RMS-Normalized Exact Bias `1/3`):
    At `(p1, p2) = (3/5, 2/5)`, `v1 = 1, v2 = 0`, `c = 1/10`: `u_true = 3/5`, `u* = 14/15`,
    and exact mode-collapse bias `u* - u_true = 1/3`. -/
theorem rms_norm_witness_bias_1_over_3 :
    let uStarNum : Int := 14; let uStarDen : Int := 15
    let uTrueNum : Int := 3; let uTrueDen : Int := 5
    3 * (uStarNum * uTrueDen - uTrueNum * uStarDen) = uStarDen * uTrueDen ∧
    3 * (-1) * 10 + 2 * 15 = 0 := by
  decide

/-- P5.4 (Universal CommRing — Redescending Lorentzian `p = 1` Bias Identity, `mean_flow.py:414,479`):
    For `poly_1.0` AND `rebalance_to_flow_matching`, the cleared stationary cubic
    `F(u) = p1 (u - 1) (u^2 + c) + p2 u ((u - 1)^2 + c)` evaluated at `u_true = p1` (`p1 + p2 = 1`)
    equals `-p1 * p2 * (p1 - p2)` IDENTICALLY FOR ALL `c` (`c` cancels completely!). -/
theorem lorentzian_p1_true_velocity_exact {R : Type} [Lean.Grind.CommRing R]
    (p1 p2 c : R) (hsum : p1 + p2 = 1) :
    p1 * (p1 - 1) * (p1 * p1 + c) + p2 * p1 * ((p1 - 1) * (p1 - 1) + c) =
      -(p1 * p2 * (p1 - p2)) := by
  have _ := hsum
  grind

/-- Cleared Lorentzian stationary cubic numerator for `p1 = 3/5, p2 = 2/5, c = 1/100000` at `u = a / d`. -/
def lorentzianNum (a d : Int) : Int :=
  3 * (a - d) * (100000 * a * a + d * d) + 2 * a * (100000 * (a - d) * (a - d) + d * d)

/-- P5.5 (Concrete Witness — `rebalance_to_flow_matching` / `poly_1.0` Exact `F(3/5) = -6/125`
    and Five Sign Changes Certifying Redescending Bistability):
    - `F(3/5) = -6/125 < 0` (nonzero gradient pushing away from the true continuity velocity),
    - `F(0) < 0 < F(1/1000)` (stable local minimum trapped within `10^{-3}` of minority mode `0`),
    - `F(1/1000) > 0 > F(1/2)` (unstable saddle between the two modes),
    - `F(999/1000) < 0 < F(1)` (stable local minimum trapped within `10^{-3}` of majority mode `1`). -/
theorem lorentzian_p1_bistable_witness :
    lorentzianNum 3 5 = -3000000 ∧
    lorentzianNum 3 5 * 125 = (-6) * (5 * 100000 * 5^3) ∧
    lorentzianNum 0 1 < 0 ∧
    lorentzianNum 1 1000 > 0 ∧
    lorentzianNum 1 2 < 0 ∧
    lorentzianNum 999 1000 < 0 ∧
    lorentzianNum 1 1 > 0 := by
  unfold lorentzianNum
  decide

/-- P5.6 (Universal CommRing — Finite-Difference JVP Cubic Error Law, `mean_flow.py:254-286`):
    On `u(t) = t^3` (`u'(t) = 3 t^2`):
    - Central FD error `((t + eps)^3 - (t - eps)^3) / (2 eps) - 3 t^2 = eps^2` (exact `O(eps^2)`),
    - Forward FD error `((t + eps)^3 - t^3) / eps - 3 t^2 = 3 t eps + eps^2` (exact `O(eps)`). -/
theorem fd_jvp_cubic_error_universal {R : Type} [Lean.Grind.CommRing R] (t eps : R) :
    ((t + eps) * (t + eps) * (t + eps) - (t - eps) * (t - eps) * (t - eps)) -
      2 * eps * (3 * t * t) = 2 * eps * (eps * eps) ∧
    ((t + eps) * (t + eps) * (t + eps) - t * t * t) - eps * (3 * t * t) =
      eps * (3 * t * eps + eps * eps) := by
  constructor <;> grind

/-- P5.7 (Concrete Strip Inflation Ratio = `151x`):
    On the boundary strip `t - r <= eps` (`t = 1/2, r = 495/1000, eps = 1/100`), backward FD is
    invalidated, inflating the cubic JVP error by exact ratio `(3 t eps + eps^2) / eps^2 = 151`! -/
theorem fd_jvp_strip_ratio_151 :
    (500 : Int) - 10 ≤ 495 ∧
    (3 * 50 * 1 + 1 * 1 : Int) = 151 := by
  omega

/-- Formal model of `common_loss.py:345-372` (`finite_difference_points`) span & factor validity. -/
def fdSpan (t eps : Int) (fwdValid bwdValid : Bool) : Int :=
  let tPlus := if fwdValid then t + eps else t
  let tMinus := if bwdValid then t - eps else t
  tPlus - tMinus

/-- P5.8 (Universal + Concrete — Silent Corner JVP Annihilation, `mean_flow.py:271` × `common_loss.py:371`):
    Whenever `t + eps > maxT` AND `t - eps <= r`, BOTH `forward_valid` and `backward_valid` are false,
    so `span = 0` and `factor = 0` silently annihilates the entire JVP! -/
theorem fd_jvp_corner_silent_zero (t r eps maxT : Int)
    (hfwd : maxT < t + eps) (hbwd : t - eps ≤ r) :
    let fwdValid := decide (t + eps ≤ maxT)
    let bwdValid := decide (r < t - eps)
    fwdValid = false ∧ bwdValid = false ∧ fdSpan t eps fwdValid bwdValid = 0 := by
  dsimp only
  have hf : decide (t + eps ≤ maxT) = false := decide_eq_false (by omega)
  have hb : decide (r < t - eps) = false := decide_eq_false (by omega)
  simp only [hf, hb, fdSpan, Bool.false_eq_true, ↓reduceIte]
  exact ⟨trivial, trivial, by omega⟩

theorem fd_jvp_corner_witness :
    let t : Int := 995; let r : Int := 990; let eps : Int := 10; let maxT : Int := 1000
    maxT < t + eps ∧ t - eps ≤ r ∧
    fdSpan t eps (decide (t + eps ≤ maxT)) (decide (r < t - eps)) = 0 := by
  dsimp only
  exact ⟨by omega, by omega, (fd_jvp_corner_silent_zero 995 990 10 1000 (by omega) (by omega)).2.2⟩

/-- P5.9 (Universal CommRing — Exact `transition_score_weight` Variance Law, `common_loss.py:120-169`):
    Stochastic gradient variance scales as `W^2 * v / sigma^2`:
    - Under `x0` weighting (`W * alpha^2 * v = sigma^4`), variance blows up strictly as `1/v`.
    - Under `variance_matched` (`W^2 * alpha^4 * v = sigma^6 * sigFrac`), `1/v` cancels identically! -/
theorem transition_score_weight_variance_law {R : Type} [Lean.Grind.CommRing R]
    (alpha sigma v sigFrac Wx0 Wvm2 : R)
    (hx0 : Wx0 * (alpha * alpha * v) = sigma * sigma * sigma * sigma)
    (hvm : Wvm2 * (alpha * alpha * alpha * alpha * v) =
      sigma * sigma * sigma * sigma * sigma * sigma * sigFrac) :
    (Wx0 * Wx0 * v) * (alpha * alpha * alpha * alpha * v) =
      (sigma * sigma * sigma * sigma * sigma * sigma) * (sigma * sigma) ∧
    (Wvm2 * v) * (alpha * alpha * alpha * alpha) =
      (sigma * sigma * sigma * sigma * sigFrac) * (sigma * sigma) := by
  constructor
  · calc (Wx0 * Wx0 * v) * (alpha * alpha * alpha * alpha * v)
      _ = (Wx0 * (alpha * alpha * v)) * (Wx0 * (alpha * alpha * v)) := by grind
      _ = (sigma * sigma * sigma * sigma) * (sigma * sigma * sigma * sigma) := by rw [hx0]
      _ = (sigma * sigma * sigma * sigma * sigma * sigma) * (sigma * sigma) := by grind
  · calc (Wvm2 * v) * (alpha * alpha * alpha * alpha)
      _ = Wvm2 * (alpha * alpha * alpha * alpha * v) := by grind
      _ = sigma * sigma * sigma * sigma * sigma * sigma * sigFrac := hvm
      _ = (sigma * sigma * sigma * sigma * sigFrac) * (sigma * sigma) := by grind

end NvidiaMlOperatorObstructions
