/-
  Trellis3S3FlowDysonTreeHaarCore.lean

  Standalone pure-`Init` Lean 4.37.1 formalization (zero external imports, zero
  `sorry`/`admit`/`axiom`/`native_decide`/`ofReduceBool`/`set_option` overrides).

  Section 0 (Base): Integer powers, exact rational `RatQ`, vector dot/norm & Gram sum (14 theorems).
  Section 1 (P1):   TRELLIS.3 S^3 surface-displacement flow matching, equatorial origin
                    singularity & free-space snap across r* in (4107/1250, 2054/625) voxels,
                    convex-Newton upper monotonicity, CFG+IG affine identity, and 3D cubic
                    PDHG spectral ceiling ||K||_2^2 = 12 (24 theorems).
  Section 2 (P3):   Dyson hierarchical variance matrix tree-Haar diagonalization (N=8, N=16,
                    negative leaf shell & PSD shift), tile-induction crossing law
                    sigma^j + sigma < 1 (golden-ratio cliff at j=2, Appendix J rho=3/2 j*=5,
                    super-exponential divergence to j*=59 at rho=19/10), finite-volume Gram
                    negative-overlap floor -1/m, Appendix I cost bound, Brascamp-Lieb 1/8
                    chain, Lemma 2 five-chi bound, and rational ensemble witness (30 theorems).
-/

namespace Trellis3S3FlowDysonTreeHaar

/-! ## Section 0: Integer, Exact Rational (`RatQ`), and Vector Algebra Base -/

theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Int.mul_nonneg hx hx
  · have hneg : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hneg hneg
    have heq : (-x) * (-x) = x * x := by
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    omega

theorem int_sq_pos_of_ne_zero (x : Int) (hx : x ≠ 0) : 0 < x * x := by
  by_cases hpos : 0 < x
  · exact Int.mul_pos hpos hpos
  · have hneg : 0 < -x := by omega
    have hmul : 0 < (-x) * (-x) := Int.mul_pos hneg hneg
    have heq : (-x) * (-x) = x * x := by
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    omega

theorem int_cube_mono_nonneg (a b : Int) (ha : 0 ≤ a) (hab : a < b) :
    a * a * a < b * b * b := by
  have hb : 0 < b := by omega
  have h1 : a * a ≤ a * b := Int.mul_le_mul_of_nonneg_left (by omega) ha
  have h2 : a * b < b * b := Int.mul_lt_mul_of_pos_right hab hb
  have hsq : a * a < b * b := by omega
  have h3 : a * a * a ≤ a * a * b := Int.mul_le_mul_of_nonneg_left (by omega) (int_sq_nonneg a)
  have h4 : a * a * b < b * b * b := Int.mul_lt_mul_of_pos_right hsq hb
  omega

theorem int_pow_nonneg (a : Int) (k : Nat) (ha : 0 ≤ a) : 0 ≤ a ^ k := by
  induction k with
  | zero => simp
  | succ m ih =>
    rw [Int.pow_succ]
    exact Int.mul_nonneg ih ha

theorem int_pow_pos (a : Int) (k : Nat) (ha : 0 < a) : 0 < a ^ k := by
  induction k with
  | zero => simp
  | succ m ih =>
    rw [Int.pow_succ]
    exact Int.mul_pos ih ha

theorem int_pow_mono_nonneg (a b : Int) (k : Nat) (ha : 0 ≤ a) (hab : a ≤ b) :
    a ^ k ≤ b ^ k := by
  have hb : 0 ≤ b := by omega
  induction k with
  | zero => simp
  | succ m ih =>
    rw [Int.pow_succ, Int.pow_succ]
    have h1 : a ^ m * a ≤ b ^ m * a := Int.mul_le_mul_of_nonneg_right ih ha
    have h2 : b ^ m * a ≤ b ^ m * b := Int.mul_le_mul_of_nonneg_left hab (int_pow_nonneg b m hb)
    omega

theorem int_mul_le_mul_nonneg (a b c d : Int)
    (ha : 0 ≤ a) (hab : a ≤ b) (hc : 0 ≤ c) (hcd : c ≤ d) :
    a * c ≤ b * d := by
  have hb : 0 ≤ b := by omega
  have h1 : a * c ≤ b * c := Int.mul_le_mul_of_nonneg_right hab hc
  have h2 : b * c ≤ b * d := Int.mul_le_mul_of_nonneg_left hcd hb
  omega

structure RatQ where
  num : Int
  den : Nat
  den_pos : 0 < den

def qEq (a b : RatQ) : Prop := a.num * (b.den : Int) = b.num * (a.den : Int)
def qLe (a b : RatQ) : Prop := a.num * (b.den : Int) ≤ b.num * (a.den : Int)
def qLt (a b : RatQ) : Prop := a.num * (b.den : Int) < b.num * (a.den : Int)

theorem qEq_refl (a : RatQ) : qEq a a := rfl

theorem qEq_symm (a b : RatQ) (h : qEq a b) : qEq b a := h.symm

theorem qLe_refl (a : RatQ) : qLe a a := Int.le_refl _

theorem qLe_trans (a b c : RatQ) (hab : qLe a b) (hbc : qLe b c) : qLe a c := by
  unfold qLe at *
  have hbd : (0 : Int) < (b.den : Int) := by have := b.den_pos; omega
  have had : (0 : Int) < (a.den : Int) := by have := a.den_pos; omega
  have hcd : (0 : Int) < (c.den : Int) := by have := c.den_pos; omega
  have h1 : a.num * (b.den : Int) * (c.den : Int) ≤ b.num * (a.den : Int) * (c.den : Int) :=
    Int.mul_le_mul_of_nonneg_right hab (by omega)
  have h2 : b.num * (c.den : Int) * (a.den : Int) ≤ c.num * (b.den : Int) * (a.den : Int) :=
    Int.mul_le_mul_of_nonneg_right hbc (by omega)
  have heq1 : b.num * (a.den : Int) * (c.den : Int) = b.num * (c.den : Int) * (a.den : Int) := by
    rw [Int.mul_assoc, Int.mul_comm (a.den : Int) (c.den : Int), ← Int.mul_assoc]
  have heq2 : a.num * (b.den : Int) * (c.den : Int) = (a.num * (c.den : Int)) * (b.den : Int) := by
    rw [Int.mul_assoc, Int.mul_comm (b.den : Int) (c.den : Int), ← Int.mul_assoc]
  have heq3 : c.num * (b.den : Int) * (a.den : Int) = (c.num * (a.den : Int)) * (b.den : Int) := by
    rw [Int.mul_assoc, Int.mul_comm (b.den : Int) (a.den : Int), ← Int.mul_assoc]
  have hmul : (a.num * (c.den : Int)) * (b.den : Int) ≤ (c.num * (a.den : Int)) * (b.den : Int) := by
    omega
  by_cases hlt : c.num * (a.den : Int) < a.num * (c.den : Int)
  · have hcontra := Int.mul_lt_mul_of_pos_right hlt hbd
    omega
  · omega

def vDot : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => a * b + vDot as bs

def vNormSq (u : List Int) : Int := vDot u u

def vAdd : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => (a + b) :: vAdd as bs

def vListSum (d : Nat) : List (List Int) → List Int
  | [] => List.replicate d 0
  | v :: vs => vAdd v (vListSum d vs)

def listSum : List Int → Int
  | [] => 0
  | x :: xs => x + listSum xs

def doubleDotSum (vs : List (List Int)) : Int :=
  listSum (vs.map (fun u => listSum (vs.map (fun w => vDot u w))))

theorem vDot_comm (u v : List Int) : vDot u v = vDot v u := by
  induction u generalizing v with
  | nil => cases v <;> rfl
  | cons a as ih =>
    cases v with
    | nil => rfl
    | cons b bs =>
      simp only [vDot, ih bs, Int.mul_comm]

theorem vNormSq_nonneg (u : List Int) : 0 ≤ vNormSq u := by
  unfold vNormSq
  induction u with
  | nil => simp [vDot]
  | cons a as ih =>
    simp only [vDot]
    have hsq := int_sq_nonneg a
    omega

private theorem vDot_vAdd_left (u v w : List Int) (huv : u.length = v.length) :
    vDot (vAdd u v) w = vDot u w + vDot v w := by
  induction u generalizing v w with
  | nil =>
    cases v with
    | nil => cases w <;> simp [vAdd, vDot]
    | cons _ _ => simp at huv
  | cons a as ih =>
    cases v with
    | nil => simp at huv
    | cons b bs =>
      simp only [List.length_cons, Nat.succ.injEq] at huv
      cases w with
      | nil => simp [vAdd, vDot]
      | cons c cs =>
        simp only [vAdd, vDot, Int.add_mul, ih bs cs huv]
        omega

private theorem vDot_vAdd_right (u v w : List Int) (hvw : v.length = w.length) :
    vDot u (vAdd v w) = vDot u v + vDot u w := by
  rw [vDot_comm, vDot_vAdd_left v w u hvw, vDot_comm v u, vDot_comm w u]

private theorem vAdd_length (u v : List Int) (h : u.length = v.length) :
    (vAdd u v).length = u.length := by
  induction u generalizing v with
  | nil => cases v <;> simp [vAdd]
  | cons a as ih =>
    cases v with
    | nil => simp at h
    | cons b bs =>
      simp only [List.length_cons, Nat.succ.injEq] at h
      simp only [vAdd, List.length_cons, ih bs h]

private theorem vListSum_length (d : Nat) (vs : List (List Int))
    (hlen : ∀ v ∈ vs, v.length = d) : (vListSum d vs).length = d := by
  induction vs with
  | nil => simp [vListSum, List.length_replicate]
  | cons v vs ih =>
    have hv : v.length = d := hlen v (List.Mem.head _)
    have hrest : ∀ u ∈ vs, u.length = d := fun u hu => hlen u (List.Mem.tail _ hu)
    have htail := ih hrest
    simp only [vListSum]
    rw [vAdd_length v (vListSum d vs) (by omega), hv]

private theorem vDot_replicate_zero (d : Nat) (u : List Int) :
    vDot (List.replicate d 0) u = 0 := by
  induction d generalizing u with
  | zero => simp [List.replicate, vDot]
  | succ m ih =>
    cases u with
    | nil => simp [List.replicate, vDot]
    | cons a as => simp [List.replicate, vDot, ih as]

private theorem vDot_vListSum_right (d : Nat) (u : List Int) (vs : List (List Int))
    (hlen : ∀ v ∈ vs, v.length = d) :
    vDot u (vListSum d vs) = listSum (vs.map (fun w => vDot u w)) := by
  induction vs with
  | nil =>
    simp only [vListSum, List.map_nil, listSum]
    rw [vDot_comm, vDot_replicate_zero]
  | cons v vs ih =>
    have hv : v.length = d := hlen v (List.Mem.head _)
    have hrest : ∀ w ∈ vs, w.length = d := fun w hw => hlen w (List.Mem.tail _ hw)
    simp only [vListSum, List.map_cons, listSum]
    rw [vDot_vAdd_right u v (vListSum d vs) (by rw [hv, vListSum_length d vs hrest]), ih hrest]

private theorem listSum_add_map (vs : List (List Int)) (f g : List Int → Int) :
    listSum (vs.map (fun w => f w + g w)) =
      listSum (vs.map f) + listSum (vs.map g) := by
  induction vs with
  | nil => simp [listSum]
  | cons w ws ih =>
    simp only [List.map_cons, listSum, ih]
    omega

private theorem listMap_vDot_comm (v : List Int) (ws : List (List Int)) :
    ws.map (fun u => vDot u v) = ws.map (fun w => vDot v w) := by
  induction ws with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, vDot_comm x v, ih]

theorem vSum_normSq_eq_double_dot (d : Nat) (vs : List (List Int))
    (hlen : ∀ v ∈ vs, v.length = d) :
    vNormSq (vListSum d vs) = doubleDotSum vs := by
  induction vs with
  | nil =>
    simp only [vNormSq, vListSum, doubleDotSum, List.map_nil, listSum]
    exact vDot_replicate_zero d (List.replicate d 0)
  | cons v vs ih =>
    have hv : v.length = d := hlen v (List.Mem.head _)
    have hrest : ∀ w ∈ vs, w.length = d := fun w hw => hlen w (List.Mem.tail _ hw)
    have htail_len : (vListSum d vs).length = d := vListSum_length d vs hrest
    have hih := ih hrest
    unfold vNormSq at *
    simp only [vListSum, doubleDotSum, List.map_cons, listSum]
    rw [vDot_vAdd_left v (vListSum d vs) (vAdd v (vListSum d vs)) (by omega)]
    rw [vDot_vAdd_right v v (vListSum d vs) (by omega)]
    rw [vDot_vAdd_right (vListSum d vs) v (vListSum d vs) (by omega)]
    rw [vDot_comm (vListSum d vs) v]
    rw [vDot_vListSum_right d v vs hrest]
    rw [listSum_add_map vs (fun u => vDot u v) (fun u => listSum (vs.map (fun w => vDot u w)))]
    rw [listMap_vDot_comm v vs]
    unfold doubleDotSum at hih
    omega

/-! ## Section 1 (P1): TRELLIS.3 S^3 Flow Matching, Convex-Newton, and 3D Cubic PDHG -/

/-- Exact Euclidean midpoint sum of two antipodal parallel-plane S^3 surface-displacement vectors:
    `(s*u, c) + (-s*u, c) = (0, 0, 0, 2*c)`. Spatial channels cancel identically. -/
theorem s3_parallel_plane_midpoint_avg_universal (s c u1 u2 u3 : Int) :
    (s * u1 + (-s) * u1, s * u2 + (-s) * u2, s * u3 + (-s) * u3, c + c) =
      (0, 0, 0, 2 * c) := by
  have h1 : s * u1 + (-s) * u1 = 0 := by rw [Int.neg_mul]; omega
  have h2 : s * u2 + (-s) * u2 = 0 := by rw [Int.neg_mul]; omega
  have h3 : s * u3 + (-s) * u3 = 0 := by rw [Int.neg_mul]; omega
  have h4 : c + c = 2 * c := by omega
  rw [h1, h2, h3, h4]

/-- The midpoint average `(0, 0, 0, c)` collapses to the R^4 origin iff `c = 0` (equator `alpha = pi/2`). -/
theorem s3_midpoint_origin_collapse_iff (c : Int) :
    (0, 0, 0, 2 * c) = ((0 : Int), (0 : Int), (0 : Int), (0 : Int)) ↔ c = 0 := by
  constructor
  · intro h
    have h4 : 2 * c = 0 := congrArg (fun t => t.2.2.2) h
    omega
  · intro hc
    subst hc
    rfl

/-- Discrete decoded hemisphere of `(0, 0, 0, c)`:
    `0` (midway zero surface) if `c > 0`, `1` (origin singularity) if `c = 0`,
    `2` (free-space pole `pi`) if `c < 0`. -/
def s3MidpointHemisphere (c : Int) : Nat :=
  if c > 0 then 0 else if c = 0 then 1 else 2

theorem s3_midpoint_hemisphere_phase_flip (c_pos c_neg : Int)
    (hp : 0 < c_pos) (hn : c_neg < 0) :
    s3MidpointHemisphere c_pos = 0 ∧
      s3MidpointHemisphere 0 = 1 ∧
      s3MidpointHemisphere c_neg = 2 := by
  unfold s3MidpointHemisphere
  have h1 : c_pos > 0 := hp
  have h2 : ¬ (c_neg > 0) := by omega
  have h3 : c_neg ≠ 0 := by omega
  simp [h1, h2, h3]

/-- Universal S^3 chord interior shrinkage: for any unit-circle pair `(s, c)` over denominator `D`
    (`s^2 + c^2 = D^2`), the midpoint squared norm `c^2` stays `<= D^2` and is strictly `< D^2`
    whenever `s ≠ 0`, proving exterior-only ball clamping (`clamp_min(1.0)`) never repairs interior collapse. -/
theorem s3_chord_interior_shrinkage_universal (s c D : Int)
    (hunit : s * s + c * c = D * D) :
    c * c ≤ D * D ∧ (s ≠ 0 → c * c < D * D) := by
  have hs := int_sq_nonneg s
  refine ⟨by omega, ?_⟩
  intro hne
  have hsp := int_sq_pos_of_ne_zero s hne
  omega

/-- Zero-axiom check of Pythagorean rational S^3 chord interior shrinkage across 35 pairs `(m, n)`. -/
def checkPythagoreanChords : Bool :=
  (List.range 7).all fun mi =>
    let m := mi + 1
    (List.range 9).all fun ni =>
      let n := ni + 1
      if m < n then
        let s : Int := 2 * m * n
        let c : Int := (n : Int) * n - (m : Int) * m
        let d : Int := (m : Int) * m + (n : Int) * n
        decide (s * s + c * c = d * d ∧ c * c < d * d)
      else true

theorem s3_rational_pythagorean_chord_witnesses : checkPythagoreanChords = true := by
  decide

/-- Cleared-denominator cubic distortion map `g(a/D) = (a*D^2 + 2*a^3) / D^3`. -/
def trellisCubicNum (a D : Int) : Int := a * D * D + 2 * a * a * a

/-- Universal strict monotonicity of `g(z) = z + 2 z^3` on `z >= 0`. -/
theorem trellis3_cubic_map_strict_mono_universal (a b D : Int)
    (hD : 0 < D) (ha : 0 ≤ a) (hab : a < b) :
    trellisCubicNum a D < trellisCubicNum b D := by
  unfold trellisCubicNum
  have hD2 : 0 < D * D := Int.mul_pos hD hD
  have hlin : a * D * D < b * D * D := by
    have h1 : a * (D * D) < b * (D * D) := Int.mul_lt_mul_of_pos_right hab hD2
    rw [Int.mul_assoc a D D, Int.mul_assoc b D D]
    exact h1
  have hcub : a * a * a < b * b * b := int_cube_mono_nonneg a b ha hab
  have h2cub : 2 * a * a * a < 2 * b * b * b := by
    have : 2 * (a * a * a) < 2 * (b * b * b) := by omega
    have hl : 2 * a * a * a = 2 * (a * a * a) := by
      rw [Int.mul_assoc 2 a a, Int.mul_assoc 2 (a * a) a]
    have hr : 2 * b * b * b = 2 * (b * b * b) := by
      rw [Int.mul_assoc 2 b b, Int.mul_assoc 2 (b * b) b]
    omega
  omega

/-- Exact integer-scaled 12-term series sum for `atanh(1/2) = (1/2) ln 3` over common denominator
    `C12 = L12 * 2^25`, where `L12 = 3 * lcm(1,3,5,...,25) = 669278610 * ...`. -/
private def lcmOdd25 : Nat :=
  -- Exact multiple of 3 * 5 * 7 * 9 * 11 * 13 * 15 * 17 * 19 * 21 * 23 * 25 = 75 * 7 * 9 * 11 * 13 * 17 * 19 * 23
  -- LCM(1,3,5,7,9,11,13,15,17,19,21,23,25) = 9 * 25 * 7 * 11 * 13 * 17 * 19 * 23 = 1673196525
  -- Multiply by 3 for the geometric tail factor 4 / (3 * 25 * 2^25):
  3 * (9 * 25 * 7 * 11 * 13 * 17 * 19 * 23)

private def atanhHalfScale : Nat := lcmOdd25 * (2 ^ 25)

private def atanhHalfLoScaled : Nat :=
  (List.range 12).foldl
    (fun acc k => acc + atanhHalfScale / ((2 * k + 1) * (2 ^ (2 * k + 1)))) 0

private def atanhHalfTailScaled : Nat :=
  (4 * atanhHalfScale) / (3 * 25 * (2 ^ 25))

private def atanhHalfHiScaled : Nat := atanhHalfLoScaled + atanhHalfTailScaled

/-- Zero-float, zero-axiom rational certification of the equatorial threshold `z_*`:
    `g(4107/10000) < S_12 < atanh(1/2) < S_12 + R_12 < g(1027/2500)`. -/
theorem trellis3_atanh_half_exact_series_bracket :
    -- Verify exact divisibility of every term in atanhHalfScale so there is zero truncation error
    ((List.range 12).all fun k =>
      atanhHalfScale % ((2 * k + 1) * (2 ^ (2 * k + 1))) == 0) = true ∧
    (4 * atanhHalfScale) % (3 * 25 * (2 ^ 25)) = 0 ∧
    (4107 * 10000 * 10000 + 2 * 4107 * 4107 * 4107) * atanhHalfScale <
      atanhHalfLoScaled * (10000 ^ 3) ∧
    atanhHalfHiScaled * (2500 ^ 3) <
      (1027 * 2500 * 2500 + 2 * 1027 * 1027 * 1027) * atanhHalfScale := by
  decide

/-- Scaling `z_*` by `tau = 8` voxels places `r_* in (4107/1250, 2054/625) = (3.2856, 3.2864)` voxels,
    strictly below half the band (`4` voxels) and below `41.1%` of `tau = 8`. -/
theorem trellis3_r_star_lt_half_band_and_411_pct :
    8 * 4107 * 1250 = 4107 * 10000 ∧
    8 * 1027 * 625 = 2054 * 2500 ∧
    2054 < 4 * 625 ∧
    2054 * 1000 < 411 * 8 * 625 := by
  decide

/-- Exact rational parallel-plane witnesses straddling the equatorial discontinuity:
    `a_- = 16/5 = 3.2` voxels lies strictly below `r_*` (`cos > 0`, midway surface `r_hat = 0`),
    while `a_+ = 33/10 = 3.3` voxels lies strictly above `r_*` (`cos < 0`, free-space pole snap). -/
theorem trellis3_parallel_plane_jump_3p2_vs_3p3 :
    (2 * 5 * 5 + 2 * 2 * 2 * 2) * atanhHalfScale < atanhHalfLoScaled * (5 ^ 3) ∧
    atanhHalfHiScaled * (80 ^ 3) < (33 * 80 * 80 + 2 * 33 * 33 * 33) * atanhHalfScale := by
  decide

/-- Zero-float, zero-axiom lower bound certifying the clamped free-space pole radius exceeds `11.4` voxels:
    `1999999 > 2^20 * (19/10)` implies `atanh(1 - 10^-6) = (1/2) ln(1999999) > 10 ln 2 + (1/2) ln(19/10)`.
    Using truncated positive series `ln 2 = 2 atanh(1/3)` (6 terms) and `ln(19/10) = 2 atanh(9/29)` (4 terms),
    we certify `g(57/40) < y_pole_lo`, hence `r_pole = 8 * z_max > 8 * (57/40) = 57/5 = 11.4` voxels. -/
private def ln2Den : Nat := 11 * 9 * 7 * 5 * (3 ^ 11)
private def ln2LoNum : Nat :=
  2 * ((List.range 6).foldl (fun acc k => acc + ln2Den / ((2 * k + 1) * (3 ^ (2 * k + 1)))) 0)
private def ln19Den : Nat := 7 * 5 * 3 * (29 ^ 7)
private def ln19LoNum : Nat :=
  2 * ((List.range 4).foldl
    (fun acc k => acc + (9 ^ (2 * k + 1)) * (ln19Den / ((2 * k + 1) * (29 ^ (2 * k + 1))))) 0)

theorem trellis3_pole_distance_gt_11_4_voxels_zero_float :
    1999999 * 10 > (2 ^ 20) * 19 ∧
    ((List.range 6).all fun k => ln2Den % ((2 * k + 1) * (3 ^ (2 * k + 1))) == 0) = true ∧
    ((List.range 4).all fun k => ln19Den % ((2 * k + 1) * (29 ^ (2 * k + 1))) == 0) = true ∧
    (57 * 40 * 40 + 2 * 57 * 57 * 57) * (2 * ln2Den * ln19Den) <
      (20 * ln2LoNum * ln19Den + ln19LoNum * ln2Den) * (40 ^ 3) ∧
    8 * 57 * 5 = 57 * 40 := by
  decide

/-- Cleared-denominator Newton step numerator for `g(z) = z + 2 z^3 = g(zs)` over denominator `D`:
    `N(z) = (z * (D^2 + 6 z^2) - (g_num(z) - g_num(zs))) / (D^2 + 6 z^2)`. -/
def trellisNewtonDen (z D : Int) : Int := D * D + 6 * z * z

def trellisNewtonNum (z zs D : Int) : Int :=
  z * trellisNewtonDen z D - (trellisCubicNum z D - trellisCubicNum zs D)

/-- Universal exact algebraic Newton error identity:
    `N(z) - z* = 2 (z - z*)^2 (2 z + z*) / (1 + 6 z^2)` (cleared over denominator `D`). -/
theorem trellis3_newton_exact_error_identity_universal (z zs D : Int) :
    trellisNewtonNum z zs D - zs * trellisNewtonDen z D =
      2 * (z - zs) * (z - zs) * (2 * z + zs) := by
  unfold trellisNewtonNum trellisNewtonDen trellisCubicNum
  let z3 := z * z * z
  let z2zs := zs * (z * z)
  let zzs2 := zs * zs * z
  let zs3 := zs * zs * zs
  have hL : z * (D * D + 6 * z * z) - (z * D * D + 2 * z * z * z - (zs * D * D + 2 * zs * zs * zs))
            - zs * (D * D + 6 * z * z)
          = 4 * z3 - 6 * z2zs + 2 * zs3 := by
    have h1 : z * (D * D + 6 * z * z) = z * D * D + 6 * z3 := by
      rw [Int.mul_add, ← Int.mul_assoc z D D]
      have h6 : z * (6 * z * z) = 6 * z3 := by
        show z * (6 * z * z) = 6 * (z * z * z)
        rw [Int.mul_comm z (6 * z * z), Int.mul_assoc 6 z z, Int.mul_assoc 6 (z * z) z]
      rw [h6]
    have h2 : zs * (D * D + 6 * z * z) = zs * D * D + 6 * z2zs := by
      rw [Int.mul_add, ← Int.mul_assoc zs D D]
      have h6 : zs * (6 * z * z) = 6 * z2zs := by
        show zs * (6 * z * z) = 6 * (zs * (z * z))
        rw [Int.mul_assoc 6 z z, Int.mul_comm zs (6 * (z * z)), Int.mul_assoc 6 (z * z) zs, Int.mul_comm (z * z) zs]
      rw [h6]
    have h2z3 : 2 * z * z * z = 2 * z3 := by
      show 2 * z * z * z = 2 * (z * z * z)
      rw [Int.mul_assoc 2 z z, Int.mul_assoc 2 (z * z) z]
    have h2zs3 : 2 * zs * zs * zs = 2 * zs3 := by
      show 2 * zs * zs * zs = 2 * (zs * zs * zs)
      rw [Int.mul_assoc 2 zs zs, Int.mul_assoc 2 (zs * zs) zs]
    rw [h1, h2, h2z3, h2zs3]; omega
  have hR : 2 * (z - zs) * (z - zs) * (2 * z + zs)
          = 4 * z3 - 6 * z2zs + 2 * zs3 := by
    have hsq : (z - zs) * (z - zs) = z * z - 2 * (zs * z) + zs * zs := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm z zs]; omega
    have hmul : (z * z - 2 * (zs * z) + zs * zs) * (2 * z + zs)
              = 2 * z3 - 3 * z2zs + zs3 := by
      rw [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_add]
      have t1 : z * z * (2 * z) = 2 * z3 := by
        show z * z * (2 * z) = 2 * (z * z * z)
        rw [Int.mul_comm (z * z) (2 * z), Int.mul_assoc 2 z (z * z), Int.mul_comm z (z * z)]
      have t2 : z * z * zs = z2zs := Int.mul_comm (z * z) zs
      have t3 : 2 * (zs * z) * (2 * z) = 4 * z2zs := by
        show 2 * (zs * z) * (2 * z) = 4 * (zs * (z * z))
        rw [Int.mul_assoc 2 (zs * z) (2 * z), Int.mul_comm (zs * z) (2 * z)]
        rw [← Int.mul_assoc 2 (2 * z) (zs * z)]
        have ha : 2 * (2 * z) = 4 * z := by rw [← Int.mul_assoc]; rfl
        rw [ha, Int.mul_assoc 4 z (zs * z), Int.mul_comm z (zs * z), Int.mul_assoc zs z z]
      have t4 : 2 * (zs * z) * zs = 2 * zzs2 := by
        show 2 * (zs * z) * zs = 2 * (zs * zs * z)
        rw [Int.mul_assoc 2 (zs * z) zs, Int.mul_assoc zs z zs, Int.mul_comm z zs, ← Int.mul_assoc zs zs z]
      have t5 : zs * zs * (2 * z) = 2 * zzs2 := by
        show zs * zs * (2 * z) = 2 * (zs * zs * z)
        rw [Int.mul_comm (zs * zs) (2 * z), Int.mul_assoc 2 z (zs * zs), Int.mul_comm z (zs * zs)]
      have t6 : zs * zs * zs = zs3 := rfl
      rw [t1, t2, t3, t4, t5, t6]; omega
    have h2l : 2 * (z - zs) * (z - zs) * (2 * z + zs)
             = 2 * ((z - zs) * (z - zs) * (2 * z + zs)) := by
      rw [Int.mul_assoc 2 (z - zs) (z - zs), Int.mul_assoc 2 ((z - zs) * (z - zs)) (2 * z + zs)]
    rw [h2l, hsq, hmul]; omega
  omega

/-- Universal non-overshooting lower bound for TRELLIS.3 Newton decoding:
    whenever `0 <= zs <= z` and `D > 0`, `N(z) >= zs`. -/
theorem trellis3_newton_step_above_root_universal (z zs D : Int)
    (hzs : 0 ≤ zs) (hle : zs ≤ z) :
    zs * trellisNewtonDen z D ≤ trellisNewtonNum z zs D := by
  have hid := trellis3_newton_exact_error_identity_universal z zs D
  have hsq : 0 ≤ (z - zs) * (z - zs) := int_sq_nonneg (z - zs)
  have hpos : 0 ≤ 2 * z + zs := by omega
  have h2sq : 0 ≤ 2 * ((z - zs) * (z - zs)) := by omega
  have hmul : 0 ≤ 2 * ((z - zs) * (z - zs)) * (2 * z + zs) := Int.mul_nonneg h2sq hpos
  have hassoc : 2 * (z - zs) * (z - zs) * (2 * z + zs) =
      2 * ((z - zs) * (z - zs)) * (2 * z + zs) := by
    rw [Int.mul_assoc 2 (z - zs) (z - zs)]
  omega

/-- Universal monotone upper decrease of TRELLIS.3 Newton decoding:
    whenever `0 <= zs <= z` and `D > 0`, `N(z) <= z`. -/
theorem trellis3_newton_step_monotone_decrease_universal (z zs D : Int)
    (hD : 0 < D) (hzs : 0 ≤ zs) (hle : zs ≤ z) :
    trellisNewtonNum z zs D ≤ z * trellisNewtonDen z D := by
  unfold trellisNewtonNum
  by_cases heq : zs = z
  · subst heq; omega
  · have hlt : zs < z := by omega
    have hg := trellis3_cubic_map_strict_mono_universal zs z D hD hzs hlt
    omega

/-- Universal upper initialization safety: for any target `y = g(zs)` (`zs >= 0`) with `y <= 57 = g(3)`,
    TRELLIS.3's starting guess `z_0 = min(y, 3)` always satisfies `zs <= z_0`. -/
theorem trellis3_newton_init_above_root_universal (zs y D : Int)
    (hD : 0 < D) (hzs : 0 ≤ zs)
    (hroot : y * D * D = trellisCubicNum zs D)
    (hymax : y ≤ 57 * D) :
    zs ≤ y ∧ zs ≤ 3 * D := by
  unfold trellisCubicNum at hroot
  have hD2 : 0 < D * D := Int.mul_pos hD hD
  have hcub_nn : 0 ≤ 2 * zs * zs * zs := by
    have h1 : 0 ≤ zs * zs := int_sq_nonneg zs
    have h2 : 0 ≤ zs * zs * zs := Int.mul_nonneg h1 hzs
    have h3 : 2 * zs * zs * zs = 2 * (zs * zs * zs) := by
      rw [Int.mul_assoc 2 zs zs, Int.mul_assoc 2 (zs * zs) zs]
    omega
  have hle_y : zs ≤ y := by
    by_cases hgt : y < zs
    · have hm : y * (D * D) < zs * (D * D) := Int.mul_lt_mul_of_pos_right hgt hD2
      rw [Int.mul_assoc y D D, Int.mul_assoc zs D D] at hroot
      omega
    · omega
  have hle_3 : zs ≤ 3 * D := by
    by_cases hgt : 3 * D < zs
    · have hg := trellis3_cubic_map_strict_mono_universal (3 * D) zs D hD (by omega) hgt
      unfold trellisCubicNum at hg
      have hg3 : 3 * D * D * D + 2 * (3 * D) * (3 * D) * (3 * D) = 57 * (D * D * D) := by
        have p1 : 3 * D * D * D = 3 * (D * D * D) := by
          rw [Int.mul_assoc 3 D D, Int.mul_assoc 3 (D * D) D]
        have p2 : 2 * (3 * D) * (3 * D) * (3 * D) = 54 * (D * D * D) := by
          have q1 : 2 * (3 * D) = 6 * D := by rw [← Int.mul_assoc]; rfl
          rw [q1]
          have q2 : 6 * D * (3 * D) = 18 * (D * D) := by
            rw [Int.mul_assoc 6 D (3 * D), Int.mul_comm D (3 * D), Int.mul_assoc 3 D D, ← Int.mul_assoc 6 3 (D * D)]; rfl
          rw [q2]
          rw [Int.mul_assoc 18 (D * D) (3 * D), Int.mul_comm (D * D) (3 * D), Int.mul_assoc 3 D (D * D)]
          rw [Int.mul_comm D (D * D), ← Int.mul_assoc 18 3 (D * D * D)]; rfl
        rw [p1, p2]; omega
      have hy57 : y * D * D ≤ 57 * (D * D * D) := by
        have hm := Int.mul_le_mul_of_nonneg_right hymax (by omega : 0 ≤ D * D)
        rw [Int.mul_assoc 57 D (D * D), Int.mul_comm D (D * D)] at hm
        rw [Int.mul_assoc y D D]
        exact hm
      omega
    · omega
  exact ⟨hle_y, hle_3⟩

/-- Concrete 3-step exact rational Newton witness for `y = 33/4` (`z* = 3/2`) from `z_0 = 3`:
    `3 > z_1 = 93/44 > z_2 = 140007/84590 > z_3 > 3/2` with `z_3 - 3/2 < 1/40`.
    Note `N(z_num / D) = trellisNewtonNum z_num zs_num D / (D * trellisNewtonDen z_num D)`. -/
theorem trellis3_newton_3step_convergence_witness :
    let z0n : Int := 3; let z0d : Int := 1
    let z1n : Int := 93; let z1d : Int := 44
    let z2n : Int := 140007; let z2d : Int := 84590
    -- Verify exact step 0 -> 1 and 1 -> 2 equations (with y = 33/4):
    trellisNewtonNum 6 3 2 * z1d = z1n * (2 * trellisNewtonDen 6 2) ∧
    trellisNewtonNum z1n (3 * 22) 44 * z2d = z2n * (44 * trellisNewtonDen z1n 44) ∧
    -- Verify monotone decrease and tight error bound at step 3:
    3 * z2d < 2 * z2n ∧ z2n * z1d < z1n * z2d ∧ z1n * z0d < z0n * z1d ∧
    (2 * z2n - 3 * z2d) * 5 < 2 * z2d ∧
    let z3n := trellisNewtonNum z2n (3 * 42295) 84590
    let z3d := 84590 * trellisNewtonDen z2n 84590
    3 * z3d < 2 * z3n ∧ (2 * z3n - 3 * z3d) * 40 < 2 * z3d := by
  decide

/-- Universal affine combination law for TRELLIS.3 CFG + Internal Guidance (`classifier_free_guidance_mixin.py:53-56`):
    `(w_cfg * pos + (1 - w_cfg) * neg) + (w_ig - 1) * (pos - inter)` has weights summing to 1,
    fixes any constant field `c` (so `std_cfg = 0`, triggering unguarded `std_pos / std_cfg`),
    and equals `(w_cfg + w_ig - 1) * pos + (1 - w_cfg) * neg + (1 - w_ig) * inter`. -/
theorem trellis3_cfg_ig_affine_weights_universal (w_cfg w_ig pos neg inter c : Int) :
    (w_cfg + w_ig - 1) + (1 - w_cfg) + (1 - w_ig) = 1 ∧
    (w_cfg * pos + (1 - w_cfg) * neg) + (w_ig - 1) * (pos - inter) =
      (w_cfg + w_ig - 1) * pos + (1 - w_cfg) * neg + (1 - w_ig) * inter ∧
    (w_cfg * c + (1 - w_cfg) * c) + (w_ig - 1) * (c - c) = c := by
  refine ⟨by omega, ?_, ?_⟩
  · rw [Int.mul_sub, Int.sub_mul, Int.sub_mul, Int.sub_mul, Int.sub_mul, Int.sub_mul, Int.add_mul, Int.one_mul, Int.one_mul, Int.one_mul]
    omega
  · have h1 : c - c = 0 := by omega
    rw [h1, Int.mul_zero, Int.add_zero, Int.sub_mul, Int.one_mul]
    omega

/-- Elementary edge quadratic bound `(a - b)^2 <= 2 (a^2 + b^2)` (gives `L <= 2 d_max I` on any graph). -/
theorem pdhg_edge_diff_sq_le_two_sum_sq_universal (a b : Int) :
    (a - b) * (a - b) ≤ 2 * (a * a + b * b) := by
  have hsum : 0 ≤ (a + b) * (a + b) := int_sq_nonneg (a + b)
  have e1 : (a - b) * (a - b) = a * a - 2 * a * b + b * b := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm b a]
    have h2 : 2 * a * b = a * b + a * b := by rw [Int.mul_assoc]; omega
    omega
  have e2 : (a + b) * (a + b) = a * a + 2 * a * b + b * b := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm b a]
    have h2 : 2 * a * b = a * b + a * b := by rw [Int.mul_assoc]; omega
    omega
  omega

/-- 3D 2x2x2 periodic cubic torus Laplacian action on 8 vertices indexed by `v = 4x + 2y + z`.
    Each vertex has 6 neighbor slots (`+-x, +-y, +-z`, each flipping one of the 3 bits `4, 2, 1`,
    counted twice for the two directions on the 2-torus, so `(L v)_i = 2 * sum_{b in {1,2,4}} (v_i - v_{i^b})`). -/
def torus3LapEntry (v : Nat → Int) (i : Nat) : Int :=
  2 * (v i - v (i ^^^ 1)) + 2 * (v i - v (i ^^^ 2)) + 2 * (v i - v (i ^^^ 4))

def torus3QuadForm (v : Nat → Int) : Int :=
  (List.range 8).foldl (fun acc i => acc + v i * torus3LapEntry v i) 0

def torus3NormSq (v : Nat → Int) : Int :=
  (List.range 8).foldl (fun acc i => acc + v i * v i) 0

/-- Universal 3D cubic Laplacian spectral upper bound: for EVERY vector `v` on the 3D cubic 2-torus,
    `<v, L_{3D} v> <= 12 ||v||_2^2`. -/
theorem pdhg_3d_cubic_laplacian_upper_12_universal (v : Nat → Int) :
    torus3QuadForm v ≤ 12 * torus3NormSq v := by
  unfold torus3QuadForm torus3NormSq torus3LapEntry
  simp only [List.range, List.range.loop, List.foldl]
  have e01 := pdhg_edge_diff_sq_le_two_sum_sq_universal (v 0) (v 1)
  have e23 := pdhg_edge_diff_sq_le_two_sum_sq_universal (v 2) (v 3)
  have e45 := pdhg_edge_diff_sq_le_two_sum_sq_universal (v 4) (v 5)
  have e67 := pdhg_edge_diff_sq_le_two_sum_sq_universal (v 6) (v 7)
  have e02 := pdhg_edge_diff_sq_le_two_sum_sq_universal (v 0) (v 2)
  have e13 := pdhg_edge_diff_sq_le_two_sum_sq_universal (v 1) (v 3)
  have e46 := pdhg_edge_diff_sq_le_two_sum_sq_universal (v 4) (v 6)
  have e57 := pdhg_edge_diff_sq_le_two_sum_sq_universal (v 5) (v 7)
  have e04 := pdhg_edge_diff_sq_le_two_sum_sq_universal (v 0) (v 4)
  have e15 := pdhg_edge_diff_sq_le_two_sum_sq_universal (v 1) (v 5)
  have e26 := pdhg_edge_diff_sq_le_two_sum_sq_universal (v 2) (v 6)
  have e37 := pdhg_edge_diff_sq_le_two_sum_sq_universal (v 3) (v 7)
  have pair : ∀ a b : Int, a * (2 * (a - b)) + b * (2 * (b - a)) = 2 * ((a - b) * (a - b)) := by
    intro a b
    rw [Int.mul_sub 2 a b, Int.mul_sub 2 b a, Int.mul_sub a (2 * a) (2 * b), Int.mul_sub b (2 * b) (2 * a)]
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_sub, Int.mul_sub, Int.mul_comm b a]
    have h1 : a * (2 * a) = 2 * (a * a) := by rw [Int.mul_comm a (2 * a), Int.mul_assoc]
    have h2 : a * (2 * b) = 2 * (a * b) := by rw [Int.mul_comm a (2 * b), Int.mul_assoc, Int.mul_comm b a]
    have h3 : b * (2 * b) = 2 * (b * b) := by rw [Int.mul_comm b (2 * b), Int.mul_assoc]
    have h4 : b * (2 * a) = 2 * (a * b) := by rw [Int.mul_comm b (2 * a), Int.mul_assoc]
    rw [h1, h2, h3, h4]
    omega
  have p01 := pair (v 0) (v 1)
  have p23 := pair (v 2) (v 3)
  have p45 := pair (v 4) (v 5)
  have p67 := pair (v 6) (v 7)
  have p02 := pair (v 0) (v 2)
  have p13 := pair (v 1) (v 3)
  have p46 := pair (v 4) (v 6)
  have p57 := pair (v 5) (v 7)
  have p04 := pair (v 0) (v 4)
  have p15 := pair (v 1) (v 5)
  have p26 := pair (v 2) (v 6)
  have p37 := pair (v 3) (v 7)
  -- Expand v i * (a + b + c) = v i * a + v i * b + v i * c for i = 0..7
  have d0 : v 0 * (2 * (v 0 - v 1) + 2 * (v 0 - v 2) + 2 * (v 0 - v 4)) =
      v 0 * (2 * (v 0 - v 1)) + v 0 * (2 * (v 0 - v 2)) + v 0 * (2 * (v 0 - v 4)) := by
    rw [Int.mul_add, Int.mul_add]
  have d1 : v 1 * (2 * (v 1 - v 0) + 2 * (v 1 - v 3) + 2 * (v 1 - v 5)) =
      v 1 * (2 * (v 1 - v 0)) + v 1 * (2 * (v 1 - v 3)) + v 1 * (2 * (v 1 - v 5)) := by
    rw [Int.mul_add, Int.mul_add]
  have d2 : v 2 * (2 * (v 2 - v 3) + 2 * (v 2 - v 0) + 2 * (v 2 - v 6)) =
      v 2 * (2 * (v 2 - v 3)) + v 2 * (2 * (v 2 - v 0)) + v 2 * (2 * (v 2 - v 6)) := by
    rw [Int.mul_add, Int.mul_add]
  have d3 : v 3 * (2 * (v 3 - v 2) + 2 * (v 3 - v 1) + 2 * (v 3 - v 7)) =
      v 3 * (2 * (v 3 - v 2)) + v 3 * (2 * (v 3 - v 1)) + v 3 * (2 * (v 3 - v 7)) := by
    rw [Int.mul_add, Int.mul_add]
  have d4 : v 4 * (2 * (v 4 - v 5) + 2 * (v 4 - v 6) + 2 * (v 4 - v 0)) =
      v 4 * (2 * (v 4 - v 5)) + v 4 * (2 * (v 4 - v 6)) + v 4 * (2 * (v 4 - v 0)) := by
    rw [Int.mul_add, Int.mul_add]
  have d5 : v 5 * (2 * (v 5 - v 4) + 2 * (v 5 - v 7) + 2 * (v 5 - v 1)) =
      v 5 * (2 * (v 5 - v 4)) + v 5 * (2 * (v 5 - v 7)) + v 5 * (2 * (v 5 - v 1)) := by
    rw [Int.mul_add, Int.mul_add]
  have d6 : v 6 * (2 * (v 6 - v 7) + 2 * (v 6 - v 4) + 2 * (v 6 - v 2)) =
      v 6 * (2 * (v 6 - v 7)) + v 6 * (2 * (v 6 - v 4)) + v 6 * (2 * (v 6 - v 2)) := by
    rw [Int.mul_add, Int.mul_add]
  have d7 : v 7 * (2 * (v 7 - v 6) + 2 * (v 7 - v 5) + 2 * (v 7 - v 3)) =
      v 7 * (2 * (v 7 - v 6)) + v 7 * (2 * (v 7 - v 5)) + v 7 * (2 * (v 7 - v 3)) := by
    rw [Int.mul_add, Int.mul_add]
  change 0 + v 0 * (2 * (v 0 - v 1) + 2 * (v 0 - v 2) + 2 * (v 0 - v 4))
    + v 1 * (2 * (v 1 - v 0) + 2 * (v 1 - v 3) + 2 * (v 1 - v 5))
    + v 2 * (2 * (v 2 - v 3) + 2 * (v 2 - v 0) + 2 * (v 2 - v 6))
    + v 3 * (2 * (v 3 - v 2) + 2 * (v 3 - v 1) + 2 * (v 3 - v 7))
    + v 4 * (2 * (v 4 - v 5) + 2 * (v 4 - v 6) + 2 * (v 4 - v 0))
    + v 5 * (2 * (v 5 - v 4) + 2 * (v 5 - v 7) + 2 * (v 5 - v 1))
    + v 6 * (2 * (v 6 - v 7) + 2 * (v 6 - v 4) + 2 * (v 6 - v 2))
    + v 7 * (2 * (v 7 - v 6) + 2 * (v 7 - v 5) + 2 * (v 7 - v 3)) ≤
    12 * (0 + v 0 * v 0 + v 1 * v 1 + v 2 * v 2 + v 3 * v 3 + v 4 * v 4 + v 5 * v 5 + v 6 * v 6 + v 7 * v 7)
  omega

/-- Exact 3D checkerboard eigenvector `v(x,y,z) = (-1)^{x+y+z}` attaining `L_{3D} v = 12 v` (`||K||_2^2 = 12`). -/
def checkerboard3D (i : Nat) : Int :=
  if ((i / 4) + ((i / 2) % 2) + (i % 2)) % 2 == 0 then 1 else -1

theorem pdhg_3d_checkerboard_exact_eigenvalue_12 :
    ((List.range 8).all fun i =>
      decide (torus3LapEntry checkerboard3D i = 12 * checkerboard3D i)) = true ∧
    torus3QuadForm checkerboard3D = 12 * torus3NormSq checkerboard3D := by
  decide

/-- Chambolle-Pock primal-dual metric matrix `M = [[1/eta, -sqrt(12)], [-sqrt(12), 1/eta]]`
    has strictly positive determinant `1/eta^2 - 12 > 0` iff `12 * eta^2 < 1`. -/
theorem pdhg_metric_posdef_iff_12_eta_sq_lt_1 (eta_n eta_d : Int) :
    (0 < eta_d * eta_d - 12 * (eta_n * eta_n)) ↔ (12 * (eta_n * eta_n) < eta_d * eta_d) := by
  omega

/-- TRELLIS.3 default `sparse_pdhg` step size `0.99 / sqrt(12)` gives `c = 9801/10000 < 1`
    with exact metric positivity margin `199/10000`. -/
theorem pdhg_trellis3_default_margin_exact :
    99 * 99 = 9801 ∧ 100 * 100 - 99 * 99 = 199 ∧ 9801 < 10000 := by
  decide

/-- Unconstrained PDHG linear eigenmode recurrence `x_{k+1} = (2 - 2c) x_k + (c - 1) x_{k-1}`:
    characteristic polynomial `r^2 + (2c - 2) r + (1 - c)` evaluated at `r = -1` equals `4 - 3c`,
    vanishing at the exact oscillation boundary `c = 4/3`. -/
theorem pdhg_charpoly_boundary_four_thirds_universal (c_n c_d : Int) :
    c_d + (2 * c_n - 2 * c_d) * (-1) + (c_d - c_n) = 4 * c_d - 3 * c_n := by
  omega

/-- Exact integer-scaled PDHG linear eigenmode stepper `(x_k * D^k)` for `c = cn / cd`. -/
def pdhgStepScaled (cn cd : Int) : Nat → Int → Int → Int
  | 0, _, xc => xc
  | k + 1, xp, xc =>
    let xn := (2 * cd - 2 * cn) * xc + (cn - cd) * xp
    pdhgStepScaled cn cd k (xc * cd) xn

/-- Exact 12-step contraction at TRELLIS.3 default `c = 9801/10000`: `|x_12| < 10^-6`. -/
theorem pdhg_linear_default_contraction_witness :
    let x12 := pdhgStepScaled 9801 10000 12 1 1
    let d12 : Int := (10000 : Int) ^ 12
    (-d12 < x12 * 1000000) ∧ (x12 * 1000000 < d12) := by
  decide

/-- Exact 20-step exponential divergence above boundary at `c = 3/2`: `|x_20| > 100`. -/
theorem pdhg_linear_c_three_halves_blowup_witness :
    let x20 := pdhgStepScaled 3 2 20 1 1
    let d20 : Int := (2 : Int) ^ 20
    (x20 > 100 * d20) ∨ (x20 < -100 * d20) := by
  decide

/-! ## Section 2 (P3): Dyson Hierarchical Tree-Haar, Tile-Induction Cliff, Gram Floor, Variance Bounds -/

/-- Cleared-denominator geometric row sum `dysonGeomNum p q n = sum_{k=1}^n 2^{k-1} p^k q^{n-k}`
    representing `sum_{k=1}^n 2^{k-1} (p/q)^k` over `q^n`. -/
def dysonGeomNum (p q : Int) : Nat → Int
  | 0 => 0
  | n + 1 => dysonGeomNum p q n * q + (2 ^ n : Int) * (p ^ (n + 1))

private theorem int_mul_pow (a b : Int) (m : Nat) : (a * b) ^ m = a ^ m * b ^ m := by
  induction m with
  | zero => simp
  | succ k ihk =>
    rw [Int.pow_succ, Int.pow_succ, Int.pow_succ, ihk]
    rw [Int.mul_assoc (a ^ k) (b ^ k) (a * b)]
    rw [Int.mul_comm (b ^ k) (a * b)]
    rw [← Int.mul_assoc (a ^ k) (a * b) (b ^ k)]
    rw [← Int.mul_assoc (a ^ k) a b]
    rw [Int.mul_assoc (a ^ k * a) b (b ^ k)]
    rw [Int.mul_comm b (b ^ k)]

/-- Universal geometric telescoping identity for the Dyson hierarchical row sum:
    `(q - 2p) * sum_{k=1}^n 2^{k-1} p^k q^{n-k} = p * (q^n - (2p)^n)`. -/
theorem dyson_geom_rowsum_telescope_universal (p q : Int) (n : Nat) :
    (q - 2 * p) * dysonGeomNum p q n = p * (q ^ n - (2 * p) ^ n) := by
  induction n with
  | zero =>
    simp [dysonGeomNum]
  | succ m ih =>
    simp only [dysonGeomNum]
    rw [Int.mul_add]
    have h1 : (q - 2 * p) * (dysonGeomNum p q m * q) = p * (q ^ m - (2 * p) ^ m) * q := by
      rw [← Int.mul_assoc, ih]
    rw [h1]
    have hpow2 : (2 * p) ^ m = (2 : Int) ^ m * p ^ m := int_mul_pow 2 p m
    have hpow2s : (2 * p) ^ (m + 1) = (2 : Int) ^ m * p ^ m * (2 * p) := by
      rw [Int.pow_succ, hpow2]
    have hpm1 : p ^ (m + 1) = p ^ m * p := Int.pow_succ p m
    have hqm1 : q ^ (m + 1) = q ^ m * q := Int.pow_succ q m
    rw [hqm1, hpow2s, hpm1]
    rw [Int.mul_sub, Int.sub_mul, Int.sub_mul, Int.mul_sub]
    have ha : p * q ^ m * q = p * (q ^ m * q) := Int.mul_assoc p (q ^ m) q
    have hb : p * (2 * p) ^ m * q = q * ((2 : Int) ^ m * (p ^ m * p)) := by
      rw [hpow2, Int.mul_comm (p * ((2 : Int) ^ m * p ^ m)) q]
      congr 1
      rw [Int.mul_comm p ((2 : Int) ^ m * p ^ m), Int.mul_assoc]
    have hc : 2 * p * ((2 : Int) ^ m * (p ^ m * p)) = p * ((2 : Int) ^ m * p ^ m * (2 * p)) := by
      rw [Int.mul_comm (2 * p) ((2 : Int) ^ m * (p ^ m * p))]
      rw [← Int.mul_assoc ((2 : Int) ^ m) (p ^ m) p]
      rw [Int.mul_assoc ((2 : Int) ^ m * p ^ m) p (2 * p)]
      rw [Int.mul_comm p (2 * p)]
      rw [← Int.mul_assoc ((2 : Int) ^ m * p ^ m) (2 * p) p]
      rw [Int.mul_comm ((2 : Int) ^ m * p ^ m * (2 * p)) p]
    omega

/-- Full finite-volume Dyson row sum numerator over `q^(n+1)`:
    `S_n = sum_{k=1}^n 2^{k-1} (t^k - t^{n+1})`. -/
def dysonRowSumNum (p q : Int) (n : Nat) : Int :=
  dysonGeomNum p q n * q - ((2 : Int) ^ n - 1) * (p ^ (n + 1))

/-- Universal strict row-sum upper bound (`Eq. 2.3` of `2612.47081v1`):
    for EVERY depth `n >= 1` and `0 < 2p < q`, `S_n(p/q) < S_inf(p/q) = p / (q - 2p)`. -/
theorem dyson_rowsum_strictly_below_S_inf_universal (p q : Int) (n : Nat)
    (hn : 1 ≤ n) (hp : 0 < p) (h2pq : 2 * p < q) :
    dysonRowSumNum p q n * (q - 2 * p) < p * q ^ (n + 1) := by
  unfold dysonRowSumNum
  rw [Int.sub_mul]
  have htel := dyson_geom_rowsum_telescope_universal p q n
  have h1 : dysonGeomNum p q n * q * (q - 2 * p) = p * (q ^ n - (2 * p) ^ n) * q := by
    rw [Int.mul_assoc, Int.mul_comm q (q - 2 * p), ← Int.mul_assoc, Int.mul_comm (dysonGeomNum p q n) (q - 2 * p), htel]
  rw [h1]
  have hq : 0 < q := by omega
  have h2p_pos : 0 < 2 * p := by omega
  have h2pn_pos : 0 < (2 * p) ^ n := int_pow_pos (2 * p) n h2p_pos
  have hpn1_pos : 0 < p ^ (n + 1) := int_pow_pos p (n + 1) hp
  have h2n_ge2 : (2 : Int) ≤ (2 : Int) ^ n := by
    cases n with
    | zero => omega
    | succ k =>
      have hk := int_pow_pos 2 k (by omega)
      rw [Int.pow_succ]; omega
  have hsub_pos : 0 < ((2 : Int) ^ n - 1) * p ^ (n + 1) * (q - 2 * p) := by
    exact Int.mul_pos (Int.mul_pos (by omega) hpn1_pos) (by omega)
  have hdrop : 0 < p * (2 * p) ^ n * q := Int.mul_pos (Int.mul_pos hp h2pn_pos) hq
  have hqm1 : q ^ (n + 1) = q ^ n * q := Int.pow_succ q n
  rw [hqm1, Int.mul_sub, Int.sub_mul, Int.mul_assoc p (q ^ n) q]
  omega

/-- Exact 8 orthogonal tree-Haar basis vectors for the `N = 8` Dyson hierarchical matrix. -/
def haar8Vec : Nat → List Int
  | 0 => [1, 1, 1, 1, 1, 1, 1, 1]
  | 1 => [1, 1, 1, 1, -1, -1, -1, -1]
  | 2 => [1, 1, -1, -1, 0, 0, 0, 0]
  | 3 => [0, 0, 0, 0, 1, 1, -1, -1]
  | 4 => [1, -1, 0, 0, 0, 0, 0, 0]
  | 5 => [0, 0, 1, -1, 0, 0, 0, 0]
  | 6 => [0, 0, 0, 0, 1, -1, 0, 0]
  | _ => [0, 0, 0, 0, 0, 0, 1, -1]

/-- Zero-axiom orthogonality of all 8 tree-Haar basis vectors. -/
theorem dyson_n8_haar_orthogonality :
    ((List.range 8).all fun i =>
      (List.range 8).all fun j =>
        if i == j then decide (vDot (haar8Vec i) (haar8Vec i) > 0)
        else decide (vDot (haar8Vec i) (haar8Vec j) = 0)) = true := by
  decide

/-- Symbolic `8x8` Dyson hierarchical variance matrix entry `V(w1, w2, w3)_{i,j}` with `V_{ii} = 0`. -/
def dyson8Entry (w1 w2 w3 : Int) (i j : Nat) : Int :=
  if i == j then 0
  else if (i ^^^ j) < 2 then w1
  else if (i ^^^ j) < 4 then w2
  else w3

def dyson8Row (w1 w2 w3 : Int) (i : Nat) : List Int :=
  (List.range 8).map (fun j => dyson8Entry w1 w2 w3 i j)

def dyson8MulVec (w1 w2 w3 : Int) (v : List Int) : List Int :=
  (List.range 8).map (fun i => vDot (dyson8Row w1 w2 w3 i) v)

def vScale (c : Int) : List Int → List Int
  | [] => []
  | x :: xs => (c * x) :: vScale c xs

/-- Universal symbolic tree-Haar diagonalization of the `8x8` Dyson variance matrix for ALL `(w1, w2, w3)`:
    eigenvalues are `w1 + 2w2 + 4w3`, `w1 + 2w2 - 4w3`, `w1 - 2w2` (mult 2), and `-w1` (mult 4). -/
theorem dyson_n8_haar_eigenvectors_universal (w1 w2 w3 : Int) :
    dyson8MulVec w1 w2 w3 (haar8Vec 0) = vScale (w1 + 2 * w2 + 4 * w3) (haar8Vec 0) ∧
    dyson8MulVec w1 w2 w3 (haar8Vec 1) = vScale (w1 + 2 * w2 - 4 * w3) (haar8Vec 1) ∧
    dyson8MulVec w1 w2 w3 (haar8Vec 2) = vScale (w1 - 2 * w2) (haar8Vec 2) ∧
    dyson8MulVec w1 w2 w3 (haar8Vec 3) = vScale (w1 - 2 * w2) (haar8Vec 3) ∧
    dyson8MulVec w1 w2 w3 (haar8Vec 4) = vScale (-w1) (haar8Vec 4) ∧
    dyson8MulVec w1 w2 w3 (haar8Vec 5) = vScale (-w1) (haar8Vec 5) ∧
    dyson8MulVec w1 w2 w3 (haar8Vec 6) = vScale (-w1) (haar8Vec 6) ∧
    dyson8MulVec w1 w2 w3 (haar8Vec 7) = vScale (-w1) (haar8Vec 7) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    (simp [dyson8MulVec, dyson8Row, dyson8Entry, haar8Vec, vDot, vScale, List.range, List.range.loop]; omega)

/-- Zero-diagonal negativity of the Dyson leaf shell (`lambda_1 = -w1 < 0`). -/
theorem dyson_n8_leaf_shell_negative_universal (w1 : Int) (hw1 : 0 < w1) :
    -w1 < 0 := by
  omega

/-- Universal PSD diagonal shift theorem: adding diagonal `v_diag = w1` shifts ALL 8 Dyson Haar
    eigenvalues to `>= 0` whenever `w1 >= w2 >= w3 >= 0`. -/
theorem dyson_n8_diag_shift_psd_universal (w1 w2 w3 : Int)
    (h12 : w2 ≤ w1) (h23 : w3 ≤ w2) (h3 : 0 ≤ w3) :
    0 ≤ (w1 + 2 * w2 + 4 * w3) + w1 ∧
    0 ≤ (w1 + 2 * w2 - 4 * w3) + w1 ∧
    0 ≤ (w1 - 2 * w2) + w1 ∧
    0 ≤ (-w1) + w1 := by
  omega

/-- Exact `N = 8` Dyson tree-Haar spectrum at `t = 1/3` (`rho = log_2 3 in (4/3, 2)`):
    `[50, 34, 10, 10, -26, -26, -26, -26] / 81`, with row sum `50/81 < 1 = S_inf`. -/
theorem dyson_n8_exact_spectrum_t_one_third :
    let w1 : Int := 26; let w2 : Int := 8; let w3 : Int := 2
    w1 + 2 * w2 + 4 * w3 = 50 ∧
    w1 + 2 * w2 - 4 * w3 = 34 ∧
    w1 - 2 * w2 = 10 ∧
    (-w1) = -26 ∧
    50 < 81 := by
  decide

/-- Exact `N = 8` Dyson tree-Haar spectrum at `t = 1/4` (`rho = 2` boundary):
    `[105, 81, 33, 33, -63, -63, -63, -63] / 256`, with row sum `105/256 < 1/2 = S_inf`. -/
theorem dyson_n8_exact_spectrum_t_one_fourth :
    let w1 : Int := 63; let w2 : Int := 15; let w3 : Int := 3
    w1 + 2 * w2 + 4 * w3 = 105 ∧
    w1 + 2 * w2 - 4 * w3 = 81 ∧
    w1 - 2 * w2 = 33 ∧
    (-w1) = -63 ∧
    105 * 2 < 256 := by
  decide

/-- Symbolic `16x16` Dyson hierarchical variance matrix entry `V_16(w1, w2, w3, w4)`. -/
def dyson16Entry (w1 w2 w3 w4 : Int) (i j : Nat) : Int :=
  if i == j then 0
  else if (i ^^^ j) < 2 then w1
  else if (i ^^^ j) < 4 then w2
  else if (i ^^^ j) < 8 then w3
  else w4

def dyson16Row (w1 w2 w3 w4 : Int) (i : Nat) : List Int :=
  (List.range 16).map (fun j => dyson16Entry w1 w2 w3 w4 i j)

def dyson16MulVec (w1 w2 w3 w4 : Int) (v : List Int) : List Int :=
  (List.range 16).map (fun i => vDot (dyson16Row w1 w2 w3 w4 i) v)

def haar16Rep : Nat → List Int
  | 0 => [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  | 1 => [1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1]
  | 2 => [1, 1, 1, 1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0]
  | 3 => [1, 1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  | _ => [1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

/-- Universal symbolic `N = 16` Dyson tree-Haar shell eigenvalue theorem across all 5 shells. -/
theorem dyson_n16_haar_shells_universal (w1 w2 w3 w4 : Int) :
    dyson16MulVec w1 w2 w3 w4 (haar16Rep 0) = vScale (w1 + 2 * w2 + 4 * w3 + 8 * w4) (haar16Rep 0) ∧
    dyson16MulVec w1 w2 w3 w4 (haar16Rep 1) = vScale (w1 + 2 * w2 + 4 * w3 - 8 * w4) (haar16Rep 1) ∧
    dyson16MulVec w1 w2 w3 w4 (haar16Rep 2) = vScale (w1 + 2 * w2 - 4 * w3) (haar16Rep 2) ∧
    dyson16MulVec w1 w2 w3 w4 (haar16Rep 3) = vScale (w1 - 2 * w2) (haar16Rep 3) ∧
    dyson16MulVec w1 w2 w3 w4 (haar16Rep 4) = vScale (-w1) (haar16Rep 4) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;>
    (simp [dyson16MulVec, dyson16Row, dyson16Entry, haar16Rep, vDot, vScale, List.range, List.range.loop]; omega)

/-- Exact `N = 16` Dyson tree-Haar shell spectrum at `t = 1/3` over `243`:
    `[20/27, 148/243, 100/243, 28/243, -80/243]`. -/
theorem dyson_n16_exact_spectrum_t_one_third :
    let w1 : Int := 80; let w2 : Int := 26; let w3 : Int := 8; let w4 : Int := 2
    w1 + 2 * w2 + 4 * w3 + 8 * w4 = 180 ∧
    180 * 27 = 20 * 243 ∧
    w1 + 2 * w2 + 4 * w3 - 8 * w4 = 148 ∧
    w1 + 2 * w2 - 4 * w3 = 100 ∧
    w1 - 2 * w2 = 28 ∧
    (-w1) = -80 := by
  decide

/-- Exact single-step tile-free mean-field barrier (`2612.47081v1` Sec. 5):
    `2 - rho > rho/2` iff `rho < 4/3`. -/
theorem tile_single_step_mean_field_barrier_iff (p q : Int) :
    (2 * (2 * q - p) > p) ↔ (3 * p < 4 * q) := by
  omega

/-- Universal exact algebraic tile-induction margin identity (`2612.47081v1` Appendix D.4):
    with `sigma = s/d` (`rho = 2s/d`, `alpha = (2s - d)/d`, `e = (2d - 2s)/d`),
    `e + alpha * (1 - sigma^j) - (1 - sigma^{j+1}) = (1 - sigma) * sigma^j` (cleared over `d^{j+1}`). -/
theorem tile_induction_exact_margin_universal (s d : Int) (j : Nat) :
    (2 * d - 2 * s) * d ^ j + (2 * s - d) * (d ^ j - s ^ j) - (d ^ (j + 1) - s ^ (j + 1)) =
      (d - s) * s ^ j := by
  have hd : d ^ (j + 1) = d ^ j * d := Int.pow_succ d j
  have hs : s ^ (j + 1) = s ^ j * s := Int.pow_succ s j
  rw [hd, hs, Int.sub_mul, Int.mul_sub, Int.sub_mul, Int.sub_mul, Int.sub_mul]
  have h1 : 2 * d * d ^ j = 2 * (d ^ j * d) := by
    rw [Int.mul_assoc 2 d (d ^ j), Int.mul_comm d (d ^ j)]
  have h2 : d * d ^ j = d ^ j * d := Int.mul_comm d (d ^ j)
  have h3 : 2 * s * s ^ j = 2 * (s ^ j * s) := by
    rw [Int.mul_assoc 2 s (s ^ j), Int.mul_comm s (s ^ j)]
  have h4 : s * s ^ j = s ^ j * s := Int.mul_comm s (s ^ j)
  omega

/-- Positivity of the tile-induction step margin `(1 - sigma) * sigma^j > 0` for all `0 < s < d`. -/
theorem tile_induction_margin_strictly_pos_universal (s d : Int) (j : Nat)
    (hs : 0 < s) (hsd : s < d) :
    0 < (d - s) * s ^ j := by
  exact Int.mul_pos (by omega) (int_pow_pos s j hs)

/-- Exact crossing equivalence: `x_j = 1 - sigma^j > sigma` iff `sigma^j + sigma < 1`
    (cleared over `d^{j+1}`). -/
theorem tile_induction_crossing_iff_universal (s d : Int) (j : Nat) :
    ((d ^ j - s ^ j) * d > s * d ^ j) ↔ (s ^ j * d + s * d ^ j < d ^ (j + 1)) := by
  rw [Int.sub_mul, Int.pow_succ]
  omega

/-- Exact collision with golden-ratio cliff (`weft-loom` `pc-cesaro` `golden_ratio_cliff_iff`):
    at `j = 2`, `sigma^2 + sigma < 1` iff `(2 * sigma + 1)^2 < 5`. -/
theorem tile_induction_j2_golden_ratio_cliff_iff (s d : Int) :
    (s * s + s * d < d * d) ↔ ((2 * s + d) * (2 * s + d) < 5 * (d * d)) := by
  have hexp : (2 * s + d) * (2 * s + d) = 4 * (s * s) + 4 * (s * d) + d * d := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have h1 : 2 * s * (2 * s) = 4 * (s * s) := by
      rw [Int.mul_assoc 2 s (2 * s), Int.mul_comm s (2 * s), Int.mul_assoc 2 s s, ← Int.mul_assoc 2 2 (s * s)]; rfl
    have h2 : 2 * s * d = 2 * (s * d) := Int.mul_assoc 2 s d
    have h3 : d * (2 * s) = 2 * (s * d) := by
      rw [Int.mul_comm d (2 * s), Int.mul_assoc 2 s d]
    omega
  omega

/-- Exact rational witnesses bracketing the `j = 2` golden-ratio cliff:
    `rho = 6/5` (`sigma = 3/5`) crosses at `j = 2` (`16/25 > 3/5`, margin `1/25`),
    while `rho = 5/4` (`sigma = 5/8`) fails `j = 2` (`39/64 < 5/8`) and crosses at `j = 3` (`387/512 > 5/8`). -/
theorem tile_induction_j2_golden_bracket_witnesses :
    (3 * 3 + 3 * 5 < 5 * 5) ∧ (5 * 5 - 3 * 3 = 16) ∧ (16 * 5 - 3 * 25 = 5) ∧
    (5 * 5 + 5 * 8 ≥ 8 * 8) ∧ (8 * 8 - 5 * 5 = 39) ∧
    (5 ^ 3 + 5 * 8 ^ 2 < 8 ^ 3) ∧ (8 ^ 3 - 5 ^ 3 = 387) ∧ (387 - 5 * 64 = 67) := by
  decide

/-- Exact crossing at the mean-field boundary `rho = 4/3` (`sigma = 2/3`):
    fails `j = 2` (`5/9 < 2/3`), crosses at `j = 3` (`19/27 > 2/3`, exact margin `1/27`). -/
theorem tile_induction_rho_4_3_exact_j3 :
    (2 ^ 2 + 2 * 3 ≥ 3 ^ 2) ∧ (3 ^ 2 - 2 ^ 2 = 5) ∧
    (2 ^ 3 + 2 * 3 ^ 2 < 3 ^ 3) ∧ (3 ^ 3 - 2 ^ 3 = 19) ∧ (19 - 2 * 9 = 1) := by
  decide

/-- Exact Appendix J certification at `rho = 3/2` (`sigma = 3/4`):
    `x_1 = 1/4, x_2 = 7/16, x_3 = 37/64, x_4 = 175/256 < 3/4`,
    crossing at `j* = 5` with `x_5 = 781/1024 > 3/4` and exact margin `13/1024`. -/
theorem tile_induction_appJ_rho_3_2_exact_j5 :
    4 ^ 1 - 3 ^ 1 = 1 ∧
    4 ^ 2 - 3 ^ 2 = 7 ∧
    4 ^ 3 - 3 ^ 3 = 37 ∧
    4 ^ 4 - 3 ^ 4 = 175 ∧ 175 * 4 < 3 * 256 ∧
    4 ^ 5 - 3 ^ 5 = 781 ∧ 781 > 3 * 256 ∧ 781 - 3 * 256 = 13 := by
  decide

/-- Exact crossing witnesses at `rho = 8/5` (`j* = 8`) and `rho = 7/4` (`j* = 16`). -/
theorem tile_induction_rho_8_5_j8_and_7_4_j16 :
    (4 ^ 7 + 4 * 5 ^ 6 ≥ 5 ^ 7) ∧ (4 ^ 8 + 4 * 5 ^ 7 < 5 ^ 8) ∧
    (5 ^ 8 - 4 ^ 8 = 325089) ∧ (325089 - 4 * 5 ^ 7 = 12589) ∧
    (7 ^ 15 + 7 * 8 ^ 14 ≥ 8 ^ 15) ∧ (7 ^ 16 + 7 * 8 ^ 15 < 8 ^ 16) := by
  decide

/-- Exact crossing witnesses at `rho = 9/5` (`j* = 22`) and `rho = 19/10` (`j* = 59`),
    certifying the rapid divergence of tile-induction depth `j*(rho)` as `rho -> 2`. -/
theorem tile_induction_rho_9_5_j22_and_19_10_j59 :
    (9 ^ 21 + 9 * 10 ^ 20 ≥ 10 ^ 21) ∧ (9 ^ 22 + 9 * 10 ^ 21 < 10 ^ 22) ∧
    (19 ^ 58 + 19 * 20 ^ 57 ≥ 20 ^ 58) ∧ (19 ^ 59 + 19 * 20 ^ 58 < 20 ^ 59) := by
  decide

/-- Monotonicity of `sigma^j + sigma` in `sigma >= 0`, showing `j*(rho)` is non-decreasing in `rho`. -/
theorem tile_induction_crossing_monotone_in_sigma (s1 s2 d : Int) (j : Nat)
    (hd : 0 < d) (hs1 : 0 ≤ s1) (hle : s1 ≤ s2) :
    s1 ^ j * d + s1 * d ^ j ≤ s2 ^ j * d + s2 * d ^ j := by
  have hp := int_pow_mono_nonneg s1 s2 j hs1 hle
  have h1 : s1 ^ j * d ≤ s2 ^ j * d := Int.mul_le_mul_of_nonneg_right hp (by omega)
  have hdj : 0 ≤ d ^ j := int_pow_nonneg d j (by omega)
  have h2 : s1 * d ^ j ≤ s2 * d ^ j := Int.mul_le_mul_of_nonneg_right hle hdj
  omega

/-- Universal step contraction of the error-decay exponent `d_*` in Appendix D (`Eq. D.2`):
    if `16 * s <= a * p` and `16 * d_next <= s`, then `256 * d_next <= a * p`. -/
theorem tile_induction_exponent_contraction_universal (a p s d_next : Int)
    (h1 : 16 * s ≤ a * p) (h2 : 16 * d_next ≤ s) :
    256 * d_next ≤ a * p := by
  omega

/-- Universal finite-volume replica Gram-matrix positivity (`2612.47081v1` Appendix I):
    for any finite family of equal-length spin configurations `vs`, `sum_{a,b} <v_a, v_b> >= 0`. -/
theorem spin_replica_gram_sum_nonneg_universal (d : Nat) (vs : List (List Int))
    (hlen : ∀ v ∈ vs, v.length = d) :
    0 ≤ doubleDotSum vs := by
  rw [← vSum_normSq_eq_double_dot d vs hlen]
  exact vNormSq_nonneg (vListSum d vs)

/-- Universal negative-overlap obstruction floor (`Appendix I`):
    if `m + 1` spin vectors of squared norm `N > 0` have every off-diagonal overlap `<= -c/D` (`D > 0`),
    so `D * doubleDotSum <= (m + 1) * N * (D - m * c)`, then `m * c <= D` (i.e. `min_{a<b} q_{ab} >= -1/m`). -/
theorem gram_uniform_negative_overlap_floor_universal (m : Nat) (N c D gramSum : Int)
    (hN : 0 < N) (hD : 0 < D) (hgram : 0 ≤ gramSum)
    (hub : D * gramSum ≤ ((m : Int) + 1) * N * (D - (m : Int) * c)) :
    (m : Int) * c ≤ D := by
  have hpos : 0 ≤ D * gramSum := Int.mul_nonneg (by omega) hgram
  have hprod : 0 ≤ ((m : Int) + 1) * N * (D - (m : Int) * c) := by omega
  have hmn : 0 < ((m : Int) + 1) * N := Int.mul_pos (by omega) hN
  by_cases hgt : D < (m : Int) * c
  · have hneg : D - (m : Int) * c < 0 := by omega
    have hcontra : ((m : Int) + 1) * N * (D - (m : Int) * c) < 0 := by
      have hp := Int.mul_pos hmn (by omega : 0 < (m : Int) * c - D)
      have heq : ((m : Int) + 1) * N * ((m : Int) * c - D) =
          -(((m : Int) + 1) * N * (D - (m : Int) * c)) := by
        rw [Int.mul_sub, Int.mul_sub]; omega
      omega
    omega
  · omega

/-- Concrete Gram-matrix contradiction witnesses at `m = 2, 3, 4, 5` for `c = 1/m + 1/100`:
    `(m + 1) * (1 - m * c) = -3/50, -3/25, -1/5, -3/10 < 0`. -/
theorem gram_obstruction_witnesses_m2_to_m5 :
    (2 + 1) * (100 - 2 * 51) = -6 ∧ (-6 : Int) * 50 = -3 * 100 ∧
    (3 + 1) * (300 - 3 * 103) = -36 ∧ (-36 : Int) * 25 = -3 * 300 ∧
    (4 + 1) * (100 - 4 * 26) = -20 ∧ (-20 : Int) * 5 = -1 * 100 ∧
    (5 + 1) * (100 - 5 * 21) = -30 ∧ (-30 : Int) * 10 = -3 * 100 := by
  decide

/-- Universal proof of Appendix I's nonnegative cost inequality (`2612.47081v1` Appendix I):
    for `D(x) = x + r + s + (2 / s^4) * (x^2 - r^2)^2` (cleared over denominator `D > 0` with `0 < s <= r <= D`),
    whenever `x > s - r`, `D(x) >= 2 * r` holds identically. -/
theorem appendixI_cost_D_lower_bound_universal (x r s D : Int)
    (hs : 0 < s) (hsr : s ≤ r) (hrD : r ≤ D) (hx : s - r < x) :
    2 * r * (s ^ 4) ≤ (s ^ 4) * (x + r + s) + 2 * D * ((x * x - r * r) * (x * x - r * r)) := by
  have hs4_pos : 0 < s ^ 4 := int_pow_pos s 4 hs
  have hD_pos : 0 < D := by omega
  by_cases hcase : r - s ≤ x
  · have hlin : 2 * r * (s ^ 4) ≤ (s ^ 4) * (x + r + s) := by
      have hm := Int.mul_le_mul_of_nonneg_left (by omega : 2 * r ≤ x + r + s) (by omega : 0 ≤ s ^ 4)
      rw [Int.mul_comm (2 * r) (s ^ 4)]
      exact hm
    have hsq := int_sq_nonneg (x * x - r * r)
    have h2 : 0 ≤ 2 * D * ((x * x - r * r) * (x * x - r * r)) :=
      Int.mul_nonneg (by omega) hsq
    omega
  · have hrx : s < r - x := by omega
    have hpx : s < r + x := by omega
    have hprod : s * s < (r - x) * (r + x) := by
      have h1 : s * s < s * (r + x) := Int.mul_lt_mul_of_pos_left hpx hs
      have h2 : s * (r + x) < (r - x) * (r + x) := Int.mul_lt_mul_of_pos_right hrx (by omega)
      omega
    have hdiff : (r - x) * (r + x) = r * r - x * x := by
      rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm x r]; omega
    have hsq_s2 : (s * s) * (s * s) = s ^ 4 := by
      simp [Int.pow_succ, Int.mul_assoc]
    have hsq_gt : s ^ 4 < (r * r - x * x) * (r * r - x * x) := by
      have hs2_pos : 0 < s * s := Int.mul_pos hs hs
      have h1 : (s * s) * (s * s) < (s * s) * (r * r - x * x) :=
        Int.mul_lt_mul_of_pos_left (by omega) hs2_pos
      have h2 : (s * s) * (r * r - x * x) < (r * r - x * x) * (r * r - x * x) :=
        Int.mul_lt_mul_of_pos_right (by omega) (by omega)
      omega
    have hflip : (x * x - r * r) * (x * x - r * r) = (r * r - x * x) * (r * r - x * x) := by
      have hneg : x * x - r * r = -(r * r - x * x) := by omega
      rw [hneg, Int.neg_mul, Int.mul_neg, Int.neg_neg]
    have hterm1 : 0 < (s ^ 4) * (x + r + s) := Int.mul_pos hs4_pos (by omega)
    have h2r_le_2D : 2 * r ≤ 2 * D := by omega
    have hterm2 : 2 * r * (s ^ 4) ≤ 2 * D * ((x * x - r * r) * (x * x - r * r)) := by
      have h1 : 2 * r * (s ^ 4) ≤ 2 * D * (s ^ 4) :=
        Int.mul_le_mul_of_nonneg_right h2r_le_2D (by omega)
      have h2 : 2 * D * (s ^ 4) ≤ 2 * D * ((x * x - r * r) * (x * x - r * r)) :=
        Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
      omega
    omega

/-- Universal squared-overlap inequality for `0 <= a, b <= D`:
    `(a^2 - b^2)^2 <= 4 * D^2 * (a - b)^2` (proving `W_N = Var_*(q^2) <= 4 Var_*(|q|)`). -/
theorem overlap_sq_diff_le_four_abs_diff_universal (a b D : Int)
    (ha : 0 ≤ a) (haD : a ≤ D) (hb : 0 ≤ b) (hbD : b ≤ D) :
    (a * a - b * b) * (a * a - b * b) ≤ 4 * (D * D) * ((a - b) * (a - b)) := by
  have hfac : a * a - b * b = (a + b) * (a - b) := by
    rw [Int.add_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm b a]; omega
  have hsum_le : (a + b) * (a + b) ≤ 4 * (D * D) := by
    have h1 : (a + b) * (a + b) ≤ (2 * D) * (2 * D) :=
      int_mul_le_mul_nonneg (a + b) (2 * D) (a + b) (2 * D) (by omega) (by omega) (by omega) (by omega)
    have h2 : (2 * D) * (2 * D) = 4 * (D * D) := by
      rw [Int.mul_assoc 2 D (2 * D), Int.mul_comm D (2 * D), Int.mul_assoc 2 D D, ← Int.mul_assoc 2 2 (D * D)]; rfl
    omega
  have hmul : ((a + b) * (a - b)) * ((a + b) * (a - b)) =
      ((a + b) * (a + b)) * ((a - b) * (a - b)) := by
    rw [Int.mul_assoc (a + b) (a - b) ((a + b) * (a - b))]
    rw [← Int.mul_assoc (a - b) (a + b) (a - b)]
    rw [Int.mul_comm (a - b) (a + b)]
    rw [Int.mul_assoc (a + b) (a - b) (a - b)]
    rw [← Int.mul_assoc (a + b) (a + b) ((a - b) * (a - b))]
  rw [hfac, hmul]
  exact Int.mul_le_mul_of_nonneg_right hsum_le (int_sq_nonneg (a - b))

/-- Universal Theorem 1 (`Eq. 3.1`) & Brascamp-Lieb total-vs-thermal variance chain:
    `W <= 4 * V_abs`, `V_abs <= V`, `V_abs = T_N + V_dis`, and `V_abs <= 2 * T_N`
    jointly imply `W <= 8 * T_N` and `V_dis <= T_N`. -/
theorem overlap_var_chain_and_eighth_factor_universal (W V_abs V T_N V_dis : Int)
    (hW : W ≤ 4 * V_abs) (hV : V_abs ≤ V) (hdecomp : V_abs = T_N + V_dis)
    (hBL : V_abs ≤ 2 * T_N) :
    W ≤ 8 * T_N ∧ W ≤ 4 * V ∧ V_dis ≤ T_N := by
  omega

/-- Universal algebraic core of Lemma 2 (`2612.47081v1` Appendix E):
    from `4 * Y_var = 4 * B + M_var` (`B >= 0`), `V_N = chi_part + 2 * B + M_var`,
    and Brascamp-Lieb `Y_var <= chi_part`, it follows that `V_N <= 5 * chi_part` (`V_N <= 5 * chi_N / N`). -/
theorem lemma2_five_chi_algebraic_bound_universal (B M_var Y_var V_N chi_part : Int)
    (hB : 0 ≤ B)
    (hY : 4 * Y_var = 4 * B + M_var)
    (hV : V_N = chi_part + 2 * B + M_var)
    (hBL : Y_var ≤ chi_part) :
    V_N ≤ 5 * chi_part := by
  omega

/-- Zero-axiom exact rational 2-sample ensemble witness (`T_N = 3/16`, `Var_dis = 1/16`,
    `Var_*(|q|) = 1/4 = (4/3) * T_N in (T_N, 2*T_N]`) + Theorem 2 high-T concentration checks
    `beta^2 * S_inf < 1` at `S_inf = 1` (`T = 11/10`) and `S_inf = 1/2` (`T = 3/4`). -/
theorem bl_rational_ensemble_witness_and_high_temp_dyson :
    let t_n : Int := 3; let v_dis : Int := 1; let v_star : Int := 4
    v_star = t_n + v_dis ∧ t_n < v_star ∧ v_star ≤ 2 * t_n ∧
    v_star * 3 = 4 * t_n ∧
    (10 * 10 * 1 < 11 * 11) ∧
    (4 * 4 * 1 < 2 * 3 * 3) := by
  decide

end Trellis3S3FlowDysonTreeHaar
