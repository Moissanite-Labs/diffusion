/-!
Collection of independent integer and rational identities motivated by diffusion
and reversible Markov models. This is not a formalized bridge between physical
models. The scalar shrinkage reading as Gaussian denoising assumes a Gaussian
prior and additive Gaussian noise; neither distribution is defined here.

Q is an integer pair (num, den) with den > 0. Rational equality is
cross-multiplication; the listed arithmetic operations respect it.
-/

namespace DiffusionThermal

theorem pow_two_eq_mul (a : Int) : a ^ 2 = a * a := by
  rw [Int.pow_succ, Int.pow_one]

theorem sq_nonneg_mul (m : Int) : 0 ≤ m * m := by
  have h := Int.sq_nonneg m
  rwa [pow_two_eq_mul m] at h

theorem sq_pos_of_ne_zero {m : Int} (hm : m ≠ 0) : 0 < m * m := by
  have hnn : 0 ≤ m * m := sq_nonneg_mul m
  exact Int.lt_of_not_ge fun hle => Int.mul_ne_zero hm hm (Int.le_antisymm hle hnn)

theorem sq_zero_iff (t : Int) : t * t = 0 ↔ t = 0 := by
  constructor
  · intro h
    exact (Int.mul_eq_zero.mp h).elim id id
  · intro h
    rw [h]
    exact Int.mul_zero 0

theorem int_pos_ne_zero {a : Int} (h : 0 < a) : a ≠ 0 := Int.ne_of_gt h

structure Q where
  num : Int
  den : Int
  den_pos : 0 < den

def qeq (a b : Q) : Prop := a.num * b.den = b.num * a.den

def Q.add (a b : Q) : Q where
  num := a.num * b.den + b.num * a.den
  den := a.den * b.den
  den_pos := Int.mul_pos a.den_pos b.den_pos

def Q.neg (a : Q) : Q where
  num := -a.num
  den := a.den
  den_pos := a.den_pos

def Q.mul (a b : Q) : Q where
  num := a.num * b.num
  den := a.den * b.den
  den_pos := Int.mul_pos a.den_pos b.den_pos

def Q.zero : Q where
  num := 0
  den := 1
  den_pos := Int.zero_lt_one

def Q.one : Q where
  num := 1
  den := 1
  den_pos := Int.zero_lt_one

def Q.sub (a b : Q) : Q := a.add b.neg

def Q.inv (a : Q) (hn : a.num ≠ 0) : Q where
  num := a.den * a.num.sign
  den := a.num.natAbs
  den_pos := Int.ofNat_lt.mpr (Int.natAbs_pos.mpr hn)

def Q.pos (a : Q) : Prop := 0 < a.num

theorem qeq_refl (a : Q) : qeq a a := rfl

theorem qeq_symm {a b : Q} (h : qeq a b) : qeq b a := by
  unfold qeq at *
  exact h.symm

theorem qeq_trans {a b c : Q} (hab : qeq a b) (hbc : qeq b c) : qeq a c := by
  unfold qeq at *
  apply Int.eq_of_mul_eq_mul_right (int_pos_ne_zero b.den_pos)
  calc
    a.num * c.den * b.den = a.num * b.den * c.den := by grind
    _ = b.num * a.den * c.den := by rw [hab]
    _ = b.num * c.den * a.den := by grind
    _ = c.num * b.den * a.den := by rw [hbc]
    _ = c.num * a.den * b.den := by grind

theorem Q.add_comm (a b : Q) : qeq (a.add b) (b.add a) := by
  unfold qeq Q.add
  grind

theorem Q.add_assoc (a b c : Q) : qeq ((a.add b).add c) (a.add (b.add c)) := by
  unfold qeq Q.add
  grind

theorem Q.mul_comm (a b : Q) : qeq (a.mul b) (b.mul a) := by
  unfold qeq Q.mul
  grind

theorem Q.mul_assoc (a b c : Q) : qeq ((a.mul b).mul c) (a.mul (b.mul c)) := by
  unfold qeq Q.mul
  grind

theorem Q.mul_add (a b c : Q) : qeq (a.mul (b.add c)) ((a.mul b).add (a.mul c)) := by
  unfold qeq Q.mul Q.add
  grind

theorem Q.add_mul (a b c : Q) : qeq ((a.add b).mul c) ((a.mul c).add (b.mul c)) := by
  unfold qeq Q.mul Q.add
  grind

theorem Q.zero_add (a : Q) : qeq (Q.zero.add a) a := by
  unfold qeq Q.add Q.zero
  grind

theorem Q.add_zero (a : Q) : qeq (a.add Q.zero) a := by
  unfold qeq Q.add Q.zero
  grind

theorem Q.one_mul (a : Q) : qeq (Q.one.mul a) a := by
  unfold qeq Q.mul Q.one
  grind

theorem Q.mul_one (a : Q) : qeq (a.mul Q.one) a := by
  unfold qeq Q.mul Q.one
  grind

theorem Q.zero_mul (a : Q) : qeq (Q.zero.mul a) Q.zero := by
  unfold qeq Q.mul Q.zero
  grind

theorem Q.mul_zero (a : Q) : qeq (a.mul Q.zero) Q.zero := by
  unfold qeq Q.mul Q.zero
  grind

theorem Q.add_neg_self (a : Q) : qeq (a.add a.neg) Q.zero := by
  unfold qeq Q.add Q.neg Q.zero
  grind

theorem Q.neg_congr {a b : Q} (h : qeq a b) : qeq a.neg b.neg := by
  unfold qeq Q.neg at *
  grind

theorem Q.add_congr {a a' b b' : Q} (ha : qeq a a') (hb : qeq b b') :
    qeq (a.add b) (a'.add b') := by
  unfold qeq Q.add at *
  grind

theorem Q.mul_congr {a a' b b' : Q} (ha : qeq a a') (hb : qeq b b') :
    qeq (a.mul b) (a'.mul b') := by
  unfold qeq Q.mul at *
  grind

theorem Q.sub_congr {a a' b b' : Q} (ha : qeq a a') (hb : qeq b b') :
    qeq (a.sub b) (a'.sub b') := by
  unfold Q.sub
  exact Q.add_congr ha (Q.neg_congr hb)

theorem Q.mul_inv_cancel (a : Q) (hn : a.num ≠ 0) : qeq (a.mul (a.inv hn)) Q.one := by
  unfold qeq Q.mul Q.inv Q.one
  rw [Int.mul_one, Int.one_mul]
  have hsign : a.num * a.num.sign = ↑(a.num.natAbs) := Int.mul_sign_self a.num
  calc
    a.num * (a.den * a.num.sign) = a.den * (a.num * a.num.sign) := by grind
    _ = a.den * ↑(a.num.natAbs) := by rw [hsign]

theorem Q.mul_left_cancel {b x y : Q} (hb : b.num ≠ 0) (h : qeq (b.mul x) (b.mul y)) :
    qeq x y := by
  unfold qeq Q.mul at *
  have hd := int_pos_ne_zero b.den_pos
  have h1 : b.num * (x.num * (b.den * y.den)) = b.num * (y.num * (b.den * x.den)) := by
    grind
  have h2 : x.num * (b.den * y.den) = y.num * (b.den * x.den) :=
    Int.eq_of_mul_eq_mul_left hb h1
  have h3 : b.den * (x.num * y.den) = b.den * (y.num * x.den) := by
    grind
  exact Int.eq_of_mul_eq_mul_left hd h3

theorem Q.inv_congr {a b : Q} (ha : a.num ≠ 0) (hb : b.num ≠ 0) (h : qeq a b) :
    qeq (a.inv ha) (b.inv hb) := by
  have hone : qeq (a.mul (a.inv ha)) (b.mul (b.inv hb)) :=
    qeq_trans (Q.mul_inv_cancel a ha) (qeq_symm (Q.mul_inv_cancel b hb))
  have hswap : qeq (b.mul (b.inv hb)) (a.mul (b.inv hb)) :=
    Q.mul_congr (qeq_symm h) (qeq_refl (b.inv hb))
  exact Q.mul_left_cancel ha (qeq_trans hone hswap)

theorem Q.add_pos_of_pos {a b : Q} (ha : Q.pos a) (hb : Q.pos b) : Q.pos (a.add b) := by
  unfold Q.pos Q.add
  have h1 : 0 < a.num * b.den := Int.mul_pos ha b.den_pos
  have h2 : 0 < b.num * a.den := Int.mul_pos hb a.den_pos
  simpa [Int.zero_add] using Int.add_lt_add h1 h2

theorem Q.mul_pos_of_pos {a b : Q} (ha : Q.pos a) (hb : Q.pos b) : Q.pos (a.mul b) := by
  unfold Q.pos Q.mul
  exact Int.mul_pos ha hb

theorem Q.inv_pos_of_pos {a : Q} (ha : Q.pos a) : Q.pos (a.inv (int_pos_ne_zero ha)) := by
  unfold Q.pos Q.inv
  rw [Int.sign_eq_one_of_pos ha, Int.mul_one]
  exact a.den_pos

/-! ## Scalar Tweedie, Tikhonov and Woodbury forms (Gaussian interpretation external) -/

def Q.tikhonov (sigma2 lam : Q) (h : (Q.one.add (sigma2.mul lam)).num ≠ 0) : Q :=
  (Q.one.add (sigma2.mul lam)).inv h

def Q.woodbury (sigma2 lam : Q) (h : (Q.one.add (sigma2.mul lam)).num ≠ 0) : Q :=
  Q.one.sub ((sigma2.mul lam).mul ((Q.one.add (sigma2.mul lam)).inv h))

def Q.tweedie (tau sigma2 : Q) (h : (tau.add sigma2).num ≠ 0) : Q :=
  tau.mul ((tau.add sigma2).inv h)

/-- Cleared identity of the three scalar formulas.
`sigma2 = sN / sD`, `lam = lN / lD`.
Tikhonov numerator `sD * lD` over `sD * lD + sN * lN`,
Tweedie numerator `lD * sD` over `lD * sD + lN * sN`,
Woodbury numerator `(sD * lD + sN * lN) - sN * lN`. -/
theorem tweedie_tikhonov_woodbury_cleared (sN sD lN lD : Int) :
    sD * lD = lD * sD ∧
      sD * lD + sN * lN = lD * sD + lN * sN ∧
        (sD * lD + sN * lN) - sN * lN = sD * lD := by
  grind

theorem prec_sum_pos (sN sD lN lD : Int)
    (hsN : 0 < sN) (hsD : 0 < sD) (hlN : 0 < lN) (hlD : 0 < lD) :
    0 < sD * lD + sN * lN := by
  simpa [Int.zero_add] using
    Int.add_lt_add (Int.mul_pos hsD hlD) (Int.mul_pos hsN hlN)

theorem tweedie_cross (sN sD lN lD : Int) :
    (lD * (lN * sD)) * (sD * lD + sN * lN)
      = (sD * lD) * (lN * (lD * sD + sN * lN)) := by
  grind

theorem woodbury_cross (sN sD lN lD : Int) :
    ((sD * lD) * (sD * lD + sN * lN) + -((sN * lN) * (sD * lD)))
        * (sD * lD + sN * lN)
      = (sD * lD) * ((sD * lD) * (sD * lD + sN * lN)) := by
  grind

theorem tik_den_ne_zero (sigma2 lam : Q) (hs : Q.pos sigma2) (hl : Q.pos lam) :
    (Q.one.add (sigma2.mul lam)).num ≠ 0 := by
  have hone : Q.pos Q.one := by
    unfold Q.pos Q.one
    exact Int.zero_lt_one
  exact int_pos_ne_zero (Q.add_pos_of_pos hone (Q.mul_pos_of_pos hs hl))

theorem tweedie_den_ne_zero (sigma2 lam : Q) (hs : Q.pos sigma2) (hl : Q.pos lam) :
    ((lam.inv (int_pos_ne_zero hl)).add sigma2).num ≠ 0 :=
  int_pos_ne_zero (Q.add_pos_of_pos (Q.inv_pos_of_pos hl) hs)

theorem tikhonov_repr (sigma2 lam : Q) (hs : Q.pos sigma2) (hl : Q.pos lam) :
    (Q.tikhonov sigma2 lam (tik_den_ne_zero sigma2 lam hs hl)).num = sigma2.den * lam.den ∧
      (Q.tikhonov sigma2 lam (tik_den_ne_zero sigma2 lam hs hl)).den
        = sigma2.den * lam.den + sigma2.num * lam.num := by
  let hnz := tik_den_ne_zero sigma2 lam hs hl
  let z := Q.one.add (sigma2.mul lam)
  let t := Q.tikhonov sigma2 lam hnz
  have hone : Q.pos Q.one := by
    unfold Q.pos Q.one
    exact Int.zero_lt_one
  have hz : Q.pos z := Q.add_pos_of_pos hone (Q.mul_pos_of_pos hs hl)
  have hsign : z.num.sign = 1 := Int.sign_eq_one_of_pos hz
  have habs : (z.num.natAbs : Int) = z.num := Int.natAbs_of_nonneg (Int.le_of_lt hz)
  have hnum : t.num = sigma2.den * lam.den := by
    calc
      t.num = z.den * z.num.sign := by rfl
      _ = z.den * 1 := by rw [hsign]
      _ = z.den := by rw [Int.mul_one]
      _ = Q.one.den * (sigma2.mul lam).den := by rfl
      _ = 1 * (sigma2.den * lam.den) := by rfl
      _ = sigma2.den * lam.den := by rw [Int.one_mul]
  have hden : t.den = sigma2.den * lam.den + sigma2.num * lam.num := by
    calc
      t.den = (z.num.natAbs : Int) := by rfl
      _ = z.num := habs
      _ = Q.one.num * (sigma2.mul lam).den + (sigma2.mul lam).num * Q.one.den := by rfl
      _ = 1 * (sigma2.den * lam.den) + (sigma2.num * lam.num) * 1 := by rfl
      _ = sigma2.den * lam.den + sigma2.num * lam.num := by rw [Int.one_mul, Int.mul_one]
  exact ⟨hnum, hden⟩

theorem tweedie_repr (sigma2 lam : Q) (hs : Q.pos sigma2) (hl : Q.pos lam) :
    (Q.tweedie (lam.inv (int_pos_ne_zero hl)) sigma2 (tweedie_den_ne_zero sigma2 lam hs hl)).num
        = lam.den * (lam.num * sigma2.den) ∧
      (Q.tweedie (lam.inv (int_pos_ne_zero hl)) sigma2 (tweedie_den_ne_zero sigma2 lam hs hl)).den
        = lam.num * (lam.den * sigma2.den + sigma2.num * lam.num) := by
  let hlam := int_pos_ne_zero hl
  let hnz := tweedie_den_ne_zero sigma2 lam hs hl
  let tau := lam.inv hlam
  let s := tau.add sigma2
  let tw := Q.tweedie tau sigma2 hnz
  have hsignLam : lam.num.sign = 1 := Int.sign_eq_one_of_pos hl
  have habsLam : (lam.num.natAbs : Int) = lam.num := Int.natAbs_of_nonneg (Int.le_of_lt hl)
  have htauNum : tau.num = lam.den := by
    calc
      tau.num = lam.den * lam.num.sign := by rfl
      _ = lam.den * 1 := by rw [hsignLam]
      _ = lam.den := by rw [Int.mul_one]
  have htauDen : tau.den = lam.num := by
    calc
      tau.den = (lam.num.natAbs : Int) := by rfl
      _ = lam.num := habsLam
  have hspos : Q.pos s := Q.add_pos_of_pos (Q.inv_pos_of_pos hl) hs
  have hsignS : s.num.sign = 1 := Int.sign_eq_one_of_pos hspos
  have habsS : (s.num.natAbs : Int) = s.num := Int.natAbs_of_nonneg (Int.le_of_lt hspos)
  have hinvNum : (s.inv hnz).num = s.den := by
    calc
      (s.inv hnz).num = s.den * s.num.sign := by rfl
      _ = s.den * 1 := by rw [hsignS]
      _ = s.den := by rw [Int.mul_one]
  have hinvDen : (s.inv hnz).den = s.num := by
    calc
      (s.inv hnz).den = (s.num.natAbs : Int) := by rfl
      _ = s.num := habsS
  have hsNum : s.num = lam.den * sigma2.den + sigma2.num * lam.num := by
    calc
      s.num = tau.num * sigma2.den + sigma2.num * tau.den := by rfl
      _ = lam.den * sigma2.den + sigma2.num * lam.num := by rw [htauNum, htauDen]
  have hsDen : s.den = lam.num * sigma2.den := by
    calc
      s.den = tau.den * sigma2.den := by rfl
      _ = lam.num * sigma2.den := by rw [htauDen]
  have hnum : tw.num = lam.den * (lam.num * sigma2.den) := by
    calc
      tw.num = tau.num * (s.inv hnz).num := by rfl
      _ = lam.den * s.den := by rw [htauNum, hinvNum]
      _ = lam.den * (lam.num * sigma2.den) := by rw [hsDen]
  have hden : tw.den = lam.num * (lam.den * sigma2.den + sigma2.num * lam.num) := by
    calc
      tw.den = tau.den * (s.inv hnz).den := by rfl
      _ = lam.num * s.num := by rw [htauDen, hinvDen]
      _ = lam.num * (lam.den * sigma2.den + sigma2.num * lam.num) := by rw [hsNum]
  exact ⟨hnum, hden⟩

theorem woodbury_repr (sigma2 lam : Q) (hs : Q.pos sigma2) (hl : Q.pos lam) :
    (Q.woodbury sigma2 lam (tik_den_ne_zero sigma2 lam hs hl)).num
        = (sigma2.den * lam.den) * (sigma2.den * lam.den + sigma2.num * lam.num)
          + -((sigma2.num * lam.num) * (sigma2.den * lam.den)) ∧
      (Q.woodbury sigma2 lam (tik_den_ne_zero sigma2 lam hs hl)).den
        = (sigma2.den * lam.den) * (sigma2.den * lam.den + sigma2.num * lam.num) := by
  let hnz := tik_den_ne_zero sigma2 lam hs hl
  let p := sigma2.mul lam
  let t := Q.tikhonov sigma2 lam hnz
  let r := p.mul t
  let w := Q.woodbury sigma2 lam hnz
  have ht := tikhonov_repr sigma2 lam hs hl
  have hpNum : p.num = sigma2.num * lam.num := rfl
  have hpDen : p.den = sigma2.den * lam.den := rfl
  have hnum : w.num =
      (sigma2.den * lam.den) * (sigma2.den * lam.den + sigma2.num * lam.num)
        + -((sigma2.num * lam.num) * (sigma2.den * lam.den)) := by
    calc
      w.num = Q.one.num * r.neg.den + r.neg.num * Q.one.den := by rfl
      _ = 1 * r.den + (-r.num) * 1 := by rfl
      _ = r.den + -r.num := by rw [Int.one_mul, Int.mul_one]
      _ = p.den * t.den + -(p.num * t.num) := by rfl
      _ = (sigma2.den * lam.den) * t.den + -((sigma2.num * lam.num) * t.num) := by
        rw [hpDen, hpNum]
      _ = (sigma2.den * lam.den) * (sigma2.den * lam.den + sigma2.num * lam.num)
          + -((sigma2.num * lam.num) * (sigma2.den * lam.den)) := by
        rw [ht.1, ht.2]
  have hden : w.den =
      (sigma2.den * lam.den) * (sigma2.den * lam.den + sigma2.num * lam.num) := by
    calc
      w.den = Q.one.den * r.neg.den := by rfl
      _ = 1 * r.den := by rfl
      _ = r.den := by rw [Int.one_mul]
      _ = p.den * t.den := by rfl
      _ = (sigma2.den * lam.den) * t.den := by rw [hpDen]
      _ = (sigma2.den * lam.den) * (sigma2.den * lam.den + sigma2.num * lam.num) := by rw [ht.2]
  exact ⟨hnum, hden⟩

theorem tweedie_eq_tikhonov (sigma2 lam : Q) (hs : Q.pos sigma2) (hl : Q.pos lam) :
    qeq (Q.tweedie (lam.inv (int_pos_ne_zero hl)) sigma2 (tweedie_den_ne_zero sigma2 lam hs hl))
      (Q.tikhonov sigma2 lam (tik_den_ne_zero sigma2 lam hs hl)) := by
  have htw := tweedie_repr sigma2 lam hs hl
  have htk := tikhonov_repr sigma2 lam hs hl
  unfold qeq
  rw [htw.1, htw.2, htk.1, htk.2]
  exact tweedie_cross sigma2.num sigma2.den lam.num lam.den

theorem woodbury_eq_tikhonov (sigma2 lam : Q) (hs : Q.pos sigma2) (hl : Q.pos lam) :
    qeq (Q.woodbury sigma2 lam (tik_den_ne_zero sigma2 lam hs hl))
      (Q.tikhonov sigma2 lam (tik_den_ne_zero sigma2 lam hs hl)) := by
  have hw := woodbury_repr sigma2 lam hs hl
  have ht := tikhonov_repr sigma2 lam hs hl
  unfold qeq
  rw [hw.1, hw.2, ht.1, ht.2]
  exact woodbury_cross sigma2.num sigma2.den lam.num lam.den

/-- `det(diag(alpha, beta) + u v^T)` equals the expanded two-by-two determinant
`alpha * beta + alpha * (u2 * v2) + beta * (u1 * v1)`, for every integer entry. -/
theorem diagonal_rank1_det2_identity (alpha beta u1 u2 v1 v2 : Int) :
    (alpha + u1 * v1) * (beta + u2 * v2) - (u1 * v2) * (u2 * v1)
      = alpha * beta + alpha * (u2 * v2) + beta * (u1 * v1) := by
  grind

/-- Every 2 by 2 integer matrix multiplies its adjugate to `det * I`. -/
theorem mat2_adjugate_identity (a b c d : Int) :
    a * d + b * (-c) = a * d - b * c ∧
      a * (-b) + b * a = 0 ∧
        c * d + d * (-c) = 0 ∧
          c * (-b) + d * a = a * d - b * c := by
  grind

/-! ## Two-state Dirichlet form and detailed-balance product identities -/

def pairing2 (W12 W21 pi1 pi2 u1 u2 : Int) : Int :=
  u1 * ((W21 * pi1) * (u2 - u1)) + u2 * ((W12 * pi2) * (u1 - u2))

def dirichlet2 (W12 W21 pi1 pi2 u1 u2 : Int) : Int :=
  W12 * pi2 * ((u1 - u2) * (u1 - u2)) + W21 * pi1 * ((u2 - u1) * (u2 - u1))

theorem pair_dissipation (u v w : Int) :
    u * (w * (v - u)) + v * (w * (u - v)) = -w * ((u - v) * (u - v)) := by
  grind

theorem reversible_pairing (W12 W21 pi1 pi2 u1 u2 : Int)
    (hbal : W12 * pi2 = W21 * pi1) :
    pairing2 W12 W21 pi1 pi2 u1 u2
      = -(W12 * pi2) * ((u1 - u2) * (u1 - u2)) := by
  unfold pairing2
  rw [← hbal]
  grind

theorem dirichlet_sos_double (W12 W21 pi1 pi2 u1 u2 : Int)
    (hbal : W12 * pi2 = W21 * pi1) :
    dirichlet2 W12 W21 pi1 pi2 u1 u2
      = 2 * (W12 * pi2) * ((u1 - u2) * (u1 - u2)) := by
  unfold dirichlet2
  rw [← hbal]
  grind

/-- Cleared half-factor: `2 * ⟨u, L u⟩_π = - ∑ W π (Δu)²` under detailed balance. -/
theorem reversible_pairing_is_half_dirichlet (W12 W21 pi1 pi2 u1 u2 : Int)
    (hbal : W12 * pi2 = W21 * pi1) :
    2 * pairing2 W12 W21 pi1 pi2 u1 u2
      = -dirichlet2 W12 W21 pi1 pi2 u1 u2 := by
  have hpair := reversible_pairing W12 W21 pi1 pi2 u1 u2 hbal
  have hsos := dirichlet_sos_double W12 W21 pi1 pi2 u1 u2 hbal
  rw [hpair, hsos]
  grind

theorem dirichlet_form_nonneg (W12 W21 pi1 pi2 u1 u2 : Int)
    (hw12 : 0 ≤ W12) (hw21 : 0 ≤ W21) (hp1 : 0 ≤ pi1) (hp2 : 0 ≤ pi2) :
    0 ≤ dirichlet2 W12 W21 pi1 pi2 u1 u2 := by
  unfold dirichlet2
  have h1 : 0 ≤ W12 * pi2 := Int.mul_nonneg hw12 hp2
  have h2 : 0 ≤ W21 * pi1 := Int.mul_nonneg hw21 hp1
  have s1 : 0 ≤ (u1 - u2) * (u1 - u2) := sq_nonneg_mul (u1 - u2)
  have s2 : 0 ≤ (u2 - u1) * (u2 - u1) := sq_nonneg_mul (u2 - u1)
  exact Int.add_nonneg (Int.mul_nonneg h1 s1) (Int.mul_nonneg h2 s2)

theorem neg_dirichlet2_nonpos (W12 W21 pi1 pi2 u1 u2 : Int)
    (hw12 : 0 ≤ W12) (hw21 : 0 ≤ W21) (hp1 : 0 ≤ pi1) (hp2 : 0 ≤ pi2) :
    -dirichlet2 W12 W21 pi1 pi2 u1 u2 ≤ 0 :=
  Int.neg_nonpos_of_nonneg (dirichlet_form_nonneg W12 W21 pi1 pi2 u1 u2 hw12 hw21 hp1 hp2)

theorem dirichlet_zero_iff (W12 W21 pi1 pi2 u1 u2 : Int)
    (hbal : W12 * pi2 = W21 * pi1) :
    dirichlet2 W12 W21 pi1 pi2 u1 u2 = 0 ↔ W12 * pi2 = 0 ∨ u1 = u2 := by
  have hdouble := dirichlet_sos_double W12 W21 pi1 pi2 u1 u2 hbal
  have h2ne : (2 : Int) ≠ 0 := int_pos_ne_zero (Int.ofNat_lt.mpr (Nat.succ_pos 1))
  constructor
  · intro hzero
    have hflat : 2 * (W12 * pi2) * ((u1 - u2) * (u1 - u2)) = 0 := by
      rw [← hdouble]
      exact hzero
    rcases Int.mul_eq_zero.mp hflat with h2k | hsq
    · rcases Int.mul_eq_zero.mp h2k with htwo | hk
      · exact absurd htwo h2ne
      · exact Or.inl hk
    · exact Or.inr (Int.eq_of_sub_eq_zero ((sq_zero_iff (u1 - u2)).mp hsq))
  · intro h
    rcases h with hk | hu
    · have h21 : W21 * pi1 = 0 := by
        rw [← hbal]
        exact hk
      unfold dirichlet2
      rw [hk, h21]
      grind
    · unfold dirichlet2
      rw [hu]
      grind

theorem dirichlet_constant_on_component (W12 W21 pi1 pi2 u1 u2 : Int)
    (hbal : W12 * pi2 = W21 * pi1) (hpos : 0 < W12 * pi2) :
    dirichlet2 W12 W21 pi1 pi2 u1 u2 = 0 ↔ u1 = u2 := by
  have hiff := dirichlet_zero_iff W12 W21 pi1 pi2 u1 u2 hbal
  constructor
  · intro hz
    rcases hiff.mp hz with hk | hu
    · exact absurd hk (int_pos_ne_zero hpos)
    · exact hu
  · intro hu
    exact hiff.mpr (Or.inr hu)

theorem detailed_balance_cycle_product_weighted
    (W12 W23 W31 W21 W32 W13 pi1 pi2 pi3 : Int)
    (e12 : W12 * pi2 = W21 * pi1) (e23 : W23 * pi3 = W32 * pi2)
    (e31 : W31 * pi1 = W13 * pi3) :
    W12 * W23 * W31 * pi1 * pi2 * pi3 = W21 * W32 * W13 * pi1 * pi2 * pi3 := by
  grind

theorem detailed_balance_cycle_rate_product
    (W12 W23 W31 W21 W32 W13 pi1 pi2 pi3 : Int)
    (e12 : W12 * pi2 = W21 * pi1) (e23 : W23 * pi3 = W32 * pi2)
    (e31 : W31 * pi1 = W13 * pi3)
    (p1 : pi1 ≠ 0) (p2 : pi2 ≠ 0) (p3 : pi3 ≠ 0) :
    W12 * W23 * W31 = W21 * W32 * W13 := by
  have h := detailed_balance_cycle_product_weighted W12 W23 W31 W21 W32 W13 pi1 pi2 pi3 e12 e23 e31
  apply Int.eq_of_mul_eq_mul_right p1
  apply Int.eq_of_mul_eq_mul_right p2
  apply Int.eq_of_mul_eq_mul_right p3
  exact h

/-- Two-step path weight telescopes: the intermediate mass `piy` cancels. -/
theorem two_step_path_reversibility
    (Wyx Wxy Wzy Wyz pix piy piz : Int)
    (hxy : Wyx * pix = Wxy * piy) (hyz : Wzy * piy = Wyz * piz) :
    Wyx * Wzy * pix = Wxy * Wyz * piz := by
  grind

/-! ## Unweighted triangle and square: gradient orthogonal to constant circulation -/

theorem sq_sum3_expand (a b c k : Int) :
    (a + k) * (a + k) + (b + k) * (b + k) + (c + k) * (c + k)
      = a * a + b * b + c * c + 3 * (k * k) + 2 * k * (a + b + c) := by
  grind

theorem triangle_grad_telescopes (φ0 φ1 φ2 : Int) :
    (φ1 - φ0) + (φ2 - φ1) + (φ0 - φ2) = 0 := by
  grind

theorem triangle_grad_orth_circulation (φ0 φ1 φ2 k : Int) :
    k * (φ1 - φ0) + k * (φ2 - φ1) + k * (φ0 - φ2) = 0 := by
  have hs := triangle_grad_telescopes φ0 φ1 φ2
  grind

theorem triangle_grad_circulation_energy (φ0 φ1 φ2 k : Int) :
    ((φ1 - φ0) + k) * ((φ1 - φ0) + k)
      + ((φ2 - φ1) + k) * ((φ2 - φ1) + k)
      + ((φ0 - φ2) + k) * ((φ0 - φ2) + k)
      = (φ1 - φ0) * (φ1 - φ0) + (φ2 - φ1) * (φ2 - φ1) + (φ0 - φ2) * (φ0 - φ2)
        + 3 * (k * k) := by
  have hexp := sq_sum3_expand (φ1 - φ0) (φ2 - φ1) (φ0 - φ2) k
  have hs := triangle_grad_telescopes φ0 φ1 φ2
  grind

theorem triangle_grad_circulation_strict (φ0 φ1 φ2 k : Int) (hk : k ≠ 0) :
    (φ1 - φ0) * (φ1 - φ0) + (φ2 - φ1) * (φ2 - φ1) + (φ0 - φ2) * (φ0 - φ2)
      < ((φ1 - φ0) + k) * ((φ1 - φ0) + k)
        + ((φ2 - φ1) + k) * ((φ2 - φ1) + k)
        + ((φ0 - φ2) + k) * ((φ0 - φ2) + k) := by
  refine Int.lt_of_sub_pos ?_
  have hE := triangle_grad_circulation_energy φ0 φ1 φ2 k
  rw [hE]
  have hpos : 0 < 3 * (k * k) :=
    Int.mul_pos (Int.ofNat_lt.mpr (Nat.succ_pos 2)) (sq_pos_of_ne_zero hk)
  have hcancel :
      ((φ1 - φ0) * (φ1 - φ0) + (φ2 - φ1) * (φ2 - φ1) + (φ0 - φ2) * (φ0 - φ2) + 3 * (k * k))
        - ((φ1 - φ0) * (φ1 - φ0) + (φ2 - φ1) * (φ2 - φ1) + (φ0 - φ2) * (φ0 - φ2))
        = 3 * (k * k) := by
    grind
  rw [hcancel]
  exact hpos

theorem sq_sum4_expand (a b c d k : Int) :
    (a + k) * (a + k) + (b + k) * (b + k) + (c + k) * (c + k) + (d + k) * (d + k)
      = a * a + b * b + c * c + d * d + 4 * (k * k) + 2 * k * (a + b + c + d) := by
  grind

theorem square_grad_telescopes (φ0 φ1 φ2 φ3 : Int) :
    (φ1 - φ0) + (φ2 - φ1) + (φ3 - φ2) + (φ0 - φ3) = 0 := by
  grind

theorem square_grad_orth_circulation (φ0 φ1 φ2 φ3 k : Int) :
    k * (φ1 - φ0) + k * (φ2 - φ1) + k * (φ3 - φ2) + k * (φ0 - φ3) = 0 := by
  have hs := square_grad_telescopes φ0 φ1 φ2 φ3
  grind

theorem square_grad_circulation_energy (φ0 φ1 φ2 φ3 k : Int) :
    ((φ1 - φ0) + k) * ((φ1 - φ0) + k)
      + ((φ2 - φ1) + k) * ((φ2 - φ1) + k)
      + ((φ3 - φ2) + k) * ((φ3 - φ2) + k)
      + ((φ0 - φ3) + k) * ((φ0 - φ3) + k)
      = (φ1 - φ0) * (φ1 - φ0) + (φ2 - φ1) * (φ2 - φ1)
        + (φ3 - φ2) * (φ3 - φ2) + (φ0 - φ3) * (φ0 - φ3)
        + 4 * (k * k) := by
  have hexp := sq_sum4_expand (φ1 - φ0) (φ2 - φ1) (φ3 - φ2) (φ0 - φ3) k
  have hs := square_grad_telescopes φ0 φ1 φ2 φ3
  grind

theorem square_grad_circulation_strict (φ0 φ1 φ2 φ3 k : Int) (hk : k ≠ 0) :
    (φ1 - φ0) * (φ1 - φ0) + (φ2 - φ1) * (φ2 - φ1)
      + (φ3 - φ2) * (φ3 - φ2) + (φ0 - φ3) * (φ0 - φ3)
      < ((φ1 - φ0) + k) * ((φ1 - φ0) + k)
        + ((φ2 - φ1) + k) * ((φ2 - φ1) + k)
        + ((φ3 - φ2) + k) * ((φ3 - φ2) + k)
        + ((φ0 - φ3) + k) * ((φ0 - φ3) + k) := by
  refine Int.lt_of_sub_pos ?_
  have hE := square_grad_circulation_energy φ0 φ1 φ2 φ3 k
  rw [hE]
  have hpos : 0 < 4 * (k * k) :=
    Int.mul_pos (Int.ofNat_lt.mpr (Nat.succ_pos 3)) (sq_pos_of_ne_zero hk)
  have hcancel :
      ((φ1 - φ0) * (φ1 - φ0) + (φ2 - φ1) * (φ2 - φ1)
        + (φ3 - φ2) * (φ3 - φ2) + (φ0 - φ3) * (φ0 - φ3) + 4 * (k * k))
        - ((φ1 - φ0) * (φ1 - φ0) + (φ2 - φ1) * (φ2 - φ1)
          + (φ3 - φ2) * (φ3 - φ2) + (φ0 - φ3) * (φ0 - φ3))
        = 4 * (k * k) := by
    grind
  rw [hcancel]
  exact hpos

/-! ## Deterministic scalar quadratic step: basin `0 < η L < 2`, cliff `η L > 2` -/

/-- One damped curvature step multiplies the state by `(q - p) / q`.
The quadratic gap is `p * (2 q - p) * x^2` on the cleared denominator `q^2`. -/
theorem lyapunov_gap (p q x : Int) :
    q * q * (x * x) - (q - p) * (q - p) * (x * x) = p * (2 * q - p) * (x * x) := by
  grind

theorem damped_step_contracts (p q x : Int)
    (hq : 0 < q) (hp : 0 < p) (hbasin : p < 2 * q) (hx : x ≠ 0) :
    (q - p) * (q - p) * (x * x) < q * q * (x * x) ∧ 0 < q * q * (x * x) := by
  have hspan : 0 < 2 * q - p := Int.sub_pos_of_lt hbasin
  have hcoeff : 0 < p * (2 * q - p) := Int.mul_pos hp hspan
  have hx2 : 0 < x * x := sq_pos_of_ne_zero hx
  have hpos : 0 < p * (2 * q - p) * (x * x) := Int.mul_pos hcoeff hx2
  have hE := lyapunov_gap p q x
  have hdrop : (q - p) * (q - p) * (x * x) < q * q * (x * x) := by
    apply Int.lt_of_sub_pos
    rw [hE]
    exact hpos
  exact ⟨hdrop, Int.mul_pos (Int.mul_pos hq hq) hx2⟩

theorem reversal_cliff_expands (p q x : Int)
    (hq : 0 < q) (hcliff : 2 * q < p) (hx : x ≠ 0) :
    q * q * (x * x) < (q - p) * (q - p) * (x * x) := by
  have h2 : (0 : Int) < 2 := Int.ofNat_lt.mpr (Nat.succ_pos 1)
  have hp : 0 < p := Int.lt_trans (Int.mul_pos h2 hq) hcliff
  have hspan : 0 < p - 2 * q := Int.sub_pos_of_lt hcliff
  have hneg : 2 * q - p < 0 := by
    have hflip : 2 * q - p = -(p - 2 * q) := by grind
    rw [hflip]
    exact Int.neg_neg_of_pos hspan
  have hcoeff : p * (2 * q - p) < 0 := Int.mul_neg_of_pos_of_neg hp hneg
  have hgapneg : p * (2 * q - p) * (x * x) < 0 :=
    Int.mul_neg_of_neg_of_pos hcoeff (sq_pos_of_ne_zero hx)
  have hE := lyapunov_gap p q x
  apply Int.lt_of_sub_neg
  rw [hE]
  exact hgapneg

theorem critical_step_isometry (q x : Int) :
    (q - 2 * q) * (q - 2 * q) * (x * x) = q * q * (x * x) := by
  grind

theorem scan_cycle_gap (p q x : Int) :
    q * q * (q * q) * (x * x)
      - ((q - p) * (q - p)) * ((q - p) * (q - p)) * (x * x)
      = (q * q + (q - p) * (q - p)) * (p * (2 * q - p) * (x * x)) := by
  have h1 := lyapunov_gap p q 1
  grind

theorem scan_cycle_contracts (p q x : Int)
    (hq : 0 < q) (hp : 0 < p) (hbasin : p < 2 * q) (hx : x ≠ 0) :
    ((q - p) * (q - p)) * ((q - p) * (q - p)) * (x * x)
      < (q * q) * (q * q) * (x * x) := by
  have hE := scan_cycle_gap p q x
  have hspan : 0 < 2 * q - p := Int.sub_pos_of_lt hbasin
  have hmid : 0 < p * (2 * q - p) * (x * x) :=
    Int.mul_pos (Int.mul_pos hp hspan) (sq_pos_of_ne_zero hx)
  have hsum0 :
      0 + 0 < q * q + (q - p) * (q - p) :=
    Int.add_lt_add_of_lt_of_le (Int.mul_pos hq hq) (sq_nonneg_mul (q - p))
  have hsum : 0 < q * q + (q - p) * (q - p) := by
    simpa [Int.zero_add] using hsum0
  apply Int.lt_of_sub_pos
  rw [hE]
  exact Int.mul_pos hsum hmid

/-- Inside the monotone, non-oscillating half `0 < r < p ≤ q` of one synchronous scan,
the stiffer curvature multiplies energy by a strictly smaller square. -/
theorem stiffer_mode_contracts_faster (r p q : Int)
    (hr : 0 < r) (hstiff : r < p) (hmonotone : p ≤ q) :
    (q - p) * (q - p) < (q - r) * (q - r) ∧ (q - r) * (q - r) < q * q := by
  have hrq : r < q := Int.lt_of_lt_of_le hstiff hmonotone
  have hsoft : 0 < q - r := Int.sub_pos_of_lt hrq
  have hstiffNonneg : 0 ≤ q - p := Int.sub_nonneg_of_le hmonotone
  have horder : q - p < q - r := by
    simpa [Int.sub_eq_add_neg] using Int.add_lt_add_left (Int.neg_lt_neg hstiff) q
  have hsoftLt : q - r < q := by
    simpa [Int.sub_eq_add_neg, Int.add_zero] using Int.add_lt_add_left (Int.neg_neg_of_pos hr) q
  exact ⟨
    Int.mul_self_lt_mul_self hstiffNonneg horder,
    Int.mul_self_lt_mul_self (Int.le_of_lt hsoft) hsoftLt⟩

/-
Integer polynomial identities motivated by a 2 by 2 variance-preserving formula. The unit constant is fixed at 1, and the variables are integers; nonnegative 1-a*a forces a in {-1,0,1}. No nondegenerate rational schedule, actual noise law or physical variance is formalized.
-/

theorem vp_bridge_diagonal (a a1 a2 : Int) :
    (a1 * a1 - a2 * a2) + (a2 * a2) * ((a1 * a1) * a + (1 - a1 * a1))
      = (a1 * a1) * ((1 - a2 * a2) + (a2 * a2) * a) := by
  grind

theorem vp_noise_pivots (a1 a2 : Int) :
    ((a1 * a1 - a2 * a2) + (a2 * a2) * (1 - a1 * a1))
        = (a1 * a1) * (1 - a2 * a2)
      ∧ ((a1 * a1 - a2 * a2) + (a2 * a2) * ((1 - a1 * a1) - 0))
        = (a1 * a1) * (1 - a2 * a2) := by
  grind

theorem vp_live_schur_order01 (a b c a1 a2 : Int) :
    let A1 := a1 * a1
    let A2 := a2 * a2
    let bigA := A1 * a + (1 - A1)
    let bigB := A1 * b + (1 - A1)
    let bigG := A1 * c
    let p0 := (A1 - A2) + A2 * bigA
    let p1 := (A1 - A2) + A2 * bigB
    p1 * p0 - (A2 * A2) * (bigG * bigG)
      = (A1 * A1) * (((1 - A2) + A2 * a) * ((1 - A2) + A2 * b)
          - (A2 * A2) * (c * c)) := by
  grind

theorem vp_live_schur_order10 (a b c a1 a2 : Int) :
    let A1 := a1 * a1
    let A2 := a2 * a2
    let bigA := A1 * a + (1 - A1)
    let bigB := A1 * b + (1 - A1)
    let bigG := A1 * c
    let p0 := (A1 - A2) + A2 * bigA
    let p1 := (A1 - A2) + A2 * bigB
    p0 * p1 - (A2 * A2) * (bigG * bigG)
      = (A1 * A1) * (((1 - A2) + A2 * a) * ((1 - A2) + A2 * b)
          - (A2 * A2) * (c * c)) := by
  grind

theorem vp_orders_agree (a b c a1 a2 : Int) :
    let A1 := a1 * a1
    let A2 := a2 * a2
    let bigA := A1 * a + (1 - A1)
    let bigB := A1 * b + (1 - A1)
    let bigG := A1 * c
    let p0 := (A1 - A2) + A2 * bigA
    let p1 := (A1 - A2) + A2 * bigB
    p1 * p0 - (A2 * A2) * (bigG * bigG)
      = p0 * p1 - (A2 * A2) * (bigG * bigG) := by
  grind

theorem vp_live_matches_det (a b c s2 a2 : Int) :
    (s2 * s2 + (a2 * a2) * a) * (s2 * s2 + (a2 * a2) * b) - ((a2 * a2) * (a2 * a2)) * (c * c)
      = (s2 * s2) * (s2 * s2)
        + (s2 * s2) * (a2 * a2) * (a + b)
        + (a2 * a2) * (a2 * a2) * (a * b - c * c) := by
  grind

theorem vp_frozen_cleared (a b a1 a2 : Int) :
    ((a1 * a1 - a2 * a2) + (a2 * a2) * ((a1 * a1) * a + (1 - a1 * a1)))
      * ((a1 * a1 - a2 * a2) + (a2 * a2) * ((a1 * a1) * b + (1 - a1 * a1)))
      = (a1 * a1) * (a1 * a1)
        * (((1 - a2 * a2) + (a2 * a2) * a) * ((1 - a2 * a2) + (a2 * a2) * b)) := by
  grind

theorem vp_freeze_excess (a b c a1 a2 : Int) :
    let A1 := a1 * a1
    let A2 := a2 * a2
    let bigG := A1 * c
    let p0 := (A1 - A2) + A2 * (A1 * a + (1 - A1))
    let p1 := (A1 - A2) + A2 * (A1 * b + (1 - A1))
    p0 * p1 - (p1 * p0 - (A2 * A2) * (bigG * bigG))
      = (A2 * A2) * (bigG * bigG) := by
  grind

theorem vp_schur_term_matches_excess (c a1 a2 : Int) :
    (a2 * a2) * (a2 * a2) * ((a1 * a1) * c) * ((a1 * a1) * c)
      = (a1 * a1) * (a1 * a1) * ((a2 * a2) * (a2 * a2) * (c * c)) := by
  grind

theorem vp_excess_zero_iff (a1 a2 c : Int) :
    (a1 * a1) * (a1 * a1) * ((a2 * a2) * (a2 * a2)) * (c * c) = 0
      ↔ a1 = 0 ∨ a2 = 0 ∨ c = 0 := by
  constructor
  · intro h
    rcases Int.mul_eq_zero.mp h with h12 | hc
    · rcases Int.mul_eq_zero.mp h12 with h1 | h2
      · rcases Int.mul_eq_zero.mp h1 with h1a | h1a <;>
        · rcases Int.mul_eq_zero.mp h1a with h0 | h0 <;> exact Or.inl h0
      · rcases Int.mul_eq_zero.mp h2 with h2a | h2a <;>
        · rcases Int.mul_eq_zero.mp h2a with h0 | h0 <;> exact Or.inr (Or.inl h0)
    · rcases Int.mul_eq_zero.mp hc with h0 | h0 <;> exact Or.inr (Or.inr h0)
  · intro h
    rcases h with rfl | rfl | rfl <;> simp

theorem vp_excess_pos (a1 a2 c : Int) (h1 : a1 ≠ 0) (h2 : a2 ≠ 0) (hc : c ≠ 0) :
    0 < (a1 * a1) * (a1 * a1) * ((a2 * a2) * (a2 * a2)) * (c * c) := by
  have ha : 0 < (a1 * a1) * (a1 * a1) := sq_pos_of_ne_zero (Int.mul_ne_zero h1 h1)
  have hb : 0 < (a2 * a2) * (a2 * a2) := sq_pos_of_ne_zero (Int.mul_ne_zero h2 h2)
  have hc2 : 0 < c * c := sq_pos_of_ne_zero hc
  exact Int.mul_pos (Int.mul_pos ha hb) hc2

abbrev rot00 (u v a b c : Int) : Int :=
  u * u * a + v * v * b - 2 * u * v * c

abbrev rot11 (u v a b c : Int) : Int :=
  v * v * a + u * u * b + 2 * u * v * c

abbrev rot01 (u v a b c : Int) : Int :=
  u * v * (a - b) + (u * u - v * v) * c

abbrev refl00 (u v a b c : Int) : Int :=
  u * u * a + v * v * b + 2 * u * v * c

abbrev refl11 (u v a b c : Int) : Int :=
  v * v * a + u * u * b - 2 * u * v * c

abbrev refl01 (u v a b c : Int) : Int :=
  u * v * (a - b) + (v * v - u * u) * c

theorem rot_trace (u v a b c : Int) :
    rot00 u v a b c + rot11 u v a b c = (u * u + v * v) * (a + b) := by
  unfold rot00 rot11
  grind

theorem rot_gram_det (u v a b c : Int) :
    rot00 u v a b c * rot11 u v a b c - rot01 u v a b c * rot01 u v a b c
      = (u * u + v * v) * (u * u + v * v) * (a * b - c * c) := by
  unfold rot00 rot11 rot01
  grind

theorem rot_columns (u v : Int) :
    u * (-v) + v * u = 0 ∧ u * u + v * v = (-v) * (-v) + u * u := by
  grind

theorem rot_diag_shift (u v a b c : Int) :
    rot00 u v a b c - a * (u * u + v * v) = (b - a) * (v * v) - 2 * c * u * v := by
  unfold rot00
  grind

theorem rot_live_invariant (u v d a b c rho : Int) (h : u * u + v * v = d * d) :
    (d * d + rho * rot00 u v a b c) * (d * d + rho * rot11 u v a b c)
        - (rho * rot01 u v a b c) * (rho * rot01 u v a b c)
      = (d * d) * (d * d) * ((1 + rho * a) * (1 + rho * b) - (rho * c) * (rho * c)) := by
  unfold rot00 rot11 rot01
  grind

theorem rot_frozen_gap (u v d a b c rho : Int) (h : u * u + v * v = d * d) :
    (d * d + rho * rot00 u v a b c) * (d * d + rho * rot11 u v a b c)
        - (d * d) * (d * d) * ((1 + rho * a) * (1 + rho * b))
      = (rho * rot01 u v a b c) * (rho * rot01 u v a b c)
        - (d * d) * (d * d) * ((rho * c) * (rho * c)) := by
  unfold rot00 rot11 rot01
  grind

theorem refl_trace (u v a b c : Int) :
    refl00 u v a b c + refl11 u v a b c = (u * u + v * v) * (a + b) := by
  unfold refl00 refl11
  grind

theorem refl_gram_det (u v a b c : Int) :
    refl00 u v a b c * refl11 u v a b c - refl01 u v a b c * refl01 u v a b c
      = (u * u + v * v) * (u * u + v * v) * (a * b - c * c) := by
  unfold refl00 refl11 refl01
  grind

theorem refl_columns (u v : Int) :
    u * v + v * (-u) = 0 ∧ u * u + v * v = v * v + (-u) * (-u) := by
  grind

theorem refl_diag_shift (u v a b c : Int) :
    refl00 u v a b c - a * (u * u + v * v) = (b - a) * (v * v) + 2 * c * u * v := by
  unfold refl00
  grind

theorem refl_live_invariant (u v d a b c rho : Int) (h : u * u + v * v = d * d) :
    (d * d + rho * refl00 u v a b c) * (d * d + rho * refl11 u v a b c)
        - (rho * refl01 u v a b c) * (rho * refl01 u v a b c)
      = (d * d) * (d * d) * ((1 + rho * a) * (1 + rho * b) - (rho * c) * (rho * c)) := by
  unfold refl00 refl11 refl01
  grind

theorem refl_frozen_gap (u v d a b c rho : Int) (h : u * u + v * v = d * d) :
    (d * d + rho * refl00 u v a b c) * (d * d + rho * refl11 u v a b c)
        - (d * d) * (d * d) * ((1 + rho * a) * (1 + rho * b))
      = (rho * refl01 u v a b c) * (rho * refl01 u v a b c)
        - (d * d) * (d * d) * ((rho * c) * (rho * c)) := by
  unfold refl00 refl11 refl01
  grind

theorem diag_shift_not_identically_zero (t : Int) (ht : t ≠ 0) :
    ((t + 1) - t) * t * t - 2 * (0 : Int) * 0 * t ≠ 0
      ∧ ((t + 1) - t) * t * t + 2 * (0 : Int) * 0 * t ≠ 0 := by
  have hsq : t * t ≠ 0 := Int.mul_ne_zero ht ht
  have h1 : ((t + 1) - t) * t * t - 2 * (0 : Int) * 0 * t = t * t := by grind
  have h2 : ((t + 1) - t) * t * t + 2 * (0 : Int) * 0 * t = t * t := by grind
  exact ⟨by rw [h1]; exact hsq, by rw [h2]; exact hsq⟩

theorem hadamard_gap_n3_identity (g00 g01 g02 g11 g12 g22 : Int) :
    let detH :=
      g00 * (g11 * g22 - g12 * g12)
        - g01 * (g01 * g22 - g12 * g02)
        + g02 * (g01 * g12 - g11 * g02)
    g00 * (g00 * g11 * g22 - detH)
      = (g00 * g12 - g01 * g02) * (g00 * g12 - g01 * g02)
        + (g01 * g01) * (g00 * g22 - g02 * g02)
        + (g02 * g02) * (g00 * g11 - g01 * g01)
        + (g01 * g02) * (g01 * g02) := by
  grind

end DiffusionThermal
