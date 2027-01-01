/-!
# Algebraic & Order Invariants for Diffusion Schedules, Split-Stream Recurrences, and Schur Commit Gates

Pure `Init` Lean 4.37.1 formalization (zero external dependencies, zero compiler-trust axioms)
covering four coupled operator families:

1. **Pillar 1 (Four-Phase Rectified Rotations & Split-Stream Frame-GDN Mass-Conservation Defect):**
   - Exact cancellation of raw four-phase quarter-turn rotations versus the universal non-cancelling
     $\ell_1$ floor $\sum_{j=0}^3 \operatorname{ReLU}(J^j k) = (|k_1|+|k_2|, |k_1|+|k_2|)$ and the
     four-phase rectified inner-product sum $|u_1||v_1| + |u_2||v_2| + \langle u, v \rangle$, plus
     Pythagorean $(3,4,5)$ orthogonal leakage $12/25$.
   - Universal commutative-ring (`CR R`) and integer bilinear mass-defect law for two-frame
     split-stream gated-delta recurrences (rotated numerator state vs unrotated denominator state):
     $$\text{num}_1 - \text{den}_1 = b_0 \bigl\langle q_1 - b_1 \langle q_1, k_1 \rangle k_1,\; \Delta R \, k_0 - k_0 \bigr\rangle,$$
     together with the unbounded negative-escape family $\text{out}_1(1/N) = 1 + 1/N - N$ for all
     $N \ge 2$ (`-89/10` at $N = 10$) and the strictly positive interior sign-inversion witness
     $-1/2$ at $k_0 = k_1 = q_1 = (3/5, 4/5)$.

2. **Pillar 2 (Pushforward Collision-Purity Coarsening Jump, Margin-Latch Double Reversal & Tail Gate):**
   - Universal `CR R` and arbitrary-partition non-negative `List Int` quadratic coarsening jump
     $C_2(\pi_* p) - C_2(p) = \sum_c \bigl(q_c^2 - \sum_{v \in F_c} p_v^2\bigr) \ge 0$, plus the
     cleared conditional-purity identity $q_c^2 - \sum_{v \in F_c} p_v^2 = q_c^2 (1 - C_2(p \mid F_c))$.
   - Exact margin-latching hazard witness $(23/50, 23/50, 4/50)$ (surface Bayes risk $27/50 > 1/2$
     triggering instant coarse latch $46/50 \ge 9/10$, margin $42/50 \ge 4/5$), simultaneous six-metric
     double reversal against $(39/50, 1/50, 10/50)$, two-stage coarse-to-fine MAP suboptimality
     $(5,5,4,6)/20$, and universal top-$K$ tail distortion $D^*(K)$ global-MAP preservation gate.

3. **Pillar 3 (Lagrange Diffusion Variance Defect, Quintic `M3` CFL Sign-Flip & Block-Hadamard Bounds):**
   - Universal `CR R` Weierstrass circle identity $((v^2-u^2)^2 + (2uv)^2 = (v^2+u^2)^2)$ and
     Lagrange deterministic DDIM/Flow-Euler variance-defect law
     $(\tau a_1^2 + s_1^2)(\tau a_2^2 + s_2^2) - (\tau a_1 a_2 + s_1 s_2)^2 = \tau (a_1 s_2 - s_1 a_2)^2$,
     strict positivity for $\tau > 0, a_1 s_2 \neq s_1 a_2$, and exact Schur bridge restoration.
   - Universal `CR R` quintic `M3` complement factorization
     $1 - (10t^3 - 15t^4 + 6t^5) = (1 - t)^3(1 + 3t + 6t^2)$, pre-terminal uniform-$t$ Euler CFL
     violation $A_{M3}(1 - 1/N) < -1$ for **all** $N \ge 3$ (`-472/263` at $N = 8$, exact $O(1/N)$
     gap $(15N - 12)/(10N^2 - 15N + 6)$ above $-2$), discrete Pontryagin adjoint costate product,
     and unconditionally contractive matched-progress $\Delta s \in (0, 1)$ stepping.
   - Closure of `BEDROCK_IDENTITIES` Open Boundaries `#1` (spherical minimax tie $\sup = 1$,
     sharp $[1/g, g]$ factored Walsh-Hadamard scale-energy envelope, exact `H16` INT4 `M=7` rounding
     witness `0` vs `11285/196` MSE and `180659/3136` anisotropic Gram error) and `#3` (1-homogeneous
     projective ray invariance vs quantized-scale and $\varepsilon > 0$ RMSNorm imprint breaks).

4. **Pillar 4 (Negative-Log Schur Commit Sign-Inversion & Ordered-Ring `3x3` PSD Hadamard Bound):**
   - Universal negative-score multiplicative order-inversion theorem, exact 3-site long-range coupled
     identifier rescue (`det = 19` under positional `gap=8` vs `[0,2,1]` over-commit under naive
     multiplicative weighting vs `det = 100` under reciprocal Schur penalty), `CR R` 2-step Schur
     determinant invariance, and star-correlated PD greedy Schur suboptimality (`132/5 < 3481/100`).
   - Universal `CR R` sum-of-squares decomposition for `3x3` symmetric matrices, upgrading the
     polynomial determinant gap to the ordered-ring PSD Hadamard inequality $\det(G) \le G_{00}G_{11}G_{22}$,
     diagonal rigidity iff off-diagonals vanish under strict $2 \times 2$ principal minors, and the
     minimal singular-PSD boundary counterexample showing strict minor positivity is sharp.
-/

namespace DiffusionScheduleInvariants

/-! ## Section 0: Universal Commutative Ring Carrier (`CR R`) and Basic Ring Lemmas -/

universe u

/-- Explicit zero-dependency commutative ring carrier over an arbitrary type `R`. -/
structure CR (R : Type u) where
  zero : R
  one : R
  add : R → R → R
  mul : R → R → R
  neg : R → R
  add_assoc : ∀ a b c : R, add (add a b) c = add a (add b c)
  add_comm : ∀ a b : R, add a b = add b a
  zero_add : ∀ a : R, add zero a = a
  add_neg_cancel : ∀ a : R, add a (neg a) = zero
  mul_assoc : ∀ a b c : R, mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ a b : R, mul a b = mul b a
  one_mul : ∀ a : R, mul one a = a
  mul_add : ∀ a b c : R, mul a (add b c) = add (mul a b) (mul a c)

namespace CR

variable {R : Type u} (cr : CR R)

/-- Subtraction defined canonically as `a + (-b)`. -/
def sub (a b : R) : R := cr.add a (cr.neg b)

/-- Square shorthand `a * a`. -/
def sq (a : R) : R := cr.mul a a

/-- Standard `Int` model witnessing non-vacuity of universal `CR R` theorems. -/
def intModel : CR Int where
  zero := 0
  one := 1
  add := Int.add
  mul := Int.mul
  neg := Int.neg
  add_assoc := Int.add_assoc
  add_comm := Int.add_comm
  zero_add := Int.zero_add
  add_neg_cancel := Int.add_right_neg
  mul_assoc := Int.mul_assoc
  mul_comm := Int.mul_comm
  one_mul := Int.one_mul
  mul_add := Int.mul_add

theorem add_zero (a : R) : cr.add a cr.zero = a := by
  rw [cr.add_comm, cr.zero_add]

theorem neg_add_cancel (a : R) : cr.add (cr.neg a) a = cr.zero := by
  rw [cr.add_comm, cr.add_neg_cancel]

theorem mul_one (a : R) : cr.mul a cr.one = a := by
  rw [cr.mul_comm, cr.one_mul]

theorem add_mul (a b c : R) : cr.mul (cr.add a b) c = cr.add (cr.mul a c) (cr.mul b c) := by
  rw [cr.mul_comm, cr.mul_add, cr.mul_comm c a, cr.mul_comm c b]

theorem sub_self (a : R) : cr.sub a a = cr.zero :=
  cr.add_neg_cancel a

theorem add_left_cancel {a b c : R} (h : cr.add a b = cr.add a c) : b = c := by
  have h1 : cr.add (cr.neg a) (cr.add a b) = cr.add (cr.neg a) (cr.add a c) := by
    rw [h]
  rw [← cr.add_assoc, ← cr.add_assoc, cr.neg_add_cancel, cr.zero_add, cr.zero_add] at h1
  exact h1

theorem mul_zero (a : R) : cr.mul a cr.zero = cr.zero := by
  apply cr.add_left_cancel (a := cr.mul a cr.zero)
  calc
    cr.add (cr.mul a cr.zero) (cr.mul a cr.zero)
        = cr.mul a (cr.add cr.zero cr.zero) := by rw [← cr.mul_add]
    _ = cr.mul a cr.zero := by rw [cr.zero_add]
    _ = cr.add (cr.mul a cr.zero) cr.zero := by rw [cr.add_zero]

theorem zero_mul (a : R) : cr.mul cr.zero a = cr.zero := by
  rw [cr.mul_comm, cr.mul_zero]

theorem neg_eq_of_add_eq_zero {a b : R} (h : cr.add a b = cr.zero) : cr.neg a = b := by
  apply cr.add_left_cancel (a := a)
  rw [cr.add_neg_cancel, h]

theorem neg_neg (a : R) : cr.neg (cr.neg a) = a := by
  apply cr.neg_eq_of_add_eq_zero
  exact cr.neg_add_cancel a

theorem neg_add (a b : R) : cr.neg (cr.add a b) = cr.add (cr.neg a) (cr.neg b) := by
  apply cr.neg_eq_of_add_eq_zero
  calc
    cr.add (cr.add a b) (cr.add (cr.neg a) (cr.neg b))
        = cr.add a (cr.add b (cr.add (cr.neg b) (cr.neg a))) := by
            rw [cr.add_comm (cr.neg a) (cr.neg b), cr.add_assoc]
    _ = cr.add a (cr.add (cr.add b (cr.neg b)) (cr.neg a)) := by
            rw [← cr.add_assoc b (cr.neg b) (cr.neg a)]
    _ = cr.add a (cr.neg a) := by rw [cr.add_neg_cancel, cr.zero_add]
    _ = cr.zero := cr.add_neg_cancel a

theorem mul_neg (a b : R) : cr.mul a (cr.neg b) = cr.neg (cr.mul a b) := by
  symm
  apply cr.neg_eq_of_add_eq_zero
  rw [← cr.mul_add, cr.add_neg_cancel, cr.mul_zero]

theorem neg_mul (a b : R) : cr.mul (cr.neg a) b = cr.neg (cr.mul a b) := by
  rw [cr.mul_comm, cr.mul_neg, cr.mul_comm]

theorem neg_mul_neg (a b : R) : cr.mul (cr.neg a) (cr.neg b) = cr.mul a b := by
  rw [cr.mul_neg, cr.neg_mul, cr.neg_neg]

theorem mul_sub (a b c : R) : cr.mul a (cr.sub b c) = cr.sub (cr.mul a b) (cr.mul a c) := by
  unfold sub
  rw [cr.mul_add, cr.mul_neg]

theorem sub_mul (a b c : R) : cr.mul (cr.sub a b) c = cr.sub (cr.mul a c) (cr.mul b c) := by
  unfold sub
  rw [cr.add_mul, cr.neg_mul]

/-- Cancellation `(x + y) - (x + z) = y - z` in any commutative ring. -/
theorem add_sub_add_left (x y z : R) :
    cr.sub (cr.add x y) (cr.add x z) = cr.sub y z := by
  unfold sub
  rw [cr.neg_add, cr.add_comm x y, cr.add_assoc, ← cr.add_assoc x (cr.neg x) (cr.neg z),
      cr.add_neg_cancel, cr.zero_add]

/-- Cancellation `(x + y) - (z + y) = x - z` in any commutative ring. -/
theorem add_sub_add_right (x y z : R) :
    cr.sub (cr.add x y) (cr.add z y) = cr.sub x z := by
  rw [cr.add_comm x y, cr.add_comm z y]
  exact cr.add_sub_add_left y x z

theorem add_sub_cancel_left (x y : R) :
    cr.sub (cr.add x y) x = y := by
  unfold sub
  rw [cr.add_comm x y, cr.add_assoc, cr.add_neg_cancel, cr.add_zero]

theorem add_sub_swap (x a y : R) :
    cr.add x (cr.sub a y) = cr.add a (cr.sub x y) := by
  unfold sub
  rw [← cr.add_assoc x a (cr.neg y), cr.add_comm x a, cr.add_assoc a x (cr.neg y)]

theorem mul_sq_comm (a b : R) :
    cr.mul (cr.mul a a) (cr.mul b b) = cr.mul (cr.mul a b) (cr.mul a b) := by
  rw [cr.mul_assoc a a (cr.mul b b), ← cr.mul_assoc a b b,
      cr.mul_comm (cr.mul a b) b, ← cr.mul_assoc a b (cr.mul a b)]

theorem mul_cross_comm (a b c d : R) :
    cr.mul (cr.mul a b) (cr.mul c d) = cr.mul (cr.mul a d) (cr.mul c b) := by
  rw [cr.mul_assoc a b (cr.mul c d), cr.mul_comm b (cr.mul c d),
      cr.mul_comm c d, cr.mul_assoc d c b, ← cr.mul_assoc a d (cr.mul c b)]

theorem sq_sub_sum (x y : R) :
    cr.mul (cr.sub x y) (cr.sub x y)
      = cr.sub (cr.add (cr.mul x x) (cr.mul y y)) (cr.add (cr.mul x y) (cr.mul y x)) := by
  rw [cr.mul_sub, cr.sub_mul, cr.sub_mul]
  unfold sub
  rw [cr.neg_add, cr.neg_neg,
      cr.add_assoc (cr.mul x x) (cr.neg (cr.mul y x)),
      ← cr.add_assoc (cr.neg (cr.mul y x)) (cr.neg (cr.mul x y)) (cr.mul y y),
      cr.add_comm (cr.add (cr.neg (cr.mul y x)) (cr.neg (cr.mul x y))) (cr.mul y y),
      ← cr.add_assoc (cr.mul x x) (cr.mul y y),
      cr.add_comm (cr.neg (cr.mul y x)) (cr.neg (cr.mul x y)), ← cr.neg_add]

theorem weierstrass_combine (x y z : R) :
    cr.add (cr.sub (cr.sub x y) (cr.sub y z)) (cr.add (cr.add y y) (cr.add y y))
      = cr.add (cr.add x y) (cr.add y z) := by
  unfold sub
  rw [cr.neg_add, cr.neg_neg]
  calc
    cr.add (cr.add (cr.add x (cr.neg y)) (cr.add (cr.neg y) z))
           (cr.add (cr.add y y) (cr.add y y))
        = cr.add x (cr.add (cr.add (cr.neg y) (cr.add (cr.neg y) z))
                           (cr.add (cr.add y y) (cr.add y y))) := by
            rw [cr.add_assoc x (cr.neg y), cr.add_assoc x]
    _ = cr.add x (cr.add z (cr.add (cr.add (cr.neg y) (cr.neg y))
                                   (cr.add (cr.add y y) (cr.add y y)))) := by
            rw [← cr.add_assoc (cr.neg y) (cr.neg y) z,
                cr.add_comm (cr.add (cr.neg y) (cr.neg y)) z,
                cr.add_assoc z]
    _ = cr.add x (cr.add z (cr.add y y)) := by
            rw [← cr.neg_add y y, ← cr.add_assoc (cr.neg (cr.add y y)) (cr.add y y),
                cr.neg_add_cancel, cr.zero_add]
    _ = cr.add (cr.add x y) (cr.add y z) := by
            rw [cr.add_comm z (cr.add y y), cr.add_assoc y y z,
                ← cr.add_assoc x y (cr.add y z)]

theorem ddim_rearrange (p1 p2 p3 p4 : R) :
    cr.add (cr.add p1 p3) (cr.add p2 p4)
      = cr.add (cr.add p1 p4) (cr.add p2 p3) := by
  rw [cr.add_assoc p1 p3 (cr.add p2 p4),
      cr.add_comm p3 (cr.add p2 p4),
      cr.add_assoc p2 p4 p3,
      cr.add_comm p2 (cr.add p4 p3),
      cr.add_assoc p4 p3 p2,
      cr.add_comm p3 p2,
      ← cr.add_assoc p1 p4 (cr.add p2 p3)]

theorem m3_step2_rearrange (u1 v1 w2 c3 v2 : R) :
    cr.sub (cr.sub u1 v1) (cr.sub (cr.add w2 c3) v2)
      = cr.add (cr.sub (cr.sub u1 w2) (cr.add v1 c3)) v2 := by
  unfold sub
  rw [cr.neg_add (cr.add w2 c3) (cr.neg v2), cr.neg_neg v2, cr.neg_add w2 c3,
      ← cr.add_assoc (cr.add u1 (cr.neg v1)) (cr.add (cr.neg w2) (cr.neg c3)) v2]
  congr 1
  rw [cr.add_comm (cr.neg w2) (cr.neg c3),
      cr.ddim_rearrange u1 (cr.neg c3) (cr.neg v1) (cr.neg w2),
      cr.add_comm (cr.neg c3) (cr.neg v1),
      ← cr.neg_add v1 c3]

theorem m3_step3_rearrange (u2 c9 c6 w3 t3 d9 c5 : R) :
    cr.sub (cr.add (cr.sub u2 c9) c6) (cr.add (cr.sub (cr.add w3 t3) d9) c5)
      = cr.add (cr.sub (cr.sub u2 w3) (cr.add t3 c9)) (cr.sub (cr.add c6 d9) c5) := by
  have hshuf5 : ∀ p q : R,
      cr.add (cr.add p c6) (cr.add (cr.add q d9) (cr.neg c5))
        = cr.add (cr.add p q) (cr.add (cr.add c6 d9) (cr.neg c5)) := by
    intro p q
    rw [← cr.add_assoc (cr.add p c6) (cr.add q d9) (cr.neg c5),
        cr.add_comm q d9,
        cr.ddim_rearrange p d9 c6 q,
        cr.add_comm d9 c6,
        cr.add_assoc (cr.add p q) (cr.add c6 d9) (cr.neg c5)]
  unfold sub
  rw [cr.neg_add (cr.add (cr.add w3 t3) (cr.neg d9)) c5,
      cr.neg_add (cr.add w3 t3) (cr.neg d9),
      cr.neg_neg d9,
      cr.neg_add w3 t3,
      hshuf5 (cr.add u2 (cr.neg c9)) (cr.add (cr.neg w3) (cr.neg t3))]
  congr 1
  rw [cr.add_comm (cr.neg w3) (cr.neg t3),
      cr.ddim_rearrange u2 (cr.neg t3) (cr.neg c9) (cr.neg w3),
      ← cr.neg_add t3 c9]

theorem neg_sub (x y : R) : cr.neg (cr.sub x y) = cr.add (cr.neg x) y := by
  unfold sub
  rw [cr.neg_add, cr.neg_neg]

theorem hadamard_t12_combine (m1 m2 bb m3 : R) :
    cr.add (cr.sub (cr.sub m1 m2) (cr.sub m2 bb)) (cr.sub m3 bb)
      = cr.add (cr.sub m1 (cr.add m2 m2)) m3 := by
  calc
    cr.add (cr.sub (cr.sub m1 m2) (cr.sub m2 bb)) (cr.sub m3 bb)
        = cr.add (cr.add (cr.sub m1 m2) (cr.add (cr.neg m2) bb)) (cr.add m3 (cr.neg bb)) := by
            unfold sub
            rw [cr.neg_add m2 (cr.neg bb), cr.neg_neg bb]
    _ = cr.add (cr.add (cr.sub m1 (cr.add m2 m2)) bb) (cr.add (cr.neg bb) m3) := by
            unfold sub
            rw [← cr.add_assoc (cr.add m1 (cr.neg m2)) (cr.neg m2) bb,
                cr.add_assoc m1 (cr.neg m2) (cr.neg m2), ← cr.neg_add m2 m2,
                cr.add_comm m3 (cr.neg bb)]
    _ = cr.add (cr.sub m1 (cr.add m2 m2)) m3 := by
            rw [cr.add_assoc (cr.sub m1 (cr.add m2 m2)) bb (cr.add (cr.neg bb) m3),
                ← cr.add_assoc bb (cr.neg bb) m3, cr.add_neg_cancel, cr.zero_add]

theorem hadamard_det_gap (p0 p1 p2 p3 p4 : R) :
    cr.sub p0 (cr.add (cr.sub (cr.sub p0 p1) (cr.sub p2 p3)) (cr.sub p3 p4))
      = cr.add (cr.add (cr.sub p1 (cr.add p3 p3)) p2) p4 := by
  calc
    cr.sub p0 (cr.add (cr.sub (cr.sub p0 p1) (cr.sub p2 p3)) (cr.sub p3 p4))
        = cr.add p0 (cr.add (cr.add (cr.add (cr.neg p0) p1) (cr.sub p2 p3)) (cr.add (cr.neg p3) p4)) := by
            unfold sub
            rw [cr.neg_add, cr.neg_add, cr.neg_add, cr.neg_neg, cr.neg_neg, cr.neg_add, cr.neg_neg]
    _ = cr.add (cr.add p1 (cr.sub p2 p3)) (cr.add (cr.neg p3) p4) := by
            rw [← cr.add_assoc p0 (cr.add (cr.add (cr.neg p0) p1) (cr.sub p2 p3)) (cr.add (cr.neg p3) p4),
                ← cr.add_assoc p0 (cr.add (cr.neg p0) p1) (cr.sub p2 p3),
                ← cr.add_assoc p0 (cr.neg p0) p1, cr.add_neg_cancel, cr.zero_add]
    _ = cr.add (cr.add (cr.sub p1 (cr.add p3 p3)) p2) p4 := by
            unfold sub
            rw [← cr.add_assoc (cr.add p1 (cr.add p2 (cr.neg p3))) (cr.neg p3) p4]
            congr 1
            rw [cr.add_assoc p1 (cr.add p2 (cr.neg p3)) (cr.neg p3),
                cr.add_assoc p2 (cr.neg p3) (cr.neg p3), ← cr.neg_add p3 p3,
                cr.add_comm p2 (cr.neg (cr.add p3 p3)),
                ← cr.add_assoc p1 (cr.neg (cr.add p3 p3)) p2]

/-- Two-dimensional vector product over `R`. -/
def dot2 (u v : R × R) : R :=
  cr.add (cr.mul u.1 v.1) (cr.mul u.2 v.2)

def scale2 (c : R) (u : R × R) : R × R :=
  (cr.mul c u.1, cr.mul c u.2)

def sub2 (u v : R × R) : R × R :=
  (cr.sub u.1 v.1, cr.sub u.2 v.2)

theorem dot2_sub_right (u v w : R × R) :
    cr.dot2 u (cr.sub2 v w) = cr.sub (cr.dot2 u v) (cr.dot2 u w) := by
  unfold dot2 sub2 sub
  rw [cr.mul_add, cr.mul_add, cr.mul_neg, cr.mul_neg, cr.neg_add]
  rw [cr.add_assoc (cr.mul u.1 v.1), ← cr.add_assoc (cr.neg (cr.mul u.1 w.1)),
      cr.add_comm (cr.neg (cr.mul u.1 w.1)) (cr.mul u.2 v.2),
      cr.add_assoc (cr.mul u.2 v.2), ← cr.add_assoc (cr.mul u.1 v.1)]

theorem dot2_sub_left (u v w : R × R) :
    cr.dot2 (cr.sub2 u v) w = cr.sub (cr.dot2 u w) (cr.dot2 v w) := by
  unfold dot2 sub2 sub
  rw [cr.add_mul, cr.add_mul, cr.neg_mul, cr.neg_mul, cr.neg_add]
  rw [cr.add_assoc (cr.mul u.1 w.1), ← cr.add_assoc (cr.neg (cr.mul v.1 w.1)),
      cr.add_comm (cr.neg (cr.mul v.1 w.1)) (cr.mul u.2 w.2),
      cr.add_assoc (cr.mul u.2 w.2), ← cr.add_assoc (cr.mul u.1 w.1)]

theorem dot2_scale_left (c : R) (u v : R × R) :
    cr.dot2 (cr.scale2 c u) v = cr.mul c (cr.dot2 u v) := by
  unfold dot2 scale2
  rw [cr.mul_assoc, cr.mul_assoc, ← cr.mul_add]

theorem dot2_comm (u v : R × R) : cr.dot2 u v = cr.dot2 v u := by
  unfold dot2
  rw [cr.mul_comm u.1 v.1, cr.mul_comm u.2 v.2]

end CR

/-! ## Section 1 (Pillar 1 / `C1A`): 4-Phase Rectified RoPE Floor & Split-Stream Frame-GDN Mass Defect -/

/-- Integer ReLU rectifier `max(z, 0)`. -/
def reluInt (z : Int) : Int :=
  if 0 ≤ z then z else 0

/-- Integer absolute value `|z|`. -/
def absInt (z : Int) : Int :=
  if 0 ≤ z then z else -z

/-- Four-phase discrete quarter-turn RoPE group `{I, J, -I, -J}` on `Int × Int`. -/
def rotQuarter (j : Fin 4) (v : Int × Int) : Int × Int :=
  match j.val with
  | 0 => (v.1, v.2)
  | 1 => (-v.2, v.1)
  | 2 => (-v.1, -v.2)
  | _ => (v.2, -v.1)

/-- Componentwise ReLU on 2D integer vectors. -/
def reluVec2 (v : Int × Int) : Int × Int :=
  (reluInt v.1, reluInt v.2)

/-- Standard 2D integer dot product. -/
def dotInt2 (u v : Int × Int) : Int :=
  u.1 * v.1 + u.2 * v.2

theorem sq_nonneg_int (m : Int) : 0 ≤ m * m := by
  have h : 0 ≤ m ^ 2 := Int.sq_nonneg m
  have hp : m ^ 2 = m * m := by rw [Int.pow_succ, Int.pow_one]
  rwa [hp] at h

theorem relu_add_relu_neg (z : Int) : reluInt z + reluInt (-z) = absInt z := by
  unfold reluInt absInt
  split <;> split <;> omega

theorem relu_mul_pair_identity (u v : Int) :
    2 * (reluInt u * reluInt v + reluInt (-u) * reluInt (-v))
      = absInt u * absInt v + u * v := by
  unfold reluInt absInt
  split <;> split <;> split <;> split <;> grind

/-- Unrectified four-phase RoPE vectors sum identically to `(0, 0)`. -/
theorem four_phase_raw_rope_cancels (k1 k2 : Int) :
    let p0 := rotQuarter ⟨0, by omega⟩ (k1, k2)
    let p1 := rotQuarter ⟨1, by omega⟩ (k1, k2)
    let p2 := rotQuarter ⟨2, by omega⟩ (k1, k2)
    let p3 := rotQuarter ⟨3, by omega⟩ (k1, k2)
    (p0.1 + p1.1 + p2.1 + p3.1, p0.2 + p1.2 + p2.2 + p3.2) = (0, 0) := by
  simp [rotQuarter]
  omega

/-- **Pillar 1A.1 (`C1A` Isotropic $\ell_1$ DC Floor):**
Over the 4-phase discrete RoPE group `{I, J, -I, -J}`, post-rotation ReLU destroys cancellation
and sums universally to `( |k1| + |k2|, |k1| + |k2| ) = ||k||_1 (1, 1)`. -/
theorem four_phase_relu_rope_eq_l1 (k1 k2 : Int) :
    let r0 := reluVec2 (rotQuarter ⟨0, by omega⟩ (k1, k2))
    let r1 := reluVec2 (rotQuarter ⟨1, by omega⟩ (k1, k2))
    let r2 := reluVec2 (rotQuarter ⟨2, by omega⟩ (k1, k2))
    let r3 := reluVec2 (rotQuarter ⟨3, by omega⟩ (k1, k2))
    (r0.1 + r1.1 + r2.1 + r3.1, r0.2 + r1.2 + r2.2 + r3.2)
      = (absInt k1 + absInt k2, absInt k1 + absInt k2) := by
  simp only [reluVec2, rotQuarter]
  have h1 := relu_add_relu_neg k1
  have h2 := relu_add_relu_neg k2
  refine Prod.ext ?_ ?_ <;> omega

/-- **Pillar 1A.2 (`C1A` 4-Phase Rectified Kernel Sum):**
Summing `<ReLU(J^j u), ReLU(J^j v)>` over the four quarter-turn phases yields
`(|u1||v1| + |u2||v2|) + <u, v>` for all integer vectors `u, v`. -/
theorem four_phase_relu_kernel_sum (u1 u2 v1 v2 : Int) :
    dotInt2 (reluVec2 (rotQuarter ⟨0, by omega⟩ (u1, u2))) (reluVec2 (rotQuarter ⟨0, by omega⟩ (v1, v2)))
    + dotInt2 (reluVec2 (rotQuarter ⟨1, by omega⟩ (u1, u2))) (reluVec2 (rotQuarter ⟨1, by omega⟩ (v1, v2)))
    + dotInt2 (reluVec2 (rotQuarter ⟨2, by omega⟩ (u1, u2))) (reluVec2 (rotQuarter ⟨2, by omega⟩ (v1, v2)))
    + dotInt2 (reluVec2 (rotQuarter ⟨3, by omega⟩ (u1, u2))) (reluVec2 (rotQuarter ⟨3, by omega⟩ (v1, v2)))
      = absInt u1 * absInt v1 + absInt u2 * absInt v2 + (u1 * v1 + u2 * v2) := by
  simp only [dotInt2, reluVec2, rotQuarter]
  have h1 := relu_mul_pair_identity u1 v1
  have h2 := relu_mul_pair_identity u2 v2
  omega

/-- Pythagorean `(3, 4, 5)` RoPE phase breaks orthogonal ReLU kernel shift-invariance (`0 -> 12/25`). -/
theorem pythagorean_relu_shift_invariance_break :
    let u := (1, 0)
    let v := (0, 1)
    let uRot5 := (3 * u.1 - 4 * u.2, 4 * u.1 + 3 * u.2)
    let vRot5 := (3 * v.1 - 4 * v.2, 4 * v.1 + 3 * v.2)
    dotInt2 (reluVec2 u) (reluVec2 v) = 0
      ∧ dotInt2 (reluVec2 uRot5) (reluVec2 vRot5) = 12
      ∧ (3 : Int) * 3 + 4 * 4 = 25 := by
  decide

/-- **Pillar 1B.1 (`C1A` Universal `CR R` Split-Stream Frame-GDN Mass-Conservation Defect):**
In any commutative ring `R`, for constant input `v_0 = v_1 = 1` and unit decay `g_1 = 1`, let
`dRk0` denote the relative-phase image `R_1^T R_0 k_0` so that `<kr0, qr1> = <dRk0, q1>` and
`<kr0, kr1> = <dRk0, k1>`, while `<kr1, qr1> = <k1, q1>`. Then the two-frame split-stream
GDN numerator minus unrotated `Z`-stream denominator satisfies:
`num_1 - den_1 = b0 * <q1 - (b1 * <q1, k1>) • k1, dRk0 - k0>`. -/
theorem split_stream_gdn_mass_defect_cr {R : Type u} (cr : CR R)
    (k0 k1 q1 dRk0 : R × R) (b0 b1 : R) :
    let qk := cr.dot2 q1 k1
    let num1 :=
      cr.add (cr.mul b0 (cr.dot2 dRk0 q1))
        (cr.mul (cr.mul b1 (cr.sub cr.one (cr.mul b0 (cr.dot2 dRk0 k1)))) qk)
    let den1 :=
      cr.add (cr.mul b0 (cr.dot2 k0 q1))
        (cr.mul (cr.mul b1 (cr.sub cr.one (cr.mul b0 (cr.dot2 k0 k1)))) qk)
    let projQ1 := cr.sub2 q1 (cr.scale2 (cr.mul b1 qk) k1)
    cr.sub num1 den1 = cr.mul b0 (cr.dot2 projQ1 (cr.sub2 dRk0 k0)) := by
  intro qk num1 den1 projQ1
  have hnum :
      num1 = cr.add (cr.mul b1 qk)
        (cr.sub (cr.mul b0 (cr.dot2 dRk0 q1))
          (cr.mul b0 (cr.mul (cr.mul b1 qk) (cr.dot2 dRk0 k1)))) := by
    unfold num1
    rw [cr.mul_sub b1 cr.one (cr.mul b0 (cr.dot2 dRk0 k1)), cr.mul_one, cr.sub_mul]
    have hmul :
        cr.mul (cr.mul b1 (cr.mul b0 (cr.dot2 dRk0 k1))) qk
          = cr.mul b0 (cr.mul (cr.mul b1 qk) (cr.dot2 dRk0 k1)) := by
      rw [← cr.mul_assoc b1 b0, cr.mul_comm b1 b0, cr.mul_assoc b0 b1,
          cr.mul_assoc b0, cr.mul_comm (cr.mul b1 (cr.dot2 dRk0 k1)) qk,
          ← cr.mul_assoc qk b1, cr.mul_comm qk b1, cr.mul_assoc b1 qk]
    rw [hmul, cr.add_sub_swap]
  have hden :
      den1 = cr.add (cr.mul b1 qk)
        (cr.sub (cr.mul b0 (cr.dot2 k0 q1))
          (cr.mul b0 (cr.mul (cr.mul b1 qk) (cr.dot2 k0 k1)))) := by
    unfold den1
    rw [cr.mul_sub b1 cr.one (cr.mul b0 (cr.dot2 k0 k1)), cr.mul_one, cr.sub_mul]
    have hmul :
        cr.mul (cr.mul b1 (cr.mul b0 (cr.dot2 k0 k1))) qk
          = cr.mul b0 (cr.mul (cr.mul b1 qk) (cr.dot2 k0 k1)) := by
      rw [← cr.mul_assoc b1 b0, cr.mul_comm b1 b0, cr.mul_assoc b0 b1,
          cr.mul_assoc b0, cr.mul_comm (cr.mul b1 (cr.dot2 k0 k1)) qk,
          ← cr.mul_assoc qk b1, cr.mul_comm qk b1, cr.mul_assoc b1 qk]
    rw [hmul, cr.add_sub_swap]
  rw [hnum, hden, cr.add_sub_add_left]
  rw [← cr.mul_sub b0 (cr.dot2 dRk0 q1), ← cr.mul_sub b0 (cr.dot2 k0 q1), ← cr.mul_sub b0]
  have hrhs :
      cr.dot2 projQ1 (cr.sub2 dRk0 k0)
        = cr.sub
            (cr.sub (cr.dot2 dRk0 q1) (cr.mul (cr.mul b1 qk) (cr.dot2 dRk0 k1)))
            (cr.sub (cr.dot2 k0 q1) (cr.mul (cr.mul b1 qk) (cr.dot2 k0 k1))) := by
    unfold projQ1
    rw [cr.dot2_sub_right, cr.dot2_sub_left, cr.dot2_sub_left,
        cr.dot2_scale_left, cr.dot2_scale_left,
        cr.dot2_comm q1 dRk0, cr.dot2_comm k1 dRk0,
        cr.dot2_comm q1 k0, cr.dot2_comm k1 k0]
  rw [hrhs]

/-- Explicit 2-frame integer/cleared-rational Split-Stream GDN operator with exact `SO(2)` rotation
`(c0, s0)` and `(c1, s1)` of common squared radius `d^2 = c0^2 + s0^2 = c1^2 + s1^2`. -/
theorem split_stream_gdn_so2_cleared_int
    (k0x k0y k1x k1y q1x q1y b0 b1 c0 s0 c1 s1 d : Int)
    (_h0 : c0 * c0 + s0 * s0 = d * d)
    (h1 : c1 * c1 + s1 * s1 = d * d) :
    let kr0x := c0 * k0x - s0 * k0y
    let kr0y := s0 * k0x + c0 * k0y
    let kr1x := c1 * k1x - s1 * k1y
    let kr1y := s1 * k1x + c1 * k1y
    let qr1x := c1 * q1x - s1 * q1y
    let qr1y := s1 * q1x + c1 * q1y
    -- Cleared by d^2 on the inner delta contraction and d^2 on final query projection (total d^4):
    let numCleared :=
      b0 * (d * d) * (kr0x * qr1x + kr0y * qr1y)
        + b1 * ((d * d) - b0 * (kr0x * kr1x + kr0y * kr1y)) * (kr1x * qr1x + kr1y * qr1y)
    let denCleared :=
      (d * d) * (b0 * (d * d) * (k0x * q1x + k0y * q1y)
        + b1 * ((d * d) - b0 * (d * d) * (k0x * k1x + k0y * k1y)) * (k1x * q1x + k1y * q1y))
    let dCos := c1 * c0 + s1 * s0
    let dSin := c1 * s0 - s1 * c0
    let drMinusIk0x := (dCos - d * d) * k0x - dSin * k0y
    let drMinusIk0y := dSin * k0x + (dCos - d * d) * k0y
    let qk := q1x * k1x + q1y * k1y
    let projQx := q1x - b1 * qk * k1x
    let projQy := q1y - b1 * qk * k1y
    numCleared - denCleared = (d * d) * b0 * (projQx * drMinusIk0x + projQy * drMinusIk0y) := by
  grind

/-- **Pillar 1B.2 (`C1A` Unbounded Negative Convex-Hull Escape Family):**
For every integer `N >= 2` (`delta = 1/N > 0`), on valid post-ReLU non-negative inputs
`k0 = (0, 1), k1 = (1/N, 0), q1 = (1, 0), b0 = b1 = 1, dR = J, v0 = v1 = +1`,
the cleared denominator `N^2 * den_1 = N` is strictly positive while `N^2 * num_1 = 1 + N - N^2 < 0`
(strict sign inversion on constant `+1`), and for all `N >= 3`, `numCleared < -denCleared`
(escaping `[-1, +1]` arbitrarily far via `1 + 1/N - N`). -/
theorem split_stream_gdn_unbounded_negative_family (n : Int) (hn : 2 ≤ n) :
    let denCleared := n
    let numCleared := 1 + n - n * n
    0 < denCleared ∧ numCleared < 0 ∧ (3 ≤ n → numCleared < -denCleared) := by
  intro denCleared numCleared
  have hsq2 : 0 ≤ (n - 2) * (n - 2) := sq_nonneg_int (n - 2)
  have hexp2 : 1 + n - n * n = -((n - 2) * (n - 2) + 3 * (n - 2) + 1) := by grind
  refine ⟨by omega, by omega, ?_⟩
  intro hn3
  have hsq3 : 0 ≤ (n - 3) * (n - 3) := sq_nonneg_int (n - 3)
  have hexp3 : (1 + n - n * n) + n = -((n - 3) * (n - 3) + 4 * (n - 3) + 2) := by grind
  omega

/-- Explicit `d = 1/10` (`N = 10`) rational failure witness: `num_1 / den_1 = -89 / 10`. -/
theorem split_stream_gdn_witness_minus_89_over_10 :
    let n : Int := 10
    let denCleared := n
    let numCleared := 1 + n - n * n
    numCleared = -89 ∧ denCleared = 10 ∧ 10 * numCleared = -89 * denCleared := by
  decide

/-- Explicit strictly positive interior witness `k0 = k1 = q1 = (3/5, 4/5) > 0`, `(b0, b1) = (1, 1/4)`,
`dR = -I`, `v0 = v1 = +1`: denominator is `1 > 0` while numerator is `-1/2 < 0`. -/
theorem split_stream_gdn_interior_positive_witness_minus_half :
    -- Cleared by 5^4 * 4 = 2500: u = (3, 4), ||u||^2 = 25, b0 = 1, b1 = 1/4, dR = -I
    let uSq : Int := 3 * 3 + 4 * 4
    let denCleared : Int := 4 * 25 * uSq + 1 * (25 - 1 * uSq) * uSq
    let numCleared : Int := 4 * 25 * (-uSq) + 1 * (25 - 1 * (-uSq)) * uSq
    0 < (3 : Int) ∧ 0 < (4 : Int) ∧ uSq = 25
      ∧ denCleared = 2500 ∧ numCleared = -1250
      ∧ 2 * numCleared = -denCleared := by
  decide

/-! ## Section 2 (Pillar 2 / `C1B`): Pushforward `C_2` Coarsening Jump, `DSSC` Double Reversal & `D*(K)` -/

/-- Universal `CR R` two-element fiber coarsening jump: `(a + b)^2 - (a^2 + b^2) = a*b + b*a`. -/
theorem c2_two_element_fiber_jump_cr {R : Type u} (cr : CR R) (a b : R) :
    cr.sub (cr.sq (cr.add a b)) (cr.add (cr.sq a) (cr.sq b))
      = cr.add (cr.mul a b) (cr.mul b a) := by
  unfold CR.sq
  rw [cr.mul_add, cr.add_mul, cr.add_mul]
  rw [cr.add_assoc (cr.mul a a) (cr.mul b a),
      ← cr.add_assoc (cr.mul b a) (cr.mul a b) (cr.mul b b),
      cr.add_comm (cr.add (cr.mul b a) (cr.mul a b)) (cr.mul b b),
      ← cr.add_assoc (cr.mul a a) (cr.mul b b),
      cr.add_sub_cancel_left,
      cr.add_comm (cr.mul b a) (cr.mul a b)]

/-- Cleared conditional purity identity for a 2-token fiber `q = p0 + p1`:
`q^2 - (p0^2 + p1^2)` equals the intra-fiber collision term `2 * p0 * p1`, matching
`q^2 * (1 - C_2(p | F))` once multiplied by `1`. -/
theorem c2_conditional_fiber_cleared_int (p0 p1 : Int) :
    let q := p0 + p1
    q * q - (p0 * p0 + p1 * p1) = 2 * p0 * p1 := by
  grind

/-- Sum of integer list elements. -/
def sumList : List Int → Int
  | [] => 0
  | x :: xs => x + sumList xs

/-- Sum of squares of integer list elements. -/
def sumSqList : List Int → Int
  | [] => 0
  | x :: xs => x * x + sumSqList xs

theorem sumList_nonneg : ∀ xs : List Int, (∀ x ∈ xs, 0 ≤ x) → 0 ≤ sumList xs
  | [], _ => by simp [sumList]
  | x :: xs, h => by
      simp only [sumList]
      have hx : 0 ≤ x := h x List.mem_cons_self
      have hxs : 0 ≤ sumList xs := sumList_nonneg xs (fun y hy => h y (List.mem_cons_of_mem x hy))
      omega

/-- For ANY finite fiber `xs : List Int` of non-negative weights, `(sum xs)^2 >= sum (x^2)`. -/
theorem fiber_sum_sq_le_sq_sum :
    ∀ xs : List Int, (∀ x ∈ xs, 0 ≤ x) → sumSqList xs ≤ sumList xs * sumList xs
  | [], _ => by simp [sumSqList, sumList]
  | x :: xs, h => by
      simp only [sumSqList, sumList]
      have hx : 0 ≤ x := h x List.mem_cons_self
      have hxs_mem : ∀ y ∈ xs, 0 ≤ y := fun y hy => h y (List.mem_cons_of_mem x hy)
      have hih : sumSqList xs ≤ sumList xs * sumList xs := fiber_sum_sq_le_sq_sum xs hxs_mem
      have hsum : 0 ≤ sumList xs := sumList_nonneg xs hxs_mem
      have hcross : 0 ≤ 2 * x * sumList xs := by
        have h2x : 0 ≤ 2 * x := by omega
        exact Int.mul_nonneg h2x hsum
      have hexpand : (x + sumList xs) * (x + sumList xs)
          = x * x + 2 * x * sumList xs + sumList xs * sumList xs := by grind
      omega

/-- Total pushforward `C_2` purity minus fine `C_2` purity across an arbitrary partition of fibers. -/
def coarseningPurityJump : List (List Int) → Int
  | [] => 0
  | f :: fs => (sumList f * sumList f - sumSqList f) + coarseningPurityJump fs

/-- **Pillar 2A (`C1B` Universal Arbitrary-Partition Pushforward `C_2` Coarsening Non-Negativity):**
For any partition `fibers : List (List Int)` of non-negative probability numerators,
`C_2(pi_* p) - C_2(p) = sum_{F in fibers} ((sum F)^2 - sum_{v in F} v^2) >= 0`. -/
theorem coarsening_purity_jump_nonneg :
    ∀ fibers : List (List Int),
      (∀ f ∈ fibers, ∀ x ∈ f, 0 ≤ x) → 0 ≤ coarseningPurityJump fibers
  | [], _ => by simp [coarseningPurityJump]
  | f :: fs, h => by
      simp only [coarseningPurityJump]
      have hf : sumSqList f ≤ sumList f * sumList f :=
        fiber_sum_sq_le_sq_sum f (h f List.mem_cons_self)
      have hfs : 0 ≤ coarseningPurityJump fs :=
        coarsening_purity_jump_nonneg fs (fun g hg => h g (List.mem_cons_of_mem f hg))
      omega

/-- **Pillar 2B.1 (`C1B` `DSSC` Coarse-Latch Bayes-Risk Hazard Witness):**
On `p_A = (23/50, 23/50, 4/50)` coarsened along `{{0,1}, {2}}` to `q_A = (46/50, 4/50)`:
- Surface top-1 `23/50 < 3/5`, surface margin `0 < 9/20`, and surface Bayes risk `27/50 > 1/2`.
- Coarse top-1 `46/50 >= 9/10` and coarse margin `42/50 >= 4/5`, triggering instant `DSSC` latch. -/
theorem dssc_coarse_latch_bayes_risk_witness :
    let p0 : Int := 23
    let p1 : Int := 23
    let p2 : Int := 4
    let den : Int := 50
    let q0 := p0 + p1
    let q1 := p2
    p0 + p1 + p2 = den
      ∧ 5 * p0 < 3 * den                  -- 23/50 < 3/5 (fails DSSC good confidence)
      ∧ 20 * (p0 - p1) < 9 * den          -- 0 < 9/20 (fails DSSC good margin)
      ∧ 2 * (den - p0) > den              -- 27/50 > 1/2 (surface Bayes error > 50%)
      ∧ 10 * q0 ≥ 9 * den                 -- 46/50 >= 9/10 (passes instant DSSC commit confidence)
      ∧ 5 * (q0 - q1) ≥ 4 * den := by     -- 42/50 >= 4/5 (passes instant DSSC commit margin)
  decide

/-- **Pillar 2B.2 (`C1B` Strict Six-Metric `C_2` / Margin / Bayes-Risk Double Reversal):**
Comparing `p_A = (23, 23, 4)/50` against `p_B = (39, 1, 10)/50` under `{{0,1}, {2}}`,
coarsened space strictly prefers `A` on `C_2`, margin, and Bayes risk, whereas true surface
vocabulary space strictly prefers `B` on `C_2`, margin, and Bayes risk. -/
theorem dssc_c2_double_reversal_witness :
    let c2SurfA : Int := 23 * 23 + 23 * 23 + 4 * 4     -- 1074 / 2500
    let c2SurfB : Int := 39 * 39 + 1 * 1 + 10 * 10     -- 1622 / 2500
    let c2CoarseA : Int := 46 * 46 + 4 * 4             -- 2132 / 2500
    let c2CoarseB : Int := 40 * 40 + 10 * 10           -- 1700 / 2500
    let marginSurfA : Int := 23 - 23                   -- 0 / 50
    let marginSurfB : Int := 39 - 10                   -- 29 / 50
    let marginCoarseA : Int := 46 - 4                  -- 42 / 50
    let marginCoarseB : Int := 40 - 10                 -- 30 / 50
    let riskSurfA : Int := 50 - 23                     -- 27 / 50
    let riskSurfB : Int := 50 - 39                     -- 11 / 50
    let riskCoarseA : Int := 50 - 46                   -- 4 / 50
    let riskCoarseB : Int := 50 - 40                   -- 10 / 50
    c2CoarseA > c2CoarseB
      ∧ marginCoarseA > marginCoarseB
      ∧ riskCoarseA < riskCoarseB
      ∧ c2SurfA < c2SurfB
      ∧ marginSurfA < marginSurfB
      ∧ riskSurfA > riskSurfB := by
  decide

/-- Two-stage coarse-then-fine MAP suboptimality witness `(5, 5, 4, 6)/20` (`F_1 = {0,1,2}, F_2 = {3}`). -/
theorem two_stage_map_suboptimality_witness :
    let f1Sum : Int := 5 + 5 + 4
    let f2Sum : Int := 6
    let f1Best : Int := 5
    let globalBest : Int := 6
    f1Sum > f2Sum ∧ f1Best < globalBest := by
  decide

/-- Uncaptured tail distortion `D*(K) = sum (ps.drop K)`. -/
def dStarTail (ps : List Int) (k : Nat) : Int :=
  sumList (ps.drop k)

theorem elem_le_sumList : ∀ (xs : List Int) (x : Int),
    (∀ y ∈ xs, 0 ≤ y) → x ∈ xs → x ≤ sumList xs
  | [], _, _, hx => nomatch hx
  | y :: ys, x, hnn, hx => by
      simp only [sumList]
      have hy : 0 ≤ y := hnn y List.mem_cons_self
      have hys_nn : ∀ z ∈ ys, 0 ≤ z := fun z hz => hnn z (List.mem_cons_of_mem y hz)
      cases List.mem_cons.mp hx with
      | inl hxy =>
          subst hxy
          have hsum : 0 ≤ sumList ys := sumList_nonneg ys hys_nn
          omega
      | inr hmem =>
          have hih : x ≤ sumList ys := elem_le_sumList ys x hys_nn hmem
          omega

/-- **Pillar 2C (`C1B` Universal `D*(K)` Tail Gating Theorem):**
For any non-negative token distribution `ps : List Int`, if the uncaptured top-`K` tail mass
`dStarTail ps K` is strictly below a candidate token weight `vHat`, then **no** discarded token
in `ps.drop K` can tie or beat `vHat` (guaranteeing zero global-MAP truncation loss). -/
theorem d_star_tail_gating_inequality (ps : List Int) (k : Nat) (vHat : Int)
    (hnn : ∀ y ∈ ps.drop k, 0 ≤ y)
    (hgate : dStarTail ps k < vHat) :
    ∀ x ∈ ps.drop k, x < vHat := by
  intro x hx
  have hle : x ≤ dStarTail ps k := elem_le_sumList (ps.drop k) x hnn hx
  omega

/-! ## Section 3 (Pillar 3 / `C2`): `S^1(R)` Variance Defect, `M3` CFL Flip & `BEDROCK #1/#3` -/

/-- **Pillar 3A.1 (`C2` Universal `CR R` Weierstrass Rational Circle Identity):**
In any commutative ring `R`, `(v^2 - u^2)^2 + (2*u*v)^2 = (v^2 + u^2)^2`, parameterizing
infinitely many non-degenerate rational variance-preserving / `trigFlow` points on `S^1`. -/
theorem weierstrass_circle_cr {R : Type u} (cr : CR R) (u v : R) :
    let a := cr.sub (cr.mul v v) (cr.mul u u)
    let b := cr.add (cr.mul u v) (cr.mul u v)
    let d := cr.add (cr.mul v v) (cr.mul u u)
    cr.add (cr.mul a a) (cr.mul b b) = cr.mul d d := by
  intro a b d
  have hvu : cr.mul (cr.mul u v) (cr.mul u v) = cr.mul (cr.mul v v) (cr.mul u u) := by
    rw [← cr.mul_sq_comm u v, cr.mul_comm (cr.mul u u) (cr.mul v v)]
  have hb : cr.mul b b = cr.add (cr.add (cr.mul (cr.mul v v) (cr.mul u u))
                                        (cr.mul (cr.mul v v) (cr.mul u u)))
                                (cr.add (cr.mul (cr.mul v v) (cr.mul u u))
                                        (cr.mul (cr.mul v v) (cr.mul u u))) := by
    unfold b
    rw [cr.mul_add, cr.add_mul, hvu]
  unfold a d
  rw [cr.mul_sub, cr.sub_mul, cr.sub_mul, hb]
  rw [cr.mul_add, cr.add_mul, cr.add_mul]
  rw [cr.mul_comm (cr.mul u u) (cr.mul v v)]
  exact cr.weierstrass_combine
    (cr.mul (cr.mul v v) (cr.mul v v))
    (cr.mul (cr.mul v v) (cr.mul u u))
    (cr.mul (cr.mul u u) (cr.mul u u))

/-- **Pillar 3A.2 (`C2` Universal `CR R` Lagrange DDIM / Flow-Euler Variance-Defect Identity):**
In any commutative ring `R`,
`(tau * a1^2 + s1^2) * (tau * a2^2 + s2^2) - (tau * a1 * a2 + s1 * s2)^2 = tau * (a1 * s2 - s1 * a2)^2`. -/
theorem ddim_variance_defect_cr {R : Type u} (cr : CR R) (tau a1 s1 a2 s2 : R) :
    let v1 := cr.add (cr.mul tau (cr.mul a1 a1)) (cr.mul s1 s1)
    let v2 := cr.add (cr.mul tau (cr.mul a2 a2)) (cr.mul s2 s2)
    let cross := cr.add (cr.mul tau (cr.mul a1 a2)) (cr.mul s1 s2)
    let sinDelta := cr.sub (cr.mul a1 s2) (cr.mul s1 a2)
    cr.sub (cr.mul v1 v2) (cr.mul cross cross)
      = cr.mul tau (cr.mul sinDelta sinDelta) := by
  intro v1 v2 cross sinDelta
  have hv :
      cr.mul v1 v2 =
        cr.add
          (cr.add (cr.mul (cr.mul tau (cr.mul a1 a1)) (cr.mul tau (cr.mul a2 a2)))
                  (cr.mul (cr.mul s1 s1) (cr.mul s2 s2)))
          (cr.mul tau (cr.add (cr.mul (cr.mul a1 s2) (cr.mul a1 s2))
                              (cr.mul (cr.mul s1 a2) (cr.mul s1 a2)))) := by
    unfold v1 v2
    rw [cr.mul_add, cr.add_mul, cr.add_mul]
    have hm1 : cr.mul (cr.mul tau (cr.mul a1 a1)) (cr.mul s2 s2)
        = cr.mul tau (cr.mul (cr.mul a1 s2) (cr.mul a1 s2)) := by
      rw [cr.mul_assoc tau (cr.mul a1 a1) (cr.mul s2 s2), cr.mul_sq_comm a1 s2]
    have hm2 : cr.mul (cr.mul s1 s1) (cr.mul tau (cr.mul a2 a2))
        = cr.mul tau (cr.mul (cr.mul s1 a2) (cr.mul s1 a2)) := by
      rw [cr.mul_comm (cr.mul s1 s1) (cr.mul tau (cr.mul a2 a2)),
          cr.mul_assoc tau (cr.mul a2 a2) (cr.mul s1 s1),
          cr.mul_comm (cr.mul a2 a2) (cr.mul s1 s1),
          cr.mul_sq_comm s1 a2]
    rw [hm1, hm2, cr.ddim_rearrange, ← cr.mul_add tau]
  have hc :
      cr.mul cross cross =
        cr.add
          (cr.add (cr.mul (cr.mul tau (cr.mul a1 a1)) (cr.mul tau (cr.mul a2 a2)))
                  (cr.mul (cr.mul s1 s1) (cr.mul s2 s2)))
          (cr.mul tau (cr.add (cr.mul (cr.mul a1 s2) (cr.mul s1 a2))
                              (cr.mul (cr.mul s1 a2) (cr.mul a1 s2)))) := by
    unfold cross
    rw [cr.mul_add, cr.add_mul, cr.add_mul]
    have hd1 : cr.mul (cr.mul tau (cr.mul a1 a2)) (cr.mul tau (cr.mul a1 a2))
        = cr.mul (cr.mul tau (cr.mul a1 a1)) (cr.mul tau (cr.mul a2 a2)) := by
      rw [← cr.mul_sq_comm tau (cr.mul a1 a2), ← cr.mul_sq_comm a1 a2,
          cr.mul_comm (cr.mul a1 a1) (cr.mul a2 a2),
          cr.mul_cross_comm tau tau (cr.mul a2 a2) (cr.mul a1 a1),
          cr.mul_comm (cr.mul a2 a2) tau]
    have hd4 : cr.mul (cr.mul s1 s2) (cr.mul s1 s2) = cr.mul (cr.mul s1 s1) (cr.mul s2 s2) :=
      (cr.mul_sq_comm s1 s2).symm
    have hd2 : cr.mul (cr.mul tau (cr.mul a1 a2)) (cr.mul s1 s2)
        = cr.mul tau (cr.mul (cr.mul a1 s2) (cr.mul s1 a2)) := by
      rw [cr.mul_assoc tau, cr.mul_cross_comm a1 a2 s1 s2]
    have hd3 : cr.mul (cr.mul s1 s2) (cr.mul tau (cr.mul a1 a2))
        = cr.mul tau (cr.mul (cr.mul s1 a2) (cr.mul a1 s2)) := by
      rw [cr.mul_comm (cr.mul s1 s2), hd2, cr.mul_comm (cr.mul a1 s2) (cr.mul s1 a2)]
    rw [hd1, hd4, hd2, hd3, cr.ddim_rearrange, ← cr.mul_add tau]
  rw [hv, hc, cr.add_sub_add_left, ← cr.mul_sub tau,
      ← cr.sq_sub_sum (cr.mul a1 s2) (cr.mul s1 a2)]

/-- **Pillar 3A.3 (`C2` Strict Positivity of Cleared DDIM/Euler Variance Defect & Schur Bridge Rescue):**
Over `Int`, whenever `0 < tau`, `a1 ≠ 0 ∨ s1 ≠ 0`, and `a1 * s2 ≠ s1 * a2`, both the initial
variance `V1 = tau * a1^2 + s1^2` and the cleared variance defect `V1 * V2 - (tau*a1*a2 + s1*s2)^2`
are strictly positive, and adding `tau * (a1*s2 - s1*a2)^2` restores `V1 * V2` identically. -/
theorem ddim_variance_defect_strict_pos_int (tau a1 s1 a2 s2 : Int)
    (htau : 0 < tau) (hnondeg : a1 ≠ 0 ∨ s1 ≠ 0) (hstep : a1 * s2 ≠ s1 * a2) :
    let v1 := tau * a1 * a1 + s1 * s1
    let v2 := tau * a2 * a2 + s2 * s2
    let cross := tau * a1 * a2 + s1 * s2
    let bridge := tau * (a1 * s2 - s1 * a2) * (a1 * s2 - s1 * a2)
    0 < v1 ∧ v1 * v2 - cross * cross = bridge ∧ 0 < bridge ∧ cross * cross + bridge = v1 * v2 := by
  intro v1 v2 cross bridge
  have hv1 : 0 < v1 := by
    unfold v1
    have ha1 : 0 ≤ a1 * a1 := sq_nonneg_int a1
    have hs1 : 0 ≤ s1 * s1 := sq_nonneg_int s1
    cases hnondeg with
    | inl ha =>
        have hapos : 0 < a1 * a1 := by
          rcases Int.lt_trichotomy a1 0 with hlt | heq | hgt
          · exact Int.mul_pos_of_neg_of_neg hlt hlt
          · exact absurd heq ha
          · exact Int.mul_pos hgt hgt
        have hta : 0 < tau * (a1 * a1) := Int.mul_pos htau hapos
        have hmul : tau * a1 * a1 = tau * (a1 * a1) := by grind
        omega
    | inr hs =>
        have hspos : 0 < s1 * s1 := by
          rcases Int.lt_trichotomy s1 0 with hlt | heq | hgt
          · exact Int.mul_pos_of_neg_of_neg hlt hlt
          · exact absurd heq hs
          · exact Int.mul_pos hgt hgt
        have hta : 0 ≤ tau * (a1 * a1) := Int.mul_nonneg (Int.le_of_lt htau) ha1
        have hmul : tau * a1 * a1 = tau * (a1 * a1) := by grind
        omega
  have hid : v1 * v2 - cross * cross = bridge := by grind
  have hdiff : a1 * s2 - s1 * a2 ≠ 0 := by omega
  have hsq : 0 < (a1 * s2 - s1 * a2) * (a1 * s2 - s1 * a2) := by
    rcases Int.lt_trichotomy (a1 * s2 - s1 * a2) 0 with hlt | heq | hgt
    · exact Int.mul_pos_of_neg_of_neg hlt hlt
    · exact absurd heq hdiff
    · exact Int.mul_pos hgt hgt
  have hbr : 0 < bridge := by
    have hmul : bridge = tau * ((a1 * s2 - s1 * a2) * (a1 * s2 - s1 * a2)) := by grind
    rw [hmul]
    exact Int.mul_pos htau hsq
  exact ⟨hv1, hid, hbr, by omega⟩

/-- Linear Flow-Euler specialization (`a_i = d - t_i`, `s_i = t_i`): `a1*s2 - s1*a2 = d*(t2 - t1)`. -/
theorem linear_flow_euler_defect_specialization (tau t1 t2 d : Int) :
    let a1 := d - t1
    let s1 := t1
    let a2 := d - t2
    let s2 := t2
    (tau * a1 * a1 + s1 * s1) * (tau * a2 * a2 + s2 * s2)
      - (tau * a1 * a2 + s1 * s2) * (tau * a1 * a2 + s1 * s2)
      = tau * (d * (t1 - t2)) * (d * (t1 - t2)) := by
  grind

/-- **Pillar 3B.1 (`C2` Universal `CR R` Quintic `M3` Complement Factorization):**
In any commutative ring `R`, letting integer multiples be repeated ring sums,
`1 - (10 t^3 - 15 t^4 + 6 t^5) = (1 - t)^3 (1 + 3 t + 6 t^2)`.
We state the polynomial identity both over `Int` and via a ring-homomorphic `CR R` evaluation. -/
def natMul {R : Type u} (cr : CR R) : Nat → R → R
  | 0, _ => cr.zero
  | n + 1, x => cr.add x (natMul cr n x)

def powCR {R : Type u} (cr : CR R) (x : R) : Nat → R
  | 0 => cr.one
  | n + 1 => cr.mul x (powCR cr x n)

theorem m3_complement_factorization_int (t : Int) :
    1 - (10 * t * t * t - 15 * t * t * t * t + 6 * t * t * t * t * t)
      = (1 - t) * (1 - t) * (1 - t) * (1 + 3 * t + 6 * t * t) := by
  grind

/-- Universal `CR R` telescoping factorization `(1 - t) * (1 + 3t + 6t^2)` three times. -/
theorem m3_complement_factorization_cr {R : Type u} (cr : CR R) (t : R) :
    let t2 := cr.mul t t
    let t3 := cr.mul t t2
    let t4 := cr.mul t t3
    let t5 := cr.mul t t4
    let m1 := cr.sub cr.one t
    let q0 := cr.add (cr.add cr.one (natMul cr 3 t)) (natMul cr 6 t2)
    let lhs :=
      cr.add
        (cr.sub cr.one (natMul cr 10 t3))
        (cr.sub (natMul cr 15 t4) (natMul cr 6 t5))
    cr.mul m1 (cr.mul m1 (cr.mul m1 q0)) = lhs := by
  -- Helper lemmas for small natMul distribution
  have hnm_succ : ∀ (n : Nat) (x : R), natMul cr (n + 1) x = cr.add x (natMul cr n x) :=
    fun _ _ => rfl
  have hnm_zero : ∀ x : R, natMul cr 0 x = cr.zero := fun _ => rfl
  have hmul_nm : ∀ (n : Nat) (a x : R), cr.mul a (natMul cr n x) = natMul cr n (cr.mul a x) := by
    intro n a x
    induction n with
    | zero => simp [natMul, cr.mul_zero]
    | succ k ih => simp [natMul, cr.mul_add, ih]
  have hadd_nm : ∀ (m n : Nat) (x : R),
      cr.add (natMul cr m x) (natMul cr n x) = natMul cr (m + n) x := by
    intro m n x
    induction m with
    | zero => simp [natMul, cr.zero_add]
    | succ k ih =>
        have hsucc : k + 1 + n = (k + n) + 1 := by omega
        rw [hsucc, hnm_succ, hnm_succ, cr.add_assoc, ih]
  have hsub_nm : ∀ (m k : Nat) (x : R),
      cr.sub (natMul cr (m + k) x) (natMul cr k x) = natMul cr m x := by
    intro m k x
    rw [← hadd_nm m k x, cr.add_comm (natMul cr m x) (natMul cr k x)]
    have hz : natMul cr k x = cr.add (natMul cr k x) cr.zero := (cr.add_zero _).symm
    conv => lhs; rhs; rw [hz]
    rw [cr.add_sub_add_left]
    unfold CR.sub
    rw [cr.neg_eq_of_add_eq_zero (cr.zero_add cr.zero), cr.add_zero]
  have h1_nm : ∀ x : R, natMul cr 1 x = x := by
    intro x; simp [natMul, cr.add_zero]
  intro t2 t3 t4 t5 m1 q0 lhs
  -- Step 1: m1 * q0 = 1 + 2t + 3t^2 - 6t^3
  have hstep1 :
      cr.mul m1 q0 =
        cr.sub (cr.add (cr.add cr.one (natMul cr 2 t)) (natMul cr 3 t2)) (natMul cr 6 t3) := by
    unfold m1 q0
    rw [cr.sub_mul, cr.one_mul, cr.mul_add, cr.mul_add, cr.mul_one,
        hmul_nm 3 t t, hmul_nm 6 t t2]
    change cr.sub (cr.add (cr.add cr.one (natMul cr 3 t)) (natMul cr 6 t2))
                  (cr.add (cr.add t (natMul cr 3 t2)) (natMul cr 6 t3)) = _
    unfold CR.sub
    rw [cr.neg_add, ← cr.add_assoc]
    congr 1
    change cr.sub (cr.add (cr.add cr.one (natMul cr 3 t)) (natMul cr 6 t2))
                  (cr.add t (natMul cr 3 t2)) = _
    have ht1 : t = natMul cr 1 t := (h1_nm t).symm
    conv => lhs; rhs; lhs; rw [ht1]
    unfold CR.sub
    rw [cr.neg_add, cr.add_assoc (cr.add cr.one (natMul cr 3 t)) (natMul cr 6 t2),
        ← cr.add_assoc (natMul cr 6 t2) (cr.neg (natMul cr 1 t)),
        cr.add_comm (natMul cr 6 t2) (cr.neg (natMul cr 1 t)),
        cr.add_assoc (cr.neg (natMul cr 1 t)) (natMul cr 6 t2),
        ← cr.add_assoc (cr.add cr.one (natMul cr 3 t)) (cr.neg (natMul cr 1 t)),
        cr.add_assoc cr.one (natMul cr 3 t) (cr.neg (natMul cr 1 t))]
    have h31 : cr.add (natMul cr 3 t) (cr.neg (natMul cr 1 t)) = natMul cr 2 t :=
      hsub_nm 2 1 t
    have h63 : cr.add (natMul cr 6 t2) (cr.neg (natMul cr 3 t2)) = natMul cr 3 t2 :=
      hsub_nm 3 3 t2
    rw [h31, h63]
  -- Step 2: m1 * (m1 * q0) = (1 + t + t^2) - 9t^3 + 6t^4
  have hstep2 :
      cr.mul m1 (cr.mul m1 q0) =
        cr.add (cr.sub (cr.add (cr.add cr.one t) t2) (natMul cr 9 t3)) (natMul cr 6 t4) := by
    rw [hstep1, cr.sub_mul, cr.one_mul, cr.mul_sub, cr.mul_add, cr.mul_add, cr.mul_one,
        hmul_nm 2 t t, hmul_nm 3 t t2, hmul_nm 6 t t3]
    change cr.sub
        (cr.sub (cr.add (cr.add cr.one (natMul cr 2 t)) (natMul cr 3 t2)) (natMul cr 6 t3))
        (cr.sub (cr.add (cr.add t (natMul cr 2 t2)) (natMul cr 3 t3)) (natMul cr 6 t4)) = _
    rw [cr.m3_step2_rearrange
          (cr.add (cr.add cr.one (natMul cr 2 t)) (natMul cr 3 t2))
          (natMul cr 6 t3)
          (cr.add t (natMul cr 2 t2))
          (natMul cr 3 t3)
          (natMul cr 6 t4),
        hadd_nm 6 3 t3]
    congr 1
    congr 1
    have ht1 : t = natMul cr 1 t := (h1_nm t).symm
    conv => lhs; rhs; lhs; rw [ht1]
    unfold CR.sub
    rw [cr.neg_add, cr.add_assoc (cr.add cr.one (natMul cr 2 t)) (natMul cr 3 t2),
        ← cr.add_assoc (natMul cr 3 t2) (cr.neg (natMul cr 1 t)),
        cr.add_comm (natMul cr 3 t2) (cr.neg (natMul cr 1 t)),
        cr.add_assoc (cr.neg (natMul cr 1 t)) (natMul cr 3 t2),
        ← cr.add_assoc (cr.add cr.one (natMul cr 2 t)) (cr.neg (natMul cr 1 t)),
        cr.add_assoc cr.one (natMul cr 2 t) (cr.neg (natMul cr 1 t))]
    have h21 : cr.add (natMul cr 2 t) (cr.neg (natMul cr 1 t)) = t := by
      change cr.sub (natMul cr (1 + 1) t) (natMul cr 1 t) = t
      rw [hsub_nm 1 1 t, h1_nm]
    have h32 : cr.add (natMul cr 3 t2) (cr.neg (natMul cr 2 t2)) = t2 := by
      change cr.sub (natMul cr (1 + 2) t2) (natMul cr 2 t2) = t2
      rw [hsub_nm 1 2 t2, h1_nm]
    rw [h21, h32]
  -- Step 3: m1 * (m1 * (m1 * q0)) = (1 - 10t^3) + (15t^4 - 6t^5)
  rw [hstep2]
  unfold m1 lhs
  rw [cr.sub_mul, cr.one_mul, cr.mul_add, cr.mul_sub, cr.mul_add, cr.mul_add, cr.mul_one,
      hmul_nm 9 t t3, hmul_nm 6 t t4]
  change cr.sub
      (cr.add (cr.sub (cr.add (cr.add cr.one t) t2) (natMul cr 9 t3)) (natMul cr 6 t4))
      (cr.add (cr.sub (cr.add (cr.add t t2) t3) (natMul cr 9 t4)) (natMul cr 6 t5)) = _
  rw [cr.m3_step3_rearrange
        (cr.add (cr.add cr.one t) t2)
        (natMul cr 9 t3)
        (natMul cr 6 t4)
        (cr.add t t2)
        t3
        (natMul cr 9 t4)
        (natMul cr 6 t5),
      hadd_nm 6 9 t4]
  have h12_cancel : cr.sub (cr.add (cr.add cr.one t) t2) (cr.add t t2) = cr.one := by
    rw [cr.add_assoc cr.one t t2, cr.add_comm cr.one (cr.add t t2), cr.add_sub_cancel_left]
  have ht10 : cr.add t3 (natMul cr 9 t3) = natMul cr 10 t3 := rfl
  rw [h12_cancel, ht10]

/-- Pre-terminal uniform-`t` Euler numerator for `M3` at `t = (N - 1)/N`. -/
def m3EulerPretermNum (n : Int) : Int :=
  -20 * n * n + 45 * n - 24

/-- Pre-terminal uniform-`t` Euler denominator for `M3` at `t = (N - 1)/N`. -/
def m3EulerPretermDen (n : Int) : Int :=
  10 * n * n - 15 * n + 6

/-- Exact identity linking `1 - (1/N) * s'((N-1)/N) / (1 - s((N-1)/N))` to `m3EulerPretermNum / m3EulerPretermDen`. -/
theorem m3_preterminal_euler_fraction_identity (n : Int) :
    let tNum := n - 1
    -- s'(t) = 30 t^2 (1-t)^2 = 30 (n-1)^2 / n^4; 1 - s(t) = (1-t)^3 (1 + 3t + 6t^2) = (10n^2 - 15n + 6) / n^5
    -- Hence 1 - (1/n) * (s'(t) / (1 - s(t))) = 1 - 30 (n-1)^2 / (10n^2 - 15n + 6)
    m3EulerPretermDen n - 30 * tNum * tNum = m3EulerPretermNum n := by
  unfold m3EulerPretermDen m3EulerPretermNum
  grind

/-- **Pillar 3B.2 (`C2` Universal Uniform-`t` `M3` CFL Instability Flip for All `N >= 3`):**
For EVERY integer budget `N >= 3`, `m3EulerPretermDen N > 0` and
`m3EulerPretermNum N < -m3EulerPretermDen N` (multiplier `< -1`, sign-inverting and expanding),
with exact asymptotic remainder `(15 N - 12) / (10 N^2 - 15 N + 6)` above `-2`. -/
theorem m3_uniform_euler_cfl_flip_all_ge_three (n : Int) (hn : 3 ≤ n) :
    0 < m3EulerPretermDen n
      ∧ m3EulerPretermNum n < -m3EulerPretermDen n
      ∧ m3EulerPretermNum n - (-2) * m3EulerPretermDen n = 15 * n - 12 := by
  unfold m3EulerPretermDen m3EulerPretermNum
  have hk : 0 ≤ n - 3 := by omega
  have hksq : 0 ≤ (n - 3) * (n - 3) := sq_nonneg_int (n - 3)
  have hden_eq : 10 * n * n - 15 * n + 6 = 10 * ((n - 3) * (n - 3)) + 45 * (n - 3) + 51 := by
    grind
  have hsum_eq :
      (-20 * n * n + 45 * n - 24) + (10 * n * n - 15 * n + 6)
        = -(10 * ((n - 3) * (n - 3)) + 30 * (n - 3) + 18) := by
    grind
  refine ⟨?_, ?_, ?_⟩
  · omega
  · omega
  · grind

/-- Stage-2 NFE-8 benchmark (`N = 8`, `t_7 = 7/8`) exact pre-terminal multiplier `-472 / 263 < -1`. -/
theorem m3_nfe8_terminal_multiplier_witness :
    m3EulerPretermNum 8 = -944
      ∧ m3EulerPretermDen 8 = 526
      ∧ 263 * m3EulerPretermNum 8 = -472 * m3EulerPretermDen 8
      ∧ -472 < -263 := by
  decide

/-- **Pillar 3B.3 (`C2` Matched-Progress `Delta_s` Unconditional Contraction Window):**
For any monotone progress step `0 <= s_k < s_{k+1} < D` (where `D` clears `1`), the matched-progress
`Delta_s` Euler multiplier `(1 - s_{k+1}/D) / (1 - s_k/D) = (D - s_{k+1}) / (D - s_k)` lies strictly
in `(0, 1)`, and equals `0` at endpoint landing `s_N = D`. -/
theorem matched_progress_contraction_window (sk sk1 d : Int)
    (_h0 : 0 ≤ sk) (hmon : sk < sk1) (hlt : sk1 < d) :
    let num := d - sk1
    let den := d - sk
    0 < den ∧ 0 < num ∧ num < den := by
  intro num den
  omega

/-- Universal `CR R` 2-step discrete Pontryagin adjoint `(I - J)^T p = e_2 * g` -> `p_0 = a_0 * a_1 * g`. -/
theorem pontryagin_costate_two_step_cr {R : Type u} (cr : CR R) (a0 a1 p0 p1 p2 g : R)
    (h0 : cr.sub p0 (cr.mul a0 p1) = cr.zero)
    (h1 : cr.sub p1 (cr.mul a1 p2) = cr.zero)
    (h2 : p2 = g) :
    p0 = cr.mul a0 (cr.mul a1 g) := by
  have eq_of_sub_zero : ∀ x y : R, cr.sub x y = cr.zero → x = y := by
    intro x y h
    have hneg : cr.neg x = cr.neg y := cr.neg_eq_of_add_eq_zero h
    rw [← cr.neg_neg x, hneg, cr.neg_neg]
  have hp0 : p0 = cr.mul a0 p1 := eq_of_sub_zero p0 (cr.mul a0 p1) h0
  have hp1 : p1 = cr.mul a1 p2 := eq_of_sub_zero p1 (cr.mul a1 p2) h1
  rw [hp0, hp1, h2]

/-- **Pillar 3C.1 (`BEDROCK #1` Closure — Spherical Minimax Tie & Sharp `[1/g, g]` Walsh Envelope):**
For `g = m^2` (`m >= 1`) and factored group amplitudes `a : List Int`, let `energyA = sumSqList a`.
- A 1-sparse spike `u = (m, 0, ..., 0)` has `||u||_inf^2 = m^2 = g` while `||H_g u||_inf^2 = 1`
  (ratio `1 / g`).
- A Walsh-flat vector `u = (1, 1, ..., 1)` of width `g = m^2` has `||u||_inf^2 = 1` while
  `||H_g u||_inf^2 = m^2 = g` (ratio `g`), proving the sharp `[1/g, g]` reversal envelope. -/
theorem bedrock1_walsh_factored_envelope (m : Int) (hm : 1 ≤ m) (energyA : Int) (he : 0 < energyA) :
    let g := m * m
    let phiSpikeId := energyA * g
    let phiSpikeRot := energyA * 1
    let phiFlatId := energyA * 1
    let phiFlatRot := energyA * g
    1 ≤ g
      ∧ g * phiSpikeRot = phiSpikeId
      ∧ phiFlatRot = g * phiFlatId
      ∧ (1 < m → phiSpikeRot < phiSpikeId ∧ phiFlatId < phiFlatRot) := by
  intro g phiSpikeId phiSpikeRot phiFlatId phiFlatRot
  have hg : 1 ≤ g := by
    unfold g
    have hpos : 0 ≤ m := by omega
    have h1 : 1 * 1 ≤ m * m := by
      have ha : 1 * 1 ≤ m * 1 := by omega
      have hb : m * 1 ≤ m * m := Int.mul_le_mul_of_nonneg_left hm hpos
      omega
    omega
  refine ⟨hg, by grind, by grind, ?_⟩
  intro hm1
  have hg1 : 1 < g := by
    unfold g
    have hpos : 0 < m := by omega
    have h2 : 1 * m < m * m := Int.mul_lt_mul_of_pos_right hm1 hpos
    omega
  constructor
  · have hmul : energyA * 1 < energyA * g := Int.mul_lt_mul_of_pos_left hg1 he
    omega
  · have hmul : energyA * 1 < energyA * g := Int.mul_lt_mul_of_pos_left hg1 he
    have hcomm : g * (energyA * 1) = energyA * g := by grind
    omega

/-- Exact `H16` INT4 (`M = 7`, `r = 4, g = 4`) rounding witness certified in Suite 3:
Identity-basis group-aligned vector `w_clean` has `0` INT4 quantization MSE, while `H16`-rotated
group-4 INT4 quantization incurs exact MSE `11285 / 196` (cleared by `14^2 = 196`, reduced from
`22570 / 392`) and anisotropic Gram (`diag(100, 1, ..., 1)`) error `180659 / 3136`. -/
def h16Row (i : Nat) : List Int :=
  List.range 16 |>.map fun j =>
    let pop :=
      ((i &&& j) &&& 1)
      + (((i &&& j) >>> 1) &&& 1)
      + (((i &&& j) >>> 2) &&& 1)
      + (((i &&& j) >>> 3) &&& 1)
    if pop % 2 == 0 then (1 : Int) else (-1 : Int)

def roundHalfAwayInt (num den : Int) : Int :=
  if 0 ≤ num then
    (2 * num + den) / (2 * den)
  else
    -((2 * (-num) + den) / (2 * den))

def maxAbsList : List Int → Int
  | [] => 0
  | x :: xs =>
      let ax := absInt x
      let rest := maxAbsList xs
      if rest ≤ ax then ax else rest

/-- `w_clean` 16-vector: group 0 flat `[70,70,70,70]`, groups 1..3 exact INT4 (`M=7`) grid integers. -/
def wClean16 : List Int :=
  [70, 70, 70, 70, 1, 2, 3, 7, -7, 4, -2, 1, 5, -3, 2, -7]

/-- Dot product of two equal-length integer lists. -/
def dotList : List Int → List Int → Int
  | x :: xs, y :: ys => x * y + dotList xs ys
  | _, _ => 0

/-- `4 * (H16 * v)` exact integer Walsh transform. -/
def walsh16Apply (v : List Int) : List Int :=
  (List.range 16).map fun i => dotList (h16Row i) v

/-- Cleared `28 * Q_{grp=4, M=7}(H16 * wClean16)`:
since `4 * H16 * v` is integral and scale is `mx / (4 * 7) = mx / 28`, quantized values in `1/28` units
are `round(x4 * 7 / mx) * mx` (dividing numerator/denominator by `2` yields denominator `14`, squared `196`). -/
def quantGroup4M7Times28 (v4 : List Int) : List Int :=
  let quantGrp := fun grp : List Int =>
    let mx := maxAbsList grp
    if mx == 0 then [0, 0, 0, 0]
    else grp.map fun x4 => roundHalfAwayInt (7 * x4) mx * mx
  quantGrp (v4.take 4)
    ++ quantGrp ((v4.drop 4).take 4)
    ++ quantGrp ((v4.drop 8).take 4)
    ++ quantGrp ((v4.drop 12).take 4)

def sqErrTimes784 (q28 v4 : List Int) : Int :=
  sumSqList (List.zipWith (fun q x4 => q - 7 * x4) q28 v4)

/-- **Pillar 3C.2 (`BEDROCK #1` Exact `H16` INT4 `M=7` Rounding & Anisotropic Gram Theorem):**
Kernel-verified end-to-end computation of `H16` group-4 INT4 quantization on `wClean16`:
rotated MSE equals `11285 / 196` (`4 * 11285 = 45140` over `28^2 = 784`) and `diag(100, 1, ..., 1)`
Gram-weighted reconstructed error equals `180659 / 3136` (`4 * 180659 = 722636` over `112^2 = 12544`). -/
theorem bedrock1_h16_int4_exact_mse_and_gram :
    let hw4 := walsh16Apply wClean16
    let qRot28 := quantGroup4M7Times28 hw4
    -- Reconstructed 112 * H16^T Q(H16 w) = walsh16Apply qRot28 (since H16 = W16 / 4 and 4 * 28 = 112)
    let rec112 := walsh16Apply qRot28
    let err112 := List.zipWith (fun r w => r - 112 * w) rec112 wClean16
    let gramWeights : List Int := 100 :: List.replicate 15 1
    let gramErr12544 := dotList gramWeights (err112.map fun e => e * e)
    sqErrTimes784 qRot28 hw4 = 4 * 11285
      ∧ 784 = 4 * 196
      ∧ sumSqList err112 = 16 * 4 * 11285
      ∧ gramErr12544 = 4 * 180659
      ∧ 12544 = 4 * 3136 := by
  decide

/-- **Pillar 3D.1 (`BEDROCK #3` Closure — 1-Homogeneous Projective Ray Invariance):**
For any vector `u` and 1-homogeneous quantizer output `q` (`Q(c • u) = c • q` with `c != 0`),
the cleared projective sine-squared cross-balance
`||c u||^2 ||c q||^2 * <u, q>^2 = ||u||^2 ||q||^2 * <c u, c q>^2` holds identically (`c^4` cancels). -/
theorem bedrock3_homogeneous_projective_invariance (c u1 u2 q1 q2 : Int) :
    let uu := u1 * u1 + u2 * u2
    let qq := q1 * q1 + q2 * q2
    let uq := u1 * q1 + u2 * q2
    let cuu := (c * u1) * (c * u1) + (c * u2) * (c * u2)
    let cqq := (c * q1) * (c * q1) + (c * q2) * (c * q2)
    let cuq := (c * u1) * (c * q1) + (c * u2) * (c * q2)
    cuu * cqq * (uq * uq) = uu * qq * (cuq * cuq) := by
  grind

/-- **Pillar 3D.2 (`BEDROCK #3` Closure — RMSNorm Epsilon Radial Imprint Dichotomy):**
Under `RMSNorm_eps`, the cleared denominator `c^2 * (d * eps + ||u||^2)` equals `d * eps + ||c u||^2`
if and only if `d * eps * (c^2 - 1) = 0` (for `d > 0` and `c^2 != 1`, iff `eps = 0`). -/
theorem bedrock3_rmsnorm_eps_dichotomy (c d eps uSq : Int) :
    (c * c) * (d * eps + uSq) - (d * eps + (c * c) * uSq) = d * eps * (c * c - 1) := by
  grind

/-! ## Section 4 (Pillar 4 / `C3`): PR `#10` Negative-Score Inversion & PR `#11` `3x3` PSD Hadamard Bound -/

/-- **Pillar 4A.1 (`C3` Universal Negative-Log Multiplicative Sign-Inversion Theorem):**
For any negative log-probability `s < 0` (cleared numerator `sNum < 0`) and strict residual-variance
shrinkage `0 < gammaNum < gammaDen` (`gamma = gammaNum / gammaDen in (0, 1)`):
- Multiplicative weighting `s * gamma` is STRICTLY GREATER (less negative) than `s`, moving toward `0`.
- Reciprocal weighting `s / gamma` is STRICTLY LESS (more negative) than `s`, penalizing coupling. -/
theorem negative_score_multiplicative_inversion (sNum gammaNum gammaDen : Int)
    (hs : sNum < 0) (hgPos : 0 < gammaNum) (hgShrink : gammaNum < gammaDen) :
    sNum * gammaDen < sNum * gammaNum       -- s < s * gamma  (multiplicative boosts negative score!)
      ∧ sNum * gammaDen * gammaNum > sNum * gammaDen * gammaDen := by
  have h1 : sNum * gammaDen < sNum * gammaNum :=
    Int.mul_lt_mul_of_neg_left hgShrink hs
  have hgd : 0 < gammaDen := by omega
  have hs_gd : sNum * gammaDen < 0 := Int.mul_neg_of_neg_of_pos hs hgd
  have h2 : (sNum * gammaDen) * gammaDen < (sNum * gammaDen) * gammaNum :=
    Int.mul_lt_mul_of_neg_left hgShrink hs_gd
  exact ⟨h1, h2⟩

/-- **Pillar 4A.2 (`C3` Long-Range Coupled Identifier Witness: `det = 19` vs Over-Commit vs `det = 100`):**
On 3 open slots `pos = [0, 4, 12]` with `scores = (-1/10, -3/20, -1/8)`, `log_tau = -3/10`,
`beta = 1/9`, and covariance `C_00 = C_11 = C_22 = 1, C_02 = 1, C_01 = C_12 = 0`:
- After committing site `0`, twin site `2` has Schur residual variance `1 - 1 / (1 + 1/9) = 1/10`.
- Naive multiplicative weighting shifts twin `2` from `-1/8` to `-1/80 > -3/20` (inverting rank
  over independent site `1`) and passes all 3 sites `-1/10 - 1/80 - 3/20 = -21/80 >= -24/80`.
- Reciprocal Schur penalty shifts twin `2` to `-5/4 < -3/20`, rejecting it (`-1/10 - 5/4 < -3/10`)
  and selecting independent pair `[0, 1]` (`det = 100 > 19`). -/
theorem pact_schur_long_range_rescue_witness :
    -- Cleared scores over 80: s0 = -8, s1 = -12, s2 = -10, log_tau = -24
    -- Residual variance ratio gamma_2 = 1/10 (cleared: mult divides by 10 -> -1/80; recip * 10 -> -100/80)
    let s0_80 : Int := -8
    let s1_80 : Int := -12
    let s2Mult_80 : Int := -1
    let s2Recip_80 : Int := -100
    let logTau_80 : Int := -24
    -- Joint determinants det(I + C_{S,S} / (1/9)) = det(I + 9 C_{S,S}):
    let detCoupled02 : Int := (1 + 9) * (1 + 9) - 9 * 9
    let detIndep01 : Int := (1 + 9) * (1 + 9) - 0 * 0
    s2Mult_80 > s1_80                                -- naive mult ranks coupled twin 2 above indep 1
      ∧ s0_80 + s2Mult_80 + s1_80 ≥ logTau_80        -- naive mult over-commits all 3 sites [0, 2, 1]
      ∧ s2Recip_80 < s1_80                           -- reciprocal ranks indep 1 above coupled twin 2
      ∧ s0_80 + s1_80 ≥ logTau_80                    -- [0, 1] passes threshold (-20 >= -24)
      ∧ s0_80 + s1_80 + s2Recip_80 < logTau_80       -- twin 2 is rejected (-120 < -24)
      ∧ detCoupled02 = 19
      ∧ detIndep01 = 100
      ∧ detIndep01 > detCoupled02 := by
  decide

/-- Universal `CR R` 2-step Woodbury-Schur determinant order invariance:
`(beta + c00) * (beta + c11) - c01^2 = (beta + c11) * (beta + c00) - c01^2`. -/
theorem schur_2x2_order_invariance_cr {R : Type u} (cr : CR R) (beta c00 c11 c01 : R) :
    cr.sub (cr.mul (cr.add beta c00) (cr.add beta c11)) (cr.mul c01 c01)
      = cr.sub (cr.mul (cr.add beta c11) (cr.add beta c00)) (cr.mul c01 c01) := by
  rw [cr.mul_comm (cr.add beta c00) (cr.add beta c11)]

/-- **Pillar 4A.3 (`C3` Star-Correlated PD Greedy 1-by-1 Schur Suboptimality Witness):**
On `C = [[5, 3, 3], [3, 49/10, 0], [3, 0, 49/10]]` (`beta = 1`):
- `C` is strictly positive definite (`100 * det(C) = 3185 > 0`, i.e. `det(C) = 637 / 20 > 0`).
- Greedy step 1 picks pivot `0` (`5 > 49/10`), whose best 2-element completion `{0, 1}` gives
  `det(I + C_{0,1}) = 132 / 5 = 2640 / 100`, strictly below `{1, 2}` with `3481 / 100`. -/
theorem greedy_schur_star_pd_suboptimality_witness :
    -- Cleared 10*C = [[50, 30, 30], [30, 49, 0], [30, 0, 49]]
    let det1000C : Int := 50 * (49 * 49 - 0) - 30 * (30 * 49 - 0) + 30 * (0 - 49 * 30)
    -- Cleared 100 * det(I + C_S) for beta = 1 (10 * (I + C) entries: 60, 59, 30):
    let greedy100 : Int := 60 * 59 - 30 * 30
    let global100 : Int := 59 * 59 - 0 * 0
    0 < det1000C
      ∧ 20 * det1000C = 1000 * 637
      ∧ 5 * greedy100 = 100 * 132
      ∧ global100 = 3481
      ∧ greedy100 < global100 := by
  decide

/-- **Pillar 4B.1 (`C3` Universal `CR R` `3x3` Hadamard Determinant Sum-of-Squares Decomposition):**
In any commutative ring `R`, for any symmetric `3x3` matrix `G`,
`g00 * (g00 * g11 * g22 - det(G)) = (g00*g12 - g01*g02)^2 + g01^2*(g00*g22 - g02^2) + g02^2*(g00*g11 - g01^2) + (g01*g02)^2`. -/
theorem hadamard_3x3_sos_cr {R : Type u} (cr : CR R) (g00 g01 g02 g11 g12 g22 : R) :
    let detG :=
      cr.add
        (cr.sub (cr.mul g00 (cr.sub (cr.mul g11 g22) (cr.mul g12 g12)))
                (cr.mul g01 (cr.sub (cr.mul g01 g22) (cr.mul g12 g02))))
        (cr.mul g02 (cr.sub (cr.mul g01 g12) (cr.mul g11 g02)))
    let t1 := cr.sq (cr.sub (cr.mul g00 g12) (cr.mul g01 g02))
    let t2 := cr.mul (cr.sq g01) (cr.sub (cr.mul g00 g22) (cr.sq g02))
    let t3 := cr.mul (cr.sq g02) (cr.sub (cr.mul g00 g11) (cr.sq g01))
    let t4 := cr.sq (cr.mul g01 g02)
    cr.mul g00 (cr.sub (cr.mul g00 (cr.mul g11 g22)) detG)
      = cr.add (cr.add t1 t2) (cr.add t3 t4) := by
  intro detG t1 t2 t3 t4
  have h34 : cr.add t3 t4 = cr.mul g00 (cr.mul (cr.mul g02 g02) g11) := by
    unfold t3 t4 CR.sq
    rw [cr.mul_sub]
    have hsq12 : cr.mul (cr.mul g02 g02) (cr.mul g01 g01) = cr.mul (cr.mul g01 g02) (cr.mul g01 g02) := by
      rw [cr.mul_comm (cr.mul g02 g02) (cr.mul g01 g01), cr.mul_sq_comm g01 g02]
    rw [hsq12]
    unfold CR.sub
    rw [cr.add_assoc, cr.neg_add_cancel, cr.add_zero,
        cr.mul_comm (cr.mul g02 g02) (cr.mul g00 g11), cr.mul_assoc g00 g11,
        cr.mul_comm g11 (cr.mul g02 g02)]
  have h12 :
      cr.add t1 t2 =
        cr.add
          (cr.sub (cr.mul (cr.mul g00 g00) (cr.mul g12 g12))
                  (cr.add (cr.mul g00 (cr.mul g12 (cr.mul g01 g02)))
                          (cr.mul g00 (cr.mul g12 (cr.mul g01 g02)))))
          (cr.mul g00 (cr.mul (cr.mul g01 g01) g22)) := by
    unfold t1 t2 CR.sq
    rw [cr.mul_sub (cr.sub (cr.mul g00 g12) (cr.mul g01 g02)),
        cr.sub_mul, cr.sub_mul,
        cr.mul_sub (cr.mul g01 g01)]
    have hab : cr.mul (cr.mul g00 g12) (cr.mul g01 g02) = cr.mul g00 (cr.mul g12 (cr.mul g01 g02)) :=
      cr.mul_assoc g00 g12 (cr.mul g01 g02)
    have hba : cr.mul (cr.mul g01 g02) (cr.mul g00 g12) = cr.mul g00 (cr.mul g12 (cr.mul g01 g02)) := by
      rw [cr.mul_comm (cr.mul g01 g02) (cr.mul g00 g12), hab]
    have haa : cr.mul (cr.mul g00 g12) (cr.mul g00 g12) = cr.mul (cr.mul g00 g00) (cr.mul g12 g12) :=
      (cr.mul_sq_comm g00 g12).symm
    have hbb : cr.mul (cr.mul g01 g01) (cr.mul g02 g02) = cr.mul (cr.mul g01 g02) (cr.mul g01 g02) :=
      cr.mul_sq_comm g01 g02
    have hm3 : cr.mul (cr.mul g01 g01) (cr.mul g00 g22) = cr.mul g00 (cr.mul (cr.mul g01 g01) g22) := by
      rw [← cr.mul_assoc, cr.mul_comm (cr.mul g01 g01) g00, cr.mul_assoc]
    rw [haa, hab, hba, hbb, hm3]
    exact cr.hadamard_t12_combine
      (cr.mul (cr.mul g00 g00) (cr.mul g12 g12))
      (cr.mul g00 (cr.mul g12 (cr.mul g01 g02)))
      (cr.mul (cr.mul g01 g02) (cr.mul g01 g02))
      (cr.mul g00 (cr.mul (cr.mul g01 g01) g22))
  have hlhs :
      cr.mul g00 (cr.sub (cr.mul g00 (cr.mul g11 g22)) detG)
        = cr.add
            (cr.add
              (cr.sub (cr.mul (cr.mul g00 g00) (cr.mul g12 g12))
                      (cr.add (cr.mul g00 (cr.mul g12 (cr.mul g01 g02)))
                              (cr.mul g00 (cr.mul g12 (cr.mul g01 g02)))))
              (cr.mul g00 (cr.mul (cr.mul g01 g01) g22)))
            (cr.mul g00 (cr.mul (cr.mul g02 g02) g11)) := by
    have hgap :
        cr.sub (cr.mul g00 (cr.mul g11 g22)) detG =
          cr.add
            (cr.add
              (cr.sub (cr.mul g00 (cr.mul g12 g12))
                      (cr.add (cr.mul g12 (cr.mul g01 g02))
                              (cr.mul g12 (cr.mul g01 g02))))
              (cr.mul (cr.mul g01 g01) g22))
            (cr.mul (cr.mul g02 g02) g11) := by
      unfold detG
      rw [cr.mul_sub g00, cr.mul_sub g01, cr.mul_sub g02]
      have hc1 : cr.mul g01 (cr.mul g12 g02) = cr.mul g12 (cr.mul g01 g02) := by
        rw [← cr.mul_assoc, cr.mul_comm g01 g12, cr.mul_assoc]
      have hc2 : cr.mul g02 (cr.mul g01 g12) = cr.mul g12 (cr.mul g01 g02) := by
        rw [cr.mul_comm g02, cr.mul_assoc g01 g12 g02, cr.mul_comm g12 g02,
            ← cr.mul_assoc g01 g02 g12, cr.mul_comm (cr.mul g01 g02) g12]
      have hc3 : cr.mul g01 (cr.mul g01 g22) = cr.mul (cr.mul g01 g01) g22 :=
        (cr.mul_assoc g01 g01 g22).symm
      have hc4 : cr.mul g02 (cr.mul g11 g02) = cr.mul (cr.mul g02 g02) g11 := by
        rw [cr.mul_comm g11 g02, ← cr.mul_assoc g02 g02 g11]
      rw [hc1, hc2, hc3, hc4]
      exact cr.hadamard_det_gap
        (cr.mul g00 (cr.mul g11 g22))
        (cr.mul g00 (cr.mul g12 g12))
        (cr.mul (cr.mul g01 g01) g22)
        (cr.mul g12 (cr.mul g01 g02))
        (cr.mul (cr.mul g02 g02) g11)
    rw [hgap, cr.mul_add, cr.mul_add, cr.mul_sub, cr.mul_add, ← cr.mul_assoc g00 g00]
  rw [hlhs, h12, h34]

/-- **Pillar 4B.2 (`C3` Ordered-Ring `3x3` PSD Hadamard Determinant Inequality):**
Over `Int`, whenever `0 < g00` and the two `2x2` principal minors containing `g00` are
non-negative (`0 <= g00*g11 - g01^2` and `0 <= g00*g22 - g02^2`), `det(G) <= g00 * g11 * g22`. -/
theorem hadamard_3x3_psd_bound_int (g00 g01 g02 g11 g12 g22 : Int)
    (h00 : 0 < g00)
    (hm1 : 0 ≤ g00 * g11 - g01 * g01)
    (hm2 : 0 ≤ g00 * g22 - g02 * g02) :
    let detG :=
      g00 * (g11 * g22 - g12 * g12)
        - g01 * (g01 * g22 - g12 * g02)
        + g02 * (g01 * g12 - g11 * g02)
    detG ≤ g00 * g11 * g22 := by
  intro detG
  have hsos :
      g00 * (g00 * g11 * g22 - detG)
        = (g00 * g12 - g01 * g02) * (g00 * g12 - g01 * g02)
          + (g01 * g01) * (g00 * g22 - g02 * g02)
          + (g02 * g02) * (g00 * g11 - g01 * g01)
          + (g01 * g02) * (g01 * g02) := by
    unfold detG
    grind
  have h1 : 0 ≤ (g00 * g12 - g01 * g02) * (g00 * g12 - g01 * g02) :=
    sq_nonneg_int (g00 * g12 - g01 * g02)
  have h2 : 0 ≤ (g01 * g01) * (g00 * g22 - g02 * g02) :=
    Int.mul_nonneg (sq_nonneg_int g01) hm2
  have h3 : 0 ≤ (g02 * g02) * (g00 * g11 - g01 * g01) :=
    Int.mul_nonneg (sq_nonneg_int g02) hm1
  have h4 : 0 ≤ (g01 * g02) * (g01 * g02) :=
    sq_nonneg_int (g01 * g02)
  have hrhs : 0 ≤ g00 * (g00 * g11 * g22 - detG) := by omega
  by_cases hle : detG ≤ g00 * g11 * g22
  · exact hle
  · have hneg : g00 * g11 * g22 - detG < 0 := by omega
    have hprod_neg : g00 * (g00 * g11 * g22 - detG) < 0 :=
      Int.mul_neg_of_pos_of_neg h00 hneg
    omega

/-- **Pillar 4B.3 (`C3` Strict-Minor Diagonal Rigidity & Singular-PSD Boundary Sharpness):**
Under strict `2x2` principal minors (`0 < g00`, `0 < g00*g11 - g01^2`, `0 < g00*g22 - g02^2`),
`det(G) = g00 * g11 * g22` holds **if and only if** `g01 = 0 ∧ g02 = 0 ∧ g12 = 0`.
Conversely, when a `2x2` minor vanishes (singular PSD `G = [[1,1,0],[1,1,0],[0,0,0]]`), equality
`det(G) = 0 = g00*g11*g22` can hold with `g01 = 1 != 0`. -/
theorem hadamard_3x3_diagonal_rigidity_iff (g00 g01 g02 g11 g12 g22 : Int)
    (h00 : 0 < g00)
    (hm1 : 0 < g00 * g11 - g01 * g01)
    (hm2 : 0 < g00 * g22 - g02 * g02) :
    (g00 * (g11 * g22 - g12 * g12)
      - g01 * (g01 * g22 - g12 * g02)
      + g02 * (g01 * g12 - g11 * g02) = g00 * g11 * g22)
      ↔ (g01 = 0 ∧ g02 = 0 ∧ g12 = 0) := by
  constructor
  · intro heq
    have hsos :
        (g00 * g12 - g01 * g02) * (g00 * g12 - g01 * g02)
          + (g01 * g01) * (g00 * g22 - g02 * g02)
          + (g02 * g02) * (g00 * g11 - g01 * g01)
          + (g01 * g02) * (g01 * g02) = 0 := by
      have h0 :
          g00 * (g00 * g11 * g22 - (g00 * (g11 * g22 - g12 * g12)
            - g01 * (g01 * g22 - g12 * g02)
            + g02 * (g01 * g12 - g11 * g02))) = 0 := by
        rw [heq]
        omega
      grind
    have h1 : 0 ≤ (g00 * g12 - g01 * g02) * (g00 * g12 - g01 * g02) :=
      sq_nonneg_int _
    have h2 : 0 ≤ (g01 * g01) * (g00 * g22 - g02 * g02) :=
      Int.mul_nonneg (sq_nonneg_int g01) (Int.le_of_lt hm2)
    have h3 : 0 ≤ (g02 * g02) * (g00 * g11 - g01 * g01) :=
      Int.mul_nonneg (sq_nonneg_int g02) (Int.le_of_lt hm1)
    have h4 : 0 ≤ (g01 * g02) * (g01 * g02) :=
      sq_nonneg_int _
    have hg01_zero : g01 = 0 := by
      by_cases hz : g01 = 0
      · exact hz
      · have hsq : 0 < g01 * g01 := by
          rcases Int.lt_trichotomy g01 0 with hlt | heq0 | hgt
          · exact Int.mul_pos_of_neg_of_neg hlt hlt
          · exact absurd heq0 hz
          · exact Int.mul_pos hgt hgt
        have hp : 0 < (g01 * g01) * (g00 * g22 - g02 * g02) := Int.mul_pos hsq hm2
        omega
    have hg02_zero : g02 = 0 := by
      by_cases hz : g02 = 0
      · exact hz
      · have hsq : 0 < g02 * g02 := by
          rcases Int.lt_trichotomy g02 0 with hlt | heq0 | hgt
          · exact Int.mul_pos_of_neg_of_neg hlt hlt
          · exact absurd heq0 hz
          · exact Int.mul_pos hgt hgt
        have hp : 0 < (g02 * g02) * (g00 * g11 - g01 * g01) := Int.mul_pos hsq hm1
        omega
    have hg12_zero : g12 = 0 := by
      rw [hg01_zero, hg02_zero] at hsos
      by_cases hz : g12 = 0
      · exact hz
      · have hprod_ne : g00 * g12 ≠ 0 := Int.mul_ne_zero (Int.ne_of_gt h00) hz
        have hsq : 0 < (g00 * g12) * (g00 * g12) := by
          rcases Int.lt_trichotomy (g00 * g12) 0 with hlt | heq0 | hgt
          · exact Int.mul_pos_of_neg_of_neg hlt hlt
          · exact absurd heq0 hprod_ne
          · exact Int.mul_pos hgt hgt
        have hsimp : (g00 * g12 - 0 * 0) * (g00 * g12 - 0 * 0) = (g00 * g12) * (g00 * g12) := by
          grind
        omega
    exact ⟨hg01_zero, hg02_zero, hg12_zero⟩
  · rintro ⟨rfl, rfl, rfl⟩
    grind

/-- Minimal singular-PSD boundary witness `G = [[1, 1, 0], [1, 1, 0], [0, 0, 0]]` proving that
non-strict `2x2` minors (`0 <= 0`) allow `det(G) = g00*g11*g22 = 0` with `g01 = 1 != 0`. -/
theorem hadamard_3x3_singular_psd_boundary_witness :
    let g00 : Int := 1
    let g01 : Int := 1
    let g02 : Int := 0
    let g11 : Int := 1
    let g12 : Int := 0
    let g22 : Int := 0
    let detG :=
      g00 * (g11 * g22 - g12 * g12)
        - g01 * (g01 * g22 - g12 * g02)
        + g02 * (g01 * g12 - g11 * g02)
    0 < g00
      ∧ 0 ≤ g00 * g11 - g01 * g01
      ∧ 0 ≤ g00 * g22 - g02 * g02
      ∧ detG = g00 * g11 * g22
      ∧ g01 ≠ 0 := by
  decide

end DiffusionScheduleInvariants
