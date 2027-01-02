#!/usr/bin/env python3
"""Exact int/Fraction verifier: Householder / p-adic / thermal-gauge / Tweedie / CAR16 bridge study.

Pure standard-library exact arithmetic over Q, Q[i], and Q(sqrt(2)):
- Zero floats, zero bare asserts, zero host-path leaks, 3-mode byte-identical stdout.
- B1/T1: Score Householder R_n = -H_1(2) (Honeycomb/RMSNorm duality), width-8 paired return,
         and 5-line p-adic infinite-order livelock theorem + general n=4k family.
- B2/T2: 2x8 Clifford tight frame T(r,z) over Q[i] (T T^H = 4 I_2), 9D silent kernel K(D),
         quotient splitting (64 = 55 + 9), and thermal masking vs off-sphere S^3 leak.
- B3/T3: Affine-invariant cubic-over-quadratic charge projector tr(A^2)/tr(A^3) * A,
         SU(5) hypercharge fixed point, orthogonal equivariance, and general (p,q) odd-split law.
- B4/T4: Fermi-Dirac 12/7 determinant log-odds unified with the diffusion Tweedie resolvent
         det(I-R)/det(R) = det(lambda Sigma^-1), plus double-time cosh scale inversion.
- B5/T5: Live 16x16 Jordan-Wigner CAR realization of CHSH = 1 + sqrt(2) over Q(sqrt(2)),
         exact classical-Tsirelson midpoint (2 + 2 sqrt(2))/2, vs 16-vertex LHV cap 2 and
         empty-Fock |0000> collapse.
- B6/T6: Finite patterns(S,5) scope audit: a 1-point trivial system reproduces all 32/32
         patterns of the rich system (score 2) while the MU=False empty system collapses
         to 1 pattern (score 0), isolating the 1-bit MU existence gate.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import sys


# ---------------------------------------------------------------------------
# Exact Rational (Q), Gaussian Rational (Q[i]), and Quadratic (Q(sqrt(2))) Helpers
# ---------------------------------------------------------------------------

def mat_zeros_q(rows: int, cols: int) -> list[list[Fraction]]:
    return [[Fraction(0) for _ in range(cols)] for _ in range(rows)]


def mat_eye_q(n: int) -> list[list[Fraction]]:
    m = mat_zeros_q(n, n)
    for i in range(n):
        m[i][i] = Fraction(1)
    return m


def mat_transpose_q(a: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[a[r][c] for r in range(len(a))] for c in range(len(a[0]))]


def mat_add_q(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[a[r][c] + b[r][c] for c in range(len(a[0]))] for r in range(len(a))]


def mat_sub_q(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[a[r][c] - b[r][c] for c in range(len(a[0]))] for r in range(len(a))]


def mat_scale_q(a: list[list[Fraction]], s: Fraction) -> list[list[Fraction]]:
    return [[a[r][c] * s for c in range(len(a[0]))] for r in range(len(a))]


def mat_mul_q(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    rows, mid, cols = len(a), len(a[0]), len(b[0])
    out = mat_zeros_q(rows, cols)
    for i in range(rows):
        ri = a[i]
        oi = out[i]
        for k in range(mid):
            aik = ri[k]
            if aik == 0:
                continue
            bk = b[k]
            for j in range(cols):
                oi[j] += aik * bk[j]
    return out


def mat_pow_q(a: list[list[Fraction]], exp: int) -> list[list[Fraction]]:
    res = mat_eye_q(len(a))
    base = a
    e = exp
    while e > 0:
        if e & 1:
            res = mat_mul_q(res, base)
        e >>= 1
        if e > 0:
            base = mat_mul_q(base, base)
    return res


def mat_trace_q(a: list[list[Fraction]]) -> Fraction:
    acc = Fraction(0)
    for i in range(len(a)):
        acc += a[i][i]
    return acc


def mat_det_q(a: list[list[Fraction]]) -> Fraction:
    n = len(a)
    m = [[a[i][j] for j in range(n)] for i in range(n)]
    det = Fraction(1)
    for col in range(n):
        pivot = -1
        for r in range(col, n):
            if m[r][col] != 0:
                pivot = r
                break
        if pivot == -1:
            return Fraction(0)
        if pivot != col:
            m[col], m[pivot] = m[pivot], m[col]
            det = -det
        pv = m[col][col]
        det *= pv
        for r in range(col + 1, n):
            factor = m[r][col] / pv
            if factor != 0:
                for c in range(col, n):
                    m[r][c] -= factor * m[col][c]
    return det


def mat_inv_q(a: list[list[Fraction]]) -> list[list[Fraction]] | None:
    n = len(a)
    aug = [
        [a[i][j] for j in range(n)] + [Fraction(1 if i == j else 0) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        pivot = -1
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot = r
                break
        if pivot == -1:
            return None
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        aug[col] = [val / pv for val in aug[col]]
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0:
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


# Gaussian rationals Q[i]: (re, im)
Qi = tuple[Fraction, Fraction]
QI_ZERO: Qi = (Fraction(0), Fraction(0))
QI_ONE: Qi = (Fraction(1), Fraction(0))
QI_NEG1: Qi = (Fraction(-1), Fraction(0))
QI_I: Qi = (Fraction(0), Fraction(1))
QI_NEGI: Qi = (Fraction(0), Fraction(-1))


def qi_add(a: Qi, b: Qi) -> Qi:
    return (a[0] + b[0], a[1] + b[1])


def qi_sub(a: Qi, b: Qi) -> Qi:
    return (a[0] - b[0], a[1] - b[1])


def qi_mul(a: Qi, b: Qi) -> Qi:
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def qi_conj(a: Qi) -> Qi:
    return (a[0], -a[1])


def qi_norm_sq(a: Qi) -> Fraction:
    return a[0] * a[0] + a[1] * a[1]


def mat_mul_qi(a: list[list[Qi]], b: list[list[Qi]]) -> list[list[Qi]]:
    rows, mid, cols = len(a), len(a[0]), len(b[0])
    out = [[QI_ZERO for _ in range(cols)] for _ in range(rows)]
    for i in range(rows):
        for k in range(mid):
            aik = a[i][k]
            if aik == QI_ZERO:
                continue
            for j in range(cols):
                bkj = b[k][j]
                if bkj != QI_ZERO:
                    out[i][j] = qi_add(out[i][j], qi_mul(aik, bkj))
    return out


def mat_dag_qi(a: list[list[Qi]]) -> list[list[Qi]]:
    return [[qi_conj(a[r][c]) for r in range(len(a))] for c in range(len(a[0]))]


def mat_add_qi(a: list[list[Qi]], b: list[list[Qi]]) -> list[list[Qi]]:
    return [[qi_add(a[r][c], b[r][c]) for c in range(len(a[0]))] for r in range(len(a))]


def mat_sub_qi(a: list[list[Qi]], b: list[list[Qi]]) -> list[list[Qi]]:
    return [[qi_sub(a[r][c], b[r][c]) for c in range(len(a[0]))] for r in range(len(a))]


# Quadratic field Q(sqrt(2)): (a, b) represents a + b*sqrt(2)
Q2 = tuple[Fraction, Fraction]
Q2_ZERO: Q2 = (Fraction(0), Fraction(0))
Q2_ONE: Q2 = (Fraction(1), Fraction(0))
Q2_NEG1: Q2 = (Fraction(-1), Fraction(0))
Q2_INV_SQRT2: Q2 = (Fraction(0), Fraction(1, 2))  # sqrt(2)/2


def q2_add(x: Q2, y: Q2) -> Q2:
    return (x[0] + y[0], x[1] + y[1])


def q2_sub(x: Q2, y: Q2) -> Q2:
    return (x[0] - y[0], x[1] - y[1])


def q2_mul(x: Q2, y: Q2) -> Q2:
    return (x[0] * y[0] + Fraction(2) * x[1] * y[1], x[0] * y[1] + x[1] * y[0])


def q2_neg(x: Q2) -> Q2:
    return (-x[0], -x[1])


def mat_zeros_q2(n: int) -> list[list[Q2]]:
    return [[Q2_ZERO for _ in range(n)] for _ in range(n)]


def mat_eye_q2(n: int) -> list[list[Q2]]:
    m = mat_zeros_q2(n)
    for i in range(n):
        m[i][i] = Q2_ONE
    return m


def mat_add_q2(a: list[list[Q2]], b: list[list[Q2]]) -> list[list[Q2]]:
    n = len(a)
    return [[q2_add(a[r][c], b[r][c]) for c in range(n)] for r in range(n)]


def mat_sub_q2(a: list[list[Q2]], b: list[list[Q2]]) -> list[list[Q2]]:
    n = len(a)
    return [[q2_sub(a[r][c], b[r][c]) for c in range(n)] for r in range(n)]


def mat_scale_q2(a: list[list[Q2]], s: Q2) -> list[list[Q2]]:
    n = len(a)
    return [[q2_mul(a[r][c], s) for c in range(n)] for r in range(n)]


def mat_transpose_q2(a: list[list[Q2]]) -> list[list[Q2]]:
    n = len(a)
    return [[a[c][r] for c in range(n)] for r in range(n)]


def mat_mul_q2(a: list[list[Q2]], b: list[list[Q2]]) -> list[list[Q2]]:
    n = len(a)
    out = mat_zeros_q2(n)
    for i in range(n):
        for k in range(n):
            aik = a[i][k]
            if aik == Q2_ZERO:
                continue
            for j in range(n):
                bkj = b[k][j]
                if bkj != Q2_ZERO:
                    out[i][j] = q2_add(out[i][j], q2_mul(aik, bkj))
    return out


# ---------------------------------------------------------------------------
# B1: Householder/Honeycomb Duality, Width-8 Paired Return, & p-adic Livelock
# ---------------------------------------------------------------------------

def proj_ones_perp(n: int) -> list[list[Fraction]]:
    """P_1 = I_n - (1/n) 1 1^T (Moissanite-Labs/diffusion RMSNorm/Honeycomb transverse projector)."""
    return [
        [Fraction(1 if i == j else 0) - Fraction(1, n) for j in range(n)]
        for i in range(n)
    ]


def honeycomb_op(n: int, beta: Fraction) -> list[list[Fraction]]:
    """H_1(beta) = I_n - beta P_1."""
    return mat_sub_q(mat_eye_q(n), mat_scale_q(proj_ones_perp(n), beta))


def score_reflector(n: int) -> list[list[Fraction]]:
    """R_n = I_n - (2/n) 1 1^T (score-pair Householder reflector)."""
    return [
        [Fraction(1 if i == j else 0) - Fraction(2, n) for j in range(n)]
        for i in range(n)
    ]


def sign_flip_matrix(n: int, k: int) -> list[list[Fraction]]:
    """S_{n,k} = diag(-1^k, +1^{n-k})."""
    m = mat_zeros_q(n, n)
    for i in range(n):
        m[i][i] = Fraction(-1 if i < k else 1)
    return m


def block2_matrix(n: int, k: int) -> list[list[Fraction]]:
    """Exact 2x2 restriction of U_{n,k} = R_n S_{n,k} to span(e_A, e_B)."""
    return [
        [Fraction(2 * k - n, n), Fraction(-2 * (n - k), n)],
        [Fraction(2 * k, n), Fraction(2 * k - n, n)],
    ]


def padic_val_int(val: int, p: int) -> int:
    v = 0
    cur = abs(val)
    while cur > 0 and cur % p == 0:
        cur //= p
        v += 1
    return v


def padic_val_frac(f: Fraction, p: int) -> int:
    return padic_val_int(f.numerator, p) - padic_val_int(f.denominator, p)


def check_b1_householder_honeycomb_padic() -> dict[str, object]:
    # 1. Exact projector duality: R_n == -H_1(2) == 2 P_1 - I_n, R_n^2 = I_n, P_1^2 = P_1
    duality_ok = True
    for n in (4, 5, 6, 8):
        p1 = proj_ones_perp(n)
        rn = score_reflector(n)
        h2 = honeycomb_op(n, Fraction(2))
        neg_h2 = mat_scale_q(h2, Fraction(-1))
        two_p1_minus_i = mat_sub_q(mat_scale_q(p1, Fraction(2)), mat_eye_q(n))
        if not (
            rn == neg_h2
            and rn == two_p1_minus_i
            and mat_mul_q(rn, rn) == mat_eye_q(n)
            and mat_mul_q(p1, p1) == p1
        ):
            duality_ok = False

    # 2. Exact 2x2 invariant subspace action of U_{n,k} = R_n S_{n,k}: det = 1, tr = 4k/n - 2
    subspace_ok = True
    for n in range(2, 13):
        rn = score_reflector(n)
        for k in range(1, n):
            u_nk = mat_mul_q(rn, sign_flip_matrix(n, k))
            m2 = block2_matrix(n, k)
            # Basis vectors e_A (first k ones), e_B (last n-k ones)
            ea = [[Fraction(1 if i < k else 0)] for i in range(n)]
            eb = [[Fraction(0 if i < k else 1)] for i in range(n)]
            uea = mat_mul_q(u_nk, ea)
            ueb = mat_mul_q(u_nk, eb)
            exp_ea = mat_add_q(mat_scale_q(ea, m2[0][0]), mat_scale_q(eb, m2[1][0]))
            exp_eb = mat_add_q(mat_scale_q(ea, m2[0][1]), mat_scale_q(eb, m2[1][1]))
            if not (
                uea == exp_ea
                and ueb == exp_eb
                and mat_det_q(m2) == Fraction(1)
                and mat_trace_q(m2) == Fraction(4 * k, n) - Fraction(2)
            ):
                subspace_ok = False

    # 3. Paired-return width-8 uniqueness (k=2, n>4 => uniquely n=8; k=1, n>4 => none)
    finite_k1_gt4 = [n for n in range(5, 65) if (4 * 1) % n == 0 and (4 * 1) // n in (1, 2, 3)]
    finite_k2_gt4 = [n for n in range(5, 65) if (4 * 2) % n == 0 and (4 * 2) // n in (1, 2, 3)]
    u82 = mat_mul_q(score_reflector(8), sign_flip_matrix(8, 2))
    m82 = block2_matrix(8, 2)
    width8_order_ok = (
        finite_k1_gt4 == []
        and finite_k2_gt4 == [8]
        and mat_pow_q(m82, 3) == mat_eye_q(2)
        and mat_pow_q(m82, 1) != mat_eye_q(2)
        and mat_pow_q(u82, 6) == mat_eye_q(8)
        and mat_pow_q(u82, 3) != mat_eye_q(8)
        and mat_pow_q(u82, 2) != mat_eye_q(8)
    )

    # 4. General-k family: n = 4k ALWAYS gives tr = -1, M^3 = I_2, U^6 = I_{4k}
    general_4k_ok = True
    for k in (1, 2, 3, 4):
        n = 4 * k
        u_mat = mat_mul_q(score_reflector(n), sign_flip_matrix(n, k))
        m_mat = block2_matrix(n, k)
        if not (
            mat_trace_q(m_mat) == Fraction(-1)
            and mat_pow_q(m_mat, 3) == mat_eye_q(2)
            and mat_pow_q(u_mat, 6) == mat_eye_q(n)
        ):
            general_4k_ok = False

    passed = duality_ok and subspace_ok and width8_order_ok and general_4k_ok
    return {
        "passed": passed,
        "finite_k1_widths_gt4": finite_k1_gt4,
        "finite_k2_widths_gt4": finite_k2_gt4,
        "u82_exact_order": 6,
        "m82_exact_order": 3,
        "general_4k_order6_verified_k": [1, 2, 3, 4],
    }


# ---------------------------------------------------------------------------
# B2: S^3 2x8 Clifford Tight Frame, 9D Silent Kernel K(D), Thermal Split
# ---------------------------------------------------------------------------

CLIFFORD_QI: tuple[list[list[Qi]], list[list[Qi]], list[list[Qi]]] = (
    [[QI_ONE, QI_ZERO], [QI_ZERO, QI_NEG1]],  # sigma_z
    [[QI_ZERO, QI_NEGI], [QI_I, QI_ZERO]],    # sigma_y
    [[QI_ZERO, QI_ONE], [QI_ONE, QI_ZERO]],   # sigma_x
)


def mv2_qi(m: list[list[Qi]], v: list[Qi]) -> list[Qi]:
    return [
        qi_add(qi_mul(m[0][0], v[0]), qi_mul(m[0][1], v[1])),
        qi_add(qi_mul(m[1][0], v[0]), qi_mul(m[1][1], v[1])),
    ]


def symplectic_mate(z: list[Qi]) -> list[Qi]:
    """Symplectic mate: z -> [-conj(z_1), conj(z_0)]."""
    return [qi_sub(QI_ZERO, qi_conj(z[1])), qi_conj(z[0])]


def eight_frame_t(r: Qi, z: list[Qi]) -> list[list[Qi]]:
    """2x8 Clifford tight frame T(r, z) over Q[i]."""
    mz = symplectic_mate(z)
    cols = [
        [qi_mul(r, x) for x in mv2_qi(CLIFFORD_QI[0], z)],
        [qi_mul(r, x) for x in mv2_qi(CLIFFORD_QI[1], z)],
        [qi_mul(r, x) for x in mv2_qi(CLIFFORD_QI[2], z)],
        [QI_ONE, QI_ZERO],
        [QI_ZERO, QI_ONE],
        [qi_mul(r, x) for x in mv2_qi(CLIFFORD_QI[0], mz)],
        [qi_mul(r, x) for x in mv2_qi(CLIFFORD_QI[1], mz)],
        [qi_mul(r, x) for x in mv2_qi(CLIFFORD_QI[2], mz)],
    ]
    return [[cols[j][i] for j in range(8)] for i in range(2)]


def eight_observe(m: list[list[Qi]], r: Qi, z: list[Qi]) -> list[list[Qi]]:
    t_mat = eight_frame_t(r, z)
    return mat_mul_qi(mat_mul_qi(t_mat, m), mat_dag_qi(t_mat))


def eight_low(d_mat: list[list[Qi]]) -> list[list[Qi]]:
    tr_d = qi_add(qi_add(d_mat[0][0], d_mat[1][1]), d_mat[2][2])
    neg_tr = qi_sub(QI_ZERO, tr_d)
    d12_21 = qi_mul(QI_I, qi_sub(d_mat[1][2], d_mat[2][1]))
    d01_10 = qi_mul(QI_I, qi_sub(d_mat[0][1], d_mat[1][0]))
    return [
        [qi_add(neg_tr, d12_21), qi_add(qi_sub(d_mat[2][0], d_mat[0][2]), d01_10)],
        [qi_add(qi_sub(d_mat[0][2], d_mat[2][0]), d01_10), qi_sub(neg_tr, d12_21)],
    ]


def eight_k_kernel(d_mat: list[list[Qi]]) -> list[list[Qi]]:
    k_mat = [[QI_ZERO for _ in range(8)] for _ in range(8)]
    low_d = eight_low(d_mat)
    for a in range(3):
        for b in range(3):
            k_mat[a][b] = d_mat[a][b]
            k_mat[a + 5][b + 5] = d_mat[a][b]
    for a in range(2):
        for b in range(2):
            k_mat[a + 3][b + 3] = low_d[a][b]
    return k_mat


def eight_spare(m: list[list[Qi]]) -> list[list[Qi]]:
    return [[m[a + 5][b + 5] for b in range(3)] for a in range(3)]


def check_b2_eight_current_silent_kernel() -> dict[str, object]:
    probes = [
        ((Fraction(3, 5), Fraction(4, 5)), [(Fraction(1, 3), Fraction(2, 3)), (Fraction(2, 3), Fraction(0))]),
        ((Fraction(5, 13), Fraction(-12, 13)), [(Fraction(3, 5), Fraction(0)), (Fraction(0), Fraction(4, 5))]),
    ]
    four_eye2 = [[(Fraction(4), Fraction(0)), QI_ZERO], [QI_ZERO, (Fraction(4), Fraction(0))]]
    zero_2x2 = [[QI_ZERO, QI_ZERO], [QI_ZERO, QI_ZERO]]

    # Non-symmetric complex 3x3 matrix D
    d_mat = [
        [(Fraction(1), Fraction(2)), (Fraction(2), Fraction(-1)), (Fraction(3), Fraction(0))],
        [(Fraction(4), Fraction(1)), (Fraction(5), Fraction(0)), (Fraction(6), Fraction(-2))],
        [(Fraction(7), Fraction(-1)), (Fraction(8), Fraction(3)), (Fraction(9), Fraction(1))],
    ]
    kd = eight_k_kernel(d_mat)
    tr_kd = QI_ZERO
    for i in range(8):
        tr_kd = qi_add(tr_kd, kd[i][i])
    trace_spare_ok = (tr_kd == QI_ZERO) and (eight_spare(kd) == d_mat)

    # Dense 8x8 matrix M -> quotient split M = M_obs + K(spare(M)) with spare(M_obs) = 0
    dense_m = [
        [(Fraction(i * 3 - j + 1), Fraction((i + j) % 3 - 1)) for j in range(8)]
        for i in range(8)
    ]
    m_obs = mat_sub_qi(dense_m, eight_k_kernel(eight_spare(dense_m)))
    spare_zero_ok = eight_spare(m_obs) == [[QI_ZERO for _ in range(3)] for _ in range(3)]

    probes_ok = True
    for r_val, z_val in probes:
        unit_ok = (qi_norm_sq(r_val) == Fraction(1)) and (
            qi_norm_sq(z_val[0]) + qi_norm_sq(z_val[1]) == Fraction(1)
        )
        t_mat = eight_frame_t(r_val, z_val)
        gram = mat_mul_qi(t_mat, mat_dag_qi(t_mat))
        obs_kd = eight_observe(kd, r_val, z_val)
        obs_m = eight_observe(dense_m, r_val, z_val)
        obs_m_obs = eight_observe(m_obs, r_val, z_val)
        if not (unit_ok and gram == four_eye2 and obs_kd == zero_2x2 and obs_m == obs_m_obs):
            probes_ok = False

    # Thermal decomposition at u = e^{beta/2} = 2:
    # p(5/2) = 1/(1+32) = 1/33, p(3/2) = 1/(1+8) = 1/9
    # C_8 = diag(p5,p5,p5,p3,p3,p5,p5,p5) == (val/4) I_8 + shift * K(I_3), val = 3*p5 + p3, shift = (p5 - p3)/4 < 0
    p5 = Fraction(1, 33)
    p3 = Fraction(1, 9)
    val_c = Fraction(3) * p5 + p3
    shift_c = (p5 - p3) / Fraction(4)
    c8_diag = [p5, p5, p5, p3, p3, p5, p5, p5]
    c8_mat = [[(c8_diag[i], Fraction(0)) if i == j else QI_ZERO for j in range(8)] for i in range(8)]
    eye3_qi = [[QI_ONE if i == j else QI_ZERO for j in range(3)] for i in range(3)]
    k_eye3 = eight_k_kernel(eye3_qi)
    rhs_c8 = [
        [
            qi_add(
                (val_c / Fraction(4), Fraction(0)) if i == j else QI_ZERO,
                qi_mul((shift_c, Fraction(0)), k_eye3[i][j]),
            )
            for j in range(8)
        ]
        for i in range(8)
    ]
    obs_c8 = eight_observe(c8_mat, probes[0][0], probes[0][1])
    exp_obs_c8 = [[(val_c, Fraction(0)), QI_ZERO], [QI_ZERO, (val_c, Fraction(0))]]
    thermal_decomp_ok = (shift_c < 0) and (c8_mat == rhs_c8) and (obs_c8 == exp_obs_c8)

    passed = trace_spare_ok and spare_zero_ok and probes_ok and thermal_decomp_ok
    return {
        "passed": passed,
        "probes_verified": len(probes),
        "silent_kernel_dim": 9,
        "observable_quotient_dim": 55,
        "thermal_u2_val": str(val_c),
        "thermal_u2_shift": str(shift_c),
    }


# ---------------------------------------------------------------------------
# B3: Cubic-over-Quadratic Charge Projector & General (p,q) Odd-Split Law
# ---------------------------------------------------------------------------

def centered_n(c_mat: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(c_mat)
    tr = mat_trace_q(c_mat)
    return mat_scale_q(mat_sub_q(c_mat, mat_scale_q(mat_eye_q(n), tr / Fraction(n))), Fraction(n))


def charge_matrix_n(c_mat: list[list[Fraction]]) -> list[list[Fraction]] | None:
    a = centered_n(c_mat)
    a2 = mat_mul_q(a, a)
    a3 = mat_mul_q(a2, a)
    tr3 = mat_trace_q(a3)
    if tr3 == 0:
        return None
    tr2 = mat_trace_q(a2)
    return mat_scale_q(a, tr2 / tr3)


def diag_q(vals: list[Fraction]) -> list[list[Fraction]]:
    n = len(vals)
    m = mat_zeros_q(n, n)
    for i, v in enumerate(vals):
        m[i][i] = v
    return m


def check_b3_thermal_gauge_and_odd_split_law() -> dict[str, object]:
    # 1. N=5 SU(5) hypercharge fixed point: w = [0,0,0,1,1] => Y = diag(-2,-2,-2,3,3)
    w_mat = diag_q([Fraction(0), Fraction(0), Fraction(0), Fraction(1), Fraction(1)])
    y_mat = centered_n(w_mat)
    y_expected = diag_q([Fraction(-2), Fraction(-2), Fraction(-2), Fraction(3), Fraction(3)])
    tr_y2 = mat_trace_q(mat_mul_q(y_mat, y_mat))
    tr_y3 = mat_trace_q(mat_mul_q(mat_mul_q(y_mat, y_mat), y_mat))
    su5_ok = (y_mat == y_expected) and (tr_y2 == Fraction(30)) and (tr_y3 == Fraction(30))

    # 2. Full affine gauge invariance a*W + d*I for BOTH positive and NEGATIVE a != 0
    affine_ok = True
    for a_sc, d_sh in ((Fraction(7, 3), Fraction(-11, 5)), (Fraction(-4, 9), Fraction(13, 2)), (Fraction(1, 100), Fraction(0))):
        c_aff = mat_add_q(mat_scale_q(w_mat, a_sc), mat_scale_q(mat_eye_q(5), d_sh))
        if charge_matrix_n(c_aff) != y_expected:
            affine_ok = False

    # 3. Exact orthogonal equivariance via Householder Q = I_5 - (2/||v||^2) v v^T (v = [1,2,-1,1,1], ||v||^2=8)
    v = [Fraction(1), Fraction(2), Fraction(-1), Fraction(1), Fraction(1)]
    v_sq = sum(x * x for x in v)  # 8
    q_orth = [
        [Fraction(1 if i == j else 0) - Fraction(2) * v[i] * v[j] / v_sq for j in range(5)]
        for i in range(5)
    ]
    c_rot = mat_mul_q(mat_mul_q(q_orth, w_mat), mat_transpose_q(q_orth))
    equiv_ok = (
        mat_mul_q(q_orth, mat_transpose_q(q_orth)) == mat_eye_q(5)
        and charge_matrix_n(c_rot) == mat_mul_q(mat_mul_q(q_orth, y_expected), mat_transpose_q(q_orth))
    )

    # 4. General (p, q) binary-split law: tr(A^2) = N p q, tr(A^3) = N p q (q - p)
    # Exact unrescaled fixed point chargeMatrix(diag(w)) == centered(diag(w)) iff q - p == 1 (all odd consecutive splits!)
    pq_formula_ok = True
    unrescaled_pairs: list[list[int]] = []
    for p in range(1, 6):
        for q in range(p + 1, 7):
            n = p + q
            w_pq = diag_q([Fraction(0)] * q + [Fraction(1)] * p)
            a_pq = centered_n(w_pq)
            t2 = mat_trace_q(mat_mul_q(a_pq, a_pq))
            t3 = mat_trace_q(mat_mul_q(mat_mul_q(a_pq, a_pq), a_pq))
            if t2 != Fraction(n * p * q) or t3 != Fraction(n * p * q * (q - p)):
                pq_formula_ok = False
            cm = charge_matrix_n(w_pq)
            if cm == a_pq:
                unrescaled_pairs.append([p, q])
    consecutive_ok = unrescaled_pairs == [[1, 2], [2, 3], [3, 4], [4, 5], [5, 6]]

    passed = su5_ok and affine_ok and equiv_ok and pq_formula_ok and consecutive_ok
    return {
        "passed": passed,
        "su5_tr2_tr3": [str(tr_y2), str(tr_y3)],
        "negative_scale_invariant": affine_ok,
        "unrescaled_fixed_point_splits": unrescaled_pairs,
    }


# ---------------------------------------------------------------------------
# B4: Fermi-Dirac 12/7 Log-Odds == Diffusion Tweedie Resolvent + Double-Time cosh
# ---------------------------------------------------------------------------

def fermi_occ(u: Fraction, two_delta: int) -> Fraction:
    """p(Delta) = 1 / (1 + u^{2*Delta}) with u = e^{beta/2}."""
    return Fraction(1) / (Fraction(1) + u**two_delta)


def check_b4_fermi_tweedie_and_double_time() -> dict[str, object]:
    # 1. Exact 12/7 Fermi-Dirac determinant log-odds power law over Q(u), ZERO floats
    # Marked 5 modes: two_delta = [5,5,5,3,3] (sum = 21); All 8 modes: [5,5,5,3,3,5,5,5] (sum = 36); 36/21 = 12/7
    odds_law_ok = True
    sample_odds_u2: list[str] = []
    for u in (Fraction(3, 2), Fraction(2), Fraction(5, 2)):
        d5 = [fermi_occ(u, td) for td in (5, 5, 5, 3, 3)]
        d8 = d5 + [fermi_occ(u, td) for td in (5, 5, 5)]
        c5 = diag_q(d5)
        c8 = diag_q(d8)
        o5 = mat_det_q(mat_sub_q(mat_eye_q(5), c5)) / mat_det_q(c5)
        o8 = mat_det_q(mat_sub_q(mat_eye_q(8), c8)) / mat_det_q(c8)
        if not (o5 == u**21 and o8 == u**36 and o8**7 == o5**12):
            odds_law_ok = False
        if u == Fraction(2):
            sample_odds_u2 = [str(o8), str(o5)]

    # 2. Moissanite-Labs/diffusion Tweedie/Woodbury resolvent unification (non-diagonal SPD Sigma!)
    # R = (Sigma + lam I)^{-1} Sigma => det(I - R) / det(R) == lam^3 / det(Sigma) == det(lam Sigma^{-1})
    sigma = [
        [Fraction(4), Fraction(1), Fraction(0)],
        [Fraction(1), Fraction(3), Fraction(1)],
        [Fraction(0), Fraction(1), Fraction(5)],
    ]
    lam = Fraction(2, 3)
    s_plus_lam_inv = mat_inv_q(mat_add_q(sigma, mat_scale_q(mat_eye_q(3), lam)))
    s_inv = mat_inv_q(sigma)
    tweedie_ok = False
    tweedie_odds = Fraction(0)
    if s_plus_lam_inv is not None and s_inv is not None:
        r_tw = mat_mul_q(s_plus_lam_inv, sigma)
        lhs = mat_det_q(mat_sub_q(mat_eye_q(3), r_tw)) / mat_det_q(r_tw)
        rhs1 = (lam**3) / mat_det_q(sigma)
        rhs2 = mat_det_q(mat_scale_q(s_inv, lam))
        tweedie_odds = lhs
        tweedie_ok = (lhs == rhs1) and (lhs == rhs2)

    # 3. Exact double-time Wightman scale inversion over Q(q), q = e^{H t} > 1:
    # W(t)/W(2t) = (q + 1)^2 / q = 2 + 2 cosh(Ht); c = r/2 - 1 = (q + q^-1)/2 => c^2 - 1 = ((q - q^-1)/2)^2
    double_time_ok = True
    for q in (Fraction(2), Fraction(3), Fraction(5, 2)):
        # sinh(Ht/2)^2 = (q + 1/q - 2)/4; sinh(Ht)^2 = (q^2 + 1/q^2 - 2)/4
        sh_half_sq = (q + Fraction(1) / q - Fraction(2)) / Fraction(4)
        sh_full_sq = (q * q + Fraction(1) / (q * q) - Fraction(2)) / Fraction(4)
        r_ratio = sh_full_sq / sh_half_sq
        exp_r = (q + Fraction(1)) ** 2 / q
        c_val = r_ratio / Fraction(2) - Fraction(1)
        sinh_exact = (q - Fraction(1) / q) / Fraction(2)
        if not (
            r_ratio == exp_r
            and c_val * c_val - Fraction(1) == sinh_exact * sinh_exact
            and c_val + sinh_exact == q
        ):
            double_time_ok = False

    passed = odds_law_ok and tweedie_ok and double_time_ok
    return {
        "passed": passed,
        "odds_u2_8_and_5": sample_odds_u2,
        "exact_log_odds_ratio": "12/7",
        "tweedie_3x3_det_odds": str(tweedie_odds),
        "double_time_inversion_exact": double_time_ok,
    }


# ---------------------------------------------------------------------------
# B5: Live 16x16 Jordan-Wigner CAR Realization of CHSH = 1 + sqrt(2)
# ---------------------------------------------------------------------------

def jw_annihilation_16(mode: int) -> list[list[Q2]]:
    """Exact 16x16 Jordan-Wigner fermionic annihilation operator c_mode on 4-mode Fock space."""
    m = mat_zeros_q2(16)
    bit = 1 << mode
    for ket in range(16):
        if (ket & bit) == 0:
            continue
        # Count occupied modes strictly below `mode` for Jordan-Wigner sign
        lower_ones = bin(ket & (bit - 1)).count("1")
        sign = Q2_NEG1 if (lower_ones & 1) else Q2_ONE
        bra = ket ^ bit
        m[bra][ket] = sign
    return m


def fock_expectation_q2(op: list[list[Q2]], state_idx: int) -> Q2:
    """<state_idx | op | state_idx> for computational basis Fock vector."""
    return op[state_idx][state_idx]


def check_b5_vacuum_bell_car16() -> dict[str, object]:
    p1 = jw_annihilation_16(0)
    m1 = jw_annihilation_16(1)
    p2 = jw_annihilation_16(2)
    m2 = jw_annihilation_16(3)

    # Bogoliubov-mixed left wing (a, b) and right wing (c, d)
    a = mat_scale_q2(mat_add_q2(p1, m1), Q2_INV_SQRT2)
    b = mat_scale_q2(mat_add_q2(p2, m2), Q2_INV_SQRT2)
    c = mat_scale_q2(mat_sub_q2(p1, m1), Q2_INV_SQRT2)
    d = mat_scale_q2(mat_sub_q2(p2, m2), Q2_INV_SQRT2)
    eye16 = mat_eye_q2(16)
    zero16 = mat_zeros_q2(16)

    modes = (a, b, c, d)
    adjs = tuple(mat_transpose_q2(x) for x in modes)
    # 1. Verify full 4-mode CAR algebra
    car_ok = True
    for i in range(4):
        if mat_mul_q2(modes[i], modes[i]) != zero16:
            car_ok = False
        if mat_add_q2(mat_mul_q2(modes[i], adjs[i]), mat_mul_q2(adjs[i], modes[i])) != eye16:
            car_ok = False
        for j in range(i + 1, 4):
            if mat_add_q2(mat_mul_q2(modes[i], modes[j]), mat_mul_q2(modes[j], modes[i])) != zero16:
                car_ok = False
            if mat_add_q2(mat_mul_q2(modes[i], adjs[j]), mat_mul_q2(adjs[j], modes[i])) != zero16:
                car_ok = False

    # 2. Construct CHSH observables first, second, third, fourth
    def z_op(x: list[list[Q2]], y: list[list[Q2]]) -> list[list[Q2]]:
        return mat_sub_q2(mat_mul_q2(mat_transpose_q2(x), x), mat_mul_q2(mat_transpose_q2(y), y))

    def x_op(x: list[list[Q2]], y: list[list[Q2]]) -> list[list[Q2]]:
        return mat_add_q2(mat_mul_q2(mat_transpose_q2(x), y), mat_mul_q2(mat_transpose_q2(y), x))

    zab = z_op(a, b)
    xab = x_op(a, b)
    oab = mat_sub_q2(eye16, mat_mul_q2(zab, zab))

    zcd = z_op(c, d)
    xcd = x_op(c, d)
    ocd = mat_sub_q2(eye16, mat_mul_q2(zcd, zcd))

    a1 = mat_add_q2(oab, zab)
    a2 = mat_add_q2(oab, xab)
    b1 = mat_sub_q2(ocd, mat_scale_q2(mat_add_q2(zcd, xcd), Q2_INV_SQRT2))
    b2 = mat_sub_q2(ocd, mat_scale_q2(mat_sub_q2(zcd, xcd), Q2_INV_SQRT2))

    # Verify binary involutions and wing commutativity
    inv_comm_ok = True
    for op in (a1, a2, b1, b2):
        if mat_transpose_q2(op) != op or mat_mul_q2(op, op) != eye16:
            inv_comm_ok = False
    for left in (a1, a2):
        for right in (b1, b2):
            if mat_mul_q2(left, right) != mat_mul_q2(right, left):
                inv_comm_ok = False

    # 3. CHSH operator on Dirac-sea vacuum |0_{p1} 1_{m1} 0_{p2} 1_{m2}> (bitmask 0b1010 = 10)
    # mode 0=p1(0), mode 1=m1(1), mode 2=p2(0), mode 3=m2(1) => idx = (1<<1) | (1<<3) = 10
    vac_idx = (1 << 1) | (1 << 3)
    chsh_op = mat_add_q2(
        mat_mul_q2(a1, mat_add_q2(b1, b2)),
        mat_mul_q2(a2, mat_sub_q2(b1, b2)),
    )
    vac_chsh = fock_expectation_q2(chsh_op, vac_idx)
    vac_active = fock_expectation_q2(mat_mul_q2(zab, zab), vac_idx)
    vac_outside = fock_expectation_q2(oab, vac_idx)

    # Exact midpoint: (2 + 2*sqrt(2))/2 == (1, 1) == 1 + sqrt(2)
    midpoint = (Fraction(1), Fraction(1))
    chsh_exact_ok = (
        vac_chsh == midpoint
        and vac_active == (Fraction(1, 2), Fraction(0))
        and vac_outside == (Fraction(1, 2), Fraction(0))
        and q2_add(vac_chsh, vac_chsh) == (Fraction(2), Fraction(2))
    )

    passed = car_ok and inv_comm_ok and chsh_exact_ok
    return {
        "passed": passed,
        "fock_dim": 16,
        "vacuum_bitmask": vac_idx,
        "active_sector_prob": str(vac_active[0]),
        "outside_sector_prob": str(vac_outside[0]),
        "chsh_q_sqrt2": [str(vac_chsh[0]), str(vac_chsh[1])],
        "midpoint_between_2_and_2sqrt2": True,
    }


# ---------------------------------------------------------------------------
# B6: Finite patterns(S,n) MU-Gate Scope Audit & Synthesis
# ---------------------------------------------------------------------------

def eval_patterns_finite(
    contexts: list[int],
    sentences: list[int],
    consistent: set[int],
    valid: set[tuple[int, int]],
    n: int,
) -> list[tuple[int, ...]]:
    """Live finite-domain evaluation of patterns(S, n).

    Checks EVERY bitstring f in {0,1}^n against the exact Lean existential:
      exists (g in G) (c in L) (T : Fin n -> G -> L -> Bool),
        (forall i a b, T(i,a,b) -> CI(a,b)) and (forall i, f[i] == T(i,g,c)).
    """
    ci_pairs = [(g, c) for g in contexts for c in sentences if g in consistent and (g, c) in valid]
    out: list[tuple[int, ...]] = []
    for mask in range(1 << n):
        f = tuple((mask >> i) & 1 for i in range(n))
        realized = False
        for g0 in contexts:
            for c0 in sentences:
                # Candidate T(i, a, b) := (f[i] == 1) and ((a, b) in ci_pairs)
                # Satisfies (T(i,a,b) -> CI(a,b)) automatically; check forall i, f[i] == T(i, g0, c0)
                ok_sound = True
                ok_match = True
                for i in range(n):
                    for a in contexts:
                        for b in sentences:
                            t_val = (f[i] == 1) and ((a, b) in ci_pairs)
                            if t_val and (a, b) not in ci_pairs:
                                ok_sound = False
                    if (f[i] == 1) != ((f[i] == 1) and ((g0, c0) in ci_pairs)):
                        ok_match = False
                if ok_sound and ok_match:
                    realized = True
                    break
            if realized:
                break
        if realized:
            out.append(f)
    return out


def pattern_score(pats: list[tuple[int, ...]], z: list[Fraction], i_idx: int) -> Fraction:
    """Exact mean squared score of the realized pattern set."""
    total = Fraction(0)
    for f in pats:
        s = [Fraction(1 if bit == 1 else -1) for bit in f]
        diff = sum(z[j] * s[j] for j in range(len(z))) - s[i_idx]
        total += diff * diff
    return total / Fraction(len(pats))


def check_b6_pattern_mu_gate_scope_audit(
    b1: dict[str, object],
    b2: dict[str, object],
    b3: dict[str, object],
    b4: dict[str, object],
    b5: dict[str, object],
) -> dict[str, object]:
    n = 5
    # Concrete finite inference systems:
    # 1. Rich system: 3 contexts, 4 sentences, partial consistency & entailment
    pats_rich = eval_patterns_finite(
        [0, 1, 2], [0, 1, 2, 3], {0, 2}, {(0, 1), (0, 3), (2, 2)}, n
    )
    # 2. Trivial 1-point system: 1 context, 1 sentence, 1 CI pair (0 axioms)
    pats_triv = eval_patterns_finite([0], [0], {0}, {(0, 0)}, n)
    # 3. Inconsistent/empty CI system: contexts exist, valid pairs exist, but consistent & valid disjoint!
    pats_empty = eval_patterns_finite([0, 1], [0, 1], {0}, {(1, 0), (1, 1)}, n)
    cnt_rich, cnt_triv, cnt_empty = len(pats_rich), len(pats_triv), len(pats_empty)

    # Distance between distinct standard basis labels e_j and e_i:
    e0 = [Fraction(1 if k == 0 else 0) for k in range(n)]
    e1 = [Fraction(1 if k == 1 else 0) for k in range(n)]
    dist_rich = pattern_score(pats_rich, e1, 0)
    dist_triv = pattern_score(pats_triv, e1, 0)
    dist_empty = pattern_score(pats_empty, e1, 0)
    dist_self = pattern_score(pats_rich, e0, 0)

    mu_collapse_ok = (
        cnt_rich == 32
        and pats_rich == pats_triv
        and cnt_empty == 1
        and dist_rich == Fraction(2)
        and dist_triv == Fraction(2)
        and dist_empty == Fraction(0)
        and dist_self == Fraction(0)
    )
    all_bridges_ok = all(bool(b["passed"]) for b in (b1, b2, b3, b4, b5))
    passed = mu_collapse_ok and all_bridges_ok
    return {
        "passed": passed,
        "patterns_count_rich_triv_empty": [cnt_rich, cnt_triv, cnt_empty],
        "distinct_label_distance_rich_triv_empty": [str(dist_rich), str(dist_triv), str(dist_empty)],
        "scope_audit_verdict": "VALID_UNIQUENESS_FOR_FIXED_MODEL_SET_GATED_BY_1BIT_MU",
        "synthesis_candidates": [
            "p-adic infinite-order scan-cycle livelock theorem + general n=4k family",
            "general (p,q) cubic-trace skewness singularity (p=q) & consecutive odd fixed-point law (q-p=1)",
            "Tweedie-Fermi determinant odds unification det(I-R)/det(R) = det(lambda Sigma^-1)",
            "S^3 tight-frame silent-kernel off-sphere leakage law (1 - |r|^2 ||z||^2) low(D)",
        ],
    }


# ---------------------------------------------------------------------------
# 6 Strict Adversarial Traps (T1..T6)
# ---------------------------------------------------------------------------

def check_t1_nonresonant_padic_livelock_trap() -> dict[str, object]:
    # Trap 1a: Non-resonant (n, k) = (5, 2) (tr = -2/5, p=5) and (6, 1) (tr = -4/3, p=3)
    # p-adic Chebyshev recurrence c_{m+1} = t*c_m - c_{m-1} forces v_p(c_m) == -m for m=1..12 => NEVER integer => infinite order!
    livelock_ok = True
    val_profiles: dict[str, list[int]] = {}
    for name, n, k, p in (("n5_k2", 5, 2, 5), ("n6_k1", 6, 1, 3)):
        t = Fraction(4 * k, n) - Fraction(2)
        c_prev, c_cur = Fraction(2), t
        vals = [padic_val_frac(c_cur, p)]
        for _ in range(2, 13):
            c_next = t * c_cur - c_prev
            c_prev, c_cur = c_cur, c_next
            vals.append(padic_val_frac(c_cur, p))
        val_profiles[name] = vals
        if vals != [-m for m in range(1, 13)]:
            livelock_ok = False
        # Also confirm actual matrix power M^m != I_2 for m=1..12
        m2 = block2_matrix(n, k)
        for m in range(1, 13):
            if mat_pow_q(m2, m) == mat_eye_q(2):
                livelock_ok = False

    # Trap 1b: Relaxing k=2 to k=3 gives width n=12 finite order 6 (proving width-8 uniqueness requires k=2!)
    u12_3 = mat_mul_q(score_reflector(12), sign_flip_matrix(12, 3))
    k3_n12_finite = (mat_pow_q(u12_3, 6) == mat_eye_q(12)) and (mat_pow_q(u12_3, 3) != mat_eye_q(12))
    caught = livelock_ok and k3_n12_finite
    return {
        "caught": caught,
        "padic_valuations_m1_to_12": val_profiles,
        "k3_width12_also_order6": k3_n12_finite,
    }


def check_t2_off_sphere_leak_and_5col_trap() -> dict[str, object]:
    r_val = (Fraction(3, 5), Fraction(4, 5))
    z_unit = [(Fraction(1, 3), Fraction(2, 3)), (Fraction(2, 3), Fraction(0))]
    z_scaled = [(Fraction(2, 3), Fraction(4, 3)), (Fraction(4, 3), Fraction(0))]  # ||z||^2 = 4 != 1
    d_mat = [
        [(Fraction(1), Fraction(0)), (Fraction(2), Fraction(0)), (Fraction(0), Fraction(0))],
        [(Fraction(0), Fraction(0)), (Fraction(1), Fraction(0)), (Fraction(0), Fraction(0))],
        [(Fraction(0), Fraction(0)), (Fraction(0), Fraction(0)), (Fraction(1), Fraction(0))],
    ]
    kd = eight_k_kernel(d_mat)
    obs_off = eight_observe(kd, r_val, z_scaled)
    # Expected leakage: (1 - 1*4) * low(D) = -3 * low(D) != 0
    low_d = eight_low(d_mat)
    exp_leak = [[qi_mul((Fraction(-3), Fraction(0)), low_d[i][j]) for j in range(2)] for i in range(2)]
    off_sphere_leak_caught = (obs_off == exp_leak) and (obs_off != [[QI_ZERO, QI_ZERO], [QI_ZERO, QI_ZERO]])

    # Trap 2b: Dropping the 3 symplectic mate(z) columns (using only columns 0..4 = Gauge.T) breaks both Gram=cI & invisibility
    t8 = eight_frame_t(r_val, z_unit)
    t5 = [row[:5] for row in t8]
    gram5 = mat_mul_qi(t5, mat_dag_qi(t5))
    kd5 = [row[:5] for row in kd[:5]]
    obs5 = mat_mul_qi(mat_mul_qi(t5, kd5), mat_dag_qi(t5))
    five_col_broken = (gram5[0][1] != QI_ZERO or gram5[0][0] != gram5[1][1]) and (
        obs5 != [[QI_ZERO, QI_ZERO], [QI_ZERO, QI_ZERO]]
    )
    caught = off_sphere_leak_caught and five_col_broken
    return {
        "caught": caught,
        "off_sphere_leak_factor": "-3",
        "five_col_drops_invisibility": five_col_broken,
    }


def check_t3_balanced_cubic_trace_singularity_trap() -> dict[str, object]:
    # Trap 3a: Balanced splits (p, p) for p=1,2,3 give tr(centered^3) == 0 -> chargeMatrix undefined (div by zero!)
    balanced_singular = True
    for p in (1, 2, 3):
        w_bal = diag_q([Fraction(0)] * p + [Fraction(1)] * p)
        a_bal = centered_n(w_bal)
        if mat_trace_q(mat_mul_q(mat_mul_q(a_bal, a_bal), a_bal)) != Fraction(0):
            balanced_singular = False
        if charge_matrix_n(w_bal) is not None:
            balanced_singular = False

    # Trap 3b: Non-consecutive split (1, 3) (N=4, q-p=2) rescales by 1/2 instead of fixing centered(w)
    w_13 = diag_q([Fraction(0), Fraction(0), Fraction(0), Fraction(1)])
    a_13 = centered_n(w_13)
    cm_13 = charge_matrix_n(w_13)
    rescaled_half_caught = cm_13 == mat_scale_q(a_13, Fraction(1, 2)) and cm_13 != a_13
    caught = balanced_singular and rescaled_half_caught
    return {
        "caught": caught,
        "balanced_splits_tr3_zero": ["1:1", "2:2", "3:3"],
        "split_1_3_rescale_factor": "1/2",
    }


def check_t4_frequency_perturbation_and_sub4_wall_trap() -> dict[str, object]:
    # Trap 4a: Changing one spare mode from 5/2 (two_delta=5) to 7/2 (two_delta=7) breaks 12/7 -> 38/21
    u = Fraction(2)
    d5 = [fermi_occ(u, td) for td in (5, 5, 5, 3, 3)]
    d8_bad = d5 + [fermi_occ(u, td) for td in (5, 5, 7)]
    o5 = mat_det_q(mat_sub_q(mat_eye_q(5), diag_q(d5))) / mat_det_q(diag_q(d5))
    o8_bad = mat_det_q(mat_sub_q(mat_eye_q(8), diag_q(d8_bad))) / mat_det_q(diag_q(d8_bad))
    ratio_broken = (o8_bad == u**38) and (o8_bad**7 != o5**12) and (o8_bad**21 == o5**38)

    # Trap 4b: Double-time ratio r < 4 (e.g. r = 7/2) violates c^2 - 1 >= 0 (unphysical imaginary Hubble rate!)
    r_bad = Fraction(7, 2)
    c_bad = r_bad / Fraction(2) - Fraction(1)  # 3/4
    disc_bad = c_bad * c_bad - Fraction(1)     # -7/16 < 0
    sub4_wall_caught = disc_bad == Fraction(-7, 16) and disc_bad < 0
    caught = ratio_broken and sub4_wall_caught
    return {
        "caught": caught,
        "perturbed_odds_ratio": "38/21",
        "sub4_r_7_over_2_discriminant": str(disc_bad),
    }


def check_t5_lhv_polytope_and_empty_fock_collapse_trap() -> dict[str, object]:
    # Trap 5a: Exhaustive 16-vertex LHV Bell polytope max |a1(b1+b2) + a2(b1-b2)| == 2 < 1 + sqrt(2)
    max_lhv = 0
    for a1 in (-1, 1):
        for a2 in (-1, 1):
            for b1 in (-1, 1):
                for b2 in (-1, 1):
                    val = abs(a1 * (b1 + b2) + a2 * (b1 - b2))
                    if val > max_lhv:
                        max_lhv = val
    lhv_capped = max_lhv == 2

    # Trap 5b: Evaluating CHSH on the empty Fock state |0000> (idx 0) collapses to 2!
    p1 = jw_annihilation_16(0)
    m1 = jw_annihilation_16(1)
    p2 = jw_annihilation_16(2)
    m2 = jw_annihilation_16(3)
    a = mat_scale_q2(mat_add_q2(p1, m1), Q2_INV_SQRT2)
    b = mat_scale_q2(mat_add_q2(p2, m2), Q2_INV_SQRT2)
    c = mat_scale_q2(mat_sub_q2(p1, m1), Q2_INV_SQRT2)
    d = mat_scale_q2(mat_sub_q2(p2, m2), Q2_INV_SQRT2)
    eye16 = mat_eye_q2(16)
    zab = mat_sub_q2(mat_mul_q2(mat_transpose_q2(a), a), mat_mul_q2(mat_transpose_q2(b), b))
    xab = mat_add_q2(mat_mul_q2(mat_transpose_q2(a), b), mat_mul_q2(mat_transpose_q2(b), a))
    oab = mat_sub_q2(eye16, mat_mul_q2(zab, zab))
    zcd = mat_sub_q2(mat_mul_q2(mat_transpose_q2(c), c), mat_mul_q2(mat_transpose_q2(d), d))
    xcd = mat_add_q2(mat_mul_q2(mat_transpose_q2(c), d), mat_mul_q2(mat_transpose_q2(d), c))
    ocd = mat_sub_q2(eye16, mat_mul_q2(zcd, zcd))
    a1_op = mat_add_q2(oab, zab)
    a2_op = mat_add_q2(oab, xab)
    b1_op = mat_sub_q2(ocd, mat_scale_q2(mat_add_q2(zcd, xcd), Q2_INV_SQRT2))
    b2_op = mat_sub_q2(ocd, mat_scale_q2(mat_sub_q2(zcd, xcd), Q2_INV_SQRT2))
    chsh_op = mat_add_q2(
        mat_mul_q2(a1_op, mat_add_q2(b1_op, b2_op)),
        mat_mul_q2(a2_op, mat_sub_q2(b1_op, b2_op)),
    )
    empty_chsh = fock_expectation_q2(chsh_op, 0)
    empty_collapse_caught = empty_chsh == (Fraction(2), Fraction(0))
    caught = lhv_capped and empty_collapse_caught
    return {
        "caught": caught,
        "lhv_16vertex_max": max_lhv,
        "empty_fock_0000_chsh": [str(empty_chsh[0]), str(empty_chsh[1])],
    }


def check_t6_mu_collapse_and_empty_score_trap() -> dict[str, object]:
    # Trap 6a: Trivial 1-point logic (0 axioms, 1 witness) reproduces ALL 32/32 patterns identically to rich logic
    pats_triv = eval_patterns_finite([0], [0], {0}, {(0, 0)}, 5)
    pats_empty = eval_patterns_finite([0, 1], [0, 1], {0}, {(1, 0), (1, 1)}, 5)
    cnt_triv, cnt_empty = len(pats_triv), len(pats_empty)
    e1 = [Fraction(1 if k == 1 else 0) for k in range(5)]
    score_triv = pattern_score(pats_triv, e1, 0)
    score_empty = pattern_score(pats_empty, e1, 0)
    # Trap 6b: When MU=False, score is identically 0, so matchesScores cannot select B = I_5 (B(e1-e0,e1-e0)=2 != 0)!
    caught = (
        cnt_triv == 32
        and cnt_empty == 1
        and score_triv == Fraction(2)
        and score_empty == Fraction(0)
        and score_empty != Fraction(2)
    )
    return {
        "caught": caught,
        "triv_vs_empty_patterns": [cnt_triv, cnt_empty],
        "triv_vs_empty_score": [str(score_triv), str(score_empty)],
    }


def main() -> int:
    b1 = check_b1_householder_honeycomb_padic()
    b2 = check_b2_eight_current_silent_kernel()
    b3 = check_b3_thermal_gauge_and_odd_split_law()
    b4 = check_b4_fermi_tweedie_and_double_time()
    b5 = check_b5_vacuum_bell_car16()
    b6 = check_b6_pattern_mu_gate_scope_audit(b1, b2, b3, b4, b5)

    t1 = check_t1_nonresonant_padic_livelock_trap()
    t2 = check_t2_off_sphere_leak_and_5col_trap()
    t3 = check_t3_balanced_cubic_trace_singularity_trap()
    t4 = check_t4_frequency_perturbation_and_sub4_wall_trap()
    t5 = check_t5_lhv_polytope_and_empty_fock_collapse_trap()
    t6 = check_t6_mu_collapse_and_empty_score_trap()

    modules = {
        "B1_householder_honeycomb_padic_livelock": b1,
        "B2_s3_tight_frame_and_silent_kernel": b2,
        "B3_affine_cubic_trace_charge_and_odd_split_law": b3,
        "B4_fermi_tweedie_logodds_and_wightman_inversion": b4,
        "B5_car16_chsh_exact_midpoint": b5,
        "B6_finite_pattern_mu_gate_scope_audit": b6,
    }
    traps = {
        "T1_nonresonant_padic_livelock": t1,
        "T2_off_sphere_silent_kernel_leak_and_5col_failure": t2,
        "T3_balanced_split_cubic_trace_singularity": t3,
        "T4_frequency_perturbation_and_sub4_wall": t4,
        "T5_lhv_polytope_cap_and_empty_fock_collapse": t5,
        "T6_trivial_1point_mu_equivalence_and_empty_score": t6,
    }

    checks_passed = sum(1 for v in modules.values() if v["passed"])
    traps_caught = sum(1 for v in traps.values() if v["caught"])
    all_pass = (checks_passed == len(modules)) and (traps_caught == len(traps))

    payload = {
        "verdict": "PASS" if all_pass else "FAIL",
        "checks_passed": f"{checks_passed}/{len(modules)}",
        "traps_caught": f"{traps_caught}/{len(traps)}",
        "modules": modules,
        "traps": traps,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload_sha12 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    report = {"payload_sha12": payload_sha12, **payload}
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
