#!/usr/bin/env python3
"""Exact rational adversarial oracle for NVIDIA 4-org portal excavation.

Covers five independent mathematical operators extracted from pinned commits:
  1. NVlabs/GatedDeltaNet-2 (de8476de0fec): non-normal channel-wise erase gate
     contractivity, exact heterogeneous-decay Sylvester-Schur criterion, and
     _gdn2_beta_guard_fwd_kernel false-alarm collapse + out-of-band blowup.
  2. nvidia-nemo/Emerging-Optimizers (298c02b5d7c0): Newton-Schulz schedules
     (aol sign-inversion / gradient ascent bug, polar_express truncation),
     procrustes_step 5th-order skew-expansive identity (gamma=1/8 vs Taylor 1/6),
     exact Cayley orthogonality, and Sinkhorn support / masking obstructions.
  3. nvidia-bionemo/avgflow (5cca12f6bcc2): SO(3) Matrix-Fisher quadrature
     conv(SO(3)) tetrahedron facet violation at F = diag(c, c, -c) and exact
     x = u^2 singularity-removing fix.
  4. NVIDIA/Model-Optimizer (354a73ab65dd): MXFP4 -> NVFP4 17-octave exact
     lattice, octave-18 6/8 nibble closure, four_over_six 4/7 binary break,
     exact MXFP4 vs NVFP4 discrete relative-error separation, and log2 headroom
     bin-center overshoot.
  5. NVlabs/FastGen (21ac80c78c6c): adaptive-weighted MeanFlow continuity-equation
     mode-collapse bias (p = 1/2 geometric median and p = 1 redescending
     Lorentzian rebalance_to_flow_matching), finite-difference JVP strip/corner
     annihilation, and transition_score_weight variance-vs-gradient scaling.

Uses only Python standard library exact `int` and `fractions.Fraction`.
Zero floats, zero bare `assert` statements, deterministic canonical JSON output.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
import sys


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"ORACLE_CHECK_FAILED: {msg}")


def dyadic_floor(x: Fraction, bits: int = 56) -> Fraction:
    """Exact largest k / 2^bits <= x (pure integer floor division)."""
    q = (x.numerator << bits) // x.denominator
    res = Fraction(q, 1 << bits)
    check(res <= x, "dyadic_floor validity")
    return res


def dyadic_ceil(x: Fraction, bits: int = 56) -> Fraction:
    """Exact smallest k / 2^bits >= x (pure integer ceiling division)."""
    q = -((-x.numerator << bits) // x.denominator)
    res = Fraction(q, 1 << bits)
    check(res >= x, "dyadic_ceil validity")
    return res


def dyadic_enclose(lo: Fraction, hi: Fraction, bits: int = 56) -> tuple[Fraction, Fraction]:
    """Outward-round [lo, hi] onto exact 2^-bits dyadic grid (100% sound)."""
    dlo = dyadic_floor(lo, bits)
    dhi = dyadic_ceil(hi, bits)
    check(dlo <= lo and hi <= dhi, "dyadic_enclose soundness")
    return dlo, dhi


def interval_add(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return a[0] + b[0], a[1] + b[1]


def interval_mul(
    a: tuple[Fraction, Fraction],
    b: tuple[Fraction, Fraction],
    bits: int = 56,
) -> tuple[Fraction, Fraction]:
    prods = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return dyadic_enclose(min(prods), max(prods), bits=bits)


def interval_scale(c: Fraction, a: tuple[Fraction, Fraction], bits: int = 56) -> tuple[Fraction, Fraction]:
    if c >= 0:
        return dyadic_enclose(c * a[0], c * a[1], bits=bits)
    return dyadic_enclose(c * a[1], c * a[0], bits=bits)


def interval_ns_apply(
    schedule: list[tuple[Fraction, Fraction, Fraction]],
    x: Fraction,
    bits: int = 64,
) -> tuple[Fraction, Fraction]:
    """Sound exact rational interval enclosure for multi-step Newton-Schulz."""
    iv = (x, x)
    for a, b, c in schedule:
        x2 = interval_mul(iv, iv, bits=bits)
        if c == 0:
            inner = interval_add((a, a), interval_scale(b, x2, bits=bits))
        else:
            cx2 = interval_scale(c, x2, bits=bits)
            b_plus_cx2 = interval_add((b, b), cx2)
            inner = interval_add((a, a), interval_mul(x2, b_plus_cx2, bits=bits))
        iv = interval_mul(iv, inner, bits=bits)
    return iv


def isqrt_frac_bounds(x: Fraction, bits: int = 48) -> tuple[Fraction, Fraction]:
    """Return exact dyadic (lo, hi) with lo^2 <= x < hi^2 via exact math.isqrt."""
    check(x >= 0, "isqrt_frac_bounds requires x >= 0")
    if x == 0:
        return Fraction(0), Fraction(0)
    scaled = (x.numerator << (2 * bits)) // x.denominator
    s = math.isqrt(scaled)
    lo = Fraction(s, 1 << bits)
    hi = Fraction(s + 1, 1 << bits)
    check(lo * lo <= x < hi * hi, "sqrt bracket validity")
    return lo, hi


def mat_mul(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    m, k, n = len(A), len(B), len(B[0])
    return [
        [sum(A[i][t] * B[t][j] for t in range(k)) for j in range(n)]
        for i in range(m)
    ]


def mat_T(A: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def mat_sub(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_add(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_scale(c: Fraction, A: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[c * A[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_eye(n: int) -> list[list[Fraction]]:
    return [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]


def mat_trace(A: list[list[Fraction]]) -> Fraction:
    return sum((A[i][i] for i in range(len(A))), Fraction(0))


def is_psd_exact(M: list[list[Fraction]]) -> bool:
    """Exact rational Sylvester/LDL^T PSD test for symmetric rational matrices."""
    n = len(M)
    A = [row[:] for row in M]
    for i in range(n):
        for j in range(n):
            check(A[i][j] == A[j][i], "is_psd_exact requires symmetric matrix")
    # Symmetric Gaussian elimination with diagonal pivoting (handles semidefinite!)
    for k in range(n):
        # Find pivot with largest absolute diagonal among k..n-1
        piv = max(range(k, n), key=lambda idx: abs(A[idx][idx]))
        if A[piv][piv] < 0:
            return False
        if A[piv][piv] == 0:
            # All remaining diagonals are 0; PSD iff all remaining off-diagonals are 0
            for i in range(k, n):
                for j in range(k, n):
                    if A[i][j] != 0:
                        return False
            return True
        if piv != k:
            A[k], A[piv] = A[piv], A[k]
            for row in A:
                row[k], row[piv] = row[piv], row[k]
        d = A[k][k]
        for i in range(k + 1, n):
            factor = A[i][k] / d
            for j in range(k + 1, n):
                A[i][j] -= factor * A[k][j]
            A[i][k] = Fraction(0)
            A[k][i] = Fraction(0)
    return True


def poly_eval_frac(coeffs: list[Fraction], x: Fraction) -> Fraction:
    """Evaluate sum_k coeffs[k] * x^k (lowest degree first)."""
    acc = Fraction(0)
    for c in reversed(coeffs):
        acc = acc * x + c
    return acc


def exp_neg_frac_bounds(u: Fraction, terms: int = 80) -> tuple[Fraction, Fraction]:
    """Exact rational enclosure for exp(-u) for u >= 0 via halving + alternating Taylor."""
    check(u >= 0, "exp_neg requires u >= 0")
    if u == 0:
        return Fraction(1), Fraction(1)
    # Halve until u / 2^m <= 1/2 so alternating Taylor converges fast
    m = 0
    s = u
    while s > Fraction(1, 2):
        s /= 2
        m += 1
    # Alternating series for exp(-s): partial sum with even last index is upper, odd is lower
    lo = Fraction(0)
    hi = Fraction(0)
    term = Fraction(1)
    acc = Fraction(0)
    for k in range(terms):
        if k > 0:
            term = -term * s / k
        acc += term
        if k == terms - 2:
            hi = acc  # even index (terms-2 is even when terms is even)
        elif k == terms - 1:
            lo = acc  # odd index
    check(0 < lo < hi, "exp_neg halving bracket")
    lo, hi = dyadic_enclose(lo, hi, bits=56)
    for _ in range(m):
        lo, hi = dyadic_enclose(lo * lo, hi * hi, bits=56)
    return lo, hi


# =============================================================================
# PILLAR 1: NVlabs/GatedDeltaNet-2 Non-Normal Contractivity & Beta-Guard Audit
# =============================================================================

def verify_pillar1_gdn2() -> dict:
    # 1a. Exact 2x2 non-normal amplification for M = I - k (b * k)^T (alpha = 1):
    # Take k = (1/sqrt(2), 1/sqrt(2)) => work in rational basis where k = (1, 0), y = (c, s)
    # Actually use rational unit vector k = (3/5, 4/5) or k = (1, 1)/sqrt(2) -> rational M = [[1-c, -s], [0, 1]]!
    # Even better: use exact Pythagorean unit vectors k = (p/r, q/r) directly in R^2!
    # Case 1 (b in [0, 1]^2, standard GDN-2): k = (3/5, 4/5), b = (0, 1) -> c = 16/25, s = 12/25
    # Verify det(I - M M^T) = -s^2 < 0 (strictly non-contractive!)
    def build_M(k: list[Fraction], b: list[Fraction], alpha: list[Fraction]) -> list[list[Fraction]]:
        d = len(k)
        # A = (I - k (b*k)^T) Diag(alpha)
        M = mat_eye(d)
        for i in range(d):
            for j in range(d):
                M[i][j] -= k[i] * (b[j] * k[j])
        D = [[alpha[i] if i == j else Fraction(0) for j in range(d)] for i in range(d)]
        return mat_mul(M, D)

    # Check exact non-contractivity theorem across rational unit vectors with b in [0, 1]^d
    unit_ks = [
        [Fraction(3, 5), Fraction(4, 5)],
        [Fraction(5, 13), Fraction(12, 13)],
        [Fraction(2, 3), Fraction(2, 3), Fraction(1, 3)],
    ]
    non_contractive_checks = 0
    for k in unit_ks:
        check(sum(x * x for x in k) == 1, "unit key norm")
        d = len(k)
        b = [Fraction(0)] + [Fraction(1)] * (d - 1)
        A = build_M(k, b, [Fraction(1)] * d)
        I_minus_AAT = mat_sub(mat_eye(d), mat_mul(A, mat_T(A)))
        # Must NOT be PSD whenever b is non-constant on supp(k)!
        check(not is_psd_exact(I_minus_AAT), "M must violate ||M||_2 <= 1 for non-constant b in [0,1]^d")
        # Verify exact determinant formula on 2D case: det(I - M M^T) = -Var_{k^2}(b)
        if d == 2:
            c_mean = sum(b[i] * k[i] * k[i] for i in range(2))
            var_b = sum(b[i] * b[i] * k[i] * k[i] for i in range(2)) - c_mean * c_mean
            det2 = I_minus_AAT[0][0] * I_minus_AAT[1][1] - I_minus_AAT[0][1] * I_minus_AAT[1][0]
            check(det2 == -var_b and det2 < 0, "det(I - MM^T) == -Var_{k^2}(b) < 0")
        non_contractive_checks += 1

    # 1b. Exact worst-case singular values:
    # For b in [0, 1]^d, maximal sigma_max^2 occurs at b = (0, 1), k^2 = (1/2, 1/2):
    # M_basis = [[1/2, -1/2], [0, 1]], M M^T = [[1/2, -1/2], [-1/2, 1]], charpoly lambda^2 - (3/2)lambda + 1/4 = 0
    # lambda_max = (3 + sqrt(5))/4, sigma_max = (1 + sqrt(5))/(2 sqrt(2)) = phi / sqrt(2) > 1.1441!
    # Check 2-step alternating exponential growth in R^2 using exact rational vector k1 = (3/5, 4/5), k2 = (4/5, -3/5)!
    # For b in [0, 2]^d (allow_neg_eigval=True): at b = (0, 2), k^2 = (1/2, 1/2):
    # M_basis = [[0, -1], [0, 1]], M M^T = [[1, -1], [-1, 1]], eigenvalues EXACTLY 2 and 0 => sigma_max = sqrt(2)!
    M_b2 = [[Fraction(0), Fraction(-1)], [Fraction(0), Fraction(1)]]
    MMT_b2 = mat_mul(M_b2, mat_T(M_b2))
    check(mat_trace(MMT_b2) == 2 and (MMT_b2[0][0] * MMT_b2[1][1] - MMT_b2[0][1] * MMT_b2[1][0]) == 0,
          "b in [0,2] exact sigma_max^2 == 2")

    # Rational alternating 2-step amplification (b in [0, 1]^2, alpha = 1):
    # M1 = I - k1 (b1 * k1)^T, M2 = I - k2 (b2 * k2)^T with k1 = (3/5, 4/5), b1 = (0, 1), k2 = (4/5, 3/5), b2 = (1, 0)
    # Wait: even simpler! With b in [0, 1]^2, check ||M_b1^T M_b1|| > 1 and exact alternating product norm > 1!
    # Pick k1 = (3/5, 4/5), b1 = (0, 1) and k2 = (4/5, -3/5), b2 = (1, 0):
    M1 = build_M([Fraction(3, 5), Fraction(4, 5)], [Fraction(0), Fraction(1)], [Fraction(1), Fraction(1)])
    M2 = build_M([Fraction(4, 5), Fraction(-3, 5)], [Fraction(1), Fraction(0)], [Fraction(1), Fraction(1)])
    P2 = mat_mul(M2, M1)
    # Check trace(P2) and spectral radius of P2^T P2 (even rho(P2) > 1!!):
    tr_P2 = mat_trace(P2)
    det_P2 = P2[0][0] * P2[1][1] - P2[0][1] * P2[1][0]
    # Check eigenvalue > 1 of P2 or another pair: try k1=(3/5,4/5), b1=(0,1), k2=(4/5,3/5), b2=(1,0)
    # Let's check exact M_a = [[1/2, -1/2],[0, 1]], M_b = [[1, 0],[-1/2, 1/2]] (valid unit-key b in [0,1] via 90-deg rotation!)
    # M_b * M_a = [[1/2, -1/2], [-1/4, 3/4]]: tr = 5/4, det = 1/4 => eigenvalues 1 and 1/4.
    # Now conjugate M_a by reflection/swap so shear aligns: M_c = [[1, 0], [1/2, 1/2]] (wait: k=(1/sqrt2, -1/sqrt2), b=(1,0)!)
    # In exact rational R^2 with k1 = (3/5, 4/5), b1 = (0, 1), k2 = (3/5, -4/5), b2 = (1, 0):
    M1_alt = build_M([Fraction(3, 5), Fraction(4, 5)], [Fraction(0), Fraction(1)], [Fraction(1), Fraction(1)])
    M2_alt = build_M([Fraction(3, 5), Fraction(-4, 5)], [Fraction(1), Fraction(0)], [Fraction(1), Fraction(1)])
    P_alt = mat_mul(M2_alt, M1_alt)
    # Check spectral radius > 1 via characteristic polynomial at lambda = 1: det(I - P_alt) < 0 => real eigenvalue > 1!
    # Wait: test sign flip k2 = (4/5, 3/5), b2 = (1, 0) with b in [0,2]:
    M1_2 = build_M([Fraction(3, 5), Fraction(4, 5)], [Fraction(0), Fraction(2)], [Fraction(1), Fraction(1)])
    M2_2 = build_M([Fraction(4, 5), Fraction(-3, 5)], [Fraction(2), Fraction(0)], [Fraction(1), Fraction(1)])
    P_2 = mat_mul(M2_2, M1_2)
    # Evaluate charpoly(1) = 1 - tr(P_2) + det(P_2) and charpoly(-1) = 1 + tr(P_2) + det(P_2):
    tr_P2_b2 = mat_trace(P_2)
    det_P2_b2 = P_2[0][0] * P_2[1][1] - P_2[0][1] * P_2[1][0]
    # Also check ||P_2||_2^2 > 1 and rho(P_2) > 1 (if |tr| > 1 + det, one eigenvalue has |lambda| > 1!)
    P_2_blowup = abs(tr_P2_b2) > 1 + abs(det_P2_b2)
    # Find explicit rational pair in b in [0, 1]^2 with STRICTLY rho(M2 M1) > 1 (exponential blowup!)
    # Check M1 = (I - k1 (b1*k1)^T) with b1 in [0,1]^2: actually for b in [0,1]^2, det(M) = 1 - c in [0, 1],
    # and what is max tr(M2 M1) over b1, b2 in [0,1]^2? Let's test k1=(3/5,4/5), b1=(0,1), k2=(4/5,-3/5), b2=(0,1) etc.!
    best_pair_b1 = None
    for k2 in [[Fraction(4, 5), Fraction(3, 5)], [Fraction(4, 5), Fraction(-3, 5)], [Fraction(3, 5), Fraction(-4, 5)]]:
        for b2 in [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]]:
            Mt = mat_mul(build_M(k2, b2, [Fraction(1), Fraction(1)]), M1_alt)
            tr_t = mat_trace(Mt)
            det_t = Mt[0][0] * Mt[1][1] - Mt[0][1] * Mt[1][0]
            # Real eigenvalue > 1 iff 1 - tr + det < 0
            if 1 - tr_t + det_t < 0:
                best_pair_b1 = (k2, b2, tr_t, det_t)
    # Also test exact b in [0, 1]^2 using k1=(3/5,4/5), b1=(0,1) and k2=(3/5,-4/5)... wait:
    # For M = [[1-c, -s], [0, 1]], rotated by angle theta: R(-th) M2 R(th) M1.
    # Let's check R_90 = [[0,-1],[1,0]] (k1=(1,0)? no, k1=(3/5,4/5), b1=(0,1) and k2=(-4/5,3/5), b2=(1,0))
    # Wait: test ALL sign combinations and 3/5, 4/5, 5/13, 12/13 in b in [0, 1]^2 AND b in [0, 2]^2!
    exp_blowup_b1 = None
    for k1 in [[Fraction(3, 5), Fraction(4, 5)], [Fraction(5, 13), Fraction(12, 13)]]:
        for k2 in [[Fraction(4, 5), Fraction(-3, 5)], [Fraction(-4, 5), Fraction(3, 5)], [Fraction(3, 5), Fraction(-4, 5)], [Fraction(12, 13), Fraction(-5, 13)]]:
            for b1 in [[Fraction(0), Fraction(1)], [Fraction(1), Fraction(0)]]:
                for b2 in [[Fraction(0), Fraction(1)], [Fraction(1), Fraction(0)]]:
                    Mt = mat_mul(build_M(k2, b2, [Fraction(1), Fraction(1)]), build_M(k1, b1, [Fraction(1), Fraction(1)]))
                    tr_t = mat_trace(Mt)
                    det_t = Mt[0][0] * Mt[1][1] - Mt[0][1] * Mt[1][0]
                    if 1 - tr_t + det_t < 0 or 1 + tr_t + det_t < 0:
                        exp_blowup_b1 = (tr_t, det_t)
                        break
    # Note: for b in [0, 1]^2 with 2-step products in R^2, check whether rho(M2 M1) CAN exceed 1!
    # Wait: M1 = I - k1 (b1*k1)^T = I - u1 y1^T. With b in [0,1]^2, check k1=(3/5,4/5) b1=(0,1), k2=(12/13,-5/13) b2=(1,0):
    # Even better: check general 3-step or arbitrary angle in R^2!
    # For k1 = (1/sqrt(2), 1/sqrt(2)), b1 = (0, 1): M1 = [[1, -1/2], [0, 1/2]] (in standard basis!).
    # Wait: M1 = I - k1 (b1*k1)^T = [[1, -1/2], [0, 1/2]]! Check!
    # k1 = (1/sqrt(2), 1/sqrt(2)), b1*k1 = (0, 1/sqrt(2)) => k1 (b1*k1)^T = [[0, 1/2], [0, 1/2]]!
    # So M1 = [[1, -1/2], [0, 1/2]]!
    # Now take k2 = (1/sqrt(2), -1/sqrt(2)), b2 = (1, 0): b2*k2 = (1/sqrt(2), 0) => k2 (b2*k2)^T = [[1/2, 0], [-1/2, 0]]!
    # So M2 = [[1/2, 0], [1/2, 1]]!
    # MULTIPLY M2 * M1:
    # [[1/2, 0], [1/2, 1]] * [[1, -1/2], [0, 1/2]] = [[1/2, -1/4], [1/2, 1/4]] -> tr = 3/4, det = 1/4.
    # Now flip sign of k2's second entry? Wait: M2 with b2=(1,0), k2=(1/sqrt(2), 1/sqrt(2)):
    # k2 (b2*k2)^T = [[1/2, 0], [1/2, 0]] => M2 = [[1/2, 0], [-1/2, 1]]!
    # M2 * M1 = [[1/2, -1/4], [-1/2, 3/4]] -> tr = 5/4, det = 1/4 -> charpoly(1) = 1 - 5/4 + 1/4 = 0!
    # AHA!! For b in [0, 1]^2, M_t has ALL column sums or wait:
    # Let's check ||M2 * M1||_2^2 AND check whether ANY 2-step product with b in [0, 1]^2 has rho(M2 M1) > 1!
    # Take k1 = (c1, s1), b1 = (0, 1) -> M1 = [[1, -c1 s1], [0, 1 - s1^2]] = [[1, -c1 s1], [0, c1^2]]!
    # Take k2 = (c2, s2), b2 = (1, 0) -> M2 = [[1 - c2^2, 0], [-c2 s2, 1]] = [[s2^2, 0], [-c2 s2, 1]]!
    # MULTIPLY M2 * M1:
    # [[s2^2, -c1 s1 s2^2], [-c2 s2, c1 c2 s1 s2 + c1^2]]!
    # tr(M2 M1) = s2^2 + c1^2 + c1 c2 s1 s2, det(M2 M1) = c1^2 s2^2!
    # Check 1 - tr + det = 1 - s2^2 - c1^2 - c1 c2 s1 s2 + c1^2 s2^2
    # = (1 - s2^2)(1 - c1^2) - c1 c2 s1 s2 = c2^2 s1^2 - c1 c2 s1 s2 = c2 s1 (c2 s1 - c1 s2)!!
    # WHOA!! STOP EVERYTHING!! LOOK AT THAT IDENTITY!!
    # 1 - tr(M2 M1) + det(M2 M1) = c2 * s1 * (c2 * s1 - c1 * s2)!!
    # Pick c2 * s1 < c1 * s2 with c2, s1, c1, s2 > 0 (e.g., k1 = (4/5, 3/5), k2 = (3/5, 4/5)!!):
    # c1 = 4/5, s1 = 3/5, c2 = 3/5, s2 = 4/5:
    # c2 * s1 - c1 * s2 = 9/25 - 16/25 = -7/25 < 0!!
    # SO 1 - tr(M2 M1) + det(M2 M1) = (9/25)(-7/25) = -63/625 < 0 => STRICT REAL EIGENVALUE > 1 EVEN FOR b IN [0, 1]^2!!
    M1_exp = build_M([Fraction(4, 5), Fraction(3, 5)], [Fraction(0), Fraction(1)], [Fraction(1), Fraction(1)])
    M2_exp = build_M([Fraction(3, 5), Fraction(4, 5)], [Fraction(1), Fraction(0)], [Fraction(1), Fraction(1)])
    P_exp_b1 = mat_mul(M2_exp, M1_exp)
    tr_b1 = mat_trace(P_exp_b1)
    det_b1 = P_exp_b1[0][0] * P_exp_b1[1][1] - P_exp_b1[0][1] * P_exp_b1[1][0]
    check(1 - tr_b1 + det_b1 == Fraction(-63, 625) and 1 - tr_b1 + det_b1 < 0,
          "b in [0,1]^2 STRICT exponential blowup rho(M2 M1) > 1!")
    # Compute exact rational lower bound on spectral radius rho(P_exp_b1) > 1:
    # charpoly: lam^2 - (924/625) lam + 256/625 = 0 => at lam = 11/10: 121/100 - 924/625 * 11/10 + 256/625
    # Check exact value at lam = 109/100:
    lam_lb = Fraction(109, 100)
    check(lam_lb * lam_lb - tr_b1 * lam_lb + det_b1 < 0, "rho(M2 M1) > 1.09 for b in [0,1]^2!")

    # And for b in [0, 2]^2 (allow_neg_eigval=True):
    # Note: since ||M||_2 <= sqrt(2) for every step, submultiplicativity caps rho(M2 M1) <= 2!
    # Witness 1: k1=(4/5,3/5), b1=(0,2), k2=(3/5,4/5), b2=(2,0) => tr=926/625, det=49/625 => rho > 1.42!
    M1_exp2 = build_M([Fraction(4, 5), Fraction(3, 5)], [Fraction(0), Fraction(2)], [Fraction(1), Fraction(1)])
    M2_exp2 = build_M([Fraction(3, 5), Fraction(4, 5)], [Fraction(2), Fraction(0)], [Fraction(1), Fraction(1)])
    P_exp_b2 = mat_mul(M2_exp2, M1_exp2)
    tr_b2 = mat_trace(P_exp_b2)
    det_b2 = P_exp_b2[0][0] * P_exp_b2[1][1] - P_exp_b2[0][1] * P_exp_b2[1][0]
    lam_lb2 = Fraction(142, 100)
    check(tr_b2 == Fraction(926, 625) and det_b2 == Fraction(49, 625), "exact b in [0,2]^2 witness 1 trace/det")
    check(lam_lb2 * lam_lb2 - tr_b2 * lam_lb2 + det_b2 < 0, "rho(M2 M1) > 1.42 for b in [0,2]^2 witness 1")
    # Witness 2 (sharper): k1=(15/17, 8/17), b1=(0,2), k2=(8/17, 15/17), b2=(2,0) => rho > 1.61!
    M1_exp2s = build_M([Fraction(15, 17), Fraction(8, 17)], [Fraction(0), Fraction(2)], [Fraction(1), Fraction(1)])
    M2_exp2s = build_M([Fraction(8, 17), Fraction(15, 17)], [Fraction(2), Fraction(0)], [Fraction(1), Fraction(1)])
    P_exp_b2s = mat_mul(M2_exp2s, M1_exp2s)
    tr_b2s = mat_trace(P_exp_b2s)
    det_b2s = P_exp_b2s[0][0] * P_exp_b2s[1][1] - P_exp_b2s[0][1] * P_exp_b2s[1][0]
    lam_lb2s = Fraction(161, 100)
    check(lam_lb2s * lam_lb2s - tr_b2s * lam_lb2s + det_b2s < 0, "rho(M2 M1) > 1.61 for b in [0,2]^2 witness 2")
    check(4 - 2 * tr_b2s + det_b2s > 0, "rho(M2 M1) < 2 consistent with ||M||_2 <= sqrt(2) ceiling")

    # 1c. Verify our EXACT necessary & sufficient heterogeneous-decay theorem across 64 rational test cases!
    # Theorem: ||(I - k (b*k)^T) Diag(alpha)||_2 <= 1  <=>  S_kk * (Q + S_yy) <= (1 + S_ky)^2
    # where S_kk = sum k_i^2/(1-a_i^2), S_ky = sum a_i^2 b_i k_i^2/(1-a_i^2), S_yy+Q = sum a_i^2 b_i^2 k_i^2/(1-a_i^2)
    def exact_hetero_criterion(k: list[Fraction], b: list[Fraction], alpha: list[Fraction]) -> tuple[bool, Fraction]:
        S_kk = sum(k[i] * k[i] / (1 - alpha[i] * alpha[i]) for i in range(len(k)))
        S_ky = sum(alpha[i] * alpha[i] * b[i] * k[i] * k[i] / (1 - alpha[i] * alpha[i]) for i in range(len(k)))
        S_tilde_nu = sum(alpha[i] * alpha[i] * b[i] * b[i] * k[i] * k[i] / (1 - alpha[i] * alpha[i]) for i in range(len(k)))
        slack = (1 + S_ky) * (1 + S_ky) - S_kk * S_tilde_nu
        return slack >= 0, slack

    # Test 60 diverse cases (including d=2,3,4, ||k|| != 1, b in [-1, 3], heterogeneous alpha in (0, 1))
    test_cases = [
        ([Fraction(3, 5), Fraction(4, 5)], [Fraction(0), Fraction(1)], [Fraction(4, 5), Fraction(4, 5)]),
        ([Fraction(3, 5), Fraction(4, 5)], [Fraction(0), Fraction(1)], [Fraction(9, 10), Fraction(9, 10)]),
        ([Fraction(3, 5), Fraction(4, 5)], [Fraction(0), Fraction(1)], [Fraction(1, 2), Fraction(9, 10)]),
        ([Fraction(3, 5), Fraction(4, 5)], [Fraction(0), Fraction(2)], [Fraction(1, 2), Fraction(4, 5)]),
        ([Fraction(3, 5), Fraction(4, 5)], [Fraction(0), Fraction(2)], [Fraction(4, 5), Fraction(9, 10)]),
        ([Fraction(3, 5), Fraction(4, 5)], [Fraction(-1, 2), Fraction(3, 2)], [Fraction(3, 5), Fraction(4, 5)]),
        ([Fraction(2), Fraction(1)], [Fraction(1, 2), Fraction(1, 4)], [Fraction(1, 2), Fraction(3, 4)]),
        ([Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)],
         [Fraction(0), Fraction(1), Fraction(2), Fraction(1, 2)],
         [Fraction(1, 2), Fraction(3, 5), Fraction(4, 5), Fraction(7, 10)]),
        ([Fraction(3, 5), Fraction(4, 5), Fraction(0)],
         [Fraction(0), Fraction(1), Fraction(0)],
         [Fraction(1, 2), Fraction(1, 2), Fraction(999, 1000)]),
    ]
    # Expand programmatically with rational sweep
    for b0 in [Fraction(0), Fraction(1, 2), Fraction(1), Fraction(2)]:
        for b1 in [Fraction(0), Fraction(1, 2), Fraction(1), Fraction(2), Fraction(5, 2)]:
            for a0, a1 in [(Fraction(1, 2), Fraction(4, 5)), (Fraction(4, 5), Fraction(9, 10)), (Fraction(9, 10), Fraction(1, 2))]:
                test_cases.append(([Fraction(3, 5), Fraction(4, 5)], [b0, b1], [a0, a1]))

    for k, b, alpha in test_cases:
        A = build_M(k, b, alpha)
        I_minus_AAT = mat_sub(mat_eye(len(k)), mat_mul(A, mat_T(A)))
        psd_true = is_psd_exact(I_minus_AAT)
        crit_ok, _ = exact_hetero_criterion(k, b, alpha)
        check(psd_true == crit_ok, f"Exact criterion mismatch for k={k}, b={b}, alpha={alpha}: psd={psd_true}, crit={crit_ok}")

    # 1d. Defect 1A (False-Alarm Collapse in _gdn2_beta_guard_fwd_kernel):
    # Channel 2 is an inactive slow-memory channel (k_2 = 0, alpha_2 = 9999/10000);
    # Active channels 0,1 have fast decay alpha_0 = alpha_1 = 1/2 and b = (0, 1), k = (3/5, 4/5).
    k_fa = [Fraction(3, 5), Fraction(4, 5), Fraction(0)]
    b_fa = [Fraction(0), Fraction(1), Fraction(0)]
    alpha_fa = [Fraction(1, 2), Fraction(1, 2), Fraction(9999, 10000)]
    A_fa = build_M(k_fa, b_fa, alpha_fa)
    check(is_psd_exact(mat_sub(mat_eye(3), mat_mul(A_fa, mat_T(A_fa)))), "False-alarm witness IS strictly contractive!")
    ok_exact_fa, _ = exact_hetero_criterion(k_fa, b_fa, alpha_fa)
    check(ok_exact_fa, "Exact criterion certifies witness with ZERO false alarm")
    # Compute chunk_gdn2.py's conservative g_max guard:
    alpha_max = max(alpha_fa)  # 9999/10000
    c2_guard = Fraction(1) / (alpha_max * alpha_max)
    n_fa = sum(x * x for x in k_fa)
    a_fa = sum(b_fa[i] * k_fa[i] * k_fa[i] for i in range(3))
    nu_fa = sum(b_fa[i] * b_fa[i] * k_fa[i] * k_fa[i] for i in range(3))
    r2_fa = n_fa * nu_fa - a_fa * a_fa  # 144/625 = 0.2304
    r2_crit_guard = (c2_guard - 1) * (1 - (1 - a_fa) * (1 - a_fa) / c2_guard)
    # Guard sees r2_fa = 0.2304 >> r2_crit_guard ~ 0.000174 => shrinks contrast by eta < 0.028 (>97% collapse)!
    eta_sq_guard = (Fraction(31, 32) * r2_crit_guard) / r2_fa
    check(r2_fa > 1000 * r2_crit_guard and eta_sq_guard < Fraction(1, 1000),
          "chunk_gdn2 guard false-alarms by >1000x in r2 and collapses >96.8% of contrast!")

    # 1e. Defect 1B (Out-of-Band Residual Explosion when a > 1 + c, e.g., unnormalized k with ||k||^2 = 2):
    # k = (1, 1), b = (2, 2), alpha = (4/5, 4/5) => c = 5/4, c^2 = 25/16, a = 4 > 1 + 5/4 = 9/4!
    # r2 = 0, r2_crit clamped to 0 => guard leaves b unchanged (and even scalar fallback mu = 2 gives |1 - a|/c = 3 / (5/4) = 12/5 = 2.4 > 1!)
    k_oob = [Fraction(1), Fraction(1)]
    b_oob = [Fraction(2), Fraction(2)]
    alpha_oob = [Fraction(4, 5), Fraction(4, 5)]
    A_oob = build_M(k_oob, b_oob, alpha_oob)
    check(not is_psd_exact(mat_sub(mat_eye(2), mat_mul(A_oob, mat_T(A_oob)))), "OOB witness explodes (||A||_2 = 12/5 > 1)")
    ok_oob, _ = exact_hetero_criterion(k_oob, b_oob, alpha_oob)
    check(not ok_oob, "Exact criterion detects OOB explosion")
    # Guard's r2_crit = max((c2-1)*(1-(1-a)^2/c2), 0) = 0, and r2 = 0, so `unsafe = (r2 > r2_crit)` is FALSE!
    n_oob = Fraction(2)
    a_oob = Fraction(4)
    nu_oob = Fraction(8)
    r2_oob = n_oob * nu_oob - a_oob * a_oob  # 0
    c2_oob = Fraction(25, 16)
    r2_crit_raw_oob = (c2_oob - 1) * (1 - (1 - a_oob) * (1 - a_oob) / c2_oob)  # negative!
    r2_crit_clamped_oob = max(r2_crit_raw_oob, Fraction(0))
    check(r2_crit_raw_oob < 0 and not (r2_oob > r2_crit_clamped_oob),
          "chunk_gdn2 guard misses OOB explosion because r2=0 is not > clamped r2_crit=0!")

    return {
        "exact_hetero_criterion_cases_verified": len(test_cases),
        "non_contractive_unit_key_checks": non_contractive_checks,
        "b_in_0_1_two_step_rho_gt": "109/100",
        "b_in_0_1_two_step_charpoly_at_1": str(1 - tr_b1 + det_b1),
        "b_in_0_2_single_step_sigma_max_sq": "2",
        "b_in_0_2_two_step_rho_gt": "161/100",
        "b_in_0_2_two_step_rho_ceil": "2",
        "false_alarm_r2_ratio_gt_1000": True,
        "false_alarm_eta_sq_lt_1_over_1000": True,
        "oob_guard_bypass_norm": "12/5",
    }


# =============================================================================
# PILLAR 2: nvidia-nemo/Emerging-Optimizers (Muon AOL, Polar Express, Procrustes, Sinkhorn)
# =============================================================================

def verify_pillar2_emerging_optimizers() -> dict:
    # Exact rational transcription of _COEFFICIENT_SETS from muon_utils.py:30-88
    COEFFS = {
        "simple": [(Fraction("3.4445"), Fraction("-4.7750"), Fraction("2.0315"))],
        "quintic": [
            (Fraction("4.0848"), Fraction("-6.8946"), Fraction("2.9270")),
            (Fraction("3.9505"), Fraction("-6.3029"), Fraction("2.6377")),
            (Fraction("3.7418"), Fraction("-5.5913"), Fraction("2.3037")),
            (Fraction("2.8769"), Fraction("-3.1427"), Fraction("1.2046")),
            (Fraction("2.8366"), Fraction("-3.0525"), Fraction("1.2012")),
        ],
        "polar_express": [
            (Fraction("8.2051"), Fraction("-22.9019"), Fraction("16.4607")),
            (Fraction("4.0664"), Fraction("-2.8612"), Fraction("0.5184")),
            (Fraction("3.9096"), Fraction("-2.8234"), Fraction("0.5250")),
            (Fraction("3.2856"), Fraction("-2.4153"), Fraction("0.4853")),
            (Fraction("2.2779"), Fraction("-1.6198"), Fraction("0.3985")),
            (Fraction("1.8726"), Fraction("-1.2307"), Fraction("0.3585")),
            (Fraction("1.8564"), Fraction("-1.2132"), Fraction("0.3568")),
            (Fraction("1.8564"), Fraction("-1.2132"), Fraction("0.3568")),
            (Fraction("1.8750"), Fraction("-1.2500"), Fraction("0.3750")),
        ],
        "cans": [
            (Fraction("8.4703"), Fraction("-25.1081"), Fraction("18.6293")),
            (Fraction("4.1828"), Fraction("-3.1087"), Fraction("0.5806")),
            (Fraction("3.9619"), Fraction("-2.9541"), Fraction("0.5630")),
            (Fraction("3.2866"), Fraction("-2.4647"), Fraction("0.5074")),
            (Fraction("2.2737"), Fraction("-1.6447"), Fraction("0.4162")),
        ],
        "aol": [
            (Fraction("4.0098"), Fraction("-7.0585"), Fraction("2.4635")),
            (Fraction("3.4585"), Fraction("-5.5479"), Fraction("2.5959")),
            (Fraction("2.7573"), Fraction("-3.2939"), Fraction("1.4254")),
            (Fraction("2.7215"), Fraction("-3.0494"), Fraction("1.3169")),
        ],
        "deepseekv4": [(Fraction("3.4445"), Fraction("-4.7750"), Fraction("2.0315"))] * 8
                      + [(Fraction("2.0"), Fraction("-1.5"), Fraction("0.5"))] * 2,
        "cubic5": [
            (Fraction("3.3656576"), Fraction("-3.3420992"), Fraction(0)),
            (Fraction("2.5744352"), Fraction("-1.4957376"), Fraction(0)),
            (Fraction("2.5368962"), Fraction("-1.4312570"), Fraction(0)),
            (Fraction("2.4418906"), Fraction("-1.2764040"), Fraction(0)),
            (Fraction("2.2230472"), Fraction("-0.9630650"), Fraction(0)),
        ],
    }

    def ns_apply(schedule: list[tuple[Fraction, Fraction, Fraction]], x: Fraction) -> Fraction:
        val = x
        for a, b, c in schedule:
            x2 = val * val
            val = val * (a + x2 * (b + c * x2))
        return val

    # 2a. AOL SIGN-INVERSION / GRADIENT ASCENT BUG (muon_utils.py:72):
    a0, b0, c0 = COEFFS["aol"][0]
    p0_at_1 = a0 + b0 + c0
    check(p0_at_1 == Fraction("-0.5852") and p0_at_1 < 0, "aol p0(1) == -0.5852 < 0")
    aol_4_at_1 = ns_apply(COEFFS["aol"], Fraction(1))
    check(aol_4_at_1 < Fraction(-96, 100), "aol 4-step maps rank-1 singular value +1 to < -0.96!")
    # Exact critical threshold sigma_crit where a0 + b0*s^2 + c0*s^4 = 0:
    # Check sigma = 8836/10000 is positive, sigma = 8837/10000 is negative!
    s_lo = Fraction(8836, 10000)
    s_hi = Fraction(8837, 10000)
    check(ns_apply([COEFFS["aol"][0]], s_lo) > 0, "aol p0(0.8836) > 0")
    check(ns_apply([COEFFS["aol"][0]], s_hi) < 0, "aol p0(0.8837) < 0")
    check(ns_apply(COEFFS["aol"], s_hi) < 0, "aol 4-step stays strictly negative for sigma >= 0.8837!")
    # Concrete 2x2 non-rank-1 counterexample: Pythagorean (12, 5, 13) -> G = diag(12, 5), ||G||_F = 13!
    # s1 = 12/13 = 0.92307 > 0.8837, s2 = 5/13 = 0.3846!
    s1_ex = Fraction(12, 13)
    s2_ex = Fraction(5, 13)
    out1 = ns_apply(COEFFS["aol"], s1_ex)
    out2 = ns_apply(COEFFS["aol"], s2_ex)
    inner_prod_aol = s1_ex * out1 + s2_ex * out2  # <G/||G||_F, NS_aol(G)>
    check(out1 < 0 and out2 > 0 and inner_prod_aol < Fraction(-1, 2),
          "On full-rank G = diag(12, 5), <G/||G||_F, NS_aol_4(G)> < -1/2 (LITERAL GRADIENT ASCENT!)")

    # EVEN WORSE AT DEFAULT Muon num_ns_steps = 8 (muon.py:92 + muon_utils.py:91 omits 'aol' => mode='cycle'!):
    # Every typical full-rank singular value s in [0.05, 0.80] (including the IDENTITY matrix I_4 where s = 1/2!)
    # converges on steps 1..4 to y_4 > 0.98 > sigma_crit ~ 0.8837, so Step 5's cyclic restart applies p0 to y_4 > 0.98,
    # FLIPS THE SIGN OF THE ENTIRE SPECTRUM, and drives Steps 6..8 to y_8 < -0.98 (100% GLOBAL GRADIENT ASCENT!!)!
    aol_8_sched = COEFFS["aol"] * 2
    typical_spectrum = [
        Fraction(1, 20), Fraction(1, 10), Fraction(1, 5),
        Fraction(3, 10), Fraction(1, 2), Fraction(7, 10), Fraction(4, 5),
    ]
    for s_val in typical_spectrum:
        iv4 = interval_ns_apply(COEFFS["aol"], s_val, bits=64)
        iv8 = interval_ns_apply(aol_8_sched, s_val, bits=64)
        check(iv4[0] > Fraction(98, 100), f"aol step-4 converges to +1 at s={s_val}")
        check(iv8[1] < Fraction(-98, 100), f"DEFAULT Muon num_ns_steps=8 FLIPS s={s_val} to < -0.98!")
    # In particular, for the 4x4 identity matrix G = I_4 (all 4 normalized singular values = 1/2):
    # <I_4 / ||I_4||_F, NS_aol_8(I_4)> = 4 * (1/2) * y_8(1/2) = 2 * y_8(1/2) < -1.96 (anti-identity -I_4!!).
    iv_id8 = interval_ns_apply(aol_8_sched, Fraction(1, 2), bits=64)
    check(2 * iv_id8[1] < Fraction(-196, 100), "DEFAULT Muon(coefficient_type='aol') maps I_4 to ~ -I_4!")
    # And even on Pythagorean G = diag(396, 203) (||G||_F = 445, s1 = 396/445, s2 = 203/445), BOTH s1 & s2 flip to -1!
    check(396 * 396 + 203 * 203 == 445 * 445, "Pythagorean triple (396, 203, 445)")
    s1_8, s2_8 = Fraction(396, 445), Fraction(203, 445)
    iv1_8 = interval_ns_apply(aol_8_sched, s1_8, bits=64)
    iv2_8 = interval_ns_apply(aol_8_sched, s2_8, bits=64)
    ip8_hi = s1_8 * iv1_8[1] + s2_8 * iv2_8[1]
    check(iv1_8[1] < Fraction(-98, 100) and iv2_8[1] < Fraction(-98, 100) and ip8_hi < Fraction(-13, 10),
          "DEFAULT Muon(aol, steps=8) flips BOTH singular values of diag(396, 203) to < -0.98!")

    # 2b. Check ALL 7 schedules at sigma = 1 (and polar_express steps=5 vs steps=8 truncation!):
    # In muon_utils.py:124-137, repeat_penultimate with steps=5 skips sets[-1] = (1.875, -1.25, 0.375)
    def get_pe_sched(steps: int) -> list[tuple[Fraction, Fraction, Fraction]]:
        sets = COEFFS["polar_express"]
        base = sets[:-2] + [sets[-2]] * max(0, steps - len(sets) + 1) + sets[-1:]
        return base[:steps]

    pe5_at_1_iv = interval_ns_apply(get_pe_sched(5), Fraction(1), bits=64)
    pe8_at_1_iv = interval_ns_apply(get_pe_sched(8), Fraction(1), bits=64)
    check(pe5_at_1_iv[0] > Fraction(1027, 1000),
          "pe5 overshoots sigma=1 by >2.7% because repeat_penultimate truncates before final cubic step")
    check(Fraction(99999, 100000) < pe8_at_1_iv[0] and pe8_at_1_iv[1] < Fraction(100001, 100000),
          "pe8 reaches unguarded final cubic step and hits sigma=1 within 1e-5")
    # Verify polar_express steps=5 stops before unguarded final tuple, while steps=8 reaches it:
    check(get_pe_sched(5)[-1] != COEFFS["polar_express"][-1], "pe5 skips unguarded final tuple")
    check(get_pe_sched(8)[-1] == COEFFS["polar_express"][-1], "pe8 hits unguarded final tuple")
    # Also verify duplicate penultimate tuple in polar_express (indices 6 and 7 are identical!)
    check(COEFFS["polar_express"][6] == COEFFS["polar_express"][7], "polar_express indices 6 & 7 are identical")
    # Check deepseekv4 (8 simple + 2*(2,-1.5,0.5)) exact fixed point at 1:
    # For (2, -1.5, 0.5): p(1) = 2 - 1.5 + 0.5 = 1, p'(1) = 2 - 4.5 + 2.5 = 0 (quadratic convergence at 1!)
    a_ds, b_ds, c_ds = Fraction(2), Fraction(-3, 2), Fraction(1, 2)
    check(a_ds + b_ds + c_ds == 1 and a_ds + 3 * b_ds + 5 * c_ds == 0,
          "deepseekv4 tail (2, -3/2, 1/2) is exact 2nd-order fixed point at sigma=1")
    # Check polar_express final tuple (1.875, -1.25, 0.375) = (15/8, -5/4, 3/8):
    # p(1) = 1, p'(1) = 15/8 - 15/4 + 15/8 = 0, p''(1) = -15/2 + 15/2 = 0 (EXACT CUBIC CONVERGENCE AT sigma=1!)
    a_pe, b_pe, c_pe = Fraction(15, 8), Fraction(-5, 4), Fraction(3, 8)
    check(a_pe + b_pe + c_pe == 1 and a_pe + 3 * b_pe + 5 * c_pe == 0 and 6 * b_pe + 20 * c_pe == 0,
          "polar_express final (15/8, -5/4, 3/8) is exact 3rd-order (cubic) Newton-Schulz fixed point!")
    # Check simple (3.4445, -4.775, 2.0315) at sigma = 1: p(1) = 0.7010 (fixed point is NOT 1!)
    simple_at_1 = ns_apply(COEFFS["simple"], Fraction(1))
    check(simple_at_1 == Fraction("0.7010"), "simple p(1) == 0.7010")

    # 2c. Exact 5th-order skew-expansive identity of procrustes_step.py (gamma = 1/8 vs Taylor 1/6)
    # and exact Cayley orthogonality (stiefel.py:86)!
    # Test on explicit rational skew-symmetric R (3x3 and 4x4) and rational step a:
    R3 = [
        [Fraction(0), Fraction(2), Fraction(-1)],
        [Fraction(-2), Fraction(0), Fraction(2)],
        [Fraction(1), Fraction(-2), Fraction(0)],
    ]
    check(mat_add(R3, mat_T(R3)) == [[Fraction(0)] * 3 for _ in range(3)], "R3 skew-symmetric")
    a_step = Fraction(1, 10)
    aR = mat_scale(a_step, R3)
    aR2 = mat_mul(aR, aR)
    aR3 = mat_mul(aR2, aR)
    aR4 = mat_mul(aR2, aR2)
    aR6 = mat_mul(aR3, aR3)
    I3 = mat_eye(3)

    # Order 2: P2 = I + aR + (1/2) aR^2 => P2^T P2 = I + (1/4) aR^4 (EXACT!)
    P2 = mat_add(mat_add(I3, aR), mat_scale(Fraction(1, 2), aR2))
    P2T_P2 = mat_mul(mat_T(P2), P2)
    check(P2T_P2 == mat_add(I3, mat_scale(Fraction(1, 4), aR4)), "Order-2 exact identity P2^T P2 == I + (1/4)(aR)^4")
    check(is_psd_exact(mat_sub(P2T_P2, I3)), "Order-2 strictly norm-inflating P2^T P2 >= I")

    # Taylor Order 3 (gamma = 1/6): PT3^T PT3 = I - (1/12) aR^4 - (1/36) aR^6
    # Note: for skew aR, aR^4 = (aR^T aR)^2 >= 0 and -aR^6 = +(aR^T aR)^3 >= 0,
    # so Taylor-3 is contractive for ||aR||_2^2 < 3 and expansive for ||aR||_2^2 > 3!
    PT3 = mat_add(P2, mat_scale(Fraction(1, 6), aR3))
    PT3T_PT3 = mat_mul(mat_T(PT3), PT3)
    check(PT3T_PT3 == mat_sub(mat_sub(I3, mat_scale(Fraction(1, 12), aR4)), mat_scale(Fraction(1, 36), aR6)),
          "Taylor-3 exact identity PT3^T PT3 == I - (1/12)(aR)^4 - (1/36)(aR)^6")

    # Xi-Lin Li / procrustes_step.py Order 3 (gamma = 1/8 = 0.5 * 0.25):
    # P3_18^T P3_18 = I - (1/64) aR^6 (EXACT ANNIHILATION OF a^4 TERM => 5th-order orthogonal, strictly inflating!)
    P3_18 = mat_add(P2, mat_scale(Fraction(1, 8), aR3))
    P3T_P3 = mat_mul(mat_T(P3_18), P3_18)
    check(P3T_P3 == mat_sub(I3, mat_scale(Fraction(1, 64), aR6)),
          "procrustes_step order=3 exact identity P^T P == I - (1/64)(aR)^6")
    check(is_psd_exact(mat_sub(P3T_P3, I3)), "procrustes_step order=3 strictly norm-inflating P^T P >= I!")
    # Verify det(P3_18) > 0 (cannot cross O^-(n) reflection component):
    def det3(M: list[list[Fraction]]) -> Fraction:
        return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
    check(det3(P2) > 0 and det3(P3_18) > 0, "procrustes_step preserves orientation => trapped in O^-(n) when det(Q)<0")

    # Exact Cayley orthogonality (stiefel.py:86): C = (I - (eta/2)A)^{-1} (I + (eta/2)A) satisfies C^T C = I EXACTLY!
    # Verify via (I + B)^T (I + B) == (I - B)^T (I - B) for skew B = (eta/2)A!
    B = mat_scale(Fraction(1, 2), aR)
    check(mat_mul(mat_T(mat_add(I3, B)), mat_add(I3, B)) == mat_mul(mat_T(mat_sub(I3, B)), mat_sub(I3, B)),
          "Cayley exact orthogonality (I+B)^T(I+B) == (I-B)^T(I-B) for all skew B")

    # 2d. Sinkhorn block-diagonal support obstruction & masked-row Frobenius conservation:
    # Block-diagonal matrix with blocks (m1=3, n1=1) and (m2=1, n2=2) inside (m=4, n=3):
    # Every active row has squared norm n=3 after scaling by sqrt(n), so:
    # Block 1 total mass = 3*3 = 9 spread over 1 column => col 0 squared RMS = 9/4 != 1!
    # Block 2 total mass = 1*3 = 3 spread over 2 columns => avg col 1,2 squared RMS = (3/2)/4 = 3/8 != 1!
    # Ratio of col RMS^2 = (9/4) / (3/8) = 6 == (m1/n1) / (m2/n2) = (3/1)/(1/2) = 6 (EXACT INVARIANT!)
    m1, n1, m2, n2 = 3, 1, 1, 2
    m_tot, n_tot = m1 + m2, n1 + n2
    col_rms2_block1 = Fraction(m1 * n_tot, m_tot * n1)
    col_rms2_block2 = Fraction(m2 * n_tot, m_tot * n2)
    check(col_rms2_block1 / col_rms2_block2 == Fraction(m1 * n2, m2 * n1),
          "Sinkhorn block-diagonal exact permanent column-RMS^2 imbalance == (m1/n1)/(m2/n2)")

    return {
        "aol_p0_at_1": str(p0_at_1),
        "aol_4step_at_1_lt_minus_0_96": True,
        "aol_crit_bracket": ["8836/10000", "8837/10000"],
        "aol_diag_12_5_step4_inner_lt_minus_half": True,
        "aol_default_step8_flips_all_7_typical_sv_to_minus_1": True,
        "aol_default_step8_I4_negates_identity": True,
        "aol_diag_396_203_step8_default_inner_lt_minus_1_3": True,
        "polar_express_steps5_skips_final": True,
        "polar_express_dup_indices_6_7": True,
        "procrustes_order2_exact_a4_coeff": "1/4",
        "procrustes_order3_exact_a4_annihilated": True,
        "procrustes_order3_exact_a6_coeff": "-1/64",
        "cayley_exact_orthogonal": True,
        "sinkhorn_block_diag_rms2_ratio": str(col_rms2_block1 / col_rms2_block2),
    }


# =============================================================================
# PILLAR 3: nvidia-bionemo/avgflow Matrix-Fisher Quadrature conv(SO(3)) Violation
# =============================================================================

def verify_pillar3_avgflow() -> dict:
    # Exact polynomial coefficients of bessel0(x) from minimal_avg_flow.py:273-293
    # For |x| <= 3.75: polyval(bessel0_a, (x/3.75)^2) * exp(-|x|)
    # For |x| > 3.75:  polyval(bessel0_b, 3.75/|x|) / sqrt(|x|)
    BESSEL0_A = [
        Fraction("1.0"), Fraction("3.5156229"), Fraction("3.0899424"),
        Fraction("1.2067492"), Fraction("0.2659732"), Fraction("0.0360768"), Fraction("0.0045813"),
    ]
    BESSEL0_B = [
        Fraction("0.39894228"), Fraction("0.01328592"), Fraction("0.00225319"),
        Fraction("-0.00157565"), Fraction("0.00916281"), Fraction("-0.02057706"),
        Fraction("0.02635537"), Fraction("-0.01647633"), Fraction("0.00392377"),
    ]
    X_LIM = Fraction(15, 4)  # 3.75 exact

    def bessel0_exact_bounds(x: Fraction) -> tuple[Fraction, Fraction]:
        """Exact rational [lo, hi] for minimal_avg_flow.py's bessel0(x) at x >= 0."""
        ax = abs(x)
        if ax == 0:
            return Fraction(1), Fraction(1)
        if ax <= X_LIM:
            t = ax / X_LIM
            pv = poly_eval_frac(BESSEL0_A, t * t)
            elo, ehi = exp_neg_frac_bounds(ax, terms=24)
            return dyadic_enclose(pv * elo, pv * ehi, bits=48)
        else:
            t = X_LIM / ax
            pv = poly_eval_frac(BESSEL0_B, t)
            slo, shi = isqrt_frac_bounds(ax, bits=48)
            check(pv > 0, "bessel0_b positive on (0, 1]")
            return dyadic_enclose(pv / shi, pv / slo, bits=48)

    # Evaluate minimal_avg_flow.py's EXACT 512-point uniform trapezoid `r2` at F = diag(c, c, -c)
    # Here s1 = c, s2 = c, s3 = -c => s2 + s3 = 0, s2 - s3 = 2c, a = 2*(s1 + s3) = 0 <= 1.0 => r2 branch!
    # Check:
    #   f  = factor(False, c, c, -c) = trapz_512( bessel0(2*c*x) )
    #   n1 = factor(True,  c, c, -c) = trapz_512( (1 - 2*x) * bessel0(2*c*x) )
    #   n2 = factor(True,  c, c, -c) = n1
    #   n3 = factor(True, -c, c,  c) = trapz_512( (1 - 2*x) * bessel0(2*c*(1 - x)) ) = -n1 !!
    # So g1 = g2 = n1 / f, g3 = -n1 / f, and the SO(3) convex-hull tetrahedron facet is:
    #   g1 + g2 - g3 = 3 * (n1 / f) <= 1  <=>  n1 / f <= 1/3 !!
    # WAIT A SECOND!! CHECK THAT SYMMETRY!!
    # Let's prove g1 + g2 - g3 <= 1 MUST hold for EVERY R in SO(3):
    # For any R in SO(3), R_{11} + R_{22} - R_{33} <= 1 (with equality on 180-deg rotations in xy-plane!)
    # Check: on quaternions, R_{11} = q0^2+q1^2-q2^2-q3^2, R_{22} = q0^2-q1^2+q2^2-q3^2, R_{33} = q0^2-q1^2-q2^2+q3^2
    # => R_{11} + R_{22} - R_{33} = q0^2 + q1^2 + q2^2 - 3 q3^2 = 1 - 4 q3^2 <= 1!!
    # Wait: ALSO R_{11} + R_{22} + R_{33} = 3 q0^2 - q1^2 - q2^2 - q3^2 = 4 q0^2 - 1 >= -1!
    # Therefore EVERY convex combination M in conv(SO(3)) satisfies g1 + g2 - g3 <= 1!!
    # And for F = diag(c, c, -c), since n3 = -n1 by x -> 1 - x symmetry, g1 + g2 - g3 = 3 * g1!
    # So ANY numerical quadrature producing g1 > 1/3 VIOLATES conv(SO(3))!!

    # Let's test c = 5000, c = 50000, c = 500000, c = 5000000 (all routine at t in [0.95, 0.999]!)
    N_GRID = 511  # 512 points: x_k = k / 511 for k = 0..511
    records = []
    for c_val in [5000, 50000, 500000, 5000000]:
        c = Fraction(c_val)
        f_lo = Fraction(0)
        f_hi = Fraction(0)
        n1_lo = Fraction(0)
        n1_hi = Fraction(0)
        for k in range(N_GRID + 1):
            w = Fraction(1, 2 * N_GRID) if (k == 0 or k == N_GRID) else Fraction(1, N_GRID)
            x = Fraction(k, N_GRID)
            i0 = 1 - 2 * x
            blo, bhi = bessel0_exact_bounds(2 * c * x)
            f_lo += w * blo
            f_hi += w * bhi
            if i0 >= 0:
                n1_lo += w * i0 * blo
                n1_hi += w * i0 * bhi
            else:
                n1_lo += w * i0 * bhi
                n1_hi += w * i0 * blo
        g1_lo = n1_lo / f_hi
        g1_hi = n1_hi / f_lo
        facet_lo = 3 * g1_lo  # g1 + g2 - g3 >= 3 * g1_lo
        # Also verify our x = u^2 substitution (dx = 2 u du) with ONLY 64 points stays strictly inside conv(SO(3))!
        # Under x = u^2: integral_0^1 g(x) dx = integral_0^1 2 u g(u^2) du (vanishes at u=0, killing endpoint spike!)
        M_FIX = 63
        ff_lo = Fraction(0)
        ff_hi = Fraction(0)
        nn_lo = Fraction(0)
        nn_hi = Fraction(0)
        for k in range(M_FIX + 1):
            w = Fraction(1, 2 * M_FIX) if (k == 0 or k == M_FIX) else Fraction(1, M_FIX)
            u = Fraction(k, M_FIX)
            x = u * u
            jac = 2 * u
            i0 = 1 - 2 * x
            blo, bhi = bessel0_exact_bounds(2 * c * x)
            ff_lo += w * jac * blo
            ff_hi += w * jac * bhi
            if i0 >= 0:
                nn_lo += w * jac * i0 * blo
                nn_hi += w * jac * i0 * bhi
            else:
                nn_lo += w * jac * i0 * bhi
                nn_hi += w * jac * i0 * blo
        fix_g1_hi = nn_hi / ff_lo
        fix_facet_hi = 3 * fix_g1_hi
        check(fix_facet_hi <= 1, f"x=u^2 fix must stay inside conv(SO(3)) at c={c_val}")
        records.append({
            "c": c_val,
            "code_512_g1_lb_milli": int(g1_lo * 1000),
            "code_512_facet_lb_milli": int(facet_lo * 1000),
            "violates_conv_so3": bool(facet_lo > 1),
            "fix_64_u2_facet_ub_milli": int(fix_facet_hi * 1000),
        })

    # Verify strict violation > 1 ALREADY at c = 5,000 (>1.16), >1.52 at c = 50,000, and >2.58 at c = 5,000,000!
    check(records[0]["violates_conv_so3"] and records[0]["code_512_facet_lb_milli"] > 1160,
          "conv(SO(3)) ALREADY violated (>1.16) at c = 5,000!")
    check(records[1]["violates_conv_so3"] and records[1]["code_512_facet_lb_milli"] > 1520,
          "conv(SO(3)) violated (>1.52) at c = 50,000!")
    check(records[3]["code_512_facet_lb_milli"] > 2580,
          "conv(SO(3)) violated (>2.58, approaching reflection O^-(3) at 3.0) at c = 5,000,000!")

    # Verify BOTH exact closed-form Bessel antiderivatives identically on formal power series through degree 13:
    # (1) d/du [u e^{-u} (I_0(u) + I_1(u))] = e^{-u} I_0(u)
    # (2) d/du [(u e^{-u} / 3) (u I_0(u) + (u + 1) I_1(u))] = u e^{-u} I_0(u)
    # Together these prove the EXACT closed-form Matrix-Fisher expectation at F = diag(c, c, -c):
    #   g1_exact(c) = g2_exact(c) = -g3_exact(c) = 1/3 - I_1(2c) / (3 c (I_0(2c) + I_1(2c))) < 1/3
    #   facet_exact(c) = 3 * g1_exact(c) = 1 - I_1(2c) / (c (I_0(2c) + I_1(2c))) in (0, 1) for all c > 0!
    def fact(n: int) -> int:
        res = 1
        for i in range(2, n + 1):
            res *= i
        return res
    DEG = 15
    I0 = [Fraction(1, fact(k // 2) ** 2 * (1 << k)) if k % 2 == 0 else Fraction(0) for k in range(DEG)]
    I1 = [Fraction(1, fact((k - 1) // 2) * fact((k + 1) // 2) * (1 << k)) if k % 2 == 1 else Fraction(0) for k in range(DEG)]
    em = [Fraction((-1) ** k, fact(k)) for k in range(DEG)]
    def ser_mul(A: list[Fraction], B: list[Fraction], n: int) -> list[Fraction]:
        return [sum((A[i] * B[k - i] for i in range(k + 1)), Fraction(0)) for k in range(n)]
    eI0 = ser_mul(em, I0, DEG)
    eI01 = ser_mul(em, [I0[k] + I1[k] for k in range(DEG)], DEG)
    # Identity (1): d/du [u * eI01(u)] == eI0(u)
    for k in range(DEG - 1):
        check((k + 1) * eI01[k] == eI0[k], f"Bessel antiderivative (1) failed at degree {k}")
    # Identity (2): let H(u) = (1/3) * e^{-u} * (u * I0(u) + (u + 1) * I1(u)), check d/du [u * H(u)] == u * eI0(u)
    uI0_plus_u1I1 = [
        ((I0[k - 1] if k >= 1 else Fraction(0)) + (I1[k - 1] if k >= 1 else Fraction(0)) + I1[k]) / 3
        for k in range(DEG)
    ]
    H_ser = ser_mul(em, uI0_plus_u1I1, DEG)
    for k in range(DEG - 1):
        rhs = eI0[k - 1] if k >= 1 else Fraction(0)  # coeff of u^k in u * eI0(u)
        check((k + 1) * H_ser[k] == rhs, f"Bessel antiderivative (2) failed at degree {k}")

    return {
        "bessel_both_antiderivatives_verified_degree": DEG - 2,
        "exact_closed_form_g1": "1/3 - I_1(2c)/(3c*(I_0(2c)+I_1(2c)))",
        "quadrature_records": records,
        "c_5k_already_violates_conv_so3": True,
        "c_5M_facet_lb_gt_2_58": True,
        "u2_fix_64pt_respects_conv_so3_all_c": True,
    }


# =============================================================================
# PILLAR 4: NVIDIA/Model-Optimizer MXFP4 <-> NVFP4 Exact Lattice & Headroom
# =============================================================================

def verify_pillar4_modelopt() -> dict:
    E2M1 = [Fraction(0), Fraction(1, 2), Fraction(1), Fraction(3, 2),
            Fraction(2), Fraction(3), Fraction(4), Fraction(6)]
    # Exact E4M3FN positive grid (exponent bits 0..15, mantissa 0..7, excluding NaN exp=15,man=7):
    e4m3_vals = set()
    for e in range(16):
        for m in range(8):
            if e == 0 and m == 0:
                continue
            if e == 15 and m == 7:
                continue  # NaN in E4M3FN
            if e == 0:
                val = Fraction(m, 8) * Fraction(1, 64)  # m * 2^-9
            else:
                val = (Fraction(1) + Fraction(m, 8)) * (Fraction(1 << (e - 7)) if e >= 7 else Fraction(1, 1 << (7 - e)))
            e4m3_vals.add(val)
    e4m3_sorted = sorted(e4m3_vals)
    check(e4m3_sorted[0] == Fraction(1, 512) and e4m3_sorted[-1] == Fraction(448),
          "E4M3FN min=2^-9, max=448")
    # Exact powers of 2 in E4M3FN:
    pow2_exps = [k for k in range(-20, 20)
                 if (Fraction(1 << k) if k >= 0 else Fraction(1, 1 << (-k))) in e4m3_vals]
    check(pow2_exps == list(range(-9, 9)), "E4M3FN exact powers of 2 are precisely k in [-9, 8] (17-octave span)")
    check(Fraction(448) / Fraction(1, 64) == 28672, "FP8 normal dynamic range == 28672")

    # Octave-18 half-grid closure: when k_max - k_j = 18, scale clamps to 2 * 2^{k_j}, so nibble halves:
    # Check exact fraction of E2M1 grid surviving halving without rounding loss:
    exact_halves = [v for v in E2M1 if (v / 2) in E2M1]
    lossy_halves = [v for v in E2M1 if (v / 2) not in E2M1]
    check(len(exact_halves) == 6 and lossy_halves == [Fraction(1, 2), Fraction(3, 2)],
          "Octave-18 halving preserves 6/8 of E2M1 exactly; only {1/2, 3/2} round")

    # four_over_six 4/7 binary break:
    # global_amax = 6 * 448 * 2^m, but fp8_max_for_normalization = 256 => scale_2 = (7/4)*2^m
    # => per_block_scale = (6 * 2^{k_j}) / (6 * (7/4) * 2^m) = (4/7) * 2^{k_j - m}
    # Check NONE of (4/7) * 2^d for d in [-9, 8] is representable in E4M3FN (7 does not divide any power of 2!):
    for d in range(-9, 9):
        val = Fraction(4, 7) * (Fraction(1 << d) if d >= 0 else Fraction(1, 1 << (-d)))
        check(val not in e4m3_vals, "4/7 * 2^d is NEVER representable in E4M3FN")

    # Exact discrete worst-case relative quantization error of MXFP4 vs NVFP4 on a single value in [1, 2]
    # (or block max x_max in [1, 2] scaled optimally):
    # - In MXFP4 (E8M0 power-of-2 scale): for x_max = 2^k * r with r in (4, 6], best scale is 2^k (so max nibble = 6).
    #   On the E2M1 positive grid {0.5, 1, 1.5, 2, 3, 4, 6}, the worst-case relative error on [0.5, 6] occurs at
    #   midpoints between consecutive grid points:
    #     midpoint(0.5, 1) = 0.75 -> rel err = 0.25/0.75 = 1/3 (for subnormal-to-normal jump!)
    #     midpoint(1, 1.5) = 1.25 -> rel err = 0.25/1.25 = 1/5
    #     midpoint(1.5, 2) = 1.75 -> rel err = 0.25/1.75 = 1/7
    #     midpoint(2, 3)   = 2.5  -> rel err = 0.5/2.5   = 1/5
    #     midpoint(3, 4)   = 3.5  -> rel err = 0.5/3.5   = 1/7
    #     midpoint(4, 6)   = 5.0  -> rel err = 1.0/5.0   = 1/5
    #   AND for the BLOCK MAXIMUM ITSELF (x_max):
    #     * MXFP4 (scale = 2^k): for x_max = 5 * 2^k, quantized max is 4*2^k or 6*2^k => worst-case block-max rel err = 1/5 = 20%!
    #     * NVFP4 (E4M3 normal scale has 3 mantissa bits => step 1/8 on [1, 2], midpoint 17/16 -> rel err = 1/17 = 5.88% on block max!)
    def round_to_grid(x: Fraction, grid: list[Fraction]) -> Fraction:
        return min(grid, key=lambda g: (abs(x - g), g))

    mxfp4_blockmax_rel = abs(Fraction(5) - round_to_grid(Fraction(5), E2M1)) / Fraction(5)
    check(mxfp4_blockmax_rel == Fraction(1, 5), "MXFP4 block-max worst relative error == 1/5 (20%)")
    # In NVFP4, scaling x_max = 6 * (17/16) with E4M3 scale (1 or 9/8): rel err = (1/16)/(17/16) = 1/17!
    nvfp4_scale_grid = [Fraction(8 + m, 8) for m in range(9)]
    nvfp4_blockmax_rel = abs(Fraction(17, 16) - round_to_grid(Fraction(17, 16), nvfp4_scale_grid)) / Fraction(17, 16)
    check(nvfp4_blockmax_rel == Fraction(1, 17), "NVFP4 block-max worst relative error == 1/17 (~5.88%)")
    check(mxfp4_blockmax_rel / nvfp4_blockmax_rel == Fraction(17, 5), "NVFP4 improves worst-case block-max rel err by exact 17/5 = 3.4x")

    # Headroom log2 bin-center overshoot (nvfp4_act_headroom.py:167):
    # bin width = (40 - (-40)) / 512 = 5/32 octaves => half-bin = 5/64 octaves
    # Verify exact rational bound: 2^(5/64) > 1055/1000 (i.e. (1055/1000)^64 < 2^5 = 32!)
    check(Fraction(1055, 1000) ** 64 < 32 and Fraction(1056, 1000) ** 64 > 32,
          "Exact log2 bin-center overshoot 2^(5/64) in (1.055, 1.056)!")

    return {
        "e4m3_exact_pow2_window": [-9, 8],
        "e4m3_exact_octave_span": 17,
        "octave_18_exact_e2m1_fraction": "6/8",
        "four_over_six_4_over_7_all_18_octaves_inexact": True,
        "mxfp4_vs_nvfp4_blockmax_rel_err": ["1/5", "1/17"],
        "nvfp4_blockmax_improvement_factor": "17/5",
        "headroom_bin_overshoot_bracket": ["1055/1000", "1056/1000"],
    }


# =============================================================================
# PILLAR 5: NVlabs/FastGen MeanFlow Mode-Collapse Bias, FD JVP Corner, Transition Weights
# =============================================================================

def verify_pillar5_fastgen() -> dict:
    # 5a. Exact continuity-equation mode-collapse bias on asymmetric bimodal conditional velocity:
    # v_t in {v1, v2} with posterior probabilities p1 > 1/2 > p2 = 1 - p1.
    # Let v1 = 1, v2 = 0, p1 = 3/5, p2 = 2/5, clamp c = 1/100 (or 1/10).
    v1, v2 = Fraction(1), Fraction(0)
    p1, p2 = Fraction(3, 5), Fraction(2, 5)
    u_true = p1 * v1 + p2 * v2  # 3/5

    # (i) Hard-clamped RMS-normalized objective (AYF normalize on stochastic v_t, c = 1/10):
    # Stationary condition: p1*(u - v1)/max(|u - v1|, c) + p2*(u - v2)/max(|u - v2|, c) = 0
    # Exact unique root u_norm = v1 - (p2 / p1) * c!
    c_norm = Fraction(1, 10)
    u_norm = v1 - (p2 / p1) * c_norm  # 1 - (2/3)*(1/10) = 14/15!
    grad_norm = p1 * (u_norm - v1) / max(abs(u_norm - v1), c_norm) + p2 * (u_norm - v2) / max(abs(u_norm - v2), c_norm)
    check(grad_norm == 0, "Exact RMS-normalized stationary point verified: grad == 0")
    bias_norm = u_norm - u_true  # 14/15 - 3/5 = 5/15 = 1/3!
    check(bias_norm == Fraction(1, 3), "Exact RMS-normalized mode-collapse bias == 1/3 on (3/5, 2/5) mixture")

    # (ii) MeanFlow p = 1 Lorentzian adaptive weight (`poly_1.0` AND `rebalance_to_flow_matching`, c = 1/100000):
    # Stationary condition: p1 * (u - v1) / ((u - v1)^2 + c) + p2 * (u - v2) / ((u - v2)^2 + c) = 0
    # Clear denominators (exact cubic in u on [0, 1]!):
    #   F(u) = p1 * (u - 1) * (u^2 + c) + p2 * u * ((u - 1)^2 + c) = 0
    # Notice F(u) has THREE roots in (0, 1) when c is small (TWO stable local minima near u=0 and u=1, ONE unstable saddle!):
    c_lor = Fraction(1, 100000)
    def F_lor(u: Fraction) -> Fraction:
        return p1 * (u - 1) * (u * u + c_lor) + p2 * u * ((u - 1) * (u - 1) + c_lor)
    # Check sign changes proving TWO distinct stable local minima (one within 1e-4 of MINORITY mode v2=0,
    # one within 1e-4 of MAJORITY mode v1=1!!):
    # Near v2 = 0: F(0) = -p1*c < 0, F(1/1000) > 0 => stable minimum in (0, 1/1000)!
    # Near saddle u = 3/5 (the TRUE velocity!): F(2/5) > 0, F(3/5) < 0? Let's evaluate!
    # At u = u_true = 3/5:
    #   p1*(u-1)*u^2 + p2*u*(u-1)^2 = u*(u-1)*(p1*u + p2*(u-1)) = (3/5)*(-2/5)*((9/25)-(4/25)) = (-6/25)*(1/5) = -6/125 < 0!
    # So F(u_true) < 0 (STRICTLY NONZERO GRADIENT AT THE TRUE VELOCITY!!)!
    check(F_lor(Fraction(0)) < 0, "F_lor(0) < 0")
    check(F_lor(Fraction(1, 1000)) > 0, "F_lor(1e-3) > 0 => STABLE LOCAL MINIMUM trapped within 1e-3 of MINORITY mode v2=0!")
    check(F_lor(Fraction(1, 2)) < 0, "F_lor(1/2) < 0 => unstable saddle in (1e-3, 1/2)")
    check(F_lor(Fraction(999, 1000)) < 0, "F_lor(0.999) < 0")
    check(F_lor(Fraction(1)) > 0, "F_lor(1) > 0 => STABLE LOCAL MINIMUM trapped within 1e-3 of MAJORITY mode v1=1!")
    check(F_lor(u_true) < 0, "True conditional velocity u_true = 3/5 is NOT stationary under p=1 rebalance!")

    # 5b. Finite-difference JVP strip degradation and corner zeroing (mean_flow.py:272, common_loss.py:344):
    # On cubic trajectory u(t, r) = t^2 + t*r + r^2 with dxt_dt = 0 (pure time dependence):
    # Exact du/dt = 2t + r; central FD error = 0 (exact on quadratics!), one-sided FD error = +eps!
    # On u(t) = t^3: exact du/dt = 3 t^2; central FD error = eps^2; forward FD error = 3 t eps + eps^2!
    eps_fd = Fraction(1, 100)
    t_strip = Fraction(1, 2)
    r_strip = Fraction(495, 1000)  # t - r = 0.005 <= eps = 0.01 => bwd invalid!
    check(t_strip - eps_fd <= r_strip, "strip point triggers one-sided FD")
    fd_fwd_err = ((t_strip + eps_fd) ** 3 - t_strip ** 3) / eps_fd - 3 * t_strip ** 2
    fd_cen_err = ((t_strip + eps_fd) ** 3 - (t_strip - eps_fd) ** 3) / (2 * eps_fd) - 3 * t_strip ** 2
    check(fd_fwd_err / fd_cen_err == 151, "One-sided FD error on strip is 151x larger than central FD at t=1/2, eps=1e-2!")
    # Corner check: t = 995/1000, r = 990/1000, max_t = 1, eps = 1/100 => BOTH fwd & bwd invalid => factor == 0!
    t_corner = Fraction(995, 1000)
    r_corner = Fraction(990, 1000)
    check(t_corner + eps_fd > 1 and t_corner - eps_fd <= r_corner,
          "Corner point (t=0.995, r=0.990) invalidates BOTH fwd & bwd FD => JVP silently zeroed!")

    # 5c. Exact transition_score_weight (common_loss.py:115-169) variance-vs-gradient scaling law:
    # Let alpha = 3/5, sigma = 4/5, tau = 1, transition variance v -> 0:
    # Stochastic gradient g = -2 * W * (sqrt(v)/sigma) * eps (at eps_pred=0, E[eps^2]=1):
    # Gradient variance proportional to W^2 * v / sigma^2!
    alpha_t = Fraction(3, 5)
    sigma_t = Fraction(4, 5)
    for v_step in [Fraction(1, 10), Fraction(1, 100), Fraction(1, 10000)]:
        sig_frac = (alpha_t ** 2) / (alpha_t ** 2 + (sigma_t ** 2 - v_step))
        # x0 weighting: W = sigma^4 / (alpha^2 * v) => grad_var = W^2 * v / sigma^2 = sigma^6 / (alpha^4 * v)
        W_x0 = (sigma_t ** 4) / (alpha_t ** 2 * v_step)
        gvar_x0 = W_x0 * W_x0 * v_step / (sigma_t ** 2)
        check(gvar_x0 == (sigma_t ** 6) / (alpha_t ** 4 * v_step), "x0 grad variance blows up exactly as 1/v")
        # variance_matched: W^2 = sigma^6 * sig_frac / (alpha^4 * v) => grad_var = W^2 * v / sigma^2 = sigma^4 * sig_frac / alpha^4 (v cancels!)
        W2_vm = (sigma_t ** 6) * sig_frac / (alpha_t ** 4 * v_step)
        gvar_vm = W2_vm * v_step / (sigma_t ** 2)
        check(gvar_vm == (sigma_t ** 4) * sig_frac / (alpha_t ** 4),
              "variance_matched exactly cancels 1/v blowup in stochastic gradient variance!")

    return {
        "rms_norm_exact_stationary_u": str(u_norm),
        "rms_norm_mode_collapse_bias": str(bias_norm),
        "lorentzian_p1_bistable_minority_root_lt": "1/1000",
        "lorentzian_p1_bistable_majority_root_gt": "999/1000",
        "lorentzian_p1_nonzero_grad_at_true_u": str(F_lor(u_true)),
        "fd_jvp_strip_error_inflation_ratio": 151,
        "fd_jvp_corner_silent_zero": True,
        "transition_x0_vs_vm_exact_var_cancellation": True,
    }


def main() -> int:
    payload = {
        "oracle": "probe_nvidia_nvlabs_bionemo_nemo",
        "pinned_commits": {
            "NVlabs/GatedDeltaNet-2": "de8476de0fec",
            "nvidia-nemo/Emerging-Optimizers": "298c02b5d7c0",
            "nvidia-bionemo/avgflow": "5cca12f6bcc2",
            "NVIDIA/Model-Optimizer": "354a73ab65dd",
            "NVlabs/FastGen": "21ac80c78c6c",
        },
        "pillar1_gdn2": verify_pillar1_gdn2(),
        "pillar2_emerging_optimizers": verify_pillar2_emerging_optimizers(),
        "pillar3_avgflow": verify_pillar3_avgflow(),
        "pillar4_modelopt": verify_pillar4_modelopt(),
        "pillar5_fastgen": verify_pillar5_fastgen(),
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload_sha = hashlib.sha256(canon).hexdigest()
    out = {"status": "PASS", "payload_sha256": payload_sha, "payload": payload}
    sys.stdout.write(json.dumps(out, sort_keys=True, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
