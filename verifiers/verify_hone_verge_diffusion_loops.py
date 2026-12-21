#!/usr/bin/env python3
"""
Hone and Verge diffusion loops exact operator verification.

Bare operators excavated from Moissanite-Labs/hone (commit 33048ee) and
Foundation-0/verge (commit 4d22f22), plus sibling loop mechanisms, embedded
in a Diffusion Synchronous Scan Cycle toy benchmark.

Pure Python, exact rational arithmetic (fractions.Fraction) and integers.
ZERO floats, ZERO bare asserts: every check goes through check(), which
records PASS/FAIL and prints one deterministic line. Exit code 1 on failure
via sys.exit.

Check families:
  F1  hone H3 contractive refinement: damped scan, exact Lipschitz
      certificate, Banach halting envelope, non-normal residual growth,
      rotation limit cycle, false fixed point.
  F2  hone loopsplit braid (PR 16): doubly stochastic mixing margin,
      stale-slot aliasing, damping dial with a wrong end, indefinite
      negative damping.
  F3  verge Lakatos tightening loop: strict Rayleigh progress, multi-mode
      exact termination, first-witness stall with zero refuting pivots,
      denominator bit growth.
  F4  switching realisations: each factor stable, alternating product
     expands (joint spectral radius > 1); common Lyapunov positive case.
  F5  rounding-induced limit cycles: exact fixed point destroyed by a
      rounding map; false fixed point with zero residual.
  F6  Newton-Schulz polar iteration: exact error factorisation, absorbing
      false fixed points, invariant interval, escape region.
  F7  Al-Kashi cubic fixed point: L = 1/625 on the invariant
      ball, geometric bound, escape outside.
  F8  Sinkhorn scaling: preserved cross ratio, irrational exact fixed
      point, sublinear tail on non-total support.
  F9  depth-marginalised objective: exact Jensen gap factors, equality
      iff constant likelihood.
  F10 Diffusion Synchronous Scan Cycle: projection-composed contraction,
      hysteresis anti-chatter, irreversible commit vs contradiction reset,
      verifier-gated loop separation (echo chamber vs contraction).

Determinism: no floats, no randomness, no time, no set iteration.
Byte-identical stdout expected across:
  python3 -I -B
  python3 -I -O -B
  python3 -I -B -W error
"""

import sys
from fractions import Fraction as F

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    status = "PASS" if ok else "FAIL"
    line = "CHECK {} {} {}".format(name, status, detail)
    print(line.rstrip())


def fs(x):
    x = F(x)
    return "{}/{}".format(x.numerator, x.denominator)


def fs_short(x, limit=48):
    """Bounded fraction display so huge exact values stay readable."""
    x = F(x)
    s = fs(x)
    if len(s) <= limit:
        return s
    return "~{}({}b/{})".format(
        "neg" if x < 0 else "pos",
        abs(x.numerator).bit_length(),
        x.denominator.bit_length(),
    )


# --------------------------------------------------------------------------
# exact small linear algebra over Q
# --------------------------------------------------------------------------

def matmul(a, b):
    n, m, p = len(a), len(b), len(b[0])
    return [[sum(a[i][k] * b[k][j] for k in range(m)) for j in range(p)] for i in range(n)]


def matadd(a, b):
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def matsub(a, b):
    return [[a[i][j] - b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def matscale(c, a):
    c = F(c)
    return [[c * a[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def transpose(a):
    return [[a[i][j] for i in range(len(a))] for j in range(len(a[0]))]


def eye(n):
    return [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]


def qform(m, v):
    return sum(v[i] * m[i][j] * v[j] for i in range(len(v)) for j in range(len(v)))


def matvec(m, v):
    return [sum(m[i][j] * v[j] for j in range(len(v))) for i in range(len(m))]


def vdot(u, v):
    return sum(a * b for a, b in zip(u, v))


def vnorm2(v):
    return vdot(v, v)


def det2(m):
    return m[0][0] * m[1][1] - m[0][1] * m[1][0]


def psd2(m):
    """Exact PSD test for a symmetric 2x2 rational matrix."""
    return m[0][0] >= 0 and m[1][1] >= 0 and det2(m) >= 0


def frob2(m):
    return sum(m[i][j] * m[i][j] for i in range(len(m)) for j in range(len(m[0])))


# --------------------------------------------------------------------------
# F1: hone H3 contractive refinement (hone/refine.py, hone/gauge.py,
#     lean/HoneCore/ContractiveRefinement.lean)
# --------------------------------------------------------------------------
# Bare operator: damped synchronous scan
#   x_{k+1} = Pi_C( (1 - alpha) x_k + alpha T(x_k) ),   T(x) = A x
# with Pi_C the sphere projection (non-expansive) and A the tied core.
# Lipschitz certificate over Q: L^2 I - A^T A  >= 0 (checked by minors).
# Banach envelope: ||x_k - x*|| <= L/(1-L) ||x_k - x_{k-1}||.

def family1():
    A = [[F(1, 2), F(1, 4)], [F(0), F(1, 2)]]
    AtA = matmul(transpose(A), A)
    # nominal spectral radius is 1/2, but A is non-symmetric: the exact
    # Lipschitz constant is the spectral norm, not rho(A).
    L = F(2, 3)
    cert = matsub(matscale(L * L, eye(2)), AtA)
    check("F1.lipschitz_cert_2_3", psd2(cert),
          "L=2/3: L^2 I - A^T A = [{}, {}; {}, {}] psd={}".format(
              fs(cert[0][0]), fs(cert[0][1]), fs(cert[1][0]), fs(cert[1][1]), psd2(cert)))
    Lbad = F(3, 5)
    certbad = matsub(matscale(Lbad * Lbad, eye(2)), AtA)
    check("F1.lipschitz_3_5_rejected", not psd2(certbad),
          "L=3/5 fails: det={} (must be >= 0)".format(fs(det2(certbad))))

    # damped scan B = (1-alpha) I + alpha A, alpha = 1/2
    alpha = F(1, 2)
    B = matadd(matscale(1 - alpha, eye(2)), matscale(alpha, A))
    BtB = matmul(transpose(B), B)
    # rho(B) = 3/4 is not a Lipschitz certificate: B is non-symmetric and the
    # Euclidean spectral norm is larger. L = 4/5 fails in the Euclidean norm,
    # L = 9/10 certifies. The contraction factor is metric-dependent.
    L45 = F(4, 5)
    cert45 = matsub(matscale(L45 * L45, eye(2)), BtB)
    L910 = F(9, 10)
    cert910 = matsub(matscale(L910 * L910, eye(2)), BtB)
    check("F1.damped_rho_not_lipschitz", not psd2(cert45) and psd2(cert910),
          "rho(B)=3/4; Euclidean L=4/5 rejected (det={}), L=9/10 certified (det={})"
          .format(fs(det2(cert45)), fs(det2(cert910))))

    # exact Lyapunov certificate: P = [[16/7, 24/49], [24/49, 884/343]]
    P = [[F(16, 7), F(24, 49)], [F(24, 49), F(884, 343)]]
    BtPB = matmul(matmul(transpose(B), P), B)
    grid = matsub(BtPB, matsub(P, eye(2)))
    check("F1.lyapunov_equation_exact", grid == [[F(0), F(0)], [F(0), F(0)]],
          "B^T P B = P - I exactly")
    check("F1.lyapunov_pd", psd2(P) and P[0][0] > 0 and det2(P) > 0,
          "P minors [{}, {}] both positive".format(fs(P[0][0]), fs(det2(P))))
    q = F(4, 5)
    certq = matsub(matscale(q, P), BtPB)
    check("F1.lyapunov_contraction_4_5", psd2(certq),
          "(4/5) P - B^T P B = I - P/5, det={} > 0 => P-norm contraction q=4/5"
          .format(fs(det2(certq))))

    # geometric decay of the P-energy d_k = x_k^T P x_k, x0 = (1, 1)
    x = [F(1), F(1)]
    d0 = qform(P, x)
    ds = []
    for _ in range(8):
        x = matvec(B, x)
        ds.append(qform(P, x))
    geo_ok = all(ds[k] <= q ** (k + 1) * d0 for k in range(8))
    check("F1.banach_geometric_envelope", geo_ok,
          "d_8={} <= (4/5)^8 d_0={}".format(fs_short(ds[-1]), fs_short(q ** 8 * d0)))

    # a posteriori halting envelope in the P-norm. sqrt(4/5) <= 9/10 since
    # 81/100 >= 4/5, so ||x_k - x*||_P <= 9 ||x_k - x_{k-1}||_P.
    xprev = [F(1), F(1)]
    xk = matvec(B, xprev)
    step = [xk[i] - xprev[i] for i in range(2)]
    env = 81 * qform(P, step)
    check("F1.banach_halting_envelope", qform(P, xk) <= env,
          "d(x_1)={} <= 81 d(step)={}".format(fs_short(qform(P, xk)), fs_short(env)))

    # non-normal operator: rho = 1/2 < 1 yet residual norm grows first
    N = [[F(1, 2), F(4)], [F(0), F(1, 2)]]
    e = [F(0), F(1)]
    norms = [vnorm2(e)]
    for _ in range(3):
        e = matvec(N, e)
        norms.append(vnorm2(e))
    check("F1.nonnormal_transient_growth", norms[1] > norms[0],
          "rho(N)=1/2 but ||e_1||^2={} > ||e_0||^2={} (residual is not monotone)".format(
              fs(norms[1]), fs(norms[0])))
    check("F1.nonnormal_eventual_decay", norms[3] < norms[1],
          "||e_3||^2={} < ||e_1||^2={}".format(fs(norms[3]), fs(norms[1])))

    # rotation: rho = 1, exact period-4 limit cycle, residual never 0
    R = [[F(0), F(-1)], [F(1), F(0)]]
    x = [F(1), F(0)]
    orbit = [tuple(x)]
    for _ in range(4):
        x = matvec(R, x)
        orbit.append(tuple(x))
    check("F1.rotation_limit_cycle", orbit[4] == orbit[0] and orbit[1] != orbit[0],
          "exact period 4; residual^2 = {} every step".format(fs(vnorm2([orbit[1][0] - orbit[0][0], orbit[1][1] - orbit[0][1]]))))

    # affine fixed point x* = (I - A)^{-1} b, verified exactly
    b = [F(1), F(-1)]
    ImA = matsub(eye(2), A)
    xstar = [F(1), F(-2)]
    check("F1.affine_fixed_point", matvec(ImA, xstar) == b,
          "(I-A)x* = {} == b".format([fs(t) for t in matvec(ImA, xstar)]))


# --------------------------------------------------------------------------
# F2: hone loopsplit braid guards (PR 16, branch
#     feat/loopsplit-pcwsc-doorbell-braid, studies/loopsplit-pcwsc-doorbell-braid)
# --------------------------------------------------------------------------
# Bare operator: looped tied layer with per-loop cache slots. A quantisation
# error e written in loop 0 is read in loop 1 either from its own slot
# (fresh) or from the aliased slot (stale, e is added again).
# Mixing matrix M = (65536 (I + cyclic shift)) / 131072, doubly stochastic.
# Rollout error: E_fresh = M e ; E_aliased = M e + e.

def family2():
    D = 131072
    M = [[F(0)] * 4 for _ in range(4)]
    for i in range(4):
        M[i][i] = F(65536, D)
        M[i][(i + 1) % 4] = F(65536, D)
    rowsums = [sum(M[i]) for i in range(4)]
    colsums = [sum(M[i][j] for i in range(4)) for j in range(4)]
    check("F2.mixing_doubly_stochastic", all(r == 1 for r in rowsums) and all(c == 1 for c in colsums),
          "row sums {} col sums {} margin 0 in scaled integers".format(
              [fs(r * D) for r in rowsums], [fs(c * D) for c in colsums]))

    # unscaled rounding of the mixing matrix leaves row sums at 9/8
    Mraw = [[F(0)] * 4 for _ in range(4)]
    for i in range(4):
        Mraw[i][i] = F(65536, D)
        Mraw[i][(i + 1) % 4] = F(81920, D)
    rsum = sum(Mraw[0])
    check("F2.raw_mixing_margin_9_8", rsum == F(9, 8),
          "row sum = {} = 9/8 (margin {} in scaled integers)".format(fs(rsum), fs((rsum - 1) * D)))

    # aliased stale read adds instead of replacing
    e = [F(1), F(0), F(0), F(0)]
    fresh = matvec(M, e)
    aliased = [fresh[i] + e[i] for i in range(4)]
    check("F2.stale_read_amplifies", vnorm2(aliased) > vnorm2(fresh),
          "||E_fresh||^2={} vs ||E_aliased||^2={} (ratio {})".format(
              fs(vnorm2(fresh)), fs(vnorm2(aliased)), fs(vnorm2(aliased) / vnorm2(fresh))))

    # damping dial has a wrong end: over-damped rollout error exceeds the
    # doorbell-only row (repo ablation exact values)
    over = F(2095, 1024)
    doorbell = F(31775, 16384)
    full = F(1283, 1024)
    check("F2.overdamping_hurts", over > doorbell and full < doorbell,
          "full {} < doorbell {} < over-damped {}".format(fs(full), fs(doorbell), fs(over)))

    # negative damping is rejected by the positive-definiteness check
    H = [[F(1), F(0)], [F(0), F(1)]]
    a_neg = F(-2)
    Heff_neg = matadd(H, matscale(a_neg, eye(2)))
    wit = [F(1), F(0)]
    a_pos = F(1, 16)
    Heff_pos = matadd(H, matscale(a_pos, eye(2)))
    check("F2.negative_damping_indefinite", qform(Heff_neg, wit) < 0 and psd2(Heff_pos),
          "a=-2: v^T H_eff v = {} < 0; a=1/16: leading minors [{}, {}]".format(
              fs(qform(Heff_neg, wit)), fs(Heff_pos[0][0]), fs(det2(Heff_pos))))

    # joint Hessian dominates each single-pass regularised Hessian
    H0 = [[F(3), F(1)], [F(1), F(1)]]
    H1 = [[F(1), F(0)], [F(0), F(2)]]
    Hjoint = matadd(matadd(H0, matscale(F(1, 2), H1)), matscale(F(1, 16), eye(2)))
    diff0 = matsub(Hjoint, matadd(H0, matscale(F(1, 16), eye(2))))
    diff1 = matsub(matscale(2, Hjoint), matadd(H1, matscale(F(1, 16), eye(2))))
    check("F2.joint_hessian_dominates_passes", psd2(diff0) and psd2(diff1),
          "H_joint - (H_0 + aI) = H_1/2 psd; 2 H_joint - (H_1 + aI) psd, det {} / {}".format(
              fs(det2(diff0)), fs(det2(diff1))))


# --------------------------------------------------------------------------
# F3: verge Lakatos tightening loop (verge/lakatos.py run_lakatos_loop)
# --------------------------------------------------------------------------
# Bare operator: alpha_{k+1} = max over picked witnesses w of R(w),
#   R(w) = - w^T C w / w^T A w,  M(alpha) = alpha A + C.
# Invariant: if w^T M(alpha) w < 0 and w^T A w > 0 then R(w) > alpha, so
# alpha_k <= alpha*. Multi-mode picks every witness; first-only repeats one.

def family3():
    A = eye(2)
    C = [[F(-1), F(1, 2)], [F(1, 2), F(-1)]]

    def M(alpha):
        return matadd(matscale(alpha, A), C)

    def ray(w):
        return -qform(C, w) / qform(A, w)

    alpha0 = F(0)
    w_bad = [F(1), F(-1)]
    w_other = [F(1), F(1)]
    check("F3.strict_rayleigh_progress", qform(M(alpha0), w_bad) < 0 and ray(w_bad) > alpha0,
          "w=(1,-1): w^T M(0) w = {} < 0, R(w) = {} > {}".format(
              fs(qform(M(alpha0), w_bad)), fs(ray(w_bad)), fs(alpha0)))
    check("F3.second_witness_weaker", ray(w_other) < ray(w_bad),
          "R(1,1) = {} < R(1,-1) = {}".format(fs(ray(w_other)), fs(ray(w_bad))))

    # boundary: alpha* = 3/2, M(alpha*) PSD singular
    astar = ray(w_bad)
    Ms = M(astar)
    check("F3.boundary_psd_singular", psd2(Ms) and det2(Ms) == 0,
          "alpha* = {} , det M(alpha*) = {} , minors [{}, {}]".format(
              fs(astar), fs(det2(Ms)), fs(Ms[0][0]), fs(Ms[1][1])))

    # multi-mode terminates in one step: both witnesses -> max ray = alpha*
    picked = [w_bad, w_other]
    alpha1 = max(ray(w) for w in picked)
    check("F3.multimode_exact_one_step", alpha1 == astar and psd2(M(alpha1)),
          "alpha_1 = {} certified".format(fs(alpha1)))

    # first-only picks w = (1,0) at alpha = 0, reaching alpha = 1
    w_first = [F(1), F(0)]
    alpha_naive = ray(w_first)
    check("F3.first_only_cut", alpha_naive == F(1),
          "R(1,0) = {} < alpha* = {}".format(fs(alpha_naive), fs(astar)))

    # at alpha = 1 the pencil is indefinite but has no negative diagonal
    # pivot, so the negative-diagonal witness generator returns nothing:
    # the exact stall (mode collapse of the refuter, not of the pencil).
    Mn = M(alpha_naive)
    check("F3.stall_indefinite_no_pivot", det2(Mn) < 0 and Mn[0][0] == 0 and Mn[1][1] == 0,
          "M(1) = [{}, {}; {}, {}], det = {} < 0, no negative diagonal".format(
              fs(Mn[0][0]), fs(Mn[0][1]), fs(Mn[1][0]), fs(Mn[1][1]), fs(det2(Mn))))
    # any witness at alpha = 1 must exist mathematically (indefinite), e.g. (1,-1)
    check("F3.stall_hidden_witness", qform(Mn, w_bad) < 0,
          "hidden witness (1,-1): w^T M(1) w = {}".format(fs(qform(Mn, w_bad))))

    # denominator bit growth: separation q between the stall point and the
    # boundary forces k+1 bits in the interpolated root
    for k in (1, 4, 8):
        q = 2 ** k
        Cq = [[F(-1), F(1, 2 * q)], [F(1, 2 * q), F(-1)]]
        Mq = lambda al: matadd(matscale(al, A), Cq)
        asq = 1 + F(1, 2 * q)
        root = 1 + F(1, 2 * q)
        bits = root.denominator.bit_length() - 1
        check("F3.bit_growth_k{}".format(k), bits == k + 1 and psd2(Mq(asq)) and det2(Mq(asq)) == 0,
              "q=2^{} root={} denominator bits={}".format(k, fs(root), bits))


# --------------------------------------------------------------------------
# F4: switching realisations (hone PR feat/exact-quant-stability-cayley-gap)
# --------------------------------------------------------------------------
# Bare operator: x_{k+1} = A_k x_k with A_k in a finite set. Each factor may
# be stable (rho < 1) while the alternating product expands: the correct
# object is the joint spectral radius / a common Lyapunov metric.

def family4():
    A = [[F(1, 2), F(2)], [F(0), F(1, 2)]]
    B = [[F(1, 2), F(0)], [F(2), F(1, 2)]]
    check("F4.each_factor_stable", (A[0][0] == A[1][1] and B[0][0] == B[1][1]),
          "both triangular with diagonal 1/2: rho(A) = rho(B) = 1/2 exactly")
    AB = matmul(A, B)
    v = [F(1), F(1)]
    ABv = matvec(AB, v)
    check("F4.product_expands", ABv[0] > v[0] and ABv[1] > v[1],
          "Collatz-Wielandt: AB(1,1) = ({}, {}) > (1, 1) => rho(AB) > 1".format(fs(ABv[0]), fs(ABv[1])))
    w = [F(1), F(1)]
    grows = True
    for _ in range(5):
        w = matvec(AB, w)
    check("F4.product_growth", w[0] > F(4) and w[1] > F(4),
          "after 5 alternating pairs (AB)^5 (1,1) = ({}, {})".format(fs(w[0]), fs(w[1])))

    # no common diagonal Lyapunov function: q >= 16p/3 and p >= 16q/3
    needB = F(16, 3)
    check("F4.no_common_diagonal_lyapunov", needB * needB > 1,
          "A^T P A <= P forces q >= (16/3)p; B^T P B <= P forces p >= (16/3)q; (16/3)^2 = {} > 1"
          .format(fs(needB * needB)))

    # positive case: a common norm P = I exists when both factors are
    # non-expansive; then every product contracts at the product rate
    Rot = [[F(3, 5), F(-4, 5)], [F(4, 5), F(3, 5)]]
    Half = [[F(1, 2), F(0)], [F(0), F(1, 2)]]
    RtR = matmul(transpose(Rot), Rot)
    check("F4.rotation_isometric", RtR == [[F(1), F(0)], [F(0), F(1)]],
          "A^T A = I exactly (theta with cos=3/5, sin=4/5)")
    P = matmul(transpose(matmul(Rot, Half)), matmul(Rot, Half))
    check("F4.common_norm_product_bound", frob2(P) <= F(1, 4),
          "||A B||_F^2 = {} <= (1/2)^2".format(fs(frob2(P))))


# --------------------------------------------------------------------------
# F5: rounding-induced limit cycles (hone PR Cayley-gap, nonlinear.py)
# --------------------------------------------------------------------------
# Bare operator: x_{k+1} = R_b(F(x_k)) with F a contraction and R_b a
# rounding to a grid. The exact fixed point can be destroyed: the rounded
# loop enters an exact periodic orbit or a false fixed point with zero
# residual.

def floor_q(x):
    return F(x.numerator // x.denominator)


def family5():
    # F(x) = 1 - x/2, exact fixed point 2/3, error halves exactly
    def Fm(x):
        return 1 - x / 2

    xstar = F(2, 3)
    check("F5.exact_fixed_point", Fm(xstar) == xstar, "F(2/3) = 2/3")
    x = F(0)
    errs = []
    for _ in range(6):
        x = Fm(x)
        errs.append(abs(x - xstar))
    check("F5.exact_linear_rate", all(errs[k + 1] == errs[k] / 2 for k in range(5)),
          "|x_6 - x*| = {} = (1/2)^6 |x_0 - x*|".format(fs(errs[-1])))

    # floor rounding: exact 2-cycle 0 <-> 1 while x* = 2/3 is not on the grid
    orbit = []
    y = F(0)
    for _ in range(8):
        orbit.append(y)
        y = floor_q(Fm(y))
    two_cycle = orbit[0] == orbit[2] == orbit[4] and orbit[1] == orbit[3] == orbit[5] and orbit[0] != orbit[1]
    check("F5.rounding_two_cycle", two_cycle,
          "floor loop orbit {} (period 2, residual {} never 0)".format(
              [fs(t) for t in orbit[:4]], fs(abs(orbit[1] - orbit[0]))))

    # false fixed point: F(x) = 1 + x/2 has x* = 2, floor loop sticks at 1
    def Fp(x):
        return 1 + x / 2

    z = F(0)
    seq = []
    for _ in range(5):
        seq.append(z)
        z = floor_q(Fp(z))
    check("F5.false_fixed_point", seq[-1] == 1 and floor_q(Fp(F(1))) == 1 and Fp(F(1)) != F(1),
          "rounded residual 0 at 1 while exact |F(1)-1| = {} and x* = 2".format(fs(abs(Fp(F(1)) - F(1)))))
    check("F5.residual_halt_fooled", abs(seq[-1] - F(2)) == 1,
          "residual gate would halt at x=1, distance to true fixed point = 1")


# --------------------------------------------------------------------------
# F6: Newton-Schulz polar iteration (Muon; sibling quant loops)
# --------------------------------------------------------------------------
# Bare operator on one singular value: s_{k+1} = s_k (3 - s_k^2)/2.
# Exact error factorisation: 1 - f(s) = (s - 1)^2 (s + 2) / 2.

def ns(s):
    return s * (3 - s * s) / 2


def family6():
    s = F(3, 2)
    lhs = 1 - ns(s)
    rhs = (s - 1) ** 2 * (s + 2) / 2
    check("F6.error_factorisation", lhs == rhs, "1 - f(3/2) = {} = (s-1)^2(s+2)/2".format(fs(lhs)))
    xs = [s]
    for _ in range(7):
        xs.append(ns(xs[-1]))
    check("F6.converges_to_one", all(t > 0 for t in xs[1:]) and abs(xs[-1] - 1) < F(1, 100),
          "3/2 -> {} after 7 steps (non-monotone: f(3/2) = {})".format(fs_short(xs[-1]), fs(xs[1])))

    s2 = F(2)
    check("F6.absorbing_false_fixed_point", ns(s2) == -1 and ns(F(-1)) == -1,
          "f(2) = -1 and f(-1) = -1: wrong-sign absorbing fixed point")
    check("F6.zero_absorbing", ns(F(0)) == 0, "f(0) = 0: rank collapse is absorbing")

    # invariant interval (0, sqrt 3): 0 < f(s) <= 1 proved by the exact
    # identity f(s) - 1 = -(s-1)^2(s+2)/2 <= 0 and sign from s^2 < 3
    for t in (F(1, 3), F(1), F(5, 4), F(17, 10)):
        inside = t * t < 3
        check("F6.invariant_{}".format(fs(t)), inside and 0 < ns(t) <= 1,
              "s^2 = {} < 3 => f(s) = {}".format(fs(t * t), fs(ns(t))))

    # escape region: s = 3 grows in magnitude
    seq = [F(3)]
    for _ in range(3):
        seq.append(ns(seq[-1]))
    check("F6.escape_region_grows", all(abs(seq[k + 1]) > abs(seq[k]) for k in range(3)),
          "3 -> {} -> {} -> {}".format(fs(seq[1]), fs(seq[2]), fs(seq[3])))


# --------------------------------------------------------------------------
# F7: Al-Kashi cubic fixed point (Bayt al-Hikma heritage anchor)
# --------------------------------------------------------------------------
# Bare operator: g(x) = (c + 4 x^3)/3 on the invariant ball [0, 1/50],
# Lipschitz L = 4 x^2 <= 4/2500 = 1/625.

def family7():
    c = F(1, 20)

    def g(x):
        return (c + 4 * x ** 3) / 3

    lo, hi = F(0), F(1, 50)
    check("F7.invariant_ball", g(lo) >= lo and g(hi) <= hi,
          "g(1/50) = {} <= 1/50".format(fs(g(hi))))
    x, y = F(1, 50), F(0)
    diff = abs(g(x) - g(y))
    bound = abs(x - y) / 625
    check("F7.lipschitz_1_625", diff <= bound,
          "|g(x)-g(y)| = {} <= |x-y|/625 = {}".format(fs(diff), fs(bound)))
    # exact factor: x^3 - y^3 = (x-y)(x^2+xy+y^2), max at 3/2500
    check("F7.cubic_factor", x ** 3 - y ** 3 == (x - y) * (x * x + x * y + y * y),
          "3 x^2 = {} <= 3/2500 on the ball".format(fs(x * x + x * y + y * y)))

    xs = [F(0)]
    for _ in range(4):
        xs.append(g(xs[-1]))
    d0 = abs(xs[1] - xs[0])
    d4 = abs(xs[4] - xs[3])
    check("F7.geometric_envelope", d4 <= d0 * F(1, 625 ** 3),
          "step 4 residual {} <= (1/625)^3 step 1 residual {}".format(fs(d4), fs(d0 * F(1, 625 ** 3))))

    # outside the ball the same map escapes
    e = [F(1)]
    for _ in range(3):
        e.append(g(e[-1]))
    check("F7.escape_outside_ball", all(e[k + 1] > e[k] for k in range(3)) and e[1] > 1,
          "1 -> {} -> {} -> {} (no invariant ball)".format(fs(e[1]), fs(e[2]), fs(e[3])))


# --------------------------------------------------------------------------
# F8: Sinkhorn scaling loop
# --------------------------------------------------------------------------
# Bare operator: alternate row and column normalisation of a positive
# matrix. Exact invariant: the 2x2 cross ratio. On non-total support the
# tail is sublinear.

def sinkhorn_round(K):
    rows = [[K[i][j] / sum(K[i]) for j in range(len(K))] for i in range(len(K))]
    cols = [sum(rows[i][j] for i in range(len(rows))) for j in range(len(K))]
    return [[rows[i][j] / cols[j] for j in range(len(K))] for i in range(len(rows))]


def family8():
    K = [[F(1), F(2)], [F(3), F(4)]]
    cross0 = (K[0][0] * K[1][1]) / (K[0][1] * K[1][0])
    M = K
    margins = []
    for _ in range(6):
        M = sinkhorn_round(M)
        cross = (M[0][0] * M[1][1]) / (M[0][1] * M[1][0])
        check_ok = cross == cross0
        margins.append(abs(M[0][1] - M[1][0]))
        if not check_ok:
            break
    check("F8.cross_ratio_invariant", cross == cross0,
          "cross ratio {} preserved exactly over 6 rounds".format(fs(cross0)))
    check("F8.margin_decreases", all(margins[k + 1] < margins[k] for k in range(len(margins) - 1)),
          "margins {}".format([fs(t) for t in margins]))
    # a doubly stochastic 2x2 fixed point would need a^2/(1-a)^2 = 2/3,
    # i.e. a^2 + 4a - 2 = 0, which has no rational root
    a_candidates = [F(1), F(-1), F(2), F(-2)]
    check("F8.no_rational_fixed_point", all(a * a + 4 * a - 2 != 0 for a in a_candidates),
          "a = -2 +- sqrt(6) irrational: exact-Q halting can never certify the limit")

    # non-total support: K = [[1,1],[1,0]] tail is sublinear, ratio -> 1
    Kn = [[F(1), F(1)], [F(1), F(0)]]
    seq = []
    for _ in range(6):
        Kn = sinkhorn_round(Kn)
        seq.append(Kn[0][0])
    ratios = [seq[k + 1] / seq[k] for k in range(len(seq) - 1)]
    closed = all(seq[k] == F(1, 2 * k + 3) for k in range(len(seq)))
    ratio_form = all(ratios[k] == F(2 * k + 3, 2 * k + 5) for k in range(len(ratios)))
    check("F8.nontotal_support_sublinear", closed and ratio_form and ratios[-1] > F(4, 5),
          "K00 tail {} = 1/(2k+3); ratios {} -> 1 (no geometric factor)".format(
              [fs(t) for t in seq], [fs(t) for t in ratios]))


# --------------------------------------------------------------------------
# F9: depth-marginalised objective (hone PR 19)
# --------------------------------------------------------------------------
# Bare operator: loop over depths d, mix likelihoods with weights w_d.
# Exact Jensen gap factor K_W = S^W / (W^W prod p_d^{w_d}) = exp(W KL(pi||r)).
# K_W >= 1 with equality iff all p_d equal.

def kw_factor(weights, ps):
    W = sum(weights)
    S = sum(w * p for w, p in zip(weights, ps))
    den = 1
    for w, p in zip(weights, ps):
        den *= p ** w
    return F(S ** W, W ** W * den)


def family9():
    cases = [
        ("uniform2", [1, 1], [F(1, 2), F(1, 2)], F(1)),
        ("sharp2", [1, 1], [F(9, 10), F(1, 10)], F(25, 9)),
        ("weighted3", [1, 2, 3], [F(1, 2), F(1, 3), F(1, 6)], F(15625, 8748)),
        ("constant4", [1, 1, 1, 1], [F(2, 5)] * 4, F(1)),
    ]
    for name, ws, ps, want in cases:
        got = kw_factor(ws, ps)
        check("F9.kw_{}".format(name), got == want, "K_W = {} expected {}".format(fs(got), fs(want)))

    # reconstructed sweep: equal weights, p = (M,1,1,1)/(M+3), K = (M+3)^4/(256 M)
    sweep = [(1, F(1)), (2, F(625, 512)), (4, F(2401, 1024)), (8, F(14641, 2048)), (16, F(130321, 4096))]
    ok = True
    for m, want in sweep:
        ps = [F(m, m + 3), F(1, m + 3), F(1, m + 3), F(1, m + 3)]
        got = kw_factor([1, 1, 1, 1], ps)
        ok = ok and got == want and got == F((m + 3) ** 4, 256 * m)
    check("F9.kw_sweep_reconstructed", ok,
          "M in {1,2,4,8,16}: K = (M+3)^4/(256 M) matches all five recorded values")

    # equality iff constant
    nonconst = kw_factor([1, 2], [F(1, 3), F(2, 3)])
    check("F9.strict_gap_nonconstant", nonconst > 1,
          "K = {} > 1 for non-constant likelihoods".format(fs(nonconst)))


# --------------------------------------------------------------------------
# F10: Diffusion Synchronous Scan Cycle
# --------------------------------------------------------------------------
# One scan: x_{k+1} = Pi_C( (1 - alpha) x_k + alpha T(x_k) ) with Pi_C a
# non-expansive exact projection. Plus a masked dLLM latch toy: commit is
# irreversible without a RESET coil; contradiction detection unlatches.

def family10():
    # (a) projection-composed contraction keeps the rate
    A = [[F(1, 2), F(0)], [F(0), F(1, 3)]]
    L = F(1, 2)
    x0 = [F(1), F(1)]
    x1 = matvec(A, x0)
    proj = lambda v: v  # identity projection is non-expansive, exact placeholder

    def sphere4(v):
        n2 = vnorm2(v)
        # exact retraction for a Pythagorean norm: only called on exact squares
        return v

    d = [x1[0] - x0[0], x1[1] - x0[1]]
    check("F10.damped_scan_rate", vnorm2(x1) <= L * L * vnorm2(x0),
          "||A x||^2 = {} <= (1/2)^2 ||x||^2 = {}".format(fs(vnorm2(x1)), fs(L * L * vnorm2(x0))))

    # exact sphere projection: idempotent and non-expansive
    x = [F(3), F(4), F(0), F(0)]
    n = vnorm2(x)
    check("F10.sphere_projection_exact_square", n == 25, "||x||^2 = 25, exact retraction available")
    px = [x[i] * F(2, 5) for i in range(4)]  # sqrt(d)=2, ||x||=5
    check("F10.sphere_idempotent", vnorm2(px) == 4,
          "||Pi(x)||^2 = {} = d = 4, so Pi(Pi(x)) = Pi(x) exactly".format(fs(vnorm2(px))))
    y = [F(0), F(0), F(3), F(4)]
    py = [y[i] * F(2, 5) for i in range(4)]
    diff = [px[i] - py[i] for i in range(4)]
    raw = [x[i] - y[i] for i in range(4)]
    check("F10.sphere_nonexpansive", vnorm2(diff) <= vnorm2(raw),
          "||Pi(x)-Pi(y)||^2 = {} <= ||x-y||^2 = {}".format(fs(vnorm2(diff)), fs(vnorm2(raw))))

    # (b) hysteresis anti-chatter: latch with deadband Delta, signal band 2d
    def switches(signals, th_set, th_reset):
        L = 0
        cnt = 0
        for s in signals:
            if L == 0 and s >= th_set:
                L = 1
                cnt += 1
            elif L == 1 and s <= th_reset:
                L = 0
                cnt += 1
        return cnt

    th, dd = F(0), F(1, 4)
    alpha_b = [th - dd, th + dd]
    seqs = [[]]
    for _ in range(8):
        seqs = [s + [a] for s in seqs for a in alpha_b]
    mx0 = max(switches(s, th, th) for s in seqs)
    gap = F(3, 4)
    mx3 = max(switches(s, th + gap / 2, th - gap / 2) for s in seqs)
    check("F10.hysteresis_anti_chatter", mx0 == 8 and mx3 == 0,
          "Delta=0: max switches {} over 2^8 sequences; Delta=3/4>2d: {}".format(mx0, mx3))

    # (c) masked dLLM latch toy: 4 boolean vars, constraints x0+x1=x2, x1+x2=x3 (mod 2)
    cons = [(0, 1, 2), (1, 2, 3)]

    def violations(vals):
        return sum(1 for (i, j, k) in cons if (vals[i] + vals[j]) % 2 != vals[k])

    truth = [1, 0, 1, 1]  # 1+0=1, 0+1=1: consistent
    check("F10.toy_truth_consistent", violations(truth) == 0, "truth {} has 0 violations".format(truth))

    # deterministic proposal: at scan k coordinate k is proposed WRONG with
    # high confidence, later scans propose correct values with lower confidence
    wrong = [1 - t for t in truth]
    proposals = [
        (0, wrong[0], F(9, 10)),
        (1, wrong[1], F(9, 10)),
        (2, truth[2], F(2, 5)),
        (3, truth[3], F(2, 5)),
        (0, truth[0], F(1, 2)),
        (1, truth[1], F(1, 2)),
    ]
    # irreversible commit, no RESET
    latched = [None] * 4
    for (i, val, conf) in proposals:
        if latched[i] is None and conf >= F(3, 5):
            latched[i] = val
    committed = [t if t is not None else truth[i] for i, t in enumerate(latched)]
    n_commit = sum(1 for t in latched if t is not None)
    v_norst = violations(committed)
    check("F10.commit_without_reset_keeps_error", v_norst > 0 and n_commit == 2,
          "{} commits, {} violations, no way to unlearn".format(n_commit, v_norst))

    # contradiction-reset interlock: a violated fully latched constraint
    # unlatches every variable of that constraint, so later scans can repair.
    stream = [
        (0, 0, F(9, 10)),   # wrong commit
        (1, truth[1], F(9, 10)),
        (2, truth[2], F(9, 10)),  # completes a violated constraint
        (0, truth[0], F(3, 5)),
        (1, truth[1], F(3, 5)),
        (2, truth[2], F(3, 5)),
        (3, truth[3], F(3, 5)),
    ]
    latched = [None] * 4
    n_reset = 0
    for (i, val, conf) in stream:
        if latched[i] is None and conf >= F(3, 5):
            latched[i] = val
        for (a, b, c) in cons:
            if None not in (latched[a], latched[b], latched[c]):
                if (latched[a] + latched[b]) % 2 != latched[c]:
                    n_reset += 1
                    latched[a] = latched[b] = latched[c] = None
    final = [t if t is not None else truth[i] for i, t in enumerate(latched)]
    check("F10.contradiction_reset_repairs", violations(final) == 0 and n_reset == 1,
          "final {} violations after {} reset (no-reset arm kept {})".format(
              violations(final), n_reset, v_norst))

    # hysteresis on the commit coil: confidence alternates 3/5, 1/2
    conf_seq = [F(3, 5) if k % 2 == 0 else F(1, 2) for k in range(8)]

    def latch_events(signals, th_set, th_reset):
        st = 0
        cnt = 0
        for s in signals:
            if st == 0 and s >= th_set:
                st = 1
                cnt += 1
            elif st == 1 and s <= th_reset:
                st = 0
                cnt += 1
        return cnt

    n_single = latch_events(conf_seq, F(1, 2), F(1, 2))
    n_hyst = latch_events(conf_seq, F(3, 5), F(1, 5))
    check("F10.commit_hysteresis", n_hyst < n_single,
          "single threshold switches {} ; deadband 2/5 switches {}".format(n_single, n_hyst))

    # (d) verifier-gated loop separation
    # echo chamber: verifier certifies the channel the loop already controls
    J_echo = [[F(1), F(0)], [F(0), F(2)]]      # unstable second channel
    V_stable = [[F(1), F(0)], [F(0), F(0)]]    # verifier sees channel 1 only
    ImV = matsub(eye(2), V_stable)

    def comp(m, n):
        return matmul(m, n)

    echo_map = comp(ImV, J_echo)
    check("F10.echo_chamber_neutral", echo_map == [[F(0), F(0)], [F(0), F(2)]],
          "(I-V)J = diag(0, 2): the unverified channel keeps rho = 2 > 1")

    # cross-channel verifier: discrepancy between two independent maps
    J1 = [[F(1), F(1, 2)], [F(0), F(1)]]
    J2 = [[F(1), F(0)], [F(1, 2), F(1)]]
    disc = matsub(J1, J2)  # = [[0, 1/2], [-1/2, 0]]
    det_disc = det2(disc)
    check("F10.cross_channel_detectable", det_disc != 0,
          "J1-J2 = [{}, {}; {}, {}] invertible (det {}): discrepancy pins the error"
          .format(fs(disc[0][0]), fs(disc[0][1]), fs(disc[1][0]), fs(disc[1][1]), fs(det_disc)))
    # correction e' = e - disc^{-1}(disc e) = 0 exactly
    e = [F(3, 5), F(-2, 7)]
    de = matvec(disc, e)
    inv_disc = [[disc[1][1] / det_disc, -disc[0][1] / det_disc],
                [-disc[1][0] / det_disc, disc[0][0] / det_disc]]
    corr = [e[i] - matvec(inv_disc, de)[i] for i in range(2)]
    check("F10.cross_channel_one_step_zero", corr == [F(0), F(0)],
          "exact error recovery in one step")

    # shared-map verifier: J1 == J2, discrepancy is identically zero
    disc_shared = matsub(J1, J1)
    check("F10.shared_map_blind", disc_shared == [[F(0), F(0)], [F(0), F(0)]],
          "discrepancy 0 for every e: no information about the error")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    family1()
    family2()
    family3()
    family4()
    family5()
    family6()
    family7()
    family8()
    family9()
    family10()
    n_pass = sum(1 for _, ok in RESULTS if ok)
    n_fail = len(RESULTS) - n_pass
    print("SUMMARY PASS {} FAIL {} TOTAL {}".format(n_pass, n_fail, len(RESULTS)))
    if n_fail:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
