#!/usr/bin/env python3
"""
Relaminarization diffusion exact rational verification (R1-R4).

Pure Python, exact rational arithmetic (fractions.Fraction / int).
0 floats, 0 bare asserts, deterministic. Exit 1 on any failure.
Self-audits both facts with the ast module before printing the tally.

Families
  R1  Non-normal bypass amplification vs Reynolds-Orr relaminarization.
      J = [[-1,5],[0,-1]]: Re(lambda) = -1 < 0 (double), yet
      lambda_max(S) = 3/2 > 0 (positive numerical abscissa) and
      [S, Omega] != 0. Euler step h = 1/2 has |1 + h*lambda| = 1/2 < 1
      but ||x_1||^2 = 13/2 > ||x_0||^2 = 1 (finite-time blowup),
      then decays (transient). Negative control: symmetrization alone
      (Omega = 0) DIVERGES (step eigenvalue 7/4 > 1). Relaminarization
      operator J_r = S - (lambda_max(S) + gamma) I with gamma = 1/2:
      symmetric, lambda_max = -gamma, Euler h = 1/4 contracts
      monotonically at EVERY step (rho = 7/8).
  R2  Exact discrete Helmholtz-Hodge decomposition on a 3x3 grid graph.
      v = g + c with g = grad(phi) exact, c divergence-free with
      circulation 4 around the center cell. <g, c> = 0 exactly,
      ||v||^2 = ||g||^2 + ||c||^2 (Pythagoras), curl projection
      preserves div exactly and strictly reduces action by ||c||^2 = 4.
      Negative control: removing the gradient instead destroys div.
  R3  Anisotropic honeycomb/nozzle relaminarization vs isotropic damping
      vs Tweedie/Woodbury-Tikhonov resolvent. Transverse damper
      D = I - beta(I - v_hat v_hat^T) preserves the streamline exactly
      and damps transverse eddies by (1-beta); exact duality with the
      RMSNorm radial annihilator I - x_hat x_hat^T (same projector
      algebra, distinguished direction swapped: velocity-transverse vs
      state-radial). Batchelor-Proudman nozzle diag(1/c, sqrt(c))
      contracts longitudinal covariance energy by 1/c^2 and amplifies
      transverse by c. Resolvent (Sigma + lam I)^-1 Sigma is isotropic
      in the eigenbasis (commutes with Sigma, gains sigma/(sigma+lam));
      the honeycomb damper does NOT commute (direction-selective).
      Negative control: isotropic damping destroys the laminar mean
      mode that the honeycomb preserves exactly.
  R4  Scale-selective spectral hyperviscosity vs over-damping collapse
      on exact Hadamard modes k = 1..4. p = 2 gain 1/(1+nu k^4)
      suppresses k = 4 by 1/129 vs p = 1 gain 1/9 at EQUAL k = 1
      preservation (2/3 both), selectivity 86 vs 6. Tweedie bridge:
      resolvent gain sigma_k/(sigma_k + nu) with sigma_k = 1/k^(2p)
      IS the p-filter exactly. Negative control: nu = 2 collapses
      k = 1 (gain 1/3 < 1/2); collapse threshold nu = 1 exact.

Determinism: no floats, no dict/set iteration order dependence in
output, no time, no randomness. Byte-identical stdout across:
  python3 -I -B
  python3 -I -O -B
  python3 -I -B -W error
"""

import ast
import sys
from fractions import Fraction as F
from pathlib import Path

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    status = "PASS" if ok else "FAIL"
    line = "CHECK {} {} {}".format(name, status, detail).rstrip()
    print(line)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def mat_vec(M, v):
    return [dot(row, v) for row in M]


def mat_mul(A, B):
    n = len(A)
    m = len(B[0])
    Bt = [[B[i][j] for i in range(len(B))] for j in range(m)]
    return [[dot(A[i], Bt[j]) for j in range(m)] for i in range(n)]


def eye(n):
    return [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]


def outer(a, b):
    return [[a[i] * b[j] for j in range(len(b))] for i in range(len(a))]


def scale(M, c):
    return [[c * M[i][j] for j in range(len(M[0]))] for i in range(len(M))]


def sub(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def add(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def transpose(M):
    return [[M[j][i] for j in range(len(M))] for i in range(len(M[0]))]


def det2(M):
    return M[0][0] * M[1][1] - M[0][1] * M[1][0]


def quad(M, v):
    return dot(v, mat_vec(M, v))


# ==========================================================================
# R1: Non-normal bypass amplification vs Reynolds-Orr relaminarization
# ==========================================================================

def r1_family():
    J = [[F(-1), F(5)], [F(0), F(-1)]]
    tr = J[0][0] + J[1][1]
    det = det2(J)
    # 2x2: Re(lambda) < 0 for both eigenvalues iff tr < 0 and det > 0.
    check("r1.eigen_re_negative",
          tr < 0 and det > 0 and tr * tr - 4 * det == 0,
          "tr={} det={} disc={} (double eigenvalue -1)".format(tr, det, tr * tr - 4 * det))
    check("r1.eigenvalue_minus_one_exact",
          det2(sub(J, scale(eye(2), F(-1)))) == 0,
          "det(J + I) = 0")

    S = scale(add(J, transpose(J)), F(1, 2))
    Om = scale(sub(J, transpose(J)), F(1, 2))
    check("r1.omega_nonzero",
          Om[0][1] != 0 or Om[1][0] != 0,
          "Omega[0][1]={}".format(Om[0][1]))
    # lambda_max(S) = 3/2 > 0: positive numerical abscissa (bypass).
    check("r1.numerical_abscissa_positive",
          det2(sub(S, scale(eye(2), F(3, 2)))) == 0 and F(3, 2) > 0,
          "lambda_max(S)=3/2 > 0 although Re(lambda(J))=-1 < 0")
    check("r1.S_eigen_pair",
          (S[0][0] + S[1][1]) == F(3, 2) + F(-7, 2)
          and det2(S) == F(3, 2) * F(-7, 2),
          "eigen(S) = {3/2, -7/2}")
    comm = sub(mat_mul(S, Om), mat_mul(Om, S))
    check("r1.non_normal_commutator",
          any(comm[i][j] != 0 for i in range(2) for j in range(2)),
          "[S,Omega] != 0 (non-normality)")

    # Reynolds-Orr identity: skew part drops out of the energy rate.
    tests = [[F(1), F(0)], [F(0), F(1)], [F(1), F(1)],
             [F(2), F(-3)], [F(1, 2), F(3, 4)]]
    ok = all(dot(x, mat_vec(J, x)) == dot(x, mat_vec(S, x)) for x in tests)
    check("r1.reynolds_orr_skew_drops", ok,
          "<x,Jx> = <x,Sx> exactly (Omega contributes 0 to dE/dt)")

    # Euler step h = 1/2: spectrally contractive yet amplifying.
    h = F(1, 2)
    M = add(eye(2), scale(J, h))
    check("r1.euler_eigen_contractive",
          abs(F(1) + h * F(-1)) < 1,
          "|1 + h*lambda| = 1/2 < 1")
    x0 = [F(0), F(1)]
    x1 = mat_vec(M, x0)
    n0 = dot(x0, x0)
    n1 = dot(x1, x1)
    check("r1.finite_time_blowup", n1 > n0,
          "||x1||^2={} > ||x0||^2={} (bypass amplification)".format(n1, n0))
    cur = x0
    norms = [n0]
    for _ in range(12):
        cur = mat_vec(M, cur)
        norms.append(dot(cur, cur))
    check("r1.transient_then_decay",
          max(norms) > n0 and norms[-1] < n0,
          "max={} final={} (transient growth, asymptotic decay)".format(max(norms), norms[-1]))

    # Negative control: symmetrization alone (Omega = 0) DIVERGES.
    Ms = add(eye(2), scale(S, h))
    check("r1.symmetrization_alone_diverges",
          det2(sub(Ms, scale(eye(2), F(7, 4)))) == 0 and abs(F(7, 4)) > 1,
          "step eigenvalue 7/4 > 1: curl removal alone is NOT relaminarization")
    y1 = mat_vec(Ms, x0)
    check("r1.sym_step_grows", dot(y1, y1) > n0,
          "||Ms x0||^2={} > 1".format(dot(y1, y1)))

    # Relaminarization operator: shift S below -gamma.
    gamma = F(1, 2)
    mu = F(3, 2) + gamma
    Jr = sub(S, scale(eye(2), mu))
    check("r1.relam_symmetric", Jr == transpose(Jr),
          "Omega(J_r) = 0")
    check("r1.relam_abscissa_minus_gamma",
          det2(sub(Jr, scale(eye(2), F(-1, 2)))) == 0,
          "lambda_max(J_r) = -1/2 = -gamma")
    check("r1.relam_eigen_pair",
          (Jr[0][0] + Jr[1][1]) == F(-1, 2) + F(-11, 2)
          and det2(Jr) == F(-1, 2) * F(-11, 2),
          "eigen(J_r) = {-1/2, -11/2}")
    grid = [[F(i, 2), F(j, 2)] for i in range(-2, 3) for j in range(-2, 3)
            if (i, j) != (0, 0)]
    ok = all(dot(x, mat_vec(Jr, x)) <= -gamma * dot(x, x) for x in grid)
    check("r1.relam_reynolds_orr_monotone", ok,
          "<x,J_r x> <= -gamma ||x||^2 on 24-point rational grid")
    hr = F(1, 4)
    Mr = add(eye(2), scale(Jr, hr))
    check("r1.relam_step_symmetric", Mr == transpose(Mr), "M_r symmetric")
    check("r1.relam_step_eigen",
          det2(sub(Mr, scale(eye(2), F(7, 8)))) == 0
          and det2(sub(Mr, scale(eye(2), F(-3, 8)))) == 0,
          "eigen(M_r) = {7/8, -3/8}, rho = 7/8 < 1")
    ok = all(dot(mat_vec(Mr, x), mat_vec(Mr, x)) * 64 <= 49 * dot(x, x)
             for x in grid)
    check("r1.relam_step_norm_bound", ok,
          "||M_r x||^2 <= (49/64) ||x||^2 on grid (rho^2 = 49/64)")
    cur = x0
    prev = dot(cur, cur)
    dec = True
    for _ in range(8):
        cur = mat_vec(Mr, cur)
        nn = dot(cur, cur)
        if not nn < prev:
            dec = False
        prev = nn
    check("r1.relam_trajectory_monotone", dec,
          "8 Euler steps, strictly decreasing norm at EVERY step")


# ==========================================================================
# R2: Exact discrete Helmholtz-Hodge decomposition on a 3x3 grid graph
# ==========================================================================

def r2_family():
    nodes = [(i, j) for i in range(3) for j in range(3)]
    edges = []
    for i in range(3):
        for j in range(2):
            edges.append(("h{}{}".format(i, j), (i, j), (i, j + 1)))
    for i in range(2):
        for j in range(3):
            edges.append(("v{}{}".format(i, j), (i, j), (i + 1, j)))
    phi = {(i, j): F(i * i + 2 * j + i * j) for (i, j) in nodes}
    g = {name: phi[head] - phi[tail] for (name, tail, head) in edges}
    c = {name: F(0) for (name, _, _) in edges}
    # Solenoidal circulation around the center cell (CCW).
    c["h00"] = F(1)
    c["v01"] = F(1)
    c["h10"] = F(-1)
    c["v00"] = F(-1)
    v = {name: g[name] + c[name] for (name, _, _) in edges}

    def div(field, node):
        out = sum(field[name] for (name, tail, head) in edges if tail == node)
        inn = sum(field[name] for (name, tail, head) in edges if head == node)
        return out - inn

    def circulation(field, i, j):
        # Cell with lower-left corner (i, j), counter-clockwise.
        return (field["h{}{}".format(i, j)]
                + field["v{}{}".format(i, j + 1)]
                - field["h{}{}".format(i + 1, j)]
                - field["v{}{}".format(i, j)])

    check("r2.solenoidal_divergence_free",
          all(div(c, n) == 0 for n in nodes),
          "div(c) = 0 at all 9 nodes")
    check("r2.nonzero_circulation",
          circulation(c, 0, 0) == 4,
          "circulation of c around center cell = 4 != 0")
    inner = sum(g[name] * c[name] for (name, _, _) in edges)
    check("r2.exact_orthogonality", inner == 0,
          "<g, c> = 0 exactly (telescoping around the closed loop)")
    n_g = sum(x * x for x in g.values())
    n_c = sum(x * x for x in c.values())
    n_v = sum(x * x for x in v.values())
    check("r2.pythagorean_split",
          n_v == n_g + n_c and n_c == 4,
          "||v||^2 = {} = {} + {} (Pythagoras)".format(n_v, n_g, n_c))
    check("r2.gradient_curl_free_all_cells",
          all(circulation(g, i, j) == 0 for i in range(2) for j in range(2)),
          "circulation of grad(phi) = 0 around all 4 cells")
    # Curl projection: remove the solenoidal part, keep the gradient.
    vproj = dict(g)
    check("r2.projection_preserves_divergence",
          all(div(vproj, n) == div(v, n) for n in nodes),
          "div(g) = div(v) at every node (div(c) = 0)")
    n_proj = sum(x * x for x in vproj.values())
    check("r2.projection_reduces_action",
          n_proj < n_v and n_v - n_proj == 4,
          "action {} -> {} (strict reduction by ||c||^2 = 4)".format(n_v, n_proj))
    # Negative control: removing the gradient instead destroys divergence.
    check("r2.gradient_removal_destroys_divergence",
          any(div(v, n) != 0 for n in nodes)
          and all(div(c, n) == 0 for n in nodes),
          "keeping only c zeroes div everywhere while div(v) != 0 somewhere")


# ==========================================================================
# R3: Honeycomb/nozzle anisotropy vs isotropic damping vs Tweedie resolvent
# ==========================================================================

def r3_family():
    v = [F(3), F(4)]
    vh = [F(3, 5), F(4, 5)]
    check("r3.vhat_unit", dot(vh, vh) == 1 and dot(v, v) == 25,
          "v = (3,4), ||v|| = 5 exact, v_hat rational")
    P = sub(eye(2), outer(vh, vh))
    check("r3.P_symmetric", P == transpose(P), "P_perp symmetric")
    check("r3.P_idempotent", mat_mul(P, P) == P, "P_perp^2 = P_perp")
    check("r3.P_annihilates_streamwise",
          mat_vec(P, v) == [F(0), F(0)],
          "P_perp v = 0")
    w = [F(4), F(-3)]
    check("r3.w_perp_v", dot(v, w) == 0, "w = (4,-3) perpendicular to v")
    check("r3.P_preserves_transverse", mat_vec(P, w) == w,
          "P_perp w = w")
    check("r3.P_trace", P[0][0] + P[1][1] == 1,
          "trace(P_perp) = 1 = n - 1 (rank n-1 projector)")
    beta = F(1, 2)
    D = sub(eye(2), scale(P, beta))
    check("r3.damper_preserves_streamline", mat_vec(D, v) == v,
          "D v = v (mean flow untouched)")
    check("r3.damper_damps_transverse",
          mat_vec(D, w) == [F(1, 2) * w[0], F(1, 2) * w[1]],
          "D w = (1 - beta) w (eddy halved)")
    D2 = add(scale(eye(2), F(1) - beta), scale(outer(vh, vh), beta))
    check("r3.damper_form_identity", D == D2,
          "D = (1-beta) I + beta v_hat v_hat^T")

    # Exact duality: RMSNorm radial annihilator, same projector algebra.
    x = [F(5), F(12)]
    xh = [F(5, 13), F(12, 13)]
    check("r3.xhat_unit", dot(xh, xh) == 1 and dot(x, x) == 169,
          "x = (5,12), ||x|| = 13 exact")
    R = sub(eye(2), outer(xh, xh))
    u = [F(12), F(-5)]
    check("r3.R_symmetric_idempotent",
          R == transpose(R) and mat_mul(R, R) == R,
          "R symmetric, R^2 = R")
    check("r3.R_annihilates_radial", mat_vec(R, x) == [F(0), F(0)],
          "R x = 0 (state-radial annihilated)")
    check("r3.R_preserves_tangential",
          dot(x, u) == 0 and mat_vec(R, u) == u,
          "R u = u for u perp x (tangential preserved)")
    check("r3.R_trace", R[0][0] + R[1][1] == 1,
          "trace(R) = 1 = n - 1")
    check("r3.duality_same_algebra",
          mat_mul(P, P) == P and mat_mul(R, R) == R
          and P[0][0] + P[1][1] == R[0][0] + R[1][1],
          "honeycomb (velocity-transverse) and RMSNorm (state-radial) "
          "share the exact rank-(n-1) projector algebra; only the "
          "distinguished direction is swapped")

    # Batchelor-Proudman contraction nozzle, c = 4, sqrt(c) = 2 exact.
    cnozzle = F(4)
    A = [[F(1, 4), F(0)], [F(0), F(2)]]
    check("r3.nozzle_sqrt_exact", F(2) * F(2) == cnozzle,
          "sqrt(4) = 2 rational")
    Sigma = [[F(4), F(1)], [F(1), F(9)]]
    Sp = mat_mul(mat_mul(A, Sigma), transpose(A))
    check("r3.nozzle_longitudinal_energy",
          Sp[0][0] == Sigma[0][0] / (cnozzle * cnozzle),
          "longitudinal variance 4 -> 1/4 = 4/c^2 (energy contracted 1/c^2)")
    check("r3.nozzle_transverse_energy",
          Sp[1][1] == Sigma[1][1] * cnozzle,
          "transverse variance 9 -> 36 = 9c (vortex stretching)")
    aniso_before = Sigma[1][1] / Sigma[0][0]
    aniso_after = Sp[1][1] / Sp[0][0]
    check("r3.nozzle_anisotropy_reshaped",
          aniso_before == F(9, 4) and aniso_after == F(144)
          and aniso_after == aniso_before * cnozzle * cnozzle * cnozzle,
          "Reynolds-stress anisotropy 9/4 -> 144 (factor c^3 = 64)")

    # Honeycomb damper on the covariance: streamwise preserved exactly.
    Sd = mat_mul(mat_mul(D, Sigma), transpose(D))
    what = [F(4, 5), F(-3, 5)]
    check("r3.honeycomb_preserves_streamwise_variance",
          quad(Sd, vh) == quad(Sigma, vh),
          "v_hat^T Sigma' v_hat = {} exactly".format(quad(Sigma, vh)))
    check("r3.honeycomb_damps_transverse_variance",
          quad(Sd, what) == quad(Sigma, what) * F(1, 4),
          "transverse variance scaled by (1-beta)^2 = 1/4")
    # Negative control: isotropic damping destroys the laminar mean mode.
    Diso = scale(eye(2), F(1) - beta)
    Si = mat_mul(mat_mul(Diso, Sigma), transpose(Diso))
    check("r3.isotropic_destroys_mean_mode",
          quad(Si, vh) == quad(Sigma, vh) * F(1, 4)
          and quad(Si, vh) < quad(Sd, vh),
          "isotropic (1-beta)I cuts the mean mode to 1/4 while the "
          "honeycomb preserves it exactly")

    # Tweedie / Woodbury-Tikhonov resolvent: isotropic in the eigenbasis.
    S2 = [[F(2), F(1)], [F(1), F(2)]]
    lam = F(1)
    Mres = add(S2, scale(eye(2), lam))
    dM = det2(Mres)
    invM = [[Mres[1][1] / dM, -Mres[0][1] / dM],
            [-Mres[1][0] / dM, Mres[0][0] / dM]]
    Res = mat_mul(invM, S2)
    check("r3.resolvent_exact",
          Res == [[F(5, 8), F(1, 8)], [F(1, 8), F(5, 8)]],
          "(Sigma + I)^-1 Sigma = (1/8)[[5,1],[1,5]]")
    check("r3.S2_eigen",
          det2(sub(S2, scale(eye(2), F(3)))) == 0
          and det2(sub(S2, scale(eye(2), F(1)))) == 0,
          "eigen(Sigma) = {3, 1}")
    check("r3.resolvent_gains",
          det2(sub(Res, scale(eye(2), F(3, 4)))) == 0
          and det2(sub(Res, scale(eye(2), F(1, 2)))) == 0
          and F(3, 4) == F(3) / (F(3) + lam)
          and F(1, 2) == F(1) / (F(1) + lam),
          "gains sigma/(sigma+lam) = {3/4, 1/2} exact")
    check("r3.resolvent_commutes",
          mat_mul(Res, S2) == mat_mul(S2, Res),
          "resolvent commutes with Sigma (isotropic, scale-selective)")
    check("r3.honeycomb_noncommuting",
          mat_mul(D, S2) != mat_mul(S2, D),
          "honeycomb damper does NOT commute (direction-selective)")


# ==========================================================================
# R4: Scale-selective spectral hyperviscosity vs over-damping collapse
# ==========================================================================

def r4_family():
    H = [[F(1), F(1), F(1), F(1)],
         [F(1), F(-1), F(1), F(-1)],
         [F(1), F(1), F(-1), F(-1)],
         [F(1), F(-1), F(-1), F(1)]]
    Ht = transpose(H)
    check("r4.hadamard_orthogonal",
          mat_mul(H, Ht) == scale(eye(4), F(4)),
          "H H^T = 4 I exact (rational Hadamard modes)")
    x = [F(1), F(2), F(4), F(8)]
    c = [dot(Ht[i], x) / 4 for i in range(4)]
    check("r4.mode_decomposition",
          mat_vec(H, c) == x,
          "x = H c with c = H^T x / 4 exact, c = {}".format([str(ci) for ci in c]))

    nu = F(1, 2)
    ks = [1, 2, 3, 4]
    g1 = [F(1) / (F(1) + nu * F(k * k)) for k in ks]
    g2 = [F(1) / (F(1) + nu * F(k ** 4)) for k in ks]
    check("r4.gains_p1_exact",
          g1 == [F(2, 3), F(1, 3), F(2, 11), F(1, 9)],
          "p=1 gains = {}".format([str(g) for g in g1]))
    check("r4.gains_p2_exact",
          g2 == [F(2, 3), F(1, 9), F(2, 83), F(1, 129)],
          "p=2 gains = {}".format([str(g) for g in g2]))
    check("r4.equal_lowk_preservation", g1[0] == g2[0],
          "k=1 gain 2/3 for BOTH p (equal laminar preservation)")
    check("r4.hyper_suppresses_highk_harder",
          g2[3] < g1[3] and g1[3] / g2[3] == F(43, 3),
          "k=4: p=2 gain 1/129 vs p=1 gain 1/9 (43/3 times harder)")
    sel1 = g1[0] / g1[3]
    sel2 = g2[0] / g2[3]
    check("r4.selectivity_ratio",
          sel1 == 6 and sel2 == 86 and sel2 > sel1,
          "selectivity g(1)/g(4): p=1 -> 6, p=2 -> 86")

    # Tweedie bridge: the verified resolvent IS the spectral viscosity.
    ok1 = all((F(1, k * k)) / (F(1, k * k) + nu) == g1[k - 1] for k in ks)
    ok2 = all((F(1, k ** 4)) / (F(1, k ** 4) + nu) == g2[k - 1] for k in ks)
    check("r4.tweedie_resolvent_is_spectral_viscosity", ok1 and ok2,
          "sigma_k/(sigma_k+nu) with sigma_k = 1/k^(2p) equals the "
          "p-filter gain 1/(1+nu k^(2p)) for k = 1..4")

    cf = [g2[i] * c[i] for i in range(4)]
    e_before = sum(ci * ci for ci in c)
    e_after = sum(ci * ci for ci in cf)
    check("r4.filter_reduces_energy", e_after < e_before,
          "energy {} -> {}".format(e_before, e_after))
    check("r4.mode4_energy_ratio",
          cf[3] * cf[3] == c[3] * c[3] * g2[3] * g2[3]
          and cf[3] * cf[3] * 16641 == c[3] * c[3],
          "mode-4 energy scaled by g_4^2 = 1/16641 exactly")
    frac_before = c[3] * c[3] / e_before
    frac_after = cf[3] * cf[3] / e_after
    check("r4.highk_fraction_drops", frac_after < frac_before,
          "mode-4 energy fraction {} -> {}".format(frac_before, frac_after))

    # Negative control: over-damping collapses the laminar k = 1 mode.
    nu_bad = F(2)
    g_bad = F(1) / (F(1) + nu_bad)
    check("r4.overdamping_collapses_k1",
          g_bad == F(1, 3) and g_bad < F(1, 2),
          "nu=2: k=1 gain 1/3 < 1/2 (signal collapsed)")
    check("r4.operating_window",
          g2[0] >= F(1, 2) and g2[3] <= F(1, 100),
          "nu=1/2: k=1 kept (2/3), k=4 annihilated (1/129 <= 1/100)")
    check("r4.collapse_threshold_exact",
          F(1) / (F(1) + F(1)) == F(1, 2)
          and F(1) / (F(1) + F(1, 2)) > F(1, 2)
          and F(1) / (F(1) + F(2)) < F(1, 2),
          "gain 1/(1+nu) >= 1/2 iff nu <= 1 (sharp threshold)")
    sweep = [F(1, 4), F(1, 2), F(1), F(2)]
    gains_k4 = [F(1) / (F(1) + n * F(256)) for n in sweep]
    check("r4.monotone_in_nu",
          all(gains_k4[i] > gains_k4[i + 1] for i in range(3)),
          "k=4 gain strictly decreasing over nu sweep {}".format(
              [str(n) for n in sweep]))


# ==========================================================================
# Main
# ==========================================================================

def main():
    print("Relaminarization diffusion exact rational verification (R1-R4)")
    r1_family()
    r2_family()
    r3_family()
    r4_family()
    source = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    n_assert = sum(isinstance(node, ast.Assert) for node in ast.walk(tree))
    n_float = sum(isinstance(node, ast.Constant) and isinstance(node.value, float)
                  for node in ast.walk(tree))
    check("audit.zero_bare_asserts", n_assert == 0,
          "bare_asserts={}".format(n_assert))
    check("audit.zero_float_literals", n_float == 0,
          "float_literals={}".format(n_float))
    n_pass = sum(1 for _, ok in RESULTS if ok)
    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print("RELAM_CHECKS={}".format(len(RESULTS)))
    print("RELAM_PASS={}".format(n_pass))
    print("RELAM_FAIL={}".format(n_fail))
    print("ALL_CHECKS_PASS={}".format(1 if n_fail == 0 else 0))
    if n_fail:
        sys.exit(1)


main()
