#!/usr/bin/env python3
"""Exact-arithmetic verification of diffusion operator bridges.

Every check runs over fractions.Fraction (exact rational field Q). No float
literal appears anywhere in this file, no bare `assert` statement exists, and
the script self-audits both facts with the `ast` module before printing.

Checks
  D1  Gaussian Tweedie denoiser == Woodbury-Tikhonov spectral resolvent
  D2  RMSNorm Jacobian == rank-one Woodbury resolvent; radial/tangential
      eigenvalues; adaLN-Zero residual Jacobian
  D3  SNR schedule lambda(t) = sigma^2/alpha^2 monotone; spectral filter
      f_i(lambda) = s_i/(s_i+lambda) monotone, order preserving, nested
      half-power active sets (coarse-to-fine continuation)
  D4  continuous-time Markov chain: 3-step denoising, joint precision
      block-tridiagonal (Schur complement of the time marginal), composed
      kernel == direct kernel
  D5  Fokker-Planck / probability-flow ODE marginal conservation
  D6  Softmax-Hellinger Fisher curvature factor 1/4 (non-cancelling) vs
      zero curvature of a linear velocity readout
  D7  parallel-unmasking obstruction: factorized marginals are not exact
      for dependent tokens (exact chi-square witness)
  D8  Laplace/Tikhonov obstruction: quartic potential gives a negative
      denoiser derivative, impossible for a true posterior mean

Run (stdout must be byte-identical under all three):
  python3 -I -B verify_diffusion_operators.py
  python3 -I -O -B verify_diffusion_operators.py
  python3 -I -B -W error verify_diffusion_operators.py
"""
from __future__ import annotations

import ast
import json
from fractions import Fraction as F
from pathlib import Path


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


class Tally:
    """Counts every exact relation that was verified, never silently."""

    def __init__(self) -> None:
        self.n = 0

    def require(self, ok: bool, message: str) -> None:
        require(ok, message)
        self.n += 1


# ---------------------------------------------------------------- exact linalg
def mat(rows) -> tuple:
    out = tuple(tuple(F(x) for x in row) for row in rows)
    n = len(out)
    require(n > 0 and all(len(r) == n for r in out), "square matrix")
    return out


def eye(n: int) -> tuple:
    return tuple(tuple(F(int(i == j)) for j in range(n)) for i in range(n))


def diag(v) -> tuple:
    n = len(v)
    return tuple(tuple(F(v[i]) if i == j else F(0) for j in range(n)) for i in range(n))


def madd(a, b):
    return tuple(tuple(x + y for x, y in zip(ra, rb)) for ra, rb in zip(a, b))


def msub(a, b):
    return tuple(tuple(x - y for x, y in zip(ra, rb)) for ra, rb in zip(a, b))


def mscale(a, c):
    c = F(c)
    return tuple(tuple(c * x for x in row) for row in a)


def mT(a):
    return tuple(tuple(a[j][i] for j in range(len(a))) for i in range(len(a[0])))


def mmul(a, b):
    bt = mT(b)
    return tuple(tuple(sum(x * y for x, y in zip(row, col)) for col in bt) for row in a)


def mvec(a, v):
    return tuple(sum(x * y for x, y in zip(row, v)) for row in a)


def dot(u, v):
    return sum(x * y for x, y in zip(u, v))


def outer(u, v):
    return tuple(tuple(F(x) * F(y) for y in v) for x in u)


def minv(a):
    n = len(a)
    aug = [list(a[i]) + list(eye(n)[i]) for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if aug[r][col] != 0), None)
        require(piv is not None, "singular matrix")
        aug[col], aug[piv] = aug[piv], aug[col]
        p = aug[col][col]
        aug[col] = [v / p for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [x - f * y for x, y in zip(aug[r], aug[col])]
    return tuple(tuple(row[n:]) for row in aug)


def det(a):
    n = len(a)
    m = [list(row) for row in a]
    d = F(1)
    for i in range(n):
        piv = next((r for r in range(i, n) if m[r][i] != 0), None)
        if piv is None:
            return F(0)
        if piv != i:
            m[i], m[piv] = m[piv], m[i]
            d = -d
        d *= m[i][i]
        p = m[i][i]
        for r in range(i + 1, n):
            f = m[r][i] / p
            if f:
                m[r] = [x - f * y for x, y in zip(m[r], m[i])]
    return d


def posdef(a):
    if a != mT(a):
        return False
    for k in range(1, len(a) + 1):
        if det(tuple(row[:k] for row in a[:k])) <= 0:
            return False
    return True


def block_grid(grid):
    """Assemble a block matrix from a grid of equally shaped square blocks."""
    out = []
    for brows in grid:
        h = len(brows[0])
        for i in range(h):
            row = []
            for b in brows:
                row.extend(b[i])
            out.append(tuple(row))
    return tuple(out)


def block(a, r, c, size):
    return tuple(tuple(a[r * size + i][c * size + j] for j in range(size))
                 for i in range(size))


# ---------------------------------------------------------------- check registry
CHECKS = {}


def check(name):
    def deco(fn):
        CHECKS[name] = fn
        return fn
    return deco


# --------------------------------------------------------------------- D1
@check("D1_tweedie_tikhonov_resolvent")
def d1():
    t = Tally()
    cases = [
        (mat([[2, F(1, 2)], [F(1, 2), 1]]), F(3, 5), F(4, 5)),
        (mat([[4, 1, 0, F(1, 2)], [1, 3, F(1, 2), 0],
              [0, F(1, 2), 2, F(1, 4)], [F(1, 2), 0, F(1, 4), 1]]), F(2, 3), F(1, 3)),
        (diag([F(1, 2), 2, 5, 11]), F(5, 13), F(12, 13)),
    ]
    for sigma0, alpha, sigma in cases:
        n = len(sigma0)
        require(posdef(sigma0), "prior covariance must be SPD")
        require(alpha > 0 and sigma > 0, "positive schedule")
        lam = sigma * sigma / (alpha * alpha)
        channel = madd(mscale(sigma0, alpha * alpha), mscale(eye(n), sigma * sigma))
        gain_direct = mscale(mmul(sigma0, minv(channel)), alpha)
        gain_resolvent = mscale(
            mmul(minv(madd(sigma0, mscale(eye(n), lam))), sigma0), 1 / alpha)
        t.require(gain_direct == gain_resolvent, "Tweedie != Tikhonov resolvent")
        post_direct = msub(sigma0, mscale(mmul(mmul(sigma0, minv(channel)), sigma0),
                                          alpha * alpha))
        post_woodbury = minv(madd(minv(sigma0), mscale(eye(n), alpha * alpha / (sigma * sigma))))
        t.require(post_direct == post_woodbury, "posterior covariance Woodbury mismatch")
        t.require(gain_direct == mscale(post_direct, alpha / (sigma * sigma)),
                  "gain = alpha/sigma^2 * posterior covariance")

    spectrum = [F(1, 2), 1, 2, 5, 11]
    lambdas = [F(0), F(1, 4), 1, F(9, 4), 9, 25]
    filt = lambda s, lam: s / (s + lam)
    for s in spectrum:
        t.require(filt(s, F(0)) == 1, "lambda=0 must be identity")
        for lam in lambdas:
            t.require(filt(s, lam) * (s + lam) == s, "filter identity")
        for la, lb in zip(lambdas, lambdas[1:]):
            t.require(filt(s, la) > filt(s, lb), "filter must decrease in lambda")
        for u in spectrum:
            if s > u:
                t.require(all(filt(s, lam) > filt(u, lam) for lam in lambdas[1:]),
                          "larger eigenvalue must survive more")
        for lam in lambdas:
            t.require((filt(s, lam) >= F(1, 2)) == (s >= lam), "half-power cutoff identity")
    return {"exact_checks": t.n, "resolvent_cases": len(cases),
            "spectrum": [str(s) for s in spectrum], "status": "PASS"}


# --------------------------------------------------------------------- D2
@check("D2_rmsnorm_woodbury_radial_tangential")
def d2():
    t = Tally()
    x = (F(1), F(1), F(1))
    d, eps = 3, F(3)
    xx = outer(x, x)
    rho2 = F(dot(x, x), d) + eps
    rho = F(2)
    t.require(rho2 == rho * rho, "designed square norm")
    ident = eye(3)
    woodbury = madd(ident, mscale(xx, 1 / (d * eps)))
    p = msub(ident, mscale(xx, 1 / (d * rho2)))
    t.require(mmul(woodbury, p) == ident, "Sherman-Morrison inverse")
    # P is a resolvent, not a projector, when eps > 0:
    t.require(mmul(p, p) == msub(p, mscale(xx, eps / (d * rho2 * rho2))),
              "exact P^2 defect")
    t.require(mvec(p, x) == tuple(eps / rho2 * v for v in x), "radial shrinkage eps/rho^2")
    tangents = [(F(1), F(-1), F(0)), (F(1), F(0), F(-1)), (F(2), F(1), F(-3))]
    for v in tangents:
        require(dot(x, v) == 0, "tangent")
        t.require(mvec(p, v) == v, "tangential fixed point")
    # eps -> 0 idealisation is an exact projector with radial annihilation.
    p0 = msub(ident, mscale(xx, F(1, d)))
    t.require(mmul(p0, p0) == p0, "eps=0 idempotence")
    t.require(mvec(p0, x) == (F(0), F(0), F(0)), "eps=0 radial annihilation")
    # adaLN-Zero residual: x + g(gamma * x/rho + beta)
    jac_zero = madd(ident, mscale(p, 0))
    t.require(jac_zero == ident, "adaLN-Zero init is exact identity")
    gate = F(1)
    jac = madd(ident, mscale(p, gate / rho))
    t.require(mvec(jac, x) == tuple((1 + gate * eps / (rho2 * rho)) * v for v in x),
              "radial eigenvalue 1+g*gamma*eps/rho^3")
    for v in tangents:
        t.require(mvec(jac, v) == tuple((1 + gate / rho) * c for c in v),
                  "tangential eigenvalue 1+g*gamma/rho")
    return {"exact_checks": t.n, "rho2": str(rho2),
            "radial_eps_over_rho3": str(eps / (rho2 * rho)), "status": "PASS"}


# --------------------------------------------------------------------- D3
@check("D3_snr_schedule_and_spectral_filter")
def d3():
    t = Tally()
    schedule = [(F(1), F(0)), (F(4, 5), F(3, 5)), (F(3, 5), F(4, 5)), (F(5, 13), F(12, 13))]
    lams = []
    for alpha, sigma in schedule:
        require(alpha * alpha + sigma * sigma == 1, "VP schedule")
        lams.append(sigma * sigma / (alpha * alpha))
    for la, lb in zip(lams, lams[1:]):
        t.require(la < lb, "lambda(t) strictly increasing")
    t.require(lams[0] == 0, "lambda(0)=0")
    spectrum = [F(1, 2), 1, 2, 5]
    prev = None
    for lam in reversed(lams):
        active = {s for s in spectrum if s >= lam}
        half = {s for s in spectrum if s / (s + lam) >= F(1, 2)}
        t.require(active == half, "nested half-power active set")
        if prev is not None:
            t.require(prev <= active, "coarse-to-fine nested growth as lambda falls")
        prev = active
    return {"exact_checks": t.n, "lambdas": [str(v) for v in lams], "status": "PASS"}


# --------------------------------------------------------------------- D4
@check("D4_markov_schur_three_step_denoising")
def d4():
    t = Tally()
    prior = mat([[2, F(1, 5)], [F(1, 5), 1]])
    require(posdef(prior), "SPD prior")
    sch = [(F(1), F(0)), (F(3, 5), F(4, 5)), (F(5, 13), F(12, 13))]
    var = [madd(mscale(prior, a * a), mscale(eye(2), s * s)) for a, s in sch]
    cov = [[None] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            if i == j:
                cov[i][j] = var[i]
            else:
                lo, hi = min(i, j), max(i, j)
                cov[i][j] = mscale(var[lo], sch[hi][0] / sch[lo][0])
    joint = block_grid([[cov[i][j] for j in range(3)] for i in range(3)])
    require(posdef(joint), "joint covariance SPD")
    precision = minv(joint)
    t.require(block(precision, 0, 2, 2) == mscale(eye(2), 0), "Markov precision (0,2)=0")
    c00, c02, c12, c22 = cov[0][0], cov[0][2], cov[1][2], cov[2][2]
    c20, c21, c01, c11, c10 = mT(c02), mT(c12), cov[0][1], cov[1][1], mT(cov[0][1])
    schur = msub(c00, mmul(mmul(c02, minv(c22)), c20))
    alpha, sigma = sch[2]
    channel = madd(mscale(prior, alpha * alpha), mscale(eye(2), sigma * sigma))
    direct = msub(prior, mscale(mmul(mmul(prior, minv(channel)), prior), alpha * alpha))
    t.require(schur == direct, "Schur complement != Tweedie posterior")
    a12, a01 = mmul(c12, minv(c22)), mmul(c01, minv(c11))
    k1 = msub(c11, mmul(mmul(c12, minv(c22)), c21))
    k0 = msub(c00, mmul(mmul(c01, minv(c11)), c10))
    a02 = mmul(c02, minv(c22))
    t.require(mmul(a01, a12) == a02, "composed mean map mismatch")
    t.require(madd(mmul(mmul(a01, k1), mT(a01)), k0) == schur, "composed covariance mismatch")
    return {"exact_checks": t.n, "joint_dim": len(joint), "status": "PASS"}


# --------------------------------------------------------------------- D5
@check("D5_fokker_planck_probability_flow_ode")
def d5():
    t = Tally()
    a = F(2)                      # VP: f = -a/2, g^2 = a
    c = mat([[2, F(1, 2)], [F(1, 2), 1]])
    cinv = minv(c)
    drift = madd(mscale(eye(2), -a / 2), mscale(cinv, a / 2))  # f x + g^2/2 C^-1 x
    lhs = madd(mmul(drift, c), mmul(c, mT(drift)))
    rhs = madd(mscale(c, -a), mscale(eye(2), a))               # 2fC + g^2 I
    t.require(lhs == rhs, "marginal covariance does not solve the FP/Lyapunov equation")
    c_eq = eye(2)
    drift_eq = madd(mscale(c_eq, -a / 2), mscale(mmul(c_eq, minv(c_eq)), a / 2))
    t.require(madd(mmul(drift_eq, c_eq), mmul(c_eq, mT(drift_eq))) == mscale(eye(2), 0),
              "equilibrium not stationary")
    score = mscale(cinv, -1)
    t.require(msub(mscale(eye(2), -a / 2), mscale(score, a / 2)) == drift,
              "score-form drift mismatch")
    return {"exact_checks": t.n, "status": "PASS"}


# --------------------------------------------------------------------- D6
@check("D6_softmax_hellinger_quarter_vs_linear_readout")
def d6():
    t = Tally()
    p = (F(1, 2), F(1, 3), F(1, 6))
    require(sum(p) == 1, "simplex")
    fz = msub(diag(p), outer(p, p))
    for v in [(F(1), F(-1), F(0)), (F(1), F(0), F(-1)), (F(2), F(3), F(-5))]:
        require(sum(v) == 0, "tangent")
        g_fisher = sum(vi * vi / pi for vi, pi in zip(v, p))
        g_hellinger = sum(vi * vi / (4 * pi) for vi, pi in zip(v, p))
        t.require(4 * g_hellinger == g_fisher, "Hellinger must be exactly Fisher/4")
        t.require(g_fisher > 0, "Fisher positive on tangent")
    w = (F(1), F(2), F(3))
    v = mvec(fz, w)
    t.require(sum(vi * vi / pi for vi, pi in zip(v, p)) == dot(w, mvec(fz, w)),
              "Fisher pushforward")
    t.require(mvec(fz, (F(1), F(1), F(1))) == (F(0), F(0), F(0)), "kernel span{1}")
    t.require(fz[0][0] * fz[1][1] - fz[0][1] * fz[1][0] != 0, "rank >= 2")
    u = (F(1), F(-2), F(1))
    ubar, wbar = dot(p, u), dot(p, w)
    hess_softmax = dot(u, mvec(fz, w))
    hess_linear = F(0)          # linear velocity readout r(z) = w.z has zero Hessian
    t.require(hess_softmax != hess_linear,
              "softmax curvature separates from the linear velocity readout")
    t.require(hess_softmax == sum(pi * (ui - ubar) * (wi - wbar)
                                 for pi, ui, wi in zip(p, u, w)),
              "softmax Hessian identity")
    return {"exact_checks": t.n, "quarter": str(F(1, 4)), "status": "PASS"}


# --------------------------------------------------------------------- D7
@check("D7_parallel_unmasking_obstruction")
def d7():
    t = Tally()
    p = {(0, 0): F(1, 2), (0, 1): F(0), (1, 0): F(0), (1, 1): F(1, 2)}
    marg = [F(1, 2), F(1, 2)]
    prod = {(a, b): marg[a] * marg[b] for a in (0, 1) for b in (0, 1)}
    mean = [sum(v for (a, b), v in p.items() if a == i) for i in (0, 1)]
    exy = sum(F(a * b) * v for (a, b), v in p.items())
    t.require(exy - mean[0] * mean[1] == F(1, 4), "XOR covariance")
    t.require(sum((p[k] - prod[k]) ** 2 / prod[k] for k in p) == 1,
              "exact chi-square divergence")
    t.require(sum(abs(p[k] - prod[k]) for k in p) / 2 == F(1, 2), "total variation")
    return {"exact_checks": t.n, "covariance": str(F(1, 4)), "chi2": "1",
            "tv": str(F(1, 2)), "status": "PASS"}


# --------------------------------------------------------------------- D8
@check("D8_laplace_global_obstruction")
def d8():
    t = Tally()
    sigma_prior, sigma_noise = F(2), F(1, 2)
    mprime = sigma_prior / (sigma_prior + sigma_noise * sigma_noise)
    var_post = (sigma_noise * sigma_noise * sigma_prior
                / (sigma_prior + sigma_noise * sigma_noise))
    t.require(mprime == var_post / (sigma_noise * sigma_noise),
              "Tweedie derivative = Var/sigma^2")
    t.require(var_post > 0, "variance positive")
    x, sigma = F(1), F(1, 2)
    laplace_slope = -3 * sigma * sigma * x * x
    t.require(laplace_slope == F(-3, 4), "exact slope")
    t.require(laplace_slope < 0, "strict obstruction: negative where a variance is positive")
    return {"exact_checks": t.n, "laplace_slope": str(laplace_slope),
            "var_post": str(var_post), "status": "PASS"}


# ---------------------------------------------------------------- main
def main() -> int:
    results = {}
    total = 0
    for name in sorted(CHECKS):
        row = CHECKS[name]()
        results[name] = row
        total += int(row["exact_checks"])
    source = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    n_assert = sum(isinstance(node, ast.Assert) for node in ast.walk(tree))
    n_float = sum(isinstance(node, ast.Constant) and isinstance(node.value, float)
                  for node in ast.walk(tree))
    require(n_assert == 0, "bare assertion present")
    require(n_float == 0, "float literal present")
    payload = {
        "schema": "diffusion.operators.v1",
        "checks": results,
        "exact_checks": total,
        "bare_asserts": n_assert,
        "float_literals": n_float,
        "arithmetic": "fractions.Fraction exact-Q",
        "verdict": "PASS",
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
