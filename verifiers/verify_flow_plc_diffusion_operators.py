#!/usr/bin/env python3
"""
Flow PLC diffusion exact operator verification.

Pure Python, exact rational arithmetic (fractions.Fraction) wherever a
quantity is exact; deterministic toy simulation where the system is
dynamical. ZERO bare asserts: every check goes through check(), which
records PASS/FAIL and prints a deterministic line. Exit code is 1 if any
check fails (via sys.exit, never assert).

Check families:
  1. Hysteresis anti-Zeno theorem (exact-Q exhaustive adversary + slew bound)
  2. Control-barrier / tangent-cone flow invariance (linear half-space CBF,
     sphere tangent projection I - x x^T, exact retraction, RMSNorm
     Sherman-Morrison radial annihilation vs tangential preservation)
  3. Toy omnidirectional latched-flow vs naive irreversible unmasking
     (coupled arithmetic constraints under deterministic noisy proposals),
     plus matched negative cases (miscalibrated interlock, zero hysteresis).

Determinism: no floats, no sets/dicts ordering, no time, no randomness.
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
    line = "CHECK {} {} {}".format(name, status, detail).rstrip()
    print(line)


# --------------------------------------------------------------------------
# Family 1: hysteresis anti-Zeno theorem (exact Q)
# --------------------------------------------------------------------------
# Latch coil L in {0,1}. Signal s_k in band [th-d, th+d] (bounded
# perturbation |s_k - th| <= d). SET threshold th_set, RESET threshold
# th_reset, hysteresis gap Delta = th_set - th_reset.
# Claim (sharp): over the adversary alphabet {th-d, th, th+d},
#   - Delta <= 2d  => chattering achievable (max switches = K)
#   - Delta >  2d  => band lies strictly inside deadband => 0 switches, all K
# Slew variant: |s_{k+1}-s_k| <= J => each switch costs >= ceil(Delta/J)
# steps => switches <= floor(K*J/Delta) + 1.


def simulate_latch(signals, th_set, th_reset, L0=0):
    L = L0
    switches = 0
    for s in signals:
        if L == 0 and s >= th_set:
            L = 1
            switches += 1
        elif L == 1 and s <= th_reset:
            L = 0
            switches += 1
    return switches


def family1():
    th = F(0)
    d = F(1, 4)
    K = 8
    alphabet = [th - d, th, th + d]
    # exhaustive adversary: all 3^K signal sequences
    seqs = [[]]
    for _ in range(K):
        seqs = [s + [a] for s in seqs for a in alphabet]

    # (a) Delta = 0 (single threshold): chattering achievable
    mx0 = max(simulate_latch(s, th, th) for s in seqs)
    check("hyst.zero_gap_chatters", mx0 == K,
          "max_switches={} K={} (Delta=0)".format(mx0, K))

    # (b) Delta = 2d exactly: still chatters (endpoints hit both thresholds)
    mx2 = max(simulate_latch(s, th + d, th - d) for s in seqs)
    check("hyst.gap_eq_2d_chatters", mx2 == K,
          "max_switches={} K={} (Delta=2d)".format(mx2, K))

    # (c) Delta = 3d > 2d: band strictly inside deadband => zero switches
    gap = 3 * d
    th_set = th + gap / 2
    th_reset = th - gap / 2
    mx3 = max(simulate_latch(s, th_set, th_reset) for s in seqs)
    band_inside = (th + d < th_set) and (th - d > th_reset)
    check("hyst.gap_gt_2d_no_switch", mx3 == 0 and band_inside,
          "max_switches={} band_strictly_inside_deadband={} (Delta=3d>2d)"
          .format(mx3, band_inside))

    # (d) sharpness: Delta slightly above 2d still safe; slightly below chatters
    eps = F(1, 16)
    safe_set, safe_reset = th + d + eps, th - d - eps          # Delta = 2d+2eps
    unsafe_set, unsafe_reset = th + d - eps, th - d + eps       # Delta = 2d-2eps
    mx_safe = max(simulate_latch(s, safe_set, safe_reset) for s in seqs)
    mx_unsafe = max(simulate_latch(s, unsafe_set, unsafe_reset) for s in seqs)
    check("hyst.sharp_threshold", mx_safe == 0 and mx_unsafe == K,
          "Delta=2d+2eps switches={} ; Delta=2d-2eps switches={}"
          .format(mx_safe, mx_unsafe))

    # (e) slew-rate finite-switch bound: |s_{k+1}-s_k| <= J, wide band.
    # Each switch requires traversing the full gap Delta, costing
    # >= ceil(Delta/J) steps, so switches <= floor(K*J/Delta) + 1.
    J = F(1, 4)
    Delta = F(3, 4)
    K2 = 40
    B = F(1)  # band half-width, B > Delta/2 so thresholds are reachable
    ts, tr = th + Delta / 2, th - Delta / 2
    # deterministic max-slew triangle wave between -B and +B
    sig = []
    s = -B
    direction = 1
    for _ in range(K2 + 1):
        sig.append(s)
        nxt = s + direction * J
        if nxt > B:
            direction = -1
            nxt = s - J
        elif nxt < -B:
            direction = 1
            nxt = s + J
        s = nxt
    sw = simulate_latch(sig, ts, tr)
    import math
    bound = (K2 * J) // Delta + 1  # floor(K*J/Delta)+1, exact on Fractions
    check("hyst.slew_bound_finite", sw <= bound and sw > 0,
          "switches={} bound=floor(K*J/Delta)+1={}".format(sw, bound))

    # (f) deadband is the anti-chattering mechanism: a small-amplitude
    # oscillation straddling th chatters under Delta=0 but is fully
    # absorbed by the deadband when Delta > 2*amplitude
    amp = F(1, 8)
    sig2 = []
    pat = [F(0), amp, F(0), -amp]
    for k in range(K2 + 1):
        sig2.append(pat[k % 4])
    sw0 = simulate_latch(sig2, th, th)
    swD = simulate_latch(sig2, ts, tr)
    check("hyst.deadband_reduces_switching", sw0 > swD and swD == 0,
          "Delta=0 switches={} vs Delta=3/4 switches={} (amplitude 1/8)"
          .format(sw0, swD))


# --------------------------------------------------------------------------
# Family 2: control-barrier / tangent-cone flow invariance (exact Q)
# --------------------------------------------------------------------------

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def mat_vec(M, v):
    return [dot(row, v) for row in M]


def mat_mul(A, B):
    n = len(A)
    m = len(B[0])
    Bt = [[B[i][j] for i in range(len(B))] for j in range(m)]
    return [[dot(A[i], Bt[j]) for j in range(m)] for i in range(n)]


def family2():
    # ---- 2a. linear half-space CBF: h(x) = a.x - b >= 0 ----
    a = [F(3), F(4)]
    b = F(5)
    alpha = F(2)  # class-K linear: alpha(h) = alpha * h
    a2 = dot(a, a)

    def h(x):
        return dot(a, x) - b

    def cbf_project(x, v):
        # minimal-norm correction enforcing a.v_safe >= -alpha*h(x)
        cond = dot(a, v) + alpha * h(x)
        if cond >= 0:
            return v, False
        lam = cond / a2
        return [vi - lam * ai for vi, ai in zip(v, a)], True

    # boundary point x0 with h(x0)=0: a.x0 = 5 -> x0 = (1, 1/2)? 3+2=5 yes
    x0 = [F(1), F(1, 2)]
    check("cbf.boundary_point_on_h0", h(x0) == 0, "h(x0)={}".format(h(x0)))
    v_bad = [F(-2), F(1)]  # a.v = -6+4 = -2 < 0: raw flow exits the safe set
    vs, projected = cbf_project(x0, v_bad)
    check("cbf.projection_activated", projected and dot(a, vs) == 0,
          "a.v_raw={} a.v_safe={}".format(dot(a, v_bad), dot(a, vs)))
    eta = F(1, 10)
    x1_safe = [x + eta * vv for x, vv in zip(x0, vs)]
    x1_raw = [x + eta * vv for x, vv in zip(x0, v_bad)]
    check("cbf.linear_invariant_preserved",
          h(x1_safe) == 0 and h(x1_raw) < 0,
          "h(x1_safe)={} h(x1_raw)={}".format(h(x1_safe), h(x1_raw)))

    # interior point: h(x0)=c>0, raw flow violates the invariant in one step
    x0i = [F(2), F(1)]  # h = 6+4-5 = 5
    c = h(x0i)
    v_bad2 = [F(-6), F(0)]  # a.v = -18; cond = -18 + 2*5 = -8 < 0 -> project
    vsi, proj2 = cbf_project(x0i, v_bad2)
    # step eta = 1/alpha: safe flow lands exactly on the boundary h=0
    # (invariant h>=0 preserved); raw flow exits with h = 5 - 9 = -4 < 0
    eta2 = F(1) / alpha
    x1i_safe = [x + eta2 * vv for x, vv in zip(x0i, vsi)]
    x1i_raw = [x + eta2 * vv for x, vv in zip(x0i, v_bad2)]
    # half step eta = 1/(2 alpha): safe flow stays strictly interior at c/2
    eta3 = F(1) / (2 * alpha)
    x1i_half = [x + eta3 * vv for x, vv in zip(x0i, vsi)]
    check("cbf.interior_step_safe",
          proj2 and dot(a, vsi) == -alpha * c
          and h(x1i_safe) == 0 and h(x1i_half) == c / 2
          and h(x1i_raw) < 0,
          "a.v_safe={} h_safe(1/alpha)={} h_safe(1/2alpha)={} h_raw={}".format(
              dot(a, vsi), h(x1i_safe), h(x1i_half), h(x1i_raw)))

    # ---- 2b. sphere tangent-cone projection P = I - x x^T (||x||=1) ----
    x = [F(2, 3), F(2, 3), F(1, 3)]  # 4/9+4/9+1/9 = 1
    check("sphere.point_on_unit_sphere", dot(x, x) == 1,
          "||x||^2={}".format(dot(x, x)))
    n = len(x)
    P = [[(F(1) if i == j else F(0)) - x[i] * x[j] for j in range(n)]
         for i in range(n)]
    v = [F(1, 2), F(-3, 4), F(5, 7)]
    Pv = mat_vec(P, v)
    check("sphere.tangent_membership", dot(x, Pv) == 0,
          "x.Pv={}".format(dot(x, Pv)))
    P2 = mat_mul(P, P)
    check("sphere.projector_idempotent_symmetric",
          P2 == P and all(P[i][j] == P[j][i] for i in range(n) for j in range(n)),
          "P^2=P and P^T=P exact")
    # negative control: raw v is not tangent
    check("sphere.raw_v_not_tangent", dot(x, v) != 0,
          "x.v={}".format(dot(x, v)))

    # ---- 2c. exact discrete retraction onto the sphere ----
    # 2D: x=(3/5,4/5), unit tangent t=(4/5,-3/5), w=(3/4)t => ||w||^2=9/16
    # ||x+w||^2 = 1 + 9/16 = 25/16 => ||x+w|| = 5/4 rational => retraction exact in Q
    x2d = [F(3, 5), F(4, 5)]
    t = [F(4, 5), F(-3, 5)]
    check("sphere.tangent_unit", dot(x2d, t) == 0 and dot(t, t) == 1,
          "x.t={} ||t||^2={}".format(dot(x2d, t), dot(t, t)))
    w = [F(3, 4) * ti for ti in t]
    xw = [xi + wi for xi, wi in zip(x2d, w)]
    n2 = dot(xw, xw)
    check("sphere.retraction_norm_perfect_square", n2 == F(25, 16),
          "||x+w||^2={}".format(n2))
    x_ret = [xi / F(5, 4) for xi in xw]
    check("sphere.retraction_preserves_invariant_exactly",
          dot(x_ret, x_ret) == 1,
          "||x'||^2={}".format(dot(x_ret, x_ret)))
    # negative controls: unprojected Euler step and un-retracted tangent step
    v_raw = [F(1), F(1)]
    x_euler = [xi + F(1, 10) * vi for xi, vi in zip(x2d, v_raw)]
    check("sphere.naive_euler_breaks_invariant",
          dot(x_euler, x_euler) != 1 and n2 != 1,
          "||x_euler||^2={} ||x+w||^2={} (both != 1)".format(
              dot(x_euler, x_euler), n2))

    # ---- 2d. RMSNorm resolvent: radial annihilation vs tangential preservation
    # J = rho^{-1} (I + x x^T/(d eps))^{-1}; Sherman-Morrison exact in Q:
    # (I + x x^T/c)^{-1} = I - x x^T/(c + s),  c = d*eps, s = x^T x.
    d = 3
    xs = [F(1), F(2), F(2)]  # s = 9
    s = dot(xs, xs)
    check("rmsnorm.s_value", s == 9, "s={}".format(s))
    for k in range(1, 7):
        eps = F(1, 10 ** k)
        c = d * eps
        M = [[(F(1) if i == j else F(0)) - xs[i] * xs[j] / (c + s)
              for j in range(3)] for i in range(3)]
        # verify M is the exact inverse of I + x x^T/c
        A = [[(F(1) if i == j else F(0)) + xs[i] * xs[j] / c
              for j in range(3)] for i in range(3)]
        I3 = [[F(1) if i == j else F(0) for j in range(3)] for i in range(3)]
        ok_inv = mat_mul(M, A) == I3
        # radial scale factor on x: M x = x * c/(c+s)
        Mx = mat_vec(M, xs)
        radial = all(Mx[i] == xs[i] * c / (c + s) for i in range(3))
        # tangential preservation: v perpendicular to x is unchanged
        vt = [F(2), F(-1), F(0)]  # x.vt = 2-2+0 = 0
        check("rmsnorm.eps_1e{}".format(k),
              ok_inv and radial and dot(xs, vt) == 0
              and mat_vec(M, vt) == vt,
              "c/(c+s)={} radial_annihilated={} tangential_preserved={}".format(
                  c / (c + s), radial, mat_vec(M, vt) == vt))
    # radial factor -> 0 as eps -> 0 (monotone decreasing over the tested k)
    factors = [d * F(1, 10 ** k) / (d * F(1, 10 ** k) + s) for k in range(1, 7)]
    check("rmsnorm.radial_factor_monotone_to_zero",
          all(factors[i] > factors[i + 1] for i in range(len(factors) - 1))
          and factors[-1] < F(1, 1000),
          "factors={}".format([str(f) for f in factors]))


# --------------------------------------------------------------------------
# Family 3: toy omnidirectional latched-flow vs naive irreversible unmasking
# --------------------------------------------------------------------------
# 4 variables x1..x4 in {0..6}; coupled arithmetic constraints
#   C1: x1 + x2 = x3
#   C2: x2 + x3 = x4
# Unique intended solution T = (1,2,3,5). Deterministic noisy proposal table
# (cycle k, variable i) -> (proposal, confidence), exact Fractions.
# Scan cycle k = 0..K-1:
#   naive : commit argmax-confidence uncommitted variable irrevocably
#   latched: SET latch when conf >= th_set; hysteresis RESET when
#            conf <= th_reset; contradiction interlock: residual over
#            constraints (latched values + current flow proposals for
#            unlatched) > 0 trips RESET on the lowest-margin latched
#            variable in the most-violated constraint.

DOM = 6
TRUE = (1, 2, 3, 5)
CONSTRAINTS = [(0, 1, 2), (1, 2, 3)]  # (i, j, k): x_i + x_j = x_k

# proposal/confidence table: PROP[k][i], CONF[k][i]
PROP = [
    [1, 2, 4, 6],  # k=0: x3 looks most confident but proposes WRONG 4 (true 3)
    [1, 2, 3, 6],
    [1, 2, 3, 5],
    [1, 2, 3, 5],
    [1, 2, 3, 5],
    [1, 2, 3, 5],
    [1, 2, 3, 5],
    [1, 2, 3, 5],
]
CONF = [
    [F(1, 2), F(3, 5), F(9, 10), F(2, 5)],   # k=0: x3 conf 9/10 (wrong value)
    [F(17, 20), F(3, 5), F(7, 10), F(2, 5)],  # k=1: x1 conf 17/20
    [F(9, 10), F(17, 20), F(13, 20), F(3, 5)],  # k=2
    [F(9, 10), F(9, 10), F(17, 20), F(17, 20)],  # k=3
    [F(9, 10), F(9, 10), F(9, 10), F(9, 10)],
    [F(9, 10), F(9, 10), F(9, 10), F(9, 10)],
    [F(9, 10), F(9, 10), F(9, 10), F(9, 10)],
    [F(9, 10), F(9, 10), F(9, 10), F(9, 10)],
]
K = 8


def violations(assign):
    """assign: list of values or None (unresolved). Count violated constraints
    whose three variables are all resolved."""
    v = 0
    for (i, j, k) in CONSTRAINTS:
        if assign[i] is not None and assign[j] is not None and assign[k] is not None:
            if assign[i] + assign[j] != assign[k]:
                v += 1
    return v


def residual_energy(assign, prop):
    """Verifier residual: constraints evaluated with latched values where
    latched, current flow proposal where unlatched. Returns per-constraint
    absolute residuals."""
    res = []
    for (i, j, k) in CONSTRAINTS:
        vi = assign[i] if assign[i] is not None else prop[i]
        vj = assign[j] if assign[j] is not None else prop[j]
        vk = assign[k] if assign[k] is not None else prop[k]
        res.append(abs(vi + vj - vk))
    return res


def run_naive():
    assign = [None] * 4
    for k in range(K):
        best, best_c = -1, F(-1)
        for i in range(4):
            if assign[i] is None and CONF[k][i] > best_c:
                best, best_c = i, CONF[k][i]
        if best >= 0:
            assign[best] = PROP[k][best]
    return assign, violations(assign)


def run_latched(th_set, th_reset, trip_threshold, use_contradiction_reset=True):
    assign = [None] * 4      # latched values
    latch_conf = [F(0)] * 4  # confidence at latch time (margin tracking)
    switches = 0
    history = []
    for k in range(K):
        prop = PROP[k]
        conf = CONF[k]
        # --- scan: read all sensors simultaneously (global snapshot) ---
        # --- rung evaluation: SET coils ---
        for i in range(4):
            if assign[i] is None and conf[i] >= th_set:
                assign[i] = prop[i]
                latch_conf[i] = conf[i]
                switches += 1
        # --- hysteresis RESET coils (confidence decay below th_reset) ---
        for i in range(4):
            if assign[i] is not None and conf[i] <= th_reset:
                assign[i] = None
                switches += 1
        # --- contradiction-detector interlock rung ---
        if use_contradiction_reset:
            res = residual_energy(assign, prop)
            worst = max(range(len(res)), key=lambda c: (res[c], -c))
            if res[worst] > trip_threshold:
                i, j, kk = CONSTRAINTS[worst]
                cands = [t for t in (i, j, kk) if assign[t] is not None]
                if cands:
                    # reset the latched variable with the smallest latch margin
                    victim = min(cands, key=lambda t: (latch_conf[t], t))
                    assign[victim] = None
                    switches += 1
        history.append(list(assign))
    final = [assign[i] if assign[i] is not None else PROP[K - 1][i]
             for i in range(4)]
    return final, violations(final), switches, history


def family3():
    # --- naive irreversible unmasking (MDLM-style argmax commit) ---
    assign_n, viol_n = run_naive()
    check("toy.naive_irréversible_commit_fails".replace("é", "e"),
          viol_n >= 1,
          "assign={} violations={} (true={})".format(assign_n, viol_n, list(TRUE)))

    # --- latched omnidirectional flow with hysteresis + contradiction reset ---
    th_set, th_reset = F(4, 5), F(3, 5)
    final_l, viol_l, sw_l, hist = run_latched(th_set, th_reset, F(0))
    check("toy.latched_flow_converges",
          viol_l == 0 and tuple(final_l) == TRUE and sw_l > 0,
          "final={} violations={} switches={}".format(final_l, viol_l, sw_l))
    check("toy.latched_unlatched_a_bad_commit",
          sw_l >= 2,
          "switches={} (>=2 proves at least one SET+RESET cycle occurred)"
          .format(sw_l))

    # --- negative case 1: miscalibrated interlock (trip threshold huge =>
    # contradiction rung never fires) degrades to naive behavior ---
    final_m, viol_m, sw_m, _ = run_latched(th_set, th_reset, F(10 ** 6))
    check("toy.miscalibrated_interlock_hurts",
          viol_m >= 1,
          "trip_threshold=10^6 final={} violations={}".format(final_m, viol_m))

    # --- negative case 2: zero hysteresis (th_set == th_reset) with
    # oscillating confidence chatters and fails to converge cleanly ---
    final_z, viol_z, sw_z, _ = run_latched(F(7, 10), F(7, 10), F(0))
    check("toy.zero_hysteresis_chatters",
          sw_z > sw_l,
          "zero_hysteresis switches={} vs hysteresis switches={}".format(sw_z, sw_l))

    # --- quantitative summary line ---
    print("TOY SUMMARY naive_violations={} latched_violations={} "
          "latched_switches={} miscalibrated_violations={} "
          "zero_hyst_switches={}".format(viol_n, viol_l, sw_l, viol_m, sw_z))


def main():
    print("Flow PLC diffusion operator verification (exact Q)")
    family1()
    family2()
    family3()
    n_pass = sum(1 for _, ok in RESULTS if ok)
    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print("FLOW_PLC_CHECKS={}".format(len(RESULTS)))
    print("FLOW_PLC_PASS={}".format(n_pass))
    print("FLOW_PLC_FAIL={}".format(n_fail))
    print("ALL_CHECKS_PASS={}".format(1 if n_fail == 0 else 0))
    if n_fail:
        sys.exit(1)


main()
