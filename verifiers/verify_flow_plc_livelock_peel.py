#!/usr/bin/env python3
"""
Flow interlock livelock exact rational verification (P1-P4).

Pure Python, exact rational arithmetic (fractions.Fraction / int).
0 floats, 0 bare asserts, deterministic. Exit 1 on any failure.

Peels:
  P1: cyclic 3-coil interlock ring macro-livelock despite local Delta > 2*delta
      and T_dwell >= 2; plus priority-ranked termination certificate.
  P2: two-rung CBF conflict: sequential projection violates h_1; exact
      simultaneous active-set projection; infeasibility detection when
      normal cones oppose (n_1 + n_2 = 0, b_1 + b_2 > 0).
  P3: raw unnormalized threshold vs SNR-normalized evidence filter across
      sigma_t sweep: exact switch blowup vs invariant stability.
  P4: RMSNorm Jacobian J vs tangent projector (1/r)(I - x_hat x_hat^T):
      exact radial leakage factor d*eps/(d*eps + ||x||^2), equality iff eps=0.

Determinism: no floats, no dict/set ordering, no time, no randomness.
Byte-identical stdout across:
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


# ==========================================================================
# P1: Cyclic 3-coil interlock ring macro-livelock
# ==========================================================================
# Three coils A, B, C in a ring: pred(A)=C, pred(B)=A, pred(C)=B.
# Each coil i: latch L_i in {0,1}, signal s_i = u_i + 1 - 2*L_{pred(i)}.
# Local noise u_i in {-1/4, 0, 1/4} (delta = 1/4).
# Thresholds: th_set = 1/2, th_reset = -1/2, Delta = 1 > 2*delta = 1/2.
# TON dwell: coil can SET only after signal >= th_set for 2 consecutive ticks.
# RESET is immediate via hysteresis when signal <= th_reset.
#
# When pred unlatched: s_i in {3/4, 1, 5/4}, all >= th_set -> coil wants SET.
# When pred latched:   s_i in {-5/4, -1, -3/4}, all <= th_reset -> coil wants RESET.
#
# Ring dynamics from all-unlatched: all SET (after dwell), then all RESET,
# then all SET... period-2 global livelock. Each coil individually satisfies
# Delta > 2*delta. Local anti-Zeno does NOT imply global termination.
#
# Repair: strict priority ranks r_A > r_B > r_C. A coil can only be RESET by
# its predecessor if r_pred > r_i. The reset-by relation is then a strict
# order (DAG), so no cycle can sustain; the system terminates.

P1_TH_SET = F(1, 2)
P1_TH_RESET = F(-1, 2)
P1_DELTA = P1_TH_SET - P1_TH_RESET          # 1
P1_D = F(1, 4)                               # local noise bound
P1_DWELL = 2                                 # TON dwell ticks

# pred index: coil 0=A pred is 2=C, coil 1=B pred is 0=A, coil 2=C pred is 1=B
P1_PRED = [2, 0, 1]
P1_U_ALPHABET = [F(-1, 4), F(0), F(1, 4)]


def p1_signal(coil, L, u):
    """Signal for coil given latch vector L and local noise u."""
    return u + F(1) - F(2) * L[P1_PRED[coil]]


def p1_run(u_seq, priority=False, ranks=None, K=12):
    """
    Simulate the 3-coil ring. u_seq: list of K tuples (u_A, u_B, u_C).
    priority=False: plain ring, mutual reset -> livelock.
    priority=True: reset only if r_pred > r_coil (strict priority DAG).
    Returns (final_L, total_switches, switch_history).
    """
    L = [0, 0, 0]
    dwell = [0, 0, 0]   # consecutive ticks signal >= th_set
    switches = 0
    hist = []
    for k in range(K):
        u = u_seq[k]
        s = [p1_signal(i, L, u[i]) for i in range(3)]
        new_L = list(L)
        # SET coils (with dwell)
        for i in range(3):
            if new_L[i] == 0:
                if s[i] >= P1_TH_SET:
                    dwell[i] += 1
                    if dwell[i] >= P1_DWELL:
                        new_L[i] = 1
                        switches += 1
                else:
                    dwell[i] = 0
            else:
                dwell[i] = 0
        # RESET coils (hysteresis, immediate)
        for i in range(3):
            if new_L[i] == 1 and s[i] <= P1_TH_RESET:
                if not priority:
                    new_L[i] = 0
                    switches += 1
                else:
                    # priority: only reset if r_pred > r_i
                    if ranks[P1_PRED[i]] > ranks[i]:
                        new_L[i] = 0
                        switches += 1
        L = new_L
        hist.append(list(L))
    return L, switches, hist


def p1_family():
    # Verify local condition: Delta > 2*delta
    check("p1.local_delta_gt_2d", P1_DELTA > 2 * P1_D,
          "Delta={} 2d={}".format(P1_DELTA, 2 * P1_D))

    # Adversary: all coils get u = +1/4 or -1/4 or 0. To maximize livelock,
    # use u = 0 for all (worst case: signal purely determined by coupling).
    # With u=0: pred unlatched -> s=1 >= th_set; pred latched -> s=-1 <= th_reset.
    u_seq = [(F(0), F(0), F(0))] * 12

    # --- Plain ring: macro-livelock ---
    # Prove non-termination: switch count scales linearly with K.
    # With dwell=2, the cycle period is 3 ticks (2 dwell + 1 reset),
    # producing 6 switches per period (3 SET + 3 RESET).
    L_fin_12, sw_12, hist_12 = p1_run(u_seq, priority=False, K=12)
    u_seq_24 = [(F(0), F(0), F(0))] * 24
    L_fin_24, sw_24, hist_24 = p1_run(u_seq_24, priority=False, K=24)
    # switches should roughly double when K doubles (24 -> ~48)
    # Each period of 3 ticks gives 6 switches; 12 ticks ~ 4 periods ~ 24 switches
    # 24 ticks ~ 8 periods ~ 48 switches
    livelock_scaling = (sw_12 >= 20 and sw_24 >= 40 and sw_24 > sw_12)
    check("p1.ring_macro_livelock", livelock_scaling,
          "K=12: switches={} ; K=24: switches={} (linear growth = no termination)"
          .format(sw_12, sw_24))

    # Verify the cycle is real: the state visits both all-latched and
    # all-unlatched, confirming a genuine limit cycle (not just noise)
    all_latched_tick = None
    for k, state in enumerate(hist_12):
        if state == [1, 1, 1]:
            all_latched_tick = k
            break
    all_unlatched_tick = None
    for k, state in enumerate(hist_12):
        if all_latched_tick is not None and k > all_latched_tick and state == [0, 0, 0]:
            all_unlatched_tick = k
            break
    cyc_confirmed = (all_latched_tick is not None and all_unlatched_tick is not None)
    check("p1.ring_cycle_confirmed", cyc_confirmed,
          "all_latched_at={} all_unlatched_at={}".format(all_latched_tick, all_unlatched_tick))

    # --- Priority-ranked repair: termination ---
    ranks = [2, 1, 0]  # A=2 (highest), B=1, C=0
    L_fin_p, sw_p, hist_p = p1_run(u_seq, priority=True, ranks=ranks, K=12)
    # With priority, the reset-by graph is a DAG. Total switches bounded.
    # Also: the highest-priority coil A can never be reset.
    # After enough ticks the system must stabilize (no switches in last 4 ticks)
    tail_switches = 0
    for k in range(len(hist_p) - 4, len(hist_p)):
        if k > 0 and hist_p[k] != hist_p[k - 1]:
            tail_switches += 1
    check("p1.priority_terminates", tail_switches == 0,
          "tail_switches(last 4 ticks)={} final_L={} total_switches={}"
          .format(tail_switches, L_fin_p, sw_p))

    # Verify A (rank 2, highest) is never RESET in priority mode
    a_ever_reset = False
    prev = [0, 0, 0]
    for state in hist_p:
        if prev[0] == 1 and state[0] == 0:
            a_ever_reset = True
        prev = state
    check("p1.priority_highest_never_reset", not a_ever_reset,
          "A_reset_ever={}".format(a_ever_reset))

    # Verify the reset-by relation forms a DAG under priority:
    # edge i <- j (i can be reset by j) iff r_j > r_i and j = pred(i)
    # pred: A<-C, B<-A, C<-B. With ranks A=2,B=1,C=0:
    #   A can be reset by C? r_C=0 > r_A=2? No.
    #   B can be reset by A? r_A=2 > r_B=1? Yes.
    #   C can be reset by B? r_B=1 > r_C=0? Yes.
    # DAG: A -> B -> C (no cycles). Check: no coil can be reset by a
    # lower-or-equal rank predecessor.
    dag_ok = True
    for i in range(3):
        pred = P1_PRED[i]
        if ranks[pred] > ranks[i]:
            # reset edge pred -> i goes from higher to lower rank: acyclic
            pass
        # If pred had LOWER rank, coil i can never be reset by it
    # Count reset edges: should be exactly 2 (B<-A, C<-B), forming a chain
    reset_edges = [(P1_PRED[i], i) for i in range(3) if ranks[P1_PRED[i]] > ranks[i]]
    check("p1.priority_reset_dag", len(reset_edges) == 2,
          "reset_edges={} (expect 2, forming A->B->C chain)".format(reset_edges))

    # --- Dwell does NOT save the plain ring (steelman test) ---
    # Even with T_dwell=2, the plain ring livelocks. Already shown above
    # (p1.ring_macro_livelock used P1_DWELL=2). Confirm dwell was active:
    # first SET should occur at tick >= 1 (dwell=2 means 2 consecutive high
    # signals before SET)
    first_set_tick = None
    for k, state in enumerate(hist_12):
        if state != [0, 0, 0]:
            first_set_tick = k
            break
    check("p1.dwell_delayed_set", first_set_tick is not None and first_set_tick >= 1,
          "first_nonzero_state_tick={} (dwell=2 delays SET)".format(first_set_tick))


# ==========================================================================
# P2: Two-rung CBF conflict
# ==========================================================================
# C_1: h_1(x) = a_1 . x - b_1 >= 0,  a_1 = (1,0), b_1 = 0    (x >= 0)
# C_2: h_2(x) = a_2 . x - b_2 >= 0,  a_2 = (-1,1), b_2 = 1  (-x + y >= 1)
# Point p = (1/2, 0): h_1(p) = 1/2 >= 0 (in C_1), h_2(p) = -3/2 < 0 (not in C_2).
#
# Sequential projection onto C_2 (C_1 already satisfied):
#   p' = p + ((b_2 - a_2.p)/||a_2||^2) * a_2
#   = (1/2, 0) + (3/4)*(-1, 1) = (-1/4, 3/4)
#   h_1(p') = -1/4 < 0  => C_1 VIOLATED!
#
# Exact simultaneous projection onto C_1 ∩ C_2 = {x>=0, y>=x+1}:
#   Closest point is the corner (0, 1). KKT: lambda_1=1, lambda_2=2, both >= 0.
#
# Infeasibility: C_1': x >= 0 (a=(1,0), b=0), C_2': -x >= 1 (a=(-1,0), b=1).
#   n_1 + n_2 = (0,0), b_1 + b_2 = 1 > 0 => C_1' ∩ C_2' = empty.


def p2_family():
    a1 = [F(1), F(0)]
    b1 = F(0)
    a2 = [F(-1), F(1)]
    b2 = F(1)
    p = [F(1, 2), F(0)]

    def h(a, b, x):
        return dot(a, x) - b

    # Initial feasibility status
    h1_p = h(a1, b1, p)
    h2_p = h(a2, b2, p)
    check("p2.initial_h1_ok_h2_violated", h1_p >= 0 and h2_p < 0,
          "h1(p)={} h2(p)={}".format(h1_p, h2_p))

    # --- Sequential projection onto C_2 ---
    a2_sq = dot(a2, a2)  # 2
    lam = (b2 - dot(a2, p)) / a2_sq  # (1 - (-1/2))/2 = 3/4
    p_seq = [p[i] + lam * a2[i] for i in range(2)]
    h1_seq = h(a1, b1, p_seq)
    h2_seq = h(a2, b2, p_seq)
    check("p2.sequential_violates_h1", h1_seq < 0 and h2_seq >= 0,
          "p_seq={} h1(p_seq)={} h2(p_seq)={}".format(p_seq, h1_seq, h2_seq))

    # --- Exact simultaneous projection onto C_1 ∩ C_2 ---
    # Candidate: corner (0, 1) where both constraints are active.
    p_exact = [F(0), F(1)]
    h1_ex = h(a1, b1, p_exact)
    h2_ex = h(a2, b2, p_exact)
    # KKT multipliers: minimize ||p - q||^2 s.t. h_1(q)>=0, h_2(q)>=0
    # At q=(0,1): grad of objective = 2(q-p) = 2*(-1/2, 1) = (-1, 2)
    # KKT: 2(q-p) = lambda_1 * a_1 + lambda_2 * a_2
    # (-1, 2) = lambda_1*(1,0) + lambda_2*(-1,1)
    # => lambda_1 - lambda_2 = -1, lambda_2 = 2 => lambda_1 = 1
    # Both lambda >= 0 => KKT satisfied => (0,1) is the exact projection.
    lam1 = F(1)
    lam2 = F(2)
    kkt_x = lam1 * a1[0] + lam2 * a2[0]   # 1 - 2 = -1
    kkt_y = lam1 * a1[1] + lam2 * a2[1]   # 0 + 2 = 2
    obj_grad_x = F(2) * (p_exact[0] - p[0])  # 2*(0 - 1/2) = -1
    obj_grad_y = F(2) * (p_exact[1] - p[1])  # 2*(1 - 0) = 2
    kkt_ok = (kkt_x == obj_grad_x and kkt_y == obj_grad_y
              and lam1 >= 0 and lam2 >= 0)
    check("p2.exact_simultaneous_projection",
          h1_ex >= 0 and h2_ex >= 0 and kkt_ok,
          "p_exact={} h1={} h2={} KKT(lam1={},lam2={})={}"
          .format(p_exact, h1_ex, h2_ex, lam1, lam2, kkt_ok))

    # Verify (0,1) is closer to p than the sequential projection p_seq
    # (which is infeasible for C_1 anyway, but distance comparison confirms
    # the exact projection is the constrained minimum)
    dist_seq_sq = dot([p_seq[i] - p[i] for i in range(2)],
                      [p_seq[i] - p[i] for i in range(2)])
    dist_ex_sq = dot([p_exact[i] - p[i] for i in range(2)],
                     [p_exact[i] - p[i] for i in range(2)])
    # dist_seq = (3/4)^2 + (3/4)^2 = 9/8; dist_ex = (1/2)^2 + 1^2 = 5/4
    # 9/8 = 1.125 < 5/4 = 1.25, so sequential is closer BUT infeasible.
    # The exact constrained projection must be feasible; (0,1) is the closest
    # feasible point. Verify no feasible point is closer: check the corner
    # is optimal by verifying KKT (already done). Also verify distance from
    # p to the C_2 boundary line within C_1 (x>=0) is minimized at x=0.
    # Parametrize C_2 boundary: y = x+1, x >= 0. Distance^2 = (x-1/2)^2 + (x+1)^2
    # = 2x^2 + x + 5/4. Derivative: 4x+1 > 0 for x>=0, so min at x=0.
    check("p2.exact_projection_feasible_and_optimal",
          h1_ex >= 0 and h2_ex >= 0 and kkt_ok and dist_ex_sq == F(5, 4),
          "dist_ex_sq={} (5/4)".format(dist_ex_sq))

    # --- Infeasibility detection: opposing normal cones ---
    # C_1': x >= 0  (a=(1,0), b=0)
    # C_2': -x >= 1 (a=(-1,0), b=1)
    # n_1 + n_2 = (1,0) + (-1,0) = (0,0), b_1 + b_2 = 0 + 1 = 1 > 0
    # => no x can satisfy both: C_1' ∩ C_2' = empty.
    a1i = [F(1), F(0)]
    b1i = F(0)
    a2i = [F(-1), F(0)]
    b2i = F(1)
    n_sum = [a1i[i] + a2i[i] for i in range(2)]
    b_sum = b1i + b2i
    n_oppose = (n_sum[0] == 0 and n_sum[1] == 0)
    b_positive = b_sum > 0
    # Farkas: if n_1 + n_2 = 0 and b_1 + b_2 > 0, then the system
    # a_1.x >= b_1, a_2.x >= b_2 is infeasible.
    # Proof: adding the two inequalities: (a_1+a_2).x >= b_1+b_2
    # => 0.x >= 1 => 0 >= 1, contradiction.
    infeasible = n_oppose and b_positive
    check("p2.infeasibility_opposing_cones", infeasible,
          "n1+n2={} b1+b2={} => infeasible={}".format(n_sum, b_sum, infeasible))

    # Also verify with a concrete point: no x satisfies both
    # x >= 0 and -x >= 1 => x >= 0 and x <= -1 => impossible
    # Check a range of rational points
    all_violated = True
    for num in range(-4, 5):
        for den in [1, 2, 3, 4]:
            x = F(num, den)
            pt = [x, F(0)]
            if h(a1i, b1i, pt) >= 0 and h(a2i, b2i, pt) >= 0:
                all_violated = False
    check("p2.infeasibility_no_point_satisfies_both", all_violated,
          "no rational point in test grid satisfies both constraints")


# ==========================================================================
# P3: Raw unnormalized threshold vs SNR-normalized evidence filter
# ==========================================================================
# Raw latch: signal s_k = sigma_t * e_k, e_k in {-1, 0, 1} (discrete noise).
# Thresholds: th_set = 1, th_reset = -1, Delta = 2 (fixed).
# Noise band = 2*sigma_t. Stability requires Delta > 2*sigma_t.
# As sigma_t grows past 1, the band exceeds the deadband => chattering.
#
# SNR-normalized latch: s'_k = s_k / sigma_t = e_k in {-1, 0, 1}.
# Thresholds: th'_set = 3/2, th'_reset = -3/2, Delta' = 3 > 2.
# Noise band = 2 (sigma_t-invariant). Stability: Delta' > 2 holds for all sigma_t.
#
# Sweep sigma_t in {1/4, 1/2, 1, 2, 4} and count max switches over all
# 3^K adversarial noise sequences (K=6).

P3_ALPHABET = [F(-1), F(0), F(1)]
P3_K = 6


def p3_gen_sequences():
    seqs = [[]]
    for _ in range(P3_K):
        seqs = [s + [a] for s in seqs for a in P3_ALPHABET]
    return seqs


def p3_simulate(signals, th_set, th_reset):
    L = 0
    switches = 0
    for s in signals:
        if L == 0 and s >= th_set:
            L = 1
            switches += 1
        elif L == 1 and s <= th_reset:
            L = 0
            switches += 1
    return switches


def p3_family():
    seqs = p3_gen_sequences()
    check("p3.sequence_count", len(seqs) == 3 ** P3_K,
          "3^{}={} sequences".format(P3_K, len(seqs)))

    # Raw latch: fixed thresholds th_set=1, th_reset=-1 (Delta=2)
    th_set_raw = F(1)
    th_reset_raw = F(-1)
    Delta_raw = th_set_raw - th_reset_raw  # 2

    # SNR-normalized latch: fixed thresholds th'_set=3/2, th'_reset=-3/2 (Delta'=3)
    th_set_norm = F(3, 2)
    th_reset_norm = F(-3, 2)
    Delta_norm = th_set_norm - th_reset_norm  # 3

    check("p3.delta_conditions",
          Delta_raw == 2 and Delta_norm == 3 and Delta_norm > 2,
          "Delta_raw={} Delta_norm={} (>2 for normalized stability)"
          .format(Delta_raw, Delta_norm))

    sigma_sweep = [F(1, 4), F(1, 2), F(1), F(2), F(4)]

    raw_results = []
    norm_results = []
    for sigma in sigma_sweep:
        # Raw: signals = sigma * e_k
        max_raw = 0
        for e_seq in seqs:
            signals = [sigma * e for e in e_seq]
            sw = p3_simulate(signals, th_set_raw, th_reset_raw)
            if sw > max_raw:
                max_raw = sw
        raw_results.append(max_raw)

        # Normalized: signals = e_k (sigma cancels out)
        max_norm = 0
        for e_seq in seqs:
            signals = list(e_seq)  # already normalized: s/sigma = e
            sw = p3_simulate(signals, th_set_norm, th_reset_norm)
            if sw > max_norm:
                max_norm = sw
        norm_results.append(max_norm)

    # Raw blowup: for sigma_t <= 1/2, band inside deadband => 0 switches.
    # For sigma_t >= 1, band hits/exceeds thresholds => chattering (max=K).
    raw_ok = (raw_results[0] == 0 and raw_results[1] == 0
              and raw_results[2] == P3_K and raw_results[3] == P3_K
              and raw_results[4] == P3_K)
    check("p3.raw_threshold_blowup", raw_ok,
          "sigma_sweep={} raw_max_switches={} (blowup at sigma_t>=1)"
          .format([str(s) for s in sigma_sweep], raw_results))

    # Normalized invariant: 0 switches for ALL sigma_t
    norm_ok = all(r == 0 for r in norm_results)
    check("p3.normalized_invariant_stability", norm_ok,
          "normalized_max_switches={} (0 for all sigma_t)".format(norm_results))

    # Additional: show the raw failure threshold is exactly sigma_t > Delta/2 = 1
    # At sigma_t = 1: band = [-1, 1], endpoints hit both thresholds => chatter
    # At sigma_t = 1/2: band = [-1/2, 1/2], strictly inside (-1, 1) => safe
    # This confirms the sharp threshold Delta > 2*sigma_t
    sharp_ok = (raw_results[1] == 0 and raw_results[2] == P3_K)
    check("p3.raw_sharp_threshold_sigma_eq_1", sharp_ok,
          "sigma=1/2: {} switches, sigma=1: {} switches (sharp at sigma=Delta/2=1)"
          .format(raw_results[1], raw_results[2]))

    # Verify normalized noise band is sigma_t-invariant: s/sigma = e always
    # The normalized signal does not depend on sigma at all
    inv_ok = True
    for sigma in sigma_sweep:
        for e in P3_ALPHABET:
            s = sigma * e
            s_norm = s / sigma
            if s_norm != e:
                inv_ok = False
    check("p3.normalized_sigma_invariance", inv_ok,
          "s/sigma = e for all sigma in sweep (exact rational)")


# ==========================================================================
# P4: RMSNorm Jacobian vs tangent projector - exact radial leakage
# ==========================================================================
# RMSNorm: y = x / r, r = sqrt(s/d + eps), s = ||x||^2.
# Jacobian: J = (1/r) I - (1/(d r^3)) x x^T
# Tangent projector (scaled): P_scaled = (1/r)(I - x x^T / s) = (1/r)I - x x^T/(r s)
#
# Exact identity (all quantities rational when expressed via r^2):
#   d r^3 J = d r^2 I - x x^T
#   d r^2 P = d r^2 I - (d r^2 / s) x x^T
#   => d r^3 J - d r^2 P = (d r^2 / s - 1) x x^T = (d eps / s) x x^T
#   since d r^2 = s + d eps.
#
# Radial action: J x = (d eps)/(d r^3) x = (1/r) * (d eps)/(d eps + s) * x
#   P x = 0
# Leakage factor on the (1/r)-scaled radial component: (d eps)/(d eps + s).
# Equality J = (1/r) P iff eps = 0.

def p4_family():
    d = 3
    x = [F(1), F(2), F(2)]  # s = 1+4+4 = 9
    s = dot(x, x)
    check("p4.s_value", s == 9, "s={}".format(s))

    xxT = outer(x, x)
    I3 = eye(3)

    for k in range(1, 5):
        eps = F(1, 10 ** k)
        # r^2 = s/d + eps (rational, no sqrt needed)
        r2 = F(s, d) + eps
        # d r^2 = s + d eps
        dr2 = d * r2
        check("p4.dr2_identity_eps_1e{}".format(k), dr2 == s + d * eps,
              "d r^2={} s+d eps={}".format(dr2, s + d * eps))

        # d r^3 J = d r^2 I - x x^T   (exact, no r needed)
        dr3J = sub(scale(I3, dr2), xxT)

        # d r^2 P = d r^2 (I - x x^T / s) = d r^2 I - (d r^2 / s) x x^T
        dr2P = sub(scale(I3, dr2), scale(xxT, dr2 / s))

        # Gap: d r^3 J - d r^2 P = (d eps / s) x x^T
        gap = sub(dr3J, dr2P)
        expected_gap = scale(xxT, (d * eps) / s)
        gap_ok = (gap == expected_gap)

        # Radial action: d r^3 (J x) = d r^2 x - s x = (d r^2 - s) x = d eps x
        Jx_scaled = mat_vec(dr3J, x)  # this is d r^3 (J x)
        expected_Jx = [d * eps * xi for xi in x]
        radial_ok = (Jx_scaled == expected_Jx)

        # Leakage factor: (d eps)/(d eps + s) = (d eps)/(d r^2)
        leakage = (d * eps) / dr2
        leakage_expected = (d * eps) / (d * eps + s)
        leakage_ok = (leakage == leakage_expected)

        check("p4.gap_and_radial_eps_1e{}".format(k),
              gap_ok and radial_ok and leakage_ok,
              "eps=1e-{} gap_ok={} radial_ok={} leakage={} (d eps/(d eps+s))"
              .format(k, gap_ok, radial_ok, leakage))

    # eps = 0: exact equality J = (1/r) P
    # With eps=0: d r^2 = s, so d r^3 J = s I - x x^T and d r^2 P = s I - x x^T
    # => d r^3 J = d r^2 P (they are equal)
    eps0 = F(0)
    r2_0 = F(s, d) + eps0  # = s/d
    dr2_0 = d * r2_0  # = s
    dr3J_0 = sub(scale(I3, dr2_0), xxT)  # = s I - x x^T
    dr2P_0 = sub(scale(I3, dr2_0), scale(xxT, dr2_0 / s))  # = s I - x x^T
    equality_eps0 = (dr3J_0 == dr2P_0)
    # Also radial action is zero when eps=0
    Jx_0 = mat_vec(dr3J_0, x)  # = s x - s x = 0
    radial_zero_eps0 = all(v == 0 for v in Jx_0)
    check("p4.equality_iff_eps_zero", equality_eps0 and radial_zero_eps0,
          "eps=0: dr3J==dr2P={} radial_action_zero={}"
          .format(equality_eps0, radial_zero_eps0))

    # Leakage factor monotone decreasing to 0 as eps -> 0
    leakages = []
    for k in range(1, 7):
        eps = F(1, 10 ** k)
        dr2 = s + d * eps
        leakages.append((d * eps) / dr2)
    monotone = all(leakages[i] > leakages[i + 1] for i in range(len(leakages) - 1))
    check("p4.leakage_monotone_to_zero", monotone and leakages[-1] < F(1, 1000),
          "leakages={}".format([str(l) for l in leakages]))

    # Tangential preservation: for v perpendicular to x, J v = (1/r) v
    # i.e., d r^3 (J v) = d r^2 v (the x x^T term vanishes)
    vt = [F(2), F(-1), F(0)]  # x . vt = 2 - 2 + 0 = 0
    check("p4.tangential_orthogonal", dot(x, vt) == 0, "x.vt={}".format(dot(x, vt)))
    eps = F(1, 10)
    r2 = F(s, d) + eps
    dr2 = d * r2
    dr3J = sub(scale(I3, dr2), xxT)
    Jvt_scaled = mat_vec(dr3J, vt)  # = d r^2 vt - x (x.vt) = d r^2 vt
    expected = [dr2 * v for v in vt]
    check("p4.tangential_preserved_exact", Jvt_scaled == expected,
          "d r^3 (J vt) = d r^2 vt (tangential preserved exactly)")


# ==========================================================================
# Main
# ==========================================================================

def main():
    print("Flow interlock livelock exact rational verification (P1-P4)")
    p1_family()
    p2_family()
    p3_family()
    p4_family()
    n_pass = sum(1 for _, ok in RESULTS if ok)
    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print("PEEL_CHECKS={}".format(len(RESULTS)))
    print("PEEL_PASS={}".format(n_pass))
    print("PEEL_FAIL={}".format(n_fail))
    print("ALL_CHECKS_PASS={}".format(1 if n_fail == 0 else 0))
    if n_fail:
        sys.exit(1)


main()
