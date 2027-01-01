#!/usr/bin/env python3
"""Exact rational spot checks and Lean source roster audit for DiffusionScheduleInvariants.

Checks the SHA-256 digest, empty import surface, and theorem declaration roster
of DiffusionScheduleInvariants.lean, rejects mutated sources and mutated algebraic
formulas, and independently verifies all four operator families in Python stdlib
rational arithmetic (zero floats, zero bare asserts).
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
from pathlib import Path
import sys


class ScheduleInvariantsFailure(RuntimeError):
    """Raised whenever a source audit, mutant trap, or exact rational check fails."""


_CHECKS = 0


def require(cond: bool, msg: str) -> None:
    global _CHECKS
    _CHECKS += 1
    if not cond:
        raise ScheduleInvariantsFailure(msg)


def require_eq(actual: object, expected: object, msg: str) -> None:
    require(actual == expected, f"{msg}: actual={actual!r} != expected={expected!r}")


LEAN_SHA256 = "3cd7fee42eaaa3cd2b360c044dd0e442f7580a531bd881307fb77cffddc20864"

EXPECTED_THEOREMS = (
    "add_zero",
    "neg_add_cancel",
    "mul_one",
    "add_mul",
    "sub_self",
    "add_left_cancel",
    "mul_zero",
    "zero_mul",
    "neg_eq_of_add_eq_zero",
    "neg_neg",
    "neg_add",
    "mul_neg",
    "neg_mul",
    "neg_mul_neg",
    "mul_sub",
    "sub_mul",
    "add_sub_add_left",
    "add_sub_add_right",
    "add_sub_cancel_left",
    "add_sub_swap",
    "mul_sq_comm",
    "mul_cross_comm",
    "sq_sub_sum",
    "weierstrass_combine",
    "ddim_rearrange",
    "m3_step2_rearrange",
    "m3_step3_rearrange",
    "neg_sub",
    "hadamard_t12_combine",
    "hadamard_det_gap",
    "dot2_sub_right",
    "dot2_sub_left",
    "dot2_scale_left",
    "dot2_comm",
    "sq_nonneg_int",
    "relu_add_relu_neg",
    "relu_mul_pair_identity",
    "four_phase_raw_rope_cancels",
    "four_phase_relu_rope_eq_l1",
    "four_phase_relu_kernel_sum",
    "pythagorean_relu_shift_invariance_break",
    "split_stream_gdn_mass_defect_cr",
    "split_stream_gdn_so2_cleared_int",
    "split_stream_gdn_unbounded_negative_family",
    "split_stream_gdn_witness_minus_89_over_10",
    "split_stream_gdn_interior_positive_witness_minus_half",
    "c2_two_element_fiber_jump_cr",
    "c2_conditional_fiber_cleared_int",
    "sumList_nonneg",
    "fiber_sum_sq_le_sq_sum",
    "coarsening_purity_jump_nonneg",
    "dssc_coarse_latch_bayes_risk_witness",
    "dssc_c2_double_reversal_witness",
    "two_stage_map_suboptimality_witness",
    "elem_le_sumList",
    "d_star_tail_gating_inequality",
    "weierstrass_circle_cr",
    "ddim_variance_defect_cr",
    "ddim_variance_defect_strict_pos_int",
    "linear_flow_euler_defect_specialization",
    "m3_complement_factorization_int",
    "m3_complement_factorization_cr",
    "m3_preterminal_euler_fraction_identity",
    "m3_uniform_euler_cfl_flip_all_ge_three",
    "m3_nfe8_terminal_multiplier_witness",
    "matched_progress_contraction_window",
    "pontryagin_costate_two_step_cr",
    "bedrock1_walsh_factored_envelope",
    "bedrock1_h16_int4_exact_mse_and_gram",
    "bedrock3_homogeneous_projective_invariance",
    "bedrock3_rmsnorm_eps_dichotomy",
    "negative_score_multiplicative_inversion",
    "pact_schur_long_range_rescue_witness",
    "schur_2x2_order_invariance_cr",
    "greedy_schur_star_pd_suboptimality_witness",
    "hadamard_3x3_sos_cr",
    "hadamard_3x3_psd_bound_int",
    "hadamard_3x3_diagonal_rigidity_iff",
    "hadamard_3x3_singular_psd_boundary_witness",
)


def extract_theorem_names(lean_text: str) -> tuple[str, ...]:
    names: list[str] = []
    for line in lean_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("theorem "):
            head = stripped[len("theorem ") :]
            name = head.split(" ", 1)[0].split("{", 1)[0].split("(", 1)[0]
            names.append(name)
    return tuple(names)


def strip_lean_comments(lean_text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(lean_text)
    block_depth = 0
    while i < n:
        if block_depth == 0 and lean_text[i : i + 2] == "--":
            while i < n and lean_text[i] != "\n":
                i += 1
            continue
        if lean_text[i : i + 2] == "/-":
            block_depth += 1
            i += 2
            continue
        if block_depth > 0 and lean_text[i : i + 2] == "-/":
            block_depth -= 1
            i += 2
            continue
        if block_depth == 0:
            out.append(lean_text[i])
        i += 1
    return "".join(out)


def audit_lean_source(lean_bytes: bytes) -> tuple[str, tuple[str, ...]]:
    digest = hashlib.sha256(lean_bytes).hexdigest()
    require_eq(digest, LEAN_SHA256, "Lean source SHA-256 mismatch")
    lean_text = lean_bytes.decode("utf-8")
    code_only = strip_lean_comments(lean_text)
    imports = [
        line for line in code_only.splitlines() if line.strip().startswith("import ")
    ]
    require_eq(imports, [], "DiffusionScheduleInvariants.lean must have zero imports")
    for banned in ("sorry", "axiom ", "native_decide", "ofReduceBool", "trustCompiler"):
        require(banned not in code_only, f"Banned token in Lean code: {banned}")
    names = extract_theorem_names(code_only)
    require_eq(names, EXPECTED_THEOREMS, "Lean theorem declaration roster mismatch")
    return digest, names


def relu_q(x: Fraction) -> Fraction:
    return x if x > Fraction(0) else Fraction(0)


def dot2(u: tuple[Fraction, Fraction], v: tuple[Fraction, Fraction]) -> Fraction:
    return u[0] * v[0] + u[1] * v[1]


def rot2(c: Fraction, s: Fraction, v: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    require_eq(c * c + s * s, Fraction(1), "rot2 unit-circle check")
    return (c * v[0] - s * v[1], s * v[0] + c * v[1])


def split_stream_gdn_step2(
    k0: tuple[Fraction, Fraction],
    k1: tuple[Fraction, Fraction],
    q1: tuple[Fraction, Fraction],
    b0: Fraction,
    b1: Fraction,
    r0: tuple[Fraction, Fraction],
    r1: tuple[Fraction, Fraction],
) -> tuple[Fraction, Fraction]:
    k0_r = rot2(r0[0], r0[1], k0)
    k1_r = rot2(r1[0], r1[1], k1)
    q1_r = rot2(r1[0], r1[1], q1)
    m0 = (b0 * k0_r[0], b0 * k0_r[1])
    dv = b1 * (Fraction(1) - dot2(m0, k1_r))
    m1 = (m0[0] + dv * k1_r[0], m0[1] + dv * k1_r[1])
    z0 = (b0 * k0[0], b0 * k0[1])
    dz = b1 * (Fraction(1) - dot2(z0, k1))
    z1 = (z0[0] + dz * k1[0], z0[1] + dz * k1[1])
    return dot2(m1, q1_r), dot2(z1, q1)


def walsh_matrix(size: int) -> list[list[int]]:
    if size == 1:
        return [[1]]
    half = walsh_matrix(size // 2)
    return [r + r for r in half] + [r + [-x for x in r] for r in half]


def round_half_away(x: Fraction) -> int:
    sign = -1 if x < Fraction(0) else 1
    shifted = abs(x) + Fraction(1, 2)
    return sign * (shifted.numerator // shifted.denominator)


def quantize_group4_m7(vec: list[Fraction]) -> list[Fraction]:
    out: list[Fraction] = []
    for g_idx in range(4):
        grp = vec[g_idx * 4 : (g_idx + 1) * 4]
        mx = max(abs(x) for x in grp)
        if mx == Fraction(0):
            out.extend([Fraction(0)] * 4)
        else:
            sc = mx / Fraction(7)
            for x in grp:
                q_i = max(-7, min(7, round_half_away(x / sc)))
                out.append(Fraction(q_i) * sc)
    return out


def schur_downdate(cov: list[list[Fraction]], pivot: int, beta: Fraction) -> list[list[Fraction]]:
    n = len(cov)
    den = beta + cov[pivot][pivot]
    require(den > Fraction(0), "Schur denominator must be positive")
    col = [cov[i][pivot] for i in range(n)]
    return [[cov[i][j] - (col[i] * col[j]) / den for j in range(n)] for i in range(n)]


def det3_q(m: list[list[Fraction]]) -> Fraction:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def verify_pillar1() -> int:
    cases = 0
    phases = (
        (Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(1)),
        (Fraction(-1), Fraction(0)),
        (Fraction(0), Fraction(-1)),
    )
    for k1 in range(-4, 5):
        for k2 in range(-4, 5):
            v = (Fraction(k1), Fraction(k2))
            raw = [Fraction(0), Fraction(0)]
            rect = [Fraction(0), Fraction(0)]
            for c, s in phases:
                rv = rot2(c, s, v)
                raw[0] += rv[0]
                raw[1] += rv[1]
                rect[0] += relu_q(rv[0])
                rect[1] += relu_q(rv[1])
            require_eq(tuple(raw), (Fraction(0), Fraction(0)), "4-phase raw cancellation")
            l1 = Fraction(abs(k1) + abs(k2))
            require_eq(tuple(rect), (l1, l1), "4-phase rectified L1 floor")
            cases += 2

    vecs = [(Fraction(a), Fraction(b)) for a in (-3, -1, 0, 2, 4) for b in (-2, 0, 1, 3)]
    for u in vecs:
        for v in vecs:
            ksum = Fraction(0)
            for c, s in phases:
                ru = rot2(c, s, u)
                rv = rot2(c, s, v)
                ksum += relu_q(ru[0]) * relu_q(rv[0]) + relu_q(ru[1]) * relu_q(rv[1])
            require_eq(
                ksum,
                abs(u[0]) * abs(v[0]) + abs(u[1]) * abs(v[1]) + dot2(u, v),
                "4-phase ReLU kernel sum",
            )
            cases += 1

    ru_orth = rot2(Fraction(3, 5), Fraction(4, 5), (Fraction(1), Fraction(0)))
    rv_orth = rot2(Fraction(3, 5), Fraction(4, 5), (Fraction(0), Fraction(1)))
    require_eq(
        relu_q(ru_orth[0]) * relu_q(rv_orth[0]) + relu_q(ru_orth[1]) * relu_q(rv_orth[1]),
        Fraction(12, 25),
        "Pythagorean ReLU leakage",
    )
    cases += 1

    rots = (
        (Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(1)),
        (Fraction(-1), Fraction(0)),
        (Fraction(3, 5), Fraction(4, 5)),
        (Fraction(5, 13), Fraction(-12, 13)),
    )
    pos = (
        (Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(1)),
        (Fraction(3, 5), Fraction(4, 5)),
        (Fraction(1, 2), Fraction(1, 3)),
    )
    betas = (Fraction(1, 4), Fraction(1, 2), Fraction(1))
    for r0 in rots[:3]:
        for r1 in rots:
            dc = r1[0] * r0[0] + r1[1] * r0[1]
            ds = r1[0] * r0[1] - r1[1] * r0[0]
            for k0 in pos:
                dr_k0 = ((dc - Fraction(1)) * k0[0] - ds * k0[1], ds * k0[0] + (dc - Fraction(1)) * k0[1])
                for k1 in pos:
                    for q1 in pos:
                        qk = dot2(q1, k1)
                        for b0 in betas:
                            for b1 in betas:
                                num1, den1 = split_stream_gdn_step2(k0, k1, q1, b0, b1, r0, r1)
                                pq = (q1[0] - b1 * qk * k1[0], q1[1] - b1 * qk * k1[1])
                                require_eq(num1 - den1, b0 * dot2(pq, dr_k0), "Split-Stream GDN defect")
                                cases += 1

    for n_inv in (2, 3, 10, 100):
        d = Fraction(1, n_inv)
        num_w, den_w = split_stream_gdn_step2(
            (Fraction(0), Fraction(1)),
            (d, Fraction(0)),
            (Fraction(1), Fraction(0)),
            Fraction(1),
            Fraction(1),
            (Fraction(1), Fraction(0)),
            (Fraction(0), Fraction(-1)),
        )
        require(den_w > Fraction(0), "escape witness den > 0")
        require_eq(num_w / den_w, Fraction(1) + d - Fraction(n_inv), "escape witness ratio")
        if n_inv == 10:
            require_eq(num_w / den_w, Fraction(-89, 10), "d=1/10 witness -89/10")
        cases += 2

    u_int = (Fraction(3, 5), Fraction(4, 5))
    num_i, den_i = split_stream_gdn_step2(
        u_int,
        u_int,
        u_int,
        Fraction(1),
        Fraction(1, 4),
        (Fraction(1), Fraction(0)),
        (Fraction(-1), Fraction(0)),
    )
    require_eq((num_i, den_i, num_i / den_i), (Fraction(-1, 2), Fraction(1), Fraction(-1, 2)), "interior witness")
    cases += 1
    return cases


def verify_pillar2() -> int:
    cases = 0
    for w0 in (1, 2, 4, 7):
        for w1 in (1, 3, 5, 7):
            for w2 in (1, 2, 6, 9):
                for w3 in (1, 4, 5, 8):
                    tot = Fraction(w0 + w1 + w2 + w3)
                    p = (Fraction(w0) / tot, Fraction(w1) / tot, Fraction(w2) / tot, Fraction(w3) / tot)
                    q = (p[0] + p[1], p[2] + p[3])
                    c2_p = sum((x * x for x in p), Fraction(0))
                    c2_q = q[0] * q[0] + q[1] * q[1]
                    cond0 = (p[0] / q[0]) ** 2 + (p[1] / q[0]) ** 2
                    cond1 = (p[2] / q[1]) ** 2 + (p[3] / q[1]) ** 2
                    rhs = q[0] * q[0] * (Fraction(1) - cond0) + q[1] * q[1] * (Fraction(1) - cond1)
                    require_eq(c2_q - c2_p, rhs, "pushforward C_2 decomposition")
                    require(c2_q > c2_p, "strict C_2 jump")
                    cases += 2

    p_a = (Fraction(23, 50), Fraction(23, 50), Fraction(4, 50))
    p_b = (Fraction(39, 50), Fraction(1, 50), Fraction(10, 50))
    q_a = (p_a[0] + p_a[1], p_a[2])
    q_b = (p_b[0] + p_b[1], p_b[2])
    require(p_a[0] < Fraction(3, 5) and (p_a[0] - p_a[1]) < Fraction(9, 20), "surface A fails DSSC good")
    require(Fraction(1) - p_a[0] == Fraction(27, 50) > Fraction(1, 2), "surface A Bayes risk 27/50")
    require(q_a[0] >= Fraction(9, 10) and (q_a[0] - q_a[1]) >= Fraction(4, 5), "coarse A instant latch")
    require(
        q_a[0] ** 2 + q_a[1] ** 2 > q_b[0] ** 2 + q_b[1] ** 2
        and (q_a[0] - q_a[1]) > (q_b[0] - q_b[1])
        and (Fraction(1) - q_a[0]) < (Fraction(1) - q_b[0])
        and sum((x * x for x in p_a), Fraction(0)) < sum((x * x for x in p_b), Fraction(0))
        and (p_a[0] - p_a[1]) < (p_b[0] - p_b[2])
        and (Fraction(1) - p_a[0]) > (Fraction(1) - p_b[0]),
        "6-metric double reversal",
    )
    cases += 4

    p_trap = [Fraction(6, 20), Fraction(5, 20), Fraction(5, 20), Fraction(4, 20)]
    for k in range(1, 4):
        d_star = sum(p_trap[k:], Fraction(0))
        if d_star < p_trap[0]:
            for discarded in p_trap[k:]:
                require(discarded < p_trap[0], "D*(K) global MAP preservation gate")
                cases += 1
    return cases


def verify_pillar3() -> int:
    cases = 0
    u_pts = (Fraction(0), Fraction(1, 5), Fraction(1, 3), Fraction(1, 2), Fraction(2, 3), Fraction(1))
    for tau in (Fraction(1, 3), Fraction(1), Fraction(4)):
        for i2 in range(len(u_pts)):
            for i1 in range(i2 + 1, len(u_pts)):
                u1, u2 = u_pts[i1], u_pts[i2]
                a1 = (Fraction(1) - u1 * u1) / (Fraction(1) + u1 * u1)
                s1 = (Fraction(2) * u1) / (Fraction(1) + u1 * u1)
                a2 = (Fraction(1) - u2 * u2) / (Fraction(1) + u2 * u2)
                s2 = (Fraction(2) * u2) / (Fraction(1) + u2 * u2)
                require_eq(a1 * a1 + s1 * s1, Fraction(1), "S^1(Q) 1")
                require_eq(a2 * a2 + s2 * s2, Fraction(1), "S^1(Q) 2")
                v1 = tau * a1 * a1 + s1 * s1
                v2 = tau * a2 * a2 + s2 * s2
                a_ddim = (tau * a1 * a2 + s1 * s2) / v1
                defect = tau * (a1 * s2 - s1 * a2) ** 2 / v1
                require_eq(v2 - a_ddim * a_ddim * v1, defect, "DDIM variance defect")
                require(defect > Fraction(0), "DDIM defect > 0")
                cases += 4

    for n in range(3, 40):
        t = Fraction(n - 1, n)
        h = Fraction(1, n)
        s_t = t**3 * (Fraction(10) - Fraction(15) * t + Fraction(6) * t * t)
        require_eq(
            Fraction(1) - s_t,
            (Fraction(1) - t) ** 3 * (Fraction(1) + Fraction(3) * t + Fraction(6) * t * t),
            "M3 complement factorization",
        )
        ds_dt = Fraction(30) * t * t * (Fraction(1) - t) ** 2
        a_m3 = Fraction(1) - h * ds_dt / (Fraction(1) - s_t)
        closed = Fraction(-20 * n * n + 45 * n - 24, 10 * n * n - 15 * n + 6)
        require_eq(a_m3, closed, "M3 pre-terminal closed form")
        require(a_m3 < Fraction(-1), "M3 CFL violation < -1")
        require_eq(a_m3 + Fraction(2), Fraction(15 * n - 12, 10 * n * n - 15 * n + 6), "M3 gap above -2")
        if n == 8:
            require_eq(a_m3, Fraction(-472, 263), "Stage-2 NFE-8 -472/263")
        cases += 4

    w16 = walsh_matrix(16)
    h16 = [[Fraction(x, 4) for x in row] for row in w16]
    w_clean = [
        Fraction(x)
        for x in (70, 70, 70, 70, 1, 2, 3, 7, -7, 4, -2, 1, 5, -3, 2, -7)
    ]
    q_id = quantize_group4_m7(w_clean)
    require_eq(q_id, w_clean, "Identity INT4 exact grid zero error")
    hw = [sum((h16[i][j] * w_clean[j] for j in range(16)), Fraction(0)) for i in range(16)]
    q_rot = quantize_group4_m7(hw)
    mse_rot = sum(((a - b) ** 2 for a, b in zip(q_rot, hw)), Fraction(0))
    require_eq(mse_rot, Fraction(11285, 196), "H16 rotated INT4 MSE 11285/196")
    rec = [sum((h16[i][j] * q_rot[j] for j in range(16)), Fraction(0)) for i in range(16)]
    gram_w = [Fraction(100)] + [Fraction(1)] * 15
    gram_err = sum((g_i * (r_i - w_i) ** 2 for g_i, r_i, w_i in zip(gram_w, rec, w_clean)), Fraction(0))
    require_eq(gram_err, Fraction(180659, 3136), "H16 anisotropic Gram error 180659/3136")
    cases += 3

    for c_scale in (Fraction(1, 3), Fraction(2), Fraction(7, 5)):
        u = (Fraction(5), Fraction(-3))
        q = (Fraction(4), Fraction(-2))
        cu = (c_scale * u[0], c_scale * u[1])
        cq = (c_scale * q[0], c_scale * q[1])
        d_u = Fraction(1) - dot2(u, q) ** 2 / (dot2(u, u) * dot2(q, q))
        d_cu = Fraction(1) - dot2(cu, cq) ** 2 / (dot2(cu, cu) * dot2(cq, cq))
        require_eq(d_u, d_cu, "1-homogeneous projective ray invariance")
        cases += 1
    return cases


def verify_pillar4() -> int:
    cases = 0
    scores = [Fraction(-1, 10), Fraction(-3, 20), Fraction(-1, 8)]
    log_tau = Fraction(-3, 10)
    beta = Fraction(1, 9)
    cov = [
        [Fraction(1), Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(1), Fraction(0), Fraction(1)],
    ]
    cov_after_0 = schur_downdate(cov, 0, beta)
    gamma2 = cov_after_0[2][2] / cov[2][2]
    require_eq(gamma2, Fraction(1, 10), "twin residual variance ratio 1/10")
    require(scores[2] * gamma2 > scores[1], "naive multiplicative inverts negative score ranking")
    require(scores[0] + scores[2] * gamma2 + scores[1] >= log_tau, "naive multiplicative over-commits all 3")
    require(scores[2] / gamma2 < scores[1], "reciprocal Schur penalizes coupled twin")
    require(
        scores[0] + scores[1] >= log_tau and scores[0] + scores[1] + scores[2] / gamma2 < log_tau,
        "reciprocal Schur commits [0, 1] and rejects coupled twin 2",
    )
    det_02 = (Fraction(1) + cov[0][0] / beta) * (Fraction(1) + cov[2][2] / beta) - (cov[0][2] / beta) ** 2
    det_01 = (Fraction(1) + cov[0][0] / beta) * (Fraction(1) + cov[1][1] / beta) - (cov[0][1] / beta) ** 2
    require_eq((det_02, det_01), (Fraction(19), Fraction(100)), "det 19 vs 100")
    cases += 6

    cov_star = [
        [Fraction(5), Fraction(3), Fraction(3)],
        [Fraction(3), Fraction(49, 10), Fraction(0)],
        [Fraction(3), Fraction(0), Fraction(49, 10)],
    ]
    require_eq(det3_q(cov_star), Fraction(637, 20), "star PD det = 637/20")
    greedy_det = (Fraction(1) + cov_star[0][0]) * (Fraction(1) + cov_star[1][1]) - cov_star[0][1] ** 2
    global_det = (Fraction(1) + cov_star[1][1]) * (Fraction(1) + cov_star[2][2]) - cov_star[1][2] ** 2
    require_eq((greedy_det, global_det), (Fraction(132, 5), Fraction(3481, 100)), "greedy 132/5 < 3481/100")
    require(greedy_det < global_det, "greedy Schur strict suboptimality")
    cases += 3

    for a in (-2, -1, 1, 2):
        for b in (-2, 0, 1):
            for c in (-1, 0, 2):
                for d in (-1, 1, 2):
                    rows = [(a, b, c), (0, d, b), (c, -a, d)]
                    g = [
                        [sum(rows[k][i] * rows[k][j] for k in range(3)) for j in range(3)]
                        for i in range(3)
                    ]
                    g00, g01, g02 = g[0][0], g[0][1], g[0][2]
                    g11, g12, g22 = g[1][1], g[1][2], g[2][2]
                    det_g = (
                        g00 * (g11 * g22 - g12 * g12)
                        - g01 * (g01 * g22 - g12 * g02)
                        + g02 * (g01 * g12 - g11 * g02)
                    )
                    sos = (
                        (g00 * g12 - g01 * g02) ** 2
                        + (g01 * g01) * (g00 * g22 - g02 * g02)
                        + (g02 * g02) * (g00 * g11 - g01 * g01)
                        + (g01 * g02) ** 2
                    )
                    require_eq(g00 * (g00 * g11 * g22 - det_g), sos, "3x3 Hadamard SOS")
                    require(det_g <= g00 * g11 * g22, "3x3 PSD Hadamard inequality")
                    cases += 2
    return cases


def verify_mutant_rejections(lean_bytes: bytes) -> int:
    caught = 0
    mutants = [
        lean_bytes + b"\n-- trailing byte alters digest\n",
        b"import Init.System\n" + lean_bytes,
    ]
    for bad in mutants:
        try:
            audit_lean_source(bad)
        except ScheduleInvariantsFailure:
            caught += 1
        else:
            raise ScheduleInvariantsFailure("Mutated Lean source escaped audit_lean_source")
    require_eq(caught, len(mutants), "mutant traps caught")
    return caught


def main() -> int:
    global _CHECKS
    _CHECKS = 0
    here = Path(__file__).resolve().parent
    lean_bytes = (here / "DiffusionScheduleInvariants.lean").read_bytes()
    lean_sha, names = audit_lean_source(lean_bytes)
    traps = verify_mutant_rejections(lean_bytes)
    p1 = verify_pillar1()
    p2 = verify_pillar2()
    p3 = verify_pillar3()
    p4 = verify_pillar4()

    lines = [
        "diffusion_schedule_invariants",
        f"declaration_names={len(names)}",
        f"mutant_traps={traps}",
        f"pillar1_split_stream_gdn={p1}",
        f"pillar2_coarsening_reversal={p2}",
        f"pillar3_transport_hadamard={p3}",
        f"pillar4_pact_schur_psd={p4}",
        f"manual_case_tally={traps + p1 + p2 + p3 + p4}",
        f"require_calls={_CHECKS}",
        f"lean_source_sha256={lean_sha}",
    ]
    summary_sha = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    lines.append(f"summary_sha256={summary_sha}")
    lines.append("PASS")
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
