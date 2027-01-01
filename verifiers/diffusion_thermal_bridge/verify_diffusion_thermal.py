"""Exact integer checks for the diffusion-thermal bridge."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path


def require(ok: bool, message: str) -> None:
    if not ok:
        sys.stderr.write(message + "\n")
        raise SystemExit(1)


def sign(n: int) -> int:
    if n > 0:
        return 1
    if n < 0:
        return -1
    return 0


def qadd(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return (a[0] * b[1] + b[0] * a[1], a[1] * b[1])


def qneg(a: tuple[int, int]) -> tuple[int, int]:
    return (-a[0], a[1])


def qmul(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return (a[0] * b[0], a[1] * b[1])


def qinv(a: tuple[int, int]) -> tuple[int, int]:
    return (a[1] * sign(a[0]), abs(a[0]))


def qeq(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] * b[1] == b[0] * a[1]


def qsub(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return qadd(a, qneg(b))


ONE = (1, 1)
ZERO = (0, 1)


def tikhonov(sigma2: tuple[int, int], lam: tuple[int, int]) -> tuple[int, int]:
    return qinv(qadd(ONE, qmul(sigma2, lam)))


def woodbury(sigma2: tuple[int, int], lam: tuple[int, int]) -> tuple[int, int]:
    resolvent = tikhonov(sigma2, lam)
    return qsub(ONE, qmul(qmul(sigma2, lam), resolvent))


def tweedie(sigma2: tuple[int, int], lam: tuple[int, int]) -> tuple[int, int]:
    tau = qinv(lam)
    return qmul(tau, qinv(qadd(tau, sigma2)))


def dirichlet(w12: int, w21: int, pi1: int, pi2: int, u1: int, u2: int) -> int:
    return w12 * pi2 * (u1 - u2) * (u1 - u2) + w21 * pi1 * (u2 - u1) * (u2 - u1)


def pairing(w12: int, w21: int, pi1: int, pi2: int, u1: int, u2: int) -> int:
    return u1 * ((w21 * pi1) * (u2 - u1)) + u2 * ((w12 * pi2) * (u1 - u2))


def forbidden_hits(blob: str) -> int:
    parts = [
        ("/", "home", "/"),
        ("LPI", "-"),
        ("SOP", "-"),
        ("Sw", "arm"),
        ("gr", "ok"),
        ("gem", "ini"),
        ("cla", "ude"),
        ("as", "tra"),
        ("ne", "on"),
        ("he", "lium"),
    ]
    hits = 0
    for part in parts:
        if "".join(part) in blob:
            hits += 1
    if "\u2014" in blob:
        hits += 1
    banned = [
        ("sor", "ry"),
        ("ad", "mit"),
        ("native_", "decide"),
        ("ax", "iom"),
        ("un", "safe"),
        ("par", "tial"),
    ]
    for part in banned:
        if "".join(part) in blob:
            hits += 1
    return hits


EXPECTED = (
    "pow_two_eq_mul",
    "sq_nonneg_mul",
    "sq_pos_of_ne_zero",
    "sq_zero_iff",
    "int_pos_ne_zero",
    "qeq_refl",
    "qeq_symm",
    "qeq_trans",
    "Q.add_comm",
    "Q.add_assoc",
    "Q.mul_comm",
    "Q.mul_assoc",
    "Q.mul_add",
    "Q.add_mul",
    "Q.zero_add",
    "Q.add_zero",
    "Q.one_mul",
    "Q.mul_one",
    "Q.zero_mul",
    "Q.mul_zero",
    "Q.add_neg_self",
    "Q.neg_congr",
    "Q.add_congr",
    "Q.mul_congr",
    "Q.sub_congr",
    "Q.mul_inv_cancel",
    "Q.mul_left_cancel",
    "Q.inv_congr",
    "Q.add_pos_of_pos",
    "Q.mul_pos_of_pos",
    "Q.inv_pos_of_pos",
    "tweedie_tikhonov_woodbury_cleared",
    "prec_sum_pos",
    "tweedie_cross",
    "woodbury_cross",
    "tik_den_ne_zero",
    "tweedie_den_ne_zero",
    "tikhonov_repr",
    "tweedie_repr",
    "woodbury_repr",
    "tweedie_eq_tikhonov",
    "woodbury_eq_tikhonov",
    "woodbury_rank1_det",
    "mat2_adjugate_identity",
    "pair_dissipation",
    "reversible_pairing",
    "dirichlet_sos_double",
    "reversible_pairing_is_half_dirichlet",
    "dirichlet_form_nonneg",
    "entropy_dissipation_nonpos",
    "dirichlet_zero_iff",
    "dirichlet_constant_on_component",
    "schnakenberg_cycle_product",
    "schnakenberg_rate_product",
    "jarzynski_two_step",
    "sq_sum3_expand",
    "triangle_grad_telescopes",
    "triangle_grad_orth_circulation",
    "helmholtz_triangle_energy",
    "helmholtz_triangle_strict",
    "sq_sum4_expand",
    "square_grad_telescopes",
    "square_grad_orth_circulation",
    "helmholtz_square_energy",
    "helmholtz_square_strict",
    "lyapunov_gap",
    "damped_step_contracts",
    "reversal_cliff_expands",
    "critical_step_isometry",
    "scan_cycle_gap",
    "scan_cycle_contracts",
    "stiffer_mode_contracts_faster",
    "vp_bridge_diagonal",
    "vp_noise_pivots",
    "vp_live_schur_order01",
    "vp_live_schur_order10",
    "vp_orders_agree",
    "vp_live_matches_det",
    "vp_frozen_cleared",
    "vp_freeze_excess",
    "vp_schur_term_matches_excess",
    "vp_excess_zero_iff",
    "vp_excess_pos",
    "rot_trace",
    "rot_gram_det",
    "rot_columns",
    "rot_diag_shift",
    "rot_live_invariant",
    "rot_frozen_gap",
    "refl_trace",
    "refl_gram_det",
    "refl_columns",
    "refl_diag_shift",
    "refl_live_invariant",
    "refl_frozen_gap",
    "diag_shift_not_identically_zero",
    "hadamard_gap_n3",
)


def theorem_names(text: str) -> list[str]:
    names: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("theorem "):
            head = stripped[len("theorem ") :]
            name = head.split(" ", 1)[0].split("(", 1)[0]
            names.append(name)
    return names


def main() -> int:
    here = Path(__file__).resolve().parent
    lean_path = here / "DiffusionThermalBridge.lean"
    py_path = Path(__file__).resolve()
    lean_text = lean_path.read_text(encoding="utf-8")
    py_text = py_path.read_text(encoding="utf-8")
    require(forbidden_hits(lean_text) == 0, "lean hygiene")
    require(forbidden_hits(py_text) == 0, "script hygiene")
    imports = [line for line in lean_text.splitlines() if line.startswith("import ")]
    require(imports == [], "import surface")
    names = theorem_names(lean_text)
    require(tuple(names) == EXPECTED, "theorem roster")

    ring = 0
    vals: list[tuple[int, int]] = []
    for num in range(-2, 3):
        for den in (1, 2):
            vals.append((num, den))
    for a in vals:
        require(qeq(a, a), "refl")
        ring += 1
        require(a[1] > 0, "den")
        ring += 1
        for b in vals:
            require(qeq(qadd(a, b), qadd(b, a)), "add_comm")
            require(qeq(qmul(a, b), qmul(b, a)), "mul_comm")
            require(qeq(qadd(a, ZERO), a) and qeq(qadd(ZERO, a), a), "add_zero")
            require(qeq(qmul(a, ONE), a) and qeq(qmul(ONE, a), a), "mul_one")
            require(qeq(qmul(a, ZERO), ZERO) and qeq(qmul(ZERO, a), ZERO), "mul_zero")
            require(qeq(qadd(a, qneg(a)), ZERO), "add_neg")
            if a[0] != 0:
                require(qeq(qmul(a, qinv(a)), ONE), "inv")
                ring += 1
            ring += 6
            for c in vals:
                require(qeq(qadd(qadd(a, b), c), qadd(a, qadd(b, c))), "add_assoc")
                require(qeq(qmul(qmul(a, b), c), qmul(a, qmul(b, c))), "mul_assoc")
                require(qeq(qmul(a, qadd(b, c)), qadd(qmul(a, b), qmul(a, c))), "mul_add")
                require(qeq(qmul(qadd(a, b), c), qadd(qmul(a, c), qmul(b, c))), "add_mul")
                left = qadd(qmul(a, (2, 1)), qmul(b, (3, 1)))
                right = qadd(qmul((2, 1), a), qmul((3, 1), b))
                require(qeq(left, right), "scale_distrib")
                # Congruence: scaling a numerator and denominator preserves qeq.
                aa = (a[0] * 2, a[1] * 2)
                bb = (b[0] * 3, b[1] * 3)
                require(qeq(a, aa) and qeq(b, bb), "scale_eq")
                require(qeq(qadd(a, b), qadd(aa, bb)), "add_congr")
                require(qeq(qmul(a, b), qmul(aa, bb)), "mul_congr")
                require(qeq(qsub(a, b), qsub(aa, bb)), "sub_congr")
                require(qeq(qneg(a), qneg(aa)), "neg_congr")
                if a[0] != 0 and aa[0] != 0:
                    require(qeq(qinv(a), qinv(aa)), "inv_congr")
                    ring += 1
                ring += 9
                if qeq(a, b) and qeq(b, c):
                    require(qeq(a, c), "trans")
                    ring += 1

    tweedie_n = 0
    positives = (1, 2, 3, 5)
    for sN in positives:
        for sD in positives:
            for lN in positives:
                for lD in positives:
                    sigma2 = (sN, sD)
                    lam = (lN, lD)
                    tik = tikhonov(sigma2, lam)
                    wod = woodbury(sigma2, lam)
                    tw = tweedie(sigma2, lam)
                    den_prod = sD * lD
                    prec = den_prod + sN * lN
                    require(prec > 0, "prec_pos")
                    require(tik == (den_prod, prec), "tik_repr")
                    require(
                        tw == (lD * (lN * sD), lN * (lD * sD + sN * lN)),
                        "tweedie_repr",
                    )
                    require(
                        wod
                        == (
                            den_prod * prec + -((sN * lN) * den_prod),
                            den_prod * prec,
                        ),
                        "woodbury_repr",
                    )
                    require(qeq(tik, wod) and qeq(tw, tik), "triple")
                    require(den_prod == lD * sD, "cleared_comm")
                    require(prec == lD * sD + lN * sN, "cleared_sum")
                    require(prec - sN * lN == den_prod, "cleared_gap")
                    require(
                        (lD * (lN * sD)) * prec
                        == den_prod * (lN * (lD * sD + sN * lN)),
                        "tweedie_cross",
                    )
                    require(
                        (den_prod * prec + -((sN * lN) * den_prod)) * prec
                        == den_prod * (den_prod * prec),
                        "woodbury_cross",
                    )
                    tweedie_n += 10

    det_n = 0
    for alpha in range(-2, 3):
        for beta in range(-2, 3):
            for u1 in range(-2, 3):
                for u2 in range(-2, 3):
                    for v1 in range(-2, 3):
                        for v2 in range(-1, 3):
                            got = (alpha + u1 * v1) * (beta + u2 * v2) - (u1 * v2) * (u2 * v1)
                            expect = alpha * beta + alpha * (u2 * v2) + beta * (u1 * v1)
                            require(got == expect, "rank1_det")
                            det_n += 1
    adj_n = 0
    for a in range(-2, 3):
        for b in range(-2, 3):
            for c in range(-2, 3):
                for d in range(-2, 3):
                    det = a * d - b * c
                    require(a * d + b * (-c) == det, "adj00")
                    require(a * (-b) + b * a == 0, "adj01")
                    require(c * d + d * (-c) == 0, "adj10")
                    require(c * (-b) + d * a == det, "adj11")
                    adj_n += 4

    balance_n = 0
    small = range(-2, 3)
    for u in small:
        for v in small:
            for w in small:
                left = u * (w * (v - u)) + v * (w * (u - v))
                require(left == -w * (u - v) * (u - v), "pair")
                balance_n += 1
    for aa in small:
        for bb in small:
            for cc in small:
                for u1 in small:
                    for u2 in small:
                        w12 = aa * cc
                        pi2 = bb
                        w21 = aa * bb
                        pi1 = cc
                        kappa = w12 * pi2
                        require(kappa == w21 * pi1, "balance_build")
                        sos = dirichlet(w12, w21, pi1, pi2, u1, u2)
                        pair = pairing(w12, w21, pi1, pi2, u1, u2)
                        sq = (u1 - u2) * (u1 - u2)
                        require(pair == -kappa * sq, "pairing")
                        require(sos == 2 * kappa * sq, "sos_double")
                        require(2 * pair == -sos, "half")
                        require((sos == 0) == (kappa == 0 or u1 == u2), "zero_iff")
                        if kappa > 0:
                            require((sos == 0) == (u1 == u2), "component")
                            balance_n += 1
                        balance_n += 5
    for w12 in range(0, 4):
        for w21 in range(0, 4):
            for pi1 in range(0, 4):
                for pi2 in range(0, 4):
                    for u1 in range(-2, 3):
                        for u2 in range(-2, 3):
                            sos = dirichlet(w12, w21, pi1, pi2, u1, u2)
                            require(sos >= 0, "sos_nonneg")
                            require(-sos <= 0, "dissipation")
                            balance_n += 2

    cycle_n = 0
    for k12 in range(-1, 3):
        for k23 in range(-1, 3):
            for k31 in range(-1, 3):
                for pi1 in range(-1, 3):
                    for pi2 in range(-1, 3):
                        for pi3 in range(-1, 3):
                            w12 = k12 * pi1
                            w21 = k12 * pi2
                            w23 = k23 * pi2
                            w32 = k23 * pi3
                            w31 = k31 * pi3
                            w13 = k31 * pi1
                            require(w12 * pi2 == w21 * pi1, "e12")
                            require(w23 * pi3 == w32 * pi2, "e23")
                            require(w31 * pi1 == w13 * pi3, "e31")
                            left = w12 * w23 * w31 * pi1 * pi2 * pi3
                            right = w21 * w32 * w13 * pi1 * pi2 * pi3
                            require(left == right, "cycle")
                            cycle_n += 4
                            if pi1 != 0 and pi2 != 0 and pi3 != 0:
                                require(w12 * w23 * w31 == w21 * w32 * w13, "rates")
                                cycle_n += 1
    for aa in range(-2, 3):
        for bb in range(-2, 3):
            for pix in range(-2, 3):
                for piy in range(-2, 3):
                    for piz in range(-2, 3):
                        wyx = aa * piy
                        wxy = aa * pix
                        wzy = bb * piz
                        wyz = bb * piy
                        require(wyx * pix == wxy * piy, "hxy")
                        require(wzy * piy == wyz * piz, "hyz")
                        require(wyx * wzy * pix == wxy * wyz * piz, "jarzynski")
                        cycle_n += 3

    hodge_n = 0
    coords = range(-3, 4)
    for a in coords:
        for b in coords:
            for c in coords:
                for k in coords:
                    full = (a + k) * (a + k) + (b + k) * (b + k) + (c + k) * (c + k)
                    base = a * a + b * b + c * c
                    require(
                        full == base + 3 * (k * k) + 2 * k * (a + b + c),
                        "expand3",
                    )
                    hodge_n += 1
    for p0 in coords:
        for p1 in coords:
            for p2 in coords:
                for k in coords:
                    a = p1 - p0
                    b = p2 - p1
                    c = p0 - p2
                    require(a + b + c == 0, "tel3")
                    require(k * a + k * b + k * c == 0, "orth3")
                    base = a * a + b * b + c * c
                    full = (a + k) * (a + k) + (b + k) * (b + k) + (c + k) * (c + k)
                    require(full == base + 3 * k * k, "energy3")
                    require((full > base) == (k != 0), "strict3")
                    hodge_n += 4
    for p0 in range(-2, 3):
        for p1 in range(-2, 3):
            for p2 in range(-2, 3):
                for p3 in range(-2, 3):
                    for k in range(-2, 3):
                        a = p1 - p0
                        b = p2 - p1
                        c = p3 - p2
                        d = p0 - p3
                        require(a + b + c + d == 0, "tel4")
                        require(k * a + k * b + k * c + k * d == 0, "orth4")
                        base = a * a + b * b + c * c + d * d
                        full = (
                            (a + k) * (a + k)
                            + (b + k) * (b + k)
                            + (c + k) * (c + k)
                            + (d + k) * (d + k)
                        )
                        require(
                            full
                            == base
                            + 4 * k * k
                            + 2 * k * (a + b + c + d),
                            "expand4_on_cycle",
                        )
                        require(full == base + 4 * k * k, "energy4")
                        require((full > base) == (k != 0), "strict4")
                        hodge_n += 5

    step_n = 0
    for p in range(-2, 15):
        for q in range(1, 7):
            for x in range(-4, 5):
                gap_l = q * q * (x * x) - (q - p) * (q - p) * (x * x)
                gap_r = p * (2 * q - p) * (x * x)
                require(gap_l == gap_r, "lyapunov")
                fourth_l = (q * q) * (q * q) * (x * x) - ((q - p) * (q - p)) * (
                    (q - p) * (q - p)
                ) * (x * x)
                fourth_r = (q * q + (q - p) * (q - p)) * (p * (2 * q - p) * (x * x))
                require(fourth_l == fourth_r, "scan_gap")
                require(
                    (q - 2 * q) * (q - 2 * q) * (x * x) == q * q * (x * x),
                    "critical",
                )
                step_n += 3
                if x != 0 and 0 < p < 2 * q:
                    require((q - p) * (q - p) * (x * x) < q * q * (x * x), "basin")
                    require(0 < q * q * (x * x), "energy_pos")
                    require(fourth_l > 0, "scan_drop")
                    step_n += 3
                if x != 0 and p > 2 * q:
                    require(q * q * (x * x) < (q - p) * (q - p) * (x * x), "cliff")
                    step_n += 1
    for r in range(1, 6):
        for p in range(r + 1, 8):
            for q in range(p, 9):
                soft = (q - r) * (q - r)
                stiff = (q - p) * (q - p)
                require(stiff < soft < q * q, "stiffer")
                step_n += 1

    def sig_entry(entry: int, signal: int) -> int:
        return signal * signal * entry + (1 - signal * signal)

    def pivot_num(entry: int, signal: int, nxt: int) -> int:
        return (signal * signal - nxt * nxt) + (nxt * nxt) * sig_entry(entry, signal)

    vp_n = 0
    for a in range(-1, 2):
        for b in range(-1, 2):
            for c in range(-1, 2):
                for a1 in range(-2, 3):
                    for a2 in range(-2, 3):
                        A1 = a1 * a1
                        A2 = a2 * a2
                        big_g = A1 * c
                        p0 = pivot_num(a, a1, a2)
                        p1 = pivot_num(b, a1, a2)
                        det_poly = ((1 - A2) + A2 * a) * ((1 - A2) + A2 * b) - (A2 * A2) * (c * c)
                        live01 = p1 * p0 - (A2 * A2) * (big_g * big_g)
                        live10 = p0 * p1 - (A2 * A2) * (big_g * big_g)
                        require(p0 == A1 * ((1 - A2) + A2 * a), "bridge_diag")
                        require(
                            ((A1 - A2) + A2 * (1 - A1)) == A1 * (1 - A2)
                            and ((A1 - A2) + A2 * ((1 - A1) - 0)) == A1 * (1 - A2),
                            "noise_pivots",
                        )
                        require(live01 == (A1 * A1) * det_poly, "live01")
                        require(live10 == (A1 * A1) * det_poly, "live10")
                        require(live01 == live10, "orders")
                        require(
                            p0 * p1
                            == (A1 * A1) * (((1 - A2) + A2 * a) * ((1 - A2) + A2 * b)),
                            "frozen",
                        )
                        require(p0 * p1 - live01 == (A2 * A2) * (big_g * big_g), "excess")
                        require(
                            (A2 * A2) * big_g * big_g
                            == (A1 * A1) * (A2 * A2) * (c * c),
                            "schur_term",
                        )
                        excess = (A1 * A1) * (A2 * A2) * (c * c)
                        require((excess == 0) == (a1 == 0 or a2 == 0 or c == 0), "excess_iff")
                        if a1 != 0 and a2 != 0 and c != 0:
                            require(excess > 0, "excess_pos")
                            vp_n += 1
                        s2 = 1 - A2
                        require(
                            (s2 + A2 * a) * (s2 + A2 * b) - (A2 * A2) * (c * c)
                            == s2 * s2 + s2 * A2 * (a + b) + (A2 * A2) * (a * b - c * c),
                            "det_expand",
                        )
                        vp_n += 10

    def rot_entries(u: int, v: int, a: int, b: int, c: int, reflection: bool):
        cross = 2 * u * v * c
        if reflection:
            n00 = u * u * a + v * v * b + cross
            n11 = v * v * a + u * u * b - cross
            n01 = u * v * (a - b) + (v * v - u * u) * c
        else:
            n00 = u * u * a + v * v * b - cross
            n11 = v * v * a + u * u * b + cross
            n01 = u * v * (a - b) + (u * u - v * v) * c
        return n00, n11, n01

    frames = []
    for d in range(0, 8):
        for u in range(-7, 8):
            for v in range(-7, 8):
                if u * u + v * v == d * d:
                    frames.append((u, v, d))
    for reflection in (False, True):
        for u, v, d in frames:
            for a in range(-1, 2):
                for b in range(-1, 2):
                    for c in (-1, 0, 1):
                        n00, n11, n01 = rot_entries(u, v, a, b, c, reflection)
                        norm = u * u + v * v
                        require(n00 + n11 == norm * (a + b), "frame_trace")
                        require(
                            n00 * n11 - n01 * n01 == norm * norm * (a * b - c * c),
                            "frame_det",
                        )
                        require(
                            n00 - a * norm == (b - a) * (v * v) + (1 if reflection else -1) * 2 * c * u * v,
                            "frame_shift",
                        )
                        if reflection:
                            require(u * v + v * (-u) == 0, "refl_dot")
                            require(u * u + v * v == v * v + (-u) * (-u), "refl_norm")
                        else:
                            require(u * (-v) + v * u == 0, "rot_dot")
                            require(u * u + v * v == (-v) * (-v) + u * u, "rot_norm")
                        vp_n += 4
                        for rho in (-1, 1):
                            left = (d * d + rho * n00) * (d * d + rho * n11) - (rho * n01) * (rho * n01)
                            right = (d * d) * (d * d) * ((1 + rho * a) * (1 + rho * b) - (rho * c) * (rho * c))
                            frozen_gap = (d * d + rho * n00) * (d * d + rho * n11) - (d * d) * (d * d) * (
                                (1 + rho * a) * (1 + rho * b)
                            )
                            gap_rhs = (rho * n01) * (rho * n01) - (d * d) * (d * d) * ((rho * c) * (rho * c))
                            require(left == right, "live_frame")
                            require(frozen_gap == gap_rhs, "frozen_frame")
                            vp_n += 2
    for t in range(-4, 5):
        if t != 0:
            shift = ((t + 1) - t) * t * t
            require(shift - 2 * 0 * 0 * t != 0 and shift + 2 * 0 * 0 * t != 0, "shift_nonzero")
            vp_n += 1

    for g00 in range(-1, 2):
        for g01 in range(-1, 2):
            for g02 in range(-1, 2):
                for g11 in range(-1, 2):
                    for g12 in range(-1, 2):
                        for g22 in range(-1, 2):
                            det_h = (
                                g00 * (g11 * g22 - g12 * g12)
                                - g01 * (g01 * g22 - g12 * g02)
                                + g02 * (g01 * g12 - g11 * g02)
                            )
                            lhs = g00 * (g00 * g11 * g22 - det_h)
                            rhs = (
                                (g00 * g12 - g01 * g02) * (g00 * g12 - g01 * g02)
                                + (g01 * g01) * (g00 * g22 - g02 * g02)
                                + (g02 * g02) * (g00 * g11 - g01 * g01)
                                + (g01 * g02) * (g01 * g02)
                            )
                            require(lhs == rhs, "hadamard3")
                            vp_n += 1

    lines = [
        "diffusion_thermal_bridge",
        f"theorems={len(names)}",
        f"ring_soundness={ring}",
        f"tweedie_woodbury_tikhonov={tweedie_n}",
        f"woodbury_matrix={det_n + adj_n}",
        f"dirichlet_balance={balance_n}",
        f"schnakenberg_jarzynski={cycle_n}",
        f"helmholtz_hodge={hodge_n}",
        f"scan_contraction={step_n}",
        f"vp_live_freeze_hadamard={vp_n}",
        f"total={ring + tweedie_n + det_n + adj_n + balance_n + cycle_n + hodge_n + step_n + vp_n}",
    ]
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    lines.append(f"sha256={digest}")
    lines.append("PASS")
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
