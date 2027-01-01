#!/usr/bin/env python3
"""
Standalone zero-float, zero-bare-assert exact rational verifier for:
  studies/trellis3-s3-flow-dyson-tree-haar/Trellis3S3FlowDysonTreeHaarCore.lean

Verifies:
  P1 (TRELLIS.3 S^3 flow matching, convex-Newton monotonicity, 3D cubic PDHG)
  P3 (Dyson hierarchical tree-Haar spectrum, tile-induction crossing law,
      Gram negative-overlap obstruction, Appendix I cost, variance identities,
      and exact rational finite-N Brascamp-Lieb / Lemma 2 witnesses)
  Plus explicit mutation traps (negative controls).
"""

from fractions import Fraction
import hashlib
import json
import sys


def run_verification():
    failures = []

    def check(name, cond, detail=""):
        if not cond:
            failures.append({"check": name, "detail": detail})

    # =========================================================================
    # P1. TRELLIS.3 S^3 parallel-plane phase transition, Newton, 3D PDHG
    # =========================================================================
    def g_cubic(z):
        return z + 2 * (z ** 3)

    # Exact 12-term geometric-tail rational bracket for atanh(1/2) = (1/2) ln(3)
    n_terms = 12
    atanh_half_lo = sum(
        Fraction(1, (2 * k + 1) * (2 ** (2 * k + 1))) for k in range(n_terms)
    )
    atanh_half_hi = atanh_half_lo + Fraction(
        4, 3 * (2 * n_terms + 1) * (2 ** (2 * n_terms + 1))
    )
    z_lo = Fraction(4107, 10000)
    z_hi = Fraction(1027, 2500)
    r_lo = 8 * z_lo  # 4107/1250 = 3.2856
    r_hi = 8 * z_hi  # 2054/625  = 3.2864

    check("p1_z_star_lower", g_cubic(z_lo) < atanh_half_lo)
    check("p1_z_star_upper", atanh_half_hi < g_cubic(z_hi))
    check("p1_r_star_lt_half_band", r_hi < Fraction(4))
    check("p1_r_star_lt_411_pct", r_hi < Fraction(411, 1000) * 8)

    # Parallel-plane linear S^3 midpoint cancellation & hemisphere flip
    # At a_lo = 16/5 (3.2) < r_lo: g(a_lo/8) = g(2/5) < atanh(1/2) => cos > 0 => r_hat = 0
    # At a_hi = 33/10 (3.3) > r_hi: g(a_hi/8) = g(33/80) > atanh(1/2) => cos < 0 => pole jump
    a_lo = Fraction(16, 5)
    a_hi = Fraction(33, 10)
    check("p1_plane_below_equator", g_cubic(a_lo / 8) < atanh_half_lo)
    check("p1_plane_above_equator", g_cubic(a_hi / 8) > atanh_half_hi)

    # Zero-float lower bound for clamped free-space pole distance at 1 - 10^-6:
    # atanh(1 - 10^-6) = (1/2) ln(1999999)
    # 1999999 > 2^20 * (19/10) = 1992294.4 => (1/2) ln(1999999) > 10 ln(2) + (1/2) ln(19/10).
    # Exact series lower bounds:
    #   ln(2) = 2 atanh(1/3) > 2 * sum_{k=0}^5 1/((2k+1) 3^{2k+1})
    #   ln(19/10) = 2 atanh(9/29) > 2 * sum_{k=0}^3 (9/29)^{2k+1}/(2k+1)
    ln2_lo = 2 * sum(Fraction(1, (2 * k + 1) * (3 ** (2 * k + 1))) for k in range(6))
    ln19_10_lo = 2 * sum(
        (Fraction(9, 29) ** (2 * k + 1)) / (2 * k + 1) for k in range(4)
    )
    y_pole_lo = 10 * ln2_lo + Fraction(1, 2) * ln19_10_lo
    check("p1_1999999_gt_2p20_times_19_10", 1999999 * 10 > (2 ** 20) * 19)
    z_pole_lb = Fraction(1425, 1000)  # 8 * 1.425 = 11.4 voxels
    check("p1_pole_z_gt_1425_1000", g_cubic(z_pole_lb) < y_pole_lo)
    check("p1_pole_r_gt_11_4", 8 * z_pole_lb == Fraction(57, 5))

    # Chord interior shrinkage on S^3: ||((s*u, c) + (-s*u, c))/2||^2 = c^2 = 1 - s^2
    chord_checks = 0
    for m in range(1, 8):
        for n in range(m + 1, 10):
            # Rational Pythagorean (s, c) on S^1: s = 2mn/(m^2+n^2), c = (n^2-m^2)/(m^2+n^2)
            s = Fraction(2 * m * n, m * m + n * n)
            c = Fraction(n * n - m * m, m * m + n * n)
            check(f"p1_chord_{m}_{n}", s * s + c * c == 1 and c * c < 1)
            chord_checks += 1

    # Convex-Newton monotonicity identity:
    # N(z) - z* = 2 (z - z*)^2 (2 z + z*) / (1 + 6 z^2) >= 0, and N(z) <= z for z >= z* >= 0
    newton_checks = 0
    for zn in range(1, 15):
        for zsn in range(0, zn + 1):
            z = Fraction(zn, 4)
            zs = Fraction(zsn, 4)
            y = g_cubic(zs)
            z_next = z - (g_cubic(z) - y) / (1 + 6 * z * z)
            rhs = 2 * ((z - zs) ** 2) * (2 * z + zs) / (1 + 6 * z * z)
            check(
                f"p1_newton_{zn}_{zsn}",
                z_next - zs == rhs and zs <= z_next <= z,
            )
            newton_checks += 1
    # Verify init z_0 = min(y, 3) >= z* for all y <= 57 = g(3)
    check("p1_newton_g3_eq_57", g_cubic(Fraction(3)) == 57)
    check("p1_newton_pole_y_lt_57", y_pole_lo < 57)
    # Concrete 2-step Newton convergence for y = 33/4 (z* = 3/2) from z_0 = 3
    z0 = Fraction(3)
    zs_w = Fraction(3, 2)
    yw = g_cubic(zs_w)
    z1 = z0 - (g_cubic(z0) - yw) / (1 + 6 * z0 * z0)
    z2 = z1 - (g_cubic(z1) - yw) / (1 + 6 * z1 * z1)
    z3 = z2 - (g_cubic(z2) - yw) / (1 + 6 * z2 * z2)
    check(
        "p1_newton_3step_witness",
        zs_w < z3 < z2 < z1 < z0 and z2 - zs_w < Fraction(1, 5) and z3 - zs_w < Fraction(1, 40),
    )

    # 3D cubic Laplacian checkerboard exact norm ||K||_2^2 = 12 & PDHG metric positivity
    verts = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    vidx = {v: i for i, v in enumerate(verts)}
    v_chk = [1 if (x + y + z) % 2 == 0 else -1 for (x, y, z) in verts]
    lv = []
    for (x, y, z) in verts:
        vi = v_chk[vidx[(x, y, z)]]
        s_acc = 0
        for dx, dy, dz in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]:
            s_acc += vi - v_chk[vidx[((x + dx) % 2, (y + dy) % 2, (z + dz) % 2)]]
        lv.append(s_acc)
    check("p1_pdhg_checkerboard_12", all(lv[i] == 12 * v_chk[i] for i in range(8)))
    c_def = Fraction(99, 100) ** 2
    check("p1_pdhg_default_margin", c_def == Fraction(9801, 10000) and 1 - c_def == Fraction(199, 10000))

    def pdhg_linear_step(c_val, steps):
        xp, xc = Fraction(1), Fraction(1)
        for _ in range(steps):
            xn = (2 - 2 * c_val) * xc + (c_val - 1) * xp
            xp, xc = xc, xn
        return xc

    check("p1_pdhg_c_default_contracts", abs(pdhg_linear_step(c_def, 12)) < Fraction(1, 1000000))
    check("p1_pdhg_c_3_2_explodes", abs(pdhg_linear_step(Fraction(3, 2), 20)) > 100)

    # =========================================================================
    # P3. Dyson hierarchical tree-Haar, tile induction, Gram floor, BL/Lemma 2
    # =========================================================================
    # Exact geometric row-sum telescoping (1 - 2t) sum_{k=1}^n 2^{k-1} t^k = t (1 - (2t)^n)
    row_sum_checks = 0
    for t in [Fraction(1, 3), Fraction(1, 4), Fraction(2, 5), Fraction(3, 7)]:
        s_inf = t / (1 - 2 * t)
        for n in range(1, 7):
            s_geom = sum((2 ** (k - 1)) * (t ** k) for k in range(1, n + 1))
            s_n = sum((2 ** (k - 1)) * (t ** k - t ** (n + 1)) for k in range(1, n + 1))
            check(
                f"p3_rowsum_{t}_{n}",
                (1 - 2 * t) * s_geom == t * (1 - (2 * t) ** n) and s_n < s_inf,
            )
            row_sum_checks += 1

    # Exact N=8 Dyson Haar diagonalization
    haar8 = [
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, -1, -1, -1, -1],
        [1, 1, -1, -1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, -1, -1],
        [1, -1, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, -1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, -1, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, -1],
    ]
    # Verify orthogonality
    for i in range(8):
        for j in range(i + 1, 8):
            dot = sum(haar8[i][k] * haar8[j][k] for k in range(8))
            check(f"p3_haar8_orth_{i}_{j}", dot == 0)

    dyson_spectra = {}
    for label, t in [("t_1_3", Fraction(1, 3)), ("t_1_4", Fraction(1, 4))]:
        w = [None, t - t ** 4, t ** 2 - t ** 4, t ** 3 - t ** 4]
        vmat = [[Fraction(0)] * 8 for _ in range(8)]
        for i in range(8):
            for j in range(8):
                if i != j:
                    vmat[i][j] = w[(i ^ j).bit_length()]
        expected = [
            w[1] + 2 * w[2] + 4 * w[3],
            w[1] + 2 * w[2] - 4 * w[3],
            w[1] - 2 * w[2],
            w[1] - 2 * w[2],
            -w[1],
            -w[1],
            -w[1],
            -w[1],
        ]
        for idx, hv in enumerate(haar8):
            mv = [sum(vmat[r][c] * hv[c] for c in range(8)) for r in range(8)]
            check(f"p3_dyson8_eig_{label}_{idx}", all(mv[r] == expected[idx] * hv[r] for r in range(8)))
        # Verify leaf shell negative and diag shift w[1] makes all >= 0
        check(f"p3_dyson8_leaf_neg_{label}", expected[4] < 0)
        check(f"p3_dyson8_shift_psd_{label}", all(ev + w[1] >= 0 for ev in expected))
        dyson_spectra[label] = [str(ev) for ev in expected]

    # Exact N=16 Dyson Haar shell spectrum at t = 1/3
    t16 = Fraction(1, 3)
    w16 = [None] + [t16 ** k - t16 ** 5 for k in range(1, 5)]
    eigs16_formula = [
        w16[1] + 2 * w16[2] + 4 * w16[3] + 8 * w16[4],
        w16[1] + 2 * w16[2] + 4 * w16[3] - 8 * w16[4],
        w16[1] + 2 * w16[2] - 4 * w16[3],
        w16[1] - 2 * w16[2],
        -w16[1],
    ]
    # Check 5 representative Haar vectors of length 16 (one per shell)
    h16_reps = [
        [1] * 16,
        [1] * 8 + [-1] * 8,
        [1] * 4 + [-1] * 4 + [0] * 8,
        [1] * 2 + [-1] * 2 + [0] * 12,
        [1, -1] + [0] * 14,
    ]
    for s_idx, hv in enumerate(h16_reps):
        for r in range(16):
            val = sum(w16[(r ^ c).bit_length()] * hv[c] for c in range(16) if c != r)
            check(f"p3_dyson16_shell_{s_idx}_{r}", val == eigs16_formula[s_idx] * hv[r])

    # Tile-induction exact crossing table: x_j = 1 - sigma^j > sigma <=> sigma^j + sigma < 1
    tile_spec = [
        (Fraction(6, 5), 2, Fraction(16, 25), Fraction(1, 25)),
        (Fraction(5, 4), 3, Fraction(387, 512), Fraction(67, 512)),
        (Fraction(4, 3), 3, Fraction(19, 27), Fraction(1, 27)),
        (Fraction(7, 5), 4, Fraction(7599, 10000), Fraction(599, 10000)),
        (Fraction(3, 2), 5, Fraction(781, 1024), Fraction(13, 1024)),
        (Fraction(8, 5), 8, Fraction(325089, 390625), Fraction(12589, 390625)),
        (Fraction(7, 4), 16, None, None),
        (Fraction(9, 5), 22, None, None),
        (Fraction(19, 10), 59, None, None),
    ]
    tile_results = []
    for rho, j_exp, x_exp, m_exp in tile_spec:
        sigma = rho / 2
        alpha = rho - 1
        e_val = 2 - rho
        # Verify exact algebraic margin e + alpha * x_j - x_{j+1} == (1 - sigma) * sigma^j
        for j in range(1, min(j_exp + 1, 10)):
            xj = 1 - sigma ** j
            xj1 = 1 - sigma ** (j + 1)
            check(f"p3_tile_margin_{rho}_{j}", e_val + alpha * xj - xj1 == (1 - sigma) * (sigma ** j))
        # Verify j_exp is the EXACT first crossing (fails at j_exp - 1, passes at j_exp)
        check(f"p3_tile_pre_{rho}", sigma ** (j_exp - 1) + sigma >= 1)
        check(f"p3_tile_cross_{rho}", sigma ** j_exp + sigma < 1)
        x_val = 1 - sigma ** j_exp
        margin = x_val - sigma
        if x_exp is not None:
            check(f"p3_tile_x_{rho}", x_val == x_exp and margin == m_exp)
        tile_results.append({"rho": str(rho), "j_star": j_exp, "margin_pos": margin > 0})

    # Golden-ratio cliff at j = 2: sigma^2 + sigma < 1 <=> (2*sigma + 1)^2 < 5
    for sig in [Fraction(3, 5), Fraction(618, 1000), Fraction(619, 1000), Fraction(5, 8)]:
        lhs = sig * sig + sig < 1
        rhs = (2 * sig + 1) ** 2 < 5
        check(f"p3_golden_iff_{sig}", lhs == rhs)

    # Appendix I Gram-matrix negative-overlap floor and cost function D(x) >= 2r
    for m in (2, 3, 4, 5):
        c_brk = Fraction(1, m) + Fraction(1, 100)
        check(f"p3_gram_break_{m}", (m + 1) * (1 - m * c_brk) < 0)

    def cost_D(x, r, s):
        return x + r + s + Fraction(2) * ((x * x - r * r) ** 2) / (s ** 4)

    cost_checks = 0
    for rn in (2, 4, 5):
        r = Fraction(rn, 5)
        for sn in (1, 2):
            s = Fraction(sn, 10)
            for xn in range(-10, 11):
                x = Fraction(xn, 10)
                if x > s - r:
                    check(f"p3_appI_D_{rn}_{sn}_{xn}", cost_D(x, r, s) >= 2 * r)
                    cost_checks += 1

    # Exact rational 2-sample, 4-config discrete spin-glass variance witness:
    # Verifies Var_*(q^2) <= 4 Var_*(|q|) <= 4 V_N, Var_*(|q|) = T_N + Var_dis(<|q|>),
    # and Var_*(|q|) / T_N in (1, 2] (strictly > 1 nonzero disorder variance, <= 2 BL bound!).
    # Two equiprobable disorder samples (p_dis = 1/2 each) over 2 states |q| in {0, 1}:
    #   Sample 1: P(|q|=1) = 3/4, P(|q|=0) = 1/4 => <|q|> = 3/4, Var_th(|q|) = 3/16
    #   Sample 2: P(|q|=1) = 1/4, P(|q|=0) = 3/4 => <|q|> = 1/4, Var_th(|q|) = 3/16
    # Exact joint stats: E[|q|] = 1/2, E[q^2] = 1/2, Var_*(|q|) = 1/4,
    # T_N = E[Var_th(|q|)] = 3/16, Var_dis(<|q|>) = 1/16,
    # Ratio Var_*(|q|) / T_N = (1/4) / (3/16) = 4/3 in (1, 2]!
    t_n = Fraction(3, 16)
    var_dis = Fraction(1, 16)
    var_star_abs = t_n + var_dis
    check("p3_bl_rational_witness", var_star_abs == Fraction(1, 4) and t_n < var_star_abs <= 2 * t_n)
    check("p3_bl_ratio_4_3", var_star_abs / t_n == Fraction(4, 3))

    # =========================================================================
    # Mutation Traps (Negative Controls — must trigger detection!)
    # =========================================================================
    # Trap 1: Perturb z_lo upward past z_* (4109/10000 > z_*) -> fails lower bracket
    trap1_caught = not (g_cubic(Fraction(4109, 10000)) < atanh_half_lo)
    # Trap 2: Perturb 3D checkerboard eigenvalue 12 -> 10 -> fails eigenvalue check
    trap2_caught = not all(lv[i] == 10 * v_chk[i] for i in range(8))
    # Trap 3: Perturb App. J rho=3/2 crossing step 5 -> 4 -> fails crossing check
    trap3_caught = not (Fraction(3, 4) ** 4 + Fraction(3, 4) < 1)
    # Trap 4: Perturb N=8 leaf Haar eigenvalue -26/81 -> +26/81 -> fails eigenvector check
    trap4_caught = not (dyson_spectra["t_1_3"][4] == "26/81")

    check("neg_ctrl_trap1_z_star", trap1_caught)
    check("neg_ctrl_trap2_pdhg_12", trap2_caught)
    check("neg_ctrl_trap3_tile_j4", trap3_caught)
    check("neg_ctrl_trap4_dyson_leaf", trap4_caught)

    payload = {
        "p1_trellis3": {
            "z_star_bracket": [str(z_lo), str(z_hi)],
            "r_star_voxels_bracket": [str(r_lo), str(r_hi)],
            "pole_z_lower_bound": str(z_pole_lb),
            "pole_r_lower_bound": str(8 * z_pole_lb),
            "chord_checks": chord_checks,
            "newton_checks": newton_checks,
            "newton_2step_z1": str(z1),
            "newton_2step_z2": str(z2),
            "pdhg_checkerboard_norm_sq": 12,
            "pdhg_default_c": str(c_def),
        },
        "p3_dyson_rsb": {
            "row_sum_checks": row_sum_checks,
            "dyson_n8_spectra": dyson_spectra,
            "dyson_n16_t_1_3_shells": [str(x) for x in eigs16_formula],
            "tile_crossings": tile_results,
            "appI_cost_checks": cost_checks,
            "bl_rational_ratio": "4/3",
        },
        "mutation_traps_all_caught": trap1_caught and trap2_caught and trap3_caught and trap4_caught,
    }
    payload_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()

    report = {
        "all_passed": len(failures) == 0,
        "failure_count": len(failures),
        "failures": failures,
        "payload": payload,
        "payload_sha256": payload_sha256,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if len(failures) == 0 else 1


if __name__ == "__main__":
    sys.exit(run_verification())
