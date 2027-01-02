# Arnold SDiff Curvature x Vassiliev A_2/A_3 Caustics x Diffusion x Redundant-RNS Bit-Budget Law

CPU-only study of reverse-time adjoint stiffness near negative-curvature and caustic
walls, and the exact modular precision floor that guards it. All checks run in exact
rational (`fractions.Fraction`) or exact integer arithmetic; no GPU, no model weights,
no bare `assert` statements.

## Contents

| File | Role |
| :--- | :--- |
| `arnold_sdiff_rrns_diffusion_bench.py` | Cross-pillar benchmark suite (5/5 PASS, 6/6 traps) |
| `arnold_sdiff_rrns_diffusion_results.json` | Immutable telemetry from the benchmark run |
| `verify_arnold_sdiff_rrns_stdlib.py` | Zero-shared-code pure-stdlib oracle (5/5 PASS, 6/6 traps) |
| `ARNOLD_SDIFF_RRNS_DIFFUSION_REPORT.md` | Full technical report with receipts |

## P1 — Arnold 1966 curvature / Zeitlin su(3) & SO(3) 4D-Var Casimir adjoints

- Exact `Q` sectional curvature `K = -k^2/(4S)` verified 8/8 in `Fraction` arithmetic,
  plus the positive island `+17/468`, `SO(3)` `-71/48`, and Zeitlin `su(3)` 512-Jacobi
  triples with 5/6 curvature flips.
- `T=512` Cayley isospectral splitting preserves Casimirs to `9.96e-15 / 1.01e-14`
  (`Q`-exact `C2 = -29/2`) where explicit Euler drifts `0.11 / 0.76` (`T01`).
- `T=1024` uncheckpointed `FP64` reverse-ODE amplifies terminal noise `6.57e7x` (`T05`);
  the bijective collision-tape reverses with `0` error at `35/512 = 0.0684` bit/component
  (`936x` below `FP64`, `T04`).
- `SO(3)` stiff 4D-Var control at `k = 1e12 / 1e14`: `FP64` error `0.75 / 1.00`,
  unguarded `L8` wraps to `21.3`, auto-promoted `RRNS` holds `4.09e-06` (`< 1e-4`,
  tier `L12`, Casimir drift `4.4e-16`).

## P2 — Vassiliev A_2/A_3 diffusion flow caustics (eps = 2^-13 .. 2^-40)

- Precision-death ladder near the discriminant wall `Sigma = {det J = 0}`:
  `BF16` dies at `2^-13`, `FP32` at `2^-20`, `FP64` at `2^-27`/`2^-33`, unguarded `L8`
  wraps at `2^-33`, unguarded `L10` wraps at `2^-40` (flow error `458`, `T03`).
- `RRNS` + signed caustic-canary stays `0.0` exact down to `2^-40`, blocks the
  `1 -> 3` Puiseux fold at `+-2^-20` (`T02`), and recovers the 100-step flow to
  `4.05e-05`.

## P3 — Unified modular bit-budget law

`B_min(T, lam, eps) = 1 + b_res + ceil(log2 d) + ceil(2*lam*T/ln2 + 2*log2(1/eps))`
(`+8b` canary). Across 8 stress regimes the closed form matches empirical `RRNS`
auto-promotion 8/8 on both nowrap and canary tiers (`L8 -> L10 -> L12 -> L16`), with
100% below-tier wrap caught by the canary.

## P4 — Co-adaptive meta-rubric (6/6 traps)

Frozen-speed selection Goodharts to `BF16_Euler` (`0.6843`) and frozen-memory to
`Unguarded_L10` (`0.8046`); the co-adaptive `min` rubric selects
`AutoPromoted_Casimir_CausticGuard_RNS` (`1.0000`) at `3.054x` cost and `0.0005x`
memory.

## Verification

The stdlib oracle is byte-identical across three interpreter modes (empty stderr):

```sh
python3 -I -B verify_arnold_sdiff_rrns_stdlib.py
python3 -I -O -B verify_arnold_sdiff_rrns_stdlib.py
python3 -I -B -W error verify_arnold_sdiff_rrns_stdlib.py
```

Expected: `"checks_passed": 5`, `"checks_failed": 0`, `"traps_fired": 6`,
`"traps_total": 6`, 3-mode stdout SHA-256 `4fa6cb20eddb...`. The suite is also wired
into `tests/run_all.sh`.
