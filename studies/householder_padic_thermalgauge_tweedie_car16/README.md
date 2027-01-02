# Householder / p-adic Livelock / Thermal-Gauge / Tweedie / CAR16 Bridge Study

CPU-only, pure-stdlib exact-arithmetic study (`WEIGHTS=0`, zero GPU, zero network I/O) that
collides six operator clusters through shared exact algebra over `Q`, `Q[i]`, and `Q(sqrt(2))`:
the Honeycomb/RMSNorm transverse projector, the `S^3` displacement-flow tight frame, cubic-trace
charge normalization vs RMSNorm, the Tweedie/Woodbury resolvent, a live 16x16 Jordan-Wigner CAR
realization, and a finite pattern-universality scope audit.

Sibling studies: see `Moissanite-Labs/diffusion#15` (Arnold SDiff / Vassiliev caustics / RNS law)
and `Moissanite-Labs/diffusion#16` (S^3-flow / model-surgery / Schirokauer / Dyson collision).

## Contents

- `verify_householder_padic_thermalgauge_tweedie.py` — standalone 3-mode stdlib oracle
  (6 checks B1..B6, 6 adversarial traps T1..T6, exact `Fraction`/`Q[i]`/`Q(sqrt(2))`
  arithmetic, `0` floats, `0` bare `assert`s, `WEIGHTS=0`).
- `REPORT.md` — full verified-results report for all six bridges and traps.
- `README.md` — this summary.

## Headline results

- **B1/T1 Householder = Honeycomb + 5-line p-adic livelock:** `R_n = -H_1(2) = 2 P_1 - I_n`;
  `U_{n,k} = R_n S_{n,k}` restricts to a `2x2` block `M_{n,k} in SL_2(Q)` with
  `tr = 4k/n - 2`; `k=2, n>4` uniquely selects `n=8` (`U_{8,2}^6 = I_8`); when `4k/n` is
  non-integer the Chebyshev recurrence forces `v_p(c_m) = -m` (`m=1..12`), an infinite
  aperiodic scan-cycle livelock proved in 5 lines; general `n = 4k` family
  (`U_{12,3}^6 = I_12`).
- **B2/T2 `S^3` tight frame & 9D silent kernel:** over `Q[i]`, `T T^H = 4 I_2` and
  `O(K(D)) = (1 - |r|^2 ||z||^2) low(D) = 0` on unit probes (`64 = 55 + 9` split);
  thermal `u=2` decomposition hides shift `-2/99`; off-sphere scaling and 5-column
  gauge traps leak exactly.
- **B3/T3 sqrt-free cubic-trace normalization:** `(tr A^2 / tr A^3) A` is scale-invariant
  for all `a != 0` (including `a < 0`), orthogonally equivariant, fixes `SU(5)`
  (`tr2 = tr3 = 30`); general `(p,q)` law `tr3 = N p q (q - p)` (fixed iff `q - p = 1`);
  balanced `(p,p)` splits hit the exact `tr3 = 0` singularity.
- **B4/T4 Fermi = non-diagonal Tweedie:** `(odds_8)^7 = (odds_5)^12` (exact `12/7`) matches
  the non-diagonal `3x3` Tweedie law `det(I - R)/det(R) = det(lam Sigma^-1) = 8/1377`;
  rational `cosh` double-time inversion; perturbation and sub-4 discriminant traps caught.
- **B5/T5 live CAR16 Bell:** 16x16 Jordan-Wigner CAR over `Q(sqrt(2))` achieves exact
  `CHSH = 1 + sqrt(2)` — the arithmetic midpoint of LHV `2` and Tsirelson `2 sqrt(2)` —
  vs exhaustive 16-vertex LHV cap `2`; empty Fock state collapses to `2`.
- **B6/T6 honest scope audit:** live finite `patterns(S, 5)` evaluation proves the 1-point
  trivial system reproduces all `32/32` patterns of the rich system (score `2`) while the
  `MU=False` empty system collapses to `1` pattern (score `0`), isolating the 1-bit `MU`
  existence gate while preserving the genuine B1-B5 theorems.

## Verification

```sh
python3 -I -B          verify_householder_padic_thermalgauge_tweedie.py
python3 -I -O -B       verify_householder_padic_thermalgauge_tweedie.py
python3 -I -B -W error verify_householder_padic_thermalgauge_tweedie.py
```

All three modes exit `0` with empty stderr and byte-identical stdout:

- stdout SHA-256: `fd4ec3ab6978365566d2db29ec3d0ade88f747dca5932e43fefd4dc8f43c9dab`
- `6/6` checks PASS, `6/6` traps caught, `0` bare `assert` statements, `0` floats,
  `0` model weights, CPU-only.
