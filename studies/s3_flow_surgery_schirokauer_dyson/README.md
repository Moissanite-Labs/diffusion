# S^3-Flow / Model-Surgery / Schirokauer / Dyson Operator-Collision Study

CPU-only, pure-stdlib exact-arithmetic study colliding four operator clusters through shared
geometry: dual-Gram low-rank projections, radial normalization vs antipodal singularity, and
hierarchical order obstructions.

## Contents

- `verify_s3_flow_surgery_schirokauer_dyson.py` — standalone 3-mode stdlib oracle
  (6 checks C01..C06, 7 adversarial traps T1..T7, explicit Layer-1 `EXACT_INT_Q` vs
  Layer-2 `FLOAT64_DECLARED` precision boundaries, `WEIGHTS=0`, zero network I/O).
- `REPORT.md` — full verified-results report and cross-cluster collision analysis.
- `README.md` — this summary.

## Headline results

- **C01 Dual-Gram SVD-Woodbury Mahalanobis:** direct inverse == Woodbury == `13529/845`
  (`0/1` residual); raw 3x radial scaling inflates `d^2` by exact `9/1` while pre-RMSNorm
  unit-norm distance is `0/1`-invariant; `nnz=1` sparse support admits no nonzero orthogonal
  control; capped benchmark score saturates at `150` exactly at kink `1/2` (`0.45 -> 145`).
- **C02 S^3 sparse-latent flow field:** unit-sphere error `0.0`; cubic Newton-Raphson
  inversion error `0.0` (1/3 flow scale cancels); antipodal south-pole flip at
  `r* = 3.285826` voxels — midway surface at half-separation `a=2`, discontinuous south-pole
  flip at `a=4`; flow-matching velocity error amplifies by exact `1/t` (`1000/1` at `t=1/1000`).
- **C03 Schirokauer maps mod q^2:** exact `(Z/q^2 Z)[x]/(x^3-2)` homomorphism, q-th-power
  kernel, and Trace-Norm theorem `3*lam_0(g) == lam_0(N(g)) (mod q)` for inert `q=7` and
  split `q=5`; ramified `q=3` and zero-divisor traps fail as predicted; at `q=5` raw
  `lam_1` truncation misses the fundamental unit (`0`) while the `[I_r|C]` projection
  detects it (`4 mod 5`).
- **C04 Signed trees, Gamma_0, Dyson RSB:** height-3 alternating signed chains form a strict
  antichain (both embed in height-4); exact Veblen comparator certifies strict total order
  across all `1,728` triples below `Gamma_0`; Dyson window gap crosses zero exactly at
  `rho = 4/3`; `N=8` Mark-Overlap bound `|q| <= 1 - m/4` holds with `0/65,536` violations;
  low-T frustrated enumeration shows RSB thermal variance vs strong-field concentration.
- **C05-C06:** `7/7` traps pass; exact-Fraction co-adaptive conjunctive rubric catches
  single-defect attacks that the frozen mean misses (`conjunctive_min_norm = 1/1`).

## Verification

```sh
python3 -I -B         verify_s3_flow_surgery_schirokauer_dyson.py
python3 -I -O -B      verify_s3_flow_surgery_schirokauer_dyson.py
python3 -I -B -W error verify_s3_flow_surgery_schirokauer_dyson.py
```

All three modes produce byte-identical stdout, empty stderr, and exit `0`:

- stdout SHA-256: `586a9850377957460c8265555edcb5b3c64bcfb69647b002318a07dc036c7936`
- `6/6` checks PASS, `7/7` traps PASS, `0` bare `assert` statements (AST-verified),
  `0` model weights, CPU-only.

The suite is also wired into `tests/run_all.sh` (all three interpreter modes); the full repo
harness `bash tests/run_all.sh` passes end-to-end.
