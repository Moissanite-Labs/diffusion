# Spherical displacement flow matching, cubic PDHG bounds, and Dyson tree-Haar obstructions

This study holds a standalone Lean 4.37.1 module with zero external imports (`Trellis3S3FlowDysonTreeHaarCore.lean`, 68 public theorems), an axiom checker (`check_axioms.lean`), and an independent zero-float Python verifier (`verify_trellis3_s3_flow_dyson_tree_haar.py`).

It proves exact algebraic identities, rational brackets, and finite-volume order bounds covering two geometric and statistical operator families: spherical surface-displacement flow matching with cubic primal-dual splitting, and Dyson hierarchical spin-glass operators with tile-induction crossings and replica overlap constraints.

## Scope and proven results

**Spherical surface-displacement flow matching and origin collapse.** Parameterizing a 3D surface displacement `d` on the unit 3-sphere by `phi(p) = (u * sin(alpha(r)), cos(alpha(r)))` with `alpha(r) = pi * tanh(z + 2 * z^3)` and `z = r / tau` (`tau = 8` voxels) cancels the directional channels at the midpoint between two parallel planes `x = +-a`, leaving `(0, 0, 0, cos(alpha(a)))`.

Linear averaging on `S^3` therefore undergoes an equatorial phase flip at `alpha(r_*) = pi / 2`, where `z_* + 2 * z_*^3 = (1 / 2) * ln(3) = atanh(1 / 2)`. A zero-float 12-term rational bracket with geometric tail bounds certifies `z_*` in `(4107 / 10000, 1027 / 2500)` and `r_* = 8 * z_*` in `(4107 / 1250, 2054 / 625)` (`3.2856` to `3.2864` voxels), strictly below `41.1%` of the `tau = 8` voxel band.

At `a = r_*`, the midpoint collapses to the `R^4` origin `(0, 0, 0, 0)`. Across the equator, witnesses `a = 16 / 5` (`3.2` voxels) and `a = 33 / 10` (`3.3` voxels) jump discontinuously from `r_hat = 0` to the clamped free-space pole. A zero-float series bound (`1999999 > 2^20 * 19 / 10`) certifies the clamped pole distance exceeds `57 / 5` (`11.4`) voxels.

For any non-equatorial antipodal pair `(s * u, c)` and `(-s * u, c)` on `S^3` with `s != 0`, midpoint squared norm `c^2 = 1 - s^2` lies strictly inside the unit ball, showing that exterior-only norm clamping leaves interior chord collapse unguarded.

**Convex-Newton decoding and 3D cubic PDHG ceiling.** Inverting `g(z) = z + 2 * z^3 = y` by Newton steps satisfies `N(z) - z^* = 2 * (z - z^*)^2 * (2 * z + z^*) / (1 + 6 * z^2)`. Whenever `0 <= z^* <= z`, each step satisfies `z^* <= N(z) <= z` with zero negative overshoot.

Since `g(z) > z` and `g(3) = 57`, the initialization `z_0 = min(y, 3)` starts at or above `z^*` for every clamped input, verified across three rational steps from `3` toward `3 / 2`.

Combined classifier-free and internal guidance preserves affine weight sum `1` and fixes constant fields, exposing zero-variance division when `std_cfg = 0`. On the 3D 6-neighbor cubic grid, edge quadratic bounds prove `<v, L v> <= 12 * ||v||_2^2` universally, attained with equality by the 2x2x2 checkerboard mode `(-1)^{x+y+z}` (`||K||_2^2 = 12`).

Primal-dual metric positivity holds if and only if `12 * eta^2 < 1`. At default `eta = 99 / (100 * sqrt(12))`, `12 * eta^2 = 9801 / 10000 < 1` leaves margin `199 / 10000`, while the unconstrained linear eigenmode characteristic polynomial crosses `r = -1` at `c = 4 / 3` and diverges past `100` in 20 steps at `c = 3 / 2`.

**Dyson hierarchical tree-Haar spectrum.** On a dyadic hierarchy of size `N = 2^n` with coupling variance `v_{ij} = t^k - t^{n+1}` (`t = 2^{-rho}`, `0 < 2t < 1`, `v_{ii} = 0`), geometric telescoping proves `(1 - 2t) * sum_{k=1}^n 2^{k-1} * t^k = t * (1 - (2t)^n)` and establishes the strict row-sum bound `S_n(t) < t / (1 - 2t)` for every depth `n >= 1`.

In the orthogonal tree-Haar basis, the `N = 8` Dyson matrix `V(w_1, w_2, w_3)` diagonalizes symbolically with eigenvalues `w_1 + 2*w_2 + 4*w_3`, `w_1 + 2*w_2 - 4*w_3`, `w_1 - 2*w_2` (multiplicity 2), and `-w_1` (multiplicity 4), matching the `N = 16` five-shell symbolic formula.

Zero diagonal forces the leaf shell strictly negative (`-w_1 < 0`), while adding diagonal `w_1` shifts all eigenvalues to `>= 0`. Exact spectra are certified at `t = 1/3` and `t = 1/4`.

**Tile-induction golden cliff, Gram overlap floor, and variance bounds.** With `alpha = rho - 1`, `e = 2 - rho`, and `sigma = rho / 2`, direct single-step counting holds if and only if `rho < 4 / 3`. For `x_j = 1 - sigma^j`, the exact identity `e + alpha * x_j - x_{j+1} = (1 - sigma) * sigma^j > 0` holds for every `j >= 1`, and `x_j > sigma` holds if and only if `sigma^j + sigma < 1`.

At `j = 2`, the crossing condition `sigma^2 + sigma < 1` is equivalent to `(2 * sigma + 1)^2 < 5` (the reciprocal golden-ratio cliff), bracketed by `rho = 6 / 5` (`j_* = 2`) and `rho = 5 / 4` (`j_* = 3`).

Exact first-crossing steps are certified at `rho = 4 / 3` (`j_* = 3`), `3 / 2` (`j_* = 5`, `781 / 1024`, margin `13 / 1024`), `8 / 5` (`8`), `7 / 4` (`16`), `9 / 5` (`22`), and `19 / 10` (`59`), alongside the per-step `1 / 256` exponent contraction law.

For any finite collection of equal-length spin vectors, `||sum v_a||_2^2 = sum_{a,b} <v_a, v_b> >= 0` forces `min_{a < b} q_{ab} >= -1 / m` across `m + 1` replicas, proved universally with contradiction witnesses at `m = 2, 3, 4, 5` and a universal proof of the Appendix I cost bound `D(x) >= 2 * r`.

Exact algebraic chains certify `W_N <= 4 * Var_*(|q|) <= 8 * T_N`, `V_N <= 5 * chi_N / N`, and a rational 2-sample ensemble witness with ratio `Var_*(|q|) / T_N = 4 / 3`.

## Limits

All formalized statements are finite algebraic identities, zero-float rational series brackets, or discrete order theorems proved in Lean 4.37.1 (`Init` only). Continuous stochastic differential equations, floating-point GPU mesh extraction, and infinite-volume thermodynamic limits remain outside this formalization.

## Verification

Run from this directory with Lean 4.37.1 and Python 3:

```bash
sha256sum -c SHA256SUMS.txt
lean -DwarningAsError=true -M 2048 -j 1 -o /tmp/Trellis3S3FlowDysonTreeHaarCore.olean Trellis3S3FlowDysonTreeHaarCore.lean
LEAN_PATH=/tmp leanchecker --fresh Trellis3S3FlowDysonTreeHaarCore
LEAN_PATH=/tmp lean -DwarningAsError=true -M 2048 -j 1 check_axioms.lean
python3 -I -B verify_trellis3_s3_flow_dyson_tree_haar.py
python3 -I -O -B verify_trellis3_s3_flow_dyson_tree_haar.py
python3 -I -B -W error verify_trellis3_s3_flow_dyson_tree_haar.py
```

The Lean module compiles with zero warnings, passes `leanchecker --fresh`, and places all `68/68` public theorems inside standard axioms (`22` zero-axiom, `4` `[propext]`, `1` `[propext, Classical.choice]`, `41` `[propext, Classical.choice, Quot.sound]`, zero `sorryAx`/`ofReduceBool`/`native_decide`).

Uncached transitive axiom auditing checks `399` roots (`2,697` exact nodes, `2,796` hardened nodes) with `0` policy violations, `0` cache underreports, and `0` kernel closure extras.

The zero-float, zero-assert Python verifier passes all four mutation traps and produces identical stdout across all three invocation modes (`stdout_sha256=547f96f7322abf4626e859a905038984b282fb1204e9fb61bf3e83e8f89152c9`, `payload_sha256=61503313dfa1deddc2f9e7accce8004a8a49587b7bf1305b587ef5681ba6b6d3`).
