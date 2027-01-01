# Algebraic and order obstructions in neural operators

This package holds a standalone Lean 4.37.1 module with zero external imports (`NvidiaMlOperatorObstructionsCore.lean`, 107 public theorem declarations), an axiom checker (`check_axioms.lean`), and an independent Python rational oracle (`verify_nvidia_ml_operator_obstructions.py`).

It proves universal algebraic identities over arbitrary commutative rings and non-commutative involution rings alongside exact rational order inequalities across five operator families extracted from pinned commits.

## Scope and proven results

**Non-normal gated-delta contractivity and heterogeneous decay.** For a unit key `k = (c, s)` and channel-wise erase vector `b = (b_0, b_1)`, the rank-1 update `M = I - k (b * k)^T` satisfies `det(I - M M^T) = -c^2 s^2 (b_0 - b_1)^2 < 0` whenever `b_0 != b_1`, giving `||M||_2 > 1` even when every eigenvalue lies in `[0, 1]`.

Alternating two unit keys with `b_1 = (0, 1)` and `b_2 = (1, 0)` obeys `1 - tr(M_2 M_1) + det(M_2 M_1) = c_2 s_1 (c_2 s_1 - c_1 s_2)`. Witness `k_1 = (4/5, 3/5), k_2 = (3/5, 4/5)` gives `chi(1) = -63/625` and `rho(M_2 M_1) > 109/100`. For `b in [0, 2]^2`, `||M||_F^2 = 2` universally and `k_1 = (15/17, 8/17), k_2 = (8/17, 15/17)` gives `161/100 < rho(M_2 M_1) < 2`.

With heterogeneous decay `alpha`, `(1 - alpha_0^2)(1 - alpha_1^2) det(I - A A^T)` factors into an exact Sylvester-Schur slack that reduces to uniform decay when `alpha_0 = alpha_1`. Taking `g_max` across inactive channels triggers a >1000x false alarm (`eta^2 < 1/1000`) on a contractive update, while clamping `r2_crit` at zero misses an exploding update (`||A||_2 = 12/5`).

**Newton-Schulz sign inversion, fifth-order Procrustes, and Sinkhorn balance.** Every quintic Newton-Schulz polynomial is odd. The `"aol"` step-0 polynomial evaluates to `-1463/2500 < 0` at `sigma = 1` with sign-flip root in `(8836/10000, 8837/10000)`.

At 4 steps, `"aol"` flips `sigma = 1` below `-96/100` and produces negative inner product (`< -1/2`) on `diag(12, 5)`. At 8 cyclic steps (default `num_ns_steps = 8`), all seven tested singular values in `[0.05, 0.80]` converge above `+0.98` at step 4 and flip below `-0.98` at step 8, sending `I_4` to `-I_4` (`< -196/100`) and `diag(396, 203)` below `-13/10`.

Step-5 truncation of `polar_express` overshoots `sigma = 1` above `1027/1000`, whereas step 8 reaches the cubic fixed point `(15/8, -5/4, 3/8)` within `1/100000`.

Over any involution ring with skew `X`, `gamma = 1/8` uniquely cancels the `X^4` term to give `(8 P_{1/8})^* (8 P_{1/8}) = 64 + (X^* X)^3` with positive determinant. Cayley retraction satisfies `(1 + B)^* (1 + B) = (1 - B)^* (1 - B)` identically, and block-diagonal Sinkhorn balance locks the column-RMS^2 ratio at `(m_1 n_2) / (m_2 n_1)` (6x on `(3, 1) + (1, 2)`).

**Matrix-Fisher `SO(3)` quadrature chirality breach and `x = u^2` restoration.** Unit quaternions obey `R_11 + R_22 - R_33 = 1 - 4 q_3^2 <= 1`, confining `conv(SO(3))` below `1` while improper reflections `diag(1, 1, -1)` reach `3`. Two all-degree formal-power-series Bessel antiderivatives yield exact `g_1(c) = 1/3 - I_1(2c) / (3 c (I_0(2c) + I_1(2c))) < 1/3` and `3 g_1(c) in (1 - 1/(2c), 1)`.

For all `c >= 5000`, the 512-point uniform trapezoid exceeds `1` (`> 1.15` at `c = 5000`, `> 2.58` at `c = 5000000`), leaving `conv(SO(3))` toward `O^-(3)`. Under `x = u^2`, the asymptotic facet equals `1 - (2M + 2)/(M(2M - 1)) < 1` for all `M >= 2`, keeping 64-point quadrature (`M = 63`) below `994/1000` for every `c >= 40000` (`7747/7875 < 984/1000` asymptotically).

**Exact `E4M3FN`, `MXFP4`, and `NVFP4` lattice arithmetic.** `E4M3FN` represents powers of 2 if and only if `-9 <= k <= 8` (17-octave span), and octave-18 halving preserves 6 of 8 `E2M1` grid points (`{1/2, 3/2}` round). Because `7` never divides `2^r`, `(4/7) * 2^d` is impossible in `E4M3FN` for every octave.

Worst-case block-max relative error is `1/5` on `MXFP4` (`x = 5`) versus `1/17` on `NVFP4` (`x = 17/16`), an exact `17/5` ratio. A 512-bin log2 histogram on `[-40, 40]` has bin-center overshoot `2^(5/64) in (1055/1000, 1056/1000)`.

**Flow-matching M-estimator bias, finite-difference JVP corners, and transition variance.** Unweighted `L2` loss minimizes uniquely at the conditional mean. Clamped RMS normalization (`p = 1/2`) collapses onto the majority mode with bias `1/3` on `(3/5, 2/5)` at `c = 1/10`.

Lorentzian `p = 1` weighting gives `F(p_1) = -p_1 p_2 (p_1 - p_2)` (`-6/125` at `p_1 = 3/5`) with five sign changes certifying bistable minima within `10^{-3}` of both modes.

Finite-difference JVP degrades on the `t - r <= eps` strip by `151x` on `t^3` at `t = 1/2, eps = 1/100` and zeroes `span` on the high-noise corner `t + eps > max_t, t - r <= eps`. Transition score `x0` weighting scales gradient variance as `1/v`, whereas `variance_matched` cancels `1/v` identically.

Continuous stochastic differential equations, floating-point hardware kernels, and training dynamics remain outside the Lean formalization; all theorems are finite algebraic or integer order statements.

## Verification

Run from this directory with Lean 4.37.1 and Python 3:

```bash
sha256sum -c SHA256SUMS.txt
lean -DwarningAsError=true -M 2048 -j 1 -R . -o NvidiaMlOperatorObstructionsCore.olean NvidiaMlOperatorObstructionsCore.lean
LEAN_PATH=. leanchecker --fresh NvidiaMlOperatorObstructionsCore
LEAN_PATH=. lean -DwarningAsError=true check_axioms.lean
python3 -I -B verify_nvidia_ml_operator_obstructions.py
python3 -I -O -B verify_nvidia_ml_operator_obstructions.py
python3 -I -B -W error verify_nvidia_ml_operator_obstructions.py
```
