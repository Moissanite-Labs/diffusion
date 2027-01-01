# Algebraic and order invariants for diffusion schedules and commit gates

This package holds a standalone Lean 4.37.1 module with zero external imports (`DiffusionScheduleInvariants.lean`, 79 theorem declarations) and an independent Python rational spot-check script (`verify_diffusion_schedule_invariants.py`).

It proves algebraic equalities over arbitrary commutative rings and order inequalities over integers and cleared rationals across four operator families.

## Scope and proven results

**Rectified four-phase rotations and split-stream gated-delta defect.** Summing a two-dimensional vector across `{I, J, -I, -J}` gives zero before rectification and `(|k_1| + |k_2|, |k_1| + |k_2|)` after `ReLU`.

In a two-frame gated-delta scan that rotates numerator keys and queries while keeping the denominator stream unrotated, constant unit values leave the defect `num_1 - den_1 = b_0 <q_1 - b_1 <q_1, k_1> k_1, dR k_0 - k_0>`. On non-negative inputs this ratio escapes below `-1` as `1 + 1/N - N` for `N >= 3` (`-89/10` at `N = 10`) and equals `-1/2` on `(3/5, 4/5) > 0`.

**Pushforward collision-purity jump and margin-latch reversal.** Grouping vocabulary weights into coarse fibers raises collision purity `C_2` by `sum_c (q_c^2 - sum_{v in F_c} p_v^2) >= 0`.

On `(23/50, 23/50, 4/50)`, surface confidence stays below `3/5` with zero margin and `27/50` Bayes error, yet merging the first two tokens raises coarse confidence to `46/50` and margin to `42/50`, crossing the instant commit gate. Comparing `(23, 23, 4)/50` with `(39, 1, 10)/50` flips coarse vs surface rankings on `C_2`, margin, and error. Tail mass `D*(K)` below a candidate ensures no dropped token beats it.

**Schedule variance defect, quintic `M3` sign flip, and group quantization bounds.** Rational circle points `((v^2 - u^2)^2 + (2uv)^2 = (v^2 + u^2)^2)` obey `(tau a_1^2 + s_1^2)(tau a_2^2 + s_2^2) - (tau a_1 a_2 + s_1 s_2)^2 = tau (a_1 s_2 - s_1 a_2)^2`, strictly positive on every non-degenerate step and restored to zero by the Schur bridge variance.

For `s(t) = 10t^3 - 15t^4 + 6t^5`, `1 - s(t) = (1 - t)^3 (1 + 3t + 6t^2)` forces the pre-terminal uniform-`t` explicit Euler multiplier `(-20N^2 + 45N - 24)/(10N^2 - 15N + 6)` below `-1` for all `N >= 3` (`-472/263` at `N = 8`, approaching `-2`), while matched-progress `Delta_s` steps stay in `(0, 1)`.

For block Walsh transforms of width `g = m^2`, factored group-scale energy spans `[1/g, g]` (`0` identity MSE versus `11285/196` rotated MSE and `180659/3136` weighted Gram error on a 16-channel `INT4` witness), closing Open Boundaries 1 and 3 in `dllm/docs/BEDROCK_IDENTITIES.md`.

**Negative log-score Schur weighting and `3x3` positive-semidefinite Hadamard bound.** Multiplying negative log-probabilities `s < 0` by `0 < gamma < 1` moves `s * gamma` toward zero and ranks redundant twins ahead of independent slots, while reciprocal scaling `s / gamma` penalizes coupled twins (`det = 100` vs `19`; greedy vs global two-slot determinant `132/5 < 3481/100` on a positive-definite star matrix).

Over any commutative ring, `g_00 (g_00 g_11 g_22 - det G)` expands as a four-term sum of squares, giving `det G <= g_00 g_11 g_22` whenever `g_00 > 0` and the two leading `2x2` minors containing `g_00` are non-negative, with diagonal equality iff strict `2x2` positivity holds.

Probability laws, continuous stochastic differential equations, and floating-point hardware kernels remain outside the Lean formalization; all theorems are finite algebraic or integer order statements.

## Verification

Run from this directory with Lean 4.37.1 and Python 3:

```bash
sha256sum -c SHA256SUMS.txt
lean -DwarningAsError=true -R . -o DiffusionScheduleInvariants.olean DiffusionScheduleInvariants.lean
LEAN_PATH=. leanchecker --fresh DiffusionScheduleInvariants
python3 -I -B verify_diffusion_schedule_invariants.py
python3 -I -O -B verify_diffusion_schedule_invariants.py
python3 -I -B -W error verify_diffusion_schedule_invariants.py
```
