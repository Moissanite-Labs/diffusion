# Finite arithmetic identities for diffusion-motivated models

This package contains a standalone Lean 4.37.1 module and a separate finite arithmetic spot-check script. It is a collection of independent identities motivated by diffusion and reversible Markov models, not a formalized bridge between physical theories.

## Mathematical scope

- Rational arithmetic on integer pairs; the scalar Tweedie, Tikhonov and Woodbury forms agree for the stated positive inputs. Reading the shrinkage as a conditional mean requires a Gaussian prior and additive Gaussian noise, neither of which is defined here. The matrix results are a diagonal-plus-rank-one 2×2 determinant expansion and the adjugate identity, not a matrix inverse update theorem.
- Two-state Dirichlet form nonnegativity, its negative sign and zero case; no logarithmic entropy or time evolution is defined. Detailed balance entails equal forward/reverse products around a three-state cycle with nonzero weights, and a two-step path reversibility product identity. These are not affinity or work/free-energy fluctuation results.
- Unweighted triangle and square gradients are orthogonal to constant circulation, with Pythagorean energy identities. Arbitrary flow decomposition, uniqueness and weighted graph versions are outside the formalization.
- The deterministic scalar map x ↦ (1-p/q)x has the stated contraction/stability inequalities for 0<p/q<2. The monotone regime is 0<p/q≤1. No sampler, denoiser, noise law or stochastic convergence theorem is defined.
- The VP-associated section consists of integer polynomial identities (including unit-constant rearrangements). Nonnegative 1-a² for integer a only allows -1, 0 or 1; a nondegenerate rational VP schedule is not formalized. The numeric loops include negative values of 1-a² as algebraic tests, not variances. The rotation/reflection statements carry their own explicit denominator. The 3×3 result is a determinant gap identity, not a PSD inequality.

The module contains 97 theorem declarations including elementary algebraic helpers; the declaration count is not a count of independently substantive results. The prior exact-head independent reviewer compiled the module on Lean 4.37.1 and checked the theorem axioms; only subsets of propext, Classical.choice and Quot.sound occurred. This revision renames declarations, updates their references and clarifies comments without changing mathematical statements. Fresh Lean replay remains required for this head.

## Verification

The Python script checks the exact SHA-256 of the reviewed Lean source, its declaration name roster, import surface and selected arithmetic instances independently transcribed into Python. It does not execute Lean or prove correspondence of each loop with a Lean theorem. The source pin detects substitutions, but does not prove correctness; Lean is the proof check.

The script prints the actual number of require calls (143,344, including source/roster/import checks), a separate manually tallied case total (140,343), the source digest and a digest of the summary lines. The latter is not a file digest. The manifest covers all four payload files.

Run from this directory using the pinned toolchain:

```bash
sha256sum -c SHA256SUMS.txt
lean -DwarningAsError=true -R . -o DiffusionThermalBridge.olean DiffusionThermalBridge.lean
LEAN_PATH=. leanchecker --fresh DiffusionThermalBridge
python3 -I -B verify_diffusion_thermal.py
python3 -I -O -B verify_diffusion_thermal.py
python3 -I -B -W error verify_diffusion_thermal.py
```
