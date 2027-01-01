# Diffusion Thermal Bridge

This package contains a standalone Lean 4.37.1 proof module and an exact Python verifier linking discrete diffusion denoising steps to reversible Markov thermodynamics and Helmholtz-Hodge decomposition. Both files depend only on the standard libraries of Lean and Python, with no external packages or floating-point arithmetic.

## Contents

- `DiffusionThermalBridge.lean`: 97 theorems in pure `Init` Lean 4.37.1, with zero `sorry`, zero `admit`, zero custom axioms, and zero `native_decide`.

- Proves exact rational arithmetic over integer pairs and links Tweedie shrinkage, Tikhonov resolvents, Woodbury rank-1 updates, reversible Dirichlet dissipation, Schnakenberg cycle affinities, and Jarzynski work balance.

- Proves discrete Helmholtz-Hodge orthogonality, curvature step stability (`0 < eta * L < 2`), variance-preserving live-versus-frozen diagonal shifts, and the `3 x 3` Hadamard determinant gap.

- `verify_diffusion_thermal.py`: standalone Python standard library script with zero bare `assert` statements, checking all 97 Lean theorem declarations and 140,343 exact arithmetic checks.

- `SHA256SUMS.txt`: SHA-256 checksums for the verified files in this directory.

## Verification

Compile and check the Lean module with Lean 4.37.1 (`-DwarningAsError=true`) and `leanchecker --fresh`:

```bash
lean -DwarningAsError=true -R . -o DiffusionThermalBridge.olean DiffusionThermalBridge.lean
LEAN_PATH=. leanchecker --fresh DiffusionThermalBridge
```

Run the Python verifier across all three isolated modes and confirm identical stdout with empty stderr:

```bash
python3 -I -B verify_diffusion_thermal.py
python3 -I -O -B verify_diffusion_thermal.py
python3 -I -B -W error verify_diffusion_thermal.py
```
