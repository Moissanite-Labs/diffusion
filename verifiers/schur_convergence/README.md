# Schur Convergence Verification

This directory holds exact-rational checks for diffusion scan convergence. It runs offline with the Python standard library and a pinned schedule table, plus two diagnostics for operator transfers and a cached CPU model audit.

Run `bash replay.sh` from this directory. It checks four isolated Python modes for byte-identical stdout and empty stderr, verifies 11/11 semantic faults and 3/3 guard mutants, and reports zero bare asserts.

## Exact results that survive

- Correlated two-step Gaussian elimination (`D4`): sequential Woodbury-Schur downdates, a direct target-precision oracle, and a rotated basis all give `32761/20736`. Reversing the observation order changes the first factor from `97/72` to `169/144` and keeps the endpoint. Freezing the marginal pivots overshoots by `+25/20736`, which is the correlation double-counting error.

- Schedule posterior: `136/136` DDPM/DDIM Schur rows match stored precision and posterior variance, with 4 point masses and 132 positive variances.

- Sharp diagonal PSD repair (`H:F3`): the off-diagonal witness `w=(1,-1)` certifies `||E||_inf >= 1/2`, and `E=I/2` attains equality. Coordinate witnesses see zero and stall.

- Dependent sites (`D7`): the checkerboard pairing gives `1` on the joint law and `0` on the product of its marginals, so total variation is exactly `1/2` and maximum entry error is `1/4`.

## Results that fail

Exact deep-layer key and value cache reuse on `open-dcoder-0.5B` is falsified. Two edited tokens perturb all `71/71` unchanged rows from layer 1 onward. At layer 12 the key change has rank 71, retains `85.1%` of its energy in rank 8 for keys and `81.9%` for values, and the value change is `3.25x` the key change.

Patching 35 unchanged rows at layer 12 changes 1 of 63 top predictions under both a fixed selection and a shuffled selection. Layer 0 before attention has `0.0` drift because Q, K and V are pointwise on unchanged IDs and positions.

SNR-only late-step routing is falsified. On a unit variance mode, cumulative determinant gain `1 + 1/lambda` rises from `169/144` to `25/9`, while the marginal gain of one extra unit-noise read `1 + sigma^2` falls from `313/169` to `34/25`. Equal cost gives opposite early and late preference. The roofline envelope is conditional and identifies no sparse versus dense crossover.

## Next steps in this repository

1. In `dllm/run_open_dcoder.py`, cache only Layer-0 pre-attention Q, K and V for unchanged IDs and positions, apply rotation at the current position, recompute attention and all downstream layers, and require `0.0` logit drift against the fresh path.

2. Replace the positional `gap=8..1` loop in `pact_sites()` with sequential rank-1 Woodbury-Schur downdates on the `65x65` open-slot hidden-state Gram matrix. After choosing site `k`, downdate `C <- C - (C e_k)(C e_k)^T / (beta + C_{kk})` and weight remaining scores by residual conditional variance.

   This removes the `+25/20736` stale double-count and suppresses coupled-site commit collisions. The `65x65` CPU selector runs in under 20 us.

3. Add the `2x2` off-diagonal witness `w=(1,-1)` to the `H:F3` tightening loop in `verifiers/verify_hone_verge_diffusion_loops.py` to clear the coordinate stall in one step.

## Files

`verify_schur_convergence.py` is the standard-library exact-Q oracle. `replay.sh` runs the four modes and fault checks. `mutate_guards.py` checks the three guard mutants. `check_transfers.py` cross-executes this repository's operator verifiers and checks the bundled cache log.

`roofline.py` computes the exact conditional FP16 traffic and compute envelope. `audit_open_dcoder.py` reproduces the layer-by-layer cache audit when passed `--model-dir` containing the quantized checkpoint and tokenizer. `evidence/schedules.jsonl` is the pinned schedule table, and `evidence/cache_audit.txt` is the audited two-scan cache log.
