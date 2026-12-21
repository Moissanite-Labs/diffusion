# Stage-1 C++20 results

The original measured audit passed 100/100 gates and detected all 33 distinct mutants independently in C++20 and eager scalar Python (66/66 engine-specific detections). The fixtures are manufactured anchored constraints and continuous fields.

## Timing

Intel Core i9-11900H, eight physical cores, AVX-512F, GCC 16.2.1 and CPython 3.14.8. Each language executes the same observable work. The protocol uses three warmups, calibrated repetitions and eleven paired samples, alternating language order. Shared-host background activity was present.

| Batch | Python median ms | C++20 8 threads ms | C++20 1 thread ms | Parallel speedup | Serial speedup |
|---|---:|---:|---:|---:|---:|
| A, 96 coupled constraint cases | 369.143 | 0.546 | 2.042 | 676.12x | 180.77x |
| B1, 4096 transient growth paths | 47.882 | 0.0632 | 0.404 | 757.31x | 118.64x |
| B2, 64 continuous field cases | 1543.975 | 3.451 | 16.387 | 447.45x | 94.22x |

A fresh reproduction on the same CPU during repository preparation passed 100/100 gates and 66/66 engine-specific mutant checks. Parallel speedups were 709.35x, 779.61x and 481.24x respectively. Serial speedups were 180.36x, 121.84x and 83.87x. All three trace pairs remained byte-identical.

## Science and parity

| Metric | Result |
|---|---:|
| Valid discrete Full cases | 96/96 |
| Complete tick | 8/24 |
| Final violated rows | 0 |
| Dense proposal calls | 344,064 |
| Sparse proposal calls | 35,840 |
| Proposal savings | 89.58% |
| Maximum flips per site | 3 |
| Last eight ticks, flips | 0 |
| B1 peak norm, vanilla / Full | 2.002364 / 1 |
| B1 final Full energy | 0.061520232 |
| B1 Full positive energy increases | 0 |
| B2 Full cases passing | 64/64 |
| B2 worst relative squared error | 0.0027686763 |
| B2 low-band energy retention | 0.9403122 |
| B2 high-band energy / Laplacian | 0.00009452338 |
| B2 maximum DC after projection | 0 |

The rotated skip mask has the same proposal count but fails to complete. The blind verifier falsely releases labels, while stale-tag and infeasibility controls withhold release. The continuous field fixtures preserve the required potential or vortical direction. Removing the relevant filters and the DC interlock triggers their measured guard failures.

| Suite | Scalars compared | Discrete mismatches | Max absolute continuous difference |
|---|---:|---:|---:|
| A | 26,592,224 | 0 | 0 |
| B1 | 605 | 0 | 0 |
| B2 | 84,460,800 | 0 | 0 |

All three trace sidecars were byte-identical between language implementations. Three scientific runs per engine reproduced the same traces. The auditor checks finite scalars, case manifests, per-site decisions, witnesses, rank monotonicity and sparse/dense parity, with 1e-12 absolute tolerance on floating-point boundaries.

## Working set

| Suite | Hot bytes | Inclusive trace bytes and hot state | Hot L1 capacity fit | Inclusive L2 capacity fit |
|---|---:|---:|---|---|
| A | 13,960 | 269,320 | Yes | Yes |
| B1 | 32 | 952 | Yes | Yes |
| B2 | 22,104 | 725,848 | Yes | Yes |

The C++ scan uses fixed-size arrays, stack storage and independent mode updates. B2 uses separate multiply and add operations on AVX-512 lanes. L1d capacity is 48 KiB per core, L2 is 1.25 MiB per core, and cache lines are 64 bytes. Capacity fits are estimates. Cache hit and miss counters were not collected.

| Threads | Measured streaming copy GB/s | Register arithmetic GFLOP/s |
|---:|---:|---:|
| 1 | 28.380 | 9.349 |
| 8 | 14.600 | 61.135 |

The arithmetic and copy rates are empirical CPU reference measurements. The Silicon Mirror's 128x marginal energy ratio belongs to the theoretical tier-cost fixture. The Stage-1 measurements report bytes, work and elapsed time on the CPU.

## Reproduction

From this directory, run

```sh
make test
```

The harness compiles with C++20, O3, native architecture, OpenMP, disabled floating-point contraction and all requested warning flags. It runs paired measurements, three scientific traces per engine, seals the audit and independently recomputes the gates. The full audit requires GCC 16.2.1 as specified in the measurement contract and checks a minimum 20x speedup per suite.

The generated trace and timing artifacts are local. Use `make clean` to remove them.
