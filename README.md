# Diffusion

Diffusion is a research library for running diffusion models as synchronous global scan cycles. It brings control theory, fluid dynamics and hardware execution into the same update rule, with standalone mathematical verifiers and native C++20 engines.

Each scan reads a frozen state, computes proposals, checks constraints and commits the next state together. Hysteresis latches limit repeated switching, priority directed acyclic graph (DAG) interlocks resolve coupled constraints, and simultaneous Karush-Kuhn-Tucker (KKT) barrier projections enforce feasible continuous updates.

Four fluid operators govern the unwanted motion in a continuous proposal.

- Reynolds-Orr bypass damping suppresses transient growth in a non-normal generator.

- Helmholtz-Hodge projection removes curl from potential transport while retaining the solenoidal component for vortical tasks.

- Honeycomb damping preserves a reference direction and attenuates transverse motion, dual to the radial annihilation of ideal root mean square normalisation (RMSNorm).

- Hyperviscosity attenuates high spatial frequencies while preserving a prescribed low-frequency signal.

The Silicon Mirror connects these operators to the memory hierarchy. Fixed arenas, frozen read buffers, explicit publication and independent verification make it possible to move the same scan semantics into bare-metal C++20.

## Evidence

Six standalone suites pass 420/420 exact-rational checks across diffusion, flow control, livelock, loop invariants, relaminarization and the Silicon Mirror. An operator-ordering audit covers 435 pairs, finding 210 non-commuting witnesses and 225 finite agreements.

The Stage-1 engine passes 100/100 gates on manufactured discrete and continuous fixtures, with zero parity difference against the scalar Python reference. On an eight-core Intel Core i9-11900H, measured native speedups range from 447x to 757x. These measurements concern equal-work fixture batches.

## Quickstart

The test harness requires Python 3.14, GNU Make and GCC 16.2.1 with C++20 and OpenMP. The complete audit measures CPU timing and writes temporary binary traces.

```sh
make test
```

Or run the same harness directly.

```sh
bash tests/run_all.sh
```

See the [scan architecture](docs/ARCHITECTURE_DSSC_LAMINAR_PLC.md), [operator reference](docs/OPERATORS_AND_OBSTRUCTIONS.md) and [Stage-1 results](cpp20/stage1_dssc/RESULTS_STAGE1.md).

### Stage 2 neural replay

Run `bash tests/run_stage2.sh` on an x86-64 CPU with AVX-512. The
native build and instrumented replay require GNU `g++` with C++20
and OpenMP support (measured with GCC 16.2.1), GNU Make, and
Python 3.14. The full replay cannot run natively on arm64 Macs.
Run `python3 -I -B tests/test_stage2_audit.py` on any host to exercise
the audit logic on synthetic data without compiling the engine.

Scientific gates are reported from the measured data, not used as
an expected pass/fail snapshot. Invalid inputs, replay discrepancies,
or broken protocol invariants still fail the audit.

## License

MIT.
