# Masked-Diffusion LLM Runtime

This directory contains a CPU inference runtime for a 0.5B masked-diffusion code language model, a packed INT4/INT8 C++20 GEMM kernel with AVX-512 and portable OpenMP paths, a standalone unit test suite, and the benchmark receipt for the quantized release.

The live model is published at [ahrazzle/open-dcoder-0.5B-pact-q4-mlabs](https://huggingface.co/ahrazzle/open-dcoder-0.5B-pact-q4-mlabs) (commit `11b3a65870ef834c873fca06fa409ffe4d885215`) and is part of the public collection [Diffusion Models](https://huggingface.co/collections/ahrazzle/diffusion-models-6b28ca47b00bd45ef8a7a49f). No model weights are stored in this repository. Download them from the Hub release.

## Contents

| File | Purpose |
|---|---|
| `kernel.cpp` | C++20 packed W4A32/W8A32 GEMM. AVX-512 FP32 FMA path with M-tiled row blocking, plus a portable OpenMP fallback. Includes a 128-point FWHT for Hadamard-rotated inputs. |
| `build_kernel.sh` | Builds `kernel.so`. Set `PORTABLE=1` for the portable OpenMP path. |
| `run_open_dcoder.py` | Python inference runtime. Supports PACT, DSSC and stock samplers, packed or expanded weight backends. |
| `kernel_test.py` | Standalone unit tests. 104 matrix-product comparisons across 2 bit-widths, 4 output sizes and 13 row counts, plus NaN/Inf propagation and FWHT correctness. No model weights required. |
| `BENCHMARK_RECEIPT.json` | Structured receipt covering tomography, matched quantization arms, pass@1 task results, CPU benchmarks and verification metadata. |
| `docs/NEGATIVE_RESULTS.md` | Falsified and partial results documented with equal rigor. |
| `docs/BEDROCK_IDENTITIES.md` | Nine exact algebraic identities and open boundaries for Paper 3 v2. |

## Quickstart

Build the kernel and run the unit tests.

```sh
bash build_kernel.sh
python3 kernel_test.py
```

Build the portable OpenMP path and run the same tests.

```sh
PORTABLE=1 bash build_kernel.sh
python3 kernel_test.py --portable
```

Run inference (requires model weights and tokenizer files from the Hub release).

```sh
python3 run_open_dcoder.py --prompt "def is_prime(n):" --sampler pact
```

## Key Results

| Metric | Value |
|---|---|
| Compression vs BF16 file | 3.044x (414,046,648 B vs 1,260,367,448 B) |
| KL at 50% masking (PCWSC-VB vs RandProt-Q4) | 104.78x lower |
| KL at 80% masking (PCWSC-VB vs RandProt-Q4) | 5.18x lower |
| Packed vs FP32 forward latency (i9-11900H, 4 threads) | 1.33x faster |
| Packed vs BF16 forward latency | 3.21x faster |
| Peak RSS reduction vs FP32 | 62.65% |
| Packed vs expanded KL | 2.73e-11 nats |
| Top-1 agreement (packed vs expanded) | 64/64 |
| PACT pass@1 (10 code tasks) | 3/10 vs 1/10 stock |
| PACT speedup vs stock-64 | 2.34x (FP32), 2.50x (packed, descriptive) |

## Dependencies

- Python 3.12+ with `torch`, `safetensors`, `tokenizers`
- GCC 16+ with C++20 and OpenMP
- x86-64 with AVX-512 for the native path (portable path works on any architecture)

## License

MIT. The upstream model (`fredzzp/open-dcoder-0.5B`) is Apache-2.0. See the Hub release for the upstream license notice.
