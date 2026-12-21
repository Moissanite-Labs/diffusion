#!/usr/bin/env python3
"""Standalone unit tests for the packed W4A32/W8A32 CPU kernel.

Builds kernel.so from kernel.cpp (native AVX-512 or portable OpenMP),
loads it via ctypes, and verifies the packed matrix product against a
float32 reference across 104 shape combinations plus NaN/Inf propagation
and the 128-point FWHT. No model weights are required.

Usage:
    bash build_kernel.sh            # native AVX-512 build
    python3 kernel_test.py          # run tests against ./kernel.so
    PORTABLE=1 bash build_kernel.sh # portable OpenMP build
    python3 kernel_test.py          # run tests against ./kernel.so
"""
import ast
import ctypes
import json
import math
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_no_bare_asserts():
    for f in sorted(ROOT.rglob("*.py")):
        tree = ast.parse(f.read_bytes())
        for node in ast.walk(tree):
            require(not isinstance(node, ast.Assert), f"bare assert in {f}")


def tile(tensor):
    """Interleave 16 adjacent outputs for each input byte or group scale."""
    return tensor.view(len(tensor) // 16, 16, -1).transpose(1, 2).contiguous()


def unpack(codes, scales):
    """Expand packed codes and scales to a float32 weight matrix."""
    if codes.dtype == torch.uint8:
        pairs = torch.stack((codes & 15, codes >> 4), -1)
        codes = (pairs.flatten(1).to(torch.int8) << 4) >> 4
    groups = codes.reshape(*scales.shape, -1).float()
    return (groups * scales.float()[..., None]).reshape_as(codes)


def half_to_float32_tensor(scales_half):
    """Convert a float16 scale tensor to raw uint16 bytes for the C API."""
    return scales_half.contiguous().view(torch.uint16)


def build_kernel(portable=False):
    import os
    env = dict(os.environ)
    if portable:
        env["PORTABLE"] = "1"
    # g++ writes temp files to TMPDIR; /tmp may be quota-limited.
    if "TMPDIR" not in env:
        fallback = Path.home() / ".cache" / "tmp"
        fallback.mkdir(parents=True, exist_ok=True)
        env["TMPDIR"] = str(fallback)
    result = subprocess.run(
        ["bash", str(ROOT / "build_kernel.sh")],
        cwd=ROOT, capture_output=True, text=True, env=env,
    )
    require(result.returncode == 0, f"build failed: {result.stderr}")
    require((ROOT / "kernel.so").exists(), "kernel.so not produced")


def load_kernel():
    lib = ctypes.CDLL(str(ROOT / "kernel.so"))
    lib.packed.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4
    lib.packed.restype = None
    lib.fwht.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.fwht.restype = None
    return lib


def run_packed(lib, x, codes_tiled, scales_tiled_u16, n, k, bits):
    m = len(x)
    a = x.contiguous()
    y = torch.empty(m, n, dtype=torch.float32)
    lib.packed(
        a.data_ptr(), codes_tiled.data_ptr(), scales_tiled_u16.data_ptr(),
        y.data_ptr(), m, n, k, bits,
    )
    return y


def test_matrix_products(lib):
    """104 comparisons: 2 bit-widths x 4 N values x 13 M values."""
    torch.manual_seed(215)
    comparisons = 0
    for bits in (4, 8):
        group = 32 if bits == 4 else 128
        stride = 8 // bits
        for n in (16, 32, 48, 128):
            k = 256
            if bits == 4:
                codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
            else:
                codes = torch.randint(-128, 128, (n, k), dtype=torch.int8)
            scales = torch.rand(n, k // group, dtype=torch.float32).half()
            scales[0, 0] = 2 ** -24  # subnormal half, exercises the portable decoder
            ref_weight = unpack(codes, scales)
            codes_tiled = tile(codes)
            scales_tiled = tile(scales)
            scales_u16 = half_to_float32_tensor(scales_tiled)
            for m in (1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 64, 65, 86):
                x = torch.randn(m, k)
                actual = run_packed(lib, x, codes_tiled, scales_u16, n, k, bits)
                expected = x @ ref_weight.T
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=0.002)
                comparisons += 1
            # NaN and Inf propagation through the packed path.
            x = torch.randn(3, k)
            x[0, 0] = float("nan")
            out = run_packed(lib, x, codes_tiled, scales_u16, n, k, bits)
            require(torch.isnan(out[0]).all(), f"NaN not propagated bits={bits} n={n}")
            x[0, 0] = float("inf")
            out = run_packed(lib, x, codes_tiled, scales_u16, n, k, bits)
            require((~torch.isfinite(out[0])).all(), f"Inf not propagated bits={bits} n={n}")
    return comparisons


def test_fwht(lib):
    """Verify the 128-point FWHT against a direct Sylvester Hadamard matrix."""
    gen = torch.Generator().manual_seed(236)
    x = torch.randn(47, 128, generator=gen)
    mat = torch.ones(1, 1)
    for _ in range(7):
        mat = torch.kron(mat, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    expected = (x @ mat.T) / math.sqrt(128)
    buf = x.contiguous().clone()
    lib.fwht(buf.data_ptr(), buf.numel() // 128)
    torch.testing.assert_close(buf, expected, rtol=1e-5, atol=1e-6)


def main():
    check_no_bare_asserts()
    portable = "--portable" in sys.argv
    build_kernel(portable=portable)
    lib = load_kernel()
    torch.set_num_threads(4)
    comparisons = test_matrix_products(lib)
    test_fwht(lib)
    mode = "portable" if portable else "native"
    print(json.dumps({
        "mode": mode,
        "comparisons": comparisons,
        "fwht": "pass",
        "nan_inf": "pass",
        "bare_asserts": 0,
        "status": "PASS",
    }))


if __name__ == "__main__":
    main()
