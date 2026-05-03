"""
One-time setup: verify environment, generate deterministic test data,
smoke-test the kernel, and benchmark the PyTorch baseline so future
runs have a cached comparison point.

Usage:
    python prepare.py
"""

from __future__ import annotations

import json
import os
import sys

import torch

import kernel as kernel_mod
from reference import flash_attention_ref

# ---------------------------------------------------------------------------
# Constants -- keep in sync with bench.py
# ---------------------------------------------------------------------------

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autokernel-mini")
TEST_DATA_DIR = os.path.join(CACHE_DIR, "test_data")
BASELINES_PATH = os.path.join(CACHE_DIR, "baselines.json")

# (label, dict) -- subset of bench.py FA_SIZES, just the ones we actually
# pre-generate test data for. Keep small for fast prepare.
PREP_SIZES = [
    ("tiny",   {"batch": 1, "heads": 4,  "seq_len": 64,   "head_dim": 64}),
    ("small",  {"batch": 2, "heads": 8,  "seq_len": 256,  "head_dim": 64}),
    ("medium", {"batch": 2, "heads": 16, "seq_len": 512,  "head_dim": 64}),
    ("large",  {"batch": 2, "heads": 32, "seq_len": 1024, "head_dim": 64}),
]

TEST_DTYPES = [torch.float16, torch.bfloat16]

_WARMUP_ITERS = 25
_BENCH_ITERS = 100
_SEED = 42


def _dtype_tag(dtype: torch.dtype) -> str:
    return {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}[dtype]


def _flash_attention_flops(s: dict) -> int:
    """4 * B * H * S^2 * D for QK^T + softmax + attn@V."""
    return 4 * s["batch"] * s["heads"] * (s["seq_len"] ** 2) * s["head_dim"]


def _benchmark_fn(fn, *args, warmup: int = _WARMUP_ITERS, iters: int = _BENCH_ITERS) -> float:
    """Median latency in microseconds via CUDA events."""
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    torch.cuda.synchronize()
    for i in range(iters):
        starts[i].record()
        fn(*args)
        ends[i].record()
    torch.cuda.synchronize()

    times_ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return times_ms[len(times_ms) // 2] * 1000.0  # us


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def verify_environment() -> None:
    print("=== AutoKernel-mini Setup ===\n")
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available.")
        sys.exit(1)

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}")
    print(f"  Memory: {props.total_memory / (1024 ** 3):.1f} GB")
    print(f"  SM Count: {props.multi_processor_count}")
    print(f"  Compute Capability: {props.major}.{props.minor}")
    print(f"  CUDA: {torch.version.cuda or 'unknown'}")

    print(f"PyTorch: {torch.__version__}")
    try:
        import triton
        print(f"Triton: {triton.__version__}")
    except ImportError:
        print("ERROR: Triton not installed.")
        sys.exit(1)
    print()


def generate_test_data() -> None:
    os.makedirs(TEST_DATA_DIR, exist_ok=True)
    print("Generating test data...")

    gen = torch.Generator(device="cpu")

    for size_name, dims in PREP_SIZES:
        B, H, S, D = dims["batch"], dims["heads"], dims["seq_len"], dims["head_dim"]
        for dtype in TEST_DTYPES:
            tag = _dtype_tag(dtype)
            label = f"  flash_attention/{size_name}/{tag}"

            save_dir = os.path.join(TEST_DATA_DIR, "flash_attention", size_name)
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"{tag}.pt")

            if os.path.exists(save_path):
                print(f"{label} ... cached")
                continue

            gen.manual_seed(_SEED)
            Q = torch.randn(B, H, S, D, generator=gen, dtype=dtype)
            K = torch.randn(B, H, S, D, generator=gen, dtype=dtype)
            V = torch.randn(B, H, S, D, generator=gen, dtype=dtype)
            torch.save({"Q": Q, "K": K, "V": V}, save_path)
            print(f"{label} ... ok")
    print()


def smoke_test() -> None:
    print("Smoke test...")
    if getattr(kernel_mod, "KERNEL_TYPE", None) != "flash_attention":
        print(f"  ERROR: kernel.py KERNEL_TYPE is {getattr(kernel_mod, 'KERNEL_TYPE', None)!r}, expected 'flash_attention'")
        sys.exit(1)
    print("  Import kernel.py: ok")

    dtype = torch.float16
    dims = dict(PREP_SIZES)["tiny"]
    B, H, S, D = dims["batch"], dims["heads"], dims["seq_len"], dims["head_dim"]

    gen = torch.Generator(device="cpu")
    gen.manual_seed(_SEED)
    Q = torch.randn(B, H, S, D, generator=gen, dtype=dtype).cuda()
    K = torch.randn(B, H, S, D, generator=gen, dtype=dtype).cuda()
    V = torch.randn(B, H, S, D, generator=gen, dtype=dtype).cuda()

    try:
        out = kernel_mod.kernel_fn(Q, K, V)
        torch.cuda.synchronize()
        print("  Run kernel (tiny, fp16): ok")
    except Exception as e:
        print(f"  Run kernel (tiny, fp16): FAIL ({type(e).__name__}: {e})")
        sys.exit(1)

    expected = flash_attention_ref(Q, K, V)
    torch.cuda.synchronize()

    atol, rtol = 1e-2, 1e-2
    if torch.allclose(out, expected, atol=atol, rtol=rtol):
        print("  Correctness check: PASS")
    else:
        max_diff = (out - expected).abs().max().item()
        print(f"  Correctness check: FAIL (max_diff={max_diff:.6f}, atol={atol}, rtol={rtol})")
    print()


def benchmark_baselines() -> dict:
    print("Benchmarking PyTorch baselines...")
    results = {}
    for size_name, dims in PREP_SIZES:
        for dtype in TEST_DTYPES:
            tag = _dtype_tag(dtype)
            save_path = os.path.join(TEST_DATA_DIR, "flash_attention", size_name, f"{tag}.pt")

            if os.path.exists(save_path):
                data = torch.load(save_path, weights_only=True)
                Q = data["Q"].cuda()
                K = data["K"].cuda()
                V = data["V"].cuda()
            else:
                B, H, S, D = dims["batch"], dims["heads"], dims["seq_len"], dims["head_dim"]
                gen = torch.Generator(device="cpu")
                gen.manual_seed(_SEED)
                Q = torch.randn(B, H, S, D, generator=gen, dtype=dtype).cuda()
                K = torch.randn(B, H, S, D, generator=gen, dtype=dtype).cuda()
                V = torch.randn(B, H, S, D, generator=gen, dtype=dtype).cuda()

            flops = _flash_attention_flops(dims)
            latency_us = _benchmark_fn(flash_attention_ref, Q, K, V)
            tflops = flops / (latency_us * 1e-6) / 1e12

            key = f"flash_attention_{size_name}_{tag}"
            results[key] = {
                "kernel_type": "flash_attention",
                "size": size_name,
                "dtype": tag,
                **{k: dims[k] for k in ("batch", "heads", "seq_len", "head_dim")},
                "latency_us": round(latency_us, 2),
                "throughput_tflops": round(tflops, 3),
            }
            print(f"  {size_name} {tag}: {tflops:.1f} TFLOPS ({latency_us:.2f} us)")

            del Q, K, V
            torch.cuda.empty_cache()
    print()
    return results


def main() -> None:
    verify_environment()
    os.makedirs(CACHE_DIR, exist_ok=True)
    generate_test_data()
    smoke_test()
    baselines = benchmark_baselines()
    with open(BASELINES_PATH, "w") as f:
        json.dump(baselines, f, indent=2)
    print(f"Baselines saved to {BASELINES_PATH}\n")
    print("Ready to run experiments!")


if __name__ == "__main__":
    main()
