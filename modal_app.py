"""
autokernel-mini on Modal -- single-kernel (flash_attention) GPU benchmark.

Architecture:
  - Image:  All deps pre-installed (torch, triton)
  - Volume: ~/.cache/autokernel-mini   (prepare.py output: test data + baselines)
  - Volume: /triton-cache              (Triton compilation cache)

Usage:
  # One-time: generate baselines
  modal run modal_app.py::prepare

  # Run a benchmark on kernel.py
  modal run modal_app.py::bench

  # Run with extra args, e.g.
  modal run modal_app.py::bench --args="--quick"
  modal run modal_app.py::bench --args="--sizes large"

  # Status of cached artifacts
  modal run modal_app.py::status
"""

from __future__ import annotations

import modal

app = modal.App("autokernel-mini")

# ---------------------------------------------------------------------------
# Image -- deps baked in, source code mounted
# ---------------------------------------------------------------------------

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "build-essential")
    .pip_install(
        "torch>=2.4.0",
        "triton>=3.3.0",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install("numpy>=2.2.0")
    .env({"TRITON_CACHE_DIR": "/triton-cache"})
    .add_local_dir(
        ".",
        remote_path="/root/autokernel-mini",
        copy=True,
        ignore=[
            ".git",
            ".venv",
            "__pycache__",
            "*.pyc",
            "*.log",
        ],
    )
    .workdir("/root/autokernel-mini")
)

# ---------------------------------------------------------------------------
# Volumes
# ---------------------------------------------------------------------------

cache_vol = modal.Volume.from_name("autokernel-mini-cache", create_if_missing=True)
triton_cache_vol = modal.Volume.from_name("autokernel-mini-triton-cache", create_if_missing=True)

VOLUME_MOUNTS = {
    "/root/.cache/autokernel-mini": cache_vol,
    "/triton-cache": triton_cache_vol,
}

# ---------------------------------------------------------------------------
# GPU config
# ---------------------------------------------------------------------------

GPU = "H100"


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

@app.function(image=image, gpu=GPU, volumes=VOLUME_MOUNTS, timeout=600)
def prepare():
    """Run prepare.py once to generate test data and baselines."""
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "prepare.py"], cwd="/root/autokernel-mini")
    cache_vol.commit()
    triton_cache_vol.commit()
    if result.returncode != 0:
        raise SystemExit(f"prepare.py failed with exit code {result.returncode}")
    print("\n=== Preparation complete. Cache volume populated. ===")


@app.function(image=image, gpu=GPU, volumes=VOLUME_MOUNTS, timeout=1800)
def bench(args: str = ""):
    """Run bench.py with optional extra arguments.

    Examples:
      modal run modal_app.py::bench
      modal run modal_app.py::bench --args="--quick"
      modal run modal_app.py::bench --args="--sizes large"
    """
    import shlex
    import subprocess
    import sys

    cmd = [sys.executable, "bench.py"] + (shlex.split(args) if args else [])
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd="/root/autokernel-mini")
    triton_cache_vol.commit()
    if result.returncode != 0:
        raise SystemExit(f"bench.py failed with exit code {result.returncode}")


@app.function(image=image, gpu=GPU, volumes=VOLUME_MOUNTS, timeout=600)
def probe():
    """Probe what's available."""
    import subprocess
    import sys
    subprocess.run([sys.executable, "probe.py"], cwd="/root/autokernel-mini")


@app.function(image=image, volumes=VOLUME_MOUNTS, timeout=60)
def status():
    """Quick check of what's cached."""
    import json
    import os

    cache_dir = os.path.expanduser("~/.cache/autokernel-mini")
    baselines_path = os.path.join(cache_dir, "baselines.json")
    test_data_dir = os.path.join(cache_dir, "test_data")

    print("=== autokernel-mini Modal Status ===\n")
    if os.path.exists(baselines_path):
        with open(baselines_path) as f:
            baselines = json.load(f)
        print(f"Baselines:  READY ({len(baselines)} entries)")
        for key, val in baselines.items():
            print(f"  {key}: {val.get('throughput_tflops', '?')} TFLOPS")
    else:
        print("Baselines:  NOT FOUND -- run `modal run modal_app.py::prepare`")

    print()
    if os.path.exists(test_data_dir):
        count = sum(1 for _, _, files in os.walk(test_data_dir) for _ in files)
        print(f"Test data:  READY ({count} files)")
    else:
        print("Test data:  NOT FOUND -- run `modal run modal_app.py::prepare`")

    triton_dir = "/triton-cache"
    if os.path.exists(triton_dir):
        count = sum(1 for _, _, files in os.walk(triton_dir) for _ in files)
        print(f"\nTriton cache: {count} files")
