## Files

```
autokernel-mini/
  kernel.py        the file to optimize
  reference.py     PyTorch oracle (DO NOT MODIFY)
  prepare.py       one-time setup: env check + test data + PyTorch baselines
  bench.py         5-stage correctness + perf benchmark (DO NOT MODIFY)
  modal_app.py     Modal entrypoints: prepare, bench, status
  pyproject.toml   torch + triton + numpy
```

## Local usage

Requires NVIDIA GPU, Python 3.10+, [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run prepare.py        # one-time: generates ~/.cache/autokernel-mini/
uv run bench.py          # full benchmark
uv run bench.py --quick  # skip stages 3-5; bench only large
```

## Modal usage

```bash
# Authenticate once
modal token new

# One-time
modal run modal_app.py::prepare

# Run benchmark
modal run modal_app.py::bench
modal run modal_app.py::bench --args="--quick"

# Inspect cached artifacts
modal run modal_app.py::status
```

## The optimization loop

`kernel.py` is the only file to edit. Run `bench.py`, read the
`correctness:` and `throughput_tflops:` lines, keep the change if both
improved; revert otherwise. Repeat.
