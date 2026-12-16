# GPU baseline

[The PyTorch benchmark](../../qant_sorting/gpu_baseline.py) uses the first 32
lists from `b8_n256_distinct` in the [seed-20261231 corpus](../../data/inputs.npz).
Each list contains all 256 possible 8-bit values once, stored as int64.
Repeating those lists gives batches of 32, 256 and 2,048. The same 32 lists
are reused across algorithms and batch sizes.

## Setup and checks

Use a Python 3.12 environment with the repository requirements, a CUDA build
of PyTorch that works with the host's NVIDIA driver, and the NVML Python bindings.
Run these commands from the repository root after installing PyTorch.

```bash
python -m pip install nvidia-ml-py
python -m qant_sorting.gpu_baseline --self-test
```

The self-test exercises stable ordering, preservation of inputs and numerical
integration on the CPU. A physical measurement also needs CUDA, NVML power
readings and an available GeForce RTX 4070. Reserve the device for the session
because other workloads contribute to board power.

## Measurement

```bash
python -m qant_sorting.gpu_baseline
```

The benchmark verifies the device identity and validates sorted values and
record IDs against NumPy. It calibrates a repetition count per algorithm and
batch size for a target window of 30 seconds. Each configuration has four
timed runs. Add `--include-torch` to include stable `torch.sort`.

A run writes to `results/gpu/reproduced/`. To keep more than one
session, pass a fresh directory with `--output-dir`.

| File | Contents |
|---|---|
| `gpu_metadata.json` | Device, software, corpus and source hashes, settings, calibration, controls and completion flag |
| `gpu_telemetry.csv` | Timestamped NVML power, GPU utilization, temperature and SM clock readings by phase |
| `gpu_runs.csv` | Timed runs, gross energy, idle corrections and sampling diagnostics |
| `gpu_summary.csv` | Aggregate timings and energy per list for each algorithm and batch size |

Energy is the integral of device power over the synchronized measurement
window. The benchmark reports gross energy per list and two estimates using
the idle power recorded before and after the runs. Inspect the completion
flag, polling gaps and idle drift before using a session. The polling interval
describes the software sampling schedule. The device may average its readings
over a different interval.

No physical GPU measurement is included in this revision. Tests with simulated
telemetry are excluded from the measurement files.
