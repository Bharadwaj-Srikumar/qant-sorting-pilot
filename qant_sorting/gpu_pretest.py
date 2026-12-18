"""Measure bitonic and Rank alternatively using the NVML energy counter."""

import math
import statistics
import time
from datetime import UTC, datetime

import torch

from . import gpu_baseline as base

DEVICE = torch.device("cuda:0")
ORDER = ("bitonic", "rank")
ROUNDS = 10
MIN_S = 5
TARGET_S = 1.1 * MIN_S # Allow for variation in execution time
WARMUP_S = 5
SETTLE_S = 10
IDLE_S = 10

def read_counter(nv, handle):
    """Return the mandatory energy reading and its estimated timestamp."""
    t0 = time.perf_counter()
    try:
        mj = nv.nvmlDeviceGetTotalEnergyConsumption(handle)
    except (nv.NVMLError, AttributeError) as exc:
        raise RuntimeError(f"NVML energy counter unavailable: {exc}") from exc
    t1 = time.perf_counter()
    if mj is None or mj < 0 or mj == 2**64 - 1:
        raise RuntimeError("Invalid NVML energy counter.")
    return mj, (t0+t1)/2

def measure(nv, handle, job, *args):
    """Bracket an idle period or a sorting loop with synchronized settings."""
    torch.cuda.synchronize(DEVICE)
    c0, t0 = read_counter(nv, handle)
    # Count only the workload and its completion toward the five-second minimum.
    start = time.perf_counter()
    job(*args)
    torch.cuda.synchronize(DEVICE)
    work_s = time.perf_counter() - start
    c1, t1 = read_counter(nv, handle)
    if c1 <= c0  or t1 <= t0 or work_s <= 0:
        raise RuntimeError("Clock or energy counter stalled or reset.")

    return {
        "start_mj": c0, 
        "end_mj": c1,
        "work_s": work_s, 
        "counter_s": t1 - t0, 
        "gross_j": (c1 - c0) / 1000,
    }

def idle_power(nv, handle):
    """Estimate idle watts from the counter change during a quiet window."""
    time.sleep(SETTLE_S)
    idle = measure(nv, handle, time.sleep, IDLE_S)
    return idle["gross_j"] / idle["counter_s"]

@torch.inference_mode()
def run(nv, handle):
    gpu = base.text(nv.nvmlDeviceGetName(handle))
    print("GPU:", gpu)
    torch.cuda.synchronize(DEVICE)
    read_counter(nv, handle) # Test access before starting the experiment.

    # Both sorters repeatedly receive the same 32 unsorted lists of 256 keys.
    data = base.load_inputs(base.INPUT)
    keys = torch.as_tensor(data, device=DEVICE)
    sorters= base.make_sorters(keys)
    expected = base.reference(data)
    for name in ORDER:
        base.validate(sorters[name](), expected)

    before = idle_power(nv, handle)

    # calibrate() warms up each sorter and estimates its own fixed batch count.
    counts = {}
    for name in ORDER:
        counts[name], _ = base.calibrate(sorters[name], DEVICE, TARGET_S, WARMUP_S)

    rows = []
    while len(rows) < ROUNDS * len(ORDER):
        name = ORDER[len(rows) % len(ORDER)]
        repetitions = counts[name]
        row = measure(nv, handle, base.repeat_sort, sorters[name], repetitions)

        # If R must change, discard the whole series so no two R values are mixed.
        if row["work_s"] < MIN_S:
            counts[name] = math.ceil(repetitions * TARGET_S / row["work_s"])
            print(f"{name} ran too briefly. Restarting with R  {counts[name]}.")
            rows.clear()
            continue

        row.update(sorter=name, round=len(rows) // len(ORDER) + 1, R=repetitions)
        rows.append(row)

    after = idle_power(nv, handle)
    idle_w = (before + after)/2
    print(f"Idle before / after: {before:.2f} W / {after:.2f} W")

    for row in rows:
        # Subtract idle energy over the same interval as the counter difference.
        row["net_j"] = row["gross_j"] - idle_w * row["counter_s"]
        row["j_per_list"] = row["net_j"] / (len(data) * row["R"])
        row.update(gpu=gpu, batch_size=len(data), list_length=data.shape[1],
                   idle_before_w=before, idle_after_w=after)

    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%fZ")
    folder = base.ROOT / "results" / "gpu" / "pretest" / stamp
    folder.mkdir(parents=True)
    base.append_csv(folder / "windows.csv", rows)
    print("Saved to", folder)

    for name in ORDER:
        values = [r["j_per_list"] for r in rows if r["sorter"] == name]
        if min(values) <= 0:
            print(f"{name}: nonpositive net energy. Check idle power and GPU access.")
            continue
        mean = statistics.mean(values)
        sd = statistics.stdev(values)
        print(f"{name}: {mean:.6g} J/list, SD {sd:.6g} J/list, CV {100 * sd / mean:.2f}%")

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch installation and GPU are required.")

    import pynvml as nv

    nv.nvmlInit()
    try:
        run(nv, base.gpu_handle(nv, DEVICE))
    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    main()