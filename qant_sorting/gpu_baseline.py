"""GPU baseline for stable Bitonic and Rank sorting using the NVML energy counter.

The GPU holds the input and index tensors throughout each batch series.
Each window measures R calls to the PyTorch sorter on the same unsorted batch.

Run from the repository root with python -m qant_sorting.gpu_baseline.
Use --self-test to check sorting on the CPU without accessing NVML.
"""

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "qant_sorting" else HERE
INPUT = ROOT / "data" / "inputs.npz"
INPUT_SEED = 20261231
INPUT_SHA256 = "2c95d1606cf97608f19f254dae514aa414be24d3f140783940fc1bf4ee253049"
DATASET = "b8_n256_distinct"
N, BASE_LISTS = 256, 32
BATCH_SIZES = (32, 256, 2048)
DEVICE = torch.device("cuda:0")
ORDER = ("bitonic", "rank")
ROUNDS = 10  # Each round contains one Bitonic and one Rank measurement.
TARGET_S = 30  # Estimate R once for each sorter and batch size.
MIN_S = 5  # Reject shorter workload windows.
WARMUP_S = 5
SETTLE_S = 30  # A zero utilization reading can precede the drop to idle power.
IDLE_S = 10


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_inputs(path):
    """Verify the registered input archive before selecting the first 32 lists."""
    if file_hash(path) != INPUT_SHA256:
        raise ValueError(f"Input archive does not match the seed-{INPUT_SEED} thesis corpus")
    with np.load(path, allow_pickle=False) as archive:
        data = archive[DATASET]
    if data.shape != (1000, N) or data.dtype.kind not in "iu":
        raise ValueError("Unexpected input dataset shape or dtype")
    if not np.all(np.sort(data, axis=1) == np.arange(N)):
        raise ValueError("Each input list must be a permutation of 0..255")
    return np.ascontiguousarray(data[:BASE_LISTS], dtype=np.int64)


def make_batch(base, batch_size):
    # Repeating the same 32 lists changes the workload without adding new inputs.
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    return np.tile(base, (math.ceil(batch_size / len(base)), 1))[:batch_size]


def bitonic_layers(n, device):
    """Prepare the network indices on the selected device before timing."""
    if n < 2 or n & (n - 1):
        raise ValueError("Bitonic requires a power-of-two list length >= 2")
    layers, size = [], 2
    while size <= n:
        distance = size // 2
        while distance:
            # XOR identifies the other position in each comparison pair.
            # Keep each pair once, together with its sorting direction.
            left = [i for i in range(n) if i < (i ^ distance)]
            right = [i ^ distance for i in left]
            ascending = [(i & size) == 0 for i in left]
            layers.append(
                (
                    torch.tensor(left, device=device),
                    torch.tensor(right, device=device),
                    torch.tensor(ascending, device=device),
                )
            )
            distance //= 2
        size *= 2
    return layers


def bitonic_sort(keys, layers, original_ids):
    """Sort each row while preserving the original ID of every key."""
    # Each call starts from the original unsorted keys, never the last result.
    values, ids = keys.clone(), original_ids.clone()
    for left, right, ascending in layers:
        # Gather both sides before changing the disjoint pairs of this layer.
        a, b = values.index_select(1, left), values.index_select(1, right)
        ai, bi = ids.index_select(1, left), ids.index_select(1, right)
        # Equal keys are ordered by original ID. Descending layers reverse
        # the same composite order so the final ascending network is stable.
        greater = (a > b) | ((a == b) & (ai > bi))
        swap = torch.where(ascending, greater, ~greater)

        # Apply the same exchange decision to each key and its record ID.
        values.index_copy_(1, left, torch.where(swap, b, a))
        values.index_copy_(1, right, torch.where(swap, a, b))
        ids.index_copy_(1, left, torch.where(swap, bi, ai))
        ids.index_copy_(1, right, torch.where(swap, ai, bi))
    return values, ids


def rank_sort(keys, bias, original_ids):
    """Evaluate the complete N x N directed grid, including its diagonal."""
    # The axes are (list, competitor i, record j). With exact integers,
    # comparing x_j - x_i >= 1[i>j] is equivalent to our normalized tie rule.
    votes = (keys[:, None, :] - keys[:, :, None]) >= bias

    # Sum down each column and subtract the self-comparison for a zero-based rank.
    ranks = votes.sum(dim=1, dtype=torch.int64) - 1

    # Exact comparisons and the tie rule give every record a unique destination.
    # Place both the key and its original ID at that rank.
    values = torch.empty_like(keys)
    ids = torch.empty_like(original_ids)
    values.scatter_(1, ranks, keys)
    ids.scatter_(1, ranks, original_ids)
    return values, ids


def make_sorters(keys):
    # Static mapping structures are constructed once and kept device-resident.
    n = keys.shape[1]
    original_ids = torch.arange(n, device=keys.device).expand_as(keys)
    layers = bitonic_layers(n, keys.device)
    bias = torch.tril(torch.ones((n, n), dtype=keys.dtype, device=keys.device), diagonal=-1)
    return {
        "bitonic": lambda: bitonic_sort(keys, layers, original_ids),
        "rank": lambda: rank_sort(keys, bias, original_ids),
    }


def validate(result, expected):
    """Check every value and original record ID against NumPy's stable argsort."""
    values, ids = result
    if not np.array_equal(values.cpu().numpy(), expected[0]):
        raise AssertionError("Sorted values do not match the CPU reference")
    if not np.array_equal(ids.cpu().numpy(), expected[1]):
        raise AssertionError("Original IDs do not match the stable CPU reference")


def reference(data):
    ids = np.argsort(data, axis=1, kind="stable")
    return np.take_along_axis(data, ids, axis=1), ids


def repeat_sort(sort, repetitions):
    """Reuse the original input and retain only the last output for validation."""
    if repetitions < 1:
        raise ValueError("R must be positive")
    for _ in range(repetitions):
        result = sort()
    return result


def calibrate(sort):
    """Discard warm-up and pilot runs. Fix R for this sorter and batch size."""
    torch.cuda.synchronize(DEVICE)
    deadline = time.perf_counter() + WARMUP_S
    while time.perf_counter() < deadline:
        repeat_sort(sort, 4)
        torch.cuda.synchronize(DEVICE)

    # Time enough batches to make the estimate less sensitive to a single call.
    count = 4
    while True:
        start = time.perf_counter()
        repeat_sort(sort, count)
        torch.cuda.synchronize(DEVICE)
        elapsed = time.perf_counter() - start
        if elapsed >= 0.5:
            return max(1, math.ceil(TARGET_S * count / elapsed))
        count *= 2


def text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def gpu_handle(nv, device):
    """CUDA and NVML can number the same physical GPU differently."""
    uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
    if uuid:
        uuid = "GPU-" + text(uuid).removeprefix("GPU-")
        handle = nv.nvmlDeviceGetHandleByUUID(uuid)
        if text(nv.nvmlDeviceGetUUID(handle)).lower() != uuid.lower():
            raise RuntimeError("CUDA and NVML GPU identifiers differ")
        return handle
    if torch.cuda.device_count() == nv.nvmlDeviceGetCount() == 1:
        return nv.nvmlDeviceGetHandleByIndex(0)
    raise RuntimeError("Cannot safely match CUDA and NVML devices")


def read_counter(nv, handle):
    """Read cumulative millijoules and estimate when the reading was taken."""
    t0 = time.perf_counter()
    try:
        mj = nv.nvmlDeviceGetTotalEnergyConsumption(handle)
    except (nv.NVMLError, AttributeError) as exc:
        raise RuntimeError(f"NVML energy counter unavailable: {exc}") from exc
    t1 = time.perf_counter()
    if mj is None or not 0 <= mj < 2**64 - 1:
        raise RuntimeError("Invalid NVML energy counter reading")
    return mj, (t0 + t1) / 2


def measure(nv, handle, job, *args):
    """Synchronize before both counter reads, including during idle tests."""
    torch.cuda.synchronize(DEVICE)
    start_mj, start_s = read_counter(nv, handle)
    started = time.perf_counter()
    result = job(*args)
    torch.cuda.synchronize(DEVICE)
    work_s = time.perf_counter() - started
    end_mj, end_s = read_counter(nv, handle)
    if end_mj <= start_mj or end_s <= start_s or work_s <= 0:
        raise RuntimeError("NVML energy counter or clock stalled or reset")

    # Work time excludes sensor calls. Idle correction uses the time between readings.
    return {
        "work_s": work_s,
        "counter_s": end_s - start_s,
        "start_mj": start_mj,
        "end_mj": end_mj,
        "gross_j": (end_mj - start_mj) / 1000,
    }, result


def idle_power(nv, handle, phase):
    torch.cuda.synchronize(DEVICE)
    print(f"Leerlauf {phase}: {SETTLE_S} s warten, dann {IDLE_S} s messen", flush=True)
    time.sleep(SETTLE_S)
    idle, _ = measure(nv, handle, time.sleep, IDLE_S)
    watts = idle["gross_j"] / idle["counter_s"]
    print(f"Leerlauf {phase}: {idle['gross_j']:.3f} J / {idle['counter_s']:.6f} s "
          f"= {watts:.5f} W\n", flush=True)
    return watts


def derive_metrics(row, before_w, after_w):
    """Subtract idle energy over the counter interval and divide by B times R."""
    count = row["batch_size"] * row["R"]
    idle_w = (before_w + after_w) / 2
    row["idle_before_w"] = before_w
    row["idle_after_w"] = after_w
    row["idle_j"] = idle_w * row["counter_s"]
    row["net_j"] = row["gross_j"] - row["idle_j"]
    # The batch runtime is shared across all B times R processed lists.
    row["time_per_list_s"] = row["work_s"] / count
    row["energy_per_list_j"] = row["net_j"] / count


def measure_batch(nv, handle, data):
    """Run ten alternating pairs for this batch size, with a fixed R per sorter."""
    batch = len(data)
    print(f"\nBatchgröße B = {batch}", flush=True)
    expected = reference(data)
    keys = torch.as_tensor(data, device=DEVICE)
    sorters = make_sorters(keys)
    for name in ORDER:
        validate(sorters[name](), expected)

    before = idle_power(nv, handle, "vorher")
    counts = {name: calibrate(sorters[name]) for name in ORDER}
    rows = []
    while len(rows) < ROUNDS * len(ORDER):
        index, position = divmod(len(rows), len(ORDER))
        name = ORDER[position]
        r = counts[name]
        measured, result = measure(nv, handle, repeat_sort, sorters[name], r)
        validate(result, expected)  # Transfer the final output only after the end reading.
        del result

        # If R changes, restart both series so no mixed counts enter the statistics.
        if measured["work_s"] < MIN_S:
            counts[name] = math.ceil(r * TARGET_S / measured["work_s"])
            rows.clear()
            print(f"Lauf zu kurz. Neustart für B={batch} mit {name} R={counts[name]}.", flush=True)
            continue

        rows.append({"batch_size": batch, "sorter": name, "round": index + 1,
                     "R": r, **measured})
        print(f"{name:7} Lauf {index + 1:2}/{ROUNDS} (R={r}): "
              f"{measured['gross_j']:.3f} J brutto in {measured['counter_s']:.6f} s",
              flush=True)

    print()
    after = idle_power(nv, handle, "nachher")
    idle_w = (before + after) / 2
    print(f"Mittlere Leerlaufleistung: ({before:.5f} W + {after:.5f} W) / 2 = {idle_w:.5f} W")
    print("\nNettoenergie = Bruttoenergie - mittlere Leerlaufleistung × Zählerintervall\n")
    for row in rows:
        derive_metrics(row, before, after)
        print(f"{row['sorter']:7} Lauf {row['round']:2}: {row['gross_j']:.3f} J "
              f"- {idle_w:.5f} W × {row['counter_s']:.6f} s = {row['net_j']:.3f} J "
              f"(Abzug {row['idle_j']:.3f} J)")
    return rows


def summarize(rows):
    """Calculate sample statistics across windows for each sorter and batch."""
    summary = []
    for batch in BATCH_SIZES:
        for name in ORDER:
            group = [r for r in rows if r["batch_size"] == batch and r["sorter"] == name]
            if len(group) != ROUNDS or len({r["R"] for r in group}) != 1:
                raise ValueError(f"Incomplete or inconsistent series for {name}, B={batch}")
            times = [r["time_per_list_s"] for r in group]
            energies = [r["energy_per_list_j"] for r in group]
            mean_j = statistics.mean(energies)
            sd_j = statistics.stdev(energies)
            if min(energies) <= 0:
                print(f"Leerlaufkorrektur prüfen: Nettoenergie ≤ 0 für {name}, B={batch}")
            summary.append({
                "batch_size": batch,
                "sorter": name,
                "R": group[0]["R"],
                "mean_time_per_list_s": statistics.mean(times),
                "sd_time_per_list_s": statistics.stdev(times),
                "mean_energy_per_list_j": mean_j,
                "sd_energy_per_list_j": sd_j,
                "energy_cv_pct": 100 * sd_j / mean_j if min(energies) > 0 else None,
            })
    return summary


def append_csv(path, rows):
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        if new:
            writer.writeheader()
        writer.writerows(rows)


def metadata(nv, handle, created):
    """Record the device, software, input identity and measurement settings once."""
    try:
        limit_w = nv.nvmlDeviceGetPowerManagementLimit(handle) / 1000
    except (nv.NVMLError, AttributeError):
        limit_w = None
    return {
        "created_utc": created.isoformat(),
        "gpu": text(nv.nvmlDeviceGetName(handle)),
        "gpu_uuid": text(nv.nvmlDeviceGetUUID(handle)),
        "driver": text(nv.nvmlSystemGetDriverVersion()),
        "power_limit_w": limit_w,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "input_seed": INPUT_SEED,
        "input_sha256": INPUT_SHA256,
        "source_sha256": file_hash(__file__),
        "list_length": N,
        "base_lists": BASE_LISTS,
        "batch_sizes": BATCH_SIZES,
        "order": ORDER,
        "rounds": ROUNDS,
        "target_seconds": TARGET_S,
        "minimum_seconds": MIN_S,
        "warmup_seconds": WARMUP_S,
        "idle_seconds": IDLE_S,
        "settle_seconds": SETTLE_S,
    }


@torch.inference_mode()
def run():
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch installation and GPU are required.")
    import pynvml as nv

    torch.cuda.set_device(DEVICE)
    inputs = load_inputs(INPUT)
    nv.nvmlInit()
    try:
        handle = gpu_handle(nv, DEVICE)
        torch.cuda.synchronize(DEVICE)
        read_counter(nv, handle)  # Verify counter access before creating files.
        created = datetime.now(UTC)
        meta = metadata(nv, handle, created)
        folder = ROOT / "results" / "gpu" / created.strftime("%Y%m%d_%H%M%S_%fZ")
        folder.mkdir(parents=True)
        print(f"GPU: {meta['gpu']} | Ausgabe: {folder}", flush=True)
        (folder / "gpu_metadata.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

        rows = []
        for batch in BATCH_SIZES:
            group = measure_batch(nv, handle, make_batch(inputs, batch))
            # Preserve each completed batch size if a later one is interrupted.
            append_csv(folder / "gpu_runs.csv", group)
            rows.extend(group)
        summary = summarize(rows)
        append_csv(folder / "gpu_summary.csv", summary)
        print("\nZeit und Nettoenergie pro Liste (Mittelwert ± Stichprobenstandardabweichung)")
        for s in summary:
            print(f"B={s['batch_size']:4} {s['sorter']:7}  "
                  f"{1e6*s['mean_time_per_list_s']:.3f} ± {1e6*s['sd_time_per_list_s']:.3f} µs   "
                  f"{1e6*s['mean_energy_per_list_j']:.3f} ± {1e6*s['sd_energy_per_list_j']:.3f} µJ")
        print(f"\n{len(rows)} Messfenster gespeichert in {folder}")
    finally:
        nv.nvmlShutdown()


def self_test():
    """Check sorting, stable record IDs and idle correction without a GPU."""
    rng = np.random.default_rng(42)
    for n in (2, 4, 8, 16, 32, 64, 128, 256):
        data = np.vstack([rng.permutation(n), rng.integers(0, 4, n), np.zeros(n, int)])
        keys = torch.tensor(data, dtype=torch.int64)
        for sort in make_sorters(keys).values():
            validate(sort(), reference(data))
            np.testing.assert_array_equal(keys.numpy(), data)

    row = {"batch_size": 32, "R": 10, "work_s": 5, "counter_s": 5.1, "gross_j": 512.2}
    derive_metrics(row, 20, 24)
    np.testing.assert_allclose(row["energy_per_list_j"], 400 / 320)
    np.testing.assert_allclose(row["time_per_list_s"], 5 / 320)
    print("CPU checks passed: sorting, stable IDs, unchanged inputs and idle correction.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run CPU checks only")
    if parser.parse_args().self_test:
        self_test()
    else:
        run()


if __name__ == "__main__":
    main()
