"""GPU baseline for stable Bitonic and Rank sorting using the NVML energy counter.

Each length and batch size uses two alternating sorters on the same data.
R is calibrated per (length, batch, sorter) and fixed for all ten measured rounds.
Only the counter supplies energy. The parallel sensor log is for diagnostics.
Each execution gets its own results/gpu/<UTC timestamp> directory.
gpu_terminal.txt mirrors the terminal. The csv files retain full precision and summary statistics.

Run from the repository root with python -m qant_sorting.gpu_baseline.
Use --self-test to check sorting on the CPU without accessing NVML.
"""

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import signal
import statistics
import subprocess
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

import numpy as np
import torch

CURRENT = Path(__file__).resolve().parent
ROOT = CURRENT.parent if CURRENT.name == "qant_sorting" else CURRENT
INPUT = ROOT / "data" / "gpu_inputs.npz"
INPUT_SEED = 20261231
INPUT_SHA256 = "76d65be09e6ff2e6f57d9bd902e96d7303877b3ecfb5dbbc962421d72060e94a"
LIST_LENGTHS = (2, 4, 8, 16, 32, 64, 128, 256)
LISTS_PER_LENGTH = 2048
BATCH_SIZES = (32, 256, 2048)
DEVICE = torch.device("cuda:0")
ORDER = ("bitonic", "rank")
ROUNDS = 10 # Each round contains one Bitonic run and one Rank run.
TARGET_S = 10 # Target duration of one run, in seconds.
MIN_S = 5 #  Reject shorter runs.
WARMUP_ROUNDS = 2 # Discard two complete Bitonic/Rank pairs.
SETTLE_S = 30 # A zero utilization reading can precede the drop to idle power.
IDLE_S = 10
POLL_MS = 100

# Convert the file path into a Python Path object.
# Open the file in binary read mode, calculate the SHA-256 hash of its contents
# and return the hash as a 64-character hexadecimal string.
def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_inputs(path):
    # Verify the registered input archive before selecting the first 2048 lists.
    if file_hash(path) != INPUT_SHA256:
        raise ValueError(f"Input archive does not match the seed-{INPUT_SEED} corpus")
    inputs = {} # create an empty dictionary to store the selected lists.
    with np.load(path, allow_pickle=False) as archive:
        for n in LIST_LENGTHS:
            data = archive[f"b8_n{n}_distinct"] # Retrieve the dataset containing distinct 8-bit values.
            # check that the dataset contains exactly 2048 lists of length n and that the values are signed or unsigned integers. 
            if data.shape != (LISTS_PER_LENGTH, n) or data.dtype.kind not in "iu":
                raise ValueError(f"Unexpected input shape or dtype for n={n}")
            # Verify the 8-bit value range and detect duplicate values within each list
            # by sorting the list and comparing adjacent elements.
            if data.min() < 0 or data.max() > 255 or np.any(np.diff(np.sort(data))==0):
                raise ValueError(f"Expected distinct 8-bit keys in each list for n={n}")
            # Check whole rows separately. Different permutations count as different lists.
            if len(np.unique(data, axis=0)) != len(data):
                raise ValueError(f"Duplicate input lists for n={n}")
            inputs[n] = np.ascontiguousarray(data, dtype=np.int64)
    return inputs


def make_batch(data, batch_size):
    """Select the first B unique input lists without replicating any rows."""
    if not 1 <= batch_size <= len(data):
        raise ValueError(f"Batch size must be between 1 and {len(data)}")
    return data[:batch_size]


def bitonic_layers(n, device):
    """Prepare the network indices on the selected device before timing."""
    if n < 2 or n & (n-1):
        raise ValueError("Bitonic sort requires a power-of-two list length >= 2")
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
    # Sort each row while preserving the original ID of every key.
    # Each call starts from the original unsorted keys, never the last result.
    values, ids = keys.clone(), original_ids.clone()
    for left, right, ascending in layers:
        # Gather both sides before changing the disjoint pairs of this layer.
        a, b = values.index_select(1, left), values.index_select(1, right)
        ai, bi = ids.index_select(1, left), ids.index_select(1, right)
        # Equal keys are ordered by original ID. Descending layers reverse
        # the same composite order so the final ascending network is stable.
        greater = (a > b) | ((a == b) & (ai > bi))
        # For ascending comparisons, swap when a > b.
        # For descending comparisons, reverse the comparison decision.
        # ~greater inverts the boolean values.
        swap = torch.where(ascending, greater, ~greater)
        # Apply the same exchange decision to each key and its record ID.
        values.index_copy_(1, left, torch.where(swap, b, a))
        values.index_copy_(1, right, torch.where(swap, a, b))
        ids.index_copy_(1, left, torch.where(swap, bi, ai))
        ids.index_copy_(1, right, torch.where(swap, ai, bi))
    return values, ids


def rank_sort(keys, bias, original_ids):
    """Evaluate the complete N x N directed grid, including its diagonal."""
    # The axes are (list, record to be compared i, record j). 
    # With exact integers, comparing x_j - x_i >= 1[i>j] is equivalent 
    # to the normalized tie rule.
    votes = (keys[:, None, :] - keys[:, :, None]) >= bias

    # Sum down each column and subtract the self-comparison for a zero-based rank.
    ranks = votes.sum(dim=1, dtype=torch.int64) - 1

    # Exact comparisons and tie rule give every record a unique destination.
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
    bias = torch.tril(torch.ones((n,n), dtype=keys.dtype, device=keys.device), diagonal=-1)
    return {
        "bitonic": lambda: bitonic_sort(keys, layers, original_ids),
        "rank": lambda: rank_sort(keys, bias, original_ids),
    }


def validate(result, expected):
    """Check every value and original record ID against NumPy's stable argsort."""
    # Validation occurs outside the measurement window, so the 
    # CPU transfer and correctness checks are excluded from the 
    # measured sorting runtime and energy consumption.
    values, ids = result
    if not np.array_equal(values.cpu().numpy(), expected[0]):
        raise AssertionError("Sorted values do not match the CPU reference")
    if not np.array_equal(ids.cpu().numpy(), expected[1]):
        raise AssertionError("Original IDs do not match the stable CPU reference")


def reference(data):
    # Generate the correct sorting result on the CPU using NumPy,
    # which is later used by validate() to verify the GPU sorting results.
    ids = np.argsort(data, axis=1, kind="stable")
    return np.take_along_axis(data, ids, axis=1), ids


def repeat_sort(sort, repetitions):
    """Reuse the original input and retain only the last output for validation."""
    if repetitions < 1:
        raise ValueError("R must be positive")
    for _ in range(repetitions):
        result = sort()
    return result


def time_batches(sort, count):
    """Time an unrecorded pilot or warm-up, including completion of GPU work."""
    torch.cuda.synchronize(DEVICE)
    start = time.perf_counter()
    repeat_sort(sort, count)
    torch.cuda.synchronize(DEVICE)
    return time.perf_counter() - start


def calibrate(sorters):
    """Estimate an R for each sorter configuration."""
    counts = {}
    for name in ORDER:
        count = 4
        elapsed = time_batches(sorters[name], count)
        while elapsed < 0.5:
            count *= 2
            elapsed = time_batches(sorters[name], count)
        counts[name] = max(1, round(TARGET_S * count / elapsed))

    # Refine the estimate as the device warms up. No warm-up enters the results.
    for _ in range(WARMUP_ROUNDS):
        for name in ORDER:
            count = counts[name]
            elapsed = time_batches(sorters[name], count)
            counts[name] = max(1, round(TARGET_S * count / elapsed))
    return counts


def text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def gpu_handle(nv, device):
    """CUDA and NVML can number the same physical GPU differently."""
    # Ensure that the GPU performing the sorting operations is the 
    # same as the one whose energy consumption is being measured.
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
    return mj, (t0 + t1)/2


def measure(nv, handle, job, *args):
    """Synchronize before both counter reads, including during idle tests."""
    torch.cuda.synchronize(DEVICE)
    # Local timestamps align the windows with the independent nvidia-smi log.
    start_local = datetime.now().astimezone().isoformat(timespec="milliseconds")
    start_mj, start_s = read_counter(nv, handle)
    started = time.perf_counter()
    result = job(*args)
    torch.cuda.synchronize(DEVICE)
    work_s = time.perf_counter() - started
    end_mj, end_s = read_counter(nv, handle)
    end_local = datetime.now().astimezone().isoformat(timespec="milliseconds")
    if end_mj <= start_mj or end_s <= start_s or work_s <=0:
        raise RuntimeError("NVML energy counter or clock stalled or reset")

    # Work time excludes sensor calls. Idle correction uses the time between readings.
    return {
        "start_local": start_local, 
        "end_local": end_local, 
        "work_s": work_s, 
        "counter_s": end_s - start_s,
        "start_mj": start_mj, 
        "end_mj": end_mj, 
        "gross_j": (end_mj - start_mj) / 1000, 
    }, result


def idle_power(nv, handle, phase, report):
    torch.cuda.synchronize(DEVICE)
    report(f"Leerlauf {phase}: {SETTLE_S} s warten, dann {IDLE_S} s messen")
    time.sleep(SETTLE_S)
    idle, _ = measure(nv, handle, time.sleep, IDLE_S)
    watts = idle["gross_j"] / idle["counter_s"]
    report(f"Leerlauf {phase}: {idle['gross_j']:.3f} J / {idle['counter_s']:.6f} s"
           f" = {watts:.5f} W\n")
    return watts


def derive_metrics(row, before_w, after_w):
    """Calculate the net energy consumption, runtime per list, 
    energy per list and energy per element for a single measurement run."""
    count = row["batch_size"] * row["R"]
    idle_w = (before_w + after_w) / 2
    row["idle_before_w"] = before_w
    row["idle_after_w"] = after_w
    row["idle_j"] = idle_w * row["counter_s"]
    row["net_j"] = row["gross_j"] - row["idle_j"]
    # The batch runtime is shared across all B * R processed lists.
    row["time_per_list_s"] = row["work_s"] / count
    row["energy_per_list_j"] = row["net_j"] / count
    row["energy_per_element_j"] = row["energy_per_list_j"] / row["list_length"]
    # The function stores all calculated metrics directly in the 
    # existing row dictionary and hence requires no return statement.


def measure_batch(nv, handle, data, report):
    """Measure 10 runs per sorter for one configuration, alternating
    between Bitonic and Rank sorters."""
    batch, n = data.shape
    report(f"Listenlänge n = {n}, Batchgröße B = {batch}\n")
    expected = reference(data)
    keys = torch.as_tensor(data, device=DEVICE) # Transfer the input data to the GPU.
    sorters = make_sorters(keys)
    for name in ORDER:
        validate(sorters[name](), expected)

    before = idle_power(nv, handle, "vorher", report) # measure the initial idle power.
    # perform the warm-up runs and determine R for each sorter. 
    counts = calibrate(sorters)
    rows = [] # stores the measurement results
    # Implement alternating measurement order to reduce the influence of thermal drift.
    while len(rows) < ROUNDS * len(ORDER):
        index, position = divmod(len(rows), len(ORDER))
        name = ORDER[position]
        r = counts[name]
        # Execute the selected sorting algorithm R times and 
        # return the measurement data and final sorting result.
        measured, result = measure(nv, handle, repeat_sort, sorters[name], r)
        validate(result, expected) # Transfer the final output only after the end reading.
        del result # releases the reference to the output tensors.

        # If R changes, restart both series so no mixed counts enter the statistics.
        if measured["work_s"] < MIN_S:
            counts[name] = math.ceil(r * TARGET_S / measured["work_s"])
            rows.clear() # discards all previously collected measurement results for this configuration, including both sorters.
            report(f"Lauf zu kurz. Bisherige Läufe für n={n}, B={batch} verworfen. "
                   f"Neustart mit {name.capitalize()} R={counts[name]}.")
            continue

        rows.append({
            "list_length": n, "batch_size": batch, "sorter": name, 
            "round": index + 1, "R": r, **measured, 
        })
        report(f"{name.capitalize():7} Lauf {index + 1:2}/{ROUNDS} (R={r}): "
               f"{measured['gross_j']:.3f} J brutto in {measured['counter_s']:.6f} s")
    
    report()
    # After collecting all 20 valid measurement results, the idle power is measured again.
    after = idle_power(nv, handle, "nachher", report)
    idle_w = (before + after) / 2
    report(f"Mittlere Leerlaufleistung: ({before:.5f} W + {after:.5f} W) / 2 = {idle_w:.5f} W\n")
    report("Nettoenergie = Bruttoenergie - mittlere Leerlaufleistung * Zählerintervall\n")

    for row in rows:
        derive_metrics(row, before, after)
        report(f"{row['sorter'].capitalize():7} Lauf {row['round']:2}: {row['gross_j']:.3f} J "
               f"- {idle_w:.5f} W × {row['counter_s']:.6f} s = {row['net_j']:.3f} J")
    return rows


def summarize(rows, report):
    """Summarize each completed configuration separately for each sorter."""
    # Separate the 20 measurement results into two groups of 10 runs each, 
    # one for bitonic and one for Rank.
    summary = []
    n, batch = rows[0]["list_length"], rows[0]["batch_size"]
    for name in ORDER:
        group = [r for r in rows if r["sorter"] == name]
        if len(group) != ROUNDS or len({r["R"] for r in group}) != 1:
            raise ValueError(f"Incomplete or inconsistent series for {name}, n={n}, B={batch}")
        stats = {"list_length": n, "batch_size": batch, "sorter": name, "R": group[0]["R"]}
        for metric in ("time_per_list_s", "energy_per_list_j", "energy_per_element_j"):
            values = [r[metric] for r in group]
            stats[f"mean_{metric}"] = statistics.mean(values)
            stats[f"sd_{metric}"] = statistics.stdev(values)

        if any(r["net_j"] <= 0 for r in group):
            report(f"Leerlaufkorrektur prüfen: Nettoenergie ≤ 0 für {name}, n={n}, B={batch}")
            stats["energy_cv_pct"] = None
        else:
            stats["energy_cv_pct"] = (100 * stats["sd_energy_per_list_j"]
                                        / stats["mean_energy_per_list_j"])
        summary.append(stats)
    return summary


def append_csv(path, rows):
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        if new:
            writer.writeheader()
        writer.writerows(rows)


@contextmanager
def telemetry(folder, uuid):
    """Keep the diagnostic log on the same GPU as the energy counter."""
    command = [
        "nvidia-smi", "-i", uuid, 
        "--query-gpu=timestamp,power.draw,clocks.sm,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    # Check the sensors before starting the evaluation.
    sample = subprocess.check_output(command, text=True, timeout=15).strip().split(",")
    if len(sample) != 4:
        raise RuntimeError("Expected one GPU with four nvidia-smi fields")
    try:
        for value in sample[1:]:
            if not math.isfinite(float(value)):
                raise ValueError
    except ValueError as exc:
        raise RuntimeError(f"Missing nvidia-smi sensor reading: {sample}") from exc

    # Write directly from nvidia-smi, outside the sorting loop.
    if shutil.which("stdbuf"):
        command = ["stdbuf", "-oL", *command]
    with (folder / "gpu_telemetry.csv").open("x", encoding="utf-8") as log:
        print("timestamp_local,power_w,sm_clock_mhz,temperature_c", file=log, flush=True)
        process = subprocess.Popen([*command, "-lms", str(POLL_MS)], stdout=log)
        try:
            yield process
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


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
        "input_file": INPUT.name,
        "input_seed": INPUT_SEED,
        "input_sha256": INPUT_SHA256,
        "source_sha256": file_hash(__file__),
        "allocation_note": "HS Bochum JupyterHub GPU server: exclusive per administrator",
        "energy_source": "nvmlDeviceGetTotalEnergyConsumption (mJ)", 
        "diagnostic_interval_ms": POLL_MS,
        "list_lengths": LIST_LENGTHS,
        "lists_per_length": LISTS_PER_LENGTH,
        "batch_selection": "First B unique rows per list length",
        "batch_sizes": BATCH_SIZES,
        "order": ORDER,
        "rounds": ROUNDS,
        "target_seconds": TARGET_S,
        "minimum_seconds": MIN_S,
        "discarded_warmup_rounds": WARMUP_ROUNDS,
        "idle_seconds": IDLE_S,
        "settle_seconds": SETTLE_S,
    }


@torch.inference_mode()
def run():
    """Execute the full benchmark once, saving all runs in one directory."""
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch installation and GPU are required.")
    import pynvml as nv

    torch.cuda.set_device(DEVICE)
    inputs = load_inputs(INPUT)
    nv.nvmlInit()
    try:
        handle = gpu_handle(nv, DEVICE)
        torch.cuda.synchronize(DEVICE)
        read_counter(nv, handle) # Verify counter access before creating files.
        created = datetime.now(UTC)
        meta = metadata(nv, handle, created)
        folder = ROOT / "results" / "gpu" / created.strftime("%Y%m%d_%H%M%S_%fZ")
        folder.mkdir(parents=True)
        (folder / "gpu_metadata.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

        configs = list(product(LIST_LENGTHS, BATCH_SIZES))
        with (
            (folder / "gpu_terminal.txt").open("x", encoding="utf-8") as log, 
            telemetry(folder, meta["gpu_uuid"]) as monitor, 
        ):

            def report(line=""):
                # Flush each line outside the timed work so partial progress is visible.
                print(line, file=log, flush=True)
                print(line, flush=True)
            for i, (n, batch) in enumerate(configs, start=1):
                if i > 1:
                    report()
                report(f"Konfiguration {i}/{len(configs)}\n")
                rows = measure_batch(nv, handle, make_batch(inputs[n], batch), report)
                # Save the 20 runs and two summaries for this configuration.
                append_csv(folder / "gpu_runs.csv", rows)
                append_csv(folder / "gpu_summary.csv", summarize(rows, report))
                if monitor.poll() is not None:
                    raise RuntimeError("nvidia-smi stopped early. Check gpu_telemetry.csv.")
                report("-" * 48)
    finally:
        nv.nvmlShutdown()

def self_test():
    """Check sorting, stable record IDs and idle correction without a GPU."""
    rng = np.random.default_rng(42)
    for n in LIST_LENGTHS:
        data = np.vstack([rng.permutation(n), rng.integers(0, 4, n), np.zeros(n, int)])
        keys = torch.tensor(data, dtype=torch.int64)
        for sort in make_sorters(keys).values():
            validate(sort(), reference(data))
            np.testing.assert_array_equal(keys.numpy(), data)

    row = {"list_length": 256, "batch_size": 32, "R": 10,
           "work_s": 5, "counter_s": 5.1, "gross_j": 512.2}
    derive_metrics(row, 20, 24)
    np.testing.assert_allclose(row["energy_per_list_j"], 400 / 320)
    np.testing.assert_allclose(row["time_per_list_s"], 5 / 320)
    np.testing.assert_allclose(row["energy_per_element_j"], 400 / (320 * 256))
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