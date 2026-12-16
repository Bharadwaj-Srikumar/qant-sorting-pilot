"""Digital GPU pilot: stable Bitonic / full-matrix Rank with PyTorch and NVML.

Run from the repository root: python -m qant_sorting.gpu_baseline
CPU-only functional checks:  python -m qant_sorting.gpu_baseline --self-test
No optical noise, no extra quantizer, no custom CUDA kernels. This is a
GPU-resident, eager-PyTorch implementation benchmark, not a hardware limit.
"""

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import threading
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

# Work both as a root-level script and as a module in qant_sorting/.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "qant_sorting" else HERE
INPUT = ROOT / "data" / "inputs.npz"
INPUT_SEED = 20261231
INPUT_SHA256 = "2c95d1606cf97608f19f254dae514aa414be24d3f140783940fc1bf4ee253049"
DATASET = "b8_n256_distinct"
N, BASE_LISTS = 256, 32
BATCH_SIZES = (32, 256, 2048)
INTERVAL = 0.1  # Polling interval, NOT the NVML sensor's averaging interval.
POST_SECONDS = 1.2  # Keep samples after the measured window for interpolation.


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_inputs(path):
    """Use the already registered corpus; do not generate new random inputs."""
    if file_hash(path) != INPUT_SHA256:
        raise ValueError(
            f"Input archive does not match the seed-{INPUT_SEED} thesis corpus"
        )
    with np.load(path, allow_pickle=False) as archive:
        data = archive[DATASET]
    if data.shape != (1000, N) or data.dtype.kind not in "iu":
        raise ValueError("Unexpected input dataset shape or dtype")
    if not np.all(np.sort(data, axis=1) == np.arange(N)):
        raise ValueError("Each input list must be a permutation of 0..255")
    return np.ascontiguousarray(data[:BASE_LISTS], dtype=np.int64)


def make_batch(base, batch_size):
    # Tile the same 32 lists to isolate the effect of workload size.
    # Replicas are workload instances, not additional independent inputs.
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
    """Sort all rows together; preserve key/record association and stable ties."""
    # Each call starts from the original unsorted keys, never the last result.
    values, ids = keys.clone(), original_ids.clone()
    for left, right, ascending in layers:
        a, b = values[:, left], values[:, right]
        ai, bi = ids[:, left], ids[:, right]
        # Equal keys are ordered by original ID. Descending layers reverse
        # the same composite order so the final ascending network is stable.
        greater = (a > b) | ((a == b) & (ai > bi))
        swap = torch.where(ascending, greater, ~greater)

        # Apply the same exchange decision to each key and its record ID.
        values[:, left] = torch.where(swap, b, a)
        values[:, right] = torch.where(swap, a, b)
        ids[:, left] = torch.where(swap, bi, ai)
        ids[:, right] = torch.where(swap, ai, bi)
    return values, ids


def rank_sort(keys, bias, original_ids):
    """Evaluate the complete N x N directed grid, including its diagonal."""
    # Matrix axes: (list, competitor i, record j). With exact integers,
    # comparing x_j - x_i >= 1[i>j] is equivalent to our normalized tie rule.
    # No optical rounding or added noise is part of this digital baseline.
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


def make_sorters(keys, include_torch=False):
    # Static mapping structures are constructed once and kept device-resident.
    n = keys.shape[1]
    original_ids = torch.arange(n, device=keys.device).expand_as(keys)
    layers = bitonic_layers(n, keys.device)
    bias = torch.tril(
        torch.ones((n, n), dtype=keys.dtype, device=keys.device), diagonal=-1
    )
    sorters = {
        "bitonic": lambda: bitonic_sort(keys, layers, original_ids),
        "rank": lambda: rank_sort(keys, bias, original_ids),
    }
    if include_torch:
        sorters["torch_sort"] = lambda: torch.sort(keys, dim=1, stable=True)
    return sorters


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
    # No CPU transfer or per-list synchronization inside the timed workload.
    # Keep only the last output; retaining all R outputs would change memory use.
    for _ in range(repetitions):
        result = sort()
    return result


def timed_sort(sort, repetitions, device):
    # CUDA dispatch is asynchronous. Synchronize before starting the timer and
    # after the final batch; otherwise elapsed time may measure launches only.
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = repeat_sort(sort, repetitions)
    torch.cuda.synchronize(device)
    return start, time.perf_counter(), result


def warm_up(sort, device, seconds):
    # Synchronize small groups to ensure work really executes during warmup.
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        timed_sort(sort, 4, device)


def calibrate(sort, device, target, warmup_seconds):
    warm_up(sort, device, warmup_seconds)
    # Measure several batches, increasing the count until the pilot lasts
    # at least half a second. R is then fixed for all main runs of this case.
    count = 4
    while True:
        start, end, _ = timed_sort(sort, count, device)
        elapsed = end - start
        if elapsed >= 0.5:
            break
        count *= 2
    batch_s = elapsed / count
    return max(1, math.ceil(target / batch_s)), batch_s


def optional(nv, fn, *args):
    """Query an auxiliary sensor and preserve missing readings as None."""
    try:
        return fn(*args)
    except nv.NVMLError:
        # A failed NVML query cannot be interpreted as a measured zero.
        # Mandatory power queries bypass this helper so their errors propagate.
        return None


def text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def gpu_handle(nv, device):
    """Find the NVML handle for the physical GPU selected by PyTorch."""
    # The same GPU can have different numeric indices in CUDA and NVML.
    props = torch.cuda.get_device_properties(device)
    uuid = getattr(props, "uuid", None)
    if uuid is not None:
        # NVML expects the GPU- prefix even if CUDA omits it.
        uuid = text(uuid)
        if not uuid.startswith("GPU-"):
            uuid = "GPU-" + uuid
        handle = nv.nvmlDeviceGetHandleByUUID(uuid)

        # Read the identifier back from the returned handle before measuring.
        nvml_uuid = text(nv.nvmlDeviceGetUUID(handle))
        if uuid.lower() != nvml_uuid.lower():
            raise RuntimeError(f"GPU UUID mismatch: CUDA {uuid}, NVML {nvml_uuid}")
        print(f"Verified GPU UUID: CUDA {uuid}, NVML {nvml_uuid}", flush=True)
        return handle

    # Without a CUDA UUID, use index 0 only when both APIs see a single GPU.
    if torch.cuda.device_count() == 1 and nv.nvmlDeviceGetCount() == 1:
        print(
            "CUDA UUID unavailable. Using single-GPU fallback at index 0.", flush=True
        )
        return nv.nvmlDeviceGetHandleByIndex(0)
    raise RuntimeError("Cannot safely match CUDA and NVML devices by UUID")


class Telemetry:
    """Collect GPU readings in a background thread and save them in memory."""

    def __init__(self, nv, handle):
        self.nv, self.handle = nv, handle
        self.samples, self.error = [], None
        # The worker signals readiness. The benchmark requests shutdown.
        self.ready = threading.Event()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.poll, daemon=True)

    def poll(self):
        """Sample NVML at the configured interval while the benchmark runs."""
        nv, h = self.nv, self.handle
        deadline = time.perf_counter()
        try:
            while not self.stop.is_set():
                # Use the midpoint of the power query as its estimated timestamp.
                before = time.perf_counter()
                power = nv.nvmlDeviceGetPowerUsage(h) / 1000  # mW -> W
                after = time.perf_counter()
                util = optional(nv, nv.nvmlDeviceGetUtilizationRates, h)

                # Defer disk writes until after timing. Temperature and SM clock
                # help identify changes in operating conditions between runs.
                self.samples.append(
                    {
                        "t_s": (before + after) / 2,
                        "power_w": power,
                        "gpu_util_pct": None if util is None else util.gpu,
                        "temperature_c": optional(
                            nv, nv.nvmlDeviceGetTemperature, h, nv.NVML_TEMPERATURE_GPU
                        ),
                        "sm_clock_mhz": optional(
                            nv, nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_SM
                        ),
                    }
                )
                self.ready.set()

                # Account for the time spent querying sensors. Skip missed
                # deadlines rather than polling in bursts to catch up.
                deadline += INTERVAL
                now = time.perf_counter()
                if deadline < now:
                    deadline = now + INTERVAL
                # A stop request can interrupt the wait between samples.
                self.stop.wait(max(0, deadline - now))
        except Exception as error:  # noqa: BLE001 - Propagate worker failures to the caller.
            # The main thread reports errors from the worker on entry or exit.
            self.error = error
        finally:
            # Unblock __enter__ even if the very first power query failed.
            self.ready.set()

    def __enter__(self):
        """Start the worker and wait for the first sample or a startup error."""
        self.thread.start()
        self.ready.wait()
        if self.error is not None:
            self.thread.join()
            raise RuntimeError("NVML sampling failed") from self.error
        return self

    def __exit__(self, exc_type, exc, tb):
        """Finish sampling before the main thread reads or exports the trace."""
        self.stop.set()
        self.thread.join()
        # Preserve any existing exception from the benchmark itself.
        if exc_type is None and self.error is not None:
            raise RuntimeError("NVML sampling failed") from self.error


def integral(samples, field, start, end):
    """Integrate one telemetry field over the exact measurement window."""
    if end <= start:
        raise ValueError("Invalid measurement window")

    # Collect timestamp/value pairs for this sensor only. Two valid readings
    # are the minimum needed to form a trapezoid.
    available = [(s["t_s"], s[field]) for s in samples if s[field] is not None]
    if len(available) < 2:
        return None

    # Transpose the pairs into separate arrays of times and measurements.
    t, y = np.asarray(available, dtype=float).T

    # Require increasing timestamps and measurements on both sides of the
    # window. Otherwise the endpoints would require extrapolation.
    if t[0] > start or t[-1] < end or np.any(np.diff(t) <= 0):
        return None

    # Preserve interior samples and insert each boundary exactly once.
    interior = (t > start) & (t < end)
    times = np.r_[start, t[interior], end]

    # Estimate boundary values by linear interpolation. Interior values stay
    # unchanged. Using actual time intervals accounts for uneven polling.
    values = np.interp(times, t, y)

    # For power in watts and time in seconds, the area is energy in joules.
    return float(np.trapezoid(values, times))


def window_stats(samples, start, end):
    elapsed = end - start
    energy = integral(samples, "power_w", start, end)
    if energy is None or not np.isfinite(energy) or energy < 0:
        raise RuntimeError("Power samples do not cover the measurement window")
    util = integral(samples, "gpu_util_pct", start, end)
    # Include the two bracketing intervals when checking polling gaps.
    t = np.array([s["t_s"] for s in samples])
    gaps = np.diff(t)[(t[:-1] < end) & (t[1:] > start)]
    max_gap = float(gaps.max())
    inside = [s for s in samples if start <= s["t_s"] <= end]

    def limits(field):
        x = [s[field] for s in inside if s[field] is not None]
        return (min(x), max(x)) if x else (None, None)

    temp_min, temp_max = limits("temperature_c")
    clock_min, clock_max = limits("sm_clock_mhz")
    # Large polling gaps flag a run for review; do not silently drop it.
    return {
        "elapsed_s": elapsed,
        "gross_j": energy,
        "mean_power_w": energy / elapsed,
        "mean_gpu_util_pct": None if util is None else util / elapsed,
        "temperature_min_c": temp_min,
        "temperature_max_c": temp_max,
        "sm_clock_min_mhz": clock_min,
        "sm_clock_max_mhz": clock_max,
        "samples_in_window": len(inside),
        "max_poll_gap_s": max_gap,
        "poll_gap_warning": max_gap > 0.5,
    }


def counter_read(nv, handle):
    # A cumulative energy counter is optional. Its readings bracket the main
    # window, but their interval is not identical; retain the timestamps.
    start = time.perf_counter()
    value = optional(nv, nv.nvmlDeviceGetTotalEnergyConsumption, handle)
    return value, (start + time.perf_counter()) / 2


def append_csv(path, rows):
    if not rows:
        return
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)


def save_trace(path, samples, phase, batch, sorter, repeat, start, end):
    # Keep warmup/settling and post-window data as well as in-window samples.
    append_csv(
        path,
        [
            {
                "phase": phase,
                "batch_size": batch,
                "sorter": sorter,
                "repeat": repeat,
                "window_start_s": start,
                "window_end_s": end,
                **s,
            }
            for s in samples
        ],
    )


def measure_idle(nv, handle, device, args, folder, batch, phase):
    torch.cuda.synchronize(device)
    # Fixed settling period is a pilot choice. Review the saved idle trace
    # for stability and extend --idle-settle-seconds when necessary.
    with Telemetry(nv, handle) as monitor:
        time.sleep(args.idle_settle_seconds)
        start = time.perf_counter()
        time.sleep(args.idle_seconds)
        end = time.perf_counter()
        time.sleep(POST_SECONDS)
    save_trace(
        folder / "gpu_telemetry.csv", monitor.samples, phase, batch, "", "", start, end
    )
    return window_stats(monitor.samples, start, end)


def measure_run(
    sort, R, device, nv, handle, args, folder, batch, name, rep, phase="main"
):
    # Sampling covers warmup, the synchronized workload, and the post-window.
    with Telemetry(nv, handle) as monitor:
        warm_up(sort, device, args.warmup_seconds)
        torch.cuda.synchronize(device)
        c0, ct0 = counter_read(nv, handle)
        start, end, result = timed_sort(sort, R, device)
        c1, ct1 = counter_read(nv, handle)
        time.sleep(POST_SECONDS)
    save_trace(
        folder / "gpu_telemetry.csv",
        monitor.samples,
        phase,
        batch,
        name,
        rep,
        start,
        end,
    )
    row = window_stats(monitor.samples, start, end)
    delta = (c1 - c0) / 1000 if c0 is not None and c1 is not None and c1 >= c0 else None
    row.update(
        counter_start_mj=c0,
        counter_end_mj=c1,
        counter_start_s=ct0,
        counter_end_s=ct1,
        counter_interval_s=ct1 - ct0,
        counter_energy_j=delta,
        counter_minus_integral_pct=None
        if delta is None or row["gross_j"] == 0
        else 100 * (delta - row["gross_j"]) / row["gross_j"],
    )
    return start, end, row, result


def derive_metrics(row, idle_before, idle_after):
    # Gross GPU energy is the primary result. Report BOTH idle corrections
    # rather than hiding drift by choosing one baseline or clipping negatives.
    elapsed, count = row["elapsed_s"], row["lists_processed"]
    row.update(
        idle_before_w=idle_before,
        idle_after_w=idle_after,
        gross_j_per_list=row["gross_j"] / count,
        net_before_j_per_list=(row["gross_j"] - idle_before * elapsed) / count,
        net_after_j_per_list=(row["gross_j"] - idle_after * elapsed) / count,
        seconds_per_list=elapsed / count,
    )


def summarize(rows):
    result = []
    for batch, name in sorted({(r["batch_size"], r["sorter"]) for r in rows}):
        group = [r for r in rows if r["batch_size"] == batch and r["sorter"] == name]
        summary = {
            "batch_size": batch,
            "sorter": name,
            "R": group[0]["R"],
            "runs": len(group),
        }
        for field in (
            "seconds_per_list",
            "gross_j_per_list",
            "net_before_j_per_list",
            "net_after_j_per_list",
            "mean_power_w",
            "mean_gpu_util_pct",
            "counter_minus_integral_pct",
        ):
            vals = [r[field] for r in group if r[field] is not None]
            summary.update(
                {
                    field + "_n": len(vals),
                    field + "_median": statistics.median(vals) if vals else None,
                    field + "_min": min(vals) if vals else None,
                    field + "_max": max(vals) if vals else None,
                    field + "_range": max(vals) - min(vals) if vals else None,
                }
            )
        result.append(summary)
    return result


def self_test():
    # These are functional tests on CPU tensors, not a GPU performance test.
    rng = np.random.default_rng(42)
    for n in (2, 4, 8, 16, 32, 64, 128, 256):
        data = np.vstack(
            [rng.permutation(n) for _ in range(5)]
            + [rng.integers(0, 4, size=n) for _ in range(5)]
            + [np.zeros(n, dtype=np.int64)]
        )
        keys = torch.tensor(data, dtype=torch.int64)
        for sort in make_sorters(keys, True).values():
            validate(sort(), reference(data))
            assert np.array_equal(keys.numpy(), data), "Input was modified"
    # A linearly rising power curve has exactly 20 J over [0.5, 1.5].
    samples = [{"t_s": t, "power_w": 10 + 10 * t} for t in (0.0, 1.0, 2.0)]
    assert integral(samples, "power_w", 0.5, 1.5) == 20.0
    assert integral(samples, "power_w", -0.1, 1.5) is None
    print(
        "CPU functional checks passed: all sorters, stable ties, unchanged inputs, integration."
    )


@torch.inference_mode()
def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA-enabled PyTorch installation and NVIDIA GPU are required"
        )
    # The CPU-only self-test needs neither NVML nor an NVIDIA driver.
    import pynvml as nv

    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    base = load_inputs(args.input)
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError("Choose a new, empty GPU output directory")
    nv.nvmlInit()
    metadata_path = folder / "gpu_metadata.json"
    rows = []
    try:
        handle = gpu_handle(nv, device)
        gpu_name = text(nv.nvmlDeviceGetName(handle))
        if gpu_name != "NVIDIA GeForce RTX 4070" and not args.allow_other_gpu:
            raise RuntimeError(
                f"Expected RTX 4070, found {gpu_name}; use --allow-other-gpu for pilots"
            )
        # Check the mandatory power API now; no fabricated CPU-only readings.
        nv.nvmlDeviceGetPowerUsage(handle)
        power_limit = optional(nv, nv.nvmlDeviceGetPowerManagementLimit, handle)
        meta = {
            "completed": False,
            "created_utc": datetime.now(UTC).isoformat(),
            "gpu": gpu_name,
            "gpu_uuid": text(nv.nvmlDeviceGetUUID(handle)),
            "cuda_device": str(device),
            "driver": text(nv.nvmlSystemGetDriverVersion()),
            "gpu_memory_total_bytes": torch.cuda.get_device_properties(
                device
            ).total_memory,
            "torch": str(torch.__version__),
            "torch_cuda_build": torch.version.cuda,
            "numpy": np.__version__,
            "nvml_python_package": version("nvidia-ml-py"),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "power_limit_w": None if power_limit is None else power_limit / 1000,
            "fan_control": args.fan_control,
            "ambient_temperature_c": args.ambient_temperature_c,
            "input_sha256": file_hash(args.input),
            "input_seed": INPUT_SEED,
            "source_sha256": file_hash(__file__),
            "dataset": DATASET,
            "base_list_indices": list(range(BASE_LISTS)),
            "base_list_sha256": hashlib.sha256(
                base.astype("<i8").tobytes()
            ).hexdigest(),
            "list_length": N,
            "batch_sizes": args.batch_sizes,
            "key_dtype": "int64",
            "record_id_dtype": "int64",
            "target_seconds": args.seconds,
            "repeats": args.repeats,
            "warmup_seconds": args.warmup_seconds,
            "idle_seconds": args.idle_seconds,
            "idle_settle_seconds": args.idle_settle_seconds,
            "poll_seconds": INTERVAL,
            "post_seconds": POST_SECONDS,
            "optional_torch_sort": args.include_torch,
            "calibration": [],
            "controls": [],
            "idle": [],
            "timed": "GPU-resident eager PyTorch sorting, Python dispatch, working copies, output allocation, final synchronization",
            "excluded": "Input upload, static network setup, warmup, CPU validation/download, file writing",
            "kernel_geometry": "PyTorch selects launches/blocks/threads; not instrumented in this pilot",
            "synchronization": "CUDA device sync before and after each timed sequence; default stream; no per-batch sync",
            "scope": "NVML device/board telemetry, not wall power or optical hardware; no physical sensor accuracy calibration",
            "limitations": [
                "Repeated 32 input lists, not independent workload samples",
                "Full-matrix Rank materializes a quadratic comparison grid; no custom kernels",
                "NVML utilization measures kernel activity, not SM occupancy",
                "Power sensor averaging and system background load limit accuracy",
                "Counter is optional and its bracketing interval differs slightly from the integral",
                "Fixed idle settling/warmup require reviewing telemetry for stability",
                "Only final output of each timed run is independently checked; all batch inputs checked before timing",
            ],
            "overhead_check_skipped": args.skip_overhead_check,
        }

        def save_metadata():
            metadata_path.write_text(
                json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )

        save_metadata()
        for B in args.batch_sizes:
            data = make_batch(base, B)
            keys = torch.tensor(data, dtype=torch.int64, device=device)
            expected = reference(data)
            sorters = make_sorters(keys, args.include_torch)
            R = {}
            for name, sort in sorters.items():
                validate(sort(), expected)
                R[name], batch_s = calibrate(
                    sort, device, args.seconds, args.warmup_seconds
                )
                meta["calibration"].append(
                    {"batch_size": B, "sorter": name, "R": R[name], "batch_s": batch_s}
                )
                print(
                    f"B={B} {name}: R={R[name]}, estimated batch={batch_s:.6g}s",
                    flush=True,
                )
                if not args.skip_overhead_check:
                    # A separate with/without sampling control at the SAME R.
                    warm_up(sort, device, args.warmup_seconds)
                    a, b, result = timed_sort(sort, R[name], device)
                    validate(result, expected)
                    _, _, control, result = measure_run(
                        sort,
                        R[name],
                        device,
                        nv,
                        handle,
                        args,
                        folder,
                        B,
                        name,
                        0,
                        "overhead_logged",
                    )
                    validate(result, expected)
                    meta["controls"].append(
                        {
                            "batch_size": B,
                            "sorter": name,
                            "R": R[name],
                            "without_logging_s": b - a,
                            "with_logging_s": control["elapsed_s"],
                            "relative_difference": control["elapsed_s"] / (b - a) - 1,
                        }
                    )
                save_metadata()
            idle_before = measure_idle(
                nv, handle, device, args, folder, B, "idle_before"
            )
            meta["idle"].append({"batch_size": B, "phase": "before", **idle_before})
            save_metadata()
            group = []
            # Alternate pair order to reduce systematic heating/order bias.
            schedule = [
                (rep, name)
                for rep in range(1, args.repeats + 1)
                for name in (("bitonic", "rank") if rep % 2 else ("rank", "bitonic"))
            ]
            # Optional library reference is measured after the paired runs.
            if args.include_torch:
                schedule.extend(
                    (rep, "torch_sort") for rep in range(1, args.repeats + 1)
                )
            for rep, name in schedule:
                start, end, measured, result = measure_run(
                    sorters[name],
                    R[name],
                    device,
                    nv,
                    handle,
                    args,
                    folder,
                    B,
                    name,
                    rep,
                )
                validate(result, expected)
                duration_error = measured["elapsed_s"] / args.seconds - 1
                group.append(
                    {
                        "batch_size": B,
                        "sorter": name,
                        "repeat": rep,
                        "R": R[name],
                        "lists_processed": B * R[name],
                        "window_start_s": start,
                        "window_end_s": end,
                        "correct_last_batch": True,
                        "duration_relative_error": duration_error,
                        "duration_warning": abs(duration_error) > 0.2,
                        **measured,
                    }
                )
                print(
                    f"B={B} {name} repeat={rep}: {measured['elapsed_s']:.2f}s, {measured['mean_power_w']:.1f} W",
                    flush=True,
                )
            idle_after = measure_idle(nv, handle, device, args, folder, B, "idle_after")
            meta["idle"].append({"batch_size": B, "phase": "after", **idle_after})
            for row in group:
                derive_metrics(
                    row, idle_before["mean_power_w"], idle_after["mean_power_w"]
                )
            append_csv(folder / "gpu_runs.csv", group)
            rows.extend(group)
            save_metadata()
        append_csv(folder / "gpu_summary.csv", summarize(rows))
        meta.update(
            completed=True, measured_runs=len(rows), configurations=len(summarize(rows))
        )
        save_metadata()
        print(f"Saved {len(rows)} runs in {folder}")
    finally:
        nv.nvmlShutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-test", action="store_true", help="CPU-only functional checks"
    )
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "gpu" / "reproduced",
        help="New or empty destination for the GPU benchmark outputs",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=list(BATCH_SIZES))
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--warmup-seconds", type=float, default=5)
    parser.add_argument("--idle-seconds", type=float, default=10)
    parser.add_argument("--idle-settle-seconds", type=float, default=10)
    parser.add_argument(
        "--include-torch", action="store_true", help="Add stable torch.sort reference"
    )
    parser.add_argument(
        "--skip-overhead-check",
        action="store_true",
        help="For smoke tests only; omit full separate controls",
    )
    parser.add_argument(
        "--allow-other-gpu",
        action="store_true",
        help="Allow a development pilot on another GPU",
    )
    parser.add_argument("--fan-control", default="not recorded")
    parser.add_argument("--ambient-temperature-c", type=float, default=None)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if any(
        not math.isfinite(x) or x <= 0
        for x in (
            args.seconds,
            args.warmup_seconds,
            args.idle_seconds,
            args.idle_settle_seconds,
        )
    ):
        parser.error("All durations must be finite and positive")
    if args.ambient_temperature_c is not None and not math.isfinite(
        args.ambient_temperature_c
    ):
        parser.error("Ambient temperature must be finite")
    if (
        args.repeats < 1
        or min(args.batch_sizes) < 1
        or len(set(args.batch_sizes)) != len(args.batch_sizes)
    ):
        parser.error("Positive repetitions and distinct positive batch sizes required")
    run(args)


if __name__ == "__main__":
    main()
