"""Measure the runtime of a conventional stable NumPy sort on the thesis corpus.

This CPU baseline benchmarks one digital implementation. It does not time the
Bitonic and Rank implementations separately or call the Q.ANT SDK.
"""

import argparse
import json
import math
import os
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from qant_sorting.run import INPUT_SEED, INPUT_SHA256, ROOT, file_hash, write_csv

INPUT = ROOT / "data" / "inputs.npz"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "cpu" / "reproduced"
REPEATS = 9
WARMUPS = 2
TARGET_MS = 15.0

# Keep the reference benchmark's experimental settings. Each batch size
# divides the 1000 lists in a dataset, so every batch has the same size.
BATCH_SIZES = (1, 10, 100, 1000)
DTYPES = ("uint8", "int64")


def stable_sort(data):
    """Sort each row stably and return (sorted_values, original_indices).

    The input is not modified, so repeated calls always sort the original
    lists.
    """
    # Returning indices preserves record identity.
    # Equal keys retain their original order through kind="stable".
    indices = np.argsort(data, axis=-1, kind="stable")

    # Include gathering the sorted values in the task being benchmarked.
    # Timing argsort alone would measure only the ordering of record indices.
    values = np.take_along_axis(data, indices, axis=-1)

    return values, indices


def validate_sort(data, values, indices):
    """Check the complete stable-sorting contract before measuring runtime.

    Validation is outside the timing interval. A successful check returns
    None. A failed check raises an error and stops the benchmark.
    """

    n = data.shape[-1]
    if values.shape != data.shape or indices.shape != data.shape:
        raise AssertionError("Wrong output shape")

    # Every original record must appear exactly once in its own output list.
    # Check this before using the indices to retrieve any input values.
    if not np.all(np.sort(indices, axis=-1) == np.arange(n)):
        raise AssertionError("Output is not a record permutation")
    if not np.array_equal(values, np.take_along_axis(data, indices, axis=-1)):
        raise AssertionError("Values and record indices disagree")

    # Check ascending order and verify that equal keys retain their original
    # relative order, represented by increasing original indices.
    if np.any(values[..., 1:] < values[..., :-1]):
        raise AssertionError("Keys are not sorted")
    tied = values[..., 1:] == values[..., :-1]
    if np.any(tied & (indices[..., 1:] <= indices[..., :-1])):
        raise AssertionError("Stable tie order was not preserved")


def measure(batches, passes):
    """Return seconds spent sorting every prepared batch for each pass.

    One pass processes all 1000 lists of the current dataset. The timer
    includes the Python loops, NumPy calls, and creation/disposal of outputs.
    Loading, conversion, batch creation, and validation happen beforehand.
    """

    start = time.perf_counter_ns()

    for _ in range(passes):
        for batch in batches:
            stable_sort(batch)

    return (time.perf_counter_ns() - start) * 1e-9


def cpu_model():
    """Record the CPU identifier available on the current operating system."""
    # Linux often exposes a model name here. Fall back to Python's platform
    # information if that field or /proc/cpuinfo is unavailable.
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def run(output):
    """Validate the corpus, benchmark every configuration, and save four files."""
    # Check the same archive and expected hash used by the noise simulation.
    input_sha = file_hash(INPUT)
    if input_sha != INPUT_SHA256:
        raise ValueError("Input archive differs from the registered thesis corpus")

    # Keep the four files from this benchmark together in an empty folder.
    # This prevents mixing measurements from different benchmark executions.
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(
            "CPU baseline output directory must be empty. Choose a different --output-dir."
        )

    cases = []
    input_arrays = 0
    validated_dtype_cases = 0

    with np.load(INPUT, allow_pickle=False) as corpus:
        dataset_count = len(corpus.files)
        if dataset_count != 24:
            raise ValueError("Expected 24 thesis datasets")

        for name in sorted(corpus.files):
            bit_tag, n_tag, family = name.split("_", 2)
            bits, n = int(bit_tag[1:]), int(n_tag[1:])
            original = np.asarray(corpus[name])

            # Confirm the stored shape and value domain before converting
            # storage types. A narrowing conversion must not hide bad inputs.
            if original.shape != (1000, n) or original.dtype.kind not in "iu":
                raise ValueError(f"Unexpected dataset schema: {name}")
            if np.any(original < 0) or np.any(original >= 2**bits):
                raise ValueError(f"Key outside the {bits}-bit range: {name}")
            input_arrays += len(original)

            for dtype in DTYPES:
                # Storage width is separate from key precision. Both versions
                # must represent exactly the same 4-bit or 8-bit key values.
                data = np.ascontiguousarray(original, dtype=dtype)
                if not np.array_equal(data, original):
                    raise ValueError(f"Dtype conversion changed values: {name}")

                validate_sort(data, *stable_sort(data))
                validated_dtype_cases += 1
                data.flags.writeable = False

                for batch_size in BATCH_SIZES:
                    # The per-array normalization below assumes full batches.
                    # Reject batch sizes that leave a shorter final batch.
                    if batch_size <= 0 or len(data) % batch_size:
                        raise ValueError(
                            "Batch size must be a positive divisor of the number of lists"
                        )
                    batches = tuple(
                        data[i : i + batch_size]
                        for i in range(0, len(data), batch_size)
                    )
                    cases.append((name, bits, n, family, dtype, batch_size, batches))

    samples, summary = [], []
    started = time.perf_counter()

    for name, bits, n, family, dtype, batch_size, batches in cases:
        # Warm up this configuration before calibration. These calls are not
        # included among the nine recorded measurements in samples.csv.
        for _ in range(WARMUPS):
            measure(batches, 1)

        # Estimate how many passes over this dataset make one timing sample
        # roughly 15 ms long. Always include a full pass, even if it takes longer.
        calibration = measure(batches, 1)
        passes = max(1, math.ceil((TARGET_MS / 1000) / max(calibration, 1e-9)))
        times = []

        for repeat in range(REPEATS):
            elapsed = measure(batches, passes)
            mean_batch_s = elapsed / (passes * len(batches))
            times.append(mean_batch_s)
            samples.append(
                {
                    "dataset": name,
                    "storage_dtype": dtype,
                    "batch_size": batch_size,
                    "repeat": repeat,
                    "passes": passes,
                    "elapsed_s": elapsed,
                    "mean_batch_s": mean_batch_s,
                }
            )

        # Summarize the nine mean batch times. The relative IQR records spread
        # between repeats. It is not a confidence interval or accuracy proof.
        q25, median, q75 = np.quantile(times, [0.25, 0.50, 0.75])
        summary.append(
            {
                "dataset": name,
                "key_bits": bits,
                "n": n,
                "family": family,
                "storage_dtype": dtype,
                "batch_size": batch_size,
                "median_batch_s": float(median),
                "relative_iqr": float((q75 - q25) / median),
                # Dividing a batch time gives amortized time per list. For a batch
                # of many lists, this is not isolated single-request latency.
                "amortized_s_per_array": float(median / batch_size),
                "arrays_per_s": float(batch_size / median),
                "keys_per_s": float(batch_size * n / median),
            }
        )

    write_csv(output / "summary.csv", summary)
    write_csv(output / "samples.csv", samples)

    validation = {
        "all_passed": True,
        "datasets": dataset_count,
        # Count each stored list once, even when two lists contain identical keys.
        "input_arrays": input_arrays,
        "validated_dataset_dtype_combinations": validated_dtype_cases,
        "stable_sort_verified": True,
        "input_sha256": input_sha,
    }
    (output / "validation.json").write_text(
        json.dumps(validation, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # Keep machine, software, corpus, and implementation information with the
    # timings so a later run can be compared under the same conditions.
    quota = Path("/sys/fs/cgroup/cpu.max")
    metadata = {
        "run_id": output.name,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "cpu_model": cpu_model(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "logical_cpus_visible": os.cpu_count(),
        "cgroup_cpu_max": quota.read_text().strip() if quota.exists() else None,
        "input_seed": INPUT_SEED,
        "input_sha256": input_sha,
        "source_sha256": file_hash(Path(__file__)),
        "shared_helpers_sha256": file_hash(ROOT / "qant_sorting" / "run.py"),
        "baseline": "NumPy stable argsort + take_along_axis",
        "batch_sizes": BATCH_SIZES,
        "storage_dtypes": DTYPES,
        "repeats": REPEATS,
        "warmups": WARMUPS,
        "target_ms": TARGET_MS,
        "configurations": len(summary),
        "timing_samples": len(samples),
        "benchmark_elapsed_s": time.perf_counter() - started,
        "benchmark_elapsed_scope": (
            "Overall phase including warmups, calibration, recorded samples, "
            "aggregation, CSV/validation export and machine information lookup."
        ),
        "timed": (
            "Stable argsort, index/output allocation, value gathering, "
            "Python loops/calls, and temporary output disposal."
        ),
        "excluded": "File loading, dtype conversion, batch creation, validation and result writing.",
        "limitations": [
            "Platform-specific NumPy baseline on a repeatedly used in-memory corpus.",
            "Per-array time is amortized over a batch and repeated dataset passes.",
            "No GPU, NPU, energy or photonic speedup measurement.",
        ],
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("CPU configurations written:", len(summary))
    print("Timing samples written:", len(samples))
    print("Input arrays checked:", input_arrays)
    print("Saved to:", output)


def main(argv=None):
    """Read the destination and run the complete CPU reference benchmark."""
    parser = argparse.ArgumentParser(
        description="Benchmark a stable NumPy CPU sort on the fixed thesis corpus."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Empty folder for timing samples, summaries, validation and metadata.",
    )
    args = parser.parse_args(argv)
    run(args.output_dir)


# Importing stable_sort() for a small example does not start the benchmark.
if __name__ == "__main__":
    main()
