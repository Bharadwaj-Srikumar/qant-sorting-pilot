"""Run the 288,000-sort noise sweep and save outcomes, accuracy and provenance."""

import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from qant_sorting.comparison import NoisyDifference, validate_keys
from qant_sorting.evaluation import reference_flags, wilson_interval
from qant_sorting.precision import Precision
from qant_sorting.sorters import bitonic_sort, rank_sort

ROOT = Path(__file__).resolve().parents[1]

# Keep the production corpus and trial-level noise streams reproducible.
INPUT_SEED = 20261231
NOISE_MASTER_SEED = 20261231
MASTER_SEED = NOISE_MASTER_SEED  # Original public name.
INPUT_SHA256 = "2c95d1606cf97608f19f254dae514aa414be24d3f140783940fc1bf4ee253049"
REFERENCE = ROOT / "results" / "simulation"
ETA_VALUES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
MAPPINGS = {
    "Pipelined bitonic adaptation": (bitonic_sort, 1),
    "Louri full-matrix rank": (rank_sort, 2),
}


def file_hash(path):
    """Return the SHA-256 fingerprint of a file."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_csv(path, rows):
    """Write dictionaries as CSV rows using the first row's keys as columns."""
    if not rows:
        raise ValueError("Cannot infer CSV columns from an empty record list")

    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare_output_directory(directory, filenames):
    """Create an output directory and reject files that would be overwritten."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)

    # Check whether any of the intended output files already exist.
    existing = [name for name in filenames if (directory / name).exists()]

    # Prevent overwriting previous experimental results.
    if existing:
        raise ValueError(
            "Output files already exist: "
            + ", ".join(existing)
            + ". Choose a different --output-dir."
        )

    return directory


def source_hashes():
    """Return the fingerprint of each Python file in the sorting package."""
    hashes = {}
    # Finds Python files inside qant_sorting and its subfolders.
    # sorted() puts those paths in a predictable order.
    for path in sorted((ROOT / "qant_sorting").rglob("*.py")):
        # Use the same relative path separator on Windows and Linux.
        relative_path = path.relative_to(ROOT).as_posix()
        hashes[relative_path] = file_hash(path)
    return hashes


def evaluate_case(data, precision, eta, sort, seed_context, batch_size):
    """Sort one case and collect per-trial flags, record IDs and diagnostics."""
    # Limit the batch size for Rank Sort because its comparison
    # matrix grows quadratically with the input length.
    if sort is rank_sort:
        # Each input row needs n² comparisons in the Rank matrix.
        n = data.shape[1]
        batch_size = min(batch_size, max(1, 1_000_000 // (n * n)))

    # Initialize counters for aggregating comparison diagnostics.
    totals = dict.fromkeys(NoisyDifference.counter_names, 0)
    flags = []
    indices = []
    first_failure = None

    # Process the dataset in batches to limit memory consumption.
    for start in range(0, len(data), batch_size):
        stop = min(start + batch_size, len(data))
        batch = data[start:stop]

        # Use absolute trial IDs to keep noise generation reproducible
        # and independent of the selected batch size.
        difference = NoisyDifference(
            precision,
            eta=eta,
            seed_context=seed_context,
            trial_ids=range(start, stop),
        )

        # Rank Sort additionally requires a bias for resolving equal keys.
        if sort is rank_sort:
            result = rank_sort(batch, difference, bias_step=precision.delta_in)
        else:
            result = sort(batch, difference)

        # Evaluate each sorting output against the digital reference.
        batch_flags = reference_flags(batch, result)

        # Retain evaluation and original record IDs
        # for subsequent independent quality analysis.
        flags.append(batch_flags)
        indices.append(result[1])

        # Accumulate comparison diagnostics across all batches.
        for name in totals:
            totals[name] += getattr(difference, name)

        # Preserve the first incorrect sorting output as an example
        # for investigating sorting failures.
        if first_failure is None and np.any(~batch_flags[:, 1]):
            i = int(np.flatnonzero(~batch_flags[:, 1])[0])
            first_failure = {
                "trial_index": start + i,
                "input": batch[i].tolist(),
                "output": result[0][i].tolist(),
                "indices": result[1][i].tolist(),
                "valid": bool(batch_flags[i, 0]),
            }
    # Combine the batch results into one complete experimental case.
    return np.concatenate(flags), np.concatenate(indices), totals, first_failure


def run(output_directory, batch_size):
    """Evaluate every saved dataset with both sorters at all six noise levels."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    input_path = ROOT / "data" / "inputs.npz"

    # Verify that the experiment uses the original production corpus.
    # All sorters and noise levels must receive identical input data.
    if file_hash(input_path) != INPUT_SHA256:
        raise ValueError("Input file differs from the production corpus")

    # Keep the retained results separate even if an individual file is missing.
    if Path(output_directory).resolve() in (
        REFERENCE.resolve(),
        REFERENCE.parent.resolve(),
    ):
        raise ValueError("Choose a separate output directory for the new evaluation")

    # Prepare the output directory without overwriting existing results.
    accuracy_file = "simulation_accuracy.csv"
    outcomes_file = "simulation_trial_outcomes.npz"
    metadata_file = "simulation_metadata.json"

    folder = prepare_output_directory(
        output_directory, [accuracy_file, outcomes_file, metadata_file]
    )

    started = time.perf_counter()
    # Keep results from every dataset in the same CSV and NPZ.
    # Collect aggregate results, individual sorting outcomes,
    # and examples of sorting failures separately.
    rows = []
    saved = {}
    failures = []

    # Assign numerical identifiers to the input families for noise generation.
    family_ids = {"distinct": 0, "duplicates_allowed": 1}

    # 1. Load and prepare each of the 24 input datasets.
    with np.load(input_path, allow_pickle=False) as corpus:
        for dataset in corpus.files:
            # Extract the key precision, list length and input family
            # from the dataset name.
            bit_tag, n_tag, family = dataset.split("_", 2)
            bits = int(bit_tag[1:])
            n = int(n_tag[1:])
            family_id = family_ids[family]

            # Use matching key, input and output precision.
            precision = Precision(key_bits=bits, input_bits=bits, output_bits=bits)
            data = validate_keys(corpus[dataset], key_bits=bits)

            # Verify that the actual list length matches the dataset name.
            if data.shape[1] != n:
                raise ValueError(f"List length does not match dataset name: {dataset}")

            trials = len(data)

            # Record the fingerprint of the individual dataset.
            input_hash = hashlib.sha256(data.tobytes()).hexdigest()

            # 2. Evaluate each dataset at all six noise levels
            # using both sorting algorithms.
            for eta in ETA_VALUES:
                # Distinguish noiseless and noisy experimental conditions.
                # All positive noise levels share the same mode ID.
                mode_id = 1 if eta == 0 else 2

                for name, (sort, stream_id) in MAPPINGS.items():
                    # Derive reproducible noise streams from the experimental
                    # configuration and the selected sorting algorithm.
                    # Positive eta values reuse the underlying random draws
                    # while changing the noise magnitude.
                    seed_context = [
                        NOISE_MASTER_SEED,
                        bits,
                        bits,
                        bits,
                        n,
                        family_id,
                        mode_id,
                        stream_id,
                    ]

                    # Execute and evaluate all 1,000 input lists
                    # belonging to the current experimental configuration.
                    flags, indices, totals, first_failure = evaluate_case(
                        data=data,
                        precision=precision,
                        eta=eta,
                        sort=sort,
                        seed_context=seed_context,
                        batch_size=batch_size,
                    )

                    # Construct a unique identifier for the experimental case
                    # to retrieve its saved outputs during quality analysis.
                    noise_tag = "zero" if eta == 0 else f"noise{round(eta * 100):03d}"
                    mapping_tag = "bitonic" if stream_id == 1 else "rank"
                    case = f"{dataset}_{noise_tag}_{mapping_tag}"

                    # 3. Validate the experimental results.

                    # Calculate the theoretical comparison count per list:
                    # Bitonic: N * log2(N) * (log2(N) + 1) / 4
                    # Rank: N², including directed and self-comparisons.
                    m = n.bit_length() - 1
                    pairs_per_list = n * m * (m + 1) // 4 if stream_id == 1 else n * n

                    # Verify that the actual comparison count matches
                    # the expected count across all input lists.
                    if totals["comparisons"] != trials * pairs_per_list:
                        raise AssertionError(f"Unexpected comparison count: {case}")

                    # Every noiseless output must be valid, correct and stable.
                    # This serves as a functional control for both sorters.
                    if eta == 0 and not flags.all():
                        raise AssertionError(f"Noiseless sort failed: {case}")

                    # 4. Preserve individual sorting outcomes.
                    # Save the three evaluation flags and original record IDs
                    # for every trial to enable independent quality analysis.
                    saved[f"{case}_flags"] = flags

                    # Use int16 to reduce storage requirements while supporting
                    # all record IDs and the -1 marker for invalid outputs.
                    saved[f"{case}_indices"] = indices.astype(np.int16)

                    # Retain the first incorrect output as a concrete
                    # example for investigating sorting failures.
                    if first_failure is not None:
                        failures.append({"case": case, **first_failure})

                    # 5. Aggregate the results of the experimental case.

                    # Count valid, correct and stable outputs across all trials.
                    valid, correct, stable = flags.sum(axis=0).tolist()

                    # Calculate the 95% Wilson confidence interval
                    # for the observed whole-list sorting accuracy.
                    low, high = wilson_interval(correct, trials)

                    # Store experimental parameters, quality metrics,
                    # comparison diagnostics and reproducibility information.
                    rows.append(
                        {
                            "dataset": dataset,
                            "mapping": name,
                            "key_bits": bits,
                            "input_bits": precision.input_bits,
                            "output_bits": precision.output_bits,
                            "n": n,
                            "family": family,
                            "eta": eta,
                            "delta_in": precision.delta_in,
                            "delta_out": precision.delta_out,
                            "sigma": eta * precision.delta_out,
                            "trials": trials,
                            "valid_outputs": valid,
                            "correct_sorts": correct,
                            "stable_sorts": stable,
                            "invalid_outputs": trials - valid,
                            "accuracy": correct / trials,
                            "ci95_low": low,
                            "ci95_high": high,
                            "input_seed": INPUT_SEED,
                            "noise_master_seed": NOISE_MASTER_SEED,
                            "seed_context": json.dumps(seed_context),
                            "input_sha256": input_hash,
                            **totals,
                        }
                    )

            print(f"{dataset}: complete", flush=True)
    # 6. Save aggregate results and individual sorting outcomes.
    write_csv(folder / accuracy_file, rows)
    np.savez_compressed(folder / outcomes_file, **saved)

    # Calculate the total number of sorting executions
    # across all experimental configurations.
    executions = sum(row["trials"] for row in rows)

    # 7. Record experimental settings, input and source code fingerprints,
    # software version and failure examples for reproducibility.
    metadata = {
        "revision": "thesis_full_matrix_seed_20261231",
        "rank_algorithm": "Full N*N rank matrix including measured diagonal",
        "rank_bias": "Apply delta_in below the diagonal after output quantization, then sum the threshold votes by column.",
        "hardware_executed": False,
        "sdk_noise_model": False,
        "noise": (
            "Independent Gaussian draws for every directed matrix cell including the diagonal "
            "and between mappings. Positive eta levels share the same random draws. "
            "The noise model assumes no physical calibration."
        ),
        "timing": "Elapsed time covers the simulation and output writing only.",
        "elapsed_seconds": time.perf_counter() - started,
        "comparison_counts_checked": True,
        "noiseless_outputs_valid_correct_stable": True,
        "noiseless_sort_executions": sum(r["trials"] for r in rows if r["eta"] == 0),
        "rows": len(rows),
        "configurations": len(rows),
        "executions": executions,
        "input_master_seed": INPUT_SEED,
        "input_seed": INPUT_SEED,
        "noise_master_seed": NOISE_MASTER_SEED,
        "batch_size": batch_size,
        "eta_values": list(ETA_VALUES),
        "inputs_sha256": INPUT_SHA256,
        "source_sha256": source_hashes(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numpy_version": np.__version__,
        "failure_examples": failures,
    }

    (folder / metadata_file).write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    # Display the final experiment totals for verification.
    print("Cases written:", len(rows))
    print("Arrays saved:", len(saved))
    print("Sorts completed:", executions)


def main(argv=None):
    """Read the command-line options and launch the experiment"""

    # Define the command-line interface for the sorting simulation.
    parser = argparse.ArgumentParser(description="Run the sorting noise evaluation.")

    # Add a separate directory for experimental results.
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REFERENCE / "reproduced",
        help="Folder for the CSV, NPZ, and metadata files.",
    )

    # Allow the batch size to be adjusted according to available memory
    # without changing the experimental configurations or noise streams.
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Number of input lists to process per batch.",
    )

    # Parse the supplied arguments and execute the experiment.
    args = parser.parse_args(argv)
    run(args.output_dir, args.batch_size)


if __name__ == "__main__":
    main()
