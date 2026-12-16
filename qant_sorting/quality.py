"""Rescore saved sorting outputs and export quality metrics without rerunning sorts."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import platform
from pathlib import Path

import numpy as np

from qant_sorting.evaluation import prepare_keys, score_saved_order
from qant_sorting.run import (
    ETA_VALUES,
    INPUT_SEED,
    INPUT_SHA256,
    MAPPINGS,
    NOISE_MASTER_SEED,
    ROOT,
    file_hash,
    prepare_output_directory,
    source_hashes,
    write_csv,
)


def statistics(values, prefix):
    """Summarize the finite scores for one metric."""

    # Exclude undefined and non-finite scores from the statistics.
    values = values[np.isfinite(values)]
    # Missing statistics indicate that no scores are defined for this case.
    if values.size == 0:
        return {
            prefix + suffix: None for suffix in ("_mean", "_median", "_min", "_p05")
        }

    # Summarize the average, typical and lower-end quality
    # of the defined scores.
    return {
        prefix + "_mean": float(np.mean(values)),
        prefix + "_median": float(np.median(values)),
        prefix + "_min": float(np.min(values)),
        prefix + "_p05": float(np.quantile(values, 0.05)),
    }


def run(results_dir, output_dir):
    """Evaluate the saved sorting outcomes and generate quality reports."""
    results_dir = Path(results_dir).resolve()

    # 1. Locate and verify the source files.
    inputs = ROOT / "data" / "inputs.npz"
    accuracy = results_dir / "simulation_accuracy.csv"
    outcomes = results_dir / "simulation_trial_outcomes.npz"

    # Record source fingerprints to detect changes during quality analysis.
    sources = (inputs, accuracy, outcomes)
    hashes = {path.name: file_hash(path) for path in sources}
    # Ensure that the evaluation uses the original simulation inputs.
    if hashes["inputs.npz"] != INPUT_SHA256:
        raise ValueError("Input corpus differs from the expected simulation corpus")

    # Prepare the output directory without overwriting existing results.
    output_dir = prepare_output_directory(
        output_dir,
        (
            "quality_summary.csv",
            "quality_recall.csv",
            "quality_distance.csv.gz",
            "quality_metadata.json",
        ),
    )

    # 2. Load the aggregate simulation results.

    # Each CSV row represents one experimental configuration.
    with accuracy.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError("The accuracy CSV contains no cases")

    print("Cases in the CSV:", len(rows))

    expected_members = set()
    case_records = {}

    # Earlier CSVs may use short sorter names instead of the full mapping labels.
    mapping_tags = {"bitonic": "bitonic", "rank": "rank"}
    for label, (_, stream_id) in MAPPINGS.items():
        mapping_tags[label.lower()] = "bitonic" if stream_id == 1 else "rank"

    # Reconstruct the expected NPZ array names from the CSV records.
    for row in rows:
        # Never combine a saved run with another input corpus or noise seed.
        if int(row.get("input_seed", INPUT_SEED)) != INPUT_SEED:
            raise ValueError("The accuracy CSV uses a different input seed")
        if int(row.get("noise_master_seed", NOISE_MASTER_SEED)) != NOISE_MASTER_SEED:
            raise ValueError("The accuracy CSV uses a different noise seed")

        # Identify the corresponding input dataset.
        # Support CSV files with or without an explicit dataset column.
        dataset = row.get("dataset")
        if not dataset:
            dataset = f"b{row['key_bits']}_n{row['n']}_{row['family']}"

        # Reproduce the naming convention used in run.py.
        eta = float(row["eta"])
        if eta not in ETA_VALUES:
            raise ValueError(f"Unknown noise level: {row['eta']}")
        noise_tag = "zero" if eta == 0 else f"noise{round(100 * eta):03d}"

        name = row.get("mapping") or row.get("sorter") or ""
        mapping_tag = mapping_tags.get(name.strip().lower())
        if mapping_tag is None:
            raise ValueError(f"Unknown sorting mapping: {name}")

        case = f"{dataset}_{noise_tag}_{mapping_tag}"
        indices_key = f"{case}_indices"
        flags_key = f"{case}_flags"

        # Prevent the same experimental case from being evaluated twice.
        if indices_key in expected_members:
            raise ValueError(f"Duplicate case in the CSV: {case}")

        expected_members.update([indices_key, flags_key])
        case_records[case] = (dataset, row)

    # Support the column naming conventions of the simulation CSV.
    if "valid_outputs" in rows[0]:
        count_columns = ("trials", "valid_outputs", "correct_sorts", "stable_sorts")
    else:
        count_columns = ("trials", "valid", "correct", "stable")

    # 3. Prepare the containers for the quality analysis.

    # Cache reference information because each dataset is reused
    # across both sorters and all six noise levels.
    prepared_by_dataset = {}
    dataset_hashes = {}

    summaries = []
    recalls = []
    distances = []
    trials_checked = 0

    with (
        np.load(inputs, allow_pickle=False) as corpus,
        np.load(outcomes, allow_pickle=False) as outputs,
    ):
        # Ensure that the archive contains exactly the expected outputs.
        # Comparing the lengths as well as the names detects duplicate arrays.
        if set(outputs.files) != expected_members or len(outputs.files) != len(
            expected_members
        ):
            raise ValueError("Saved output cases do not match the accuracy CSV")

        for case, (dataset, row) in case_records.items():
            # Prepare the stable reference and key-distance histograms
            # only once for each input dataset.
            if dataset not in prepared_by_dataset:
                bit_tag = dataset.split("_", 1)[0]  # For example, "b8".
                bits = int(bit_tag[1:])

                keys = corpus[dataset]
                dataset_hashes[dataset] = hashlib.sha256(keys.tobytes()).hexdigest()
                prepared_by_dataset[dataset] = prepare_keys(keys, bits)

            if (
                row.get("input_sha256", dataset_hashes[dataset])
                != dataset_hashes[dataset]
            ):
                raise ValueError(f"Different input data for case: {case}")

            # 4. Independently evaluate and validate the saved outcomes.
            # Reconstruct and evaluate the sorting outputs from their
            # saved original record IDs without rerunning the sorters.
            saved_ids = outputs[f"{case}_indices"]
            saved_flags = outputs[f"{case}_flags"]
            scores = score_saved_order(prepared_by_dataset[dataset], saved_ids)

            # Verify that the independently calculated evaluation flags
            # match the flags recorded during the original simulation.
            if not np.array_equal(scores["flags"], saved_flags):
                raise ValueError(f"Rescored flags differ from saved flags: {case}")

            valid, correct, stable = scores["flags"].sum(axis=0).tolist()
            rescored_counts = [len(saved_ids), valid, correct, stable]
            csv_counts = [int(row[column]) for column in count_columns]

            if rescored_counts != csv_counts:
                raise ValueError(
                    f"{case}: CSV counts {csv_counts}, "
                    f"rescored counts {rescored_counts}"
                )

            trials_checked += len(saved_ids)

            bit_tag, size_tag, family = dataset.split("_", 2)
            trials = len(saved_ids)

            # 5. Generate the quality summary for the current case.
            # Retain validity and whole-list accuracy alongside the
            # partial quality metrics to avoid misleading interpretations.
            summary = {
                "dataset": dataset,
                "key_bits": int(bit_tag[1:]),
                "n": int(size_tag[1:]),
                "family": family,
                "eta": float(row["eta"]),
                "mapping": case.rsplit("_", 1)[1],
                "trials": trials,
                "valid_outputs": valid,
                "invalid_outputs": trials - valid,
                "correct_sorts": correct,
                "stable_sorts": stable,
                "whole_sort_accuracy": correct / trials,
                "tau_defined_outputs": int(np.isfinite(scores["tau_b"]).sum()),
                "comparable_pairs_valid": int(scores["distance_pairs"].sum()),
                "inverted_pairs_valid": int(scores["distance_inversions"].sum()),
            }

            # Summarize the defined Kendall metrics.
            for metric in ("tau_b", "tau_b_ceiling", "tau_key_normalized"):
                summary.update(statistics(scores[metric], metric))

            # Exclude invalid outputs from inversion statistics.
            valid_mask = scores["flags"][:, 0]
            valid_inversions = scores["inversions"][valid_mask]
            summary.update(statistics(valid_inversions, "inversions_valid"))

            summaries.append(summary)

            # Reuse the experimental parameters to identify the
            # corresponding distance and recall records.
            case_fields = {
                name: summary[name]
                for name in ("dataset", "key_bits", "n", "family", "eta", "mapping")
            }

            # 6. Evaluate inversion rates by key distance.
            for gap, pair_count in enumerate(scores["distance_pairs"]):
                if pair_count == 0:
                    continue

                errors = int(scores["distance_inversions"][gap])

                # Calculate the fraction of incorrectly ordered pairs
                # among all available pairs at this key distance.
                distances.append(
                    {
                        **case_fields,
                        "key_distance": gap,
                        "valid_outputs": valid,
                        "pairs_at_distance": int(pair_count),
                        "inverted_pairs": errors,
                        "inversion_rate": errors / int(pair_count),
                    }
                )

            # 7. Summarize the top-k selection quality.
            for k, variants in scores["recall"].items():
                recall = {
                    **case_fields,
                    "k": k,
                    "selection": "largest",
                    "full_set_control": k == summary["n"],
                    "trials": trials,
                    "valid_outputs": valid,
                    "invalid_outputs": trials - valid,
                }

                # Evaluate both stable-ID and tie-neutral recall.
                for variant, values in variants.items():
                    # Conditional recall considers only valid outputs.
                    finite = values[np.isfinite(values)]

                    recall[f"{variant}_mean_valid"] = (
                        float(finite.mean()) if finite.size else None
                    )
                    recall[f"{variant}_min_valid"] = (
                        float(finite.min()) if finite.size else None
                    )
                    # Include invalid outputs as zero utility to measure
                    # selection quality across all sorting executions.
                    recall[f"{variant}_mean_all_invalid_zero"] = float(
                        np.nansum(values) / trials
                    )

                recalls.append(recall)

    # 8. Save quality reports and document the validation results.
    # Verify the original source files before writing any reports.
    for path in sources:
        if file_hash(path) != hashes[path.name]:
            raise ValueError(f"Source changed during quality analysis: {path.name}")

    distance_columns = [
        "dataset",
        "key_bits",
        "n",
        "family",
        "eta",
        "mapping",
        "key_distance",
        "valid_outputs",
        "pairs_at_distance",
        "inverted_pairs",
        "inversion_rate",
    ]

    distance_path = output_dir / "quality_distance.csv.gz"

    # Compress the large key-distance report to reduce storage usage.
    # Fixed gzip metadata improves byte-level reproducibility.
    with (
        distance_path.open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text,
    ):
        writer = csv.DictWriter(text, fieldnames=distance_columns)
        writer.writeheader()
        writer.writerows(distances)

    print("Quality distance rows written:", len(distances))
    print("Datasets prepared:", len(prepared_by_dataset))
    print("Cases with matching CSV totals:", len(case_records))
    print("Trials with matching flags:", trials_checked)

    write_csv(output_dir / "quality_summary.csv", summaries)
    print("Quality summary rows written:", len(summaries))
    write_csv(output_dir / "quality_recall.csv", recalls)
    print("Quality recall rows written:", len(recalls))

    # Record the completed validation checks and output record counts.
    validation = {
        "evaluated_cases": len(summaries),
        "evaluated_outputs": trials_checked,
        "complete_coverage": True,
        "saved_flags_and_counts_reproduced": True,
        "summary_rows": len(summaries),
        "recall_rows": len(recalls),
        "distance_rows": len(distances),
        "new_sorter_executions": 0,
    }

    # Document the source files, evaluation code, software environment
    # and metric definitions to support experimental reproducibility.
    metadata = {
        "results_directory": (
            results_dir.relative_to(ROOT).as_posix()
            if results_dir.is_relative_to(ROOT)
            else str(results_dir)
        ),
        "input_seed": INPUT_SEED,
        "noise_master_seed": NOISE_MASTER_SEED,
        "source_sha256": hashes,
        "evaluation_code_sha256": source_hashes(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "kendall": (
            "Tau-b compares input keys with their output positions. "
            "For M unequal pairs, C total pairs and I inversions, the ceiling "
            "is sqrt(M/C) and tau_key_normalized is 1 - 2*I/M."
        ),
        "distances": "Unequal-key pairs in valid outputs, grouped by absolute key gap.",
        "recall": (
            "Largest k keys, scored using stable-ID and tie-neutral recall. "
            "The k=N control checks record preservation."
        ),
        "invalid_policy": (
            "Invalid outputs have undefined conditional quality. "
            "The all-trial recall mean assigns them zero."
        ),
        "coverage": "All cases in the selected CSV and output archive are scored.",
        "scope": "All noise levels and sorting algorithms use the same synthetic inputs.",
        "validation": validation,
    }

    # Save the metadata without allowing non-standard JSON NaN values.
    metadata_path = output_dir / "quality_metadata.json"

    metadata_path.write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(validation, indent=2))
    print("Metadata saved to:", metadata_path)


def main(argv=None):
    """Score the saved sorting outputs and write the quality reports."""
    parser = argparse.ArgumentParser(description="Score saved sorting outputs.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "results" / "simulation",
        help="Folder containing the simulation accuracy CSV and trial outcomes NPZ.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "quality" / "reproduced",
        help="Folder for the quality reports and validation metadata.",
    )
    args = parser.parse_args(argv)
    run(args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
