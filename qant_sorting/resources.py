"""Count logical work for one input list.

A submission is one request containing up to 'cap' pair operations.
The model batches each Bitonic layer separately and batches Rank's full
comparison grid. Different input lists are not packed into the same request.
The model does not measure hardware time or energy.
"""

import argparse
import json
from pathlib import Path

from qant_sorting.run import ROOT, prepare_output_directory, write_csv

# Use each supported list length once. The fixed comparison schedules do not
# change with key precision, duplicate values, or the simulation's noise level.
LIST_SIZES = (2, 4, 8, 16, 32, 64, 128, 256)
DEFAULT_OUTPUT_DIR = ROOT / "results" / "resources" / "reproduced"

# Assume a PCIe 4.0 x8 link ceiling per direction.
# 16 GT/s per lane * 8 lanes * 128/130 encoding efficiency / 8 bits per byte.
# This excludes protocol overhead and is not measured Q.ANT link bandwidth.
B_PEAK = 16e9 * 8 * (128 / 130) / 8


def counts(n, cap):
    """Count Bitonic layers, pair operations and submissions for one list.

    The list length n must be a power of two and at least 2. The cap limits
    the number of pair operations in a single submission. Return the layer
    count followed by Bitonic and Rank pair counts, then their call counts.
    """

    # The Bitonic network supports powers of two. For a positive integer,
    # n & (n - 1) is zero exactly when its binary form has one set bit.
    if type(n) is not int or n < 2 or (n & (n - 1)) != 0:
        raise ValueError("n must be an integer power of two and at least 2")

    # A submission must be able to contain at least one pair operation.
    if type(cap) is not int or cap < 1:
        raise ValueError("pair cap must be a positive integer")

    # For n = 2**m, bit_length()-1 gives m exactly, without logarithms.
    # Bitonic's stages contain 1, 2, ..., m layers, whose sum is triangular.
    m = n.bit_length() - 1
    layers = m * (m + 1) // 2

    # Each bitonic layer compares disjoint pairs, using every key once.
    pairs_per_layer = n // 2
    bitonic_pairs = layers * pairs_per_layer

    # Rank sort evaluates all directed pairs, including each key
    # against itself. Removing diagonal or reverse pairs changes this model.
    rank_pairs = n * n

    # Later Bitonic layers need earlier results, so each layer is batched
    # separately. Unused capacity cannot be filled with a later layer.
    # Ceiling division (a + b - 1) // b includes a partial final batch.
    calls_per_layer = (pairs_per_layer + cap - 1) // cap
    bitonic_calls = layers * calls_per_layer

    # Rank's pair differences are independent, so batch the whole grid.
    # Host-side rank reduction and output placement are outside this count.
    rank_calls = (rank_pairs + cap - 1) // cap

    return layers, bitonic_pairs, rank_pairs, bitonic_calls, rank_calls


def run(output=None):
    """Write resource counts, capacity sensitivity, and model assumptions.

    Every row describes one input list. The main table uses cap = n*n, so one
    Rank comparison grid fits in a submission and each Bitonic layer fits in
    a submission. The sensitivity table then explores smaller capacities.

    The BF16 payload model counts the linear difference mapping [a, b] [1, -1]^T.
    It excludes host decisions, record routing, and physical transfer overhead.
    """

    # Reuse the existing overwrite protection for this group of output files.
    # No simulation inputs or saved sorting outcomes are needed for formulas.
    output = prepare_output_directory(
        DEFAULT_OUTPUT_DIR if output is None else output,
        (
            "resources_counts.csv",
            "resources_batch_sensitivity.csv",
            "resources_metadata.json",
        ),
    )

    resources = []
    sensitivity = []

    for n in LIST_SIZES:
        # First describe the case where a submission can hold the full Rank
        # grid. Unpack names explicitly so comparisons and calls stay distinct.
        _, bitonic_pairs, rank_pairs, bitonic_calls, rank_calls = counts(n, n * n)
        for name, pairs, calls in (
            ("Bitonic", bitonic_pairs, bitonic_calls),
            ("Rank", rank_pairs, rank_calls),
        ):
            # BF16 stores one value in two bytes. Each pair supplies two
            # inputs and returns one difference. Repeated inputs are counted
            # each time they appear in the packed comparison array.
            feature_bytes = 4 * pairs
            output_bytes = 2 * pairs

            # The difference kernel uses two weights, [1, -1]. This scenario
            # supplies both weights again with each submission (4 bytes per call).
            weight_bytes_reload = 4 * calls
            upload_bytes = feature_bytes + weight_bytes_reload
            download_bytes = output_bytes

            resources.append(
                {
                    "n": n,
                    "mapping": name,
                    "pairs": pairs,
                    "calls": calls,
                    "bf16_feature_bytes": feature_bytes,
                    "weight_bytes_reload": weight_bytes_reload,
                    # This separate column records the one-load alternative.
                    # The payload total below uses the reload scenario only.
                    "weight_bytes_once": 4,
                    "output_bytes": output_bytes,
                    "payload_bytes_reload": upload_bytes + download_bytes,
                    # Perfectly overlapping directions give an optimistic bound.
                    # The algorithm's dependencies may prevent that overlap.
                    "full_duplex_payload_floor_us": (
                        max(upload_bytes, download_bytes) / B_PEAK * 1e6
                    ),
                    # With serialized directions, add both payloads instead.
                    # Neither expression includes computation or call overhead.
                    "serialized_payload_floor_us": (
                        (upload_bytes + download_bytes) / B_PEAK * 1e6
                    ),
                }
            )

        # Explore predeclared capacities. Clamp larger examples to the Rank
        # grid size. A set removes repeats and sorting fixes the row order.
        capacities = sorted(
            {
                1,
                min(8, rank_pairs),
                n // 2,
                min(128, rank_pairs),
                min(1024, rank_pairs),
                rank_pairs,
            }
        )

        for cap in capacities:
            # Pair counts stay the same. Only their grouping into calls changes.
            _, _, _, bitonic_calls, rank_calls = counts(n, cap)
            saved_calls = bitonic_calls - rank_calls
            additional_pairs = rank_pairs - bitonic_pairs

            # In t = calls*a + pairs*tau, Rank offsets its extra pair work
            # only if saved_calls*a > additional_pairs*tau. Here a includes
            # call overhead and weight transfer. Tau includes pair arithmetic
            # and feature/result transfer. The host costs are assumed equal.
            # A blank means Rank saves no calls, so this crossover is absent
            # in the simplified model. It is not a measured runtime verdict.
            threshold = additional_pairs / saved_calls if saved_calls > 0 else ""

            sensitivity.append(
                {
                    "n": n,
                    "pair_cap": cap,
                    "bitonic_calls": bitonic_calls,
                    "rank_calls": rank_calls,
                    "call_saving_for_rank": saved_calls,
                    "additional_rank_pairs": additional_pairs,
                    "overhead_to_pair_time_threshold": threshold,
                    "scope": (
                        "Same effective time per pair; equal/omitted host time "
                        "only for this threshold."
                    ),
                }
            )

    # Write one final table for payload counts and one for capacity sensitivity.
    write_csv(output / "resources_counts.csv", resources)
    write_csv(output / "resources_batch_sensitivity.csv", sensitivity)

    # Keep assumptions with the results so later readers can distinguish
    # logical counts, conditional timing formulas, and hardware measurements.
    metadata = {
        "hardware_executed": False,
        "count_scope": "One input list; no batching across different lists.",
        "list_sizes": list(LIST_SIZES),
        "resource_pair_cap": "n*n for each list length",
        "resource_rows": len(resources),
        "sensitivity_rows": len(sensitivity),
        "payload_model": (
            "BF16: two 2-byte features per pair, one 2-byte result per pair; "
            "two 2-byte weights reloaded per submission. Logical payload only."
        ),
        "peak_link_bytes_per_second": B_PEAK,
        "link_assumption": (
            "PCIe 4.0 x8 coding-rate ceiling per direction; "
            "not a measured effective bandwidth or verified device link."
        ),
        "cap_domain": (
            "Predeclared caps {1, min(8,N*N), N/2, min(128,N*N), "
            "min(1024,N*N), N*N}; application submissions, not device tiles."
        ),
        "bandwidth_domain": "0 < B_eff <= B_peak. No measured link utilization assumed.",
        "model": "t_A = q_A*ell + C_A*t_arithmetic + U_A/B_up + V_A/B_down + h_A",
        "threshold": (
            "a=ell+4/B_up; tau=t_arithmetic+4/B_up+2/B_down. "
            "Rank wins if (q_B-q_R)*a > (C_R-C_B)*tau + h_R-h_B."
        ),
        "threshold_scope": (
            "The CSV ratio assumes equal effective pair time and equal/omitted "
            "host time. Transfer and execution terms are added without overlap."
        ),
        "limitations": (
            "Logical payload only; no measured latency, throughput or energy verdict. "
            "Payload floors exclude protocol, software, arithmetic and host costs."
        ),
    }
    (output / "resources_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("Resource rows written:", len(resources))
    print("Capacity sensitivity rows written:", len(sensitivity))
    print("Saved to:", output)


def main(argv=None):
    """Read the destination folder and generate the resource reports."""
    parser = argparse.ArgumentParser(
        description="Calculate logical sorting resources and capacity sensitivity."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Folder for the two resource CSV files and model metadata.",
    )
    args = parser.parse_args(argv)
    run(args.output_dir)


# Run the reports with `python -m qant_sorting.resources`. Importing counts()
# from this module remains safe and does not create any result files.
if __name__ == "__main__":
    main()
