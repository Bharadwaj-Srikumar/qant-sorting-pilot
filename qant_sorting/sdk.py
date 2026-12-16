"""Validate both sorter mappings through the Q.ANT SDK CPU backend.

The SDK evaluates normalized pair differences. The host sorters make decisions,
break ties, sum ranks and route records. The counters describe logical API
payloads. This software integration check does not measure NPU hardware.
"""

import argparse
import json
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np

from qant_sorting.comparison import validate_keys
from qant_sorting.evaluation import reference_flags
from qant_sorting.run import (
    INPUT_SEED,
    INPUT_SHA256,
    ROOT,
    file_hash,
    prepare_output_directory,
    source_hashes,
    write_csv,
)
from qant_sorting.sorters import bitonic_sort, rank_sort

DEFAULT_OUTPUT_DIR = ROOT / "results" / "sdk" / "reproduced"


def _load_sdk():
    """Import the SDK and its BF16 type when the integration is actually used."""
    # Delaying these imports lets --help explain the command even when this
    # optional SDK has not yet been installed in the current environment.
    import qant_native_computing_toolkit as qant
    from ml_dtypes import bfloat16

    return qant, bfloat16


@dataclass
class CallCounts:
    """Count successful SDK calls, evaluated pairs, and logical array bytes.

    We count the weights on every call. These counts exclude physical bus
    traffic and device memory allocation.
    """

    api_calls: int = 0
    pair_differences: int = 0
    feature_bytes: int = 0
    weight_bytes: int = 0
    output_bytes: int = 0


class SdkDifference:
    """Provide difference(a, b) to the sorters using the SDK's linear operation."""

    def __init__(self, key_bits, device_id=0):
        """Set normalization, device selection, fixed weights, and fresh counters."""
        if key_bits not in (4, 8):
            raise ValueError("This SDK control supports 4-bit and 8-bit keys only")
        self.device_id = device_id
        self.denominator = 2**key_bits
        self._qant, self._bfloat16 = _load_sdk()

        # A feature row [a / 2**bits, b / 2**bits] and weights [1, -1]
        # implement the normalized difference (a - b) / 2**bits.
        # The SDK represents one output channel as a weight matrix of shape (1, 2).
        self.weights = np.array([[1, -1]], dtype=self._bfloat16)
        self.counts = CallCounts()

    def __call__(self, a, b):
        """Evaluate every supplied pair and return the original pair-array shape."""
        if a.shape != b.shape:
            raise ValueError("The two pair arrays must have the same shape")

        # Flatten the trial/pair axes into SDK rows. Each row has two features.
        # BF16 is the SDK interface type. key_bits describes the input domain.
        features = np.empty((a.size, 2), dtype=self._bfloat16)
        features[:, 0] = a.ravel() / self.denominator
        features[:, 1] = b.ravel() / self.denominator
        result = self._qant.native.linear_fprop(features, self.weights, self.device_id)
        if result.shape != (a.size, 1) or result.dtype != np.dtype(self._bfloat16):
            raise AssertionError("Unexpected SDK output shape or dtype")

        # Count only successful calls. The same two weights contribute four
        # logical bytes each time, regardless of possible internal SDK reuse.
        counts = self.counts
        counts.api_calls += 1
        counts.pair_differences += a.size
        counts.feature_bytes += features.nbytes
        counts.weight_bytes += self.weights.nbytes
        counts.output_bytes += result.nbytes

        # Return ordinary NumPy floats in the shape expected by the sorter.
        # This conversion preserves the returned BF16 values exactly.
        return result.astype(np.float32).reshape(a.shape)


def backend_identity():
    """Read the SDK version and the backend identifier exposed by its driver."""
    qant, _ = _load_sdk()
    return {
        "sdk_version": qant.__version__,
        "driver_info": qant.info.get_driver_info(),
    }


def run(output_directory):
    """Check every key pair, run both sorters on the corpus, and save three files."""
    # Package installation alone does not identify the active backend. Require
    # the version and CPU implementation used by this integration experiment.
    identity = backend_identity()
    if identity["sdk_version"] != "2.3.1" or not identity["driver_info"].startswith(
        "cpu-backend;"
    ):
        raise RuntimeError("This control requires the official 2.3.1 CPU backend")

    input_path = ROOT / "data" / "inputs.npz"
    input_sha = file_hash(input_path)
    if input_sha != INPUT_SHA256:
        raise ValueError("Input archive differs from the registered thesis corpus")

    filenames = ("sdk_accuracy.csv", "sdk_trial_outcomes.npz", "sdk_metadata.json")
    output = prepare_output_directory(output_directory, filenames)
    before = source_hashes()

    # Record the packages actually used, including dependencies resolved by pip.
    dependency_versions = {
        name: package_version(name)
        for name in (
            "qant-native-computing-toolkit",
            "numpy",
            "ml-dtypes",
            "cffi",
            "pycparser",
        )
    }

    # Exhaustive pair checks cover ties and both comparison directions. Signed
    # arrays keep the reference subtraction safe from unsigned integer wraparound.
    # These small power-of-two-scaled differences are exactly representable here,
    # so exact equality is appropriate. Fresh adapters keep these calls separate
    # from the counters subsequently reported for complete sorting executions.
    checked_pairs = {}
    for bits in (4, 8):
        keys = np.arange(2**bits, dtype=np.int64)
        a, b = np.meshgrid(keys, keys, indexing="ij")
        np.testing.assert_array_equal(SdkDifference(bits)(a, b), (a - b) / 2**bits)
        checked_pairs[str(bits)] = a.size
        print(f"{bits}-bit pairs verified: {a.size}", flush=True)

    rows, outcomes = [], {}
    with np.load(input_path, allow_pickle=False) as corpus:
        if len(corpus.files) != 24:
            raise ValueError("Expected 24 thesis datasets")

        for dataset in corpus.files:
            bit_tag, n_tag, family = dataset.split("_", 2)
            bits, n = int(bit_tag[1:]), int(n_tag[1:])
            data = validate_keys(corpus[dataset], key_bits=bits)
            if data.shape != (1000, n):
                raise ValueError(f"Unexpected dataset shape: {dataset}")

            # Limit the rank matrix to at most one million pair cells per batch.
            # Both mappings use this same batch size. It affects API submissions
            # and memory use, while every list still receives a complete sort.
            batch_size = min(64, max(1, 1_000_000 // (n * n)))
            for name in ("bitonic", "rank"):
                flag_batches, index_batches = [], []
                difference = SdkDifference(bits)
                for start in range(0, len(data), batch_size):
                    batch = data[start : start + batch_size]
                    if name == "rank":
                        # The host applies a one-key-step threshold below the
                        # diagonal, sums each column and places records by rank.
                        result = rank_sort(batch, difference, bias_step=2.0 ** (-bits))
                    else:
                        result = bitonic_sort(batch, difference)

                    # Check record preservation, ascending order, and stable ties
                    # using the evaluator already shared with the simulation.
                    flag_batches.append(reference_flags(batch, result))
                    index_batches.append(result[1])

                flags = np.concatenate(flag_batches)
                indices = np.concatenate(index_batches).astype(np.int16)
                case = f"{dataset}_sdk_cpu_{name}"
                if not flags.all():
                    raise AssertionError(
                        f"SDK output failed stable-sorting checks: {case}"
                    )

                # Count logical comparisons separately from SDK submissions.
                # Bitonic submits once per layer in each trial batch. Rank
                # submits the entire N*N grid, including its diagonal, at once.
                m = n.bit_length() - 1
                layers = m * (m + 1) // 2
                pairs_per_list = n * layers // 2 if name == "bitonic" else n * n
                trial_batches = (len(data) + batch_size - 1) // batch_size
                expected_calls = trial_batches * (layers if name == "bitonic" else 1)
                counts = difference.counts
                if counts.pair_differences != len(data) * pairs_per_list:
                    raise AssertionError(f"Unexpected SDK pair count: {case}")
                if counts.api_calls != expected_calls:
                    raise AssertionError(f"Unexpected SDK API call count: {case}")

                outcomes[f"{case}_flags"] = flags
                outcomes[f"{case}_indices"] = indices
                valid, correct, stable = flags.sum(axis=0).tolist()
                rows.append(
                    {
                        "dataset": dataset,
                        "mapping": name,
                        "key_bits": bits,
                        "n": n,
                        "family": family,
                        "trials": len(data),
                        "valid_outputs": valid,
                        "correct_sorts": correct,
                        "stable_sorts": stable,
                        "pair_differences": counts.pair_differences,
                        "api_calls_batched_trials": counts.api_calls,
                        "logical_payload_bytes": (
                            counts.feature_bytes
                            + counts.weight_bytes
                            + counts.output_bytes
                        ),
                        "trial_batch_size": batch_size,
                    }
                )
            print(f"{dataset}: SDK CPU verified", flush=True)

    # Save the summary in CSV, per-trial flags and IDs in NPZ, and run metadata in JSON.
    write_csv(output / "sdk_accuracy.csv", rows)
    np.savez_compressed(output / "sdk_trial_outcomes.npz", **outcomes)
    metadata = {
        **identity,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependency_versions": dependency_versions,
        "input_seed": INPUT_SEED,
        "inputs_sha256": input_sha,
        "configurations": len(rows),
        "executions": sum(row["trials"] for row in rows),
        "outcome_arrays": len(outcomes),
        "exhaustive_pair_counts": checked_pairs,
        "all_outputs_valid_correct_stable": True,
        "pair_and_api_counts_checked": True,
        "hardware_executed": False,
        "added_noise": False,
        "extra_quantizer": False,
        "sdk_dtype": "bfloat16",
        "rank": (
            "The SDK computes all N*N differences including the diagonal. "
            "The host uses a one-key-step threshold below the diagonal and "
            "zero elsewhere, then sums column votes and subtracts one."
        ),
        "logical_payload_rule": (
            "Count two BF16 features and one BF16 output per pair and "
            "two BF16 weights per API call."
        ),
        "scope": (
            "CPU software integration only. The hardware_executed flag refers "
            "to physical Q.ANT NPU execution. No NPU timing, optical noise, "
            "energy or physical bus traffic is measured."
        ),
        "source_sha256": before,
        "outputs_sha256": file_hash(output / "sdk_trial_outcomes.npz"),
    }
    (output / "sdk_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("SDK cases written:", len(rows))
    print("Arrays saved:", len(outcomes))
    print(f"Verified {metadata['executions']:,} complete SDK CPU sorts.")
    print("Saved to:", output)


def main(argv=None):
    """Read the destination and launch the SDK CPU integration experiment."""
    parser = argparse.ArgumentParser(
        description="Validate both sorting mappings through the Q.ANT CPU SDK."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Folder for the SDK CSV, NPZ, and metadata files.",
    )
    args = parser.parse_args(argv)
    run(args.output_dir)


if __name__ == "__main__":
    main()
