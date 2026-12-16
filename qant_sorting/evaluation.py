"""Check sorting results and score saved orders against a stable reference."""

import math
from dataclasses import dataclass

import numpy as np


def reference_flags(data, result):
    """Evaluate the validity, correctness and stability of each sorting output."""
    values, indices, reported_valid = result
    n = data.shape[1]

    # Verify that every original record appears exactly once.
    permutation = np.all(np.sort(indices, axis=1) == np.arange(n), axis=1)

    # Prevent invalid indices from accessing positions outside the input array.
    safe_indices = np.clip(indices, 0, n - 1)
    # Verify that each output key still belongs to its original record ID.
    original_values = np.take_along_axis(data, safe_indices, axis=1)
    records_preserved = np.all(values == original_values, axis=1)

    # An output is valid only if all original records are preserved.
    valid = reported_valid & permutation & records_preserved

    # A correct output must be valid and sorted in ascending order.
    correct = valid & np.all(values[:, :-1] <= values[:, 1:], axis=1)

    # For adjacent equal keys, verify that the original IDs increase.
    different_keys = values[:, :-1] != values[:, 1:]
    increasing_ids = indices[:, :-1] < indices[:, 1:]
    stable_ties = np.all(different_keys | increasing_ids, axis=1)

    # A stable output is correctly sorted and preserves the order of equal keys.
    stable = correct & stable_ties

    # Return the three evaluation flags for every input list.
    return np.stack((valid, correct, stable), axis=1)


def wilson_interval(successes, trials):
    """Return the lower and upper 95% Wilson bounds for the success rate."""
    # Critical value of the standard normal distribution
    # for a two-sided 95% confidence interval.
    z = 1.959963984540054

    # Observed proportion of successful sorting executions.
    p = successes / trials

    # Adjust the interval for the finite sample size.
    denominator = 1 + z**2 / trials
    # Adjust the center of the interval based on sample size.
    midpoint = (p + z**2 / (2 * trials)) / denominator
    # Calculate the margin of uncertainty around the adjusted center.
    half_width = (
        z * math.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denominator
    )

    # Ensure that the confidence limits remain between 0 and 1.
    lower = max(0.0, midpoint - half_width)
    upper = min(1.0, midpoint + half_width)
    return lower, upper


@dataclass
class PreparedKeys:
    """Reference data used to evaluate a batch of input lists."""

    data: np.ndarray
    expected_order: np.ndarray  # Stable reference order of original IDs.
    sorted_keys: np.ndarray  # Correctly sorted reference keys.
    distances: np.ndarray  # Pair counts grouped by absolute key distance.
    left: np.ndarray  # First indices of unique unordered pairs.
    right: np.ndarray  # Second indices of unique unordered pairs.
    levels: int  # Number of possible key values.


def prepare_keys(data, bits):
    """Prepare a stable reference and pair counts for repeated scoring."""
    data = np.asarray(data)

    if bits not in (4, 8) or data.ndim != 2 or 0 in data.shape:
        raise ValueError("Expected a nonempty 2-D 4/8-bit key corpus")
    if data.dtype.kind not in "iu" or np.any(data < 0) or np.any(data >= 2**bits):
        raise ValueError("Keys must be integers within the declared range")

    # Use a signed integer type to prevent unsigned subtraction errors.
    data = data.astype(np.int16)

    n = data.shape[1]
    levels = 2**bits

    # Generate every unordered pair exactly once,
    # excluding self-comparisons.
    left, right = np.triu_indices(n, k=1)

    # For n = 4, every pair of positions (i, j) with i < j appears once.
    # left  = [0, 0, 0, 1, 1, 2]
    # right = [1, 2, 3, 2, 3, 3]

    # Store the number of pairs at each possible key distance per list.
    distances = np.zeros((len(data), levels), dtype=np.int64)

    # Process lists in batches to limit temporary memory usage.
    for start in range(0, len(data), 32):
        batch = data[start : start + 32]

        # Calculate absolute differences between all unique key pairs.
        gaps = np.abs(batch[:, left] - batch[:, right]).astype(np.int32)

        # Assign each list its own range of histogram indices.
        row_offsets = np.arange(len(batch), dtype=np.int32)[:, None] * levels
        encoded = gaps + row_offsets

        # Count key distances for all lists in the batch using a single
        # bincount operation.
        counts = np.bincount(encoded.ravel(), minlength=len(batch) * levels)
        distances[start : start + len(batch)] = counts.reshape(len(batch), levels)

    # Generate the stable digital reference for evaluating sorting outputs.
    order = np.argsort(data, axis=1, kind="stable")
    sorted_keys = np.take_along_axis(data, order, axis=1)

    return PreparedKeys(data, order, sorted_keys, distances, left, right, levels)


def selected_k(n):
    """Return the top-k cutoffs that fit a list of length n."""
    return sorted({k for k in (1, 5, 10, 32, n) if k <= n})


def score_saved_order(prepared, indices, ks=None):
    """Evaluate the quality of saved sorting outputs without rerunning the sorters."""
    data = prepared.data
    indices = np.asarray(indices)
    trials, n = data.shape

    if indices.shape != data.shape or indices.dtype.kind not in "iu":
        raise ValueError("Saved IDs must be an integer array matching the input shape")

    ks = selected_k(n) if ks is None else list(ks)
    if not ks or any(
        not isinstance(k, (int, np.integer)) or not 1 <= k <= n for k in ks
    ):
        raise ValueError("Recall cutoffs must lie between 1 and N")

    # 1. Identify valid permutations of the original record IDs.
    valid = np.all(np.sort(indices, axis=1) == np.arange(n), axis=1)
    valid_rows = np.flatnonzero(valid)

    # Reconstruct the output keys from the saved original IDs.
    order = indices[valid]
    values = np.take_along_axis(data[valid], order, axis=1)

    # 2. Compare valid outputs against the stable digital reference.
    # Invalid outputs remain incorrect and unstable.
    correct = np.zeros(trials, dtype=bool)
    stable = np.zeros(trials, dtype=bool)

    correct[valid] = np.all(values == prepared.sorted_keys[valid], axis=1)
    stable[valid] = np.all(order == prepared.expected_order[valid], axis=1)

    flags = np.column_stack((valid, correct, stable))

    # 3. Count inversions in valid outputs.
    # Invalid outputs retain -1 because the inversion count is undefined.
    inversions = np.full(trials, -1, dtype=np.int64)
    inversions[valid] = 0

    inverted_by_gap = np.zeros(prepared.levels, dtype=np.int64)

    # Only incorrectly sorted valid outputs require inversion counting.
    unsorted = np.flatnonzero(~correct[valid])

    # Process lists in batches to limit temporary memory usage.
    for start in range(0, len(unsorted), 32):
        local = unsorted[start : start + 32]
        batch = values[local]

        # A positive difference indicates that a larger key
        # incorrectly appears before a smaller key.
        difference = batch[:, prepared.left] - batch[:, prepared.right]
        inverted = difference > 0

        # Map inversion counts back to the original trial positions.
        inversions[valid_rows[local]] = np.count_nonzero(inverted, axis=1)

        # Group inversions according to their numerical key distance.
        inverted_by_gap += np.bincount(difference[inverted], minlength=prepared.levels)

    # 4. Determine the available unequal key pairs at each distance.
    # Exclude equal keys because they cannot form key-order inversions.
    available_by_gap = prepared.distances[valid].sum(axis=0)
    available_by_gap[0] = 0

    # Cross-check the consistency of the inversion calculations.
    if np.any(inverted_by_gap > available_by_gap):
        raise AssertionError("More inversions than available pairs at a gap")

    if inverted_by_gap.sum() != inversions[valid].sum():
        raise AssertionError("Inversion totals disagree")

    if not np.array_equal(inversions[valid] == 0, correct[valid]):
        raise AssertionError("Zero inversions and sorting correctness disagree")

    # 5. Calculate Kendall's tau and its tie-adjusted variants.
    comparable = prepared.distances[:, 1:].sum(axis=1)
    all_pairs = n * (n - 1) // 2

    # Kendall's tau is undefined for invalid outputs
    # and lists containing no unequal key pairs.
    defined = valid & (comparable > 0)

    tau_b = np.full(trials, np.nan)
    ceiling = np.full(trials, np.nan)
    normalized = np.full(trials, np.nan)

    if all_pairs > 0:
        m = comparable[defined].astype(np.float64)
        errors = inversions[defined]

        # Standard Kendall's tau-b accounts for tied keys.
        tau_b[defined] = (m - 2 * errors) / np.sqrt(m * all_pairs)

        # Maximum achievable tau-b given the number of tied keys.
        ceiling[defined] = np.sqrt(m / all_pairs)

        # Normalize ordering quality using only unequal-key pairs.
        normalized[defined] = 1 - 2 * errors / m

    # 6. Prepare the reference positions for top-k evaluation.
    valid_data = data[valid]
    truth_position = np.argsort(prepared.expected_order[valid], axis=1)
    recall = {}

    for k in ks:
        # Stable-ID recall checks whether the selected records
        # belong to the reference top-k set.
        chosen_ids = order[:, -k:]
        positions = np.take_along_axis(truth_position, chosen_ids, axis=1)
        strict = np.sum(positions >= n - k, axis=1) / k

        # Tie-neutral recall treats records with equal keys at the
        # top-k selection boundary as interchangeable.
        threshold = prepared.sorted_keys[valid, n - k]
        mandatory = np.sum(valid_data > threshold[:, None], axis=1)
        tie_slots = k - mandatory

        chosen_values = values[:, -k:]
        greater = np.sum(chosen_values > threshold[:, None], axis=1)
        tied = np.sum(chosen_values == threshold[:, None], axis=1)

        # Limit the credit for boundary ties so that they cannot
        # compensate for missing keys above the threshold.
        neutral = (greater + np.minimum(tied, tie_slots)) / k

        # Allowing tied records to substitute for each other cannot reduce recall.
        # Selecting every record must recover the full set in any valid order.
        if np.any(strict > neutral) or np.any(neutral > 1):
            raise AssertionError("Recall bounds are inconsistent")
        if k == n and (np.any(strict != 1) or np.any(neutral != 1)):
            raise AssertionError("Full-set recall must be one for a valid permutation")

        # Invalid outputs retain undefined conditional recall.
        strict_all = np.full(trials, np.nan)
        neutral_all = np.full(trials, np.nan)

        strict_all[valid] = strict
        neutral_all[valid] = neutral

        recall[k] = {"stable": strict_all, "tie_neutral": neutral_all}

    # 7. Return per-trial metrics and aggregated key-distance statistics.
    return {
        "flags": flags,
        "inversions": inversions,
        "distance_pairs": available_by_gap,
        "distance_inversions": inverted_by_gap,
        "tau_b": tau_b,
        "tau_b_ceiling": ceiling,
        "tau_key_normalized": normalized,
        "recall": recall,
    }
