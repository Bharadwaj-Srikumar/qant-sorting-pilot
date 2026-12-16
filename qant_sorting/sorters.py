import numpy as np


def compact_bitonic_layers(n):
    """Return (left, right, ascending) arrays for each Bitonic layer."""
    if n < 2 or n & (n - 1):
        raise ValueError("n must be a power of 2 and at least 2")
    layers = []
    merge_size = 2
    # Progressively merge smaller sequences into larger ones.
    while merge_size <= n:
        distance = merge_size // 2

        while distance:
            # XOR identifies comparison partners.
            # Keep each pair only once.
            left = np.array([i for i in range(n) if i < (i ^ distance)])
            right = left ^ distance
            # Determine whether each pair must be sorted
            # in ascending or descending order.
            ascending = (left & merge_size) == 0

            layers.append((left, right, ascending))
            # Reduce the comparison distance within the merge.
            distance //= 2

        merge_size *= 2

    return layers


def bitonic_sort(keys, difference):
    """Sort each row and return its values, original IDs, and validity flag."""
    # Preserve the original input and track each record's original position.
    values = keys.copy()
    indices = np.broadcast_to(np.arange(keys.shape[1]), keys.shape).copy()

    for left, right, ascending in compact_bitonic_layers(keys.shape[1]):
        # Retrieve the current comparison pairs and their original indices.
        a, b = values[:, left], values[:, right]
        ai, bi = indices[:, left], indices[:, right]

        # Compare keys and use their original indices to break measured ties.
        measured = np.asarray(difference(a, b), dtype=np.float64)
        if measured.shape != a.shape or not np.isfinite(measured).all():
            raise ValueError(
                "difference must return finite scores with the pair-array shape"
            )

        # Use the measured difference to determine the larger record.
        # If the measured difference is zero, use original IDs to break ties.
        greater = (measured > 0) | ((measured == 0) & (ai > bi))

        # Determine whether records must be exchanged based on
        # the sorting direction of each comparison pair.
        exchange = np.where(ascending, greater, ~greater)

        # Apply the same swap decision to the keys and their IDs.
        values[:, left] = np.where(exchange, b, a)
        values[:, right] = np.where(exchange, a, b)
        indices[:, left] = np.where(exchange, bi, ai)
        indices[:, right] = np.where(exchange, ai, bi)

    # Exchanges always preserve all original records, even when
    # noisy comparisons produce an incorrect sorting order.
    valid = np.ones(len(keys), dtype=bool)
    return values, indices, valid


def place_ranks(keys, zero_based_ranks):
    """Place each key and its original ID at the proposed output position."""
    keys = np.asarray(keys)
    ranks = np.asarray(zero_based_ranks)

    if keys.ndim != 2 or ranks.shape != keys.shape or ranks.dtype.kind not in "iu":
        raise ValueError("ranks must be a 2-D integer array matching keys")

    trials, n = keys.shape

    # Check whether each rank lies within the valid output positions.
    in_range = np.all((ranks >= 0) & (ranks < n), axis=1)
    rows = np.flatnonzero(in_range)

    # Count how many records are assigned to each output position.
    # np.add.at also counts repeated ranks correctly.
    occupied = np.zeros((trials, n), dtype=np.int64)
    np.add.at(occupied, (rows[:, None], ranks[rows]), 1)

    # A valid rank assignment must occupy every position exactly once.
    valid = in_range & np.all(occupied == 1, axis=1)

    # Initialize outputs with -1 to explicitly mark invalid results.
    # Invalid rank assignments are not repaired digitally.
    values = np.full(keys.shape, -1, dtype=np.int64)
    indices = np.full(keys.shape, -1, dtype=np.int64)

    rows = np.flatnonzero(valid)

    # Place original keys and their IDs at the calculated ranks.
    # Only valid rank assignments are processed.
    values[rows[:, None], ranks[rows]] = keys[rows]
    indices[rows[:, None], ranks[rows]] = np.arange(n)

    return values, indices, valid


def rank_sort(keys, difference, *, bias_step):
    """Sort keys by calculating their ranks from pairwise differences"""
    if not np.isfinite(bias_step) or bias_step <= 0:
        raise ValueError("bias_step must be finite and positive")

    keys = np.asarray(keys)

    if keys.ndim != 2 or 0 in keys.shape:
        raise ValueError("keys must be a nonempty (trials, N) array")

    trials, n = keys.shape
    shape = (trials, n, n)

    # Broadcast the keys horizontally and vertically to generate
    # all N² directed comparison pairs, including self-comparisons.
    a = np.broadcast_to(keys[:, None, :], shape).reshape(trials, n * n)
    b = np.broadcast_to(keys[:, :, None], shape).reshape(trials, n * n)

    # Calculate pairwise differences using the supplied comparison model.
    measured = np.asarray(difference(a, b), dtype=np.float64)
    if measured.shape != a.shape or not np.isfinite(measured).all():
        raise ValueError(
            "difference must return finite scores with the pair-array shape"
        )

    # Apply a lower-triangular bias to resolve ties according to the
    # original positions of equal keys.
    threshold = bias_step * np.tri(n, k=-1)

    # Threshold the measured differences and sum each column
    # to determine the rank of the corresponding key.
    # Subtract one to convert one-based ranks into zero-based positions.
    ranks = np.sum(measured.reshape(shape) >= threshold, axis=1, dtype=np.int64) - 1

    # Validate the calculated ranks and rearrange the original records.
    return place_ranks(keys, ranks)
