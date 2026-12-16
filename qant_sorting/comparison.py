import numbers

import numpy as np

# Keep earlier imports from qant_sorting.comparison working.
from qant_sorting.precision import Precision

__all__ = ["NoisyDifference", "Precision", "validate_keys"]


def validate_keys(keys, key_bits):
    """Validate a key array or batch and return int64 values."""

    # 1. Check the bit-width argument.
    # Python treats bool as an int, so True would otherwise pass as a 1-bit width.
    if (
        not isinstance(key_bits, int)
        or isinstance(key_bits, bool)
        or not 1 <= key_bits <= 30
    ):
        raise ValueError("key_bits must be an integer from 1 to 30")

    # 2. Preserve the supplied values while checking their shape.
    # Preserve each supplied value's type so we can reject booleans and fractional keys.
    a = np.asarray(keys, dtype=object)

    if a.ndim not in (1, 2) or 0 in a.shape:
        raise ValueError(
            "keys must be a nonempty array or a rectangular batch of arrays"
        )

    maximum = 2**key_bits - 1

    # 3. Check every value before converting it to an integer.
    for index, value in np.ndenumerate(a):
        ok = not isinstance(value, (bool, np.bool_)) and (
            isinstance(value, numbers.Integral)
            or (
                isinstance(value, numbers.Real)
                and np.isfinite(float(value))
                and float(value).is_integer()
            )
        )

        if not ok or not 0 <= value <= maximum:
            location = (
                f"input index {index[0]}"
                if a.ndim == 1
                else f"array index {index[0]}, key index {index[1]}"
            )

            raise ValueError(
                f"{location}: key {value!r} must be a finite whole "
                f"number in range [0, {maximum}]"
            )

    # 4. Convert only after every value has passed the checks.
    # An earlier cast would turn 1.5 into 1.
    return a.astype(np.int64)


class NoisyDifference:
    """Quantised subtraction with optional Gaussian noise."""

    counter_names = (
        "comparisons",
        "saturations",
        "false_ties",
        "sign_reversals",
        "broken_true_ties",
    )

    def __init__(self, precision, eta=0.0, seed_context=(), trial_ids=()):
        """Store precision and create one random generator per trial."""

        if not np.isfinite(eta) or eta < 0:
            raise ValueError("eta must be finite and non-negative")

        # eta expresses the noise standard deviation in output steps.
        # At 4 bits, eta=1 gives sigma=0.0625; eta=0 gives a noiseless comparison.
        self.precision = precision
        self.eta = eta
        self.sigma = eta * precision.delta_out

        # Give each trial its own random stream.
        # Its trial ID stays the same when the batch size changes,
        # so the trial receives the same sequence of noise draws.
        self.rngs = []

        if eta > 0:
            for trial_id in trial_ids:
                seed = np.random.SeedSequence([*seed_context, int(trial_id)])
                rng = np.random.default_rng(seed)
                self.rngs.append(rng)

        self.comparisons = 0
        self.saturations = 0
        self.false_ties = 0
        self.sign_reversals = 0
        self.broken_true_ties = 0

    def __call__(self, a, b):
        """Return encoded a - b after rounding and signed clipping."""

        if a.shape != b.shape:
            raise ValueError("Both pair arrays must have the same shape")

        delta_in = self.precision.delta_in
        delta_out = self.precision.delta_out

        # 1. Encode the original integer keys.
        encoded_a = a * delta_in
        encoded_b = b * delta_in

        # 2. Calculate the difference.
        difference = encoded_a - encoded_b

        # Add Gaussian noise before rounding.
        if self.eta > 0:
            if a.ndim != 2 or len(self.rngs) != a.shape[0]:
                raise ValueError("Noisy batches need one trial seed per input row")
            noise = np.stack(
                [rng.normal(0.0, self.sigma, size=a.shape[1:]) for rng in self.rngs]
            )

            difference += noise

        # 3. Round to the nearest output code.
        codes = np.rint(difference / delta_out)

        # 4. Restrict the codes to the signed output range.
        half_levels = 2 ** (self.precision.output_bits - 1)
        low = -half_levels
        high = half_levels - 1
        clipped_codes = np.clip(codes, low, high)

        # 5. Convert the codes back to comparison scores.
        measured = clipped_codes * delta_out

        # Count every pair compared.
        self.comparisons += a.size

        # Count codes that were outside the allowed range before clipping.
        self.saturations += int(np.count_nonzero((codes < low) | (codes > high)))

        # Unequal original keys, but a measured difference of zero.
        self.false_ties += int(np.count_nonzero((a != b) & (measured == 0)))

        # A measured sign opposite to the true difference.
        self.sign_reversals += int(
            np.count_nonzero(((a > b) & (measured < 0)) | ((a < b) & (measured > 0)))
        )

        # Equal original keys, but a nonzero measured difference.
        self.broken_true_ties += int(np.count_nonzero((a == b) & (measured != 0)))

        return measured
