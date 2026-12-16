from dataclasses import dataclass


@dataclass(frozen=True)
class Precision:
    """Store the matched bit widths used by the comparison model."""

    key_bits: int
    input_bits: int
    output_bits: int

    def __post_init__(self):
        """Validate all three bit widths when the object is created."""
        widths = (
            self.key_bits,
            self.input_bits,
            self.output_bits,
        )

        if any(type(width) is not int for width in widths):
            raise ValueError("Bit widths must be integers")

        if widths not in ((4, 4, 4), (8, 8, 8)):
            raise ValueError("This evaluation supports (4,4,4) and (8,8,8) only")

    @property
    def delta_in(self):
        """Return the spacing between encoded input values."""
        return 1 / 2**self.input_bits

    @property
    def delta_out(self):
        """Return the spacing between quantised difference values."""
        return 1 / 2**self.output_bits
