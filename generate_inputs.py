"""Generate the production corpus without replacing saved archives.

Each dataset contains 1,000 lists. Generation uses the original sampling order
and little-endian int64 representation so the numerical inputs stay unchanged.
"""

import numpy as np

from qant_sorting.run import INPUT_SEED, INPUT_SHA256, ROOT, file_hash


def main():
    """Create the original archive or one separate rebuilt copy, then report it."""
    folder = ROOT / "data"
    folder.mkdir(exist_ok=True)

    # Keep the existing naming convention: the first run creates inputs.npz;
    # regeneration uses inputs_rebuilt.npz while preserving the original corpus.
    output = folder / "inputs.npz"
    if output.exists():
        output = folder / "inputs_rebuilt.npz"
    if output.exists():
        raise FileExistsError(
            "Both inputs.npz and inputs_rebuilt.npz already exist. "
            "Existing archives have been preserved."
        )

    # The longest distinct list spans the full domain for its key precision.
    sizes_by_bits = {
        4: (2, 4, 8, 16),
        8: (2, 4, 8, 16, 32, 64, 128, 256),
    }
    families = ("distinct", "duplicates_allowed")
    datasets = {}

    for bits, sizes in sizes_by_bits.items():
        for n in sizes:
            for family_id, family in enumerate(families):
                # Derive a separate reproducible stream from the master seed
                # and dataset configuration. Keep the original stream ordering.
                seed = np.random.SeedSequence([INPUT_SEED, bits, n, family_id, 0])
                rng = np.random.default_rng(seed)

                if family == "distinct":
                    # Sampling without replacement prevents repeated keys
                    # within each list; different lists can still coincide.
                    keys = np.array(
                        [rng.choice(2**bits, n, replace=False) for _ in range(1000)]
                    )
                else:
                    # Independent draws allow repeated keys within a list.
                    keys = rng.integers(0, 2**bits, size=(1000, n))

                name = f"b{bits}_n{n}_{family}"
                # '<i8' means little-endian signed integers of eight bytes each.
                datasets[name] = keys.astype("<i8")

    # Exclusive creation preserves any file that already occupies this path.
    # Passing the handle to NumPy keeps all 24 arrays in the same NPZ archive.
    with output.open("xb") as handle:
        np.savez_compressed(handle, **datasets)

    digest = file_hash(output)
    if digest != INPUT_SHA256:
        raise ValueError(
            f"Generated archive differs from the production corpus: {digest}"
        )

    print("Datasets:", len(datasets))
    print("First b4_n4_distinct list:", datasets["b4_n4_distinct"][0].tolist())
    print("Saved to:", output)
    print("SHA-256:", digest)


# Importing this module exposes main() without generating or writing input data.
if __name__ == "__main__":
    main()
