"""Install the pinned Q.ANT SDK CPU backend into this Python environment.

This helper prepares the SDK used by the sorting integration experiment.
It verifies the supplied archive, selects a wheel and asks pip to install it.
The sorting experiment itself belongs in sdk.py.
"""

import argparse
import hashlib
import platform
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

# Resolve the vendor path independently of the shell's working directory.
ROOT = Path(__file__).resolve().parents[1]
SDK_ARCHIVE = (
    ROOT / "vendor" / "qant-native-computing-toolkit-wheels-cpu-backend-v2.3.1.zip"
)

# This fingerprint identifies the bundled archive independently of the input corpus.
SDK_ARCHIVE_SHA256 = "99b4669d3256d92cc35efc1a2d6d59deef7a033d78397d71150333011eb93898"


def main(argv=None):
    """Check the environment and install its matching Q.ANT CPU SDK wheel."""
    parser = argparse.ArgumentParser(
        description="Install the bundled Q.ANT 2.3.1 CPU SDK."
    )
    parser.add_argument(
        "--no-deps",
        action="store_true",
        help="Install only the SDK wheel. Its dependencies must already be installed.",
    )
    args = parser.parse_args(argv)

    # The supplied wheels are built for CPython 3.12 and 64-bit platforms.
    # Checking these requirements here produces a clearer message than a later
    # wheel-compatibility error from pip.
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        raise SystemExit("Use CPython 3.12 for the supplied SDK wheels.")
    if struct.calcsize("P") != 8:
        raise SystemExit("Use a 64-bit Python interpreter for the supplied SDK wheels.")

    # Running .venv's Python directly is sufficient. Shell activation is optional.
    # Installing into that environment keeps the dependency with this project.
    if sys.prefix == sys.base_prefix:
        raise SystemExit(
            "Run this installer with the project's virtual-environment Python."
        )

    # Each wheel contains a native component for one OS and CPU
    # architecture. These are the three combinations supplied in this archive.
    tags = {
        ("Linux", "x86_64"): "linux_x86_64",
        ("Windows", "AMD64"): "win_amd64",
        ("Darwin", "arm64"): "macosx_11_0_arm64",
    }
    tag = tags.get((platform.system(), platform.machine()))
    if tag is None:
        raise SystemExit("No bundled SDK wheel for this operating system/architecture.")

    # Verify the bundled archive before extracting any wheel.
    if not SDK_ARCHIVE.is_file():
        raise SystemExit(f"SDK archive missing: {SDK_ARCHIVE}")
    if hashlib.sha256(SDK_ARCHIVE.read_bytes()).hexdigest() != SDK_ARCHIVE_SHA256:
        raise SystemExit("SDK archive checksum mismatch. Use the original archive.")

    wheel_name = f"qant_native_computing_toolkit-2.3.1-cp312-cp312-{tag}.whl"
    with tempfile.TemporaryDirectory() as directory:
        with zipfile.ZipFile(SDK_ARCHIVE) as bundle:
            # Retain only the wheel for this machine. Writing its basename avoids
            # recreating archive subdirectories in the temporary installation area.
            matches = [
                name for name in bundle.namelist() if Path(name).name == wheel_name
            ]
            if len(matches) != 1:
                raise SystemExit(f"Expected exactly one SDK wheel named {wheel_name}.")
            wheel = Path(directory) / wheel_name
            wheel.write_bytes(bundle.read(matches[0]))

        # Normally pip also uses this project's requirements and resolves the
        # SDK's dependencies. --no-deps skips both steps when they are already set up.
        dependencies = (
            ["--no-deps"] if args.no_deps else ["-r", str(ROOT / "requirements.txt")]
        )

        # sys.executable targets the same virtual environment that launched us.
        # check=True stops on installation failure. Keep the temporary wheel
        # available until pip finishes. The context then removes it.
        subprocess.run(
            [sys.executable, "-m", "pip", "install", str(wheel), *dependencies],
            check=True,
        )
    print(
        "Run python -m qant_sorting.sdk to verify the installed backend and both sorters."
    )


# Importing this helper has no installation side effects.
if __name__ == "__main__":
    main()
