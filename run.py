"""Run the CPU examples in the GI-ION paper companion."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
EXAMPLES = {
    "surface-wave": ("surface_wave", ("examples/surface_wave/run.py",), "--output-dir"),
    "mt1d": ("mt1d", ("-m", "examples.mt1d.run"), "--output-dir"),
    "figure10": ("figure10", ("examples/figure10/plot_figure10.py",), "--output"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=("all", *EXAMPLES), default="all", nargs="?")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs",
                        help="Output root. The selected example creates a new subdirectory.")
    args = parser.parse_args()
    selected = list(EXAMPLES.values()) if args.example == "all" else [EXAMPLES[args.example]]
    output_root = args.output_dir.resolve()
    for directory, _, _ in selected:
        output = output_root / directory
        if output.exists() or output.is_symlink():
            parser.error(f"Output already exists: {output}. Choose a new --output-dir.")

    env = {**os.environ, "MPLBACKEND": "Agg"}
    for directory, entry, flag in selected:
        process = subprocess.run(
            [sys.executable, "-B", "-u", *entry, flag, str(output_root / directory)],
            cwd=ROOT,
            env=env,
        )
        if process.returncode:
            return process.returncode
    print(f"Results written to {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
