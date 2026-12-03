"""Measure native contour transport and simulated gas rise speed on one Hysing state."""
import argparse
import json
from pathlib import Path

if __package__:
    from .verify_hysing_affine_rise import observe_terminal
    from .verify_hysing_native_moment_flux import measure_flux, terminal_solver
else:
    from verify_hysing_affine_rise import observe_terminal
    from verify_hysing_native_moment_flux import measure_flux, terminal_solver


def measure(directory, solver):
    return dict(native_flux=measure_flux(directory, solver, centroid_bands=True),
                gas_rise=observe_terminal(directory, solver))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cpd", type=int, default=64)
    args = parser.parse_args()
    if args.cpd < 8 or args.cpd % 8:
        parser.error("use positive multiples of eight cells per diameter")
    print(json.dumps(measure(args.directory, terminal_solver(args.cpd)), indent=2, allow_nan=False))
