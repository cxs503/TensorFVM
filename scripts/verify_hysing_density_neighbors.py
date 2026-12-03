"""Compare adjacent binary64 density units for the same physical Hysing Case 2."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path

from verify_hysing_units import HysingUnitScales, compare


def measure(cpd, duration, *, pressure_face_flux_matvec=False):
    rows = []
    for unit in (math.nextafter(1024., 0.), 1024., math.nextafter(1024., math.inf), 1000.):
        restored = {}
        for name, value in (("rho_liquid", 1000.), ("rho_gas", 1.), ("mu_liquid", 10.),
                            ("mu_gas", .1), ("sigma", 1.96)):
            # Compare the exact product of the binary inputs with the native input.
            original = Fraction(value)
            restored[name] = float((Fraction(value / unit) * Fraction(unit) - original) / original)
        run = compare(2, cpd, duration, "plic", conservative_stress=True, harmonic_vertex=True,
                      exact_disc=True, material_momentum=True, curvature="height_parabola",
                      pressure_link_width=1., pressure_parallel_paths=True, pressure_face_flux_matvec=pressure_face_flux_matvec,
                      audit_fields=True,
                      continue_on_step_mismatch=True, unit_scales=HysingUnitScales(1., 1., unit))
        rows.append(dict(unit_hex=unit.hex(), restored_input_relative_error=restored, trajectory=run))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", type=int, default=8)
    parser.add_argument("--duration", type=float, default=.5)
    parser.add_argument("--check-against", type=Path)
    parser.add_argument("--pressure-face-flux-matvec", action="store_true")
    args = parser.parse_args()
    report = measure(args.cpd, args.duration, pressure_face_flux_matvec=args.pressure_face_flux_matvec)
    if args.check_against and report != json.loads(args.check_against.read_text()):
        parser.exit(1, "Density-neighbour measurements differ from the archive\n")
    print(json.dumps(report, indent=2, allow_nan=False))
