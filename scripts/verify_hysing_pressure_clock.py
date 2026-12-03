"""Hysing half-tank unit audit for pressure stopping tolerances and step mismatch."""
import argparse
import json
from pathlib import Path

if __package__:
    from .check_hysing_centroid_feedback import compare as check
    from .compare_hysing_shape_units import summarize
    from .verify_hysing_units import compare
else:
    from check_hysing_centroid_feedback import compare as check
    from compare_hysing_shape_units import summarize
    from verify_hysing_units import compare


def run(directory, case, cpd, tolerance, follow):
    row = compare(case, cpd, 3., 'plic', exact_disc=True, material_momentum=True,
                  curvature='height_parabola', conservative_stress=True, harmonic_vertex=True,
                  right_angle_sidewalls=True, symmetry_half_domain=True, plic_reflect_x_walls=True,
                  material_right_symmetry=True, audit_fields=True, pressure_rtol=tolerance,
                  continue_on_step_mismatch=follow)
    references = summarize(dict(runs=[row], passed=row['passed'], exact_disc=True, vof_scheme='plic'), directory, include_failed=True)
    return dict(pressure_rtol=tolerance, continue_on_step_mismatch=follow,
                unit_pair=row, references=references)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--case', type=int, choices=(1, 2), required=True)
    parser.add_argument('--cpd', type=int, required=True)
    parser.add_argument('--pressure-rtol', type=float, default=1e-10)
    parser.add_argument('--continue-on-step-mismatch', action='store_true')
    parser.add_argument('--check-against', type=Path)
    args = parser.parse_args()
    data = run(args.directory, args.case, args.cpd, args.pressure_rtol, args.continue_on_step_mismatch)
    if args.check_against:
        archive = json.loads(args.check_against.read_text())
        matches = [r for r in archive if (r['unit_pair']['case'], r['unit_pair']['cells_per_diameter'],
                   r['pressure_rtol'], r['continue_on_step_mismatch']) ==
                   (args.case, args.cpd, args.pressure_rtol, args.continue_on_step_mismatch)]
        if len(matches) != 1:
            raise ValueError('expected one archived matching case, grid, tolerance and time-step policy')
        check(data, matches[0])
    print(json.dumps(data, indent=2, allow_nan=False))
