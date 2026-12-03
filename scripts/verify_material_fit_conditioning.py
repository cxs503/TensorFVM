"""Compare slip-fit conditioning against Hysing unit pairs and analytic moving contacts."""
import argparse
import json
from pathlib import Path

if __package__:
    from .check_hysing_centroid_feedback import compare as check_archive
    from .compare_hysing_shape_units import summarize
    from .verify_dual_moving_contact import run as moving_contact
    from .verify_hysing_units import compare as unit_pair
else:
    from check_hysing_centroid_feedback import compare as check_archive
    from compare_hysing_shape_units import summarize
    from verify_dual_moving_contact import run as moving_contact
    from verify_hysing_units import compare as unit_pair


def measure(directory, floor):
    pair = unit_pair(1, 16, .5, "plic", conservative_stress=True, harmonic_vertex=True,
                     exact_disc=True, material_momentum=True, curvature="height_parabola",
                     material_fraction_rms_floor=floor)
    report = dict(exact_disc=True, vof_scheme="plic", passed=pair["passed"], runs=[pair])
    reference = summarize(report, directory, include_failed=True)
    contacts = []
    for affine in (False, True):
        for cells in (24, 48):
            for component in (0, 1):
                row = moving_contact(cells, 31, 1000, component, linear=affine,
                                     material_fraction_rms_floor=floor)
                contacts.append(dict(linear_marker=affine, cells=cells, component=component,
                                     **row["methods"]["material"]))
    return dict(fraction_rms_floor=floor, hysing=pair, reference=reference, contacts=contacts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="original FEATFLOW histories and outlines")
    parser.add_argument("--floors", type=float, nargs="+", default=[0., .0001, .001, .003, .01, .03, .1])
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    results = [measure(args.directory, floor) for floor in args.floors]
    if args.check_against:
        check_archive(results, json.loads(args.check_against.read_text()))
    print(json.dumps(results, indent=2, allow_nan=False))
