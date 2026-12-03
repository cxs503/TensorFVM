"""Replay one Case 1 time-refinement arm with independent FEATFLOW endpoint data."""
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


def observation(directory, pair, factor, floor):
    report = dict(passed=pair["passed"], exact_disc=True, vof_scheme="plic", runs=[pair])
    external = summarize(report, directory, include_failed=True)
    return dict(cpd=pair["cells_per_diameter"], time_step_factor=factor,
                material_fraction_rms_floor=floor, unit_pair=pair,
                reference_source=external["source"], groups=external["runs"][0]["groups"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="pinned FEATFLOW tables and terminal outlines")
    parser.add_argument("--curvature", choices=("height_parabola", "height_facet", "height_variational",
                                                "height_function", "divergence"), default="height_parabola")
    parser.add_argument("--cpd", type=int, choices=(8, 16), required=True)
    parser.add_argument("--time-step-factor", type=float, choices=(1., .5, .25), required=True)
    parser.add_argument("--material-fraction-rms-floor", type=float, choices=(0., .03), default=0.)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    factor, floor = args.time_step_factor, args.material_fraction_rms_floor
    pair = compare(1, args.cpd, 3., "plic", curvature=args.curvature, exact_disc=True,
                   conservative_stress=True, harmonic_vertex=True, material_momentum=True,
                   material_fraction_rms_floor=floor, time_step_factor=factor,
                   audit_fields=(factor != 1. or floor != 0. or args.curvature != "height_parabola"))
    result = observation(args.directory, pair, factor, floor)
    if args.curvature != "height_parabola":
        result["curvature"] = args.curvature
    if args.check_against:
        expected = [r for r in json.loads(args.check_against.read_text()) if
                    r.get("curvature", "height_parabola") == args.curvature and
                    (r["cpd"], r["time_step_factor"], r["material_fraction_rms_floor"]) ==
                    (args.cpd, factor, floor)]
        if len(expected) != 1:
            parser.error("expected exactly one matching archive row")
        check(result, expected[0])
    print(json.dumps(result, indent=2, allow_nan=False))
