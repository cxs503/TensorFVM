"""Separate velocity and density base changes in full-tank Hysing Case 1."""
import argparse
import json
from pathlib import Path

from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales

from scripts.check_hysing_centroid_feedback import compare as check_archive
from scripts.compare_hysing_shape_units import summarize
from scripts.verify_hysing_units import compare


def measure(reference_dir):
    runs = []
    for cells in (8, 16):
        for density in (1024., 1000.):
            for velocity in (.5, .7):
                runs.append(compare(
                    1, cells, 3., "plic", unit_scales=HysingUnitScales(.5, velocity, density),
                    exact_disc=True, material_momentum=True, conservative_stress=True,
                    harmonic_vertex=True, curvature="height_parabola", audit_fields=True,
                    continue_on_step_mismatch=True,
                ))
    pairs = dict(passed=all(r["passed"] for r in runs), vof_scheme="plic",
                 exact_disc=True, runs=runs)
    return dict(pairs=pairs, references=summarize(pairs, reference_dir, include_failed=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path, help="directory with the original FEATFLOW files")
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(args.references)
    if args.check_against:
        check_archive(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
