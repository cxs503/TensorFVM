"""Check how subcell placement affects the curvature error for a rotated 4:1 ellipse."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_ellipse_arc_extension import measure


def sweep():
    results = []
    for n in (32, 64, 128):
        for x in (.125, .625):
            for y in (.125, .625):
                centre = (.5 + x / n, .5 + y / n)
                pair = [measure(n, 4, 31, centre=centre, resolved_donors=True, length_weighted_donors=weighted)
                        for weighted in (False, True)]
                fraction, length = pair
                for key in ("original", "receiver_cells", "receiver_arc_fraction"):
                    if fraction[key] != length[key]:
                        raise ArithmeticError(f"donor controls differ in {key}")
                results.append(dict(cells=n, centre_m=centre, offset_cells=[x, y],
                                    receiver_cells=length["receiver_cells"],
                                    receiver_arc_fraction=length["receiver_arc_fraction"],
                                    native=fraction["original"], fraction=fraction["extended"], length=length["extended"],
                                    gas_area_error_m2=length["gas_area_error_m2"],
                                    total_turn_error_rad=length["total_turn_error_rad"]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    results = sweep()
    if args.check_against:
        compare(results, json.loads(args.check_against.read_bytes()))
    print(json.dumps(results, indent=2, allow_nan=False))
