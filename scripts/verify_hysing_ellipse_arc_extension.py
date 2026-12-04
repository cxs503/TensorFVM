"""Measure curvature transfer against exact arc-integrated turning of rotated ellipses."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_ellipse_facet_curvature import ellipse_arcs
from tensorfvm.two_phase_curvature import adaptive_height_curvature
from tensorfvm.vof_verification.geometry import ellipse_alpha


def measure(cells, ratio, angle, *, centre=(.487, .493), fitted_donors=False, resolved_donors=False, length_weighted_donors=False, angular_donors=False, include_receiver_facet=False, opposite_donors=False, weighted_frame=False, facet_midpoint=False):
    radii = (.28, .28 / ratio)
    radians = math.radians(angle)
    fraction = ellipse_alpha(cells, cells, 1., 1., centre, radii, radians)
    _, length, turn = ellipse_arcs(cells, radii, radians, centre=centre)
    if not math.isclose(float(turn.sum()), 2 * math.pi, abs_tol=1e-12, rel_tol=0.):
        raise ArithmeticError("ellipse cell turns must sum to a full turn")
    if not math.isclose(float(fraction.sum()) / cells**2, math.pi * radii[0] * radii[1],
                        abs_tol=1e-13, rel_tol=0.):
        raise ArithmeticError("ellipse fractions do not recover its analytic area")
    coverage = {}
    common = dict(parabola_fallback=True, circular_graph=True, weighted_frame=weighted_frame, facet_midpoint=facet_midpoint)
    native = adaptive_height_curvature(1 - fraction, 1 / cells, 1 / cells, **common).numpy()
    extended = adaptive_height_curvature(1 - fraction, 1 / cells, 1 / cells, **common,
                                         extend_circular_graph=True, fitted_donors=fitted_donors, resolved_donors=resolved_donors,
                                         length_weighted_donors=length_weighted_donors, angular_donors=angular_donors, include_receiver_facet=include_receiver_facet, opposite_donors=opposite_donors, coverage=coverage).numpy()
    receivers = coverage["extended_graph"].numpy()
    if not np.array_equal(native[~receivers], extended[~receivers]):
        raise ArithmeticError("the extension altered cells without a donor")
    on_arc = length > 0.
    row = dict(cells=cells, axis_ratio=ratio, angle_deg=angle,
               gas_area_error_m2=abs(float(fraction.sum()) / cells**2 - math.pi * radii[0] * radii[1]),
               total_turn_error_rad=abs(float(turn.sum()) - 2 * math.pi),
               receiver_cells=int((on_arc & receivers).sum()),
               receiver_arc_fraction=float(length[receivers].sum() / length.sum()))
    if resolved_donors or length_weighted_donors:
        row["donor_weight"] = "facet_length" if length_weighted_donors else "mixed_fraction"
    if angular_donors:
        row["donor_weight"] = "facet_length_angular"
    if weighted_frame:
        row["weighted_fallback_frame"] = True
    if facet_midpoint:
        row["evaluate_at_facet_midpoint"] = True
    if opposite_donors:
        row["opposite_pair_receivers"] = int(coverage["opposite_pair"].sum())
    if include_receiver_facet:
        row["donor_weight"] = "facet_length_with_receiver"
    if fitted_donors:
        row["fitted_donors"] = True
    for method, kappa in (("original", native), ("extended", extended)):
        # With exterior liquid the signed curvature is minus tangent turn per length.
        error = np.abs(length * kappa + turn)
        row[method] = dict(relative_l1=float(error.sum() / turn.sum()),
                           receiver_relative_l1=float(error[receivers].sum() / turn.sum()))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    donors = parser.add_mutually_exclusive_group()
    donors.add_argument("--fitted-donors", action="store_true")
    donors.add_argument("--resolved-donors", action="store_true")
    donors.add_argument("--length-weighted-donors", action="store_true")
    donors.add_argument("--angular-donors", action="store_true")
    donors.add_argument("--opposite-donors", action="store_true")
    donors.add_argument("--include-receiver-facet", action="store_true")
    parser.add_argument("--facet-midpoint", action="store_true", help="evaluate the weighted-frame fit at the receiving segment midpoint")
    parser.add_argument("--weighted-frame", action="store_true", help="fit unsupported arcs in a facet-weighted local frame")
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    rows = [measure(n, ratio, angle, fitted_donors=args.fitted_donors, resolved_donors=args.resolved_donors,
                    length_weighted_donors=args.length_weighted_donors, angular_donors=args.angular_donors, include_receiver_facet=args.include_receiver_facet, opposite_donors=args.opposite_donors, weighted_frame=args.weighted_frame, facet_midpoint=args.facet_midpoint) for n in (32, 64, 128)
            for ratio in (1, 2, 4) for angle in ((0,) if ratio == 1 else (0, 31))]
    if args.check_against:
        compare(rows, json.loads(args.check_against.read_text()))
    print(json.dumps(rows, indent=2, allow_nan=False))
