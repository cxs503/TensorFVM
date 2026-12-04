"""Isolate the signed change in ellipse turning error when a fitted parabola is sampled at its facet."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_ellipse_facet_curvature import ellipse_arcs
from tensorfvm.two_phase_curvature import adaptive_height_curvature
from tensorfvm.vof_verification.geometry import ellipse_alpha


def measure(cells, angle, offsets, *, integrate_segments=False, projected_average=False, arc_average=False):
    centre = tuple(.5 + delta/cells for delta in offsets)
    radii = (.28, .07)
    theta = math.radians(angle)
    gas = ellipse_alpha(cells,cells,1.,1.,centre,radii,theta)
    _,length,turn = ellipse_arcs(cells,radii,theta,centre=centre)
    np.testing.assert_allclose(turn.sum(),2*math.pi,rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(gas.sum().item()/cells**2,math.pi*radii[0]*radii[1],rtol=0.,atol=1.e-13)
    opts = dict(resolved_donors=True,weighted_frame=True)
    coverage = {}
    base = adaptive_height_curvature(1-gas,1/cells,1/cells,coverage=coverage,facet_midpoint=integrate_segments or projected_average,integrate_segments=projected_average,projected_average=arc_average,**opts).numpy()
    trial = adaptive_height_curvature(1-gas,1/cells,1/cells,facet_midpoint=True,integrate_segments=integrate_segments,projected_average=projected_average,arc_average=arc_average,**opts).numpy()
    supplied = (coverage["used_graph"] | coverage["extended_graph"]).numpy()
    np.testing.assert_array_equal(base[supplied], trial[supplied])
    altered = (base != trial) & (length > 0.)
    baseline = abs(length*base + turn)
    tested = abs(length*trial + turn)
    outside = ~altered
    np.testing.assert_array_equal(baseline[outside],tested[outside])
    row = dict(cells=cells,axis_ratio=4,angle_deg=angle,offset_cells=list(offsets),
               changed_arc_cells=int(altered.sum()),changed_arc_length_m=float(length[altered].sum()),
               total_arc_length_m=float(length.sum()))
    control, candidate = ("midpoint", "integrated") if integrate_segments else ("centroid", "midpoint")
    if projected_average:
        control, candidate = "integrated", "projected_average"
    if arc_average:
        control, candidate = "projected_average", "arc_average"
    row[f"{control}_relative_l1"] = float(baseline.sum()/turn.sum())
    row[f"{candidate}_relative_l1"] = float(tested.sum()/turn.sum())
    row[f"affected_{control}_error_rad"] = float(baseline[altered].sum())
    row[f"affected_{candidate}_error_rad"] = float(tested[altered].sum())
    return row


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against",type=Path)
    parser.add_argument("--integrate-segments", action="store_true",
                        help="compare midpoint fitting with the full segment integral at the same evaluation point")
    parser.add_argument("--projected-average", action="store_true",
                        help="compare midpoint and projected mean curvature for the same integrated fit")
    parser.add_argument("--arc-average", action="store_true", help="compare projected and arc means on the same fit")
    args=parser.parse_args()
    rows=[measure(n,angle,(x,y),integrate_segments=args.integrate_segments,projected_average=args.projected_average,arc_average=args.arc_average) for n in (32,64,128) for angle in (0,31)
          for x in (.125,.625) for y in (.125,.625)]
    if args.check_against:
        compare(rows,json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows,indent=2,allow_nan=False))
