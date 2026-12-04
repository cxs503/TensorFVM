"""Compare cell forces for constant surface tension on a closed elliptical interface."""
import argparse
import json
import math

import numpy as np

from scripts.verify_ellipse_facet_curvature import ellipse_segments
from tensorfvm.two_phase_curvature import adaptive_height_curvature
from tensorfvm.vof_verification.geometry import ellipse_alpha


def arc_resultants(cells, radii, angle, centre):
    """Return outward normal integrals and changes in unit tangent, both per cell."""
    points, matrix, t, indices = ellipse_segments(cells, radii, angle, centre)
    tangent = np.column_stack((-np.sin(t), np.cos(t))) @ matrix.T
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    chord = np.diff(points(t), axis=0)
    normal, turn = np.zeros((2, cells, cells, 2))
    np.add.at(normal, indices, np.column_stack((chord[:, 1], -chord[:, 0])))
    np.add.at(turn, indices, np.diff(tangent, axis=0))
    return normal, turn


def measure(cells, angle, offset):
    centre = tuple(.5+s/cells for s in offset)
    radii = (.28, .07)
    theta = math.radians(angle)
    normal, turn = arc_resultants(cells, radii, theta, centre)
    sigma = 1.96  # Hysing case 2, N/m
    exact = sigma*turn
    np.testing.assert_allclose(exact.sum(axis=(0,1)), 0, atol=1e-13)
    scale = np.linalg.norm(exact, axis=2).sum()
    liquid = 1-ellipse_alpha(cells,cells,1.,1.,centre,radii,theta)
    results = {}
    for method in ("projected", "arc"):
        curvature = adaptive_height_curvature(
            liquid, 1/cells, 1/cells, resolved_donors=True, weighted_frame=True,
            facet_midpoint=True, integrate_segments=True, projected_average=method=="projected",
            arc_average=method=="arc").numpy()
        force = sigma*curvature[:,:,None]*normal
        local = np.linalg.norm(force-exact, axis=2)
        results[method] = dict(relative_vector_l1=float(local.sum()/scale),
                               maximum_cell_error_N_per_m=float(local.max()),
                               net_force_N_per_m=force.sum(axis=(0,1)).tolist())
    return dict(cells=cells,angle_deg=angle,offset_cells=offset,sigma_N_per_m=sigma,
                absolute_reference_sum_N_per_m=float(scale),methods=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, nargs="+", default=[32,64,128])
    args = parser.parse_args()
    rows = [measure(n, a, (x,y)) for n in args.cells for a in (0,31)
            for x in (.125,.625) for y in (.125,.625)]
    print(json.dumps(rows,indent=2,allow_nan=False))
