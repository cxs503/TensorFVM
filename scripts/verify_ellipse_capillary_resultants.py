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


def scalar_force_budget(normal, exact, force):
    """Split squared force error into a scalar-fit error and an irreducible residual."""
    magnitude = np.linalg.norm(normal, axis=-1, keepdims=True)
    unit = np.divide(normal, magnitude, out=np.zeros_like(normal), where=magnitude>0)
    parallel = (exact*unit).sum(axis=-1, keepdims=True)*unit
    reference = float(np.square(exact).sum())
    if reference <= 0:
        raise ValueError("expected nonzero reference forces")
    floor = float(np.square(exact-parallel).sum())
    scalar = float(np.square(force-parallel).sum())
    total = float(np.square(force-exact).sum())
    np.testing.assert_allclose(total, floor+scalar, atol=1e-12*reference, rtol=1e-12)
    return dict(relative_l2=float(np.sqrt(total/reference)),
                minimum_relative_l2=float(np.sqrt(floor/reference)),
                scalar_fit_relative_l2=float(np.sqrt(scalar/reference)),
                scalar_share_of_squared_error=scalar/total if total else None)


def route_errors(exact, force, graph, extended):
    """Account for squared force error by the actual curvature returned in each cell."""
    if np.any(graph & extended):
        raise ValueError("direct and extended graph estimates must be disjoint")
    error = np.square(force-exact).sum(axis=-1)
    reference = np.square(exact).sum(axis=-1)
    total = float(error.sum())
    results = {}
    for name, mask in (("direct",graph), ("extended",extended), ("fallback",~(graph|extended))):
        results[name] = dict(reference_cells=int(np.count_nonzero(reference[mask])),
                             squared_error_N2_per_m2=float(error[mask].sum()),
                             squared_error_share=float(error[mask].sum()/total) if total else None)
    return results


def measure(cells, angle, offset, *, force_budget=False, tangent_force=False, routes=False, limited_extension=False):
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
    methods = ["projected", "arc"]
    if tangent_force:
        methods.append("tangent_force")
    if limited_extension:
        methods.append("limited_extension")
    for method in methods:
        coverage = {} if routes else None
        curvature = adaptive_height_curvature(
            liquid, 1/cells, 1/cells, coverage=coverage, resolved_donors=True, weighted_frame=True,
            facet_midpoint=True, integrate_segments=True, projected_average=method=="projected",
            arc_average=method=="arc", tangent_force=method=="tangent_force",
            limited_extension=method=="limited_extension").numpy()
        force = sigma*curvature[:,:,None]*normal
        local = np.linalg.norm(force-exact, axis=2)
        results[method] = dict(relative_vector_l1=float(local.sum()/scale),
                               maximum_cell_error_N_per_m=float(local.max()),
                               net_force_N_per_m=force.sum(axis=(0,1)).tolist())
        if routes:
            results[method]["routes"] = route_errors(exact, force, coverage["used_graph"].numpy(),
                                                      coverage["extended_graph"].numpy())
        if force_budget:
            results[method]["force_budget"] = scalar_force_budget(normal, exact, force)
    return dict(cells=cells,angle_deg=angle,offset_cells=offset,sigma_N_per_m=sigma,
                absolute_reference_sum_N_per_m=float(scale),methods=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, nargs="+", default=[32,64,128])
    parser.add_argument("--force-budget", action="store_true", help="resolve the squared vector error along and across the integrated normal")
    parser.add_argument("--tangent-force", action="store_true", help="test the fitted tangent-jump projection")
    parser.add_argument("--routes", action="store_true", help="attribute force errors to the curvature stencil used")
    parser.add_argument("--limited-extension", action="store_true", help="test slope-limited extrapolation of graph curvature")
    args = parser.parse_args()
    rows = [measure(n, a, (x,y), force_budget=args.force_budget, tangent_force=args.tangent_force, routes=args.routes, limited_extension=args.limited_extension) for n in args.cells for a in (0,31)
            for x in (.125,.625) for y in (.125,.625)]
    print(json.dumps(rows,indent=2,allow_nan=False))
