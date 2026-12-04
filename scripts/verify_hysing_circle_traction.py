"""Sample the actual bilinear RT0 jump on an independently prescribed circular interface."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.rt0_interface import vertex_jump
from tensorfvm.vof_verification.geometry import circle_alpha


def circle_moments(nodes, spacing, centre, radius, expected, order=12):
    """Integrate on arcs between grid crossings with Gauss–Legendre quadrature."""
    cx, cy = centre
    angles = [0., 2.*np.pi]
    for axis, offset, count in (("x", cx, nodes.shape[1]), ("y", cy, nodes.shape[0])):
        scaled = (spacing*np.arange(count) - offset)/radius
        interior = scaled[np.abs(scaled) < 1.]
        if axis == "x":
            roots = np.arccos(interior)
            angles.extend(roots)
            angles.extend(2.*np.pi - roots)
        else:
            roots = np.arcsin(interior)
            angles.extend(roots % (2.*np.pi))
            angles.extend(np.pi - roots)
    ends = np.unique(angles)
    mid = .5*(ends[:-1] + ends[1:])
    half = .5*np.diff(ends)
    abscissa, weights = np.polynomial.legendre.leggauss(order)
    phase = mid[:, None] + half[:, None]*abscissa
    x = (cx + radius*np.cos(phase))/spacing
    y = (cy + radius*np.sin(phase))/spacing
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    tx, ty = x-i, y-j
    lower = (1.-tx)*nodes[j,i] + tx*nodes[j,i+1]
    upper = (1.-tx)*nodes[j+1,i] + tx*nodes[j+1,i+1]
    error = (1.-ty)*lower + ty*upper - expected
    factors = half[:,None]*weights/(2.*np.pi)
    bias = float(np.sum(factors*error))
    return dict(bias_pa=bias, spread_pa=float(np.sqrt(np.sum(factors*(error-bias)**2))),
                rms_error_pa=float(np.sqrt(np.sum(factors*error**2))))


def measure(*, smooth_jump=False, graph_vertices=False, cubic_graph_vertices=False):
    radius, sigma = .25, 1.96
    # The nodal force multiplies grad(liquid fraction), hence q=p_liquid-p_gas.
    expected = -sigma/radius
    rows = []
    for n in (8, 16, 24):
        dx = .5/n
        for ox, oy in ((0.,0.), (.25,.375), (-.25,.375), (.5,.5)):
            centre = (.5+ox*dx, .5+oy*dx)
            alpha = 1.-circle_alpha(2*n,4*n,1.,2.,centre,radius)
            for fourth in (False,True):
                q = vertex_jump(alpha,dx,sigma,fourth_order=fourth,smooth_curvature=smooth_jump, graph_vertices=graph_vertices, cubic_graph_vertices=cubic_graph_vertices)
                moments = circle_moments(q,dx,centre,radius,expected)
                fine = circle_moments(q,dx,centre,radius,expected,24)
                np.testing.assert_allclose(list(moments.values()),list(fine.values()),rtol=0.,atol=3.e-12)
                rows.append(dict(cells=n,offset_cells=[ox,oy],height_columns=5 if fourth else 3,**moments))
    return dict(**({"cubic_graph_vertices":True} if cubic_graph_vertices else {}), **({"graph_vertices":True} if graph_vertices else {}), **({"smooth_jump": True} if smooth_jump else {}), radius_m=radius,sigma_N_m=sigma,liquid_minus_gas_reference_pa=expected,rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    parser.add_argument("--smooth-jump", action="store_true")
    parser.add_argument("--cubic-graph-vertices", action="store_true")
    parser.add_argument("--graph-vertices", action="store_true")
    args = parser.parse_args()
    result = measure(smooth_jump=args.smooth_jump, graph_vertices=args.graph_vertices, cubic_graph_vertices=args.cubic_graph_vertices)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
