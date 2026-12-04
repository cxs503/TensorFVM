"""Compare the bilinear RT0 pressure jump to Young–Laplace along a cosine interface."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_capillary_wave_geometry import cosine_fractions
from tensorfvm.rt0_interface import vertex_jump


def errors(nodes, spacing, amplitude, phase, sigma, order):
    # Fixed physical interval on every mesh, away from wall curvature closures.
    lo, hi = .125, .875
    k = 2.*math.pi
    x_lines = spacing*np.arange(nodes.shape[1])
    z_lines = spacing*np.arange(nodes.shape[0])
    cuts = [lo, hi, *x_lines[(lo < x_lines) & (x_lines < hi)]]
    if amplitude:
        levels = (z_lines-.5)/amplitude
        for angle in np.arccos(levels[np.abs(levels) < 1.]):
            for root in (angle, -angle):
                x = ((root-phase) % k)/k
                if lo < x < hi:
                    cuts.append(x)
    cuts = np.unique(cuts)
    half = .5*np.diff(cuts)
    abscissa, gauss_w = np.polynomial.legendre.leggauss(order)
    x = (.5*(cuts[:-1]+cuts[1:]))[:,None]+half[:,None]*abscissa
    theta = k*x+phase
    z = .5+amplitude*np.cos(theta)
    slope = -amplitude*k*np.sin(theta)
    speed = np.sqrt(1.+slope*slope)
    exact = sigma*amplitude*k*k*np.cos(theta)/speed**3
    xx, zz = x/spacing, z/spacing
    i, j = np.floor(xx).astype(int), np.floor(zz).astype(int)
    tx, tz = xx-i, zz-j
    jump = (1.-tz)*((1.-tx)*nodes[j,i]+tx*nodes[j,i+1]) + tz*((1.-tx)*nodes[j+1,i]+tx*nodes[j+1,i+1])
    weights = half[:,None]*gauss_w*speed
    length = weights.sum()
    residual = jump-exact
    return dict(length_m=float(length),mean_error_pa=float(np.sum(weights*residual)/length),
                rms_error_pa=float(np.sqrt(np.sum(weights*residual**2)/length)))


def measure(*, graph_vertices=False, cubic_graph_vertices=False):
    rows = []
    sigma, amplitude = 1.96, .07
    for n in (32,64,128):
        dx = 1./n
        for phase in (0., .31):
            fraction = cosine_fractions(n,amplitude,2.*math.pi,phase)
            for smooth in (False, True):
                nodes = vertex_jump(fraction,dx,sigma,fourth_order=True,smooth_curvature=smooth, graph_vertices=graph_vertices, cubic_graph_vertices=cubic_graph_vertices)
                result = errors(nodes,dx,amplitude,phase,sigma,12)
                fine = errors(nodes,dx,amplitude,phase,sigma,24)
                np.testing.assert_allclose(list(result.values()),list(fine.values()),rtol=0.,atol=1.e-11)
                rows.append(dict(cells_per_wavelength=n,phase_rad=phase,smooth_jump=smooth,**result))
    return dict(**({"cubic_graph_vertices":True} if cubic_graph_vertices else {}), **({"graph_vertices":True} if graph_vertices else {}), wavelength_m=1.,amplitude_m=amplitude,surface_tension_N_m=sigma,x_interval_m=[.125,.875],rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against",type=Path)
    parser.add_argument("--cubic-graph-vertices", action="store_true")
    parser.add_argument("--graph-vertices", action="store_true")
    args = parser.parse_args()
    result = measure(graph_vertices=args.graph_vertices, cubic_graph_vertices=args.cubic_graph_vertices)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
