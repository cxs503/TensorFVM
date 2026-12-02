"""Curvature convergence on an exactly integrated smooth sinusoidal material graph."""
import argparse
import json
import math

import torch

from tensorfvm.two_phase_curvature import adaptive_height_curvature, facet_normal_curvature, height_function_curvature
from tensorfvm.two_phase_vof import interface_curvature, smooth_alpha


def cosine_fractions(n, amplitude, k, phase=0.):
    """Integrate liquid below a cosine graph in the unit square."""
    h = 1./n

    def surface(x):
        return .5 + amplitude*math.cos(k*x+phase)

    alpha = torch.zeros((n, n), dtype=torch.float64)
    for i in range(n):
        left, right = i*h, (i+1)*h
        for j in range(n):
            bottom, top = j*h, (j+1)*h
            cuts = [left, right]
            for level in (bottom, top):
                value = (level-.5)/amplitude
                if abs(value) < 1.:
                    root = math.acos(value)
                    for angle in (root, -root):
                        shift = math.ceil((k*left+phase-angle)/(2.*math.pi))
                        x = (angle+shift*2.*math.pi-phase)/k
                        if left < x < right:
                            cuts.append(x)
            cuts.sort()
            total = 0.
            for a, b in zip(cuts, cuts[1:]):
                z = surface(.5*(a+b))
                if z >= top:
                    total += (b-a)*h
                elif z > bottom:
                    total += (.5-bottom)*(b-a) + amplitude/k*(math.sin(k*b+phase)-math.sin(k*a+phase))
            alpha[j, i] = min(1., max(0., total/(h*h)))
    return alpha


def measure(n, phase):
    h = 1./n
    amplitude, k = .07, 2.*math.pi
    alpha = cosine_fractions(n, amplitude, k, phase)
    x = (torch.arange(n, dtype=alpha.dtype)+.5)*h
    theta = k*x+phase
    exact = amplitude*k*k*theta.cos()/(1.+(amplitude*k*theta.sin()).square())**1.5
    mask = (alpha > 1.e-8) & (alpha < 1.-1.e-8)
    mask[:, :4] = mask[:, -4:] = False  # exclude boundary closures
    weights = alpha[mask]*(1.-alpha[mask])
    errors = {}
    for name, field in (("height_fourth", adaptive_height_curvature(alpha, h, h, fourth_order=True)),
                        ("height_facet", adaptive_height_curvature(alpha, h, h, facet_fallback=True)),
                        ("facet_normal", facet_normal_curvature(alpha, h, h)),
                        ("adaptive_height", adaptive_height_curvature(alpha, h, h)),
                        ("height_function", height_function_curvature(alpha, h, h)),
                        ("divergence", interface_curvature(smooth_alpha(alpha, 3), h, h))):
        residual = (field-exact)[mask]
        errors[name] = dict(weighted_rms_per_m=float((weights*residual.square()).sum()/weights.sum())**.5,
                            maximum_abs_per_m=float(residual.abs().max()))
    return dict(cells=n, phase_rad=phase, liquid_area_m2=float(alpha.sum())*h*h, interface_cells=int(mask.sum()), errors=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", type=int, default=[16, 32, 64, 128])
    args = parser.parse_args()
    if min(args.cells) < 16:
        parser.error("use at least 16 cells to leave a measurable interior graph")
    print(json.dumps([measure(n, p) for p in (0., .137) for n in args.cells], indent=2, allow_nan=False))
