"""Verify interface gradient direction and curvature against analytic scaled fields."""
import argparse
import json
import math
from pathlib import Path

import torch

from tensorfvm.two_phase_vof import interface_curvature, interface_normal


def measure(dtype, length, contrast):
    # Binary fractions keep the prescribed planar field exact on the grid.
    y, x = torch.meshgrid(torch.arange(8, dtype=dtype), torch.arange(8, dtype=dtype), indexing='ij')
    dx, dy = 2*length, length
    alpha = contrast*(2*x + 3*y)/64
    n = interface_normal(alpha, dx, dy)
    exact = torch.tensor([-1/math.sqrt(10), -3/math.sqrt(10)], dtype=dtype)
    # A sampled quadratic gives the exact centred gradient of x²+y².
    # At the chosen interior point, compare the discrete divergence to the
    # central differences of the independently known unit radial vector.
    radial = (4*x.square()+y.square())/256
    k = interface_curvature(radial, dx, dy)
    i, j = 3, 4
    def normal(a, b):
        return -a/math.hypot(a,b), -b/math.hypot(a,b)
    cx, cy = 2*i, j
    target = ((normal(cx+2,cy)[0]-normal(cx-2,cy)[0])/4
              + (normal(cx,cy+1)[1]-normal(cx,cy-1)[1])/2)
    flat = torch.zeros_like(alpha)
    return dict(dtype=str(dtype), length=length, contrast=contrast,
                plane_normal_max_error=float((n-exact).abs().max()),
                plane_scaled_curvature_max=float((interface_curvature(alpha, dx, dy)*length).abs().max()),
                radial_scaled_curvature_error=abs(float(k[j,i]*length)-target),
                flat_normal_max=float(interface_normal(flat, dx, dy).abs().max()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-against', type=Path)
    args = p.parse_args()
    rows = [measure(dtype, length, contrast) for dtype in (torch.float32, torch.float64)
            for length in (1e-24, 1e-3, 1., 1e3, 1e24) for contrast in (1., 1e-16)]
    if args.check_against:
        from check_hysing_centroid_feedback import compare
        compare(rows, json.loads(args.check_against.read_text()))
    print(json.dumps(rows, indent=2, allow_nan=False))
