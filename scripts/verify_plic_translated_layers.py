"""Check the two production PLIC sweeps against an exactly translated straight interface."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.vof_plic import advect_plic


def ramp_integral(z):
    """Primitive of min(1,max(0,z)), continuous at both endpoints."""
    return .5 * np.clip(z, 0., 1.)**2 + np.maximum(z - 1., 0.)


def fractions(n, slope, offset):
    j, i = np.indices((n, n))
    left = slope * (i - n / 2) + n / 2 + offset - j
    area = (ramp_integral(left + slope) - ramp_integral(left)) / slope
    return torch.from_numpy(area.clip(0., 1.))


def translate(n, slope, offset, courant, method, order):
    cx, cy = courant
    alpha = fractions(n, slope, offset)
    # y = m*x+b translates to y = m*x+b+cy-m*cx in cell coordinates.
    exact = fractions(n, slope, offset + cy - slope * cx)
    u = alpha.new_full((n, n+1), cx)
    v = alpha.new_full((n+1, n), cy)
    actual = advect_plic(alpha, u, v, 1., 1., 1., order=order, reconstruction=method)
    interior = np.s_[4:-4, 4:-4]
    difference = (actual[interior] - exact[interior]).abs()
    return dict(cells=n, slope=slope, offset_cells=offset, courant_xy=list(courant),
                reconstruction=method, order=order, max_fraction_error=difference.max().item(),
                l1_area_error_in_cells=difference.sum().item())


def controls(methods=("youngs", "elvira")):
    return [translate(32, slope, offset, courant, method, order)
            for slope in (-1.4, -.35, .35, 1.4) for offset in (.125, .375)
            for courant in ((.25, -.1875), (-.25, .1875)) for order in ('xy', 'yx')
            for method in methods]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-against', type=Path)
    parser.add_argument('--methods', choices=('youngs', 'elvira', 'lvira'), nargs='+', default=('youngs', 'elvira'))
    args = parser.parse_args()
    rows = controls(args.methods)
    if args.check_against:
        compare(rows, json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows, indent=2, allow_nan=False))
