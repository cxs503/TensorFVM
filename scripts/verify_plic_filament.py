"""Shear and reverse a finite gas ribbon with an exact cell-integral reference."""
import argparse
import json
import math

import numpy as np
import torch

from tensorfvm.vof_plic import advect_plic


WIDTH = 1 / 32
BOTTOM = 13 / 32
TOP = 19 / 32
CENTRE_X = 0.487
SHEAR = 2.


def exact_gas(n, strain):
    """Integrate the translated horizontal ribbon section over each cell row."""
    h = 1 / n
    x = np.arange(n)[None, :] * h
    y0 = np.clip(np.arange(n)[:, None] * h, BOTTOM, TOP)
    y1 = np.clip(np.arange(1, n+1)[:, None] * h, BOTTOM, TOP)

    def left_of_edge(edge):
        # At each height the occupied width to the left of the slanted edge
        # is clamp(edge + strain*(y-0.5) - x, 0, h). Integrate in y.
        if strain == 0:
            return np.clip(edge-x, 0, h) * (y1-y0)

        def primitive(y):
            s = edge + strain*(y-0.5) - x
            return 0.5*np.clip(s, 0, h)**2 + h*np.maximum(s-h, 0)

        return (primitive(y1) - primitive(y0)) / strain

    area = left_of_edge(CENTRE_X + WIDTH/2) - left_of_edge(CENTRE_X - WIDTH/2)
    return torch.from_numpy(np.clip(area/h**2, 0, 1))


def error(gas, exact):
    mass = exact.sum()
    return dict(relative_l1=float((gas-exact).abs().sum()/mass),
                relative_area_error=float((gas.sum()-mass)/mass),
                peak_gas=float(gas.max()),
                gas_majority_area_m2=float(gas[gas >= 0.5].sum()/gas.numel()),
                exact_gas_majority_area_m2=float(exact[exact >= 0.5].sum()/gas.numel()))


def run(n, reconstruction):
    h = 1/n
    reference = exact_gas(n, 0)
    alpha = 1. - reference
    y = (torch.arange(n, dtype=alpha.dtype) + 0.5) * h
    u = (SHEAR*(y-0.5))[:, None].expand(n, n+1)
    v = torch.zeros((n+1, n), dtype=alpha.dtype)
    steps = math.ceil(float(u.abs().max())/(0.4*h))
    rows = []
    for sign in (1, -1):
        for step in range(steps):
            order = "xy" if step % 2 == 0 else "yx"
            alpha = advect_plic(alpha, sign*u, v, 1/steps, h, h, order=order,
                                conservative_bounds=True, split_compression=True,
                                reconstruction=reconstruction)
        rows.append(error(1.-alpha, exact_gas(n, SHEAR) if sign == 1 else reference))
    return dict(grid=n, initial_width_cells=n*WIDTH, reconstruction=reconstruction,
                steps_per_leg=steps, stretched=rows[0], returned=rows[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grids", type=int, nargs="+", default=[32, 64, 128])
    args = parser.parse_args()
    if min(args.grids) < 4:
        parser.error("grid size must be at least 4")
    runs = [run(n, method) for n in args.grids for method in ("youngs", "elvira")]
    print(json.dumps(dict(initial_width_m=WIDTH, strain=SHEAR, runs=runs), indent=2, allow_nan=False))
