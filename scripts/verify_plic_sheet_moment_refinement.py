"""Translate a physical gas sheet on stretched cells with and without its supplied normal."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_plic_parallel_band import clip, polygon_area_moment
from tensorfvm.vof_plic import translate_periodic_band, translate_periodic_moments


def reference(nx, ny, dx, dy, normal, width, time):
    """Integrate each clipped polygon in local cell coordinates."""
    square = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    cell_normal = normal * [dx, dy]
    intercept = normal @ (np.array([.3651, .1969]) + time*np.array([.555, -.115]))
    j, i = np.mgrid[:ny, :nx]
    centre = intercept - i*cell_normal[0] - j*cell_normal[1]
    lower, upper = centre - width/2, centre + width/2
    domain_min = cell_normal.clip(max=0).sum()
    domain_max = cell_normal.clip(min=0).sum()
    full = (lower <= domain_min) & (upper >= domain_max)
    area = full.astype(float)
    moment = np.zeros((ny, nx, 2))
    for y, x in zip(*np.nonzero(~full & (lower < domain_max) & (upper > domain_min))):
        polygon = clip(clip(square, cell_normal, upper[y,x]), -cell_normal, -lower[y,x])
        area[y,x], moment[y,x] = polygon_area_moment(polygon)
    return torch.from_numpy(area.clip(0., 1.)), torch.from_numpy(moment)


def run():
    rows = []
    width = .004
    for level in (1, 2, 4):
        nx, ny = 24*level, 40*level
        dx, dy = .72/nx, .4/ny
        window = (slice(4*level, -4*level), slice(4*level, -4*level))
        for angle in (-27, 63):
            theta = math.radians(angle)
            normal = np.array([math.cos(theta), math.sin(theta)])
            direction = torch.from_numpy(normal*[dx,dy])
            direction = (direction/direction.norm()).expand(ny,nx,2)
            initial, initial_m = reference(nx, ny, dx, dy, normal, width, 0.)
            exact, exact_m = reference(nx, ny, dx, dy, normal, width, .02)
            methods = {}
            for method in ('supplied_normal', 'inferred_bands'):
                area, moment = initial, initial_m
                for _ in range(level):
                    if method == 'supplied_normal':
                        area, moment = translate_periodic_band(area, direction, (direction*moment).sum(-1), .37, -.23)
                    else:
                        area, moment = translate_periodic_moments(area, moment, .37, -.23)
                delta = (area-exact)[window]
                methods[method] = dict(relative_l1=delta.abs().sum().item()/exact[window].sum().item(),
                                       max_fraction_error=delta.abs().max().item(),
                                       max_moment_component_error=(moment-exact_m)[window].abs().max().item())
            rows.append(dict(angle_deg=angle, steps=level, dx_m=dx, dy_m=dy, width_m=width,
                             exact_gas_area_cm2=exact[window].sum().item()*dx*dy*1e4, methods=methods))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-against', type=Path)
    args = p.parse_args()
    result = run()
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
