"""Advect a finite-width inclined gas layer over a fixed physical distance."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_plic_oblique_rectangular_transport import fractions
from tensorfvm.vof_plic import advect_plic


def run():
    rows = []
    velocity = (.555, -.115)
    for scale in (1, 2, 4):
        nx, ny = 24 * scale, 40 * scale
        dx, dy = .72 / nx, .40 / ny
        dt = .02 / scale
        # Same physical observation window. Four coarse cells on every side
        # cover the largest domain of dependence over the complete trajectory.
        window = (slice(4*scale, -4*scale), slice(4*scale, -4*scale))
        u = torch.full((ny, nx+1), velocity[0], dtype=torch.float64)
        v = torch.full((ny+1, nx), velocity[1], dtype=torch.float64)
        for angle in (-27, 63):
            theta = math.radians(angle)
            normal = (math.cos(theta), math.sin(theta))
            centre = normal[0]*.3651 + normal[1]*.1969
            drift = normal[0]*velocity[0] + normal[1]*velocity[1]
            for width in (.004, .012, .030):
                def sheet(t):
                    cut = centre + t * drift
                    upper = fractions(nx, ny, dx, dy, normal, cut + width/2)
                    lower = fractions(nx, ny, dx, dy, normal, cut - width/2)
                    return (upper - lower).clamp(0., 1.)

                initial = sheet(0.)
                exact = sheet(.02)[window]
                methods = {}
                for method in ('youngs', 'elvira', 'lvira'):
                    state = initial
                    for _ in range(scale):
                        state = advect_plic(state, u, v, dt, dx, dy, order='xy', reconstruction=method)
                    delta = state[window] - exact
                    methods[method] = dict(
                        absolute_area_error_cm2=delta.abs().sum().item()*dx*dy*1e4,
                        signed_area_error_cm2=delta.sum().item()*dx*dy*1e4,
                        relative_l1=delta.abs().sum().item()/exact.sum().item(),
                        max_fraction_error=delta.abs().max().item())
                rows.append(dict(dx_m=dx, dy_m=dy, width_m=width, angle_deg=angle,
                                 steps=scale, physical_time_s=.02, velocity_m_s=velocity,
                                 exact_gas_area_cm2=exact.sum().item()*dx*dy*1e4, methods=methods))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-against', type=Path)
    args = parser.parse_args()
    result = run()
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
