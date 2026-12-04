"""Recover coarse gas moments from subcell volume fractions and verify physical transport."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_plic_sheet_moment_refinement import reference
from tensorfvm.vof_plic import fit_nested_band_moments, translate_periodic_moments


def run():
    rows = []
    for level in (1, 2):
        nx, ny = 24*level, 40*level
        dx, dy = .72/nx, .4/ny
        window = (slice(4*level, -4*level), slice(4*level, -4*level))
        for angle in (-27, 63):
            theta = math.radians(angle)
            normal = np.array([math.cos(theta), math.sin(theta)])
            initial, initial_m = reference(nx, ny, dx, dy, normal, .004, 0.)
            exact, exact_m = reference(nx, ny, dx, dy, normal, .004, .02)
            for refinement in (2, 4):
                subcells, _ = reference(nx*refinement, ny*refinement, dx/refinement, dy/refinement, normal, .004, 0.)
                methods = {}
                # Physical normals transform covariantly into parent-cell coordinates.
                direction = torch.from_numpy(normal*[dx,dy]).expand(ny,nx,2)
                for method, n in (('given_direction', direction), ('reversed_direction', -direction)):
                    area, moment, residual = fit_nested_band_moments(subcells, n)
                    initial_fraction_error = (area-initial).abs().max().item()
                    if initial_fraction_error > 2e-13:
                        raise ArithmeticError("restricted areas disagree with direct parent-cell clipping")
                    initial_moment_error = (moment-initial_m)[window].abs().max().item()
                    for _ in range(level):
                        area, moment = translate_periodic_moments(area, moment, .37, -.23)
                    delta = (area-exact)[window]
                    methods[method] = dict(max_child_rms=residual[window].max().item(), initial_fraction_error=initial_fraction_error,
                                           max_initial_moment_error=initial_moment_error,
                                           relative_l1=delta.abs().sum().item()/exact[window].sum().item(),
                                           max_fraction_error=delta.abs().max().item(),
                                           max_final_moment_error=(moment-exact_m)[window].abs().max().item())
                if methods['given_direction'] != methods['reversed_direction']:
                    raise ArithmeticError('normal reversal changed the reconstructed sheet')
                rows.append(dict(grid=[ny,nx], angle_deg=angle, steps=level, refinement=refinement,
                                 gas_width_m=.004, duration_s=.02, methods=methods))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-against', type=Path)
    args = p.parse_args()
    result = run()
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
