"""Translate a resolved gas contour on nested meshes and compare on one observation grid."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import SOURCE, records
from scripts.verify_hysing_reference_grid import SKIRT_CUT_M, cell_fractions
from tensorfvm.vof_plic import translate_periodic_plic


def measure(directory):
    shift = np.array([.004, -.003])
    rows = []
    for group, _, polygons, hashes in records(directory, 2):
        displaced = [np.asarray(p) + shift for p in polygons]
        for n in (16, 24, 32):
            h = .5/n
            nx, ny = 2*n, 4*n
            stop = round(SKIRT_CUT_M/h)
            initial = cell_fractions(polygons, nx, ny, h, h)
            exact = cell_fractions(displaced, nx, ny, h, h)
            for factor in (1, 2, 4):
                fine = cell_fractions(polygons, nx*factor, ny*factor, h/factor, h/factor)
                def restrict(f):
                    return f.reshape(ny, factor, nx, factor).mean(dim=(1,3))

                initial_difference = (restrict(fine)-initial).abs().max().item()
                if initial_difference > 1e-11:
                    raise ArithmeticError("inconsistent initial subcell and parent integrals")
                methods = {}
                for name in ('youngs', 'elvira', 'lvira'):
                    moved = 1.-translate_periodic_plic(1.-fine, *(shift*factor/h), reconstruction=name)
                    observed = restrict(moved)
                    delta = observed-exact
                    drift = (observed-initial).sum().item()*h*h*1e4
                    if abs(drift) > 1e-7:
                        raise ArithmeticError("gas mass drift exceeds the regression threshold")
                    methods[name] = dict(skirt_l1_cm2=delta[:stop].abs().sum().item()*h*h*1e4,
                                         full_l1_cm2=delta.abs().sum().item()*h*h*1e4,
                                         skirt_signed_cm2=delta[:stop].sum().item()*h*h*1e4, mass_drift_cm2=drift)
                rows.append(dict(group=group, parent_cells_per_diameter=n, refinement=factor,
                                 max_initial_fraction_difference=initial_difference, methods=methods,
                                 reference_sha256=hashes))
    return dict(source=SOURCE, displacement_m=shift.tolist(), skirt_ceiling_m=SKIRT_CUT_M, cases=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--check-against', type=Path)
    args = p.parse_args()
    result = measure(args.directory)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
