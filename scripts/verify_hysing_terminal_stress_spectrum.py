"""Compare frozen viscous limits on the initial and archived terminal Case 2 interfaces."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_initial_stress_spectrum import solver, viscous_spectrum
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales


def measure(paths):
    initial = {}
    rows = []
    for path in paths:
        raw = path.read_bytes()
        data = json.loads(raw)
        cells = data['cpd']
        alpha = np.asarray(data['terminal_liquid_fraction'])
        if (data['case'] != 2 or data['model'] != 'rt0_capillary' or data['time_s'][-1] != 3.
                or alpha.shape != (4*cells,2*cells) or not np.isfinite(alpha).all()
                or alpha.min() < 0. or alpha.max() > 1.):
            raise ValueError('expected a bounded full-tank Case 2 field at three seconds')
        h = .5 / cells
        s = solver(2, cells, HysingUnitScales(1.,1.,1.))
        if cells not in initial:
            initial[cells] = viscous_spectrum(s, h, 1., .1)
        rate0, bound0, _ = initial[cells]
        s.set_alpha(torch.as_tensor(alpha, dtype=s.alpha.dtype))
        rate, bound, residual = viscous_spectrum(s, h, 1., .1)
        rows.append(dict(cells_per_diameter=cells, transport=data.get('transport_reconstruction','youngs'),
                         history_sha256=hashlib.sha256(raw).hexdigest(),
                         initial_euler_s=2./rate0, initial_viscous_clock_s=2./bound0,
                         terminal_euler_s=2./rate, terminal_viscous_clock_s=2./bound,
                         terminal_eigenmode_relative_residual=residual))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('histories', type=Path, nargs='+')
    p.add_argument('--check-against', type=Path)
    args = p.parse_args()
    rows = measure(args.histories)
    if args.check_against:
        compare(rows, json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows, indent=2, allow_nan=False))
