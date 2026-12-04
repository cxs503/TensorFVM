"""Compare a row-adjusted gas pressure contrast with the circular Laplace jump."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.twophase_gap.hysing_gate import row_adjusted_phase_pressure
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales


def measure():
    rows = []
    for case, exact in ((1, 98.), (2, 7.84)):
        for n in (8, 16, 24):
            for units in ((1., 1., 1.), (.5, .7, 1000.)):
                scales = HysingUnitScales(*units)
                s = make_hysing_rt0_solver(case,n,unit_scales=scales,formulation='rt0_capillary',
                        canonical_material_units=True,face_curvature='height_circular_resolved_extension')
                s.tp.gravity = 0.
                dt = .0001 * scales.velocity_m_s / scales.length_m
                if s.stable_time_step() < dt:
                    raise ArithmeticError('manufactured step exceeds the stable limit')
                s.step(dt)
                p = s.p * (scales.density_kg_m3 * scales.velocity_m_s**2)
                jump = row_adjusted_phase_pressure(s.alpha,p)
                # Independently solve all row offsets and a single phase
                # coefficient in a full dense least-squares system.
                gas = (1.-s.alpha).numpy()
                ny,nx = gas.shape
                design = np.column_stack((np.repeat(np.eye(ny), nx, axis=0), gas.ravel()))
                explicit = np.linalg.lstsq(design,p.numpy().ravel(),rcond=None)[0][-1]
                gauge = torch.arange(ny,dtype=p.dtype)[:,None] * (100./ny)
                shifted = row_adjusted_phase_pressure(s.alpha,p+gauge)
                if max(abs(shifted-jump),abs(explicit-jump)) > 1.e-9:
                    raise ArithmeticError('row adjustment or independent regression disagrees')
                rows.append(dict(case=case,cells_per_diameter=n,base_units=list(units),
                                 expected_jump_Pa=exact,observed_jump_Pa=jump,
                                 signed_error_percent=100*(jump/exact-1.),
                                 independent_fit_error_Pa=abs(explicit-jump),
                                 row_offset_sensitivity_Pa=abs(shifted-jump),
                                 max_velocity_m_s=scales.velocity_m_s*max(s.u.abs().max().item(),s.v.abs().max().item())))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-against',type=Path)
    args = parser.parse_args()
    rows = measure()
    if args.check_against:
        compare(rows,json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows,indent=2,allow_nan=False))
