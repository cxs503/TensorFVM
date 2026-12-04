"""Project the Case 2 unit pressure residual onto row means and a phase contrast."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_rt0_independent_clocks import pressure_difference_metrics
from tensorfvm.twophase_gap.hysing_gate import row_adjusted_phase_pressure


def decompose(alpha, difference):
    gas = 1.-alpha
    gas_centered = gas-gas.mean(dim=1,keepdim=True)
    centered = difference-difference.mean()
    row_mean = centered.mean(dim=1,keepdim=True).expand_as(centered)
    coefficient = row_adjusted_phase_pressure(alpha, difference)
    phase = coefficient*gas_centered
    other = centered-row_mean-phase
    total = centered.square().mean().item()
    if total == 0.:
        raise ValueError('nonzero pressure variance required')
    parts = {}
    for name,field in [('row_background',row_mean),('phase_contrast',phase),('remaining',other)]:
        variance = field.square().mean().item()
        parts[name] = dict(rms_Pa=variance**.5, variance_share=variance/total,
                           maximum_absolute_Pa=field.abs().max().item())
    if abs(sum(x['variance_share'] for x in parts.values())-1.) > 1e-11:
        raise ArithmeticError('orthogonal variance contributions do not close')
    return dict(phase_coefficient_Pa=coefficient, centered_rms_Pa=total**.5, parts=parts)


def measure(state, reference):
    raw, = [r for r in reference if r['cells_per_diameter']==24]
    a = torch.from_numpy(state['si_alpha'])
    b = torch.from_numpy(state['restored_alpha'])
    p = torch.from_numpy(state['si_p_Pa'])
    q = torch.from_numpy(state['restored_p_Pa'])
    difference = p-q
    compare(pressure_difference_metrics(difference,.5/24), raw['pressure_gauge'])
    result = decompose((a+b)/2,difference)
    result.update(si_phase_contrast_Pa=row_adjusted_phase_pressure(a,p),
                  restored_phase_contrast_Pa=row_adjusted_phase_pressure(b,q))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('state',type=Path)
    p.add_argument('regions',type=Path)
    p.add_argument('--check-against',type=Path)
    args = p.parse_args()
    with np.load(args.state,allow_pickle=False) as state:
        r = measure(state,json.loads(args.regions.read_bytes()))
    if args.check_against:
        compare(r,json.loads(args.check_against.read_bytes()))
    print(json.dumps(r,indent=2,allow_nan=False))
