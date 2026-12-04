"""Restore common physical states under alternative units while preserving split sweep order."""
import argparse
import json
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_crossed_endpoint_state import BUBBLE, SI
from scripts.verify_rt0_independent_clocks import pressure_difference_metrics
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver


def make(scale, complementary):
    return make_hysing_rt0_solver(2, 8, unit_scales=scale, formulation='rt0_capillary',
                                  canonical_material_units=True, face_curvature='height_circular_resolved_extension',
                                  complementary_split_flux=complementary)


def restored(state, scale, complementary):
    s = make(scale, complementary)
    s.time = state.time * scale.velocity_m_s / scale.length_m
    s.set_alpha(state.alpha.clone())
    s.u = state.u.clone() / scale.velocity_m_s
    s.v = state.v.clone() / scale.velocity_m_s
    s.p = state.p.clone() / (scale.density_kg_m3 * scale.velocity_m_s**2)
    s._plic_sweeps = state._plic_sweeps
    return s


def run(complementary):
    state = make(SI, complementary)
    rows = []
    while state.time < 3.:
        dt = min(state.stable_time_step(), 3.-state.time)
        if len(rows) < 12 and state.time >= len(rows)*.25:
            t = state.time
            parity = state._plic_sweeps % 2
            native = restored(state, SI, complementary)
            other = restored(state, BUBBLE, complementary)
            native.step(dt)
            other.step(dt * BUBBLE.velocity_m_s / BUBBLE.length_m)
            state.step(dt)
            for field in ('alpha','u','v','p'):
                if not torch.equal(getattr(native,field), getattr(state,field)):
                    raise ArithmeticError(f'native restart failed to reproduce {field} at {t} s')
            dp = state.p - other.p * (BUBBLE.density_kg_m3*BUBBLE.velocity_m_s**2)
            rows.append(dict(start_s=t,dt_s=dt,order='yx' if parity else 'xy',
                             alpha_max=(state.alpha-other.alpha).abs().max().item(),
                             velocity_max_m_s=max((getattr(state,k)-getattr(other,k)*BUBBLE.velocity_m_s).abs().max().item()
                                                  for k in ('u','v')),
                             pressure=pressure_difference_metrics(dp,state.dx)))
        else:
            state.step(dt)
    if len(rows)!=12:
        raise ArithmeticError('missing sampling window')
    minor = torch.minimum(state.alpha, 1.-state.alpha)
    trace = (minor > 0.) & (minor <= 1.e-12)
    return dict(complementary_split_flux=complementary, accepted_steps=state._plic_sweeps,
                terminal_trace_cells=trace.sum().item(),
                terminal_trace_area_cm2=minor[trace].sum().item()*state.dx*state.dy*1.e4, samples=rows)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    result=[run(mode) for mode in (False,True)]
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
