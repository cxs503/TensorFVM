"""Cross restored phases and velocities in the actual next accepted SI step at twelve peaks."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_crossed_endpoint_state import SI, make
from scripts.verify_hysing_peak_curvature_replay import peak_states


def restart(source, phase, velocity, dt):
    solver = make(SI)
    solver.time = source.time
    solver._plic_sweeps = source._plic_sweeps
    solver.set_alpha(phase.clone())
    solver.u, solver.v = (component.clone() for component in velocity)
    solver.p = source.p.clone()
    solver.step(dt)
    return solver


def measure(clock_record, fixed_step):
    rows = []
    for (si, phase, carrier, meta), fixed in zip(peak_states(clock_record),fixed_step,strict=True):
        if meta['time_s'] != fixed['time_s']:
            raise ArithmeticError("accepted-step replay and fixed-clock control use different peak times")
        dt = min(si.stable_time_step(), 3.-si.time)
        native_velocity = si.u, si.v
        sweeps = si._plic_sweeps
        base = restart(si,si.alpha,native_velocity,dt)
        pressure_a = restart(si,phase,native_velocity,dt).p-base.p
        pressure_v = restart(si,si.alpha,carrier,dt).p-base.p
        pressure_both = restart(si,phase,carrier,dt).p-base.p
        si.step(dt)
        for name in ('alpha','u','v','p'):
            if not torch.equal(getattr(si,name),getattr(base,name)):
                raise ArithmeticError(f"native restart does not reproduce the accepted {name} field")
        total = pressure_both-pressure_both.mean()
        variance = total.square().mean()
        components = {}
        for name, raw in (('phase',pressure_a),('velocity',pressure_v),
                          ('interaction',pressure_both-pressure_a-pressure_v)):
            field = raw-raw.mean()
            components[name] = dict(rms_Pa=field.square().mean().sqrt().item(),
                                    covariance_share=((field*total).mean()/variance).item() if variance else None)
        if variance and not math.isclose(sum(v['covariance_share'] for v in components.values()),1.,abs_tol=1e-10):
            raise ArithmeticError("crossed pressure responses do not recover the joint variance")
        rows.append(dict(**meta, accepted_dt_s=dt, start_sweeps=sweeps, next_end_s=si.time,
                         joint_mean_free_rms_Pa=variance.sqrt().item(), components=components,
                         fixed_01ms_joint_rms_Pa=fixed['pressure']['resolved']['joint_mean_free_rms_Pa']))
    return rows


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('clocks',type=Path)
    p.add_argument('fixed',type=Path)
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    rows=measure(json.loads(args.clocks.read_bytes()),json.loads(args.fixed.read_bytes()))
    if args.check_against:
        compare(rows,json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows,indent=2,allow_nan=False))
