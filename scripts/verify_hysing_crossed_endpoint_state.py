"""Cross Hysing phase and velocity fields after independently advancing two unit systems."""
import argparse
import json
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_rt0_independent_clocks import pressure_difference_metrics
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales

SI = HysingUnitScales(1.,1.,1.)
BUBBLE = HysingUnitScales(.5,.7,1000.)


def make(scale):
    return make_hysing_rt0_solver(2,24,unit_scales=scale,formulation="rt0_capillary",
                                  canonical_material_units=True,face_curvature="height_circular_resolved_extension")


def endpoint(scale,duration):
    solver=make(scale)
    end=duration/(scale.length_m/scale.velocity_m_s)
    while solver.time < end:
        solver.step(min(solver.stable_time_step(),end-solver.time))
    return solver


def experiment(duration,archive):
    baseline,converted=(endpoint(scale,duration) for scale in (SI,BUBBLE))
    p_unit=BUBBLE.density_kg_m3*BUBBLE.velocity_m_s**2
    measured=(baseline.p-p_unit*converted.p).abs().max().item()
    raw=next(row for row in archive if row['duration_s']==duration)
    if abs(measured-raw['final_pressure_difference_Pa'])>1e-9:
        raise ArithmeticError("independent endpoint pressure differs from the archived trajectory")
    def following(phase,carrier,carrier_scale,scale):
        s=make(scale)
        s.time=duration/(scale.length_m/scale.velocity_m_s)
        s.set_alpha(phase.alpha.clone())
        s.u=carrier.u.clone()*(carrier_scale.velocity_m_s/scale.velocity_m_s)
        s.v=carrier.v.clone()*(carrier_scale.velocity_m_s/scale.velocity_m_s)
        # The total-pressure solver zeroes the old pressure before its predictor.
        # A common short step controls the clock for all four crossed inputs.
        s.step(.0001/(scale.length_m/scale.velocity_m_s))
        return s.p*(scale.density_kg_m3*scale.velocity_m_s**2)
    base=following(baseline,baseline,SI,SI)
    phase_only=following(converted,baseline,SI,SI)-base
    carrier_only=following(baseline,converted,BUBBLE,SI)-base
    joint=following(converted,converted,BUBBLE,SI)-base
    interaction=joint-phase_only-carrier_only
    native=following(converted,converted,BUBBLE,BUBBLE)
    unit=native-(base+joint)
    observed=native-base
    torch.testing.assert_close(phase_only+carrier_only+interaction+unit,observed,atol=1e-11,rtol=1e-12)
    parts={key:pressure_difference_metrics(value,.5/24)
           for key,value in [('phase_only',phase_only),('velocity_only',carrier_only),
                             ('interaction',interaction),('unit_on_same_state',unit),('total',observed)]}
    centered=observed-observed.mean()
    variance=centered.square().mean()
    shares={key:float(((component-component.mean())*centered).mean()/variance) for key,component in
            [('phase_only',phase_only),('velocity_only',carrier_only),('interaction',interaction),
             ('unit_on_same_state',unit)]} if variance>0 else {}
    if shares and abs(sum(shares.values())-1)>1e-9:
        raise ArithmeticError("pressure covariance decomposition failed")
    return dict(duration_s=duration,common_step_s=.0001,prior_raw_max_Pa=measured,
                next_pressure=parts,centered_covariance_share=shares)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--duration',type=float,choices=(.25,1.,3.),required=True)
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    result=experiment(args.duration,json.loads(args.archive.read_text()))
    if args.check_against:
        compare(result,json.loads(args.check_against.read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
