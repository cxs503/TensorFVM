"""Separate one-step phase sensitivity to capillary and gravity loads in Hysing Case 2."""
import argparse
import json
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_crossed_endpoint_state import BUBBLE, SI, endpoint, make
from scripts.verify_rt0_independent_clocks import pressure_difference_metrics


def measure(reference):
    duration = reference["duration_s"]
    baseline, converted = (endpoint(s, duration) for s in (SI, BUBBLE))
    dt = reference["common_step_s"]

    def pressure(phase, gravity, capillary):
        s = make(SI)
        s.time = duration
        s.tp.gravity = s.tp.gravity if gravity else 0.
        s.props.surface_tension = capillary
        s.set_alpha(phase.clone())
        s.u = baseline.u.clone()
        s.v = baseline.v.clone()
        s.step(dt)
        return s.p

    def response(gravity, capillary):
        return pressure(converted.alpha, gravity, capillary) - pressure(baseline.alpha, gravity, capillary)

    remaining = response(False, False)
    gravity = response(True, False) - remaining
    capillary = response(False, True) - remaining
    full = response(True, True)
    interaction = full - (remaining + gravity + capillary)
    fields = dict(remaining=remaining,gravity=gravity,capillary=capillary,interaction=interaction)
    total = full - full.mean()
    denominator = total.square().mean()
    shares = {name:float(((field-field.mean())*total).mean()/denominator) for name,field in fields.items()}
    if abs(sum(shares.values())-1.) > 1e-9:
        raise ArithmeticError("load shares do not close")
    stats = {name:pressure_difference_metrics(field,baseline.dx) for name,field in fields.items()}
    stats["full"] = pressure_difference_metrics(full,baseline.dx)
    compare(stats["full"], reference["next_pressure"]["phase_only"])
    return dict(duration_s=duration,common_step_s=dt,phase_pressure=stats,centered_covariance_share=shares)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("--check-against",type=Path)
    args = p.parse_args()
    r = measure(json.loads(args.reference.read_bytes()))
    if args.check_against:
        compare(r,json.loads(args.check_against.read_bytes()))
    print(json.dumps(r,indent=2,allow_nan=False))
