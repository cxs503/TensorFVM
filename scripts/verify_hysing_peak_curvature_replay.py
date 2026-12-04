"""Replay both physical phases at independently archived peaks in twelve pressure windows."""
import argparse
import json
import math
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_crossed_endpoint_state import SI, BUBBLE, make
from scripts.verify_hysing_time_aligned_pressure import interpolate
from scripts.verify_rt0_independent_clocks import pressure_difference_metrics
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver


def response(si, phase, method, *, carrier=None):
    s = make_hysing_rt0_solver(2,24,unit_scales=SI,formulation="rt0_capillary",
                               canonical_material_units=True,face_curvature=method)
    s.time = si.time
    s.set_alpha(phase.clone())
    u, v = (si.u, si.v) if carrier is None else carrier
    s.u, s.v = u.clone(), v.clone()
    s.step(.0001)
    return s.p


def peak_states(reference):
    record, = [r for r in reference if r["cells_per_diameter"]==24 and
               r.get("face_curvature","height_circular_resolved_extension")=="height_circular_resolved_extension"]
    si, other = make(SI), make(BUBBLE)
    time_unit = BUBBLE.length_m/BUBBLE.velocity_m_s
    pressure_unit = BUBBLE.density_kg_m3*BUBBLE.velocity_m_s**2
    left_t = right_t = 0.
    right_alpha = other.alpha.clone()
    right_pressure = other.p*pressure_unit
    right_uv = (other.u*BUBBLE.velocity_m_s, other.v*BUBBLE.velocity_m_s)
    for window in record["windows"]:
        target = window["mean_free_max_Pa_time_s"]
        # Preserve each adaptive trajectory's original 3 s terminal clipping.
        # The target belongs to the SI clock, not necessarily the other clock.
        while si.time < target:
            si.step(min(si.stable_time_step(),3.-si.time))
        if si.time != target:
            raise ArithmeticError("archived peak is not on the reproduced SI clock")
        while right_t < target:
            left_t, left_alpha, left_pressure = right_t, right_alpha, right_pressure
            left_uv = right_uv
            other.step(min(other.stable_time_step(),3./time_unit-other.time))
            right_t = 3. if other.time==3./time_unit else other.time*time_unit
            right_uv = (other.u*BUBBLE.velocity_m_s, other.v*BUBBLE.velocity_m_s)
            right_alpha = other.alpha.clone()
            right_pressure = other.p*pressure_unit
            if right_t <= left_t:
                raise ArithmeticError("converted clock stalled")
        alpha = interpolate(left_alpha,right_alpha,left_t,right_t,target)
        pressure = interpolate(left_pressure,right_pressure,left_t,right_t,target)
        difference = si.p-pressure
        peak = (difference-difference.mean()).abs().max().item()
        if not math.isclose(peak,window["mean_free_max_Pa"],rel_tol=1e-9,abs_tol=1e-10):
            raise ArithmeticError("failed to recover the independently archived peak")
        carrier = tuple(interpolate(l,r,left_t,right_t,target) for l,r in zip(left_uv,right_uv))
        yield si, alpha, carrier, dict(window_s=[window["start_s"],window["end_s"]], time_s=target,
                                      converted_bracket_s=[left_t,right_t], prior_pressure_peak_Pa=peak,
                                      phase_difference_max=(si.alpha-alpha).abs().max().item())


def measure(reference):
    result = []
    for si,alpha,_,sample in peak_states(reference):
        methods = {}
        for name in ("resolved","length","weighted_frame","length_weighted_frame"):
            method = "height_circular_"+name+"_extension"
            dp = response(si,alpha,method)-response(si,si.alpha,method)
            metrics = pressure_difference_metrics(dp,si.dx)
            methods[name] = {k:metrics[k] for k in ("mean_free_rms_Pa","mean_free_max_Pa")}
        result.append(dict(**sample,next_pressure=methods))
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    result=measure(json.loads(args.archive.read_bytes()))
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
