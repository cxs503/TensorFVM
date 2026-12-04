"""Resolve the measured length-weighted pressure discrepancy on its actual accepted step."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_crossed_endpoint_state import BUBBLE, SI
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver


def make(cells, scale):
    return make_hysing_rt0_solver(2, cells, unit_scales=scale, formulation="rt0_capillary",
                                  canonical_material_units=True, face_curvature="height_circular_length_extension")


def advance(state, end):
    state.step(min(state.stable_time_step(), end - state.time))


def replay(source, cells, scale, alpha, u, v, dt):
    trial = make(cells, scale)
    trial.time = source.time
    trial._plic_sweeps = source._plic_sweeps
    trial.set_alpha(alpha.clone())
    trial.u, trial.v, trial.p = u.clone(), v.clone(), source.p.clone()
    trial.step(dt)
    return trial


def measure(control):
    cells = control["cells_per_diameter"]
    if control["face_curvature"] != "height_circular_length_extension":
        raise ValueError("expected a length-weighted curvature archive")
    time_unit = BUBBLE.length_m / BUBBLE.velocity_m_s
    pressure_unit = BUBBLE.density_kg_m3 * BUBBLE.velocity_m_s**2
    si, other = make(cells, SI), make(cells, BUBBLE)
    rows = []
    for sample in control["samples"]:
        target = sample["si_steps"]
        if target != sample["converted_steps"] or target <= si._plic_sweeps:
            raise ValueError("crossed inputs require advancing, equal step indices")
        while si._plic_sweeps < target - 1:
            advance(si, 3.)
            advance(other, 3. / time_unit)
        dt = min(si.stable_time_step(), 3. - si.time)
        dt_other = min(other.stable_time_step(), 3. / time_unit - other.time)
        u, v = other.u * BUBBLE.velocity_m_s, other.v * BUBBLE.velocity_m_s
        base = replay(si, cells, SI, si.alpha, si.u, si.v, dt)
        phase = replay(si, cells, SI, other.alpha, si.u, si.v, dt).p - base.p
        velocity = replay(si, cells, SI, si.alpha, u, v, dt).p - base.p
        joint = replay(si, cells, SI, other.alpha, u, v, dt).p
        rescheduled = replay(si, cells, SI, other.alpha, u, v, dt_other * time_unit).p
        native_other = replay(other, cells, BUBBLE, other.alpha, other.u, other.v, dt_other)
        si.step(dt)
        other.step(dt_other)
        for actual, restored in ((si, base), (other, native_other)):
            for field in ("alpha", "u", "v", "p"):
                if not torch.equal(getattr(actual, field), getattr(restored, field)):
                    raise ArithmeticError(f"native restart failed for {field}")
        measured = other.p * pressure_unit - si.p
        centered = measured - measured.mean()
        peak = centered.abs().max().item()
        if (si.time != sample["si_time_s"] or other.time*time_unit != sample["converted_time_s"]
                or not math.isclose(peak, abs(sample["phase_pressure"]["peak_signed_centered_Pa"]),
                                    rel_tol=1.e-10, abs_tol=1.e-13)):
            raise ArithmeticError("independent pressure and clock control failed")
        components = dict(phase=phase, velocity=velocity, interaction=joint-base.p-phase-velocity,
                          step_size=rescheduled-joint, remaining_unit_difference=other.p*pressure_unit-rescheduled)
        variance = centered.square().mean()
        response = {}
        for key, field in components.items():
            fluctuation = field-field.mean()
            response[key] = dict(rms_Pa=fluctuation.square().mean().sqrt().item(),
                                 covariance_share=(fluctuation*centered).mean().item()/variance.item()
                                 if variance.item() else None)
        torch.testing.assert_close(sum(components.values()), measured, atol=1.e-12, rtol=1.e-10)
        if variance.item() and not math.isclose(sum(r["covariance_share"] for r in response.values()),
                                                1., abs_tol=1.e-8):
            raise ArithmeticError("signed pressure covariance shares do not sum to one")
        rows.append(dict(step=target, si_time_s=si.time, si_step_s=dt, converted_step_s=dt_other*time_unit,
                         centered_rms_Pa=variance.sqrt().item(), centered_max_Pa=peak, sources=response))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    rows = measure(json.loads(args.control.read_bytes()))
    if args.check_against:
        compare(rows, json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows, indent=2, allow_nan=False))
