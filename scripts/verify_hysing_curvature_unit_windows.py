"""Locate phase and pressure disagreement on independently evolved Hysing trajectories."""
import argparse
import json
import math
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_crossed_endpoint_state import BUBBLE, SI
from scripts.verify_rt0_independent_clocks import phase_pressure_residuals
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver


def run(control):
    cells = control["cells_per_diameter"]
    curvature = control["face_curvature"]
    time_unit = BUBBLE.length_m / BUBBLE.velocity_m_s
    pressure_unit = BUBBLE.density_kg_m3 * BUBBLE.velocity_m_s**2
    end_s = control["duration_s"]

    def make(scale):
        return make_hysing_rt0_solver(2, cells, unit_scales=scale, formulation="rt0_capillary",
                                      face_curvature=curvature, canonical_material_units=True)

    native, converted = make(SI), make(BUBBLE)
    samples = []
    while native.time < end_s or converted.time < end_s / time_unit:
        for state, end in ((native, end_s), (converted, end_s / time_unit)):
            if state.time < end:
                state.step(min(state.stable_time_step(), end - state.time))
        if native.time < (len(samples) + 1) * end_s / 12:
            continue
        dp = native.p - converted.p * pressure_unit
        samples.append(dict(si_time_s=native.time, converted_time_s=converted.time * time_unit,
                            si_steps=native._plic_sweeps, converted_steps=converted._plic_sweeps,
                            max_pressure_Pa=dp.abs().max().item(),
                            max_fraction=(native.alpha-converted.alpha).abs().max().item(),
                            phase_pressure=phase_pressure_residuals(dp,native.alpha,converted.alpha,native.dx,native.dy)))
    if len(samples) != 12 or samples[-1]["converted_steps"] != control["converted_steps"]:
        raise ArithmeticError("endpoint step counts or sampling windows differ from the independent control")
    for measured, reference in ((native._plic_sweeps, control["si_steps"]),
                                (samples[-1]["max_pressure_Pa"], control["final_pressure_difference_Pa"]),
                                (samples[-1]["max_fraction"], control["final_fraction_difference"])):
        if not math.isclose(measured, reference, rel_tol=1e-10, abs_tol=1e-13):
            raise ArithmeticError("endpoint differs from the archived independent run")
    return dict(cells_per_diameter=cells, face_curvature=curvature, samples=samples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    control, = json.loads(args.control.read_bytes())
    if (control["model"], control["duration_s"], control.get("case", 2), control["canonical_material_units"],
            control["length_unit_m"], control["velocity_unit_m_s"], control["density_unit_kg_m3"]) != (
            "rt0_capillary", 3., 2, True, BUBBLE.length_m, BUBBLE.velocity_m_s, BUBBLE.density_kg_m3):
        p.error("expected the canonical three-second Case 2 unit pair")
    result = run(control)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
