"""Compare density units at a common physical endpoint using independent adaptive steps."""
import argparse
import json
import math
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_moving_pressure import trial_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales, make_hysing_solver


def run(cells, duration, density_unit, model="rt0_specific_stokes"):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")

    def solve(scale):
        solver = make_hysing_solver(
            2, cells, "plic", solver_type=trial_solver(model), exact_disc=True,
            material_momentum=True, relative_material_momentum=True, conservative_stress=True,
            harmonic_vertex=True, curvature="height_parabola", unit_scales=HysingUnitScales(1., 1., scale),
        )
        times = []
        while solver.time < duration:
            solver.step(min(solver.stable_time_step(), duration - solver.time))
            times.append(solver.time)
        return solver, times

    si, si_times = solve(1.)
    converted, converted_times = solve(density_unit)
    clock_skew = [abs(a - b) for a, b in zip(si_times, converted_times)]
    first_difference = next((i for i, skew in enumerate(clock_skew, start=1) if skew), None)
    if first_difference is None and len(si_times) != len(converted_times):
        first_difference = len(clock_skew) + 1
    return dict(
        model=model, cells_per_diameter=cells, duration_s=duration, density_unit_kg_m3=density_unit,
        si_steps=len(si_times), converted_steps=len(converted_times),
        first_different_accepted_clock=first_difference, peak_equal_index_clock_skew_s=max(clock_skew),
        final_fraction_difference=(si.alpha - converted.alpha).abs().max().item(),
        final_velocity_difference_m_s=max((si.u - converted.u).abs().max().item(),
                                          (si.v - converted.v).abs().max().item()),
        final_pressure_difference_Pa=(si.p - density_unit * converted.p).abs().max().item(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--density-unit", type=float, required=True)
    parser.add_argument("--model", choices=("rt0_stokes", "rt0_specific_stokes", "rt0_specific_clock"),
                        default="rt0_specific_stokes")
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = run(args.cells, args.duration, args.density_unit, args.model)
    if args.check_against:
        archive = json.loads(args.check_against.read_text())
        keys = ("model", "duration_s", "density_unit_kg_m3", "cells_per_diameter")
        rows = [row for row in archive if all(row[k] == result[k] for k in keys)]
        if len(rows) != 1:
            parser.error("expected one matching archived independent run")
        compare(result, rows[0])
    print(json.dumps(result, indent=2, allow_nan=False))
