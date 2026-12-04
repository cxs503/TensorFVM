"""Measure a total-pressure PLIC projection on moving Hysing Case 2 fractions."""
import argparse
import json
from functools import partial
from pathlib import Path

from scripts.compare_hysing_shape_units import summarize
from scripts.verify_hysing_units import compare
from tensorfvm.bounded_plic_pressure import project_bounded_plic_velocity
from tensorfvm.plic_pressure import project_plic_velocity
from tensorfvm.two_phase_solver import TwoPhaseSolver
from tensorfvm.twophase_gap.hysing_rt0 import (
    CapillaryWorkTrial, ImplicitStressWorkTrial, MovingPressureTrial, RT0PressureTrial, RT0_PRESSURE_TRIALS,
    SpecificClockTrial, SpecificStressWorkTrial,
)
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales


def trial_solver(model):
    if model in RT0_PRESSURE_TRIALS:
        return RT0_PRESSURE_TRIALS[model]
    if model == "rt0_planar_stokes":
        return partial(SpecificClockTrial, planar_viscous_stress=True)
    if model in ("rt0_matched_specific_clock", "rt0_matched_specific_jump"):
        return partial(SpecificClockTrial, match_transport_normal=True, interface_traction=model == "rt0_matched_specific_jump")
    if model == "rt0_specific_clock":
        return SpecificClockTrial
    if model == "rt0_specific_stokes":
        return SpecificStressWorkTrial
    if model in ("rt0_stokes", "rt0_subcells2_stokes"):
        return partial(ImplicitStressWorkTrial, refinement=2 if model == "rt0_subcells2_stokes" else 1)
    if model == "arithmetic":
        return TwoPhaseSolver
    if model == "rt0_subcells2_capillary":
        return partial(CapillaryWorkTrial, refinement=2)
    if model == "rt0":
        return RT0PressureTrial
    return partial(
        MovingPressureTrial, normalize_density=(model == "plic_normalized"),
        projection=project_bounded_plic_velocity if model == "plic_bounded" else project_plic_velocity,
    )


def study(reference, cells, duration, model, *, density_unit=1000., relative_momentum=False,
          length_unit=1., velocity_unit=1.):
    row = compare(
        2, cells, duration, "plic", exact_disc=True, material_momentum=True,
        conservative_stress=True, harmonic_vertex=True, curvature="height_parabola",
        unit_scales=HysingUnitScales(length_unit, velocity_unit, density_unit), audit_fields=True,
        relative_material_momentum=relative_momentum,
        continue_on_step_mismatch=True, solver_type=trial_solver(model),
    )
    report = dict(passed=row["passed"], exact_disc=True, vof_scheme="plic", runs=[row])
    independent = summarize(report, reference, include_failed=True)
    result = dict(model=model, run=row, reference=independent)
    if relative_momentum:
        result["relative_material_momentum"] = True
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--cells", required=True, type=int)
    parser.add_argument("--duration", required=True, type=float)
    parser.add_argument("--model", required=True, choices=("arithmetic", "plic", "plic_normalized", "plic_bounded", "rt0", "rt0_subcells2", "rt0_matched_capillary", "rt0_capillary", "rt0_subcells2_capillary", "rt0_stokes", "rt0_subcells2_stokes", "rt0_specific_stokes", "rt0_specific_clock", "rt0_matched_specific_clock", "rt0_matched_specific_jump", "rt0_planar_stokes"))
    parser.add_argument("--check-against", type=Path)
    parser.add_argument("--length-unit", type=float, default=1.)
    parser.add_argument("--velocity-unit", type=float, default=1.)
    parser.add_argument("--density-unit", type=float, default=1000.)
    parser.add_argument("--relative-momentum", action="store_true")
    args = parser.parse_args()
    result = study(args.reference, args.cells, args.duration, args.model, density_unit=args.density_unit,
                   relative_momentum=args.relative_momentum, length_unit=args.length_unit, velocity_unit=args.velocity_unit)
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare as compare_archive
        rows = json.loads(args.check_against.read_text())
        matching = [
            row for row in rows if row["model"] == args.model
            and row["run"]["cells_per_diameter"] == args.cells
            and row["run"]["requested_duration_s"] == args.duration
            and row["run"]["unit_scales"]["density_kg_m3"] == args.density_unit
            and row["run"]["unit_scales"]["length_m"] == args.length_unit
            and row["run"]["unit_scales"]["velocity_m_s"] == args.velocity_unit
            and row.get("relative_material_momentum", False) == args.relative_momentum
        ]
        if len(matching) != 1:
            parser.error("expected one matching archived trajectory")
        compare_archive(result, matching[0])
    print(json.dumps(result, indent=2, allow_nan=False))
