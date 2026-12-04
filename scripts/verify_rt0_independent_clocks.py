"""Compare density units at a common physical endpoint using independent adaptive steps."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_moving_pressure import trial_solver
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales, make_hysing_solver


def pressure_difference_metrics(pressure_error, cell_size_m):
    """Separate the constant pressure offset from spatial disagreement in SI."""
    offset = pressure_error.mean()
    centered = pressure_error - offset
    jump_x = torch.diff(pressure_error, dim=1).abs().max().item()
    jump_y = torch.diff(pressure_error, dim=0).abs().max().item()
    rms = pressure_error.square().mean().sqrt().item()
    centered_rms = centered.square().mean().sqrt().item()
    if not math.isclose(rms*rms, offset.item()**2 + centered_rms**2,
                        rel_tol=1e-12, abs_tol=1e-24):
        raise ArithmeticError("pressure mean and fluctuations do not recover mean square")
    return dict(offset_Pa=offset.item(), rms_Pa=rms, mean_free_rms_Pa=centered_rms,
                mean_free_max_Pa=centered.abs().max().item(),
                x_jump_max_Pa=jump_x, y_jump_max_Pa=jump_y,
                gradient_component_max_Pa_m=max(jump_x, jump_y)/cell_size_m)


def phase_pressure_residuals(error, alpha_si, alpha_converted, dx, dy):
    """Partition a mean-free cell pressure error by phase agreement at the endpoint."""
    if error.shape != alpha_si.shape or error.shape != alpha_converted.shape:
        raise ValueError("pressure and both liquid fraction fields must share a grid")
    centered = error - error.mean()
    square = centered.square()
    total = square.sum().item()
    cutoff = 1e-6
    gas = (alpha_si <= cutoff) & (alpha_converted <= cutoff)
    liquid = (alpha_si >= 1-cutoff) & (alpha_converted >= 1-cutoff)
    regions = {}
    for name, mask in (("gas", gas), ("liquid", liquid), ("mixed_or_disagreeing", ~(gas | liquid))):
        samples = centered[mask]
        energy = square[mask].sum().item()
        regions[name] = dict(cells=samples.numel(), squared_error_sum_Pa2=energy,
                             squared_error_share=energy/total if total else 0.,
                             rms_Pa=math.sqrt(energy/samples.numel()) if samples.numel() else None)
    if not math.isclose(sum(r["squared_error_sum_Pa2"] for r in regions.values()), total, rel_tol=1e-12):
        raise ArithmeticError("regional budgets do not recover the full pressure residual")
    y, x = divmod(centered.abs().argmax().item(), error.shape[1])
    return dict(pure_phase_tolerance=cutoff, regions=regions, peak_cell_center_m=[(x+.5)*dx,(y+.5)*dy],
                peak_signed_centered_Pa=centered[y,x].item(), peak_alpha_si=alpha_si[y,x].item(),
                peak_alpha_converted=alpha_converted[y,x].item())


def rise_speed_budget(alpha_si, v_si, alpha_converted, v_converted):
    """Split converted-minus-SI cell-centred gas speed on a common uniform grid.

    Both face fields are already in m/s. Normalize the gas area in each
    trajectory separately, then use the symmetric product-difference identity.
    """
    from tensorfvm.twophase_gap.hysing_gate import bubble_metrics

    if alpha_si.ndim != 2 or alpha_si.shape != alpha_converted.shape:
        raise ValueError("both liquid fields must share a two-dimensional grid")
    expected_faces = (alpha_si.shape[0] + 1, alpha_si.shape[1])
    if v_si.shape != expected_faces or v_converted.shape != expected_faces:
        raise ValueError("both vertical velocity fields must be staggered on the common grid")
    weights, speeds, means = [], [], []
    for alpha, faces in ((alpha_si, v_si), (alpha_converted, v_converted)):
        measured = bubble_metrics(alpha, 1., 1., vertical_face_velocity=faces,
                                  compute_circularity=False)["rise_velocity"]
        if measured is None:
            raise ValueError("rise velocity requires nonempty gas in both states")
        gas = 1 - alpha
        weights.append(gas / gas.sum())
        speeds.append((faces[:-1] + faces[1:]) * .5)
        means.append(measured)
    field = ((weights[0] + weights[1]) * .5 * (speeds[1] - speeds[0])).sum().item()
    phase = ((weights[1] - weights[0]) * .5 * (speeds[0] + speeds[1])).sum().item()
    difference = means[1] - means[0]
    residual = difference - field - phase
    scale = max(v_si.abs().max().item(), v_converted.abs().max().item())
    if abs(residual) > 64 * torch.finfo(v_si.dtype).eps * scale:
        raise ArithmeticError("rise velocity contributions do not recover the observed change")
    return dict(si_m_s=means[0], converted_m_s=means[1], difference_m_s=difference,
                velocity_field_m_s=field, gas_weights_m_s=phase, closure_residual_m_s=residual)


def run(cells, duration, density_unit, model="rt0_specific_stokes", *, length_unit=1., velocity_unit=1.,
        face_curvature="height_parabola", canonical_material_units=False, case=2, rise_budget=False, pressure_gauge=False, pressure_regions=False, wall_load=False, complementary_split_flux=False, direct_phase_flux=False, stable_step_fraction=1., viscous_bound_iterations=0, si_step_estimator=False, step_significand_bits=None, transport_reconstruction="youngs"):
    if not 0. < stable_step_fraction <= 1.:
        raise ValueError("stable step fraction must lie in (0, 1]")
    if case not in (1, 2):
        raise ValueError("expected Hysing case 1 or 2")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")

    if (face_curvature != "height_parabola" or canonical_material_units) and model != "rt0_capillary":
        raise ValueError("this curvature comparison requires rt0_capillary")

    if si_step_estimator and (not canonical_material_units or model != "rt0_capillary"):
        raise ValueError("SI step estimation requires rt0_capillary with canonical material units")

    if step_significand_bits is not None and model != "rt0_capillary":
        raise ValueError("physical step rounding requires rt0_capillary")

    def solve(scale):
        time_unit = scale.length_m / scale.velocity_m_s
        end = duration / time_unit
        if model == "rt0_capillary":
            solver = make_hysing_rt0_solver(case, cells, unit_scales=scale, transport_reconstruction=transport_reconstruction, formulation=model, viscous_bound_iterations=viscous_bound_iterations,
                                             si_step_estimator=si_step_estimator, step_significand_bits=step_significand_bits,
                                             face_curvature=face_curvature, canonical_material_units=canonical_material_units,
                                             complementary_split_flux=complementary_split_flux, direct_phase_flux=direct_phase_flux)
        elif model in ("rt0_specific_clock", "rt0_planar_stokes"):
            solver = make_hysing_rt0_solver(case, cells, unit_scales=scale, transport_reconstruction=transport_reconstruction, viscous_bound_iterations=viscous_bound_iterations, planar_viscous_stress=model=="rt0_planar_stokes",
                                             complementary_split_flux=complementary_split_flux, direct_phase_flux=direct_phase_flux)
        else:
            solver = make_hysing_solver(
                case, cells, "plic", reconstruction=transport_reconstruction, solver_type=trial_solver(model), exact_disc=True, viscous_bound_iterations=viscous_bound_iterations,
                material_momentum=True, relative_material_momentum=True, conservative_stress=True,
                complementary_split_flux=complementary_split_flux, direct_phase_flux=direct_phase_flux,
                harmonic_vertex=True, curvature="height_parabola", unit_scales=scale,
            )
        times = []
        while solver.time < end:
            solver.step(min(stable_step_fraction * solver.stable_time_step(), end - solver.time))
            times.append(solver.time * time_unit)
        return solver, times

    si, si_times = solve(HysingUnitScales(1., 1., 1.))
    converted, converted_times = solve(HysingUnitScales(length_unit, velocity_unit, density_unit))
    clock_skew = [abs(a - b) for a, b in zip(si_times, converted_times)]
    first_difference = next((i for i, skew in enumerate(clock_skew, start=1) if skew), None)
    if first_difference is None and len(si_times) != len(converted_times):
        first_difference = len(clock_skew) + 1
    result = dict(
        model=model, cells_per_diameter=cells, duration_s=duration, density_unit_kg_m3=density_unit,
        si_steps=len(si_times), converted_steps=len(converted_times),
        first_different_accepted_clock=first_difference, peak_equal_index_clock_skew_s=max(clock_skew),
        final_fraction_difference=(si.alpha - converted.alpha).abs().max().item(),
        final_velocity_difference_m_s=max((si.u - velocity_unit * converted.u).abs().max().item(),
                                          (si.v - velocity_unit * converted.v).abs().max().item()),
        final_pressure_difference_Pa=(si.p - (density_unit * velocity_unit**2) * converted.p).abs().max().item(),
    )

    if transport_reconstruction != "youngs":
        result["transport_reconstruction"] = transport_reconstruction
    if step_significand_bits is not None:
        result["step_significand_bits"] = step_significand_bits
    if si_step_estimator:
        result["si_step_estimator"] = True
    if viscous_bound_iterations:
        result["viscous_bound_iterations"] = viscous_bound_iterations
    if stable_step_fraction != 1.:
        result["stable_step_fraction"] = stable_step_fraction
    if rise_budget:
        result["rise_speed_budget"] = rise_speed_budget(si.alpha, si.v, converted.alpha, velocity_unit * converted.v)
    if wall_load:
        from tensorfvm.twophase_gap.wall_pressure import tank_pressure_load

        pressure_si = converted.p * (density_unit * velocity_unit**2)
        loads = {name: tank_pressure_load(field, si.dx, si.dy) for name,field in (
            ("si", si.p), ("converted", pressure_si), ("si_minus_converted", si.p-pressure_si))}
        for key, residual in loads["si_minus_converted"].items():
            if not math.isclose(loads["si"][key]-loads["converted"][key], residual, abs_tol=1e-9, rel_tol=1e-10):
                raise ArithmeticError("boundary pressure load difference fails linear superposition")
        result["wall_pressure_load"] = loads
    if pressure_gauge or pressure_regions:
        error = si.p - density_unit * velocity_unit**2 * converted.p
        if pressure_gauge:
            result["pressure_gauge"] = pressure_difference_metrics(error, si.dx)
        if pressure_regions:
            result["pressure_regions"] = phase_pressure_residuals(error, si.alpha, converted.alpha, si.dx, si.dy)
    if complementary_split_flux:
        result["complementary_split_flux"] = True
    if direct_phase_flux:
        result["direct_phase_flux"] = True
    if case != 2:
        result["case"] = case
    if canonical_material_units:
        result["canonical_material_units"] = True
    if face_curvature != "height_parabola":
        result["face_curvature"] = face_curvature
    if length_unit != 1. or velocity_unit != 1.:
        result.update(length_unit_m=length_unit, velocity_unit_m_s=velocity_unit,
                      converted_endpoint_time_s=converted_times[-1])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport-reconstruction", choices=("youngs", "elvira", "lvira", "elvira_l1", "lvira_l1"), default="youngs")
    parser.add_argument("--step-significand-bits", type=int)
    parser.add_argument("--si-step-estimator", action="store_true")
    parser.add_argument("--viscous-bound-iterations", type=int, default=0,
                        help="positive diagonal rescalings of the explicit viscous step bound")
    parser.add_argument("--stable-step-fraction", type=float, default=1.,
                        help="multiply each trajectory's own stable step before truncating at its endpoint")
    parser.add_argument("--case", type=int, choices=(1,2), default=2)
    parser.add_argument("--cells", type=int, required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--length-unit", type=float, default=1.)
    parser.add_argument("--velocity-unit", type=float, default=1.)
    parser.add_argument("--density-unit", type=float, required=True)
    parser.add_argument("--model", choices=("rt0_capillary", "rt0_stokes", "rt0_specific_stokes", "rt0_specific_clock", "rt0_planar_stokes"),
                        default="rt0_specific_stokes")
    parser.add_argument("--direct-phase-flux", action="store_true", help="integrate each phase directly for uniform face velocities")
    parser.add_argument("--complementary-split-flux", action="store_true")
    parser.add_argument("--canonical-material-units", action="store_true", help="use the published explicit RT0 material coefficients")
    parser.add_argument("--face-curvature", choices=("height_parabola", "height_circular", "height_circular_extended", "height_circular_fitted_extension", "height_circular_resolved_extension", "height_circular_length_extension", "height_circular_angular_extension", "height_circular_local_length_extension", "height_circular_length_weighted_frame_extension", "height_circular_facet_midpoint_extension", "height_circular_integrated_segment_extension", "height_circular_projected_average_extension", "height_circular_limited_extension", "height_circular_tangent_force_extension", "height_circular_arc_average_extension", "height_circular_weighted_frame_extension", "height_circular_opposite_extension"),
                        default="height_parabola")
    parser.add_argument("--check-against", type=Path)
    parser.add_argument("--wall-load", action="store_true", help="compare gauge-invariant pressure loads on the four tank walls")
    parser.add_argument("--rise-speed-budget", action="store_true", help="split the cell-centred mean rise-speed change in SI")
    parser.add_argument("--pressure-gauge", action="store_true",
                        help="compare pressure fluctuations and adjacent-cell pressure differences in SI")
    parser.add_argument("--pressure-regions", action="store_true",
                        help="partition mean-free pressure residuals by both endpoint phase fields")
    args = parser.parse_args()
    result = run(args.cells, args.duration, args.density_unit, args.model, length_unit=args.length_unit,
                 velocity_unit=args.velocity_unit, face_curvature=args.face_curvature,
                 canonical_material_units=args.canonical_material_units, case=args.case, rise_budget=args.rise_speed_budget, pressure_gauge=args.pressure_gauge,
                 pressure_regions=args.pressure_regions, wall_load=args.wall_load, complementary_split_flux=args.complementary_split_flux, direct_phase_flux=args.direct_phase_flux, stable_step_fraction=args.stable_step_fraction,
                 viscous_bound_iterations=args.viscous_bound_iterations, si_step_estimator=args.si_step_estimator, step_significand_bits=args.step_significand_bits,
                 transport_reconstruction=args.transport_reconstruction)
    if args.check_against:
        archive = json.loads(args.check_against.read_text())
        keys = ("model", "duration_s", "density_unit_kg_m3", "cells_per_diameter")
        rows = [row for row in archive if all(row[k] == result[k] for k in keys)
                and ("rise_speed_budget" in row) == args.rise_speed_budget
                and ("pressure_regions" in row) == args.pressure_regions
                and ("wall_pressure_load" in row) == args.wall_load
                and ("pressure_gauge" in row) == args.pressure_gauge
                and row.get("step_significand_bits") == args.step_significand_bits
                and row.get("si_step_estimator", False) == args.si_step_estimator
                and row.get("viscous_bound_iterations", 0) == args.viscous_bound_iterations
                and row.get("stable_step_fraction", 1.) == args.stable_step_fraction
                and row.get("direct_phase_flux", False) == args.direct_phase_flux
                and row.get("complementary_split_flux", False) == args.complementary_split_flux
                and row.get("transport_reconstruction", "youngs") == args.transport_reconstruction
                and row.get("case", 2) == args.case
                and row.get("canonical_material_units", False) == args.canonical_material_units
                and row.get("face_curvature", "height_parabola") == args.face_curvature
                and row.get("length_unit_m", 1.) == args.length_unit
                and row.get("velocity_unit_m_s", 1.) == args.velocity_unit]
        if len(rows) != 1:
            parser.error("expected one matching archived independent run")
        compare(result, rows[0])
        if args.rise_speed_budget:
            # The general archive tolerance exceeds the full unit discrepancy
            # on coarse grids. Retain roundoff allowance for its signed terms.
            for name, expected in rows[0]["rise_speed_budget"].items():
                actual = result["rise_speed_budget"][name]
                if not math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-15):
                    parser.error(f"rise-speed budget mismatch for {name}: {actual} vs {expected}")
    print(json.dumps(result, indent=2, allow_nan=False))
