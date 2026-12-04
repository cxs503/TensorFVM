"""Measure a complete Hysing trajectory with arithmetic or finite-width pressure density."""
import argparse
from dataclasses import replace
import json

from pathlib import Path

import numpy as np

from tensorfvm.two_phase_solver import TwoPhaseSolver
from tensorfvm.twophase_gap.hysing_gate import bubble_metrics, interface_geometry
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver, reflect_hysing_half_fields
if __package__:
    from .verify_hysing_featflow import SOURCE, integrated_history_errors, records
    from .verify_hysing_geometric_overlap import common_with_reference, overlap_metrics
    from .verify_hysing_reference_grid import cell_fractions
else:
    from verify_hysing_featflow import SOURCE, integrated_history_errors, records
    from verify_hysing_geometric_overlap import common_with_reference, overlap_metrics
    from verify_hysing_reference_grid import cell_fractions


def run(directory, case, n, width, end, *, pressure_link_energy_bound=None, terminal_shape=False, mirrored_half=False, curvature="height_parabola", raw_contours=False, pressure_parallel_paths=False, advect_material_slip=False, relative_material_momentum=False, solver_type=TwoPhaseSolver, transport_reconstruction="youngs", compare_shape_reconstructions=False, include_terminal_field=False, time_refinement=None, mixed_cell_weighting=False, observation_reconstruction=None, complementary_split_flux=False, direct_phase_flux=False, isolated_disk_flux=False, viscous_bound_iterations=0, transport_switch=None, transport_restore_time=None):
    if terminal_shape and (end != 3. or n % 8):
        raise ValueError("terminal outlines require t = 3 s and a grid aligned with the skirt cut")
    solver = make_hysing_solver(case, n, "plic", solver_type=solver_type, reconstruction=transport_reconstruction, exact_disc=True, material_momentum=True,
                                conservative_stress=True, harmonic_vertex=True, viscous_bound_iterations=viscous_bound_iterations, complementary_split_flux=complementary_split_flux, direct_phase_flux=direct_phase_flux, isolated_disk_flux=isolated_disk_flux, pressure_link_energy_bound=pressure_link_energy_bound,
                                curvature=curvature, mixed_cell_weighting=mixed_cell_weighting, advect_material_slip=advect_material_slip, pressure_link_width=width, pressure_parallel_paths=pressure_parallel_paths,
                                symmetry_half_domain=mirrored_half, plic_reflect_x_walls=mirrored_half,
                                material_right_symmetry=mirrored_half, relative_material_momentum=relative_material_momentum)
    if time_refinement is not None:
        start_time, stop_time, factor = time_refinement
        if not (0. <= start_time < stop_time <= end and 0. < factor < 1.):
            raise ValueError("time refinement needs a window within the run and a factor in (0, 1)")
    if transport_switch is not None:
        switch_time, switch_method = transport_switch
        if not (0. < switch_time < end and switch_method in ("elvira", "elvira_l1")):
            raise ValueError("expected an interior time and a supported ELVIRA method")
        # Check the later configuration against the same wall and VOF constraints.
        replace(solver.tp, plic_reconstruction=switch_method)
    if transport_restore_time is not None and (
            transport_switch is None or not switch_time < transport_restore_time < end):
        raise ValueError("restore time must follow the transport switch and precede the endpoint")
    first_switch = first_restore = None
    switched_steps = 0
    refined_starts = []
    times, observations = [], []
    raw_history = []
    while True:
        alpha, _, v = (reflect_hysing_half_fields(solver.alpha, solver.u, solver.v) if mirrored_half
                       else (solver.alpha, solver.u, solver.v))
        metrics = bubble_metrics(alpha, solver.dx, solver.dy, vertical_face_velocity=v,
                                 subcell_reconstruction=observation_reconstruction)
        times.append(solver.time)
        observations.append(dict(area_m2=metrics["volume"], centroid_y_m=metrics["yc"],
                                 circularity=metrics["circularity"], rise_velocity_m_s=metrics["rise_velocity"]))
        if raw_contours:
            geom = interface_geometry(alpha, solver.dx, solver.dy)
            raw_history.append(dict(perimeter_m=geom["contour_length_m"], circularity=geom["circularity"],
                                    gas_loops=len(geom["gas_loop_areas_m2"]), open_traces=geom["open_traces"]))
        if solver.time >= end:
            break
        if transport_switch is not None and first_switch is None and solver.time >= switch_time:
            if transport_restore_time is not None and solver.time >= transport_restore_time:
                raise ValueError("no accepted step starts inside the transport window")
            solver.tp.plic_reconstruction = switch_method
            first_switch = solver.time
        if first_switch is not None and transport_restore_time is not None:
            if solver.time >= transport_restore_time and first_restore is None:
                solver.tp.plic_reconstruction = transport_reconstruction
                first_restore = solver.time
            if first_restore is None:
                switched_steps += 1
        step = solver.stable_time_step()
        if time_refinement is not None and start_time <= solver.time < stop_time:
            refined_starts.append(solver.time)
            step *= factor
        solver.step(min(step, end-solver.time))
    tables, digests = {}, {}
    shapes = {}
    elvira_shapes = {}
    for group, table, contours, hashes in records(directory, case):
        tables[group] = table
        digests[group] = hashes
        if terminal_shape:
            fraction = cell_fractions(contours, alpha.shape[1], alpha.shape[0], solver.dx, solver.dy)
            common = common_with_reference(alpha, solver.dx, solver.dy, contours)
            shapes[group] = overlap_metrics(1.-alpha, fraction, common, solver.dx, solver.dy)
            if compare_shape_reconstructions:
                elvira_overlap = common_with_reference(alpha, solver.dx, solver.dy, contours, reconstruction="elvira")
                elvira_shapes[group] = overlap_metrics(1.-alpha, fraction, elvira_overlap, solver.dx, solver.dy)
    # All three groups cover 0.01 s. Include that instant explicitly in
    # the numerical trajectory before comparing on the union of time knots.
    start = .01
    first = {key: float(np.interp(start, times, [obs[key] for obs in observations]))
             for key in observations[0]}
    index = int(np.searchsorted(times, start, side="right"))
    errors = integrated_history_errors([start, *times[index:]], [first, *observations[index:]], tables)
    extras = {"terminal_shape": shapes} if terminal_shape else {}
    if transport_switch is not None:
        if first_switch is None:
            raise ValueError("no accepted step started in the requested switching interval")
        extras["transport_switch"] = dict(requested_s=switch_time, first_start_s=first_switch,
                                         initial=transport_reconstruction, final=switch_method)
    if transport_restore_time is not None:
        if first_restore is None:
            raise ValueError("no accepted step started after the requested restore time")
        extras["transport_window"] = dict(requested_stop_s=transport_restore_time, first_restored_start_s=first_restore,
                                          steps_with_alternate_method=switched_steps, restored=transport_reconstruction)
        extras["transport_switch"]["final"] = transport_reconstruction
        extras["transport_switch"]["intermediate"] = switch_method
    if viscous_bound_iterations:
        extras["viscous_bound_iterations"] = viscous_bound_iterations
    if complementary_split_flux:
        extras["complementary_split_flux"] = True
    if isolated_disk_flux:
        extras["isolated_disk_flux"] = True
    if direct_phase_flux:
        extras["direct_phase_flux"] = True
    if time_refinement is not None:
        extras["time_refinement"] = dict(start_s=start_time, stop_s=stop_time, factor=factor,
                                         refined_steps=len(refined_starts),
                                         first_start_s=refined_starts[0] if refined_starts else None,
                                         last_start_s=refined_starts[-1] if refined_starts else None)
    if observation_reconstruction is not None:
        extras["observation_reconstruction"] = observation_reconstruction
    if include_terminal_field:
        extras["terminal_liquid_fraction"] = alpha.tolist()
    if elvira_shapes:
        extras["terminal_shape_elvira"] = elvira_shapes
    if transport_reconstruction != "youngs":
        extras["transport_reconstruction"] = transport_reconstruction
    if relative_material_momentum:
        extras["relative_material_momentum"] = True
    if advect_material_slip:
        extras["advect_material_slip"] = True
    if pressure_parallel_paths:
        extras["pressure_parallel_paths"] = True
    if pressure_link_energy_bound is not None:
        extras["pressure_link_energy_bound"] = pressure_link_energy_bound
    if mixed_cell_weighting:
        extras["mixed_cell_weighting"] = True
    if raw_contours:
        extras["raw_contours"] = raw_history
    if curvature != "height_parabola":
        extras["curvature"] = curvature
    if mirrored_half:
        extras["mirrored_half"] = True
    return dict(**extras, case=case, cpd=n, pressure_link_width=width, time_s=times, observations=observations,
                comparison_start_s=start, errors=errors, source=SOURCE, files_sha256=digests)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--pressure-link-energy-bound",type=float,help="bound the largest projected kinetic-energy ratio")
    p.add_argument("--case", type=int, choices=(1, 2), required=True)
    p.add_argument("--cpd", type=int, required=True)
    p.add_argument("--advect-material-slip", action="store_true", help="carry the accepted gas-minus-liquid velocity to the next transport step")
    p.add_argument("--parallel-paths", action="store_true", help="average pressure conductance across the strip")
    p.add_argument("--pressure-link-width", type=float)
    p.add_argument("--end", type=float, default=1.)
    p.add_argument("--terminal-shape", action="store_true", help="compare the 3 s PLIC field with all original outlines")
    p.add_argument("--mixed-cell-weighting", action="store_true", help="weight face curvature by the adjacent mixed fractions")
    p.add_argument("--curvature", default="height_parabola", help="balanced CSF curvature reconstruction")
    p.add_argument("--mirrored-half", action="store_true", help="use half-tank local phase and material mirrors and reconstruct the whole bubble")
    p.add_argument("--raw-contours", action="store_true", help="also record unsmoothed half-fraction contours at every accepted time")
    p.add_argument("--check-against", type=Path)
    a = p.parse_args()
    if not .01 < a.end <= 3.:
        p.error("require an end time after 0.01 s and at or before 3 s")
    result = run(a.directory, a.case, a.cpd, a.pressure_link_width, a.end, pressure_link_energy_bound=a.pressure_link_energy_bound, terminal_shape=a.terminal_shape, mirrored_half=a.mirrored_half, curvature=a.curvature, mixed_cell_weighting=a.mixed_cell_weighting, raw_contours=a.raw_contours, pressure_parallel_paths=a.parallel_paths, advect_material_slip=a.advect_material_slip)
    if a.check_against:
        from check_hysing_centroid_feedback import compare
        archived = json.loads(a.check_against.read_text())
        matches = [r for r in archived if r.get("mixed_cell_weighting", False) == a.mixed_cell_weighting and not r.get("relative_material_momentum", False) and r.get("pressure_link_energy_bound") == a.pressure_link_energy_bound and r.get("advect_material_slip", False) == a.advect_material_slip and r.get("pressure_parallel_paths",False) == a.parallel_paths and (r["case"], r["cpd"], r["pressure_link_width"],
                   r["time_s"][-1], "terminal_shape" in r, r.get("mirrored_half", False), r.get("curvature", "height_parabola"), "raw_contours" in r) ==
                   (a.case, a.cpd, a.pressure_link_width, a.end, a.terminal_shape, a.mirrored_half, a.curvature, a.raw_contours)]
        if len(matches) != 1:
            p.error("expected one archive row matching case, grid, width, end time and shape option")
        compare(result, matches[0])
    print(json.dumps(result, indent=2, allow_nan=False))
