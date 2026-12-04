"""Measure Hysing SI trajectories with independent time stepping and all three terminal outlines."""
import argparse
from functools import partial
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_moving_pressure import trial_solver
from scripts.verify_hysing_pressure_link_history import run
from tensorfvm.twophase_gap.hysing_rt0 import CanonicalCapillaryWorkTrial, with_jump_curvature, with_pressure_refinement
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales, hysing_si_materials


def measure(directory, cells, model, *, case=2, relative_momentum=False, transport_reconstruction="youngs", observation_reconstruction=None, raw_contours=False,
            compare_shape_reconstructions=False, include_terminal_field=False, complementary_split_flux=False, direct_phase_flux=False, isolated_disk_flux=False, time_refinement=None, pressure_refinement=None, step_significand_bits=None,
            fourth_order_jump=False, smooth_jump=False, parent_viscosity=False, planar_stress=False, pressure_aligned_stress=False, graph_vertices=False, cubic_graph_vertices=False, face_curvature="height_parabola", viscous_bound_iterations=0):
    if model == "rt0_matched_specific_jump" and face_curvature != "height_parabola":
        raise ValueError("face curvature requires a continuum-surface-force formulation")
    if pressure_refinement is not None and not model.startswith("rt0"):
        raise ValueError("pressure refinement requires an RT0 formulation")
    factory = trial_solver(model)
    if step_significand_bits is not None:
        if model != "rt0_capillary":
            raise ValueError("physical step rounding requires the canonical capillary trial")
        factory = partial(CanonicalCapillaryWorkTrial, materials_si=hysing_si_materials(case),
                          scales=HysingUnitScales(1., 1., 1.), step_significand_bits=step_significand_bits)
    factory = with_pressure_refinement(factory, model, pressure_refinement)
    factory = with_jump_curvature(factory, model, fourth_order_jump, smooth_jump, graph_vertices, cubic_graph_vertices)
    if parent_viscosity or planar_stress or pressure_aligned_stress:
        if model not in ("rt0_stokes", "rt0_subcells2_stokes", "rt0_specific_stokes", "rt0_specific_clock",
                         "rt0_matched_specific_clock", "rt0_matched_specific_jump"):
            raise ValueError("stress sampling requires an implicit viscous formulation")
        if parent_viscosity and (planar_stress or pressure_aligned_stress):
            raise ValueError("parent viscosity requires the mixture viscous stress")
        factory = partial(factory, parent_viscosity=parent_viscosity, planar_viscous_stress=planar_stress or pressure_aligned_stress,
                          pressure_aligned_stress=pressure_aligned_stress)
    history = run(directory, case, cells, None, 3., terminal_shape=True, solver_type=factory, viscous_bound_iterations=viscous_bound_iterations, curvature=face_curvature,
                  relative_material_momentum=relative_momentum, transport_reconstruction=transport_reconstruction,
                  observation_reconstruction=observation_reconstruction, raw_contours=raw_contours,
                  compare_shape_reconstructions=compare_shape_reconstructions,
                  include_terminal_field=include_terminal_field, complementary_split_flux=complementary_split_flux, direct_phase_flux=direct_phase_flux, isolated_disk_flux=isolated_disk_flux, time_refinement=time_refinement)
    if step_significand_bits is not None:
        history["step_significand_bits"] = step_significand_bits
    if pressure_aligned_stress:
        history["pressure_aligned_stress"] = True
    if planar_stress or pressure_aligned_stress:
        history["planar_viscous_stress"] = True
    if parent_viscosity:
        history["parent_viscosity"] = True
    if cubic_graph_vertices:
        history["cubic_graph_vertices"] = True
    if graph_vertices:
        history["graph_vertices"] = True
    if smooth_jump:
        history["smooth_jump"] = True
    if fourth_order_jump:
        history["fourth_order_jump"] = True
    if pressure_refinement is not None:
        history["pressure_refinement"] = pressure_refinement
    return dict(model=model, **history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--viscous-bound-iterations", type=int, default=0, help="rescale the explicit viscous step bound")
    parser.add_argument("--isolated-disk-flux", action="store_true", help="sweep a centred disk in isolated mixed cells")
    parser.add_argument("--direct-phase-flux", action="store_true", help="integrate each phase directly for uniform face velocities")
    parser.add_argument("--complementary-split-flux", action="store_true")
    parser.add_argument("--transport-reconstruction", choices=("youngs", "elvira", "lvira", "elvira_l1", "lvira_l1"), default="youngs")
    parser.add_argument("--raw-contours", action="store_true",
                        help="also measure the unsmoothed half-fraction contour at each accepted step")
    parser.add_argument("--observation-reconstruction", choices=("youngs", "elvira", "lvira", "height_quadratic", "height_clipped"),
                        help="integrate centroid and vertical velocity over each reconstructed gas polygon")
    parser.add_argument("--compare-shape-reconstructions", action="store_true",
                        help="also integrate the terminal polygon overlap using ELVIRA normals")
    parser.add_argument("--step-significand-bits", type=int, help="round the stable time step down in physical seconds")
    parser.add_argument("--time-refinement", type=float, nargs=3, metavar=("START", "STOP", "FACTOR"),
                        help="multiply the stable step for accepted starts in [START, STOP), in seconds")
    parser.add_argument("--include-terminal-field", action="store_true",
                        help="include the final full-tank liquid fractions for spatial diagnostics")
    parser.add_argument("--face-curvature", choices=("height_parabola","height_circular","height_circular_extended", "height_circular_fitted_extension", "height_circular_resolved_extension", "height_circular_length_extension", "height_circular_angular_extension", "height_circular_local_length_extension", "height_circular_length_weighted_frame_extension", "height_circular_facet_midpoint_extension", "height_circular_integrated_segment_extension", "height_circular_projected_average_extension", "height_circular_limited_extension", "height_circular_tangent_force_extension", "height_circular_arc_average_extension", "height_circular_weighted_frame_extension", "height_circular_opposite_extension"),
                        default="height_parabola")
    parser.add_argument("--case", type=int, choices=(1, 2), default=2)
    parser.add_argument("--planar-viscous-stress", action="store_true")
    parser.add_argument("--pressure-aligned-stress", action="store_true")
    parser.add_argument("--parent-viscosity", action="store_true")
    parser.add_argument("--cubic-graph-vertices", action="store_true")
    parser.add_argument("--graph-vertices", action="store_true")
    parser.add_argument("--smooth-jump", action="store_true")
    parser.add_argument("--fourth-order-jump", action="store_true")
    parser.add_argument("--pressure-refinement", type=int, help="number of RT0 pressure subcells per transport cell axis")
    parser.add_argument("--cells", type=int, required=True)
    parser.add_argument("--model", choices=("arithmetic", "plic_bounded", "rt0", "rt0_subcells2", "rt0_matched_capillary", "rt0_capillary", "rt0_subcells2_capillary", "rt0_stokes", "rt0_subcells2_stokes", "rt0_specific_stokes", "rt0_specific_clock", "rt0_matched_specific_clock", "rt0_matched_specific_jump", "rt0_planar_stokes"), required=True)
    parser.add_argument("--relative-momentum", action="store_true")
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(args.reference, args.cells, args.model, case=args.case, relative_momentum=args.relative_momentum,
                     transport_reconstruction=args.transport_reconstruction, complementary_split_flux=args.complementary_split_flux, direct_phase_flux=args.direct_phase_flux, isolated_disk_flux=args.isolated_disk_flux,
                     observation_reconstruction=args.observation_reconstruction, raw_contours=args.raw_contours,
                     compare_shape_reconstructions=args.compare_shape_reconstructions,
                     include_terminal_field=args.include_terminal_field, time_refinement=args.time_refinement, step_significand_bits=args.step_significand_bits,
                     pressure_refinement=args.pressure_refinement, fourth_order_jump=args.fourth_order_jump, smooth_jump=args.smooth_jump, graph_vertices=args.graph_vertices, cubic_graph_vertices=args.cubic_graph_vertices, parent_viscosity=args.parent_viscosity, planar_stress=args.planar_viscous_stress,
                     pressure_aligned_stress=args.pressure_aligned_stress, face_curvature=args.face_curvature, viscous_bound_iterations=args.viscous_bound_iterations)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
