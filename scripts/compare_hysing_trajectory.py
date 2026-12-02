"""Compare the sealed SI PLIC trajectory to the digitized Hysing curves."""
import argparse
import json
from pathlib import Path

import numpy as np

from tensorfvm.two_phase_solver import TwoPhaseSolver
from tensorfvm.twophase_gap.hysing_gate import bubble_metrics, gas_inventory_below, interface_geometry
from extract_hysing_shape_reference import SKIRT_CUT_M
from verify_hysing_units import make_hysing_solver

REFERENCE = (Path(__file__).resolve().parents[1] / "docs/GAP-FVM-TWOPHASE"
             / "artifacts/leg_hysing/hysing_trajectory_reference.json")


def observables(solver):
    values = bubble_metrics(solver.alpha, solver.dx, solver.dy, vertical_face_velocity=solver.v,
                            compute_circularity=False)
    return solver.time, values["yc"], values["rise_velocity"]


def compare_shape(solver, reference):
    geometry = interface_geometry(solver.alpha, solver.dx, solver.dy)
    bounds = geometry["bounds_m"]
    shape_errors = {}
    for group, data in reference.items():
        shape_errors[group] = dict(
            length_m=geometry["contour_length_m"] - data["contour_length_m"],
            circularity=(geometry["circularity"] - data["circularity_at_initial_area"]
                         if geometry["circularity"] is not None else None))
    return dict(**geometry, shape_error=shape_errors, signed_error_m={
        group: {k: value - data["bounds_m"][k] for k, value in bounds.items()}
        for group, data in reference.items()})


class VolumeFluxControl(TwoPhaseSolver):
    """Phase-first projection with identical dual-grid donors and volume weighting."""

    def _plic_momentum_increment(self, u, v, dt, rho_u, rho_v):
        return self._split_dual_increment(u, v, u*(dt/self.dx), v*(dt/self.dy),
                                          self.alpha.new_ones(self.alpha.shape), 1., 1.)


def compare(case, cpd, references, shape_reference=None, *, conservative_stress=False, harmonic_vertex=False, plic_vertex=False, plic_normal=False, planar_shear=False, curvature="divergence",
            exact_disc=False, reconstruction="youngs", mass_momentum=False, volume_flux_control=False):
    solver = make_hysing_solver(case, cpd, 'plic', conservative_stress=conservative_stress, harmonic_vertex=harmonic_vertex, plic_vertex=plic_vertex, plic_normal=plic_normal, planar_shear=planar_shear, curvature=curvature,
                                exact_disc=exact_disc, reconstruction=reconstruction,
                                mass_momentum=mass_momentum or volume_flux_control,
                                solver_type=VolumeFluxControl if volume_flux_control else TwoPhaseSolver)
    history = [observables(solver)]
    while solver.time < 3.0:
        solver.step(min(3.0 - solver.time, solver.stable_time_step()))
        history.append(observables(solver))
    times, heights, speeds = np.asarray(history).T
    results = {}
    for group, curves in references.items():
        results[group] = {}
        for name, series in [('centroid_y_m', heights), ('rise_velocity_m_s', speeds)]:
            sample_time, expected = np.asarray(curves[name]).T
            if sample_time.min() < times[0] or sample_time.max() > times[-1]:
                raise ValueError("reference sample outside the simulated time interval")
            error = np.interp(sample_time, times, series) - expected
            worst = np.abs(error).argmax()
            results[group][name] = dict(samples=len(error), max_abs=float(abs(error[worst])),
                                        worst_time_s=float(sample_time[worst]),
                                        worst_signed=float(error[worst]), rms=float(np.sqrt(np.mean(error**2))))
    record = dict(case=case, cells_per_diameter=cpd, steps=len(history)-1, errors=results)
    if shape_reference is not None:
        record["final_contour"] = compare_shape(solver, shape_reference)
        if case == 2:
            record["final_skirt"] = dict(cut_m=SKIRT_CUT_M,
                **gas_inventory_below(solver.alpha, solver.dx, solver.dy, SKIRT_CUT_M))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", type=int, choices=(1, 2), default=[1, 2])
    parser.add_argument("--cpd", nargs="+", type=int, default=[8, 16], help="cells per bubble diameter")
    parser.add_argument("--shape", action="store_true", help="compare the final 0.5 contour extents")
    parser.add_argument("--conservative-stress", action="store_true")
    parser.add_argument("--curvature", choices=("divergence", "height_function"), default="divergence")
    parser.add_argument("--reconstruction", choices=("youngs", "elvira"), default="youngs")
    parser.add_argument("--exact-disc", action="store_true", help="use disk/cell intersections at initialization")
    momentum = parser.add_mutually_exclusive_group()
    momentum.add_argument("--volume-flux-control", action="store_true", help="hold the phase-first ordering and dual volumes fixed while using volume fluxes")
    momentum.add_argument("--mass-momentum", action="store_true", help="advect momentum with the PLIC mass flux")
    parser.add_argument("--harmonic-vertex", action="store_true", help="use harmonic viscosity at interior shear vertices")
    parser.add_argument("--plic-vertex", action="store_true", help="use the reconstructed vertex phase fraction for harmonic shear viscosity")
    parser.add_argument("--plic-normal", action="store_true", help="use PLIC centreline viscosities for normal stresses")
    parser.add_argument("--planar-shear", action="store_true", help="use the square-grid planar shear viscosity")
    args = parser.parse_args()
    if args.planar_shear and not args.conservative_stress:
        parser.error("--planar-shear requires --conservative-stress")
    if args.plic_normal and not args.conservative_stress:
        parser.error("--plic-normal requires --conservative-stress")
    if (args.harmonic_vertex or args.plic_vertex) and not args.conservative_stress:
        parser.error("vertex viscosity options require --conservative-stress")
    if min(args.cpd) < 1:
        parser.error("--cpd must be positive")
    reference = json.loads(REFERENCE.read_text())
    shapes = json.loads(REFERENCE.with_name("hysing_shape_reference.json").read_text())["cases"] if args.shape else {}
    runs = [compare(case, n, reference["cases"][str(case)], shapes.get(str(case)),
                    conservative_stress=args.conservative_stress, harmonic_vertex=args.harmonic_vertex or args.plic_vertex or args.planar_shear, plic_vertex=args.plic_vertex or args.planar_shear, plic_normal=args.plic_normal, planar_shear=args.planar_shear, curvature=args.curvature,
                    exact_disc=args.exact_disc, reconstruction=args.reconstruction, mass_momentum=args.mass_momentum,
                    volume_flux_control=args.volume_flux_control)
            for case in args.cases for n in args.cpd]
    report = dict(source=reference['source'], curvature=args.curvature,
                  conservative_stress=args.conservative_stress, harmonic_vertex=args.harmonic_vertex or args.plic_vertex or args.planar_shear, plic_vertex=args.plic_vertex or args.planar_shear, plic_normal=args.plic_normal, planar_shear=args.planar_shear, exact_disc=args.exact_disc,
                  reconstruction=args.reconstruction, mass_momentum=args.mass_momentum,
                  volume_flux_control=args.volume_flux_control, runs=runs)
    print(json.dumps(report, indent=2, allow_nan=False))
