"""Static Laplace equilibrium of a circle with the area of a digitized TP2D fragment."""
import argparse
from contextlib import nullcontext
from dataclasses import replace
import json
import math
from pathlib import Path

import torch

from tensorfvm.two_phase_solver import GridConfig, TwoPhaseSolver
from tensorfvm.twophase_gap.hysing_gate import interface_geometry
from tensorfvm.vof_verification.geometry import circle_alpha
if __package__:
    from . import hysing_restart
    from .verify_hysing_units import make_hysing_solver
    from .verify_hysing_featflow import SOURCE, tp2d_left_satellite
else:
    import hysing_restart
    from verify_hysing_units import make_hysing_solver
    from verify_hysing_featflow import SOURCE, tp2d_left_satellite


class KnownCurvature(TwoPhaseSolver):
    def _csf_face_forces(self):
        # The gas pressure exceeds the surrounding liquid by sigma/R. Use the
        # analytic curvature with the same face gradient as the MAC projection.
        capillary_pressure = self.tp.sigma/self.radius * (1.-self.alpha)
        return capillary_pressure.diff(dim=1)/self.dx, capillary_pressure.diff(dim=0)/self.dy


def run(cpd, radius, offset, model, periods, *, wall_drop=False, right_angle_sidewalls=False, checkpoint_dir=None):
    h = .5/cpd
    length = .25
    n = round(length/h)
    parent = make_hysing_solver(2, cpd, "plic", mass_momentum=True, conservative_stress=True,
                                harmonic_vertex=True, curvature="divergence" if model == "known" else model)
    cls = KnownCurvature if model == "known" else TwoPhaseSolver
    solver = cls(GridConfig(nx=n, ny=n, length=length, height=length), replace(parent.tp, gravity=0., csf_right_angle_sidewalls=right_angle_sidewalls))
    solver.radius = radius
    centre = (0. if wall_drop else length/2.+offset*h, length/2.+offset*h)
    gas0 = circle_alpha(n, n, length, length, centre, radius)
    solver.set_alpha(1.-gas0)
    jump = solver.tp.sigma/radius
    solver.p = jump*(gas0-gas0.mean())
    clock = math.sqrt((solver.tp.rho_liquid+solver.tp.rho_gas)*radius**3/solver.tp.sigma)
    speed, steps = 0., 0
    path = None
    if checkpoint_dir is not None:
        settings = dict(version=1,cpd=cpd,radius=radius,offset=offset,model=model,
                        periods=periods,wall_drop=wall_drop,right_angle_sidewalls=right_angle_sidewalls)
        path = hysing_restart.checkpoint_path(checkpoint_dir,"equilibrium",settings)
    with hysing_restart.checkpoint_lock(path) if path is not None else nullcontext():
        saved = hysing_restart.read_checkpoint(path) if path is not None else None
        if saved is not None:
            hysing_restart.restore(solver,saved["solver"])
            speed, steps = saved["speed"], saved["steps"]
        while solver.time < periods*clock:
            solver.step(min(solver.stable_time_step(), periods*clock-solver.time))
            steps += 1
            speed = max(speed, float(solver.u.abs().max()), float(solver.v.abs().max()))
            if path is not None and (steps % 8 == 0 or solver.time == periods*clock):
                hysing_restart.write_checkpoint(path, dict(solver=hysing_restart.pack(solver),
                                                          speed=speed,steps=steps))
    gas = 1.-solver.alpha
    centred = gas-gas.mean()
    measured = float(((solver.p-solver.p.mean())*centred).sum()/centred.square().sum())
    loops = (interface_geometry(solver.alpha, h, h)["gas_loop_areas_m2"]
             if float(gas.max()) > .5 else [])
    return dict(cells_per_diameter=cpd, fragment_diameter_cells=2*radius/h, offset_cells=offset,
                curvature=model, wall_drop=wall_drop, right_angle_sidewalls=right_angle_sidewalls,
                initial_gas_m2=float(gas0.sum())*h*h, capillary_time_s=clock, time_s=solver.time, steps=steps,
                analytic_jump_pa=jump, fitted_jump_pa=measured, relative_jump_error=measured/jump-1.,
                max_face_speed_m_s=speed, peak_gas_before=float(gas0.max()), peak_gas_after=float(gas.max()),
                relative_fraction_l1=float((gas-gas0).abs().sum()/gas0.sum()),
                relative_mass_drift=float(gas.sum()/gas0.sum()-1.), gas_loop_areas_m2=loops)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--native-directory",type=Path,help="use the original left TP2D satellite polygon for the area target")
    parser.add_argument("--checkpoint-dir",type=Path,help="resume the static drop, pressure and peak speed at a saved step")
    parser.add_argument("--periods", type=float, default=1.)
    parser.add_argument("--curvature", nargs="+", choices=("known", "divergence", "height_function", "adaptive_height", "facet_normal", "oriented_facet", "component_facet", "height_facet", "height_fourth", "height_variational", "height_parabola", "height_bracketed", "height_weighted_parabola"),
                        default=["known", "divergence", "height_function", "adaptive_height"])
    parser.add_argument("--wall-drop", action="store_true", help="place the disk centre on the left wall")
    parser.add_argument("--right-angle-sidewalls", action="store_true", help="reflect phase across the sidewalls for CSF")
    args = parser.parse_args()
    if any(n < 16 or n % 2 for n in args.cpd) or not math.isfinite(args.periods) or args.periods <= 0.:
        parser.error("use even grids of at least 16 cells per parent bubble and positive finite duration")
    base = Path(__file__).resolve().parents[1]/"docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing"
    ref = json.loads((base/"hysing_shape_reference.json").read_text())["cases"]["2"]["TP2D"]
    area = ref["digitized_traces"][1]["chord_closed_area_m2"]
    source = dict(source=ref["source"])
    if args.native_directory:
        _, satellite, hashes = tp2d_left_satellite(args.native_directory)
        area = satellite["area_m2"]
        source = dict(source=SOURCE, files_sha256=hashes, satellite_side="left")
    radius = math.sqrt(area/math.pi)
    runs = [run(n, radius, shift, mode, args.periods, wall_drop=args.wall_drop,
                right_angle_sidewalls=args.right_angle_sidewalls,checkpoint_dir=args.checkpoint_dir) for n in args.cpd for shift in (0., .25)
            for mode in args.curvature]
    print(json.dumps(dict(**source, target_area_m2=area, radius_m=radius, runs=runs),
                     indent=2, allow_nan=False))
