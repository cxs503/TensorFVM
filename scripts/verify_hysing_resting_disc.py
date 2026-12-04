"""Measure Young–Laplace pressure and parasitic velocity in the coupled Hysing solver."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales
from tensorfvm.vof_verification.geometry import circle_alpha


def run(case, cells, refinement, density_unit, tension, steps=40, *, formulation="rt0_matched_specific_clock",
        offset_cells=(0., 0.), fourth_order_jump=False, smooth_jump=False, graph_vertices=False, cubic_graph_vertices=False):
    solver = make_hysing_rt0_solver(
        case, cells, pressure_refinement=refinement, formulation=formulation, fourth_order_jump=fourth_order_jump, smooth_jump=smooth_jump, graph_vertices=graph_vertices, cubic_graph_vertices=cubic_graph_vertices,
        canonical_material_units=True, unit_scales=HysingUnitScales(1., 1., density_unit))
    solver.tp.gravity = 0.
    solver.props.surface_tension = tension
    solver.clock_properties.surface_tension = tension
    return observe_disc(solver, steps, offset_cells, density_unit=density_unit)


def observe_disc(solver, steps, offset_cells, *, density_unit=1., dt=.00025, record_instantaneous=False):
    """Measure pressure at two sample times and accumulate the speed maximum since release."""
    # Gauge-independent bulk pressure difference. Both masks are separated
    # from the exact interface of radius 0.25 m by at least 0.10 m.
    ny, nx = solver.alpha.shape
    xc = .5 + offset_cells[0] * solver.dx
    yc = .5 + offset_cells[1] * solver.dy
    if offset_cells != (0., 0.):
        gas_fraction = circle_alpha(nx, ny, nx*solver.dx, ny*solver.dy, (xc, yc), .25)
        solver.set_alpha(1. - gas_fraction)
    x = (torch.arange(nx, dtype=torch.float64) + .5) * solver.dx - xc
    y = (torch.arange(ny, dtype=torch.float64) + .5) * solver.dy - yc
    r2 = (y[:, None] ** 2 + x ** 2)
    gas, liquid = r2 <= .15**2, r2 >= .35**2
    area0 = float((1. - solver.alpha).sum()) * solver.dx * solver.dy
    if not math.isclose(area0, math.pi * .25**2, rel_tol=0., abs_tol=2e-13):
        raise ValueError("initial gas area differs from the enclosed analytic disc")
    peak = 0.
    history = []
    for step in range(1, steps + 1):
        if dt > solver.stable_time_step():
            raise ValueError("requested step exceeds the stable physical step")
        solver.step(dt)
        instantaneous = max(float(solver.u.abs().max()), float(solver.v.abs().max()))
        peak = max(peak, instantaneous)
        if step in (1, steps):
            if solver.alpha[gas].max() > 1e-10 or solver.alpha[liquid].min() < 1. - 1e-10:
                raise ValueError("pressure mask intersects a mixed cell")
            jump = float(solver.p[gas].mean() - solver.p[liquid].mean()) * density_unit
            area = float((1. - solver.alpha).sum()) * solver.dx * solver.dy
            history.append(dict(step=step, time_s=solver.time, jump_pa=jump,
                                peak_face_speed_m_s=peak, gas_area_change_m2=area-area0))
            if record_instantaneous:
                history[-1]["instantaneous_face_speed_m_s"] = instantaneous
    return history


def measure(cells, *, formulation="rt0_matched_specific_clock"):
    rows = []
    for case, sigma in ((1, 24.5), (2, 1.96)):
        expected = sigma / .25
        for n in cells:
            for refinement in (1, 2):
                history = run(case, n, refinement, 1., True, formulation=formulation)
                scaled = run(case, n, refinement, 999., True, formulation=formulation)
                control = run(case, n, refinement, 1., False, formulation=formulation)
                for a, b, off in zip(history, scaled, control, strict=True):
                    for key in ('jump_pa', 'peak_face_speed_m_s', 'gas_area_change_m2'):
                        if not math.isclose(a[key], b[key], rel_tol=1e-11, abs_tol=1e-11):
                            raise ValueError(f"density-unit mismatch in {key}")
                        if abs(off[key]) > 1e-12:
                            raise ValueError(f"unforced resting disc drifted in {key}")
                rows.append(dict(case=case, cells=n, pressure_refinement=refinement,
                                 reference_jump_pa=expected, reference_speed_m_s=0.,
                                 terminal_jump_error_percent=100*(history[-1]['jump_pa']/expected-1),
                                 physical=history, density_unit_999=scaled, no_tension=control))
    result = dict(radius_m=.25, gravity_m_s2=0., dt_s=.00025, steps=40, rows=rows)
    if formulation != "rt0_matched_specific_clock":
        result["formulation"] = formulation
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", type=int, default=[8, 16, 24])
    parser.add_argument("--formulation", choices=("rt0_matched_specific_clock", "rt0_matched_specific_jump"),
                        default="rt0_matched_specific_clock", help="face work or reconstructed interface traction")
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(args.cells, formulation=args.formulation)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
