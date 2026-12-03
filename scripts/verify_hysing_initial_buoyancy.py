"""Initial buoyant acceleration of a circular inclusion in successively wider closed boxes."""
import argparse
import json
from dataclasses import replace

from tensorfvm.two_phase_solver import GridConfig, TwoPhaseSolver
from tensorfvm.twophase_gap.hysing_gate import bubble_metrics
from tensorfvm.vof_plic import linear_half_face_velocities
from tensorfvm.vof_verification.geometry import circle_alpha, circle_cell_moments
if __package__:
    from .hysing_initial_potential import acceleration
    from .verify_hysing_units import make_hysing_solver
else:
    from hysing_initial_potential import acceleration
    from verify_hysing_units import make_hysing_solver


def impulse(n, width_diameters, case=2, gas_density=None, dt=.001, pressure_form="total", plic_gravity=False, *, bilinear=False):
    # The base case has width 2D, height 4D and a circle centred one diameter
    # above the floor. Widen all clearances while holding D and cell size fixed.
    parent = make_hysing_solver(case, n, "plic", mass_momentum=True,
                                harmonic_vertex=True, conservative_stress=True)
    diameter = .5
    width = width_diameters*diameter
    nx = width_diameters*n
    mesh = GridConfig(nx=nx, ny=2*nx, length=width, height=2.*width)
    config = replace(parent.tp, rho_gas=parent.tp.rho_gas if gas_density is None else gas_density,
                     sigma=0., surface_tension=False, pressure_preconditioner="amg", pressure_form=pressure_form, plic_gravity_potential=plic_gravity)
    solver = TwoPhaseSolver(mesh, config)
    geometry = (mesh.nx, mesh.ny, mesh.length, mesh.height, (.5*width,.5*width), diameter/2.)
    if bilinear:
        gas, first, xy = circle_cell_moments(*geometry, include_xy=True)
    else:
        gas = circle_alpha(*geometry)
    solver.set_alpha(1.-gas)
    solver.step(dt)
    acceleration = {}
    for method in (None, "youngs"):
        metrics = bubble_metrics(solver.alpha, solver.dx, solver.dy, vertical_face_velocity=solver.v,
                                 compute_circularity=False, subcell_reconstruction=method)
        acceleration[method or "cell_centre"] = metrics["rise_velocity"]/dt
    if bilinear:
        _, endpoints = linear_half_face_velocities(solver.u, solver.v, endpoints=True)
        for name, cross in (("exact_disk_affine", None), ("exact_disk_bilinear", xy)):
            result = bubble_metrics(solver.alpha, solver.dx, solver.dy, vertical_face_velocity=endpoints,
                                    centered_gas_moments=first, centered_gas_xy_moment=cross,
                                    compute_circularity=False)
            acceleration[name] = result["rise_velocity"] / dt
    expected = config.gravity*(config.rho_liquid-config.rho_gas)/(config.rho_liquid+config.rho_gas)
    return dict(cells_per_diameter=n, width_diameters=width_diameters, case=case,
                rho_liquid=config.rho_liquid, rho_gas=config.rho_gas, dt_s=dt, pressure_form=pressure_form, plic_gravity=plic_gravity,
                unbounded_acceleration_m_s2=expected, gas_acceleration_m_s2=acceleration,
                relative_to_unbounded={k:a/expected-1. if expected else None for k,a in acceleration.items()},
                max_fraction_change=float((solver.alpha-(1.-gas)).abs().max()),
                max_divergence_s_inv=float(solver._divergence().abs().max()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--width", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--plic-gravity-potential", action="store_true")
    parser.add_argument("--bilinear", action="store_true", help="integrate the endpoint velocity using exact disk mixed moments")
    args = parser.parse_args()
    if min(args.cpd)<4 or min(args.width)<2:
        parser.error("use at least four cells per diameter and a width of at least two diameters")
    runs = []
    for case in (1, 2):
        for w in args.width:
            data = [impulse(n, w, case, plic_gravity=args.plic_gravity_potential, bilinear=args.bilinear) for n in args.cpd]
            density_ratio = data[0]["rho_gas"]/data[0]["rho_liquid"]
            references = [acceleration(w, density_ratio, .98, modes, layers)
                          for modes, layers in ((8, 8), (16, 8), (16, 16), (16, 32))]
            target = references[-1]["acceleration_m_s2"]
            for row in data:
                row["relative_to_box_potential"] = {k:a/target-1. for k,a in row["gas_acceleration_m_s2"].items()}
            runs.append(dict(case=case, width_diameters=w, potential_refinement=references, finite_volume=data))
    print(json.dumps(runs, indent=2, allow_nan=False))
