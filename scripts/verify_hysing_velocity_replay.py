"""Replay the final Case 2 phase transport on the same evolving MAC velocities."""
import argparse
import json
from pathlib import Path

from tensorfvm.twophase_gap.hysing_gate import interface_geometry
from tensorfvm.vof_plic import advect_plic

if __package__:
    from .verify_hysing_reference_grid import fraction_overlap, reference_fields
    from .verify_hysing_return_flow import window
    from .verify_hysing_units import make_hysing_solver
else:
    from verify_hysing_reference_grid import fraction_overlap, reference_fields
    from verify_hysing_return_flow import window
    from verify_hysing_units import make_hysing_solver


def replay(solver, fields, end_s=3.):
    start_s = solver.time
    variants = {"control": ("youngs", False), "reverse_order": ("youngs", True),
                "elvira": ("elvira", False)}
    passive = {name: solver.alpha.clone() for name in variants}
    peak_control_error = 0.
    steps = 0
    while solver.time < end_s:
        dt = min(end_s - solver.time, solver.stable_time_step())
        # The phase-first momentum step advects with the projected velocity from
        # the preceding step. Sealed Hysing boundary-normal velocities are zero.
        u, v = solver.u, solver.v
        solver.step(dt)
        first_x = solver.plic_flux_ledger["first_axis"] == 1
        for name, (method, reverse) in variants.items():
            passive[name] = advect_plic(
                passive[name], u, v, dt, solver.dx, solver.dy, order="xy" if first_x != reverse else "yx",
                conservative_bounds=True, split_compression=True, reconstruction=method)
        peak_control_error = max(peak_control_error, float((solver.alpha-passive["control"]).abs().max()))
        steps += 1
    if peak_control_error > 1.e-12:
        raise ValueError(f"passive control differs from the coupled phase by {peak_control_error:g}")
    result = {}
    for name, alpha in passive.items():
        result[name] = dict(gas_loops=interface_geometry(alpha, solver.dx, solver.dy)["gas_loops"],
                            gas_m2=float((1.-alpha).sum())*solver.dx*solver.dy,
                            skirt={group: fraction_overlap(1.-alpha, gas, solver.dx, solver.dy)["skirt"]
                                   for group, gas in fields.items()})
    return dict(start_s=start_s, end_s=solver.time, steps=steps, max_control_fraction_error=peak_control_error,
                variants=result)


def run(n, checkout):
    solver = make_hysing_solver(2, n, "plic", mass_momentum=True, conservative_stress=True,
                                harmonic_vertex=True, record_plic_fluxes=True)
    for end in (1., 1.5, 2., 2.5):
        window(solver, end)
    return replay(solver, reference_fields(checkout, n))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lethe_checkout", type=Path)
    parser.add_argument("--cpd", nargs="+", type=int, choices=(8, 16, 32), default=[16, 32])
    args = parser.parse_args()
    print(json.dumps({n: run(n, args.lethe_checkout) for n in args.cpd}, indent=2, allow_nan=False))
