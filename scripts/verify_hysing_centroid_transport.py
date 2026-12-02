"""Close the sealed PLIC vertical gas moment budget and compare two rise-speed measurements."""
import argparse
import json

import torch

from tensorfvm.twophase_gap.hysing_gate import bubble_metrics
if __package__:
    from .verify_hysing_return_flow import window
    from .verify_hysing_units import make_hysing_solver
else:
    from verify_hysing_return_flow import window
    from verify_hysing_units import make_hysing_solver


def vertical_moment_change(ledger, y, dx, dy):
    """Gas moment increments in m³ per unit depth, for impermeable walls."""
    area = dx*dy
    transport = float(ledger["gas_flux_y"][1:-1].sum())*dy*area
    source = ledger["gas_bounds_change"] + ledger["gas_compression"]
    return transport, float((source*y[:, None]).sum())*area


def measure(solver):
    return {label:bubble_metrics(solver.alpha, solver.dx, solver.dy, vertical_face_velocity=solver.v,
                                 compute_circularity=False, subcell_reconstruction=method)
            for label, method in (("cell_centre", None), ("plic", solver.tp.plic_reconstruction))}


def budget(solver):
    y = (torch.arange(solver.ny, dtype=solver.alpha.dtype, device=solver.alpha.device)+.5)*solver.dy
    old = measure(solver)
    rows = []
    for k in range(1, 6):
        end = 2.5 + k/10.
        start, initial = solver.time, old
        integrated = dict.fromkeys(old, 0.)
        transport = correction = 0.
        while solver.time < end:
            dt = min(3.-solver.time, solver.stable_time_step())
            solver.step(dt)
            amounts = vertical_moment_change(solver.plic_flux_ledger, y, solver.dx, solver.dy)
            transport += amounts[0]
            correction += amounts[1]
            new = measure(solver)
            for key in integrated:
                integrated[key] += .5*dt*(old[key]["rise_velocity"] + new[key]["rise_velocity"])
            old = new
        change = old["cell_centre"]["volume"]*old["cell_centre"]["yc"] - initial["cell_centre"]["volume"]*initial["cell_centre"]["yc"]
        row = dict(start_s=start, end_s=solver.time, gas_moment_change_m3=change, face_transport_m3=transport,
                   cell_correction_m3=correction, closure_m3=change-transport-correction)
        for key, predicted in integrated.items():
            displacement = old[key]["yc"] - initial[key]["yc"]
            row[key] = dict(centroid_displacement_m=displacement, integrated_speed_m=predicted,
                            signed_difference_m=displacement-predicted)
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", type=int, nargs="+", default=[16, 32])
    args = parser.parse_args()
    runs = {}
    for n in args.cpd:
        solver = make_hysing_solver(2, n, "plic", mass_momentum=True, conservative_stress=True,
                                    harmonic_vertex=True, record_plic_fluxes=True)
        for end in (1., 1.5, 2., 2.5):
            window(solver, end)
        runs[n] = budget(solver)
    print(json.dumps(runs, indent=2, allow_nan=False))
