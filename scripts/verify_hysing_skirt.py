"""Track Case 2 gas inventory below a fixed horizontal cut through the skirt."""
import argparse
import json
from pathlib import Path

from extract_hysing_shape_reference import SKIRT_CUT_M
from tensorfvm.twophase_gap.hysing_gate import interface_geometry, gas_inventory_below
from tensorfvm.vof_plic import advect_plic
from verify_hysing_units import make_hysing_solver


def shape_and_inventory(alpha, dx, dy):
    geom = interface_geometry(alpha, dx, dy)
    return dict(contour_min_y_m=geom["bounds_m"]["y_min"], loops_m2=geom["closed_loop_areas_m2"],
                **gas_inventory_below(alpha, dx, dy, SKIRT_CUT_M))


def measure(cpd, *, curvature="divergence", stress=False, reconstruction="youngs",
            passive_reconstruction=None, exact_disc=False, mass_momentum=False):
    s = make_hysing_solver(2, cpd, "plic", curvature=curvature, conservative_stress=stress,
                           record_plic_fluxes=True, reconstruction=reconstruction, exact_disc=exact_disc, mass_momentum=mass_momentum)
    passive = s.alpha.clone() if passive_reconstruction is not None else None
    row = round(SKIRT_CUT_M / s.dy)
    if row * s.dy != SKIRT_CUT_M:
        raise ValueError("a flux balance requires a horizontal mesh face at the cut")
    initial = gas_inventory_below(s.alpha, s.dx, s.dy, SKIRT_CUT_M)["gas_below_cut_m2"]
    exported = compression = bounds_change = absolute_bounds_change = 0.
    area = s.dx * s.dy
    rows = []
    target = 0.
    steps = 0
    while True:
        if s.time >= target:
            inventory = shape_and_inventory(s.alpha, s.dx, s.dy)
            residual = inventory["gas_below_cut_m2"] - initial + exported - compression - bounds_change
            rows.append(dict(exported_upward_m2=exported, gas_compression_m2=compression,
                             gas_bounds_change_m2=bounds_change, sum_abs_net_cell_bounds_change_m2=absolute_bounds_change,
                             budget_residual_m2=residual, time_s=s.time, step=steps, **inventory))
            if passive is not None:
                rows[-1]["passive"] = shape_and_inventory(passive, s.dx, s.dy)
                rows[-1]["max_passive_alpha_difference"] = float((passive-s.alpha).abs().max())
            target += 0.25
        if s.time >= 3.:
            break
        dt = min(s.stable_time_step(), 3. - s.time)
        if passive is not None and mass_momentum:
            transport_u, transport_v = s.u.clone(), s.v.clone()
        s.step(dt)
        if passive is not None:
            # The sealed solver advects with these projected faces. This copy
            # sees the same velocity and clock, and never feeds the predictor.
            order = "xy" if steps % 2 == 0 else "yx"
            if not mass_momentum:
                transport_u, transport_v = s.u, s.v
            passive = advect_plic(passive, transport_u, transport_v, dt, s.dx, s.dy, order=order,
                                  conservative_bounds=True, split_compression=True,
                                  reconstruction=passive_reconstruction)
        ledger = s.plic_flux_ledger
        exported += float(ledger["gas_flux_y"][row].sum()) * area
        compression += float(ledger["gas_compression"][:row].sum()) * area
        change = ledger["gas_bounds_change"][:row]
        bounds_change += float(change.sum()) * area
        absolute_bounds_change += float(change.abs().sum()) * area
        steps += 1
    return dict(cells_per_diameter=cpd, samples=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", type=int, choices=(8, 16, 32), nargs="+", default=[8, 16, 32])
    parser.add_argument("--curvature", choices=("divergence", "height_function"), default="divergence")
    parser.add_argument("--conservative-stress", action="store_true")
    parser.add_argument("--reconstruction", choices=("youngs", "elvira"), default="youngs")
    parser.add_argument("--passive-reconstruction", choices=("youngs", "elvira"),
                        help="also advect a passive gas field with the coupled run's velocity")
    parser.add_argument("--exact-disc", action="store_true", help="use disk/cell intersections at initialization")
    parser.add_argument("--mass-momentum", action="store_true", help="advect momentum with the PLIC mass flux")
    args = parser.parse_args()
    runs = [measure(n, curvature=args.curvature, stress=args.conservative_stress,
                    reconstruction=args.reconstruction, passive_reconstruction=args.passive_reconstruction, exact_disc=args.exact_disc, mass_momentum=args.mass_momentum) for n in args.cpd]
    path = Path(__file__).resolve().parents[1] / "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_shape_reference.json"
    ref = json.loads(path.read_text())
    if ref["skirt_cut_m"] != SKIRT_CUT_M:
        raise ValueError("reference cut differs from the simulation cut")
    areas = {group: sum(t["area_below_cut_m2"] for t in data["digitized_traces"])
             for group, data in ref["cases"]["2"].items()}
    for run in runs:
        area = run["samples"][-1]["gas_below_cut_m2"]
        run["final_signed_area_error_m2"] = {group: area - expected for group, expected in areas.items()}
    report = dict(cut_m=SKIRT_CUT_M, reference_areas_m2=areas, curvature=args.curvature,
                  conservative_stress=args.conservative_stress, reconstruction=args.reconstruction, passive_reconstruction=args.passive_reconstruction, exact_disc=args.exact_disc, mass_momentum=args.mass_momentum, runs=runs)
    print(json.dumps(report, indent=2, allow_nan=False))
