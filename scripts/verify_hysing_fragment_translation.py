"""Translate digitized Hysing fragments diagonally under a prescribed velocity and reverse it."""
import argparse
import json
from pathlib import Path

import torch

from tensorfvm.vof_plic import advect_plic, translate_periodic_plic
from tensorfvm.twophase_gap.hysing_gate import gas_inventory_below, interface_geometry

if __package__:
    from .verify_hysing_reference_grid import SKIRT_CUT_M, cell_fractions, reference_traces
else:
    from verify_hysing_reference_grid import SKIRT_CUT_M, cell_fractions, reference_traces


def compare(alpha, expected, h, cut):
    inventory = gas_inventory_below(alpha, h, h, cut)
    reference = gas_inventory_below(expected, h, h, cut)
    difference = (alpha-expected).abs()*h*h
    lower = round(cut/h)
    return dict(global_relative_l1=float(difference.sum())/reference["total_gas_m2"],
                skirt_relative_l1=float(difference[:lower].sum())/reference["gas_below_cut_m2"],
                total_gas_error_m2=inventory["total_gas_m2"]-reference["total_gas_m2"],
                skirt_gas_error_m2=inventory["gas_below_cut_m2"]-reference["gas_below_cut_m2"],
                peak_gas_fraction_below_cut=inventory["peak_gas_fraction_below_cut"],
                gas_loop_areas_m2=interface_geometry(alpha, h, h)["gas_loop_areas_m2"])


def translate(gas, h, reconstruction, courant, unsplit=False):
    ny, nx = gas.shape
    initial = 1.-gas
    alpha = initial.clone()
    cells_shifted = round(.125/h)
    steps = round(cells_shifted/courant)
    if steps <= 0 or abs(steps*courant*h-.125) > 1.e-14:
        raise ValueError("choose a mesh and Courant number landing at 0.125 m")
    stages = {}
    for leg, sign in enumerate((1., -1.)):
        u = gas.new_full((ny, nx+1), sign)
        v = gas.new_full((ny+1, nx), sign)
        for step in range(steps):
            order = "xy" if (leg*steps+step) % 2 == 0 else "yx"
            if unsplit:
                alpha = translate_periodic_plic(alpha, sign*courant, sign*courant, reconstruction=reconstruction)
            else:
                alpha = advect_plic(alpha, u, v, courant*h, h, h, order=order,
                                    conservative_bounds=True, split_compression=True,
                                    reconstruction=reconstruction)
        shift = cells_shifted if leg == 0 else 0
        # Translation by an integer number of cells permutes the exact
        # polygon/cell intersections, including on the return to the initial field.
        expected = torch.roll(initial, shifts=(shift, shift), dims=(0, 1))
        cut = SKIRT_CUT_M + shift*h
        stages["outbound" if leg == 0 else "returned"] = compare(alpha, expected, h, cut)
    return dict(unsplit=unsplit, courant=courant, steps_per_leg=steps, reconstruction=reconstruction, **stages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lethe_checkout", type=Path)
    parser.add_argument("--cpd", nargs="+", type=int, default=[16, 32, 64])
    parser.add_argument("--courant", type=float, choices=[.25, 1.], default=.25)
    parser.add_argument("--unsplit", action="store_true", help="remap each PLIC polygon in a single translation")
    parser.add_argument("--reconstruction", choices=("youngs", "elvira", "lvira"), nargs="+", default=("youngs", "elvira"))
    args = parser.parse_args()
    if any(n < 8 or n % 8 != 0 for n in args.cpd):
        parser.error("--cpd must be a positive multiple of eight")
    report = {}
    for group, ref, traces in reference_traces(args.lethe_checkout):
        runs = []
        for n in args.cpd:
            h = .5/n
            gas = cell_fractions(traces, 2*n, 4*n, h, h)
            for reconstruction in args.reconstruction:
                runs.append(dict(cells_per_diameter=n, **translate(gas, h, reconstruction, args.courant, args.unsplit)))
        report[group] = dict(source=ref["source"], runs=runs)
    print(json.dumps(report, indent=2, allow_nan=False))
