"""Test PLIC first moments on off-centre disks and at published Hysing sample times."""
import argparse
import json
import math
from pathlib import Path

import torch

from tensorfvm.twophase_gap.hysing_standard import (
    compare_hysing_trajectory as compare_window,
    make_hysing_solver,
    observations,
)
from tensorfvm.vof_verification.geometry import circle_alpha


def disk(n, radius):
    h = .5/n
    cx, cy = .5+.31*h, .5-.23*h
    gas = circle_alpha(2*n, 2*n, 1., 1., (cx, cy), radius)
    # Linear vertical MAC field, exactly represented by face interpolation.
    v = (1. - 3.*h*torch.arange(2*n+1, dtype=gas.dtype))[:, None].expand(-1, 2*n)
    expected = dict(centroid_y_m=cy, centroid_x_m=cx, rise_velocity_m_s=1.-3.*cy)
    sampled = observations(1.-gas, v, h, h)
    return dict(radius_m=radius, diameter_cells=2.*radius/h, expected=expected,
                errors={m:{k:v-expected[k] for k,v in r.items()} for m,r in sampled.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=(1, 2), default=2, help="Hysing material parameters and independent trajectory set")
    parser.add_argument("--cpd", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--end", type=float, default=.5)
    parser.add_argument("--from-time", type=float, default=0., help="first reference time to include")
    parser.add_argument("--dt-factor", type=float, default=1., help="fraction of each stable time step")
    parser.add_argument("--exact-disc", action="store_true", help="use disk–cell intersections at initialization")
    parser.add_argument("--geometric-stress", choices=("youngs", "elvira"),
                        help="use geometric normal and shear stresses with the selected reconstruction")
    parser.add_argument("--plic-gravity-potential", action="store_true")
    parser.add_argument("--flux-corrected-momentum", action="store_true")
    args = parser.parse_args()
    if not 0. <= args.from_time < args.end <= 3. or min(args.cpd) < 4:
        parser.error("use at least four cells per bubble diameter and 0 <= from-time < end <= 3 s")
    directory = Path(__file__).resolve().parents[1]/"docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing"
    ref = json.loads((directory/"hysing_trajectory_reference.json").read_text())
    shape = json.loads((directory/"hysing_shape_reference.json").read_text())["cases"]["2"]["TP2D"]
    radius = math.sqrt(shape["digitized_traces"][1]["chord_closed_area_m2"]/math.pi)
    runs = {}
    for n in args.cpd:
        solver = make_hysing_solver(args.case, n, "plic", mass_momentum=True, harmonic_vertex=True,
                                    conservative_stress=True, pressure_preconditioner="amg", exact_disc=args.exact_disc, plic_gravity=args.plic_gravity_potential,
                                    plic_normal=bool(args.geometric_stress), plic_vertex=bool(args.geometric_stress),
                                    planar_shear=bool(args.geometric_stress), stress_reconstruction=args.geometric_stress,
                                    flux_corrected_momentum=args.flux_corrected_momentum)
        runs[n] = dict(disks=[disk(n, r) for r in (.25, radius)],
                       trajectory=compare_window(solver, ref["cases"][str(args.case)], args.end, args.from_time, args.dt_factor))
    print(json.dumps(dict(case=args.case, source=ref["source"], satellite_source=shape["source"], flux_corrected_momentum=args.flux_corrected_momentum, dt_factor=args.dt_factor, exact_disc=args.exact_disc, geometric_stress=args.geometric_stress, plic_gravity=args.plic_gravity_potential, runs=runs),
                     indent=2, allow_nan=False))
