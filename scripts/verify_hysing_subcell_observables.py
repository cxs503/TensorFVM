"""Test PLIC first moments on off-centre disks and at published Hysing sample times."""
import argparse
import json
import math
from pathlib import Path

import torch

from tensorfvm.twophase_gap.hysing_gate import bubble_metrics
from tensorfvm.vof_verification.geometry import circle_alpha
if __package__:
    from .verify_hysing_units import make_hysing_solver
else:
    from verify_hysing_units import make_hysing_solver


def observations(alpha, v, dx, dy):
    result = {}
    for method in (None, "youngs", "elvira"):
        values = bubble_metrics(alpha, dx, dy, vertical_face_velocity=v,
                                subcell_reconstruction=method, compute_circularity=False)
        result[method or "cell_centre"] = dict(centroid_y_m=values["yc"], centroid_x_m=values["xc"],
                                               rise_velocity_m_s=values["rise_velocity"])
    return result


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


def compare_window(solver, curves, end, from_time=0., dt_factor=1.):
    """Interpolate observables between the two actual steps enclosing each reference."""
    if not 0. < dt_factor <= 1.:
        raise ValueError("dt_factor must lie in (0, 1]")
    start = max(from_time, solver.time)
    events = {}
    for group, quantities in curves.items():
        for name, points in quantities.items():
            for t, value in points:
                if start <= t <= end:
                    events.setdefault(t, []).append((group, name, value))
    if not events:
        return []
    times = sorted(events)
    index = 0
    rows = []
    while index < len(times):
        previous, alpha, v = solver.time, solver.alpha, solver.v
        solver.step(min(3.-previous, dt_factor*solver.stable_time_step()))
        if times[index] > solver.time:
            continue
        before = observations(alpha, v, solver.dx, solver.dy)
        after = observations(solver.alpha, solver.v, solver.dx, solver.dy)
        while index < len(times) and times[index] <= solver.time:
            t = times[index]
            weight = (t-previous)/(solver.time-previous)
            for group, name, expected in events[t]:
                errors = {m:(1.-weight)*before[m][name]+weight*after[m][name]-expected for m in before}
                rows.append(dict(group=group, observable=name, time_s=t, reference=expected,
                                 bracket_s=[previous, solver.time], signed_errors=errors))
            index += 1
    return rows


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
