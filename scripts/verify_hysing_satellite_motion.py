"""Compare motion of detached numerical gas loops with the local MAC velocity."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from tensorfvm.twophase_gap import make_hysing_solver
from tensorfvm.twophase_gap.hysing_gate import interface_contours

if __package__:
    from .verify_hysing_featflow import polygon_gas_loop, records, satellite_offsets, SOURCE
    from .verify_hysing_geometric_overlap import advance
    from .verify_hysing_reference_grid import reference_slabs
else:
    from verify_hysing_featflow import polygon_gas_loop, records, satellite_offsets, SOURCE
    from verify_hysing_geometric_overlap import advance
    from verify_hysing_reference_grid import reference_slabs


def mean_mac_velocity(trace, u, v, dx, dy):
    """Integrate linearly interpolated normal face velocities over one simple polygon."""
    ny, nx = u.shape[0], v.shape[1]
    area = ux = vy = 0.
    # Slabs split at vertices and grid-face crossings. Width is affine in
    # height, so two Gauss points integrate the products with velocity exactly.
    for j, lo, hi, left, right in reference_slabs([trace], ny, dx, dy):
        half = .5*(hi-lo)
        middle = .5*(hi+lo)
        for offset in (-half/math.sqrt(3.), half/math.sqrt(3.)):
            xl, xr = left[0]+left[1]*offset, right[0]+right[1]*offset
            cols = np.arange(max(0, math.floor(xl/dx)), min(nx, math.ceil(xr/dx)))
            first = np.maximum(xl, cols*dx)
            last = np.minimum(xr, (cols+1)*dx)
            volume = half*(last-first)
            x = .5*(first+last)/dx-cols
            y = (middle+offset)/dy-j
            area += volume.sum()
            ux += volume @ ((1.-x)*u[j, cols]+x*u[j, cols+1])
            vy += volume @ ((1.-y)*v[j, cols]+y*v[j+1, cols])
    if area <= 0.:
        raise ValueError("satellite polygon has no area in the MAC domain")
    return dict(mean_u_m_s=float(ux/area), mean_v_m_s=float(vy/area))


def observe(solver):
    lines = []
    for line in interface_contours(solver.alpha, solver.dx, solver.dy):
        if not np.array_equal(line[0], line[-1]):
            continue
        x, y = (line-line[0]).T
        if x[:-1] @ y[1:] < x[1:] @ y[:-1]:
            lines.append((polygon_gas_loop(line), line[:-1].tolist()))
    lines.sort(key=lambda item: -item[0]["area_m2"])
    u = solver.u.detach().cpu().numpy()
    v = solver.v.detach().cpu().numpy()
    detached = []
    for loop, trace in lines[1:]:
        detached.append(dict(**loop, **mean_mac_velocity(trace, u, v, solver.dx, solver.dy)))
    return dict(time_s=solver.time, parent=lines[0][0] if lines else None, detached=detached)


def transport_intervals(samples):
    """Compare adjacent observations where each side has exactly one gas satellite."""
    rows = []
    for before, after in zip(samples, samples[1:]):
        dt = after["time_s"]-before["time_s"]
        if dt <= 0.:
            continue
        for side in ("left", "right"):
            def on_side(sample):
                return [f for f in sample["detached"] if
                        (f["centroid_x_m"] < .5 if side == "left" else f["centroid_x_m"] > .5)]
            first, last = on_side(before), on_side(after)
            if len(first) != 1 or len(last) != 1:
                continue
            a, b = first[0], last[0]
            dx = b["centroid_x_m"]-a["centroid_x_m"]
            dy = b["centroid_y_m"]-a["centroid_y_m"]
            mx = .5*dt*(a["mean_u_m_s"]+b["mean_u_m_s"])
            my = .5*dt*(a["mean_v_m_s"]+b["mean_v_m_s"])
            rows.append(dict(side=side, start_s=before["time_s"], end_s=after["time_s"],
                             dx_m=dx, dy_m=dy, mac_dx_m=mx, mac_dy_m=my,
                             residual_x_m=dx-mx, residual_y_m=dy-my,
                             area_change_m2=b["area_m2"]-a["area_m2"]))
    return rows


def run(directory, n, start, frequency, affine):
    solver = make_hysing_solver(2, n, "plic", mass_momentum=True, conservative_stress=True,
                                harmonic_vertex=True, pressure_preconditioner="amg",
                                flux_corrected_momentum=True, implicit_viscous_stress=True)
    advance(solver, start)
    solver.tp.csf_curvature = "component_facet"
    solver.tp.plic_linear_face_flux = affine
    samples = []
    for index in range(frequency+1):
        advance(solver, 2.+index/frequency)
        if not samples or solver.time > samples[-1]["time_s"]:
            samples.append(observe(solver))
    group, _, traces, hashes = next(records(directory, 2))
    end = samples[-1]
    loops = ([end["parent"]] if end["parent"] else []) + end["detached"]
    return dict(cells_per_diameter=n, switch_s=start, affine_face=affine,
                nominal_frequency_hz=frequency, source=SOURCE, reference_group=group,
                files_sha256=hashes, samples=samples, intervals=transport_intervals(samples),
                terminal_offsets=satellite_offsets([polygon_gas_loop(t) for t in traces], loops))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cpd", type=int, nargs="+", default=[32])
    parser.add_argument("--start", type=float, choices=(0., 1., 1.5, 2.), default=1.5)
    parser.add_argument("--frequency", type=int, default=40, help="nominal samples per second")
    parser.add_argument("--linear-face-flux", action="store_true")
    args = parser.parse_args()
    if args.frequency < 1 or any(n < 8 or n % 8 for n in args.cpd):
        parser.error("use a positive frequency and positive multiples of eight cells per diameter")
    print(json.dumps([run(args.directory,n,args.start,args.frequency,args.linear_face_flux)
                      for n in args.cpd], indent=2, allow_nan=False))
