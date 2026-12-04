"""Integrate fluid-on-wall vertical impulse on both accepted Hysing time grids."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales
from tensorfvm.twophase_gap.wall_pressure import tank_pressure_load


def trace(cells, units):
    solver = make_hysing_rt0_solver(2, cells, unit_scales=units, formulation="rt0_capillary",
                                    canonical_material_units=True, complementary_split_flux=True,
                                    face_curvature="height_circular_resolved_extension")
    clock = units.length_m / units.velocity_m_s
    pressure_unit = units.density_kg_m3 * units.velocity_m_s**2
    end = 3.0 / clock
    h = .5 / cells
    times, forces = [], []
    while True:
        times.append(solver.time * clock)
        forces.append(tank_pressure_load(solver.p * pressure_unit, h, h)["force_y_N_per_m"])
        if solver.time >= end:
            break
        solver.step(min(solver.stable_time_step(), end - solver.time))
    return times, forces


def integrate(t, f):
    return math.fsum(.5*(f[:-1]+f[1:])*np.diff(t))


def budget(first, second, start, end):
    """Integrate a difference exactly for the piecewise-linear accepted loads."""
    clocks = []
    for times, forces in (first, second):
        t, f = np.asarray(times), np.asarray(forces)
        if (t.shape != f.shape or t.ndim != 1 or t.size < 2 or not np.isfinite(t).all()
                or not np.isfinite(f).all() or not (t[0] <= start < end <= t[-1]) or (np.diff(t) <= 0).any()):
            raise ValueError("two finite increasing force histories must cover the physical interval")
        clocks.append((t, f))
    grid = np.unique(np.r_[start, end, *(t[(start<t)&(t<end)] for t, _ in clocks)])
    a, b = [np.interp(grid, t, f) for t, f in clocks]
    net = integrate(grid, a-b)
    # Integrate each native trajectory separately after removing the same constant load.
    terms = []
    for t, f in clocks:
        knots = np.r_[start,t[(start<t)&(t<end)],end]
        terms.append(integrate(knots,np.interp(knots,t,f)-a[0]))
    independent = terms[0]-terms[1]
    if abs(net-independent) > 2e-10:
        raise ArithmeticError("common-clock and independent native impulse integrals disagree")
    return dict(knots=len(grid), residual_N_s_per_m=net, separate_native_residual_N_s_per_m=independent)


def measure(cells, dense):
    raw = dense.read_bytes()
    record = json.loads(raw)
    if record["cells_per_diameter"] != cells or record["case"] != 2:
        raise ValueError("expected matching dense Hysing case 2 archive")
    si, converted = [trace(cells, u) for u in (HysingUnitScales(1.,1.,1.),HysingUnitScales(.5,.7,1000.))]
    samples = record["samples"]
    t = np.array([s["time_s"] for s in samples])
    f = np.array([s["wall_residual"]["force_y_N_per_m"] for s in samples])
    error = np.interp(t,*si)-np.interp(t,*converted)-f
    max_error = float(max(abs(error)))
    if max_error > 2e-10:
        raise ArithmeticError("accepted load does not reproduce archived field-based observations")
    window = t >= .025
    return dict(case=2,cells_per_diameter=cells,interval_s=[.025,3.],dense_source=dense.name,
                dense_sha256=hashlib.sha256(raw).hexdigest(), maximum_sample_residual_N_per_m=max_error,
                dense_impulse_N_s_per_m=integrate(t[window],f[window]),
                accepted=budget(si,converted,.025,3.),
                si=dict(time_s=si[0],force_y_N_per_m=si[1]),
                scaled_to_si=dict(time_s=converted[0],force_y_N_per_m=converted[1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, required=True)
    parser.add_argument("dense", type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.cells,args.dense),indent=2,allow_nan=False))
