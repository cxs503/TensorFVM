"""Reproduce the maximal capillary discrepancy on the archived common-state Case 2 sweep."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.two_phase_curvature import adaptive_height_curvature
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales


def solver(scales, method):
    return make_hysing_rt0_solver(2, 8, formulation="rt0_capillary", unit_scales=scales,
                                  canonical_material_units=True, face_curvature=method)


def measure():
    si = HysingUnitScales(1., 1., 1.)
    conventional = HysingUnitScales(.5, .7, 1000.)
    base = solver(si, "height_circular_extended")
    for _ in range(539):
        base.step(base.stable_time_step())
    dt = base.stable_time_step()
    rows = []
    for mode in ("height_circular_extended", "height_circular_resolved_extension"):
        fields, decisions = [], []
        for scale in (si, conventional):
            length, speed, density = scale.length_m, scale.velocity_m_s, scale.density_kg_m3
            clock = length / speed
            sim = solver(scale, mode)
            sim.set_alpha(base.alpha.clone())
            sim.u, sim.v, sim.p = base.u/speed, base.v/speed, base.p/(density*speed**2)
            sim.time, sim._plic_sweeps = base.time/clock, base._plic_sweeps
            sim.step(dt / clock)
            mask = {}
            kappa = adaptive_height_curvature(sim.alpha, sim.dx, sim.dy, parabola_fallback=True,
                                              extend_circular_graph=True, coverage=mask,
                                              resolved_donors=mode=="height_circular_resolved_extension")
            # Array indices (y,x) name the receiver and its face-adjacent source
            # at the peak isolated by the original 768-step common-state replay.
            target, source = (12, 11), (12, 10)
            decisions.append(dict(donor_alpha=float(sim.alpha[source]), receiver_alpha=float(sim.alpha[target]),
                                  donor_height_support=bool(mask["used_graph"][source]),
                                  received=bool(mask["extended_graph"][target]), curvature_per_m=float(kappa[target])/length))
            fields.append(dict(fraction=(sim.alpha.numpy(),), velocity_m_s=(sim.u.numpy()*speed, sim.v.numpy()*speed),
                               pressure_Pa=(sim.p.numpy()*(density*speed**2),),
                               capillary_N_m3=tuple(f*(speed**2/length) for f in sim._rt0_face_force)))
        differences = {key:max(float(np.max(np.abs(x-y))) for x,y in zip(values, fields[1][key],strict=True))
                       for key,values in fields[0].items()}
        rows.append(dict(method=mode,si=decisions[0],conventional=decisions[1],maximum_si_difference=differences))
    return dict(case=2, cells_per_diameter=8, step=540, start_s=base.time, end_s=base.time+dt,
                receiver_yx=[12,11], donor_yx=[12,10], rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    data=measure()
    if args.check_against:
        compare(data,json.loads(args.check_against.read_text()))
    print(json.dumps(data,indent=2,allow_nan=False))
