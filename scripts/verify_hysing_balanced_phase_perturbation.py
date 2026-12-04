"""Evolve two SI Hysing bubbles after an exactly balanced four-cell perturbation of one ULP."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_rt0_independent_clocks import pressure_difference_metrics
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver


def perturb(alpha, n):
    # Reflect about the original disk centre (0.5, 0.5) m. Choose a mixed
    # quartet with identical one-ULP spacing above and below all four values.
    candidates = []
    for y, x in torch.nonzero((alpha[:n, :n] > 0.) & (alpha[:n, :n] < 1.)).tolist():
        cells = [(y, x), (y, 2*n-1-x), (2*n-1-y, x), (2*n-1-y, 2*n-1-x)]
        values = [alpha[i, j].item() for i, j in cells]
        spacing = math.ulp(values[0])
        if all(0. < v < 1. and math.ulp(v) == spacing == v-math.nextafter(v, 0.) for v in values):
            candidates.append((abs(values[0]-.375), cells, spacing))
    if not candidates:
        raise ValueError("initial disc contains no symmetric quartet with matching float spacing")
    _, cells, spacing = min(candidates)
    changed = alpha.clone()
    for (i, j), sign in zip(cells, (1, -1, -1, 1), strict=True):
        changed[i, j] += sign*spacing
    delta = changed-alpha
    if (delta.count_nonzero().item()!=4 or delta.abs().max().item()!=spacing
            or delta.sum(dim=1).count_nonzero() or delta.sum(dim=0).count_nonzero()):
        raise ArithmeticError("perturbation failed to preserve every row and column inventory")
    return changed, [dict(row=i,column=j,original_hex=alpha[i,j].item().hex(),
                          changed_hex=changed[i,j].item().hex()) for i,j in cells], spacing


def measure(n, curvature, control, *, reconstruction="youngs", step_bits=None):
    row, = (r for r in control if r["cells_per_diameter"]==n and r["duration_s"]==3.
            and r["face_curvature"]==curvature and r.get("viscous_bound_iterations",0)==0
            and r.get("transport_reconstruction","youngs")==reconstruction and not r.get("si_step_estimator")
            and r.get("step_significand_bits")==step_bits)
    if (row["canonical_material_units"],row["model"],row.get("case",2)) != (True,"rt0_capillary",2):
        raise ValueError("expected the canonical Hysing Case 2 SI control")
    baseline, trial = [make_hysing_rt0_solver(2,n,formulation="rt0_capillary",
                       canonical_material_units=True,face_curvature=curvature,
                       transport_reconstruction=reconstruction,step_significand_bits=step_bits) for _ in range(2)]
    changed, cells, spacing = perturb(trial.alpha,n)
    trial.set_alpha(changed)
    clocks=[]
    for solver in (baseline,trial):
        times=[]
        while solver.time < 3.:
            solver.step(min(solver.stable_time_step(),3.-solver.time))
            times.append(solver.time)
        clocks.append(times)
    a,b=clocks
    if len(a)!=row["si_steps"] or a[-1]!=3. or b[-1]!=3.:
        raise ArithmeticError("SI control step count or common endpoint differs from archived calculation")
    result = dict(cells=n,curvature=curvature,changed_cells=cells,initial_max_fraction_change=spacing,
                native_steps=len(a),perturbed_steps=len(b),end_s=b[-1],
                maximum_common_index_skew_s=max(abs(t-u) for t,u in zip(a,b)),
                fraction_max=(baseline.alpha-trial.alpha).abs().max().item(),
                velocity_max_m_s=max((baseline.u-trial.u).abs().max().item(),(baseline.v-trial.v).abs().max().item()),
                pressure=pressure_difference_metrics(baseline.p-trial.p,baseline.dx),
                unit_control=dict(fraction_max=row["final_fraction_difference"],
                                  velocity_max_m_s=row["final_velocity_difference_m_s"],
                                  pressure_mean_free_max_Pa=row["pressure_gauge"]["mean_free_max_Pa"]))
    if reconstruction != "youngs":
        result["transport_reconstruction"] = reconstruction
    if step_bits is not None:
        result["step_significand_bits"] = step_bits
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("control",type=Path)
    p.add_argument("--cells",type=int,required=True)
    p.add_argument("--curvature",default="height_circular_resolved_extension")
    p.add_argument("--transport-reconstruction", choices=("youngs", "elvira", "lvira", "elvira_l1", "lvira_l1"), default="youngs")
    p.add_argument("--step-significand-bits", type=int)
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    result=measure(args.cells,args.curvature,json.loads(args.control.read_bytes()),
                   reconstruction=args.transport_reconstruction, step_bits=args.step_significand_bits)
    if args.check_against:
        expected,=(r for r in json.loads(args.check_against.read_bytes())
                   if r["cells"]==args.cells and r["curvature"]==args.curvature
                   and r.get("transport_reconstruction","youngs")==args.transport_reconstruction
                   and r.get("step_significand_bits")==args.step_significand_bits)
        compare(result,expected)
    print(json.dumps(result,indent=2,allow_nan=False))
