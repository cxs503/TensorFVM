"""Replay the accepted LVIRA clock and close both TP2D satellite window inventories at every step."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records
from scripts.verify_hysing_moving_pressure import trial_solver
from scripts.verify_hysing_reference_grid import cell_fractions
from scripts.verify_hysing_satellite_sampling import satellite_windows, window_step_fluxes
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def measure(refdir, history, control):
    n = history["cpd"]
    if (history["case"],history["model"],history["transport_reconstruction"],history["curvature"]) != (
            2,"rt0_capillary","lvira","height_circular_resolved_extension"):
        raise ValueError("expected the full-tank resolved-curvature LVIRA Case 2 trajectory")
    if history.get("mirrored_half") or history["time_s"][0]!=0. or history["time_s"][-1]!=3.:
        raise ValueError("expected the three-second full-tank clock")
    h = .5/n
    traces, hashes = next((lines,digests) for name,_,lines,digests in records(refdir,2) if name=="TP2D")
    if hashes != history["files_sha256"]["TP2D"]:
        raise ValueError("reference digests differ from the archived trajectory")
    windows = [w for w in satellite_windows(traces,cell_fractions(traces,2*n,4*n,h,h),h) if w[2]["margin_radii"]==2.]
    solver=make_hysing_solver(2,n,"plic",solver_type=trial_solver("rt0_capillary"),exact_disc=True,
                              reconstruction="lvira", material_momentum=True, conservative_stress=True,
                              harmonic_vertex=True, curvature=history["curvature"])
    refinement = history.get("time_refinement")
    mode = "refined" if refinement else "original"
    target, = (r for r in control["grids"] if (r["cells"],r["field"])==(n,mode))
    sides = [info["side"] for _,_,info in windows]
    previous = np.asarray([r["gas_m2"] for r in window_step_fluxes(1.-solver.alpha,windows,h)])
    initial = previous.copy()
    peak = previous.copy()
    peak_time = np.zeros(2)
    terms = ("left","right","bottom","top","compression","bounds")
    accumulated = np.zeros((2,len(terms)))
    max_residual = np.zeros(2)
    windows_report=[]
    start_time=0.
    for t in history["time_s"][1:]:
        dt=solver.stable_time_step()
        if refinement and refinement["start_s"] <= solver.time < refinement["stop_s"]:
            dt *= refinement["factor"]
        solver.step(min(dt,3.-solver.time))
        if solver.time!=t:
            raise ArithmeticError("accepted clock differs from the source trajectory")
        ledger=solver.plic_flux_ledger
        fluxes=window_step_fluxes(1.-solver.alpha,windows,h,ledger)
        current=np.asarray([r["gas_m2"] for r in fluxes])
        step=[]
        for (region,_,_),r in zip(windows,fluxes,strict=True):
            step.append([*[r["inward_m2"][face] for face in terms[:4]],
                         h*h*float(ledger["gas_compression"][region].sum()),
                         h*h*float(ledger["gas_bounds_change"][region].sum())])
        step=np.asarray(step)
        residual=np.abs(current-previous-step.sum(axis=1))
        if np.any(residual>1.e-12):
            raise ArithmeticError("per-step satellite window inventory did not close")
        accumulated+=step
        max_residual=np.maximum(max_residual,residual)
        peak_time=np.where(current>peak,t,peak_time)
        peak=np.maximum(peak,current)
        previous=current
        if t < .25*(len(windows_report)+1):
            continue
        if np.any(np.abs(current-initial-accumulated.sum(axis=1))>1.e-12):
            raise ArithmeticError("quarter-second satellite inventory did not close")
        windows_report.append(dict(start_s=start_time,end_s=t,sides={
            side:dict(initial_cm2=1e4*initial[i],final_cm2=1e4*current[i],
                      contributions_cm2=dict(zip(terms,1e4*accumulated[i],strict=True))) for i,side in enumerate(sides)}))
        start_time=t
        initial=current.copy()
        accumulated.fill(0.)
    np.testing.assert_array_equal(solver.alpha.numpy(),history["terminal_liquid_fraction"])
    checks={}
    for i,side in enumerate(sides):
        w=target["windows"][side]
        if not math.isclose(1e4*previous[i],w["gas_cm2"],rel_tol=0.,abs_tol=1.e-9):
            raise ArithmeticError("terminal inventory differs from independent fixed-field integration")
        checks[side]=dict(bounds_m=w["bounds_m"],reference_cm2=w["reference_cm2"],peak_cm2=1e4*peak[i],
                          peak_time_s=peak_time[i],final_cm2=1e4*previous[i],max_step_residual_m2=max_residual[i])
    return dict(cells=n,mode=mode,steps=len(history["time_s"])-1,reference_hashes=hashes,
                checks=checks,windows=windows_report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","history","control"):
        p.add_argument(name,type=Path)
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    result=measure(args.reference,json.loads(args.history.read_bytes()),json.loads(args.control.read_bytes()))
    if args.check_against:
        expected,=(r for r in json.loads(args.check_against.read_bytes()) if (r["cells"],r["mode"])==(result["cells"],result["mode"]))
        compare(result,expected)
    print(json.dumps(result,indent=2,allow_nan=False))
