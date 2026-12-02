"""Replay repaired phase moments through the changing Case 2 MAC velocity near breakup."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tensorfvm.twophase_gap import make_hysing_solver
from tensorfvm.vof_plic import cut_centered_moments, parabolic_height_moments, reconstruct

if __package__:
    from .hysing_moment_repair import repair
    from .verify_hysing_featflow import records, SOURCE
    from .verify_hysing_geometric_overlap import advance
    from .verify_hysing_mac_characteristics import characteristic_step, marker_fields
    from .verify_hysing_material_transport import gas_markers
    from .verify_hysing_moment_step import trial
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from hysing_moment_repair import repair
    from verify_hysing_featflow import records, SOURCE
    from verify_hysing_geometric_overlap import advance
    from verify_hysing_mac_characteristics import characteristic_step, marker_fields
    from verify_hysing_material_transport import gas_markers
    from verify_hysing_moment_step import trial
    from verify_hysing_reference_grid import polygon_cell_moments


def plic_moments(alpha, *, method="youngs"):
    if method in ("height_quadratic", "height_clipped"):
        fitted, valid = parabolic_height_moments(1. - alpha, clip_faces=method == "height_clipped")
        return torch.where(valid[..., None], fitted, plic_moments(alpha))
    normal,_ = reconstruct(alpha,method=method,plane_tolerance=0.)
    return -cut_centered_moments(alpha,normal)


def run(directory,n,start,subdivisions):
    solver = make_hysing_solver(2,n,"plic",mass_momentum=True,conservative_stress=True,harmonic_vertex=True,
                                flux_corrected_momentum=True,implicit_viscous_stress=True,pressure_preconditioner="amg")
    advance(solver,1.5)
    solver.tp.csf_curvature = "component_facet"
    for boundary in (2.,2.5):
        if boundary<=start:
            advance(solver,boundary)
    while solver.time<start:
        solver.step(min(start-solver.time,solver.stable_time_step()))
    initial_time = solver.time
    h = solver.dx
    f,m = 1.-solver.alpha,plic_moments(solver.alpha)
    cells = f.shape
    initial_area = float(f.sum())*h*h
    particles = {}
    for count in subdivisions:
        points,weights = gas_markers(solver.alpha,h,h,count)
        particles[count] = [points,weights,np.zeros(len(weights),dtype=bool)]
    steps = 0
    max_shift = 0.
    while solver.time<3.:
        dt = min(3.-solver.time,solver.stable_time_step())
        u,v = solver.u,solver.v
        _,_,(raw,target) = trial(f,m,u,v,dt,h,compare_limiter=True)
        f = raw.clamp(0.,1.)
        m,_,pending = repair(f,target,closest=True)
        if pending:
            raise ValueError(f"no conservative repair for {pending} cells at {solver.time:g} s")
        max_shift = max(max_shift,float((m-target).sum((0,1)).abs().max())*h**3)
        for state in particles.values():
            state[0] = characteristic_step(state[0],u.numpy(),v.numpy(),h,h,dt,unresolved=state[2])
        solver.step(dt)
        steps += 1
    fields = dict(plic=((1.-solver.alpha).numpy(),plic_moments(solver.alpha).numpy()),replay=(f.numpy(),m.numpy()))
    def errors(gas,moment):
        return {name:dict(area_l1_m2=float(abs(a-gas).sum())*h**2,
                          moment_l1_m3=float(abs(b-moment).sum())*h**3) for name,(a,b) in fields.items()}
    markers = {}
    for count,(points,weights,flags) in particles.items():
        markers[count] = dict(errors=errors(*marker_fields(points,weights,cells,h)),unresolved_m2=float(weights[flags].sum()))
    native = {}
    for group,_,traces,hashes in records(directory,2):
        gas,moment = polygon_cell_moments(traces,solver.nx,solver.ny,h,h)
        native[group] = dict(errors=errors(gas.numpy(),moment.numpy()),files_sha256=hashes)
    return dict(cpd=n,start_s=initial_time,requested_start_s=start,end_s=solver.time,steps=steps,
                area_drift_m2=float(f.sum())*h*h-initial_area,max_repair_aggregate_shift_m3=max_shift,
                marker_comparison=markers,native_comparison=native,source=SOURCE)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--cpd",type=int,default=16)
    parser.add_argument("--start",type=float,default=2.95)
    parser.add_argument("--subdivisions",type=int,nargs="+",default=[4,8])
    args = parser.parse_args()
    if args.cpd<8 or args.cpd%8 or not 1.5<=args.start<3. or min(args.subdivisions)<1:
        parser.error("use a multiple of eight cells per diameter, start in [1.5,3), and positive subdivisions")
    print(json.dumps(run(args.directory,args.cpd,args.start,args.subdivisions),indent=2,allow_nan=False))
