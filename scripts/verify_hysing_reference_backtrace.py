"""Trace published terminal contours back through the changing numerical Case 2 velocity."""
import argparse
import json
from pathlib import Path

import numpy as np
from tensorfvm.twophase_gap import make_hysing_solver
if __package__:
    from .verify_hysing_featflow import records, SOURCE
    from .verify_hysing_geometric_overlap import advance
    from .verify_hysing_mac_characteristics import characteristic_step
    from .verify_hysing_moment_step import refined_traces
    from .verify_hysing_reference_grid import fraction_overlap, polygon_cell_moments
else:
    from verify_hysing_featflow import records, SOURCE
    from verify_hysing_geometric_overlap import advance
    from verify_hysing_mac_characteristics import characteristic_step
    from verify_hysing_moment_step import refined_traces
    from verify_hysing_reference_grid import fraction_overlap, polygon_cell_moments


def follow(points,history,h,backward=False):
    flags=np.zeros(len(points),dtype=bool)
    for u,v,dt in (reversed(history) if backward else history):
        if backward:
            u,v=-u,-v
        points=characteristic_step(points,u,v,h,h,dt,unresolved=flags)
    return points,flags


def run(directory,n,start,subdivisions):
    s=make_hysing_solver(2,n,"plic",mass_momentum=True,conservative_stress=True,harmonic_vertex=True,
                         flux_corrected_momentum=True,implicit_viscous_stress=True,pressure_preconditioner="amg")
    for end in (1.5,2.,2.5):
        if end<=start:
            advance(s,end)
            if end==1.5:
                s.tp.csf_curvature="component_facet"
    while s.time<start:
        s.step(min(start-s.time,s.stable_time_step()))
    initial=1.-s.alpha
    h=s.dx
    history=[]
    while s.time<3.:
        dt=min(3.-s.time,s.stable_time_step())
        history.append((s.u.numpy().copy(),s.v.numpy().copy(),dt))
        s.step(dt)
    base_subdivisions=int(np.gcd.reduce(subdivisions))
    groups={}
    for name,_,traces,hashes in records(directory,2):
        exact,_=polygon_cell_moments(traces,s.nx,s.ny,h,h)
        endpoint=fraction_overlap(1.-s.alpha,exact,h,h)
        rows=[]
        previous=None
        for q in subdivisions:
            loops=refined_traces(traces,h/base_subdivisions,multiple=q//base_subdivisions)
            edges=np.cumsum([len(p) for p in loops])[:-1]
            original=np.concatenate(loops)
            pulled,flags=follow(original,history,h,backward=True)
            returned,return_flags=follow(pulled,history,h)
            gas,_=polygon_cell_moments([p.tolist() for p in np.split(pulled,edges)],s.nx,s.ny,h,h)
            rows.append(dict(subdivisions=q,vertices=len(original),corner_flags=int(flags.sum()),
                             roundtrip_flags=int((flags|return_flags).sum()),
                             max_roundtrip_m=float(np.linalg.norm(original-returned,axis=1).max()),
                             pulled_gas_area_change_m2=float((gas-exact).sum())*h*h,
                             previous_refinement_l1_m2=None if previous is None else float((gas-previous).abs().sum())*h*h,
                             start_overlap=fraction_overlap(initial,gas,h,h)))
            previous=gas
        groups[name]=dict(files_sha256=hashes,end_overlap=endpoint,backtraces=rows)
    return dict(cpd=n,start_s=start,end_s=s.time,steps=len(history),source=SOURCE,groups=groups)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--cpd",type=int,default=16)
    p.add_argument("--start",type=float,default=2.5)
    p.add_argument("--subdivisions",type=int,nargs="+",default=[4,8,16])
    args=p.parse_args()
    if args.cpd<8 or args.cpd%8 or not 1.5<=args.start<3. or not all(q>0 for q in args.subdivisions):
        p.error("use a multiple of eight cells per diameter, start in [1.5,3) and positive subdivisions")
    print(json.dumps(run(args.directory,args.cpd,args.start,sorted(set(args.subdivisions))),indent=2,allow_nan=False))
