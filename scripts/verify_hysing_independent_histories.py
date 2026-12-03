"""Compare linearly interpolated fields on the union of two independent adaptive clocks."""
import argparse
import json
import math
from pathlib import Path

from scripts.verify_hysing_moving_pressure import SpecificClockTrial
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales, make_hysing_solver


def states(cells, duration, unit):
    solver=make_hysing_solver(2,cells,"plic",solver_type=SpecificClockTrial,exact_disc=True,
                              material_momentum=True,relative_material_momentum=True,
                              conservative_stress=True,harmonic_vertex=True,curvature="height_parabola",
                              unit_scales=HysingUnitScales(1.,1.,unit))
    while True:
        yield solver.time, (solver.alpha.clone(),solver.u.clone(),solver.v.clone(),solver.p*unit)
        if solver.time>=duration:
            break
        solver.step(min(solver.stable_time_step(),duration-solver.time))


def sample(left, right, time):
    if time==right[0]:
        return right[1]
    if time==left[0]:
        return left[1]
    weight=(time-left[0])/(right[0]-left[0])
    return tuple(a+weight*(b-a) for a,b in zip(left[1],right[1]))


def measure(cells, duration, unit):
    if not all(math.isfinite(x) and x>0 for x in (duration,unit)):
        raise ValueError("duration and density unit must be finite and positive")
    runs=[states(cells,duration,d) for d in (1.,unit)]
    left=[next(r) for r in runs]
    right=[next(r) for r in runs]
    steps=[0,0]
    peak={k:dict(error=0.,time_s=0.) for k in ("fraction","velocity_m_s","pressure_Pa")}
    count=0
    while True:
        time=min(s[0] for s in right)
        a,b=(sample(l,r,time) for l,r in zip(left,right))
        ea,eu,ev,ep=((x-y).abs().max().item() for x,y in zip(a,b))
        current=dict(fraction=ea,velocity_m_s=max(eu,ev),pressure_Pa=ep)
        count+=1
        for k,value in current.items():
            if value>peak[k]["error"]:
                peak[k]=dict(error=value,time_s=time)
        for i in range(2):
            if right[i][0]==time:
                steps[i]+=1
                if time<duration:
                    left[i],right[i]=right[i],next(runs[i])
        if time==duration:
            return dict(cells=cells,end_s=duration,density_unit_kg_m3=unit,si_steps=steps[0],converted_steps=steps[1],
                        noninitial_union_knots=count,peak=peak,endpoint=current)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells",type=int,default=8)
    p.add_argument("--duration",type=float,default=3.)
    p.add_argument("--density-unit",type=float,default=999.)
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    r=measure(args.cells,args.duration,args.density_unit)
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare
        rows=[z for z in json.loads(args.check_against.read_text()) if (z['cells'],z['end_s'],z['density_unit_kg_m3'])==(args.cells,args.duration,args.density_unit)]
        if len(rows)!=1: p.error("expected one matching clock history")
        compare(r,rows[0])
    print(json.dumps(r,indent=2,allow_nan=False))
