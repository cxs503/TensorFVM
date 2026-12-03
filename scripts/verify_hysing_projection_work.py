"""Account for the kinetic energy immediately before and after each sealed projection."""
import argparse
import json
import math
from pathlib import Path

from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver
if __package__:
    from .verify_hysing_projection_energy import compare
else:
    from verify_hysing_projection_energy import compare


def run(case, cpd, rule, duration):
    solver = make_hysing_solver(case,cpd,"plic",exact_disc=True,material_momentum=True,
                                conservative_stress=True,harmonic_vertex=True,curvature="height_parabola",
                                pressure_link_width=None if rule=="arithmetic" else 1.,
                                pressure_parallel_paths=rule=="parallel")
    correct = solver._velocity_correction
    records = {"bulk": [], "pressure": []}
    def observe(u, v, dp, dt):
        a,b = correct(u,v,dp,dt)
        rho = solver.rho_field
        masses = {"bulk": (.5*(rho[:,:-1]+rho[:,1:]), .5*(rho[:-1]+rho[1:])),
                  "pressure": solver._projection_face_densities()}
        for name, (mx,my) in masses.items():
            def energy(uf,vf):
                return .5*solver.dx*solver.dy*float((mx*uf[:,1:-1].square()).sum()+
                                                      (my*vf[1:-1].square()).sum())
            before, after = energy(u,v),energy(a,b)
            records[name].append((solver.time+dt,before,after))
        return a,b
    solver._velocity_correction = observe
    while solver.time < duration:
        solver.step(min(solver.stable_time_step(), duration-solver.time))
    summary = {}
    for name, samples in records.items():
        ratios=[post/pre for _,pre,post in samples]
        peak=max(range(len(ratios)),key=ratios.__getitem__)
        changes=[post-pre for _,pre,post in samples]
        summary[name]=dict(max_ratio=ratios[peak],peak_time_s=samples[peak][0],
                           growth_steps=sum(r>1.+1e-9 for r in ratios),
                           positive_work_J_per_m=sum(max(0.,e) for e in changes),
                           net_work_J_per_m=sum(changes))
    return dict(case=case,cpd=cpd,rule=rule,time_s=solver.time,steps=len(records['bulk']),energy=summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpd",type=int,required=True)
    p.add_argument("--duration",type=float,default=.5)
    p.add_argument("--rule",choices=["arithmetic","series","parallel"],required=True)
    p.add_argument("--check-against",type=Path)
    a=p.parse_args()
    if not math.isfinite(a.duration) or a.duration <= 0:
        p.error("positive finite duration required")
    data=run(2,a.cpd,a.rule,a.duration)
    if a.check_against:compare(data,json.loads(a.check_against.read_text()))
    print(json.dumps(data,indent=2,allow_nan=False))
