"""Compare reflected half-tank and full-tank Hysing trajectories in SI units."""
import argparse
import json
from pathlib import Path

from tensorfvm.two_phase_solver import TwoPhaseSolver
from tensorfvm.twophase_gap.hysing_gate import bubble_metrics
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver, reflect_hysing_half_fields
if __package__:
    from .check_hysing_centroid_feedback import compare
    from .verify_hysing_featflow import records
else:
    from check_hysing_centroid_feedback import compare
    from verify_hysing_featflow import records
import numpy as np


def run(directory, case, cpd, half_solver_type=TwoPhaseSolver, *, reflect_x_walls=False, material_right_symmetry=False):
    histories = {}
    for half in (False, True):
        s = make_hysing_solver(case, cpd, "plic", symmetry_half_domain=half, exact_disc=True,
                               solver_type=half_solver_type if half else TwoPhaseSolver,
                               plic_reflect_x_walls=half and reflect_x_walls,
                               material_right_symmetry=half and material_right_symmetry,
                               curvature="height_parabola", conservative_stress=True,
                               harmonic_vertex=True, material_momentum=True, right_angle_sidewalls=True)
        states = []
        steps = 0
        for end in (0., .5, 1., 2., 3.):
            while s.time < end:
                s.step(min(s.stable_time_step(), end-s.time))
                steps += 1
            a,u,v = reflect_hysing_half_fields(s.alpha,s.u,s.v) if half else (s.alpha,s.u,s.v)
            m = bubble_metrics(a,s.dx,s.dy,vertical_face_velocity=v)
            states.append(dict(time_s=end, steps=steps, area_m2=m["volume"], y_m=m["yc"],
                               x_m=m["xc"], speed_m_s=m["rise_velocity"], circularity=m["circularity"],
                               mirror_fraction_linf=(a-a.flip((1,))).abs().max().item(),
                               mirror_normal_velocity_linf_m_s=(u+u.flip((1,))).abs().max().item(),
                               mirror_tangential_velocity_linf_m_s=(v-v.flip((1,))).abs().max().item()))
        histories["half" if half else "full"] = states
    groups = {}
    for name, history, _, hashes in records(directory, case):
        values = []
        for i, state in enumerate(histories["full"]):
            t=state["time_s"]
            if not history[0,0] <= t <= history[-1,0]:
                continue
            ref=float(np.interp(t,history[:,0],history[:,4]))
            values.append(dict(time_s=t,reference_m_s=ref,
                full_minus_reference_m_s=state["speed_m_s"]-ref,
                half_minus_reference_m_s=histories["half"][i]["speed_m_s"]-ref))
        groups[name]=dict(files_sha256=hashes,values=values)
    return dict(case=case,cpd=cpd,histories=histories,groups=groups)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--case",type=int,choices=(1,2),required=True)
    p.add_argument("--cpd",type=int,required=True)
    p.add_argument("--material-right-symmetry", action="store_true", help="mirror material transport at the right symmetry plane")
    p.add_argument("--reflect-x-walls", action="store_true", help="use a local Youngs wall stencil in the half tank")
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    result=run(args.directory,args.case,args.cpd, reflect_x_walls=args.reflect_x_walls, material_right_symmetry=args.material_right_symmetry)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
