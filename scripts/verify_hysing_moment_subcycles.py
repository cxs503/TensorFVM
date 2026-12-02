"""Advance transported phase moments repeatedly to a common time in a frozen Hysing velocity."""
import argparse
import json
from pathlib import Path

from tensorfvm.vof_plic import cut_centered_moments,moment_aligned_normal
if __package__:
    from .hysing_moment_repair import repair
    from .verify_hysing_featflow import records,SOURCE
    from .verify_hysing_moment_step import moved_traces,trial
    from .verify_hysing_native_moment_flux import terminal_solver
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from hysing_moment_repair import repair
    from verify_hysing_featflow import records,SOURCE
    from verify_hysing_moment_step import moved_traces,trial
    from verify_hysing_native_moment_flux import terminal_solver
    from verify_hysing_reference_grid import polygon_cell_moments


def run(directory,n,subcycles):
    solver=terminal_solver(n)
    h,u,v=solver.dx,solver.u,solver.v
    horizon=min(solver.stable_time_step(),.45*h/max(float(u.abs().max()),float(v.abs().max())))
    groups={}
    for name,_,traces,hashes in records(directory,2):
        initial,initial_m=polygon_cell_moments(traces,solver.nx,solver.ny,h,h)
        shapes=[]
        for q in (4,8):
            native=moved_traces(traces,u.numpy(),v.numpy(),h,horizon,h/q)
            shapes.append(polygon_cell_moments(native,solver.nx,solver.ny,h,h))
        exact,em=shapes[-1]
        rows=[]
        for count in subcycles:
            f,m=initial,initial_m
            max_shift=snap=worst_excess=0.
            changed=max_block=0
            for _ in range(count):
                _,_,(raw,target)=trial(f,m,u,v,horizon/count,h,compare_limiter=True)
                f=raw.clamp(0.,1.)
                snap+=float(abs(f-raw).sum())*h*h
                m,levels,pending=repair(f,target,closest=True)
                if pending:
                    raise ValueError(f"no conservative moment repair for {pending} cells")
                move=m-target
                changed+=int((move.abs().amax(-1)>1e-12).sum())
                max_shift=max(max_shift,float(move.sum((0,1)).abs().max())*h**3)
                max_block=max(max_block,max((level["block_cells"] for level in levels if level["repaired_cells"]),default=0))
                normal=moment_aligned_normal(f,m,m.new_tensor([1.,0.]).expand_as(m))
                excess=m.norm(dim=-1)-cut_centered_moments(f,normal).norm(dim=-1)
                worst_excess=max(worst_excess,float(excess.max()))
            rows.append(dict(subcycles=count,area_l1_m2=float(abs(f-exact).sum())*h*h,
                             moment_l1_m3=float(abs(m-em).sum())*h**3,
                             area_drift_m2=float((f-initial).sum())*h*h,area_snap_abs_m2=snap,
                             max_repair_aggregate_shift_m3=max_shift,changed_cell_steps=changed,
                             largest_repair_block_cells=max_block,max_moment_excess=worst_excess))
        groups[name]=dict(files_sha256=hashes,reference_area_refinement_m2=float(abs(exact-shapes[0][0]).sum())*h*h,
                          reference_moment_refinement_m3=float(abs(em-shapes[0][1]).sum())*h**3,runs=rows)
    return dict(cpd=n,horizon_s=horizon,velocity_time_s=solver.time,source=SOURCE,groups=groups)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--cpd",nargs="+",type=int,default=[16,32])
    parser.add_argument("--subcycles",nargs="+",type=int,default=[1,2,4])
    args=parser.parse_args()
    if min(args.subcycles)<1 or any(n<8 or n%8 for n in args.cpd):
        parser.error("use positive subcycle counts and positive multiples of eight cells per diameter")
    print(json.dumps([run(args.directory,n,args.subcycles) for n in args.cpd],indent=2,allow_nan=False))
