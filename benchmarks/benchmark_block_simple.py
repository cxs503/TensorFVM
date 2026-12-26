"""End-to-end production curved-channel SIMPLE comparison."""
import argparse
import json
import statistics
import time
import torch
from tensorfvm.solver import SolverConfig
from tensorfvm.curved_channel import reference
from tensorfvm.sparse_simple import SparseBodyFittedSolver


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    p.add_argument("--nx", type=int, default=16)
    p.add_argument("--ny", type=int, default=8)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if min(args.nx,args.ny,args.steps,args.repeats)<1:
        raise ValueError("Positive controls required")
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("Real CUDA required")
    torch.set_num_threads(1)
    def sync():
        if args.device=="cuda":
            torch.cuda.synchronize()
    def run(block):
        c=SolverConfig(mesh_type="curved-channel",nx=args.nx,ny=args.ny,
            length=2,height=1,cylinder_radius=None,inlet_profile="parabolic",
            reynolds=1,tolerance=1e-6,max_iterations=500,device=args.device)
        s=SparseBodyFittedSolver(c)
        s.block_momentum=block
        _,_,s.momentum_body_force=reference(s.mesh.centers.reshape(-1,2),c)
        sync()
        start=time.perf_counter()
        for _ in range(args.steps):
            s.step()
        sync()
        elapsed=time.perf_counter()-start
        assert all(h["true_residual"]<=h["target"]*1.05 for h in s.linear_history)
        if block:
            assert sum(h.get("role")=="block momentum" for h in s.linear_history)==args.steps
        return s,elapsed
    run(False)
    run(True)
    times={False:[],True:[]}
    defects=[]
    for i in range(args.repeats):
        pair={}
        for block in ([False,True] if i%2==0 else [True,False]):
            pair[block],elapsed=run(block)
            times[block].append(elapsed)
        errors={}
        for field in ("velocity","p","mass_flux"):
            a,b=getattr(pair[False],field),getattr(pair[True],field)
            torch.testing.assert_close(a,b,rtol=1e-7,atol=1e-9)
            errors[field]=float((a-b).abs().max())
        defects.append(errors)
    scalar,block=map(statistics.median,(times[False],times[True]))
    print(json.dumps(dict(device=args.device,torch=torch.__version__,
        nx=args.nx,ny=args.ny,steps=args.steps,scalar_seconds=times[False],
        block_seconds=times[True],median_speedup=scalar/block,
        max_absolute_field_differences=defects),indent=2))


if __name__=="__main__":
    main()
