"""Benchmark production sparse Krylov operators; no synthetic speedup claims."""
import argparse
import json
import statistics
import time

import torch
from scipy import sparse
from tensorfvm.sparse_linalg import csr_from_scipy, sparse_apply, batched_gmres, block_gmres


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--sizes", nargs="+", type=int, default=[1024, 4096])
    parser.add_argument("--fields", nargs="+", type=int, default=[2, 4, 8])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Real CUDA required")
    torch.set_num_threads(args.threads)
    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()
    records = []
    for n in args.sizes:
        a = sparse.diags([-1., 4., .5], [-1, 0, 1], shape=(n,n), format="csr")
        matrix = csr_from_scipy(a, device=args.device, dtype=torch.float64)
        for k in args.fields:
            b = torch.randn(n,k,generator=torch.Generator().manual_seed(42),dtype=torch.float64).to(args.device)
            opts = dict(restart=16, max_cycles=80, rtol=1e-9, atol=1e-12)
            def serial():
                return torch.cat([batched_gmres(matrix,b[:,i:i+1],**opts)[0] for i in range(k)],dim=1)
            methods = {"serial_single_rhs": serial,
                       "batched": lambda: batched_gmres(matrix,b,**opts)[0],
                       "block": lambda: block_gmres(matrix,b,**opts)[0]}
            for name, solve in methods.items():
                solve()
                timings = []
                for _ in range(args.repeats):
                    sync()
                    start = time.perf_counter()
                    x = solve()
                    sync()
                    timings.append(time.perf_counter()-start)
                residual = (b-sparse_apply(matrix,x)).norm(dim=0)
                target = torch.maximum(b.norm(dim=0)*1e-9,b.new_full((k,),1e-12))
                if not bool(torch.isfinite(x).all() and (residual<=target).all()):
                    raise RuntimeError("True residual gate failed")
                median = statistics.median(timings)
                records.append(dict(rows=n, nnz=matrix.values().numel(), rhs=k,
                    method=name, median_seconds=median, samples_seconds=timings,
                    rhs_per_second=k/median, max_residual=float(residual.max()),
                    max_residual_over_target=float((residual/target).max())))
    print(json.dumps(dict(torch=torch.__version__, device=args.device,
        device_name=torch.cuda.get_device_name() if args.device=="cuda" else "CPU",
        threads=args.threads, dtype="float64", results=records), indent=2))


if __name__ == "__main__":
    main()
