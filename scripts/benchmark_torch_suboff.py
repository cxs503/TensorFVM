#!/usr/bin/env python3
"""Compare GPU sweep times on the same TFVM1 mesh, not a convergence test."""
import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

from run_standalone_suboff import ROOT, digest, write_report


def measure(g, steps):
    import torch
    from tensorfvm.torch_suboff import Flow

    flow = Flow(g)
    rows = []
    for i in range(steps):
        torch.cuda.synchronize(g.device)
        start = perf_counter()
        values = flow.step()
        torch.cuda.synchronize(g.device)
        elapsed = perf_counter()-start
        rows.append(dict(step=i+1, seconds=elapsed, Cd=values[0], pcg=values[-1],
                         pressure=values[4], local=values[7]))
        print(g.pressure_kernel, bool(g.rings), rows[-1], flush=True)
    # Keep comparison fields off the accelerator between runs.
    fields = {name: getattr(flow, name).cpu() for name in
              ('u', 'p', 'k', 'omega', 'nut', 'phi', 'yp', 'nutw')}
    return dict(rows=rows, mean_s=mean(r['seconds'] for r in rows[2:]),
                total_s=sum(r['seconds'] for r in rows)), fields


def main():
    import torch
    from tensorfvm.standalone_audit import read_grid
    from tensorfvm.torch_suboff import Grid

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='new result directory')
    parser.add_argument('--steps', type=int, default=5)
    parser.add_argument('--ring-shape', type=int, nargs=3)
    args = parser.parse_args()
    if args.steps < 3:
        parser.error('need two warm-up steps and one measured sweep')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    mesh = read_grid(args.grid)
    report = dict(scope='short timing only', convergence_checked=False, steps=args.steps,
                  grid_sha256=digest(args.grid), cells=len(mesh['volumes']), dtype='float64',
                  torch_version=str(torch.__version__), device=torch.cuda.get_device_name(0),
                  solver_sha256=digest(ROOT/'src/tensorfvm/torch_suboff.py'),
                  ring_shape=args.ring_shape, warmup=2, runs={})
    modes = [('eager', None), ('compiled', None)]
    if args.ring_shape:
        modes.append(('compiled', args.ring_shape))
    with torch.no_grad():
        for kernel, shape in modes:
            g = Grid(mesh, 'cuda:0', torch.float64, pressure_kernel=kernel, ring_shape=shape)
            result, fields = measure(g, args.steps)
            del g
            if kernel == 'eager':
                reference = fields
            else:
                result['relative_l2_percent'] = {
                    key: float(100*(fields[key]-ref).norm()/ref.norm().clamp_min(1e-30))
                    for key, ref in reference.items()}
                result['speedup'] = report['runs']['eager']['mean_s']/result['mean_s']
            report['runs']['compiled_rings' if shape else kernel] = result
            write_report(args.output/'timing.json', report)
            del fields


if __name__ == '__main__':
    main()
