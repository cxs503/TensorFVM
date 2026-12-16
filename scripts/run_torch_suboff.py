#!/usr/bin/env python3
"""Cold-start SUBOFF with native PyTorch operators on one explicit device."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import struct
import sys
from time import perf_counter

from run_standalone_suboff import ROOT, digest, write_report


def save_state(path, flow, step):
    """TFVM1 uses f8 storage even for diagnostic float32 trajectories."""
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        f.write(struct.pack('<i', step))
        for x in (flow.u, flow.p, flow.k, flow.omega, flow.nut, flow.phi, flow.nutw, flow.yp):
            if x.device != flow.g.device or x.dtype != flow.g.dtype:
                raise RuntimeError('field changed device or precision')
            x.detach().cpu().numpy().astype('<f8', copy=False).tofile(f)
    tmp.replace(path)


def solve(args, info):
    import torch
    from tensorfvm.standalone_audit import RE, read_grid
    from tensorfvm.standalone_mesh import body_grid, write_grid
    from tensorfvm.torch_device import resolve_device, device_info
    from tensorfvm.torch_suboff import Flow, Grid

    root = args.output
    torch.set_num_threads(args.threads)
    dtype = getattr(torch, args.dtype)
    target = resolve_device(args.device, dtype=dtype)
    info.update(device_info(target, dtype))
    grid = root/'mesh.grid'
    if args.grid:
        shutil.copyfile(args.grid, grid)
        mesh = read_grid(grid)
        info['mesh'] = dict(source='TFVM1', cells=len(mesh['volumes']), faces=len(mesh['owner']))
    else:
        info['mesh'] = dict(source='analytic', shape=args.shape, first=args.first, outer=args.outer,
                            **write_grid(grid, body_grid(*args.shape, first=args.first, outer=args.outer)))
        mesh = read_grid(grid)
    files = [Path(__file__).resolve(), ROOT/'scripts/run_standalone_suboff.py',
             *(ROOT/'src/tensorfvm'/f'{name}.py' for name in (
        'torch_suboff', 'torch_device', 'torch_comparison', 'standalone_mesh', 'standalone_audit',
        'native_rans3d', 'suboff_geometry', 'foundation_suboff'))]
    info.update(grid_sha256=digest(grid), Re_L=RE, steps=args.steps, threads=args.threads,
                sources={str(p.relative_to(ROOT)): digest(p) for p in files})
    write_report(root/'run.json', info)
    g = Grid(mesh, target, dtype, pressure_kernel=args.pressure_kernel, ring_shape=args.ring_shape)
    case = root/'solution'
    case.mkdir()
    print(f"Starting {g.n} cells on {target} ({dtype}, pressure={g.pressure_kernel})", flush=True)
    with torch.no_grad(), (case/'history.csv').open('w', newline='') as log:
        writer = csv.writer(log, lineterminator='\n')
        writer.writerow('step,Cd,Cp_drag,Cv_drag,U,p,k,omega,local,global,maxDiv,maxU,yMin,yMax,pcg,elapsed'.split(','))
        start = perf_counter()
        flow = Flow(g)
        for step in range(1, args.steps+1):
            row = flow.step()
            # Sum exported components in the precision of the history format.
            writer.writerow([step, row[1]+row[2], *row[1:], perf_counter()-start])
            if step == 1 or step % 50 == 0:
                log.flush()
                print(f'{step}: Cd={row[0]:.10g}, p={row[4]:.3g}, local={row[7]:.3g}', flush=True)
        save_state(case/'state.bin', flow, step)
    info.update(state_sha256=digest(case/'state.bin'), history_sha256=digest(case/'history.csv'))
    write_report(root/'run.json', info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu', help='cpu, cuda:0, npu:0, mlu:0, musa:0')
    parser.add_argument('--dtype', choices=('float32', 'float64'), default='float64')
    parser.add_argument('--pressure-kernel', choices=('eager', 'compiled'), default='eager',
                        help='compile the PCG tensor step with torch.compile (opt in; no device fallback)')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--grid', type=Path, help='trusted SUBOFF TFVM1 static geometry only')
    parser.add_argument('--shape', type=int, nargs=3)
    parser.add_argument('--ring-shape', type=int, nargs=3, metavar=('AXIAL', 'SECTORS', 'LAYERS'),
                        help='opt in to a ring pressure correction on an ordered body_grid (FP64 only)')
    parser.add_argument('--first', type=float)
    parser.add_argument('--outer', type=float)
    parser.add_argument('--compare-run', type=Path, help='compare after solving, never read for initialization')
    args = parser.parse_args()
    if args.grid and any(x is not None for x in (args.shape, args.first, args.outer)):
        parser.error('--grid cannot be combined with analytic mesh options')
    if args.shape and args.ring_shape and args.shape != args.ring_shape:
        parser.error('--ring-shape must match --shape')
    args.shape = args.shape or args.ring_shape or (24, 8, 18)
    args.first = .00018 if args.first is None else args.first
    args.outer = 3. if args.outer is None else args.outer
    if args.steps < 200 or args.threads < 1:
        parser.error('require at least 200 steps and one thread')
    root = args.output = args.output.resolve()
    if args.compare_run and (args.compare_run.resolve() in (root, *root.parents)
                             or root in args.compare_run.resolve().parents):
        parser.error('keep outputs separate from the reference')
    root.mkdir(parents=True, exist_ok=False)
    os.environ.update(TMPDIR=str(root), OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS='1')
    info = dict(schema='tensorfvm.torch-suboff/v1', backend='pytorch',
                requested_device=args.device, requested_dtype=args.dtype, pressure_kernel=args.pressure_kernel,
                ring_shape=args.ring_shape)
    report = dict(status='incomplete', passed=False, physical_validation_passed=False)
    write_report(root/'run.json', info)
    write_report(root/'audit.json', report)
    try:
        solve(args, info)
        import numpy as np
        from tensorfvm.standalone_audit import audit, convergence
        data = np.genfromtxt(root/'solution/history.csv', delimiter=',', names=True)
        report.update(convergence(data), step=len(data),
                      drag={key: float(data[key][-1]) for key in ('Cd', 'Cp_drag', 'Cv_drag')})
        report.update(audit(root/'mesh.grid', root/'solution', export_wall=True))
        if report['step'] != args.steps or report['grid_sha256'] != info['grid_sha256']:
            raise ValueError('short run or mesh changed')
        if args.compare_run:
            from tensorfvm.torch_comparison import compare_runs
            report.update(compare_runs(root, args.compare_run))
        if any(digest(ROOT/name) != value for name, value in info['sources'].items()):
            raise ValueError('source changed during the run')
        report.update(status='complete', state_sha256=info['state_sha256'],
                      history_sha256=info['history_sha256'],
                      passed=report['numerically_converged'] and report.get('same_mesh_passed', True))
    except (ValueError, RuntimeError, OSError, ImportError, KeyError) as exc:
        report.update(status='failed', error=str(exc))
    write_report(root/'audit.json', report)
    print(json.dumps(report, indent=2))
    return 0 if report['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
