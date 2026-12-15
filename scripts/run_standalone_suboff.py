#!/usr/bin/env python3
"""Run the standalone CPU SUBOFF benchmark; archived references are optional."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/'backends/standalone'
sys.path.insert(0, str(ROOT/'src'))


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def write_report(path, report):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def build(root):
    executable = root/'steady'
    compiler = shutil.which('g++')
    if not compiler:
        raise RuntimeError('need a C++17 compiler with OpenMP (g++)')
    flags = ['-std=c++17', '-O3', '-march=native', '-Wall', '-Wextra', '-fopenmp']
    subprocess.run([compiler, *flags, SRC/'steady.cpp', '-o', executable], check=True)
    files = [SRC/'steady.cpp', *sorted(SRC.glob('*.hpp')), Path(__file__).resolve(),
             *(ROOT/'src/tensorfvm'/f'{name}.py' for name in (
                 'standalone_mesh', 'standalone_audit', 'native_rans3d', 'suboff_geometry'))]
    return dict(compiler=compiler, flags=flags, binary_sha256=digest(executable),
                sources={str(p.relative_to(ROOT)): digest(p) for p in files})


def snapshot(parent, root, info):
    """Copy the latest complete checkpoint, not a potentially longer partial log."""
    from tensorfvm.standalone_audit import read_grid, read_state

    old = json.loads((parent/'run.json').read_text())
    if (old['grid_sha256'] != digest(root/'mesh.grid') or old['Re_L'] != info['Re_L']
            or old['binary_sha256'] != info['binary_sha256']
            or any(old['sources'].get(name) != h for name, h in info['sources'].items()
                   if name.startswith(('backends/', 'src/')))):
        raise ValueError('checkpoint source, grid or Reynolds number mismatch')
    checkpoint = root/'restart.bin'
    shutil.copyfile(parent/'solution/state.bin', checkpoint)
    if ('state_sha256' in old and
            (digest(checkpoint) != old['state_sha256']
             or digest(parent/'solution/history.csv') != old['history_sha256'])):
        raise ValueError('modified checkpoint or history')
    step, _ = read_state(checkpoint, read_grid(root/'mesh.grid'))
    if step >= info['steps']:
        raise ValueError('--steps must exceed the checkpoint iteration')
    lines = (parent/'solution/history.csv').read_text().splitlines(keepends=True)
    if (parent/'prefix.csv').exists() and len(lines) > 1 and lines[1].split(',')[0] != '1':
        prefix = (parent/'prefix.csv').read_text().splitlines(keepends=True)
        if len(prefix) != int(lines[1].split(',')[0]) or lines[0] != prefix[0]:
            raise ValueError('checkpoint prefix mismatch')
        lines = prefix+lines[1:]
    if len(lines) <= step or int(lines[step].split(',')[0]) != step:
        raise ValueError('checkpoint history incomplete')
    info.update(resumed_from=str(parent), resumed_step=step, restart_sha256=digest(checkpoint))
    return lines[:step+1]


def merge_history(case, prefix):
    """Join only the committed prefix. Segment-local elapsed time restarts at zero."""
    history = case/'history.csv'
    segment = history.read_text().splitlines(keepends=True)
    if segment[0] != prefix[0] or int(segment[1].split(',')[0]) != len(prefix):
        raise ValueError('incompatible checkpoint history')
    tmp = case/'history.tmp'
    tmp.write_text(''.join(prefix+segment[1:]))
    tmp.replace(history)


def solve(args):
    from tensorfvm.standalone_audit import RE
    from tensorfvm.standalone_mesh import body_grid, topology, write_grid

    root = args.output
    info = build(root)
    grid = root/'mesh.grid'
    if args.resume:
        shutil.copyfile(args.resume/'mesh.grid', grid)
        info['mesh'] = json.loads((args.resume/'run.json').read_text())['mesh']
    elif args.topology:
        info['mesh'] = dict(source='ASCII topology only', path=str(args.topology.resolve()),
                            **write_grid(grid, topology(args.topology)))
    else:
        shape = args.shape or (96, 16, 42)
        info['mesh'] = dict(source='analytic', shape=shape, first=args.first, outer=args.outer,
                            **write_grid(grid, body_grid(*shape, first=args.first, outer=args.outer)))
    info.update(grid_sha256=digest(grid), Re_L=RE, steps=args.steps, threads=args.threads)
    cmd = [root/'steady', grid, root/'solution', str(args.steps), str(RE)]
    if args.resume:
        prefix = snapshot(args.resume, root, info)
        (root/'prefix.csv').write_text(''.join(prefix))
        cmd.append(root/'restart.bin')
    write_report(root/'run.json', info)
    print(f"Starting {info['mesh']['cells']} cells, {args.steps} steps", flush=True)
    subprocess.run(cmd, check=True)
    if args.resume:
        merge_history(root/'solution', prefix)
    info.update(state_sha256=digest(root/'solution/state.bin'),
                history_sha256=digest(root/'solution/history.csv'))
    write_report(root/'run.json', info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='new directory for mesh and results')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--shape', type=int, nargs=3, metavar=('AXIAL', 'SECTORS', 'LAYERS'))
    source.add_argument('--topology', type=Path, help='optional static ASCII mesh case, no fields')
    source.add_argument('--resume', type=Path, help='parent output with a completed checkpoint')
    source.add_argument('--audit-only', action='store_true', help='check an existing output directory')
    parser.add_argument('--first', type=float, help='first cell thickness / length')
    parser.add_argument('--outer', type=float, help='outer distance / length')
    parser.add_argument('--reference', type=Path, help='post-run comparison only; never used as solver input')
    parser.add_argument('--steps', type=int, default=700, help='absolute last step (>= 200)')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.steps < 200 or args.threads < 1:
        parser.error('require at least 200 steps and one thread')
    if args.first is not None or args.outer is not None:
        if args.topology or args.resume or args.audit_only:
            parser.error('--first and --outer apply only to analytic meshes')
    args.first = .00018 if args.first is None else args.first
    args.outer = 3. if args.outer is None else args.outer
    root = args.output = args.output.resolve()
    for parent in (args.reference, args.topology, args.resume):
        if parent and (parent.resolve() == root or parent.resolve() in root.parents):
            parser.error('keep outputs separate from input cases')
    if not args.audit_only:
        root.mkdir(parents=True, exist_ok=False)
    os.environ.update(TMPDIR=str(root), OMP_NUM_THREADS=str(args.threads),
                      OPENBLAS_NUM_THREADS='1', MPLCONFIGDIR=str(root/'mpl'))
    if not args.audit_only:
        solve(args)
    from tensorfvm.standalone_audit import RE, audit

    info = json.loads((root/'run.json').read_text())
    path = root/('comparison.json' if args.reference else 'audit.json')
    write_report(path, {'status': 'incomplete', 'passed': False})
    if (digest(root/'mesh.grid') != info['grid_sha256'] or info['Re_L'] != RE
            or any(key in info and info[key] != digest(root/'solution'/name)
                   for key, name in [('state_sha256', 'state.bin'), ('history_sha256', 'history.csv')])):
        raise ValueError('run inputs changed')
    result = audit(root/'mesh.grid', root/'solution', args.reference, export_wall=True)
    if result['step'] != info['steps']:
        raise ValueError('short run')
    passed = result['numerically_converged'] and result.get('same_mesh_passed', True)
    result.update(passed=passed, status='complete', state_sha256=digest(root/'solution/state.bin'),
                  history_sha256=digest(root/'solution/history.csv'))
    write_report(path, result)
    print(json.dumps(result, indent=2))
    return 0 if passed else 2


if __name__ == '__main__':
    sys.exit(main())
