#!/usr/bin/env python3
"""Submit, continue, and collect the TensorFVM standalone SUBOFF O-grid study.

The node-side campaign compiles the standalone kernel with -O2, runs short
checkpointed segments, audits every segment with the repository auditor, and
stops only when the pre-existing numerical convergence gate passes or the
predeclared step/time budget is exhausted.  No convergence threshold is changed.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]
CLUSTER = Path('/root/tp-agent/cluster')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src'))

CASES = {
    'coarse': (96, 16, 42, 700),
    'a459k': (256, 28, 64, 2000),
    'b737k': (320, 32, 72, 2000),
}
ARCHIVED = {
    'coarse': 'docs/verification-openfoam-suboff/standalone-evidence/coarse/audit.json',
    'medium': 'docs/verification-openfoam-suboff/standalone-evidence/medium/audit.json',
    'fine': 'docs/verification-openfoam-suboff/standalone-evidence/fine/audit.json',
    'extra-fine': 'docs/verification-openfoam-suboff/standalone-evidence/extra-fine/audit.json',
}
OPENFOAM_README = 'docs/verification-openfoam-suboff/grid-study/README.md'
REFERENCE_FORCE_N = 87.4
RHO = 998.2
SPEED = 3.046
DIAMETER = 0.508
FRONTAL_AREA = math.pi*DIAMETER**2/4
DYNAMIC_PRESSURE = .5*RHO*SPEED**2
FORCE_PER_CD = DYNAMIC_PRESSURE*FRONTAL_AREA
EVIDENCE = Path('docs/suboff_multisolver/evidence/tfvm_ogrid')


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def force_n(cd: float) -> float:
    return float(cd*FORCE_PER_CD)


def deviation_percent(cd: float) -> float:
    return float((force_n(cd)-REFERENCE_FORCE_N)/REFERENCE_FORCE_N*100)


def record_from_audit(path: Path, *, label: str, shape=None, wall_seconds=None,
                      threads=None, source='archive') -> dict:
    audit = json.loads(Path(path).read_text())
    drag = audit['drag']
    converged = bool(audit['numerically_converged'])
    if 'passed' in audit:
        converged = converged and bool(audit['passed'])
    row = {
        'label': label,
        'source': source,
        'cells': int(audit['cells']),
        'steps': int(audit['step']),
        'Cd': float(drag['Cd']),
        'Cp_drag': float(drag['Cp_drag']),
        'Cv_drag': float(drag['Cv_drag']),
        'yPlus_min': float(audit['yPlus_range'][0]),
        'yPlus_max': float(audit['yPlus_range'][1]),
        'F_N': force_n(drag['Cd']),
        'deviation_from_87_40_N_percent': deviation_percent(drag['Cd']),
        'numerically_converged': converged,
        'physical_validation_passed': bool(audit.get('physical_validation_passed', False)),
        'audit_path': str(path),
        'audit_sha256': digest(path),
    }
    if 'last_20_max' in audit:
        row['last_20_max'] = audit['last_20_max']
    if 'last_200' in audit:
        row['last_200'] = audit['last_200']
    if shape is not None:
        row['shape'] = list(shape)
    if wall_seconds is not None:
        row['wall_seconds'] = float(wall_seconds)
    if threads is not None:
        row['threads'] = int(threads)
    return row


def adjacent_changes(rows: list[dict]) -> list[dict]:
    changes = []
    for coarse, fine in zip(rows, rows[1:]):
        item = {'from': coarse['label'], 'to': fine['label']}
        for key in ('Cd', 'Cp_drag', 'Cv_drag'):
            item[key+'_percent'] = float((fine[key]-coarse[key])/coarse[key]*100)
        changes.append(item)
    return changes


def monotonic_direction(values: list[float]) -> str:
    values = list(map(float, values))
    if len(values) < 2:
        return 'insufficient'
    diffs = [b-a for a, b in zip(values, values[1:])]
    if all(d >= 0 for d in diffs):
        return 'increasing'
    if all(d <= 0 for d in diffs):
        return 'decreasing'
    return 'nonmonotonic'


def richardson_gci(cells: list[int], values: list[float], safety_factor: float = 1.05) -> dict:
    """Three-grid Richardson estimate using h proportional to N**(-1/3).

    The observed order is solved from the two successive differences.  The
    returned GCI is the usual safety-factor-scaled fine-grid estimate in percent.
    """
    if len(cells) != 3 or len(values) != 3:
        raise ValueError('Richardson/GCI requires exactly three grids')
    if not (0 < cells[0] < cells[1] < cells[2]):
        raise ValueError('cells must be strictly increasing')
    direction = monotonic_direction(values)
    if direction not in ('increasing', 'decreasing'):
        raise ValueError('nonmonotonic, extrapolation unavailable')
    f0, f1, f2 = map(float, values)
    d01, d12 = f0-f1, f1-f2
    if d01 == 0 or d12 == 0 or d01/d12 <= 0:
        raise ValueError('zero or sign-inconsistent differences')
    # Relative h values, normalized so the finest h is one.
    h0, h1 = (cells[2]/cells[0])**(1/3), (cells[2]/cells[1])**(1/3)
    observed = abs(d01/d12)

    def ratio(p):
        return (h0**p-h1**p)/(h1**p-1)

    lo, hi = 1e-6, 20.0
    if not ratio(lo) < observed < ratio(hi):
        raise ValueError('observed order outside supported range')
    for _ in range(100):
        mid = .5*(lo+hi)
        if ratio(mid) < observed:
            lo = mid
        else:
            hi = mid
    p = .5*(lo+hi)
    denominator = h1**p-1
    extrapolated = f2+(f2-f1)/denominator
    return {
        'available': True,
        'monotonic': direction,
        'observed_order_p': float(p),
        'refinement_ratio_h2_over_h3': float(h1),
        'extrapolated_value': float(extrapolated),
        'gci_fine_percent': float(safety_factor*abs((f1-f2)/f2)/denominator*100),
        'gci_coarse_percent': float(safety_factor*abs(d01/f1)/((h0/h1)**p-1)*100),
        'safety_factor': float(safety_factor),
        'cells': list(map(int, cells)),
        'values': list(map(float, values)),
    }


def unavailable(message: str) -> dict:
    return {'available': False, 'reason': message}


def analyze_components(rows: list[dict]) -> dict:
    accepted = [r for r in rows if r['numerically_converged']]
    result = {}
    for key in ('Cd', 'Cp_drag', 'Cv_drag'):
        all_direction = monotonic_direction([r[key] for r in rows])
        item = {'all_six_monotonic': all_direction}
        if len(rows) >= 3:
            selected = rows[-3:]
            try:
                item['richardson_gci'] = richardson_gci(
                    [r['cells'] for r in selected], [r[key] for r in selected])
            except ValueError as exc:
                item['richardson_gci'] = unavailable(str(exc))
            item['diagnostic_only'] = any(not r['numerically_converged'] for r in selected)
        else:
            item['richardson_gci'] = unavailable('fewer than three grids')
            item['diagnostic_only'] = True
        if len(accepted) >= 3:
            selected = accepted[-3:]
            try:
                item['accepted_richardson_gci'] = richardson_gci(
                    [r['cells'] for r in selected], [r[key] for r in selected])
            except ValueError as exc:
                item['accepted_richardson_gci'] = unavailable(str(exc))
        else:
            item['accepted_richardson_gci'] = unavailable('fewer than three converged grids')
        result[key] = item
    return result


def parse_openfoam_band(text: str) -> list[dict]:
    rows = []
    pattern = re.compile(
        r'^\|\s*([^|]+?)\s*\|\s*([\d,]+)\s*\|\s*(\d+)\s*\|\s*'
        r'([0-9.]+)\s*\|\s*([0-9.]+)%\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|',
        re.MULTILINE)
    for match in pattern.finditer(text):
        label, cells, steps, cd, deviation, cp, cv = match.groups()
        rows.append({'label': label.strip(), 'cells': int(cells.replace(',', '')),
                     'steps': int(steps), 'Cd': float(cd),
                     'deviation_from_87_40_N_percent': float(deviation),
                     'Cp_drag': float(cp), 'Cv_drag': float(cv)})
    if len(rows) != 4:
        raise ValueError('could not parse the four OpenFOAM grid rows')
    return rows


def _compile(campaign: Path) -> tuple[Path, dict]:
    campaign.mkdir(parents=True, exist_ok=True)
    executable = campaign/'steady'
    def usable_gxx(candidate):
        if not candidate:
            return False
        try:
            prog = subprocess.check_output([candidate, '-print-prog-name=cc1plus'],
                                           text=True, stderr=subprocess.DEVNULL).strip()
            path = Path(prog) if os.path.isabs(prog) else Path(shutil.which(prog) or '')
            return path.is_file() and os.access(path, os.X_OK)
        except (OSError, subprocess.CalledProcessError):
            return False
    compiler = next((candidate for candidate in
                     (shutil.which('g++'), shutil.which('g++-13'),
                      shutil.which('g++-11'), '/usr/bin/g++')
                     if usable_gxx(candidate)), None)
    bootstrap = None
    if not compiler:
        # Some x86-64 cluster images ship gcc but omit the g++ driver.  Keep
        # the run self-contained by downloading the matching user-space
        # packages, compiling, and deleting the toolchain before evidence
        # collection.  No system installation or privilege change is made.
        if not shutil.which('apt-get') or not shutil.which('dpkg-deb'):
            raise RuntimeError('g++ is required and no user-space bootstrap is available')
        toolchain = campaign/'toolchain'
        toolchain.mkdir()
        apt_lists = toolchain/'apt/lists'
        apt_cache = toolchain/'apt/cache'
        (apt_lists/'partial').mkdir(parents=True)
        (apt_cache/'archives/partial').mkdir(parents=True)
        release = platform.freedesktop_os_release()
        codename = release.get('VERSION_CODENAME') or release.get('UBUNTU_CODENAME', 'jammy')
        sources = toolchain/'apt/sources.list'
        sources.write_text(
            f'deb http://archive.ubuntu.com/ubuntu {codename} main universe\n'
            f'deb http://archive.ubuntu.com/ubuntu {codename}-updates main universe\n'
            f'deb http://security.ubuntu.com/ubuntu {codename}-security main universe\n')
        apt_opts = ['-o', f'Dir::Etc::sourcelist={sources}',
                    '-o', 'Dir::Etc::sourceparts=-',
                    '-o', f'Dir::State::lists={apt_lists}',
                    '-o', f'Dir::Cache={apt_cache}', '-o', 'Debug::NoLocking=1',
                    '-o', f"APT::Sandbox::User={os.environ.get('USER', 'root')}"]
        try:
            subprocess.run(['apt-get', *apt_opts, 'update'], check=True, timeout=90)
            download_opts = apt_opts
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            download_opts = ['-o', f'Dir::Cache={apt_cache}',
                             '-o', 'Debug::NoLocking=1',
                             '-o', f"APT::Sandbox::User={os.environ.get('USER', 'root')}"]
        os_version = platform.freedesktop_os_release().get('VERSION_ID', '22.04')
        gcc_major = '13' if int(os_version.split('.')[0]) >= 24 else '11'
        packages = [f'g++-{gcc_major}', f'libstdc++-{gcc_major}-dev',
                    f'libgcc-{gcc_major}-dev', 'libgomp1',
                    'libc6-dev', 'linux-libc-dev']
        if int(os_version.split('.')[0]) >= 24:
            packages.append(f'g++-{gcc_major}-x86-64-linux-gnu')
        if not shutil.which('gcc'):
            packages += [f'gcc-{gcc_major}', f'cpp-{gcc_major}',
                         'binutils',
                         'binutils-x86-64-linux-gnu', 'libisl23',
                         'libmpfr6', 'libmpc3', 'libgmp10', 'libc6',
                         'libstdc++6', 'libgcc-s1']
            if int(os_version.split('.')[0]) >= 24:
                packages.append(f'gcc-{gcc_major}-x86-64-linux-gnu')
        subprocess.run(['apt-get', *download_opts, 'download', *packages],
                       cwd=toolchain, check=True)
        debs = sorted(toolchain.glob('*.deb'))
        if len(debs) != len(packages):
            raise RuntimeError('compiler package download was incomplete')
        package_hashes = {p.name: digest(p) for p in debs}
        for package in debs:
            subprocess.run(['dpkg-deb', '-x', str(package), str(toolchain/'root')], check=True)
        compiler = str(toolchain/f'root/usr/bin/x86_64-linux-gnu-g++-{gcc_major}')
        gcc_root = toolchain/f'root/usr/lib/gcc/x86_64-linux-gnu/{gcc_major}'
        exec_root = toolchain/f'root/usr/libexec/gcc/x86_64-linux-gnu/{gcc_major}'
        cxx_root = toolchain/f'root/usr/include/c++/{gcc_major}'
        gcc_query = shutil.which('gcc') or str(toolchain/f'root/usr/bin/x86_64-linux-gnu-gcc-{gcc_major}')
        system_gcc_include = subprocess.check_output(
            [gcc_query, '-print-file-name=include'], text=True).strip()
        system_libgomp_spec = subprocess.check_output(
            [gcc_query, '-print-file-name=libgomp.spec'], text=True).strip()
        if (Path(system_libgomp_spec).exists()
                and Path(system_libgomp_spec).resolve() != (gcc_root/'libgomp.spec').resolve()):
            shutil.copyfile(system_libgomp_spec, gcc_root/'libgomp.spec')
        os.environ['PATH'] = str(toolchain/'root/usr/bin')+':'+os.environ.get('PATH', '')
        os.environ['LD_LIBRARY_PATH'] = ':'.join(map(str, [
            toolchain/'root/usr/lib/x86_64-linux-gnu',
            toolchain/'root/lib/x86_64-linux-gnu']))+':'+os.environ.get('LD_LIBRARY_PATH', '')
        os.environ.update(
            GCC_EXEC_PREFIX=str(exec_root)+'/',
            COMPILER_PATH=str(exec_root)+':'+str(gcc_root),
            CPLUS_INCLUDE_PATH=':'.join(map(str, [cxx_root,
                toolchain/f'root/usr/include/x86_64-linux-gnu/c++/{gcc_major}',
                cxx_root/'backward', toolchain/'root/usr/include',
                toolchain/'root/usr/include/x86_64-linux-gnu',
                system_gcc_include, gcc_root/'include'])),
            C_INCLUDE_PATH=':'.join(map(str, [toolchain/'root/usr/include',
                toolchain/'root/usr/include/x86_64-linux-gnu',
                system_gcc_include, gcc_root/'include'])),
            LIBRARY_PATH=':'.join(map(str, [gcc_root,
                toolchain/'root/usr/lib/x86_64-linux-gnu'])))
        bootstrap = {'packages': packages, 'package_sha256': package_hashes,
                     'method': 'apt-get download plus dpkg-deb user-space extraction'}
    flags = ['-std=c++17', '-O2', '-fopenmp', '-Wall', '-Wextra']
    compile_flags = list(flags)
    if bootstrap is not None:
        compile_flags += ['-fno-use-linker-plugin',
                          '-B'+str(exec_root), '-B'+str(gcc_root),
                          '-B'+str(toolchain/'root/usr/bin'),
                          '--sysroot='+str(toolchain/'root')]
    subprocess.run([compiler, *compile_flags, str(ROOT/'backends/standalone/steady.cpp'),
                    '-o', str(executable)], check=True)
    if bootstrap is not None:
        runtime_lib = campaign/'runtime-lib'
        runtime_lib.mkdir()
        for name in ('libgomp.so.1', 'libstdc++.so.6', 'libgcc_s.so.1'):
            source = toolchain/f'root/usr/lib/x86_64-linux-gnu/{name}'
            if source.exists():
                shutil.copyfile(source, runtime_lib/name)
        os.environ['LD_LIBRARY_PATH'] = str(runtime_lib)+':'+os.environ.get('LD_LIBRARY_PATH', '')
    ldd = subprocess.check_output(['ldd', str(executable)], text=True)
    forbidden = ('libOpenFOAM', 'libfiniteVolume', 'libfvModels', 'libpython', 'libtorch')
    if any(name in ldd for name in forbidden):
        raise RuntimeError('standalone executable links a forbidden external library')
    sources = [ROOT/'backends/standalone/steady.cpp',
               *sorted((ROOT/'backends/standalone').glob('*.hpp')),
               Path(__file__).resolve()]
    info = {
        'compiler': compiler,
        'flags': flags,
        'binary_sha256': digest(executable),
        'ldd': ldd.splitlines(),
        'sources': {str(p.relative_to(ROOT)): digest(p) for p in sources},
    }
    if bootstrap is not None:
        info['compiler_bootstrap'] = bootstrap
        shutil.rmtree(campaign/'toolchain')
    return executable, info


def _run_segment(campaign: Path, case: str, index: int, absolute_steps: int,
                 threads: int, executable: Path, build_info: dict,
                 parent: Path | None = None) -> tuple[Path, dict, float]:
    from tensorfvm.standalone_audit import RE, audit, read_grid, read_state
    from tensorfvm.standalone_mesh import body_grid, write_grid

    shape = CASES[case][:3]
    segment = campaign/f'seg{index:03d}'
    segment.mkdir(parents=True, exist_ok=False)
    grid = segment/'mesh.grid'
    if parent is None:
        mesh_info = dict(source='analytic', shape=list(shape), first=.00018, outer=3.,
                         **write_grid(grid, body_grid(*shape, first=.00018, outer=3.)))
        command = [str(executable), str(grid), str(segment/'solution'),
                   str(absolute_steps), str(RE)]
        resumed_step = 0
    else:
        shutil.copyfile(parent/'mesh.grid', grid)
        shutil.copyfile(parent/'solution/state.bin', segment/'restart.bin')
        mesh_info = json.loads((parent/'run.json').read_text())['mesh']
        resumed_step, _ = read_state(segment/'restart.bin', read_grid(grid))
        command = [str(executable), str(grid), str(segment/'solution'),
                   str(absolute_steps), str(RE), str(segment/'restart.bin')]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS='1',
               MPLBACKEND='Agg')
    started = time.monotonic()
    subprocess.run(command, check=True, env=env)
    elapsed = time.monotonic()-started
    if parent is not None:
        prefix = (parent/'solution/history.csv').read_text().splitlines(keepends=True)
        segment_history = (segment/'solution/history.csv').read_text().splitlines(keepends=True)
        if segment_history[0] != prefix[0] or int(segment_history[1].split(',')[0]) != len(prefix):
            raise ValueError('incompatible checkpoint history')
        merged = segment/'solution/history.merged'
        merged.write_text(''.join(prefix+segment_history[1:]))
        merged.replace(segment/'solution/history.csv')
    result = audit(grid, segment/'solution', export_wall=True)
    result.update(passed=bool(result['numerically_converged']), status='complete',
                  state_sha256=digest(segment/'solution/state.bin'),
                  history_sha256=digest(segment/'solution/history.csv'))
    write_json(segment/'audit.json', result)
    info = dict(build_info, mesh=mesh_info, grid_sha256=digest(grid), Re_L=RE,
                steps=absolute_steps, threads=threads, resumed_step=resumed_step,
                segment_steps=absolute_steps-resumed_step, wall_seconds=elapsed,
                state_sha256=result['state_sha256'], history_sha256=result['history_sha256'])
    if parent is not None:
        info['resumed_from'] = str(parent)
        info['restart_sha256'] = digest(segment/'restart.bin')
    write_json(segment/'run.json', info)
    return segment, result, elapsed


def _sample_wall_if_large(path: Path, threshold: int = 5_000_000) -> dict:
    if not path.exists() or path.stat().st_size <= threshold:
        return {'sampled': False, 'bytes': path.stat().st_size if path.exists() else 0}
    with gzip.open(path, 'rt') as stream:
        header = stream.readline()
        rows = stream.readlines()
    stride = max(1, math.ceil(len(rows)/50_000))
    sampled = rows[::stride]
    original_bytes = path.stat().st_size
    tmp = path.with_suffix('.tmp')
    with gzip.open(tmp, 'wt') as stream:
        stream.write(header)
        stream.writelines(sampled)
    tmp.replace(path)
    return {'sampled': True, 'rule': f'deterministic every {stride}-th wall face',
            'original_faces': len(rows), 'retained_faces': len(sampled),
            'original_bytes': original_bytes, 'retained_bytes': path.stat().st_size}


def _plots(segment: Path, shape) -> None:
    import numpy as np
    from matplotlib import pyplot as plt
    from matplotlib.collections import PolyCollection
    from tensorfvm.standalone_audit import read_grid, read_state, wall_loads
    from tensorfvm.standalone_mesh import body_grid

    mesh = read_grid(segment/'mesh.grid')
    _, state = read_state(segment/'solution/state.bin', mesh)
    loads = wall_loads(mesh, state)
    points, indices, offsets, _, _ = body_grid(*shape, first=.00018, outer=3.)
    wall = loads['face']
    select = mesh['area'][wall, 1] < -1e-9*np.linalg.norm(mesh['area'][wall], axis=1)
    polys = [points[indices[offsets[i]:offsets[i+1]]][:, [0, 2]] for i in wall[select]]
    panels = [('Wall pressure coefficient $C_p$', loads['Cp'], 'coolwarm'),
              ('Axial viscous traction / dynamic pressure', loads['Cvisc_x'], 'viridis'),
              ('Wall coordinate $y^+$', loads['yPlus'], 'plasma')]
    fig, axes = plt.subplots(len(panels), 1, figsize=(13, 2.6*len(panels)),
                             layout='constrained')
    for ax, (title, values, cmap) in zip(axes, panels):
        surface = PolyCollection(polys, array=values[select], cmap=cmap,
                                 edgecolors='none', antialiased=False)
        surface.set_clim(values.min(), values.max())
        ax.add_collection(surface)
        ax.set(xlim=(-.006, 1.006), ylim=(-.068, .068), ylabel='z/L', xlabel='x/L')
        ax.set_aspect('equal')
        ax.set_title(title, loc='left', fontsize=11)
        fig.colorbar(surface, ax=ax, shrink=.75, aspect=14)
    audit = json.loads((segment/'audit.json').read_text())
    fig.suptitle(f"TensorFVM | AFF-1 | {audit['cells']:,} cells | step {audit['step']} | "
                 f"Cd = {audit['drag']['Cd']:.7f} | face values, no smoothing")
    fig.savefig(segment/'wall.png', dpi=150)
    plt.close(fig)

    history = np.genfromtxt(segment/'solution/history.csv', names=True, delimiter=',')
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), layout='constrained')
    for name, title, ax in zip(('Cd', 'Cp_drag', 'Cv_drag'),
                               ('Total drag', 'Pressure drag', 'Viscous drag'), axes.flat):
        ax.plot(history['step'][-200:], history[name][-200:], color='#19608d')
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)
        ax.set(title=title, xlabel='Iteration (final 200)')
        ax.grid(alpha=.25)
    for key in ('U', 'p', 'k', 'omega'):
        axes[1, 1].semilogy(history['step'], history[key], label=key)
    axes[1, 1].legend(ncol=2)
    axes[1, 1].set(title='Normalized equation residuals', xlabel='Iteration')
    axes[1, 1].grid(alpha=.25)
    fig.savefig(segment/'history.png', dpi=150)
    plt.close(fig)


def node_campaign(args) -> int:
    campaign = Path(args.work).resolve()
    if campaign.exists() and any(campaign.iterdir()):
        raise ValueError('campaign work directory must be new or empty')
    executable, build_info = _compile(campaign)
    shape = CASES[args.case][:3]
    default_max = CASES[args.case][3]
    max_steps = args.max_steps or default_max
    started = time.monotonic()
    segments = []
    parent = None
    final = None
    final_audit = None
    index = 0
    while final is None or final_audit['step'] < max_steps:
        previous_step = 0 if parent is None else final_audit['step']
        absolute_steps = min(max_steps, previous_step+args.segment_steps)
        if parent is not None:
            projected = time.monotonic()-started+1.2*segments[-1]['wall_seconds']
            if projected > args.time_budget:
                break
        segment, result, elapsed = _run_segment(
            campaign, args.case, index, absolute_steps, args.threads,
            executable, build_info, parent)
        segments.append({'directory': segment.name, 'steps': result['step'],
                         'segment_steps': result['step']-previous_step,
                         'wall_seconds': elapsed, 'threads': args.threads,
                         'numerically_converged': bool(result['numerically_converged'])})
        final, final_audit = segment, result
        if result['numerically_converged']:
            break
        parent = segment
        index += 1
    if final is None:
        raise RuntimeError('no segment ran')
    _plots(final, shape)
    wall_info = _sample_wall_if_large(final/'solution/wall.csv.gz')
    history_raw = final/'solution/history.csv'
    with gzip.open(final/'history.csv.gz', 'wb') as stream:
        stream.write(history_raw.read_bytes())
    history_raw.unlink()
    info = json.loads((final/'run.json').read_text())
    total_wall = time.monotonic()-started
    info.update(campaign_case=args.case, requested_gpus=args.gpus, segments=segments,
                campaign_wall_seconds=total_wall, wall_sampling=wall_info,
                history_csv_gz_sha256=digest(final/'history.csv.gz'),
                final_numerically_converged=bool(final_audit['numerically_converged']))
    write_json(final/'run.json', info)
    print(json.dumps({'case': args.case, 'final_directory': str(final),
                      'cells': final_audit['cells'], 'step': final_audit['step'],
                      'Cd': final_audit['drag']['Cd'],
                      'Cp_drag': final_audit['drag']['Cp_drag'],
                      'Cv_drag': final_audit['drag']['Cv_drag'],
                      'numerically_converged': final_audit['numerically_converged'],
                      'campaign_wall_seconds': total_wall}, indent=2))
    return 0



def node_resume(args) -> int:
    """Continue a fetched checkpoint without changing the -O2 build or gate."""
    campaign = Path(args.work).resolve()
    if campaign.exists() and any(campaign.iterdir()):
        raise ValueError('resume campaign work directory must be new or empty')
    parent = Path(args.parent).resolve()
    original = json.loads((parent/'run.json').read_text())
    executable, build_info = _compile(campaign)
    shape = CASES[args.case][:3]
    started = time.monotonic()
    segments = [dict(item, directory='parent/'+item['directory'])
                for item in original.get('segments', [])]
    current = parent
    final = None
    final_audit = None
    index = 0
    while final is None or final_audit['step'] < args.steps:
        previous_step = 0 if final is None else final_audit['step']
        if final is None:
            previous_step = int(original['steps'])
        absolute_steps = min(args.steps, previous_step+args.segment_steps)
        if final is not None:
            projected = time.monotonic()-started+1.2*segments[-1]['wall_seconds']
            if projected > args.time_budget:
                break
        segment, result, elapsed = _run_segment(
            campaign, args.case, index, absolute_steps, args.threads,
            executable, build_info, current)
        segments.append({'directory': segment.name, 'steps': result['step'],
                         'segment_steps': result['step']-previous_step,
                         'wall_seconds': elapsed, 'threads': args.threads,
                         'numerically_converged': bool(result['numerically_converged'])})
        final, final_audit = segment, result
        if result['numerically_converged']:
            break
        current = segment
        index += 1
    if final is None:
        raise RuntimeError('no resume segment ran')
    _plots(final, shape)
    wall_info = _sample_wall_if_large(final/'solution/wall.csv.gz')
    history_raw = final/'solution/history.csv'
    with gzip.open(final/'history.csv.gz', 'wb') as stream:
        stream.write(history_raw.read_bytes())
    history_raw.unlink()
    info = json.loads((final/'run.json').read_text())
    resumed_wall = time.monotonic()-started
    info.update(campaign_case=args.case, requested_gpus=0, segments=segments,
                campaign_wall_seconds=float(original.get('campaign_wall_seconds', 0))+resumed_wall,
                resume_wall_seconds=resumed_wall,
                resumed_from_original=str(parent), wall_sampling=wall_info,
                history_csv_gz_sha256=digest(final/'history.csv.gz'),
                final_numerically_converged=bool(final_audit['numerically_converged']))
    write_json(final/'run.json', info)
    print(json.dumps({'case': args.case, 'final_directory': str(final),
                      'cells': final_audit['cells'], 'step': final_audit['step'],
                      'Cd': final_audit['drag']['Cd'],
                      'Cp_drag': final_audit['drag']['Cp_drag'],
                      'Cv_drag': final_audit['drag']['Cv_drag'],
                      'numerically_converged': final_audit['numerically_converged'],
                      'campaign_wall_seconds': info['campaign_wall_seconds']}, indent=2))
    return 0

def _cluster_command(args, command: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(CLUSTER/'cluster_queue.py'), *command],
                          check=True, text=True)


def submit(args) -> int:
    command = (
        f"python3 tools/suboff_multisolver/tfvm_ogrid_run.py node-campaign "
        f"--case {args.case} --threads {args.threads} "
        f"--segment-steps {args.segment_steps} --max-steps {args.max_steps} "
        f"--time-budget {args.time_budget} --gpus {args.gpus} "
        f"--work ../tfvm_ogrid_{args.case}")
    result = subprocess.run([
        sys.executable, str(CLUSTER/'cluster_queue.py'), 'submit',
        '--repo', 'TensorFVM', '--ref', 'main', '--cmd', command,
        '--cores', str(args.threads), '--timeout', str(args.timeout),
        '--arch', 'x86_64', '--gpus', str(args.gpus),
        '--stage-dir', str(ROOT), '--mid', '36476'],
        check=True, text=True, capture_output=True)
    print(result.stdout.strip())
    return 0


def status(args) -> int:
    return _cluster_command(args, ['ps', '--jid', args.job_id]).returncode


def fetch(args) -> int:
    return _cluster_command(args, ['fetch', '--jid', args.job_id]).returncode


def collect(args) -> int:
    fetch(args)
    tars = sorted((CLUSTER/'fetch').glob(f'{args.job_id}_*.tar.gz'),
                  key=lambda p: p.stat().st_mtime)
    if not tars:
        raise RuntimeError('no fetched tarball')
    wanted = {'audit.json', 'history.csv.gz', 'history.png', 'wall.png', 'run.json'}
    selected = {}
    final_index = -1
    with tarfile.open(tars[-1], 'r|gz') as archive:
        for member in archive:
            if not member.isfile() or f'tfvm_ogrid_{args.case}/' not in member.name:
                continue
            match = re.search(r'/seg(\d+)/', member.name)
            name = Path(member.name).name
            if not match or name not in wanted:
                continue
            index = int(match.group(1))
            if index > final_index:
                final_index = index
                selected = {}
            if index == final_index:
                with archive.extractfile(member) as source:
                    selected[name] = source.read()
    if not selected:
        raise RuntimeError('no matching campaign evidence in tarball')
    destination = Path(args.dest)
    destination.mkdir(parents=True, exist_ok=True)
    copied = {}
    for name, data in selected.items():
        target = destination/name
        target.write_bytes(data)
        copied[name] = {'path': str(target), 'sha256': digest(target),
                        'bytes': target.stat().st_size}
    print(json.dumps({'job_id': args.job_id, 'case': args.case,
                      'segment': final_index, 'files': copied}, indent=2))
    return 0



def _evidence_manifest(directory: Path) -> dict:
    directory = Path(directory)
    result = {}
    for name in ('audit.json', 'history.csv.gz', 'history.png', 'wall.png', 'run.json'):
        path = directory/name
        if path.exists():
            result[name] = {'path': str(path), 'sha256': digest(path),
                            'bytes': path.stat().st_size}
    return result


def summarize(args) -> int:
    import numpy as np

    rows = [record_from_audit(ROOT/path, label=label)
            for label, path in ARCHIVED.items()]
    evidence = {}
    for case, directory in (('a459k', args.a459k), ('b737k', args.b737k)):
        directory = Path(directory)
        audit_path = directory/'audit.json'
        run_path = directory/'run.json'
        if audit_path.exists():
            run = json.loads(run_path.read_text()) if run_path.exists() else {}
            row = record_from_audit(
                audit_path, label=case, shape=CASES[case][:3],
                wall_seconds=run.get('campaign_wall_seconds'),
                threads=run.get('threads'), source='new')
            row['segments'] = run.get('segments', [])
            row['history_csv_gz_sha256'] = run.get('history_csv_gz_sha256')
            row['wall_sampling'] = run.get('wall_sampling', {})
        else:
            row = {'label': case, 'source': 'missing', 'cells': CASES[case][0]*CASES[case][1]*CASES[case][2],
                   'steps': None, 'Cd': None, 'Cp_drag': None, 'Cv_drag': None,
                   'yPlus_min': None, 'yPlus_max': None, 'F_N': None,
                   'deviation_from_87_40_N_percent': None,
                   'numerically_converged': False, 'physical_validation_passed': False,
                   'audit_path': str(audit_path), 'audit_sha256': None}
        rows.append(row)
        evidence[case] = _evidence_manifest(directory)
    openfoam = parse_openfoam_band((ROOT/OPENFOAM_README).read_text())
    result = {
        'schema_version': 1,
        'driver': {'path': 'tools/suboff_multisolver/tfvm_ogrid_run.py',
                   'sha256': digest(Path(__file__).resolve())},
        'study': 'TensorFVM standalone SUBOFF AFF-1 O-grid refinement',
        'reference': {'F_N': REFERENCE_FORCE_N, 'Cd': REFERENCE_FORCE_N/FORCE_PER_CD,
                      'rho_kg_m3': RHO, 'U_m_s': SPEED, 'D_m': DIAMETER,
                      'frontal_area_m2': FRONTAL_AREA,
                      'source': 'benchmarks/suboff_aff1_validation.json',
                      'experimental_uncertainty': None,
                      'physical_validation_passed': False},
        'convergence_criteria': {
            'last_200_relative_range_max': .002,
            'last_200_half_window_drift_max': .001,
            'last_20_equation_residual_max': 1e-5,
            'last_20_local_continuity_max': 1e-7,
            'last_20_global_continuity_max': 1e-9,
            'force_reintegration_abs_max': 1e-9,
        },
        'six_grid_table': rows,
        'adjacent_changes': adjacent_changes(rows),
        'component_analysis': analyze_components(rows),
        'openfoam12_grid_band': openfoam,
        'evidence': evidence,
        'source_sha256': {
            OPENFOAM_README: digest(ROOT/OPENFOAM_README),
            'benchmarks/suboff_aff1_validation.json': digest(ROOT/'benchmarks/suboff_aff1_validation.json'),
            **{path: digest(ROOT/path) for path in ARCHIVED.values()},
        },
    }
    if args.coarse_replay:
        replay_dir = Path(args.coarse_replay)
        replay = record_from_audit(replay_dir/'audit.json', label='coarse-replay',
                                   shape=CASES['coarse'][:3], source='replay',
                                   wall_seconds=json.loads((replay_dir/'run.json').read_text()).get('campaign_wall_seconds'),
                                   threads=json.loads((replay_dir/'run.json').read_text()).get('threads'))
        with gzip.open(replay_dir/'history.csv.gz', 'rt') as stream:
            history = np.genfromtxt(stream, delimiter=',', names=True)
        archived = json.loads((ROOT/ARCHIVED['coarse']).read_text())
        replay_mean = float(np.mean(history['Cd'][-200:]))
        archived_mean = float(archived['last_200']['Cd']['mean'])
        replay_final = float(history['Cd'][-1])
        archived_final = float(archived['drag']['Cd'])
        window_difference = abs(replay_mean-archived_mean)/abs(archived_mean)
        final_difference = abs(replay_final-archived_final)/abs(archived_final)
        replay['overlap_last_200'] = {
            'replay_steps': [int(history['step'][-200]), int(history['step'][-1])],
            'archived_steps': [int(archived['step']-199), int(archived['step'])],
            'replay_Cd_mean': replay_mean,
            'archived_Cd_mean': archived_mean,
            'window_relative_difference': window_difference,
            'replay_final_Cd': replay_final,
            'archived_final_Cd': archived_final,
            'final_relative_difference': final_difference,
            'threshold': 1e-6,
            'passed': window_difference <= 1e-6 and final_difference <= 1e-6,
            'note': 'The archive stores audit statistics but not per-step history. The replay was cold-started for 200 steps, checkpointed to 600, then resumed to 700; its steps 501-700 window is compared with the archived steps 501-700 audit statistics.',
        }
        result['coarse_replay'] = replay
    result['new_grid_convergence'] = {
        'a459k': {'passed': rows[-2]['numerically_converged'],
                  'steps': rows[-2]['steps'], 'last_20_max': rows[-2].get('last_20_max')},
        'b737k': {'passed': rows[-1]['numerically_converged'],
                  'steps': rows[-1]['steps'], 'last_20_max': rows[-1].get('last_20_max')},
    }
    result['overall_status'] = ('DONE' if any(r['numerically_converged'] for r in rows[-2:])
                                else 'HONEST-FAIL')
    write_json(args.output, result)
    print(json.dumps({'output': str(args.output), 'rows': len(rows),
                      'a459k_converged': rows[-2]['numerically_converged'],
                      'b737k_converged': rows[-1]['numerically_converged']}, indent=2))
    return 0

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('submit', 'node-campaign'):
        p = sub.add_parser(name)
        p.add_argument('--case', choices=sorted(CASES), required=True)
        p.add_argument('--threads', type=int, default=32)
        p.add_argument('--segment-steps', type=int, default=200)
        p.add_argument('--max-steps', type=int)
        p.add_argument('--time-budget', type=float, default=6500.)
        p.add_argument('--timeout', type=int, default=7200)
        p.add_argument('--gpus', type=int, default=0)
        p.add_argument('--work', default='../tfvm_ogrid_run')
        p.set_defaults(func=submit if name == 'submit' else node_campaign)
    p = sub.add_parser('status')
    p.add_argument('--job-id', required=True)
    p.set_defaults(func=status)
    p = sub.add_parser('fetch')
    p.add_argument('--job-id', required=True)
    p.set_defaults(func=fetch)
    p = sub.add_parser('collect')
    p.add_argument('--job-id', required=True)
    p.add_argument('--case', choices=sorted(CASES), required=True)
    p.add_argument('--dest', required=True)
    p.set_defaults(func=collect)
    p = sub.add_parser('node-resume')
    p.add_argument('--case', choices=sorted(CASES), required=True)
    p.add_argument('--parent', required=True)
    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--threads', type=int, default=32)
    p.add_argument('--segment-steps', type=int, default=200)
    p.add_argument('--time-budget', type=float, default=6500.)
    p.add_argument('--work', required=True)
    p.set_defaults(func=node_resume)
    p = sub.add_parser('summarize')
    p.add_argument('--a459k', required=True)
    p.add_argument('--b737k', required=True)
    p.add_argument('--coarse-replay')
    p.add_argument('--output', required=True)
    p.set_defaults(func=summarize)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if getattr(args, 'threads', 1) < 1 or getattr(args, 'segment_steps', 1) < 1:
        raise ValueError('threads and segment steps must be positive')
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
