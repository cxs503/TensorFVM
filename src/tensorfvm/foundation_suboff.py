"""Matched, cold-start SUBOFF runs using the optional Foundation 12 libraries.

Only for the project's trusted, nondimensional ASCII cases. No reference
solution is read by the solver. Report agreement, never experimental accuracy.
"""
from hashlib import sha256
from pathlib import Path
import re
import shutil

import numpy as np

from .openfoam_history import convergence_audit, function_history
from .openfoam_polymesh import read_openfoam_internal_field

INPUTS = (
    'system/controlDict', 'system/fvSchemes', 'system/fvSolution',
    'constant/physicalProperties', 'constant/momentumTransport',
    '0/U', '0/p', '0/k', '0/omega', '0/nut',
    *(f'constant/polyMesh/{name}' for name in ('points', 'faces', 'owner', 'neighbour', 'boundary')),
)
LOG = 'log.tensorFvmSteady'


def _number(text, key):
    match = re.search(r'\b' + key + r'\s+([\d.eE+-]+)\s*;', text)
    if not match or not np.isfinite(float(match[1])):
        raise ValueError(f'missing/invalid {key}')
    return float(match[1])


def settings(case):
    for path in ('0/phi', 'constant/dynamicMeshDict', 'constant/MRFProperties',
                 'constant/fvModels', 'system/fvModels', 'system/fvConstraints',
                 'constant/fvConstraints', 'system/fvOptions', 'constant/fvOptions'):
        if (case / path).exists():
            raise ValueError(f'unsupported input: {path}')
    control = (case / 'system/controlDict').read_text()
    end = _number(control, 'endTime')
    area = _number(control, 'Aref')
    if (not end.is_integer() or end < 200 or area <= 0 or
            _number(control, 'startTime') != 0 or _number(control, 'deltaT') != 1 or
            _number(control, 'magUInf') != 1 or _number(control, 'rhoInf') != 1):
        raise ValueError('expected unit speed/density, start 0, step 1 and at least 200 iterations')
    for path, pattern in (
        ('system/controlDict', r'\bsolver\s+incompressibleFluid\s*;'),
        ('system/fvSolution', r'\bconsistent\s+yes\s*;'),
        ('system/fvSolution', r'\bnNonOrthogonalCorrectors\s+2\s*;'),
        ('constant/momentumTransport', r'\bmodel\s+kOmegaSST\s*;'),
        ('0/p', r'\bwall\s*\{\s*type\s+zeroGradient\s*;'),
        ('0/U', r'\binternalField\s+uniform\s*\(\s*1\s+0\s+0\s*\)\s*;'),
    ):
        if not re.search(pattern, (case / path).read_text()):
            raise ValueError(f'unsupported SUBOFF settings: {path} requires {pattern}')
    return int(end), area


def stage(reference, case, ranks):
    """Allow-list solver inputs. Never copy time directories or restart fluxes."""
    if ranks < 1 or reference.resolve() in case.resolve().parents:
        raise ValueError('use positive ranks and a separate output case')
    settings(reference)
    case.mkdir(parents=True, exist_ok=False)
    for name in INPUTS:
        target = case / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reference / name, target)
    if ranks > 1:
        (case / 'system/decomposeParDict').write_text(
            'FoamFile { version 2; format ascii; class dictionary; object decomposeParDict; }\n'
            f'numberOfSubdomains {ranks};\nmethod scotch;\n')


def _compare_inputs(reference, case):
    if reference.resolve() == case.resolve():
        raise ValueError('reference and candidate must be different')
    settings(case)
    hashes = {}
    for name in INPUTS:
        hashes[name] = sha256((reference / name).read_bytes()).hexdigest()
        if sha256((case / name).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f'input mismatch: {name}')
    return hashes


def _metadata(case, candidate, end):
    prefix = LOG if candidate else 'log.foamRun'
    versions, ranks, times = set(), set(), []
    paths = [case / LOG] if candidate else list(case.glob(prefix + '*'))
    for path in paths:
        text = path.read_text()
        if not re.search(r'^End\s*(?:Finalising parallel run\s*)?\Z', text, re.M):
            raise ValueError(f'incomplete run: {path}')
        builds = re.findall(r'^Build\s*:\s*(12-\S+)', text, re.M)
        procs = re.findall(r'^nProcs\s*:\s*(\d+)', text, re.M)
        if len(builds) != 1 or len(procs) != 1:
            raise ValueError(f'not a Foundation 12 log: {path}')
        versions.update(builds)
        ranks.add(int(procs[0]))
        steps = re.findall(r'^Time = (\d+)s?\s*$', text, re.M)
        times.extend(map(int, steps))
        if len(re.findall(r'Solving for p, Initial residual =', text)) != 3*len(steps):
            raise ValueError(f'expected three pressure solves per iteration: {path}')
        if candidate:
            if ('TensorFVM Foundation12 steady SIMPLEC' not in text or
                    'Create mesh for time = 0\n' not in text or
                    re.findall(r'^TensorFVM pressureSolves=(\d+)', text, re.M) != ['3']*end):
                raise ValueError('expected a TensorFVM cold start with three pressure solves per step')
        elif not re.search(r'^Exec\s*:\s*(?:\S+/)?foamRun\s', text, re.M):
            raise ValueError(f'expected foamRun reference: {path}')
    if len(versions) != 1 or sorted(times) != list(range(1, end+1)):
        raise ValueError(f'incomplete, overlapping or mixed-version logs: {case}')
    audit = convergence_audit(case, log_name=prefix)
    if audit['last_iteration'] != end:
        raise ValueError('force history does not reach requested endTime')
    audit.update(build=versions.pop(), ranks=sorted(ranks))
    return audit


def _wall(case):
    mesh = case / 'constant/polyMesh'
    patch = re.search(r'\bwall\s*\{(.*?)\}', (mesh / 'boundary').read_text(), re.S)
    if not patch:
        raise ValueError('missing wall patch')
    start, count = (int(_number(patch[1], key)) for key in ('startFace', 'nFaces'))
    text = (mesh / 'owner').read_text()
    match = re.search(r'\n(\d+)\s*\n\((.*?)\)', text, re.S)
    owners = np.fromstring(match[2], sep=' ', dtype=int)
    if owners.size != int(match[1]) or count < 1 or start + count > owners.size:
        raise ValueError('invalid wall face range')
    cells = int(re.search(r'\bnCells:(\d+)', text)[1])
    internal = int(re.search(r'\bnInternalFaces:(\d+)', text)[1])
    wall = owners[start:start+count]
    if wall.min() < 0 or wall.max() >= cells:
        raise ValueError('invalid wall owner')
    return cells, internal, wall


def _yplus(path, count):
    patch = re.search(r'\bwall\s*\{(.*?)\}', path.read_text(), re.S)
    data = re.search(r'value\s+nonuniform\s+List<scalar>\s+(\d+)\s*\((.*?)\)', patch[1], re.S)
    if not data or int(data[1]) != count:
        raise ValueError(f'expected wall yPlus values: {path}')
    values = np.fromstring(data[2], sep=' ')
    if values.size != count or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f'invalid wall yPlus: {path}')
    return values


def difference(reference, candidate):
    """Unweighted L2 over matching degrees of freedom, not pointwise percentages."""
    ref, value = np.asarray(reference), np.asarray(candidate)
    scale = np.linalg.norm(ref)
    if (ref.shape != value.shape or scale == 0 or not np.isfinite(scale) or
            not np.isfinite(value).all()):
        raise ValueError('incompatible, non-finite or zero reference field')
    delta = value - ref
    return dict(relative_l2_percent=float(100*np.linalg.norm(delta)/scale),
                max_abs=float(np.max(np.abs(delta))),
                rms=float(np.sqrt(np.mean(delta**2))))


def _drag(case, area):
    coeff, _ = function_history(case, 'forceCoeffs', 'forceCoeffs.dat')
    forces, _ = function_history(case, 'forces', 'forces.dat')
    if (not np.array_equal(coeff[:, 0], forces[:, 0]) or
            not np.array_equal(coeff[:, 0], np.arange(int(coeff[-1, 0])+1))):
        raise ValueError('unsynchronized drag histories')
    pressure, viscous = forces[:, 1]/(.5*area), forces[:, 4]/(.5*area)
    if not np.allclose(pressure+viscous, coeff[:, 2], rtol=1e-9, atol=1e-10):
        raise ValueError('drag components do not sum to Cd')
    return dict(cd=float(coeff[-1, 2]), pressure=float(pressure[-1]), viscous=float(viscous[-1]))


def compare(reference, case):
    reference, case = Path(reference), Path(case)
    end, area = settings(reference)
    hashes = _compare_inputs(reference, case)
    ref = _metadata(reference, False, end)
    run = _metadata(case, True, end)
    if ref['build'] != run['build']:
        raise ValueError('Foundation build mismatch')
    cells, internal, wall = _wall(reference)
    fields = {}
    for name in ('U', 'p', 'k', 'omega', 'nut', 'phi', 'yPlus'):
        paths = [root / str(end) / name for root in (reference, case)]
        if name == 'yPlus':
            pair = [_yplus(path, wall.size) for path in paths]
            run['wall_yplus_range'] = [float(pair[1].min()), float(pair[1].max())]
        else:
            pair = [read_openfoam_internal_field(path, components=3 if name == 'U' else 1)
                    for path in paths]
            if len(pair[0]) != (internal if name == 'phi' else cells):
                raise ValueError(f'field size mismatch with polyMesh: {name}')
        fields[name] = difference(*pair)
        if name == 'p':
            # Unit inflow, zero outlet pressure, wall zeroGradient. Use the
            # same kinematic pressure as the Foundation forces function.
            fields['wall_Cp'] = difference(*(2*p[wall] for p in pair))
    ref['drag'] = _drag(reference, area)
    run['drag'] = _drag(case, area)
    errors = {name: difference(value, run['drag'][name])['relative_l2_percent']
              for name, value in ref['drag'].items()}
    failed = [name for name, error in errors.items() if error >= 3]
    failed += [name for name, stats in fields.items() if stats['relative_l2_percent'] >= 3]
    for name, audit in [('reference', ref), ('tensorfvm', run)]:
        if not audit['numerically_converged']:
            failed.append(name + '_convergence')
    return dict(reference=ref, tensorfvm=run, input_sha256=hashes,
                cells=cells, internal_faces=internal, wall_faces=int(wall.size),
                drag_error_percent=errors, fields=fields, failed=failed,
                shared_library_parity_passed=not failed, tolerance_percent_exclusive=3,
                native_python_verified=False, physical_benchmark_passed=False)


def wall_report(reference, case, result):
    """Plot actual projected wall polygons and re-integrate p dS independently."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    mesh = reference / 'constant/polyMesh'
    _, _, owners = _wall(reference)
    patch = re.search(r'\bwall\s*\{(.*?)\}', (mesh/'boundary').read_text(), re.S)
    start = int(_number(patch[1], 'startFace'))
    point_list = re.search(r'\n(\d+)\s*\n\((.*?)\n\)', (mesh/'points').read_text(), re.S)
    raw = point_list[2].replace('(', ' ').replace(')', ' ')
    points = np.fromstring(raw, sep=' ').reshape(int(point_list[1]), 3)
    rows = re.findall(r'^\d+\(([^()]+)\)$', (mesh/'faces').read_text(), re.M)
    polygons = [points[np.fromstring(row, sep=' ', dtype=int)]
                for row in rows[start:start+len(owners)]]
    centers = np.array([face.mean(axis=0) for face in polygons])
    vectors = np.array([np.cross(face, np.roll(face, -1, axis=0)).sum(0)/2
                        for face in polygons])
    area = np.linalg.norm(vectors, axis=1)
    time = str(int(result['tensorfvm']['last_iteration']))
    fields = []
    for name, root in [('reference', reference), ('tensorfvm', case)]:
        p = read_openfoam_internal_field(root/time/'p', components=1)[owners]
        forces, _ = function_history(root, 'forces', 'forces.dat')
        error = float(abs(p @ vectors - forces[-1, 1:4]).max())
        if not np.isfinite(error) or error >= 1e-9:
            raise ValueError(f'{name}: wall pressure does not reproduce integrated force')
        result[name]['pressure_force_reintegration_max_abs_error'] = error
        fields.append(2*p)
    delta = fields[1]-fields[0]
    yp = _yplus(case/time/'yPlus', len(owners))
    np.savetxt(case/'wall-comparison.csv.gz', np.column_stack([centers, area, *fields, delta, yp]),
               delimiter=',', header='x_L,y_L,z_L,area,Cp_ref,Cp_tensorfvm,delta_Cp,yPlus', comments='')
    visible = centers[:, 1] > 0
    projected = [face[:, [0, 2]] for face, show in zip(polygons, visible) if show]
    high = max(abs(delta).max(), 1e-15)
    fig, axes = plt.subplots(4, 1, figsize=(11, 7.6), layout='constrained')
    for ax, values, title, limits, palette in zip(
            axes, [*fields, delta, yp],
            ['OpenFOAM 12 | Cp', 'TensorFVM (Foundation 12 libraries) | Cp',
             'TensorFVM minus OpenFOAM | Cp', 'TensorFVM | wall y+'],
            [(-.25, 1.), (-.25, 1.), (-high, high), (0, yp.max())],
            ['coolwarm', 'coolwarm', 'RdBu_r', 'viridis']):
        patch = PolyCollection(projected, array=values[visible], edgecolors='none',
                               cmap=palette, clim=limits, antialiased=False)
        ax.add_collection(patch)
        ax.set(xlim=(-.01, 1.01), ylim=(-.066, .066), aspect='equal', ylabel='z/L')
        ax.set_title(title, loc='left', fontsize=10)
        fig.colorbar(patch, ax=ax, shrink=.8)
    axes[-1].set_xlabel('x/L | positive-y side, cell-face values, no smoothing')
    fig.savefig(case/'wall-comparison.png', dpi=180)
    plt.close(fig)
