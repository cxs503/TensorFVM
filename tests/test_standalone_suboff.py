"""Independent SUBOFF kernel: metrics, invariants, cold start, continuation."""
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

from tensorfvm.standalone_audit import RE, audit, convergence, read_grid, read_state
from tensorfvm.standalone_mesh import PATCH, body_grid, metrics, write_grid

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT/'backends/standalone'


def test_closed_hull_and_internal_faces(tmp_path):
    path = tmp_path/'mesh.grid'
    info = write_grid(path, body_grid(24, 8, 18))
    assert info['cells'] == 3456 and info['wall_faces'] == 192
    mesh = read_grid(path)
    wall = mesh['neighbor'] == PATCH['wall']
    area = mesh['area'][wall]
    centers = mesh['centers'][wall]
    np.testing.assert_allclose(area.sum(axis=0), 0, atol=1e-14)
    # Wall vectors point inward to the body. A constant pressure cannot give net thrust.
    assert np.sum(area*centers) < 0
    assert mesh['distance'].min() > 0
    assert set(mesh['neighbor'][mesh['neighbor'] < 0]) == set(PATCH.values())
    with pytest.raises(FileExistsError):
        write_grid(path, body_grid(24, 8, 18))


@pytest.mark.parametrize('args', [(11, 8, 18), (24, 5, 18), (24, 8, 1),
                                  (24, 8, 18, -1.), (24, 8, 18, .5), (24, 8, 18, np.nan)])
def test_bad_controls(args):
    with pytest.raises(ValueError):
        body_grid(*args)


def test_reject_open_and_mislabeled_mesh():
    pts, ids, off, a, b = body_grid(12, 6, 6)
    ids[:off[1]] = ids[:off[1]][::-1]
    with pytest.raises(ValueError, match='open'):
        metrics(pts, ids, off, a, b)
    b[b == PATCH['outlet']] = PATCH['inlet']
    with pytest.raises(ValueError, match='labels'):
        metrics(pts, ids, off, a, b)


def test_monitor_rejects_drift_and_cancellation():
    data = np.zeros(200, dtype=[(n, float) for n in
                    'step Cd Cp_drag Cv_drag U p k omega local global'.split()])
    data['step'] = np.arange(1, 201)
    data['Cp_drag'], data['Cv_drag'], data['Cd'] = .01, .08, .09
    assert convergence(data)['numerically_converged']
    data['Cp_drag'][100:] += .001
    data['Cv_drag'][100:] -= .001
    assert not convergence(data)['numerically_converged']
    data['step'][-1] -= 1
    with pytest.raises(ValueError, match='missing'):
        convergence(data)
    with pytest.raises(ValueError, match='200'):
        convergence(data[:-1])


@pytest.fixture(scope='module')
def run(tmp_path_factory):
    if not shutil.which('g++'):
        pytest.skip('requires g++ with OpenMP')
    root = tmp_path_factory.mktemp('standalone')
    env = dict(os.environ, TMPDIR=str(root), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    command = [sys.executable, str(ROOT/'scripts/run_standalone_suboff.py')]
    subprocess.run([*command, '--output', root/'test', '--shape', '24', '8', '18',
                    '--steps', '300', '--threads', '1'], env=env, check=True)
    return root, env, command


def test_analytic_cold_start(run):
    root, _, _ = run
    path = root/'test'
    result = json.loads((path/'audit.json').read_text())
    assert result['step'] == 300 and result['numerically_converged']
    assert not result['physical_validation_passed'] and 'same_mesh_passed' not in result
    assert result['drag']['Cd'] == pytest.approx(.13970248, rel=1e-4)
    assert result['drag'] == pytest.approx(result['reintegrated'], abs=1e-12)
    loads = np.genfromtxt(path/'solution/wall.csv.gz', delimiter=',', names=True)
    assert len(loads) == 192
    assert loads['dCv_drag'].sum() == pytest.approx(result['drag']['Cv_drag'])
    if shutil.which('ldd'):
        libs = subprocess.check_output(['ldd', path/'steady'], text=True)
        assert not any(lib in libs for lib in ('libOpenFOAM', 'libfiniteVolume', 'libfvModels'))


def test_restart_independent_of_reference(run):
    root, env, command = run
    path = root/'test'
    subprocess.run([*command, '--resume', path, '--output', root/'resume', '--steps', '320',
                    '--threads', '1'], check=True, env=env)
    subprocess.run([path/'steady', path/'mesh.grid', root/'full', '320', str(RE)],
                   check=True, env=env)
    mesh = read_grid(path/'mesh.grid')
    step, resumed = read_state(root/'resume/solution/state.bin', mesh)
    assert step == 320 and json.loads((root/'resume/audit.json').read_text())['passed']
    _, uninterrupted = read_state(root/'full/state.bin', mesh)
    # The AMG aggregates are rebuilt after restart, so compare actual fields.
    for key in resumed:
        np.testing.assert_allclose(resumed[key], uninterrupted[key], rtol=1e-5, atol=1e-8)
    assert (path/'solution/state.bin').read_bytes()[:4] == struct.pack('<i', 300)


def test_fail_closed_on_corrupted_output(run):
    root, _, _ = run
    path = root/'test'
    case = root/'bad'
    shutil.copytree(path/'solution', case)
    grid = path/'mesh.grid'
    mesh = read_grid(grid)
    data = bytearray((case/'state.bin').read_bytes())
    # Change one wall viscosity, preserving a valid, finite positive field.
    face = int(np.flatnonzero(mesh['neighbor'] == PATCH['wall'])[12])
    offset = 4+8*(7*len(mesh['volumes'])+len(mesh['owner'])+face)
    struct.pack_into('<d', data, offset, .1)
    (case/'state.bin').write_bytes(data)
    with pytest.raises(ValueError, match='force integral'):
        audit(grid, case)
    (case/'state.bin').write_bytes(data[:-1])
    with pytest.raises(ValueError, match='invalid field'):
        audit(grid, case)


def test_missing_outlet_and_duplicate_runs_are_rejected(run):
    root, env, _ = run
    path = root/'test'
    bad = root/'bad.grid'
    data = bytearray((path/'mesh.grid').read_bytes())
    _, n, nf = struct.unpack('<8sii', data[:16])
    conn = np.frombuffer(data, dtype='<i4', offset=16+40*n+48*nf)
    conn[conn == PATCH['outlet']] = PATCH['inlet']
    bad.write_bytes(data)
    with pytest.raises(ValueError, match='invalid mesh'):
        read_grid(bad)
    for grid, dest, msg in [(bad, root/'bad-run', 'missing boundary'),
                            (path/'mesh.grid', path/'solution', 'new directory')]:
        p = subprocess.run([path/'steady', grid, dest, '2', str(RE)], env=env,
                           capture_output=True, text=True)
        assert p.returncode != 0 and msg in p.stderr


def test_constant_transport_and_manufactured_pressure(run):
    root, env, _ = run
    exe = root/'operators'
    subprocess.run(['g++', '-std=c++17', '-O2', '-fopenmp', '-I', BACKEND,
                    ROOT/'tests/standalone_operators.cpp', '-o', exe], env=env, check=True)
    result = subprocess.check_output([exe, root/'test/mesh.grid'], env=env, text=True)
    uniform_defect, first, updated = map(float, result.split())
    assert uniform_defect < 1e-13
    assert first < 1e-7 and updated < 1e-7


def test_interrupted_continuation_keeps_committed_prefix(run):
    from scripts.run_standalone_suboff import snapshot

    root, _, _ = run
    path = root/'test'
    parent, child = root/'interrupted', root/'child'
    shutil.copytree(path, parent)
    child.mkdir()
    shutil.copyfile(path/'mesh.grid', child/'mesh.grid')
    run_info = json.loads((parent/'run.json').read_text())
    run_info.pop('state_sha256')
    run_info.pop('history_sha256')
    (parent/'run.json').write_text(json.dumps(run_info))
    history = parent/'solution/history.csv'
    lines = history.read_text().splitlines(keepends=True)
    (parent/'prefix.csv').write_text(''.join(lines[:201]))
    history.write_text(''.join(lines[:1]+lines[201:])+'301,partial')
    assert snapshot(parent, child, dict(run_info, steps=400)) == lines
    (child/'mesh.grid').write_bytes(b'not the same mesh')
    with pytest.raises(ValueError, match='mismatch'):
        snapshot(parent, child, dict(run_info, steps=400))
