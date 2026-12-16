"""Device selection, independent arithmetic checks and cold-start SUBOFF."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from tensorfvm import torch_device
from tensorfvm.runtime import DistributedRuntime
from tensorfvm.standalone_audit import read_grid
from tensorfvm.standalone_mesh import body_grid, write_grid
from tensorfvm.torch_comparison import compare_runs
from tensorfvm.torch_suboff import Flow, Grid, Pressure, _stencil, take

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('name', ['meta', 'privateuseone', 'cpu:1', 'cuda:-1', 'cuda:256',
                                  'npu:1:2', 'abc.npu', 'not_an_accelerator'])
def test_never_silently_use_cpu(name):
    with pytest.raises(ValueError):
        torch_device.resolve_device(name)


@pytest.mark.parametrize('kind,extension', torch_device.EXTENSIONS.items())
def test_only_load_requested_extension(monkeypatch, kind, extension):
    requested = []

    def missing(name):
        requested.append(name)
        raise ImportError('missing plugin')

    monkeypatch.setattr(torch, kind, None, raising=False)
    monkeypatch.setattr(torch_device, 'import_module', missing)
    assert torch_device.resolve_device('cpu') == torch.device('cpu')
    assert requested == []
    with pytest.raises(ValueError, match=extension):
        torch_device.resolve_device(kind+':0')
    assert requested == [extension]


def test_bad_precision_and_silent_downcast(monkeypatch):
    with pytest.raises(ValueError, match='float32 or float64'):
        torch_device.resolve_device('cpu', dtype=torch.float16)
    ones = torch.ones
    monkeypatch.setattr(torch, 'ones', lambda size, **kw: ones(size, dtype=torch.float32))
    with pytest.raises(ValueError, match='precision'):
        torch_device.resolve_device('cpu')


def test_local_runtime_needs_no_distributed_build(monkeypatch):
    monkeypatch.setattr(torch.distributed, 'is_available', lambda: False)
    monkeypatch.setenv('WORLD_SIZE', '1')
    assert not DistributedRuntime.initialize_from_environment('cpu').distributed
    monkeypatch.setenv('WORLD_SIZE', '2')
    with pytest.raises(RuntimeError, match='distributed'):
        DistributedRuntime.initialize_from_environment('cpu')


@pytest.fixture(scope='module')
def mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp('torch-grid')/'mesh.grid'
    write_grid(path, body_grid(24, 8, 18))
    return read_grid(path)


def test_disconnected_and_degenerate_mesh(mesh):
    with pytest.raises(ValueError, match='disconnected'):
        _stencil(np.repeat([0, 1], 4), np.full(8, -1), 2)
    broken = dict(mesh, area=mesh['area'].copy())
    broken['area'][0] = 0.
    with pytest.raises(ValueError, match='projection'):
        Grid(broken)


def test_pcg_iteration_failure(mesh):
    g = Grid(mesh)
    op = Pressure(g, g.coeff*(g.internal | g.outlet))
    with pytest.raises(RuntimeError, match='pressure true residual'):
        op.solve(torch.zeros_like(g.vol), g.vol, max_steps=0)


def test_pressure_kernel_opt_in(mesh, monkeypatch):
    compiled = []

    def compiler(fn, **kwargs):
        assert kwargs == dict(fullgraph=True, dynamic=False)
        compiled.append(fn)
        return fn

    monkeypatch.setattr(torch, 'compile', compiler)
    baseline = Flow(Grid(mesh)).step()
    assert not compiled
    with pytest.raises(ValueError, match='pressure kernel'):
        Grid(mesh, pressure_kernel='bad')
    g = Grid(mesh, pressure_kernel='compiled')
    assert Flow(g).step() == baseline
    assert compiled == [g.pcg_step]

    def broken(*args):
        raise RuntimeError('compiler unavailable')

    g.pcg_step = broken
    with pytest.raises(RuntimeError, match='compiler unavailable'):
        Flow(g).step()


def test_ring_shape_guard(mesh):
    with pytest.raises(ValueError, match='float64'):
        Grid(mesh, dtype=torch.float32, ring_shape=(24, 8, 18))
    with pytest.raises(ValueError, match='ring shape'):
        Grid(mesh, ring_shape=(24, 9, 18))
    with pytest.raises(ValueError, match='face ordering'):
        Grid(mesh, ring_shape=(18, 8, 24))
    bad = dict(mesh, neighbor=mesh['neighbor'].copy())
    # Breaking only a periodic seam must also be detected.
    seam = np.flatnonzero((bad['neighbor'] >= 0) & (bad['neighbor']-mesh['owner'] == -7))[0]
    bad['neighbor'][seam] += 1
    with pytest.raises(ValueError, match='face ordering'):
        Grid(bad, ring_shape=(24, 8, 18))


def test_ring_galerkin_and_full_3d_correction(mesh):
    g = Grid(mesh, ring_shape=(24, 8, 18))
    d = g.coeff*(1+.3*torch.sin(3*g.fc[:, 1]))*(g.internal | g.outlet)
    op = Pressure(g, d)
    x = torch.sin(g.c[:, 0])+.4*g.c[:, 1]-.7*g.c[:, 2]
    rhs = g.integrate(d*(take(x, g.a)-torch.where(g.outlet, 0., take(x, g.b))))
    initial = op.correction(rhs)
    remainder = rhs-op.matvec(initial)
    assert remainder.norm() > 1e-3*rhs.norm()
    assert remainder.view(-1, 8).sum(1).norm() < 1e-9*rhs.norm()
    p = torch.zeros_like(x)
    with pytest.raises(RuntimeError, match='pressure true residual'):
        op.solve(p, rhs, max_steps=0)
    for _ in range(5):
        p, _, steps = op.solve(p, rhs)
    assert (p-x).norm()/x.norm() < 1e-6
    assert Flow(g).step()[1:3] == pytest.approx((2.30676765808252, .233610616613672), rel=.001)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_device_flow_and_pressure(mesh, dtype):
    g = Grid(mesh, 'cpu', dtype)
    # Assemble face sums via a separate NumPy oracle, including cap padding.
    x = torch.sin(g.c[:, 0])+.4*g.c[:, 1]-.7*g.c[:, 2]
    d = g.coeff*(1+.3*torch.sin(3*g.fc[:, 0]))*(g.internal | g.outlet)
    flux = d*(take(x, g.a)-torch.where(g.outlet, 0., take(x, g.b)))
    internal = mesh['neighbor'] >= 0
    rhs = np.bincount(mesh['owner'], flux.numpy(), minlength=g.n)
    rhs -= np.bincount(mesh['neighbor'][internal], flux.numpy()[internal], minlength=g.n)
    op = Pressure(g, d)
    torch.testing.assert_close(op.matvec(x), g.tensor(rhs))
    p = torch.zeros_like(x)
    for _ in range(5):
        p, _, _ = op.solve(p, g.tensor(rhs))
    assert (p-x).norm()/x.norm() < (1e-6 if dtype == torch.float64 else 1e-3)
    flow = Flow(g)
    result = flow.step()
    assert result[1:3] == pytest.approx((2.30676765808252, .233610616613672), rel=.001)
    assert flow.phi[g.wall].count_nonzero() == 0
    assert flow.u.dtype == flow.p.dtype == flow.phi.dtype == dtype
    assert flow.u.device == flow.p.device == flow.phi.device == g.device


def test_device_probe_cli(tmp_path):
    device = os.environ.get('TENSORFVM_TEST_DEVICE', 'cpu')
    dtype = os.environ.get('TENSORFVM_TEST_DTYPE', 'float64')
    output = tmp_path/'probe'
    subprocess.run([sys.executable, ROOT/'scripts/probe_torch_device.py', '--device', device,
                    '--dtype', dtype, '--output', output], check=True)
    report = json.loads((output/'probe.json').read_text())
    assert report['passed'] and report['dtype'] == 'torch.'+dtype
    assert report['device'].split(':')[0] == device.split(':')[0]


def test_invalid_device_cli_fails_closed(tmp_path):
    output = tmp_path/'fail'
    result = subprocess.run([sys.executable, ROOT/'scripts/run_torch_suboff.py',
                             '--device', 'meta', '--output', output])
    assert result.returncode == 2
    report = json.loads((output/'audit.json').read_text())
    assert not report['passed'] and 'invalid compute device' in report['error']
    assert not (output/'solution').exists()


def test_reject_self_comparison_and_tampering(tmp_path):
    with pytest.raises(ValueError, match='independent'):
        compare_runs(tmp_path, tmp_path)
    (tmp_path/'run.json').write_text(json.dumps({'schema': 'tensorfvm.torch-suboff/v1',
                                                 'grid_sha256': 'bad'}))
    (tmp_path/'mesh.grid').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed grid'):
        compare_runs(tmp_path, tmp_path/'ref')
