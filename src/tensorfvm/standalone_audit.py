"""Audit native TFVM1 fields, without starting an external CFD process."""
from pathlib import Path
import hashlib
import struct

import numpy as np

from .standalone_mesh import PATCH, dot

AREA = .010681729202398342
RE = 13218056.809580836


def read_grid(grid):
    with Path(grid).open('rb') as f:
        magic, n, nf = struct.unpack('<8sii', f.read(16))
        if magic != b'TFVM1' + bytes(3) or n <= 0 or nf <= 0:
            raise ValueError('bad grid header')
        d = {}
        for key, size, width in [('cells', n, 3), ('volumes', n, 1), ('distance', n, 1),
                                 ('centers', nf, 3), ('area', nf, 3)]:
            x = np.fromfile(f, '<f8', size*width).reshape(size, width)
            if not np.isfinite(x).all():
                raise ValueError(f'non-finite mesh array {key}')
            d[key] = x[:, 0] if width == 1 else x
        d['owner'], d['neighbor'] = np.fromfile(f, '<i4', nf*2).reshape(nf, 2).T
        if (f.read(1) or np.any(d['volumes'] <= 0) or np.any(d['distance'] <= 0)
                or d['owner'].min() < 0 or d['owner'].max() >= n
                or d['neighbor'].max() >= n or np.any(d['owner'] == d['neighbor'])
                or set(d['neighbor'][d['neighbor'] < 0]) != set(PATCH.values())):
            raise ValueError('invalid mesh')
        return d


def read_state(path, mesh):
    n, nf = len(mesh['volumes']), len(mesh['owner'])
    with Path(path).open('rb') as f:
        step, = struct.unpack('<i', f.read(4))
        d = {}
        for key, size in [('U', 3*n), ('p', n), ('k', n), ('omega', n), ('nut', n),
                          ('phi', nf), ('nutw', nf), ('yPlus', nf)]:
            x = np.fromfile(f, '<f8', size)
            if x.size != size or not np.isfinite(x).all():
                raise ValueError(f'invalid field: {key}')
            d[key] = x.reshape(n, 3) if key == 'U' else x
        if f.read(1) or np.any(d['k'] <= 0) or np.any(d['omega'] <= 0) or any(
                np.any(d[key] < 0) for key in ('nut', 'nutw', 'yPlus')):
            raise ValueError('invalid state or trailing data')
        return step, d


def convergence(data):
    if len(data) < 200:
        raise ValueError('need at least 200 consecutive sweeps')
    if (not np.array_equal(data['step'], np.arange(1, len(data)+1))
            or any(not np.isfinite(data[name]).all() for name in data.dtype.names)
            or not np.allclose(data['Cd'], data['Cp_drag']+data['Cv_drag'], rtol=1e-10, atol=1e-12)):
        raise ValueError('missing sweep, nonfinite sample or inconsistent forces')
    window = {}
    for name in ['Cd', 'Cp_drag', 'Cv_drag']:
        x = data[name][-200:]
        scale = max(abs(x.mean()), 1e-15)
        window[name] = dict(mean=float(x.mean()), relative_range=float(np.ptp(x)/scale),
                            drift=float(abs(x[:100].mean()-x[100:].mean())/scale))
    residual = {name: float(max(abs(data[name][-20:])))
                for name in ('U', 'p', 'k', 'omega', 'local', 'global')}
    passed = (all(v['relative_range'] <= .002 and v['drift'] <= .001 for v in window.values())
              and all(residual[name] <= 1e-5 for name in ('U', 'p', 'k', 'omega'))
              and residual['local'] <= 1e-7 and residual['global'] <= 1e-9)
    return dict(numerically_converged=passed, last_20_max=residual, last_200=window)


def wall_loads(mesh, state, reynolds=RE):
    """Rebuild the limited Gauss gradient on just the wall-owner stencil.

    Traction is on the hull; its axial component includes the normal part of
    the deviatoric stress, so it is not a tangential skin friction coefficient.
    """
    owner, neighbor = mesh['owner'], mesh['neighbor']
    wall = np.flatnonzero(neighbor == PATCH['wall'])
    near, i = np.unique(owner[wall], return_inverse=True)
    index = np.full(len(mesh['volumes']), -1)
    index[near] = np.arange(len(near))
    left = np.flatnonzero(index[owner] >= 0)
    right = np.flatnonzero((neighbor >= 0) & (index[neighbor.clip(min=0)] >= 0))
    f = np.r_[left, right]
    a = np.r_[owner[left], neighbor[right]]
    b = np.r_[neighbor[left], owner[right]]
    j = index[a]
    s = mesh['area'][f].copy()
    s[len(left):] *= -1
    delta = mesh['centers'][f]-mesh['cells'][a]
    u = state['U']
    other = np.empty_like(s)
    other[:] = (1., 0., 0.)
    other[b == PATCH['wall']] = 0.
    out = (b == PATCH['outlet']) & (state['phi'][f] >= 0)
    other[out] = u[a[out]]
    inside = b >= 0
    other[inside] = u[b[inside]]
    value = other.copy()
    l = abs(dot(delta[inside], s[inside]))
    r = abs(dot(mesh['cells'][b[inside]]-mesh['centers'][f[inside]], s[inside]))
    value[inside] = (r[:, None]*u[a[inside]]+l[:, None]*other[inside])/(l+r)[:, None]
    grad = np.zeros((len(near), 3, 3))
    np.add.at(grad, j, value[:, :, None]*s[:, None, :])
    grad /= mesh['volumes'][near, None, None]
    lo, hi = u[near].copy(), u[near].copy()
    np.minimum.at(lo, j, other)
    np.maximum.at(hi, j, other)
    change = np.einsum('ijk,ik->ij', grad[j], delta)
    bound = np.where(change > 0, hi[j], lo[j])-u[a]
    limit = np.ones_like(lo)
    ratio = np.divide(bound, change, out=np.ones_like(change), where=abs(change) > 1e-15)
    np.minimum.at(limit, j, ratio)
    grad = (grad*limit[:, :, None])[i]
    area = mesh['area'][wall]
    size = np.linalg.norm(area, axis=1)
    n = area/size[:, None]
    h = dot(n, mesh['centers'][wall]-mesh['cells'][owner[wall]])
    if np.any(h <= 0):
        raise ValueError('nonpositive wall projection')
    sn = -u[owner[wall]]/h[:, None]
    grad += (sn-np.einsum('ijk,ik->ij', grad, n))[:, :, None]*n[:, None, :]
    trace = np.trace(grad, axis1=1, axis2=2)
    viscous_x = -2*(1/reynolds+state['nutw'][wall])*(
        sn[:, 0]+dot(grad[:, :, 0], n)-2/3*trace*n[:, 0])
    cp = 2*state['p'][owner[wall]]
    return dict(face=wall, Cp=cp, Cvisc_x=viscous_x, yPlus=state['yPlus'][wall],
                dCp_drag=cp*area[:, 0]/AREA, dCv_drag=viscous_x*size/AREA)


def audit(grid, case, reference=None, reynolds=RE, *, export_wall=False):
    grid, case = Path(grid), Path(case)
    mesh = read_grid(grid)
    step, state = read_state(case/'state.bin', mesh)
    data = np.atleast_1d(np.genfromtxt(case/'history.csv', delimiter=',', names=True))
    if len(data) != step:
        raise ValueError('checkpoint and history endpoints differ')
    report = convergence(data)
    owner, neighbor, volumes = mesh['owner'], mesh['neighbor'], mesh['volumes']
    wall, internal = neighbor == PATCH['wall'], neighbor >= 0
    loads = wall_loads(mesh, state, reynolds)
    pressure = float(loads['dCp_drag'].sum())
    viscous = float(loads['dCv_drag'].sum())
    flux = state['phi']
    balance = np.bincount(owner, flux, minlength=len(volumes))
    balance -= np.bincount(neighbor[internal], flux[internal], minlength=len(volumes))
    local = float(abs(balance).sum()/volumes.sum())
    if (np.any(flux[wall] != 0.) or abs(local-data['local'][-1]) > 1e-12
            or abs(balance.sum()/volumes.sum()-data['global'][-1]) > 1e-12
            or not np.isfinite(pressure+viscous)
            or abs(pressure-data['Cp_drag'][-1]) > 1e-9
            or abs(viscous-data['Cv_drag'][-1]) > 1e-9):
        raise ValueError('wall flux, continuity or force integral mismatch')
    drag = {key: float(data[key][-1]) for key in ('Cd', 'Cp_drag', 'Cv_drag')}
    yp = state['yPlus'][wall]
    if yp.min() <= 0 or not np.allclose([yp.min(), yp.max()],
                                         [data['yMin'][-1], data['yMax'][-1]], rtol=1e-10):
        raise ValueError('invalid wall yPlus')
    if export_wall:
        np.savetxt(case/'wall.csv.gz', np.column_stack([mesh['centers'][wall], *loads.values()]),
                   delimiter=',', header='x,y,z,'+','.join(loads), comments='')
    report.update(step=step, cells=len(volumes), wall_faces=int(wall.sum()),
                  grid_sha256=hashlib.sha256(grid.read_bytes()).hexdigest(),
                  reintegrated=dict(Cp_drag=pressure, Cv_drag=viscous, Cd=pressure+viscous),
                  Re_L=reynolds, drag=drag, volume_weighted_continuity=local,
                  max_abs_divergence=float(np.max(abs(balance)/volumes)),
                  yPlus_range=[float(yp.min()), float(yp.max())], physical_validation_passed=False)
    if reference is not None:
        report.update(compare(grid, mesh, state, loads['Cp'], drag, Path(reference), step, reynolds))
        report['same_mesh_passed'] &= report['numerically_converged']
    return report


def compare(grid, mesh, state, cp, drag, reference, step, reynolds):
    from tempfile import TemporaryDirectory

    from .foundation_suboff import _drag, _metadata, _yplus, difference, settings
    from .openfoam_polymesh import read_openfoam_internal_field
    from .standalone_mesh import topology, write_grid

    end, area = settings(reference)
    if end != step or not np.isclose(area, AREA, rtol=1e-12, atol=0) or reynolds != RE:
        raise ValueError('reference step, area or Re mismatch')
    # Offline comparisons are restricted to the versioned benchmark, never
    # silently accept different turbulence, boundary or discretization inputs.
    pinned = (Path(__file__).resolve().parents[2]/'docs/verification-openfoam-suboff'
              /'grid-study/original-382k/evidence/case-input')
    for name in ('system/fvSchemes', 'system/fvSolution', 'constant/physicalProperties',
                 'constant/momentumTransport', '0/U', '0/p', '0/k', '0/omega', '0/nut'):
        if (reference/name).read_bytes() != (pinned/name).read_bytes():
            raise ValueError(f'reference differs from pinned SUBOFF inputs: {name}')
    baseline = _metadata(reference, False, end)
    with TemporaryDirectory(dir=grid.parent) as tmp:
        check = Path(tmp)/'reference.grid'
        write_grid(check, topology(reference))
        if hashlib.sha256(check.read_bytes()).digest() != hashlib.sha256(grid.read_bytes()).digest():
            raise ValueError('mesh differs from reference topology or metrics')
    base = reference/str(step)
    internal = mesh['neighbor'] >= 0
    wall = mesh['neighbor'] == PATCH['wall']
    fields = {}
    for key in ('U', 'p', 'k', 'omega', 'nut', 'phi'):
        ref = read_openfoam_internal_field(base/key, components=3 if key == 'U' else 1)
        fields[key] = difference(ref, state[key][internal] if key == 'phi' else state[key])
        if key == 'p':
            fields['wall_Cp'] = difference(2*ref[mesh['owner'][wall]], cp)
    fields['yPlus'] = difference(_yplus(base/'yPlus', int(wall.sum())), state['yPlus'][wall])
    result = _drag(reference, area)
    reference_drag = dict(Cd=result['cd'], Cp_drag=result['pressure'], Cv_drag=result['viscous'])
    errors = {name: difference(value, drag[name])['relative_l2_percent']
              for name, value in reference_drag.items()}
    passed = (baseline['numerically_converged'] and max(errors.values()) < 3
              and all(v['relative_l2_percent'] < 3 for v in fields.values()))
    return dict(reference_build=baseline['build'], reference_drag=reference_drag,
                drag_error_percent=errors, fields=fields,
                reference_converged=baseline['numerically_converged'], same_mesh_passed=passed)
