"""Native face/cell metrics and TFVM1 neutral finite-volume input.

The optional polyMesh importer reads only ASCII topology and coordinates.
No C, Vc, wall distances, case dictionaries or solution fields are imported.
"""
from pathlib import Path
import re
import struct
import numpy as np
from scipy.spatial import cKDTree

from .native_rans3d import _triangle_distance

PATCH = {'inlet': -1, 'outlet': -2, 'farfield': -3, 'wall': -4}


def _ascii(path):
    data = path.read_text()
    match = re.search(r'\n(\d+)\s*\n\((.*)\n\)', data, re.S)
    if not match or 'format      binary' in data:
        raise ValueError(f'invalid ASCII mesh list {path}')
    return int(match[1]), match[2]


def topology(case):
    mesh = Path(case)/'constant/polyMesh'
    count, raw = _ascii(mesh/'points')
    points = np.fromstring(raw.replace('(', ' ').replace(')', ' '), sep=' ').reshape(count, 3)
    nf, raw = _ascii(mesh/'faces')
    faces = np.fromstring(raw.replace('(', ' ').replace(')', ' '), dtype=np.int64, sep=' ')
    no, data = _ascii(mesh/'owner')
    owner = np.fromstring(data, dtype=np.int64, sep=' ')
    ni, data = _ascii(mesh/'neighbour')
    neighbor = np.empty(nf, dtype=np.int64)
    neighbor[:ni] = np.fromstring(data, dtype=np.int64, sep=' ').reshape(ni)
    npatch, data = _ascii(mesh/'boundary')
    patches = re.findall(r'\b(\w+)\s*\{([^{}]*)\}', data)
    if no != nf or len(owner) != nf or len(patches) != npatch or (neighbor[:ni] < 0).any():
        raise ValueError('inconsistent topology sizes')
    start = ni
    for label, body in patches:
        if int(re.search(r'startFace\s+(\d+)', body)[1]) != start or label not in PATCH:
            raise ValueError(f'invalid boundary {label}')
        n = int(re.search(r'nFaces\s+(\d+)', body)[1])
        neighbor[start:start+n] = PATCH[label]
        start += n
    if start != nf:
        raise ValueError('boundary does not cover every external face')
    # Packed [arity, point ids..., arity, point ids...] connectivity.
    offsets = np.empty(nf+1, dtype=np.int64)
    pos = 0
    for i in range(nf):
        offsets[i] = pos
        pos += int(faces[pos])+1
    offsets[-1] = pos
    if pos != len(faces) or (np.diff(offsets) < 4).any():
        raise ValueError('invalid polygons')
    return points, np.delete(faces, offsets[:-1]), offsets-np.arange(nf+1), owner, neighbor


def dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def metrics(points, ids, offsets, owner, neighbor):
    """Projected triangle-fan centroids and signed face-pyramid moments."""
    nf = len(owner)
    if (len(neighbor) != nf or len(offsets) != nf+1 or offsets[0] != 0
            or offsets[-1] != len(ids) or (np.diff(offsets) < 3).any()
            or owner.min() < 0 or ids.min() < 0 or ids.max() >= len(points)
            or not np.isfinite(points).all() or np.any(owner == neighbor)
            or set(neighbor[neighbor < 0]) != set(PATCH.values())):
        raise ValueError('invalid SUBOFF cell, vertex or boundary labels')
    nc = max(owner.max(), neighbor.max())+1
    centers = np.empty((nf, 3))
    area = np.empty_like(centers)
    for i in range(0, nf, 50000):
        j = min(i+50000, nf)
        cuts = offsets[i:j+1]-offsets[i]
        sizes = np.diff(cuts)
        a = points[ids[offsets[i]:offsets[j]]]
        b = np.roll(a, -1, axis=0)
        b[cuts[1:]-1] = a[cuts[:-1]]
        avg = np.add.reduceat(a, cuts[:-1], axis=0)/sizes[:, None]
        mid = np.repeat(avg, sizes, axis=0)
        wedges = np.cross(a-mid, b-mid)
        total = np.add.reduceat(wedges, cuts[:-1], axis=0)
        weights = dot(wedges, np.repeat(total, sizes, axis=0))
        if (dot(total, total) <= 0).any():
            raise ValueError('zero face area')
        centers[i:j] = np.add.reduceat((mid+a+b)*weights[:, None], cuts[:-1], axis=0) / (
            3*dot(total, total)[:, None])
        area[i:j] = .5*total
    internal = neighbor >= 0
    cells = np.zeros((nc, 3))
    counts = np.zeros(nc)
    closure = np.zeros_like(cells)
    areas = np.zeros(nc)
    sides = [(owner, slice(None), 1), (neighbor[internal], internal, -1)]
    for idx, f, sign in sides:
        np.add.at(cells, idx, centers[f])
        np.add.at(counts, idx, 1)
        np.add.at(closure, idx, sign*area[f])
        np.add.at(areas, idx, np.linalg.norm(area[f], axis=1))
    if counts.min() < 4 or np.max(np.linalg.norm(closure, axis=1)/areas) > 1e-10:
        raise ValueError('open or degenerate control volume')
    cells /= counts[:, None]
    moment, volumes = np.zeros_like(cells), np.zeros(nc)
    for idx, f, sign in sides:
        d = centers[f]-cells[idx]
        w = sign*dot(area[f], d)/3
        np.add.at(volumes, idx, w)
        np.add.at(moment, idx, .75*d*w[:, None])
    if not np.isfinite(volumes).all() or volumes.min() <= 0:
        raise ValueError('nonpositive cell volume')
    cells += moment/volumes[:, None]
    d = centers-cells[owner]
    d[internal] = cells[neighbor[internal]]-cells[owner[internal]]
    if not np.isfinite(cells).all() or dot(d, area).min() <= 0:
        raise ValueError('nonpositive face projection')
    return cells, volumes, centers, area


def wall_distance(points, ids, offsets, owner, neighbor, cells, centers):
    """Nearest wall-face centre, corrected by polygon distance for two layers."""
    wall = np.flatnonzero(neighbor == PATCH['wall'])
    distances, _ = cKDTree(centers[wall]).query(cells)
    wall_id = np.full(len(cells), -1)
    distances[owner[wall]] = np.inf

    def correct(cell, face):
        best = np.full(len(cell), np.inf)
        for k in range(np.max(np.diff(offsets)[face])):
            active = k < offsets[face+1]-offsets[face]
            f = face[active]
            a = points[ids[offsets[f]+k]]
            b = points[ids[np.where(offsets[f]+k+1 == offsets[f+1], offsets[f], offsets[f]+k+1)]]
            tri = np.stack([centers[f], a, b], axis=1)
            best[active] = np.minimum(best[active], _triangle_distance(cells[cell[active]], tri))
        np.minimum.at(distances, cell, best)
        take = best == distances[cell]
        wall_id[cell[take]] = face[take]

    correct(owner[wall], wall)
    interior = neighbor >= 0
    left, right = owner[interior], neighbor[interior]
    next_cells, faces = [], []
    for a, b in [(left, right), (right, left)]:
        mask = wall_id[a] >= 0
        next_cells.append(b[mask])
        faces.append(wall_id[a[mask]])
    if any(map(len, next_cells)):
        correct(np.concatenate(next_cells), np.concatenate(faces))
    if not np.isfinite(distances).all() or distances.min() <= 0:
        raise ValueError('invalid wall distances')
    return distances


def write_grid(path, raw):
    points, ids, offsets, owner, neighbor = raw
    cells, volumes, centers, area = metrics(*raw)
    distance = wall_distance(*raw, cells, centers)
    with Path(path).open('xb') as out:
        out.write(struct.pack('<8sii', b'TFVM1', len(cells), len(owner)))
        for values in (cells, volumes, distance, centers, area):
            np.asarray(values, dtype='<f8').tofile(out)
        np.column_stack((owner, neighbor)).astype('<i4').tofile(out)
    return dict(cells=len(cells), faces=len(owner), wall_faces=int((neighbor == -4).sum()),
                min_volume=float(volumes.min()), min_distance=float(distance.min()))


def body_grid(axial=96, sectors=16, layers=42, first=.00018, outer=3.):
    """Full 360 degree O-grid from the analytic meridian; no external mesher.

    The exact axis is collapsed to a single vertex at each pole of each shell.
    Adjacent circumferential cells share their meridian face including the seam.
    """
    from .suboff_geometry import radius

    if (axial < 12 or sectors < 6 or layers < 3 or not 0 < first*layers < outer
            or not np.isfinite([first, outer]).all()):
        raise ValueError('invalid body grid controls')
    theta = np.linspace(0., np.pi, axial+1)
    x = (1-np.cos(theta))/2
    r = radius(x)
    r[[0, -1]] = 0.
    dx, dr = np.diff(x), np.diff(r)
    length = np.hypot(dx, dr)
    normal = np.stack((-dr/length, dx/length), axis=1)
    normals = np.vstack([[-1, 0], normal[:-1]+normal[1:], [1, 0]])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    far = np.column_stack([-np.cos(theta), np.sin(theta)])
    lo, hi = 1., 2.
    while first*sum(hi**np.arange(layers)) < outer:
        hi *= 2
    for _ in range(60):
        rate = .5*(lo+hi)
        if first*sum(rate**np.arange(layers)) < outer:
            lo = rate
        else:
            hi = rate
    offsets = np.r_[0., np.cumsum(first*rate**np.arange(layers))]
    circles = 2*np.pi*np.arange(sectors)/sectors
    points, shells = [], []
    for d in offsets:
        # Integrate a smooth rotation from wall-normal lines to far-field rays.
        h = -.012*np.expm1(-d/.012)
        meridian = np.column_stack([x, r])+h*normals+(d-h)*far
        shell = []
        for i, (xx, rr) in enumerate(meridian):
            if i in (0, axial):
                shell.append([len(points)]*sectors)
                points.append((xx, 0., 0.))
            else:
                shell.append(list(range(len(points), len(points)+sectors)))
                points.extend(zip(np.full(sectors, xx), rr*np.cos(circles), rr*np.sin(circles)))
        shells.append(shell)
    indices, offsets, owners, neighbors = [], [0], [], []

    def add(a, b, nodes):
        polygon = tuple(dict.fromkeys(nodes))
        indices.extend(polygon)
        offsets.append(len(indices))
        owners.append(a)
        neighbors.append(b)

    def ring(row, i, j, q):
        return [row[i][j], row[i][q], row[i+1][q], row[i+1][j]]

    stride = axial*sectors
    for z in range(layers):
        inside, outside = shells[z:z+2]
        for i in range(axial):
            for j in range(sectors):
                q = (j+1) % sectors
                a = z*stride+i*sectors+j
                if z == 0:
                    add(a, PATCH['wall'], ring(inside, i, j, q)[::-1])
                b = a+stride if z+1 < layers else (
                    PATCH['inlet'] if i < axial//3 else
                    PATCH['outlet'] if i >= axial-axial//3 else PATCH['farfield'])
                add(a, b, ring(outside, i, j, q))
                if i+1 < axial:
                    add(a, a+sectors, [inside[i+1][j], outside[i+1][j],
                                       outside[i+1][q], inside[i+1][q]])
                add(a, a-j+q, [inside[i][q], inside[i+1][q], outside[i+1][q], outside[i][q]])
    return tuple(map(np.asarray, (points, indices, offsets, owners, neighbors)))
