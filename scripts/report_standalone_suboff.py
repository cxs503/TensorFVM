#!/usr/bin/env python3
"""Plot native, unsmoothed face data; re-integrate the saved fields first."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))


def plot(grid, case, raw, output, reference=None):
    from tensorfvm.standalone_audit import audit, read_grid, read_state, wall_loads
    from tensorfvm.standalone_mesh import PATCH

    result = audit(grid, case, reference)
    if not result['numerically_converged'] or not result.get('same_mesh_passed', True):
        raise ValueError('not accepted: inspect convergence and same-mesh audit')
    mesh = read_grid(grid)
    _, state = read_state(case/'state.bin', mesh)
    loads = wall_loads(mesh, state)
    points, indices, offsets, owner, neighbor = raw
    wall = loads['face']
    if (not np.array_equal(mesh['owner'], owner) or not np.array_equal(mesh['neighbor'], neighbor)
            or not np.array_equal(wall, np.flatnonzero(neighbor == PATCH['wall']))):
        raise ValueError('incorrect display topology')
    from matplotlib import pyplot as plt
    from matplotlib.collections import PolyCollection

    # Orthographic view from +y. At the visible side wall normals point inward.
    select = mesh['area'][wall, 1] < -1e-9*np.linalg.norm(mesh['area'][wall], axis=1)
    polys = [points[indices[offsets[i]:offsets[i+1]]][:, [0, 2]] for i in wall[select]]
    panels = [('Wall pressure coefficient   $C_p$', loads['Cp'], 'coolwarm'),
              ('Axial viscous traction / dynamic pressure', loads['Cvisc_x'], 'viridis'),
              ('Wall coordinate   $y^+$', loads['yPlus'], 'plasma')]
    if reference:
        from tensorfvm.openfoam_polymesh import read_openfoam_internal_field
        ref = read_openfoam_internal_field(reference/str(result['step'])/'p', components=1)
        delta = loads['Cp']-2*ref[owner[wall]]
        panels.append(('Wall pressure difference   $C_p$ (native minus archive)', delta, 'RdBu_r'))
    fig, axes = plt.subplots(len(panels), 1, figsize=(13, 2.6*len(panels)), layout='constrained')
    for ax, (name, values, cmap) in zip(axes, panels):
        surface = PolyCollection(polys, array=values[select], cmap=cmap, edgecolors='none',
                                 antialiased=False)
        if cmap == 'RdBu_r':
            bound = max(np.max(abs(values)), 1e-12)
            surface.set_clim(-bound, bound)
        else:
            surface.set_clim(values.min(), values.max())
        ax.add_collection(surface)
        ax.set(xlim=(-.006, 1.006), ylim=(-.068, .068), ylabel='z/L', xlabel='x/L')
        ax.set_aspect('equal')
        ax.set_title(name, loc='left', fontsize=11)
        fig.colorbar(surface, ax=ax, shrink=.75, aspect=14)
    fig.suptitle(f"TensorFVM  |  AFF-1    {result['cells']:,} cells    "
                 f"step {result['step']}    Cd = {result['drag']['Cd']:.7f}    "
                 "face values, no smoothing")
    fig.savefig(output/'wall.png', dpi=165)
    plt.close(fig)

    h = np.genfromtxt(case/'history.csv', names=True, delimiter=',')
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), layout='constrained')
    for name, title, ax in zip(('Cd', 'Cp_drag', 'Cv_drag'),
                               ('Total drag', 'Pressure drag', 'Viscous drag'),
                               axes.flat):
        line = h[name][-200:]
        ax.plot(h['step'][-200:], line, color='#19608d')
        if reference:
            ax.axhline(result['reference_drag'][name], color='#a94e22', ls='--',
                       label='Archive endpoint')
            ax.legend()
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)
        ax.set(title=title, xlabel='Iteration (final 200)')
        ax.grid(alpha=.25)
    ax = axes[1, 1]
    for key in ['U', 'p', 'k', 'omega']:
        ax.semilogy(h['step'], h[key], label=key)
    ax.legend(ncol=2)
    ax.set(title='Normalized equation residuals', xlabel='Iteration')
    ax.grid(alpha=.25)
    fig.savefig(output/'history.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='run_standalone_suboff output')
    parser.add_argument('--reference', type=Path, help='optional matching archived case')
    args = parser.parse_args()
    root = args.run
    os.environ.update(MPLBACKEND='Agg', MPLCONFIGDIR=str(root/'mpl'), TMPDIR=str(root))
    from tensorfvm.standalone_mesh import body_grid, topology, write_grid
    from run_standalone_suboff import digest
    from tempfile import TemporaryDirectory

    info = json.loads((root/'run.json').read_text())
    desc = info['mesh']
    if desc['source'] == 'analytic':
        raw = body_grid(*desc['shape'], first=desc['first'], outer=desc['outer'])
    elif desc['source'] == 'TFVM1':
        parser.error('TFVM1 stores metrics, not face vertices; plot the original analytic run instead')
    else:
        raw = topology(args.reference or desc['path'])
    with TemporaryDirectory(dir=root) as temp:
        check = Path(temp)/'plot.grid'
        write_grid(check, raw)
        if digest(check) != info['grid_sha256'] or digest(root/'mesh.grid') != info['grid_sha256']:
            raise ValueError('display geometry differs from solver geometry')
    plot(root/'mesh.grid', root/'solution', raw, root, args.reference)


if __name__ == '__main__':
    main()
