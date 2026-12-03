"""Reassemble the centred cell integrals and compare with the original contour edges."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .verify_hysing_featflow import records
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from verify_hysing_featflow import records
    from verify_hysing_reference_grid import polygon_cell_moments


def check(directory, cpd):
    dx = .5/cpd
    nx, ny = 2*cpd, 4*cpd
    # Offset the origin so both signs contribute. Each signed triangle from
    # this origin integrates xy by the barycentric degree-two moment formula.
    origin = np.array([.473, 1.131])
    xc = (np.arange(nx)+.5)*dx - origin[0]
    yc = (np.arange(ny)[:,None]+.5)*dx - origin[1]
    errors = {}
    for name, _, rings, _ in records(directory, 2):
        expected = 0.
        for ring in rings:
            a = np.asarray(ring) - origin
            b = np.roll(a, -1, axis=0)
            area = .5*(a[:,0]*b[:,1]-a[:,1]*b[:,0])
            value = (a[:,0]+b[:,0])*(a[:,1]+b[:,1]) + a[:,0]*a[:,1] + b[:,0]*b[:,1]
            expected += np.sign(area.sum()) * (area*value).sum()/12.
        f, first, xy = (v.numpy() for v in polygon_cell_moments(rings,nx,ny,dx,dx,include_xy=True))
        actual = dx**2*np.sum(f*xc*yc + dx*(first[...,0]*yc + first[...,1]*xc) + dx**2*xy)
        errors[name] = float(actual - expected)
        if abs(actual-expected) > 5e-14:
            raise ValueError(f"mixed moment disagrees with the original {name} contour on grid {cpd}")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cpd", type=int, nargs="+", default=[16,32,64])
    args = parser.parse_args()
    print(json.dumps({n: check(args.directory,n) for n in args.cpd}, indent=2))
