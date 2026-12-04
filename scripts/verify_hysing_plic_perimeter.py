"""Compare PLIC perimeter on rasterized Case 1 terminal outlines with the published polygon lengths."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import SOURCE, records
from scripts.verify_hysing_reference_grid import cell_fractions
from tensorfvm.vof_plic import gas_interface_perimeter, reconstruct
from tensorfvm.vof_verification.geometry import ellipse_alpha


def score(alpha, h, expected):
    plane = reconstruct(alpha, method="elvira", plane_tolerance=0.)
    facets, seams = map(float, gas_interface_perimeter(alpha, *plane, h, h))
    return dict(reference_m=expected, facets_m=facets, seams_m=seams,
                facet_error_m=facets-expected, polygon_union_error_m=facets+seams-expected)


def crossed_cells(points, nx, ny, h):
    """Mark interiors crossed by a polygon edge, splitting at all grid lines."""
    mask = np.zeros((ny, nx), dtype=bool)
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        delta = b-a
        cuts = [0., 1.]
        for axis, count in ((0, nx), (1, ny)):
            if delta[axis] != 0.:
                crossings = (np.arange(1, count)*h-a[axis])/delta[axis]
                cuts.extend(crossings[(0. < crossings) & (crossings < 1.)])
        t = np.unique(cuts)
        mid = a + (.5*(t[1:]+t[:-1]))[:, None]*delta
        indices = np.floor(mid/h).astype(int)
        mask[indices[:, 1], indices[:, 0]] = True
    return torch.from_numpy(mask)


def measure(root):
    refs = list(records(root, 1))
    rows = []
    for n in (8, 16, 24, 32, 48):
        h = .5/n
        circle = ellipse_alpha(2*n, 2*n, 1., 1., (.487, .493), (.25, .25), 0.)
        controls = dict(circle=score(1.-circle, h, .5*math.pi))
        for group, _, traces, _ in refs:
            if len(traces) != 1:
                raise ValueError("expected one unbroken Case 1 outline")
            points = np.asarray(traces[0])
            expected = float(np.linalg.norm(points-np.roll(points, 1, axis=0), axis=1).sum())
            gas = cell_fractions(traces, 2*n, 4*n, h, h)
            # In a cell without a boundary crossing, polygon occupancy is
            # exactly zero or one. Slab quadrature alone can leave roundoff
            # fractions in the bulk; a vanishing sliver can have cell-wide length.
            mixed = crossed_cells(points, 2*n, 4*n, h)
            corrected = torch.where(mixed, gas, gas.round())
            controls[group] = score(1.-corrected, h, expected)
            controls[group]["raw_union_error_m"] = score(1.-gas, h, expected)["polygon_union_error_m"]
            controls[group]["maximum_bulk_fraction_change"] = float((corrected-gas).abs().max())
            if controls[group]["maximum_bulk_fraction_change"] > 1.e-12:
                raise ArithmeticError("edge crossing and area integration disagree")
        rows.append(dict(cells_per_diameter=n, controls=controls))
    return dict(source=SOURCE, files_sha256={name: hashes for name, _, _, hashes in refs}, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    result = measure(args.reference)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
