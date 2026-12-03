"""Independent clipped-polygon controls for a parallel band on a parent cell."""
import json

import numpy as np
import torch

from tensorfvm.vof_plic import nested_band_gas_fraction, reconstruct
from verify_plic_nested_overlap import clip


def integrals(vertices):
    if len(vertices) < 3:
        return 0., np.zeros(2)
    p = np.asarray(vertices)
    q = np.roll(p, -1, axis=0)
    cross = p[:, 0]*q[:, 1] - p[:, 1]*q[:, 0]
    area = .5*cross.sum()
    return area, ((p+q)*cross[:, None]).sum(axis=0)/6 - .5*area


def controls():
    rng = np.random.default_rng(145)
    square = np.array([[0.,0.], [1.,0.], [1.,1.], [0.,1.]])
    rows = []
    for ry, rx in ((2,2), (2,3), (3,4)):
        fine = torch.from_numpy(rng.random((4*ry, 5*rx)))
        fn, fc = (a.numpy() for a in reconstruct(fine, plane_tolerance=0.))
        fractions = np.empty((4, 5))
        directions = np.empty((4, 5, 2))
        moments = np.empty_like(fractions)
        expected = np.zeros_like(fractions)
        for y, x in np.ndindex(fractions.shape):
            angle = rng.uniform(-np.pi, np.pi)
            n = np.array([np.cos(angle), np.sin(angle)])
            span = square @ n
            lower, upper = np.quantile(span, sorted(rng.uniform(0.,1.,2)))
            poly = clip(clip(list(square), n, lower), -n, -upper)
            gas, moment = integrals(poly)
            fractions[y,x], directions[y,x], moments[y,x] = gas, n, moment @ n
            for j, i in np.ndindex(ry, rx):
                child = (ry*y+j, rx*x+i)
                fine_gas = clip(list(square), fn[child], fc[child])
                parent_vertices = [(p+[i,j])/[rx,ry] for p in fine_gas]
                common = clip(clip(parent_vertices,n,lower),-n,-upper)
                expected[y,x] += integrals(common)[0]
        actual = nested_band_gas_fraction(torch.from_numpy(fractions), torch.from_numpy(directions),
                                          torch.from_numpy(moments), fine).numpy()
        rows.append(dict(refinement_y=ry, refinement_x=rx, parents=fractions.size,
                         max_parent_area_error=float(abs(actual-expected).max())))
    return rows


if __name__ == "__main__":
    print(json.dumps(controls(), indent=2, allow_nan=False))
