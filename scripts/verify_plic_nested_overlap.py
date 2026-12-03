"""Check native-grid PLIC intersection against explicit polygon clipping."""
import json

import numpy as np
import torch

from tensorfvm.vof_plic import nested_common_gas_fraction, reconstruct


def clip(vertices, normal, offset):
    """Clip a convex polygon to the gas half-plane by walking its edges."""
    output = []
    for p, q in zip(vertices, vertices[1:]+vertices[:1]):
        a, b = p @ normal-offset, q @ normal-offset
        if a >= 0:
            output.append(p)
        if (a >= 0) != (b >= 0):
            output.append(p + a/(a-b)*(q-p))
    return output


def polygon_reference(coarse, fine):
    ny, nx = coarse.shape
    ry, rx = fine.shape[0]//ny, fine.shape[1]//nx
    cn, co = (a.numpy() for a in reconstruct(coarse, plane_tolerance=0.))
    fn, fo = (a.numpy() for a in reconstruct(fine, plane_tolerance=0.))
    square = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    scale = np.array([rx, ry])
    result = np.zeros((ny, nx))
    for j, i in np.ndindex(fine.shape):
        y, x = j//ry, i//rx
        if fine[j,i] == 1 or coarse[y,x] == 1:
            continue
        poly = list(square)
        if fine[j,i] != 0:
            poly = clip(poly, fn[j,i], fo[j,i])
        origin = np.array([i%rx, j%ry])
        poly = [(origin+v)/scale for v in poly]
        if coarse[y,x] != 0:
            poly = clip(poly, cn[y,x], co[y,x])
        if len(poly) > 2:
            px, py = np.array(poly).T
            result[y,x] += .5*abs(px @ np.roll(py,-1) - py @ np.roll(px,-1))
    return result


def controls():
    records = []
    rng = torch.Generator().manual_seed(1561)
    for ry, rx in ((1,1), (2,2), (3,2), (2,4)):
        coarse, fine = [torch.rand(size, generator=rng, dtype=torch.float64)
                        for size in ((7,9), (7*ry,9*rx))]
        for a in (coarse, fine):
            a[a < .15] = 0.
            a[a > .85] = 1.
        reference = polygon_reference(coarse, fine)
        observed = nested_common_gas_fraction(coarse, fine).numpy()
        records.append(dict(refinement_y=ry, refinement_x=rx, coarse_cells=coarse.numel(),
                            reference_sum=float(reference.sum()), measured_sum=float(observed.sum()),
                            maximum_cell_error=float(np.max(abs(observed-reference)))))
    return records


if __name__ == "__main__":
    print(json.dumps(controls(), indent=2, allow_nan=False))
