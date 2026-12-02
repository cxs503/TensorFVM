"""Compare reconstructed line cuts directly to an independently integrated circular disk."""
import argparse
import json
import math

import numpy as np
import torch

from tensorfvm.vof_plic import cut_area, reconstruct
from tensorfvm.vof_verification.geometry import circle_alpha


def measure(n, radius, centre, method, quadrature=96):
    alpha = circle_alpha(n, n, centre=centre, radius=radius)
    normal, cut = reconstruct(alpha, method=method)
    mixed = (alpha > 1.e-12) & (alpha < 1.-1.e-12)
    row, col = torch.where(mixed)
    nx, ny = normal[mixed].numpy().T
    c = cut[mixed].numpy()
    stencil_squared = []
    for j in range(-1, 2):
        for i in range(-1, 2):
            target = alpha[row+j, col+i]
            predicted = cut_area(nx, ny, c-i*nx-j*ny)
            stencil_squared.append((predicted-target).square())
    stencil_rms = float(torch.stack(stencil_squared).mean().sqrt())
    nodes, weights = np.polynomial.legendre.leggauss(quadrature)
    x = .5*(1.+nodes)
    chord = np.sqrt(np.maximum((n*radius)**2-(col.numpy()[:, None]+x-n*centre[0])**2, 0.))
    cy = n*centre[1]-row.numpy()[:, None]
    lo, hi = np.clip(cy-chord, 0., 1.), np.clip(cy+chord, 0., 1.)
    # An x outside the disk has zero chord length regardless of cy.
    bound = (c[:, None]-nx[:, None]*x)/np.where(ny[:, None]!=0., ny[:, None], 1.)
    line_hi = np.where(ny[:, None] > 0., np.clip(bound, 0., 1.), 1.)
    line_lo = np.where(ny[:, None] < 0., np.clip(bound, 0., 1.), 0.)
    line_hi = np.where((ny[:, None]==0.) & (nx[:, None]*x>c[:, None]), 0., line_hi)
    common = np.maximum(0., np.minimum(hi,line_hi)-np.maximum(lo,line_lo))
    area_error = .5*((hi-lo+line_hi-line_lo-2.*common) @ weights)
    total = float(area_error.sum())/n**2
    return dict(cells=n, radius_m=radius, centre_m=centre, mixed_cells=int(mixed.sum()), method=method,
                quadrature=quadrature, stencil_rms_fraction=stencil_rms, symmetric_difference_m2=total,
                symmetric_difference_over_disk=total/(math.pi*radius**2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, nargs="+", default=(32,64,128))
    parser.add_argument("--quadrature", type=int, default=96)
    args = parser.parse_args()
    print(json.dumps([measure(n, radius, (.487,.513), method, args.quadrature)
                      for n in args.cells for radius in (.25,.018233486171018613)
                      for method in ("youngs","elvira","lvira")], indent=2, allow_nan=False))
