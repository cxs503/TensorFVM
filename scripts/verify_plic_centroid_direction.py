"""Measure local centroid-fit orientation on clipped straight strips."""
import json
import math

import numpy as np
import torch

from tensorfvm.vof_plic import centroid_band_normal
from verify_plic_nested_band import integrals
from verify_plic_nested_overlap import clip


def measure(angle, width, offset):
    side = 17
    theta = math.radians(angle)
    normal = np.array([-math.sin(theta), math.cos(theta)])
    centre = np.array([8.5, 8.5])
    square = np.array([[0.,0.], [1.,0.], [1.,1.], [0.,1.]])
    fraction = np.zeros((side,side))
    moments = np.zeros((side,side,2))
    for j, i in np.ndindex(fraction.shape):
        cut = (centre-[i,j]) @ normal + offset
        vs = clip(clip(list(square),normal,cut-width/2),-normal,-cut-width/2)
        fraction[j,i], moments[j,i] = integrals(vs)
    fraction = np.clip(fraction,0.,1.)
    backup = torch.zeros_like(torch.from_numpy(moments))
    backup[...,0] = 1.
    fit, valid = centroid_band_normal(torch.from_numpy(fraction), torch.from_numpy(moments), backup)
    active = (fraction[1:-1,1:-1] > 1.e-12) & (fraction[1:-1,1:-1] < 1.-1.e-12)
    selected = active & valid[1:-1,1:-1].numpy()
    direction = fit[1:-1,1:-1].numpy()[selected]
    errors = np.degrees(np.arctan2(abs(direction[:,0]*normal[1]-direction[:,1]*normal[0]), abs(direction @ normal)))
    return dict(angle_deg=angle, width_cells=width, offset_cells=offset, active=int(active.sum()),
                resolved=int(selected.sum()), maximum_angle_error_deg=float(errors.max()),
                median_angle_error_deg=float(np.median(errors)))


if __name__ == "__main__":
    print(json.dumps([measure(angle,width,offset) for width in (.125,.5,1.)
                      for angle in (0.,17.,45.,72.,90.) for offset in (.03,.31)], indent=2, allow_nan=False))
