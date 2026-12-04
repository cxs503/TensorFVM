"""Compare reconstructed rectangular cell cuts with an analytic diagonal half-plane."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.vof_plic import plane_constant, reconstruct, youngs_normal


def measure(dx, dy, sign, phase):
    # Reflect y when sign is negative. In local coordinates the liquid
    # occupies x+y<=s or x+(1-y)<=s, with x,y uniform on [0,1].
    jj, ii = np.mgrid[:12,:12]
    s = 11+phase-ii-(jj if sign==1 else 11-jj)
    area = np.where(s<=1, .5*np.clip(s,0,1)**2,
                    1-.5*np.clip(2-s,0,1)**2)
    alpha = torch.from_numpy(area)
    interior = (ii>0)&(ii<11)&(jj>0)&(jj<11)&(area>0)&(area<1)
    # Fraction of the physical right face occupied by liquid.
    aperture = np.clip(s[interior]-1,0,1)
    exact = np.array([1/dx,sign/dy]); exact /= np.linalg.norm(exact)
    physical = youngs_normal(alpha,dx,dy)
    planes = {'physical_gradient_as_cell_plane': (physical,plane_constant(alpha,physical))}
    for method in ('youngs','elvira','lvira'):
        planes[method]=reconstruct(alpha,dx,dy,method=method)
    results={}
    for name,(normal,cut) in planes.items():
        nx,ny=normal.numpy()[interior].T
        intercept=(cut.numpy()[interior]-nx)/ny
        liquid=np.clip(intercept,0,1)
        liquid=np.where(ny>0,liquid,1-liquid)
        gx,gy=nx/dx,ny/dy
        angle=np.arctan2(abs(gx*exact[1]-gy*exact[0]),gx*exact[0]+gy*exact[1])
        results[name]=dict(max_physical_angle_error_deg=float(np.degrees(angle).max()),
                           max_face_fraction_error=float(abs(liquid-aperture).max()))
    return dict(dx_m=dx,dy_m=dy,normal_y_sign=sign,offset_cells=phase,
                mixed_interior_cells=int(interior.sum()),errors=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    rows=[measure(dx,dy,sgn,offset) for dx,dy in ((.125,.125),(.375,.125),(.125,.375))
          for sgn in (-1,1) for offset in (.2,.65)]
    if args.check_against:
        compare(rows,json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows,indent=2,allow_nan=False))
