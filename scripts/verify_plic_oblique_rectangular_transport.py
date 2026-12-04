"""Compare one oblique split PLIC step with exact translated planar cell fractions."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.vof_plic import advect_plic


def fractions(nx, ny, dx, dy, normal, intercept):
    # Integral of 1[a*x+b*y<t] over [0,1]^2 by inclusion-exclusion.
    j,i = np.mgrid[:ny,:nx]
    a,b = normal[0]*dx,normal[1]*dy
    t = intercept - a*i - b*j - min(0.,a) - min(0.,b)
    a,b=abs(a),abs(b)
    s=np.clip(t,0,a+b)
    z=(s*s-np.maximum(s-a,0.)**2-np.maximum(s-b,0.)**2)/(2*a*b)
    return torch.from_numpy(np.where(t<=0.,0.,np.where(t>=a+b,1.,np.clip(z,0,1))))


def run():
    nx,ny=24,20
    dt=.02
    rows=[]
    for dx,dy in ((.03,.01),(.01,.03),(.02,.02)):
        for degrees in (-63.,-27.,27.,63.):
            theta=math.radians(degrees)
            normal=(math.cos(theta),math.sin(theta))
            intercept=normal[0]*dx*(nx/2+.17)+normal[1]*dy*(ny/2-.31)
            alpha=fractions(nx,ny,dx,dy,normal,intercept)
            for cx,cy in ((.37,-.23),(-.37,.23)):
                u=torch.full((ny,nx+1),cx*dx/dt,dtype=torch.float64)
                v=torch.full((ny+1,nx),cy*dy/dt,dtype=torch.float64)
                exact=fractions(nx,ny,dx,dy,normal,intercept+normal[0]*cx*dx+normal[1]*cy*dy)
                for order in ('xy','yx'):
                    methods={}
                    for method in ('youngs','elvira','lvira'):
                        moved=advect_plic(alpha,u,v,dt,dx,dy,order=order,reconstruction=method)
                        # At most two 3x3 reconstructions and their upwind donors
                        # can influence a sample within this split step.
                        delta=(moved-exact)[4:-4,4:-4]
                        methods[method]=dict(max_fraction_error=delta.abs().max().item(),
                                             absolute_area_error_cm2=delta.abs().sum().item()*dx*dy*1e4,
                                             signed_area_error_cm2=delta.sum().item()*dx*dy*1e4)
                    rows.append(dict(dx_m=dx,dy_m=dy,angle_deg=degrees,courant=[cx,cy],order=order,methods=methods))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    result=run()
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
