"""Exact inclined two-layer shear and dissipation controls for the implicit RT0 stiffness."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts.verify_rt0_stokes import mixed
from tensorfvm.rt0_stress import viscous_stiffness
from tensorfvm.vof_plic import cut_area


def layer(n, angle, offset, ratio, planar, *, viscosity_parent_ratio=1, pressure_geometry=None, inherit_geometry=False):
    h=1./n
    normal_x, normal_y=math.cos(math.radians(angle)),math.sin(math.radians(angle))
    y,x=np.indices((n+1,n+1))*h-.5
    d=x*normal_x+y*normal_y-offset*h
    phase=1.-cut_area(h*normal_x,h*normal_y,torch.tensor(-d[:-1,:-1]))
    def speed(distance):
        return np.where(distance>0.,distance/ratio,distance)
    # For unit interfacial traction, tangential velocity is distance/mu.
    u=-normal_y*speed(d[:-1,:]+.5*h*normal_y)
    v=normal_x*speed(d[:,:-1]+.5*h*normal_x)
    z=np.r_[u[:,1:-1].ravel(),v[1:-1].ravel()]
    if viscosity_parent_ratio != 1:
        r = viscosity_parent_ratio
        if r < 1 or n % r:
            raise ValueError("viscosity parents must tile the layer grid")
        # Integrate the analytic material half-plane on the COARSE cells,
        # independently of the production fine-grid PLIC reconstruction.
        parent = 1.-cut_area(r*h*normal_x,r*h*normal_y,torch.tensor(-d[:-1:r,:-1:r]))
        phase = parent.repeat_interleave(r,dim=0).repeat_interleave(r,dim=1)
    plane = None
    if pressure_geometry is not None:
        from tensorfvm.rt0_pressure import _subdivide
        from tensorfvm.vof_plic import reconstruct, plane_constant

        if n % 2 or viscosity_parent_ratio != 1:
            raise ValueError("use an even, resolved stress grid for the 2x2 geometry comparison")
        parent = 1.-cut_area(2*h*normal_x,2*h*normal_y,torch.tensor(-d[:-1:2,:-1:2]))
        normal, cut = reconstruct(parent, method=pressure_geometry, plane_tolerance=0.)
        zeros_u = np.zeros((n//2,n//2+1))
        zeros_v = np.zeros((n//2+1,n//2))
        phase, child_normal, _, _ = _subdivide(parent,normal,cut,zeros_u,zeros_v,2)
        if inherit_geometry:
            plane = (child_normal, plane_constant(phase,child_normal))
    k=viscous_stiffness(phase,(1.,ratio),h,True,planar=planar,plane=plane)
    residual=k@z
    rx=residual[:n*(n-1)].reshape(n,n-1)[3:-3,3:-3]
    ry=residual[n*(n-1):].reshape(n-1,n)[3:-3,3:-3]
    rng=np.random.default_rng(11)
    w=rng.standard_normal(len(z))
    return dict(cells=n,angle_degrees=angle,offset_cells=offset,liquid_to_gas_viscosity=ratio,planar=planar,
                max_h_force_over_traction=float(h*max(abs(rx).max(),abs(ry).max())),
                dissipation_test=w@(k@w)*h*h,transpose_defect=float(abs((k-k.T).data).max(initial=0.)))


def measure():
    layers = [layer(n,a,b,r,p) for n in (16,32) for r in (1.,100.,.01) for a in (0.,15.,30.,45.,75.)
            for b in (.125,.375) for p in (False,True)]

    dense = [mixed(w,m,d,planar=True) for w in (True,False) for m in ((.1,10.),(10.,.1),(0.,10.))
             for d in (1.,1000.)]
    return dict(layers=layers, mixed=dense)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against",type=Path)
    args=parser.parse_args()
    result=measure()
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare
        compare(result,json.loads(args.check_against.read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
