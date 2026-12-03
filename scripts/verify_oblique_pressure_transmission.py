"""Apply pressure impulses to a manufactured piecewise-linear transmission solution."""
import argparse
import json
from math import cos, radians, sin
from pathlib import Path

import numpy as np
import torch

from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def cut_fractions(x, y, h, normal, origin):
    """Area below a linear cut from the CDF of two centred uniform coordinates."""
    distance = (normal[0]*(x-origin[0]) + normal[1]*(y-origin[1])) / h
    a, b = sorted(np.abs(normal))
    if a == 0.:
        return np.clip(.5-distance/b, 0., 1.)
    # Evaluate the smaller area and reflect to avoid cancellation near pure cells.
    extent = np.maximum(.5*(a+b) - np.abs(distance), 0.)
    small = np.where(extent < a, extent**2/(2*a*b), (extent-.5*a)/b)
    return np.where(distance >= 0., small, 1.-small)


def face_liquid_fraction(distance, variation):
    if abs(variation) < 1e-14:
        return float(distance<0.) if distance!=0. else .5
    return float(np.clip(.5-distance/abs(variation),0.,1.))


def measure():
    rows = []
    dt = .125
    for case,gas in ((1,100.),(2,1.)):
        liquid = 1000.
        solvers = {rule:make_hysing_solver(case,8,'plic',pressure_link_width=width,
                                           pressure_parallel_paths=parallel, pressure_link_energy_bound=bound)
                   for rule,width,parallel,bound in [('arithmetic',None,False,None),('series',1.,False,None),
                                                     ('parallel',1.,True,None),('limited_parallel',1.,True,1.25)]}
        base=solvers['arithmetic']
        h=base.dx
        y,x=np.indices((base.ny,base.nx),dtype=float)
        x,y=(x+.5)*h,(y+.5)*h
        j,i=base.ny//2,base.nx//2
        for axis in (0,1):
            centre=np.array([x[j,i],y[j,i]])
            centre[axis]-=h/2
            for angle in (0,30,45,60,90):
                normal=np.array([cos(radians(angle)),sin(radians(angle))])
                normal[np.abs(normal)<1.e-14]=0.
                tangent=np.array([-normal[1],normal[0]])
                for offset in (-.2,0.,.2):
                    origin=centre-offset*h*normal
                    fraction=cut_fractions(x,y,h,normal,origin)
                    for solver in solvers.values():
                        solver.set_alpha(torch.from_numpy(fraction))
                    dist=(x-origin[0])*normal[0]+(y-origin[1])*normal[1]
                    along=(x-origin[0])*tangent[0]+(y-origin[1])*tangent[1]
                    rho_dist=np.where(dist<=0.,liquid,gas)*dist
                    f=face_liquid_fraction(offset,normal[1-axis])
                    # On this face the continuum impulse is averaged along its length.
                    mobility=f/liquid+(1-f)/gas
                    region=np.s_[j-1:j+2,i-1:i+2]
                    design=np.stack((np.ones((3,3)),along[region]/h,rho_dist[region]/(h*liquid)),
                                    axis=-1).reshape(9,3)
                    for forcing,an,gt in (('normal',1.,0.),('tangent',0.,gas)):
                        pressure=-an*rho_dist-gt*along
                        exact=an*normal[axis]+gt*mobility*tangent[axis]
                        # Fit a continuous pressure and a common normal acceleration from nine
                        # cell-centre pressure samples, using the supplied exact interface geometry.
                        fit,_,rank,_=np.linalg.lstsq(design,pressure[region].ravel(),rcond=None)
                        if rank!=3:
                            raise ValueError("rank-deficient pressure transmission patch")
                        reconstructed=-fit[2]/(h*liquid)*normal[axis]-fit[1]/h*mobility*tangent[axis]
                        if abs(reconstructed-exact)>2e-11:
                            raise ValueError("patch failed to recover the exact oblique face impulse")
                        native={}
                        for rule,solver in solvers.items():
                            speeds=solver._velocity_correction(torch.zeros_like(solver.u),
                                                               torch.zeros_like(solver.v),
                                                               torch.from_numpy(pressure),dt)
                            native[rule]=float(speeds[axis][j,i])/dt
                        rows.append(dict(case=case,face='xy'[axis],angle_deg=angle,
                                         offset_h=offset,forcing=forcing,face_liquid_fraction=f,
                                         exact_m_s2=float(exact),fit_m_s2=float(reconstructed),native_m_s2=native))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    data=measure()
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare
        compare(data,json.loads(args.check_against.read_text()))
    print(json.dumps(data,indent=2,allow_nan=False))
