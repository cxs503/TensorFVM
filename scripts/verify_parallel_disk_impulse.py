"""Evaluate transverse pressure conductance and initial acceleration on a circular bubble."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.hysing_initial_potential import interior_acceleration, interior_solution
from scripts.verify_hysing_cut_link_projection import projection
from scripts.verify_hysing_disk_pressure_strips import disk_strips
from scripts.verify_hysing_face_impulse_control import sample_faces
from scripts.verify_hysing_impulse_field import disk_nodes, vector_rms
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver
from tensorfvm.vof_plic import pressure_strip_face_densities


def circle_face_masses(n, liquid, gas, order):
    """Integrate exact circular chord lengths for each transverse pressure path."""
    h, radius = .5/n, .25
    nodes, weights = np.polynomial.legendre.leggauss(order)
    faces = []
    for axis, shape in enumerate(((4*n,2*n-1),(4*n-1,2*n))):
        j,i = np.indices(shape)
        x = (i + (1. if axis == 0 else .5))*h - .5
        y = (j + (.5 if axis == 0 else 1.))*h - .5
        axial, transverse = (x,y) if axis == 0 else (y,x)
        distance = np.hypot(x,y)
        mass = np.where(distance < radius, gas, liquid).astype(float)
        for row,col in zip(*np.where(abs(distance-radius) <= h/math.sqrt(2))):
            a,b = axial[row,col]+np.array([-.5,.5])*h
            lo,hi = transverse[row,col]+np.array([-.5,.5])*h
            candidates = [-radius,radius]
            for end in (a,b):
                if abs(end) <= radius:
                    cross=math.sqrt(max(0.,radius**2-end**2))
                    candidates.extend((-cross,cross))
            edges=sorted({lo,hi,*(v for v in candidates if lo<v<hi)})
            mobility=0.
            for lower,upper in zip(edges,edges[1:]):
                # Cosine mapping resolves the square-root tangent at the disk extremum.
                angle=.5*math.pi*(nodes+1.)
                t=lower+.5*(upper-lower)*(1.-np.cos(angle))
                chord=np.sqrt(np.maximum(radius**2-t*t,0.))
                occupied=np.maximum(np.minimum(b,chord)-np.maximum(a,-chord),0.)/h
                density=liquid*(1.-occupied.clip(0.,1.))+gas*occupied.clip(0.,1.)
                mobility+=(upper-lower)*math.pi/4*np.dot(weights,np.sin(angle)/density)
            mass[row,col]=h/mobility
        faces.append(mass)
    return faces


def measure(grids):
    rows=[]
    for case,liquid,gas in ((1,1000.,100.),(2,1000.,1.)):
        _,coef=interior_solution(2,gas/liquid,16,32)
        regions={}
        for region,lo,hi in (("core",0.,.75),("rim",.75,1.)):
            x,y,w=disk_nodes(lo,hi,48,512)
            regions[region]=(x,y,w,interior_acceleration(x,y,coef,.98))
        for n in grids:
            solver=make_hysing_solver(case,n,"plic",surface_tension=False,exact_disc=True)
            low=circle_face_masses(n,liquid,gas,32)
            exact=circle_face_masses(n,liquid,gas,64)
            fitted=[q.numpy() for q in pressure_strip_face_densities(solver.alpha,liquid,gas,width=1.)]
            series=[gas+(liquid-gas)*f for f in disk_strips(n,1.)]
            modes={}
            for name,mass in (("series_circle",series),("parallel_circle",exact),("parallel_plic",fitted)):
                fields=projection([(q-gas)/(liquid-gas) for q in mass],liquid,gas,solver.dx,.98)
                modes[name]={}
                for region,(x,y,w,ref) in regions.items():
                    diff=sample_faces(fields,x,y,n)-ref
                    modes[name][region]=dict(rms_m_s2=vector_rms(diff,w),
                                              vertical_bias_m_s2=float(np.sum(w*diff[...,1])))
            rows.append(dict(case=case,cells=n,width=1.,max_quadrature_mass_difference_kg_m3=
                             max(float(np.max(abs(a-b))) for a,b in zip(exact,low)),methods=modes))
    return rows


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grids",type=int,nargs="+",default=[8,16,32,64])
    parser.add_argument("--check-against",type=Path)
    args=parser.parse_args()
    rows=measure(args.grids)
    if args.check_against:
        compare(rows,json.loads(args.check_against.read_text()))
    print(json.dumps(rows,indent=2,allow_nan=False))
