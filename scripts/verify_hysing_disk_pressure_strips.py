"""Resolve the initial Hysing pressure strip against disk geometry and impulsive potential flow."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.hysing_initial_potential import interior_acceleration, interior_solution
from scripts.verify_hysing_cut_link_projection import circle_links, projection
from scripts.verify_hysing_face_impulse_control import sample_faces
from scripts.verify_hysing_impulse_field import disk_nodes, vector_rms
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver
from tensorfvm.vof_plic import pressure_link_liquid_fractions
from tensorfvm.vof_verification.geometry import disk_rect_area


def disk_strips(n, width):
    if width == 0.:
        return circle_links(n)
    h = .5/n
    pairs = []
    for axis, shape in enumerate(((4*n,2*n-1),(4*n-1,2*n))):
        j,i = np.indices(shape)
        x = (i + (1. if axis == 0 else .5))*h
        y = (j + (.5 if axis == 0 else 1.))*h
        hx, hy = (.5*h, .5*width*h) if axis == 0 else (.5*width*h, .5*h)
        distance = np.hypot(x-.5,y-.5)
        radius = .25
        gas = (distance < radius).astype(float)
        for a,b in zip(*np.where(abs(distance-radius) <= math.hypot(hx,hy))):
            cx, cy = x[a,b], y[a,b]
            gas[a,b] = disk_rect_area(.5,.5,radius,cx-hx,cx+hx,cy-hy,cy+hy)/(4*hx*hy)
        if gas.min() < -1.e-10 or gas.max() > 1.+1.e-10:
            raise ValueError("invalid disk overlap")
        if width == 1.:
            np.testing.assert_allclose(gas.sum()*h*h, math.pi*radius**2, atol=1.e-13, rtol=0)
        pairs.append(1.-gas.clip(0.,1.))
    return pairs


def measure(grids):
    rows = []
    for case, ratio in ((1,.1),(2,.001)):
        _, coef = interior_solution(2,ratio,16,32)
        points = {}
        for name,lo,hi in (("core",0.,.75),("rim",.75,1.)):
            x,y,weights = disk_nodes(lo,hi,48,512)
            points[name] = x,y,weights,interior_acceleration(x,y,coef,.98)
        for n in grids:
            solver = make_hysing_solver(case,n,"plic",surface_tension=False,exact_disc=True)
            for width in (0.,.5,1.):
                exact = disk_strips(n,width)
                plic = [f.numpy() for f in pressure_link_liquid_fractions(solver.alpha,width=width)]
                error = max(abs(f-g).max() for f,g in zip(plic,exact))
                modes = {}
                for key,links in (("circle",exact),("plic",plic)):
                    faces = projection(links,solver.tp.rho_liquid,solver.tp.rho_gas,solver.dx,.98)
                    div = (np.diff(faces[0],axis=1)+np.diff(faces[1],axis=0))/solver.dx
                    regions = {}
                    for region,(x,y,w,target) in points.items():
                        diff=sample_faces(faces,x,y,n)-target
                        regions[region]=dict(rms_m_s2=vector_rms(diff,w),vertical_bias_m_s2=float(np.sum(w*diff[...,1])))
                    modes[key]=dict(max_divergence_s2=float(np.abs(div).max()),regions=regions)
                rows.append(dict(case=case,cpd=n,width=width,max_fraction_error=float(error),methods=modes))
    return rows


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpd",nargs="+",type=int,default=[8,16,32,64])
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    if min(args.cpd)<4:
        p.error("require at least four cells per diameter")
    rows=measure(args.cpd)
    if args.check_against:
        compare(rows,json.loads(args.check_against.read_text()))
    print(json.dumps(rows,indent=2,allow_nan=False))
