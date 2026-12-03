"""Check PLIC pressure-face conductances against layered flow and independent line quadrature."""
import argparse
import json
from pathlib import Path

from scipy.integrate import quad
import torch

from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver
from tensorfvm.vof_plic import reconstruct, pressure_strip_face_densities


def line_length(a, b, c, start, position):
    """Clip a half-cell segment by the two endpoint half-plane residuals."""
    low = c - a*start - b*position
    high = c - a*(start+.5) - b*position
    if low >= 0. and high >= 0.:
        return .5
    if low <= 0. and high <= 0.:
        return 0.
    crossing = .5*low/(low-high)
    return crossing if low > 0. else .5-crossing


def reference_mass(first, second, width):
    bottom, top = (1.-width)/2., (1.+width)/2.
    splits = set()
    for a, b, c, start in (first, second):
        if b != 0.:
            for end in (start, start+.5):
                y = (c-a*end)/b
                if bottom < y < top:
                    splits.add(y)
    def mobility(position):
        fraction = sum(line_length(a,b,c,start,position) for a,b,c,start in (first,second))
        return 1./(1000.*fraction + (1.-fraction))
    integral, _ = quad(mobility, bottom, top, points=sorted(splits),
                       epsabs=1e-14*width, epsrel=2e-13, limit=150)
    return width/integral


def measure():
    solver = make_hysing_solver(2,8,"plic",pressure_link_width=1.,pressure_parallel_paths=True)
    layered = []
    for axis in (0,1):
        for fraction in (.125,.5,.875):
            alpha = torch.zeros_like(solver.alpha)
            view = alpha if axis == 0 else alpha.T
            k = len(view)//2
            view[:k], view[k] = 1., fraction
            for complement in (False,True):
                solver.set_alpha(1.-alpha if complement else alpha)
                x_mass, y_mass = solver._projection_face_densities()
                tangent, normal = (x_mass, y_mass) if axis == 0 else (y_mass.T, x_mass.T)
                middle = tangent.shape[1]//2
                f = 1.-fraction if complement else fraction
                # Constant pressure gradient parallel to layers: average mobility.
                expected_tangent = 1./(f/1000.+(1.-f))
                # Across layers: series pressure drop at common normal flux.
                fn = .5 + min(fraction,.5)
                if complement:
                    fn = 1.-fn
                expected_normal = 1000.*fn+(1.-fn)
                layered.append(dict(axis=axis,fraction=fraction,complement=complement,
                                    computed_tangent=float(tangent[k,middle]),analytic_tangent=expected_tangent,
                                    computed_normal=float(normal[k-1,middle]),analytic_normal=expected_normal))
    # Irregular fractions produce unrelated oblique neighbouring cuts in both placements.
    fractions = torch.rand((7,9), generator=torch.Generator().manual_seed(731), dtype=torch.float64)
    normal, offset = reconstruct(fractions,method="youngs")
    oblique = []
    for width in (.125,.5,1.):
        densities=pressure_strip_face_densities(fractions,1000.,1.,width=width)
        for axis, predicted in enumerate(densities):
            errors=[]
            for j in range(predicted.shape[0]):
                for i in range(predicted.shape[1]):
                    def cut(y,x,start):
                        n=normal[y,x]
                        return float(n[axis]),float(n[1-axis]),float(offset[y,x]),start
                    reference=reference_mass(cut(j,i,.5),cut(j+axis,i+1-axis,0.),width)
                    errors.append(abs(float(predicted[j,i])/reference-1.))
            oblique.append(dict(width=width,axis=axis,faces=len(errors),max_relative_density_error=max(errors)))
    return dict(density_units="kg/m3",liquid_density=1000.,gas_density=1.,layered=layered,oblique=oblique)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against",type=Path)
    args=parser.parse_args()
    result=measure()
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare
        compare(result,json.loads(args.check_against.read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
