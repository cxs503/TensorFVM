"""Measure the interpolation and extrapolation error of circular interface acceleration traces."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.hysing_initial_potential import exterior, interior_acceleration, interior_solution
from scripts.verify_hysing_acceleration_jump import native_traces


def exterior_direct(points, coeff):
    """Cartesian derivatives of the finite-box potential, in m/s²."""
    values = []
    for chunk in np.array_split(points, (len(points)+3)//4):
        axes = []
        for dx,dy in ((1.,0.),(0.,1.)):
            vx = np.full(len(chunk), dx)
            vy = np.full(len(chunk), dy)
            _, grad = exterior(*(2+chunk).T, vx, vy, 4, len(coeff), 32)
            axes.append(.98*(grad@coeff))
        values.append(np.stack(axes,axis=-1))
    return np.concatenate(values)


def central_derivative(points, coeff):
    z = points[:,0]+1j*points[:,1]
    k = np.arange(1,len(coeff)+1)
    deriv = (-k*coeff*np.where(k%2,-1j,1.)) @ (z[None,:]**(-k[:,None]-1))
    return .98*np.stack((deriv.real,-deriv.imag),axis=-1)


def liquid_field(coeff):
    # After subtracting the central multipole, both Cartesian derivatives are
    # regular harmonic functions up to the nearest wall image at radius 4.
    radius = 2.5
    count = 96
    angles = 2*np.pi*np.arange(count)/count
    ring = radius*np.stack((np.cos(angles),np.sin(angles)), axis=-1)
    regular = exterior_direct(ring,coeff) - central_derivative(ring,coeff)
    modes = np.fft.rfft(regular,axis=0)/count
    modes[1:-1] *= 2

    def evaluate(points):
        z = (points[:,0] + 1j*points[:,1])/radius
        if np.max(np.abs(z)) >= 1:
            raise ValueError("liquid sampling exceeds the reference expansion radius")
        return central_derivative(points,coeff) + np.polynomial.polynomial.polyval(z,modes).real.T

    off_grid = np.arange(16)*2*np.pi/16+.017
    directions = np.stack((np.cos(off_grid),np.sin(off_grid)),axis=-1)
    points = np.concatenate([r*directions for r in (1.,1.4,2.1)])
    residual = float(np.max(abs(evaluate(points)-exterior_direct(points,coeff))))
    if residual > 5.e-9:
        raise ValueError(f"exterior field differs from direct images by {residual} m/s²")
    return evaluate, residual


def staggered_samples(field, points, n, inside):
    """Sample the exact acceleration at the four MAC nodes used per component."""
    h = 2/n  # grid spacing in units of radius
    result = np.zeros_like(points)
    for component, offset in enumerate(((0.,.5),(.5,0.))):
        index = (points+2)/h-np.array(offset)
        low = np.floor(index)
        weight = index-low
        for x,y in ((0,0),(0,1),(1,0),(1,1)):
            nodes = (low+np.array([x,y])+offset)*h-2
            if np.any((np.linalg.norm(nodes,axis=1)<1.)!=inside):
                raise ValueError("sampling stencil crosses the material interface")
            factor = (weight[:,0] if x else 1-weight[:,0])*(weight[:,1] if y else 1-weight[:,1])
            result[:,component] += factor*field(nodes)[:,component]
    return result


def measure():
    count = 256
    theta = (np.arange(count)+.5)*2*np.pi/count
    normal = np.stack((np.cos(theta),np.sin(theta)),axis=-1)
    tangent = np.stack((-np.sin(theta),np.cos(theta)),axis=-1)
    def components(pair):
        jump = pair[0]-pair[1]
        return np.stack((np.sum(jump*normal,axis=1),np.sum(jump*tangent,axis=1)),axis=-1)
    rows,checks = [],[]
    for case,ratio in ((1,.1),(2,.001)):
        coefficients, inner = interior_solution(2,ratio,16,32)
        def gas(p):
            return interior_acceleration(*p.T,inner,.98)
        liquid,residual = liquid_field(coefficients)
        checks.append(dict(case=case,max_image_check_m_s2=residual))
        # Compare with the very same transmission reference used for the native runs.
        target = np.zeros_like(normal)
        target[:,1]=(1-ratio)*np.sum((gas(normal)-np.array([0.,-.98]))*tangent,axis=1)
        for n in (8,16,32,64):
            analytic, mac = [], []
            for field,sign in ((gas,-1),(liquid,1)):
                near=(1+sign*4/n)*normal
                far=(1+sign*6/n)*normal
                analytic.append(3*field(near)-2*field(far))
                mac.append(3*staggered_samples(field,near,n,sign<0)
                             -2*staggered_samples(field,far,n,sign<0))
            exact_probe, exact_mac = components(analytic), components(mac)
            def rms(error):
                return dict(zip(('normal','tangent'),np.sqrt(np.mean(error**2,axis=0)).tolist()))
            for rule,width,parallel,bound in (('arithmetic',None,False,None),('series',1.,False,None),
                                               ('parallel',1.,True,None),('limited_parallel',1.,True,1.25)):
                actual = components(native_traces(case,n,width,parallel,bound,normal,.00001))
                rows.append(dict(case=case,cells=n,rule=rule,radial_extrapolation=rms(exact_probe-target),
                                 mac_interpolation=rms(exact_mac-exact_probe),combined_sampling=rms(exact_mac-target),
                                 native_field=rms(actual-exact_mac),total=rms(actual-target)))
    return dict(units='m/s²',angular_points=count,exterior_checks=checks,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    output=measure()
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare
        compare(output,json.loads(args.check_against.read_text()))
    print(json.dumps(output,indent=2,allow_nan=False))
