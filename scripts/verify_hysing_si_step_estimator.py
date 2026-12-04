"""Check Hysing clock covariance on a common discretely divergence-free velocity field."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales


def circulation(s, peak):
    """Discrete curl of a stream function vanishing around the rectangle."""
    x = torch.linspace(0., 1., s.nx+1, dtype=s.alpha.dtype)
    y = torch.linspace(0., 1., s.ny+1, dtype=s.alpha.dtype)
    psi = torch.sin(math.pi*y)[:,None].square() * torch.sin(math.pi*x)[None,:]
    psi[[0,-1],:] = 0.
    psi[:,[0,-1]] = 0.
    u = torch.diff(psi,dim=0) / s.dy
    v = -torch.diff(psi,dim=1) / s.dx
    factor = peak / torch.maximum(u.abs().max(),v.abs().max())
    return u*factor,v*factor


def measure():
    rows = []
    for case, sigma in ((1,24.5), (2,1.96)):
        for cells in (8,16):
            options = dict(formulation='rt0_capillary', canonical_material_units=True,
                           viscous_bound_iterations=4)
            si = make_hysing_rt0_solver(case,cells,**options)
            h = .5/cells
            viscous_s = 2./si._stress_viscous_rate()
            capillary_s = .5*math.sqrt(1000.*h**3/(2.*math.pi*sigma))
            for peak in (0., .35, 8.):
                u, v = circulation(si,peak)
                dt_ref = min(capillary_s, 1./(peak/(.4*h) + 1./viscous_s))
                for scale in (HysingUnitScales(1.,1.,1.),HysingUnitScales(.5,.7,1000.),
                              HysingUnitScales(.37,.43,823.)):
                    run = make_hysing_rt0_solver(case,cells,unit_scales=scale,
                                                 si_step_estimator=True,**options)
                    run.set_alpha(si.alpha.clone())
                    run.u.copy_(u/scale.velocity_m_s)
                    run.v.copy_(v/scale.velocity_m_s)
                    dt = run.stable_time_step() * (scale.length_m/scale.velocity_m_s)
                    if not math.isclose(dt,dt_ref,rel_tol=2.e-14):
                        raise ArithmeticError("SI step differs from the independently combined constraints")
                    rows.append(dict(case=case,cells=cells,peak_m_s=peak,units=vars(scale),
                                     viscous_s=viscous_s,capillary_s=capillary_s,reference_s=dt_ref,
                                     measured_s=dt,relative_difference=abs(dt-dt_ref)/dt_ref))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-against', type=Path)
    args = parser.parse_args()
    result = measure()
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
