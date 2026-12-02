"""Projection response of a smooth atmospheric capillary wave released from rest."""
import argparse
import json
import math

import torch
from tensorfvm.vof_free_surface_verification import (
    CapillaryWaveConfig, _standing_wave_initial_state, capillary_wave_frequency,
)


def release(nx, ny, amplitude, curvature, reflect, dt):
    c = CapillaryWaveConfig(nx=nx, ny=ny, g=0., amplitude=amplitude)
    s, x = _standing_wave_initial_state(c,0.,c.sigma,curvature,reflect)
    k = math.tau/c.wavelength
    exact = -capillary_wave_frequency(0.,k,c.h,c.sigma,c.rho_liquid)**2
    s.step(dt)
    # The linear kinematic condition evaluates vertical velocity on the
    # equilibrium elevation h. MAC v is already horizontally cell-centred.
    row = c.h/s.dy
    lo = math.floor(row)
    v = torch.lerp(s.v[lo],s.v[lo+1],row-lo)
    basis = (k*x).cos()
    coefficient = float((v*basis).sum()/basis.square().sum())/(dt*amplitude)
    return dict(nx=nx,ny=ny,amplitude_m=amplitude,curvature=curvature,right_angle_sidewalls=reflect,
                dt_s=dt,exact_rate_s2=exact,measured_rate_s2=coefficient,
                relative_error=coefficient/exact-1.)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nx",type=int,nargs="+",default=(20,40))
    p.add_argument("--ny",type=int,nargs="+",default=(30,60,120,240))
    p.add_argument("--amplitude",type=float,nargs="+",default=(.0005,.00005))
    p.add_argument("--dt",type=float,default=1.e-5)
    args=p.parse_args()
    if (not math.isfinite(args.dt) or args.dt<=0. or min(args.nx)<3 or min(args.ny)<3
            or not all(math.isfinite(a) and 0.<a<.5 for a in args.amplitude)):
        p.error("use positive finite dt, amplitudes in (0,0.5) m, and at least three cells per axis")
    rows=[release(nx,ny,a,c,reflect,args.dt) for nx in args.nx for ny in args.ny for a in args.amplitude
          for c in ("adaptive_height","graph_height") for reflect in (False,True)]
    print(json.dumps(rows,indent=2,allow_nan=False))
