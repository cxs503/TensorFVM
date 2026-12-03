"""Temporal carrier sampling for a gas slab in uniform, accelerating vertical flow."""
import json

import torch

if __package__:
    from .verify_hysing_moment_feedback import advance_phase_moments
else:
    from verify_hysing_moment_feedback import advance_phase_moments


def slab(n, h, bottom, top):
    y0 = torch.arange(n, dtype=torch.float64)*h
    lower = torch.maximum(y0, torch.tensor(bottom, dtype=y0.dtype))
    upper = torch.minimum(y0+h, torch.tensor(top, dtype=y0.dtype))
    fraction = ((upper-lower)/h).clamp_min(0.)
    first = fraction*((lower+upper)*.5/h - (y0/h+.5))
    gas = fraction[:, None].repeat(1, 4)
    moments = torch.zeros((*gas.shape, 2), dtype=gas.dtype)
    moments[..., 1] = first[:, None]
    return gas, moments


def experiment(acceleration, steps):
    n, h, end = 12, .125, .25
    bottom, top = .41, .79
    shift = .5*acceleration*end**2
    exact, exact_m = slab(n, h, bottom+shift, top+shift)
    y = (torch.arange(n, dtype=exact.dtype)[:, None]+.5)*h
    dt = end/steps
    profiles = {}
    for name, fraction in (("step_start", 0.), ("midpoint", .5)):
        gas, m = slab(n, h, bottom, top)
        u = gas.new_zeros(n, gas.shape[1]+1)
        for step in range(steps):
            velocity = acceleration*(step+fraction)*dt
            v = gas.new_full((n+1, gas.shape[1]), velocity)
            gas, m, _ = advance_phase_moments(gas, m, u, v, dt, h, 1, centroid_bands=True,
                                              affine_velocity=True, transport_donor_moment=True)
        height = float((gas*y + h*m[..., 1]).sum()/gas.sum())
        profiles[name] = dict(centroid_m=height, centroid_error_m=height-(.5*(bottom+top)+shift),
                              area_l1_m2=float((gas-exact).abs().sum())*h*h,
                              moment_l1_m3=float((m-exact_m).abs().sum())*h**3)
    return dict(acceleration_m_s2=acceleration, steps=steps, time_s=end, exact_shift_m=shift, profiles=profiles)


if __name__ == "__main__":
    print(json.dumps([experiment(a, n) for a in (-.8, .8) for n in (1,2,4)], indent=2,allow_nan=False))
