"""Advect a compact velocity pulse across fixed-density staggered control volumes."""
import argparse
import json
import math

import torch

from tensorfvm.two_phase_solver import _limit_dual_momentum_flux


def translate(n, speed, corrected):
    if n < 20 or n % 4 or speed == 0.:
        raise ValueError("use a multiple of four cells >= 20 and a nonzero speed")
    x = (torch.arange(n, dtype=torch.float64)+.5)/n
    samples = x[:, None] + ((torch.arange(16, dtype=x.dtype)+.5)/16.-.5)/n

    def pulse(t):
        r = (samples-.5-speed*t)/.2
        return torch.where(r.abs() < 1., torch.cos(.5*math.pi*r)**4, 0.).mean(dim=1)

    original = pulse(0.)
    state = original.clone()
    courant = math.copysign(.4, speed)
    dt = abs(courant)/(abs(speed)*n)
    steps = n//4
    mass = torch.ones_like(state)
    flux = torch.full((n+1,), courant, dtype=x.dtype)
    for _ in range(steps):
        upstream = torch.cat((state[:1], state[:-1])) if speed > 0. else torch.cat((state[1:], state[-1:]))
        donor = state + abs(courant)*(upstream-state)
        if corrected:
            donor += _limit_dual_momentum_flux(state, donor, mass, flux, 0)
        state = donor
    exact = pulse(steps*dt)
    return dict(n=n, speed=speed, corrected=corrected, l1=float((state-exact).abs().mean()),
                momentum_drift=float((state-original).sum()/n),
                min_velocity=float(state.min()), max_velocity=float(state.max()),
                initial_max_velocity=float(original.max()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", type=int, default=(40, 80, 160))
    args = parser.parse_args()
    runs = [translate(n, speed, corrected) for n in args.cells for speed in (-1., 1.) for corrected in (False, True)]
    print(json.dumps(runs, indent=2, allow_nan=False))
