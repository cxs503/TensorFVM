"""Track the signed phase-height mode of an inviscid sealed two-layer release."""
import argparse
import json
import math

import torch

if __package__:
    from .verify_hysing_interfacial_mode import mode_solver, potential_rate
else:
    from verify_hysing_interfacial_mode import mode_solver, potential_rate


def history(n, mode, curvature, steepness=.04, max_dt=.001, times=(.025, .05, .10, .15), *, right_angle_sidewalls=False, plic_gravity=False, period_fractions=None):
    s, _, _ = mode_solver(n, mode, steepness, True, curvature, True, True, inviscid=True,
                          right_angle_sidewalls=right_angle_sidewalls, plic_gravity=plic_gravity)
    k = mode*math.pi
    rate = potential_rate(k, s.tp.rho_liquid, s.tp.rho_gas, s.tp.gravity, s.tp.sigma, .5, .5)
    if period_fractions is not None:
        if rate >= 0.:
            raise ValueError("period fractions require an oscillatory mode")
        period = 2.*math.pi/math.sqrt(-rate)
        times = tuple(fraction*period for fraction in period_fractions)
    times = tuple(times)
    if (not math.isfinite(max_dt) or max_dt <= 0. or not times or times != tuple(sorted(set(times)))
            or not all(math.isfinite(t) and t > 0. for t in times)):
        raise ValueError("use a positive finite step and increasing positive observation times")
    x = (torch.arange(n, dtype=s.alpha.dtype)+.5)*s.dx
    basis = torch.cos(k*x)
    initial_gas = float((1.-s.alpha).sum())*s.dx*s.dy
    def amplitude():
        column = (1.-s.alpha).sum(dim=0)*s.dy
        return float(2.*(basis*(column-.5)).mean())

    initial = amplitude()
    rows = []
    zero_crossings = []
    previous_ratio = 1.
    steps = 0
    for end in times:
        while s.time < end:
            previous_time = s.time
            s.step(min(end-s.time, max_dt, s.stable_time_step()))
            steps += 1
            if period_fractions is not None:
                ratio = amplitude()/initial
                if (previous_ratio < 0. <= ratio) or (previous_ratio > 0. >= ratio):
                    fraction = previous_ratio/(previous_ratio-ratio)
                    zero_crossings.append(previous_time+fraction*(s.time-previous_time))
                previous_ratio = ratio
        exact = (math.cosh if rate > 0. else math.cos)(math.sqrt(abs(rate))*end)
        observed = amplitude()/initial
        rows.append(dict(time_s=end, steps=steps, exact_amplitude_ratio=exact, measured_amplitude_ratio=observed,
                         signed_ratio_error=observed-exact,
                         gas_area_change_m2=float((1.-s.alpha).sum())*s.dx*s.dy-initial_gas))
    result = dict(cells=n, mode=mode, steepness=steepness, curvature=curvature, max_step_s=max_dt,
                plic_gravity=plic_gravity, right_angle_sidewalls=right_angle_sidewalls, viscosity_pa_s=0., initial_mode_m=initial, linear_rate_s2=rate, samples=rows)
    if period_fractions is not None:
        result.update(linear_period_s=period, zero_crossings_s=zero_crossings)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells", nargs="+", type=int, default=[32,64,128])
    p.add_argument("--modes", nargs="+", type=int, default=[6,8])
    p.add_argument("--curvature", nargs="+", choices=("divergence","adaptive_height","height_fourth"),
                   default=["divergence","adaptive_height","height_fourth"])
    p.add_argument("--steepness", type=float, default=.04)
    p.add_argument("--max-step", type=float, default=.001)
    p.add_argument("--right-angle-sidewalls", action="store_true")
    p.add_argument("--plic-gravity-potential", action="store_true")
    p.add_argument("--period-fractions", nargs="+", type=float,
                   help="sample oscillatory modes at these fractions of the linear period and track zero crossings")
    args = p.parse_args()
    print(json.dumps([history(n,m,c,args.steepness,args.max_step, right_angle_sidewalls=args.right_angle_sidewalls, plic_gravity=args.plic_gravity_potential, period_fractions=args.period_fractions) for n in args.cells for m in args.modes
                      for c in args.curvature],indent=2,allow_nan=False))
