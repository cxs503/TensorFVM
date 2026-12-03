"""Track a signed phase-height mode against inviscid or viscous two-layer theory."""
import argparse
import json
import math
from functools import partial

import torch

from tensorfvm.two_phase_solver import TwoPhaseSolver
from tensorfvm.twophase_gap.hysing_rt0 import SpecificClockTrial

if __package__:
    from .hysing_viscous_mode import viscous_amplitude
    from .verify_hysing_interfacial_mode import mode_solver, potential_rate
else:
    from hysing_viscous_mode import viscous_amplitude
    from verify_hysing_interfacial_mode import mode_solver, potential_rate


def history(n, mode, curvature, steepness=.04, max_dt=.001, times=(.025, .05, .10, .15), *,
            right_angle_sidewalls=False, plic_gravity=False, period_fractions=None, viscous=False,
            stress_reconstruction=None, rt0_stress=None):
    if stress_reconstruction is not None and not viscous:
        raise ValueError("geometric stress comparison requires viscosity")
    factory = TwoPhaseSolver
    if rt0_stress is not None:
        if rt0_stress not in ("baseline", "planar") or not viscous or plic_gravity or stress_reconstruction:
            raise ValueError("RT0 requires a viscous run with its own gravity and stress operators")
        factory = partial(SpecificClockTrial, planar_viscous_stress=rt0_stress == "planar")
    s, _, _ = mode_solver(n, mode, steepness, True, curvature, True, True, inviscid=not viscous,
                          right_angle_sidewalls=right_angle_sidewalls, plic_gravity=plic_gravity,
                          stress_reconstruction=stress_reconstruction, solver_factory=factory)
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
        if viscous:
            top = (s.tp.rho_liquid, s.tp.mu_liquid, .5)
            bottom = (s.tp.rho_gas, s.tp.mu_gas, .5)
            exact = viscous_amplitude(end, k, top, bottom, s.tp.gravity, s.tp.sigma)
        else:
            exact = (math.cosh if rate > 0. else math.cos)(math.sqrt(abs(rate))*end)
        observed = amplitude()/initial
        rows.append(dict(time_s=end, steps=steps, exact_amplitude_ratio=exact, measured_amplitude_ratio=observed,
                         signed_ratio_error=observed-exact,
                         gas_area_change_m2=float((1.-s.alpha).sum())*s.dx*s.dy-initial_gas))
    result = dict(cells=n, mode=mode, steepness=steepness, curvature=curvature, max_step_s=max_dt,
                plic_gravity=plic_gravity, right_angle_sidewalls=right_angle_sidewalls, initial_mode_m=initial, samples=rows)
    if rt0_stress is not None:
        result["rt0_stress"] = rt0_stress
    if viscous:
        result.update(stress_reconstruction=stress_reconstruction, inviscid_linear_rate_s2=rate,
                      top_viscosity_pa_s=s.tp.mu_liquid, bottom_viscosity_pa_s=s.tp.mu_gas,
                      amplitude_reference="linear unsteady two-fluid Stokes")
    else:
        result.update(viscosity_pa_s=0., linear_rate_s2=rate)
    if period_fractions is not None:
        result["inviscid_period_s" if viscous else "linear_period_s"] = period
        result["zero_crossings_s"] = zero_crossings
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
    observations = p.add_mutually_exclusive_group()
    observations.add_argument("--times", type=float, nargs="+", default=(.025, .05, .10, .15),
                              help="sample at the specified physical times in seconds")
    observations.add_argument("--period-fractions", nargs="+", type=float,
                   help="sample oscillatory modes at these fractions of the inviscid linear period and track zero crossings")
    p.add_argument("--viscous", action="store_true", help="use Hysing viscosities and the linear unsteady Stokes reference")
    p.add_argument("--geometric-stress", choices=("youngs", "elvira"),
                   help="use geometric normal and shear viscosities with this reconstruction")
    p.add_argument("--rt0-stress", choices=("baseline", "planar"),
                   help="use the coupled RT0 pressure and viscosity operator")
    args = p.parse_args()
    runs = [
        history(n, mode, curvature, args.steepness, args.max_step, times=args.times,
                right_angle_sidewalls=args.right_angle_sidewalls, plic_gravity=args.plic_gravity_potential,
                period_fractions=args.period_fractions, viscous=args.viscous, stress_reconstruction=args.geometric_stress, rt0_stress=args.rt0_stress)
        for n in args.cells for mode in args.modes for curvature in args.curvature
    ]
    print(json.dumps(runs, indent=2, allow_nan=False))
