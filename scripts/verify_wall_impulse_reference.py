"""Verify pressure-force integration on two unit systems and unequal time grids."""
import argparse
import json
import math

import numpy as np
import torch

from scripts.verify_hysing_wall_impulse_clock import budget, integrate
from tensorfvm.twophase_gap.wall_pressure import tank_pressure_load


def manufactured_trace(panels, *, converted):
    """Evaluate an affine physical pressure with quadratic time dependence."""
    length, velocity, density = (.5, .7, 1000.) if converted else (1., 1., 1.)
    time_unit, pressure_unit = length/velocity, density*velocity**2
    width, height = 1., 2.
    dx, dy = width/8, height/12
    y = (torch.arange(12, dtype=torch.float64)+.5)*dy/length
    nodes = np.linspace(0., 1., panels+1)
    # Each two-interval block spans the same physical duration on both clocks.
    if converted:
        nodes[1::2] -= .5/panels
    forces = []
    for t in nodes:
        tau = t/time_unit
        # p = 17 - 3t + (2 + 3t²)y Pa. The spatially uniform term is a gauge.
        p = (17 - 3*time_unit*tau)/pressure_unit + (
            (2 + 3*(time_unit*tau)**2)*length/pressure_unit)*y
        field = p[:, None].expand(-1, 8)
        force = tank_pressure_load(field,dx/length,dy/length)["force_y_N_per_m"]
        forces.append(force*pressure_unit*length)
    return nodes, np.array(forces)


def measure():
    exact = 6.  # integral of the fluid-on-wall load WH(2 + 3t²), t in [0,1].
    results = []
    for panels in (4,8,16,32):
        traces = [manufactured_trace(panels,converted=v) for v in (False,True)]
        residual = budget(*traces,0.,1.)["residual_N_s_per_m"]
        methods = []
        for t,f in traces:
            value = integrate(t,f)
            # Linear interpolation of 6t² on a step h adds h³ to its integral.
            bias = math.fsum(np.diff(t)**3)
            if not np.allclose(f,4+6*t*t,atol=2e-13,rtol=0) or abs(value-exact-bias)>2e-13:
                raise ArithmeticError("manufactured pressure load or impulse disagrees with its analytic value")
            methods.append(dict(impulse_N_s_per_m=value, analytic_bias_N_s_per_m=bias))
        expected = methods[0]["analytic_bias_N_s_per_m"]-methods[1]["analytic_bias_N_s_per_m"]
        if abs(residual-expected)>2e-13:
            raise ArithmeticError("native clock difference disagrees with analytic quadrature bias")
        results.append(dict(panels=panels,uniform=methods[0],alternating=methods[1],
                            signed_difference_N_s_per_m=residual))
    return dict(exact_impulse_N_s_per_m=exact,rows=results)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(measure(),indent=2,allow_nan=False))
