"""Verify MAC momentum-advection accuracy under velocity-unit changes."""
import argparse
import json
from pathlib import Path

import torch

from tensorfvm.two_phase_solver import GridConfig, TwoPhaseConfig, TwoPhaseSolver


def measure():
    rows = []
    for n in (16, 32, 64):
        cfg = TwoPhaseConfig(enabled=True, momentum_advection=True, momentum_advection_scheme="limited2")
        solver = TwoPhaseSolver(GridConfig(nx=n, ny=n, length=1., height=1.), cfg)
        x = torch.arange(n+1, dtype=solver.u.dtype)*solver.dx
        profile = (1.+x)**3
        # Interior faces with a full two-neighbour stencil in the axial direction.
        exact = 3.*(1.+x[2:-2])**5
        for sign in (-1, 1):
            for unit in (1., .7, 2.**112):
                solver.u[:] = sign*profile[None,:]/unit
                solver.v[:] = -sign*profile[:,None]/unit
                fields = []
                for order in (1, 2):
                    ax, ay = solver._advective_accel(order)
                    fields.append(torch.stack((ax[0,1:-1], ay[1:-1,0]))*unit**2)
                if unit == 1.:
                    native = fields[1].clone()
                rows.append(dict(cells=n, sign_u=sign, speed_base_m_s=unit,
                                 upwind_error_m_s2=float((fields[0]-exact).abs().max()),
                                 limited_error_m_s2=float((fields[1]-exact).abs().max()),
                                 restored_minus_native_max_m_s2=float((fields[1]-native).abs().max())))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    rows = measure()
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare
        compare(rows, json.loads(args.check_against.read_text()))
    print(json.dumps(rows, indent=2, allow_nan=False))
