"""Check cell-average hydrostatic pressures on flat, partially filled Case 2 rows."""
import argparse
import json
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_matched_state_step import step
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales


def column(offset):
    spacing = .5 / 24
    bottom = torch.arange(96, dtype=torch.float64)
    # A 1 m lower liquid column plus a controlled fraction of one cell.
    filled = (48. + offset - bottom).clamp(0., 1.)
    alpha = filled[:,None].expand(-1,48).contiguous()
    interface = (48.+offset)*spacing
    y = (bottom+.5)*spacing
    # With p=0 at the tank top, integrate the gas column across the entire
    # depth and add the density contrast only below the interface.
    submerged = torch.where(filled == 1., interface-y, .5*spacing*filled.square())
    average = .98*((2.-y) + 999.*submerged)
    center = .98*((2.-y) + 999.*(interface-y).clamp_min(0.))
    return alpha, average[:,None], center[:,None]


def measure(*, verify_initializer=False):
    rows = []
    spacing = .5/24
    for offset in (0., .25, .5, .75):
        alpha, average, center = column(offset)
        for length,velocity,density in ((1.,1.,1.),(.5,.7,1000.),(.37,.43,823.)):
            scale = HysingUnitScales(length,velocity,density)
            fraction,u,v,pressure = step(alpha,scale)
            err = pressure-average
            centered = err-err.mean()
            point_err = pressure-center
            # Adjacent row differences avoid choosing a reference pressure.
            jump = torch.diff(pressure, dim=0) - torch.diff(average, dim=0)
            # At the cut row the average of the kink differs from its midpoint.
            # Removing the global mean leaves (ny-1)/ny of that local difference.
            point_offset = (95./96) * .5 * 999. * .98 * spacing * min(offset,1.-offset)**2
            center_error = (point_err-point_err.mean()).abs().max().item()
            if centered.abs().max() > 1e-8 or abs(center_error-point_offset) > 1e-8:
                raise ArithmeticError("pressure disagrees with the analytic hydrostatic column")
            if max(u.abs().max(), v.abs().max()) > 1e-10 or (fraction-alpha).abs().max() > 1e-12:
                raise ArithmeticError("the resting material interface moved")
            rows.append(dict(interface_offset_cells=offset,unit_scales=[length,velocity,density],
                             cell_average_max_error_Pa=centered.abs().max().item(),
                             center_sample_max_error_Pa=center_error,
                             analytic_center_offset_Pa=point_offset,
                             row_gradient_max_error_Pa_m=(jump.abs().max()/spacing).item(),
                             maximum_velocity_m_s=max(u.abs().max().item(),v.abs().max().item()),
                             liquid_fraction_max_change=(fraction-alpha).abs().max().item()))
            if verify_initializer:
                solver = make_hysing_rt0_solver(2,24,unit_scales=scale,formulation="rt0_capillary",
                        face_curvature="height_circular_resolved_extension",canonical_material_units=True)
                solver.set_alpha(alpha.clone())
                height = (1.+offset*spacing)/length
                solver.initialize_hydrostatic_pressure(height,cell_average=True)
                initial = solver.p*(density*velocity**2)
                absolute = (initial-average).abs().max().item()
                difference = pressure-initial
                change = (difference-difference.mean()).abs().max().item()
                if max(absolute,change) > 1e-8:
                    raise ArithmeticError("analytic average initialization or RT0 equilibrium changed")
                rows[-1].update(initial_average_max_error_Pa=absolute, projected_minus_initial_max_centered_Pa=change)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-against",type=Path)
    p.add_argument("--verify-initializer",action="store_true")
    args = p.parse_args()
    rows = measure(verify_initializer=args.verify_initializer)
    if args.check_against:
        compare(rows,json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows,indent=2,allow_nan=False))
