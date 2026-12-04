"""Compare Case 2 rest-start pressure with an embedded horizontal gas film."""
import argparse
import json
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_matched_state_step import step
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales


def column(lower, upper):
    """Integrate the hydrostatic head by trapezoids split at both interfaces."""
    h = .5 / 24
    levels = [lower * h, upper * h]
    liquid = []
    pressure = []

    def head(y):
        gas_depth = max(0., levels[1] - max(y, levels[0]))
        return .98 * (1000. * (2. - y - gas_depth) + gas_depth)

    for j in range(96):
        bottom, top = j * h, (j + 1) * h
        cuts = [bottom, *(y for y in levels if bottom < y < top), top]
        pressure.append(sum((head(a) + head(b)) * (b - a) / (2 * h)
                            for a, b in zip(cuts, cuts[1:])))
        liquid.append(1. - max(0., min(j + 1, upper) - max(j, lower)))
    alpha = torch.tensor(liquid, dtype=torch.float64)[:, None].expand(-1, 48).contiguous()
    return alpha, torch.tensor(pressure, dtype=torch.float64)[:, None]


def measure(verify_initializer=False):
    rows = []
    for lower, upper in [(42.25, 52.75), (48., 48.25), (48.375, 48.625), (48.75, 49.)]:
        alpha, exact = column(lower, upper)
        for units in [(1., 1., 1.), (.5, .7, 1000.)]:
            fraction, u, v, pressure = step(alpha, HysingUnitScales(*units))
            error = pressure - exact
            centered = error - error.mean()
            rows.append(dict(bottom_cells=lower, top_cells=upper, base_units=list(units),
                             maximum_centered_pressure_error_Pa=centered.abs().max().item(),
                             row48_centered_error_Pa=centered[48].mean().item(),
                             row48_reference_Pa=exact[48, 0].item(),
                             row48_solver_minus_domain_mean_Pa=(pressure[48].mean()-pressure.mean()).item(),
                             maximum_velocity_m_s=max(u.abs().max().item(), v.abs().max().item()),
                             maximum_fraction_change=(fraction-alpha).abs().max().item()))
            if verify_initializer:
                from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver

                scale = HysingUnitScales(*units)
                solver = make_hysing_rt0_solver(2, 24, unit_scales=scale,
                        formulation="rt0_capillary", canonical_material_units=True,
                        face_curvature="height_circular_resolved_extension")
                solver.set_alpha(alpha.clone())
                solver.initialize_layered_hydrostatic_pressure([(lower * solver.dy, upper * solver.dy)])
                restored = solver.p * (scale.density_kg_m3 * scale.velocity_m_s**2)
                initial_error = (restored - exact).abs().max().item()
                if initial_error > 1e-8:
                    raise ArithmeticError("initialized pressure disagrees with split quadrature")
                rows[-1]["absolute_initial_pressure_error_Pa"] = initial_error
    # Translating a film of fixed thickness changes the row-average head by
    # density contrast times gravity times thickness times translation / dy.
    exact_span = 999. * .98 * (.5 / 24) * .25 * .75
    for offset in range(2):
        resolved, low, middle, high = rows[offset::2]
        if resolved['maximum_centered_pressure_error_Pa'] > 1e-8:
            raise ArithmeticError("resolved gas film disagrees with split quadrature")
        span = low['row48_reference_Pa'] - high['row48_reference_Pa']
        if abs(span - exact_span) > 1e-9:
            raise ArithmeticError("translated-film head differs from its analytic moment")
        simulated = [r['row48_solver_minus_domain_mean_Pa'] for r in (low, middle, high)]
        if max(simulated) - min(simulated) > 1e-9:
            raise ArithmeticError("identical volume fractions gave different pressures")
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-against', type=Path)
    parser.add_argument('--verify-initializer', action='store_true')
    args = parser.parse_args()
    rows = measure(args.verify_initializer)
    if args.check_against:
        compare(rows, json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows, indent=2, allow_nan=False))
