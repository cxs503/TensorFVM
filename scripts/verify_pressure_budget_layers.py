"""Compare the native tangential pressure mobility to exact parallel fluid layers."""
import argparse
import json
from fractions import Fraction
from math import isclose, sqrt
from pathlib import Path

import torch

from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def measure():
    rows = []
    for case, gas_density in ((1, 100), (2, 1)):
        for budget in (None, 1., 1.25, 2., 4.):
            solver = make_hysing_solver(case, 8, "plic", pressure_link_width=1.,
                                        pressure_parallel_paths=True, pressure_link_energy_bound=budget)
            for axis in (0, 1):
                for numerator in (1, 2, 4, 6, 7):
                    fraction = Fraction(numerator, 8)
                    layers = torch.zeros_like(solver.alpha)
                    view = layers if axis == 0 else layers.T
                    middle = len(view) // 2
                    view[:middle] = 1.
                    view[middle] = float(fraction)
                    solver.set_alpha(layers)
                    inverse = solver._projection_inverse_density()[axis]
                    tangent = inverse if axis == 0 else inverse.T
                    mobility = float(tangent[middle, tangent.shape[1] // 2])
                    # The layers see the same tangential pressure gradient.
                    exact = float(fraction / 1000 + (1 - fraction) / gas_density)
                    expected = exact
                    if budget is not None:
                        bulk = float(1000 * fraction + gas_density * (1 - fraction))
                        expected = min(exact, (sqrt(budget) + sqrt(budget - 1)) / bulk)
                    if not isclose(mobility, expected, rel_tol=1e-12):
                        raise ValueError((case, axis, fraction, budget, mobility, expected))
                    rows.append(dict(case=case, liquid_fraction=float(fraction), tangent="xy"[axis],
                                     energy_budget=budget, mobility_m3_kg=mobility,
                                     exact_mobility_m3_kg=exact, relative_flux_loss=1 - mobility / exact))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    rows = measure()
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare
        compare(rows, json.loads(args.check_against.read_text()))
    print(json.dumps(rows, indent=2, allow_nan=False))
