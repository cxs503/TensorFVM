"""Verify both orientations of an interface parallel to a pressure strip."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import torch

from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def measure():
    rows = []
    half = Fraction(1, 2)
    for width in (0., 1., .125, 1.e-12, 2.**-56):
        solver = make_hysing_solver(2, 8, "plic", pressure_link_width=width)
        w = Fraction(width)
        for axis in (0, 1):
            for fraction in sorted({.5, .5+.25*width, .5-.25*width}):
                # Exact overlap on a unit-height cell for the represented inputs.
                f = Fraction(fraction)
                filled = min(Fraction(1),max(Fraction(0),(f-half)/w+half)) if w else half
                for reverse in (False, True):
                    alpha = torch.zeros_like(solver.alpha)
                    layers = alpha if axis == 0 else alpha.T
                    i = len(layers)//2
                    layers[:i] = 1.
                    layers[i] = fraction
                    solver.set_alpha(1.-alpha if reverse else alpha)
                    expected = 1.-float(filled) if reverse else float(filled)
                    # The tested face joins equal fractions along the interface.
                    face = solver._projection_face_densities()[axis]
                    line = face[i] if axis == 0 else face[:,i]
                    density = float(line[len(line)//2])
                    analytic = 1000.*expected+1.*(1.-expected)
                    rows.append(dict(width=width,axis=axis,liquid_below_or_left=not reverse,
                                     lower_or_left_fraction=fraction,expected_liquid_fraction=expected,
                                     analytic_density_kg_m3=analytic,computed_density_kg_m3=density,
                                     error_kg_m3=density-analytic))
    return rows


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    rows=measure()
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare
        compare(rows,json.loads(args.check_against.read_text()))
    print(json.dumps(rows,indent=2,allow_nan=False))
