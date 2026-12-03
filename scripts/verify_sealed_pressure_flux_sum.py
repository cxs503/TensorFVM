"""Check the sealed ungauged pressure operator against an exact rational face balance."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import torch

from tensorfvm.two_phase_solver import TwoPhaseSolver


def measure():
    ny, nx = 6, 9
    rows = []
    for contrast in (1, 10, 1000):
        y, x = torch.meshgrid(torch.arange(ny), torch.arange(nx), indexing='ij')
        density = 1. + (contrast-1) * ((3*x+7*y) % 17).double() / 16.
        east = 2. / (density[:, :-1] + density[:, 1:])
        north = 2. / (density[:-1, :] + density[1:, :])
        coeff = [torch.zeros_like(density) for _ in range(4)]
        coeff[0][:, :-1], coeff[1][:, 1:] = east, east
        coeff[2][:-1, :], coeff[3][1:, :] = north, north
        for offset in (0., 2.**24, 2.**48):
            q = offset + ((3*x*x - 2*y*y + x*y) % 23).double() / 8.
            # Evaluate the four signed terms per cell in exact arithmetic on
            # the stored inputs, independently of both tensor implementations.
            reference = torch.empty_like(q)
            for j in range(ny):
                for i in range(nx):
                    terms = []
                    for k, (dj, di) in enumerate(((0,1),(0,-1),(1,0),(-1,0))):
                        jj, ii = j+dj, i+di
                        if 0 <= jj < ny and 0 <= ii < nx:
                            jump = Fraction(float(q[j,i])) - Fraction(float(q[jj,ii]))
                            terms.append(Fraction(float(coeff[k][j,i])) * jump)
                    reference[j,i] = float(sum(terms))
            stencil = sum(coeff) * q - TwoPhaseSolver._neighbor_sum(q, coeff)
            flux = TwoPhaseSolver._sealed_pressure_flux_sum(q, east, north)
            rows.append(dict(density_ratio=contrast, common_pressure=offset,
                             stencil_max_error=float((stencil-reference).abs().max()),
                             face_flux_max_error=float((flux-reference).abs().max()),
                             reference_max=float(reference.abs().max())))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-against', type=Path)
    args = p.parse_args()
    data = measure()
    if args.check_against and data != json.loads(args.check_against.read_text()):
        p.exit(1, 'Manufactured pressure operator differs from archive\n')
    print(json.dumps(data, indent=2, allow_nan=False))
