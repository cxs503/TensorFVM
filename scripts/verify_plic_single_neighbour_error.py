"""Compare ELVIRA residual norms against known planes with one perturbed neighbour."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.vof_plic import reconstruct


def fractions(angle, crossing):
    """CDF of a weighted sum of two unit-square coordinates, translated per cell."""
    nx, ny = math.cos(angle), math.sin(angle)
    grid = torch.arange(-2, 3, dtype=torch.float64)
    threshold = crossing*(nx+ny) - nx*grid - ny*grid[:, None]
    area = (threshold.clamp_min(0.).square() - (threshold-nx).clamp_min(0.).square()
            - (threshold-ny).clamp_min(0.).square()) / (2.*nx*ny)
    return torch.where(threshold >= nx+ny, 1., area.clamp(0., 1.))


def measure():
    rows = []
    for magnitude in (0., .05, .2):
        errors = {"elvira": [], "elvira_l1": []}
        for degrees in (15, 30, 45, 60, 75):
            angle = math.radians(degrees)
            for crossing in (.25, .5, .75):
                plane = fractions(angle, crossing)
                perturbations = [(0, 0, 0.)] if magnitude == 0. else [
                    (i, j, delta) for i in (-1, 0, 1) for j in (-1, 0, 1)
                    if i or j for delta in (-magnitude, magnitude)
                    if 0. <= float(plane[2+i, 2+j])+delta <= 1.]
                for i, j, delta in perturbations:
                    field = plane.clone()
                    field[2+i, 2+j] += delta
                    for method, values in errors.items():
                        normal, _ = reconstruct(field, method=method)
                        x, y = normal[2, 2].tolist()
                        values.append(abs(math.degrees(math.atan2(y, x))-degrees))
        stats = {name: dict(rms_deg=math.sqrt(sum(e*e for e in es)/len(es)), max_deg=max(es))
                 for name, es in errors.items()}
        if magnitude == 0. and any(v['max_deg'] > 1.e-10 for v in stats.values()):
            raise ArithmeticError("an unperturbed plane lost its exact normal")
        rows.append(dict(neighbour_fraction_change=magnitude, stencils=len(errors["elvira"]), errors=stats))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure()
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
