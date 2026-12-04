"""Measure prescribed translation of published Hysing contours with competing initial moments."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import SOURCE, records
from scripts.verify_hysing_reference_grid import SKIRT_CUT_M, cell_fractions, polygon_cell_moments
from tensorfvm.vof_plic import (centroid_band_normal, fit_nested_band_moments, reconstruct_gas_moments,
                                restrict_centered_moments, translate_periodic_moments)


def measure(directory):
    shift = np.array([.004, -.003])
    rows = []
    for group, _, polygons, hashes in records(directory, 2):
        moved = [np.asarray(poly) + shift for poly in polygons]
        for n in (16, 24, 32):
            h = .5/n
            nx, ny = 2*n, 4*n
            cut = round(SKIRT_CUT_M/h)
            coarse, exact_m = polygon_cell_moments(polygons, nx, ny, h, h)
            exact = cell_fractions(moved, nx, ny, h, h)
            if abs((coarse.sum()-exact.sum()).item())*h*h > 1e-12:
                raise ArithmeticError("translation reference failed area conservation")
            child = cell_fractions(polygons, nx*4, ny*4, h/4, h/4)
            zero = child.new_zeros((*child.shape, 2))
            area, uniform = restrict_centered_moments(child, zero, (4, 4))
            fallback = torch.zeros_like(uniform)
            fallback[..., 0] = 1.
            normal, _ = centroid_band_normal(area, uniform, fallback)
            _, band, _ = fit_nested_band_moments(child, normal)
            _, plane = restrict_centered_moments(child, reconstruct_gas_moments(1.-child, method='elvira'), (4, 4))
            methods = {}
            for method, f, m in (('uniform', area, uniform), ('elvira', area, plane),
                                 ('centroid_band', area, band), ('polygon_moments', coarse, exact_m)):
                result, _ = translate_periodic_moments(f, m, *(shift/h))
                delta = result-exact
                methods[method] = dict(full_l1_cm2=delta.abs().sum().item()*h*h*1.e4,
                                       skirt_l1_cm2=delta[:cut].abs().sum().item()*h*h*1.e4,
                                       skirt_signed_cm2=delta[:cut].sum().item()*h*h*1.e4,
                                       mass_drift_cm2=(result-f).sum().item()*h*h*1.e4)
            rows.append(dict(group=group, cells_per_diameter=n, reference_sha256=hashes,
                             final_skirt_cm2=exact[:cut].sum().item()*h*h*1.e4, methods=methods))
    return dict(source=SOURCE, displacement_m=shift.tolist(), skirt_ceiling_m=SKIRT_CUT_M, cases=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--check-against', type=Path)
    args = p.parse_args()
    result = measure(args.directory)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
