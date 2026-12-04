"""Recover initial gas moments from nested fractions on three published Case 2 contours."""
import argparse
import json
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import SOURCE, records
from scripts.verify_hysing_reference_grid import SKIRT_CUT_M, cell_fractions, polygon_cell_moments
from tensorfvm.vof_plic import (centroid_band_normal, fit_nested_band_moments,
                                reconstruct_gas_moments, restrict_centered_moments)


def measure(directory):
    rows = []
    for group, _, polygons, hashes in records(directory, 2):
        for n in (16, 24, 32):
            h = .5/n
            nx, ny = 2*n, 4*n
            coarse, exact = polygon_cell_moments(polygons, nx, ny, h, h)
            cut = round(SKIRT_CUT_M/h)
            for refinement in (2, 4):
                child = cell_fractions(polygons, nx*refinement, ny*refinement, h/refinement, h/refinement)
                zero = child.new_zeros((*child.shape, 2))
                factors = (refinement, refinement)
                area, uniform = restrict_centered_moments(child, zero, factors)
                error = (area-coarse).abs().max().item()
                if error > 1.e-11:
                    raise ArithmeticError("child areas do not recover parent polygon coverage")
                fallback = torch.zeros_like(uniform)
                fallback[..., 0] = 1.
                normal, _ = centroid_band_normal(area, uniform, fallback)
                _, band, residual = fit_nested_band_moments(child, normal)
                _, plane = restrict_centered_moments(child, reconstruct_gas_moments(1.-child, method='elvira'), factors)
                methods = {}
                for method, m in (('uniform', uniform), ('elvira', plane), ('centroid_band', band)):
                    delta = (m-exact).norm(dim=-1)
                    methods[method] = {}
                    for region, stop in (('skirt', cut), ('full', ny)):
                        # Each moment is cell area fraction times the local centroid.
                        methods[method][region] = dict(
                            area_weighted_centroid_error_mm=1000*h*(delta[:stop].sum()/coarse[:stop].sum()).item(),
                            max_unit_cell_moment_error=delta[:stop].max().item())
                rows.append(dict(group=group, cells_per_diameter=n, refinement=refinement,
                                 gas_below_cut_cm2=coarse[:cut].sum().item()*h*h*1.e4,
                                 max_parent_fraction_difference=error, max_child_fit_rms=residual[:cut].max().item(),
                                 methods=methods, reference_sha256=hashes))
    return dict(source=SOURCE, skirt_ceiling_m=SKIRT_CUT_M, cases=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--check-against', type=Path)
    args = p.parse_args()
    result = measure(args.directory)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
