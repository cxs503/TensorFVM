"""Translate the original TP2D left satellite by a whole number of grid cells and return it."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from tensorfvm.vof_plic import translate_periodic_moments, translate_periodic_plic

if __package__:
    from .hysing_moment_repair import repair
    from .verify_hysing_featflow import SOURCE, tp2d_left_satellite
    from .verify_hysing_moment_history import plic_moments
    from .verify_hysing_moment_step import trial
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from hysing_moment_repair import repair
    from verify_hysing_featflow import SOURCE, tp2d_left_satellite
    from verify_hysing_moment_history import plic_moments
    from verify_hysing_moment_step import trial
    from verify_hysing_reference_grid import polygon_cell_moments


def translate(points, h, target_shift, model):
    """Compare with the exact shifted area and centred moments at both endpoints."""
    shift = round(target_shift / h)
    if shift < 1 or abs(shift * h - target_shift) > 1.0e-13:
        raise ValueError("translation must span a positive integer number of cells")
    pad = math.ceil(np.abs(points).max() / h) + shift + 5
    n = 2 * pad
    # An offset centre avoids a symmetric initial cut and permits zero boundary flux.
    area, moments = polygon_cell_moments([points / h + pad + 0.25], n, n, 1.0, 1.0)
    gas, m = area.clone(), moments.clone()
    results = {}
    for leg, sign in (("outbound", 1.0), ("returned", -1.0)):
        u = gas.new_full((n, n + 1), sign)
        v = gas.new_full((n + 1, n), sign)
        u[:, [0, -1]] = 0.0
        v[[0, -1], :] = 0.0
        for _ in range(4 * shift):
            if model == "remapped_moments":
                gas, m = translate_periodic_moments(gas, m, 0.25 * sign, 0.25 * sign)
                continue
            if model == "remapped_plic":
                gas = 1.0 - translate_periodic_plic(1.0 - gas, 0.25 * sign, 0.25 * sign)
                continue
            _, _, (gas, target) = trial(
                gas,
                m,
                u,
                v,
                0.25 * h,
                h,
                compare_limiter=True,
                transport_donor_moment=model == "donor_tangent",
            )
            gas = gas.clamp(0.0, 1.0)
            m, _, pending = repair(gas, target, closest=True)
            if pending:
                raise RuntimeError("unresolved moment constraints")
        if model == "remapped_plic":
            m = plic_moments(1.0 - gas)
        offset = shift if sign > 0 else 0
        expected = torch.roll(area, (offset, offset), (0, 1))
        expected_m = torch.roll(moments, (offset, offset), (0, 1))
        results[leg] = dict(
            relative_area_l1=float((gas - expected).abs().sum() / area.sum()),
            centred_moment_l1_cells=float(
                (m - expected_m).norm(dim=-1).sum() / area.sum()
            ),
            relative_mass_drift=float(gas.sum() / area.sum() - 1.0),
            gas_below_half_fraction=float(gas[gas < 0.5].sum() / area.sum()),
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--cpd", type=int, nargs="+", default=[16, 32, 64])
    models = ("centred", "donor_tangent", "remapped_moments", "remapped_plic")
    p.add_argument("--models", choices=models, nargs="+", default=models)
    a = p.parse_args()
    poly, target, hashes = tp2d_left_satellite(a.directory)
    poly = poly - [target["centroid_x_m"], target["centroid_y_m"]]
    runs = {}
    for n in a.cpd:
        if n < 8 or n % 8:
            p.error("use multiples of eight cells per parent diameter")
        runs[n] = {name: translate(poly, 0.5 / n, 0.0625, name) for name in a.models}
    print(
        json.dumps(
            dict(
                source=SOURCE,
                files_sha256=hashes,
                satellite=target,
                shift_per_axis_m=0.0625,
                courant_per_axis=0.25,
                runs=runs,
            ),
            indent=2,
            allow_nan=False,
        )
    )
