"""Rotate and return the native left satellite using area-preserving shears on a local grid."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from tensorfvm.vof_plic import advect_plic, rotate_periodic_moments

if __package__:
    from .verify_hysing_featflow import SOURCE, tp2d_left_satellite
    from .verify_hysing_moment_history import plic_moments
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from verify_hysing_featflow import SOURCE, tp2d_left_satellite
    from verify_hysing_moment_history import plic_moments
    from verify_hysing_reference_grid import polygon_cell_moments


def rotate(points, h, centre_offset, angle, method):
    """Use three affine shears per rotation and clip the rigidly rotated polygon independently."""
    if method not in ("moments", "plic", "uniform_residual"):
        raise ValueError("unknown rotation method")
    theta = math.radians(angle)
    if not 0.0 < theta <= math.pi / 2:
        raise ValueError("choose a rotation between zero and 90 degrees")
    relative = points / h + centre_offset / h
    radius = np.linalg.norm(relative, axis=1).max()
    half = math.ceil(radius * (1 + math.tan(theta / 2))) + 7
    n = 2 * half
    pivot = half + 0.25
    initial = relative + pivot
    gas, m = polygon_cell_moments([initial], n, n, 1.0, 1.0)
    initial_mass = gas.sum()
    grid = torch.arange(n + 1, dtype=gas.dtype) - pivot
    stages = []
    for sign in (1.0, -1.0):
        previous = gas
        ledger = {}
        if method != "plic":
            gas, m = rotate_periodic_moments(
                gas, m, sign * theta, (pivot, pivot), flux_ledger=ledger, uniform_residual=method=="uniform_residual"
            )
            steps = ledger["shear_steps"]
        else:
            k = -math.tan(sign * theta / 2)
            steps = 0
            ledger = {
                "gas_flux_x": gas.new_zeros((n, n + 1)),
                "gas_flux_y": gas.new_zeros((n + 1, n)),
            }
            for axis, slope in ((1, k), (0, math.sin(sign * theta)), (1, k)):
                displacement = slope * grid
                count = max(1, math.ceil(float(displacement.abs().max()) / 0.75))
                d = displacement / count
                endpoints = torch.stack((d[:-1], d[1:]), dim=-1)
                u = gas.new_zeros((n, n + 1, 2))
                v = gas.new_zeros((n + 1, n, 2))
                if axis == 1:
                    u[:] = endpoints[:, None, :]
                else:
                    v[:] = endpoints[None, :, :]
                for _ in range(count):
                    step = {}
                    gas = 1.0 - advect_plic(
                        1.0 - gas,
                        u,
                        v,
                        1.0,
                        1.0,
                        1.0,
                        linear_face_flux=True,
                        conservative_bounds=True,
                        split_compression=True,
                        flux_ledger=step,
                    )
                    for key in ledger:
                        ledger[key] += step[key]
                steps += count
        balance = (
            gas
            - previous
            + ledger["gas_flux_x"].diff(dim=1)
            + ledger["gas_flux_y"].diff(dim=0)
        )
        if sign > 0:
            c, s = math.cos(theta), math.sin(theta)
            exact_points = relative @ np.array([[c, s], [-s, c]]) + pivot
        else:
            exact_points = initial
        exact, em = polygon_cell_moments([exact_points], n, n, 1.0, 1.0)
        first = m if method != "plic" else plic_moments(1.0 - gas)
        y, x = torch.meshgrid(grid[:-1] + 0.5, grid[:-1] + 0.5, indexing="ij")
        xy = torch.stack((x, y), dim=-1)
        centroid = (gas[..., None] * xy + first).sum((0, 1)) / gas.sum()
        target = (exact[..., None] * xy + em).sum((0, 1)) / exact.sum()
        stages.append(
            dict(
                stage="rotated" if sign > 0 else "returned",
                steps=steps,
                relative_area_l1=float((gas - exact).abs().sum() / initial_mass),
                relative_mass_drift=float(gas.sum() / initial_mass - 1.0),
                centroid_error_m=((centroid - target) * h).tolist(),
                max_cell_balance_error=float(balance.abs().max()),
                boundary_gas_fraction=float(
                    torch.stack(
                        (gas[0].max(), gas[-1].max(), gas[:, 0].max(), gas[:, -1].max())
                    ).max()
                ),
            )
        )
    return stages


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--cpd", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--angle", type=float, default=30.0)
    p.add_argument("--uniform-residual",action="store_true",help="also compare a uniform residual density in mixed cells")
    a = p.parse_args()
    if any(n < 1 for n in a.cpd):
        p.error("use positive resolutions")
    poly, sat, hashes = tp2d_left_satellite(a.directory)
    relative = poly - [sat["centroid_x_m"], sat["centroid_y_m"]]
    radius = math.sqrt(sat["area_m2"] / math.pi)
    offset = np.array([radius, -radius / 2])
    runs = {
        n: {
            m: rotate(relative, 0.5 / n, offset, a.angle, m)
            for m in (("plic","moments","uniform_residual") if a.uniform_residual else ("plic","moments"))
        }
        for n in a.cpd
    }
    print(
        json.dumps(
            dict(
                source=SOURCE,
                files_sha256=hashes,
                satellite=sat,
                initial_centroid_from_pivot_m=offset.tolist(),
                angle_deg=a.angle,
                runs=runs,
            ),
            indent=2,
            allow_nan=False,
        )
    )
