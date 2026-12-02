"""Compare one limited moment-transport step with exact affine motion of a native polygon."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import expm
import torch

if __package__:
    from .verify_hysing_moment_feedback import advance_phase_moments
    from .verify_hysing_featflow import SOURCE, tp2d_left_satellite
    from .verify_hysing_moment_step import trial
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from verify_hysing_moment_feedback import advance_phase_moments
    from verify_hysing_featflow import SOURCE, tp2d_left_satellite
    from verify_hysing_moment_step import trial
    from verify_hysing_reference_grid import polygon_cell_moments


def measure(points, h, gradient, subcycles=None):
    """Use the matrix exponential for the exact isochoric map about the local grid centre."""
    half = math.ceil(abs(points).max() / h) + 5
    n = 2 * half
    pivot = (half + 0.25) * h
    vertices = points + pivot
    gas, m = polygon_cell_moments([vertices], n, n, h, h)
    edge = torch.arange(n + 1, dtype=gas.dtype) * h - pivot
    cell = 0.5 * (edge[1:] + edge[:-1])
    u = gradient[0, 0] * edge[None, :] + gradient[0, 1] * cell[:, None]
    v = gradient[1, 0] * cell[None, :] + gradient[1, 1] * edge[:, None]
    dt = (
        0.35
        * h
        / (
            max(abs(edge[0].item()), abs(edge[-1].item()))
            * max(np.abs(gradient).sum(axis=1))
        )
    )
    x, y = torch.meshgrid(cell, cell, indexing="xy")
    exact, em = polygon_cell_moments(
        [points @ expm(dt * gradient).T + pivot], n, n, h, h
    )
    results = {}
    for name, faces, source in (("normal_linear", False, False), ("faces_only", True, False),
                                ("source_only", False, True), ("affine", True, True)):
        if subcycles is None:
            _, _, (new, first) = trial(
                gas, m, u, v, dt, h, compare_limiter=True, affine_faces=faces, affine_source=source
            )
        else:
            new, first, transfers = advance_phase_moments(
                gas, m, u, v, dt, h, subcycles, affine_faces=faces, affine_source=source
            )
        centroid_bias = torch.stack(
            [
                (pos * (new - exact) + h * (first[..., i] - em[..., i])).sum()
                / gas.sum()
                for i, pos in enumerate((x, y))
            ]
        )
        results[name] = dict(
            relative_area_l1=float((new - exact).abs().sum() / gas.sum()),
            centred_moment_l1_cells=float((first - em).norm(dim=-1).sum() / gas.sum()),
            centroid_bias_m=centroid_bias.tolist(),
            relative_mass_drift=float(new.sum() / gas.sum() - 1.0),
        )
        if subcycles is not None:
            balance = new - gas + transfers[1].diff(dim=1) + transfers[0].diff(dim=0)
            results[name]["max_cell_flux_residual"] = float(balance.abs().max())
    return dict(h_m=h, dt_s=dt, gradient_per_s=gradient.tolist(), methods=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--cpd", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--subcycles", type=int, help="repair after each substep and measure integrated flux closure")
    a = p.parse_args()
    if a.subcycles is not None and a.subcycles < 1:
        p.error("use at least one phase substep")
    if any(n < 1 for n in a.cpd):
        p.error("use positive grid resolutions")
    poly, sat, hashes = tp2d_left_satellite(a.directory)
    radius = math.sqrt(sat["area_m2"] / math.pi)
    pts = (
        poly
        - [sat["centroid_x_m"], sat["centroid_y_m"]]
        + np.array([radius, -radius / 2])
    )
    flows = {
        "shear": [[0.0, 1.0], [0.0, 0.0]],
        "rotation": [[0.0, -1.0], [1.0, 0.0]],
        "strain": [[0.5, 1.0], [0.25, -0.5]],
    }
    runs = {
        n: {k: measure(pts, 0.5 / n, np.array(g), a.subcycles) for k, g in flows.items()}
        for n in a.cpd
    }
    print(
        json.dumps(
            dict(source=SOURCE, files_sha256=hashes, satellite=sat, runs=runs, **({"subcycles": a.subcycles} if a.subcycles else {})),
            indent=2,
            allow_nan=False,
        )
    )
