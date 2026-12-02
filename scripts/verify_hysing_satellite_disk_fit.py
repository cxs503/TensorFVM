"""Measure how well grid fractions and first moments distinguish a TP2D satellite from a disk."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from tensorfvm.vof_verification.geometry import circle_alpha, circle_cell_moments

if __package__:
    from .verify_hysing_featflow import (
        SOURCE,
        polygon_gas_loop,
        records,
        satellite_offsets,
    )
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from verify_hysing_featflow import (
        SOURCE,
        polygon_gas_loop,
        records,
        satellite_offsets,
    )
    from verify_hysing_reference_grid import polygon_cell_moments


def fit_disk(fraction, moments):
    """Fit a mass-conserving disk centre to square-cell fractions, withholding first moments."""
    ny, nx = fraction.shape
    area = float(fraction.sum())
    radius = math.sqrt(area / math.pi)
    y, x = np.indices((ny, nx)) + 0.5
    start = [np.sum(grid * fraction) / area for grid in (x, y)]

    def residual(centre):
        prediction = circle_alpha(nx, ny, nx, ny, centre, radius)
        return (prediction.numpy() - fraction).ravel()

    fit = least_squares(
        residual,
        start,
        bounds=([radius] * 2, [nx - radius, ny - radius]),
        ftol=1.0e-13,
        xtol=1.0e-13,
        gtol=1.0e-13,
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    _, disk_moments = circle_cell_moments(nx, ny, nx, ny, fit.x, radius)
    moment_error = disk_moments.numpy() - moments
    return dict(
        radius_cells=radius,
        centre_cells=fit.x.tolist(),
        relative_fraction_l1=float(np.abs(fit.fun).sum() / area),
        centred_moment_l1_cells=float(
            np.linalg.norm(moment_error, axis=-1).sum() / area
        ),
        fraction_jacobian_singular_values=np.linalg.svd(
            fit.jac, compute_uv=False
        ).tolist(),
    )


def measure(root, resolutions):
    _, _, outlines, hashes = next(row for row in records(root, 2) if row[0] == "TP2D")
    loops = [polygon_gas_loop(outline) for outline in outlines]
    satellite = satellite_offsets(loops, [])["left"]["reference"]
    polygon = np.array(outlines[loops.index(satellite)])
    polygon -= [satellite["centroid_x_m"], satellite["centroid_y_m"]]
    radius = math.sqrt(satellite["area_m2"] / math.pi)
    theta = np.arange(2048) * (2 * math.pi / 2048)
    circle = radius * np.stack([np.cos(theta), np.sin(theta)], axis=1)
    results = []
    for cpd in resolutions:
        h = 0.5 / cpd
        n = 2 * math.ceil(np.max(np.abs(polygon)) / h + 4)
        for shift in (0.0, 0.25, 0.5):
            centre = n / 2 + shift
            for name, points in (("disk_control", circle), ("tp2d_polygon", polygon)):
                fraction, moments = polygon_cell_moments(
                    [(points / h + centre).tolist()], n, n, 1.0, 1.0
                )
                fit = fit_disk(fraction.numpy(), moments.numpy())
                results.append(
                    dict(
                        cpd=cpd,
                        shift_cells=shift,
                        geometry=name,
                        centre_error_cells=float(
                            np.linalg.norm(np.array(fit["centre_cells"]) - centre)
                        ),
                        **fit,
                    )
                )
    return dict(source=SOURCE, files_sha256=hashes, satellite=satellite, runs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_directory", type=Path)
    parser.add_argument("--cpd", type=int, nargs="+", default=[16, 32, 64, 128])
    args = parser.parse_args()
    if any(n < 1 for n in args.cpd):
        parser.error("resolutions must be positive")
    print(
        json.dumps(measure(args.native_directory, args.cpd), indent=2, allow_nan=False)
    )
