"""Recover a solenoidal vortex from a manufactured continuum pressure impulse."""

import argparse
import json
from pathlib import Path

import numpy as np

from tensorfvm.planar_pressure import project_planar_velocity


def exact_acceleration(x, y, axis, h, normal, origin, densities, order):
    """Analytic polynomial pieces integrated on a face split at all material and support crossings."""
    radius = 0.31
    rx, ry = x - origin[0], y - origin[1]
    along, transverse = (ry, rx) if axis == 0 else (rx, ry)
    depth = rx * normal[0] + ry * normal[1]
    across = normal[1 - axis]
    half = np.full_like(x, 0.5 * h)
    chord = np.sqrt(np.maximum(radius**2 - transverse**2, 0.0))
    cut = -depth / across if across else -half
    points = np.sort(
        np.stack(
            [
                -half,
                np.clip(-along - chord, -half, half),
                np.clip(-along + chord, -half, half),
                np.clip(cut, -half, half),
                half,
            ]
        ),
        axis=0,
    )
    nodes, weights = np.polynomial.legendre.leggauss(order)
    accel = np.zeros_like(x)
    for lower, upper in zip(points[:-1], points[1:]):
        for pos, weight in zip(nodes, weights):
            offset = (lower + upper + (upper - lower) * pos) / 2
            sx = rx + (offset if axis == 1 else 0.0)
            sy = ry + (offset if axis == 0 else 0.0)
            d = sx * normal[0] + sy * normal[1]
            rho = np.where(d <= 0.0, densities[0], densities[1])
            bump = np.maximum(1.0 - (sx * sx + sy * sy) / radius**2, 0.0)
            gradient = -8 * (sx if axis == 0 else sy) * bump**3 / radius**2
            accel -= (
                weight
                * (upper - lower)
                / (2 * h)
                * (normal[axis] * bump**4 + (densities[1] / rho + d) * gradient)
            )
    return accel


def measure(n, ratio, angle):
    h = 1 / n
    dt = 0.025
    origin = np.array([0.48, 0.53])
    normal = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    normal[abs(normal) < 1e-14] = 0.0
    rho = np.array([1000.0, 1000.0 / ratio])
    j, i = np.indices((n + 1, n + 1))
    psi = 0.035 * np.sin(np.pi * i * h) ** 2 * np.sin(np.pi * j * h) ** 2
    psi[[0, -1], :] = 0.0
    psi[:, [0, -1]] = 0.0
    clean = [np.diff(psi, axis=0) / h, -np.diff(psi, axis=1) / h]
    trial = []
    difference = 0.0
    for axis, field in enumerate(clean):
        sy, sx = np.indices(field.shape)
        x = (sx + (0.5 if axis == 1 else 0.0)) * h
        y = (sy + (0.5 if axis == 0 else 0.0)) * h
        exact = exact_acceleration(x, y, axis, h, normal, origin, rho, 5)
        independent = exact_acceleration(x, y, axis, h, normal, origin, rho, 8)
        difference = max(difference, float(np.abs(exact - independent).max()))
        trial.append(field - dt * exact)
    if difference > 1.0e-11:
        raise ValueError("face integration failed the independent quadrature check")
    y, x = (np.indices((n, n)) + 0.5) * h
    rx, ry = x - origin[0], y - origin[1]
    depth = rx * normal[0] + ry * normal[1]
    exact_p = (rho[1] + np.where(depth <= 0, rho[0], rho[1]) * depth) * np.maximum(
        1 - (rx * rx + ry * ry) / 0.31**2, 0.0
    ) ** 4
    exact_p -= exact_p.mean()

    def divergence(u, v):
        return (np.diff(u, axis=1) + np.diff(v, axis=0)) / h

    rows = []
    for order in (1, 2):
        output = project_planar_velocity(
            *trial, dt, h, origin, normal, rho, order=order
        )
        errors = np.r_[(output.u - clean[0]).ravel(), (output.v - clean[1]).ravel()]
        rows.append(
            dict(
                order=order,
                velocity_rms_m_s=float(np.sqrt(np.mean(errors**2))),
                pressure_rms_Pa=float(
                    np.sqrt(np.mean((output.pressure - exact_p) ** 2))
                ),
                max_final_divergence_s=float(
                    np.abs(divergence(output.u, output.v)).max()
                ),
                mean_pressure_Pa=float(output.pressure.mean()),
            )
        )
    return dict(
        cells=n,
        ratio=ratio,
        angle_deg=angle,
        dt_s=dt,
        quadrature_max_change_m_s2=difference,
        max_predictor_divergence_s=float(np.abs(divergence(*trial)).max()),
        runs=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    records = [
        measure(n, ratio, a)
        for ratio in (10, 1000)
        for a in (0, 30, 45, 60, 90)
        for n in (16, 32, 64)
    ]
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare

        compare(records, json.loads(args.check_against.read_text()))
    print(json.dumps(records, indent=2, allow_nan=False))
