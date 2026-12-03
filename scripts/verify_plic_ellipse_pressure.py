"""Recover a pressure field through an elliptical interface from cell liquid fractions alone."""

import argparse
import json
from pathlib import Path

import numpy as np

from tensorfvm.plic_pressure import solve_plic_pressure
from tensorfvm.vof_verification.geometry import disk_rect_area


def ellipse(n, a, b):
    h = 1 / n
    y, x = (np.indices((n, n)) + 0.5) * h
    dx = (x - 0.481) / a
    dy = (y - 0.523) / b
    radial = np.hypot(dx, dy)
    gas = (radial <= 1.0).astype(float)
    hx, hy = 0.5 * h / a, 0.5 * h / b
    for j, i in zip(*np.where(abs(radial - 1.0) <= np.hypot(hx, hy))):
        gas[j, i] = (
            a
            * b
            * disk_rect_area(
                0, 0, 1, dx[j, i] - hx, dx[j, i] + hx, dy[j, i] - hy, dy[j, i] + hy
            )
            / h**2
        )
    if abs(gas.sum() * h**2 - np.pi * a * b) > 1e-12:
        raise ValueError("ellipse area does not match its analytic reference")
    return x, y, dx**2 + dy**2 - 1.0, 1.0 - np.clip(gas, 0.0, 1.0)


def measure():
    rows = []
    for n in (16, 32, 64):
        h = 1 / n
        for a, b in ((0.25, 0.25), (0.31, 0.19), (0.19, 0.31)):
            x, y, d, fraction = ellipse(n, a, b)
            for gas in (100.0, 1.0):
                exact = np.where(d <= 0.0, gas, 1000.0) * d
                source = np.full_like(exact, -2 * (1 / a**2 + 1 / b**2))
                for order in (1, 2):
                    output = solve_plic_pressure(
                        exact, source, h, fraction, [gas, 1000.0], order=order
                    )
                    du = output.acceleration_x + 2 * (x[:, :-1] + h / 2 - 0.481) / a**2
                    dv = output.acceleration_y + 2 * (y[:-1] + h / 2 - 0.523) / b**2
                    residual = (
                        np.diff(output.acceleration_x, axis=1)[1:-1]
                        + np.diff(output.acceleration_y, axis=0)[:, 1:-1]
                    ) / h - source[1:-1, 1:-1]
                    rows.append(
                        dict(
                            cells=n,
                            semiaxes_m=[a, b],
                            density_ratio=1000 / gas,
                            order=order,
                            pressure_rms_Pa=float(
                                np.sqrt(np.mean((output.pressure - exact) ** 2))
                            ),
                            acceleration_rms_m_s2=float(
                                np.sqrt(np.mean(np.r_[du.ravel(), dv.ravel()] ** 2))
                            ),
                            max_divergence_residual_s2=float(abs(residual).max()),
                        )
                    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    rows = measure()
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare

        compare(rows, json.loads(args.check_against.read_text()))
    print(json.dumps(rows, indent=2, allow_nan=False))
