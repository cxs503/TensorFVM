"""Compare a conservative planar transmission solve with piecewise-polynomial pressures."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.verify_oblique_pressure_transmission import cut_fractions
from tensorfvm.planar_pressure import solve_planar_pressure


def exact_face(x, y, axis, h, n, t, origin, rho, degree):
    """Integrate affine accelerations separately on each of the two subsegments."""
    d = (x - origin[0]) * n[0] + (y - origin[1]) * n[1]
    s = (x - origin[0]) * t[0] + (y - origin[1]) * t[1]
    quadratic = degree >= 2
    across = n[1 - axis]
    split = np.clip(-d / across, -h / 2, h / 2) if across else np.zeros_like(d)
    output = np.zeros_like(d)
    for lo, hi in ((-h / 2, split), (split, h / 2)):
        mid = (lo + hi) / 2
        ds = d + mid * across
        ss = s + mid * t[1 - axis]
        mass = np.where(ds <= 0.0, rho[0], rho[1])
        an = 1 + quadratic * (0.4 * ds + 0.3 * ss)
        if degree == 3:
            an += 0.6 * (ds**2 + ((hi - lo) * across) ** 2 / 12)
        at = rho[1] * (1 + quadratic * 0.6 * ss) / mass + quadratic * 0.3 * ds
        output += (hi - lo) / h * (an * n[axis] + at * t[axis])
    return output


def solve(n, ratio, angle, degree, order=1, offset=0.0):
    quadratic = degree >= 2
    h = 1 / n
    y, x = (np.indices((n, n)) + 0.5) * h
    normal = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    normal[abs(normal) < 1e-14] = 0
    tangent = np.array([-normal[1], normal[0]])
    origin = np.array([0.48, 0.53])
    rho = np.array([1000.0, 1000.0 / ratio])
    d = (x - origin[0]) * normal[0] + (y - origin[1]) * normal[1]
    s = (x - origin[0]) * tangent[0] + (y - origin[1]) * tangent[1]
    mass = np.where(d <= 0.0, rho[0], rho[1])
    exact = (
        offset
        - rho[1] * (s + quadratic * 0.3 * s * s)
        - mass * (d + quadratic * (0.2 * d * d + 0.3 * s * d))
    )
    f = cut_fractions(x, y, h, normal, origin)
    source = quadratic * (0.4 + 0.6 * rho[1] * (f / rho[0] + (1 - f) / rho[1]))
    if degree == 3:
        exact -= 0.2 * mass * d**3
        source += 1.2 * d
    outcome = solve_planar_pressure(exact, source, h, origin, normal, rho, order=order)
    ux = exact_face(
        x[:, :-1] + h / 2, y[:, :-1], 0, h, normal, tangent, origin, rho, degree
    )
    vy = exact_face(x[:-1], y[:-1] + h / 2, 1, h, normal, tangent, origin, rho, degree)
    residual = (
        np.diff(outcome.acceleration_x, axis=1)[1:-1]
        + np.diff(outcome.acceleration_y, axis=0)[:, 1:-1]
    ) / h - source[1:-1, 1:-1]
    error = np.r_[
        (outcome.acceleration_x - ux).ravel(), (outcome.acceleration_y - vy).ravel()
    ]
    return dict(
        cells_per_side=n,
        density_ratio=ratio,
        angle_deg=angle,
        degree=degree,
        order=order,
        pressure_rms_Pa=float(np.sqrt(np.mean((outcome.pressure - exact) ** 2))),
        acceleration_rms_m_s2=float(np.sqrt(np.mean(error**2))),
        max_divergence_error_s2=float(np.abs(residual).max()),
    )


def measure():
    return [
        solve(n, ratio, angle, degree, order)
        for ratio in (10, 1000)
        for angle in (0, 30, 45, 60, 90)
        for n in (16, 32, 64)
        for degree in (1, 2, 3)
        for order in (1, 2)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    output = measure()
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare

        compare(output, json.loads(args.check_against.read_text()))
    print(json.dumps(output, indent=2, allow_nan=False))
