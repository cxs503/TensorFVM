"""Verify fixed circular pressure jumps at rest, under buoyancy, and with a radial pressure field."""

import argparse
import json
from pathlib import Path

import numpy as np

from tensorfvm.circular_pressure import (
    project_circular_velocity,
    solve_circular_pressure,
)


def measure():
    rows = []
    for case, gas, sigma in ((1, 100.0, 24.5), (2, 1.0, 1.96)):
        for n in (8, 16, 32, 64):
            h = 0.5 / n
            centre = (0.5, 0.5)
            radius = 0.25
            y, x = (np.indices((4 * n, 2 * n)) + 0.5) * h
            inside = np.hypot(x - centre[0], y - centre[1]) <= radius
            dt = 1e-5
            u = np.zeros((4 * n, 2 * n + 1))
            v = np.zeros((4 * n + 1, 2 * n))
            for gravity in (0.0, 0.98):
                v[1:-1] = -gravity * dt

                def project(tension, scale):
                    return project_circular_velocity(
                        u,
                        v,
                        dt,
                        h,
                        centre,
                        radius,
                        np.array([gas, 1000.0]) / scale,
                        surface_tension=tension / scale,
                    )

                physical = project(sigma, 1.0)
                base = project(0.0, 1.0)
                scaled = project(sigma, 1000.0)
                difference = physical.pressure - base.pressure
                expected = (sigma / radius) * (inside.astype(float) - inside.mean())
                measured = float(difference[inside].mean() - difference[~inside].mean())
                du = max(abs(physical.u - base.u).max(), abs(physical.v - base.v).max())
                rows.append(
                    dict(
                        case=case,
                        cells_per_diameter=n,
                        gravity_m_s2=gravity,
                        sigma_N_m=sigma,
                        expected_jump_Pa=sigma / radius,
                        measured_jump_Pa=measured,
                        jump_field_max_error_Pa=float(abs(difference - expected).max()),
                        max_capillary_velocity_change_m_s=float(du),
                        peak_velocity_m_s=float(
                            max(abs(physical.u).max(), abs(physical.v).max())
                        ),
                        density_unit_restored_pressure_error_Pa=float(
                            abs(physical.pressure - 1000 * scaled.pressure).max()
                        ),
                    )
                )
    # Place the interface through the outer ring: some prescribed pressure
    # samples now carry the gas-side jump. The regular pressure varies in both phases.
    h = 0.04
    y, x = (np.indices((29, 25)) + 0.5) * h
    centre = (0.12, 0.42)
    radius = 0.25
    d2 = (x - centre[0]) ** 2 + (y - centre[1]) ** 2 - radius**2
    inside = d2 <= 0.0
    rho = np.where(inside, 1.0, 1000.0)
    pressure = rho * d2 + inside * 1.96 / radius
    output = solve_circular_pressure(
        pressure,
        np.full_like(y, -4.0),
        h,
        centre,
        radius,
        [1.0, 1000.0],
        surface_tension=1.96,
    )
    ex = -2 * (x[:, :-1] + h / 2 - centre[0])
    ey = -2 * (y[:-1] + h / 2 - centre[1])
    radial = dict(
        rim_inside_samples=int(inside[:, 0].sum()),
        pressure_max_error_Pa=float(abs(output.pressure - pressure).max()),
        face_acceleration_max_error_m_s2=float(
            max(
                abs(output.acceleration_x - ex).max(),
                abs(output.acceleration_y - ey).max(),
            )
        ),
    )
    if (
        radial["rim_inside_samples"] == 0
        or radial["face_acceleration_max_error_m_s2"] > 1e-6
    ):
        raise ValueError(
            "prescribed pressure ring did not reproduce radial transmission"
        )
    for r in rows:
        if (
            abs(r["measured_jump_Pa"] - r["expected_jump_Pa"]) > 1e-9
            or r["max_capillary_velocity_change_m_s"] > 1e-14
        ):
            raise ValueError("constant-tension circular balance failed")
    return dict(hysing=rows, radial=radial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    output = measure()
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare

        compare(output, json.loads(args.check_against.read_text()))
    print(json.dumps(output, indent=2, allow_nan=False))
