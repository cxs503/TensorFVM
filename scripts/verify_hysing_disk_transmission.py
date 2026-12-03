"""Project the Hysing gravity impulse using a fixed circular transmission interface."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.hysing_initial_potential import interior_solution, interior_acceleration
from scripts.verify_hysing_face_impulse_control import sample_faces
from scripts.verify_hysing_impulse_field import disk_nodes, vector_rms
from scripts.verify_hysing_trace_sampling import liquid_field, staggered_samples
from tensorfvm.circular_pressure import project_circular_velocity
from tensorfvm.rt0_pressure import project_rt0_velocity


def measure(*, from_fractions=False, rt0=False, refinement=1):
    records = []
    dt = 1.0e-5
    theta = (np.arange(256) + 0.5) * 2 * np.pi / 256
    normal = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    tangent = np.stack([-np.sin(theta), np.cos(theta)], axis=-1)
    for case, gas in ((1, 100.0), (2, 1.0)):
        rho = np.array([gas, 1000.0])
        outer, inner = interior_solution(2, gas / 1000.0, 16, 32)
        liquid, exterior_check = liquid_field(outer)

        def gas_field(points):
            return interior_acceleration(*points.T, inner, 0.98)

        exact_jump = (1 - gas / 1000.0) * np.sum(
            (interior_acceleration(*normal.T, inner, 0.98) - np.array([0.0, -0.98]))
            * tangent,
            axis=1,
        )
        regions = {}
        for label, lo, hi in (("core", 0.0, 0.75), ("rim", 0.75, 1.0)):
            x, y, w = disk_nodes(lo, hi, 24, 256)
            regions[label] = x, y, w, interior_acceleration(x, y, inner, 0.98)
        for n in (8, 16, 32, 64):
            if from_fractions or rt0:
                from tensorfvm.plic_pressure import project_plic_velocity
                from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver

                fraction = make_hysing_solver(case, n, "plic", exact_disc=True).alpha
            h = 0.5 / n
            u = np.zeros((4 * n, 2 * n + 1))
            v = np.zeros((4 * n + 1, 2 * n))
            v[1:-1] = -0.98 * dt
            reference_traces = []
            for field, sign in ((gas_field, -1), (liquid, 1)):

                def sampled(layers):
                    return staggered_samples(
                        field, (1 + sign * layers * h / 0.25) * normal, n, sign < 0
                    )

                reference_traces.append(3 * sampled(2) - 2 * sampled(3))
            reference_readout = reference_traces[0] - reference_traces[1]
            for order in ((None,) if rt0 else (1, 2)):

                def solve(density_scale):
                    if rt0:
                        return project_rt0_velocity(u, np.zeros_like(v), dt, h, fraction,
                                                    rho / density_scale, body_acceleration=(0., -0.98), refinement=refinement)
                    if from_fractions:
                        return project_plic_velocity(
                            u, v, dt, h, fraction, rho / density_scale, order=order
                        )
                    return project_circular_velocity(
                        u, v, dt, h, [0.5, 0.5], 0.25, rho / density_scale, order=order
                    )

                result = solve(1.0)
                converted = solve(1000.0)
                faces = result.u / dt, result.v / dt
                errors = {
                    label: vector_rms(sample_faces(faces, x, y, n) - exact, w)
                    for label, (x, y, w, exact) in regions.items()
                }

                def read(distance):
                    points = normal * (1 + distance * h / 0.25)
                    return sample_faces(faces, *points.T, n)

                jump = 3 * (read(-2) - read(2)) - 2 * (read(-3) - read(3))
                errors["normal_jump"] = float(
                    np.sqrt(np.mean(np.sum(jump * normal, axis=1) ** 2))
                )
                errors["tangent_jump"] = float(
                    np.sqrt(np.mean((np.sum(jump * tangent, axis=1) - exact_jump) ** 2))
                )
                for name, direction in (("normal", normal), ("tangent", tangent)):
                    errors[name + "_jump_field"] = float(
                        np.sqrt(
                            np.mean(
                                np.sum((jump - reference_readout) * direction, axis=1)
                                ** 2
                            )
                        )
                    )
                diff = max(
                    np.max(np.abs(result.u - converted.u)),
                    np.max(np.abs(result.v - converted.v)),
                )
                div = (np.diff(result.u, axis=1) + np.diff(result.v, axis=0)) / h
                records.append(
                    dict(
                        **(
                            {"geometry_source": "elvira_fractions"}
                            if from_fractions or rt0
                            else {}
                        ),
                        **({"pressure_refinement": refinement} if refinement > 1 else {}),
                        case=case,
                        cells_per_diameter=n,
                        **({"projection": "rt0"} if rt0 else {"order": order}),
                        dt_s=dt,
                        exterior_reference_check_m_s2=exterior_check,
                        acceleration_rms_error_m_s2=errors,
                        max_divergence_s=float(abs(div).max()),
                        density_unit_velocity_error_m_s=float(diff),
                        density_unit_pressure_error_Pa=float(
                            abs(result.pressure - 1000 * converted.pressure).max()
                        ),
                    )
                )
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-against", type=Path)
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--from-fractions", action="store_true")
    choice.add_argument("--rt0", action="store_true", help="integrate a uniform gravity load in the RT0 mass metric")
    p.add_argument("--refinement", type=int, default=1, help="RT0 pressure subcells per parent axis")
    args = p.parse_args()
    if args.refinement != 1 and not args.rt0:
        p.error("pressure refinement requires --rt0")
    rows = measure(from_fractions=args.from_fractions, rt0=args.rt0, refinement=args.refinement)
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare

        compare(rows, json.loads(args.check_against.read_text()))
    print(json.dumps(rows, indent=2, allow_nan=False))
