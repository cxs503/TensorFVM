"""Track tangential momentum on both MAC placements across a moving material discontinuity."""

import argparse
import json
import math

import numpy as np
import torch

from tensorfvm.two_phase_solver import dual_donor_increment


def interval_overlap(coords, h, left, right):
    return (np.minimum(coords + h, right) - np.maximum(coords, left)).clip(0.0, h)


def swept_faces(edges, h, normal, tangent, speed, cross_speed, dt):
    """Space-time fraction of each face covered by a translating rectangle."""
    # Per normal face, gas is present only between these two crossing times.
    if speed == 0.0:
        return np.zeros((len(edges) - 1, len(edges)))
    t0, t1 = [(edges - bound) / speed for bound in normal]
    start = np.minimum(t0, t1).clip(0.0, dt)
    end = np.maximum(t0, t1).clip(0.0, dt)
    cells = edges[:-1]
    # The tangential overlap is affine between crossings of a rectangle edge
    # and a cell edge. Its trapezoidal integral on each such interval is exact.
    knots = [
        np.broadcast_to(t[:, None], (len(edges), len(cells))) for t in (start, end)
    ]
    if cross_speed != 0.0:
        for bound in tangent:
            for edge in (cells, edges[1:]):
                knots.append(
                    np.clip(
                        (edge[None, :] - bound) / cross_speed,
                        start[:, None],
                        end[:, None],
                    )
                )
    times = np.sort(np.stack(knots), axis=0)
    widths = interval_overlap(
        cells[None, None, :],
        h,
        tangent[0] + cross_speed * times,
        tangent[1] + cross_speed * times,
    )
    return (0.5 * (widths[1:] + widths[:-1]) * np.diff(times, axis=0)).sum(axis=0).T / (
        dt * h
    )


def run(n, angle, ratio, component):
    h = 1.0 / n
    ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    duration = 0.13
    steps = math.ceil(duration * (abs(ux) + abs(uy)) / (0.4 * h))
    dt = duration / steps
    edges = np.arange(n + 1) * h

    def geometry(t):
        x = (0.357 + ux * t, 0.583 + ux * t)
        y = (0.384 + uy * t, 0.601 + uy * t)
        gx = interval_overlap(edges[:-1], h, *x) / h
        gy = interval_overlap(edges[:-1], h, *y) / h
        return x, y, torch.from_numpy(gy[:, None] * gx[None, :])

    def average(cells):
        return (
            0.5 * (cells[:, :-1] + cells[:, 1:])
            if component == 1
            else 0.5 * (cells[:-1] + cells[1:])
        )

    def density(fraction):
        return fraction + ratio * (1.0 - fraction)

    def exact(fraction):
        # Light material carries a unit marker, dense material carries zero.
        # The observed velocity is momentum divided by the MAC dual mass.
        return average(fraction) / average(density(fraction))

    _, _, gas = geometry(0.0)
    interior = (
        (slice(None), slice(1, -1)) if component == 1 else (slice(1, -1), slice(None))
    )
    shape = (n, n + 1) if component == 1 else (n + 1, n)
    modes = ("donor", "axis_corrected", "unsplit_fct", "bounded_fct")
    fields = {mode: torch.zeros(shape, dtype=torch.float64) for mode in modes}
    for field in fields.values():
        field[interior] = exact(gas)
    peak_residual = 0.0
    extrema = {mode: [0.0, 1.0] for mode in modes}
    for step in range(steps):
        x, y, _ = geometry(step * dt)
        gas_x = torch.from_numpy(swept_faces(edges, h, x, y, ux, uy, dt)) * (
            ux * dt / h
        )
        gas_y = torch.from_numpy(swept_faces(edges, h, y, x, uy, ux, dt).T) * (
            uy * dt / h
        )
        mx = ratio * (ux * dt / h - gas_x) + gas_x
        my = ratio * (uy * dt / h - gas_y) + gas_y
        _, _, new_gas = geometry((step + 1) * dt)
        peak_residual = max(
            peak_residual,
            float((new_gas - gas + gas_x.diff(dim=1) + gas_y.diff(dim=0)).abs().max()),
        )
        rho = average(density(new_gas))
        for mode, field in fields.items():
            field[interior] += dual_donor_increment(
                field,
                component,
                mx,
                my,
                rho,
                corrected=mode == "axis_corrected",
                multidimensional=mode in ("unsplit_fct", "bounded_fct"),
                throughflow=mode == "bounded_fct",
            )
            extrema[mode][0] = min(extrema[mode][0], float(field.min()))
            extrema[mode][1] = max(extrema[mode][1], float(field.max()))
        gas = new_gas
    target = exact(gas)
    momentum = average(gas)
    methods = {}
    for mode, field in fields.items():
        diff = field[interior] * rho - momentum
        methods[mode] = dict(
            relative_momentum_l1=float(diff.abs().sum() / momentum.sum()),
            relative_total_momentum_change=float(diff.sum() / momentum.sum()),
            max_velocity_error=float((field[interior] - target).abs().max()),
            minimum_over_run=extrema[mode][0],
            maximum_over_run=extrema[mode][1],
        )
    return dict(
        cells=n,
        angle_deg=angle,
        density_ratio=ratio,
        component=component,
        steps=steps,
        max_gas_balance_residual=peak_residual,
        methods=methods,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells", type=int, nargs="+", default=[24, 48, 96])
    p.add_argument("--angles", type=float, nargs="+", default=[0.0, 31.0, -42.0])
    p.add_argument("--ratios", type=float, nargs="+", default=[1.0, 1000.0])
    args = p.parse_args()
    if (
        min(args.cells) < 8
        or not all(math.isfinite(r) and r >= 1.0 for r in args.ratios)
        or not all(math.isfinite(a) for a in args.angles)
    ):
        p.error("use at least eight cells, density ratios >= 1, and finite angles")
    print(
        json.dumps(
            [
                run(n, a, r, c)
                for n in args.cells
                for a in args.angles
                for r in args.ratios
                for c in (0, 1)
            ],
            indent=2,
            allow_nan=False,
        )
    )
