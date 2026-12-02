"""Measure bounded dual momentum transport against an obliquely translated material profile."""

import argparse
import json
import math

import numpy as np
import torch
from tensorfvm.two_phase_solver import dual_donor_increment


def run(n, angle, ratio, component=1, material=False):
    h = 1.0 / n
    theta = math.radians(angle)
    ux, uy = math.cos(theta), math.sin(theta)
    end = 0.13
    steps = math.ceil(end * (abs(ux) + abs(uy)) / (0.45 * h))
    dt = end / steps
    y, x = np.indices((n, n), dtype=float)
    x, y = (x + 0.5) * h, (y + 0.5) * h
    mean, amplitude = 0.5 * (1.0 + ratio), 0.5 * (ratio - 1.0)
    k = 2.0 * np.pi

    def density(x, y):
        return mean + amplitude * np.sin(k * (ux * y - uy * x))

    primal = mean + amplitude * np.sinc(h * ux) * np.sinc(h * uy) * np.sin(
        k * (ux * y - uy * x)
    )

    def average(values):
        return (
            0.5 * (values[:, :-1] + values[:, 1:])
            if component == 1
            else 0.5 * (values[:-1] + values[1:])
        )

    mass = average(primal)
    j, i = np.indices((n + 1, n + 1), dtype=float)
    normal = h * (ux * j - uy * i)
    potential = mean * normal - amplitude / k * np.cos(k * normal)
    mx = torch.tensor(np.diff(potential, axis=0) * dt / h**2)
    my = torch.tensor(-np.diff(potential, axis=1) * dt / h**2)

    def reference(time, order):
        nodes, weights = np.polynomial.legendre.leggauss(order)
        integral = np.zeros_like(x)
        for i, wx in zip(nodes, weights):
            for j, wy in zip(nodes, weights):
                xx, yy = x + 0.5 * h * i, y + 0.5 * h * j
                ax, ay = (xx - 0.47 - time * ux) / 0.16, (yy - 0.49 - time * uy) / 0.14
                bump = (
                    np.cos(0.5 * np.pi * np.clip(ax, -1.0, 1.0))
                    * np.cos(0.5 * np.pi * np.clip(ay, -1.0, 1.0))
                ) ** 4
                integral += 0.25 * wx * wy * density(xx, yy) * bump
        return torch.tensor(average(integral) / mass)

    initial = reference(0.0, 8)
    exact = reference(end, 8)
    rho = torch.tensor(mass)
    interior = (
        (slice(None), slice(1, -1)) if component == 1 else (slice(1, -1), slice(None))
    )
    rows = {}
    modes = ["donor", "axis_corrected", "unsplit_fct"]
    if material:
        from tensorfvm.material_momentum import phase_increment

        if ratio == 1.0:
            gas = torch.full_like(torch.from_numpy(primal), 0.5)
            gas_fluxes = 0.5 * mx, 0.5 * my
        else:
            gas = (ratio - torch.from_numpy(primal)) / (ratio - 1.0)
            gas_fluxes = (
                (ratio * ux * dt / h - mx) / (ratio - 1.0),
                (ratio * uy * dt / h - my) / (ratio - 1.0),
            )
        liquid_fluxes = ux * dt / h - gas_fluxes[0], uy * dt / h - gas_fluxes[1]
        modes.append("material")
    for mode in modes:
        field = torch.zeros_like(mx if component == 1 else my)
        field[interior] = initial
        for _ in range(steps):
            if mode == "material":
                field[interior] += phase_increment(
                    field, component, gas, gas, gas_fluxes, liquid_fluxes, 1.0, ratio
                )
            else:
                field[interior] += dual_donor_increment(
                    field,
                    component,
                    mx,
                    my,
                    rho,
                    corrected=mode == "axis_corrected",
                    multidimensional=mode == "unsplit_fct",
                )
        observed = field[interior]
        rows[mode] = dict(
            relative_mass_weighted_l1=float(
                ((observed - exact).abs() * rho).sum() / (exact * rho).sum()
            ),
            max_error=float((observed - exact).abs().max()),
            minimum=float(observed.min()),
            peak=float(observed.max()),
            relative_momentum_change=float(
                ((observed - initial) * rho).sum() / (initial * rho).sum()
            ),
        )
    return dict(
        cells=n,
        angle_deg=angle,
        density_ratio=ratio,
        component=component,
        steps=steps,
        end_time=end,
        reference_quadrature_max_change=float((reference(end, 4) - exact).abs().max()),
        max_mass_flux_divergence=float((mx.diff(dim=1) + my.diff(dim=0)).abs().max()),
        methods=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells", type=int, nargs="+", default=[24, 48, 96])
    p.add_argument("--angles", type=float, nargs="+", default=[0.0, 31.0, -42.0])
    p.add_argument("--density-ratios", type=float, nargs="+", default=[1.0, 1000.0])
    p.add_argument(
        "--material",
        action="store_true",
        help="also transport locally reconstructed material velocities",
    )
    args = p.parse_args()
    if (
        min(args.cells) < 8
        or not all(math.isfinite(a) for a in args.angles)
        or not all(math.isfinite(a) and a >= 1.0 for a in args.density_ratios)
    ):
        p.error(
            "use at least eight cells, finite angles and density ratios of at least one"
        )
    print(
        json.dumps(
            [
                run(n, a, r, c, args.material)
                for n in args.cells
                for a in args.angles
                for r in args.density_ratios
                for c in (0, 1)
            ],
            indent=2,
            allow_nan=False,
        )
    )
