"""Transport a two-speed material contact with the nonuniform geometric shear fluxes."""

import argparse
import json
import math

import numpy as np
import torch
from tensorfvm.material_momentum import (
    dual_average,
    phase_increment,
    periodic_phase_increment,
)
from tensorfvm.vof_plic import shear_periodic_moments

if __package__:
    from .verify_plic_band_transport import reference
    from .verify_plic_moment_shear import sheared_reference
else:
    from verify_plic_band_transport import reference
    from verify_plic_moment_shear import sheared_reference


def run(cells, axis, density_ratio, opposed, *, velocity_unit=1., relative_momentum=False):
    if not math.isfinite(velocity_unit) or velocity_unit <= 0.:
        raise ValueError("velocity unit must be finite and positive")
    direction, width = (2, -1), 0.25 * cells
    area, moments, _ = reference(cells, direction, width, (0.0, 0.0))
    edges = (
        np.where(np.arange(cells + 1) % 2 == 0, -0.375, 0.625)
        if opposed
        else 0.65 * np.sin(2 * np.pi * np.arange(cells + 1) / cells)
    )
    exact, _ = sheared_reference(cells, direction, width, edges, axis)
    ledger = {}
    moved, _ = shear_periodic_moments(
        area, moments, edges, axis=axis, flux_ledger=ledger, face_fluxes=True
    )
    gas = tuple(ledger["gas_flux_" + d] for d in ("x", "y"))
    carrier = [torch.zeros_like(f) for f in gas]
    mean = torch.from_numpy(0.5 * (edges[:-1] + edges[1:]))
    carrier[1 - axis][:] = mean[:, None] if axis == 1 else mean[None, :]
    liquid = tuple(total - g for total, g in zip(carrier, gas))
    forward = tuple(
        tuple(ledger[p + "_positive_" + d] for d in ("x", "y"))
        for p in ("gas", "liquid")
    )

    def velocity(f):
        # Fixed material velocities in m/s, weighted with their dual-cell mass.
        return (0.75 * f - 0.25 * density_ratio * (1.0 - f)) / (
            f + density_ratio * (1.0 - f)
        ) / velocity_unit

    components = []
    for component in (0, 1):
        previous = velocity(dual_average(area, component))
        target = velocity(dual_average(exact, component))
        field = (
            torch.cat((previous[-1:], previous, previous[:1]), dim=0)
            if component == 0
            else torch.cat((previous[:, -1:], previous, previous[:, :1]), dim=1)
        )
        # A staggered seam bounds dual cells of the two end primal cells.
        if component == 0:
            field[0] = field[-1] = velocity(0.5 * (area[0] + area[-1]))
        else:
            field[:, 0] = field[:, -1] = velocity(0.5 * (area[:, 0] + area[:, -1]))
        inc = phase_increment(
            field,
            component,
            area,
            moved,
            gas,
            liquid,
            1.0,
            density_ratio,
            forward=forward, relative_momentum=relative_momentum,
        )
        error = (previous + inc - target) * velocity_unit
        periodic = periodic_phase_increment(
            field, component, area, moved, gas, liquid, 1.0, density_ratio, forward,
            relative_momentum=relative_momentum,
        )
        seam = velocity(
            0.5 * (exact.select(component, 0) + exact.select(component, -1))
        ).unsqueeze(component)
        periodic_target = torch.cat((seam, target, seam), dim=component)
        periodic_error = (field + periodic - periodic_target) * velocity_unit
        components.append(
            dict(
                component=component,
                periodic_linf_m_s=float(periodic_error.abs().max()),
                periodic_rms_m_s=float(periodic_error.square().mean().sqrt()),
                velocity_linf_m_s=float(error.abs().max()),
                velocity_rms_m_s=float(error.square().mean().sqrt()),
                interior_linf_m_s=float(error[2:-2, 2:-2].abs().max()),
            )
        )
    return dict(
        **({"velocity_unit_m_s": velocity_unit} if velocity_unit != 1. else {}),
        **({"relative_momentum": True} if relative_momentum else {}),
        cells=cells,
        shear_axis=axis,
        liquid_to_gas_density=density_ratio,
        profile="opposed" if opposed else "sine",
        components=components,
        max_fraction_error=float((moved - exact).abs().max()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells", type=int, nargs="+", default=[16, 32])
    p.add_argument("--velocity-unit", type=float, default=1., help="SI m/s per computational velocity unit")
    p.add_argument("--relative-material-momentum", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            [
                run(n, a, r, o, velocity_unit=args.velocity_unit, relative_momentum=args.relative_material_momentum)
                for n in args.cells
                for a in (0, 1)
                for r in (1.0, 1000.0)
                for o in (False, True)
            ],
            indent=2,
            allow_nan=False,
        )
    )
