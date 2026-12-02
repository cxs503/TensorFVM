"""Reconstruct material velocities from local staggered mass fractions for contact transport."""

import torch
from tensorfvm.two_phase_solver import dual_donor_increment


def dual_average(field, component):
    return (
        0.5 * (field[:, :-1] + field[:, 1:])
        if component == 1
        else 0.5 * (field[:-1] + field[1:])
    )


def phase_velocities(velocity, gas_mass_fraction):
    """Fit a local velocity difference between materials, retaining cell momentum."""
    fraction = gas_mass_fraction
    padded_fraction = torch.nn.functional.pad(
        fraction[None, None], (1, 1, 1, 1), mode="replicate"
    )[0, 0]
    padded_velocity = torch.nn.functional.pad(
        velocity[None, None], (1, 1, 1, 1), mode="replicate"
    )[0, 0]
    ny, nx = fraction.shape
    fraction_variation = torch.zeros_like(velocity)
    velocity_covariance = torch.zeros_like(velocity)
    for j, i in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
        delta = padded_fraction[j : j + ny, i : i + nx] - fraction
        fraction_variation += delta.square()
        velocity_covariance += delta * (
            padded_velocity[j : j + ny, i : i + nx] - velocity
        )
    eps = torch.finfo(velocity.dtype).eps
    slope = torch.where(
        fraction_variation > eps**2,
        velocity_covariance / fraction_variation.clamp_min(eps**2),
        0.0,
    )
    # Both extrapolated material velocities must stay in the observed envelope.
    gas_velocity = velocity + (1.0 - fraction) * slope
    liquid_velocity = velocity - fraction * slope
    minimum, maximum = velocity.aminmax()
    rise = torch.maximum(gas_velocity, liquid_velocity) - velocity
    fall = velocity - torch.minimum(gas_velocity, liquid_velocity)
    factor = torch.ones_like(velocity)
    factor = torch.where(
        rise > 0.0,
        factor.minimum((maximum - velocity) / rise.clamp_min(eps**2)),
        factor,
    )
    factor = torch.where(
        fall > 0.0,
        factor.minimum((velocity - minimum) / fall.clamp_min(eps**2)),
        factor,
    )
    slope = slope * factor
    return velocity + (1.0 - fraction) * slope, velocity - fraction * slope


def phase_increment(
    field,
    component,
    old_gas,
    new_gas,
    gas_fluxes,
    liquid_fluxes,
    gas_density,
    liquid_density,
    forward=(None, None),
):
    """Transport each phase velocity using the geometric volume flux of that phase."""
    old = dual_average(old_gas, component)
    new = dual_average(new_gas, component)
    old_density = gas_density * old + liquid_density * (1.0 - old)
    new_density = gas_density * new + liquid_density * (1.0 - new)
    interior = (
        (slice(None), slice(1, -1)) if component == 1 else (slice(1, -1), slice(None))
    )
    u = field[interior]
    material = phase_velocities(u, gas_density * old / old_density)
    momentum = torch.zeros_like(u)
    floor = 128 * torch.finfo(u.dtype).eps
    for state, previous, volume, fluxes, rho, positive in zip(
        material,
        (old, 1.0 - old),
        (new, 1.0 - new),
        (gas_fluxes, liquid_fluxes),
        (gas_density, liquid_density),
        forward,
    ):
        face = field.clone()
        face[interior] = state
        # The projection residual and PLIC compression can change the volume
        # relative to the face-flux balance. Advect on the geometric balance,
        # then assign the actual volume the transported material velocity.
        divergence = fluxes[0].diff(dim=1) + fluxes[1].diff(dim=0)
        capacity = (previous - dual_average(divergence, component)).clamp_min(
            0.0
        ) + floor
        change = dual_donor_increment(
            face,
            component,
            *fluxes,
            capacity,
            throughflow=True,
            multidimensional=True,
            forward=positive,
        )
        momentum += rho * volume * (state + change)
    return momentum / new_density - u
