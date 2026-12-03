"""Weak work of a prescribed pressure jump against the reconstructed liquid indicator."""
import numpy as np


def jump_force(nodes, area, first, mixed, spacing):
    """Integrate q grad(alpha) on both interior RT0 test-face families.

    The continuous bilinear extension q is supplied on vertices. Integration
    by parts includes a jump in the reconstructed indicator across cell edges.
    The cell moments use unit coordinates centred at the cell midpoint.
    """
    lower_left, lower_right = nodes[:-1, :-1], nodes[:-1, 1:]
    upper_left, upper_right = nodes[1:, :-1], nodes[1:, 1:]
    centre = .25 * (lower_left + lower_right + upper_left + upper_right)
    dx = .5 * ((lower_right - lower_left) + (upper_right - upper_left))
    dy = .5 * ((upper_left - lower_left) + (upper_right - lower_right))
    cross = (upper_right - upper_left) - (lower_right - lower_left)
    x, y = first[..., 0], first[..., 1]
    pressure_integral = centre * area + dx * x + dy * y + cross * mixed

    def component(slope, along, across, axis):
        mean_gradient = slope * area + cross * across
        signed = pressure_integral + slope * along + cross * mixed
        high = -.5 * mean_gradient - signed
        low = -.5 * mean_gradient + signed
        high, low = np.moveaxis(high, axis, -1), np.moveaxis(low, axis, -1)
        return np.moveaxis((high[..., :-1] + low[..., 1:]) / spacing, -1, axis)

    return component(dx, x, y, 1), component(dy, y, x, 0)


def subdivide_nodes(nodes, refinement):
    """Sample each bilinear cell extension at its uniform subgrid vertices."""
    def interpolate_axis(values):
        steps = np.arange((values.shape[-1] - 1) * refinement + 1)
        i, r = np.divmod(steps, refinement)
        return values[..., i] + (values[..., np.minimum(i + 1, values.shape[-1] - 1)] - values[..., i]) * (r / refinement)
    return interpolate_axis(interpolate_axis(nodes).T).T
