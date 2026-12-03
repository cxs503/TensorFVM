"""Weak work of a prescribed pressure jump against the reconstructed liquid indicator."""
import numpy as np


from .two_phase_curvature import adaptive_height_curvature


def vertex_jump(alpha, spacing, sigma, *, fourth_order=False):
    """Average cell curvature at each vertex, weighting cuts by liquid/gas coexistence."""
    curvature = adaptive_height_curvature(alpha, spacing, spacing, smoothing=3,
                                           facet_fallback=True, parabola_fallback=True, fourth_order=fourth_order).numpy()
    a = alpha.numpy()
    weights = a * (1.-a)
    # At a grid-aligned material face both incident cells can be pure.
    # Use the arithmetic curvature there so aligned interfaces still exert traction.
    weights = np.pad(weights, 1, mode="edge")
    curvature = np.pad(curvature, 1, mode="edge")

    def adjacent_sum(values):
        return values[:-1,:-1] + values[:-1,1:] + values[1:,:-1] + values[1:,1:]

    total = adjacent_sum(weights)
    value = .25 * adjacent_sum(curvature)
    np.divide(adjacent_sum(weights*curvature), total, out=value, where=total>0.)
    return sigma * value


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
