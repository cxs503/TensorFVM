"""Measure the contour error from a lowest-order divergence-conforming MAC velocity."""
import argparse
import json
import math

import numpy as np

from tensorfvm.vof_verification.cases import sample_faces, single_vortex_case
if __package__:
    from .hysing_vortex_reference import material_contour
    from .verify_hysing_reference_grid import cell_fractions
else:
    from hysing_vortex_reference import material_contour
    from verify_hysing_reference_grid import cell_fractions


def trace(points, u, v, h, duration):
    """Follow interior markers of a steady square-cell MAC field to the given time.

    Within a cell each component varies linearly between its two face means.
    On crossing a face, continue in the neighbouring cell using its tangential
    velocity. Inputs are in physical units. Markers leaving the mesh are rejected.
    """
    points = np.array(points, dtype=float, copy=True)
    ny, nx = u.shape[0], v.shape[1]
    if (u.shape != (ny, nx + 1) or v.shape != (ny + 1, nx) or points.ndim != 2
            or points.shape[1] != 2 or not math.isfinite(h) or h <= 0 or not math.isfinite(duration)
            or not all(np.isfinite(values).all() for values in (points, u, v))):
        raise ValueError("expected finite 2-D MAC fields, marker pairs and positive spacing")
    if not np.all((points >= 0) & (points < h * np.array([nx, ny]))):
        raise ValueError("initial marker outside the mesh")
    cell = np.floor(points / h).astype(int)
    remaining = np.full(len(points), abs(duration))
    zero_crossings = np.zeros(len(points), dtype=int)
    sign = np.sign(duration)
    while np.any(remaining > 0):
        ids = np.flatnonzero(remaining > 0)
        ij = cell[ids]
        i, j = ij.T
        if np.any((ij < 0) | (ij >= [nx, ny])):
            raise ValueError("trajectory left the mesh")
        low = sign * np.column_stack((u[j, i], v[j, i]))
        high = sign * np.column_stack((u[j, i + 1], v[j + 1, i]))
        slope = (high - low) / h
        start = points[ids]
        speed = low + slope * (start - ij * h)
        direction = np.sign(speed).astype(int)
        edge = (ij + (direction > 0)) * h
        target_speed = np.where(direction > 0, high, low)
        reachable = (direction != 0) & (direction * target_speed > 0)
        flight = np.full_like(speed, np.inf)
        # The exact time to an edge is log(1 + a*d/v)/a, with limit d/v.
        straight = np.divide(edge - start, speed, out=np.zeros_like(speed), where=reachable)
        change = slope * straight
        regular = reachable & (np.abs(change) > 1.e-10)
        flight[reachable] = straight[reachable] * (1 - .5 * change[reachable])
        # Near a stagnation edge the ratio is more accurate than 1 + change.
        near_stop = regular & (change < -.5)
        flight[near_stop] = np.log(target_speed[near_stop] / speed[near_stop]) / slope[near_stop]
        regular &= ~near_stop
        flight[regular] = np.log1p(change[regular]) / slope[regular]
        dt = np.minimum(remaining[ids], np.maximum(0., flight.min(axis=1)))
        elapsed = np.broadcast_to(dt[:, None], speed.shape)
        travel = np.divide(np.expm1(slope * elapsed), slope, out=elapsed.copy(), where=slope != 0)
        hit = flight <= dt[:, None]
        points[ids] = np.where(hit, edge, start + speed * travel)
        cell[ids] += hit * direction
        zero_crossings[ids] = np.where(dt == 0, zero_crossings[ids] + 1, 0)
        if np.any(zero_crossings[ids] > 4):
            raise ValueError("ambiguous zero-time crossing at a MAC vertex")
        remaining[ids] -= dt
    return points


def spline_trace(points, field, duration, rtol=1.e-10):
    from scipy.integrate import solve_ivp

    def rhs(_, state):
        return np.concatenate(field.velocity(*state.reshape(2, -1)))

    solution = solve_ivp(rhs, (0., duration), points.T.ravel(), method="DOP853",
                         rtol=rtol, atol=rtol*.01, t_eval=[duration])
    if not solution.success:
        raise ValueError(solution.message)
    return solution.y[:, -1].reshape(2, -1).T


def run(cells, vertices, reconstruction="rt0", *, spline_rtol=1.e-10):
    if cells < 4 or vertices < 32 or vertices % 2:
        raise ValueError("use four or more cells and an even marker count of at least 32")
    case = single_vortex_case()
    u, v = (a.numpy() for a in sample_faces(case, cells, cells, 0.))
    h = case.lx / cells
    if reconstruction == "bicubic":
        from tensorfvm.vof_verification.stream_function import MACStreamFunction
        if not 1.e-13 <= spline_rtol < 1:
            raise ValueError("spline_rtol must be in [1e-13, 1)")
        velocity_field = MACStreamFunction(u, v, h, h)
        def advance(p, t):
            return spline_trace(p, velocity_field, t, spline_rtol)
    elif reconstruction == "rt0":
        def advance(p, t):
            return trace(p, u, v, h, t)
    else:
        raise ValueError("expected rt0 or bicubic reconstruction")
    initial = material_contour(case, 0., vertices)
    area = math.pi * case.metadata["radius"]**2
    rows = []
    for t in (2., 4.):
        tau = case.duration / math.pi * math.sin(math.pi*t/case.duration)
        points = advance(initial, tau)
        exact = material_contour(case, t, vertices)
        field = cell_fractions([points], cells, cells, h, h)
        ref = cell_fractions([exact], cells, cells, h, h)
        coarse = cell_fractions([points[::2]], cells, cells, h, h)
        retraced = advance(points, -tau)
        dist = np.linalg.norm(points - exact, axis=1)
        rows.append(dict(time_s=t, marker_rms_m=float(np.sqrt(np.mean(dist**2))),
                         marker_max_m=float(dist.max()), fraction_l1_m2=float((field-ref).abs().sum())*h*h,
                         mac_contour_refinement_m2=float((field-coarse).abs().sum())*h*h,
                         reverse_max_m=float(np.linalg.norm(retraced-initial,axis=1).max())))
    result = dict(cells=cells, vertices=vertices, disk_area_m2=area, observations=rows)
    if reconstruction == "bicubic":
        result.update(reconstruction=reconstruction, spline_rtol=spline_rtol, spline_atol=spline_rtol*.01)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", type=int, default=[16, 32, 64])
    parser.add_argument("--vertices", type=int, default=8192)
    parser.add_argument("--reconstruction", choices=("rt0", "bicubic"), default="rt0")
    parser.add_argument("--spline-rtol", type=float, default=1.e-10, help="DOP853 relative tolerance for the bicubic velocity")
    args = parser.parse_args()
    print(json.dumps([run(n, args.vertices, args.reconstruction, spline_rtol=args.spline_rtol) for n in args.cells], indent=2, allow_nan=False))
