"""Read the finest FeatFlow benchmark tables and join exact endpoint pairs into contours."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from tensorfvm.twophase_gap import make_hysing_solver
from tensorfvm.twophase_gap.hysing_gate import bubble_metrics, interface_contours, interface_geometry

if __package__:
    from .verify_hysing_contour_distance import directed_distance
    from .verify_hysing_geometric_overlap import (
        advance,
        common_with_reference,
        overlap_metrics,
    )
    from .verify_hysing_reference_grid import cell_fractions, reference_traces
else:
    from verify_hysing_contour_distance import directed_distance
    from verify_hysing_geometric_overlap import (
        advance,
        common_with_reference,
        overlap_metrics,
    )
    from verify_hysing_reference_grid import cell_fractions, reference_traces

SOURCE = "https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2"
GROUPS = ("TP2D", "FreeLIFE", "MooNMD")


def closed_traces(points):
    """Recover disjoint cycles from unordered pairs of segment endpoints."""
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("expected finite two-dimensional endpoints")
    if len(points) % 2:
        raise ValueError("shape data must consist of endpoint pairs")
    neighbours = defaultdict(list)
    for a, b in np.asarray(points).reshape(-1, 2, 2):
        a, b = tuple(a), tuple(b)
        if a == b:
            raise ValueError("zero-length FeatFlow segment")
        neighbours[a].append(b)
        neighbours[b].append(a)
    if any(len(edges) != 2 for edges in neighbours.values()):
        raise ValueError("expected two incident segments at each contour vertex")
    remaining = set(neighbours)
    traces = []
    while remaining:
        first = min(remaining)
        line = [first]
        previous, current = first, min(neighbours[first])
        while current != first:
            remaining.remove(current)
            line.append(current)
            a, b = neighbours[current]
            previous, current = current, b if a == previous else a
        remaining.remove(first)
        if len(line) < 3:
            raise ValueError("degenerate cycle in reference shape")
        traces.append(line)
    return traces


def contour_area(line):
    x, y = np.asarray(line).T
    return float(abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2.0)


def records(root, case):
    for i, (name, level) in enumerate(zip(GROUPS, (6 + case, 3, 4)), 1):
        stem = f"c{case}g{i}l{level}"
        tables, hashes = [], {}
        for folder, filename in (
            ("quantities", stem + ".txt"),
            ("shape", stem + "s.txt"),
        ):
            p = root / folder / filename
            if not p.exists():
                p = root / filename
            hashes[filename] = hashlib.sha256(p.read_bytes()).hexdigest()
            tables.append(np.loadtxt(p))
        history, endpoints = tables
        if (
            history.shape[1] != 5
            or not np.isfinite(history).all()
            or np.any(np.diff(history[:, 0]) <= 0.0)
        ):
            raise ValueError(f"invalid benchmark history in {stem}")
        yield name, history, closed_traces(endpoints), hashes


def extrema(history, case):
    """Sampled height, speed peaks and minimum circularity on the published 3 s horizon."""
    t = history[:, 0]
    if t[0] > 3.0 or t[-1] < 3.0:
        raise ValueError("history must bracket 3 s")
    end = np.array([np.interp(3.0, t, col) for col in history.T])
    valid = np.vstack((history[(t >= 0.0) & (t < 3.0)], end))
    minimum = valid[np.argmin(valid[:, 2])]
    windows = ((0.0, 3.0),) if case == 1 else ((0.0, 1.5), (1.5, 3.0))
    peaks = []
    for lo, hi in windows:
        data = valid[(valid[:, 0] >= lo) & (valid[:, 0] <= hi)]
        peak = data[np.argmax(data[:, 4])]
        peaks.append(dict(time_s=float(peak[0]), rise_velocity_m_s=float(peak[4])))
    return dict(
        minimum_circularity=float(minimum[2]),
        sampled_minimum_time_s=float(minimum[0]),
        sampled_speed_peaks=peaks,
        centroid_at_3s_m=float(end[3]),
        speed_at_3s_m_s=float(end[4]),
    )


def observe(alpha, dx, dy, velocity=None):
    metrics = bubble_metrics(
        alpha, dx, dy, vertical_face_velocity=velocity, compute_circularity=False
    )
    lines = interface_contours(alpha, dx, dy)
    length = sum(np.linalg.norm(np.diff(line, axis=0), axis=1).sum() for line in lines)
    result = dict(
        area_m2=metrics["volume"],
        perimeter_m=float(length),
        contours=len(lines),
        circularity=float(2.0 * np.sqrt(np.pi * metrics["volume"]) / length),
        centroid_y_m=metrics["yc"],
    )
    if velocity is not None:
        result["rise_velocity_m_s"] = metrics["rise_velocity"]
    return result


def reference_grid_observations(outlines, cells_per_diameter):
    """Measure the terminal polygons before and after exact cell averaging."""
    area = sum(contour_area(line) for line in outlines)
    perimeter = sum(
        np.linalg.norm(np.roll(line, -1, axis=0) - line, axis=1).sum()
        for line in map(np.asarray, outlines)
    )
    h = 0.5 / cells_per_diameter
    nx = 2 * cells_per_diameter
    gas = cell_fractions(outlines, nx, 2 * nx, h, h)
    measured = observe(1.0 - gas, h, h)
    circularity = float(2.0 * np.sqrt(np.pi * area) / perimeter)
    return dict(
        polygon_area_m2=area,
        polygon_perimeter_m=float(perimeter),
        polygon_contours=len(outlines),
        polygon_circularity=circularity,
        grid_observation=measured,
        circularity_bias=measured["circularity"] - circularity,
    )


def snapshot_errors(observed, time, histories):
    result = {}
    for group, table in histories.items():
        if not table[0, 0] <= time <= table[-1, 0]:
            raise ValueError("snapshot outside the original benchmark history")
        ref = {
            key: float(np.interp(time, table[:, 0], table[:, column]))
            for key, column in (
                ("circularity", 2),
                ("centroid_y_m", 3),
                ("rise_velocity_m_s", 4),
            )
        }
        result[group] = dict(
            reference=ref, signed_errors={k: observed[k] - v for k, v in ref.items()}
        )
    return dict(time_s=time, observed=observed, groups=result)


HISTORY_FIELDS = ("area_m2", "circularity", "centroid_y_m", "rise_velocity_m_s")


def reference_envelope_errors(times, observations, histories):
    """Time-integrate distance to the range of independent, interpolated reference histories."""
    from itertools import combinations

    times = np.asarray(times, dtype=float)
    if (
        len(times) < 2
        or len(times) != len(observations)
        or not np.all(np.diff(times) > 0.0)
    ):
        raise ValueError("expected observations at strictly increasing times")
    start, end = times[0], times[-1]
    if not histories or any(
        start < table[0, 0] or end > table[-1, 0] for table in histories.values()
    ):
        raise ValueError("trajectory extends beyond the common reference interval")
    knots = times
    for table in histories.values():
        t = table[:, 0]
        knots = np.union1d(knots, t[(t > start) & (t < end)])
    result = {}
    for col, field in enumerate(HISTORY_FIELDS, 1):
        measured = np.interp(knots, times, [row[field] for row in observations])
        # The MooNMD files fill the area column with zeros despite the finite bubble.
        groups = [g for g,table in histories.items() if field != "area_m2" or np.any(table[:,col])]
        if not groups:
            continue
        curves = [np.interp(knots,histories[g][:,0],histories[g][:,col]) for g in groups]
        # Order can change inside an interval. Split both reference/reference
        # and measured/reference crossings before integrating the envelope.
        crossings = [knots]
        for a, b in combinations([measured] + curves, 2):
            difference = a - b
            left, right = difference[:-1], difference[1:]
            flip = ((left < 0.0) & (right > 0.0)) | ((left > 0.0) & (right < 0.0))
            crossings.append(
                knots[:-1][flip]
                + np.diff(knots)[flip] * left[flip] / (left[flip] - right[flip])
            )
        nodes = np.unique(np.concatenate(crossings))
        observed = np.interp(nodes, knots, measured)
        references = np.stack([np.interp(nodes, knots, r) for r in curves])
        lower, upper = references.min(axis=0), references.max(axis=0)
        distance = np.maximum(np.maximum(lower - observed, observed - upper), 0.0)
        # Interior midpoints classify open intervals even when an endpoint is a crossing.
        mid = 0.5 * (observed[:-1] + observed[1:])
        below = mid < 0.5 * (lower[:-1] + lower[1:])
        above = mid > 0.5 * (upper[:-1] + upper[1:])
        inside = ~(below | above)
        dt = np.diff(nodes)
        a, b = distance[:-1], distance[1:]
        square_integral = dt * (a*a + a*b + b*b) / 3.0
        peak = int(np.argmax(distance))
        result[field] = dict(
            reference_groups=groups,
            within_reference_fraction=float(dt[inside].sum() / (end - start)),
            below_reference_fraction=float(dt[below].sum() / (end-start)),
            above_reference_fraction=float(dt[above].sum() / (end-start)),
            below_rms=float(np.sqrt(square_integral[below].sum() / (end-start))),
            above_rms=float(np.sqrt(square_integral[above].sum() / (end-start))),
            outside_rms=float(np.sqrt(square_integral.sum() / (end-start))),
            peak_distance=float(distance[peak]),
            peak_time_s=float(nodes[peak]),
            terminal_distance=float(distance[-1]),
        )
    return result


def reference_trajectory_spread(histories, start, end):
    """Hold out each published group and compare it with the range of the others."""
    result = {}
    for group, table in histories.items():
        if not table[0,0] <= start < end <= table[-1,0]:
            raise ValueError("holdout interval extends beyond the published history")
        times = np.r_[start, table[(table[:,0]>start) & (table[:,0]<end),0], end]
        values = np.column_stack([np.interp(times, table[:,0], table[:,col]) for col in range(1,5)])
        observed = [dict(zip(HISTORY_FIELDS,row)) for row in values]
        others = {name:curve for name,curve in histories.items() if name!=group}
        result[group] = reference_envelope_errors(times,observed,others)
        if not np.any(table[:,1]):
            result[group].pop("area_m2",None)
    return result


def integrated_history_errors(times, observations, histories):
    """Integrate errors between piecewise-linear numerical and published trajectories."""
    times = np.asarray(times, dtype=float)
    if (
        times.ndim != 1
        or len(times) < 2
        or len(observations) != len(times)
        or not np.all(np.diff(times) > 0.0)
    ):
        raise ValueError("expected observations at strictly increasing times")
    start, end = times[0], times[-1]
    result = {}
    for group, table in histories.items():
        reference_times = table[:, 0]
        if start < reference_times[0] or end > reference_times[-1]:
            raise ValueError("trajectory extends beyond the reference interval")
        knots = np.union1d(
            times, reference_times[(reference_times > start) & (reference_times < end)]
        )
        dt = np.diff(knots)
        errors = {}
        for col, field in enumerate(HISTORY_FIELDS, 1):
            if field == "area_m2" and not np.any(table[:,col]):
                continue
            actual = np.interp(knots, times, [value[field] for value in observations])
            reference = np.interp(knots, reference_times, table[:, col])
            difference = actual - reference
            left, right = difference[:-1], difference[1:]
            squared = np.sum(dt * (left**2 + left * right + right**2) / 3.0)
            peak = np.argmax(np.abs(difference))
            errors[field] = dict(
                rms=float(np.sqrt(squared / (end - start))),
                signed_mean=float(np.sum(dt * (left + right) / 2.0) / (end - start)),
                peak_signed=float(difference[peak]),
                peak_time_s=float(knots[peak]),
                terminal_signed=float(difference[-1]),
                terminal_reference=float(reference[-1]),
            )
        # For a material gas volume, centroid displacement equals the
        # time integral of its volume-weighted rise speed. Integrate the
        # two sampled velocities independently on their common interval.
        terms = {}
        for label, height, speed in (
            ("numerical", [row["centroid_y_m"] for row in observations],
             np.interp(knots, times, [row["rise_velocity_m_s"] for row in observations])),
            ("reference", np.interp([start, end], reference_times, table[:, 3]),
             np.interp(knots, reference_times, table[:, 4])),
        ):
            rise = float(np.sum(dt * (speed[1:] + speed[:-1]) * 0.5))
            terms[label] = dict(initial_height_m=float(height[0]),
                                integrated_rise_m=rise,
                                closure_residual_m=float(height[-1] - height[0] - rise))
        errors["centroid_y_m"]["kinematic_balance"] = terms
        result[group] = errors
    return result


def summarize_phase_trajectories(methods, frames, histories, *, trajectory_start=None, trajectory_end=None):
    """Summarize archived physical observations without advancing the coupled solvers."""
    if not frames or any("bubble" not in frame for frame in frames):
        raise ValueError("phase history does not contain whole-bubble observations")
    times = np.asarray([frame["time_s"] for frame in frames])
    start = max(times[0], *(table[0,0] for table in histories.values()))
    end = min(times[-1], *(table[-1,0] for table in histories.values()))
    if trajectory_start is not None:
        if not start <= trajectory_start < end:
            raise ValueError("trajectory start must lie within the common reference interval")
        start = trajectory_start
    if trajectory_end is not None:
        if not start < trajectory_end <= end:
            raise ValueError("trajectory end must lie within the common reference interval and after the start")
        end = trajectory_end
    if start >= end:
        raise ValueError("published and numerical histories need a shared time interval")
    covered = np.r_[start, times[(times>start) & (times<end)], end]
    for key, method in methods.items():
        observations = [frame["bubble"][key] for frame in frames]
        if start != times[0] or end != times[-1]:
            series = [np.interp(covered,times,[row[field] for row in observations])
                      for field in HISTORY_FIELDS]
            observations = [dict(zip(HISTORY_FIELDS,row)) for row in zip(*series)]
        method["trajectory_interval_s"] = [float(start),float(end)]
        method["trajectory_errors"] = integrated_history_errors(covered, observations, histories)
        method["reference_envelope"] = reference_envelope_errors(covered, observations, histories)
    return reference_trajectory_spread(histories, start, end)


def solver_extrema(solver, case, dt_factor):
    rows = []
    while True:
        m = observe(solver.alpha, solver.dx, solver.dy, solver.v)
        rows.append(
            [
                solver.time,
                m["area_m2"],
                m["circularity"],
                m["centroid_y_m"],
                m["rise_velocity_m_s"],
            ]
        )
        if solver.time >= 3.0:
            break
        solver.step(min(3.0 - solver.time, dt_factor * solver.stable_time_step()))
    data = np.asarray(rows)
    return dict(
        **extrema(data, case),
        steps=len(rows) - 1,
        maximum_relative_area_drift=float(
            np.max(np.abs(data[:, 1] / data[0, 1] - 1.0))
        ),
    )


def references(root):
    metrics, curves = {}, {}
    times = np.arange(1, 61) / 20.0
    for case in (1, 2):
        metrics[case], curves[case] = {}, {}
        for group, history, outlines, hashes in records(root, case):
            t, _, circ, cy, vel = history.T
            if t[0] > times[0] or t[-1] < times[-1]:
                raise ValueError("common observation times outside reference interval")
            components = sorted((contour_area(line) for line in outlines), reverse=True)
            metrics[case][group] = dict(
                files_sha256=hashes,
                raw_time_range_s=[float(t[0]), float(t[-1])],
                rows=len(t),
                contour_component_areas_m2=components,
                **extrema(history, case),
            )
            curves[case][group] = {
                name: list(zip(times.tolist(), np.interp(times, t, col).tolist()))
                for name, col in (("centroid_y_m", cy), ("rise_velocity_m_s", vel))
            }
    return dict(source=SOURCE, cases=curves), metrics


def polygon_gas_loop(line):
    """Area and centroid of a simple filled polygon in physical coordinates."""
    vertices = np.asarray(line, dtype=float)
    local = vertices - vertices[0]
    after = np.roll(local, -1, axis=0)
    cross = local[:, 0] * after[:, 1] - local[:, 1] * after[:, 0]
    twice_area = cross.sum()
    if twice_area == 0:
        raise ValueError("zero-area reference contour")
    centroid = vertices[0] + (local + after).T @ cross / (3 * twice_area)
    return dict(area_m2=float(abs(twice_area) / 2), centroid_x_m=float(centroid[0]),
                centroid_y_m=float(centroid[1]))


def satellite_offsets(reference, numerical):
    """Compare the largest detached gas loop on each side of the SI box."""
    def satellites(loops):
        detached = sorted(loops, key=lambda loop: -loop["area_m2"])[1:]
        sides = {}
        for loop in detached:
            x = loop["centroid_x_m"]
            if x != 0.5:
                sides.setdefault("left" if x < 0.5 else "right", loop)
        return sides

    measured = satellites(numerical)
    result = {}
    for side, target in satellites(reference).items():
        loop = measured.get(side)
        row = dict(reference=target, numerical=loop)
        if loop is not None:
            dx = loop["centroid_x_m"] - target["centroid_x_m"]
            dy = loop["centroid_y_m"] - target["centroid_y_m"]
            row.update(dx_m=dx, dy_m=dy, distance_m=float(np.hypot(dx, dy)),
                       area_ratio=loop["area_m2"] / target["area_m2"])
        result[side] = row
    return result


def tp2d_left_satellite(directory):
    """Read the native terminal polygon, area and provenance of the left satellite."""
    _, _, outlines, hashes = next(row for row in records(directory, 2) if row[0] == "TP2D")
    loops = [polygon_gas_loop(poly) for poly in outlines]
    target = satellite_offsets(loops, [])["left"]["reference"]
    return np.asarray(outlines[loops.index(target)], dtype=float), target, hashes


def compare_satellite_centres(root, history):
    group, _, outlines, hashes = next(records(root, 2))
    reference = [polygon_gas_loop(line) for line in outlines]
    grids, sampled, matched = {}, {}, {}
    for n, samples in history.items():
        end = samples[-1]
        if end["time_s"] != 3.0 or "numerical_gas_loops" not in end:
            raise ValueError("expected terminal gas loops at 3 s from --terminal-shape")
        measured = end["numerical_gas_loops"]
        grids[n] = satellite_offsets(reference, measured)
        cpd = int(n)
        if cpd < 1:
            raise ValueError("expected positive cells per diameter")
        h = .5 / cpd
        gas = cell_fractions(outlines, 2*cpd, 4*cpd, h, h)
        projected = interface_geometry(1.-gas, h, h)["gas_loops"]
        sampled[n] = satellite_offsets(reference, projected)
        matched[n] = satellite_offsets(projected, measured)
    return dict(group=group, source=SOURCE, files_sha256=hashes, grids=grids,
                reference_grid_offsets=sampled, matched_grid_offsets=matched)


def shape_comparison(root, case, alpha, dx, dy):
    ny, nx = alpha.shape
    result = {}
    numerical = interface_contours(alpha, dx, dy)
    for group, _, outlines, hashes in records(root, case):
        ref = cell_fractions(outlines, nx, ny, dx, dy)
        common = common_with_reference(alpha, dx, dy, outlines)
        fragments = []
        for line in sorted(outlines, key=contour_area, reverse=True)[1:]:
            xy = np.asarray(line)
            area = contour_area(line)
            occupied = (
                common_with_reference(alpha, dx, dy, [line]).sum().item() * dx * dy
            )
            distance = directed_distance([np.vstack((xy, xy[0]))], numerical, 0.0005)
            fragments.append(
                dict(
                    area_m2=area,
                    equivalent_full_cells=area / (dx * dy),
                    lower_xy_m=xy.min(axis=0).tolist(),
                    upper_xy_m=xy.max(axis=0).tolist(),
                    numerical_gas_m2=occupied,
                    occupied_fraction=occupied / area,
                    mean_boundary_distance_m=distance["mean_m"],
                )
            )
        result[group] = dict(
            detached_reference_components=fragments,
            files_sha256=hashes,
            **overlap_metrics(1.0 - alpha, ref, common, dx, dy),
        )
    return result


def compare_digitization(root, lethe):
    # The horizontal skirt cut and domain sides align on this integration grid.
    # Each reference polygon is integrated geometrically inside the cells.
    n = 8
    h = 0.5 / n
    digitized = {g: (r, traces) for g, r, traces in reference_traces(lethe)}
    result = {}
    for group, _, outlines, hashes in records(root, 2):
        ref, traces = digitized[group]
        original = cell_fractions(outlines, 2 * n, 4 * n, h, h)
        traced = cell_fractions(traces, 2 * n, 4 * n, h, h)
        union = cell_fractions(outlines + traces, 2 * n, 4 * n, h, h)
        common = (original + traced - union).clamp_min(0.0)
        result[group] = dict(
            featflow_sha256=hashes,
            lethe_source=ref["source"],
            original_components=len(outlines),
            digitized_components=len(traces),
            **overlap_metrics(original, traced, common, h, h),
        )
    return result


def plot_digitization(root, lethe, destination):
    """Compare the individual small components at the same physical scale."""
    import matplotlib.pyplot as plt

    digitized = {g: lines for g, _, lines in reference_traces(lethe)}
    fig, axes = plt.subplots(
        1, 3, figsize=(10, 4), sharex=True, sharey=True, layout="constrained"
    )
    for ax, (group, _, lines, _) in zip(axes, records(root, 2)):
        for outlines, color, style, label in (
            (lines, "#215b85", "-", "FeatFlow"),
            (digitized[group], "#ab4927", "--", "Lethe"),
        ):
            for i, line in enumerate(outlines):
                xy = np.asarray(line + line[:1])
                ax.plot(
                    *xy.T,
                    color=color,
                    linestyle=style,
                    linewidth=1.1,
                    label=label if i == 0 else None,
                )
        ax.axhline(0.8125, color=".5", linestyle=":", linewidth=0.8)
        ax.set(
            title=group,
            xlabel="x (m)",
            xlim=(0.10, 0.90),
            ylim=(0.51, 1.05),
            aspect="equal",
        )
    axes[0].set_ylabel("y (m)")
    axes[-1].legend(loc="lower center", frameon=False, fontsize=8)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        help="pinned FeatFlow bubble2 data or the flat BoSSS reference directory",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--compare-digitization",
        type=Path,
        metavar="LETHE",
        help="intersect original and digitized Case 2 shapes",
    )
    mode.add_argument(
        "--trajectory-reference",
        action="store_true",
        help="write 60 common reference times per quantity and group",
    )
    mode.add_argument(
        "--extrema-case",
        type=int,
        choices=(1, 2),
        help="measure extrema on every accepted step",
    )
    mode.add_argument(
        "--shape-case", type=int, choices=(1, 2), help="run a full 3 s shape comparison"
    )
    mode.add_argument(
        "--reference-grid-case", type=int, choices=(1, 2),
        help="measure original terminal contours after exact cell averaging",
    )
    mode.add_argument("--satellite-offsets", type=Path, metavar="HISTORY",
                      help="compare signed terminal centroid offsets with the TP2D satellites")
    parser.add_argument("--cpd", type=int, nargs="+", default=[16])
    parser.add_argument("--flux-corrected-momentum", action="store_true")
    parser.add_argument(
        "--implicit-viscosity",
        action="store_true",
        help="use backward Euler for full stress",
    )
    parser.add_argument(
        "--dt-factor",
        type=float,
        default=1.0,
        help="fraction of the stable step for the extrema run",
    )
    parser.add_argument(
        "--plot", type=Path, help="plot the original and digitized Case 2 outlines"
    )
    mode.add_argument(
        "--breakup-history",
        action="store_true",
        help="compare Case 2 drainage snapshots with original histories",
    )
    parser.add_argument(
        "--exact-disc",
        action="store_true",
        help="initialize with exact disk intersection areas",
    )
    parser.add_argument(
        "--breakup-curvature",
        choices=("divergence", "adaptive_height", "facet_normal", "oriented_facet", "component_facet"),
        default="divergence",
        help="curvature operator to use from the breakup switch time",
    )
    parser.add_argument(
        "--curvature-start", choices=(0.0, 1.0, 1.5, 2.0), type=float, default=1.5
    )
    parser.add_argument("--mixed-cell-weighting", action="store_true",
                        help="weight face curvature from the breakup switch time")
    parser.add_argument("--terminal-shape", action="store_true",
                        help="compare final breakup fields with the original polygons")
    parser.add_argument("--linear-face-flux", action="store_true",
                        help="integrate affine face velocity from the breakup switch time")
    parser.add_argument("--directional-momentum", action="store_true",
                        help="retain opposed face transfers in the affine PLIC momentum update")
    parser.add_argument("--reconstruct-counterflow", action="store_true", help="use slope-limited opposed momentum transfers")
    parser.add_argument("--swept-mass-centroids", action="store_true", help="integrate phase-weighted donor positions")
    args = parser.parse_args()
    if args.swept_mass_centroids and not (args.reconstruct_counterflow and args.linear_face_flux):
        parser.error("swept mass centroids require affine faces and counterflow reconstruction")
    if args.reconstruct_counterflow and not (args.directional_momentum and args.flux_corrected_momentum):
        parser.error("counterflow reconstruction requires directional flux-corrected momentum")
    if args.directional_momentum and not args.linear_face_flux:
        parser.error("directional momentum in this comparison requires --linear-face-flux")
    if not args.breakup_history and (
        args.breakup_curvature != "divergence" or args.curvature_start != 1.5 or args.mixed_cell_weighting or args.terminal_shape or args.linear_face_flux
    ):
        parser.error("breakup curvature and switch time apply to --breakup-history")
    if args.plot and not args.compare_digitization:
        parser.error("plot requires --compare-digitization")
    if not 0.0 < args.dt_factor <= 1.0 or (
        args.dt_factor != 1.0 and not args.extrema_case
    ):
        parser.error("time refinement requires extrema mode and a factor in (0, 1]")
    if args.compare_digitization:
        result = compare_digitization(args.directory, args.compare_digitization)
        if args.plot:
            plot_digitization(args.directory, args.compare_digitization, args.plot)
    elif args.satellite_offsets:
        result = compare_satellite_centres(args.directory, json.loads(args.satellite_offsets.read_bytes()))
    elif args.reference_grid_case:
        if any(n <= 0 for n in args.cpd):
            parser.error("cells per diameter must be positive")
        result = {}
        for group, history, lines, hashes in records(args.directory, args.reference_grid_case):
            result[group] = dict(
                files_sha256=hashes,
                published_circularity_at_3s=float(np.interp(3.0, history[:, 0], history[:, 2])),
                grids={n: reference_grid_observations(lines, n) for n in args.cpd},
            )
    elif args.shape_case or args.extrema_case or args.breakup_history:
        if any(n <= 0 or n % 8 for n in args.cpd):
            parser.error(
                "shape mode requires positive multiples of eight cells per diameter"
            )
        result = {}
        for n in args.cpd:
            case = args.shape_case or args.extrema_case or 2
            solver = make_hysing_solver(
                case,
                n,
                "plic",
                mass_momentum=True,
                harmonic_vertex=True,
                conservative_stress=True,
                pressure_preconditioner="amg",
                flux_corrected_momentum=args.flux_corrected_momentum,
                implicit_viscous_stress=args.implicit_viscosity,
                exact_disc=args.exact_disc,
            )
            if args.breakup_history:
                histories = {g: h for g, h, _, _ in records(args.directory, case)}
                advance(solver, args.curvature_start)
                solver.tp.plic_linear_face_flux = args.linear_face_flux
                solver.tp.directional_plic_momentum = args.directional_momentum
                solver.tp.reconstruct_counterflow = args.reconstruct_counterflow
                solver.tp.swept_mass_centroids = args.swept_mass_centroids
                solver.tp.csf_curvature = args.breakup_curvature
                solver.tp.csf_mixed_cell_weighting = args.mixed_cell_weighting
                result[n] = []
                for target in (2.0, 2.25, 2.4, 2.5, 3.0):
                    advance(solver, target)
                    m = observe(solver.alpha, solver.dx, solver.dy, solver.v)
                    result[n].append(snapshot_errors(m, solver.time, histories))
                if args.terminal_shape:
                    geometry = interface_geometry(solver.alpha, solver.dx, solver.dy)
                    result[n][-1]["numerical_gas_loops"] = geometry["gas_loops"]
                    result[n][-1]["terminal_shape"] = shape_comparison(
                        args.directory, case, solver.alpha, solver.dx, solver.dy
                    )
            elif args.extrema_case:
                result[n] = dict(
                    case=case,
                    cells_per_diameter=n,
                    dt_factor=args.dt_factor,
                    implicit_viscosity=args.implicit_viscosity,
                    flux_corrected_momentum=args.flux_corrected_momentum,
                    measurements=solver_extrema(solver, case, args.dt_factor),
                    references={
                        g: extrema(h, case)
                        for g, h, _, _ in records(args.directory, case)
                    },
                )
            else:
                advance(solver, 3.0)
                result[n] = shape_comparison(
                    args.directory, case, solver.alpha, solver.dx, solver.dy
                )
    else:
        curves, metrics = references(args.directory)
        result = (
            curves if args.trajectory_reference else dict(source=SOURCE, cases=metrics)
        )
    print(json.dumps(result, indent=2, allow_nan=False))
