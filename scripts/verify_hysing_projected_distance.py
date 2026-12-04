"""Compare normalized gas-area distributions along each Hysing tank axis."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.verify_hysing_featflow import records, SOURCE
from scripts.verify_hysing_reference_grid import cell_fractions


def integral_abs(left, right, widths):
    # A sign change divides a linear segment into two triangles.
    a, b = np.abs(left), np.abs(right)
    area = (a + b) / 2
    cross = (left < 0) & (right > 0) | (left > 0) & (right < 0)
    area[cross] = (a[cross] ** 2 + b[cross] ** 2) / (2 * (a[cross] + b[cross]))
    return float(widths @ area)


def projected_distance(profile, reference, spacing):
    """Treat each occupied bin as uniform and compare equal normalized masses."""

    def cumulative(masses):
        if not np.all(np.isfinite(masses)) or np.min(masses) < 0 or masses.sum() <= 0:
            raise ValueError("expected finite nonnegative area with positive total")
        values = np.r_[0.0, np.cumsum(masses, dtype=float)]
        return values / values[-1]

    if profile.shape != reference.shape or profile.ndim != 1 or spacing <= 0:
        raise ValueError("expected matching profiles on a positive uniform spacing")
    a, b = cumulative(profile), cumulative(reference)
    delta = b - a
    widths = np.full(len(profile), spacing)
    distance = integral_abs(delta[:-1], delta[1:], widths)
    # Independently integrate the inverse CDFs in mass coordinates. Using the
    # interval's interior bin handles jumps across empty spatial bins.
    knots = np.union1d(a, b)
    lower, upper = knots[:-1], knots[1:]

    def inverse_limits(cdf):
        i = np.searchsorted(cdf, lower, side="right") - 1
        step = cdf[i + 1] - cdf[i]
        return [(i + (q - cdf[i]) / step) * spacing for q in (lower, upper)]

    al, ar = inverse_limits(a)
    bl, br = inverse_limits(b)
    quantile_distance = integral_abs(al - bl, ar - br, upper - lower)
    mean_difference = float(
        spacing
        * np.arange(len(profile))
        @ (profile / profile.sum() - reference / reference.sum())
    )
    signed_area = float(widths @ ((delta[:-1] + delta[1:]) / 2))
    np.testing.assert_allclose(
        [distance, signed_area],
        [quantile_distance, mean_difference],
        atol=2e-13,
        rtol=1e-12,
    )
    return dict(
        distance_m=distance,
        inverse_cdf_distance_m=quantile_distance,
        solver_minus_reference_centroid_m=mean_difference,
    )


def measure(directory, paths, *, compare_normals=False):
    refs = list(records(directory, 2))
    rows = []
    for path in paths:
        history = json.loads(path.read_bytes())
        n = history["cpd"]
        gas = 1.0 - np.asarray(history["terminal_liquid_fraction"])
        if (
            history["case"] != 2
            or history["time_s"][-1] != 3.0
            or gas.shape != (4 * n, 2 * n)
        ):
            raise ValueError("expected the complete Case 2 terminal field")
        variant = {}
        if compare_normals:
            if (n != 24 or history["model"] != "rt0_capillary"
                    or history["curvature"] != "height_circular_resolved_extension"
                    or history.get("complementary_split_flux")):
                raise ValueError("transport-normal comparison requires the same 24-cell RT0 case")
            variant["transport_reconstruction"] = history.get("transport_reconstruction", "youngs")
        elif not history.get("complementary_split_flux"):
            raise ValueError("expected the complementary-flux trajectory")
        h = 0.5 / n
        groups = {}
        for group, _, traces, hashes in refs:
            if hashes != history["files_sha256"][group]:
                raise ValueError("reference digest mismatch")
            target = cell_fractions(traces, 2 * n, 4 * n, h, h).numpy()
            groups[group] = dict(
                reference_area_m2=float(target.sum() * h * h),
                x=projected_distance(gas.sum(0), target.sum(0), h),
                y=projected_distance(gas.sum(1), target.sum(1), h),
            )
        rows.append(
            dict(
                cells_per_diameter=n,
                history=path.name,
                **variant,
                solver_area_m2=float(gas.sum() * h * h),
                groups=groups,
            )
        )
    if compare_normals and sorted(r["transport_reconstruction"] for r in rows) != ["elvira","lvira","youngs"]:
        raise ValueError("expected exactly one Youngs, ELVIRA and LVIRA trajectory")
    return dict(
        time_s=3.0,
        source=SOURCE,
        reference_sha256={g: d for g, _, _, d in refs},
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("histories", type=Path, nargs="+")
    parser.add_argument("--compare-normals", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(measure(args.reference, args.histories, compare_normals=args.compare_normals), indent=2, allow_nan=False)
    )
