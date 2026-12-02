"""Measure where the gas from each native TP2D satellite appears on the observation grid."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import generate_binary_structure, label

if __package__:
    from .verify_hysing_featflow import SOURCE, polygon_gas_loop, records, satellite_offsets
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from verify_hysing_featflow import SOURCE, polygon_gas_loop, records, satellite_offsets
    from verify_hysing_reference_grid import polygon_cell_moments


def window_centroid(local, moments, region, h):
    """Integrate gas position from whole-cell area and centred unit-cell moments."""
    mass = local.sum()
    if float(mass) == 0.:
        return None
    rows, cols = region
    x = torch.arange(cols.start, cols.stop, device=local.device, dtype=local.dtype) + .5
    y = torch.arange(rows.start, rows.stop, device=local.device, dtype=local.dtype) + .5
    mx = (local*x + moments[...,0]).sum()
    my = (local*y[:,None] + moments[...,1]).sum()
    return [float(h*mx/mass), float(h*my/mass)]


def satellite_windows(outlines, combined, h, reference_moments=None):
    """Select whole grid cells around each original satellite and record all reference gas."""
    loops = [polygon_gas_loop(p) for p in outlines]
    targets = satellite_offsets(loops, [])
    ny, nx = combined.shape
    windows = []
    for side, match in targets.items():
        target = match["reference"]
        points = np.asarray(outlines[loops.index(target)])
        radius = np.sqrt(target["area_m2"] / np.pi)
        for margin in (0., 1., 2.):
            lo = np.maximum(0, np.floor((points.min(axis=0)-margin*radius)/h)).astype(int)
            hi = np.minimum([nx,ny], np.ceil((points.max(axis=0)+margin*radius)/h)).astype(int)
            x0,y0 = lo.tolist()
            x1,y1 = hi.tolist()
            region = (slice(y0,y1),slice(x0,x1))
            local = combined[region]
            info = dict(side=side, margin_radii=margin,
                bounds_m=[x0*h,x1*h,y0*h,y1*h], satellite_area_m2=target["area_m2"],
                reference_gas_m2=float(local.sum())*h*h)
            if reference_moments is not None:
                info["reference_centroid_m"] = window_centroid(local, reference_moments[region], region, h)
            windows.append((region,local,info))
    return windows


def window_inventory(gas, windows, h, moments=None):
    """Integrate all numerical gas and separate missing from excess on the observation grid."""
    result = []
    for region, target, info in windows:
        local = gas[region]
        delta = local-target
        mass, reference_mass = local.sum(), target.sum()
        # Normalize each local distribution to unit mass to isolate spatial disagreement.
        tv = (float(.5*(local/mass-target/reference_mass).abs().sum())
              if float(mass)>0. and float(reference_mass)>0. else None)
        row = dict(**info, normalized_total_variation=tv, gas_m2=float(mass)*h*h,
                           missing_m2=float((-delta).clamp_min(0.).sum())*h*h,
                           excess_m2=float(delta.clamp_min(0.).sum())*h*h,
                           gas_below_half_fraction_m2=float(local[local < .5].sum())*h*h)
        if moments is not None:
            centre = window_centroid(local, moments[region], region, h)
            row["numerical_centroid_m"] = centre
            ref = info.get("reference_centroid_m")
            row["centroid_offset_m"] = ([a-b for a,b in zip(centre,ref)]
                                        if centre is not None and ref is not None else None)
        result.append(row)
    return result


def window_step_fluxes(gas, windows, h, ledger=None):
    """Record inward-positive gas volume at the four edges of fixed reference windows."""
    rows = []
    for region, _, info in windows:
        row, col = region
        inward = dict.fromkeys(("left","right","bottom","top"),0.)
        if ledger is not None:
            xflux,yflux = ledger["gas_flux_x"],ledger["gas_flux_y"]
            faces = (xflux[row,col.start],-xflux[row,col.stop],
                     yflux[row.start,col],-yflux[row.stop,col])
            inward = {name:float(face.sum())*h*h for name,face in zip(inward,faces)}
        rows.append(dict(side=info["side"],margin_radii=info["margin_radii"],
                         gas_m2=float(gas[region].sum())*h*h,inward_m2=inward))
    return rows


def summarize_window_fluxes(history, method):
    """Sum face transfers in time and compare each step with the observed gas change."""
    first = history[0]["window_fluxes"][method]
    result = []
    for i, initial in enumerate(first):
        rows = [frame["window_fluxes"][method][i] for frame in history]
        inward = {face:sum(r["inward_m2"][face] for r in rows[1:]) for face in initial["inward_m2"]}
        errors = [b["gas_m2"]-a["gas_m2"]-sum(b["inward_m2"].values()) for a,b in zip(rows,rows[1:])]
        peak = max(range(len(rows)),key=lambda j:rows[j]["gas_m2"])
        result.append(dict(side=initial["side"],margin_radii=initial["margin_radii"],
                           initial_gas_m2=initial["gas_m2"],terminal_gas_m2=rows[-1]["gas_m2"],
                           peak_gas_m2=rows[peak]["gas_m2"],peak_time_s=history[peak]["time_s"],
                           inward_m2=inward,total_balance_residual_m2=sum(errors),
                           max_step_residual_m2=max(map(abs,errors),default=0.)))
    return result


def sample(outlines, n, thresholds=(0.1, 0.5)):
    h = 0.5 / n
    # Each polygon keeps its identity even if thresholding joins it to its neighbour.
    polygons = sorted(outlines, key=lambda p: -polygon_gas_loop(p)["area_m2"])
    grid = (2 * n, 4 * n, h, h)
    fields = [polygon_cell_moments([p], *grid)[0].numpy() for p in polygons]
    gas, moments = polygon_cell_moments(polygons, *grid)
    gas, moments = gas.numpy(), moments.numpy()
    if np.max(np.abs(sum(fields) - gas)) > 1.0e-9:
        raise ValueError("polygon attribution requires disjoint gas interiors")
    y, x = np.indices(gas.shape)
    xmass = h * ((x + 0.5) * gas + moments[..., 0])
    ymass = h * ((y + 0.5) * gas + moments[..., 1])
    result = []
    for threshold in thresholds:
        labels, count = label(gas >= threshold, generate_binary_structure(2, 1))

        def totals(field):
            return np.bincount(
                labels.ravel(), weights=field.ravel(), minlength=count + 1
            )

        masses, xs, ys = map(totals, (gas, xmass, ymass))
        ranked = sorted(range(1, count + 1), key=lambda i: -masses[i])
        parent = ranked[0] if ranked else None
        for side, sign in (("left", -1), ("right", 1)):

            def on_side(x):
                return sign * (x - 0.5) > 0.0

            satellite = next(
                (
                    i
                    for i, p in enumerate(polygons[1:], 1)
                    if on_side(polygon_gas_loop(p)["centroid_x_m"])
                ),
                None,
            )
            if satellite is None:
                continue
            target = polygon_gas_loop(polygons[satellite])
            observed = next((i for i in ranked[1:] if on_side(xs[i] / masses[i])), None)
            attribution = totals(fields[satellite])
            total = float(attribution.sum())
            kept = float(attribution[observed]) if observed is not None else 0.0
            merged = float(attribution[parent]) if parent is not None else 0.0
            row = dict(
                side=side,
                threshold=threshold,
                native=target,
                projected_native_area_m2=total * h * h,
                below_threshold=float(attribution[0]) / total,
                in_parent=merged / total,
                in_selected=kept / total,
                in_other_detached=float(
                    sum(attribution[i] for i in ranked[1:] if i != observed)
                )
                / total,
                selected=None,
            )
            if observed is not None:
                row["selected"] = dict(
                    area_m2=float(masses[observed]) * h * h,
                    centroid_x_m=float(xs[observed] / masses[observed]),
                    centroid_y_m=float(ys[observed] / masses[observed]),
                    native_purity=kept / float(masses[observed]),
                )
            result.append(row)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cpd", nargs="+", type=int, default=[16, 32, 64, 128])
    args = parser.parse_args()
    if min(args.cpd) < 1:
        parser.error("cells per diameter must be positive")
    _, _, outlines, hashes = next(
        row for row in records(args.directory, 2) if row[0] == "TP2D"
    )
    result = dict(
        source=SOURCE,
        files_sha256=hashes,
        group="TP2D",
        end_s=3.0,
        grids=[dict(cpd=n, observations=sample(outlines, n)) for n in args.cpd],
    )
    print(json.dumps(result, indent=2, allow_nan=False))
