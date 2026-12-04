"""Trace an unresolved Hysing-size disk against translated analytic area and first moments."""
import argparse
import json
import math
from pathlib import Path

import torch

from tensorfvm.vof_plic import translate_periodic_isolated_disk_moments, translate_periodic_moments
from tensorfvm.vof_verification.geometry import circle_cell_moments


def measure(archive, *, transport="unsplit"):
    source = json.loads(archive.read_bytes())
    cell, = source["cells"]
    gas = cell["gas_fraction"]
    radius = math.sqrt(gas / math.pi)
    n = 23
    centre = n / 2
    yy, xx = torch.meshgrid(torch.arange(n, dtype=torch.float64) + .5,
                            torch.arange(n, dtype=torch.float64) + .5, indexing="ij")
    points = torch.stack((xx, yy), dim=-1)
    initial, initial_moment = circle_cell_moments(n, n, n, n, (centre, centre), radius)
    rows = []
    for dx, dy in ((1, 0), (0, -1), (1, 1)):
        for count in (1, 2, 4, 8):
            fraction, moment = initial, initial_moment
            peak_area = peak_centroid = peak_mass = peak_moment = 0.
            for i in range(1, count + 1):
                if transport == "unsplit":
                    fraction, moment = translate_periodic_moments(fraction, moment, dx/count, dy/count)
                else:
                    for axis, delta in ((1, dx/count), (0, dy/count)):
                        if delta == 0.:
                            continue
                        if transport == "split_disk":
                            fraction, moment = translate_periodic_isolated_disk_moments(
                                fraction, moment, delta, axis=axis)
                        else:
                            fraction, moment = translate_periodic_moments(
                                fraction, moment, delta if axis == 1 else 0., delta if axis == 0 else 0.)
                position = (centre + dx*i/count, centre + dy*i/count)
                exact, exact_moment = circle_cell_moments(n, n, n, n, position, radius)
                recovered = (fraction[..., None] * points + moment).sum(dim=(0, 1)) / fraction.sum()
                centroid_error = float((recovered - recovered.new_tensor(position)).norm())
                mass_error = abs(float(fraction.sum()) - gas)
                area_error = .5 * float((fraction - exact).abs().sum())
                moment_error = float((moment - exact_moment).norm(dim=-1).sum())
                peak_centroid = max(peak_centroid, centroid_error)
                peak_mass = max(peak_mass, mass_error)
                peak_area = max(peak_area, area_error)
                peak_moment = max(peak_moment, moment_error)
            if peak_centroid > 1e-8 or peak_mass > 1e-12:
                raise ArithmeticError(f"transport broke the prescribed mass or centroid: {peak_mass}, {peak_centroid}")
            rows.append(dict(displacement_cells=[dx, dy], steps=count, max_centroid_error_cells=peak_centroid,
                             max_area_error=peak_area, final_area_error=area_error, max_mass_error=peak_mass,
                             max_summed_local_moment_error=peak_moment))
    return dict(gas_fraction=gas, cell_width_m=source["cell_width_m"], radius_in_cells=radius, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--transport", choices=("unsplit", "split", "split_disk"), default="unsplit")
    args = parser.parse_args()
    result = measure(args.archive, transport=args.transport)
    if args.transport != "unsplit":
        result["transport"] = args.transport
    print(json.dumps(result, indent=2, allow_nan=False))
