"""Measure the split of a translating Hysing-scale disk between two exit faces."""
import argparse
import json
import math
from pathlib import Path

from tensorfvm.vof_plic import advect_plic, translate_periodic_plic
from tensorfvm.vof_verification.geometry import circle_alpha, disk_rect_area


def run(cpd, radius, offset, unsplit):
    # A local copy of the donor box. The upper and inward faces meet at (.25,.25).
    h, length = .5 / cpd, .375
    size = round(length / h)
    lo, hi = .125, .25
    box = slice(round(lo / h), round(hi / h))
    cx, cy = .1875 + offset, .1875
    gas = circle_alpha(size, size, length, length, (cx, cy), radius)
    alpha = 1. - gas
    u, v = gas.new_ones((size, size+1)), gas.new_ones((size+1, size))
    courant = .25
    dt = h * courant
    steps = round(.125 / dt)
    exits = [0., 0.]
    max_inventory_error = 0.
    area = math.pi * radius**2
    for step in range(steps):
        faces = {}
        if unsplit:
            alpha = translate_periodic_plic(alpha, courant, courant, flux_ledger=faces)
        else:
            alpha = advect_plic(alpha, u, v, dt, h, h, order="yx" if step % 2 else "xy",
                                conservative_bounds=True, split_compression=True, flux_ledger=faces)
        exits[0] += float(faces["gas_flux_x"][box, box.stop].sum()) * h**2
        exits[1] += float(faces["gas_flux_y"][box.stop, box].sum()) * h**2
        displacement = (step+1) * dt
        exact_inventory = disk_rect_area(cx+displacement, cy+displacement, radius, lo, hi, lo, hi)
        inventory = float((1.-alpha[box, box]).sum()) * h**2
        max_inventory_error = max(max_inventory_error, abs(inventory-exact_inventory))
    # Particles with x<y exit the upper face first. The diagonal cuts the disk
    # at signed distance offset/sqrt(2) from its centre.
    d = offset / (math.sqrt(2.) * radius)
    upper = radius**2 * (math.acos(d) - d * math.sqrt(1.-d*d))
    return dict(cells_per_parent_diameter=cpd, diameter_cells=2.*radius/h, offset_m=offset,
                unsplit=unsplit, courant=courant, steps=steps, exact_upper_m2=upper,
                exact_inward_m2=area-upper, measured_upper_m2=exits[1], measured_inward_m2=exits[0],
                upper_error_per_disk=(exits[1]-upper)/area, inward_error_per_disk=(exits[0]-area+upper)/area,
                max_inventory_error_per_disk=max_inventory_error/area)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", nargs="+", type=int, choices=(16, 32, 64, 128), default=[16, 32, 64])
    args = parser.parse_args()
    directory = Path(__file__).resolve().parents[1]/"docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing"
    reference = json.loads((directory/"hysing_shape_reference.json").read_text())["cases"]["2"]["TP2D"]
    area = reference["digitized_traces"][1]["chord_closed_area_m2"]
    radius = math.sqrt(area / math.pi)
    runs = [run(n, radius, offset, unsplit) for n in args.cpd
            for offset in (0., radius/math.sqrt(2.)) for unsplit in (False, True)]
    print(json.dumps(dict(source=reference["source"], disk_area_m2=area, runs=runs),
                     indent=2, allow_nan=False))
