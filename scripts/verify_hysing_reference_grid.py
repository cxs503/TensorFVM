"""Compare the digitized Case 2 outlines and the same outlines sampled as cell fractions."""
import argparse
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import torch

from tensorfvm.twophase_gap.hysing_gate import interface_geometry, gas_inventory_below

if __package__:
    from .extract_hysing_shape_reference import read_traces, SKIRT_CUT_M
else:
    from extract_hysing_shape_reference import read_traces, SKIRT_CUT_M


def cell_fractions(traces, nx, ny, dx, dy):
    """Integrate the union of even-odd filled traces, including self-crossings."""
    x0 = np.arange(nx)*dx
    x1 = x0+dx
    edges = []
    cuts = set(np.arange(ny+1)*dy)
    for group, trace in enumerate(traces):
        for (xa, ya), (xb, yb) in zip(trace, trace[1:] + trace[:1]):
            if ya == yb:
                continue
            lo, hi = sorted((ya, yb))
            slope = (xb-xa)/(yb-ya)
            intercept = xa-slope*ya
            cuts.update((lo, hi))
            if slope:
                for i in range(math.floor(min(xa, xb)/dx)+1, math.ceil(max(xa, xb)/dx)):
                    cuts.add((i*dx-intercept)/slope)
            # Split at edge crossings so the ordering of all filled intervals
            # is constant throughout each integration band.
            for _, elo, ehi, m, c in edges:
                if m != slope:
                    crossing = (c-intercept)/(slope-m)
                    if max(lo, elo) < crossing < min(hi, ehi):
                        cuts.add(crossing)
            edges.append((group, lo, hi, slope, intercept))
    gas = np.zeros((ny, nx))
    levels = sorted(y for y in cuts if 0. <= y <= ny*dy)
    for lower, upper in zip(levels, levels[1:]):
        y = .5*(lower+upper)
        if not lower < y < upper:
            continue
        hits = [[] for _ in traces]
        for group, lo, hi, m, c in edges:
            if lo < y < hi:
                hits[group].append(m*y+c)
        intervals = []
        for crossings in hits:
            crossings.sort()
            if len(crossings) % 2:
                raise ValueError("unpaired polygon edges at integration height")
            intervals.extend(zip(crossings[::2], crossings[1::2]))
        last = -math.inf
        for left, right in sorted(intervals):
            # Union overlapping traces. Width in each cell varies linearly
            # between cuts, so the midpoint rule is exact within a band.
            width = np.maximum(0., np.minimum(right, x1)-np.maximum(max(last, left), x0))
            gas[min(int(y/dy), ny-1)] += (upper-lower)*width
            last = max(last, right)
    gas /= dx*dy
    if gas.max() > 1.+1.e-10:
        raise ValueError("integrated gas exceeds cell capacity")
    return torch.from_numpy(gas.clip(0., 1.))


def sample(traces, n, reference):
    h = .5/n
    gas = cell_fractions(traces, 2*n, 4*n, h, h)
    alpha = 1.-gas
    geom = interface_geometry(alpha, h, h)
    inventory = gas_inventory_below(alpha, h, h, SKIRT_CUT_M)
    expected = reference["digitized_traces"]
    return dict(cells_per_diameter=n, **inventory, contour=geom,
                total_area_residual_m2=inventory["total_gas_m2"]-sum(t["chord_closed_area_m2"] for t in expected),
                cut_area_residual_m2=inventory["gas_below_cut_m2"]-sum(t["area_below_cut_m2"] for t in expected))


def reference_traces(checkout):
    base = Path(__file__).resolve().parents[1] / "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing"
    refs = json.loads((base/"hysing_shape_reference.json").read_text())["cases"]["2"]
    for group, ref in refs.items():
        source = ref["source"].split("/blob/")[1]
        revision, path = source.split("/", 1)
        csv = subprocess.check_output(["git", "-C", checkout, "show", f"{revision}:{path}"], text=True)
        yield group, ref, read_traces(csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lethe_checkout", type=Path)
    parser.add_argument("--cpd", nargs="+", type=int, default=[8, 16, 32, 64])
    args = parser.parse_args()
    if any(n <= 0 or n % 8 for n in args.cpd):
        parser.error("use positive multiples of eight so the skirt cut lies on a mesh face")
    report = {}
    for group, ref, traces in reference_traces(args.lethe_checkout):
        report[group] = dict(source=ref["source"], runs=[sample(traces, n, ref) for n in args.cpd])
    print(json.dumps(report, indent=2, allow_nan=False))
