"""Compare the digitized Case 2 outlines and the same outlines sampled as cell fractions."""
import argparse
import json
from itertools import combinations
import math
from pathlib import Path
import subprocess

import numpy as np
import torch

from tensorfvm.twophase_gap.hysing_gate import interface_geometry, gas_inventory_below

if __package__:
    from .extract_hysing_shape_reference import read_traces, SKIRT_CUT_M, donor_band_slices
else:
    from extract_hysing_shape_reference import read_traces, SKIRT_CUT_M, donor_band_slices


def reference_slabs(traces, ny, dx, dy):
    """Yield disjoint reference intervals with affine left and right edges in each y slab."""
    edges = []
    cuts = set(np.arange(ny+1)*dy)
    for group, trace in enumerate(traces):
        for index, (xb, yb) in enumerate(trace):
            xa, ya = trace[index-1]
            if ya == yb:
                continue
            lo, hi = sorted((ya, yb))
            slope = (xb-xa)/(yb-ya)
            intercept = xa-slope*ya
            cuts.update((lo, hi))
            if slope:
                for i in range(math.floor(min(xa, xb)/dx)+1, math.ceil(max(xa, xb)/dx)):
                    cuts.add((i*dx-intercept)/slope)
            edges.append((group, lo, hi, slope, intercept))

    # Only segments with overlapping vertical extents can cross. Retire an
    # edge when its upper endpoint is reached in each of the two sweeps.
    edges.sort(key=lambda edge: edge[1])
    active = []
    for edge in edges:
        _, lo, hi, slope, intercept = edge
        active = [other for other in active if other[2] > lo]
        for _, _, ehi, m, c in active:
            if m != slope:
                crossing = (c-intercept)/(slope-m)
                if lo < crossing < min(hi, ehi):
                    cuts.add(crossing)
        active.append(edge)

    active = []
    next_edge = 0
    levels = sorted(y for y in cuts if 0. <= y <= ny*dy)
    for lower, upper in zip(levels, levels[1:]):
        y = .5*(lower+upper)
        if not lower < y < upper:
            continue
        hits = [[] for _ in traces]
        while next_edge < len(edges) and edges[next_edge][1] < y:
            active.append(edges[next_edge])
            next_edge += 1
        active = [edge for edge in active if edge[2] > y]
        for group, _, _, m, c in active:
            hits[group].append((m*y+c, m))
        intervals = []
        for crossings in hits:
            crossings.sort()
            if len(crossings) % 2:
                raise ValueError("unpaired polygon edges at integration height")
            intervals.extend(zip(crossings[::2], crossings[1::2]))
        last = (-math.inf, 0.)
        for left, right in sorted(intervals):
            begin = max(last, left)
            if right[0] > begin[0]:
                yield min(int(y/dy), ny-1), lower, upper, begin, right
            last = max(last, right)


def cell_fractions(traces, nx, ny, dx, dy):
    """Integrate the union of even-odd filled traces, including self-crossings."""
    x0 = np.arange(nx)*dx
    x1 = x0+dx
    gas = np.zeros((ny, nx))
    for j, lower, upper, left, right in reference_slabs(traces, ny, dx, dy):
        # The levels include vertex, edge and grid-face crossings; within a
        # slab the occupied width in a cell is affine in y.
        width = np.maximum(0., np.minimum(right[0], x1)-np.maximum(left[0], x0))
        gas[j] += (upper-lower)*width
    gas /= dx*dy
    if gas.max() > 1.+1.e-10:
        raise ValueError("integrated gas exceeds cell capacity")
    return torch.from_numpy(gas.clip(0., 1.))


def polygon_cell_moments(traces, nx, ny, dx, dy, *, include_xy=False):
    """Integrate gas area, centred first moments and optionally their xy product integral."""
    centres = (np.arange(nx)+.5)*dx
    gas = np.zeros((ny,nx))
    moments = np.zeros((ny,nx,2))
    if include_xy:
        xy = np.zeros_like(gas)
    for j,lower,upper,left,right in reference_slabs(traces,ny,dx,dy):
        half = .5*(upper-lower)
        # Integrate in cell-centred coordinates. Adding a Gauss offset to a
        # large absolute ordinate first can lose the entire moment of a slab.
        local_y = (lower - (j+.5)*dy) + half
        for delta in (-half/np.sqrt(3.),half/np.sqrt(3.)):
            lo = np.maximum(-.5*dx, (left[0]-centres)+left[1]*delta)
            hi = np.minimum(.5*dx, (right[0]-centres)+right[1]*delta)
            area = half*np.maximum(hi-lo,0.)/(dx*dy)
            gas[j] += area
            moments[j,:,0] += area*(.5*(lo+hi))/dx
            moments[j,:,1] += area*(local_y+delta)/dy
            if include_xy:
                xy[j] += area*(.5*(lo+hi)/dx)*((local_y+delta)/dy)
    result = torch.from_numpy(gas.clip(0.,1.)), torch.from_numpy(moments)
    return (*result, torch.from_numpy(xy)) if include_xy else result


def polygon_face_apertures(traces, nx, ny, dx, dy):
    """Exact shared gas lengths on interior faces, scaled by face length.

    Intersect the two one-sided traces so an edge lying along a grid line
    only opens a passage if gas is present on both sides.
    """
    def horizontal(polygons, columns, rows, width, height):
        starts = np.arange(columns)*width
        lengths = np.zeros((rows-1, columns))
        for j in range(1, rows):
            y = j*height
            below, above = [], []
            for polygon in polygons:
                left_hits, right_hits = [], []
                for i, (xb, yb) in enumerate(polygon):
                    xa, ya = polygon[i-1]
                    lo, hi = min(ya,yb), max(ya,yb)
                    if lo == hi or y < lo or y > hi:
                        continue
                    x = xa + (xb-xa)*(y-ya)/(yb-ya)
                    if lo < y:
                        left_hits.append(x)
                    if y < hi:
                        right_hits.append(x)
                for hits, intervals in ((left_hits,below),(right_hits,above)):
                    hits.sort()
                    if len(hits) % 2:
                        raise ValueError("unpaired polygon crossings on a grid face")
                    intervals.extend(zip(hits[::2],hits[1::2]))

            def union(intervals):
                result = []
                for a,b in sorted(intervals):
                    if result and a <= result[-1][1]:
                        result[-1][1] = max(result[-1][1],b)
                    elif b > a:
                        result.append([a,b])
                return result

            for lo1,hi1 in union(below):
                for lo2,hi2 in union(above):
                    lo,hi = max(lo1,lo2),min(hi1,hi2)
                    if hi > lo:
                        lengths[j-1] += (np.minimum(starts+width,hi)-np.maximum(starts,lo)).clip(0.)
        return (lengths/width).clip(0.,1.)

    transposed = [np.asarray(trace)[:,::-1].tolist() for trace in traces]
    return horizontal(transposed,ny,nx,dy,dx).T, horizontal(traces,nx,ny,dx,dy)


def fraction_overlap(gas, reference, dx, dy):
    """Compare two sets of cell averages on one grid, both globally and below the cut."""
    cut_row = round(SKIRT_CUT_M/dy)
    if not math.isclose(cut_row*dy, SKIRT_CUT_M, abs_tol=1.e-14, rel_tol=0.):
        raise ValueError("the skirt cut must coincide with a horizontal cell face")
    if gas.shape != reference.shape:
        raise ValueError("the gas fields must share a grid")

    def region(a, b):
        excess = float((a-b).clamp_min(0.).sum())*dx*dy
        missing = float((b-a).clamp_min(0.).sum())*dx*dy
        intersection = float(torch.minimum(a, b).sum())*dx*dy
        union = intersection+excess+missing
        return dict(excess_m2=excess, missing_m2=missing, l1_m2=excess+missing,
                    common_m2=intersection, union_m2=union,
                    grid_jaccard=intersection/union if union else 1.)

    return dict(full=region(gas, reference), skirt=region(gas[:cut_row], reference[:cut_row]))


def reference_fields(checkout, n):
    h = .5/n
    return {group: cell_fractions(traces, 2*n, 4*n, h, h)
            for group, _, traces in reference_traces(checkout)}


def sample(traces, n, reference):
    h = .5/n
    gas = cell_fractions(traces, 2*n, 4*n, h, h)
    alpha = 1.-gas
    geom = interface_geometry(alpha, h, h)
    inventory = gas_inventory_below(alpha, h, h, SKIRT_CUT_M)
    expected = reference["digitized_traces"]
    rows, left, right = donor_band_slices(h, h)
    donor_area = [float(gas[rows, side].sum())*h*h for side in (left, right)]
    return dict(cells_per_diameter=n, **inventory, contour=geom,
                donor_band_left_m2=donor_area[0], donor_band_right_m2=donor_area[1],
                total_area_residual_m2=inventory["total_gas_m2"]-sum(t["chord_closed_area_m2"] for t in expected),
                cut_area_residual_m2=inventory["gas_below_cut_m2"]-sum(t["area_below_cut_m2"] for t in expected))


def reference_traces(checkout, case=2):
    base = Path(__file__).resolve().parents[1] / "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing"
    refs = json.loads((base/"hysing_shape_reference.json").read_text())["cases"][str(case)]
    for group, ref in refs.items():
        source = ref["source"].split("/blob/")[1]
        revision, path = source.split("/", 1)
        csv = subprocess.check_output(["git", "-C", checkout, "show", f"{revision}:{path}"], text=True)
        yield group, ref, read_traces(csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lethe_checkout", type=Path)
    parser.add_argument("--cpd", nargs="+", type=int, default=[8, 16, 32, 64])
    parser.add_argument("--overlap", action="store_true", help="compare the groups on the same observation grid")
    args = parser.parse_args()
    if any(n <= 0 or n % 8 for n in args.cpd):
        parser.error("use positive multiples of eight so the skirt cut lies on a mesh face")
    if args.overlap:
        rows = []
        for n in args.cpd:
            fields = reference_fields(args.lethe_checkout, n)
            for a, b in combinations(fields, 2):
                rows.append(dict(cells_per_diameter=n, field=a, reference=b,
                                 **fraction_overlap(fields[a], fields[b], .5/n, .5/n)))
        print(json.dumps(rows, indent=2, allow_nan=False))
        raise SystemExit(0)
    report = {}
    for group, ref, traces in reference_traces(args.lethe_checkout):
        report[group] = dict(source=ref["source"], runs=[sample(traces, n, ref) for n in args.cpd])
    print(json.dumps(report, indent=2, allow_nan=False))
