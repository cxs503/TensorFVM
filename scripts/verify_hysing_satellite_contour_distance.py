"""Bound the directed distance from each TP2D satellite perimeter to the observed gas interface."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records
from scripts.verify_hysing_geometric_overlap import satellite_footprints
from scripts.verify_hysing_reference_grid import cell_fractions
from tensorfvm.twophase_gap.hysing_gate import interface_contours


def distances(source, targets, maximum_interval_m):
    """Sample arc midpoints and bound distance extrema using the 1-Lipschitz distance function."""
    if not np.isfinite(maximum_interval_m) or maximum_interval_m <= 0:
        raise ValueError("expected a positive finite sampling interval")
    starts = np.concatenate([line[:-1] for line in targets])
    ends = np.concatenate([line[1:] for line in targets])
    segment = ends - starts
    squared = np.sum(segment**2, axis=1)
    keep = squared > 0
    starts, segment, squared = starts[keep], segment[keep], squared[keep]
    if not len(starts):
        raise ValueError("target has no segments")
    total_length = total_distance = 0.
    nearest, farthest, radius = np.inf, 0., 0.
    for start, end in zip(source[:-1], source[1:]):
        delta = end-start
        length = np.linalg.norm(delta)
        if length == 0.:
            continue
        count = int(np.ceil(length/maximum_interval_m))
        width = length/count
        points = start + (np.arange(count)[:,None]+.5)*delta/count
        relative = points[:,None,:] - starts
        t = (np.sum(relative*segment, axis=-1)/squared).clip(0.,1.)
        values = np.sqrt(np.sum((relative-t[:,:,None]*segment)**2, axis=-1).min(axis=1))
        radius = max(radius, width/2)
        nearest = min(nearest, values.min())
        farthest = max(farthest, values.max())
        total_distance += width * values.sum()
        total_length += length
    if total_length == 0.:
        raise ValueError("source has no arc length")
    # Allow for floating point projection, including self-distances at shared edges.
    pad = 64*np.finfo(float).eps*max(1., np.max(np.abs(source)), np.max(np.abs(starts)), np.max(np.abs(ends)))
    return dict(minimum_interval_mm=[1000*max(0.,nearest-radius-pad),1000*(nearest+pad)],
                directed_hausdorff_interval_mm=[1000*max(0.,farthest-pad),1000*(farthest+radius+pad)],
                arc_mean_mm=1000*total_distance/total_length, arc_mean_bound_mm=1000*(radius/2+pad))


def closed_outline(vertices):
    """Close a reference polygon stored with each vertex listed once."""
    points = np.asarray(vertices)
    if np.array_equal(points[0], points[-1]):
        return points
    return np.concatenate((points, points[:1]))


def measure(reference, archive):
    refs = {group: (traces, hashes) for group, _, traces, hashes in records(reference,2)}
    traces, _ = refs["TP2D"]
    satellites = satellite_footprints(traces)
    def observe(lines):
        return {side:distances(closed_outline(trace), lines, .00002)
                for side,trace in zip(("left","right"), satellites, strict=True)}
    controls = {name:observe([closed_outline(line) for line in lines]) for name,(lines,_) in refs.items()}
    rows = []
    for cells in (24,32):
        h = .5/cells
        gas = cell_fractions(traces,2*cells,4*cells,h,h)
        fields = {"rasterized_TP2D":1.-gas}
        for label,mode in (("original","resolved_lvira"),("refined","lvira_late_half")):
            history = json.loads((archive/f"case2_{mode}_history_{cells}.json").read_bytes())
            if (history["case"],history["cpd"],history["time_s"][-1],history["transport_reconstruction"]) != (2,cells,3.,"lvira"):
                raise ValueError("expected a three-second LVIRA trajectory")
            fields[label] = torch.tensor(history["terminal_liquid_fraction"],dtype=torch.float64)
        for label,field in fields.items():
            lines = interface_contours(field,h,h)
            rows.append(dict(cells=cells,field=label,contour_count=len(lines),distances=observe(lines)))
    return dict(reference_hashes={name:hashes for name,(_,hashes) in refs.items()},
                native_reference_controls=controls, grids=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("--check-against",type=Path)
    args = p.parse_args()
    result = measure(args.reference,args.archive)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
