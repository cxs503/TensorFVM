"""Lower bounds on simultaneous L1 agreement with the three published Case 2 contours."""
import argparse
import itertools
import json
import math
from pathlib import Path

import torch
if __package__:
    from .extract_hysing_shape_reference import SKIRT_CUT_M
    from .verify_hysing_featflow import records, SOURCE
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from extract_hysing_shape_reference import SKIRT_CUT_M
    from verify_hysing_featflow import records, SOURCE
    from verify_hysing_reference_grid import polygon_cell_moments


def spread(fields,scale):
    """Sum coordinatewise median deviations and measure pairwise L1 diameter."""
    values=torch.stack(list(fields.values()))
    median=values.median(dim=0).values
    errors=(values-median).abs().flatten(1).sum(1)*scale
    pairs={f"{a}-{b}":float((x-y).abs().sum())*scale
           for (a,x),(b,y) in itertools.combinations(fields.items(),2)}
    return dict(mean_l1_floor=float(errors.mean()),worst_l1_lower_bound=.5*max(pairs.values()),
                pairwise_l1=pairs,errors_to_coordinate_median=dict(zip(fields,errors.tolist())))


def area_envelope_budget(field, ordered, cell_area):
    """Decompose excess mean area L1 for three ordered independent reference fields."""
    lower, median, upper = ordered
    deficit = (lower - field).clamp_min(0).sum() * cell_area
    excess = (field - upper).clamp_min(0).sum() * cell_area
    inside = (field.clamp(min=lower, max=upper) - median).abs().sum() * cell_area
    floor = (upper - lower).sum() * (cell_area / 3)
    return dict(unconstrained_floor_m2=float(floor), below_all_m2=float(deficit),
                above_all_m2=float(excess), within_band_penalty_m2=float(inside / 3),
                mean_l1_m2=float(floor + inside / 3 + deficit + excess))


def fixed_area_floor(fields, cell_area, target_area):
    """Minimum mean L1 to three fraction fields subject to one global gas-area constraint."""
    if len(fields) != 3 or cell_area <= 0:
        raise ValueError("three reference fields and a positive cell area are required")
    lower, median, upper = torch.stack(list(fields.values())).sort(dim=0).values
    if not 0 <= target_area <= median.numel() * cell_area:
        raise ValueError("target gas area falls outside the domain")
    median_area = float(median.sum()) * cell_area
    difference = target_area - median_area
    # Moving from the median toward the nearer outer order statistic in the
    # required direction costs 1/3 per unit area. Beyond it, all three distances grow.
    capacity = float((upper - median if difference >= 0 else median - lower).sum()) * cell_area
    inner = min(abs(difference), capacity)
    penalty = inner / 3 + (abs(difference) - inner)
    unconstrained = float((upper - lower).sum()) * cell_area / 3
    return dict(target_area_m2=target_area, median_area_m2=median_area,
                signed_area_adjustment_m2=difference, available_inner_area_m2=capacity,
                mass_constraint_penalty_m2=penalty, mean_l1_floor_m2=unconstrained + penalty)


def reflection_area_floor(fields, cell_area, target_area):
    """Minimum mean gas-area L1 at fixed mass and left/right reflection symmetry."""
    values = torch.stack(list(fields.values()))
    if (values.ndim != 3 or len(values) != 3 or cell_area <= 0
            or not 0 <= target_area <= values[0].numel() * cell_area):
        raise ValueError("expected three cell-fraction grids and a feasible target area")
    mirrored = values.flip(-1)
    per_group = (values - mirrored).abs().flatten(1).sum(1) * (cell_area / 2)
    # A symmetric candidate has equal loss against a field and its mirror.
    # Conversely, averaging any minimizer of the six-field convex objective
    # with its reflection preserves area and cannot increase loss.
    ordered = torch.cat((values, mirrored)).sort(dim=0).values
    knots = torch.cat((torch.zeros_like(ordered[:1]), ordered, torch.ones_like(ordered[:1])))
    capacities = knots.diff(dim=0).flatten(1).sum(1) * cell_area
    # At each cell the loss slope after crossing k of six observations
    # is 2k/6 - 1. Fill the cheapest available intervals across all cells.
    cost = float(ordered.mean(dim=0).sum()) * cell_area
    remaining = target_area
    for k, capacity in enumerate(capacities.tolist()):
        used = min(remaining, capacity)
        cost += used * (2 * k / len(ordered) - 1)
        remaining -= used
    return dict(mean_l1_floor_m2=cost,
                single_reference_symmetry_floors_m2=dict(zip(fields, per_group.tolist())))


def reflection_floor_linear_program(fields, cell_area, target_area):
    """Independent epigraph formulation for the even-width benchmark meshes."""
    import numpy as np
    from scipy import sparse
    from scipy.optimize import linprog

    grids = np.stack([np.asarray(v) for v in fields.values()])
    width = grids.shape[-1]
    if width % 2:
        raise ValueError("linear-program audit requires paired lateral columns")
    left = grids[:, :, :width//2]
    right = grids[:, :, ::-1][:, :, :width//2]
    pairs = np.concatenate((left, right)).reshape(6, -1).T
    # Identical six-value tuples have interchangeable symmetric fractions.
    values, counts = np.unique(pairs, axis=0, return_counts=True)
    n = len(values)
    assign = sparse.kron(sparse.eye(n), np.ones((6, 1)), format="csr")
    slack = sparse.eye(6*n)
    rows = sparse.bmat([[assign, -slack], [-assign, -slack]], format="csr")
    weights = cell_area * counts
    result = linprog(np.r_[np.zeros(n), np.repeat(weights/3, 6)],
                     A_ub=rows, b_ub=np.r_[values.ravel(), -values.ravel()],
                     A_eq=[np.r_[2*weights, np.zeros(6*n)]], b_eq=[target_area],
                     bounds=[(0, 1)]*n + [(0, None)]*(6*n), method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    return float(result.fun)


def row_constrained_area_budget(field, ordered, cell_area):
    """Partition excess mean L1 at fixed total mass by preserving each row's gas area."""
    lower, median, upper = ordered
    adjustment = (field - median).sum(dim=1) * cell_area
    increase = (upper - median).sum(dim=1) * cell_area
    decrease = (median - lower).sum(dim=1) * cell_area
    capacity = torch.where(adjustment >= 0, increase, decrease)
    # For each row the mean L1 slopes are 1/3 inside and 1 outside the envelope.
    inside = torch.minimum(adjustment.abs(), capacity)
    median_floor = (upper - lower).sum(dim=1) * (cell_area / 3)
    row_floors = median_floor + adjustment.abs() - (2 / 3) * inside
    observed = (ordered - field).abs().sum(dim=2).mean(dim=0) * cell_area
    delta = adjustment.sum()
    global_capacity = torch.where(delta >= 0, increase.sum(), decrease.sum())
    global_floor = median_floor.sum() + delta.abs() - (2 / 3) * torch.minimum(delta.abs(), global_capacity)
    return dict(fixed_total_floor_m2=float(global_floor),
                fixed_rows_floor_m2=float(row_floors.sum()),
                row_inventory_penalty_m2=float(row_floors.sum() - global_floor),
                lateral_placement_penalty_m2=float((observed - row_floors).sum()),
                observed_mean_l1_m2=float(observed.sum()),
                row_floors_m2=row_floors.tolist(), observed_by_row_m2=observed.tolist())


def run(directory,n,check_reflection_lp=False):
    h=.5/n
    fields={}
    hashes={}
    for g,_,traces,digest in records(directory,2):
        fields[g]=polygon_cell_moments(traces,2*n,4*n,h,h)
        hashes[g]=digest
    row=round(SKIRT_CUT_M/h)
    assert abs(row*h-SKIRT_CUT_M)<1e-14
    result={}
    for name,index,rows,scale in (("area_m2",0,slice(None),h*h),("skirt_m2",0,slice(row),h*h),
                                  ("moment_m3",1,slice(None),h**3)):
        result[name]=spread({g:state[index][rows] for g,state in fields.items()},scale)
    result["fixed_area_m2"] = fixed_area_floor(
        {g: state[0] for g, state in fields.items()}, h*h, math.pi * .25**2
    )
    result["reflection_fixed_area_m2"] = reflection_area_floor(
        {g: state[0] for g, state in fields.items()}, h*h, math.pi * .25**2
    )
    if check_reflection_lp:
        floor = result["reflection_fixed_area_m2"]
        floor["independent_lp_m2"] = reflection_floor_linear_program(
            {g: state[0] for g, state in fields.items()}, h*h, math.pi * .25**2)
        floor["absolute_lp_difference_m2"] = abs(floor["mean_l1_floor_m2"] - floor["independent_lp_m2"])
    return dict(cpd=n,source=SOURCE,files_sha256=hashes,metrics=result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--cpd",type=int,nargs="+",default=[16,32,64])
    parser.add_argument("--check-reflection-lp", action="store_true")
    args=parser.parse_args()
    if any(n<8 or n%8 for n in args.cpd):
        parser.error("use positive multiples of eight cells per diameter")
    print(json.dumps([run(args.directory,n,args.check_reflection_lp) for n in args.cpd],indent=2,allow_nan=False))
