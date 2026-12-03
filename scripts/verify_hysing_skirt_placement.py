"""Measure vertical displacement and lateral placement of a three-second Hysing skirt."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records
from scripts.verify_hysing_geometric_overlap import common_with_reference, overlap_metrics
from scripts.verify_hysing_height_alignment import horizontal_slice_budget
from scripts.verify_hysing_reference_grid import SKIRT_CUT_M, polygon_cell_moments
from tensorfvm.twophase_gap.hysing_gate import bubble_metrics
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.vof_plic import reconstruct_gas_moments


def skirt_budget(alpha, h, traces, reference, *, height_profile=False):
    gas = 1. - alpha
    common = common_with_reference(alpha, h, h, traces)
    full = overlap_metrics(gas, reference, common, h, h)
    shape = full["skirt"]
    cut = round(SKIRT_CUT_M / h)
    budget = horizontal_slice_budget(gas[:cut], reference[:cut], h*h)
    within = 2. * shape["unshared_within_cell_m2"]
    summed = within + sum(budget.values())
    if abs(summed - shape["symmetric_difference_m2"]) > 1e-12:
        raise ArithmeticError("skirt area decomposition does not close")
    result = dict(**budget, subcell_mismatch_m2=within, difference_m2=summed,
                common_m2=shape["common_m2"], reference_m2=float(reference[:cut].sum())*h*h,
                simulated_m2=float(gas[:cut].sum())*h*h, jaccard=shape["geometric_jaccard"],
                full_difference_m2=full["full"]["symmetric_difference_m2"])
    if height_profile:
        # Thirteen 1/16 m strips cover the same physical skirt on every grid.
        cells = round(1. / (16*h))
        if cells <= 0 or cells*13 != cut:
            raise ValueError("height profiles require a grid aligned to 1/16 m bands")

        def band_areas(values):
            return values[:cut].reshape(13, cells, -1).sum(dim=(1,2)) * h*h

        overlap = band_areas(common)
        excess = band_areas(gas) - overlap
        missing = band_areas(reference) - overlap
        if abs(float((excess + missing).sum()) - summed) > 1.e-12:
            raise ArithmeticError("height profile does not recover the skirt difference")
        result["height_profile"] = [
            dict(bottom_m=i/16., top_m=(i+1)/16., common_m2=float(overlap[i]),
                 excess_m2=float(excess[i]), missing_m2=float(missing[i]))
            for i in range(13)
        ]
    return result


def final_field(cells, planar):
    solver = make_hysing_rt0_solver(2, cells, planar_viscous_stress=planar)
    accepted = []
    while solver.time < 3.:
        solver.step(min(solver.stable_time_step(), 3.-solver.time))
        accepted.append(solver.time)
    return dict(cells=cells, model="rt0_planar_stokes" if planar else "rt0_specific_clock",
                time_s=solver.time, steps=len(accepted), spacing_m=solver.dx,
                accepted_times_sha256=hashlib.sha256(np.asarray(accepted,dtype="<f8").tobytes()).hexdigest(),
                liquid_fraction=solver.alpha.tolist())


def measure(directory, field, *, height_profile=False):
    if "terminal_liquid_fraction" in field:
        if field["case"] != 2 or field.get("mirrored_half"):
            raise ValueError("expected a full-tank Case 2 history")
        n = field["cpd"]
        h = .5/n
        time = field["time_s"][-1]
        values = field["terminal_liquid_fraction"]
    else:
        n, h, time = field["cells"], field["spacing_m"], field["time_s"]
        values = field["liquid_fraction"]
    alpha = torch.tensor(values, dtype=torch.float64)
    if (time!=3. or alpha.shape!=(4*n,2*n) or n%8 or h!=.5/n
            or not torch.isfinite(alpha).all() or alpha.min()<0. or alpha.max()>1.):
        raise ValueError("expected a bounded three-second field on an aligned full Hysing grid")
    y = bubble_metrics(alpha,h,h,centered_gas_moments=reconstruct_gas_moments(alpha),
                       compute_circularity=False)["yc"]
    result={}
    for group, _, traces, digests in records(directory,2):
        ref, moments = polygon_cell_moments(traces,2*n,4*n,h,h)
        ref_y = bubble_metrics(1.-ref,h,h,centered_gas_moments=moments,compute_circularity=False)["yc"]
        shift = y - ref_y
        moved = [np.asarray(line)+[0.,shift] for line in traces]
        if any(line[:,1].min()<0. or line[:,1].max()>2. for line in moved):
            raise ValueError("translated reference leaves the tank")
        aligned, aligned_moments = polygon_cell_moments(moved,2*n,4*n,h,h)
        aligned_y=bubble_metrics(1.-aligned,h,h,centered_gas_moments=aligned_moments,compute_circularity=False)["yc"]
        if abs(float((aligned-ref).sum())*h*h)>1e-12 or abs(aligned_y-y)>1e-12:
            raise ArithmeticError("centroid translation changed area or missed the target height")
        result[group]=dict(reference_hashes=digests, shift_m=shift, reference_centroid_y_m=ref_y,
                           raw=skirt_budget(alpha,h,traces,ref,height_profile=height_profile),
                           aligned=skirt_budget(alpha,h,moved,aligned,height_profile=height_profile))
    return dict(cells=n,model=field["model"],time_s=3.,solver_centroid_y_m=y,groups=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    run=sub.add_parser("field")
    run.add_argument("--cells",type=int,required=True)
    run.add_argument("--planar-viscous-stress",action="store_true")
    analyse=sub.add_parser("measure")
    analyse.add_argument("directory",type=Path)
    analyse.add_argument("field",type=Path)
    analyse.add_argument("--height-profile",action="store_true",
                         help="split common, excess and missing gas into 1/16 m height bands")
    analyse.add_argument("--check-against",type=Path)
    args=p.parse_args()
    if args.mode=="field":
        if args.cells<8 or args.cells%8:
            p.error("use a positive multiple of eight cells per diameter")
        out=final_field(args.cells,args.planar_viscous_stress)
    else:
        out=measure(args.directory,json.loads(args.field.read_text()),height_profile=args.height_profile)
        if args.check_against:
            compare(out,json.loads(args.check_against.read_text()))
    print(json.dumps(out,indent=2,allow_nan=False))
