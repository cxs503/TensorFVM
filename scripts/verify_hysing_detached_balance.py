"""Resolve transport, sources and cell membership in the detached Hysing gas budget."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label

from tensorfvm.twophase_gap import make_hysing_solver
if __package__:
    from .verify_hysing_geometric_overlap import advance
else:
    from verify_hysing_geometric_overlap import advance


def detached_masks(gas, thresholds):
    """Select all four-connected components except the one containing most gas."""
    values = gas.detach().cpu().numpy()
    masks = []
    for level in thresholds:
        labels, count = label(values >= level)
        if count:
            masses = np.bincount(labels.ravel(), weights=values.ravel(), minlength=count+1)
            parent = 1 + np.argmax(masses[1:])
            mask = (labels != 0) & (labels != parent)
        else:
            mask = labels != 0
        masks.append(torch.as_tensor(mask, device=gas.device))
    return torch.stack(masks)


def balance(old_gas, new_gas, old_masks, new_masks, ledger, cell_area):
    """Integrate each equation on the old mask, then account for membership at the new time."""
    dx = -ledger["gas_flux_x"].diff(dim=1)
    dy = -ledger["gas_flux_y"].diff(dim=0)
    def integral(values):
        return values.sum(dim=(-2,-1)) * cell_area
    change = integral(new_masks*new_gas - old_masks*old_gas)
    terms = dict(x_transport_m2=integral(old_masks*dx), y_transport_m2=integral(old_masks*dy),
                 compression_m2=integral(old_masks*ledger["gas_compression"]),
                 bounds_m2=integral(old_masks*ledger["gas_bounds_change"]),
                 joined_m2=integral((new_masks & ~old_masks)*new_gas),
                 departed_m2=-integral((old_masks & ~new_masks)*new_gas))
    return dict(**terms, change_m2=change, residual_m2=change-sum(terms.values()))


def run(n, affine):
    levels = (.01,.1,.5)
    solver = make_hysing_solver(2,n,"plic",mass_momentum=True,conservative_stress=True,
                                harmonic_vertex=True,pressure_preconditioner="amg",
                                flux_corrected_momentum=True,implicit_viscous_stress=True)
    advance(solver,1.5)
    solver.tp.csf_curvature = "component_facet"
    solver.tp.plic_linear_face_flux = affine
    advance(solver,2.)
    gas = 1.-solver.alpha
    masks = detached_masks(gas,levels)
    area = solver.dx*solver.dy
    windows = []
    for boundary in (2.5,3.):
        totals = {}
        steps = 0
        start = solver.time
        initial = (masks*gas).sum(dim=(-2,-1))*area
        max_residual = torch.zeros_like(initial)
        while solver.time < boundary:
            solver.step(min(boundary-solver.time,solver.stable_time_step()))
            new_gas = 1.-solver.alpha
            new_masks = detached_masks(new_gas,levels)
            terms = balance(gas,new_gas,masks,new_masks,solver.plic_flux_ledger,area)
            for key,value in terms.items():
                totals[key] = totals.get(key,0.) + value
            max_residual = torch.maximum(max_residual,terms["residual_m2"].abs())
            gas,masks = new_gas,new_masks
            steps += 1
        final = (masks*gas).sum(dim=(-2,-1))*area
        rows = []
        for i,level in enumerate(levels):
            row = {key:float(val[i]) for key,val in totals.items()}
            rows.append(dict(threshold=level, initial_m2=float(initial[i]), final_m2=float(final[i]),
                             max_step_residual_m2=float(max_residual[i]), **row))
        windows.append(dict(start_s=start,end_s=solver.time,steps=steps,thresholds=rows))
    return dict(cpd=n,affine_face=affine,windows=windows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", type=int, nargs="+", default=[32])
    parser.add_argument("--linear-face-flux", action="store_true")
    args = parser.parse_args()
    if any(n < 8 or n % 8 for n in args.cpd):
        parser.error("use positive multiples of eight cells per diameter")
    print(json.dumps([run(n,args.linear_face_flux) for n in args.cpd],indent=2,allow_nan=False))
