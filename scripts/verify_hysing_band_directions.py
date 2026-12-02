"""Evaluate direction recovery on the original benchmark's polygon moments."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tensorfvm.vof_plic import (band_plane_constants, cut_area, cut_centered_moments, estimate_band_normal, moment_aligned_normal, plane_constant,
                                reconstruct, shared_band_apertures, shared_gas_apertures)
if __package__:
    from .verify_hysing_featflow import records, SOURCE
    from .verify_hysing_plic_components import inventory_from_faces
    from .verify_hysing_reference_grid import polygon_cell_moments, polygon_face_apertures
else:
    from verify_hysing_featflow import records, SOURCE
    from verify_hysing_plic_components import inventory_from_faces
    from verify_hysing_reference_grid import polygon_cell_moments, polygon_face_apertures


def compare(directory,n):
    h = .5/n
    groups = {}
    for group,_,traces,hashes in records(directory,2):
        gas,moments = polygon_cell_moments(traces,2*n,4*n,h,h)
        alpha = 1.-gas
        original,cut = reconstruct(alpha,plane_tolerance=0.)
        base = shared_gas_apertures(alpha,original,cut)
        exact = polygon_face_apertures(traces,2*n,4*n,h,h)
        def metrics(pair):
            faces = [np.asarray(v) for v in pair]
            missing = sum(int(np.sum((v<=1e-8)&(e>1e-8))) for v,e in zip(faces,exact))
            excess = sum(int(np.sum((v>1e-8)&(e<=1e-8))) for v,e in zip(faces,exact))
            length = sum(float(np.abs(v-e).sum()*h) for v,e in zip(faces,exact))
            b = inventory_from_faces(gas.numpy(),h,*faces,(1.e-8,))[0]
            return dict(false_closed=missing,false_open=excess,absolute_length_error_m=length,
                        detached_m2=b["detached_m2"])
        single_n = -moment_aligned_normal(gas,moments,-original)
        single_low = plane_constant(alpha,single_n,eps=0.)
        single_high = plane_constant(torch.ones_like(gas),single_n,eps=0.)
        single_error = (moments+cut_centered_moments(alpha,single_n)).square().sum(-1)
        aligned = metrics(shared_gas_apertures(alpha,single_n,single_low))
        rows = []
        for local,tol in ((False,1e-8),(False,.01),(False,.05),(True,1e-8),(True,.01),(True,.05)):
            est,valid = estimate_band_normal(gas,moments,tolerance=tol,local_tangent=local)
            normal = original.clone()
            lower = cut.clone()
            upper = plane_constant(torch.ones_like(gas),original,eps=0.)
            if bool(valid.any()):
                direction = est[valid]
                lower[valid],upper[valid] = band_plane_constants(gas[valid],direction,(moments[valid]*direction).sum(-1))
                normal[valid] = direction
            faces = shared_band_apertures(gas,normal,lower,upper)
            nx,ny = normal.unbind(-1)
            band_m = cut_centered_moments(cut_area(nx,ny,upper),normal)-cut_centered_moments(cut_area(nx,ny,lower),normal)
            prefer = valid & ((moments-band_m).square().sum(-1) < single_error)
            selected = shared_band_apertures(gas,torch.where(prefer[...,None],normal,single_n),
                                             torch.where(prefer,lower,single_low),torch.where(prefer,upper,single_high))
            rows.append(dict(local_tangent=local,tolerance=tol,accepted=int(valid.sum()),**metrics(faces),
                             selected_band_cells=int(prefer.sum()),moment_selected=metrics(selected)))
        mixed = (gas>1e-12)&(gas<1.-1e-12)
        groups[group] = dict(files_sha256=hashes,mixed_cells=int(mixed.sum()),youngs=metrics(base),moment_aligned=aligned,
                             polygon=metrics(exact),hybrid=rows)
    return dict(cpd=n,source=SOURCE,groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--cpd",type=int,nargs="+",default=[16,32,64,128])
    args = parser.parse_args()
    if any(n<8 or n%8 for n in args.cpd):
        parser.error("use positive multiples of eight cells per diameter")
    print(json.dumps([compare(args.directory,n) for n in args.cpd],indent=2,allow_nan=False))
