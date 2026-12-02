"""Translate the original Hysing terminal polygons and reverse the displacement."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tensorfvm.vof_plic import translate_periodic_moments, translate_periodic_plic
if __package__:
    from .verify_hysing_featflow import records, SOURCE
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from verify_hysing_featflow import records, SOURCE
    from verify_hysing_reference_grid import polygon_cell_moments


def run(directory,n):
    h = .5/n
    steps = n//2
    move = np.array([.25,-.125])
    shape = (4*n,2*n)
    j,i = torch.meshgrid(torch.arange(shape[0],dtype=torch.float64),
                         torch.arange(shape[1],dtype=torch.float64),indexing="ij")
    centres = torch.stack((i+.5,j+.5),dim=-1)
    def global_moment(f,m):
        return ((centres*f[...,None]+m)*h**3).sum(dim=(0,1))
    groups = {}
    for name,_,traces,hashes in records(directory,2):
        f0,m0 = polygon_cell_moments(traces,shape[1],shape[0],h,h)
        shift = steps*move*h
        shifted = [(np.array(line)+shift).tolist() for line in traces]
        bounds = np.vstack(traces)
        if np.any(bounds.min(axis=0)+np.minimum(shift,0.) < 0.) or np.any(bounds.max(axis=0)+np.maximum(shift,0.) > [1.,2.]):
            raise ValueError("translated reference geometry must stay inside the box")
        ft,mt = polygon_cell_moments(shifted,shape[1],shape[0],h,h)
        area = float(f0.sum())*h*h
        values = {}
        for method in ("youngs","moment_mixture","moment_bands"):
            f,m = f0,m0
            samples = []
            crossings = f.new_zeros(2)
            ledger = {}
            for sign,exact,em in ((1,ft,mt),(-1,f0,m0)):
                for _ in range(steps):
                    if method == "youngs":
                        f = translate_periodic_plic(f,*(sign*move))
                    else:
                        f,m = translate_periodic_moments(f,m,*(sign*move),detect_bands=method=="moment_bands",flux_ledger=ledger)
                        crossings += ledger["periodic_crossings"]
                row = dict(relative_gas_l1=float((f-exact).abs().sum())*h*h/area,
                           area_error_m2=float((f-exact).sum())*h*h)
                if method != "youngs":
                    centroid_error = (global_moment(f,m)-global_moment(exact,em))/area
                    periodic_shift = crossings*(h*h/area)*f.new_tensor([1.,2.])
                    row.update(centroid_error_m=centroid_error.tolist(),periodic_crossings_m2=(crossings*h*h).tolist(),
                               unwrapped_centroid_error_m=(centroid_error+periodic_shift).tolist(),
                               max_cell_moment_error=float((m-em).abs().max()))
                samples.append(row)
            values[method]=dict(translated=samples[0],returned=samples[1])
        groups[name]=dict(files_sha256=hashes,methods=values)
    return dict(cpd=n,steps_per_leg=steps,displacement_m=(steps*move*h).tolist(),groups=groups,source=SOURCE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--cpd",type=int,nargs="+",default=[16,32])
    args = parser.parse_args()
    if any(n<8 or n%8 for n in args.cpd):
        parser.error("use positive multiples of eight cells per diameter")
    print(json.dumps([run(args.directory,n) for n in args.cpd],indent=2,allow_nan=False))
