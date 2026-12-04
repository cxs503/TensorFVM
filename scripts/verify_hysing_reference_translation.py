"""Translate three terminal Hysing outlines with prescribed velocity and no pressure solve."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records
from scripts.verify_hysing_geometric_overlap import common_with_reference
from scripts.verify_hysing_reference_grid import cell_fractions, SKIRT_CUT_M
from tensorfvm.vof_plic import advect_plic


def measure(reference, methods=("youngs", "elvira", "elvira_l1"), grids=(16, 32, 64)):
    rows = []
    hashes = {}
    displacement = np.array([1./16., 1./32.])
    for group, _, outlines, digest in records(reference, 2):
        hashes[group] = digest
        shifted = [np.asarray(points)+displacement for points in outlines]
        for n in grids:
            h = .5/n
            exact = cell_fractions(outlines, 2*n, 4*n, h, h)
            target = cell_fractions(shifted, 2*n, 4*n, h, h)
            steps = n//2
            ix, iy = (displacement/h).astype(int)
            torch.testing.assert_close(exact.roll((int(iy),int(ix)),(0,1)), target, rtol=0., atol=2.e-12)
            u = exact.new_full((4*n,2*n+1), displacement[0])
            v = exact.new_full((4*n+1,2*n), displacement[1])
            cut = round((SKIRT_CUT_M+displacement[1])/h)
            for method in methods:
                alpha = 1.-exact
                for step in range(steps):
                    alpha = advect_plic(alpha, u, v, 1./steps, h, h, order=("xy","yx")[step%2],
                                        conservative_bounds=True, split_compression=True, reconstruction=method)
                gas = 1.-alpha
                net = (gas-target).sum().item()*h*h
                if abs(net)>1.e-12 or alpha.min()<0. or alpha.max()>1.:
                    raise ArithmeticError("translation lost phase volume or boundedness")
                common = common_with_reference(alpha, h, h, shifted, "youngs")
                if torch.any(common>torch.minimum(gas,target)+1.e-11):
                    raise ArithmeticError("geometric overlap exceeds the available gas")
                difference = gas+target-2.*common
                inventory = (gas-target).abs()
                rows.append(dict(reference=group,cells_per_diameter=n,method=method,steps=steps,
                                 net_gas_error_m2=net,full_inventory_l1_cm2=inventory.sum().item()*h*h*1e4,
                                 skirt_inventory_l1_cm2=inventory[:cut].sum().item()*h*h*1e4,
                                 skirt_difference_cm2=difference[:cut].sum().item()*h*h*1e4))
    return dict(displacement_m=displacement.tolist(),duration_s=1.,reference_hashes=hashes,rows=rows)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("--check-against",type=Path)
    p.add_argument("--methods", nargs="+", choices=("youngs","elvira","elvira_l1","lvira","lvira_l1"), default=("youngs","elvira","elvira_l1"))
    p.add_argument("--grids", nargs="+", type=int, choices=(16,32,64), default=(16,32,64))
    args=p.parse_args()
    rows=measure(args.reference,args.methods,args.grids)
    if args.check_against:
        compare(rows,json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows,indent=2,allow_nan=False))
