"""Lower bounds on simultaneous L1 agreement with the three published Case 2 contours."""
import argparse
import itertools
import json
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


def run(directory,n):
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
    return dict(cpd=n,source=SOURCE,files_sha256=hashes,metrics=result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--cpd",type=int,nargs="+",default=[16,32,64])
    args=parser.parse_args()
    if any(n<8 or n%8 for n in args.cpd):
        parser.error("use positive multiples of eight cells per diameter")
    print(json.dumps([run(args.directory,n) for n in args.cpd],indent=2,allow_nan=False))
