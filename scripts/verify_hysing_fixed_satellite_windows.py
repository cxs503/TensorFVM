"""Compare physical gas inventories on the same TP2D satellite footprints and boxes at two resolutions."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import polygon_gas_loop, records
from scripts.verify_hysing_geometric_overlap import common_with_reference, satellite_footprints
from scripts.verify_hysing_reference_grid import cell_fractions


def fixed_box(traces, satellite):
    """Enclose the source footprint and a two-equivalent-radius margin in physical metres."""
    vertices = np.asarray(satellite)
    area = polygon_gas_loop(vertices)["area_m2"]
    margin = 2.*math.sqrt(area/math.pi)
    lo = vertices.min(axis=0)-margin
    hi = vertices.max(axis=0)+margin
    x,y = lo
    X,Y = hi
    box = [[x,y],[X,y],[X,Y],[x,Y]]
    # Treat the box as one cell and integrate all original reference polygons in it.
    dx,dy = hi-lo
    reference = float(cell_fractions([np.asarray(line)-lo for line in traces],1,1,dx,dy).item())*dx*dy
    return box, reference, area


def measure(reference, archive):
    traces, hashes = next((lines, digests) for name,_,lines,digests in records(reference,2) if name=="TP2D")
    windows = {}
    for side, satellite in zip(("left","right"),satellite_footprints(traces),strict=True):
        box, reference_area, satellite_area = fixed_box(traces,satellite)
        windows[side] = dict(box=box,satellite=satellite,reference_box_cm2=1e4*reference_area,
                             reference_satellite_cm2=1e4*satellite_area)
    rows = []
    for n in (32,48):
        h=.5/n
        ref = cell_fractions(traces,2*n,4*n,h,h)
        fields = {"rasterized_TP2D":1.-ref}
        for method in ("youngs","elvira"):
            data=json.loads((archive/f"case2_transport_{method}_history_{n}.json").read_bytes())
            if (data["case"],data["cpd"],data["time_s"][-1],data.get("transport_reconstruction","youngs"))!=(2,n,3.,method):
                raise ValueError("expected the archived three-second Hysing Case 2 trajectory")
            fields[method]=torch.tensor(data["terminal_liquid_fraction"],dtype=torch.float64)
        for method,field in fields.items():
            for side,w in windows.items():
                def gas_area(trace):
                    return 1e4*h*h*float(common_with_reference(field,h,h,[trace],"youngs").sum())
                box_gas = gas_area(w["box"])
                footprint_gas = gas_area(w["satellite"])
                if footprint_gas > min(box_gas,w["reference_satellite_cm2"]) + 1.e-8:
                    raise ArithmeticError("intersection exceeds the containing region")
                rows.append(dict(cells=n,field=method,side=side,gas_in_box_cm2=box_gas,
                                 gas_in_satellite_cm2=footprint_gas,gas_elsewhere_in_box_cm2=box_gas-footprint_gas,
                                 satellite_covered_percent=100.*footprint_gas/w["reference_satellite_cm2"]))
    return dict(reference_hashes=hashes,observation="youngs",windows={side:{k:v for k,v in w.items() if k!="satellite"}
                                                                      for side,w in windows.items()},rows=rows)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    result=measure(args.reference,args.archive)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
