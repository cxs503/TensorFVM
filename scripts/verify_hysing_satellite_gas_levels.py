"""Compare gas inventory with contour visibility around the two published TP2D satellites."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records
from scripts.verify_hysing_geometric_overlap import satellite_footprints
from scripts.verify_hysing_reference_grid import cell_fractions
from scripts.verify_hysing_satellite_contour_distance import closed_outline, distances
from scripts.verify_hysing_satellite_sampling import satellite_windows
from tensorfvm.twophase_gap.hysing_gate import interface_contours


def measure(reference, archive):
    traces, hashes = next((lines, digests) for group, _, lines, digests in records(reference, 2) if group=="TP2D")
    satellites = dict(zip(("left","right"), satellite_footprints(traces), strict=True))
    prior = json.loads((archive/"case2_satellite_contour_distance.json").read_bytes())["grids"]
    rows = []
    for n in (24,32):
        h = .5/n
        ref = cell_fractions(traces,2*n,4*n,h,h)
        windows = [(region, info) for region,_,info in satellite_windows(traces,ref,h) if info["margin_radii"]==2.]
        fields = {"rasterized_TP2D":1.-ref}
        for name,mode in (("original","resolved_lvira"),("refined","lvira_late_half")):
            history=json.loads((archive/f"case2_{mode}_history_{n}.json").read_bytes())
            if (history["case"],history["cpd"],history["time_s"][-1],history["transport_reconstruction"]) != (2,n,3.,"lvira"):
                raise ValueError("expected a three-second LVIRA trajectory")
            fields[name]=torch.tensor(history["terminal_liquid_fraction"],dtype=torch.float64)
        for name,alpha in fields.items():
            control, = (r for r in prior if (r["cells"],r["field"])==(n,name))
            inventories={}
            for region,info in windows:
                local=1.-alpha[region]
                inventories[info["side"]]=dict(bounds_m=info["bounds_m"],gas_cm2=float(local.sum())*h*h*1.e4,
                                                reference_cm2=info["reference_gas_m2"]*1.e4,peak_gas=float(local.max()))
            levels=[]
            for gas_level in (.1,.25,.5,.75):
                lines=interface_contours(alpha,h,h,level=1.-gas_level)
                means={side:distances(closed_outline(trace),lines,.00002)["arc_mean_mm"] for side,trace in satellites.items()}
                if gas_level==.5 and any(not math.isclose(value,control["distances"][side]["arc_mean_mm"],abs_tol=1.e-10)
                                         for side,value in means.items()):
                    raise ArithmeticError("half-fraction control differs from the archived reference")
                levels.append(dict(gas_fraction=gas_level,contour_count=len(lines),arc_mean_mm=means))
            rows.append(dict(cells=n,field=name,windows=inventories,levels=levels))
    return dict(reference_hashes=hashes,margin_equivalent_satellite_radii=2.,grids=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    result=measure(args.reference,args.archive)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
