"""Compare fixed-RT0-subgrid Case 2 trajectories with two viscosity material samplings."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.compare_hysing_jump_consensus import measure


def study(reference, archive):
    rows = []
    for n in (8,16):
        for parent,stem in ((False,"rt0_matched_specific_clock_subcells2"),(True,"rt0_parent_viscosity")):
            path = archive/f"{stem}_history_{n}.json"
            history = json.loads(path.read_bytes())
            if (history['case'],history['cpd'],history['pressure_refinement'],history.get('parent_viscosity',False),
                history['relative_material_momentum'],history['model'],history['time_s'][-1]) != (
                    2,n,2,parent,True,"rt0_matched_specific_clock",3.):
                raise ValueError("expected a complete matched-pressure viscosity trajectory")
            row, = measure(reference,[path])
            rows.append(dict(parent_viscosity=parent,steps=len(history['time_s'])-1,**row))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("--check-against",type=Path)
    args = p.parse_args()
    result = study(args.reference,args.archive)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
