"""Two full-tank planar-stress trajectories with different sources of the subcell normal."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.compare_hysing_jump_consensus import measure


def study(reference, archive):
    rows = []
    for n in (8,16):
        for kind in ("refit","inherited"):
            path = archive/f"rt0_stress_{kind}_history_{n}.json"
            history = json.loads(path.read_bytes())
            expected = (2,n,2,True,kind=="inherited",True,"rt0_matched_specific_clock",3.)
            actual = (history["case"],history["cpd"],history["pressure_refinement"],history["planar_viscous_stress"],
                      history.get("pressure_aligned_stress",False),history["relative_material_momentum"],
                      history["model"],history["time_s"][-1])
            if actual != expected:
                raise ValueError("expected a complete matched-pressure planar-stress history")
            row, = measure(reference,[path])
            rows.append(dict(stress_normal=kind,steps=len(history["time_s"])-1,**row))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("--check-against",type=Path)
    args = p.parse_args()
    rows = study(args.reference,args.archive)
    if args.check_against:
        compare(rows,json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows,indent=2,allow_nan=False))
