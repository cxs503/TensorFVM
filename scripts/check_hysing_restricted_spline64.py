"""Check the fine reference and independently close all four 64-to-32 replay budgets."""
import argparse
import json
import math
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing"


def compare_replays(bicubic):
    sources = {"mean": "restricted_skirt_transport_64_to_32", "limited": "restricted_skirt_linear_half_faces",
               "fine_pair": "restricted_skirt_half_faces"}
    rows = {k: json.loads((ASSETS/(name+".json")).read_text())["exact"] for k,name in sources.items()}
    if not bicubic.get("bicubic_half_face_velocities"):
        raise ValueError("expected a bicubic half-face replay")
    rows["bicubic"] = bicubic
    reference = rows["mean"]
    output = {}
    for name, row in rows.items():
        for key in ("start_s", "end_s", "fine_steps", "initial_skirt_m2", "initial_gas_m2", "restricted_fine"):
            if reference[key] != row[key]:
                raise ValueError(f"unmatched fine state in {name}: {key}")
        budget = row["skirt_error_m2"]
        transfers = budget["transfers"]
        if transfers["fine"] != reference["skirt_error_m2"]["transfers"]["fine"]:
            raise ValueError(f"unmatched fine transport in {name}")
        sums = {k: sum(v.values()) for k,v in transfers.items()}
        local = sums["reset_coarse"] - sums["fine"]
        accumulated = sums["evolving_coarse"] - sums["reset_coarse"]
        excess = row["coarse_transport"]["skirt_m2"] - row["restricted_fine"]["skirt_m2"]
        if not math.isclose(local+accumulated, excess, abs_tol=1e-13, rel_tol=0.):
            raise ValueError(f"unclosed transfer budget in {name}")
        skirt = row["overlap"]["skirt"]
        jaccard = skirt["common_m2"]/skirt["union_m2"]
        if not math.isclose(jaccard,skirt["geometric_jaccard"],rel_tol=1e-12):
            raise ValueError(f"incorrect geometric overlap in {name}")
        output[name] = dict(excess_m2=excess, local_error_m2=local, accumulated_error_m2=accumulated,
                            jaccard=jaccard, closure_m2=excess-local-accumulated)
    return dict(start_s=reference["start_s"],end_s=reference["end_s"],fine_steps=reference["fine_steps"],
                fine_skirt_area_m2=reference["restricted_fine"]["skirt_m2"],profiles=output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bicubic",type=Path)
    p.add_argument("--check-archive",action="store_true")
    a=p.parse_args()
    report=compare_replays(json.loads(a.bicubic.read_text()))
    if a.check_archive:
        from check_hysing_centroid_feedback import compare
        compare(report,json.loads((ASSETS/"restricted_spline64_comparison.json").read_text()))
    print(json.dumps(report,indent=2,allow_nan=False))
