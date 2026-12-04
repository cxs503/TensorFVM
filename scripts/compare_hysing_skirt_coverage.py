"""Split the skirt symmetric-difference area into missed and spurious gas for each reference."""
import argparse
import json
import math
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_polygon_consensus import reference_regions


def coverage(reference_area, geometry):
    common = geometry["common_m2"]
    union = geometry["union_m2"]
    simulated = union + common - reference_area
    missed = reference_area - common
    extra = simulated - common
    tolerance = 1e-12
    if (not all(math.isfinite(x) for x in (common, union, reference_area)) or reference_area<=0.
            or min(simulated, common, missed, extra)<-tolerance or union<=0.):
        raise ValueError("inconsistent intersection and reference skirt area")
    if (not math.isclose(missed+extra,geometry["symmetric_difference_m2"],abs_tol=tolerance,rel_tol=1e-12)
            or not math.isclose(common/union,geometry["geometric_jaccard"],abs_tol=tolerance,rel_tol=1e-12)):
        raise ValueError("independent skirt area reconstruction disagrees")
    return dict(reference_cm2=reference_area*1e4, simulated_cm2=max(0.,simulated)*1e4,
                common_cm2=max(0.,common)*1e4, missed_cm2=max(0.,missed)*1e4, extra_cm2=max(0.,extra)*1e4,
                recall=common/reference_area, precision=common/simulated if simulated>tolerance else None,
                jaccard=common/union)


def measure(reference, histories, *, identify_histories=False):
    regions, hashes = reference_regions(reference,8)
    areas = regions["skirt"]["reference_m2"]
    result=[]
    for path in histories:
        row=json.loads(path.read_text())
        if row["case"]!=2 or row["time_s"][-1]!=3. or row["files_sha256"]!=hashes or row.get("mirrored_half"):
            raise ValueError("expected full-tank three-second Case 2 with original reference hashes")
        groups={g:coverage(area,row["terminal_shape"][g]["skirt"]) for g,area in areas.items()}
        simulated=[g["simulated_cm2"] for g in groups.values()]
        if max(simulated)-min(simulated)>1e-8:
            raise ValueError("independent groups imply inconsistent simulated areas")
        record = dict(model=row["model"],cells=row["cpd"],groups=groups)
        if identify_histories:
            record["history"] = path.name
        result.append(record)
    return dict(reference_sha256=hashes,runs=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("histories",nargs="+",type=Path)
    p.add_argument("--check-against",type=Path)
    p.add_argument("--identify-histories", action="store_true",
                   help="record the input filename to distinguish variants of one formulation")
    args=p.parse_args()
    result=measure(args.reference,args.histories,identify_histories=args.identify_histories)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
