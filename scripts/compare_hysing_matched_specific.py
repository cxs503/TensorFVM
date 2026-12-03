"""Measure the Hysing matched pressure normal with liquid-specific implicit stress."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.compare_hysing_jump_consensus import measure
from scripts.compare_hysing_volume_fit import check_cli
from scripts.verify_hysing_polygon_consensus import reference_regions


def study(reference, archive, cells=(8, 16)):
    regions, hashes = reference_regions(reference, 8)
    areas = regions["skirt"]["reference_m2"]
    rows = []
    for n in cells:
        paths = [archive/f"{model}_history_{n}.json" for model in ("rt0_specific_clock","rt0_matched_specific_clock")]
        base, matched = [json.loads(p.read_bytes()) for p in paths]
        if not (hashes == base["files_sha256"] == matched["files_sha256"]) or not all(h["relative_material_momentum"] for h in (base,matched)):
            raise ValueError("input reference or material transport differs between formulations")
        for r,h in zip(measure(reference,paths),(base,matched)):
            rows.append(dict(cells=n, model=h["model"], steps=len(h["time_s"])-1,
                             rms_mm_s=r["speed_mm_s"]["solver_to_mean_rms"],
                             mean_skirt_cm2=r["skirt_cm2"]["mean_difference"],
                             group_coverage={g:s["skirt"]["common_m2"]/areas[g] for g,s in h["terminal_shape"].items()}))
    history = json.loads((archive/"rt0_matched_specific_clock_history_8.json").read_bytes())
    reports = [json.loads((archive/f"rt0_matched_specific_cli_density_{d}.json").read_bytes()) for d in (1,999)]
    digest = hashlib.sha256((archive/"hysing_trajectory_reference.json").read_bytes()).hexdigest()
    for d,report in zip((1,999),reports):
        if (report["formulation"]!="rt0_matched_specific_clock" or not report["canonical_material_units"]
                or report["unit_scales"]["density_kg_m3"]!=d or report["reference_sha256"]!=digest):
            raise ValueError("unexpected wheel configuration or SI reference")
    if any(reports[0][k]!=reports[1][k] for k in ("accepted_steps","solver_time_s","samples")):
        raise ArithmeticError("canonical density conversion changed a physical sample or its clock")
    parity = [check_cli(r,history,transport_reconstruction="youngs") for r in reports]
    return dict(trajectories=rows, wheel_sample_checks=parity, density_units_kg_m3=[1,999],
                reference_sha256=digest)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--check-against",type=Path)
    parser.add_argument("--cells", nargs="+", type=int, default=[8, 16],
                        help="cells per diameter with both archived pressure formulations")
    args=parser.parse_args()
    data=study(args.reference, args.archive, args.cells)
    if args.check_against:
        compare(data,json.loads(args.check_against.read_bytes()))
    print(json.dumps(data,indent=2,allow_nan=False))
