"""Audit pressure-link runs including any SI gate failures and three independent speeds."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .check_hysing_centroid_feedback import compare
    from .verify_hysing_featflow import records, SOURCE
else:
    from check_hysing_centroid_feedback import compare
    from verify_hysing_featflow import records, SOURCE


def summarize(reports, directory):
    summaries = []
    settings = None
    for report in reports:
        common = {k:v for k,v in report.items() if k not in ("passed","runs","pressure_link_width")}
        if settings is not None and common != settings:
            raise ValueError("expected matched materials, numerics and pressure tolerance")
        settings = common
        for item in report["runs"]:
            case = item["case"]
            if item["time_s"] != .1 or item["requested_duration_s"] != .1:
                raise ValueError("run did not reach 0.1 s")
            obs = item["final_observables"]
            groups = {}
            for name, history, _, hashes in records(directory, case):
                if not history[0,0] <= .1 <= history[-1,0]:
                    raise ValueError("reference does not bracket 0.1 s")
                ref = float(np.interp(.1, history[:,0], history[:,4]))
                groups[name] = dict(speed_m_s=ref, signed_error_m_s=obs["rise_velocity"]["si"]-ref,
                                    files_sha256=hashes)
            summaries.append(dict(case=case, cpd=item["cells_per_diameter"], width=report.get("pressure_link_width"),
                                  passed=item["passed"], accepted_steps=item["steps"], time_s=item["time_s"],
                                  speed_m_s=obs["rise_velocity"]["si"], centroid_y_m=obs["yc"]["si"],
                                  circularity=obs["circularity"]["si"], max_unit_errors=item["max_conversion_errors"],
                                  max_relative_area_drift=item["max_relative_gas_volume_drift"], groups=groups))
    return dict(settings=settings, source=SOURCE, runs=summaries)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--check-against", type=Path)
    args=parser.parse_args()
    result=summarize([json.loads(p.read_text()) for p in args.reports],args.directory)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
