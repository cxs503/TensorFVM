"""Cross-check normalized vertical gas redistribution in terminal Hysing reports."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

if __package__:
    from .hysing_vertical_transport import vertical_transport_distance
else:
    from hysing_vertical_transport import vertical_transport_distance


def summarize(run):
    if run["end_s"] != 3. or run["start_s"] != 2.:
        raise ValueError("expected the terminal 2–3 s paired experiment")
    dy = .5/run["cpd"]
    result = {k: run[k] for k in ("cpd","feedback_dt_factor","steps","source","files_sha256",
                                    "reference_gas_area_by_row_m2")}
    result["methods"] = {}
    subrows = 256
    for k in ("centroid_bands","midpoint_carrier"):
        arm = run["methods"][k]
        a = np.array(arm["vertical_gas_area_by_row_m2"])
        y = (np.arange(len(a))+.5)*dy
        if not np.isclose(y@a/a.sum(), arm["terminal_rise_observations"]["cell_centre"]["centroid_y_m"],
                          atol=1e-12, rtol=0.):
            raise ValueError("row areas do not reproduce the observed gas centroid")
        metric = {}
        for g, mass in result["reference_gas_area_by_row_m2"].items():
            b = np.array(mass)
            heights = (np.arange(len(a)*subrows)+.5)*(dy/subrows)
            independent = wasserstein_distance(heights, heights, np.repeat(a,subrows), np.repeat(b,subrows))
            budget = vertical_transport_distance(a, b, dy)
            for field, value in budget.items():
                if not np.isclose(value, arm["vertical_transport"][g][field], rtol=1e-12, atol=1e-13):
                    raise ValueError(f"{k}/{g}: inconsistent reported {field}")
            error = abs(independent-budget["wasserstein_m"])
            if error > dy/subrows+1e-13:
                raise ValueError(f"{k}/{g}: transport distance disagrees with independent subrow quadrature")
            if not np.isclose(y@b/b.sum()-y@a/a.sum(), budget["reference_minus_numerical_centroid_m"],
                              atol=1e-12, rtol=0.):
                raise ValueError("signed transport does not reproduce the centroid difference")
            metric[g] = dict(**budget, subrow_wasserstein_m=independent, subrow_error_m=error)
        result["methods"][k] = dict(gas_area_by_row_m2=a.tolist(), groups=metric)
    result.update(subrows_per_cell=subrows, subrow_error_bound_m=dy/subrows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([summarize(json.loads(p.read_text())) for p in args.runs],indent=2,allow_nan=False))
