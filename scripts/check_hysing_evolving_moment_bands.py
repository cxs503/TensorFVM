"""Regress a saved coarse moment history against its archive and independent fine replay."""
import argparse
import json
import math
from pathlib import Path

if __package__:
    from .check_hysing_centroid_feedback import ARCHIVE, compare
else:
    from check_hysing_centroid_feedback import ARCHIVE, compare


def check(run):
    folder = ARCHIVE.parent
    baseline = json.loads((folder/"evolving_coarse_moment_bands.json").read_text())
    baseline.append(json.loads((folder/"evolving_coarse_moment_bands32.json").read_text()))
    matching = [r for r in baseline if r["fine_dx_m"]==run["fine_dx_m"]]
    if len(matching)!=1:
        raise ValueError("no matching archived fine-grid spacing")
    if "anisotropic" in run["profiles"]:
        controls = dict(run, profiles={k: v for k, v in run["profiles"].items() if k != "anisotropic"})
        compare(controls, matching[0])
        cpd = round(.5 / run["fine_dx_m"])
        weighted = json.loads((folder / f"evolving_weighted_moment_bands{cpd}.json").read_text())
        compare(run["profiles"]["anisotropic"], weighted["profiles"]["anisotropic"])
    else:
        compare(run, matching[0])
    independent = json.loads((folder/"restricted_skirt_spline_evolving.json").read_text())
    fine = next(row["profiles"]["bicubic"] for row in independent
                if row["fine_cpd"] == .5/run["fine_dx_m"])
    for key in ("start_s","end_s","fine_steps"):
        compare(run[key],fine[key],key)
    assert math.isclose(run["fine_skirt_area_m2"],fine["restricted_fine"]["skirt_m2"],abs_tol=1e-12,rel_tol=0.)
    assert abs(run["initial_area_m2"]-fine["initial_gas_m2"]) < 1e-12
    assert abs(run["fine_area_m2"]-run["initial_area_m2"]-fine["restricted_fine"]["gas_drift_m2"]) < 1e-12
    for profile in run["profiles"].values():
        assert 0 <= profile["bounds"][0] <= profile["bounds"][1] <= 1.
        assert abs(profile["total_drift_m2"]) < 1e-12
        end = run["fine_skirt_area_m2"] + profile["skirt_error_m2"]
        assert abs(end - fine["initial_skirt_m2"] - profile["skirt_transfer_m2"]) < 1e-12


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    check(json.loads(args.run.read_text()))
    print("Matched terminal observations, fine reference, phase bounds and gas budgets.")
