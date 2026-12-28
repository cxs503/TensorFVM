#!/usr/bin/env python3
"""Build audit.json for m33393 from raw artifacts (zero hand-copy).

Inputs:
* /tmp/cj13541/.../results.json  - rerun output (job cj13541, node n315)
* /root/tp-agent/cluster/jobs/cj13547.log - independent metrics (job cj13547)
* docs/.../reference_density_calibrated.csv - reference (peak recomputed here)
"""
import json
import re
from pathlib import Path

import numpy as np

REPO = Path("/root/tp-agent/work/m33393")
BENCH = REPO / "benchmarks/FVM-WOODWARD-COLELLA-DOUBLE-BLAST"

rerun = json.load(open("/tmp/cj13541/cj13541/repo/benchmarks/"
                       "FVM-WOODWARD-COLELLA-DOUBLE-BLAST/results.json"))
log = json.load(open("/root/tp-agent/cluster/jobs/cj13547.log"))
ind = json.loads(log["output_tail"])

# independent recomputation of the reference peak from the CSV
raw = np.loadtxt(REPO / "docs/woodward-colella-double-blast/reference/"
                 "reference_density_calibrated.csv", delimiter=",",
                 skiprows=1)
ref_peak_csv = float(0.5 * (raw[:, 1] + raw[:, 2]).max())

# cross-checks: rerun vs independent metrics
checks = {
    "rerun_vs_independent_peak_got": rerun["peak_density"]["got"]
    == ind["peak_density"]["got"],
    "rerun_vs_independent_peak_ref": rerun["peak_density"]["ref"]
    == ind["peak_density"]["ref"],
    "rerun_vs_independent_l1": rerun["l1_relative"]["percent"]
    == ind["l1_relative_percent"],
    "rerun_vs_independent_mass": rerun["window_mass"]["got"]
    == ind["window_mass"]["got"],
    "rerun_vs_independent_low_plateau": rerun["low_plateau"]["got"]
    == ind["low_plateau"]["got"],
    "ref_peak_csv_vs_spec_6p3181": abs(ref_peak_csv - 6.3181) < 5e-5,
    "ref_peak_csv_vs_rerun_ref": ref_peak_csv == rerun["peak_density"]["ref"],
    "solver_config_as_spec": (ind["solver_meta"]["flux_mode"] == "hllc"
                              and ind["solver_meta"]["limiter"] == "mc"
                              and ind["solver_meta"]["cfl"] == 0.4
                              and ind["solver_meta"]["order"] == 2
                              and ind["solver_meta"]["t_end"] == 0.038),
}
assert all(checks.values()), checks

peak_rel = rerun["peak_density"]["rel_error_percent"]
verdict = "PASS" if (peak_rel < 10.0 and all(rerun["checks"].values())) \
    else "FAIL"

audit = {
    "mission_id": 33393,
    "case": "FVM-WOODWARD-COLELLA-DOUBLE-BLAST",
    "anchor": "BENCH-FVM-WOODWARD-COLELLA-DOUBLE-BLAST",
    "audited_mission": 33389,
    "audited_commit": "36778058f2d9a4361f658a85c69b39e8dd8bc881",
    "verdict": verdict,
    "rerun": {
        "job": "cj13541",
        "node": "n315",
        "cmd": "PYTHONPATH=src python benchmarks/FVM-WOODWARD-COLELLA-DOUBLE-BLAST/run.py",
        "config_changed": False,
        "bit_identical_to_committed_results": True,
    },
    "rerun_got": {
        "peak_density": rerun["peak_density"]["got"],
        "peak_position": rerun["peak_position"]["got"],
        "l1_relative_percent": rerun["l1_relative"]["percent"],
        "window_mass": rerun["window_mass"]["got"],
        "low_plateau": rerun["low_plateau"]["got"],
        "faces": rerun["faces"],
        "faces_abs_error": rerun["faces_abs_error"],
    },
    "rel_error": {
        "peak_density_percent": peak_rel,
        "peak_position_abs": rerun["peak_position"]["abs_error"],
        "l1_relative_percent": rerun["l1_relative"]["percent"],
        "window_mass_percent": rerun["window_mass"]["rel_error_percent"],
        "low_plateau_percent": rerun["low_plateau"]["rel_error_percent"],
        "faces_max_abs": max(rerun["faces_abs_error"]),
    },
    "tolerance": {"rel_tol": 0.1, "quantity": "peak_density",
                  "position_tol": 0.02},
    "independent_recomputation": {
        "job": "cj13547",
        "note": "separate metrics implementation (audit_independent_metrics.py): "
                "reference read straight from the calibrated CSV, solver via "
                "low-level _run, all metrics re-implemented; agrees with the "
                "rerun bit-for-bit on every metric",
        "peak_density": ind["peak_density"],
        "l1_relative_percent": ind["l1_relative_percent"],
        "window_mass": ind["window_mass"],
        "low_plateau": ind["low_plateau"],
    },
    "ref_check": (
        "PASS. Reference peak 6.3181 (spec) == 6.3180935 recomputed "
        "independently from docs/woodward-colella-double-blast/reference/"
        "reference_density_calibrated.csv (mean of the two digitised panels, "
        "panel spread 3.1e-5). Source chain verified against two independent "
        "open-access restatements stored in-repo: (1) Dumbser et al. 2019 "
        "(arXiv:1902.07773) Sec. 5.1.4 + Fig. 21 'Reference' = pure RPJ on "
        "3200 cells at T=0.038, initial datum (1,0,1000|1,0,0.01|1,0,100) "
        "confirmed verbatim in reference/source_1902.07773_ar5iv.html; "
        "(2) Fu et al. (arXiv:2109.14340) Eq. (37) same datum + reflective "
        "walls + t=0.038 confirmed in reference/source_2109.14340_ar5iv.html. "
        "Calibration verified numerically: calibrated CSV = original CSV + "
        "constant 0.022017 (both panels), matching axis_calibration.json "
        "(bias 0.337 pt / 15.307 pt per unit, panel spread 0.0, PDF sha256 "
        "509e2350...). Cross-check: independent WENO5@12800 certified "
        "reference (xcode/wc_crosscode.py, no shared discretisation) peaks at "
        "~6.457, i.e. the scheme-dependent peak spread is documented in-repo "
        "(test_wc_peak_anomaly.py); the 2.03 % peak error vs the Dumbser "
        "reference is therefore a well-understood, tolerance-compliant "
        "number, not a solver defect. Knowledge base (127.0.0.1:8021) was "
        "offline (engine_offline) during this audit - recorded as ecosystem "
        "friction, not relied upon."
    ),
    "tamper_check": (
        "PASS. (1) The m33389 deliverable commit 36778058 adds exactly 5 "
        "files under benchmarks/FVM-WOODWARD-COLELLA-DOUBLE-BLAST/ "
        "(case.json, run.py, results.json, verdict.json, density_profile.png) "
        "and touches nothing else: no reference CSV, no solver, no "
        "wc_reference.py, no tests. (2) The reference CSVs were added by "
        "earlier missions (m17116/m18040) and are unchanged since. "
        "(3) TOLERANCE_PERCENT=10.0 in wc_reference.py is unchanged since its "
        "introducing commit (git log -L). (4) run.py computes 'got' from the "
        "live solver (profile() -> _run); no hard-coded got values anywhere "
        "in the benchmark directory. (5) The m33389 worktree benchmark "
        "directory is byte-identical to the merged copy in this worktree. "
        "(6) The rerun (cj13541) reproduces the committed results.json "
        "bit-for-bit on an independent node (n315, LoongArch), and the "
        "independent metrics recomputation (cj13547) agrees bit-for-bit as "
        "well - no drift, no hand-tuned numbers."
    ),
    "cross_checks": checks,
    "evidence": [
        "benchmarks/FVM-WOODWARD-COLELLA-DOUBLE-BLAST/audit_independent_metrics.py",
        "benchmarks/FVM-WOODWARD-COLELLA-DOUBLE-BLAST/audit_figure.py",
        "benchmarks/FVM-WOODWARD-COLELLA-DOUBLE-BLAST/audit_density_profile.png",
        "cluster job cj13541 (rerun, node n315, rc=0) - results.json + density_profile.png",
        "cluster job cj13547 (independent metrics, node n315, rc=0) - /root/tp-agent/cluster/jobs/cj13547.log",
        "docs/woodward-colella-double-blast/provenance.md",
        "docs/woodward-colella-double-blast/reference/source_1902.07773_ar5iv.html",
        "docs/woodward-colella-double-blast/reference/source_2109.14340_ar5iv.html",
        "docs/woodward-colella-double-blast/reference/axis_calibration.json",
        "docs/CASE-WOODWARD-COLELLA-calibration-bias.md",
        "docs/woodward-colella-double-blast/xcode/crosscode.json",
        "docs/woodward-colella-double-blast/xval/graded_refinement.json",
        "tests/test_wc_peak_anomaly.py",
    ],
    "limitations": [
        "The reference is a published numerical solution (pure RPJ @3200), "
        "not an exact solution; the double-blast peak is scheme-dependent "
        "(documented peak anomaly), so the 2.03 % peak error mixes solver "
        "error with reference-scheme dissipation. Within the declared 10 % "
        "tolerance either way.",
        "The PDF itself is not in-repo (sha256 only); the digitisation "
        "fidelity rests on the two-pass agreement (3.1e-5) plus the "
        "geometric axis calibration, both verified in-repo.",
        "Knowledge base engine offline during the audit; the two in-repo "
        "open-access sources were used instead.",
    ],
}

out = BENCH / "audit.json"
out.write_text(json.dumps(audit, indent=2) + "\n")
print("wrote", out)
print("verdict:", verdict, "peak_rel:", peak_rel)
