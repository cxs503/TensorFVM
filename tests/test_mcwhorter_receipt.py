"""Internal integrity of a historical receipt, not a gate on future source HEAD."""

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


DIRECTORY = Path(__file__).resolve().parents[1] / "benchmarks/mcwhorter"


def test_historical_receipt_hashes_and_metric_verdicts_are_consistent():
    receipt = json.loads((DIRECTORY / "receipt.json").read_text())
    summary = json.loads((DIRECTORY / "summary.json").read_text())
    assert receipt["schema"] == "tensorfvm.mcwhorter.receipt.v1"
    assert receipt["interpretation"] == "historical_run_not_current_head_status"
    assert receipt["remote_base_sha"] == summary["provenance"]["remote_base_sha"]
    assert receipt["source_sha256"] == summary["provenance"]["source_sha256"]
    # Source hashes identify what was run; deliberately do not compare them
    # with the present checkout or infer that later source revisions passed.
    for entry in receipt["files"]:
        contents = (DIRECTORY / entry["path"]).read_bytes()
        assert len(contents) == entry["bytes"]
        assert hashlib.sha256(contents).hexdigest() == entry["sha256"]
    rows = summary["rows"] + [summary["time_refinement"]]
    for row in rows:
        for metric in row["metrics"]:
            actual = math.isfinite(metric["value"]) and metric["value"] < metric["limit"]
            assert metric["passed"] == actual
        assert row["passed"] == all(m["passed"] for m in row["metrics"])
    for metric in summary["campaign_metrics"]:
        assert metric["passed"] == (math.isfinite(metric["value"])
                                    and metric["value"] < metric["limit"])
    assert summary["passed"] == (rows[-2]["passed"] and rows[-1]["passed"]
                                  and all(m["passed"] for m in summary["campaign_metrics"]))
    with (DIRECTORY / "convergence.csv").open() as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == len(rows) == 4
    for record, row in zip(records, rows):
        for key, value in record.items():
            assert float(value) == row[key]


def test_historical_profiles_reproduce_the_stored_volume_and_errors():
    summary = json.loads((DIRECTORY / "summary.json").read_text())
    phi = summary["parameters"]["porosity"]
    initial = summary["parameters"]["residual_wetting"]
    paths = [f"profile_n{r['cells']}.csv" for r in summary["rows"]] + ["profile_dt_half.csv"]
    rows = summary["rows"] + [summary["time_refinement"]]
    for path, row in zip(paths, rows):
        profile = np.loadtxt(DIRECTORY / path, delimiter=",", skiprows=1)
        assert profile.shape == (row["cells"], 3)
        assert np.isfinite(profile).all()
        dx = summary["length_m"] / row["cells"]
        x, actual, reference = profile.T
        np.testing.assert_allclose(x, (np.arange(row["cells"]) + 0.5) * dx, rtol=1e-14)
        inventory = phi * dx * (actual - initial)
        volume = float(inventory.sum())
        l1 = float(phi * dx * np.abs(actual - reference).sum()
                   / row["reference_imbibed_volume_m"])
        centroid = float(np.dot(x, inventory) / volume)
        np.testing.assert_allclose([volume, l1, centroid],
            [row["imbibed_volume_m"], row["profile_l1"], row["centroid_m"]],
            rtol=2e-12, atol=1e-15)
