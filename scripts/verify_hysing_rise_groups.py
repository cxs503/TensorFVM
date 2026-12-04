"""Recompute speed-based similitude groups from independently tabulated SI properties."""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from tensorfvm.twophase_gap.hysing_rt0 import main as report_trajectory


def verify(reference):
    cases = json.loads(reference.read_bytes())["cases"]
    results = []
    for case, sigma in ((1, 24.5), (2, 1.96)):
        for units in ((1., 1., 1.), (.5, .7, 1000.), (.37, .43, 823.)):
            output = io.StringIO()
            args = [str(reference), "--case", str(case), "--cpd", "8", "--end", ".15",
                    "--formulation", "rt0_capillary", "--canonical-material-units",
                    "--rise-speed-groups", "--length-unit", str(units[0]),
                    "--velocity-unit", str(units[1]), "--density-unit", str(units[2])]
            with redirect_stdout(output):
                report_trajectory(args)
            report = json.loads(output.getvalue())
            checks = []
            largest = 0.
            for row in report["samples"]:
                if row["observable"] != "rise_velocity_m_s":
                    assert "rise_speed_groups" not in row
                    continue
                speed = dict(cases[str(case)][row["group"]]["rise_velocity_m_s"])[row["time_s"]]
                groups = row["rise_speed_groups"]
                observed = {"reference": groups["reference"], **groups["measured"]}
                for method, values in observed.items():
                    u = abs(speed + row["signed_errors"].get(method, 0.))
                    # SI: rho=1000 kg/m³, D=0.5 m, mu=10 Pa s, sqrt(gD)=0.7 m/s.
                    exact = [50*u, 500*u*u/sigma, 10*u/sigma, u/.7]
                    actual = [values[k] for k in ("reynolds", "weber", "capillary", "froude")]
                    np.testing.assert_allclose(actual, exact, rtol=2e-14, atol=0.)
                    largest = max(largest, float(np.max(np.abs(np.array(actual)/exact - 1))))
                measured = groups["measured"]["youngs"]
                checks.append(dict(group=row["group"], time_s=row["time_s"], reference=groups["reference"],
                                   youngs=measured, signed_weber_error=measured["weber"]-groups["reference"]["weber"]))
            assert len(checks) == 9
            results.append(dict(case=case, base_units=units, accepted_steps=report["accepted_steps"],
                                maximum_relative_formula_error=largest, samples=checks))
    return dict(reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(), runs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    print(json.dumps(verify(parser.parse_args().reference), indent=2, allow_nan=False))
