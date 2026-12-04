"""Measure the sensitivity of crossed RT0 capillary loads to the size of a single SI step."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_crossed_face_loads import measure


def evaluate(state, archived):
    rows = []
    for dt in (.00005, .0001, .0002, .0004):
        result = measure(state, step_s=dt)
        if dt == archived["step_s"]:
            compare(result, archived)
        shares = result["centered_covariance_share"]
        if not math.isclose(sum(shares.values()), 1., abs_tol=1.e-10, rel_tol=0.):
            raise ArithmeticError("crossed sources did not recover the pressure variance")
        rms = {k: v["mean_free_rms_Pa"] for k, v in result["pressure"].items()}
        rows.append(dict(step_s=dt, rms_Pa=rms, rms_pressure_impulse_Pa_s=dt*rms["total"],
                         covariance_share=shares))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("archived", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    with np.load(args.state, allow_pickle=False) as state:
        rows = evaluate(state, json.loads(args.archived.read_bytes()))
    if args.check_against:
        compare(rows, json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows, indent=2, allow_nan=False))
