"""Compare the packaged Hysing CLI with archived full-tank runs at the reference sample times."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from scripts.check_hysing_centroid_feedback import compare


def measure(directory):
    reference = directory / "hysing_trajectory_reference.json"
    rows = []
    for model in ("rt0_subcells2", "rt0_capillary", "rt0_matched_capillary"):
        path = directory / f"{model}_history_8.json"
        raw = path.read_bytes()
        history = json.loads(raw)
        command = [sys.executable, "-m", "tensorfvm.twophase_gap.hysing_rt0", str(reference),
                   "--case", "2", "--cpd", "8", "--end", "3", "--formulation", model]
        result = json.loads(subprocess.check_output(command))
        dt = history["time_s"]
        if (result["formulation"] != model or result["reference_sha256"] != hashlib.sha256(reference.read_bytes()).hexdigest()
                or result["solver_time_s"] != dt[result["accepted_steps"]]):
            raise ArithmeticError("packaged solver changed the accepted endpoint or reference")
        fields = ("centroid_y_m", "rise_velocity_m_s")
        errors = {g: {k: [] for k in fields} for g in ("TP2D", "FreeLIFE", "MooNMD")}
        parity = {k: 0. for k in fields}
        for sample in result["samples"]:
            field, t = sample["observable"], sample["time_s"]
            i = int(np.searchsorted(dt, t))
            left, right = sample["bracket_s"]
            if right != dt[i] or left not in (dt[i], dt[max(0, i-1)]) or not left <= t <= right:
                raise ArithmeticError("sample bracket differs from the archived accepted steps")
            value = np.interp(t, dt, [row[field] for row in history["observations"]])
            error = sample["signed_errors"]["cell_centre"]
            parity[field] = max(parity[field], abs(value - (sample["reference"]+error)))
            errors[sample["group"]][field].append(error)
        if not all(v < 1.e-12 for v in parity.values()):
            raise ArithmeticError(f"archived observation mismatch in {model}: {parity}")
        rows.append(dict(formulation=model, accepted_steps=result["accepted_steps"],
                         solver_time_s=result["solver_time_s"], reference_sha256=result["reference_sha256"],
                         history_sha256=hashlib.sha256(raw).hexdigest(), max_archive_difference=parity,
                         sample_errors={g: {k: dict(samples=len(v), max_abs=max(map(abs,v)),
                                                  rms=float(np.sqrt(np.mean(np.square(v)))))
                                            for k,v in row.items()} for g,row in errors.items()}))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    data = measure(args.archive)
    if args.check_against:
        compare(data, json.loads(args.check_against.read_text()))
    print(json.dumps(data, indent=2, allow_nan=False))
