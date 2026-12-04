"""Cross native post-advection capillary loads between two Case 2 phase histories."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_crossed_endpoint_state import SI, make
from scripts.verify_rt0_independent_clocks import pressure_difference_metrics


def measure(state, reference=None, *, step_s=.0001):
    def advance(phase, imposed=None):
        solver = make(SI)
        solver.time = 3.
        solver.set_alpha(torch.from_numpy(state[phase + "_alpha"].copy()))
        solver.u = torch.from_numpy(state["si_u_m_s"].copy())
        solver.v = torch.from_numpy(state["si_v_m_s"].copy())
        native = solver._csf_face_forces
        captured = []

        def supply():
            native()
            captured.append(tuple(x.copy() for x in solver._rt0_face_force))
            if imposed is not None:
                solver._rt0_face_force = imposed
            return None, None

        solver._csf_face_forces = supply
        if not 0. < step_s <= solver.stable_time_step():
            raise ValueError("crossed-load step must satisfy the restored state’s stability limit")
        solver.step(step_s)
        force, = captured
        return solver.p, force

    p00, f0 = advance("si")
    p11, f1 = advance("restored")
    p01, f0_repeat = advance("si", f1)
    p10, f1_repeat = advance("restored", f0)
    for original, crossed in ((f0, f0_repeat), (f1, f1_repeat)):
        for a, b in zip(original, crossed, strict=True):
            np.testing.assert_array_equal(a, b)

    total = p11 - p00
    fields = dict(face_load=((p01 - p00) + (p11 - p10)) / 2,
                  receiving_phase=((p10 - p00) + (p11 - p01)) / 2)
    torch.testing.assert_close(sum(fields.values()), total, rtol=1e-12, atol=1e-12)
    centered = total - total.mean()
    energy = centered.square().mean()
    stats = {k:pressure_difference_metrics(x, .5/24) for k,x in fields.items()}
    stats["total"] = pressure_difference_metrics(total, .5/24)
    if reference is not None:
        compare(stats["total"], reference["phase_pressure"]["full"])
    shares = {k:float(((x-x.mean())*centered).mean()/energy) if energy else None
              for k,x in fields.items()}
    return dict(duration_s=3., step_s=step_s, pressure=stats, centered_covariance_share=shares)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("state", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    with np.load(args.state, allow_pickle=False) as data:
        result = measure(data, json.loads(args.reference.read_bytes()))
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
