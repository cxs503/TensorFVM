"""Cross the accepted and 0.1 ms step sizes with both PLIC sweep orders at archived pressure peaks."""
import argparse
from copy import copy
import json
import math
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_accepted_peak_pressures import restart
from scripts.verify_hysing_peak_curvature_replay import peak_states


def measure(clocks, accepted):
    rows = []
    for (si, phase, carrier, meta), native in zip(peak_states(clocks), accepted, strict=True):
        dt = min(si.stable_time_step(), 3. - si.time)
        if (meta["time_s"], dt, si._plic_sweeps) != (native["time_s"], native["accepted_dt_s"], native["start_sweeps"]):
            raise ArithmeticError("accepted-step control was not reproduced")
        values = {}
        for name, step in (("accepted", dt), ("fixed", .0001)):
            for parity, order in enumerate(("xy", "yx")):
                state = copy(si)
                state._plic_sweeps = si._plic_sweeps + (si._plic_sweeps % 2 != parity)
                base = restart(state, si.alpha, (si.u, si.v), step)
                both = restart(state, phase, carrier, step)
                pressure = both.p - base.p
                values[f"{name}_{order}"] = (pressure-pressure.mean()).square().mean().sqrt().item()
        order = "yx" if si._plic_sweeps % 2 else "xy"
        if not math.isclose(values[f"accepted_{order}"], native["joint_mean_free_rms_Pa"], rel_tol=1.e-10, abs_tol=1.e-14):
            raise ArithmeticError("native pressure response differs from the independently restored step")
        rows.append(dict(time_s=si.time, accepted_dt_s=dt, native_order=order, rms_Pa=values,
                         step_order_interaction_Pa=(values["accepted_yx"]-values["accepted_xy"])
                                                   -(values["fixed_yx"]-values["fixed_xy"])))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clocks", type=Path)
    parser.add_argument("accepted", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(json.loads(args.clocks.read_bytes()), json.loads(args.accepted.read_bytes()))
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
