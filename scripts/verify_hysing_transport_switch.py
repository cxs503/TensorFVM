"""Change the ELVIRA residual once during a Case 2 trajectory and check the unchanged prefix."""
import argparse
import json
from bisect import bisect_left
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_moving_pressure import trial_solver
from scripts.verify_hysing_pressure_link_history import run


def measure(reference, control, switch_time):
    if "transport_switch" in control or "time_refinement" in control:
        raise ValueError("expected a constant-method trajectory with its original time steps")
    initial = control["transport_reconstruction"]
    final = {"elvira": "elvira_l1", "elvira_l1": "elvira"}[initial]
    if (control["case"], control["cpd"], control["model"], control["curvature"]) != (
            2, 16, "rt0_capillary", "height_circular_resolved_extension"):
        raise ValueError("expected the constant-method Case 2 control on the 16-cell grid")
    h = run(reference, 2, 16, None, 3., terminal_shape=True, include_terminal_field=True,
            solver_type=trial_solver("rt0_capillary"), curvature=control["curvature"],
            transport_reconstruction=initial, transport_switch=(switch_time, final))
    index = bisect_left(control["time_s"], switch_time)
    if (h["transport_switch"]["first_start_s"] != control["time_s"][index]
            or h["time_s"][:index+1] != control["time_s"][:index+1]
            or h["observations"][:index+1] != control["observations"][:index+1]
            or h["files_sha256"] != control["files_sha256"]):
        raise ArithmeticError("clock or observables differ from the constant-method control before the switch")
    return dict(model="rt0_capillary", verified_prefix_steps=index, **h)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("--switch-time", type=float, default=1.)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    result = measure(args.reference, json.loads(args.control.read_bytes()),args.switch_time)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
