"""Measure Case 2 SI trajectories with independent time stepping and all three skirt outlines."""
import argparse
from functools import partial
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_moving_pressure import MovingPressureTrial
from scripts.verify_hysing_pressure_link_history import run
from tensorfvm.bounded_plic_pressure import project_bounded_plic_velocity
from tensorfvm.two_phase_solver import TwoPhaseSolver


def measure(directory, cells, model):
    solver_type = TwoPhaseSolver if model == "arithmetic" else partial(
        MovingPressureTrial, projection=project_bounded_plic_velocity
    )
    history = run(directory, 2, cells, None, 3., terminal_shape=True, solver_type=solver_type)
    return dict(model=model, **history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--cells", type=int, required=True)
    parser.add_argument("--model", choices=("arithmetic", "plic_bounded"), required=True)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(args.reference, args.cells, args.model)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
