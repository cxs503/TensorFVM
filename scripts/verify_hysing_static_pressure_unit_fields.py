"""Check spatial pressure covariance on stationary Case 2 circles in two unit systems."""
import argparse
import json
from pathlib import Path


from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_weighted_static_circle import trajectory
from scripts.verify_rt0_independent_clocks import phase_pressure_residuals, pressure_difference_metrics


def measure(control):
    rows = []
    for row in control["runs"]:
        cells, offset = row["cells"], row["offset_cells"]
        snapshots = {}
        samples = []

        def capture(step, pressure, alpha):
            snapshots[step] = (pressure.clone(), alpha.clone())

        def compare_fields(step, pressure, alpha):
            native_p, native_alpha = snapshots.pop(step)
            error = native_p - pressure
            dx = .5/cells
            samples.append(dict(step=step, raw_max_Pa=error.abs().max().item(),
                                phase_difference=(native_alpha-alpha).abs().max().item(),
                                pressure=pressure_difference_metrics(error, dx),
                                regions=phase_pressure_residuals(error, native_alpha, alpha, dx, dx)))

        for units, observer, key in (((1.,1.,1.),capture,"si_jump_Pa"),
                                     ((.5,.7,1000.),compare_fields,"converted_jump_Pa")):
            run = trajectory(2,cells,units,offset,"height_circular_length_extension",
                             observe_pressure=observer)
            for sample, ref in zip(run["samples"], row["samples"], strict=True):
                if sample["time_s"] != ref["time_s"] or abs(sample["jump_Pa"]-ref[key]) > 1e-10:
                    raise ArithmeticError("stationary trajectory did not recover the independent jump control")
        if snapshots or [s["step"] for s in samples] != [1,8,40]:
            raise ArithmeticError("missing matched pressure fields")
        rows.append(dict(cells=cells,offset_cells=offset,samples=samples))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(json.loads(args.control.read_bytes()))
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
