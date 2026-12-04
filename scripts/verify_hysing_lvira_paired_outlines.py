"""Measure skirt movement and error separately for two time steps and two PLIC observations."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records
from scripts.verify_hysing_geometric_overlap import common_with_reference, overlap_metrics
from scripts.verify_hysing_reference_grid import cell_fractions
from tensorfvm.vof_plic import common_gas_fraction


def measure(reference, directory):
    results = []
    for n in (24, 32):
        h = .5/n
        histories = [json.loads((directory / f"case2_{mode}_history_{n}.json").read_bytes())
                     for mode in ("resolved_lvira", "lvira_late_half")]
        for history in histories:
            if (history["case"], history["cpd"], history["time_s"][-1], history["transport_reconstruction"]) != (2,n,3.,"lvira"):
                raise ValueError("expected a three-second LVIRA Case 2 trajectory")
        fields = [torch.tensor(history["terminal_liquid_fraction"], dtype=torch.float64) for history in histories]
        for observation in ("youngs", "lvira"):
            shared = common_gas_fraction(*fields, reconstruction=observation)
            pair = overlap_metrics(1-fields[0], 1-fields[1], shared, h, h)["skirt"]
            movement = pair["symmetric_difference_m2"]
            groups = {}
            for name, _, contours, hashes in records(reference, 2):
                target = cell_fractions(contours, 2*n, 4*n, h, h)
                errors = []
                for field, history in zip(fields, histories):
                    common = common_with_reference(field, h, h, contours, observation)
                    error = overlap_metrics(1-field, target, common, h, h)["skirt"]["symmetric_difference_m2"]
                    if observation == "youngs" and not math.isclose(
                            error, history["terminal_shape"][name]["skirt"]["symmetric_difference_m2"], abs_tol=1e-13, rel_tol=0.):
                        raise ArithmeticError("common observation differs from the archived reference score")
                    errors.append(error)
                if abs(errors[1]-errors[0]) > movement+1e-12:
                    raise ArithmeticError("symmetric-difference areas violate the reverse triangle inequality")
                groups[name] = dict(reference_hashes=hashes, original_cm2=1e4*errors[0], refined_cm2=1e4*errors[1])
            results.append(dict(cells=n, observation=observation, moved_skirt_cm2=1e4*movement,
                                groups=groups, mean_change_cm2=sum(g["refined_cm2"]-g["original_cm2"] for g in groups.values())/len(groups)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    rows = measure(args.reference, args.directory)
    if args.check_against:
        compare(rows, json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows, indent=2, allow_nan=False))
