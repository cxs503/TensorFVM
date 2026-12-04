"""Resolve the signed terminal height error into start, speed and kinematic residual."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records


def height_budget(times, heights, speeds, start, stop):
    times = np.asarray(times)
    if not times[0] <= start < stop <= times[-1] or not np.all(np.diff(times) > 0):
        raise ValueError("invalid clock or comparison interval")
    knots = np.r_[start, times[(start < times) & (times < stop)], stop]
    speed = np.interp(knots, times, speeds)
    integral = np.sum(np.diff(knots) * (speed[:-1] + speed[1:]) / 2)
    initial, terminal = np.interp([start, stop], times, heights)
    return np.array([initial, integral, terminal - initial - integral, terminal])


def measure(directory, archive):
    references = list(records(directory, 1))
    rows = []
    for cells in (8, 16):
        for suffix, quadrature in (("", "centre"), ("_subcell", "polygon")):
            name = f"case1_height_circular_resolved_extension_elvira{suffix}_history_{cells}.json"
            h = json.loads((archive / name).read_bytes())
            start, stop = h["comparison_start_s"], h["time_s"][-1]
            if (h["case"], h["cpd"], start, stop) != (1, cells, .01, 3.):
                raise ValueError(f"unexpected record {name}")
            obs = h["observations"]
            numerical = height_budget(h["time_s"], [o["centroid_y_m"] for o in obs],
                                      [o["rise_velocity_m_s"] for o in obs], start, stop)
            for group, table, _, hashes in references:
                if hashes != h["files_sha256"][group]:
                    raise ValueError(f"external reference changed for {group}")
                reference = height_budget(table[:, 0], table[:, 3], table[:, 4], start, stop)
                initial, integrated, residual, endpoint = 1000 * (numerical - reference)
                archived = 1000 * h["errors"][group]["centroid_y_m"]["terminal_signed"]
                if not (math.isclose(initial + integrated + residual, endpoint, abs_tol=1e-9)
                        and math.isclose(endpoint, archived, abs_tol=1e-9)):
                    raise ValueError("terminal error budget disagrees with archived endpoint")
                rows.append(dict(cells=cells, quadrature=quadrature, group=group,
                                 initial_mm=initial, integrated_velocity_mm=integrated,
                                 residual_difference_mm=residual, terminal_mm=endpoint))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(args.reference, args.archive)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
