"""Verify off-step physical observations against hydrostatics and independent accepted snapshots."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales, compare_hysing_trajectory, make_hysing_solver


def hydrostatic(cells, scales, mass):
    solver = make_hysing_solver(2, cells, "plic", unit_scales=scales, exact_disc=True,
                                surface_tension=False, mass_momentum=mass)
    # Two flat layers in a sealed box with zero interface curvature. Gravity
    # is balanced by the piecewise hydrostatic pressure gradient.
    alpha = torch.ones_like(solver.alpha)
    alpha[:alpha.shape[0]//2] = 0.
    solver.set_alpha(alpha)
    clock = scales.length_m / scales.velocity_m_s
    end = solver.stable_time_step() * clock
    curves = {"hydrostatic": {"rise_velocity_m_s": [(f*end, 0.) for f in (.25, .5, .75, 1.)]}}
    rows = compare_hysing_trajectory(solver, curves, end)
    return dict(cells=cells, mass_momentum=mass, units=vars(scales), samples=rows,
                max_sample_error_m_s=max(abs(x) for r in rows for x in r["signed_errors"].values()),
                max_final_face_speed_m_s=float(solver.v.abs().max())*scales.velocity_m_s)


def rising(reference, cells, scales):
    case, end = 2, .1
    curves = reference["cases"][str(case)]
    def make():
        return make_hysing_solver(case, cells, "plic", exact_disc=True, unit_scales=scales)
    solver = make()
    rows = compare_hysing_trajectory(solver, curves, end)
    replay = make()
    times, speeds, heights = [], [], []
    while True:
        gas = (1. - replay.alpha).numpy()
        velocity = replay.v.numpy() * scales.velocity_m_s
        y = (np.arange(gas.shape[0]) + .5) * replay.dy * scales.length_m
        speeds.append(float(np.sum(gas * (velocity[1:] + velocity[:-1]) * .5) / gas.sum()))
        heights.append(float(np.sum(gas * y[:, None]) / gas.sum()))
        times.append(replay.time * (scales.length_m/scales.velocity_m_s))
        if replay.time >= solver.time:
            break
        replay.step(replay.stable_time_step())
    peaks = {}
    for row in rows:
        obs = row["observable"]
        series = {"rise_velocity_m_s": speeds, "centroid_y_m": heights}[obs]
        expected = float(np.interp(row["time_s"], times, series))
        value = row["reference"] + row["signed_errors"]["cell_centre"]
        group = peaks.setdefault(row["group"], {})
        metric = group.setdefault(obs, dict(samples=0, max_replay_difference=0., max_physical_error=0.))
        metric["samples"] += 1
        metric["max_replay_difference"] = max(metric["max_replay_difference"], abs(expected-value))
        metric["max_physical_error"] = max(metric["max_physical_error"], abs(value-row["reference"]))
    return dict(case=case, cells=cells, units=vars(scales), end_s=end, source=reference["source"], groups=peaks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    raw = args.reference.read_bytes()
    units = [HysingUnitScales(1., 1., 1.), HysingUnitScales(.5, .7, 999.)]
    result = dict(reference_sha256=hashlib.sha256(raw).hexdigest(),
                  hydrostatic=[hydrostatic(n, s, mass) for n in (8, 16) for s in units for mass in (False, True)],
                  rising=[rising(json.loads(raw), n, s) for n in (8, 16) for s in units])
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
