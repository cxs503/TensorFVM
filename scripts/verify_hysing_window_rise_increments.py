"""Replay accepted Hysing steps and resolve the mean rise-speed bias in physical windows."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import SOURCE, records
from scripts.verify_hysing_moving_pressure import trial_solver
from scripts.verify_rt0_independent_clocks import rise_speed_budget
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver
from tensorfvm.twophase_gap.hysing_rt0 import CapillaryWorkTrial


def window_change(times, values, start, end):
    """Return start value, endpoint gain and mean gain for a piecewise-linear curve."""
    if not times[0] <= start < end <= times[-1]:
        raise ValueError("window must be covered by the trajectory")
    knots = np.r_[start, times[(start < times) & (times < end)], end]
    signal = np.interp(knots, times, values)
    gain = signal - signal[0]
    average = np.dot(np.diff(knots), (gain[1:] + gain[:-1])/2) / (end-start)
    return float(signal[0]), float(gain[-1]), float(average)


class RecordedCapillaryTrial(CapillaryWorkTrial):
    """Keep the vertical face field passed to the accepted RT0 projection."""
    def _projection_pressure(self, u_star, v_star, dt):
        self.predictor_v = v_star.clone()
        return super()._projection_pressure(u_star, v_star, dt)


def face_increment(before, after, mean_cell_weight):
    change = after-before
    return (.5*(change[:-1]+change[1:])*mean_cell_weight).sum().item()


def verify(reference_dir, history_path, *, split_projection=False):
    raw = history_path.read_bytes()
    h = json.loads(raw)
    if (h["case"], h["model"], h["curvature"], h["pressure_link_width"]) != (
            2, "rt0_capillary", "height_circular_resolved_extension", None):
        raise ValueError("expected the full-tank resolved-curvature Case 2 RT0 history")
    factory = RecordedCapillaryTrial if split_projection else trial_solver(h["model"])
    solver = make_hysing_solver(2, h["cpd"], "plic", solver_type=factory,
                                exact_disc=True, material_momentum=True, conservative_stress=True,
                                harmonic_vertex=True, curvature=h["curvature"])
    times = np.asarray(h["time_s"])
    speed = np.array([r["rise_velocity_m_s"] for r in h["observations"]])
    if len(speed) != len(times) or times[0] != 0 or times[-1] != 3 or np.any(np.diff(times) <= 0):
        raise ValueError("expected a complete three-second accepted-step trajectory")
    increments = []
    for step, expected_time in enumerate(times[1:], 1):
        previous_alpha, previous_v = solver.alpha.clone(), solver.v.clone()
        solver.step(min(solver.stable_time_step(), 3. - solver.time))
        budget = rise_speed_budget(previous_alpha, previous_v, solver.alpha, solver.v)
        if (solver.time != expected_time or abs(budget["si_m_s"]-speed[step-1]) > 5e-14
                or abs(budget["converted_m_s"]-speed[step]) > 5e-14):
            raise ArithmeticError(f"accepted time or speed failed to reproduce at step {step}")
        step_parts = [budget["velocity_field_m_s"],budget["gas_weights_m_s"]]
        if split_projection:
            old_gas,new_gas = 1-previous_alpha,1-solver.alpha
            weight = .5*(old_gas/old_gas.sum()+new_gas/new_gas.sum())
            predicted = face_increment(previous_v,solver.predictor_v,weight)
            projected = face_increment(solver.predictor_v,solver.v,weight)
            if abs(predicted+projected-step_parts[0]) > 1e-13:
                raise ArithmeticError("predictor and projection do not recover the accepted field increment")
            step_parts.extend((predicted,projected))
        increments.append(step_parts)
    cumulative = np.vstack((np.zeros(len(increments[0])), np.cumsum(increments, axis=0)))
    refs = {}
    for group, table, _, hashes in records(reference_dir, 2):
        if hashes != h["files_sha256"][group]:
            raise ValueError("reference tables differ from the archived originals")
        refs[group] = table[:, 0], table[:, 4]
    windows = []
    edges = np.arange(1.5, 3.01, .25)
    for start, end in [*zip(edges, edges[1:]), (1.5, 2.25), (2.25, 3.)]:
        initial, total, mean_gain = window_change(times, speed, start, end)
        _, field, mean_field = window_change(times, cumulative[:, 0], start, end)
        _, weights, mean_weights = window_change(times, cumulative[:, 1], start, end)
        split = {}
        if split_projection:
            for col,name in ((2,"predictor"),(3,"projection")):
                _,delta,avg = window_change(times,cumulative[:,col],start,end)
                split[name] = dict(net_m_s=delta,mean_gain_m_s=avg)
            if abs(sum(r["mean_gain_m_s"] for r in split.values())-mean_field)>1e-12:
                raise ArithmeticError("window-mean operator increments do not recover field gain")
        groups = {}
        for name, (rt, rv) in refs.items():
            first, gain, average = window_change(rt, rv, start, end)
            entry = initial-first
            bias = (initial + mean_gain) - (first + average)
            residual = bias - (entry + mean_field + mean_weights - average)
            if abs(residual) > 1e-12 or abs(total-field-weights) > 1e-12:
                raise ArithmeticError("mean or endpoint speed budget did not close")
            groups[name] = dict(entry_error_m_s=entry, reference_gain_m_s=gain,
                                reference_mean_gain_m_s=average, mean_bias_m_s=bias,
                                mean_closure_m_s=residual)
        windows.append(dict(interval_s=[start, end], speed_gain_m_s=total, field_gain_m_s=field,
                            gas_weight_gain_m_s=weights, mean_field_gain_m_s=mean_field,
                            mean_gas_weight_gain_m_s=mean_weights, references=groups,
                            **({"velocity_operators":split} if split_projection else {})))
    return dict(case=2, cells_per_diameter=h["cpd"], source=SOURCE, files_sha256=h["files_sha256"],
                archive=history_path.name, archive_sha256=hashlib.sha256(raw).hexdigest(),
                verified_accepted_steps=len(increments), windows=windows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_dir", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("--split-projection",action="store_true",help="record predictor and RT0 correction increments")
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = verify(args.reference_dir, args.history, split_projection=args.split_projection)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
