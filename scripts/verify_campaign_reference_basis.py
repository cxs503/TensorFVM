"""Compare the archived Eo=10 campaign inputs and Hysing Case 1 reference observables."""
import argparse
import json
import hashlib
from math import sqrt
from pathlib import Path

import numpy as np

if __package__:
    from .verify_hysing_featflow import SOURCE, records
else:
    from verify_hysing_featflow import SOURCE, records


def window_readings(history, start, end, speed_scale):
    time, height, speed = history[:, 0], history[:, 3], history[:, 4]
    if not time[0] <= start < end <= time[-1]:
        raise ValueError("published trajectory must cover the complete sampling window")
    knots = np.r_[start, time[(start < time) & (time < end)], end]
    values = np.interp(knots, time, speed)
    mean = np.dot(np.diff(knots), (values[1:] + values[:-1]) / 2) / (end - start)
    secant = (np.interp(end, time, height) - np.interp(start, time, height)) / (end - start)
    return dict(mean_phase_speed_m_s=float(mean), mean_phase_speed_bubble_units=float(mean / speed_scale),
                centroid_secant_m_s=float(secant), phase_minus_centroid_mm_s=float(1000 * (mean - secant)))


def measure(reference_dir, leg):
    case = leg["case"]
    # Hysing et al., Table I, Case 1. Carry SI units through both conversions.
    diameter, gravity, density, gas_density, viscosity, tension = .5, .98, 1000., 100., 10., 24.5
    velocity_scale = sqrt(gravity * diameter)
    time_scale = diameter / velocity_scale
    end = case["end_time"] * time_scale
    start = 0.75 * end
    groups = {name: dict(**window_readings(history, start, end, velocity_scale), source_sha256=hashes)
              for name, history, _, hashes in records(reference_dir, 1)}
    anchor = sqrt(2.14 / case["eotvos"] + .505)
    relative_error = leg["terminal_velocity"] / anchor - 1
    np.testing.assert_allclose(relative_error, leg["relative_error"], rtol=0., atol=2e-15)
    return dict(reference_source=SOURCE, hysing_case=1, velocity_scale_m_s=velocity_scale,
                time_scale_s=time_scale, reference_window_s=[start, end],
                hysing=dict(eotvos=density*gravity*diameter**2/tension,
                            morton=gravity*viscosity**4*(density-gas_density)/(density**2*tension**3),
                            density_ratio=density/gas_density, viscosity_ratio=10., width_over_diameter=2.,
                            gravity_reynolds=density*velocity_scale*diameter/viscosity),
                campaign=dict(eotvos=case["eotvos"], morton=case["morton"], density_ratio=case["density_ratio"],
                              viscosity_ratio=case["viscosity_ratio"], width_over_diameter=case["domain_width"],
                              gravity_reynolds=1/leg["derived"]["mu_liquid"],
                              measured_centroid_speed_bubble_units=leg["terminal_velocity"],
                              correlation_speed_bubble_units=anchor, relative_error_to_correlation=relative_error),
                reference_groups=groups)


def replay_metrics(archived, rerun_dir):
    """Compare replayed and archived measurements at the same accepted endpoint."""
    current = rerun_dir / archived.name
    old, new = (json.loads(p.read_bytes()) for p in (archived, current))
    if old["case"] != new["case"] or old["grid"] != new["grid"]:
        raise ValueError("the replay must use the archived case and grid")
    if old["cost"]["final_time"] != new["cost"]["final_time"]:
        raise ValueError("replay time differs from the archived endpoint")
    def phase(path):
        return np.load(path.with_name(path.stem + "__final_alpha.npy"), allow_pickle=False)
    original, replay = phase(archived), phase(current)
    if original.shape != replay.shape or not np.isfinite(replay).all():
        raise ValueError("replay has an incompatible phase field")
    difference = np.abs(replay - original)
    return dict(steps=new["cost"]["steps"], final_time_bubble_units=new["cost"]["final_time"],
                centroid_speed_bubble_units=new["terminal_velocity"],
                relative_error_to_correlation=new["relative_error"],
                relative_speed_change_vs_archive=new["terminal_velocity"] / old["terminal_velocity"] - 1,
                final_phase_linf_vs_archive=float(difference.max()),
                final_phase_l1_diameter_squared=float(difference.sum() * new["grid"]["dx"] * new["grid"]["dy"]),
                max_step_volume_drift=new["conservation"]["worst_step_relative_drift"],
                final_phase_sha256_le_f64=hashlib.sha256(replay.astype("<f8", copy=False).tobytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_dir", type=Path)
    parser.add_argument("--leg", type=Path, default=Path("docs/in99-n01-two-phase-campaign/legs/bubble_l1_n16_W4.json"))
    parser.add_argument("--rerun-legs", type=Path, help="directory containing a fresh solver leg and its final phase field")
    args = parser.parse_args()
    result = measure(args.reference_dir, json.loads(args.leg.read_bytes()))
    if args.rerun_legs:
        result["solver_replay"] = replay_metrics(args.leg, args.rerun_legs)
    print(json.dumps(result, indent=2, allow_nan=False))
