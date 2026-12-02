"""Measure envelope-fit bias on an exact decaying cosine at recorded sample times."""
import argparse
import json
import math
from pathlib import Path

from tensorfvm.vof_free_surface_verification import _capillary_mode_rates


def sampling_control(run):
    omega = run["measured_omega_rad_s"]
    if omega is None or omega <= 0:
        raise ValueError("a measured positive frequency is required")
    gamma = run["analytic_damping_per_s"]
    times = [t for t, _ in run["signed_mode_samples_s_m"]]
    # A released damped oscillator starts with zero velocity. Its amplitude
    # extrema occur at n*pi/omega and lie exactly on exp(-gamma*t).
    shift = math.atan(gamma/omega)
    crossings = []
    t = (math.pi/2 + shift)/omega
    while t <= times[-1]:
        crossings.append(t)
        t += math.pi/omega
    mode = [(t, math.exp(-gamma*t)*(math.cos(omega*t) + gamma/omega*math.sin(omega*t))) for t in times]
    _, fitted, peaks = _capillary_mode_rates(mode, crossings, 0.)
    return dict(analytic_decay_per_s=gamma, sampled_exact_decay_per_s=fitted,
                measured_fluid_decay_per_s=run["measured_damping_per_s"], sampled_peaks=len(peaks),
                sampling_bias_per_s=None if fitted is None else fitted-gamma)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    args = parser.parse_args()
    data = json.loads(args.history.read_text())
    rows = [dict(config=r["config"], **sampling_control(r)) for r in data["histories"]]
    print(json.dumps(rows, indent=2, allow_nan=False))
