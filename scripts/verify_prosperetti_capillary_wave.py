"""Reproduce Basilisk's equal-density capillary-wave amplitude benchmark."""
import argparse
import csv
import json
import math
from pathlib import Path

import torch

from tensorfvm.vof_free_surface_verification import CapillaryWaveConfig, _standing_wave_initial_state


REFERENCE = Path(__file__).resolve().parents[1]/"docs/GAP-FVM-TWOPHASE/artifacts/prosperetti_capwave_reference.csv"
OBSERVATION_INTERVAL = .00304290519077
OMEGA_0 = 11.1366559937


def compare(n, scheme="plic_fct"):
    c = CapillaryWaveConfig(nx=n, ny=n, L=2., H=2., h=1., wavelength=1., amplitude=.01, g=0.,
                            sigma=1., rho_liquid=1., rho_gas=1., mu_liquid=.0182571749236,
                            mu_gas=.0182571749236, sealed_lid=True, free_slip_lids=True,
                            momentum_transport=scheme, pressure_preconditioner="amg",
                            vof_scheme="plic", curvature="graph_height", right_angle_sidewalls=True)
    s, _ = _standing_wave_initial_state(c, c.g, c.sigma, c.curvature, True, c.vof_scheme)
    with REFERENCE.open() as stream:
        reference = list(csv.DictReader(stream))
    # The published nondimensional time column is rounded. Use the event
    # cadence from capwave.c and report its discrepancy against that column.
    time_difference = max(abs(i*OBSERVATION_INTERVAL*OMEGA_0-float(row["omega0_t"]))
                          for i, row in enumerate(reference))
    errors, history = [], []
    steps = 0
    for i, row in enumerate(reference):
        end = i*OBSERVATION_INTERVAL
        while s.time < end:
            s.step(min(end-s.time, s.stable_time_step(cfl=c.cfl)))
            steps += 1
        # Basilisk records the maximum reconstructed interface elevation.
        # TensorFVM observes the maximum column-averaged elevation above mid-depth.
        height = s.alpha.sum(dim=0)*s.dy - c.h
        measured, exact = float(height.max()), float(row["amplitude"])
        errors.append((measured-exact)/c.amplitude)
        history.append((end, measured, exact))
    return dict(n=n, cells_per_wavelength=n//2, scheme=scheme, steps=steps, sample_count=len(errors),
                max_reference_time_difference=time_difference, normalized_rms=math.sqrt(sum(x*x for x in errors)/len(errors)),
                max_normalized_error=max(map(abs, errors)), initial_column_amplitude=history[0][1],
                absolute_mean_height_error=float(torch.abs(height.mean())),
                history_time_measured_reference=history)


def plot_comparison(runs, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 5.4), layout="constrained")
    history = runs[0]["history_time_measured_reference"]
    axes[0].plot([t*OMEGA_0 for t, _, _ in history], [a/.01 for _, _, a in history],
                 color="black", linewidth=1.5, label="Prosperetti reference")
    for run in runs:
        time, measured, reference = zip(*run["history_time_measured_reference"])
        tau = [t*OMEGA_0 for t in time]
        label = f"{run['cells_per_wavelength']} cells per wavelength"
        axes[0].plot(tau, [a/.01 for a in measured], linewidth=1., linestyle="--", label=label)
        axes[1].plot(tau, [(a-b)/.01 for a,b in zip(measured, reference)], linewidth=1., label=label)
    axes[0].set_ylabel("Amplitude / initial amplitude")
    axes[1].set_ylabel("Error / initial amplitude")
    axes[1].set_xlabel("Dimensionless time, ω₀t")
    axes[0].legend(frameon=False)
    axes[1].axhline(0., color="black", linewidth=.5)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", type=int, default=(16, 32, 64))
    parser.add_argument("--momentum", choices=("plic_fct", "plic_mass"), default="plic_fct")
    parser.add_argument("--plot", type=Path, help="save the amplitude and error histories")
    args = parser.parse_args()
    runs = [compare(n, args.momentum) for n in args.cells]
    if args.plot:
        plot_comparison(runs, args.plot)
    print(json.dumps(runs, indent=2, allow_nan=False))
