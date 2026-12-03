"""Measure viscous decay before and after restricting a sealed-box vortex to parent faces."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.rt0_pressure import project_rt0_velocity


def initial_faces(n, mode):
    # The curl of the vertex streamfunction gives exact normal face averages.
    phase = np.sin(mode * np.pi * np.arange(n + 1) / n)
    phase[::n] = 0.
    psi = np.outer(phase, phase) / (mode * np.pi)
    return n * np.diff(psi, axis=0), -n * np.diff(psi, axis=1)


def restrict(u, v, parents, ratio):
    return (u[:, ::ratio].reshape(parents, ratio, parents + 1).mean(axis=1),
            v[::ratio, :].reshape(parents + 1, parents, ratio).mean(axis=2))


def amplitude(u, v, initial):
    u0, v0 = initial
    return float((np.vdot(u, u0) + np.vdot(v, v0)) / (np.vdot(u0, u0) + np.vdot(v0, v0)))


def measure(parents, ratio, mode):
    n = parents * ratio
    dt, steps, viscosity = .005, 8, .01
    initial = initial_faces(n, mode)
    u, v = initial
    parent_u, parent_v = restrict(u, v, parents, ratio)
    reference_parent = (parent_u.copy(), parent_v.copy())
    media = dict(densities=(1., 1.), dynamic_viscosities=(viscosity, viscosity), no_slip_lids=False)
    for _ in range(steps):
        full = project_rt0_velocity(u, v, dt, 1/n, np.ones((n, n)), **media)
        u, v = full.u, full.v
        coarse = project_rt0_velocity(parent_u, parent_v, dt, 1/parents, np.ones((parents, parents)),
                                      refinement=ratio, **media)
        parent_u, parent_v = coarse.u, coarse.v
    rate = 2 * viscosity * (mode * np.pi)**2
    exact = np.exp(-rate * dt * steps)
    full_amplitude = amplitude(u, v, initial)
    parent_peak = max(float(np.abs(a).max()) for a in reference_parent)
    final_peak = max(float(np.abs(a).max()) for a in (parent_u, parent_v))
    return dict(parent_cells=parents, refinement=ratio, mode=mode, dt_s=dt, steps=steps,
                kinematic_viscosity_m2_s=viscosity, exact_amplitude=exact,
                backward_euler_amplitude=(1 + dt * rate)**(-steps),
                fine_amplitude=full_amplitude, fine_absolute_error=abs(full_amplitude - exact),
                initial_parent_peak_m_s=parent_peak, final_parent_peak_m_s=final_peak,
                parent_amplitude=amplitude(parent_u, parent_v, reference_parent) if mode < parents else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    results = [measure(4, ratio, mode) for mode in (1, 4) for ratio in (2, 4, 8)]
    if args.check_against:
        compare(results, json.loads(args.check_against.read_bytes()))
    print(json.dumps(results, indent=2, allow_nan=False))
