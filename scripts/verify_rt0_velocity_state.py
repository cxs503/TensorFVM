"""Compare carried RT0 child velocities to analytic decay and full-grid time integration."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_rt0_refined_vortex_retention import amplitude, initial_faces, restrict
from tensorfvm.rt0_pressure import project_rt0_velocity
from tensorfvm.rt0_velocity_state import RefinedVelocityState


def measure(mode, ratio, layered):
    parents, dt, steps, viscosity = 4, .005, 8, .01
    n = parents * ratio
    initial = initial_faces(n, mode)
    u, v = initial
    parent_u, parent_v = restrict(u, v, parents, ratio)
    state = RefinedVelocityState(u, v)
    alpha = np.ones((parents, parents))
    rho, mu = (1., 1.), (viscosity, viscosity)
    if layered:
        alpha[:parents//2] = 0.
        rho, mu = (1., 1000.), (.1, 10.)
    fine_alpha = np.repeat(np.repeat(alpha, ratio, axis=0), ratio, axis=1)
    options = dict(densities=rho, dynamic_viscosities=mu, no_slip_lids=False)
    velocity_error = pressure_error = mean_error = 0.
    for _ in range(steps):
        expected = project_rt0_velocity(u, v, dt, 1/n, fine_alpha, **options)
        result = project_rt0_velocity(parent_u, parent_v, dt, 1/parents, alpha, refinement=ratio,
                                      previous_velocity=state, retain_refined_velocity=True, **options)
        state = result.refined_velocity
        u, v = expected.u, expected.v
        parent_u, parent_v = result.u, result.v
        velocity_error = max(velocity_error, np.abs(u-state.u).max(), np.abs(v-state.v).max())
        target_u, target_v = restrict(u, v, parents, ratio)
        mean_error = max(mean_error, np.abs(parent_u-target_u).max(), np.abs(parent_v-target_v).max())
        target_pressure = expected.pressure.reshape(parents, ratio, parents, ratio).mean(axis=(1, 3))
        pressure_error = max(pressure_error, np.abs(result.pressure-target_pressure).max())
    return dict(mode=mode, refinement=ratio, layered=layered, dt_s=dt, steps=steps,
                fine_velocity_peak_difference_m_s=float(velocity_error),
                parent_velocity_peak_difference_m_s=float(mean_error), pressure_peak_difference_pa=float(pressure_error),
                retained_amplitude=amplitude(state.u, state.v, initial),
                exact_amplitude=None if layered else float(np.exp(-2*viscosity*(mode*np.pi)**2*steps*dt)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    rows = [measure(mode, ratio, layered) for layered in (False, True)
            for mode in (1, 4) for ratio in (2, 4, 8)]
    if args.check_against:
        compare(rows, json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows, indent=2, allow_nan=False))
