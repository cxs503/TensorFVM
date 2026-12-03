"""Replay a moving Case 2 pressure spike and compare with a streamfunction projection."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_moving_pressure import MovingPressureTrial
from tensorfvm.bounded_plic_pressure import project_bounded_plic_velocity
from tensorfvm.plic_pressure import project_plic_velocity
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


class CaptureStep(MovingPressureTrial):
    captured = None

    def _projection_pressure(self, u, v, dt):
        pressure = super()._projection_pressure(u, v, dt)
        a, b = self._trial_velocity
        before = max(u.abs().max().item(), v.abs().max().item())
        after = max(a.abs().max().item(), b.abs().max().item())
        if after > max(2., 4. * before):
            self.captured = dict(time_s=self.time, dt_s=dt, spacing_m=self.dx,
                                 alpha=self.alpha.tolist(), u_m_s=u.tolist(), v_m_s=v.tolist())
        return pressure


def reconstruct():
    solver = make_hysing_solver(
        2, 8, "plic", solver_type=CaptureStep, exact_disc=True, material_momentum=True,
        conservative_stress=True, harmonic_vertex=True, curvature="height_parabola",
    )
    while solver.captured is None and solver.time < 3:
        solver.step(min(solver.stable_time_step(), 3. - solver.time))
    if solver.captured is None:
        raise RuntimeError("no qualifying step before 3 s")
    return solver.captured


def streamfunction_reference(u, v, mass_x, mass_y, h):
    """Fit the tentative velocity in the mass norm to curls of interior vertex hats."""
    ny, nx = u.shape[0], v.shape[1]
    j, i = np.indices((ny - 1, nx - 1))
    hat = np.arange(i.size)
    offset = mass_x.size
    # Each interior vertex contributes to four free faces. The streamfunction
    # is constant (zero) around the wall, so these curls have zero normal flow.
    bottom_u = j * (nx - 1) + i
    top_u = bottom_u + nx - 1
    left_v = offset + j * nx + i
    right_v = left_v + 1
    row = np.concatenate([index.ravel() for index in (bottom_u, top_u, left_v, right_v)])
    curl = coo_matrix((np.repeat([1., -1., -1., 1.], i.size) / h,
                       (row, np.tile(hat, 4))), shape=(mass_x.size + mass_y.size, i.size)).tocsr()
    mass = np.r_[mass_x.ravel(), mass_y.ravel()]
    w = np.r_[u[:, 1:-1].ravel(), v[1:-1].ravel()]
    coefficients = spsolve((curl.T @ diags(mass) @ curl).tocsc(), curl.T @ (mass * w))
    values = curl @ coefficients
    a, b = np.zeros_like(u), np.zeros_like(v)
    a[:, 1:-1] = values[:offset].reshape(mass_x.shape)
    b[1:-1] = values[offset:].reshape(mass_y.shape)
    return a, b


def measure(snapshot):
    u, v, alpha = (np.asarray(snapshot[k]) for k in ("u_m_s", "v_m_s", "alpha"))
    dt, h = snapshot["dt_s"], snapshot["spacing_m"]
    density = 1. + 999. * alpha
    mx = (density[:, 1:] + density[:, :-1]) / 2.
    my = (density[1:] + density[:-1]) / 2.

    def energy(a, b):
        return 0.5 * h**2 * (np.sum(mx * a[:, 1:-1]**2) + np.sum(my * b[1:-1]**2))

    initial = energy(u, v)

    def stats(a, b):
        return dict(max_speed_m_s=float(max(abs(a).max(), abs(b).max())),
                    energy_J_per_m=float(energy(a, b)), energy_ratio=float(energy(a, b) / initial),
                    max_divergence_per_s=float(np.max(abs(np.diff(a, axis=1) + np.diff(b, axis=0))) / h))

    base_u, base_v = streamfunction_reference(u, v, mx, my, h)
    rows = []
    for order in (1, 2):
        trial = project_plic_velocity(u, v, dt, h, alpha, (1., 1000.), order=order)
        result = project_bounded_plic_velocity(u, v, dt, h, alpha, (1., 1000.), order=order)
        # Independent one-dimensional bisection on the streamfunction reference.
        low, high = 0., 1.
        for _ in range(60):
            mid = (low + high) / 2.
            if energy(base_u + mid * (trial.u - base_u), base_v + mid * (trial.v - base_v)) <= initial:
                low = mid
            else:
                high = mid
        ref_u = base_u + low * (trial.u - base_u)
        ref_v = base_v + low * (trial.v - base_v)
        rows.append(dict(order=order, unbounded=stats(trial.u, trial.v), bounded=stats(result.u, result.v),
                         weight=result.interface_weight, reference_weight=low,
                         max_velocity_error_m_s=float(max(abs(ref_u-result.u).max(), abs(ref_v-result.v).max()))))
    return dict(time_s=snapshot["time_s"], dt_s=dt, tentative=stats(u, v),
                orthogonal_reference=stats(base_u, base_v), fits=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--reconstruct", action="store_true", help="rerun from rest and check the stored input faces")
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    state = json.loads(args.snapshot.read_text())
    if args.reconstruct:
        compare(reconstruct(), state)
    result = measure(state)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
