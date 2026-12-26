"""Reversing section power and both subdomain energy budgets in a periodic-y plate."""
import argparse
import json
import math

import numpy as np

from tensorfvm.cht.energy import solve_transient_conduction


def measure(n, *, double_reversal=False):
    widths = np.full(n, 1/n)
    x = (np.arange(n)+.5)/n
    section_x = 3/8
    if double_reversal:
        roots = np.array([.003, .015])
        modes = np.array([3., 5.])*np.pi
        # Enforce zero section power at each prescribed root of 1 - sum(C exp(-k²t)).
        coefficients = np.linalg.solve(np.exp(-roots[:, None]*modes**2), np.ones(2))
        amplitudes = coefficients/(modes*np.cos(modes*section_x))
        axial = amplitudes @ np.sin(modes[:, None]*x)
    else:
        axial = .15*np.sin(5*np.pi*x)
    initial = 1-x + np.cos(4*np.pi*x[:, None])*np.sin(3*np.pi*x) + axial
    steps = 2*n if double_reversal else n
    time = np.linspace(0., .025 if double_reversal else .012, steps+1)
    walls = {"west": {"type": "dirichlet", "values": 1.},
             "east": {"type": "dirichlet", "values": 0.}}
    fields, powers, heat = solve_transient_conduction(
        widths, widths, 1., 1., walls, time, initial, periodic_y=True,
        return_interior_power=True, return_face_heat=True)
    face = 3*n//8
    cut = powers["x"][:, :, face-1].sum(axis=1)
    crossings, = np.nonzero(np.diff(cut > 0))
    transported = heat["interior"]["x"][:, :, face-1].sum(axis=1)
    wall_heat = heat["wall"]
    incoming = np.column_stack((wall_heat["west"].sum(axis=1)-transported,
                                wall_heat["east"].sum(axis=1)+transported))
    change = (fields-initial)/n**2
    stored = np.column_stack((change[:, :, :face].sum(axis=(1, 2)),
                              change[:, :, face:].sum(axis=(1, 2))))
    if double_reversal:
        assert len(crossings) == 2 and cut[0] > 0 and cut[-1] > 0
        t0, t1 = time[crossings], time[crossings+1]
        p0, p1 = cut[crossings], cut[crossings+1]
        zeros = t0-p0*(t1-t0)/(p1-p0)
        before = .5*p0*(zeros-t0)
        after = .5*p1*(t1-zeros)
        i, j = crossings
        lobes = np.array([transported[:i].sum()+before[0],
                          after[0]+transported[i+1:j].sum()+before[1],
                          after[1]+transported[j+1:].sum()])
        endpoints = np.r_[0., roots, time[-1]]
        primitive = endpoints + np.expm1(-endpoints[:, None]*modes**2) @ (coefficients/modes**2)
        reference = np.diff(primitive)
        cosine = np.cos(modes*section_x)
        spatial_integrals = (amplitudes/modes)[:, None]*np.column_stack((1-cosine, 1+cosine))
        exact_storage = np.expm1(-time[:, None]*modes**2) @ spatial_integrals
        return dict(n=n, steps=steps, reversal_times_s=zeros.tolist(), analytic_reversal_times_s=roots.tolist(),
                    reversal_error_s=float(np.max(abs(zeros-roots))), signed_lobe_heat_J=lobes.tolist(),
                    analytic_signed_lobe_heat_J=reference.tolist(), directional_error_J=float(max(abs(lobes-reference))),
                    split_step_residual_J=float(max(abs(before+after-transported[crossings]))),
                    storage_history_error_J=float(np.max(abs(stored-exact_storage))),
                    balance_J=float(np.max(abs(stored[1:]-incoming.cumsum(axis=0)))))

    assert len(crossings) == 1 and cut[0] < 0 < cut[-1]
    i = crossings.item()
    reversal = time[i]-cut[i]*np.diff(time)[i]/(cut[i+1]-cut[i])
    # Use the solver's integrated face heats, splitting the one crossing
    # interval into its two triangles under the Crank-Nicolson power trace.
    leftward = -transported[:i].sum()-.5*cut[i]*(reversal-time[i])
    rightward = transported[i+1:].sum()+.5*cut[i+1]*(time[i+1]-reversal)
    # The transverse mode vanishes under width integration. The section
    # power is 1-A exp(-rate*t) and the remaining temperature mode is axial.
    rate = 25*np.pi**2
    cosine = math.cos(5*np.pi*face/n)
    amplitude = .15*5*np.pi*cosine
    root = math.log(amplitude)/rate
    def primitive(t):
        return t+amplitude*math.expm1(-rate*t)/rate
    reference = [-primitive(root), primitive(time[-1])-primitive(root)]
    exact_storage = (.15/(5*np.pi)*np.expm1(-rate*time[:, None])
                     * np.array([1-cosine, 1+cosine]))
    return dict(n=n, steps=n, reversal_s=reversal, analytic_reversal_s=root,
                reversal_error_s=abs(reversal-root), left_right_heat_J=[leftward, rightward],
                analytic_left_right_heat_J=reference,
                directional_error_J=float(np.max(np.abs(np.subtract([leftward, rightward], reference)))),
                storage_history_error_J=float(np.max(np.abs(stored-exact_storage))),
                balance_J=float(np.max(np.abs(stored[1:]-incoming.cumsum(axis=0)))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--double-reversal", action="store_true", help="verify three signed heat intervals")
    args = parser.parse_args()
    runs = [measure(n, double_reversal=args.double_reversal) for n in (16, 32, 64)]
    print(json.dumps(runs, indent=2, allow_nan=False))
    for key in ("reversal_error_s", "directional_error_J", "storage_history_error_J"):
        assert all(b[key] < a[key]/3.5 for a, b in zip(runs, runs[1:]))
    assert max(row["balance_J"] for row in runs) < 1e-12
    if args.double_reversal:
        assert max(row["split_step_residual_J"] for row in runs) < 1e-12
