"""Reversing section power and both subdomain energy budgets in a periodic-y plate."""
import json
import math

import numpy as np

from tensorfvm.cht.energy import solve_transient_conduction


def measure(n):
    widths = np.full(n, 1/n)
    x = (np.arange(n)+.5)/n
    initial = (1-x + np.cos(4*np.pi*x[:, None])*np.sin(3*np.pi*x)
               + .15*np.sin(5*np.pi*x))
    time = np.linspace(0., .012, n+1)
    walls = {"west": {"type": "dirichlet", "values": 1.},
             "east": {"type": "dirichlet", "values": 0.}}
    fields, powers, heat = solve_transient_conduction(
        widths, widths, 1., 1., walls, time, initial, periodic_y=True,
        return_interior_power=True, return_face_heat=True)
    face = 3*n//8
    cut = powers["x"][:, :, face-1].sum(axis=1)
    crossings, = np.nonzero(np.diff(cut > 0))
    assert len(crossings) == 1 and cut[0] < 0 < cut[-1]
    i = crossings.item()
    reversal = time[i]-cut[i]*np.diff(time)[i]/(cut[i+1]-cut[i])
    # Use the solver's integrated face heats, splitting the one crossing
    # interval into its two triangles under the Crank-Nicolson power trace.
    transported = heat["interior"]["x"][:, :, face-1].sum(axis=1)
    leftward = -transported[:i].sum()-.5*cut[i]*(reversal-time[i])
    rightward = transported[i+1:].sum()+.5*cut[i+1]*(time[i+1]-reversal)
    wall_heat = heat["wall"]
    incoming = np.column_stack((wall_heat["west"].sum(axis=1)-transported,
                                wall_heat["east"].sum(axis=1)+transported))
    change = (fields-initial)/n**2
    stored = np.column_stack((change[:, :, :face].sum(axis=(1, 2)),
                              change[:, :, face:].sum(axis=(1, 2))))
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
    runs = [measure(n) for n in (16, 32, 64)]
    print(json.dumps(runs, indent=2, allow_nan=False))
    for key in ("reversal_error_s", "directional_error_J", "storage_history_error_J"):
        assert all(b[key] < a[key]/3.5 for a, b in zip(runs, runs[1:]))
    assert max(row["balance_J"] for row in runs) < 1e-12
