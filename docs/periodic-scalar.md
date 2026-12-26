# Periodic scalar finite volumes

The experimental CPU driver in `tensorfvm.periodic_scalar` accepts a
unit-section channel and N scalar cell averages. It does not change the
built-in flux registry. Supply an object implementing the existing
`FluxFunction` protocol, with its own family name and a bound
`flux(state)` returning N right-face values. The final face connects
cell N−1 to cell 0. Positive flux leaves the owner. The state rate is
incoming minus outgoing, divided by cell volume.

```python
import numpy as np
from tensorfvm.periodic_scalar import solve_periodic
from tensorfvm.verification.scalar_transient_diffusion import build_1d_channel

class PositiveUnitAdvection:
    family = "unit-upwind"

    def flux(self, state):
        return state

mesh = build_1d_channel(64)
u0 = np.sinc(mesh["dx"]) * np.sin(2 * np.pi * mesh["x_centers"])
history, diagnostics = solve_periodic(
    mesh, u0, [0., 0.125, 0.25], max_dt=0.5 * mesh["dx"],
    flux=PositiveUnitAdvection(), bounds=(-1., 1.))
```

The input times start at the time of the supplied state. The caller sets
a stable time step for both SSPRK2 stages, accounting for the smallest
cell. Geometry may be nonuniform. If given, N+1 face positions must agree
with volumes and the areas must be one. Only periodic unit-section channels
are supported. No boundary mask is applied at the seam.

A limiter may replace shared fluxes before acceptance. It cannot commit a
new cell state. Stage checks raise on invalid results, bound violations or
step exhaustion. A separate observer sees the accepted fluxes and their
net rates. Mass drift is the largest absolute deviation of the volume
integral over both stages.

From a checkout with NumPy and SciPy, run
`python -m unittest discover -s tests -p 'test_periodic_scalar.py' -v`.
The tests load the actual modules directly and avoid the full PyTorch
package bootstrap. They check linear advection across the seam, analytic
heat decay on three meshes, conservation on unequal volumes, limiting
and failure handling. They make no statement about other equations or
production readiness.
