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

## Two-dimensional extension

The opt-in `tensorfvm.periodic_scalar2d.solve_periodic_2d` uses the same
time and observer convention for the unsplit two-dimensional divergence.
Set positive scalar dx and dy. On a uniform (ny, nx) rectangular mesh pass
a family with `flux(state)` returning two arrays of the same shape. The
first stores right-face flux densities along axis 1, the second upper-face
densities along axis 0. Each periodic seam occurs once. Set max_dt using
both directions. The optional audit receives (fx, fy, rate) at every
accepted stage. A bound violation rejects the solve. This version has no
built-in limiter and assumes a periodic domain without solid cells.

Run `python -m unittest discover -s tests -p 'test_periodic_scalar*.py' -v`.
On 24×16, 48×32 and 96×64 cells the oblique donor-cell test produced
orders 0.956 and 0.982. Anisotropic centered diffusion gave 1.996 and
1.999. The tests use analytic cell averages and check both stage balances.
