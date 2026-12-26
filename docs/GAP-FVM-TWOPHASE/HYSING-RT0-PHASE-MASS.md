# A consistent RT0 mass projection for sealed two-phase Cartesian flow

The optional CPU solver `tensorfvm.rt0_pressure.project_rt0_velocity` accepts staggered face velocities, cell liquid fractions, phase densities, a time step and uniform square-cell spacing. Each cell uses the lowest-order rectangular Raviart–Thomas velocity: its horizontal component interpolates the two horizontal velocities linearly in x and its vertical component interpolates the vertical velocities in y. The mass matrix integrates the squared velocity over each PLIC phase using its area and first and second moments. Uniform body acceleration is integrated on the same basis, including support in wall cells.

On the sealed rectangular grid the curls of interior vertex streamfunctions span the divergence-free face velocities. Project the incoming momentum onto this space with the consistent mass and recover the zero-mean cell pressure by integrating the remaining face momentum jumps. With no forcing, the squared mass norm of the input equals the sum of the projected and removed squared norms. The discretization has a single normal velocity per grid face.

## Independent controls

On 5 × 7 and 9 × 8 grids put a horizontal material interface on a grid face or 0.37 cell heights above it. Use both Hysing density pairs and the reversed 1000:1 pair. Integrate the continuous hydrostatic pressure to obtain the exact cell averages. For random tentative faces, directly integrate all local basis products by two-point Gauss quadrature separately in each material and solve the mixed velocity–pressure system. Twelve comparisons give a maximum hydrostatic pressure error of 5.69×10⁻¹³ Pa with zero velocity, a maximum random-field velocity difference of 3.46×10⁻¹² m/s and a relative kinetic-energy balance residual below 4.64×10⁻¹⁶.

## Initial gravity acceleration of the circular bubble

Use the original Hysing tank, exact circular cell fractions and a 10 µs gravity impulse. The pressure solver receives only the fractions. Compare to the independently evaluated [finite-tank potential and interface sampling](HYSING-CIRCULAR-PRESSURE-TRANSMISSION.md). The table shows Case 2 RMS acceleration errors in m/s². The jump uses identically sampled reference faces.

| Cells/diameter | Core | Rim | Tangential jump |
|---:|---:|---:|---:|
| 8 | 0.422468 | 0.898332 | 0.385164 |
| 16 | 0.161337 | 0.632955 | 0.172473 |
| 32 | 0.0778543 | 0.452738 | 0.144821 |
| 64 | 0.0363728 | 0.316442 | 0.133285 |

At 64 cells per diameter the earlier [piecewise transmission fit](PLIC-PRESSURE-TRANSMISSION.md) has core RMS 0.0004661 m/s², compared with 0.03637 m/s² here. The mass identity and static-layer tests cover different properties from sharp-interface accuracy. Numerical results for both materials and all four meshes are archived.

[Layered pressure and energy](artifacts/leg_hysing/rt0_layered_pressure.json) · [Circular gravity impulse](artifacts/leg_hysing/rt0_circle_gravity.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_rt0_pressure.py
python scripts/verify_rt0_layered_pressure.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_layered_pressure.json
python scripts/verify_hysing_disk_transmission.py --rt0 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_circle_gravity.json
```
