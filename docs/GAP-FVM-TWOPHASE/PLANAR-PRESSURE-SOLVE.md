# Conservative pressure solve through an oblique planar density interface

The CPU function `tensorfvm.planar_pressure.solve_planar_pressure` accepts cell-centre pressures on the outer grid ring, cell-averaged interior source, uniform spacing, a point on the interface, its normal from phase 0 to phase 1, and both densities. It solves −div(grad(p)/ρ) = source. The result contains the two-dimensional pressure and a shared normal acceleration on every interior x and y face. Use the benchmark extra for NumPy and SciPy. The API treats a prescribed straight interface; the Hysing time integrator has moving curvature and a different boundary value problem.

Uncut faces use centred differences. For a cut face, reconstruct continuous pressure and normal acceleration from an affine three-by-three or quadratic five-by-five pressure patch. Keep the ordinary two-point flux on the fit residual. The quadratic fit permits separate normal curvatures in the two phases; it weights pressure residuals by inverse density because the response of the light fluid is more sensitive. If the local samples cannot resolve the quadratic fit, use affine transmission there. Assemble each face flux once into both adjacent balances with opposite signs. Solve the resulting generally nonsymmetric sparse system with LU.

## Independent polynomial solution

Use a 1 m square, density ratios of 10 and 1000, and plane normals at 0°, 30°, 45°, 60° and 90°. The plane passes through (0.48, 0.53) m. Write d, s for signed physical normal and tangent coordinates relative to that point. The pressure fields, in SI with the numerical coefficients used by the reproduction script, are

- p₁ = −ρg s − ρ d
- p₂ = p₁ − 0.3ρg s² − ρ(0.2d² + 0.3sd)
- p₃ = p₂ − 0.2ρd³

Prescribe the exact pressure at the outermost cell centres. For each interior source use the analytical cell average. Integrate the exact normal acceleration along each face separately in each material, including the second moment in the cubic control. Compare every interior face, including those between outer-ring pressure nodes. The table reports the largest face-acceleration RMS error (m/s²) among the ten material and orientation cases at each resolution.

| Cells/side | p₁ affine fit | p₂ affine fit | p₂ quadratic fit | p₃ affine fit | p₃ quadratic fit |
|---:|---:|---:|---:|---:|---:|
| 16 | 5.50197e-12 | 0.520216 | 2.39578e-12 | 0.520205 | 0.000217052 |
| 32 | 1.8478e-11 | 0.299789 | 5.41545e-12 | 0.297622 | 4.04697e-05 |
| 64 | 2.89452e-11 | 0.106689 | 1.44477e-11 | 0.106309 | 8.30197e-06 |

Across all 180 global solves the largest local divergence-minus-source residual was 1.1532e-08 s⁻². The cubic pressure tests error beyond the polynomial reproduction property. Independent repeats reproduce the complete result file.

[180 pressure, acceleration and conservation errors](artifacts/leg_hysing/planar_pressure_solve.json) · [Manufactured cut-face impulse](OBLIQUE-PRESSURE-TRANSMISSION.md)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_planar_pressure.py
python scripts/verify_planar_pressure_solve.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/planar_pressure_solve.json
```

[Sealed-wall velocity projection and vortex recovery](SEALED-PLANAR-PROJECTION.md)
