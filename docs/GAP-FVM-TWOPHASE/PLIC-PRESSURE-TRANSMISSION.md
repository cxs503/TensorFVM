# Pressure transmission from a liquid-volume-fraction field

`tensorfvm.plic_pressure.solve_plic_pressure` and `project_plic_velocity` take a 2D cell liquid-fraction field and (gas, liquid) densities. ELVIRA reconstructs the planar segment per mixed cell. A pure gas cell next to a pure liquid cell contributes the shared face as a facet. In the near-interface band, locate the nearest finite segment, construct its pressure and normal-acceleration transmission basis, and assemble one conservative acceleration per face. The fit treats pressure as continuous. The cell field can be replaced on each call. The original circular geometry is never given to the pressure solver.

## Independent elliptical pressure fields

For semiaxes (0.25, 0.25), (0.31, 0.19) and (0.19, 0.31) m, translate the centre to (0.481, 0.523) m. Compute exact cell fractions by transforming each rectangle to unit-disk coordinates and integrating its overlap. The independent physical pressure in each phase is p = ρ[(x′/a)²+(y′/b)²−1] in the numerical SI units of this control. It is continuous and gives a known linear acceleration vector in both fluids. Prescribe outer-ring pressure and the constant divergence source −2/a²−2/b². The table gives the largest RMS error across both material ratios and the three shapes.

| Cells/side | Affine pressure (Pa) | Quadratic pressure (Pa) | Affine acceleration (m/s²) | Quadratic acceleration (m/s²) |
|---:|---:|---:|---:|---:|
| 16 | 11.8658 | 9.70472 | 0.217465 | 0.252812 |
| 32 | 3.27621 | 1.98085 | 0.134955 | 0.0726127 |
| 64 | 0.37529 | 0.37883 | 0.0259586 | 0.0221631 |

## Hysing first gravity impulse

Use the exact initial disk fractions, original full tank, 10 μs pressure impulse and independent finite-box potential from the [known-circle study](HYSING-CIRCULAR-PRESSURE-TRANSMISSION.md). Run the pressure projection from fractions and compare to that same reference and the earlier supplied-circle solution. The last columns measure the tangential jump against the identically interpolated and extrapolated reference field. Values are RMS acceleration errors in m/s² for the quadratic pressure fit and material Case 2.

| Cells/diameter | Known circle, core | From fractions, core | Known circle, matched jump | From fractions, matched jump |
|---:|---:|---:|---:|---:|
| 8 | 0.0119591 | 0.0233696 | 0.00889918 | 0.0200858 |
| 16 | 0.000611972 | 0.00760369 | 0.00258408 | 0.0137718 |
| 32 | 8.86963e-05 | 0.00185474 | 0.00095394 | 0.00707901 |
| 64 | 1.30946e-05 | 0.000466118 | 0.000296821 | 0.00439014 |

The supplied-circle and volume-fraction calculations use different interface information. The first impulse has no surface tension. Replacing the snapshot in a time integrator requires validating the coupled momentum, capillary and pressure updates on independent trajectories.

[36 elliptical pressure solves](artifacts/leg_hysing/plic_ellipse_pressure.json) · [16 disk and density-unit comparisons](artifacts/leg_hysing/plic_fraction_disk_impulse.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_plic_pressure.py
python scripts/verify_plic_ellipse_pressure.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/plic_ellipse_pressure.json
python scripts/verify_hysing_disk_transmission.py --from-fractions --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/plic_fraction_disk_impulse.json
```
