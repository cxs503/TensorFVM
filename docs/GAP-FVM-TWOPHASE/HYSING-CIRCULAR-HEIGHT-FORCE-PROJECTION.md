# Which part of the static CSF error drives the first parasitic velocity?

Use the [sealed Hysing Case 2 equilibrium](HYSING-CIRCULAR-HEIGHT-EQUILIBRIUM.md) with a quarter-cell horizontal and three-eighths-cell vertical centre offset. From the applied CSF face force subtract the exact liquid pressure gradient, −7.84 Pa times the discrete gradient of the liquid fraction. Divide the residual force density by the arithmetic face density to obtain its acceleration a. Use a uniform MAC grid with sealed normal boundary faces. Independently assemble the interior-face gradient G and the inverse density diagonal B. Fix one pressure cell and directly solve GᵀBG p = Gᵀa. The gradient contribution is BGp; the remaining acceleration is divergence-free. Check that the two squared density-weighted RMS values sum to the total squared RMS.

Multiply the divergence-free acceleration by 0.125 ms. Compare each predicted velocity component to an actual first solver step from rest. Report the maximum difference across every face. At 8 cells the circular fit reduces total acceleration error, but increases the part left by pressure projection. At 16 cells the remaining RMS decreases while its maximum component increases. These distinctions matter when interpreting the window peak.

| Cells/diameter | Method | Total error RMS (m/s²) | Pressure-removable RMS | Divergence-free RMS | Measured peak (mm/s) | Largest prediction error (m/s) |
|---:|---|---:|---:|---:|---:|---:|
| 8 | height_parabola | 0.00106495 | 0.00103564 | 0.000248112 | 0.000394798 | 5.04e-15 |
| 8 | height_circular | 0.000595624 | 0.000453534 | 0.000386102 | 0.000667735 | 4.91e-15 |
| 16 | height_parabola | 0.000351703 | 0.000342852 | 7.84039e-05 | 0.000238104 | 1.42e-14 |
| 16 | height_circular | 9.6758e-05 | 7.33074e-05 | 6.31518e-05 | 0.000280317 | 1.42e-14 |
| 32 | height_parabola | 0.000113102 | 0.000112315 | 1.33241e-05 | 4.94608e-05 | 3.02e-14 |
| 32 | height_circular | 5.43257e-10 | 3.57499e-10 | 4.09051e-10 | 2.75863e-09 | 3.01e-14 |

[Full numerical record](artifacts/leg_hysing/circular_height_force_projection.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_circular_projection.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/circular_height_force_projection.json
```
