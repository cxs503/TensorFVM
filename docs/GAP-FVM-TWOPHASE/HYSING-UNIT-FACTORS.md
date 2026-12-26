# Independent velocity and density base changes in Hysing Case 1

Use the standard full-tank Case 1 with exact initial disk, PLIC material momentum, conservative viscous stress, harmonic vertex viscosity and nearest-frame height-parabola curvature. Integrate independently from rest to 3 s. Keep the computational length unit at 0.5 m, then vary the velocity and density units separately and together. All eight experiments have the same physical Re = 35 and Eo = 10. Compare the restored fields against the native SI solution at every accepted step and evaluate the SI terminal rise velocity against the independent FEATFLOW time histories.

| Cells/diameter | Velocity base (m/s) | Density base (kg/m³) | Steps | Peak phase difference | Peak velocity difference (m/s) | Peak pressure difference (Pa) | Terminal speed − TP2D (mm/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.5 | 1024 | 151 | 0 | 0 | 0 | -2.7324 |
| 8 | 0.7 | 1024 | 151 | 4.2556e-05 | 7.661e-05 | 0.13352 | -2.7324 |
| 8 | 0.5 | 1000 | 151 | 4.2983e-05 | 7.658e-05 | 0.13344 | -2.7324 |
| 8 | 0.7 | 1000 | 151 | 4.2877e-05 | 7.7002e-05 | 0.13414 | -2.7324 |
| 16 | 0.5 | 1024 | 427 | 0 | 0 | 0 | +2.253 |
| 16 | 0.7 | 1024 | 427 | 8.5563e-07 | 3.7198e-05 | 0.022133 | +2.253 |
| 16 | 0.5 | 1000 | 427 | 2.9684e-07 | 1.2674e-05 | 0.0079734 | +2.253 |
| 16 | 0.7 | 1000 | 427 | 8.5511e-07 | 3.7183e-05 | 0.022123 | +2.253 |

Changing either base alone from the power-of-two pair breaches the 10⁻⁷ m/s velocity gate on both grids. The table measures the effects of changing input units and subsequent advancement in floating point. The individual columns do not isolate a single spatial operator. The archive also records the first crossings and terminal errors against TP2D, FreeLIFE and MooNMD.

[All eight trajectories and independent references](artifacts/leg_hysing/case1_speed_density_unit_factors.json) · [Case parameters, unit conversions and independent data checkout](HYSING-OBSERVABLE-UNITS.md)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_unit_factors.py reference-ff/src/assets/files/bubble2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_speed_density_unit_factors.json
```
