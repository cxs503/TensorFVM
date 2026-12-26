# Transfers across the Case 2 skirt band at 32 cells per diameter

Use the [reference-height inventories](HYSING-SKIRT-BAND-THREE-GRIDS.md) and the archived Case 2 SI trajectories. Replay both transport normals with their actual face curvature and reconstruct every accepted clock and the complete terminal liquid fraction field. Accumulate signed upward gas transfer at y = 0.625 m and 0.6875 m. The lower-face net influx minus the upper-face net outflux plus compression and bounding corrections recovers the change in band gas area. Check all 13 bands and twelve quarter-second windows to 1e-12 m². Each replay starts independently from rest twice. The three reference outlines constrain only the three-second inventories; fluxes are independently balanced internal measurements. Reference inventories for this band are 4.48427, 18.16348 and 7.83511 cm² (TP2D, FreeLIFE, MooNMD).

| Transport | Start (s) | End (s) | Lower net up (cm²) | Upper net up (cm²) | Corrections (cm²) | End inventory (cm²) |
|---|---:|---:|---:|---:|---:|---:|
| youngs | 2.000043 | 2.250101 | 1.5597e-14 | 30.054 | 2.5587e-13 | 4.4549 |
| youngs | 2.250101 | 2.500067 | -4.4549 | -2.0591e-14 | 1.9082e-13 | 3.0157e-12 |
| youngs | 2.500067 | 2.750093 | -1.999e-14 | -1.5701e-14 | 1.713e-13 | 3.412e-12 |
| youngs | 2.750093 | 3.000000 | 8.6265e-16 | -4.2722e-15 | 1.0896e-13 | 3.7381e-12 |
| elvira | 2.000221 | 2.250081 | 0.081612 | 30.217 | 2.5804e-13 | 4.0778 |
| elvira | 2.250081 | 2.500072 | -4.3775 | -0.36601 | 2.0329e-13 | 0.066276 |
| elvira | 2.500072 | 2.750249 | 0.096012 | -8.6773e-15 | 1.6426e-13 | 0.16229 |
| elvira | 2.750249 | 3.000000 | 1.3402 | -0.39112 | 8.6736e-14 | 1.8936 |

[case2_resolved_youngs_band_flux_32](artifacts/leg_hysing/case2_resolved_youngs_band_flux_32.json) · [case2_resolved_elvira_band_flux_32](artifacts/leg_hysing/case2_resolved_elvira_band_flux_32.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" "$d/case2_transport_youngs_history_32.json" --check-against "$d/case2_resolved_youngs_band_flux_32.json"
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" "$d/case2_transport_elvira_history_32.json" --check-against "$d/case2_resolved_elvira_band_flux_32.json"
```
