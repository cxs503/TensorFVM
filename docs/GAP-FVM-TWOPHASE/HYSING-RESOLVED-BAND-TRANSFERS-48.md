# Transfers across the Case 2 skirt band at 48 cells per diameter

Use the [reference-height inventories](HYSING-SKIRT-BAND-FOUR-GRIDS.md) and the archived Case 2 SI trajectories. Replay both transport normals with their actual face curvature and reconstruct every accepted clock and the complete terminal liquid fraction field. Accumulate signed upward gas transfer at y = 0.625 m and 0.6875 m. The lower-face net influx minus the upper-face net outflux plus compression and bounding corrections recovers the change in band gas area. Check all 13 bands and twelve quarter-second windows to 1e-12 m². Each replay starts independently from rest twice. The three reference outlines constrain only the three-second inventories; fluxes are independently balanced internal measurements. Reference inventories for this band are 4.48427, 18.16348 and 7.83511 cm² (TP2D, FreeLIFE, MooNMD).

| Transport | Start (s) | End (s) | Lower net up (cm²) | Upper net up (cm²) | Corrections (cm²) | End inventory (cm²) |
|---|---:|---:|---:|---:|---:|---:|
| youngs | 2.000100 | 2.250039 | 0.015902 | 40.372 | 3.6236e-13 | 0.49955 |
| youngs | 2.250039 | 2.500085 | -0.74719 | -0.31412 | 2.8984e-13 | 0.066479 |
| youngs | 2.500085 | 2.750003 | -0.074219 | -0.65261 | 2.4238e-13 | 0.64487 |
| youngs | 2.750003 | 3.000000 | -0.39168 | 0.23536 | 2.2214e-13 | 0.017828 |
| elvira | 2.000068 | 2.250045 | -0.14314 | 39.569 | 3.6694e-13 | 0.27823 |
| elvira | 2.250045 | 2.500030 | -0.91217 | -0.74635 | 2.9611e-13 | 0.11241 |
| elvira | 2.500030 | 2.750010 | -0.17252 | -0.57687 | 2.1154e-13 | 0.51676 |
| elvira | 2.750010 | 3.000000 | -0.38368 | 0.13307 | 1.4311e-13 | 6.1285e-12 |

[case2_resolved_youngs_band_flux_48](artifacts/leg_hysing/case2_resolved_youngs_band_flux_48.json) · [case2_resolved_elvira_band_flux_48](artifacts/leg_hysing/case2_resolved_elvira_band_flux_48.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" "$d/case2_transport_youngs_history_48.json" --check-against "$d/case2_resolved_youngs_band_flux_48.json"
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" "$d/case2_transport_elvira_history_48.json" --check-against "$d/case2_resolved_elvira_band_flux_48.json"
```
