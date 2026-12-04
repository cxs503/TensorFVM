# Transfers across the Case 2 skirt band at 24 cells per diameter

Use the [reference-height inventories](HYSING-SKIRT-BAND-THREE-GRIDS.md) and the archived Case 2 SI trajectories. Replay both transport normals with their actual face curvature and reconstruct every accepted clock and the complete terminal liquid fraction field. Accumulate signed upward gas transfer at y = 0.625 m and 0.6875 m. The lower-face net influx minus the upper-face net outflux plus compression and bounding corrections recovers the change in band gas area. Check all 13 bands and twelve quarter-second windows to 1e-12 m². Each replay starts independently from rest twice. The three reference outlines constrain only the three-second inventories; fluxes are independently balanced internal measurements. Reference inventories for this band are 4.48427, 18.16348 and 7.83511 cm² (TP2D, FreeLIFE, MooNMD).

| Transport | Start (s) | End (s) | Lower net up (cm²) | Upper net up (cm²) | Corrections (cm²) | End inventory (cm²) |
|---|---:|---:|---:|---:|---:|---:|
| youngs | 2.000313 | 2.250229 | 0.12777 | 25.931 | 2.0238e-13 | 3.3059 |
| youngs | 2.250229 | 2.500006 | 3.5576 | -6.412 | 8.3845e-14 | 13.275 |
| youngs | 2.500006 | 2.750395 | -0.43309 | -1.8717 | 7.228e-14 | 14.714 |
| youngs | 2.750395 | 3.000000 | -1.2921 | -4.8359 | 8.9627e-14 | 18.258 |
| elvira | 2.000107 | 2.250180 | -0.85018 | 18.873 | 1.5709e-13 | 3.0281 |
| elvira | 2.250180 | 2.500069 | -0.17863 | -5.8613 | 1.1083e-13 | 8.7108 |
| elvira | 2.500069 | 2.750401 | -1.1662 | -0.080145 | 1.3203e-13 | 7.6247 |
| elvira | 2.750401 | 3.000000 | 2.331 | -9.733 | 1.0119e-13 | 19.689 |

[case2_resolved_youngs_band_flux_24](artifacts/leg_hysing/case2_resolved_youngs_band_flux_24.json) · [case2_resolved_elvira_band_flux_24](artifacts/leg_hysing/case2_resolved_elvira_band_flux_24.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" "$d/case2_curvature_resolved_history_24.json" --check-against "$d/case2_resolved_youngs_band_flux_24.json"
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" "$d/case2_resolved_elvira_history_24.json" --check-against "$d/case2_resolved_elvira_band_flux_24.json"
```
