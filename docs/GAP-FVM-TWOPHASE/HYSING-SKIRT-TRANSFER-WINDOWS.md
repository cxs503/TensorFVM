# Directional transport through the Hysing skirt

Use the full Case 2 tank (1 × 2 m), 0.5 m bubble, liquid/gas densities 1000/1 kg/m³, viscosities 10/0.1 Pa s, gravity 0.98 m/s² and tension 1.96 N/m. Compare the parent RT0 capillary model with ELVIRA pressure cuts and the trial using Youngs pressure cuts. Both use Youngs phase transport. Advance from rest to 3 s independently on the archived accepted clock. Save the first accepted time at or past each quarter second. Each measured trajectory is repeated from rest. Read the original reference contour SHA-256 digests from the archived histories.

Divide the skirt into thirteen horizontal bands of height 1/16 m. At all fourteen faces accumulate the positive upward transfer and the magnitude of downward transfer separately before summing over columns. Both have units of m² per unit depth in the planar calculation. For each band, final minus initial inventory equals net influx at the bottom minus net outflux at the top plus the signed compression and boundedness corrections. The physical box walls close the lateral balance. A manufactured counterflow moves two gas blocks in opposite directions across the same face. Both directional integrals equal the block width times its displacement even though the net transfer vanishes.

The table uses the last two observation windows and the face at 13/16 m. Positive net transfer removes gas from the skirt. The residual column is the maximum absolute band balance over all twelve windows. The full records contain both directional integrals, corrections and every inventory. The external terminal contours constrain the endpoint geometry. Intermediate transport is an internal conservation measurement.

| Pressure model | Cells/diameter | Window start (s) | Up (cm²) | Down (cm²) | Net up (cm²) | Gas left at 3 s (cm²) | Max balance residual (m²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| rt0_capillary | 16 | 2.500349 | 1.3748e-12 | 1.3538e-12 | 2.0988e-14 | 34.9032 | 7.65e-17 |
| rt0_capillary | 24 | 2.500181 | 2.76 | 5.2681 | -2.508 | 30.8361 | 8.28e-17 |
| rt0_matched_capillary | 16 | 2.500365 | 1.3333e-12 | 1.375e-12 | -4.1722e-14 | 33.8261 | 4.77e-17 |
| rt0_matched_capillary | 24 | 2.500197 | 4.1832 | 5.2482 | -1.065 | 27.7996 | 1.00e-16 |

| Model | Cells/diameter | Time window of largest net upward transfer (s) | Net transfer (cm²) |
|---|---:|---|---:|
| rt0_capillary | 16 | 1.750072–2.000886 | 361.3943 |
| rt0_capillary | 24 | 1.750236–2.000364 | 360.3870 |
| rt0_matched_capillary | 16 | 1.750452–2.000242 | 360.3495 |
| rt0_matched_capillary | 24 | 1.750241–2.000026 | 360.0087 |

Terminal reference skirt areas in cm²: TP2D 22.052, FreeLIFE 51.906, MooNMD 22.031. Each run checks the final gas inventory against the archived intersection, union and independent reference area to 1e−12 m².

[rt0_capillary_skirt_transfers_16](artifacts/leg_hysing/rt0_capillary_skirt_transfers_16.json) · [rt0_capillary_skirt_transfers_24](artifacts/leg_hysing/rt0_capillary_skirt_transfers_24.json) · [rt0_matched_capillary_skirt_transfers_16](artifacts/leg_hysing/rt0_matched_capillary_skirt_transfers_16.json) · [rt0_matched_capillary_skirt_transfers_24](artifacts/leg_hysing/rt0_matched_capillary_skirt_transfers_24.json)

```sh
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python -m pytest -q tests/test_hysing_skirt_transfer_windows.py
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_capillary_history_16.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_capillary_skirt_transfers_16.json
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_capillary_history_24.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_capillary_skirt_transfers_24.json
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_capillary_history_16.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_capillary_skirt_transfers_16.json
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_capillary_history_24.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_capillary_skirt_transfers_24.json
```
