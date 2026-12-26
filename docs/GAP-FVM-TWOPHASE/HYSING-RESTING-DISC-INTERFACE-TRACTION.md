# Stationary Hysing disc with face work and reconstructed interface traction

At zero gravity the pressure difference across a stationary gas disc is σ/R and every velocity is zero. Start both coupled formulations from the same 0.25 m radius disc and use 40 steps of 0.25 ms. Compare the terminal mean bulk pressure difference and peak absolute MAC face component over the window against those physical references. Both histories include independent 1 and 999 kg/m³ unit replays and no-tension controls. The pressure masks remain in pure gas and liquid. Change only the weak surface-tension force; the pressure and viscous solve use the same refinement in each pair.

| Case | Cells/diameter | Pressure subcells/axis | Exact jump (Pa) | Face work error (%) | Interface work error (%) | Face peak (mm/s) | Interface peak (mm/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 1 | 98 | 4.3171 | 4.2222 | 0.65845 | 0.28833 |
| 1 | 8 | 2 | 98 | 4.3104 | 4.2198 | 1.4744 | 0.21538 |
| 1 | 16 | 1 | 98 | 0.83505 | 0.80493 | 0.089863 | 0.064095 |
| 1 | 16 | 2 | 98 | 0.83511 | 0.80536 | 0.11684 | 0.063378 |
| 1 | 24 | 1 | 98 | 0.31104 | 0.34621 | 0.21839 | 0.024144 |
| 1 | 24 | 2 | 98 | 0.31117 | 0.34623 | 0.20623 | 0.0211 |
| 2 | 8 | 1 | 7.84 | 4.3038 | 4.215 | 0.073461 | 0.035411 |
| 2 | 8 | 2 | 7.84 | 4.2523 | 4.2104 | 0.38527 | 0.033256 |
| 2 | 16 | 1 | 7.84 | 0.83595 | 0.80552 | 0.011101 | 0.0065951 |
| 2 | 16 | 2 | 7.84 | 0.83325 | 0.80559 | 0.089475 | 0.0068922 |
| 2 | 24 | 1 | 7.84 | 0.31111 | 0.3462 | 0.019409 | 0.0026753 |
| 2 | 24 | 2 | 7.84 | 0.31098 | 0.34624 | 0.018334 | 0.0020088 |

Compare each matched pair separately. A smaller bulk jump error does not ensure a smaller local current. [Interface traction records](artifacts/leg_hysing/rt0_resting_disc_interface_jump.json) · [Face work control and reproduction](HYSING-RESTING-DISC-PRESSURE.md) · [Three-second moving bubble](HYSING-SPECIFIC-INTERFACE-TRACTION.md)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_resting_disc.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_resting_disc_pressure_subgrids.json
python scripts/verify_hysing_resting_disc.py --formulation rt0_matched_specific_jump --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_resting_disc_interface_jump.json
```
