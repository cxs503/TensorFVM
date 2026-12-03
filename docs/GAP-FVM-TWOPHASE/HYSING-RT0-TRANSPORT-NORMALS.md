# Transport reconstruction and terminal skirt measurement in Hysing Case 2

In each PLIC sweep reconstruct the phase with either Youngs or ELVIRA. Hold RT0 pressure geometry, viscous stress, capillarity, relative phase momentum and the timestep rule fixed. From rest in the 1 × 2 m tank, integrate the initially circular 0.5 m diameter bubble until 3 s. Liquid/gas densities are 1000/1 kg/m³ and viscosities 10/0.1 Pa·s, with gravity 0.98 m/s² and tension 1.96 N/m. Each run chooses its own timesteps. Both resolutions reproduce the archived Youngs trajectory and geometric observations exactly. Each full history and both terminal measurements were repeated.

## Exact translated planes

Integrate the clipped straight-line height over each square to construct the initial and translated liquid fractions independently from PLIC. With slope m and directional Courant numbers Cx,Cy, the new intercept in cell coordinates is b+Cy−mCx. Compare four slopes, two intercept offsets, opposite velocities and two sweep orders on a 32² mesh. Measure the interior excluding a four-cell border. Across 32 configurations per method the peak fraction errors are 0.00512184 for Youngs and 2.22045e-15 for ELVIRA. These controls exercise constant velocity and a straight unbounded interface.

## Three-second physical comparison

Integrate rise-speed RMS over 0.01–3 s against each independent trajectory. For the same computed terminal fraction field reconstruct its subcell gas geometry twice and intersect each with the original reference skirt below y = 13/16 m. The measurement normal can alter the reported shape error even without changing any simulated volume fractions. All area errors below are geometric symmetric differences.

| Cells per diameter | Transport | Reference | RMS (mm/s) | Youngs area error (cm²) | ELVIRA area error (cm²) | Youngs IoU | ELVIRA IoU |
|---:|---|---|---:|---:|---:|---:|---:|
| 8 | youngs | TP2D | 15.940 | 164.084 | 154.442 | 0.0756 | 0.1057 |
| 8 | youngs | FreeLIFE | 12.883 | 175.548 | 167.080 | 0.1141 | 0.1385 |
| 8 | youngs | MooNMD | 14.533 | 179.261 | 184.666 | 0.0315 | 0.0166 |
| 8 | elvira | TP2D | 12.658 | 171.433 | 170.915 | 0.0044 | 0.0059 |
| 8 | elvira | FreeLIFE | 11.320 | 201.993 | 197.875 | 0.0020 | 0.0123 |
| 8 | elvira | MooNMD | 11.809 | 163.356 | 161.058 | 0.0285 | 0.0355 |
| 16 | youngs | TP2D | 4.541 | 32.633 | 32.671 | 0.3197 | 0.3192 |
| 16 | youngs | FreeLIFE | 6.425 | 81.578 | 83.636 | 0.0663 | 0.0539 |
| 16 | youngs | MooNMD | 4.709 | 63.281 | 63.281 | 0.0000 | 0.0000 |
| 16 | elvira | TP2D | 4.332 | 41.918 | 41.744 | 0.2083 | 0.2102 |
| 16 | elvira | FreeLIFE | 6.643 | 83.311 | 86.201 | 0.0594 | 0.0423 |
| 16 | elvira | MooNMD | 4.938 | 63.948 | 63.948 | 0.0000 | 0.0000 |

[rt0_transport_translated_layers](artifacts/leg_hysing/rt0_transport_translated_layers.json) · [rt0_transport_youngs_8](artifacts/leg_hysing/rt0_transport_youngs_8.json) · [rt0_transport_elvira_8](artifacts/leg_hysing/rt0_transport_elvira_8.json) · [rt0_transport_youngs_16](artifacts/leg_hysing/rt0_transport_youngs_16.json) · [rt0_transport_elvira_16](artifacts/leg_hysing/rt0_transport_elvira_16.json) · [rt0_transport_normal_comparison](artifacts/leg_hysing/rt0_transport_normal_comparison.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plic_translated_layers.py
python scripts/verify_plic_translated_layers.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_transport_translated_layers.json
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 8 --relative-momentum --model rt0_specific_clock --transport-reconstruction youngs --compare-shape-reconstructions --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_transport_youngs_8.json
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 8 --relative-momentum --model rt0_specific_clock --transport-reconstruction elvira --compare-shape-reconstructions --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_transport_elvira_8.json
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 16 --relative-momentum --model rt0_specific_clock --transport-reconstruction youngs --compare-shape-reconstructions --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_transport_youngs_16.json
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 16 --relative-momentum --model rt0_specific_clock --transport-reconstruction elvira --compare-shape-reconstructions --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_transport_elvira_16.json
```
