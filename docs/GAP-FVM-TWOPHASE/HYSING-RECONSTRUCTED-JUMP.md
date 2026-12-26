# Reconstructed interface pressure jump in the Hysing tank

Estimate curvature with column heights and a parabolic facet fallback. At each parent vertex average the four incident curvatures with α(1−α) weights. Use the arithmetic mean wherever all four weights vanish. Multiply by surface tension and integrate the bilinear pressure jump against the PLIC geometry. All tests use SI units. Pressure work on the reconstructed phase boundary was checked separately against an oblique line integral and linear finite-depth wave theory. [Independent traction controls](RT0-INTERFACE-PRESSURE-JUMP.md)

## Stationary Laplace bubble

Use the exact initial gas disc of radius 0.25 m, zero initial velocity and one 0.0001 s step without gravity or viscous stress. For Case 1 use σ = 24.5 N/m and for Case 2 use 1.96 N/m. Compare the pressure difference between pure gas and pure liquid cells with σ/R. Include both pressure resolutions and report the largest face speed.

| Case | Cells/diameter | Pressure subcells per axis | Exact jump (Pa) | Recovered jump (Pa) | Peak speed (m/s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 1 | 98.000 | 102.11 | 2.9842e-06 |
| 1 | 8 | 2 | 98.000 | 102.11 | 2.2517e-06 |
| 1 | 16 | 1 | 98.000 | 98.788 | 7.2554e-07 |
| 1 | 16 | 2 | 98.000 | 98.788 | 7.8513e-07 |
| 1 | 32 | 1 | 98.000 | 98.191 | 1.9323e-07 |
| 1 | 32 | 2 | 98.000 | 98.191 | 2.1053e-07 |
| 1 | 64 | 1 | 98.000 | 98.049 | 8.117e-08 |
| 1 | 64 | 2 | 98.000 | 98.049 | 8.3581e-08 |
| 2 | 8 | 1 | 7.840 | 8.1682 | 3.6151e-07 |
| 2 | 8 | 2 | 7.840 | 8.1681 | 3.3828e-07 |
| 2 | 16 | 1 | 7.840 | 7.903 | 9.2311e-08 |
| 2 | 16 | 2 | 7.840 | 7.903 | 7.4484e-08 |
| 2 | 32 | 1 | 7.840 | 7.8553 | 3.5287e-08 |
| 2 | 32 | 2 | 7.840 | 7.8553 | 1.8008e-08 |
| 2 | 64 | 1 | 7.840 | 7.8439 | 1.0254e-08 |
| 2 | 64 | 2 | 7.840 | 7.8439 | 7.4117e-09 |

## Three-second trajectories

Use the full Case 2 configuration and independently advance each model. Keep the bulk PLIC material transport, backward-Euler viscous stress, pressure grid and timestep controller fixed. Change the capillary treatment between native face work and the vertex-interpolated pressure jump. Each reference column gives rise-velocity RMS on 0.01–3 s (mm/s), followed by the skirt symmetric-difference area at 3 s (cm²). All static measurements and all four trajectories were replayed from rest.

| Cells/diameter | Model | TP2D | FreeLIFE | MooNMD |
|---:|---|---:|---:|---:|
| 8 | face_work | 15.940 / 164.08 | 12.883 / 175.55 | 14.533 / 179.26 |
| 8 | interface_jump | 20.075 / 164.39 | 16.244 / 174.57 | 18.434 / 186.30 |
| 16 | face_work | 4.541 / 32.63 | 6.425 / 81.58 | 4.709 / 63.28 |
| 16 | interface_jump | 4.401 / 38.09 | 6.373 / 88.25 | 4.601 / 62.75 |

[Three-group comparison and full trajectory paths](artifacts/leg_hysing/reconstructed_jump_comparison.json) · [Static pressures, RMS errors and velocities](artifacts/leg_hysing/reconstructed_jump_static.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_reconstructed_jump.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/reconstructed_jump_static.json
for n in 8 16; do python scripts/verify_hysing_bounded_shape.py "$ref" --cells "$n" --model rt0_stokes --check-against "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_stokes_face_work_${n}.json" || exit 1; python scripts/verify_hysing_reconstructed_jump.py --reference "$ref" --cells "$n" --check-against "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_stokes_interface_jump_${n}.json" || exit 1; done
```

## Separate the three-group spread from solver error

RMS to the mean uses the union of all time knots. For skirts, the minimum mean symmetric difference over arbitrary shapes is the reference floor. Constraining the simulated skirt area adds a volume penalty. The remaining excess measures placement at that area. All skirt columns are in cm².

| Grid | Model | Speed RMS to mean (mm/s) | Reference speed floor (mm/s) | Reference skirt floor | Area penalty | Placement excess |
|---:|---|---:|---:|---:|---:|---:|
| 8 | rt0_stokes | 14.332 | 2.241 | 27.862 | 109.021 | 36.082 |
| 8 | rt0_stokes_interface_jump | 18.181 | 2.241 | 27.862 | 114.331 | 32.894 |
| 16 | rt0_stokes | 4.796 | 2.241 | 27.862 | 9.615 | 21.687 |
| 16 | rt0_stokes_interface_jump | 4.693 | 2.241 | 27.862 | 9.437 | 25.733 |

[Reference and solver error components](artifacts/leg_hysing/reconstructed_jump_consensus.json)

```bash
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_stokes_face_work_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_stokes_interface_jump_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_stokes_face_work_16.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_stokes_interface_jump_16.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/reconstructed_jump_consensus.json
```
