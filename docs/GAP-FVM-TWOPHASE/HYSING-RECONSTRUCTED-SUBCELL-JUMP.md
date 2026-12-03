# Reconstructed interface pressure jump on a refined pressure grid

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

Subdivide each parent cell into 2 × 2 pressure cells. The PLIC material transport still uses the parent grid. Use the full Case 2 configuration and independently advance each model. Keep the bulk PLIC material transport, backward-Euler viscous stress, pressure grid and timestep controller fixed. Change the capillary treatment between native face work and the vertex-interpolated pressure jump. Each reference column gives rise-velocity RMS on 0.01–3 s (mm/s), followed by the skirt symmetric-difference area at 3 s (cm²). All static measurements and all four trajectories were replayed from rest.

| Cells/diameter | Model | TP2D | FreeLIFE | MooNMD |
|---:|---|---:|---:|---:|
| 8 | face_work | 14.465 / 28.00 | 11.556 / 54.92 | 12.140 / 27.18 |
| 8 | interface_jump | 16.790 / 40.45 | 13.505 / 64.19 | 14.505 / 38.22 |
| 16 | face_work | 11.107 / 22.05 | 10.023 / 51.91 | 8.845 / 22.03 |
| 16 | interface_jump | 11.455 / 22.05 | 10.398 / 51.91 | 9.177 / 22.03 |

[Three-group comparison and full trajectory paths](artifacts/leg_hysing/reconstructed_subcell_jump_comparison.json) · [Static pressures, RMS errors and velocities](artifacts/leg_hysing/reconstructed_jump_static.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_reconstructed_jump.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/reconstructed_jump_static.json
for n in 8 16; do python scripts/verify_hysing_bounded_shape.py "$ref" --cells "$n" --model rt0_subcells2_stokes --check-against "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_subcell_stokes_face_work_${n}.json" || exit 1; python scripts/verify_hysing_reconstructed_jump.py --reference "$ref" --cells "$n" --pressure-refinement 2 --check-against "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_subcell_stokes_interface_jump_${n}.json" || exit 1; done
```

## Separate the three-group spread from solver error

RMS to the mean uses the union of all time knots. For skirts, the minimum mean symmetric difference over arbitrary shapes is the reference floor. Constraining the simulated skirt area adds a volume penalty. The remaining excess measures placement at that area. All skirt columns are in cm².

| Grid | Model | Speed RMS to mean (mm/s) | Reference speed floor (mm/s) | Reference skirt floor | Area penalty | Placement excess |
|---:|---|---:|---:|---:|---:|---:|
| 8 | rt0_subcells2_stokes | 12.584 | 2.241 | 27.862 | 2.151 | 6.688 |
| 8 | rt0_subcells2_stokes_interface_jump | 14.828 | 2.241 | 27.862 | 1.997 | 17.760 |
| 16 | rt0_subcells2_stokes | 9.781 | 2.241 | 27.862 | 4.135 | 0.000 |
| 16 | rt0_subcells2_stokes_interface_jump | 10.140 | 2.241 | 27.862 | 4.135 | 0.000 |

[Reference and solver error components](artifacts/leg_hysing/reconstructed_subcell_consensus.json)

```bash
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_subcell_stokes_face_work_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_subcell_stokes_interface_jump_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_subcell_stokes_face_work_16.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_subcell_stokes_interface_jump_16.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/reconstructed_subcell_consensus.json
```
