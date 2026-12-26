# Rise speed and three-reference skirt coverage on two matched grids

Compare thirteen archived RT0 formulations for Hysing Case 2 on 8 and 16 cells per initial diameter. These runs share a full 1 × 2 m tank, a 0.5 m circular bubble, liquid/gas densities 1000/1 kg/m³, viscosities 10/0.1 Pa·s, gravity 0.98 m/s² and surface tension 1.96 N/m. Include the original and refined pressure operators, capillary face work and pressure jumps, viscous stress, relative material transport, interface normals, subface transport and retained fine velocities. The Youngs repeat of the specific-clock history is excluded to avoid counting the same physical run twice.

Recompute speed RMS relative to the mean of TP2D, FreeLIFE and MooNMD by integrating on the union of all time knots over 0.01–3 s. Reintegrate the original polygons below 13/16 m at three seconds. Each group's coverage is intersection divided by its own skirt area. Keep both the equal-group mean and the lowest coverage. Minimize speed RMS and mean skirt symmetric difference and maximize both coverage values. A row is dominated if another is at least as good on all four measures and better on one. Compare after rounding each metric to eight decimal places in its displayed unit, to suppress quadrature roundoff at zero overlap. For the combined comparison take the worse of the two mesh values separately in each column. This comparison does not extrapolate to infinite resolution.

The three reference curves have an intrinsic pooled RMS of 2.241 mm/s. Their polygons give a minimum possible mean symmetric difference of 27.862 cm². On 16 cells the lowest speed error is 3.653 mm/s for `rt0_subcells2_history`, whose mean reference coverage is 0.000%. The highest mean coverage is 32.598% for `rt0_capillary_history`, with 4.199 mm/s speed error.

| Cells per diameter | Nondominated formulation (archive prefix) | Speed RMS (mm/s) | Mean skirt difference (cm²) | Mean coverage (%) | Worst coverage (%) |
|---|---|---:|---:|---:|---:|
| 8 | `coupled_subcell_stokes_face_work` | 12.584 | 36.700 | 1.551 | 0.000 |
| 8 | `coupled_subcell_stokes_interface_jump` | 14.828 | 47.619 | 3.635 | 0.000 |
| 8 | `rt0_subface_transport_history` | 12.555 | 36.007 | 1.409 | 0.000 |
| 8 | `rt0_planar_stokes_history` | 9.196 | 109.021 | 59.675 | 42.717 |
| 8 | `rt0_retained_velocity_history` | 6.973 | 40.751 | 0.039 | 0.000 |
| 16 | `rt0_history` | 3.732 | 67.115 | 1.667 | 0.000 |
| 16 | `rt0_subcells2_history` | 3.653 | 33.776 | 0.000 | 0.000 |
| 16 | `rt0_capillary_history` | 4.199 | 48.685 | 32.598 | 0.000 |
| 16 | `rt0_retained_velocity_history` | 4.380 | 31.997 | 0.000 | 0.000 |
| 8+16 | `rt0_capillary_history` | 16.337 | 175.945 | 32.598 | 0.000 |
| 8+16 | `coupled_stokes_face_work` | 14.332 | 172.964 | 26.897 | 0.000 |
| 8+16 | `rt0_subface_transport_history` | 12.555 | 36.007 | 0.000 | 0.000 |
| 8+16 | `rt0_specific_clock_history` | 14.332 | 172.964 | 26.897 | 0.000 |
| 8+16 | `rt0_planar_stokes_history` | 9.196 | 109.021 | 0.214 | 0.000 |
| 8+16 | `rt0_transport_elvira` | 11.730 | 178.927 | 8.644 | 0.000 |
| 8+16 | `rt0_retained_velocity_history` | 6.973 | 40.751 | 0.000 | 0.000 |

The machine-readable comparison includes all 26 rows, each reference's coverage, input hashes, every dominating alternative, and the separate worst-grid comparison. Preserve both the speed leader and the coverage leader when choosing a finer-grid comparison.

[Complete comparison](artifacts/leg_hysing/rt0_two_grid_tradeoffs.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_hysing_grid_tradeoffs.py
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/compare_hysing_grid_tradeoffs.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_two_grid_tradeoffs.json
```
