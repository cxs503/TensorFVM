# Moving RT0 pressure and capillary work through three seconds

Keep the Hysing Case 2 tank, height-parabola curvature, material momentum and two parent resolutions. Cross two choices independently: the number of pressure subcells per axis (one or two) and how to apply the same reconstructed capillary force (velocity kick or direct face work). Use the [RT0 disk](HYSING-RT0-PHASE-MASS.md), [subcell pressure](HYSING-RT0-PRESSURE-SUBCELLS.md) and [capillary balance](HYSING-RT0-CAPILLARY-WORK.md) controls for independent checks of each component.

Each SI shape run selects its own stable time steps. Integrate the time-series velocity errors on the joint knots over 0.01–3 s. At 3 s intersect each reconstructed gas skirt with the actual reference polygon below the common cut. Separately pair SI and changed-density-unit runs from rest, with the smaller stable time step applied in both after an initial mismatch. All 16 histories (eight independent SI and eight paired) were reproduced from rest. In each reference column the first number is velocity RMS in mm/s and the second is skirt symmetric difference in cm².

| Cells/diameter | Model | Peak fraction conversion difference | Peak velocity conversion difference (m/s) | TP2D | FreeLIFE | MooNMD |
|---:|---|---:|---:|---:|---:|---:|
| 8 | rt0 | 1.27e-06 | 4.762e-06 | 18.710 / 163.35 | 15.404 / 176.01 | 17.101 / 197.84 |
| 8 | rt0_subcells2 | 3.463e-06 | 8.211e-06 | 19.563 / 134.32 | 15.796 / 155.78 | 17.558 / 117.22 |
| 8 | rt0_capillary | 1.607e-08 | 4.108e-08 | 18.049 / 155.97 | 14.809 / 176.27 | 16.454 / 195.60 |
| 8 | rt0_subcells2_capillary | 1 | 3.834 | 36.907 / 187.42 | 33.674 / 205.15 | 34.689 / 183.96 |
| 16 | rt0 | 2.008e-07 | 2.216e-06 | 4.083 / 55.70 | 5.363 / 87.76 | 3.378 / 57.88 |
| 16 | rt0_subcells2 | 0.01144 | 0.01582 | 3.077 / 23.83 | 6.056 / 53.69 | 2.993 / 23.81 |
| 16 | rt0_capillary | 1.808e-06 | 5.179e-06 | 4.366 / 22.33 | 5.873 / 66.79 | 3.795 / 56.93 |
| 16 | rt0_subcells2_capillary | 1 | 6.049 | 11.288 / 45.96 | 10.964 / 68.63 | 9.628 / 43.59 |

0 of the 8 models and meshes pass the complete density-unit gate. The suffix subcells2 denotes the finer pressure space, and capillary denotes face work. The complete accepted steps and sensor histories, including group-specific differences and reference SHA-256 values, are in the corresponding model_history_grid and model_units_grid files.

[Matched numerical comparison](artifacts/leg_hysing/rt0_moving_case2.json) · [Original FEATFLOW reference setup](HYSING-FEATFLOW-GRID.md)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ref=reference-ff/src/assets/files/bubble2
for n in 8 16; do for m in rt0 rt0_subcells2 rt0_capillary rt0_subcells2_capillary; do python scripts/verify_hysing_bounded_shape.py "$ref" --cells "$n" --model "$m" --check-against "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/${m}_history_${n}.json" >/dev/null || exit 1; python scripts/verify_hysing_moving_pressure.py "$ref" --duration 3 --cells "$n" --model "$m" --check-against "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/${m}_units_${n}.json" >/dev/null || exit 1; done; done
python scripts/compare_hysing_rt0_trajectories.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_moving_case2.json
```
