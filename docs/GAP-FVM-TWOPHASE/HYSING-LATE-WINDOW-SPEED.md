# Late Hysing rise speeds over equal physical durations

Ten archived three-second trajectories cover the two standard material cases. For each, compare the centroid displacement divided by elapsed time with the integral mean of gas-weighted vertical velocity. Report the last 0.75 s and 0.375 s. Interpolate the endpoints on each source clock before taking the displacement or integrating the piecewise-linear speed. All three FeatFlow groups are measured over the same physical intervals. These averages describe late transient motion.

At 48 cells per diameter, Case 2 uses the mirrored half tank, arithmetic pressure links and height-parabola curvature. The last quarter of the **sample count** starts at 2.257171 s and gives 221.5604 mm/s from centroid displacement. The final quarter of the **three-second duration** starts at 2.25 s and gives 221.6601 mm/s. An optional `window_duration` argument to `compute_terminal_velocity` now supports such comparisons on irregular histories.

| Duration (s) | Solver centroid / gas speed (mm/s) | TP2D centroid / gas speed (mm/s) | FreeLIFE centroid / gas speed (mm/s) | MooNMD centroid / gas speed (mm/s) |
|---:|---:|---:|---:|---:|
| 0.750 | 221.660 / 221.563 | 216.684 / 219.937 | 207.178 / 211.135 | 217.666 / 217.259 |
| 0.375 | 219.073 / 219.026 | 214.587 / 216.707 | 203.344 / 207.126 | 214.592 / 214.140 |

For the longer window the numerical gas speed exceeds TP2D by 1.626 mm/s. The corresponding centroid-speed difference is 4.976 mm/s. The published TP2D history itself gives different interval averages for centroid displacement and the reported rise speed. The archive retains both measurements and the source digests for every group.

```bash
git clone https://github.com/rmuenste/ff-angular.git reference-ff
git -C reference-ff checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
ref=reference-ff/src/assets/files/bubble2
files=("$d/case1_full48_trajectories.json" "$d/case1_finite_link48_history.json" "$d/half_tank_three_grid_case2.json" "$d/half_tank_case2_24.json" "$d/half_tank_case2_48.json" "$d/half_tank_case2_finite24_32.json")
python scripts/compare_hysing_late_windows.py "$ref" "${files[@]}" --check-against "$d/late_velocity_windows.json"
```

[Twenty matched windows](artifacts/leg_hysing/late_velocity_windows.json) · [Peak velocities and sampling times](HYSING-FEATFLOW-GRID.md)
