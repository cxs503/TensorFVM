# Two transient rise-speed peaks in the full-tank Hysing Case 2 benchmark

Use RT0 capillary work, resolved-donor curvature and the Youngs or ELVIRA transport reconstruction. Compare three grids, with 16, 24 and 32 cells per initial bubble diameter. Find the earliest maximum gas-weighted vertical velocity in each of the physical windows [0.01, 1.5] and [1.5, 3] seconds. Include both window boundaries by linear interpolation and all native knots. Repeat on the clock of each independent group to quantify sampling error. The archive records both peak errors and time shifts against each group separately.

| Trajectory | First time (s) | First speed (mm/s) | Second time (s) | Second speed (mm/s) |
|---|---:|---:|---:|---:|
| TP2D | 0.73320 | 252.3970 | 2.07051 | 243.4110 |
| FreeLIFE | 0.72813 | 251.4270 | 1.98438 | 244.0192 |
| MooNMD | 0.73165 | 250.2181 | 2.06000 | 239.3332 |
| 16 / youngs | 0.68275 | 251.5731 | 2.16547 | 233.5172 |
| 16 / elvira | 0.68313 | 251.6189 | 1.82287 | 233.1901 |
| 24 / youngs | 0.70925 | 250.9620 | 2.00973 | 238.9160 |
| 24 / elvira | 0.71015 | 251.0151 | 1.98673 | 237.6261 |
| 32 / youngs | 0.71447 | 250.5749 | 1.98240 | 237.0183 |
| 32 / elvira | 0.71572 | 250.6271 | 1.98000 | 236.6081 |

On the 32-cell grid both first-peak speeds lie inside the observed reference range. Both first peaks arrive early. For the second peak even the slowest reference reaches 239.3332 mm/s. Youngs and ELVIRA fall short by 2.3149 and 2.7251 mm/s respectively. Refinement reduces the difference between the two computed second-peak times, while the independent groups span 1.98438–2.07051 s. This range describes three published solutions.

[Six native-clock histories and signed errors](artifacts/leg_hysing/case2_resolved_speed_extrema.json) · [Case setup and shape error](HYSING-CASE2-TRANSPORT-32.md) · [Pinned independent histories](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_hysing_peak_sampling.py
python scripts/compare_hysing_peak_sampling.py "$ref" "$d"/rt0_capillary_resolved_face_history_16.json "$d"/rt0_capillary_resolved_face_elvira_history_16.json "$d"/case2_curvature_resolved_history_24.json "$d"/case2_resolved_elvira_history_24.json "$d"/case2_transport_youngs_history_32.json "$d"/case2_transport_elvira_history_32.json --identify-reconstruction --check-against "$d"/case2_resolved_speed_extrema.json
```

[用第一峰的时间差检验第二个速度峰](HYSING-PEAK-CLOCK-TRANSFER.md)
