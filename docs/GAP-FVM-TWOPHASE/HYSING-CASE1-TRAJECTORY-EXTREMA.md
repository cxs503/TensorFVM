# Peak speed and minimum circularity of the Case 1 bubble

Use [the 8–32 cells/diameter ELVIRA transport trajectories and Case 1 material parameters](HYSING-CASE1-SUBCELL-FOUR-GRIDS.md). Locate the maximum rise speed and minimum circularity over 0.01–3 s on each native clock, including both interval endpoints. Ties select the earliest time. Cross-check by interpolating the solver onto each reference clock and measuring again. The table uses solver-minus-TP2D differences. Circularity uses equal-area circle perimeter divided by the smoothed half-fraction perimeter for both velocity quadratures. The independent TP2D, FreeLIFE and MooNMD traces each retain their own native extrema and times in the JSON. Time-of-event error is sensitive to flat peaks and the density of samples.

| Cells/diameter | Velocity measurement | Peak (mm/s) | Peak error (mm/s) | Peak time error (ms) | Min circularity | Min error | Min time error (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | centre | 243.93995 | +2.24395 | -45.157 | 0.942418 | +0.041172 | +226.495 |
| 16 | centre | 243.36758 | +1.67158 | +22.070 | 0.912265 | +0.011019 | -80.743 |
| 24 | centre | 242.87892 | +1.18292 | -4.072 | 0.906931 | +0.005685 | +10.899 |
| 32 | centre | 242.50624 | +0.81024 | -0.490 | 0.904541 | +0.003295 | -7.828 |
| 8 | polygon | 244.66993 | +2.97393 | -65.069 | 0.942418 | +0.041172 | +226.495 |
| 16 | polygon | 243.67409 | +1.97809 | +15.030 | 0.912265 | +0.011019 | -80.743 |
| 24 | polygon | 243.02223 | +1.32623 | -7.870 | 0.906931 | +0.005685 | +10.899 |
| 32 | polygon | 242.57999 | +0.88399 | -0.490 | 0.904541 | +0.003295 | -7.828 |

[All three references and clock controls](artifacts/leg_hysing/case1_elvira_four_grid_extrema.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_hysing_peak_sampling.py
python scripts/compare_hysing_peak_sampling.py "$ref" "$d"/case1_height_circular_resolved_extension_{elvira,elvira_subcell}_history_{8,16,24,32}.json --identify-reconstruction --check-against "$d/case1_elvira_four_grid_extrema.json"
```
