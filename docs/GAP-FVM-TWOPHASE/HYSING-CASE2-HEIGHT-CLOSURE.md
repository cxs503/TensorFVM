# Reconciling rise speed with the Hysing Case 2 centroid height

Use three archived 24-cell-per-diameter RT0 Case 2 trajectories (length-weighted or resolved curvature donors with Youngs transport, plus resolved donors with ELVIRA transport). For each trajectory use the originally hashed TP2D, FreeLIFE and MooNMD data. Split 0.01–3 s at 1, 2 and 2.5 s. On each native clock, integrate piecewise linear rise velocity by trapezoids, interpolating endpoints where necessary. Define closure as observed height change minus integrated speed. For each reference, add the initial height error, integrated speed difference and closure difference. Their sum must recover the archived signed terminal height error within 1e-9 mm. This compares the recorded observables; sampling, spatial averaging and transport all affect closure.

All values below are solver minus reference in mm. With length-weighted donors the solver closure is +2.4593 mm, while the independent references give −7.1184, −10.3101 and +0.2679 mm respectively. Keep each group visible when interpreting the mean.

| Method | Reference | Initial height error | Speed integral difference | Closure difference | Terminal height error |
|---|---|---:|---:|---:|---:|
| curvature_length | TP2D | 0.0015 | -7.1159 | 9.5777 | 2.4633 |
| curvature_length | FreeLIFE | -0.0339 | 2.8342 | 12.7694 | 15.5697 |
| curvature_length | MooNMD | -0.0020 | 0.6043 | 2.1914 | 2.7937 |
| curvature_resolved | TP2D | 0.0015 | -7.3308 | 9.6800 | 2.3507 |
| curvature_resolved | FreeLIFE | -0.0339 | 2.6193 | 12.8716 | 15.4570 |
| curvature_resolved | MooNMD | -0.0020 | 0.3894 | 2.2936 | 2.6811 |
| resolved_elvira | TP2D | 0.0015 | -7.2367 | 9.6144 | 2.3792 |
| resolved_elvira | FreeLIFE | -0.0339 | 2.7134 | 12.8061 | 15.4855 |
| resolved_elvira | MooNMD | -0.0020 | 0.4835 | 2.2281 | 2.7096 |

[Window-by-window solver and reference integrals and closure differences](artifacts/leg_hysing/case2_height_closure_24.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/verify_hysing_case2_height_closure.py ff-angular/src/assets/files/bubble2 docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_height_closure_24.json
```
