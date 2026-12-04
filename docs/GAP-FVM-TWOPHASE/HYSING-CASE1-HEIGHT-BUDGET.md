# Signed terminal height error in Hysing Case 1

Use the [two independently reproduced pairs of trajectories and the SI case configuration](HYSING-CASE1-SUBCELL-TRAJECTORY.md). The interval begins at 0.01 s and ends at 3 s. Integrate each sampled speed with a piecewise-linear interpolant on its own physical clock. Define its kinematic residual as measured height change minus integrated rise speed. Subtract each reference from the solver in each column. Initial height difference, integrated speed difference and residual difference sum to the signed terminal height error. The residual can include discretization, observation and time sampling effects. Each external endpoint is also checked directly against the existing trajectory regression.

| Cells/diameter | Measurement | Reference | Initial (mm) | Integrated speed (mm) | Residual difference (mm) | Terminal (mm) |
|---:|---|---|---:|---:|---:|---:|
| 8 | centre | TP2D | -0.02520 | -10.56119 | 5.74748 | -4.83891 |
| 8 | centre | FreeLIFE | -0.03092 | -11.40545 | 8.04538 | -3.39099 |
| 8 | centre | MooNMD | -0.02649 | -10.60468 | 5.35933 | -5.27184 |
| 8 | polygon | TP2D | -0.02520 | -7.14332 | 2.98717 | -4.18135 |
| 8 | polygon | FreeLIFE | -0.03092 | -7.98758 | 5.28507 | -2.73343 |
| 8 | polygon | MooNMD | -0.02649 | -7.18680 | 2.59901 | -4.61427 |
| 16 | centre | TP2D | -0.01427 | 3.22495 | 0.34828 | 3.55896 |
| 16 | centre | FreeLIFE | -0.01999 | 2.38069 | 2.64617 | 5.00688 |
| 16 | centre | MooNMD | -0.01556 | 3.18147 | -0.03988 | 3.12603 |
| 16 | polygon | TP2D | -0.01409 | 4.04214 | -0.36930 | 3.65875 |
| 16 | polygon | FreeLIFE | -0.01981 | 3.19789 | 1.92860 | 5.10667 |
| 16 | polygon | MooNMD | -0.01538 | 3.99866 | -0.75746 | 3.22583 |

[Machine-readable results](artifacts/leg_hysing/case1_elvira_kinematic_height_budget.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/verify_hysing_case1_height_budget.py ff-angular/src/assets/files/bubble2 docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_elvira_kinematic_height_budget.json
```
