# Radial and area errors on two Case 2 grids

Use the [verified 24-cell fields](HYSING-CASE2-CURVATURE-SKIRT-24.md) and the [16-cell gas-moment integration](HYSING-CASE2-EXACT-SKIRT-RADIUS.md) at 3 s. Keep the 0.5625–0.625 m physical band fixed. Independently integrate each published polygon on both grids and require its band area and mean radius to agree to 1e−12 in SI units. The area error is simulated minus reference; the radius error is reference minus simulated, positive for gas too close to the centreline. For an empty reference band only area is scored.

| Weight | Reference | 16-cell area error (cm²) | 24-cell area error (cm²) | 16-cell radius error (mm) | 24-cell radius error (mm) |
|---|---|---:|---:|---:|---:|
| fraction_weight | TP2D | 2.3332 | -15.8430 | 11.1115 | 13.9869 |
| fraction_weight | FreeLIFE | -1.8896 | -20.0658 | 23.3114 | 26.1868 |
| fraction_weight | MooNMD | 19.9014 | 1.7252 | — | — |
| length_weight | TP2D | 4.1675 | -16.3795 | 13.4134 | 10.2643 |
| length_weight | FreeLIFE | -0.0552 | -20.6023 | 25.6133 | 22.4642 |
| length_weight | MooNMD | 21.7358 | 1.1887 | — | — |

[Matched errors](artifacts/leg_hysing/case2_radial_mesh_errors.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/compare_hysing_radial_mesh.py "$ref" "$d" --check-against "$d/case2_radial_mesh_errors.json"
```
