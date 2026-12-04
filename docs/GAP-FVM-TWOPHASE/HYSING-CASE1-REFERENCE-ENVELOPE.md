# Time outside the three published Case 1 trajectories

Use the [five-grid polygon-integrated Case 1 histories](HYSING-CASE1-SUBCELL-FIVE-GRIDS.md). For each observable, take the minimum and maximum of the instantaneous TP2D, FreeLIFE and MooNMD curves. Follow piecewise-linear curves on 0.01–3 s. Split at solver and reference knots, at solver/reference crossings and at crossings between reference curves. Integrate the positive difference from the nearest limiting curve separately above and below. Here the envelope measures disagreement among three deterministic calculations; its coverage has no statistical probability interpretation.

| Cells/diameter | Speed outside (%) | Above (s) | Below (s) | Largest speed excursion (mm/s) | Centroid outside (%) | Circularity outside (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 94.553 | 0.83955 | 1.98758 | 12.49112 | 84.328 | 100.000 |
| 16 | 91.753 | 2.68632 | 0.05710 | 2.95594 | 95.132 | 100.000 |
| 24 | 93.426 | 2.79343 | 0.00000 | 1.74466 | 93.180 | 100.000 |
| 32 | 51.538 | 1.32404 | 0.21696 | 1.18059 | 91.523 | 100.000 |
| 48 | 39.435 | 0.91023 | 0.26888 | 0.61768 | 88.890 | 100.000 |

[Totals and peak excursions in SI units](artifacts/leg_hysing/case1_polygon_reference_envelope.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_hysing_reference_envelope.py
python scripts/compare_hysing_reference_envelope.py "$ref" "$d"/case1_height_circular_resolved_extension_elvira_subcell_history_{8,16,24,32,48}.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_polygon_reference_envelope.json
```
