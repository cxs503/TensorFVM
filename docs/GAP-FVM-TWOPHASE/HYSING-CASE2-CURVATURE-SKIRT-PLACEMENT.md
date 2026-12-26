# How curvature averaging changes Case 2 skirt placement

Repeat the [16-cell comparison of curvature weights](HYSING-FACET-LENGTH-DONORS.md) with full terminal fields. All previous trajectory observations, accepted clocks and contour scores match the archived runs. Below y = 13/16 m, split the symmetric difference against each external outline into net area error per row, lateral redistribution within rows, and mismatch within cells. These three nonnegative terms sum to the raw difference. Translate each reference vertically by the solver-minus-reference centroid shift and independently recompute total skirt error. The height-aligned total is a diagnostic of sensitivity to height. It is measured against a translated reference. Individual 1/16 m height bands are in the machine-readable records.

| Curvature weight | Reference | Vertical shift (mm) | Row area (cm²) | Lateral (cm²) | Within cell (cm²) | Raw total (cm²) | Height-aligned total (cm²) |
|---|---|---:|---:|---:|---:|---:|---:|
| resolved | TP2D | 6.6755 | 14.4928 | 9.6311 | 3.8108 | 27.9347 | 24.1941 |
| resolved | FreeLIFE | 19.1123 | 26.3824 | 29.1432 | 22.5108 | 78.0365 | 72.5294 |
| resolved | MooNMD | 6.2396 | 56.1185 | 2.1526 | 0.3050 | 58.5760 | 58.1410 |
| length | TP2D | 6.6391 | 14.4945 | 9.8067 | 3.9081 | 28.2092 | 27.7087 |
| length | FreeLIFE | 19.0759 | 26.7855 | 29.2613 | 24.4171 | 80.4639 | 75.6526 |
| length | MooNMD | 6.2032 | 56.1642 | 2.1085 | 0.3050 | 58.5777 | 58.1453 |

[case2_curvature_length_skirt_field_16](artifacts/leg_hysing/case2_curvature_length_skirt_field_16.json) · [case2_curvature_length_skirt_placement_16](artifacts/leg_hysing/case2_curvature_length_skirt_placement_16.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction youngs --include-terminal-field > /tmp/case2-skirt-resolved.json
python scripts/verify_hysing_skirt_placement.py measure "$ref" /tmp/case2-skirt-resolved.json --height-profile --check-against "$d/case2_resolved_youngs_skirt_placement_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_capillary --face-curvature height_circular_length_extension --transport-reconstruction youngs --include-terminal-field > /tmp/case2-skirt-length.json
python scripts/verify_hysing_skirt_placement.py measure "$ref" /tmp/case2-skirt-length.json --height-profile --check-against "$d/case2_curvature_length_skirt_placement_16.json"
```
