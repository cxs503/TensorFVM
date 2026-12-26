# Locating the Case 2 skirt error for two transport normals

Repeat the [16-cell SI transport comparison](HYSING-CASE2-RESOLVED-TRANSPORT.md) with full terminal fields. All previous trajectory observations, accepted clocks and contour scores match the archived runs. Below y = 13/16 m, split the symmetric difference against each external outline into net area error per row, lateral redistribution within rows, and mismatch within cells. These three nonnegative terms sum to the raw difference. Translate each reference vertically by the solver-minus-reference centroid shift and independently recompute total skirt error. The height-aligned total is a diagnostic of sensitivity to height. It is measured against a translated reference. Individual 1/16 m height bands are in the machine-readable records.

| Transport | Reference | Vertical shift (mm) | Row area (cm²) | Lateral (cm²) | Within cell (cm²) | Raw total (cm²) | Height-aligned total (cm²) |
|---|---|---:|---:|---:|---:|---:|---:|
| youngs | TP2D | 6.6755 | 14.4928 | 9.6311 | 3.8108 | 27.9347 | 24.1941 |
| youngs | FreeLIFE | 19.1123 | 26.3824 | 29.1432 | 22.5108 | 78.0365 | 72.5294 |
| youngs | MooNMD | 6.2396 | 56.1185 | 2.1526 | 0.3050 | 58.5760 | 58.1410 |
| elvira | TP2D | 7.4359 | 35.0426 | 0.0290 | 1.5015 | 36.5731 | 28.5173 |
| elvira | FreeLIFE | 19.8726 | 35.0851 | 28.1364 | 17.7608 | 80.9823 | 73.0827 |
| elvira | MooNMD | 6.9999 | 48.7151 | 8.4472 | 1.8614 | 59.0237 | 58.5363 |

[case2_resolved_youngs_skirt_field_16](artifacts/leg_hysing/case2_resolved_youngs_skirt_field_16.json) · [case2_resolved_youngs_skirt_placement_16](artifacts/leg_hysing/case2_resolved_youngs_skirt_placement_16.json) · [case2_resolved_elvira_skirt_field_16](artifacts/leg_hysing/case2_resolved_elvira_skirt_field_16.json) · [case2_resolved_elvira_skirt_placement_16](artifacts/leg_hysing/case2_resolved_elvira_skirt_placement_16.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction youngs --include-terminal-field > /tmp/case2-skirt-youngs.json
python scripts/verify_hysing_skirt_placement.py measure "$ref" /tmp/case2-skirt-youngs.json --height-profile --check-against "$d/case2_resolved_youngs_skirt_placement_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --include-terminal-field > /tmp/case2-skirt-elvira.json
python scripts/verify_hysing_skirt_placement.py measure "$ref" /tmp/case2-skirt-elvira.json --height-profile --check-against "$d/case2_resolved_elvira_skirt_placement_16.json"
```
