# Locating the Case 2 skirt error for two transport normals

Use the twice-reproduced [48-cell SI transport histories](HYSING-CASE2-TRANSPORT-48.md) and the TP2D, FreeLIFE and MooNMD terminal outlines. Check all six raw area differences against the independently archived trajectory scores. Below y = 13/16 m, split the symmetric difference against each external outline into net area error per row, lateral redistribution within rows, and mismatch within cells. These three nonnegative terms sum to the raw difference. Translate each reference vertically by the solver-minus-reference centroid shift and independently recompute total skirt error. The height-aligned total is a diagnostic of sensitivity to height. It is measured against a translated reference. Individual 1/16 m height bands are in the machine-readable records.

| Transport | Reference | Vertical shift (mm) | Row area (cm²) | Lateral (cm²) | Within cell (cm²) | Raw total (cm²) | Height-aligned total (cm²) |
|---|---|---:|---:|---:|---:|---:|---:|
| youngs | TP2D | -0.8369 | 23.3560 | 0.0386 | 0.0000 | 23.3946 | 23.3946 |
| youngs | FreeLIFE | 11.5999 | 50.5644 | 2.4618 | 0.0000 | 53.0262 | 50.5147 |
| youngs | MooNMD | -1.2728 | 23.1148 | 0.1622 | 0.0958 | 23.3728 | 23.4626 |
| elvira | TP2D | -0.4897 | 23.8346 | 0.0168 | 0.0000 | 23.8515 | 23.8515 |
| elvira | FreeLIFE | 11.9470 | 50.1075 | 3.5854 | 0.0126 | 53.7055 | 51.1399 |
| elvira | MooNMD | -0.9257 | 23.4862 | 0.3310 | 0.0126 | 23.8297 | 23.8950 |

[case2_transport_youngs_history_48](artifacts/leg_hysing/case2_transport_youngs_history_48.json) · [case2_resolved_youngs_skirt_placement_48](artifacts/leg_hysing/case2_resolved_youngs_skirt_placement_48.json) · [case2_transport_elvira_history_48](artifacts/leg_hysing/case2_transport_elvira_history_48.json) · [case2_resolved_elvira_skirt_placement_48](artifacts/leg_hysing/case2_resolved_elvira_skirt_placement_48.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 48 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction youngs --include-terminal-field > /tmp/case2-skirt-youngs.json
python scripts/verify_hysing_skirt_placement.py measure "$ref" /tmp/case2-skirt-youngs.json --height-profile --check-against "$d/case2_resolved_youngs_skirt_placement_48.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 48 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --include-terminal-field > /tmp/case2-skirt-elvira.json
python scripts/verify_hysing_skirt_placement.py measure "$ref" /tmp/case2-skirt-elvira.json --height-profile --check-against "$d/case2_resolved_elvira_skirt_placement_48.json"
```
