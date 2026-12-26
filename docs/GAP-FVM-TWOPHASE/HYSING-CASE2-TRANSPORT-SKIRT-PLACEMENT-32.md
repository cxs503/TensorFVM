# Locating the Case 2 skirt error for two transport normals

Use the twice-reproduced [32-cell SI transport histories](HYSING-CASE2-TRANSPORT-32.md) and the TP2D, FreeLIFE and MooNMD terminal outlines. Check all six raw area differences against the independently archived trajectory scores. Below y = 13/16 m, split the symmetric difference against each external outline into net area error per row, lateral redistribution within rows, and mismatch within cells. These three nonnegative terms sum to the raw difference. Translate each reference vertically by the solver-minus-reference centroid shift and independently recompute total skirt error. The height-aligned total is a diagnostic of sensitivity to height. It is measured against a translated reference. Individual 1/16 m height bands are in the machine-readable records.

| Transport | Reference | Vertical shift (mm) | Row area (cm²) | Lateral (cm²) | Within cell (cm²) | Raw total (cm²) | Height-aligned total (cm²) |
|---|---|---:|---:|---:|---:|---:|---:|
| youngs | TP2D | 2.2145 | 17.5106 | 9.0465 | 1.6575 | 28.2146 | 28.3943 |
| youngs | FreeLIFE | 14.6512 | 45.4812 | 12.4304 | 0.4202 | 58.3318 | 55.3415 |
| youngs | MooNMD | 1.7786 | 26.8152 | 0.0680 | 1.0650 | 27.9483 | 27.8251 |
| elvira | TP2D | 2.9381 | 18.1778 | 6.6032 | 0.1994 | 24.9804 | 25.4575 |
| elvira | FreeLIFE | 15.3748 | 46.0669 | 10.1739 | 0.6984 | 56.9392 | 53.9000 |
| elvira | MooNMD | 2.5021 | 25.9054 | 0.9583 | 0.5964 | 27.4601 | 27.3508 |

[case2_transport_youngs_history_32](artifacts/leg_hysing/case2_transport_youngs_history_32.json) · [case2_resolved_youngs_skirt_placement_32](artifacts/leg_hysing/case2_resolved_youngs_skirt_placement_32.json) · [case2_transport_elvira_history_32](artifacts/leg_hysing/case2_transport_elvira_history_32.json) · [case2_resolved_elvira_skirt_placement_32](artifacts/leg_hysing/case2_resolved_elvira_skirt_placement_32.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 32 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction youngs --include-terminal-field > /tmp/case2-skirt-youngs.json
python scripts/verify_hysing_skirt_placement.py measure "$ref" /tmp/case2-skirt-youngs.json --height-profile --check-against "$d/case2_resolved_youngs_skirt_placement_32.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 32 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --include-terminal-field > /tmp/case2-skirt-elvira.json
python scripts/verify_hysing_skirt_placement.py measure "$ref" /tmp/case2-skirt-elvira.json --height-profile --check-against "$d/case2_resolved_elvira_skirt_placement_32.json"
```
