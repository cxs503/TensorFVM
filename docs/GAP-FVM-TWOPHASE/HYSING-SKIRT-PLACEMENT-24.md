# Hysing Case 2 skirt placement, 24 cells per diameter

Start from rest in a 1 m × 2 m tank with a 0.5 m diameter bubble centred at (0.5, 0.5) m. Liquid/gas densities are 1000/1 kg/m³, viscosities 10/0.1 Pa·s, gravity 0.98 m/s² and surface tension 1.96 N/m. Advance the default coupled RT0 solver (base) and its reconstructed viscous traction option (planar) independently to 3 s. Two runs per model reproduced the accepted-time digest, final liquid field and integrated metrics byte for byte.

Use the original TP2D, FreeLIFE and MooNMD polygons. Keep the skirt cut at y = 13/16 m. Translate each polygon by the signed simulated minus reference whole-bubble centroid height and integrate it again. Translation conserves whole-bubble area but can change reference area below the cut. Use the original unshifted polygon for physical validation. The last three columns sum to the original geometric symmetric difference. They measure differences in gas area per row, displacement across cells in the same row, and mismatch within overlapping cells. The field and metric downloads include step counts, source hashes, overlap, and both reference skirt areas.

| Model | Reference | Shift (mm) | Raw (cm²) | Aligned (cm²) | Row (cm²) | Lateral (cm²) | Subcell (cm²) |
|---|---|---:|---:|---:|---:|---:|---:|
| base | TP2D | 10.366 | 46.876 | 46.876 | 20.528 | 26.348 | 0.000 |
| base | FreeLIFE | 22.803 | 72.638 | 69.501 | 42.125 | 29.488 | 1.024 |
| base | MooNMD | 9.930 | 46.854 | 46.166 | 29.826 | 12.688 | 4.341 |
| planar | TP2D | 5.770 | 38.480 | 38.480 | 30.613 | 6.616 | 1.250 |
| planar | FreeLIFE | 18.206 | 68.273 | 64.915 | 47.462 | 19.207 | 1.605 |
| planar | MooNMD | 5.334 | 38.458 | 38.086 | 29.331 | 9.127 | 0.000 |

[rt0_placement_base_24_field](artifacts/leg_hysing/rt0_placement_base_24_field.json) · [rt0_placement_base_24_metrics](artifacts/leg_hysing/rt0_placement_base_24_metrics.json) · [rt0_placement_planar_24_field](artifacts/leg_hysing/rt0_placement_planar_24_field.json) · [rt0_placement_planar_24_metrics](artifacts/leg_hysing/rt0_placement_planar_24_metrics.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python -m pytest -q tests/test_hysing_skirt_placement.py
python scripts/verify_hysing_skirt_placement.py field --cells 24 > /tmp/base-field.json
cmp /tmp/base-field.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_placement_base_24_field.json
python scripts/verify_hysing_skirt_placement.py measure "$ref" /tmp/base-field.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_placement_base_24_metrics.json
python scripts/verify_hysing_skirt_placement.py field --cells 24 --planar-viscous-stress > /tmp/planar-field.json
cmp /tmp/planar-field.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_placement_planar_24_field.json
python scripts/verify_hysing_skirt_placement.py measure "$ref" /tmp/planar-field.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_placement_planar_24_metrics.json
```
