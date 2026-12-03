# Hysing Case 2 skirt placement, 8 cells per diameter

Start from rest in a 1 m × 2 m tank with a 0.5 m diameter bubble centred at (0.5, 0.5) m. Liquid/gas densities are 1000/1 kg/m³, viscosities 10/0.1 Pa·s, gravity 0.98 m/s² and surface tension 1.96 N/m. Advance the default coupled RT0 solver (base) and its reconstructed viscous traction option (planar) independently to 3 s. Two runs per model reproduced the accepted-time digest, final liquid field and integrated metrics byte for byte.

Use the original TP2D, FreeLIFE and MooNMD polygons. Keep the skirt cut at y = 13/16 m. Translate each polygon by the signed simulated minus reference whole-bubble centroid height and integrate it again. Translation conserves whole-bubble area but can change reference area below the cut. Use the original unshifted polygon for physical validation. The last three columns sum to the original geometric symmetric difference. They measure differences in gas area per row, displacement across cells in the same row, and mismatch within overlapping cells. The field and metric downloads include step counts, source hashes, overlap, and both reference skirt areas.

| Model | Reference | Shift (mm) | Raw (cm²) | Aligned (cm²) | Row (cm²) | Lateral (cm²) | Subcell (cm²) |
|---|---|---:|---:|---:|---:|---:|---:|
| base | TP2D | 3.287 | 164.084 | 159.839 | 146.827 | 4.476 | 12.782 |
| base | FreeLIFE | 15.724 | 175.548 | 163.423 | 130.625 | 18.730 | 26.193 |
| base | MooNMD | 2.851 | 179.261 | 180.155 | 154.985 | 18.296 | 5.980 |
| planar | TP2D | 6.775 | 100.660 | 93.743 | 92.289 | 0.000 | 8.372 |
| planar | FreeLIFE | 19.212 | 108.851 | 90.395 | 70.787 | 12.969 | 25.095 |
| planar | MooNMD | 6.339 | 117.550 | 120.618 | 99.593 | 5.352 | 12.605 |

[rt0_placement_base_8_field](artifacts/leg_hysing/rt0_placement_base_8_field.json) · [rt0_placement_base_8_metrics](artifacts/leg_hysing/rt0_placement_base_8_metrics.json) · [rt0_placement_planar_8_field](artifacts/leg_hysing/rt0_placement_planar_8_field.json) · [rt0_placement_planar_8_metrics](artifacts/leg_hysing/rt0_placement_planar_8_metrics.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python -m pytest -q tests/test_hysing_skirt_placement.py
python scripts/verify_hysing_skirt_placement.py field --cells 8 > /tmp/base-field.json
cmp /tmp/base-field.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_placement_base_8_field.json
python scripts/verify_hysing_skirt_placement.py measure "$ref" /tmp/base-field.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_placement_base_8_metrics.json
python scripts/verify_hysing_skirt_placement.py field --cells 8 --planar-viscous-stress > /tmp/planar-field.json
cmp /tmp/planar-field.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_placement_planar_8_field.json
python scripts/verify_hysing_skirt_placement.py measure "$ref" /tmp/planar-field.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_placement_planar_8_metrics.json
```
