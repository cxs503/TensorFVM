# Locating the missing and excess skirt gas by physical height

Use the [two selected Hysing Case 2 runs](HYSING-24-SPEED-AND-COVERAGE.md) and repeat the complete 16- and 24-cells-per-diameter trajectories to save the final liquid fractions. Each replay reproduces its archived accepted clock, all velocity and centroid observations and three terminal overlaps exactly. Keep the 1 × 2 m tank, 0.5 m diameter, liquid/gas densities 1000/1 kg/m³, viscosities 10/0.1 Pa s, gravity 0.98 m/s² and tension 1.96 N/m. Sample at 3 s.

Clip the three original external contours to the reconstructed phase polygons. Divide the skirt below 13/16 m into thirteen bands, each 1/16 m high, aligned with both meshes. In each band, simulated area minus common area gives excess, and reference area minus common area gives missing gas. Their sum over the bands recovers the geometric symmetric difference within 1e−12 m². Raw profiles preserve the physical reference position. Separately archived centroid-aligned profiles measure sensitivity to a uniform vertical shift. Ties in the table use the lowest band.

| Model | Cells/diameter | Reference | Largest excess band (m) | Excess (cm²) | Largest missing band (m) | Missing (cm²) | Whole skirt difference (cm²) |
|---|---:|---|---|---:|---|---:|---:|
| rt0_capillary | 16 | TP2D | 0.6250–0.6875 | 14.363 | 0.5625–0.6250 | 4.738 | 22.327 |
| rt0_capillary | 16 | FreeLIFE | 0.6250–0.6875 | 16.409 | 0.6250–0.6875 | 15.726 | 66.794 |
| rt0_capillary | 16 | MooNMD | 0.6250–0.6875 | 18.847 | 0.6875–0.7500 | 10.128 | 56.934 |
| rt0_capillary | 24 | TP2D | 0.6875–0.7500 | 11.123 | 0.5625–0.6250 | 17.296 | 52.345 |
| rt0_capillary | 24 | FreeLIFE | 0.6875–0.7500 | 10.805 | 0.5625–0.6250 | 21.791 | 81.575 |
| rt0_capillary | 24 | MooNMD | 0.5625–0.6250 | 10.768 | 0.6250–0.6875 | 7.835 | 43.835 |
| rt0_subcells2 | 16 | TP2D | 0.6250–0.6875 | 1.442 | 0.5625–0.6250 | 17.568 | 23.831 |
| rt0_subcells2 | 16 | FreeLIFE | 0.6250–0.6875 | 1.442 | 0.5625–0.6250 | 21.791 | 53.685 |
| rt0_subcells2 | 16 | MooNMD | 0.6250–0.6875 | 1.442 | 0.6875–0.7500 | 10.128 | 23.810 |
| rt0_subcells2 | 24 | TP2D | 0.5625–0.6250 | 8.210 | 0.5625–0.6250 | 16.959 | 33.874 |
| rt0_subcells2 | 24 | FreeLIFE | 0.5625–0.6250 | 8.820 | 0.5625–0.6250 | 21.791 | 64.520 |
| rt0_subcells2 | 24 | MooNMD | 0.5625–0.6250 | 8.820 | 0.6875–0.7500 | 10.128 | 34.747 |

These endpoint profiles locate errors by height. Establishing the time or cause of gas transfer requires a flux history.

[rt0_capillary_vertical_field_16](artifacts/leg_hysing/rt0_capillary_vertical_field_16.json) · [rt0_capillary_vertical_profile_16](artifacts/leg_hysing/rt0_capillary_vertical_profile_16.json) · [rt0_capillary_vertical_field_24](artifacts/leg_hysing/rt0_capillary_vertical_field_24.json) · [rt0_capillary_vertical_profile_24](artifacts/leg_hysing/rt0_capillary_vertical_profile_24.json) · [rt0_subcells2_vertical_field_16](artifacts/leg_hysing/rt0_subcells2_vertical_field_16.json) · [rt0_subcells2_vertical_profile_16](artifacts/leg_hysing/rt0_subcells2_vertical_profile_16.json) · [rt0_subcells2_vertical_field_24](artifacts/leg_hysing/rt0_subcells2_vertical_field_24.json) · [rt0_subcells2_vertical_profile_24](artifacts/leg_hysing/rt0_subcells2_vertical_profile_24.json)

```sh
python -m pip install -e '.[dev]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:src:scripts
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python -m pytest -q tests/test_hysing_skirt_placement.py
python scripts/verify_hysing_bounded_shape.py "$ref" --model rt0_capillary --cells 16 --include-terminal-field > /tmp/rt0_capillary-16-full.json
python scripts/verify_hysing_skirt_placement.py measure "$ref" /tmp/rt0_capillary-16-full.json --height-profile --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_capillary_vertical_profile_16.json > /tmp/rt0_capillary-16-profiles.json
python scripts/verify_hysing_bounded_shape.py "$ref" --model rt0_capillary --cells 24 --include-terminal-field > /tmp/rt0_capillary-24-full.json
python scripts/verify_hysing_skirt_placement.py measure "$ref" /tmp/rt0_capillary-24-full.json --height-profile --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_capillary_vertical_profile_24.json > /tmp/rt0_capillary-24-profiles.json
python scripts/verify_hysing_bounded_shape.py "$ref" --model rt0_subcells2 --cells 16 --include-terminal-field > /tmp/rt0_subcells2-16-full.json
python scripts/verify_hysing_skirt_placement.py measure "$ref" /tmp/rt0_subcells2-16-full.json --height-profile --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subcells2_vertical_profile_16.json > /tmp/rt0_subcells2-16-profiles.json
python scripts/verify_hysing_bounded_shape.py "$ref" --model rt0_subcells2 --cells 24 --include-terminal-field > /tmp/rt0_subcells2-24-full.json
python scripts/verify_hysing_skirt_placement.py measure "$ref" /tmp/rt0_subcells2-24-full.json --height-profile --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subcells2_vertical_profile_24.json > /tmp/rt0_subcells2-24-profiles.json
```
