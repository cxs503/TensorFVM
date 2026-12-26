# Testing resolved capillary donors on Hysing Case 1

Repeat the [Case 2 donor experiment](HYSING-RESOLVED-FACE-DONORS.md) with the distinct Case 1 materials: densities 1000 and 100 kg/m³, dynamic viscosities 10 and 1 Pa·s and tension 24.5 N/m. The 0.5 m diameter bubble starts at rest in a sealed 1 × 2 m tank under gravity 0.98 m/s². Keep explicit viscous stress, material momentum, RT0 face work, and native arithmetic face weights. For each grid and rule repeat runs from rest. Integrate SI and conventional units (D=0.5 m, U=0.7 m/s, ρ=1000 kg/m³) with separate adaptive clocks to 3 s and restore the endpoint fields to SI. Both use canonical density assembly.

Independently score native SI speed and centre height against the mean of TP2D, FreeLIFE and MooNMD over 0.01–3 s. Compare the full 3 s gas outline with each external contour using symmetric-difference area. The three groups have speed spread 0.21662 mm/s around their mean.

| Cells/diameter | Rule | Unit velocity difference (m/s) | Unit pressure difference (Pa) | External speed RMS (mm/s) | Centre RMS (mm) | Whole shape TP2D / FreeLIFE / MooNMD (cm²) |
|---:|---|---:|---:|---:|---:|---|
| 8 | height_circular_extended | 0.1821644 | 45.75603 | 6.47511 | 1.31484 | 160.617 / 169.242 / 161.266 |
| 8 | height_circular_resolved_extension | 3.118108e-05 | 0.01820996 | 6.44731 | 1.82797 | 195.709 / 197.636 / 197.062 |
| 16 | height_circular_extended | 0.1489277 | 42.46364 | 2.08611 | 1.18876 | 92.743 / 104.275 / 91.519 |
| 16 | height_circular_resolved_extension | 3.423993e-09 | 2.78008e-06 | 1.23978 | 2.32472 | 71.969 / 87.649 / 67.767 |

[case1_height_circular_extended_history_8](artifacts/leg_hysing/case1_height_circular_extended_history_8.json) · [case1_height_circular_resolved_extension_history_8](artifacts/leg_hysing/case1_height_circular_resolved_extension_history_8.json) · [case1_height_circular_extended_history_16](artifacts/leg_hysing/case1_height_circular_extended_history_16.json) · [case1_height_circular_resolved_extension_history_16](artifacts/leg_hysing/case1_height_circular_resolved_extension_history_16.json) · [case1_resolved_face_units](artifacts/leg_hysing/case1_resolved_face_units.json) · [case1_resolved_face_reference_errors](artifacts/leg_hysing/case1_resolved_face_reference_errors.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_rt0_density_units.py
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 8 --model rt0_capillary --face-curvature height_circular_extended --check-against "$d/case1_height_circular_extended_history_8.json"
python scripts/verify_rt0_independent_clocks.py --case 1 --cells 8 --duration 3 --model rt0_capillary --face-curvature height_circular_extended --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --check-against "$d/case1_resolved_face_units.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --check-against "$d/case1_height_circular_resolved_extension_history_8.json"
python scripts/verify_rt0_independent_clocks.py --case 1 --cells 8 --duration 3 --model rt0_capillary --face-curvature height_circular_resolved_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --check-against "$d/case1_resolved_face_units.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 16 --model rt0_capillary --face-curvature height_circular_extended --check-against "$d/case1_height_circular_extended_history_16.json"
python scripts/verify_rt0_independent_clocks.py --case 1 --cells 16 --duration 3 --model rt0_capillary --face-curvature height_circular_extended --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --check-against "$d/case1_resolved_face_units.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --check-against "$d/case1_height_circular_resolved_extension_history_16.json"
python scripts/verify_rt0_independent_clocks.py --case 1 --cells 16 --duration 3 --model rt0_capillary --face-curvature height_circular_resolved_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --check-against "$d/case1_resolved_face_units.json"
python scripts/compare_hysing_case1_specific_pressure.py "$ref" "$d" --compare-facet-donors --check-against "$d/case1_resolved_face_reference_errors.json"
```
