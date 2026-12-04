# Require resolved facets for neighbour curvature transfer

With exterior liquid and a height graph, the previous one-face extension accepted donor weights α(1−α) > 0. If only one donor qualifies, normalizing that weight transfers its entire curvature. In Case 2, cells (row 12, column 10) and (12, 11) share the affected face. From the same physical state at step 540, SI produced a pure donor while conventional bubble units produced α = 0.9999999999999998. Both have zero reconstructed facet length under the existing PLIC geometry criterion. The optional height_circular_resolved_extension requires positive facet length on both sides before transferring curvature. Other cells retain their existing graph or parabolic estimate.

Use the [Case 2 unit experiment](HYSING-EXPLICIT-CANONICAL-DENSITY.md), canonical material assembly, explicit RT0 face work, D = 0.5 m, U = 0.7 m/s and density unit 1000 kg/m³. First recreate the native SI trajectory to the start of step 540, then replay each curvature rule separately on that same state and physical step.

| Rule | SI / converted receiver | Max force difference (N/m³) | Max velocity difference (m/s) | Max pressure difference (Pa) |
|---|---|---:|---:|---:|
| original | False / True | 45.871223 | 0.00049052183 | 1.5741815 |
| resolved | False / False | 3.3043427e-13 | 1.0991208e-14 | 4.0301984e-11 |

Now integrate each system independently from rest to 3 s at 8 cells per diameter. Compare the maximum physical field differences at the endpoint.

| Rule | Accepted SI / converted steps | Clock skew (s) | Fraction | Velocity (m/s) | Pressure (Pa) |
|---|---:|---:|---:|---:|---:|
| original | 768 / 768 | 0.0016523061 | 0.03497052 | 0.013836559 | 9.1450346 |
| resolved | 767 / 767 | 1.7058577e-09 | 3.0029635e-08 | 2.0657293e-08 | 2.0796028e-06 |

Finally compare the SI trajectory with the three independent TP2D, FreeLIFE and MooNMD groups. Integrate speed error about their mean over 0.01–3 s and average the 3 s symmetric differences of their skirts below y = 13/16 m.

| Rule | External speed RMS (mm/s) | Mean external skirt difference (cm²) |
|---|---:|---:|
| original | 16.302095 | 177.531938 |
| resolved | 16.407492 | 176.932611 |

[rt0_resolved_face_step540](artifacts/leg_hysing/rt0_resolved_face_step540.json) · [rt0_resolved_face_units_8](artifacts/leg_hysing/rt0_resolved_face_units_8.json) · [rt0_capillary_resolved_face_history_8](artifacts/leg_hysing/rt0_capillary_resolved_face_history_8.json) · [rt0_resolved_face_external_errors_8](artifacts/leg_hysing/rt0_resolved_face_external_errors_8.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_height_function_curvature.py tests/test_hysing_rt0_formulations.py tests/test_rt0_density_units.py
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_resolved_face_replay.py --check-against "$d/rt0_resolved_face_step540.json"
python scripts/verify_rt0_independent_clocks.py --cells 8 --duration 3 --model rt0_capillary --canonical-material-units --face-curvature height_circular_resolved_extension --length-unit .5 --velocity-unit .7 --density-unit 1000 --check-against "$d/rt0_resolved_face_units_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --check-against "$d/rt0_capillary_resolved_face_history_8.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/rt0_capillary_resolved_face_history_8.json" --check-against "$d/rt0_resolved_face_external_errors_8.json"
```
