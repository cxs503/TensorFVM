# Curvature donor weighting on a common pressure observation clock

Use canonical-material Case 2 RT0 with independently adaptive SI and converted trajectories (length, velocity and density units 0.5 m, 0.7 m/s and 1000 kg/m³). Hold the grid and Youngs transport fixed. Both curvature rules require resolved donor facets; compare weights based on phase fraction and facet length. Reuse the [original common-clock benchmark](HYSING-TIME-ALIGNED-PRESSURE.md). At every accepted SI time interpolate the bracketing converted pressure fields, remove the global pressure offset, and record maximum absolute pressure differences in quarter-second windows. Recover the independently archived 3 s raw endpoint and step counts. The reference difference from exact unit covariance is zero.

| Cells/diameter | Donor weight | Maximum centered pressure difference (Pa) | Time of maximum (s) | Raw endpoint difference (Pa) |
|---:|---|---:|---:|---:|
| 8 | Phase fraction | 0.0001217375 | 2.615047 | 2.079603e-06 |
| 24 | Phase fraction | 82.99936 | 2.95032 | 19.78206 |
| 8 | Facet length | 4.156952e-05 | 2.615022 | 1.215164e-06 |
| 24 | Facet length | 2.066337 | 2.985027 | 0.02372127 |

[Every window, sample count and sampling correction](artifacts/leg_hysing/case2_curvature_pressure_clocks.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_hysing_time_aligned_pressure.py
python scripts/verify_hysing_time_aligned_pressure.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weight_units_three_grids.json --cells 8 --face-curvature height_circular_resolved_extension --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_curvature_pressure_clocks.json
python scripts/verify_hysing_time_aligned_pressure.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weight_units_three_grids.json --cells 24 --face-curvature height_circular_resolved_extension --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_curvature_pressure_clocks.json
python scripts/verify_hysing_time_aligned_pressure.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weight_units_three_grids.json --cells 8 --face-curvature height_circular_length_extension --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_curvature_pressure_clocks.json
python scripts/verify_hysing_time_aligned_pressure.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weight_units_three_grids.json --cells 24 --face-curvature height_circular_length_extension --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_curvature_pressure_clocks.json
```
