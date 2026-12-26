# Case 2 pressure and velocity after changing units on three grids

Use [the resolved-donor control](HYSING-RESOLVED-FACE-16.md) and [the facet-length reconstruction](HYSING-FACET-LENGTH-DONORS.md). Evolve Case 2 to 3 s from the same physical initial state, separately using SI and the scales 0.5 m, 0.7 m/s and 1000 kg/m³. Keep canonical material assembly and independent adaptive clocks. Compare final phase fractions, velocity components and pressure after conversion back to SI using maximum absolute differences. Exact dimensional covariance gives zero for each field. Each new pair of trajectories was repeated from rest. The pressure unit is 490 Pa and the time unit is 5/7 s. Compare the 24-cell phase contours and physical speed separately against [three independent solver groups](HYSING-CASE2-CURVATURE-SKIRT-24.md).

| Cells/diameter | Donors | SI / converted steps | Liquid fraction | Velocity (m/s) | Pressure (Pa) |
|---:|---|---:|---:|---:|---:|
| 8 | height_circular_resolved_extension | 767 / 767 | 3.002963e-08 | 2.065729e-08 | 2.079603e-06 |
| 8 | height_circular_length_extension | 767 / 767 | 1.214415e-08 | 6.764121e-09 | 1.215164e-06 |
| 16 | height_circular_resolved_extension | 3005 / 3005 | 8.386428e-07 | 5.198343e-07 | 0.0001071213 |
| 16 | height_circular_length_extension | 3005 / 3005 | 3.296139e-08 | 3.401698e-08 | 1.540409e-06 |
| 24 | height_circular_resolved_extension | 6697 / 6697 | 0.006018627 | 0.01229122 | 19.78206 |
| 24 | height_circular_length_extension | 6698 / 6698 | 4.482536e-05 | 1.785896e-05 | 0.02372127 |

[Independent endpoint runs](artifacts/leg_hysing/case2_weight_units_three_grids.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 8 --duration 3 --model rt0_capillary --face-curvature height_circular_resolved_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weight_units_three_grids.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 8 --duration 3 --model rt0_capillary --face-curvature height_circular_length_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weight_units_three_grids.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 16 --duration 3 --model rt0_capillary --face-curvature height_circular_resolved_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weight_units_three_grids.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 16 --duration 3 --model rt0_capillary --face-curvature height_circular_length_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weight_units_three_grids.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 24 --duration 3 --model rt0_capillary --face-curvature height_circular_resolved_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weight_units_three_grids.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 24 --duration 3 --model rt0_capillary --face-curvature height_circular_length_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weight_units_three_grids.json
```
