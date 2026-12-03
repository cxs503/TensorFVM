# Local volume fitting for transported material in Hysing Case 2

Select a transport reconstruction with the installed command or the `transport_reconstruction` argument of `make_hysing_rt0_solver`. Youngs remains the default. ELVIRA fits candidate planes to neighbouring volume fractions. LVIRA refines the candidate normal by minimizing the local volume residual. Use the relative-momentum RT0 configuration and the original ELVIRA pressure reconstruction throughout this comparison. Follow the [baseline transport controls](HYSING-RT0-TRANSPORT-NORMALS.md) for the two other methods. All three runs use the 1 × 2 m tank, a 0.5 m disk, densities 1000/1 kg/m³, viscosities 10/0.1 Pa·s, gravity 0.98 m/s² and surface tension 1.96 N/m.

First translate inclined planar interfaces in both sweep orders and velocity directions. Integrate the translated plane independently to obtain the exact liquid fraction. Across 32 LVIRA configurations the largest fraction error is 2.16e-15. Then repeat the 8- and 16-cells-per-diameter LVIRA trajectories independently from rest to 3 s. Measure the velocity RMS against the three-group mean and the average skirt symmetric difference using Youngs for the measurement. The JSON also keeps each group's speed error and the independently remeasured area using ELVIRA. A planar test alone cannot establish the accuracy of a deforming bubble.

| Cells/diameter | Transport | Steps | Speed RMS (mm/s) | Mean skirt difference (cm²) |
|---:|---|---:|---:|---:|
| 8 | youngs | 766 | 14.332 | 172.964 |
| 8 | elvira | 766 | 11.730 | 178.927 |
| 8 | lvira | 766 | 12.293 | 164.666 |
| 16 | youngs | 2996 | 4.796 | 59.164 |
| 16 | elvira | 2996 | 4.906 | 63.059 |
| 16 | lvira | 2996 | 5.268 | 61.967 |

The installed wheel reproduces all 78 sampled SI observations of the 8-cell source trajectory within 1.11e-16 in their respective SI units. The two repeats on each grid produce byte-identical complete time histories.

[rt0_transport_lvira_planes](artifacts/leg_hysing/rt0_transport_lvira_planes.json) · [rt0_transport_lvira_wheel_8](artifacts/leg_hysing/rt0_transport_lvira_wheel_8.json) · [rt0_transport_lvira_8](artifacts/leg_hysing/rt0_transport_lvira_8.json) · [rt0_transport_lvira_16](artifacts/leg_hysing/rt0_transport_lvira_16.json) · [rt0_transport_volume_fit](artifacts/leg_hysing/rt0_transport_volume_fit.json)

```sh
python -m pip install -e '.[dev]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:src:scripts
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_plic_translated_layers.py tests/test_vof_elvira.py tests/test_hysing_rt0_formulations.py
python scripts/verify_plic_translated_layers.py --methods lvira --check-against "$archive/rt0_transport_lvira_planes.json"
tensorfvm-hysing-rt0 "$archive/hysing_trajectory_reference.json" --case 2 --cpd 8 --end 3 --transport-reconstruction lvira > /tmp/lvira-cli.json
cmp /tmp/lvira-cli.json "$archive/rt0_transport_lvira_wheel_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 8 --model rt0_specific_clock --relative-momentum --transport-reconstruction lvira --compare-shape-reconstructions --check-against "$archive/rt0_transport_lvira_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 16 --model rt0_specific_clock --relative-momentum --transport-reconstruction lvira --compare-shape-reconstructions --check-against "$archive/rt0_transport_lvira_16.json"
python scripts/compare_hysing_volume_fit.py "$ref" "$archive" --check-against "$archive/rt0_transport_volume_fit.json"
```
