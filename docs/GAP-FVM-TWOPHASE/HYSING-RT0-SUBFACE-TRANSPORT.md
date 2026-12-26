# Transporting the parent PLIC interface with its two RT0 subface velocities

Use `make_hysing_subface_solver` from `tensorfvm.twophase_gap.hysing_subfaces`. A two-by-two refined Stokes pressure solve returns two ordered normal speeds on each parent face. Retain the conservative parent mean for the MAC momentum field. The next accepted phase sweep uses the strip speeds and the adaptive Courant bound uses their maximum. Relative to the original refined-pressure benchmark this changes the information passed from pressure to phase transport. Material momentum consumes the resulting phase volume transfers. A failed step retains the previous accepted profile.

## Independent controls

Across twelve layered problems, compare each projected child normal velocity against a dense mixed system assembled by independent phase quadrature. The largest child speed error is 2.052e-11 m/s. Also prescribe wet fraction 0.3, 0.5 or 0.7 along each face. Give the two halves opposite speeds ±1 m/s at directional Courant number 0.2. The mean face velocity is zero. Integrate the speed separately over the dry segment. Across two axes and both orientations the largest error in gas volume transferred per cell volume is 6.9389e-18. For wet fraction 0.5 the absolute gas transfer is 0.1 of a parent cell despite zero net mixture transfer.

## Hysing Case 2 at 3 seconds

Compare the original mean-face transport to the resolved strips in a 1 × 2 m tank, bubble diameter 0.5 m, density pair 1000/1 kg/m³, viscosities 10/0.1 Pa·s, gravity 0.98 m/s² and tension 1.96 N/m. Hold the parent material grid, child pressure resolution, backward-Euler viscous stress and capillary face work fixed. Each model independently selects timesteps. Compare rise-speed RMS over 0.01–3 s and the actual skirt polygon intersection below y = 13/16 m at 3 s. Both strip trajectories were replayed byte for byte. The mean-face controls are archived in [the refined pressure study](HYSING-RECONSTRUCTED-SUBCELL-JUMP.md).

| Cells per diameter | Transport | Reference | Speed RMS (mm/s) | Skirt difference (cm²) | Intersection (cm²) | IoU |
|---:|---|---|---:|---:|---:|---:|
| 8 | mean | TP2D | 14.465 | 28.004 | 0.000 | 0.0000 |
| 8 | mean | FreeLIFE | 11.556 | 54.915 | 1.472 | 0.0261 |
| 8 | mean | MooNMD | 12.140 | 27.182 | 0.400 | 0.0145 |
| 8 | strips | TP2D | 14.426 | 27.200 | 0.000 | 0.0000 |
| 8 | strips | FreeLIFE | 11.558 | 54.364 | 1.345 | 0.0241 |
| 8 | strips | MooNMD | 12.093 | 26.457 | 0.361 | 0.0134 |
| 16 | mean | TP2D | 11.107 | 22.052 | 0.000 | 0.0000 |
| 16 | mean | FreeLIFE | 10.023 | 51.906 | 0.000 | 0.0000 |
| 16 | mean | MooNMD | 8.845 | 22.031 | 0.000 | 0.0000 |
| 16 | strips | TP2D | 11.146 | 22.052 | 0.000 | 0.0000 |
| 16 | strips | FreeLIFE | 10.044 | 51.906 | 0.000 | 0.0000 |
| 16 | strips | MooNMD | 8.880 | 22.031 | 0.000 | 0.0000 |

The independent groups have a 2.241 mm/s intrinsic pooled speed RMS and a 27.862 cm² minimum mean skirt symmetric difference. The table below measures speed relative to their mean, simulated skirt area, and the area and placement contributions above the geometric floor. At 16 cells per diameter the three intersection areas round to zero for both transport methods. The strip model also increases the speed RMS against each of the three groups at this resolution. Preserving these two strip speeds alone does not recover the skirt.

| Grid | Model | Speed RMS to mean (mm/s) | Simulated area (cm²) | Area penalty (cm²) | Placement excess (cm²) |
|---:|---|---:|---:|---:|---:|
| 8 | rt0_subcells2_stokes | 12.584 | 5.952 | 2.151 | 6.688 |
| 8 | rt0_subcell_face_transport | 12.555 | 5.148 | 2.419 | 5.727 |
| 16 | rt0_subcells2_stokes | 9.781 | 0.000 | 4.135 | 0.000 |
| 16 | rt0_subcell_face_transport | 9.813 | 0.000 | 4.135 | 0.000 |

[rt0_subface_mixed_systems](artifacts/leg_hysing/rt0_subface_mixed_systems.json) · [rt0_subface_counterflow](artifacts/leg_hysing/rt0_subface_counterflow.json) · [rt0_subface_transport_history_8](artifacts/leg_hysing/rt0_subface_transport_history_8.json) · [rt0_subface_transport_history_16](artifacts/leg_hysing/rt0_subface_transport_history_16.json) · [rt0_subface_transport_consensus](artifacts/leg_hysing/rt0_subface_transport_consensus.json) · [rt0_subface_transport_comparison](artifacts/leg_hysing/rt0_subface_transport_comparison.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_rt0_subface_transport.py
python scripts/verify_rt0_layered_pressure.py --refinement 2 --retain-subfaces --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subface_mixed_systems.json
python scripts/verify_rt0_subface_counterflow.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subface_counterflow.json
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_rt0_subfaces.py "$ref" --cells 8 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subface_transport_history_8.json
python scripts/verify_hysing_rt0_subfaces.py "$ref" --cells 16 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subface_transport_history_16.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_subcell_stokes_face_work_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subface_transport_history_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_subcell_stokes_face_work_16.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subface_transport_history_16.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subface_transport_consensus.json
```
