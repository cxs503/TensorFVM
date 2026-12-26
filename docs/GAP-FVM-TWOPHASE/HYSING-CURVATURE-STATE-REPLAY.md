# Replaying five curvature rules from paired three-second Case 2 fields

Capture both independently advanced resolved-donor RT0 trajectories on the 24-cell-per-diameter tank in physical units at 3 s. The NPZ contains si_ and restored_ fields: dimensionless liquid fraction alpha, staggered velocities u_m_s and v_m_s and pressure p_Pa. Restore SI from the base units 0.5 m, 0.7 m/s and 1000 kg/m³. A second independent capture reproduces all eight arrays. Check the terminal pressure difference against the [crossed-state experiment](HYSING-CROSSED-ENDPOINT-STATES.md).

Hold the carrier velocity fixed at the SI endpoint. For each curvature rule initialize two SI solvers with the respective liquid fractions, and step both by 0.1 ms. Measure pressure with the restored phase minus pressure with the SI phase. Recover the independent resolved-donor phase-only result. These tests compare one-step sensitivity on the same pair of states. A three-second accuracy assessment for a given rule requires its own trajectory.

| Curvature transfer | Maximum mean-free pressure difference (Pa) | Mean-free RMS (Pa) | Maximum gradient component (Pa/m) |
|---|---:|---:|---:|
| height_circular_resolved_extension | 18.14611 | 0.5997613 | 1315.88 |
| height_circular_length_extension | 18.14611 | 0.5997613 | 1315.88 |
| height_circular_angular_extension | 18.1461 | 0.599757 | 1315.881 |
| height_circular_local_length_extension | 18.14604 | 0.5997471 | 1315.883 |
| height_circular_opposite_extension | 18.14609 | 0.5997587 | 1315.88 |

[Paired physical fields](artifacts/leg_hysing/case2_24_paired_physical_state.npz) · [Five pressure responses](artifacts/leg_hysing/case2_curvature_state_replay.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_curvature_state_replay.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_crossed_state_3s.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_24_paired_physical_state.npz --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_curvature_state_replay.json
python scripts/verify_hysing_curvature_state_replay.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_crossed_state_3s.json regenerated.npz --capture --check-state docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_24_paired_physical_state.npz --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_curvature_state_replay.json
```
