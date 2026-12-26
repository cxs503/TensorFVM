# How much of each reference skirt actually overlaps?

Use the three original Hysing Case 2 polygons at 3 s and clip below y = 13/16 m. Integrate each reference area separately from the solver. For each of twelve reproduced full-tank histories, read its reconstructed geometric intersection and union with each polygon. Derive simulated area as union + intersection − reference. The missed area is reference − intersection and the spurious area is simulated − intersection. Their sum must recover the archived symmetric difference. The three independent estimates of the same simulated area must agree. Precision is undefined for negligible simulated area (≤ 10⁻¹² m²).

The table reports the TP2D areas in cm² and overlap/union (IoU). The last three columns show what fraction of each reference skirt is captured.

| Cells/diameter | Model | Simulated | Intersection | Missed | Spurious | IoU | TP2D coverage | FreeLIFE coverage | MooNMD coverage |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | rt0 | 183.768 | 21.235 | 0.817 | 162.533 | 0.1150 |96.29% | 57.47% | 18.07% |
| 8 | rt0_subcells2 | 112.267 | 0.000 | 22.052 | 112.267 | 0.0000 |0.00% | 8.09% | 38.77% |
| 8 | rt0_capillary | 176.521 | 21.303 | 0.749 | 155.218 | 0.1202 |96.60% | 50.24% | 6.70% |
| 8 | rt0_subcells2_capillary | 165.996 | 0.316 | 21.736 | 165.680 | 0.0017 |1.43% | 12.29% | 9.23% |
| 16 | rt0 | 35.854 | 1.103 | 20.949 | 34.751 | 0.0194 |5.00% | 0.00% | 0.00% |
| 16 | rt0_subcells2 | 1.779 | 0.000 | 22.052 | 1.779 | 0.0000 |0.00% | 0.00% | 0.00% |
| 16 | rt0_capillary | 34.903 | 17.314 | 4.738 | 17.589 | 0.4368 |78.51% | 19.28% | 0.00% |
| 16 | rt0_subcells2_capillary | 23.910 | 0.000 | 22.052 | 23.910 | 0.0000 |0.00% | 6.92% | 5.34% |
| 8 | rt0_stokes | 168.879 | 13.424 | 8.629 | 155.456 | 0.0756 |60.87% | 43.58% | 26.44% |
| 8 | rt0_stokes_interface_jump | 174.189 | 15.925 | 6.127 | 158.264 | 0.0883 |72.22% | 49.63% | 22.52% |
| 16 | rt0_stokes | 41.250 | 15.335 | 6.718 | 25.915 | 0.3197 |69.54% | 11.15% | 0.00% |
| 16 | rt0_stokes_interface_jump | 40.715 | 12.338 | 9.715 | 28.377 | 0.2447 |55.95% | 4.21% | 0.00% |

At 16 cells/diameter the subcell pressure with a capillary velocity kick has a 23.83 cm² symmetric difference from TP2D. It captures 1.4e-13% of the 22.052 cm² reference skirt. Parent-grid capillary face work has a 22.33 cm² difference and captures 78.51% of the reference skirt. Inspect the missed and spurious areas before interpreting a change in their sum.

[All 36 geometric comparisons and input hashes](artifacts/leg_hysing/rt0_skirt_coverage.json) · [Pressure and capillary trajectories](HYSING-RT0-THREE-SECOND-TRAJECTORIES.md) · [Reconstructed pressure jumps](HYSING-RECONSTRUCTED-JUMP.md)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/compare_hysing_skirt_coverage.py ff-angular/src/assets/files/bubble2 docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_history_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subcells2_history_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_capillary_history_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subcells2_capillary_history_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_history_16.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subcells2_history_16.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_capillary_history_16.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subcells2_capillary_history_16.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_stokes_face_work_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_stokes_interface_jump_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_stokes_face_work_16.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_stokes_interface_jump_16.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_skirt_coverage.json
```
