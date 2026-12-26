# One-step unit covariance along the explicit RT0 trajectory

Use the published Hysing Case 2 materials, sealed tank and 0.5 m bubble with eight cells per diameter. Advance the native explicit RT0 capillary solver from rest to 3 s, using canonical density assembly and one-face extended circular curvature. Before each accepted step initialize a second solver from the same native liquid fraction and convert the native velocities, pressure and time. Keep direction-split phase sweeps synchronized. Compare stability estimates independently, then prescribe the same physical step to both solvers. The expected SI discrepancy at each stage is zero. A third set of runs uses identity units as a replay control.

The capillary arrays are assembled using the fixed 1 kg/m³ density unit, so recover force density by multiplying by U²/L. Recover the public pressure using ρU². Report the largest absolute difference across both staggered components where applicable and over all accepted steps. Each quantity has its own maximizing time. Units below are named by their dimensional suffix; fraction has no dimensions.

| Quantity | SI identity | L=.5, U=.25, ρ=997 | L=.5, U=.7, ρ=1000 | Conventional peak step | Step end (s) |
|---|---:|---:|---:|---:|---:|
| fraction | 0 | 0 | 4.440892e-16 | 557 | 2.16882 |
| material_increment_m_s | 0 | 0 | 9.932271e-11 | 533 | 2.07817 |
| predictor_m_s | 0 | 0 | 9.932269e-11 | 533 | 2.07817 |
| capillary_force_N_m3 | 0 | 0 | 45.87122 | 540 | 2.10564 |
| velocity_m_s | 0 | 0 | 0.0004905218 | 540 | 2.10564 |
| pressure_Pa | 0 | 5.684342e-14 | 1.574181 | 540 | 2.10564 |

The maximum one-step corrected velocity discrepancy with conventional units is 0.0004905218 m/s. In the [separate-clock experiment](HYSING-EXPLICIT-CANONICAL-DENSITY.md) the endpoint velocity discrepancy was 0.01383656 m/s. The first measurement resets the comparison state each step; the second carries the perturbed state forward.

[identity](artifacts/leg_hysing/rt0_common_state_identity.json) · [binary](artifacts/leg_hysing/rt0_common_state_binary.json) · [conventional](artifacts/leg_hysing/rt0_common_state_conventional.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_rt0_common_state.py --cells 8 --end 3 --units 1.0 1.0 1.0 --check-against "$d/rt0_common_state_identity.json"
python scripts/verify_hysing_rt0_common_state.py --cells 8 --end 3 --units 0.5 0.25 997.0 --check-against "$d/rt0_common_state_binary.json"
python scripts/verify_hysing_rt0_common_state.py --cells 8 --end 3 --units 0.5 0.7 1000.0 --check-against "$d/rt0_common_state_conventional.json"
```
