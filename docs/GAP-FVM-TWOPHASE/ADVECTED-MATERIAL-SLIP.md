# Transported phase slip on a translating material rectangle

On a unit square the gas initially occupies [0.357, 0.583] × [0.384, 0.601]. Translate it at unit speed for 0.13 time units at 31° and 57°. The liquid/gas density ratio is 1000. Each trial uses both staggered velocity placements. The gas carries either a unit marker or an affine marker with gradients (1.7, −1.3) and centre value 0.6. The liquid carries zero.

The independent reference integrates the gas marker at the centroid of each exact cell–rectangle intersection and averages momentum onto each dual face. The benchmark supplies exact swept phase volumes so that interface reconstruction error is excluded. At each step, the control fits both material velocities to the current mixed momentum. The alternative retains the advected gas-minus-liquid velocity on each mixed face and recovers both phases using the current gas mass fraction. Pure old faces use the stencil fit. The stored field belongs to one component and one trajectory.

| Square grid | Worst affine relative momentum L1, refitted | Worst affine relative momentum L1, transported | Worst constant relative momentum L1, transported |
|---|---:|---:|---:|
| 24 × 24 | 7.53934% | 5.50712% | 5.02 × 10⁻¹² |
| 48 × 48 | 2.97317% | 1.69815% | 5.23 × 10⁻¹² |

The relative L1 is the sum of absolute dual momentum errors divided by the total analytic marker momentum. Maxima cover both directions and both face placements. The largest cellwise geometric gas balance residual was 6.54 × 10⁻¹⁵. These results verify prescribed interface translation. Buoyancy, pressure projection, surface tension and moving walls require separate coupled tests.

Recompute the 16 paired trials in double precision from the repository root.

```bash
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/compare_advected_material_marker.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/advected_slip_marker.json
```

[Per-trial errors and extrema](artifacts/leg_hysing/advected_slip_marker.json) · [Geometric reference and swept-face integration](../../scripts/verify_dual_moving_contact.py)

[Coupled Hysing verification](HYSING-ADVECTED-PHASE-SLIP.md)
