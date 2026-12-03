# A projected midpoint carrier for Hysing material transport

Use Case 2 in SI units. From the common 2 s warm state, clone the centroid-band solution. In the clone, advance a private copy of the complete phase, momentum and pressure state by half of the candidate step. Use the predicted projected MAC velocity to integrate the full-step gas flux from the original interface. Advect liquid with the complement of that gas transfer in the predicted total volume flux. The momentum being transported still comes from the original state. If the predicted stability limit is smaller than the trial interval, reduce the duration and repeat the prediction from the original state. All comparison branches share the resulting clock. The predictor requires an extra half-step solve each time. Momentum sources, diffusion and projection continue to use their existing discretizations.

## Independent accelerating slab

A gas slab initially occupies 0.41–0.79 m of a column. Prescribe uniform vertical acceleration of +0.8 or −0.8 m/s² from rest for 0.25 s. The exact shift is ±25 mm. Integrate phase area and first moments on the same grid using the start velocity or the exact temporal midpoint velocity. For constant acceleration the start-sampled displacement error has magnitude 25/N mm for N steps. For 1, 2 and 4 steps the midpoint centroid error stays below 1e-12 m in both directions. The full simulation obtains the carrier by projection. This analytic control isolates time sampling in phase transport. [Analytic dimensions, signed centroid errors and area and moment errors](artifacts/leg_hysing/accelerating_slab_carrier.json)

## Matched two-phase feedback from 2 to 3 s

Each pair reads step-start carrier → predicted midpoint carrier. Terminal area L1 integrates the absolute cellwise difference against each independent polygon. The reported rise speed uses the normal-linear subcell observation shared by both arms. Standard Case 2 material properties, walls and the six independent reference inputs are described in the [coupled setup](HYSING-COUPLED-CENTROID-BAND-FLUX.md).

| Cells/diameter | Step factor | Common steps | TP2D (cm²) | FreeLIFE (cm²) | MooNMD (cm²) | Rise speed (m/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1.0 | 23 | 744.41 → 715.13 | 670.31 → 645.06 | 683.31 → 654.89 | 0.151756 → 0.154671 |
| 8 | 0.5 | 44 | 730.56 → 722.77 | 662.37 → 656.40 | 667.32 → 659.52 | 0.149509 → 0.150634 |
| 16 | 1.0 | 56 | 197.09 → 217.15 | 243.51 → 260.06 | 154.06 → 173.22 | 0.210279 → 0.208224 |

Compare methods within each row. Adaptive steps can differ from the earlier four-branch experiment. The reference rise-speed range at 3 s is 0.205356–0.216815 m/s. The archive preserves gas conservation and window budgets, the pressure difference with its constant gauge removed, and all three independent contour errors. [Terminal regression and reference digests](artifacts/leg_hysing/coupled_midpoint_carrier.json)

```sh
git clone https://github.com/rmuenste/ff-angular.git reference-ff
git -C reference-ff checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_midpoint_slab.py
python -m pytest -q tests/test_hysing_midpoint_carrier.py
for pair in '8 1' '8 0.5' '16 1'; do
  set -- $pair
  python scripts/verify_hysing_moment_feedback.py reference-ff/src/assets/files/bubble2 \
    --cpd "$1" --start 2 --exact-disc --paired-phase --material-momentum --phase-curvature height_parabola \
    --donor-tangent --affine-phase-velocity --checkpoint-dir .hysing-coupled-cache --window-fluxes \
    --compare-centroid-bands --compare-midpoint-carrier --feedback-dt-factor "$2" > "midpoint-$1-$2.json" || exit 1
  python scripts/check_hysing_centroid_feedback.py --archive docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_midpoint_carrier.json "midpoint-$1-$2.json" || exit 1
done
```
