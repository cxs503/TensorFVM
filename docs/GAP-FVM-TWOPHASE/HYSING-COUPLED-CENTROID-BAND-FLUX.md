# Coupled Hysing Case 2 with centroid-oriented donor bands

A circular gas bubble of diameter 0.5 m starts from rest at (0.5, 0.5) m in a 1 × 2 m tank. Liquid/gas density is 1000/1 kg/m³, dynamic viscosity 10/0.1 Pa·s, surface tension 1.96 N/m and downward gravity 0.98 m/s². The sides are free slip and the horizontal walls are no slip. Start with exact disk fractions. Advance a common solution to 2 s, initialize gas moments by PLIC, and clone the moment solver. Both branches then evolve their own phase, momentum and pressure to 3 s with common accepted time steps, material momentum fluxes, height-parabola curvature and affine face speeds. The clone switches on the conservative centroid-oriented band reconstruction. The time factor scales the common stable step after 2 s.

For each independent terminal outline, integrate gas fractions on the same grid and sum the absolute cellwise area differences. Convert m² to cm² by multiplying by 10,000. The published centroid and rise speed are independent checks on motion. Each pair in the table is **original moment flux → centroid-band flux**.

| Cells per diameter | Time factor | Steps | TP2D area L1 (cm²) | FreeLIFE area L1 (cm²) | MooNMD area L1 (cm²) | Centroid height (m) | Rise speed (m/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1.0 | 23 | 747.31 → 735.94 | 677.29 → 662.71 | 687.93 → 675.66 | 1.07669 → 1.07837 | 0.14876 → 0.15280 |
| 8 | 0.5 | 44 | 759.32 → 729.11 | 692.76 → 662.68 | 696.07 → 665.86 | 1.07794 → 1.08006 | 0.14515 → 0.14947 |
| 8 | 0.25 | 88 | 765.21 → 724.66 | 698.95 → 656.91 | 702.03 → 665.38 | 1.07799 → 1.08084 | 0.14303 → 0.14843 |
| 16 | 1.0 | 56 | 241.91 → 198.69 | 270.28 → 242.26 | 182.19 → 154.33 | 1.13005 → 1.13238 | 0.20810 → 0.21012 |

At eight cells per diameter and the full time step, the centroid-band branch reduces all three area errors. Its 0.15280 m/s rise speed still falls below the independent 0.20536–0.21682 m/s range, and its 1.07837 m centroid remains below the 1.12492–1.13803 m reference range. The two pressure fields differ by 2.583 Pa RMS after removal of the constant pressure gauge. This paired difference measures sensitivity to transport. No independent pressure field is supplied by this case.

At 16 cells per diameter and the full step, switching the flux changes the terminal area L1 by -43.22 cm² (TP2D), -28.02 cm² (FreeLIFE), -27.86 cm² (MooNMD). Negative values mean a smaller discrepancy. At eight cells per diameter, reducing the step factor from one to one quarter lowers the centroid-band TP2D area error from 735.94 to 724.66 cm² while moving the predicted rise speed further below the reference range.

The archive includes six reference file digests, terminal reference values, window budgets on both sides, gas area drift and threshold-dependent fragment counts. The regression checks identical starting observations, the interval and step count, integrated gas conservation and window closure before comparing terminal results. [Machine-readable observations](artifacts/leg_hysing/coupled_centroid_feedback.json) · [Independent FEATFLOW reference files](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

From the TensorFVM checkout with its science dependencies installed:

```sh
git clone https://github.com/rmuenste/ff-angular.git reference-ff
git -C reference-ff checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for pair in '8 1.0' '8 0.5' '8 0.25' '16 1.0'; do
  set -- $pair
  python scripts/verify_hysing_moment_feedback.py reference-ff/src/assets/files/bubble2 \
    --cpd "$1" --start 2 --exact-disc --paired-phase --material-momentum \
    --phase-curvature height_parabola --donor-tangent --affine-phase-velocity \
    --checkpoint-dir .hysing-coupled-cache --window-fluxes --compare-centroid-bands --feedback-dt-factor "$2" > "coupled-$1-$2.json" || exit 1
  python scripts/check_hysing_centroid_feedback.py "coupled-$1-$2.json" || exit 1
done
```
