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

## Vertical gas displacement and the velocity integral

During the same 2–3 s paired experiment, measure the signed gas area crossing each interior horizontal face at every accepted step. A transfer of area Q from one row to the next changes the cell-centre vertical area moment by Q Δy. Add the change in the gas moment about each cell centre, sum over the tank and divide by the starting gas area. The result has units of length. This extensive balance uses the sealed top and bottom and allows a small measured change in gas area.

Independently integrate the subcell gas-weighted vertical velocity over the accepted times by the trapezoidal rule. Compare this integral with the actual change in subcell gas centroid height. For the three published histories the same height-minus-speed-integral residual is −3.389 mm (TP2D), −4.197 mm (FreeLIFE) and +0.332 mm (MooNMD). The analytical regression transports a finite slab both upwards and downwards across a face, using a rectangular cell. Its exact displacement is ±0.125 m, including the change in its within-cell moment.

| Cells per diameter | Transport | Face contribution (mm) | Within-cell change (mm) | Extensive rise (mm) | Integrated speed (mm) | Height minus integrated speed (mm) |
|---:|---|---:|---:|---:|---:|---:|
| 8 | moments | 172.1860 | -0.1914 | 171.9946 | 166.8045 | 5.1901 |
| 8 | centroid_bands | 173.8810 | -0.2118 | 173.6693 | 168.5971 | 5.0721 |
| 16 | moments | 214.4141 | 0.0030 | 214.4172 | 214.1078 | 0.3094 |
| 16 | centroid_bands | 216.7624 | -0.0135 | 216.7489 | 216.1316 | 0.6173 |


## Halve the time step at 16 cells per diameter

The refinement uses the same checkpoint at 2 s and common stable-step rule. Terminal area L1 measures whole-field shape against each independent contour. The velocity column uses the subcell phase moments.

| Step factor | Accepted steps | Transport | TP2D (cm²) | FreeLIFE (cm²) | MooNMD (cm²) | Rise speed (m/s) |
|---:|---:|---|---:|---:|---:|---:|
| 1.0 | 56 | moments | 241.91 | 270.28 | 182.19 | 0.20810 |
| 1.0 | 56 | centroid_bands | 198.69 | 242.26 | 154.33 | 0.21012 |
| 0.5 | 115 | moments | 268.94 | 281.52 | 203.12 | 0.20617 |
| 0.5 | 115 | centroid_bands | 214.59 | 243.50 | 167.32 | 0.20712 |

Run the commands above with the same checkpoint directory, pressure and flux settings. For each full-step 8- and 16-cell run, add `--motion-balance`. For the additional 16-cell run use `--feedback-dt-factor 0.5` with the original observation settings. Save the JSON outputs and check them against this archive.

```sh
python -m pytest -q tests/test_hysing_motion_budget.py
python scripts/check_hysing_centroid_feedback.py --archive docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_centroid_motion.json motion-8.json motion-16.json half-16.json
```

[Signed transport, independent reference motion and half-step regression](artifacts/leg_hysing/coupled_centroid_motion.json)

## Measure both velocity gradients over the gas in a cell

For horizontal MAC faces, supply their estimated left and right endpoint velocities. Their mean gives the face-centre speed. The difference between top and bottom means gives the normal velocity change across the cell. The average of the top and bottom tangential jumps gives the transverse velocity change. Multiply these changes by the gas first moments about the cell centre and add the cell-centre contribution. Dividing the sum over the tank by the summed gas fractions gives a speed in m/s. This first-order velocity observation is exact for an affine field.

A disk of radius 0.193 m centred at (0.401, 0.723) m is immersed in a prescribed incompressible field with vertical velocity v = 0.25 + 1.7x − 0.35y in SI units. The exact gas-weighted speed for an affine field is its value at the disk centre, 0.67865 m/s. The disk/cell moments come from analytic geometry on rectangular meshes.

| Mesh | Cell mean error (m/s) | Normal-linear error (m/s) | Full affine error (m/s) |
|---|---:|---:|---:|
| 9 × 12 | +1.25810e-03 | +1.38270e-03 | +1.11022e-16 |
| 17 × 20 | -6.17709e-05 | -4.45640e-04 | +0.00000e+00 |
| 33 × 36 | +9.37894e-05 | +9.88855e-05 | +1.11022e-16 |

Now run Hysing Case 2 from rest with component-facet curvature from 1.5 s, flux-corrected momentum and implicit stress. At 3 s use the computed gas fractions, reconstructed Youngs moments and MAC velocity. The three estimates share the same terminal state. Published terminal speeds are 0.216815 m/s (TP2D), 0.205356 m/s (FreeLIFE) and 0.213172 m/s (MooNMD). Comparing observations on one field isolates sensitivity to the within-cell velocity approximation.

| Cells per diameter | Cell mean (m/s) | Normal-linear (m/s) | Full affine (m/s) |
|---:|---:|---:|---:|
| 16 | 0.20715168 | 0.20748769 | 0.20926018 |
| 32 | 0.21850482 | 0.21856937 | 0.21883485 |

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_hysing_gate.py -k rise_speed_on_affine_field
python scripts/verify_hysing_affine_rise.py reference-ff/src/assets/files/bubble2 --cpd 16 32
```

[Measured speeds, per-group errors, analytic controls and reference digests](artifacts/leg_hysing/affine_gas_rise.json)

[Midpoint carrier in gas and liquid transport](HYSING-MIDPOINT-MATERIAL-CARRIER.md) compares a projected half-step against the original step-start velocity.

## Whole-bubble overlap on three spatial grids

Evolve the same two material-momentum arms to 3 s using the full common stable step on each grid. Reference gas areas are the native polygon integrals in the [64-cell geometric control](artifacts/leg_hysing/projected_native_moments64.json), including the detached components. With numerical gas area A, reference area B and cellwise gas-area L1 distance D, the common area is (A+B−D)/2 and the union is (A+B+D)/2. Their ratio is the grid Jaccard index. It measures fractional cell overlap at the stated resolution. Each reported index was also checked directly by summing cellwise minima and maxima against the independent polygon fractions.

| Cells/diameter | Common steps | Flux | TP2D overlap | FreeLIFE overlap | MooNMD overlap | Simulated rise (m/s) |
|---:|---:|---|---:|---:|---:|---:|
| 8 | 23 | moments | 0.68025 | 0.70580 | 0.70176 | 0.148759 |
| 8 | 23 | centroid_bands | 0.68434 | 0.71122 | 0.70630 | 0.152799 |
| 16 | 56 | moments | 0.88395 | 0.87121 | 0.91129 | 0.208105 |
| 16 | 56 | centroid_bands | 0.90368 | 0.88379 | 0.92434 | 0.210124 |
| 32 | 120 | moments | 0.93493 | 0.89947 | 0.95056 | 0.215902 |
| 32 | 120 | centroid_bands | 0.94445 | 0.90551 | 0.95053 | 0.214744 |

For each group the archive also divides the area L1 by the group's own gas area and the signed speed error by its own published rise speed. Stable time steps, the common warm-up field and the grid on which overlap is observed all depend on spatial resolution. These are observed changes under joint refinement.

Generate three runs using the original four-branch command at the top of this document, with `--cpd 8`, `--cpd 16` and `--cpd 32`, each at step factor 1. Use the resulting files as follows.

```sh
python scripts/verify_hysing_spatial_centroid.py coupled-8-1.0.json coupled-16-1.0.json coupled-32-1.0.json
```

[Three grids, three independent references and both fluxes](artifacts/leg_hysing/coupled_centroid_spatial_overlap.json)
