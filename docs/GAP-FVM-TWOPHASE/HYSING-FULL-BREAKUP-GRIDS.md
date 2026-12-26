# Full Hysing Case 2 breakup window on four grids

The 1 m by 2 m tank starts from the circular bubble of radius 0.25 m
at (0.5, 0.5) m. On each grid the from-rest solution supplies the 2 s
initial state. The three transport methods then advance on shared times
for that grid until exactly 3 s. Grid size is cells per initial bubble
diameter. The nominal stable time step varies with the grid. This measures
space and time refinement together. Liquid and gas densities are 1000 and
1 kg/m³, and their dynamic viscosities are 10 and 0.1 Pa·s respectively.
Gravity acts downward at 0.98 m/s² and surface tension is 1.96 N/m.
The sidewalls are free-slip and the horizontal walls are no-slip.

The reference envelope spans the three published TP2D, FreeLIFE and
MooNMD trajectories. RMS distance outside it is integrated over 2–3 s;
zero indicates that the observable lies within the envelope throughout.
Contour errors integrate the absolute difference between computed and
reference gas fractions on the same grid at 3 s. The 64-cell errors
were also recomputed directly from the final saved volume fractions
and the three original FEATFLOW polygon sets.

| Cells / diameter | Transport | Speed envelope RMS (mm/s) | Height envelope RMS (mm) | TP2D contour (cm²) | FreeLIFE contour (cm²) | MooNMD contour (cm²) |
|---:|---|---:|---:|---:|---:|---:|
| 8 | Native PLIC | 38.0369 | 24.1997 | 631.235 | 573.310 | 550.713 |
| 8 | Carried moments | 42.6898 | 29.3769 | 699.845 | 620.827 | 652.597 |
| 8 | Reconstructed moments | 40.3938 | 23.9207 | 643.765 | 593.739 | 575.530 |
| 16 | Native PLIC | 6.7923 | 0.0000 | 189.932 | 220.240 | 168.276 |
| 16 | Carried moments | 6.5771 | 0.0000 | 220.038 | 268.763 | 170.322 |
| 16 | Reconstructed moments | 6.9862 | 0.0000 | 169.914 | 232.150 | 162.763 |
| 32 | Native PLIC | 1.9615 | 2.2920 | 88.293 | 182.109 | 96.152 |
| 32 | Carried moments | 0.7649 | 1.4297 | 128.572 | 205.098 | 100.825 |
| 32 | Reconstructed moments | 2.0807 | 2.5182 | 92.166 | 183.585 | 96.660 |
| 64 | Native PLIC | 0.8287 | 0.6969 | 56.800 | 156.038 | 107.971 |
| 64 | Carried moments | 0.8544 | 0.3322 | 67.360 | 164.389 | 89.459 |
| 64 | Reconstructed moments | 0.8759 | 0.7593 | 54.285 | 155.187 | 108.781 |

At 64 cells per diameter the rise-speed envelope RMS is 0.8759 mm/s with reconstructed moments and 0.8544 mm/s with carried moments. Relative to TP2D the terminal contour errors are 54.285 and 67.360 cm² respectively. Over all accepted observations, methods and meshes, the largest change in gas area relative to the 2 s state is 1.679e-12 m². At 3 s, counting face-connected cells with gas fraction ≥0.5 on the 64-cell grid gives Native PLIC 3 components (4.998 cm² outside the largest), Carried moments 3 components (1.128 cm² outside the largest), Reconstructed moments 4 components (5.042 cm² outside the largest), TP2D 3 components (20.328 cm² outside the largest), FreeLIFE 6 components (40.503 cm² outside the largest), MooNMD 5 components (12.582 cm² outside the largest). Results at 0.01 and 0.1 are included in the archive.

A separate placement diagnostic translates the reference polygons vertically by the measured difference in cell-centre gas centroids, then intersects them with the original mesh again. On the finest grid the TP2D shift for reconstructed moments is +2.351 mm. Raw and aligned errors are 54.285 and 81.461 cm². This is a prescribed displacement, with no search for a best-fit translation. The published benchmark error uses the original positions. [All 36 placement controls](artifacts/leg_hysing/vertical_centroid_alignment.json).

Accepted step counts for the four grids are 22, 57, 120, 322. The 32-to-64 speed trajectory differences are 1.3356 mm/s (Native PLIC), 1.0129 mm/s (Carried moments), 1.4320 mm/s (Reconstructed moments). These are differences between two computed trajectories, distinct from distances to the independent reference.

From the TensorFVM repository root, install the project and fetch the reference revision

```sh
python -m pip install -e '.[amg]' pytest
git clone https://github.com/rmuenste/ff-angular.git reference-ff
git -C reference-ff checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
REF=reference-ff/src/assets/files/bubble2
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for N in 8 16 32 64; do
  python scripts/verify_hysing_moment_feedback.py "$REF" --cpd "$N" --start 2 \
    --paired-phase --material-momentum --exact-disc --phase-curvature height_parabola \
    --window-fluxes --compare-reconstructed-transport --checkpoint-dir "checkpoints-$N" > "run-$N.json"
  python scripts/compare_hysing_centroid_alignment.py "$REF" "run-$N.json" checkpoints-"$N"/coupled-*.pt > "aligned-$N.json"
done
python scripts/compare_hysing_breakup_grids.py "$REF" run-8.json run-16.json run-32.json run-64.json --finest-checkpoint checkpoints-64/coupled-*.pt
PYTHONPATH=.:src:scripts python -m pytest -q tests/test_hysing_breakup_grids.py tests/test_hysing_centroid_alignment.py
```

[Accepted observations, independent reference hashes, trajectory integrals and terminal errors](artifacts/leg_hysing/reconstructed_full_breakup_grids.json) · [Published FEATFLOW data](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2) · [32-cell time refinement](HYSING-CONSERVATIVE-MOMENT-REPAIR.md)

[SI and dimensionless observable checks for both Hysing material sets](HYSING-OBSERVABLE-UNITS.md)

## Reconstructing half-face speeds from terminal Hysing fluxes

Start from each archived 64-cell-per-diameter velocity field at 3 s. Average fine face velocities to form coarse-grid means. Independently average the fine faces in the lower and upper (or left and right) half as a numerical reference for each coarse face. All three reconstructions use identical coarse means after removing the small residual divergence with a closed-wall Neumann projection. The largest change to any coarse face speed is 1.722e-12 m/s. A manufactured gradient test verifies the projection and wall fluxes.

The table gives the RMS speed discrepancy in mm/s on faces adjacent to any coarse cell whose liquid fraction is between 10⁻⁶ and 1 − 10⁻⁶. It includes both half faces and both velocity components. The archive also reports RMS over all faces. Each row compares three reconstructions of the fine simulation's velocity at the same instant. The fine field is a numerical reference, with its own discretization error.

| Source transport | Coarse cells/diameter | Interface faces | Face mean | Limited half faces | Bicubic half faces |
|---|---:|---:|---:|---:|---:|
| plic_donor | 32 | 533 | 24.051 | 16.865 | 15.659 |
| plic_donor | 16 | 273 | 34.531 | 18.758 | 16.606 |
| plic_donor | 8 | 139 | 36.615 | 13.302 | 14.511 |
| moments | 32 | 2225 | 15.815 | 6.623 | 6.319 |
| moments | 16 | 683 | 31.097 | 16.541 | 14.879 |
| moments | 8 | 234 | 38.339 | 16.593 | 15.997 |
| reconstructed_moments | 32 | 524 | 23.410 | 15.733 | 14.530 |
| reconstructed_moments | 16 | 279 | 33.876 | 18.080 | 15.985 |
| reconstructed_moments | 8 | 145 | 36.267 | 12.726 | 13.991 |

For the reconstructed-moment source, bicubic half-face velocities lower the discrepancy at 16 and 32 cells per diameter. At 8 cells per diameter the limited profile has the smaller discrepancy. This diagnostic keeps the phase and pressure fields frozen throughout the comparison.

Use the 64-cell reproduction command above to generate the terminal report and matching checkpoint, then run

```sh
PYTHONPATH=.:src:scripts python scripts/compare_hysing_mac_face_speeds.py run-64.json checkpoints-64/coupled-*.pt
```

[All nine cases and the input report hash](artifacts/leg_hysing/hysing_restricted_face_profiles.json) · [Independent polynomial, flux and vortex controls](HYSING-REVERSING-VORTEX.md#bicubic-stream-function-from-the-same-mac-fluxes)
