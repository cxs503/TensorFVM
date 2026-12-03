# Facet fit radius for an elongated gas interface

A fit over 3 × 3 cells follows faster spatial changes in curvature than the standard 5 × 5 fit. The number of contributing facets also decreases. Compare both radii with volume-fraction normals (ELVIRA) and with volume-aligned moment normals. Both radii retain the same enclosed-component criterion and divergence fallback. Select the smaller radius in the solver with `TwoPhaseConfig(csf_curvature="component_facet", csf_facet_radius=1)`.

Use an ellipse centred at (0.487, 0.493) m with major semiaxis 0.28 m, vary its minor semiaxis, and rotate it in the unit square. The code finds all Cartesian face crossings of the exact parametric ellipse. Between consecutive crossings, quadrature integrates arc length and the tangent turning angle. The signed reference curvature for exterior liquid is the negative turning angle divided by arc length within each cell. The independently polygon-clipped field supplies areas and first moments. The error sums absolute cell-curvature errors weighted by exact arc length and divides by the total turning angle of 2π. All table entries are percentages. [Full results and coupled endpoint inventories](artifacts/leg_hysing/ellipse_facet_curvature.json)

| Cells per side | Axis ratio | Angle (degrees) | ELVIRA 5 × 5 | Aligned 5 × 5 | ELVIRA 3 × 3 | Aligned 3 × 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 0 | 2.150 | 0.060 | 4.681 | 0.136 |
| 32 | 1 | 31 | 2.150 | 0.060 | 4.681 | 0.136 |
| 32 | 2 | 0 | 13.729 | 11.956 | 8.785 | 4.813 |
| 32 | 2 | 31 | 10.624 | 7.525 | 11.052 | 3.213 |
| 32 | 4 | 0 | 45.722 | 44.090 | 38.650 | 27.783 |
| 32 | 4 | 31 | 39.188 | 40.138 | 35.236 | 22.355 |
| 64 | 1 | 0 | 1.371 | 0.025 | 3.357 | 0.062 |
| 64 | 1 | 31 | 1.371 | 0.025 | 3.357 | 0.062 |
| 64 | 2 | 0 | 5.237 | 4.237 | 4.792 | 1.623 |
| 64 | 2 | 31 | 4.788 | 2.817 | 5.712 | 1.359 |
| 64 | 4 | 0 | 33.301 | 27.535 | 19.835 | 10.804 |
| 64 | 4 | 31 | 24.468 | 20.401 | 25.614 | 9.963 |
| 128 | 1 | 0 | 1.269 | 0.012 | 3.179 | 0.028 |
| 128 | 1 | 31 | 1.269 | 0.012 | 3.179 | 0.028 |
| 128 | 2 | 0 | 2.209 | 1.264 | 4.464 | 0.634 |
| 128 | 2 | 31 | 2.358 | 0.882 | 3.886 | 0.475 |
| 128 | 4 | 0 | 14.911 | 13.470 | 9.127 | 5.616 |
| 128 | 4 | 31 | 12.013 | 8.763 | 11.746 | 3.742 |

The compact fit reduces the aligned-moment error on the elongated ellipses in these runs. On circles the broader fit has the lower aligned-moment error. The comparison includes both orientations and all three resolutions.

## Coupled Hysing Case 2

Compare matched runs from 2.95 to 3 s with transported moments, aligned facet normals and donor momentum. Only the curvature fit radius in the moment branch changes. Values are absolute L1 area errors against each original contour.

| Cells per diameter | Reference | Full 5 × 5 (cm²) | Full 3 × 3 (cm²) | Skirt 5 × 5 (cm²) | Skirt 3 × 3 (cm²) |
|---:|---|---:|---:|---:|---:|
| 16 | TP2D | 233.3582 | 233.2928 | 71.5916 | 71.5872 |
| 16 | FreeLIFE | 260.7383 | 260.6408 | 58.6941 | 58.6714 |
| 16 | MooNMD | 188.5885 | 188.6236 | 58.3914 | 58.4356 |
| 32 | TP2D | 86.0964 | 86.0609 | 38.2808 | 38.2853 |
| 32 | FreeLIFE | 179.8514 | 180.1090 | 64.3318 | 64.4174 |
| 32 | MooNMD | 90.1681 | 90.1340 | 34.1381 | 34.1374 |
| 64 | TP2D | 52.1530 | 52.2575 | 29.1182 | 29.1205 |
| 64 | FreeLIFE | 158.6249 | 158.5986 | 58.6956 | 58.6102 |
| 64 | MooNMD | 99.1661 | 99.0682 | 28.7515 | 28.7546 |

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_ellipse_facet_curvature.py
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --aligned-moment-curvature --facet-radius 1
```


## Length-weighted frame for the quadratic facet fit

Use `csf_curvature="height_weighted_parabola"` to calculate curvature with a height graph where one exists. For the remaining cells the quadratic fit uses a 5 × 5 neighbourhood of reconstructed facets. In cell-scaled coordinates, a facet of length ℓ with midpoint at distance r from the target centre receives weight ℓ/(1+r²)². Normalize those weights to locate the frame origin and average its normal. Fit the parabola in this frame and blend its curvature with the existing facet-normal estimate using the squared length of the mean normal. Oppositely oriented normals reduce the weight of the parabolic estimate.

The table gives the arc-weighted relative L1 curvature error (%) against the integrated turning angle of a 4:1 ellipse at 31 degrees. Fractions use a 4096-vertex outline. Additional angles and axis ratios are included in the archive.

| Cells per side | Nearest-facet frame | Weighted frame |
|---:|---:|---:|
| 32 | 19.271 | 19.165 |
| 64 | 10.668 | 7.761 |
| 128 | 3.892 | 3.564 |

Improvements depend on orientation. At 64 cells and 60 degrees the relative error increases from 8.096% to 8.162%. The same 27 grid, orientation and axis-ratio combinations are available for both frames. The original TP2D left satellite polygon supplies a second reference. Across four resolutions and three offsets the weighted frame lowers the L1 error against the edge-distributed turning angle in 8 of 12 comparisons.

To check the capillary force, initialize a static disk with the area of the published TP2D left satellite and integrate for one capillary time. Compare the fitted pressure jump with σ/R. At 16 cells per parent diameter and a quarter-cell shift, the relative pressure error changes from −91.65% to −10.63% and peak parasitic speed falls from 0.03335 to 0.00508 m/s. On the same grid at zero shift the pressure error increases from +12.84% to +17.13%.

The paired Hysing runs use a half tank with reflected Youngs sidewalls and local material momentum symmetry. The field maxima are taken over the entire accepted history. If stability estimates diverge, the audit retains the first failed gate and advances both solutions within the smaller stability limit. Each group is interpolated at the last accepted time.

| Requested duration | Unit checks passed | Total pairs |
|---:|---:|---:|
| 0.5 s | 4 | 4 |
| 3 s | 2 | 4 |

[Ellipse arc comparisons](artifacts/leg_hysing/weighted_frame_ellipse.json) · [TP2D satellite polygon turning angles](artifacts/leg_hysing/weighted_frame_polygon.json) · [Static pressure and parasitic velocities](artifacts/leg_hysing/weighted_frame_laplace.json) · [Half-second unit audit](artifacts/leg_hysing/weighted_frame_units_half.json) · [Three-second audit](artifacts/leg_hysing/weighted_frame_units_three.json) · [Half-second external comparisons](artifacts/leg_hysing/weighted_frame_units_half_references.json) · [Three-second external comparisons](artifacts/leg_hysing/weighted_frame_units_three_references.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
ref=reference-ff/src/assets/files/bubble2
python scripts/verify_ellipse_facet_curvature.py --cells 32 64 128 --ratios 1 2 4 --angles 0 31 60 --weighted-frame > /tmp/frame-ellipse.json
python scripts/verify_hysing_satellite_curvature.py "$ref" --weighted-frame > /tmp/frame-polygon.json
python scripts/verify_hysing_fragment_equilibrium.py --native-directory "$ref" --cpd 16 32 64 --curvature height_parabola height_weighted_parabola > /tmp/frame-laplace.json
python - "$d" <<'CHECK'
import json
import sys
from pathlib import Path
from scripts.check_hysing_centroid_feedback import compare

for name in ("ellipse", "polygon", "laplace"):
    computed = Path(f"/tmp/frame-{name}.json")
    archived = Path(sys.argv[1]) / f"weighted_frame_{name}.json"
    compare(json.loads(computed.read_text()), json.loads(archived.read_text()))
CHECK
python scripts/verify_hysing_units.py --duration 3 --vof-scheme plic --exact-disc --material-momentum --curvature height_weighted_parabola --conservative-stress --harmonic-vertex --right-angle-sidewalls --symmetry-half-domain --plic-reflect-x-walls --material-right-symmetry --continue-on-step-mismatch --audit-fields --check-against "$d/weighted_frame_units_three.json" > /tmp/frame-units.json
python scripts/compare_hysing_shape_units.py /tmp/frame-units.json "$ref" --include-failed --check-against "$d/weighted_frame_units_three_references.json"
```

The unit driver writes the full report and returns exit code 1 on a numerical gate failure.


## Propagation of the curvature change through Case 2

Start from the same disk at rest, at 8, 16 and 32 cells per diameter. Keep both local mirror operators and the arithmetic pressure links fixed. Change only the parabola frame used outside valid height-function graphs. Each half tank selects its own stable time step and lands at 3 s. Compute rise-speed RMS on the union of the numerical and reference time knots over 0.01–3 s. Compare geometric overlap of the reflected PLIC gas with each original terminal outline over the tank and below y = 0.8125 m.

Each entry lists the nearest-facet baseline first, then the length-weighted frame.

| Cells/diameter | Independent group | Rise-speed RMS (mm/s) | Whole Jaccard | Skirt Jaccard |
|---:|---|---:|---:|---:|
| 8 | TP2D | 23.4075 / 23.0967 | 0.72757 / 0.73282 | 7.282e-05 / 0.034243 |
| 8 | FreeLIFE | 19.8190 / 20.0895 | 0.70987 / 0.72169 | 0.068376 / 0.11086 |
| 8 | MooNMD | 21.2110 / 21.0347 | 0.74457 / 0.73726 | 0.074609 / 0.047164 |
| 16 | TP2D | 5.7899 / 5.3377 | 0.89327 / 0.90009 | 0.21013 / 0.19706 |
| 16 | FreeLIFE | 4.9197 / 4.8307 | 0.84727 / 0.85285 | 0.01479 / 0.0088105 |
| 16 | MooNMD | 4.2175 / 3.9557 | 0.88879 / 0.89847 | 3.5918e-16 / 5.1171e-16 |
| 32 | TP2D | 1.9356 / 2.1009 | 0.93994 / 0.94601 | 1.5026e-15 / 0.03707 |
| 32 | FreeLIFE | 5.8574 / 6.2557 | 0.89756 / 0.90243 | 0.031712 / 0.027102 |
| 32 | MooNMD | 3.2283 / 3.6155 | 0.94234 / 0.94705 | 0.019799 / 0.00095931 |

[Weighted-frame accepted steps, reference hashes and polygon overlaps](artifacts/leg_hysing/weighted_frame_half_histories.json) · [Paired speed, shape, area and placement errors](artifacts/leg_hysing/weighted_frame_half_trajectory_comparison.json) · [Nearest-frame histories](artifacts/leg_hysing/half_tank_three_grid_case2.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for n in 8 16 32; do
  python scripts/verify_hysing_pressure_link_history.py reference-ff/src/assets/files/bubble2 --case 2 --cpd "$n" --end 3 --mirrored-half --terminal-shape --curvature height_weighted_parabola --check-against "$d/weighted_frame_half_histories.json" >/dev/null || exit 1
done
```


## Paired units in the full tank

Repeat the native SI and bubble-unit comparison without the half-domain symmetry restriction. Use the full-tank standard wall settings, exact disk, conservative stress, harmonic vertex viscosity and material momentum. Both frame variants use the same configuration and leave the local mirror operators disabled. Continue on the smaller physical time step if the stability estimates diverge, preserving the first failure in the report. The field discrepancy is the largest over the paired run. The terminal error compares the SI bubble rise speed with independent TP2D data at 3 s.

| Frame | Case | Cells/diameter | Unit gate passed | Max field velocity discrepancy (m/s) | Terminal speed − TP2D (mm/s) |
|---|---:|---:|---|---:|---:|
| nearest | 1 | 8 | False | 7.7002e-05 | -2.73245 |
| nearest | 1 | 16 | False | 3.7183e-05 | +2.25304 |
| nearest | 2 | 8 | True | 8.6293e-09 | -16.78532 |
| nearest | 2 | 16 | True | 3.8619e-08 | -6.29120 |
| weighted | 1 | 8 | False | 0.00038737 | +1.03899 |
| weighted | 1 | 16 | False | 5.1346e-07 | +2.12889 |
| weighted | 2 | 8 | True | 2.9766e-09 | +6.03229 |
| weighted | 2 | 16 | False | 4.3815e-07 | -7.41817 |

[Nearest-frame units](artifacts/leg_hysing/full_tank_nearest_frame_units.json) · [Nearest-frame references](artifacts/leg_hysing/full_tank_nearest_frame_references.json) · [Weighted-frame units](artifacts/leg_hysing/full_tank_weighted_frame_units.json) · [Weighted-frame references](artifacts/leg_hysing/full_tank_weighted_frame_references.json)

```sh
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_units.py --duration 3 --vof-scheme plic --exact-disc --material-momentum --curvature height_weighted_parabola --conservative-stress --harmonic-vertex --continue-on-step-mismatch --audit-fields --check-against "$d/full_tank_weighted_frame_units.json" > /tmp/full-frame-units.json
python scripts/compare_hysing_shape_units.py /tmp/full-frame-units.json reference-ff/src/assets/files/bubble2 --include-failed --check-against "$d/full_tank_weighted_frame_references.json"
```


## Finer full-tank Case 1 unit audit

Use the same full-tank setup above and repeat each curvature model at 24 and 32 cells per diameter. The unit driver accepts selected material cases and grid resolutions. Convert bubble-unit fields to SI before recording each maximum over the entire integration. Reference velocities below compare the SI terminal observable against TP2D. The full archives also give FreeLIFE and MooNMD.

| Frame | Cells/diameter | Steps | Time (s) | Unit gate | Peak phase discrepancy | Peak velocity discrepancy (m/s) | Terminal speed − TP2D (mm/s) |
|---|---:|---:|---:|---|---:|---:|---:|
| nearest | 8 | 151 | 3 | False | 4.2877e-05 | 7.7002e-05 | -2.7324 |
| nearest | 16 | 427 | 3 | False | 8.5511e-07 | 3.7183e-05 | +2.253 |
| nearest | 24 | 805 | 3 | False | 3.4762e-07 | 3.1656e-06 | +1.2153 |
| nearest | 32 | 1349 | 3 | False | 2.8054e-07 | 1.8045e-06 | +0.37342 |
| weighted | 8 | 151 | 3 | False | 7.68e-05 | 0.00038737 | +1.039 |
| weighted | 16 | 427 | 3 | False | 2.8482e-08 | 5.1346e-07 | +2.1289 |
| weighted | 24 | 805 | 3 | False | 6.7406e-08 | 3.6034e-07 | +1.2239 |
| weighted | 32 | 1349 | 3 | False | 5.9378e-08 | 3.4272e-07 | +0.40229 |

[Eight combinations and their first field crossings](artifacts/leg_hysing/case1_full_frame_unit_grids.json) · [Fine nearest-frame audit](artifacts/leg_hysing/fine_case1_nearest_units.json) · [Fine weighted-frame audit](artifacts/leg_hysing/fine_case1_weighted_units.json) · [Nearest-frame references](artifacts/leg_hysing/fine_case1_nearest_references.json) · [Weighted-frame references](artifacts/leg_hysing/fine_case1_weighted_references.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_units.py --cases 1 --cells-per-diameter 24 32 --duration 3 --vof-scheme plic --exact-disc --material-momentum --curvature height_weighted_parabola --conservative-stress --harmonic-vertex --continue-on-step-mismatch --audit-fields --check-against "$d/fine_case1_weighted_units.json" > /tmp/fine-frame.json
python scripts/compare_hysing_shape_units.py /tmp/fine-frame.json reference-ff/src/assets/files/bubble2 --include-failed --check-against "$d/fine_case1_weighted_references.json"
```


## Full-tank Case 1 at 48 cells per diameter

On a 96 × 192 grid, integrate the same two full-tank curvature models from rest to 3 s. The 0.01–3 s RMS comparison integrates the piecewise-linear signal difference over both sets of time knots. The terminal overlap uses the original reference polygons and reconstructed gas polygons. Independently repeat the native integration in the SI/explicit-unit driver (0.5 m, 0.5 m/s, 1024 kg/m³) and check the terminal observables and the number of accepted steps.

| Curvature | Group | Steps | Speed RMS (mm/s) | Terminal speed error (mm/s) | Centroid RMS (mm) | Full-domain Jaccard |
|---|---|---:|---:|---:|---:|---:|
| height_parabola | TP2D | 2894 | 0.55952 | +0.26147 | 1.1576 | 0.983254 |
| height_parabola | FreeLIFE | 2894 | 0.43657 | -0.043772 | 2.0056 | 0.975506 |
| height_parabola | MooNMD | 2894 | 0.55273 | +0.25619 | 0.87784 | 0.985317 |
| height_weighted_parabola | TP2D | 2894 | 0.55804 | +0.26426 | 1.1544 | 0.983304 |
| height_weighted_parabola | FreeLIFE | 2894 | 0.43692 | -0.040979 | 2.0024 | 0.975552 |
| height_weighted_parabola | MooNMD | 2894 | 0.55124 | +0.25898 | 0.87461 | 0.985367 |

[Trajectory and original reference hashes](artifacts/leg_hysing/case1_full48_trajectories.json) · [Error table](artifacts/leg_hysing/case1_full48_errors.json) · [Nearest-frame unit check](artifacts/leg_hysing/case1_full48_height_parabola_unit_pairs.json) · [Weighted-frame unit check](artifacts/leg_hysing/case1_full48_height_weighted_parabola_unit_pairs.json).

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for frame in height_parabola height_weighted_parabola; do
  python scripts/verify_hysing_pressure_link_history.py reference-ff/src/assets/files/bubble2 --case 1 --cpd 48 --end 3 --terminal-shape --curvature "$frame" --check-against "$d/case1_full48_trajectories.json" >/dev/null || exit 1
  python scripts/verify_hysing_units.py --cases 1 --cells-per-diameter 48 --unit-scales .5 .5 1024 --duration 3 --vof-scheme plic --exact-disc --material-momentum --curvature "$frame" --conservative-stress --harmonic-vertex --continue-on-step-mismatch --audit-fields --check-against "$d/case1_full48_${frame}_unit_pairs.json" >/dev/null || exit 1
done
```
