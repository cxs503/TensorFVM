# Hysing terminal circularity on the observation grid

The original FeatFlow segment files supply a known interface for each group and case. Integrate their polygon interiors over each finite-volume cell and extract the cell-centred half-fraction contour with the solver's usual diagnostic. Circularity is calculated as `2 sqrt(π A) / P` using the gas area A and total interface length P. Every disconnected component contributes to the polygon perimeter. This control involves no time integration.

The signed biases are the grid circularity minus the polygon circularity at the indicated cells per parent diameter. The source history and polygon columns are independent readings at the terminal time. The last column counts the grid contours and original polygons at 64 cells per diameter. [Machine-readable measurements](artifacts/leg_hysing/featflow_grid_observations.json)

| Case | Group | History at 3 s | Polygon | Bias at 16 | Bias at 32 | Bias at 64 | Bias at 128 | Contours at 64 / original |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | TP2D | 0.92065 | 0.92064 | +0.00023 | -0.00160 | -0.00244 | -0.00198 | 1 / 1 |
| 1 | FreeLIFE | 0.92016 | 0.92015 | -0.00005 | -0.00190 | -0.00221 | -0.00196 | 1 / 1 |
| 1 | MooNMD | 0.92071 | 0.92078 | +0.00027 | -0.00148 | -0.00242 | -0.00203 | 1 / 1 |
| 2 | TP2D | 0.71462 | 0.71462 | +0.07486 | +0.03028 | +0.01915 | +0.01380 | 3 / 6 |
| 2 | FreeLIFE | 0.46471 | 0.46440 | +0.39924 | +0.09943 | +0.03520 | +0.01260 | 5 / 4 |
| 2 | MooNMD | 0.51437 | 0.51432 | +0.31551 | +0.22536 | +0.08440 | +0.00874 | 3 / 1 |

At 64 cells per diameter the Case 2 TP2D reference retains three of six loops after cell averaging and contour extraction. A continuous MooNMD interface yields three measured loops. Thin connections can disappear under this measurement. The same mesh resolves the single Case 1 interface for all three groups with a circularity bias below 0.0025 in magnitude.

The 64-cell Case 2 donor solution has circularity 0.84409 and one measured contour at 3 s. Comparing that value with the original shapes observed on the identical grid leaves signed differences of +0.11032 (TP2D), +0.34450 (FreeLIFE) and +0.24538 (MooNMD). Thus a substantial terminal deformation error remains after applying the same observation procedure. Only the terminal shapes are available for this control. [Solver snapshots and reference histories](artifacts/leg_hysing/featflow_validation.json)

## Reference-grid refinement

At 512 cells per diameter, exact cell averaging and half-fraction extraction recover five of the six original TP2D loops in Case 2. The FreeLIFE and MooNMD contour counts agree with the original shapes at 256 and 512. Their circularity biases at 512 are +0.00148 and −0.00077, respectively.

| Case | Group | Bias at 256 | Grid / original loops | Bias at 512 | Grid / original loops |
|---:|---|---:|---:|---:|---:|
| 1 | TP2D | -0.00222 | 1 / 1 | -0.00215 | 1 / 1 |
| 1 | FreeLIFE | -0.00214 | 1 / 1 | -0.00223 | 1 / 1 |
| 1 | MooNMD | -0.00210 | 1 / 1 | -0.00219 | 1 / 1 |
| 2 | TP2D | +0.00934 | 4 / 6 | +0.00419 | 5 / 6 |
| 2 | FreeLIFE | +0.00419 | 4 / 4 | +0.00148 | 4 / 4 |
| 2 | MooNMD | -0.00064 | 1 / 1 | -0.00077 | 1 / 1 |

## Reproduction

Use the pinned source directory in the [original data comparison](HYSING-FEATFLOW.md).

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for c in 1 2; do
  python scripts/verify_hysing_featflow.py "$FEATFLOW" --reference-grid-case "$c" --cpd 16 32 64 128 256 512
done
```

## Native time extrema and like-for-like terminal circularity

Examine ten archived simulations of the full Case 1 tank and mirrored Case 2 tank. Use the complete accepted time histories from 0.01 to 3 s. Measure each speed peak on the solver clock, then sample its piecewise-linear interpolant at the reference times and measure the peak again. Include linearly interpolated window boundaries on both clocks. Case 2 separates its two speed peaks at 1.5 s. Minimum circularity uses the full time window. Tied extrema use the earliest sample.

At 48 cells per diameter in Case 2, the arithmetic pressure link gives the following second rise-speed peak differences. Signed values use solver minus reference; the resampling column uses the same solver trajectory on the reference clock minus its native peak.

| Group | Native peak time difference (ms) | Native peak speed difference (mm/s) | Resampling change (mm/s) |
|---|---:|---:|---:|
| TP2D | −29.87 | −3.093 | −0.000406 |
| FreeLIFE | +56.27 | −3.701 | −0.000568 |
| MooNMD | −19.35 | +0.985 | −0.029132 |

For the same run, the reported terminal circularity is 0.850529. The solver applies one four-neighbour smoothing pass to the gas fraction and averages to cell corners before marching squares. The earlier reference-grid table extracts the raw cell-centred 0.5 contour. To compare identical measurements, integrate each published polygon into the same finite-volume grid and apply both observers. The matched difference is the solver circularity minus the reference measured with the production observer.

| Group | Published series at 3 s | Polygon | Raw grid contour | Production observer | Matched difference |
|---|---:|---:|---:|---:|---:|
| TP2D | 0.714621 | 0.714621 | 0.734981 | 0.765957 | +0.084572 |
| FreeLIFE | 0.464708 | 0.464398 | 0.528221 | 0.732619 | +0.117910 |
| MooNMD | 0.514370 | 0.514316 | 0.707430 | 0.833024 | +0.017505 |

The matched difference, production-observer bias relative to the polygon, and polygon minus published series sum to the archived end-time error. This spatial comparison uses only the 3 s polygons. The 48-cell speed differences above persist on matched clocks.

The circularity is dimensionless. A fixed perimeter cutoff used to return zero for all three Case 2 polygons when the computational length unit was 2⁴⁸ m. Testing for a zero contour length now reproduces the SI circularities exactly at that scale. [Original unit failure](artifacts/leg_hysing/terminal_circularity_length_before.json) · [Ten trajectories and all event times](artifacts/leg_hysing/peak_sampling_48.json) · [Three-term terminal comparisons](artifacts/leg_hysing/terminal_observer_48.json)

From the repository root, use the pinned reference checkout described above:

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
ref=reference-ff/src/assets/files/bubble2
files=("$d/case1_full48_trajectories.json" "$d/case1_finite_link48_history.json" "$d/half_tank_three_grid_case2.json" "$d/half_tank_case2_24.json" "$d/half_tank_case2_48.json" "$d/half_tank_case2_finite24_32.json")
python scripts/compare_hysing_peak_sampling.py "$ref" "${files[@]}" --check-against "$d/peak_sampling_48.json"
python scripts/compare_hysing_terminal_observer.py "$ref" "${files[@]}" --check-against "$d/terminal_observer_48.json"
python -m pytest -q tests/test_hysing_peak_sampling.py
```

## Case 2 circularity at every accepted step

The bubble starts from rest in the mirrored half tank. Both observers see the same reconstructed full-tank liquid fractions. The raw observer sums the lengths of all cell-centred 0.5 contours. The production observer smooths the fractions before measuring the perimeter. Both use the conserved gas area in the numerator. Time is in seconds and circularity is dimensionless. The two independent replays reproduced every previous accepted time, production observation and terminal shape metric exactly.

| Cells per diameter | Steps | Raw minimum (time in s) | Production minimum (time in s) | Reference group | Raw history RMS | Production history RMS |
|---:|---:|---:|---:|---|---:|---:|
| 8 | 751 | 0.629450 (3.0000) | 0.810735 (1.6035) | TP2D | 0.081986 | 0.221490 |
| 8 | 751 | 0.629450 (3.0000) | 0.810735 (1.6035) | FreeLIFE | 0.122828 | 0.284081 |
| 8 | 751 | 0.629450 (3.0000) | 0.810735 (1.6035) | MooNMD | 0.098928 | 0.258551 |
| 16 | 2962 | 0.636124 (2.0865) | 0.753235 (1.8110) | TP2D | 0.056484 | 0.129215 |
| 16 | 2962 | 0.636124 (2.0865) | 0.753235 (1.8110) | FreeLIFE | 0.110742 | 0.191753 |
| 16 | 2962 | 0.636124 (2.0865) | 0.753235 (1.8110) | MooNMD | 0.087372 | 0.166327 |

On the eight-cell grid the production terminal value exceeds unity (1.06756). The conserved numerator uses the volume fractions while the smoothed perimeter belongs to a different outline, so the isoperimetric bound for a single geometric shape does not apply to that measurement.

RMS integrates piecewise-linear differences over 0.01–3 s. Each group supplies a scalar time history and a terminal polygon. Only the terminal polygon supports remeasuring the reference with both operators. The [summary](artifacts/leg_hysing/paired_contour_minima.json) records terminal differences under matched observation, group-specific minima and the largest count of raw gas loops. The [trajectories](artifacts/leg_hysing/paired_contour_histories.json) retain the perimeter in metres and loop counts at every step.

From the repository root with the pinned FeatFlow checkout:

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
ref=reference-ff/src/assets/files/bubble2
for n in 8 16; do
  python scripts/verify_hysing_pressure_link_history.py "$ref" --case 2 --cpd "$n" --end 3 --mirrored-half --terminal-shape --raw-contours --check-against "$d/paired_contour_histories.json" > /dev/null || exit 1
done
python scripts/compare_hysing_contour_minima.py "$ref" "$d/paired_contour_histories.json" --check-against "$d/paired_contour_minima.json"
```
