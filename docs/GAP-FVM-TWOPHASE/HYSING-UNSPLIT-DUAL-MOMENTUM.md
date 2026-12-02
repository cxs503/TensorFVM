# Unsplit momentum transport and Hysing Case 2 breakup

Select `TwoPhaseConfig(momentum_advection_scheme="plic_unsplit_fct", vof_scheme="plic")` with momentum advection enabled, or pass `unsplit_momentum=True` to the Hysing factory. Both MAC components use dual mass fluxes averaged from the same PLIC face transfers as the phase transport. Start with donor transport, predict transverse velocity change over half a step, and limit the interior face corrections against each cell's shared two-direction momentum budget. Each accepted correction transfers equal and opposite momentum. The bounds assume a bounded low-order donor step. Outer dual faces retain their donor treatment.

## Exact material transport

A compact cosine pulse translates across a unit square for 0.13 time units. The prescribed density is constant along each trajectory. A streamfunction supplies integrated mass fluxes and independent Gauss quadrature supplies the exact density-weighted staggered observations. The relative L1 error weights each dual cell by mass. At density ratio 1000, the x-face velocity gives the following percentages. [All 36 combinations of angle, grid, density and MAC placement](artifacts/leg_hysing/md-fct-transport.json)

| Cells per side | Angle | Donor | Axis-corrected | Unsplit |
|---:|---:|---:|---:|---:|
| 24 | 31° | 59.93 | 34.75 | 27.73 |
| 48 | 31° | 39.91 | 19.18 | 12.32 |
| 96 | 31° | 23.35 | 8.33 | 3.60 |
| 96 | −42° | 28.94 | 10.60 | 4.74 |
| 48 | 0° | 23.85 | 7.52 | 8.15 |

The largest change in the reference when increasing quadrature order from 4 to 8 was 1.60e−6 in velocity. Hysing Cases 1 and 2 on 8 and 16 cells per diameter also ran from rest to 0.1 s in SI and bubble units using the installed solver path. Across all four cases the largest discrepancies were 5.82e−14 in liquid fraction, 1.65e−12 m/s in velocity and 8.09e−9 Pa in pressure. [Unit conversion results](artifacts/leg_hysing/native-md-units.json)

## Breakup on a common time grid

Branch from the same Hysing Case 2 state at 2 s with 16 cells across the initial diameter. In each pair the two experimental branches share every time step, aligned moment curvature, matched capillary work and the same phase-moment transport. Compare the 3 s gas fields with the three published polygon sets. Each table entry is a spatial integral of absolute gas-fraction error in cm². The two separate runs use slightly different adaptive time grids. [Donor versus axis correction, including event brackets](artifacts/leg_hysing/corrected_momentum_history_16.json) · [Axis correction versus unsplit, including event brackets](artifacts/leg_hysing/unsplit_momentum_history_16.json)

| Pair | Scheme | Steps | TP2D | FreeLIFE | MooNMD | TP2D skirt |
|---|---|---:|---:|---:|---:|---:|
| 1 | Donor | 57 | 316.91 | 323.99 | 283.82 | 85.54 |
| 1 | Axis-corrected | 57 | 241.99 | 280.91 | 203.62 | 71.61 |
| 2 | Axis-corrected | 58 | 242.06 | 281.93 | 204.10 | 71.30 |
| 2 | Unsplit | 58 | 237.91 | 286.80 | 203.70 | 69.65 |

In pair 1 the difference between the two gas fields first exceeded one cell area between 2.1081 and 2.1241 s. The methods first disagreed on satellite presence at gas fraction 0.5 between 2.1936 and 2.2107 s. A cell here spans 31.25 mm. When both methods detected a satellite, its centroid first differed by at least one cell between 2.3006 and 2.3181 s on both sides. These brackets describe the numerical observations. The published polygons supply terminal reference positions.

In pair 2 the whole-field discrepancy first exceeded one cell area between 2.2446 and 2.2622 s. At half fraction, unsplit correction reduced the left satellite's vertical offset from +41.03 to +39.77 mm while increasing its area from 135.58% to 138.61% of TP2D. The right satellite followed the same pattern. FreeLIFE whole-field error also increased. The coarse breakup result supports retaining both discretizations for refinement.

## Area lost through the observation threshold

Integrate each labelled TP2D terminal polygon separately into the same finite-volume mesh. Integrate the union to obtain exact fractions and centred first moments. Apply the solver's four-neighbour threshold observation to the union, then count where the original satellite gas went. For the left satellite the following percentages of its native area lie below threshold. All the remaining satellite gas belongs to the selected left component. The integrations also identify gas absorbed into the parent component or attributed to another detached component. [Both satellites and their sampled centroids](artifacts/leg_hysing/tp2d_satellite_sampling.json)

| Cells per diameter | Gas fraction 0.1 | Gas fraction 0.5 |
|---:|---:|---:|
| 16 | 7.17% | 25.48% |
| 32 | 3.12% | 11.21% |
| 64 | 0.65% | 7.94% |
| 128 | 0.44% | 4.17% |

At 16 cells per diameter the half-fraction observation shifts the reference left centroid down by 4.14 mm. The unsplit numerical satellite has 138.61% of the native polygon area and 186.00% of the identically sampled reference area. Its vertical offset increases from +39.77 mm to +43.92 mm when using the sampled reference. The measured sampling bias therefore increases the inferred oversizing and upward displacement on this grid.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_unsplit_dual_transport.py
python scripts/verify_hysing_satellite_sampling.py "$FEATFLOW"
python scripts/verify_hysing_units.py --vof-scheme plic --unsplit-momentum --conservative-stress --harmonic-vertex --implicit-viscosity --duration .1
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2 --aligned-moment-curvature --match-work --paired-momentum > donor.json
python scripts/compare_hysing_momentum_history.py donor.json
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2 --aligned-moment-curvature --match-work --paired-momentum --corrected-momentum --multidimensional-momentum > unsplit.json
python scripts/compare_hysing_momentum_history.py unsplit.json
```

Set `FEATFLOW` to the benchmark checkout accepted by the feedback driver. Each comparison records the source revision and SHA-256 digests of the reference files. [Pinned FeatFlow Case 2 data](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

## Adaptive-step refinement from 2 s

The donor and axis-corrected branches also ran independently with their own accepted timesteps, each sharing steps with its force controls. The 16-cell runs straddled a phase-moment repair implementation update. The common-step 16-cell controls above test the same trend in one execution. Areas below use native TP2D polygons. [16-cell histories](artifacts/leg_hysing/separate_momentum_history_16.json) · [32-cell histories](artifacts/leg_hysing/separate_momentum_history_32.json)

| Cells per diameter | Momentum | Steps | TP2D full L1 (cm²) | Left satellite area (% of TP2D) | Left vertical offset (mm) |
|---:|---|---:|---:|---:|---:|
| 16 | Donor | 52 | 317.84 | 178.83 | +56.84 |
| 16 | Axis-corrected | 57 | 242.44 | 135.49 | +41.19 |
| 32 | Donor | 121 | 164.06 | 45.99 | +27.12 |
| 32 | Axis-corrected | 118 | 130.98 | 16.60 | +17.68 |

The axis correction lowered the full-field error against all three references on each mesh. On the 32-cell mesh it moved the satellite centroid closer vertically while reducing its half-fraction area farther below the reference. The earlier TP2D sampling control retained 88.79% of the true left satellite at the same 32-cell threshold. The observed numerical area remains substantially smaller after matching the observation grid.

### Unsplit correction on 32 cells per diameter

On 118 identical steps from 2 to 3 s, the two momentum treatments first differ by at least one cell area between 2.1675 and 2.1754 s. The unsplit treatment reduces full and skirt L1 against all three groups. At half fraction the unsplit left satellite has 28.66% of the native TP2D area with a vertical offset of +17.98 mm. The right one has 16.03% and +17.56 mm. On the corresponding 16-cell paired run the two satellites exceeded the native reference areas by about 39%. [Paired 32-cell histories and reference digests](artifacts/leg_hysing/unsplit_momentum_history_32.json)

| Momentum | TP2D L1 (cm²) | FreeLIFE L1 (cm²) | MooNMD L1 (cm²) | TP2D skirt L1 (cm²) |
|---|---:|---:|---:|---:|
| Axis-corrected | 131.85 | 190.32 | 122.49 | 30.67 |
| Unsplit | 127.71 | 184.37 | 122.47 | 29.11 |

The separate donor/axis-corrected pair completed 121 common steps on the same 32-cell grid. The integrated field difference first reached one cell area between 2.0649 and 2.0716 s. Axis correction lowered TP2D full L1 from 164.84 to 130.56 cm², FreeLIFE from 209.00 to 189.16 cm², and MooNMD from 135.02 to 122.08 cm². Left and right satellite vertical offsets changed from +24.82/+27.58 to +17.67/+17.72 mm. Their half-fraction areas changed from 33.20%/47.76% to 16.88%/16.58% of the native TP2D areas. [Synchronized 32-cell donor and axis-corrected histories](artifacts/leg_hysing/corrected_momentum_history_32.json)
