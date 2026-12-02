# Where the Case 2 skirt drains between 2.5 and 3 seconds

With standard divergence curvature, the 32-cell grid exports an extra 0.004665 m² through the top of the two donor boxes and 0.001876 m² through their inward sides relative to the 16-cell grid. The largest upward differences occur between 2.6 and 2.8 s. The largest inward difference occurs earlier, between 2.5 and 2.6 s. The boxes span 0.125–0.25 m from either sidewall and y = 0.8125–0.9375 m. [Control-volume definition and independent endpoint inventories](HYSING-DONOR-BAND.md)

| Nominal interval (s) | Additional upward export (10⁻³ m²) | Additional inward export (10⁻³ m²) |
|---|---:|---:|
| 2.5–2.6 | −0.189 | +1.484 |
| 2.6–2.7 | +3.540 | +0.487 |
| 2.7–2.8 | +2.907 | −0.096 |
| 2.8–2.9 | −0.979 | <0.001 |
| 2.9–3.0 | −0.614 | <0.001 |

Summing mirror-image faces and comparing the same 0.03125 m wide segments on both grids gives the following net exports. The highest inward segment accounts for 93.2% of the total inward difference. Along the upper boundary the second and fourth segments contribute comparably, while segment three offsets much of their excess.

| Distance from nearer wall (m) | Additional upward export (10⁻³ m²) | Height on inward side (m) | Additional inward export (10⁻³ m²) |
|---|---:|---|---:|
| 0.12500–0.15625 | <0.001 | 0.81250–0.84375 | <0.001 |
| 0.15625–0.18750 | +3.625 | 0.84375–0.87500 | −0.056 |
| 0.18750–0.21875 | −2.575 | 0.87500–0.90625 | +0.184 |
| 0.21875–0.25000 | +3.615 | 0.90625–0.93750 | +1.748 |

The solver lands exactly at 1, 1.5, 2, 2.5 and 3 s to reproduce the previous donor budget. Intermediate observations use the first accepted step at or after each requested time. Individual face totals reproduce the control-volume transfers within 4e−18 m². Summing the five windows recovers the earlier half-second transfers within 3e−17 m². Each window closes within 1e−17 m² across both grids and curvature choices. The Hysing reference data supply final contours and global trajectories. They supply no time-resolved fluxes across these particular faces. [Nominal per-face measurements, actual times and matched-grid references](artifacts/leg_hysing/late_drainage_divergence.json)

## Satellite position and curvature sensitivity

At 2.5 s the nominal 32-cell 0.5 contour is a single gas loop. By 2.6001 s two satellites appear. At 2.7000 s there are four, including a pair near y = 0.6168 m. At 3 s the surviving contours have centroids near (0.1798, 0.6645) and (0.8202, 0.6645) m. Their offsets from the same-side TP2D reference centroids, sampled on the identical grid, are 0.0555 and 0.0552 m. Their areas are only 0.16% of the corresponding reference loop areas. Observations count loops at specified times and do not establish material continuity between them.

In a controlled branch only the numerical curvature estimator switches to facet normals at 2.5 s. Both variants start from identical fields and retain the specified physical surface tension of 1.96 N/m. By 3 s the left loop recovers 15.0% of the sampled TP2D area, the right loop 0.69%. Their centroid offsets grow to 0.0838 and 0.1039 m. The unequal sizes in a symmetric physical case also warrant testing sensitivity to perturbations. Earlier experiments applied facet curvature throughout the rise and used different forced observation times. These late-branch measurements isolate a different intervention. [Late-switch trajectories, individual loops and both sides of each face](artifacts/leg_hysing/late_drainage_facet_normal.json) · [Curvature throughout the rise](HYSING-FACET-NORMAL.md)

| Endpoint, 32 cells per diameter | TP2D | FreeLIFE | MooNMD |
|---|---:|---:|---:|
| Donor-box Jaccard, nominal | 0.2747 | 0.0326 | 0.0260 |
| Donor-box Jaccard, late facet | 0.2292 | 0.0911 | 0.0343 |
| Gas below y = 0.8125 m, Jaccard, nominal | 0.000024 | 0.0438 | 0.1955 |
| Gas below y = 0.8125 m, Jaccard, late facet | 0.00219 | 0.0346 | 0.1305 |

Jaccard is the sum of the per-cell minimum gas fraction divided by the sum of the maxima, using independently integrated reference outlines. Even when the late change retains larger satellites, very little of the TP2D skirt coincides with the simulated gas. Across groups, the spatial ranking depends on the region and reference. No default curvature change follows from this comparison. [Independent contour provenance](artifacts/leg_hysing/hysing_shape_reference.json) · [Analytic control on transport through adjacent faces](HYSING-CORNER-TRANSPORT.md)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_late_drainage.py /path/to/lethe --late-curvature divergence
python scripts/verify_hysing_late_drainage.py /path/to/lethe --late-curvature facet_normal
```

## Replaying transport on the coupled velocities

The passive fields start from the coupled liquid fraction at 2.5 s. Before each update they receive the step-start projected MAC velocity and the accepted time step from the nominal run. Repeating the coupled reconstruction and sweep order reproduces every cell exactly on all 501 coarse and 1994 fine steps. Two other fields evolve on the same velocity history. One reverses which axis goes first in each alternating sweep. The other uses ELVIRA normal reconstruction in the usual sweep order. Neither passive field feeds its density or capillary force back to the velocity.

| Grid and quantity at 3 s | Coupled control | Reversed sweep order | ELVIRA, prescribed velocity |
|---|---:|---:|---:|
| 16-cell TP2D skirt Jaccard | 0.023641 | 0.023640 | 0.028465 |
| 32-cell TP2D skirt Jaccard | 0.0000243 | 0.0000243 | 0.064342 |
| 32-cell TP2D skirt L1 (m²) | 0.003451 | 0.003451 | 0.003036 |
| 32-cell FreeLIFE skirt Jaccard | 0.043816 | 0.043801 | 0.019012 |
| 32-cell MooNMD skirt Jaccard | 0.195478 | 0.195508 | 0.141125 |

Reversing the order changes the nominal fine-grid satellite height by about 5 µm. ELVIRA increases each detached loop from 1.36×10⁻⁶ to 2.81×10⁻⁵ m² and raises its centroid from 0.6645 to 0.6954 m. The matched-grid TP2D satellite centroids are near 0.6146 m. Gas-fraction overlap with TP2D increases even as the detached contour locations move farther away. On the finer grid, the three passive variants conserve the same total gas area to within 2×10⁻¹⁶ m² of one another. [Passive comparisons against all three independent outlines](artifacts/leg_hysing/late_velocity_replay.json)

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/verify_hysing_velocity_replay.py /path/to/lethe
```

## Restoring momentum feedback with the late ELVIRA reconstruction

The third coupled branch uses the nominal solver through 2.5 s, then switches only the PLIC reconstruction to ELVIRA. The new phase fluxes transport mass and momentum, and the new fractions feed the material, capillary and projection updates. At 32 cells per diameter the TP2D skirt Jaccard falls from 0.06434 in the prescribed-velocity ELVIRA replay to 0.01810 with feedback. The corresponding references for FreeLIFE and MooNMD give 0.05619 and 0.16704 with feedback. At 16 cells these three coupled overlaps are 0.02922, 0.13185 and 0.21568.

On the 32-cell coupled branch the two satellite loops each enclose 2.92×10⁻⁶ m² at 3 s, about 0.35% of the same-side TP2D reference on this mesh. Both centroids lie at y = 0.60165 m. Relative to TP2D the global centroid height error decreases from +0.00743 to +0.00728 m and the terminal rise-speed error decreases from +0.00329 to +0.00291 m/s. The centroid comparison uses the published value at 3.0 s. The speed comparison interpolates between the last two solver observations to the published 2.999 s sample. No detached 0.5 loop is visible at the 2.8 and 2.9 s observations on this branch. This intermittent loss of the resolved contour and the large area deficit motivate a 64-cell refinement with the same physical boxes, times, curvature and independent references. [Coupled ELVIRA results](artifacts/leg_hysing/late_drainage_elvira.json) · [Published observable samples](artifacts/leg_hysing/hysing_trajectory_reference.json)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_late_drainage.py /path/to/lethe --late-reconstruction elvira
python scripts/verify_hysing_late_drainage.py /path/to/lethe --cpd 64
```

## Initial bubble area and the surviving satellites

A further pair of runs replaces the 4 × 4 subcell count in each initial cell with the disk–rectangle intersection area. Both branches use AMG, PLIC mass and momentum transport, harmonic vertex viscosity, Youngs normals and divergence curvature throughout. At 32 cells per initial diameter the sampled gas area exceeds π/16 m² by 0.000367 m² (0.187%). The absolute cellwise differences sum to 0.000743 m². Integration recovers π/16 m² to floating-point precision on both meshes. [Initial cell-fraction errors and paired endpoints](artifacts/leg_hysing/late_initialization_comparison.json)

| Grid and initialization | Number of detached 0.5 loops at 3 s | TP2D skirt Jaccard | FreeLIFE skirt Jaccard | MooNMD skirt Jaccard | TP2D centroid error at 3 s (m) |
|---|---:|---:|---:|---:|---:|
| 16 sampled | 4 | 0.02364 | 0.10718 | 0.21190 | +0.00940 |
| 16 integrated | 4 | 0.00659 | 0.09827 | 0.21344 | +0.00867 |
| 32 sampled | 2 | 0.0000243 | 0.04382 | 0.19548 | +0.00743 |
| 32 integrated | 4 | 0.03483 | 0.08067 | 0.13723 | +0.00794 |

At 32 cells, integrated initialization produces a pair at y = 0.60361 m with area 0.00003147 m² each and a smaller pair at y = 0.66405 m. The larger pair recovers 3.75–3.78% of the same-grid TP2D areas, with the centroids about 0.011 m below the corresponding reference heights. The sampled initialization leaves only a pair at y = 0.66446 m. Exact initial volume therefore has a measurable effect on fragment formation. A large area deficit remains, and the two grids give different rankings against the independent shapes. [Integrated initialization, timelines and fluxes](artifacts/leg_hysing/late_drainage_exact_disc.json) · [Sampled control](artifacts/leg_hysing/late_drainage_amg.json)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_late_drainage.py /path/to/lethe --pressure-preconditioner amg > sampled.json
python scripts/verify_hysing_late_drainage.py /path/to/lethe --pressure-preconditioner amg --exact-disc > integrated.json
python scripts/compare_hysing_initialization.py sampled.json integrated.json
```

## Refinement to 64 cells per initial diameter

With sampled initialization and AMG, the 128 × 256 mesh reaches 3 s at centroid height 1.142108 m, with rise velocity 0.219137 m/s. Relative to TP2D, the height discrepancy falls from +0.00743 m at 32 cells to +0.00411 m at 64. The rise-speed discrepancy falls from +0.00329 to +0.00214 m/s at the independent 2.999 s sample. The 64-cell solution has one main gas contour at each of the six observations from 2.5 s to 3 s. The 32-cell solution retains two satellites at 3 s. On the 64-cell grid the TP2D outline resolves two satellites of approximately 0.000975 m² each. Whole-domain gas drift at 64 cells is +3.14 × 10⁻¹⁴ m². The largest absolute residual of the five donor-band budgets is 1.90 × 10⁻¹⁷ m².

| 64-cell sampled disk versus | Whole geometric Jaccard | Skirt geometric Jaccard |
|---|---:|---:|
| TP2D | 0.97133 | < 1e-12 |
| FreeLIFE | 0.92041 | < 1e-12 |
| MooNMD | 0.93886 | 0.000190 |

The endpoint phase field was replayed independently from the 2.5 s checkpoint. Its cell-average centroid and all three cell-average skirt overlaps reproduce the recorded coupled diagnostics to within 1e-10 m and 1e-9 respectively. The reconstructed-field comparisons intersect the final PLIC gas directly with the published polygons. The resolved breakup remains an open benchmark gap. [64-cell polygon intersections](artifacts/leg_hysing/geometric_terminal_64_sampled.json) · [16-, 32- and 64-cell donor budgets and matched-space flux differences](artifacts/leg_hysing/late_drainage_amg.json)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_late_drainage.py /path/to/lethe --cpd 16 32 64 --pressure-preconditioner amg
python scripts/verify_hysing_geometric_overlap.py /path/to/lethe --cpd 64 --pressure-preconditioner amg
```

The 64-cell integrated-disk repeat reaches 3 s at 1.141890 m and 0.219110 m/s. There is one gas contour at each of the same six observations. The TP2D discrepancies are +0.003890 m and +0.002111 m/s. Skirt geometric Jaccard is below 1e-12 against TP2D and FreeLIFE, and 0.000181 against MooNMD. The area drift is +3.17 × 10⁻¹⁴ m². The initialization change fails to recover the satellites on this grid. The 32-cell mesh produced two satellites with sampling and four with integration. Reproduce by adding `--exact-disc` to both 64-cell commands above. [Integrated terminal overlaps](artifacts/leg_hysing/geometric_terminal_64_exact.json) · [Integrated donor budgets](artifacts/leg_hysing/late_drainage_exact_disc.json) · [Paired disk and trajectory errors on three grids](artifacts/leg_hysing/late_initialization_comparison.json)

The [controlled spatial and time-step comparisons](HYSING-TRANSPORT-REFINEMENT.md) quantify the gas retained by coarse PLIC transport on the same fine velocity field and the effect of halving the final adaptive time step.
