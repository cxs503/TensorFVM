# Matched surface-force branches from before the reported breakup

Branch from the standard Hysing Case 2 calculation at 2.0 s. The prior 64-grid half-fraction contour first showed a detached gas loop at a sampled 2.152 s. Advance four copies to 3 s on the same adaptive time grid. The PLIC/FCT and PLIC donor baselines identify the effect of the momentum switch. Both moment branches use transported and repaired cell moments, donor momentum and aligned capillary facets; the matched branch additionally corrects the affine work. Sample all states after every accepted step. [Earlier 64-grid satellite episodes](HYSING-SATELLITE-EPISODES.md) · [Measurements, source hashes and compact history](artifacts/leg_hysing/prebreak_paired_forces.json)

| Cells per diameter | Solver branch | Steps | TP2D area L1 (cm²) | TP2D skirt L1 (cm²) | Skirt Jaccard | Common skirt (cm²) |
|---:|---|---:|---:|---:|---:|---:|
| 16 | baseline | 52 | 231.844 | 71.673 | 0.0835 | 6.528 |
| 16 | plic_donor | 52 | 282.620 | 77.532 | 0.0723 | 6.041 |
| 16 | balanced_moments | 52 | 321.536 | 85.553 | 0.0655 | 5.993 |
| 16 | moments | 52 | 317.839 | 85.086 | 0.0657 | 5.983 |

The following observations use four-neighbour connected cell sets above the stated gas fraction. Exclude the largest component, then select the largest remaining component on each side of x = 0.5 m. Centroids use actual transported first moments in the two moment branches. The reference areas and positions come from the original terminal TP2D polygons. Start time is the first recorded endpoint in the last uninterrupted sequence with a component on that side; it does not establish material identity through mergers. A dash indicates the absence of a terminal component.

| Grid | Branch | Threshold | Side | Start (s) | Reference area recovered (%) | Δx (mm) | Δy (mm) |
|---:|---|---:|---|---:|---:|---:|---:|
| 16 | baseline | 0.1 | left | 2.324 | 282.641 | -20.065 | 38.068 |
| 16 | baseline | 0.1 | right | 2.324 | 283.904 | 20.149 | 38.112 |
| 16 | baseline | 0.5 | left | 2.266 | 187.745 | -21.706 | 34.898 |
| 16 | baseline | 0.5 | right | 2.266 | 188.584 | 21.789 | 34.942 |
| 16 | plic_donor | 0.1 | left | 2.465 | 257.923 | 0.171 | 62.133 |
| 16 | plic_donor | 0.1 | right | 2.465 | 259.076 | -0.087 | 62.177 |
| 16 | plic_donor | 0.5 | left | 2.364 | 411.320 | -14.870 | 348.837 |
| 16 | plic_donor | 0.5 | right | 2.364 | 413.158 | 14.953 | 348.880 |
| 16 | balanced_moments | 0.1 | left | — | — | — | — |
| 16 | balanced_moments | 0.1 | right | — | — | — | — |
| 16 | balanced_moments | 0.5 | left | 2.211 | 178.986 | -2.257 | 56.976 |
| 16 | balanced_moments | 0.5 | right | 2.211 | 180.734 | 2.331 | 57.057 |
| 16 | moments | 0.1 | left | — | — | — | — |
| 16 | moments | 0.1 | right | — | — | — | — |
| 16 | moments | 0.5 | left | 2.211 | 178.834 | -2.262 | 56.842 |
| 16 | moments | 0.5 | right | 2.211 | 181.079 | 2.300 | 56.864 |

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2.0 --aligned-moment-curvature --match-work --paired-forces
```
