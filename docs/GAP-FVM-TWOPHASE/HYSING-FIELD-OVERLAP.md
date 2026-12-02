# Spatial agreement of the Hysing Case 2 phase fields at 3 s

The TP2D, FreeLIFE and MooNMD digitized contours give different gas distributions in the skirt. All three references are integrated over the same physical cells as the solver, using the previously documented chord closures. The comparison sums cell area times the smaller of the two gas fractions (common area) and the larger (union area). Their ratio is the grid Jaccard index. The difference between union and common area equals the summed absolute fraction difference in m². This metric compares the observable cell averages. Opposite errors within a cell can cancel.

## Reference-to-reference agreement

| Mesh, cells per parent diameter | Pair | Whole-domain Jaccard | Skirt Jaccard | Skirt absolute difference (m²) |
|---:|---|---:|---:|---:|
| 16 | TP2D / FreeLIFE | 0.929 | 0.260 | 0.004341 |
| 16 | TP2D / MooNMD | 0.941 | 0.000 | 0.004821 |
| 16 | FreeLIFE / MooNMD | 0.925 | 0.253 | 0.004796 |
| 32 | TP2D / FreeLIFE | 0.925 | 0.172 | 0.005225 |
| 32 | TP2D / MooNMD | 0.937 | 0.000 | 0.004821 |
| 32 | FreeLIFE / MooNMD | 0.903 | 0.090 | 0.006711 |

At 32 cells the three whole-domain comparisons exceed 0.90. Below y = 0.8125 m, TP2D and MooNMD have no common occupied cell at either resolution. Even a solver that exactly reproduces one of these skirt geometries would have zero skirt overlap with the other on those grids. Report all three references separately. [Contour sampling and topology](HYSING-SAMPLED-CONTOURS.md)

## Solver at 16 cells per initial bubble diameter

Each entry gives whole-domain / skirt overlap at 3 s. The solver configurations share materials, initial data, stress, transport and the adaptive integration policy.

| Curvature | TP2D | FreeLIFE | MooNMD |
|---|---:|---:|---:|
| divergence | 0.821 / 0.024 | 0.803 / 0.107 | 0.837 / 0.212 |
| facet_normal | 0.794 / 0.000 | 0.780 / 0.099 | 0.807 / 0.207 |
| height_facet | 0.806 / 0.002 | 0.787 / 0.093 | 0.816 / 0.192 |

The pure facet estimator gives a closer total skirt area to TP2D than divergence does, while its grid overlap with the TP2D skirt is zero at the displayed precision. Integrated volume and spatial placement require separate checks. [All missing, excess and common areas, trajectories and reference revisions](artifacts/leg_hysing/phase_field_overlap.json)

## Reproduction

Supply a local Lethe checkout containing commit `156cc051038a296fb16897f1a942c54d6b3b44ba`. The scripts read the CSV files directly from that revision.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_reference_grid.py /path/to/lethe --overlap
for model in divergence facet_normal height_facet; do
  python scripts/compare_hysing_trajectory.py --cpd 16 --cases 2 --shape --mass-momentum --conservative-stress --harmonic-vertex --curvature "$model" --reference-checkout /path/to/lethe
done
```

The [geometric overlap comparison](HYSING-GEOMETRIC-OVERLAP.md) resolves gas position within each cell and quantifies the overestimate in these cell-average indices.
