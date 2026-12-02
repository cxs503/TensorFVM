# Resolving a connected gas neck from cell averages

Two square gas lobes of side 0.18 m are joined by a 0.18 m long rectangular neck. Integrate their connected polygon onto a 64 × 64 grid in a unit square. Rotate it through 0, 17, 43 and 90 degrees and displace the centre by zero or a quarter of a cell along each axis in opposite directions. The independent area is twice the lobe area plus neck length times width. Across all geometries the maximum area discrepancy is below 4.2e-17 m².

Reconstruct each field with one plane per mixed cell and a common face aperture floor of 1e-8. Each entry gives the number of observations with one connected component out of eight, then the largest detached area across those observations as a percentage of the total area. The analytic detached area is zero in every case. [Aperture definition](HYSING-PLIC-FACE-CONTACTS.md) · [All configurations and original FeatFlow comparisons](artifacts/leg_hysing/plic_neck_resolution.json)

| Neck width (cells) | Youngs connected | Worst detached (%) | ELVIRA connected | Worst detached (%) | LVIRA connected | Worst detached (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0 | 50.50 | 0 | 50.51 | 0 | 50.51 |
| 0.5 | 0 | 50.98 | 0 | 51.01 | 0 | 51.01 |
| 1 | 0 | 51.81 | 1 | 51.81 | 1 | 51.81 |
| 2 | 3 | 0.06 | 4 | 0.02 | 3 | 0.02 |

When the neck spans two cells the main lobes stay together across all 24 combinations; the residual detached pieces contain at most 0.06% of the total area. At half a cell the apparent detached area can exceed 50% with each normal estimator. On the projected 64-cell MooNMD reference, which has one native contour, switching the observer from Youngs to ELVIRA or LVIRA changes measured detached area from 30.80 to 24.35 cm². At 128 cells all three yield below 0.01 cm². This resolution dependence limits the physical interpretation of fragmentation inferred from single-plane observations.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for method in youngs elvira lvira; do
  python scripts/verify_hysing_plic_components.py --bridge-control --reconstruction "$method"
  python scripts/verify_hysing_plic_components.py "$FEATFLOW" --references-only --cpd 16 32 64 128 --reconstruction "$method"
done
```
