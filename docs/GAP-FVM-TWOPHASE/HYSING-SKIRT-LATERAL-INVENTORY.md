# Left and right lobe inventories inside the Case 2 skirt band

Use the three-second [Hysing Case 2 strip benchmark](HYSING-SKIRT-BAND-THREE-GRIDS.md). Split 0.625–0.6875 m into eight equal lateral bins from x=0 to 1 m. Every bin boundary is a face of each transport mesh. Integrate the union of the original contour loops in each bin, repeat at twice the resolution in both directions, and compare the sum to independent clipping of the full strip. Sum gas fractions from the archived terminal solver fields inside the same bins. Define excess and deficit by the amount above the largest or below the smallest of the three references in each bin, summed separately over bins. This tests placement at 0.125 m lateral resolution.

In all three references the gas lies in the bins x=0.125–0.250 m and x=0.750–0.875 m. Their respective reference intervals are 2.2572–9.5939 cm² and 2.2271–8.5696 cm². At 24 cells the Youngs full-strip excess was 0.09433 cm²; its right-bin excess alone is 1.91296 cm² (rounded). At 32 cells ELVIRA has deficits in both reference lobes and 0.3889 cm² of excess farther inwards, at x=0.625–0.750 m.

| Cells/diameter | Transport | Left lobe bin (cm²) | Right lobe bin (cm²) | Total excess (cm²) | Total deficit (cm²) |
|---:|---|---:|---:|---:|---:|
| 16 | youngs | 8.66880 | 7.95839 | 0.01650 | 0.00000 |
| 16 | elvira | 14.29292 | 13.88812 | 10.01757 | 0.00000 |
| 24 | youngs | 7.77526 | 10.48255 | 1.91296 | 0.00000 |
| 24 | elvira | 9.84436 | 9.84436 | 1.52525 | 0.00000 |
| 32 | youngs | 0.00000 | 0.00000 | 0.00000 | 4.48427 |
| 32 | elvira | 0.40911 | 1.09567 | 0.38886 | 2.97949 |

[Individual bins, source hashes and per-reference errors](artifacts/leg_hysing/case2_skirt_lateral_inventory.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_skirt_lateral_inventory.py "$ref" "$d/case2_skirt_band_envelope_three_grids.json" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_skirt_lateral_inventory.json
```
