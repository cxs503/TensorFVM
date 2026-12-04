# Resolution trend of the Case 2 skirt inventory in a fixed physical height band

Use the [32-cell SI setup](HYSING-CASE2-TRANSPORT-32.md) and the [16-cell fields](HYSING-CASE2-TRANSPORT-SKIRT-PLACEMENT.md) at 3 s. Divide the region below 0.8125 m into 13 aligned strips of height 0.0625 m. Sum simulated gas fractions times cell area in each strip. Independently clip the original TP2D, FreeLIFE and MooNMD outlines at the top and bottom of each strip and subtract cumulative areas. Both sets of inventories also recover the previously archived geometric intersection plus missing or excess gas, to within 1e-8 cm².

For each strip the reference interval spans the minimum and maximum published gas areas. Sum positive distances above that interval and below it separately. A zero distance describes agreement with the range of strip inventories and does not constrain lateral placement. At 0.625–0.6875 m, TP2D gives 4.48427 cm², FreeLIFE 18.16348 cm² and MooNMD 7.83511 cm². The 24-cell result moves both transport choices above the upper limit in this strip. Both move below the lower limit on the 32-cell grid. To verify the 24-cell and 48-cell fields, regenerate geometric polygon intersections directly from both archived terminal histories and cross-check each strip. [Two-grid strip reference](HYSING-SKIRT-BAND-ENVELOPE.md)

| Cells/diameter | Transport | Gas at 0.625–0.6875 m (cm²) | Sum above intervals (cm²) | Sum below intervals (cm²) |
|---:|---|---:|---:|---:|
| 16 | youngs | 16.64369 | 0.00000 | 0.00000 |
| 16 | elvira | 28.18105 | 10.01757 | 0.00000 |
| 24 | youngs | 18.25781 | 0.09433 | 0.00000 |
| 24 | elvira | 19.68873 | 1.52525 | 0.00000 |
| 32 | youngs | 0.00000 | 0.00000 | 4.48427 |
| 32 | elvira | 1.89364 | 0.00000 | 2.59063 |
| 48 | youngs | 0.01783 | 0.00000 | 4.46644 |
| 48 | elvira | 0.00000 | 0.00000 | 4.48427 |

[All strips, individual references and file hashes](artifacts/leg_hysing/case2_skirt_band_envelope_four_grids.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_skirt_band_envelope.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing --cells 16 24 32 48 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_skirt_band_envelope_four_grids.json
```
