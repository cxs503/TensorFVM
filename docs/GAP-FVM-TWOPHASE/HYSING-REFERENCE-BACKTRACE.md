# Was the terminal contour discrepancy already visible at 2.5 seconds?

Record the projected staggered velocity before each original PLIC/FCT step from 2.5 to 3 s in Case 2. Follow vertices of each independent terminal contour backwards through those fields, reversing their order and sign. The smallest initial subdivisions split each native edge into pieces at most a quarter of a cell long. Two subsequent bisections double the vertex count each time. At 2.5 s clip the traced polygons to mesh cells and compare with the computed gas fractions. At 3 s compare the computed terminal field with the original contours. Trace every vertex forward again and measure displacement from its original position. [Velocity trajectory controls](HYSING-CHANGING-MAC-MOMENT-REPLAY.md) · [Full error, refinement and corner diagnostics](artifacts/leg_hysing/reference_backtrace.json)

All area columns are cm². Refinement columns measure the change in the pulled cell fractions summed in L1. The area drift is signed. The corner column counts vertices requiring an approximate continuation on either leg. A small vertex roundtrip error checks path integration; the area and refinement columns quantify error from replacing curved transported edges with straight segments. The tables integrate the skirt below a fixed height, so the start and end skirt sample different parcels of gas. Full-domain comparisons also depend on cell averaging and numerical velocity error; subtracting the two columns does not isolate the physical interface transport error.

| Cells per diameter | Group | Start full L1 | End full L1 | Start skirt L1 | End skirt L1 | First refinement L1 | Second refinement L1 | Pulled area drift | Corner vertices | Max roundtrip (m) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | TP2D | 230.842 | 231.825 | 52.732 | 71.783 | 1.250 | 0.415 | 0.122 | 0 | 2e-14 |
| 16 | FreeLIFE | 290.206 | 258.037 | 76.122 | 59.129 | 15.384 | 4.585 | -3.186 | 0 | 1.5e-13 |
| 16 | MooNMD | 227.207 | 184.367 | 69.898 | 58.114 | 16.962 | 7.344 | 0.150 | 0 | 4.7e-15 |

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_reference_backtrace.py "$FEATFLOW" --cpd 16 --start 2.5 --subdivisions 4 8 16
```
