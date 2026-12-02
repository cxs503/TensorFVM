# Was the terminal contour discrepancy already visible at 2.5 seconds?

Record the projected staggered velocity before each original PLIC/FCT step from 2.5 to 3 s in Case 2. Follow vertices of each independent terminal contour backwards through those fields, reversing their order and sign. The smallest initial subdivisions split each native edge into pieces at most a quarter of a cell long. Two subsequent bisections double the vertex count each time. At 2.5 s clip the traced polygons to mesh cells and compare with the computed gas fractions. At 3 s compare the computed terminal field with the original contours. Trace every vertex forward again and measure displacement from its original position. [Velocity trajectory controls](HYSING-CHANGING-MAC-MOMENT-REPLAY.md) · [Full error, refinement and corner diagnostics](artifacts/leg_hysing/reference_backtrace.json)

All area columns are cm². Refinement columns measure the change in the pulled cell fractions summed in L1. The area drift is signed. The corner column counts vertices requiring an approximate continuation on either leg. A small vertex roundtrip error checks path integration; the area and refinement columns quantify error from replacing curved transported edges with straight segments. The tables integrate the skirt below a fixed height, so the start and end skirt sample different parcels of gas. Full-domain comparisons also depend on cell averaging and numerical velocity error; subtracting the two columns does not isolate the physical interface transport error.

| Cells per diameter | Group | Start full L1 | End full L1 | Start skirt L1 | End skirt L1 | First refinement L1 | Second refinement L1 | Pulled area drift | Corner vertices | Max roundtrip (m) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | TP2D | 230.842 | 231.825 | 52.732 | 71.783 | 1.250 | 0.415 | 0.122 | 0 | 2e-14 |
| 16 | FreeLIFE | 290.206 | 258.037 | 76.122 | 59.129 | 15.384 | 4.585 | -3.186 | 0 | 1.5e-13 |
| 16 | MooNMD | 227.207 | 184.367 | 69.898 | 58.114 | 16.962 | 7.344 | 0.150 | 0 | 4.7e-15 |
| 32 | TP2D | 85.720 | 87.862 | 30.235 | 38.299 | 6.193 | 4.315 | -3.132 | 0 | 5.2e-14 |
| 32 | FreeLIFE | 181.955 | 181.636 | 58.899 | 64.105 | 3.183 | 4.309 | -5.011 | 0 | 1.1e-13 |
| 32 | MooNMD | 125.117 | 90.978 | 31.273 | 34.668 | 40.472 | 21.861 | -39.925 | 0 | 4.1e-14 |
| 64 | TP2D | 79.104 | 52.469 | 27.753 | 29.056 | 21.364 | 4.163 | -25.700 | 0 | 1.7e-12 |
| 64 | FreeLIFE | 176.638 | 159.049 | 46.095 | 58.644 | 18.034 | 32.493 | -29.003 | 0 | 1.7e-12 |
| 64 | MooNMD | 96.678 | 98.602 | 24.115 | 28.771 | 4.159 | 3.181 | -0.444 | 0 | 5.3e-14 |

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_reference_backtrace.py "$FEATFLOW" --cpd 16 --start 2.5 --subdivisions 4 8 16
```

## Additional vertex refinement on the 32 grid

The MooNMD contour showed strong stretching between 2.5 and 3 s. Bisect the edges twice more on all three original contours while retaining the same velocity history. The table reports the pulled area mismatch, the effect of the last refinement, and signed area drift in cm². [Corner diagnostics and skirt errors](artifacts/leg_hysing/reference_backtrace_dense32.json)

| Group | Subdivisions | Vertices | Start full L1 | Refinement L1 | Area drift |
|---|---:|---:|---:|---:|---:|
| TP2D | 16 | 17264 | 85.720 | 4.315 | -3.132 |
| TP2D | 32 | 34528 | 85.431 | 3.137 | -0.179 |
| TP2D | 64 | 69056 | 85.356 | 0.658 | 0.088 |
| FreeLIFE | 16 | 6180 | 181.955 | 4.309 | -5.011 |
| FreeLIFE | 32 | 12360 | 180.675 | 2.821 | -3.596 |
| FreeLIFE | 64 | 24720 | 180.103 | 2.038 | -2.154 |
| MooNMD | 16 | 5956 | 125.117 | 21.861 | -39.925 |
| MooNMD | 32 | 11912 | 112.915 | 16.277 | -26.238 |
| MooNMD | 64 | 23824 | 100.144 | 14.294 | -13.497 |

```sh
python scripts/verify_hysing_reference_backtrace.py "$FEATFLOW" --cpd 32 --subdivisions 4 8 16 32 64
```
