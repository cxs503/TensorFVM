# How closely can one numerical field agree with all three Hysing terminal contours?

Project the three original contours to identical finite-volume cells, including the two cell-centred first moments. For each scalar coordinate the median minimizes the sum of absolute differences to TP2D, FreeLIFE and MooNMD. Sum these minima and divide by three to obtain the smallest mean L1 error possible for independently chosen coordinates. The area median is a valid fraction field; imposing the benchmark gas mass, the interface dynamics or joint feasibility of both moments may increase the minimum. Independently, half the largest pairwise L1 distance bounds the worst-group error from below by the triangle inequality.

The last two columns give the actual three-reference mean L1 minus the median lower bound on the same grid. They use the two feedback branches with matched donor momentum from 2.95 to 3 s. This comparison measures simultaneous agreement with the three published fields. It does not assign probabilities to reference solutions. [Published field checksums and pair distances](artifacts/leg_hysing/reference_l1_spread.json) · [Actual solver errors](HYSING-COUPLED-MOMENT-FEEDBACK.md)

| Cells per diameter | Observable | Minimum unconstrained mean L1 | Lower bound on worst L1 | PLIC mean above floor | Moments mean above floor |
|---:|---|---:|---:|---:|---:|
| 16 | Full area (cm²) | 64.618 | 72.759 | 159.86 | 162.92 |
| 16 | Skirt (cm²) | 22.504 | 23.362 | 40.508 | 40.36 |
| 16 | First moments (m³) | 6.9345e-05 | 9.1031e-05 | 0.00017311 | 0.00017167 |
| 32 | Full area (cm²) | 74.427 | 95.2 | 45.316 | 44.364 |
| 32 | Skirt (cm²) | 27.058 | 32.946 | 18.578 | 18.537 |
| 32 | First moments (m³) | 3.0677e-05 | 3.8973e-05 | 2.288e-05 | 2.2699e-05 |
| 64 | Full area (cm²) | 75.669 | 97.663 | 27.684 | 27.576 |
| 64 | Skirt (cm²) | 27.476 | 33.948 | 11.347 | 11.328 |
| 64 | First moments (m³) | 1.0945e-05 | 1.3966e-05 | 4.4924e-06 | 4.5274e-06 |

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_reference_spread.py "$FEATFLOW" --cpd 16 32 64
```
