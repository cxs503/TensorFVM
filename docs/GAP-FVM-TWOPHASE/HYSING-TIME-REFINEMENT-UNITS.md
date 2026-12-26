# Time-step refinement and unit conversion in Hysing Case 1

Use the Case 1 tank and bubble at rest, with density 1000/100 kg/m³, viscosity 10/1 Pa·s, gravity 0.98 m/s² and surface tension 24.5 N/m. The tank is 1 × 2 m and the initial diameter is 0.5 m. Integrate geometric PLIC material momentum with exact initial disk fractions, conservative viscous stress, harmonic vertex viscosity, height-parabola curvature and arithmetic pressure links. Repeat using SI and bubble units. Use the default material velocity fit and the residual-weighted fit with fraction RMS floor 0.03. For each, hold the spatial grid fixed and multiply the adaptive stable time step by 1, 1/2 or 1/4. The last accepted step is clipped at 3 s. The original stability limits of both solvers must agree within relative tolerance 1e−7 before taking each step.

The three independent FEATFLOW finest-grid time histories provide area, circularity, centroid and rise-speed references at the actual endpoint, with the unavailable MooNMD table area recorded as null. The maximum velocity difference below compares the two unit systems over all accepted times. The three signed speed discrepancies compare the SI gas-average rise speed with independent endpoint speeds. These quantities have different meanings.

| Cells/diameter | Fit floor | Step factor | Accepted steps | End (s) | Unit gate | Max field velocity difference (m/s) | Endpoint rise speed minus TP2D / FreeLIFE / MooNMD (mm/s) |
|---:|---:|---:|---:|---:|---|---:|---:|
| 8 | 0 | 1 | 151 | 3.0000000 | False | 7.7002e-05 | -2.7324 / -3.0377 / -2.7377 |
| 8 | 0 | 0.5 | 302 | 3.0000000 | False | 3.9034e-04 | -5.2378 / -5.5431 / -5.2431 |
| 8 | 0 | 0.25 | 603 | 3.0000000 | False | 3.9343e-04 | -5.6824 / -5.9876 / -5.6877 |
| 8 | 0.03 | 1 | 151 | 3.0000000 | False | 2.7615e-04 | -2.7170 / -3.0222 / -2.7223 |
| 8 | 0.03 | 0.5 | 302 | 3.0000000 | False | 3.8215e-04 | -5.2382 / -5.5434 / -5.2435 |
| 8 | 0.03 | 0.25 | 603 | 3.0000000 | False | 4.1390e-04 | -5.6793 / -5.9846 / -5.6846 |
| 16 | 0 | 1 | 427 | 3.0000000 | False | 3.7183e-05 | +2.2530 / +1.9478 / +2.2478 |
| 16 | 0 | 0.5 | 853 | 3.0000000 | False | 1.6180e-07 | +1.3254 / +1.0201 / +1.3201 |
| 16 | 0 | 0.25 | 1705 | 3.0000000 | False | 1.9972e-07 | +0.8342 / +0.5290 / +0.8290 |
| 16 | 0.03 | 1 | 427 | 3.0000000 | False | 3.4346e-06 | +2.2517 / +1.9465 / +2.2464 |
| 16 | 0.03 | 0.5 | 853 | 3.0000000 | True | 3.3220e-08 | +1.3261 / +1.0209 / +1.3208 |
| 16 | 0.03 | 0.25 | 1705 | 3.0000000 | False | 1.5488e-06 | +0.8311 / +0.5259 / +0.8258 |

Passing requires the maximum fraction error below 1e−8, face velocity error below 1e−7 m/s and pressure error below 0.001 Pa, along with consistent final observables, stable steps and relative gas-volume drift below 1e−9. Refined runs archive each field’s first threshold crossing. On the 8-cell grid with the default material fit, all three runs reach the same physical endpoint and all exceed at least one conversion threshold. Step refinement alone does not restore unit consistency on this grid. These data do not establish an asymptotic time-convergence order.

[Twelve paired runs, reference hashes and signed discrepancies](artifacts/leg_hysing/three_second_case1_time_refinement.json) · [Independent reference tables](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

Run from the repository root with the pinned reference checkout. The replay command compares one complete result against its row, including gate failures.

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for n in 8 16; do for floor in 0 .03; do for factor in 1 .5 .25; do
  python scripts/verify_hysing_time_refinement.py reference-ff/src/assets/files/bubble2 --cpd "$n" --time-step-factor "$factor" --material-fraction-rms-floor "$floor" --check-against "$d/three_second_case1_time_refinement.json" > /dev/null || exit 1
done; done; done
```
