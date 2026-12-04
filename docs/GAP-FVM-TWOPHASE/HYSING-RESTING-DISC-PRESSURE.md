# Resting gas disc on the coupled Hysing pressure subgrids

Set gravity to zero in the standard sealed Hysing tank. Start the geometrically integrated circular gas phase (radius 0.25 m) at rest. In two dimensions the analytic gas-minus-liquid pressure jump is σ/R, and every velocity component is zero. Hysing materials give 98 Pa (Case 1) and 7.84 Pa (Case 2). The simulation reconstructs curvature from its evolving liquid fractions. No analytic curvature or pressure is supplied to the solver.

Use the matched Youngs reconstruction, relative material momentum and implicit viscous RT0 projection. Change only the pressure subdivision within each fixed transport grid. Take 40 steps of 0.25 ms, checking the stable-step limit. Pressure differences use the mean cell pressure within 0.15 m of the initial centre minus that at least 0.35 m away. Both masks must remain pure. Each speed is the maximum absolute MAC face component across all steps through 10 ms. A separate run turns off surface tension, leaving an unforced two-material disc. A density-unit replay uses 999 kg/m³ per computational unit with physical dimensions unchanged.

| Case | Cells/diameter | Pressure subcells/axis | Exact jump (Pa) | 0.25 ms jump (Pa) | 10 ms jump (Pa) | Final jump error | Peak face speed (mm/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 1 | 98.00 | 102.21672 | 102.23080 | +4.3171% | 0.65845 |
| 1 | 8 | 2 | 98.00 | 102.21049 | 102.22418 | +4.3104% | 1.47441 |
| 1 | 16 | 1 | 98.00 | 98.81800 | 98.81835 | +0.8350% | 0.08986 |
| 1 | 16 | 2 | 98.00 | 98.81784 | 98.81840 | +0.8351% | 0.11684 |
| 1 | 24 | 1 | 98.00 | 98.30497 | 98.30482 | +0.3110% | 0.21839 |
| 1 | 24 | 2 | 98.00 | 98.30505 | 98.30495 | +0.3112% | 0.20623 |
| 2 | 8 | 1 | 7.84 | 8.17673 | 8.17742 | +4.3038% | 0.07346 |
| 2 | 8 | 2 | 7.84 | 8.17501 | 8.17338 | +4.2523% | 0.38527 |
| 2 | 16 | 1 | 7.84 | 7.90551 | 7.90554 | +0.8360% | 0.01110 |
| 2 | 16 | 2 | 7.84 | 7.90548 | 7.90533 | +0.8333% | 0.08948 |
| 2 | 24 | 1 | 7.84 | 7.86440 | 7.86439 | +0.3111% | 0.01941 |
| 2 | 24 | 2 | 7.84 | 7.86441 | 7.86438 | +0.3110% | 0.01833 |

The [archived measurements](artifacts/leg_hysing/rt0_resting_disc_pressure_subgrids.json) include the no-tension controls, gas-area drift and density-unit replay. The reference velocity is zero, so use an absolute velocity error. This short equilibrium experiment isolates surface tension and pressure from gravitational rise; the moving three-second trajectories and terminal skirts are archived [separately](HYSING-IMPLICIT-PRESSURE-SUBCELLS.md). [Hysing tank materials](https://doi.org/10.1002/fld.1934)

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:scripts
python scripts/verify_hysing_resting_disc.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_resting_disc_pressure_subgrids.json
```
