# Cell-average pressure across a cut hydrostatic layer

Use the full-tank RT0 Case 2 solver at 24 cells per bubble diameter, with canonical material assembly and resolved-donor curvature. Start at rest with a planar horizontal interface separating liquid below (1000 kg/m³) from gas above (1 kg/m³). Gravity is 0.98 m/s², the tank height is 2 m and the interface is at 1 m plus the stated fraction of a cell. Advance 0.1 ms in SI and in the two [matched-state unit systems](HYSING-MATCHED-STATE-STEP-24.md), then restore SI fields.

With atmospheric gauge at the top, the exact pressure at y is g[ρg(H−y)+(ρl−ρg) max(h−y,0)]. Integrate it separately above and below the interface for the cell-average reference. Remove the global mean from each numerical-minus-reference field. At the cut row the center-point reference differs from the cell average by g(ρl−ρg) Δy min(f,1−f)²/2. After removal of the global mean, the maximum discrepancy is 95/96 of that value for the 96-row tank. All other rows have a linear pressure profile within the cell.

| Cut row liquid fraction | Max cell-average error (Pa) | Max center-point error (Pa) | Analytic center offset (Pa) | Max speed component (m/s) |
|---:|---:|---:|---:|---:|
| 0.00 | 2.5864e-12 | 2.5863756e-12 | 0 | 0 |
| 0.25 | 2.6148e-12 | 0.63074341 | 0.63074341 | 0 |
| 0.50 | 2.7001e-12 | 2.5229736 | 2.5229736 | 0 |
| 0.75 | 2.558e-12 | 0.63074341 | 0.63074341 | 0 |

The table takes the largest magnitude across three unit systems. Each run checks the stationary velocity, liquid fraction, analytic cell averages and exact center-sampling offset. The [full result](artifacts/leg_hysing/case2_cut_row_hydrostatics.json) also reports the error in adjacent-row gradients.

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_subcell_hydrostatics.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_cut_row_hydrostatics.json
```
