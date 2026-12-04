# Initializing finite-volume pressure with exact hydrostatic cell averages

Call `solver.initialize_hydrostatic_pressure(interface_y, cell_average=True)` to initialize the exact average pressure of each row in a horizontal two-layer column. Use interface_y in the solver’s own length unit. The default samples cell centers and the separate discrete option integrates the momentum equation’s face densities. The analytic modes use zero pressure at the top face.

Use the [cut-row reference](HYSING-CUT-ROW-HYDROSTATICS.md) with Hysing Case 2 material properties and the same twelve combinations of interface position and base units. Compare the initialized pressure in its atmospheric gauge against an independently integrated column. Separately take one 0.1 ms RT0 step from rest and compare its recovered pressure with the initialization after subtracting a global offset. The table shows the worst error across all three unit systems at each offset. The projection regression also integrates the two pressure branches by separate trapezoids for an inverted density contrast, including both domain boundaries.

| Cut row liquid fraction | Initial absolute max error (Pa) | Centered projection minus initialization max (Pa) |
|---:|---:|---:|
| 0.00 | 2.27374e-13 | 2.64322e-12 |
| 0.25 | 2.27374e-13 | 2.67164e-12 |
| 0.50 | 4.54747e-13 | 2.67164e-12 |
| 0.75 | 2.27374e-13 | 2.58638e-12 |

[Full regression data](artifacts/leg_hysing/case2_cut_row_initialized.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_two_phase_projection.py
python scripts/verify_hysing_subcell_hydrostatics.py --verify-initializer --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_cut_row_initialized.json
```
