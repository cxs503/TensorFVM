# Unit conversion of capillary face work at a fixed volume fraction

On the Hysing Case 2 full tank (1 × 2 m, 24 cells per initial diameter), evaluate the balanced continuum-surface-force operator on the initial 0.5 m gas disc and both archived three-second terminal liquid fields. Surface tension is 1.96 N/m. Test both resolved-donor and facet-length weighting. Retain the same fractions while converting spacing and tension to computational units, multiply each face force density by its computational spacing, then restore pascals. Repeat with (L,U,ρ)=(0.5 m,0.7 m/s,1000 kg/m³) and (0.37 m,0.43 m/s,823 kg/m³). The exact conversion discrepancy is zero.

On the initial disc the independent Young–Laplace reference for the capillary gas-over-liquid jump is 1.96/0.25 = 7.84 Pa. Sum signed face work from a centre cell towards the right or upper wall and average the two neighbouring centrelines. The x and y estimates are 7.8400000 and 7.8400000 Pa. Their physical discretization errors are distinct from the unit discrepancies in the table. The frozen capillary work alone differs by at most 6.972e-14 Pa across all twelve comparisons. The independently evolving trajectories develop a 19.782059 Pa pressure difference at 3 s, so the present measurement isolates one operator at a common state without explaining the full coupled divergence. [Endpoint study](HYSING-CASE2-UNIT-ENDPOINT-GROWTH-24.md)

| Field | Weighting | Length unit (m) | Peak SI face work (Pa) | Maximum conversion difference (Pa) | RMS conversion difference (Pa) |
|---|---|---:|---:|---:|---:|
| initial | resolved | 0.50 | 7.730997 | 2.6645e-15 | 9.5086e-17 |
| initial | resolved | 0.37 | 7.730997 | 5.9508e-14 | 1.8781e-15 |
| initial | length | 0.50 | 7.730997 | 2.6645e-15 | 9.5086e-17 |
| initial | length | 0.37 | 7.730997 | 5.9508e-14 | 1.8781e-15 |
| youngs | resolved | 0.50 | 147.146343 | 2.8422e-14 | 5.5482e-16 |
| youngs | resolved | 0.37 | 147.146343 | 6.9722e-14 | 2.0693e-15 |
| youngs | length | 0.50 | 147.146343 | 2.8422e-14 | 5.5482e-16 |
| youngs | length | 0.37 | 147.146343 | 6.9722e-14 | 2.0693e-15 |
| elvira | resolved | 0.50 | 29.430856 | 7.1054e-15 | 1.5825e-16 |
| elvira | resolved | 0.37 | 29.430856 | 4.7073e-14 | 1.8428e-15 |
| elvira | length | 0.50 | 29.430856 | 7.1054e-15 | 1.5825e-16 |
| elvira | length | 0.37 | 29.430856 | 4.7073e-14 | 1.8428e-15 |

[Full numerical records](artifacts/leg_hysing/case2_frozen_face_units_24.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_frozen_face_units.py "$d" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_frozen_face_units_24.json
```
