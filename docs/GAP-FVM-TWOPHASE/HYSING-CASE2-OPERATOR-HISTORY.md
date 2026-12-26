# Operator substitutions in the high-contrast full tank

Use Hysing Case 2 at 8 cells per diameter with exact disk initialization, material momentum, a one-cell parallel-mobility pressure strip, conservative viscosity and height-parabola curvature. Convert only the density unit to 1000 kg/m³. Supply either the native curvature, the native material transport increments for both velocity components, both, or neither to the converted calculation at each accepted step. All other operators act on each solver's own evolving fields. Each run records paired operator counts, common times, threshold crossings and terminal observables.

| Time (s) | Native fields supplied | Steps | Peak phase difference | Peak speed difference (m/s) | Peak pressure difference (Pa) | Unit gate |
|---:|---|---:|---:|---:|---:|---|
| 0.5 | independent | 123 | 6.3317e-06 | 7.0829e-05 | 0.012256 | False |
| 0.5 | curvature | 123 | 6.4933e-05 | 0.001621 | 0.016986 | False |
| 0.5 | transport | 123 | 1.6759e-13 | 6.3295e-12 | 2.688e-09 | True |
| 0.5 | both | 123 | 8.0624e-13 | 6.3295e-12 | 2.688e-09 | True |
| 3 | independent | 811 | 0.026492 | 0.079751 | 212.8 | False |
| 3 | curvature | 821 | 0.73497 | 1.9397 | 149.13 | False |
| 3 | transport | 824 | 0.99907 | 3.3698 | 1659.3 | False |
| 3 | both | 832 | 0.98455 | 2.9124 | 728.17 | False |

Supplying the native transport increments passes the half-second unit gate. By three seconds the converted state diverges even with both native fields supplied. These coupled interventions isolate sensitivities over specified time windows. Their use of native controls precludes physically independent solver validation. The independent modes reproduce the archived half-second and three-second fields and physical observables.

[Independent half-second units](HYSING-DENSITY-NEIGHBORS.md) · [Three-second reference and shape](HYSING-PARALLEL-PRESSURE-EVOLUTION.md) · [Case 1 comparison](HYSING-UNIT-OPERATOR-CONTROLS.md)

```bash
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for t in .5 3; do for m in independent curvature transport both; do
  python scripts/verify_hysing_unit_operator_controls.py density 8 "$m" --case 2 --duration "$t" --pressure-link-width 1 --parallel-paths >"/tmp/control-$t-$m.json" || exit 1
done; done
python -c 'import json; archived=json.load(open("docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_parallel_operator_interventions.json")); assert archived==[json.load(open(f"/tmp/control-{t}-{m}.json")) for t in (".5","3") for m in ("independent","curvature","transport","both")]'
```
