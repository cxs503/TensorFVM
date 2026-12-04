# Sensitivity of the Hysing phase-only pressure response to individual loads

Reproduce the [crossed 24-cell unit histories](HYSING-CROSSED-ENDPOINT-STATES.md) to 1 and 3 seconds. Keep the SI velocity field in all continuations. For each load combination compare one 0.1 ms SI step with the SI phase field to the same step with the converted-run phase field; subtract the former from the latter. This yields four pressure response fields: both loads disabled, gravity alone, surface tension alone and both enabled. Compute each load increment relative to the no-load response and the mixed increment by subtraction. The remaining response includes material-density, transport and viscous effects with both external loads disabled. Start each continuation in a fresh solver.

The full response recovers the independent phase-only benchmark. Centered covariances against the full response sum to its variance. The shares are signed; an individual share can exceed one when another term cancels it. The experiment diagnoses sensitivity in the next step after independently developed trajectories.

| Prior time (s) | Contribution | Centered RMS (Pa) | Centered maximum (Pa) | Covariance share |
|---:|---|---:|---:|---:|
| 1 | remaining | 3.846208e-09 | 6.581939e-08 | 0.6950211 |
| 1 | gravity | 2.132245e-09 | 2.083442e-08 | 0.1286246 |
| 1 | capillary | 1.862925e-09 | 5.28204e-08 | 0.1755161 |
| 1 | interaction | 5.961138e-10 | 3.793532e-09 | 0.0008382157 |
| 1 | full | 4.573032e-09 | 9.671707e-08 | — |
| 3 | remaining | 0.07853454 | 1.401564 | 0.004360725 |
| 3 | gravity | 0.004493609 | 0.08724809 | -0.0003194973 |
| 3 | capillary | 0.6029349 | 18.14713 | 0.9959588 |
| 3 | interaction | 9.929236e-10 | 7.018938e-09 | 3.261666e-11 |
| 3 | full | 0.5997613 | 18.14611 | — |

[1 s load responses](artifacts/leg_hysing/case2_phase_pressure_loads_1s.json) · [3 s load responses](artifacts/leg_hysing/case2_phase_pressure_loads_3s.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_phase_pressure_loads.py "$d/case2_crossed_state_1s.json" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_phase_pressure_loads_1s.json
python scripts/verify_hysing_phase_pressure_loads.py "$d/case2_crossed_state_3s.json" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_phase_pressure_loads_3s.json
```
