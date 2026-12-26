# Sampling accepted Hysing velocities between time steps

A step of the explicit, phase-last solver writes the momentum predictor into the old MAC velocity array before projection. Keep snapshots of both liquid fraction and vertical velocity at the last accepted time. Interpolate the observations of that state and the next accepted state at the published physical time.

## Hydrostatic control

Use the Case 2 density pair in a sealed 1 × 2 m tank under gravity. Set a flat, horizontal interface at 1 m with gas below, liquid above, zero surface tension and zero initial velocity. The piecewise hydrostatic pressure balances gravity exactly and the exact vertical velocity is zero. Sample at ¼, ½, ¾ and one full adaptive step. Run both phase-last and transactional phase-first solvers at 8 and 16 cells per 0.5 m diameter, in SI and with base units 0.5 m, 0.7 m/s, 999 kg/m³. The archives retain cell-centre, Youngs and ELVIRA measurements, brackets and maximum accepted face speed. In the phase-first path the predictor uses a private velocity copy.

## Rising bubble and independent observation replay

Release the 0.5 m bubble at (0.5, 0.5) m with density pair 1000/1 kg/m³, viscosity pair 10/0.1 Pa·s, gravity 0.98 m/s² and tension 1.96 N/m. Independently run the same explicit phase-last solver, record gas-weighted cell-centre height and mean vertical MAC velocity immediately after each accepted step, and linearly interpolate that scalar history using NumPy at the original TP2D, FreeLIFE and MooNMD sample times through 0.1 s. The replay measures sampling consistency. The physical discrepancy below compares the corrected measurements directly with the published data.

| Cells per diameter | Hydrostatic before (m/s) | Hydrostatic corrected (m/s) | Bubble replay before (m/s) | Bubble replay corrected (m/s) |
|---:|---:|---:|---:|---:|
| 8 | 0.00695343 | 1.55886e-14 | 0.00431614 | 3.46945e-18 |
| 16 | 0.0017664 | 4.21792e-15 | 0.000687456 | 0 |

| Cells per diameter | Reference | Max physical speed error (mm/s) | Max physical height error (mm) |
|---:|---|---:|---:|
| 8 | TP2D | 0.5569 | 0.1677 |
| 8 | FreeLIFE | 1.3017 | 0.1985 |
| 8 | MooNMD | 0.4254 | 0.1589 |
| 16 | TP2D | 1.6562 | 0.1277 |
| 16 | FreeLIFE | 2.9245 | 0.1586 |
| 16 | MooNMD | 2.0483 | 0.1190 |

[hysing_accepted_observations_before](artifacts/leg_hysing/hysing_accepted_observations_before.json) · [hysing_accepted_observations_correct](artifacts/leg_hysing/hysing_accepted_observations_correct.json)

Both revisions were independently repeated. For the historical output, run the same verifier in a checkout of `b38912ab86511d6ee5baccbea93a7670a84dfba3`. The JSON identifies the external reference and its SHA-256.

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_hysing_unit_scales.py
ref=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/featflow_trajectory_reference.json
python scripts/verify_hysing_accepted_brackets.py "$ref" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_accepted_observations_correct.json
```
