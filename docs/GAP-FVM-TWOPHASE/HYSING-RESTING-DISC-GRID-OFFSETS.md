# Resting Hysing Case 2 bubble at four grid offsets

A 0.25 m radius gas disc is enclosed in a 1 × 2 m tank at zero gravity. Translate the disc relative to the mesh, preserving its radius, materials and boundary conditions. At equilibrium the pressure inside minus outside is σ/R = 1.96/0.25 = 7.84 Pa for every centre, and the velocity vanishes everywhere. Initialise the liquid fraction using the circle/cell intersection areas and check the integrated initial gas area against πR². Centre the gas and liquid pressure masks on the translated disc and verify each mask stays in pure phase when sampled.

Use 2 × 2 pressure subcells, exact Hysing Case 2 materials, 40 steps of 0.25 ms and each transport resolution below. Offsets are measured from (0.5, 0.5) m in units of the transport spacing. Record both the terminal bulk pressure difference and the largest absolute face velocity component over the run. A zero-tension control at the positive quarter-cell offset checks for unforced drift. The centred runs reproduce the previously archived [face-work](HYSING-RESTING-DISC-PRESSURE.md) and [interface-traction](HYSING-RESTING-DISC-INTERFACE-TRACTION.md) histories.

| Cells/diameter | Offset x, y (cells) | Face force pressure error (%) | Interface pressure error (%) | Face force peak (mm/s) | Interface peak (mm/s) |
|---:|---|---:|---:|---:|---:|
| 8 | 0, 0 | +4.2523 | +4.2104 | 0.38527 | 0.033256 |
| 8 | 0.25, 0.375 | +3.6746 | +3.7239 | 0.62258 | 0.020613 |
| 8 | -0.25, 0.375 | +3.6746 | +3.7239 | 0.62258 | 0.020613 |
| 8 | 0.5, 0.5 | +3.7900 | +4.0021 | 0.11948 | 0.021057 |
| 16 | 0, 0 | +0.8333 | +0.8056 | 0.089475 | 0.0068922 |
| 16 | 0.25, 0.375 | +0.8599 | +0.8615 | 0.15004 | 0.015376 |
| 16 | -0.25, 0.375 | +0.8599 | +0.8615 | 0.15004 | 0.015376 |
| 16 | 0.5, 0.5 | +0.8947 | +0.8742 | 0.060604 | 0.0085142 |
| 24 | 0, 0 | +0.3110 | +0.3462 | 0.018334 | 0.0020088 |
| 24 | 0.25, 0.375 | +0.3340 | +0.3526 | 0.040048 | 0.0079263 |
| 24 | -0.25, 0.375 | +0.3340 | +0.3526 | 0.040048 | 0.0079263 |
| 24 | 0.5, 0.5 | +0.2898 | +0.3508 | 0.034819 | 0.0024875 |

[Centres, pressure samples, cumulative peak speed, area change and zero-force control](artifacts/leg_hysing/resting_disc_grid_offsets.json)

```sh
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_resting_disc_offsets.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/resting_disc_grid_offsets.json
```
