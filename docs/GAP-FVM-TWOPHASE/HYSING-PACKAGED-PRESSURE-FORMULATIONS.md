# Run three archived Hysing pressure formulations from an installed TensorFVM

Install the benchmark dependencies and pass a local SI trajectory reference file to `tensorfvm-hysing-rt0`. Use `--formulation rt0_subcells2` for 2 × 2 pressure subcells, `rt0_capillary` for ELVIRA pressure geometry and capillary face work, or `rt0_matched_capillary` for pressure and phase transport both using Youngs normals. These three use explicit stress and the original material momentum. The default remains the relative-material-momentum `rt0_specific_clock` formulation. The package factory accepts the same names through its `formulation` argument.

Use Case 2 in the full 1 × 2 m tank with a 0.5 m bubble, liquid/gas densities 1000/1 kg/m³, dynamic viscosities 10/0.1 Pa s, gravity 0.98 m/s² and tension 1.96 N/m. This entry-point check uses eight cells per diameter. For each published TP2D, FreeLIFE and MooNMD observation in the supplied Lethe reference, recover the two accepted time endpoints. Independently interpolate the archived cell-centre centroid and rise speed from those endpoints. The last three columns compare with the external values using an unweighted RMS over each group's reported sample times. The archived full-history integral uses a different sampling rule. CLI sampling stops when it has bracketed the last requested observation. All times and output values are physical SI, including when computational base units are supplied.

| Model | Accepted steps | Last accepted time (s) | Max archive difference, centroid (m) | Max archive difference, speed (m/s) | TP2D speed RMS (mm/s) | FreeLIFE | MooNMD |
|---|---:|---:|---:|---:|---:|---:|---:|
| rt0_subcells2 | 760 | 3.00000 | 1.11e-16 | 2.78e-17 | 19.306 | 15.347 | 16.893 |
| rt0_capillary | 767 | 3.00000 | 1.11e-16 | 2.78e-17 | 18.150 | 15.037 | 16.415 |
| rt0_matched_capillary | 767 | 3.00000 | 1.11e-16 | 2.78e-17 | 17.899 | 14.999 | 16.289 |

Two source-tree replays and a separately built and installed wheel reproduced the same summary. A Case 1 first-step regression for all three formulations also checks physical pressure, velocity and phase fraction with base units 0.5 m, 0.5 m/s and 1024 kg/m³. [Measured observations and archive digests](artifacts/leg_hysing/installed_pressure_formulations.json) · [Published reference samples](artifacts/leg_hysing/hysing_trajectory_reference.json)

```sh
python -m pip install ".[benchmark]"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
tensorfvm-hysing-rt0 "$d/hysing_trajectory_reference.json" --case 2 --cpd 8 --end 3 --formulation rt0_subcells2
tensorfvm-hysing-rt0 "$d/hysing_trajectory_reference.json" --case 2 --cpd 8 --end 3 --formulation rt0_capillary
tensorfvm-hysing-rt0 "$d/hysing_trajectory_reference.json" --case 2 --cpd 8 --end 3 --formulation rt0_matched_capillary
PYTHONPATH=.:src python scripts/verify_hysing_installed_pressure_modes.py "$d" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/installed_pressure_formulations.json
```
