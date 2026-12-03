# Which vortex velocities survive restriction to parent faces?

The Hysing pressure grid can have several velocity unknowns per parent face. Isolate the effect of keeping only parent face means between viscous solves in a sealed, free-slip 1 m square. Use constant density 1 kg/m³, kinematic viscosity 0.01 m²/s and zero forcing. Set the initial streamfunction to ψ = sin(kx) sin(ky)/k with k = mπ per metre. Its curl gives zero normal velocity and zero tangential stress at every wall. Form initial face averages by vertex differences. The curl is an eigenfunction of the Laplacian with eigenvalue −2k², so its exact Stokes amplitude is exp(−2νk²t). Backward Euler on the continuum mode gives (1 + 2νk²Δt)⁻⁸ at t = 0.04 s, Δt = 0.005 s.

Use four parent cells per side and 2, 4 or 8 children per direction. Both paths use the same RT0 pressure and implicit viscous operator at the same fine resolution. One passes all fine faces to the next step. The other starts each step from the RT0 interpolation of the previous parent means. Report the velocity inner product with each path’s initial sampled mode divided by that mode’s initial squared norm. For m = 4, the streamfunction vanishes at every parent vertex. All integrated parent face fluxes vanish by the fundamental theorem of calculus. Their normalized amplitude is undefined.

| Mode m | Refinement | Exact | Continuum backward Euler | All fine faces retained | Only parent means retained |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0.9921354 | 0.9921393 | 0.9920382 | 0.9841946 |
| 1 | 4 | 0.9921354 | 0.9921393 | 0.9921141 | 0.9702835 |
| 1 | 8 | 0.9921354 | 0.9921393 | 0.9921330 | 0.9461923 |
| 4 | 2 | 0.8813231 | 0.8821935 | 0.8588646 | — |
| 4 | 4 | 0.8813231 | 0.8821935 | 0.8764669 | — |
| 4 | 8 | 0.8813231 | 0.8821935 | 0.8807777 | — |

For m = 1 and 8 children per direction, all-face retention gives 0.9921330 against 0.9921354 exact. Reinitializing the child field from parent means gives 0.9461923. For m = 4 the fine field still has amplitude 0.8807777, though every initial parent mean is zero to roundoff. This isolates a loss of velocity information between steps. The control has constant density and no interface. A moving-bubble improvement requires a separate trajectory comparison.

[Six archived runs](artifacts/leg_hysing/rt0_refined_vortex_retention.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_rt0_refined_vortex_retention.py
python scripts/verify_rt0_refined_vortex_retention.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_refined_vortex_retention.json
```
