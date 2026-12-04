# Isolate viscosity sampling in the RT0 subcell solve

Use `--parent-viscosity` with the implicit mixture-stress model to give all stress subcells in a transport cell the same parent liquid fraction when assembling viscosity. Keep the refined pressure basis, velocity unknowns, inertia, pressure gradient, body force and interface geometry unchanged. Compare against the usual cut-subcell fractions on the same stress grid. With one subcell, zero viscosity or equal fluid viscosities, the independent regression compares both full projected velocities and pressures.

A planar interface in a unit square has signed distance d, unit normal n, and tangential velocity u=(−nᵧ,nₓ)d/μ on both sides, using μ=1 on the negative side and μ=ratio on the positive side in Pa·s. The velocity is continuous at d=0, the shear traction is 1 Pa, and the interior force density is zero. Displace the plane 0.375 stress cells along its normal, evaluate the exact face velocities, integrate the plane fractions, and apply the discrete stiffness. For the parent control integrate the plane directly on cells of width 2h. Report the dimensionless maximum component residual h|f|/traction away from the boundary. Each resolution uses the indicated fractional-cell offset. The table shows all unequal-viscosity cases; the archive also contains equal-material controls, sampled dissipation and transpose defects.

| Stress cells/axis | Normal angle (°) | Viscosity ratio | Fine-material residual | Parent-material residual |
|---:|---:|---:|---:|---:|
| 16 | 0 | 0.01 | 0.809149 | 0.903447 |
| 16 | 0 | 100 | 1.217660 | 1.414642 |
| 16 | 30 | 0.01 | 1.580146 | 3.216116 |
| 16 | 30 | 100 | 1.611603 | 3.327756 |
| 16 | 45 | 0.01 | 1.042954 | 3.461967 |
| 16 | 45 | 100 | 0.854334 | 1.310170 |
| 32 | 0 | 0.01 | 0.809149 | 0.903447 |
| 32 | 0 | 100 | 1.217660 | 1.414642 |
| 32 | 30 | 0.01 | 1.702983 | 4.048773 |
| 32 | 30 | 100 | 1.672825 | 4.068471 |
| 32 | 45 | 0.01 | 1.042954 | 3.461967 |
| 32 | 45 | 100 | 0.854334 | 1.310170 |

Two independent layer runs gave identical JSON. Canonical Hysing CLI runs using density units 1 and 999 kg/m³ produced the same physical samples. [Layer residuals](artifacts/leg_hysing/rt0_subcell_viscosity_layers.json) · [Coupled pressure subdivision baseline](HYSING-IMPLICIT-PRESSURE-SUBCELLS-24.md)

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:scripts
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_rt0_stokes.py tests/test_rt0_planar_stress.py tests/test_hysing_rt0_formulations.py
python scripts/verify_rt0_viscosity_subcells.py --check-against "$archive/rt0_subcell_viscosity_layers.json"
tensorfvm-hysing-rt0 "$archive/hysing_trajectory_reference.json" --case 2 --cpd 8 --end .03 --pressure-refinement 2 --formulation rt0_matched_specific_clock --canonical-material-units --parent-viscosity --density-unit 1 > /tmp/viscosity-1.json
cmp /tmp/viscosity-1.json "$archive/rt0_parent_viscosity_cli_1.json"
tensorfvm-hysing-rt0 "$archive/hysing_trajectory_reference.json" --case 2 --cpd 8 --end .03 --pressure-refinement 2 --formulation rt0_matched_specific_clock --canonical-material-units --parent-viscosity --density-unit 999 > /tmp/viscosity-999.json
cmp /tmp/viscosity-999.json "$archive/rt0_parent_viscosity_cli_999.json"
```
