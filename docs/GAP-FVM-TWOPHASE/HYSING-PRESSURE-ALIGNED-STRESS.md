# Does the pressure interface normal also transmit viscous shear traction?

On a 2×2 pressure subgrid compare two planar viscous stencils at fixed velocity space, phase volumes, pressure moments and mixture properties. The first fits a new ELVIRA plane to the child fractions. The second uses the normal of the reconstructed parent pressure interface and determines its intercept from each child fraction. Both integrate cell-midline lengths and the vertex shear fractions. Select `--pressure-aligned-stress` for the second stencil. Use `--planar-viscous-stress` for the first.

Independently sample the analytical two-layer velocity uₜ=d/μ at MAC faces for signed interface distance d. The traction equals 1 Pa everywhere and the force density vanishes in the interior. Integrate the exact coarse-cell fractions on a unit square. Reconstruct them with ELVIRA or Youngs and clip the parent planes into four children. Use the same 0.375 fine-cell normal offset in all runs. The score is the maximum interior component force multiplied by the fine spacing and divided by the imposed traction. The table is for liquid/gas viscosity ratio 100; the record contains ratios 0.01 and 1 as well. Both numerical experiments reproduce byte for byte, and projected velocities/pressures are checked in a separate aligned-layer test.

| Stress cells/axis | Normal angle (°) | Pressure reconstruction | Child refit | Inherited normal |
|---:|---:|---|---:|---:|
| 32 | 0 | elvira | 7.1054e-15 | 7.1054e-15 |
| 32 | 0 | youngs | 7.1054e-15 | 7.1054e-15 |
| 32 | 15 | elvira | 0.020656 | 2.1316e-14 |
| 32 | 15 | youngs | 0.68812 | 1.7459 |
| 32 | 30 | elvira | 0.0092031 | 4.3576e-14 |
| 32 | 30 | youngs | 0.87278 | 0.48928 |
| 32 | 45 | elvira | 4.5974e-14 | 4.0423e-14 |
| 32 | 45 | youngs | 5.9713e-14 | 5.7076e-14 |
| 64 | 0 | elvira | 2.1316e-14 | 2.1316e-14 |
| 64 | 0 | youngs | 2.1316e-14 | 2.1316e-14 |
| 64 | 15 | elvira | 0.038089 | 4.2633e-14 |
| 64 | 15 | youngs | 0.68812 | 1.7459 |
| 64 | 30 | elvira | 0.048076 | 4.3576e-14 |
| 64 | 30 | youngs | 0.87278 | 2.3655 |
| 64 | 45 | elvira | 1.7497e-13 | 1.7486e-13 |
| 64 | 45 | youngs | 1.7497e-13 | 1.7486e-13 |

At 64 stress cells per axis and 30°, ELVIRA changes from 0.048076 to 4.3576e-14 when the normal is inherited. Youngs changes from 0.87278 to 2.3655. The benefit depends on the accuracy of the parent normal. The CLI also reproduces its physical trajectory samples using density units of 1 and 999 kg/m³. [All layer observations](artifacts/leg_hysing/rt0_pressure_aligned_stress_layers.json) · [Viscosity sampling control](HYSING-SUBCELL-VISCOSITY-LAYERS.md)

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:scripts
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_rt0_planar_stress.py tests/test_rt0_stokes.py tests/test_hysing_rt0_formulations.py
python scripts/verify_rt0_inherited_traction.py --check-against "$archive/rt0_pressure_aligned_stress_layers.json"
tensorfvm-hysing-rt0 "$archive/hysing_trajectory_reference.json" --case 2 --cpd 8 --end .03 --pressure-refinement 2 --formulation rt0_matched_specific_clock --canonical-material-units --pressure-aligned-stress --density-unit 1 > /tmp/stress-normal-1.json
cmp /tmp/stress-normal-1.json "$archive/rt0_pressure_aligned_stress_cli_1.json"
tensorfvm-hysing-rt0 "$archive/hysing_trajectory_reference.json" --case 2 --cpd 8 --end .03 --pressure-refinement 2 --formulation rt0_matched_specific_clock --canonical-material-units --pressure-aligned-stress --density-unit 999 > /tmp/stress-normal-999.json
cmp /tmp/stress-normal-999.json "$archive/rt0_pressure_aligned_stress_cli_999.json"
```
