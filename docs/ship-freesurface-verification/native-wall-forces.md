# Native VOF wall-force diagnostic (2026-12-14)

This is an opt-in diagnostic for the existing fixed-hull polyhedral VOF solver, implementing the first part of [Issue #1609](https://github.com/cxs503/TensorFVM/issues/1609). It does not change the flow discretization or certify ship resistance.

## Sign and pressure convention

Let S_f be the owner-outward fluid face area vector, pointing into the solid at a hull wall. The reported traction is force **on the solid**. Define gh_f = -g(z_f-waterline), rho_f = the new owner-cell mixture density, and p*_P = the projected owner modified reduced pressure. The combined modeled normal pressure force is (p*_P+rho_f gh_f) S_f. In SST, this modified pressure already absorbs 2 rho k/3. For diagnostic decomposition, subtract the new owner k isotropic term from mechanical pressure and report the isotropic modeled stress separately; their sum is exactly the combined pressure. Do not add it again.

For the viscous part use the exact implicit momentum wall diffusion conductance D_f (including existing lagged SST wall viscosity if enabled), and actual pre-projection momentum predictor U*_P. The force on the solid is D_f (U*_P-U_wall), the negative of the discrete wall contribution on the fluid. Retain the full vector, and separately record its normal and tangential projections. The existing explicit transpose/deviatoric correction is zero on boundary faces, so no extra boundary gradient traction is invented. This is an operator-specific discrete force, not a claim that arbitrary-mesh physical wall shear or the whole projected momentum balance has been validated.

Positive towing resistance for the TensorShip +x-forward convention equals minus the x component of the solid force. For a generic wall, the "drag" fields are simply this signed projection.

## Usage

Add `"force_patches": ["hull"]` to the existing native case JSON; only explicitly named nonempty no-slip wall patches are accepted. Run the same native case runner on an actual validated polyMesh:
```sh
tensorfvm-ship-vof CASE settings.json NEW_OUTPUT --backend cpu
```

Each actual step emits wall_forces in history.jsonl and one row per requested patch in forces.jsonl, with time_s, dt_s, step, patch, pressure_drag_N, viscous_drag_N, total_drag_N and vector components. force-diagnostics.json records the method, pressure convention, sign and patch sizes. The force fields are not a verified TensorShip evidence package; retain mesh/source identities and real convergence/reference records. Omit force_patches to preserve existing output and avoid diagnostic cost. CUDA uses the same array-backend implementation, but no GPU run is claimed.

## Executed numerical verification

Run:
```sh
python -m pytest -q tests/test_native_vof_wall_forces.py tests/test_native_vof_force_cpu.py
python tests/test_native_vof_force_cpu.py
```

Actual local CPython 3.13.5, NumPy 2.3.5, SciPy 1.17.0 (CPU, no PyAMG): **14/14 passed**. The copied native solver, backend, force module, and two test files matched the remote Git blob identities; the local harness uses an independent in-memory Cartesian mesh and the upstream _face_data function rather than importing the full OpenFOAM parser/package. See [exact archived force samples](evidence/native-force-samples-20261214.csv) (54 solver steps, 90 patch rows; CSV Git blob e7497ead640e95667def75a0bfd797f022e15be7).

| Case | Cells | Actual force | Maximum velocity/error | Water budget m3 |
| --- | ---: | --- | ---: | ---: |
| submerged 1 m cube | 208 | Fz=10055.25 N; Fx=-4.55e-13 N | 0 | 0 |
| submerged 1 m cube | 1664 | Fz=10055.25 N; Fx=-5.68e-14 N | 0 | 0 |
| submerged 1 m cube | 13312 | Fz=10055.25 N; Fx=-1.42e-14 N | 0 | 0 |
| Couette | 48 | bottom Fx=-0.357 N | 1.11e-16 m/s | -8.33e-19 |
| Couette | 192 | bottom Fx=-0.357 N | 1.11e-16 m/s | 0 |
| Couette | 768 | bottom Fx=-0.357 N | 1.11e-16 m/s | 0 |

Cube: 6 steps of 0.01 s, closed body fully submerged, rho=1025 kg/m3, g=9.81 m/s2, theoretical upward force 10055.25 N. Each step with/without diagnostic has identical U, p and alpha arrays. Couette: 12 steps, initial exact linear velocity, gap 0.2 m, mu=0.03 Pa s, moving wall -1.4 m/s, area 1.7 m2; opposite wall forces agree with analytic mu A U/H and cancel. The steady solution is preserved, not a transient convergence claim. Additional independent FV solves (4/16/64 cells) and pure array tests cover pressure sign, gauge invariance, SST algebra and invalid inputs.

Source blob identities: native_vof3d.py 26f921377cecef6529416ecf4fe7136f977aeaf0; vof_backend.py d9aeddf6307b69a54d96bb21a97cd526a450f386; native_vof_wall_forces.py acd5730f9e4a24bbb44efc33e5cffab79dfc96ce; test_native_vof_wall_forces.py 31e1f294d2e9c0a9461ee1989a712e65200529d8; test_native_vof_force_cpu.py ef09959d85c87de74ac1e5945f1c6573b10c62d1. Full repository/CLI parser, actual SST integration and CUDA tests are added or retained, not locally executed.

## Remaining acceptance

Free-surface-cut pressure reconstruction, SST wall-treatment sensitivity, nonorthogonal meshes, full momentum budget and independent reference drag require further validation. In particular no 20 m yacht body-fitted polyMesh or towing result has been generated in this increment. Do not use the analytical fixture forces as yacht drag or repin previously frozen TensorShip plans to unmerged source. Once this PR is merged, generate versioned new case plans with the accepted solver revision, force_patches enabled, valid mesh and full force histories; preserve all original plan identities and existing grid/time/reference gates.
