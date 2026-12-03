# Coupled RT0 viscosity for inclined constant-traction shear

Select `planar_viscous_stress=True` in the coupled RT0 projection or in `make_hysing_rt0_solver`. The installed Hysing command accepts `--planar-viscous-stress`. Use the PLIC intersection lengths on the two cell midlines for normal strains and the effective planar shear fraction at vertices. Each stress contribution still has the form BᵀμB with nonnegative viscous weights. Both boundary closures and the original timestep estimator are retained.

## Independent local and coupled controls

A planar interface has signed distance d. With unit traction and piecewise constant viscosity μ, the exact tangential speed is d/μ and the stress tensor is constant, so its interior divergence is zero. Sample the exact velocity on MAC faces and apply the actual implicit stiffness. Exclude the boundary closure where the infinite-layer solution has different boundary conditions. Compare five inclinations, two subcell offsets, two grids, three material orderings and both stencils. The dimensionless defect is h times the largest interior force-density error divided by the imposed traction.

| Liquid/gas viscosity ratio | Maximum baseline defect | Maximum reconstructed defect |
|---:|---:|---:|
| 0.01 | 1.8591 | 2.1316e-14 |
| 1 | 2.1316e-14 | 2.1316e-14 |
| 100 | 1.8154 | 2.8422e-14 |

Separately solve twelve independently assembled mixed pressure/velocity systems using a direct dense solve and a tensor stress-divergence stencil. Across the two lid conditions, two units and three viscosity pairs, including one inviscid phase, maximum differences are below 1.19×10⁻¹⁴ m/s and 1.92×10⁻¹¹ Pa.

## Moving bubble

Use Hysing Case 2, 8 cells per initial diameter and identical SI material transport, curvature and RT0 pressure options. Each model advances independently to 3 s. Each reference column gives the 0.01–3 s rise-velocity RMS (mm/s), the final skirt area difference (cm²) and its intersection over union.

| Stencil | TP2D | FreeLIFE | MooNMD |
|---|---:|---:|---:|
| rt0_specific_clock | 15.940 / 164.08 / 0.076 | 12.883 / 175.55 / 0.114 | 14.533 / 179.26 / 0.031 |
| rt0_planar_stokes | 10.956 / 100.66 / 0.151 | 7.303 / 108.85 / 0.209 | 9.767 / 117.55 / 0.074 |

A separate shared-step density-unit comparison at 999 kg/m³ has peak fraction error 1.7466e-07 and velocity error 3.4096e-06 m/s. Full unit gate: False.

[Analytic and dense controls](artifacts/leg_hysing/rt0_planar_stress.json) · [Physical trajectory](artifacts/leg_hysing/rt0_planar_stokes_history_8.json) · [Unit trajectory](artifacts/leg_hysing/rt0_planar_stokes_units_8.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_rt0_planar_stress.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_planar_stress.json
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 8 --relative-momentum --model rt0_planar_stokes --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_planar_stokes_history_8.json
python scripts/verify_hysing_moving_pressure.py "$ref" --cells 8 --duration 3 --relative-momentum --model rt0_planar_stokes --density-unit 999 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_planar_stokes_units_8.json
```
