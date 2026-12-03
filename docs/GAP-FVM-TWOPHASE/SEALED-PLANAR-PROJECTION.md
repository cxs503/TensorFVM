# Recovering a divergence-free velocity in a sealed two-fluid tank

`tensorfvm.planar_pressure.project_planar_velocity` takes horizontal and vertical MAC velocities, time step, grid spacing and a fixed planar interface. The walls have zero normal velocity. It solves for the zero-mean pressure correction with the shared multipoint face fluxes. The corresponding pressure-only entry point accepts `boundary_pressure=None` and a compatible source. One redundant equation is removed for the sparse solve. The input velocities can be reused after projection.

On a 1 m square, generate a discrete divergence-free velocity using corner streamfunction 0.035 sin²(πx)sin²(πy). Add the negative of an independently known pressure impulse over 0.025 s. Use p = (ρg + ρd) max(1−r²/R², 0)⁴ in SI numerical units, where d is the signed normal distance to the interface, r is the radius about (0.48, 0.53) m and R = 0.31 m. At the interface the pressure and normal acceleration are continuous. Since the support is inside the tank, the pressure correction has zero normal flux at each wall. The target is the original corner-curl velocity and the manufactured cell-centre pressure shifted to zero mean.

Integrate each exact acceleration component along the MAC face, splitting it at the support circle and the material interface before Gaussian quadrature. Compare five and eight nodes per subsegment. Run two density ratios, five interface angles, three square grids and both local pressure fits. The table gives the worst RMS over the ten orientations and material cases at each resolution.

| Cells/side | Velocity, affine (m/s) | Velocity, quadratic (m/s) | Pressure, affine (Pa) | Pressure, quadratic (Pa) |
|---:|---:|---:|---:|---:|
| 16 | 0.0828412 | 0.00479296 | 5.33696 | 4.28179 |
| 32 | 0.026272 | 0.000845776 | 1.25655 | 0.23534 |
| 64 | 0.00704348 | 0.000141177 | 0.515312 | 0.0299051 |

The maximum absolute corrected divergence across all 60 solves was 8.5095e-12 s⁻¹. Changing the reference quadrature order changed an acceleration by at most 3.5527e-15 m/s². Compare the velocity error alongside divergence: both fits close the local balances while giving different velocities. These observations cover a fixed straight interface in a closed square.

[Input and reference for the rim-pressure problem](PLANAR-PRESSURE-SOLVE.md) · [Complete sealed results](artifacts/leg_hysing/sealed_planar_projection.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_planar_pressure.py tests/test_sealed_planar_projection.py
python scripts/verify_sealed_planar_projection.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/sealed_planar_projection.json
```

[Initial Hysing disk with curved pressure transmission](HYSING-CIRCULAR-PRESSURE-TRANSMISSION.md)
