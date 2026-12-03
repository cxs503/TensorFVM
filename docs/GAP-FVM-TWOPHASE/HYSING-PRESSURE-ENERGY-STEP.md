# Kinetic energy of the pressure projection on a deformed Hysing interface

Run the [Case 2 moving PLIC trial](HYSING-MOVING-PLIC-PRESSURE.md) from rest in SI units at 8 cells per diameter. Freeze the first tentative MAC field where projection produces a maximum absolute face speed greater than both 2 m/s and four times the tentative maximum. This diagnostic picks a reproducible step starting at 1.9953209911 s, with a 0.00367072596 s time increment. Its peak face speed changes from 0.661142 to 18.107770 m/s under quadratic reconstruction, even though the projected maximum divergence is only 1.31 × 10⁻¹⁰ s⁻¹.

## Constrained projection and independent reference

The optional CPU function `tensorfvm.bounded_plic_pressure.project_bounded_plic_velocity` uses the arithmetic face-mass kinetic energy on a sealed square MAC grid. If the interface projection increases energy it computes a second, mass-orthogonal pressure projection. It returns the largest weight in [0,1] on the line between the two projected velocities for which the kinetic energy stays within the predictor energy. Both endpoints satisfy the discrete divergence constraint. To reproduce a velocity correction use the two weighted endpoint fluxes. The returned pressure is the same blend of the endpoint pressure fields.

Write the weighted squared norm as ‖v‖² = Σ m v². For tentative velocity w, orthogonal endpoint b and direction d from b toward the fitted field, the limiting weight solves ‖d‖²θ² + 2⟨b,d⟩θ − ‖w−b‖² = 0. Independently compute b by weighted least squares on the curls of interior vertex streamfunctions with zero wall boundary. Use bisection on the energy inequality for the reference weight. The original predictor has energy 37.24365 J/m (per metre of out-of-plane depth). Both constrained fits recover that energy to roundoff.

| Fit order | Unconstrained energy / incoming | Unconstrained peak (m/s) | PLIC weight | Constrained peak (m/s) | Difference from independent fields (m/s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.2161671 | 1.738752 | 0.0106267 | 0.655661 | 3.5e-14 |
| 2 | 29.5785039 | 18.107770 | 0.0300739 | 0.664494 | 3.44e-14 |

The constrained quadratic result has maximum divergence 4.23 × 10⁻¹² s⁻¹. These controls establish an energy and divergence property for a pressure step; accuracy of the full moving gas–liquid trajectory, capillary response and terminal skirt requires separate measurements. The standard two-phase time integrator keeps its existing pressure model. The moving benchmark accepts `--model plic_bounded` for coupled trials.

[Exact input faces and fractions](artifacts/leg_hysing/moving_pressure_spike_input.json) · [Energy, mass-orthogonal reference and bisection](artifacts/leg_hysing/moving_pressure_spike.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_bounded_plic_pressure.py tests/test_plic_pressure.py tests/test_hysing_moving_pressure.py tests/test_planar_pressure.py
python scripts/verify_hysing_pressure_energy_step.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/moving_pressure_spike_input.json --reconstruct --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/moving_pressure_spike.json
```
