# Initializing pressure from known gas-layer boundaries

Call `solver.initialize_layered_hydrostatic_pressure([(lower, upper), ...])` with gas intervals in increasing order, measured from the tank floor in solver length units. The material outside the intervals is liquid. Supply the corresponding volume fractions via `set_alpha`. The method sets the full pressure with atmospheric datum at the top face. It sums the weight of complete overlying rows and the first vertical density moment inside the current row. Adjacent gas intervals may touch. The empty list gives pure liquid.

Use the [embedded gas film benchmark](HYSING-HORIZONTAL-GAS-FILM.md) with Hysing Case 2 material properties, 24 cells per diameter and three translations of a quarter-cell film. Restore pressure in Pa and compare all initialized cells directly with independent split trapezoidal integrals in two unit systems. The independent projection control in the same archive still uses just volume fractions and flat-interface RT0 dynamics. Passing the missing geometric information during initialization does not supply that information to later time steps.

| Bottom / dy | Top / dy | Maximum absolute initial error (Pa) |
|---:|---:|---:|
| 42.25 | 52.75 | 5.91172e-12 |
| 48 | 48.25 | 6.13909e-12 |
| 48.375 | 48.625 | 6.13909e-12 |
| 48.75 | 49 | 6.13909e-12 |

[Both unit systems and the projection control](artifacts/leg_hysing/case2_initialized_gas_films.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_two_phase_projection.py
python scripts/verify_hysing_horizontal_film.py --verify-initializer --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_initialized_gas_films.json
```
