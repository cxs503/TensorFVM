# Local RT0 traction error on the exact Hysing circle

For a static two-dimensional gas disk of radius 0.25 m with surface tension 1.96 N/m, the Young–Laplace gas overpressure is 7.84 Pa. With the solver's liquid-indicator gradient, the prescribed scalar jump is liquid minus gas, or −7.84 Pa. Sample the solver's actual bilinear vertex-jump field at the initial analytic circumference on four placements and three grids. Integrate with arclength weighting, splitting the circle at every crossed grid line. The 12- and 24-point Gauss–Legendre rules must agree on each moment within 3×10⁻¹² Pa. A separate regression integrates a constant plus xy about the circle centre, whose exact nonconstant RMS is R²/√8 for unit coefficient.

Signed bias is the mean of numerical minus exact jump. Spatial standard deviation subtracts the numerical mean. Their squares sum to squared RMS error. The table uses the centre displaced by (0.25, 0.375) cells. The [full record](artifacts/leg_hysing/rt0_circle_traction_spread.json) also gives the centred, reflected and diagonal placements. These are initial traction errors; the independently integrated [resting and rising bubble trajectories](HYSING-FIVE-HEIGHT-INTERFACE-TRACTION.md) measure pressure and velocity after evolution.

| Cells/diameter | Height columns | Signed bias (Pa) | Spatial standard deviation (Pa) | RMS error (Pa) |
|---:|---:|---:|---:|---:|
| 8 | 3 | -0.28865 | 0.08442 | 0.30074 |
| 8 | 5 | -0.16858 | 0.17656 | 0.24411 |
| 16 | 3 | -0.06551 | 0.02426 | 0.06986 |
| 16 | 5 | -0.02402 | 0.04212 | 0.04849 |
| 24 | 3 | -0.02796 | 0.00907 | 0.02939 |
| 24 | 5 | -0.00790 | 0.01597 | 0.01782 |

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:scripts
python -m pytest -q tests/test_rt0_interface_jump.py
python scripts/verify_hysing_circle_traction.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_circle_traction_spread.json
```
