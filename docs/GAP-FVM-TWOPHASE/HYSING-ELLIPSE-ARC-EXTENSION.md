# Extending circular curvature on a deformed gas interface

An exact circle has constant curvature. An ellipse changes curvature most rapidly near its narrow tips. Test the one-face extension used in the [moving bubble comparison](HYSING-EXTENDED-ARC-TRAJECTORIES.md) on 15 prescribed interfaces. Use a 1 m square, centre (0.487, 0.493) m and semiaxes a = 0.28 m and b = a / axis ratio. Initialize fractions by integrating cell edges in unit-disk coordinates. Independently split the parametric ellipse at its Cartesian face crossings, integrate arc length by 12-point Gaussian quadrature and obtain turning angle from the unwrapped tangent. For exterior liquid the reference mean curvature on each intersected cell is −Δθ/Δs.

Weight each absolute curvature error by arc length and divide the sum by 2π. Count receiving cells on the exact interface. The check also verifies the area πab, the full turn 2π and bitwise preservation outside the receiver mask. At 64 × 64 with axis ratio 4 and angle 0°, eight receivers occupy 9.79% of the arc. Their contribution to total relative error rises from 6.65% to 27.21%. The total rises from 12.17% to 32.74%. This is a prescribed geometry control for the surface-force operator.

| Cells per side | Axis ratio | Angle (°) | Receivers | Receiving arc (%) | Original L1 (%) | Extended L1 (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 0 | 3 | 1.431 | 0.03488819 | 4.344713e-06 |
| 32 | 2 | 0 | 6 | 7.244 | 4.767345 | 4.610424 |
| 32 | 2 | 31 | 4 | 7.145 | 3.235022 | 6.896013 |
| 32 | 4 | 0 | 7 | 19.305 | 23.32772 | 60.05513 |
| 32 | 4 | 31 | 8 | 11.001 | 19.21572 | 20.46071 |
| 64 | 1 | 0 | 2 | 0.089 | 0.0007911312 | 2.153059e-08 |
| 64 | 2 | 0 | 1 | 0.486 | 1.838468 | 1.844598 |
| 64 | 2 | 31 | 4 | 3.193 | 1.070333 | 1.262335 |
| 64 | 4 | 0 | 8 | 9.788 | 12.17453 | 32.74 |
| 64 | 4 | 31 | 6 | 5.563 | 9.740309 | 24.22661 |
| 128 | 1 | 0 | 0 | 0.000 | 2.051749e-10 | 2.051749e-10 |
| 128 | 2 | 0 | 0 | 0.000 | 0.641567 | 0.641567 |
| 128 | 2 | 31 | 1 | 0.097 | 0.3921221 | 0.3868668 |
| 128 | 4 | 0 | 5 | 1.777 | 5.260847 | 5.425929 |
| 128 | 4 | 31 | 4 | 2.310 | 2.937867 | 6.536554 |

[Full measurements](artifacts/leg_hysing/ellipse_arc_extension.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_ellipse_arc_extension.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_arc_extension.json
python -m pytest -q tests/test_height_function_curvature.py -k circular_extension
```
