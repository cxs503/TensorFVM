# Pressure transmission on the initial Hysing circle

Use the actual Hysing materials, 0.25 m radius centred at (0.5, 0.5) m in the sealed 1 × 2 m tank, and gravity 0.98 m/s². At rest apply a 10 µs gravity-only impulse to the interior vertical MAC faces. Preserve zero wall-normal velocity. Project using the specified disk and recover the acceleration by dividing the corrected face velocities by the impulse duration.

`tensorfvm.circular_pressure.project_circular_velocity` uses signed radial distance and arc length along the supplied interface to express continuous pressure and continuous normal acceleration. In the curved coordinates the gradient of arc length has magnitude R/r. Split each MAC face at its exact circle intersections and integrate the transmitted flux separately on each side using five-point Gaussian quadrature. Both fits weight pressure residuals by inverse density. The conservative flux assembly and sealed pressure gauge are shared with the [planar solver](SEALED-PLANAR-PROJECTION.md). The pressure-only entry point also supports an outer ring of prescribed pressures. A radial quadratic pressure regression returns the same exact acceleration on both sides of the curved material boundary.

Compare to the independent finite-box interior and exterior multipoles on the original material cases. Measure the disk core (r/R < 0.75) and rim (0.75 < r/R < 1) using 24 radial and 256 angular samples. Separately extrapolate the one-sided acceleration traces and compare their tangential jump both to the continuum jump and to the independently sampled exact face field. Repeat the pressure solve with a density unit of 1000 kg/m³. All table entries are acceleration RMS errors in m/s² for Case 2.

| Cells/diameter | Pressure rule | Core | Rim | Tangential jump | Tangential jump vs matched exact sampling |
|---:|---|---:|---:|---:|---:|
| 8 | parallel PLIC | 0.246212 | 0.646615 | 0.156948 | 0.196196 |
| 8 | disk 1 | 0.0160466 | 0.269248 | 0.190067 | 0.0153697 |
| 8 | disk 2 | 0.0119591 | 0.28069 | 0.180438 | 0.00889918 |
| 16 | parallel PLIC | 0.105533 | 0.467799 | 0.197229 | 0.205443 |
| 16 | disk 1 | 0.00318612 | 0.194726 | 0.0811017 | 0.00684651 |
| 16 | disk 2 | 0.000611972 | 0.199889 | 0.0783492 | 0.00258408 |
| 32 | parallel PLIC | 0.0698766 | 0.447208 | 0.226818 | 0.229911 |
| 32 | disk 1 | 0.000633165 | 0.144485 | 0.028078 | 0.00395076 |
| 32 | disk 2 | 8.86963e-05 | 0.145797 | 0.0273899 | 0.00095394 |
| 64 | parallel PLIC | 0.0310994 | 0.284486 | 0.17649 | 0.177048 |
| 64 | disk 1 | 0.000144235 | 0.103317 | 0.00872067 | 0.0024708 |
| 64 | disk 2 | 1.30946e-05 | 0.10351 | 0.00827669 | 0.000296821 |

Across the 16 pairs the largest corrected divergence was 1.258e-11 s⁻¹, the largest velocity difference after restoring SI units was 6.5876e-14 m/s and the largest pressure difference was 2.9355e-07 Pa. The calibrated jump comparison includes the interpolation and extrapolation applied to the independent reference. This first-step test holds the disk fixed. The evolving bubble at three seconds requires a changing interface and independent shape, trajectory and unit checks.

[All circular solutions](artifacts/leg_hysing/circular_pressure_transmission.json) · [Reference sampling and parallel PLIC baseline](HYSING-TRACE-SAMPLING-ERROR.md) · [Core and rim baseline](HYSING-PRESSURE-LINK-ENERGY-BOUND.md)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_circular_pressure.py tests/test_sealed_planar_projection.py tests/test_planar_pressure.py
python scripts/verify_hysing_disk_transmission.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/circular_pressure_transmission.json
```

[Constant surface tension and the cylindrical Young–Laplace pressure jump](CIRCULAR-LAPLACE-BALANCE.md)
