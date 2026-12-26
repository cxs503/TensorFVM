# Capillary equilibrium at the Hysing satellite scale

A circle with the area of the larger digitized TP2D satellite has radius 0.0182335 m. In the Case 2 materials with gravity set to zero, the two-dimensional Young–Laplace solution has stationary gas and a pressure jump of 107.495 Pa. Each initial volume fraction integrates the disk over its cell. Each solver advances one capillary time of 0.055641 s in a sealed 0.25 m square. The capillary time uses the sum of the two densities. The pressure diagnostic fits a constant plus a coefficient times gas fraction, including meshes with no pure gas cell. It reproduces the exact sampled pressure jump when the analytic solution holds.

With the known constant curvature supplied at faces, all six resolution/position pairs retain zero velocity within 1.4 × 10⁻¹⁷ m/s, and the relative pressure discrepancy stays below 7 × 10⁻¹⁶. The numerical estimators start from exactly the same pressure and gas distribution. The table gives results for the centre offset by one quarter cell along both axes. The relative phase error integrates absolute changes from the initial cell averages and divides by the gas area.

| Fragment diameter (cells) | Curvature | Pressure jump error | Peak face speed (m/s) | Relative phase error |
|---:|---|---:|---:|---:|
| 1.17 | known | +0.00% | 0.00000 | 0.00% |
| 1.17 | divergence | -17.21% | 0.00447 | 1.42% |
| 1.17 | height_function | -78.59% | 0.00085 | 0.22% |
| 2.33 | known | -0.00% | 0.00000 | 0.00% |
| 2.33 | divergence | +20.10% | 0.02540 | 3.07% |
| 2.33 | height_function | -40.90% | 0.02937 | 5.74% |
| 4.67 | known | -0.00% | 0.00000 | 0.00% |
| 4.67 | divergence | +7.49% | 0.05813 | 3.54% |
| 4.67 | height_function | +0.20% | 0.17625 | 25.56% |
| 1.17 | adaptive_height | -17.21% | 0.00447 | 1.42% |
| 2.33 | adaptive_height | +20.10% | 0.02540 | 3.07% |
| 4.67 | adaptive_height | +15.89% | 0.05778 | 1.65% |

The optional adaptive height function requires each of three neighbouring columns to span opposite pure phases with the same monotone orientation. It tries column half-widths of one to three cells and uses immediate neighbours for the graph derivatives. Where both graph axes are valid, squared normal components weight the two estimates. Where neither is valid, the smoothed divergence estimator supplies curvature. This fallback detects stencils which pass through both sides of a small bubble. The parabolic-graph test checks signed curvature on a rectangular mesh and the thin-layer test exercises the fallback.

## Coupled Case 2 at 16 cells per initial bubble diameter

| Curvature in full stress with harmonic vertex viscosity | TP2D centroid error (m) | TP2D speed error (m/s) | Gas below cut (m²) |
|---|---:|---:|---:|
| divergence | 0.00939 | 0.00774 | 0.007486 |
| height_function | 0.01005 | 0.00575 | 0.005947 |
| adaptive_height | 0.01040 | 0.00636 | 0.006910 |

The static circle test isolates capillarity at a physically relevant length scale. The full rising flow also creates, stretches and exchanges gas through the skirt cut. The independent circle, the prescribed deformations and the coupled comparisons address distinct sources of error. [Measurements, sampled pressures, unit comparisons and commands](artifacts/leg_hysing/fragment_capillary_equilibrium.json) · [Divergence-curvature baseline](HYSING-VERTEX-SHEAR.md) · [Prescribed deformation measurements](HYSING-FRAGMENT-TRANSPORT.md)

On a sinusoidal material graph with exactly integrated cell fractions, the adaptive estimator's weighted RMS curvature error at phase 0.137 falls from 0.02247 m⁻¹ at 16 cells to 0.00565 at 32, 0.00165 at 64 and 0.000406 at 128. The original height function gives 0.07931, 0.02003, 0.00571 and 0.00143 m⁻¹. All four adaptive-height SI and bubble-unit runs reach 3 s. At 16 parent-bubble cells the coupled skirt error remains above all three reference areas, and the adaptive option gives a larger speed discrepancy than the original height function. It remains opt-in.

The corresponding 16-to-32 refinement separates gas and carrier fluxes for the rising and descending streams. [Directional skirt transport](HYSING-DIRECTIONAL-SKIRT-FLUX.md)

The combined regression at code revision c4c22b70 passed 380 tests with five warnings. Reproduce from the repository root with the verification dependencies installed.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q \
    tests/test_hysing_wall_momentum.py tests/test_two_phase*.py tests/test_bubble_rise.py \
    tests/test_hysing_gate.py tests/test_vof_plic_interface.py tests/test_vof_elvira.py \
    tests/test_vof_interface_tracking.py tests/test_height_function_curvature.py
```

The facet-normal estimator also tests the same six static equilibria, smooth waves and coupled rise. [Facet curvature and measured errors](HYSING-FACET-NORMAL.md)

A [two-layer stability comparison](HYSING-INTERFACIAL-MODES.md) measures capillary and gravity response on both sides of the short-wave cutoff and tests five-column curvature against known graph geometry.
