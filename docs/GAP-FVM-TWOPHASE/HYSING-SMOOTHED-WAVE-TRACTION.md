# Nonuniform capillary traction after a conservative curvature exchange

Use five-column height curvature and the solver's reconstructed bilinear RT0 pressure jump. Optionally exchange curvature between face-adjacent mixed cells before interpolating to vertices. Set w=α(1−α); for each shared edge add min(wᵢ,wⱼ)(κⱼ−κᵢ)/8 to the first cell's weighted curvature and subtract it from the second. All transfers use the original curvature. The update preserves the mixture-weighted sum. Each cell exchanges at most half its weight across all four neighbours, so the new value stays inside the local curvature range. `--smooth-jump` enables this option with `rt0_matched_specific_jump`; the published comparisons use `--fourth-order-jump`.

Set z=0.5+0.07 cos(2πx+φ) m on a square unit domain, wavelength 1 m, liquid below the interface and surface tension σ=1.96 N/m. Integrate the exact cell fractions. Along the analytic interface, the pressure jump is σ(−z″)/(1+z′²)^(3/2). Compare the numerical bilinear jump at the actual interface with this value by arclength on the fixed interval 0.125≤x≤0.875 m. Split at each grid crossing; 12- and 24-point Gauss integrals agree within 10⁻¹¹ in their respective units. The independent flat-interface test has affine residual q=x and exact RMS √(0.5²+0.75²/12) Pa.

| Cells/wavelength | Phase (rad) | Original RMS (Pa) | Smoothed RMS (Pa) |
|---:|---:|---:|---:|
| 32 | 0.0 | 0.102048 | 0.129312 |
| 32 | 0.31 | 0.097601 | 0.122789 |
| 64 | 0.0 | 0.049680 | 0.062863 |
| 64 | 0.31 | 0.048419 | 0.061538 |
| 128 | 0.0 | 0.022408 | 0.027995 |
| 128 | 0.31 | 0.023147 | 0.029271 |

On the static 0.25 m radius circle, shifted by (0.25,0.375) cells on the 16-cell/diameter grid, the standard deviation goes from 0.04212 to 0.04102 Pa. The cosine interface has spatially varying physical curvature: the RMS error increases in 6 of 6 comparisons. Both records reproduced byte for byte. These measurements test the initial capillary load. [Baseline circle](HYSING-CIRCLE-TRACTION-SPREAD.md) · [Circle data](artifacts/leg_hysing/rt0_smoothed_curvature_circle.json) · [Wave data](artifacts/leg_hysing/rt0_smoothed_curvature_wave.json)

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:scripts
python -m pytest -q tests/test_hysing_rt0_formulations.py tests/test_rt0_interface_jump.py
python scripts/verify_hysing_circle_traction.py --smooth-jump --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_smoothed_curvature_circle.json
python scripts/verify_rt0_wave_traction.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_smoothed_curvature_wave.json
```
