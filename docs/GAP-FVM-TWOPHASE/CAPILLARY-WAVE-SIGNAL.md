# Capillary-gravity frequency from a signed surface mode

An audit of the older capillary damping runner with its standard short-wave tank found a uniform initial liquid field. Its initializer compared the horizontal coordinate to the intended water depth. With a 0.1 m tank length and 0.5 m depth, every cell is below that numerical threshold. At revision 40cda653 a 20 × 30 pure-capillary control over 0.05 analytical periods recorded zero amplitude and returned zero frequency error. A missing frequency or damping measurement now yields an unavailable error and a failed comparison in the aggregate report.

The repaired public capillary benchmark uses the atmospheric standing-wave integrator. It releases a cosine of amplitude 0.005 m, samples the phase field over the cells, and observes the signed cosine coefficient of the column heights. The actual initial mode is 0.004980 m on both observation grids. The squared analytical frequency is (gk + σk³/ρ) tanh(kh). The horizontal resolution is 20 cells per wavelength and the water depth is five wavelengths. Each run spans three theoretical periods. Angular frequency is obtained from the time between measured zero crossings. The no-gravity and zero-surface-tension branches isolate each restoring force.

| Vertical cells | k Δy | Gravity + capillarity error | Gravity only | Capillarity only |
|---:|---:|---:|---:|---:|
| 30 | 2.094 | −34.35% | −33.94% | −66.82% |
| 120 | 0.524 | −15.59% | −14.83% | −58.36% |

The analytical pure-capillary frequency is 4.28436 rad/s. Vertical refinement at fixed horizontal resolution increases the measured frequency from 1.42138 to 1.78415 rad/s. This dispersion gap remains open. The standard 10 cm wave in water is dominated by gravity when both restoring forces are present. Its combined frequency alone provides little information about pure-capillary accuracy. These comparisons use adaptive-height curvature and the existing blended volume-fraction transport. The damping estimate uses the log slope of absolute mode peaks from complete oscillation lobes. In the 120-row pure-capillary run the fitted rate is −0.07284 s⁻¹ against a theoretical decay rate of +0.007896 s⁻¹. The 30-row pure-capillary run has too few complete lobes for a decay estimate. A manufactured damped cosine independently checks the sign, units and fitting formula.

On the original 20 × 30 grid over five theoretical periods, the measured frequency misses the reference by 38.07%. Keeping the same 1 m tank, horizontal resolution and five-period observation while refining to 240 vertical cells reduces the magnitude of that error to 10.37%, with nine measured crossings. Further horizontal refinement to 40 × 240 gives nine crossings and an 11.72% discrepancy. The two refined results meet 15% and do not establish convergence to the 5% physical target. The original 20 × 30 15% relaxed physical gate remains explicitly recorded as an expected test failure. Loss of signal and errors above 40% still fail the regression normally. A separate finite-depth tank with H = 0.10 m and h = 0.05 m has the same wavelength, amplitude, grid count and material properties. Its smaller vertical spacing resolves the velocity decay length. It has nine zero crossings and a 9.35% frequency discrepancy over five periods. The formal 5% frequency and 10% damping criteria remain unchanged. [Time series, zero crossings and physical inputs](artifacts/capillary_wave_signal.json) · [Independent liquid-drop oscillation](CAPILLARY-DROP-OSCILLATION.md)

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/verify_capillary_mode_signal.py
```

The original deep-tank five-period comparison can be repeated on each refinement mesh with the public solver. The solver receives the requested mesh dimensions on each run.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python - <<'PYTHON'
from tensorfvm.vof_free_surface_verification import CapillaryWaveConfig, run_capillary_wave

for nx, ny in ((20, 30), (20, 240), (40, 240)):
    run = run_capillary_wave(CapillaryWaveConfig(nx=nx, ny=ny, n_periods=5.))
    print(nx, ny, len(run["zero_crossings_s"]), run["frequency_error"])
PYTHON
```

With both restoring forces and both viscosities set to zero, an initially motionless cosine retains its signed amplitude throughout the historical one-second observation window. Its measured frequency and damping rate are unavailable.

Across the two-phase, VOF, Hysing, height-function and bubble verification suites, 641 tests pass. The original deep-tank frequency test is the one expected physical miss. Reproduce the combined selection from the repository root.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q -rx \
  tests/test_hysing_wall_momentum.py tests/test_two_phase*.py tests/test_twophase_vof_verification.py \
  tests/test_bubble_rise.py tests/test_hysing_gate.py tests/test_vof_*.py tests/test_height_function_curvature.py
```

The pure-capillary release has also been tested with reflected contact angles, complete-column graph curvature and atmospheric geometric phase transport. [Impulse, frequency and damping by grid and wave amplitude](ATMOSPHERIC-CAPILLARY-GRAPH.md)
