# Verification of wall momentum, rise speed and free-surface wave periods

## Sealed bubble in gravity units

The legacy Eötvös/Morton runner requested a closed tank without setting a pressure datum and caught the resulting exception. At revision c4c22b70 it returned zero steps, zero rise velocity and zero mass drift. A repeated test at Eo = 1.23, Mo = 2.63e-11 and density and viscosity ratios of 1000 and 55 now reaches dimensionless time 2. The two-dimensional rectangular tank is four diameters wide and eight high. The liquid density, gravity and bubble diameter are the scales. The preparation uses Δρ for Eo and Mo, exact circle/cell intersections, a sealed zero-mean pressure correction and, for PLIC, consistent mass and momentum fluxes.

The velocity estimate is signed centroid displacement over the final 20% of physical time. At 16 cells per diameter the mean is 0.8380 in units of √(gd), with 0.8245 and 0.8514 in the two halves of that window. The remaining acceleration limits its interpretation as a terminal velocity. Gas-area drift is 1.77e-14 and the run takes 579 steps. The 8-cell estimate is 0.7582. The retained simplified Reynolds-number correlation gives 0.04328, so its 15% physical acceptance gate fails. The independent three-dimensional Mendelson/Fan–Tsuchiya wave-analogy value is 1.4977, giving a 44.05% discrepancy at 16 cells. Confinement, dimensionality, time to terminal motion and resolution remain relevant. [Correlation definitions and dimensional conventions](../../src/tensorfvm/verification/bubble_rise.py)

## Atmospheric rectangular tank

The atmospheric wall option advances the tangential MAC faces adjacent to the floor and sides. It uses odd reflection at the no-slip floor and zero normal derivatives for tangential velocity at the sidewalls and atmospheric top. A manufactured diffusion test exercises both side columns and both horizontal boundaries. The existing atmospheric face-pressure datum supplies the projection. In the original 120 × 60 dam calculation the first side column retained a high liquid tip, and the arbitrary 3000-step limit stopped the nominal 0.5 s run at 0.480697 s. The repaired benchmark uses the physical gravity-release speed and solver stability limits, and advances to the specified endpoint. Front travel is measured from the initial gate to match the zero origin of the tabulated curve. Absolute laboratory position is retained in each sample.

At 48 × 24 cells the column height decreases from 0.19375 to 0.03125 m. At 120 × 60 it falls from 0.1975 to 0.0275 m. The mean relative front-travel errors on the two grids are 26.10% and 18.12%. The maximum errors are 91.83% and 86.63%, so the stated 10% physical gate remains open. By the endpoint the floor tongue has reached the downstream wall. The benchmark retains the full comparison window, including early release and the wall-limited front. [Full observable measurements and prior-revision control](artifacts/vof_benchmark_observables.json)

## Standing gravity wave

A cosine water surface released from rest excites a standing mode in a reflecting tank. The benchmark initializes horizontal variation on the x axis, integrates vertical liquid fractions with 16 horizontal samples per cell and measures signed spatial cosine coefficients. Interpolated zero crossings of that coefficient give the period and wave speed. An insufficient observation reports a missing measurement. A rectangular-grid test checks the initial column heights and that a short observation yields no speed or phase verdict.

For depth 1 m, wavelength 2 m and amplitude 0.03 m the independent finite-depth dispersion relation gives c = 1.76380 m/s. On 32 × 32 and 64 × 64 grids the measured speeds are 1.76322 and 1.75669 m/s. Their relative differences are 0.033% and 0.403%. Both runs record six zero crossings in three theoretical periods. The smaller error on the coarser grid precludes an order-of-convergence claim. The accumulated mean-frequency phase drift is 0.35° and 4.35° respectively.

Run the three cases and their grid comparisons from the repository root.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/verify_vof_benchmark_observables.py
```

A shorter horizontal wave on anisotropic meshes isolates gravity and surface tension independently. [Signed-mode capillary frequency and zero-signal audit](CAPILLARY-WAVE-SIGNAL.md)
