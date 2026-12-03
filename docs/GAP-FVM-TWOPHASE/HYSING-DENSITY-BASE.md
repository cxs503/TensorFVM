# Hysing pressure projection under density-unit rescaling

Use the published full-tank Hysing material cases, from rest, with a 0.5 m diameter circular gas inclusion. The sealed 1 m × 2 m tank has free-slip vertical and no-slip horizontal walls. Compare SI with length and velocity bases of 1 m and 1 m/s and a density base of 2⁴⁰ kg/m³. This changes the numerical values of densities, dynamic viscosities, surface tension and pressure by the same factor. Gravity, kinematic viscosity and velocity retain their original numerical values. The test uses exact disk fractions, material PLIC transport, harmonic vertex viscosity, conservative stress and nearest-frame height-parabola curvature. Both solutions advance to 0.02 s.

In Case 2 the pure-gas density becomes 2⁻⁴⁰ in computational units. The arithmetic interior-face coefficient should be 1/ρ = 2⁴⁰ in uniform gas. Clipping the sum of two neighboring densities at 10⁻¹⁰ instead gave 2 × 10¹⁰. A similar fixed floor affected the atmospheric pressure datum and the explicit viscous time step. The solver now uses the positive phase-mixture densities directly. A separate atmospheric-column regression recovers its analytical pressure profile and zero corrected velocity.

| Case | Cells/diameter | Old result | Corrected steps | Peak pressure conversion difference (Pa) | Corrected SI rise speed − TP2D (mm/s) |
|---:|---:|---|---:|---:|---:|
| 1 | 8 | passed | 2 | 0 | -0.47706 |
| 1 | 16 | passed | 3 | 0 | -0.072932 |
| 2 | 8 | projection failed | 5 | 0 | -0.43551 |
| 2 | 16 | projection failed | 18 | 0 | -0.12146 |

[Paired integrations](artifacts/leg_hysing/density_base_2p40.json) · [Baseline at 2afb113a](artifacts/leg_hysing/density_base_2p40_prior.json) · [TP2D, FreeLIFE and MooNMD errors with source digests](artifacts/leg_hysing/density_base_2p40_references.json) · [Physical constants and conventional scales](HYSING-OBSERVABLE-UNITS.md).

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_units.py --unit-scales 1 1 1099511627776 --duration .02 --vof-scheme plic --exact-disc --material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex --continue-on-step-mismatch --audit-fields --check-against "$d/density_base_2p40.json" > /tmp/density-pair.json
git clone https://github.com/rmuenste/ff-angular.git reference-ff
git -C reference-ff checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/compare_hysing_shape_units.py /tmp/density-pair.json reference-ff/src/assets/files/bubble2 --check-against "$d/density_base_2p40_references.json"
python -m pytest -q tests/test_hysing_unit_scales.py
```
