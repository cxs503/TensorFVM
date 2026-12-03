# Pressure mobility on parallel paths through a mixed face

A transverse pressure strip can contain paths through different materials. For a given path, let f be the liquid fraction of the distance joining the two pressure centres. Its density is m = ρₗ f + ρg (1 − f). Under a common applied pressure difference the path acceleration is proportional to 1/m. The optional parallel-path model averages 1/m across the strip, then inverts the result for the single MAC face mass. That mass enters the pressure correction and its transpose. Set `pressure_parallel_paths=True` and supply `pressure_link_width` in the two-phase configuration. The existing series-mass rule remains the default.

Between projected PLIC facet endpoints, m varies linearly with transverse position. The interval mean of 1/m for endpoint densities a and b is log(b/a)/(b−a), tending to 1/a at equal endpoints. The implementation uses log1p for nearby masses. A jump parallel to the link is evaluated on the interior of each interval. At zero width both constructions use the centreline.

## Independent controls

For layers parallel to the imposed pressure gradient the analytic mobility is f/ρₗ + (1−f)/ρg. Perpendicular to the layers the normal flux is common and the pressure drop adds in series. For Hysing Case 2 (1000 and 1 kg/m³), all 12 layer placements and their paired tangential and normal observations reproduce those exact responses in double precision. On 330 oblique faces, independent scalar segment clipping and adaptive quadrature differ from the closed-form density by at most 2.49 × 10⁻¹⁴ in relative terms.

## Gravity impulse of the Hysing disk

Start a circular bubble at rest in the sealed 1 × 2 m tank, with diameter 0.5 m and gravity 0.98 m/s². Disable surface tension for the first acceleration measurement. The [independent two-fluid harmonic potential](HYSING-INITIAL-BUOYANCY.md) includes all four walls. Evaluate the acceleration over the outer quarter-radius annulus using both known circular geometry and the reconstructed interface. The known circular conductance uses exact axial chord intersections and separate transverse quadratures of orders 32 and 64. All comparisons below use a one-cell-wide strip.

| Case | Cells/diameter | Circle, series mass | Circle, parallel conductance | PLIC, parallel conductance |
|---:|---:|---:|---:|---:|
| 1 | 32 | 0.232145 | 0.171002 | 0.171402 |
| 1 | 64 | 0.167701 | 0.121924 | 0.122215 |
| 2 | 32 | 0.437480 | 0.443019 | 0.446634 |
| 2 | 64 | 0.315845 | 0.281145 | 0.285108 |

Entries are vector RMS acceleration errors in m/s². Across all eight grid and material combinations, doubling quadrature order changed an exact-disk face mass by at most 3.12 × 10⁻⁵ kg/m³. Integrated parallel mobility improves the Case 2 annulus RMS at 64 cells/diameter and worsens it at 32. The release calculation tests an instantaneous response. Sustained buoyant rise and terminal deformation require evolving-interface trajectories.

```bash
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_parallel_pressure_paths.py --check-against "$d/parallel_pressure_paths.json"
python scripts/verify_parallel_disk_impulse.py --check-against "$d/parallel_disk_impulse.json"
python -m pytest -q tests/test_plic_link_pressure.py
```

[Layered and oblique face densities](artifacts/leg_hysing/parallel_pressure_paths.json) · [Both cases on four disk grids](artifacts/leg_hysing/parallel_disk_impulse.json)

## A representable face mass when the dimensional reciprocal overflows

Use liquid and gas densities of 1000 and 1 kg/m³ and multiply their numerical values by 2ᵉ, corresponding to a new computational density unit of 2⁻ᵉ kg/m³. Hold geometry fixed. For five layer fractions, both face placements and six binary exponents, compute the effective density as the reciprocal of the exact rational mean mobility and round the reference to the representable computational density before converting back.

| Density exponent e | Finite positive face masses before | After |
|---:|---:|---:|
| −1050 | 0 / 10 | 10 / 10 |
| −1025 | 4 / 10 | 10 / 10 |
| −1010, 0, 995, 1013 | 40 / 40 | 40 / 40 |

At the two smallest units of numerical density the former reciprocal could overflow even on a pure gas face. The calculation now factors out a power of two, integrates the relative mobilities, and restores the original density unit once. All 60 face masses are finite and positive. The largest relative discrepancy from the rounded rational reference is 2.23 × 10⁻¹⁶. The original oblique-face and layered reference archive is byte-identical after the change. These tests cover the face coefficient; the extreme exponents have no physical interpretation as different fluids.

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_pressure_path_density_units.py --check-against "$d/parallel_path_density_units.json"
```

[Original failures at commit 280da864](artifacts/leg_hysing/parallel_path_density_units_before.json) · [Corrected coefficients and rounded exact references](artifacts/leg_hysing/parallel_path_density_units.json)

[Compare adjacent density units through 0.5 s of Case 2](HYSING-DENSITY-NEIGHBORS.md).
