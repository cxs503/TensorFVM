# Physical reference quantities in the Hysing RT0 report

Add `--reference-quantities` to the installed CLI, or call `hysing_reference_quantities(solver)` on a Hysing solver. Values come from the configured phase properties, gravity and initial diameter. With D = 0.5 m and g = 0.98 m/s², the gravity speed √(gD) is 0.7 m/s, the time D/√(gD) is 5/7 s, and the liquid inertial pressure ρₗgD is 490 Pa. The computational pressure unit is independently set by the caller as ρ₀U₀². Multiply a computational pressure by this unit to obtain Pa. Divide the resulting Pa by 490 to express it relative to the benchmark pressure.

Using the liquid-density convention in [Hysing et al. (2009)](https://doi.org/10.1002/fld.1934), Re = ρₗ√(gD)D/μₗ and Eo = ρₗgD²/σ. Both cases have Re = 35. Case 1 has Eo = 10 and liquid-to-gas density and viscosity ratios of 10 and 10. Case 2 has Eo = 125 and ratios of 1000 and 100. Independently invoke the RT0 command for each case with three different unit systems and advance through the first 0.01 physical seconds. Check the reported quantities against the analytical values. Repeat the six commands and compare outputs. This check covers material input and dimensional reporting; full trajectory unit errors are recorded in the [independent-clock benchmark](HYSING-CASE2-UNITS-24.md).

| Case | Computational base units (m, m/s, kg/m³) | Computational pressure unit (Pa) | Reference pressure (Pa) | Re | Eo | Largest relative error across ten quantities |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 1, 1, 1 | 1 | 490 | 35 | 10 | 2.22e-16 |
| 1 | 0.5, 0.7, 1000 | 490 | 490 | 35 | 10 | 1.11e-16 |
| 1 | 0.37, 0.43, 823 | 152.1727 | 490 | 35 | 10 | 2.22e-16 |
| 2 | 1, 1, 1 | 1 | 490 | 35 | 125 | 1.11e-16 |
| 2 | 0.5, 0.7, 1000 | 490 | 490 | 35 | 125 | 1.11e-16 |
| 2 | 0.37, 0.43, 823 | 152.1727 | 490 | 35 | 125 | 2.22e-16 |

[Full ten-quantity comparison and input reference hashes](artifacts/leg_hysing/case_reference_scales_and_groups.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tensorfvm-hysing-rt0 docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_trajectory_reference.json --case 2 --cpd 8 --end .01 --reference-quantities --length-unit .37 --velocity-unit .43 --density-unit 823 --formulation rt0_capillary --canonical-material-units
python -m pytest -q tests/test_hysing_unit_scales.py
python scripts/verify_hysing_reference_quantities.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_trajectory_reference.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case_reference_scales_and_groups.json
```

[对照各组发布级别的变化](HYSING-PUBLISHED-REFINEMENT.md)
