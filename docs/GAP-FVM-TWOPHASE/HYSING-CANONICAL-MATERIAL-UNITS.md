# Forming RT0 specific material coefficients from the Hysing SI case

In the installed factory select `canonical_material_units=True` or use the CLI flag `--canonical-material-units`. Form the gas/liquid density ratio, viscosities per liquid density and surface tension per liquid density from the published SI materials first. Then apply length and velocity scales to these coefficients. The coupled mass, phase momentum, capillary work, viscous work and timestep consume the same coefficients. Report bulk properties and pressure in the requested units.

Release Case 2 from rest in its 1 × 2 m tank, gas disc diameter 0.5 m, densities 1000/1 kg/m³, viscosities 10/0.1 Pa·s, gravity 0.98 m/s², tension 1.96 N/m. Keep 1 m and 1 m/s units fixed and vary the density unit from 1 to 999 kg/m³. Each run independently advances to 3 s. Compare states at matching accepted-step indices and record their maximum time offset. Restore pressure to pascals before comparing. Two independent runs reproduced every archived byte. At each resolution both stress operators reproduce the SI trajectory's accepted-time digest and the archived skirt study's SI final fraction digest. The summary also lists the speed RMS against TP2D, FreeLIFE and MooNMD and the independent data file hashes. The unit comparison tests invariance to density units. Skirt shape and physical speed retain their measured errors.

| Cells per diameter | Stress | Assembly | Step counts | Clock skew s | Fraction | Speed m/s | Pressure Pa |
|---:|---|---|---|---:|---:|---:|---:|
| 8 | base | rescaled | 766 / 766 | 2.15e-11 | 5.34e-09 | 1.1e-07 | 4.61e-06 |
| 8 | base | SI-first | 766 / 766 | 0 | 0 | 0 | 2.27e-13 |
| 8 | planar | rescaled | 762 / 762 | 1.3e-08 | 2.89e-06 | 5.43e-06 | 0.0506 |
| 8 | planar | SI-first | 762 / 762 | 0 | 0 | 0 | 2.27e-13 |
| 16 | base | SI-first | 2996 / 2996 | 0 | 0 | 0 | 2.27e-13 |
| 16 | planar | SI-first | 2997 / 2997 | 0 | 0 | 0 | 2.27e-13 |

[Per-run results and three independent physical reference errors](artifacts/leg_hysing/rt0_canonical_material_comparison.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_hysing_canonical_material_units.py
python scripts/verify_hysing_canonical_material_units.py --cells 8 --legacy --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_canonical_units_legacy_base_8.json
python scripts/verify_hysing_canonical_material_units.py --cells 8 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_canonical_units_base_8.json
python scripts/verify_hysing_canonical_material_units.py --cells 8 --planar --legacy --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_canonical_units_legacy_planar_8.json
python scripts/verify_hysing_canonical_material_units.py --cells 8 --planar --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_canonical_units_planar_8.json
python scripts/verify_hysing_canonical_material_units.py --cells 16 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_canonical_units_base_16.json
python scripts/verify_hysing_canonical_material_units.py --cells 16 --planar --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_canonical_units_planar_16.json
```
