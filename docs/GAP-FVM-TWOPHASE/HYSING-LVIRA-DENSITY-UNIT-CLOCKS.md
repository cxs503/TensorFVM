# Independently stepped Hysing density units with local volume fitting

Change the density unit from 1 to 999 kg/m³. Hold length and velocity units fixed at 1 m and 1 m/s. Use the LVIRA material transport option and the relative RT0 pressure solver. In the sealed 1 × 2 m Case 2 tank, release the 0.5 m bubble from rest with liquid/gas density 1000/1 kg/m³, viscosity 10/0.1 Pa s, gravity 0.98 m/s² and tension 1.96 N/m. At 8 and 16 cells per diameter run both independent clocks to 3 s. Assemble either the specific material coefficients from published SI first (canonical) or from the rescaled material values (legacy).

Record maxima at matching accepted-step indices, convert pressure to Pa, and retain endpoint field hashes. Match the SI accepted clock digest to the [three-group LVIRA comparison](HYSING-RT0-LVIRA-TRANSPORT.md), which archives the physical velocity and skirt errors separately. Repeat all four pairs independently. A nonzero clock skew means a step-index comparison can include a physical time offset.

| Cells/diameter | Assembly | Accepted steps | Clock skew (s) | Fraction | Velocity (m/s) | Pressure (Pa) |
|---:|---|---|---:|---:|---:|---:|
| 8 | canonical | 766 / 766 | 0 | 0 | 0 | 2.274e-13 |
| 8 | legacy | 766 / 766 | 1.533e-08 | 6.846e-07 | 1.59e-06 | 0.0002391 |
| 16 | canonical | 2996 / 2996 | 0 | 0 | 0 | 2.274e-13 |
| 16 | legacy | 2996 / 2996 | 3.511e-06 | 0.000373 | 0.003524 | 3.523 |

[rt0_lvira_density_canonical_8](artifacts/leg_hysing/rt0_lvira_density_canonical_8.json) · [rt0_lvira_density_legacy_8](artifacts/leg_hysing/rt0_lvira_density_legacy_8.json) · [rt0_lvira_density_canonical_16](artifacts/leg_hysing/rt0_lvira_density_canonical_16.json) · [rt0_lvira_density_legacy_16](artifacts/leg_hysing/rt0_lvira_density_legacy_16.json) · [rt0_lvira_unit_clocks](artifacts/leg_hysing/rt0_lvira_unit_clocks.json)

```sh
python -m pip install -e '.[dev]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:src:scripts
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_hysing_canonical_material_units.py
python scripts/verify_hysing_canonical_material_units.py --cells 8 --transport-reconstruction lvira --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_lvira_density_canonical_8.json
python scripts/verify_hysing_canonical_material_units.py --cells 8 --transport-reconstruction lvira --legacy --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_lvira_density_legacy_8.json
python scripts/verify_hysing_canonical_material_units.py --cells 16 --transport-reconstruction lvira --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_lvira_density_canonical_16.json
python scripts/verify_hysing_canonical_material_units.py --cells 16 --transport-reconstruction lvira --legacy --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_lvira_density_legacy_16.json
```
