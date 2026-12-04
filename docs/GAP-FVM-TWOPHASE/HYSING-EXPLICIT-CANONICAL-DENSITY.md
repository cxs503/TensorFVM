# Reproducing explicit RT0 capillary trajectories in different density units

Use Hysing Case 2 in the sealed 1 × 2 m tank with a 0.5 m bubble, gravity 0.98 m/s², densities 1000/1 kg/m³, viscosities 10/0.1 Pa·s and tension 1.96 N/m. Use material momentum, explicit viscous stress, parent RT0 face work and one-face extended circular curvature. Run each system from rest twice. Each solver selects its steps independently up to 3 s. The first comparison uses 0.5 m, 0.25 m/s and 997 kg/m³. The second uses the conventional 0.5 m diameter, gravity velocity sqrt(gD) = 0.7 m/s and liquid density of 1000 kg/m³.

The canonical option forms the phase coefficients from the published SI table using a fixed density unit of 1 kg/m³ for material transport, viscous stress, capillary face work and step selection. The pressure returned to callers is converted to their density unit. Length and velocity stay in the requested units. Differences below are spatial maxima at the common endpoint. Clock skew compares accepted times at matching indices.

| Cells/diameter | Velocity / density unit (m/s / kg/m³) | Assembly | SI / converted steps | Clock skew (s) | Fraction | Velocity component (m/s) | Pressure (Pa) |
|---:|---:|---|---:|---:|---:|---:|---:|
| 8 | 0.25 / 997 | native | 768 / 768 | 0.001122941 | 0.02562583 | 0.01381753 | 6.918968 |
| 8 | 0.25 / 997 | canonical | 768 / 768 | 0 | 0 | 0 | 5.684342e-14 |
| 16 | 0.25 / 997 | native | 3006 / 3006 | 0.000487218 | 0.3110133 | 0.07208934 | 88.82719 |
| 16 | 0.25 / 997 | canonical | 3006 / 3006 | 0 | 0 | 0 | 5.684342e-14 |
| 8 | 0.70 / 1000 | native | 768 / 768 | 0.001462043 | 0.03420771 | 0.014694 | 5.670213 |
| 8 | 0.70 / 1000 | canonical | 768 / 768 | 0.001652306 | 0.03497052 | 0.01383656 | 9.145035 |

At 8 cells per diameter every sampled SI value, accepted bracket and signed error against TP2D, FreeLIFE and MooNMD agrees with native assembly. The references are digitized observations. [External velocity histories and terminal skirt errors](HYSING-RT0-FACE-CURVATURE.md). [Unit comparisons](artifacts/leg_hysing/rt0_explicit_canonical_density_units.json) · [Signed SI reference errors](artifacts/leg_hysing/rt0_explicit_canonical_si_samples.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_rt0_density_units.py tests/test_hysing_rt0_formulations.py
python scripts/verify_rt0_independent_clocks.py --model rt0_capillary --face-curvature height_circular_extended --cells 8 --duration 3 --length-unit .5 --velocity-unit 0.25 --density-unit 997 --check-against "$d/rt0_explicit_canonical_density_units.json"
python scripts/verify_rt0_independent_clocks.py --model rt0_capillary --face-curvature height_circular_extended --cells 8 --duration 3 --length-unit .5 --velocity-unit 0.25 --density-unit 997 --canonical-material-units --check-against "$d/rt0_explicit_canonical_density_units.json"
python scripts/verify_rt0_independent_clocks.py --model rt0_capillary --face-curvature height_circular_extended --cells 16 --duration 3 --length-unit .5 --velocity-unit 0.25 --density-unit 997 --check-against "$d/rt0_explicit_canonical_density_units.json"
python scripts/verify_rt0_independent_clocks.py --model rt0_capillary --face-curvature height_circular_extended --cells 16 --duration 3 --length-unit .5 --velocity-unit 0.25 --density-unit 997 --canonical-material-units --check-against "$d/rt0_explicit_canonical_density_units.json"
python scripts/verify_rt0_independent_clocks.py --model rt0_capillary --face-curvature height_circular_extended --cells 8 --duration 3 --length-unit .5 --velocity-unit 0.7 --density-unit 1000 --check-against "$d/rt0_explicit_canonical_density_units.json"
python scripts/verify_rt0_independent_clocks.py --model rt0_capillary --face-curvature height_circular_extended --cells 8 --duration 3 --length-unit .5 --velocity-unit 0.7 --density-unit 1000 --canonical-material-units --check-against "$d/rt0_explicit_canonical_density_units.json"
python -m tensorfvm.twophase_gap.hysing_rt0 "$d/hysing_trajectory_reference.json" --case 2 --cpd 8 --end 3 --formulation rt0_capillary --face-curvature height_circular_extended --canonical-material-units >/tmp/canonical-si.json
cmp /tmp/canonical-si.json "$d/rt0_explicit_canonical_si_samples.json"
python -m tensorfvm.twophase_gap.hysing_rt0 "$d/hysing_trajectory_reference.json" --case 2 --cpd 8 --end 3 --formulation rt0_capillary --face-curvature height_circular_extended >/tmp/native-si.json
python -c 'import json; a=json.load(open("/tmp/canonical-si.json")); assert a.pop("canonical_material_units") and a==json.load(open("/tmp/native-si.json"))'
```
