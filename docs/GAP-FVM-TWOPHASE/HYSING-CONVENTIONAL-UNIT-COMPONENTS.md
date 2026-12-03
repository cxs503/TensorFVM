# Separate the conventional Hysing velocity and density bases

Compare native SI to changes of speed alone (0.7 m/s), density alone (1000 kg/m³) and all conventional scales together (0.5 m, 0.7 m/s, 1000 kg/m³). The upstream [single-axis binary controls](HYSING-OBSERVABLE-UNITS.md) give exact agreement for 0.5 m alone. Start every run from the same physical disk and integrate from rest to three seconds. Restore native SI before recording maximum differences across all MAC faces and accepted times.

| Case | Cells/diameter | Changed bases | Steps | Unit gate | Phase max | Speed max (m/s) | Pressure max (Pa) | Native terminal speed − TP2D (mm/s) |
|---:|---:|---|---:|---|---:|---:|---:|---:|
| 1 | 8 | velocity | 151 | False | 4.2556e-05 | 7.661e-05 | 0.13352 | -2.73245 |
| 1 | 16 | velocity | 427 | False | 8.5563e-07 | 3.7198e-05 | 0.022133 | +2.25304 |
| 2 | 8 | velocity | 766 | True | 3.4543e-09 | 8.6534e-09 | 1.0875e-05 | -16.78532 |
| 2 | 16 | velocity | 2997 | True | 6.6763e-09 | 3.2581e-08 | 0.0001449 | -6.29120 |
| 1 | 8 | density | 151 | False | 4.2983e-05 | 7.658e-05 | 0.13344 | -2.73245 |
| 1 | 16 | density | 427 | False | 2.9684e-07 | 1.2674e-05 | 0.0079734 | +2.25304 |
| 2 | 8 | density | 766 | False | 1.1061e-08 | 5.995e-09 | 7.4098e-06 | -16.78532 |
| 2 | 16 | density | 2997 | True | 6.6556e-09 | 4.5356e-08 | 0.00014492 | -6.29120 |
| 1 | 8 | combined | 151 | False | 4.2877e-05 | 7.7002e-05 | 0.13414 | -2.73245 |
| 1 | 16 | combined | 427 | False | 8.5511e-07 | 3.7183e-05 | 0.022123 | +2.25304 |
| 2 | 8 | combined | 766 | True | 5.0224e-09 | 8.6293e-09 | 1.0957e-05 | -16.78532 |
| 2 | 16 | combined | 2997 | True | 6.3799e-09 | 3.8619e-08 | 0.00013896 | -6.29120 |

The [summary](artifacts/leg_hysing/conventional_unit_components.json) gives component-wise first threshold crossings and native velocity offsets from three external groups. The six adjacent conventional-unit reports record complete gate outcomes and accepted times. A failed gate remains a measured solver limitation. Each report was reproduced byte-for-byte; all native reference comparisons matched the binary control.

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
ref=reference-ff/src/assets/files/bubble2
for spec in 'velocity 1 .7 1' 'density 1 1 1000' 'combined .5 .7 1000'; do
  read -r name L U rho <<< "$spec"
  for c in 1 2; do
    file="$d/conventional_${name}_case$c.json"
    status=0
    python scripts/verify_hysing_units.py --cases "$c" --unit-scales "$L" "$U" "$rho" --duration 3 --vof-scheme plic --exact-disc --material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex --continue-on-step-mismatch --audit-fields --check-against "$file" >/tmp/hysing-unit-replay.json || status=$?
    cmp "$file" /tmp/hysing-unit-replay.json || exit 1
    python -c 'import json,sys;assert int(sys.argv[2]) == int(not json.load(open(sys.argv[1]))["passed"])' "$file" "$status" || exit 1
  done
done
python scripts/compare_hysing_conventional_units.py "$d" "$ref" --check-against "$d/conventional_unit_components.json"
```

[External reference and checkout instructions](HYSING-FEATFLOW-GRID.md)
