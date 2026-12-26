# Case 2 density units under two material transport formulations

Repeat the three-second [ordinary density-only conversion](HYSING-CONVENTIONAL-UNIT-COMPONENTS.md) for the 1000:1 density contrast at 8 and 16 cells per diameter. Change the computational density unit from 1 to 1000 kg/m³ while keeping the length and velocity units fixed. Compare original and moving-frame material momentum, with and without a 0.03 RMS mass-fraction fit floor. Each solver advances its own fields; retain step-bound discrepancies and all physical-unit tolerances. Cross-check terminal gas speed against three published group histories.

| Cells/diameter | Formulation | Unit gate | Maximum fraction difference | Maximum speed difference (m/s) | Maximum pressure difference (Pa) | Speed minus TP2D (mm/s) |
|---:|---|---|---:|---:|---:|---:|
| 8 | original | False | 1.1061e-08 | 5.995e-09 | 7.4098e-06 | -16.7853 |
| 8 | relative | True | 4.5269e-09 | 1.1906e-08 | 1.4753e-05 | -16.7853 |
| 8 | original_fit | False | 4.9525e-07 | 1.2454e-07 | 0.00032207 | -16.4242 |
| 8 | relative_fit | False | 4.5531e-07 | 1.3396e-07 | 0.0003765 | -16.4242 |
| 16 | original | True | 6.6556e-09 | 4.5356e-08 | 0.00014492 | -6.2912 |
| 16 | relative | False | 1.5309e-08 | 8.2112e-08 | 0.00029779 | -6.2912 |
| 16 | original_fit | False | 9.5215e-08 | 6.7745e-08 | 0.0001303 | -6.2856 |
| 16 | relative_fit | False | 5.0532e-07 | 2.3118e-07 | 0.00049891 | -6.2856 |

At eight cells per diameter, the original fraction discrepancy is 1.1061e-8, above the 1e-8 threshold. With moving-frame momentum alone it is 4.5269e-9 and the full unit gate passes. On that mesh adding the fit floor reintroduces a fraction discrepancy above threshold in both formulations. A passed conversion measures representation consistency; physical velocity offsets remain in the table.

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for n in 8 16; do
  for mode in relative original_fit relative_fit; do
    args=()
    [[ "$mode" == original_fit ]] || args+=(--relative-material-momentum)
    [[ "$mode" == relative ]] || args+=(--material-fraction-rms-floor .03)
    file="$d/case2_density_${n}_$mode.json"
    status=0
    python scripts/verify_hysing_units.py --cases 2 --cells-per-diameter "$n" --duration 3 --unit-scales 1 1 1000 --vof-scheme plic --exact-disc --material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex --continue-on-step-mismatch --audit-fields "${args[@]}" --check-against "$file" >/tmp/case2-density.json || status=$?
    cmp /tmp/case2-density.json "$file" || exit 1
    python -c 'import json,sys;assert int(sys.argv[2])==int(not json.load(open(sys.argv[1]))["passed"])' "$file" "$status" || exit 1
  done
done
python scripts/compare_hysing_case2_density_fit.py "$d" reference-ff/src/assets/files/bubble2 --check-against "$d/case2_density_fit_comparison.json"
```

[All eight measurements, threshold crossings and terminal reference offsets](artifacts/leg_hysing/case2_density_fit_comparison.json)
