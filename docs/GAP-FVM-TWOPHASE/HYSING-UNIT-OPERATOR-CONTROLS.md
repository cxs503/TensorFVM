# Hysing Case 1 unit conversion with paired curvature and momentum transport

Use the [ordinary unit scales and the 3 s reference protocol](HYSING-CONVENTIONAL-UNIT-COMPONENTS.md). Hold the native SI trajectory fixed. At each accepted step, restore the SI inverse-length curvature field or the two SI velocity increments from PLIC material momentum transport into the scaled solver's units. The other operators use that solver's evolving state. Run all four combinations, including fully independent evaluation. The replaced fields come from the native run, so the coupled experiments diagnose sensitivity and cannot qualify a standalone solver.

| Grid (cells/diameter) | Unit change | Fields supplied by SI | Max fraction difference | Max velocity difference (m/s) | Max pressure difference (Pa) | Unit gate |
|---:|---|---|---:|---:|---:|---|
| 8 | density | independent | 4.2983e-05 | 7.658e-05 | 0.13344 | False |
| 8 | density | curvature | 2.6099e-05 | 0.00028176 | 0.26989 | False |
| 8 | density | transport | 9.6034e-14 | 4.2528e-13 | 5.2216e-10 | True |
| 8 | density | both | 1.0958e-13 | 4.2937e-13 | 5.2353e-10 | True |
| 16 | density | independent | 2.9684e-07 | 1.2674e-05 | 0.0079734 | False |
| 16 | density | curvature | 9.3122e-07 | 3.5687e-05 | 0.021184 | False |
| 16 | density | transport | 3.5416e-14 | 2.0575e-13 | 3.6937e-10 | True |
| 16 | density | both | 7.7161e-14 | 1.8813e-13 | 3.4254e-10 | True |
| 8 | velocity | independent | 4.2556e-05 | 7.661e-05 | 0.13352 | False |
| 8 | velocity | curvature | 7.3314e-06 | 1.2817e-05 | 0.0089715 | False |
| 8 | velocity | transport | 9.3592e-14 | 4.2499e-13 | 5.2148e-10 | True |
| 8 | velocity | both | 7.5939e-14 | 5.108e-13 | 5.0761e-10 | True |
| 16 | velocity | independent | 8.5563e-07 | 3.7198e-05 | 0.022133 | False |
| 16 | velocity | curvature | 5.6267e-07 | 2.169e-05 | 0.012954 | False |
| 16 | velocity | transport | 8.3267e-15 | 7.0353e-14 | 2.0304e-10 | True |
| 16 | velocity | both | 5.0959e-14 | 1.8486e-13 | 5.4399e-10 | True |
| 8 | combined | independent | 4.2877e-05 | 7.7002e-05 | 0.13414 | False |
| 8 | combined | curvature | 2.6132e-05 | 0.00028144 | 0.2698 | False |
| 8 | combined | transport | 9.2926e-14 | 4.254e-13 | 5.2205e-10 | True |
| 8 | combined | both | 1.0647e-13 | 4.2899e-13 | 5.2319e-10 | True |
| 16 | combined | independent | 8.5511e-07 | 3.7183e-05 | 0.022123 | False |
| 16 | combined | curvature | 9.2888e-07 | 3.5595e-05 | 0.021126 | False |
| 16 | combined | transport | 2.6867e-14 | 1.8269e-13 | 5.399e-10 | True |
| 16 | combined | both | 4.4964e-14 | 1.8216e-13 | 5.3933e-10 | True |

Supplying the transport increments alone passes 6 of six gates; supplying both fields passes 6. With the eight-cell density change, transport substitution gives a maximum velocity difference of 4.2528e-13 m/s. These controls retain the scaled pressure, viscosity and VOF update.

All six independent controls reproduce the previous reports, including all five final physical observables. With density units changed alone at eight cells per diameter, supplying SI curvature increases the maximum velocity difference from 0.07658 to 0.28176 mm/s. For the velocity-unit change alone, it falls from 0.07661 to 0.01282 mm/s. A change in curvature alone therefore has opposite effects on these two trajectories. The summary reports terminal rise speed against TP2D, FreeLIFE and MooNMD for every intervention.

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for n in 8 16; do
  for base in density velocity combined; do
    for mode in independent curvature transport both; do
      python scripts/verify_hysing_unit_operator_controls.py "$base" "$n" "$mode" > /tmp/control.json
      cmp /tmp/control.json "$d/operator-controls/$n-$base-$mode.json" || exit 1
    done
  done
done
python scripts/compare_hysing_unit_operator_controls.py "$d" --check-against "$d/unit_operator_controls.json"
```

[24-run summary and physical reference errors](artifacts/leg_hysing/unit_operator_controls.json) · [Per-run histories and threshold crossings](artifacts/leg_hysing/operator-controls) · [Independent FEATFLOW data](HYSING-FEATFLOW.md)
