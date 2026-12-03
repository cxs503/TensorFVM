# Reflection parity of Hysing density-unit differences

Run the full Case 2 tank twice at each setting to 3 s, once with the SI density unit and once with density unit 1,000 kg/m³. Hold length and velocity units fixed. Use a one-cell-wide pressure strip with either series mass or parallel conductance. After each accepted step form SI minus restored field values. The normal velocity reverses sign upon horizontal reflection, while volume fraction, vertical velocity and pressure are even. Remove the mean pressure difference before the split.

For field difference e and its signed mirror R(e), compute (e+R(e))/2 and (e−R(e))/2. They are orthogonal on the full grid. The reported fraction is the time integral of mean square of the reflection-breaking part divided by the time integral of total mean square. Integrate by the trapezoid rule on the actual step clock. Mean squares include all entries of the field, including its prescribed boundary faces. A value near one means that opposite sides develop different conversion errors; it does not identify their cause.

| Cells/diameter | Rule | Fraction field | Horizontal velocity | Vertical velocity | Mean-free pressure |
|---:|---|---:|---:|---:|---:|
| 8 | series | 99.763% | 99.752% | 99.750% | 99.927% |
| 8 | parallel | 54.982% | 55.515% | 56.276% | 43.095% |
| 16 | series | 44.182% | 51.723% | 51.871% | 28.449% |
| 16 | parallel | 53.221% | 49.390% | 54.918% | 34.775% |

The independent control reproduces every existing physics and unit observation with the audit disabled. Two manufactured arrays on odd and even grids verify both MAC signs. Samples in the archive retain their actual accepted time. A reflected half-tank would suppress the modes this full-tank measurement tests.

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for n in 8 16; do
  for rule in series parallel; do
    flags=(); if [[ "$rule" == parallel ]]; then flags+=(--parallel-paths); fi
    f="$d/case2_density_reflection_${n}_${rule}.json"; status=0
    python scripts/verify_hysing_units.py --cases 2 --cells-per-diameter "$n" --duration 3 --vof-scheme plic --exact-disc --material-momentum --conservative-stress --harmonic-vertex --curvature height_parabola --pressure-link-width 1 --unit-scales 1 1 1000 --audit-fields --continue-on-step-mismatch --audit-symmetry "${flags[@]}" --check-against "$f" >/tmp/reflection.json || status=$?
    cmp /tmp/reflection.json "$f" || exit 1
    python -c 'import json,sys; assert int(sys.argv[2])==int(not json.load(open(sys.argv[1]))["passed"])' "$f" "$status" || exit 1
  done
done
```

[All physical times and RMS components](artifacts/leg_hysing/case2_density_reflection_signed.json) · [Layered-pressure and independent impulse references](HYSING-PARALLEL-PRESSURE-PATHS.md)
