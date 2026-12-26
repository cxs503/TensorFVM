# Evolving Hysing Case 2 with parallel pressure paths

Start from the quiescent disk in the 1 × 2 m tank. Use geometric material momentum, height-parabola curvature, conservative stress, harmonic vertex viscosity and a pressure strip one cell wide. Hold the width fixed and change the transverse averaging of pressure mobility. Compare mirrored half-tank trajectories to all three original FEATFLOW groups through 3 s. The full-tank unit control converts only the density unit to 1,000 kg/m³. Each of its two trajectories evolves independently.

| Cells/diameter | Pressure rule | Speed RMS to group mean (mm/s) | Skirt difference (cm²) | Speed minus TP2D at 3 s (mm/s) | Full-tank unit gate | Peak fraction discrepancy |
|---:|---|---:|---:|---:|---|---:|
| 8 | series | 15.1149 | 167.1594 | -11.0406 | False | 1.1141e-08 |
| 8 | parallel | 19.9563 | 66.3359 | -23.1947 | False | 0.026492 |
| 16 | series | 4.0933 | 62.5205 | -3.0134 | False | 0.10352 |
| 16 | parallel | 11.4761 | 35.0518 | -3.3015 | False | 1 |

The trajectory RMS uses the shared 0.01–3 s interval. The outline measurement integrates the terminal polygonal symmetric difference below the skirt cutoff; the reference-area calculation agrees on two integration partitions. The archive records every accepted step of the four mirrored runs, the separate full-tank audits, reference file hashes and signed group-specific speed offsets.

Prepare the [pinned external reference](HYSING-REFERENCE-L1-SPREAD.md). Use Bash from the repository root.

```bash
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
ref=reference-ff/src/assets/files/bubble2
for n in 8 16; do
  for mode in series parallel; do
    opts=(); if [[ "$mode" == parallel ]]; then opts+=(--parallel-paths); fi
    python scripts/verify_hysing_pressure_link_history.py "$ref" --case 2 --cpd "$n" --end 3 --mirrored-half --terminal-shape --pressure-link-width 1 "${opts[@]}" --check-against "$d/case2_pressure_${mode}${n}.json" >/dev/null || exit 1
    f="$d/case2_pressure_units_${mode}${n}.json"; status=0
    python scripts/verify_hysing_units.py --cases 2 --cells-per-diameter "$n" --duration 3 --vof-scheme plic --exact-disc --material-momentum --conservative-stress --harmonic-vertex --curvature height_parabola --pressure-link-width 1 --unit-scales 1 1 1000 --audit-fields --continue-on-step-mismatch "${opts[@]}" --check-against "$f" >/tmp/units.json || status=$?
    cmp /tmp/units.json "$f" || exit 1
    python -c 'import json,sys; assert int(sys.argv[2])==int(not json.load(open(sys.argv[1]))["passed"])' "$f" "$status" || exit 1
  done
done
python scripts/compare_hysing_parallel_evolution.py "$d" "$ref" --check-against "$d/case2_parallel_pressure_evolution.json"
```

[Physical and unit discrepancies](artifacts/leg_hysing/case2_parallel_pressure_evolution.json) · [Independent layered and disk controls](HYSING-PARALLEL-PRESSURE-PATHS.md)
