# Case 2 density conversion across four spatial resolutions

Hold the 2D Hysing Case 2 tank, 1000:1 density ratio, material properties and 3 s endpoint fixed. Compare independent trajectories in SI and in density units of 1000 kg/m³. Use an exact disk, geometric volume transport, conservative stress, harmonic vertex viscosity and height-parabola curvature. Each mesh uses its own stable time steps. The two formulations use zero fit floor. The 8 and 16 cells/diameter rows come from the [preceding study](HYSING-CASE2-DENSITY-FIT.md). Each new 12 and 24 cells/diameter trajectory is repeated from rest.

| Cells/diameter | Momentum | Unit gate | Peak fraction discrepancy | Speed minus TP2D (mm/s) | Speed minus FreeLIFE (mm/s) | Speed minus MooNMD (mm/s) |
|---:|---|---|---:|---:|---:|---:|
| 8 | original | False | 1.10611e-08 | -16.7853 | -5.3260 | -13.1428 |
| 8 | relative | True | 4.52691e-09 | -16.7853 | -5.3260 | -13.1428 |
| 12 | original | True | 6.12368e-09 | -8.2768 | +3.1825 | -4.6343 |
| 12 | relative | False | 1.12155e-08 | -8.2768 | +3.1825 | -4.6343 |
| 16 | original | True | 6.65556e-09 | -6.2912 | +5.1681 | -2.6487 |
| 16 | relative | False | 1.53088e-08 | -6.2912 | +5.1681 | -2.6487 |
| 24 | original | False | 1.48108e-06 | -1.0836 | +10.3758 | +2.5589 |
| 24 | relative | False | 1.6059e-06 | -1.0836 | +10.3758 | +2.5589 |

The unit gate also checks accepted time steps, velocities, pressure and terminal observables. Compare the signed velocity offsets at the same physical time across all meshes before drawing a refinement conclusion. The group histories are independent numerical references.

Follow the [FEATFLOW reference setup](HYSING-CONVENTIONAL-UNIT-COMPONENTS.md) and use Bash from the repository root.

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for n in 12 24; do
  for mode in original relative; do
    args=()
    if [[ "$mode" == relative ]]; then args+=(--relative-material-momentum); fi
    f="$d/case2_density_${n}_${mode}.json"
    status=0
    python scripts/verify_hysing_units.py --cases 2 --cells-per-diameter "$n" --duration 3 --unit-scales 1 1 1000 --vof-scheme plic --exact-disc --material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex --continue-on-step-mismatch --audit-fields "${args[@]}" --check-against "$f" >/tmp/hysing-resolution.json || status=$?
    cmp /tmp/hysing-resolution.json "$f" || exit 1
    python -c 'import json,sys; assert int(sys.argv[2]) == int(not json.load(open(sys.argv[1]))["passed"])' "$f" "$status" || exit 1
  done
done
python scripts/compare_hysing_case2_density_fit.py "$d" reference-ff/src/assets/files/bubble2 --resolution --check-against "$d/case2_density_resolution.json"
```

[All field discrepancies and reference offsets](artifacts/leg_hysing/case2_density_resolution.json)
