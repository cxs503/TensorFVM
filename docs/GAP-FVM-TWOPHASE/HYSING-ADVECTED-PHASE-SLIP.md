# Transporting the phase-velocity difference in the coupled rising bubble

Set advect_material_slip=True on the PLIC material-momentum scheme. On each mixed staggered face, recover both phase velocities from their previously transported difference and the current mixture velocity and mass fractions. Pure old faces use the existing local fit. The accepted state carries one difference per component through the common acceleration. Replacing the phase field invalidates old slip. A failed step restores both components, and a serialized solver retains them for restart. The right symmetry plane imposes odd horizontal slip and even vertical slip.

Repeat Hysing Case 2 using geometric PLIC transport, conservative viscosity, harmonic vertex viscosity, height-parabola curvature and a one-cell parallel pressure strip. Integrate the reflected half tank from rest and compare the complete rise history and terminal skirt to TP2D, FreeLIFE and MooNMD. Independently advance the full tank in SI and with a density unit of 1000 kg/m³. The full-tank and reflected-half results have different symmetry constraints.

| Cells/diameter | Slip closure | Speed RMS to group mean (mm/s) | Skirt symmetric difference (cm²) | Max full-tank phase difference | Max full-tank speed difference (m/s) | Full unit gate at 3 s |
|---:|---|---:|---:|---:|---:|---|
| 8 | stencil fit | 19.9563 | 66.3359 | 0.026492 | 0.079751 | False |
| 16 | stencil fit | 11.4761 | 35.0518 | 1 | 2.0485 | False |
| 8 | advected slip | 15.9662 | 32.5776 | 0.79335 | 1.262 | False |
| 16 | advected slip | 14.3622 | 50.2503 | 0.95786 | 2.4263 | False |

The prescribed moving-rectangle regression tests a known interface velocity; the bubble tests gravity, pressure and capillary response. Use both the field unit gates and the independent physical errors when selecting a closure.

[Analytic marker regression](ADVECTED-MATERIAL-SLIP.md) · [Reference setup](HYSING-REFERENCE-L1-SPREAD.md) · [Quantitative errors](artifacts/leg_hysing/case2_advected_slip_comparison.json)

```bash
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
ref=reference-ff/src/assets/files/bubble2
for n in 8 16; do
  python scripts/verify_hysing_pressure_link_history.py "$ref" --case 2 --cpd "$n" --end 3 --mirrored-half --terminal-shape --pressure-link-width 1 --parallel-paths --advect-material-slip --check-against "$d/advected_slip_half_$n.json" >/dev/null || exit 1
  for t in 0.5 3; do
    f="$d/advected_slip_units_${n}_${t}.json"; status=0
    python scripts/verify_hysing_units.py --cases 2 --cells-per-diameter "$n" --duration "$t" --vof-scheme plic --exact-disc --material-momentum --conservative-stress --harmonic-vertex --curvature height_parabola --pressure-link-width 1 --parallel-paths --advect-material-slip --unit-scales 1 1 1000 --audit-fields --continue-on-step-mismatch --check-against "$f" >/tmp/advected-slip-units.json || status=$?
    cmp /tmp/advected-slip-units.json "$f" || exit 1
    python -c 'import json,sys; assert int(sys.argv[2]) == int(not json.load(open(sys.argv[1]))["passed"])' "$f" "$status" || exit 1
  done
done
python scripts/compare_hysing_advected_slip.py "$d" "$ref" --check-against "$d/case2_advected_slip_comparison.json"
```
