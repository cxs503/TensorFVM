# Relative material momentum in layered flows and the Hysing tank

The optional `relative_material_momentum` setting sums the transported phase increments in the receiving face's moving frame. Each phase contributes its new mass times its velocity relative to that face plus its transport increment; divide by total new mass. Scale both phase densities by their maximum before forming mass fractions. This is algebraically equivalent to forming total momentum before subtracting the face velocity. Select it in the Hysing verification command with `--material-momentum --relative-material-momentum`.

**Uniform periodic layers.** Use a 13 × 9 periodic grid, transverse stripes of liquid and gas (1000:1 density ratio) and equal tangential material velocities. Use a face Courant number of 0.375. Parallel translation leaves both the stripe areas and face velocities fixed, giving an exact velocity increment of zero at every face. Across two MAC orientations, two density scales, speeds 0.7 and 7000 and float32/64, the new formulation returns zero in all 16 checks. At 7000 the original maximum absolute increment was 0.00048828125 for float32 and 9.09494702e-13 for float64, in the velocity unit used.

**Nonuniform control.** Shear an oblique contact on 16² and 32² periodic meshes with sine and opposed shear profiles, two shear axes, density ratios 1 and 1000, and material velocities 0.75 and −0.25 m/s. Exact polygon areas supply the independent final staggered velocities. Across 16 cases and both MAC components, the largest periodic velocity error was 2.2216e-13 m/s.

**Hysing Case 1.** Repeat [the ordinary unit conversions](HYSING-CONVENTIONAL-UNIT-COMPONENTS.md) from rest through 3 s. Report maximum conversion errors over all faces and times. The final native speed is independently compared with TP2D, FreeLIFE and MooNMD.

| Grid | Changed units | Original max speed mismatch (mm/s) | Relative max speed mismatch (mm/s) | Relative max pressure mismatch (Pa) | Relative unit gate |
|---:|---|---:|---:|---:|---|
| 8 | density | 0.076580 | 0.281793 | 0.264959 | False |
| 8 | velocity | 0.076610 | 0.005258 | 0.00534324 | False |
| 8 | combined | 0.077002 | 0.007697 | 0.0133029 | False |
| 16 | density | 0.012674 | 0.041378 | 0.023888 | False |
| 16 | velocity | 0.037198 | 0.001098 | 0.00298504 | False |
| 16 | combined | 0.037183 | 0.001099 | 0.00298459 | False |

At eight cells per diameter the velocity-only conversion improves and the density-only conversion worsens. The moving-frame formulation therefore remains opt-in. The exact uniform-layer result measures cancellation in an isolated conservative transport step.

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_uniform_material_transport.py --check-against "$d/uniform_relative_momentum.json"
python scripts/verify_shear_material_contact.py --relative-material-momentum >/tmp/sheared.json
cmp /tmp/sheared.json "$d/relative_shear_material_contact.json"
for n in 8 16; do
  for spec in 'density 1 1 1000' 'velocity 1 .7 1' 'combined .5 .7 1000'; do
    read -r base L U rho <<< "$spec"
    file="$d/relative_momentum_${n}_$base.json"
    status=0
    python scripts/verify_hysing_units.py --cases 1 --cells-per-diameter "$n" --duration 3 --unit-scales "$L" "$U" "$rho" --vof-scheme plic --exact-disc --material-momentum --relative-material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex --audit-fields --continue-on-step-mismatch --check-against "$file" >/tmp/relative.json || status=$?
    cmp /tmp/relative.json "$file" || exit 1
    python -c 'import json,sys; assert int(sys.argv[2]) == int(not json.load(open(sys.argv[1]))["passed"])' "$file" "$status" || exit 1
  done
done
python scripts/compare_hysing_relative_momentum.py "$d" reference-ff/src/assets/files/bubble2 --check-against "$d/relative_material_comparison.json"
```

[Periodic layers](artifacts/leg_hysing/uniform_relative_momentum.json) · [Sheared contacts](artifacts/leg_hysing/relative_shear_material_contact.json) · [Six trajectories and reference errors](artifacts/leg_hysing/relative_material_comparison.json)
