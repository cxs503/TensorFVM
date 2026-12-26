# Converting the Hysing bubble observables back to SI

[Density-unit stress test and analytical atmospheric column](HYSING-DENSITY-BASE.md)

Use the 1 m × 2 m tank with a radius 0.25 m disk centered at (0.5, 0.5) m. Use free-slip vertical walls, no-slip horizontal walls, zero initial velocity and the two published material sets. The liquid density is 1000 kg/m³, viscosity 10 Pa·s and downward gravitational acceleration 0.98 m/s². Case 1 uses gas density 100 kg/m³, gas viscosity 1 Pa·s and surface tension 24.5 N/m. Case 2 uses 1 kg/m³, 0.1 Pa·s and 1.96 N/m respectively. [Hysing et al., Table I](https://doi.org/10.1002/fld.1934).

Independent dimensional scales follow from D = 0.5 m and U = √(gD) = 0.7 m/s. The clock is D/U = 5/7 s, the pressure scale is 490 Pa and the dynamic viscosity scale is 350 Pa·s. Both cases have Re = 35. Using the paper's liquid-density convention, Eo = ρₗgD²/σ is 10 or 125. Multiply dimensionless area by D², each centroid coordinate by D, and rise velocity by U. Circularity, the perimeter of an equal-area circle divided by the measured perimeter, has unit scale. For the exact initial disk the area is π/16 m² and the centroid height is 0.5 m.

Starting each run from the exact disk fractions, advance to 0.1 s (0.14 bubble time units) in both unit systems. The table gives absolute differences after conversion to SI. The velocity observable is gas-fraction-weighted and uses the arithmetic mean of adjacent vertical faces in each cell.

| Case | Cells/diameter | Steps | Area (m²) | Centroid x (m) | Centroid y (m) | Rise speed (m/s) | Circularity |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 6 | 5.551e-17 | 2.776e-16 | 1.110e-16 | 1.180e-16 | 0.000e+00 |
| 1 | 16 | 15 | 0.000e+00 | 1.110e-16 | 2.220e-16 | 2.082e-17 | 2.220e-16 |
| 2 | 8 | 22 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.441e-16 |
| 2 | 16 | 91 | 2.776e-17 | 0.000e+00 | 1.110e-16 | 2.776e-17 | 4.441e-16 |

The archive includes each SI and dimensionless value, its scale and the observed difference. Both solutions are computed by the same solver. Agreement measures consistency of the observation and unit conversion. Physical trajectory and breakup errors are evaluated against [independent FEATFLOW results](HYSING-FULL-BREAKUP-GRIDS.md).

```sh
python -m pip install -e '.[benchmark]' pytest
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_units.py --duration 0.1 --vof-scheme plic --exact-disc --conservative-stress --harmonic-vertex --material-momentum
python -m pytest -q tests/test_hysing_gate.py -k dimensionless_bubble_observables
```

[Four paired runs and their field and observable errors](artifacts/leg_hysing/observable_unit_scales.json)

## Gas shape and independent velocity during the first 0.1 s

Use the material sets above with exact disk fractions, PLIC material momentum, conservative stress, harmonic vertex viscosity and height/parabolic curvature. Integrate the area-normalised covariance of the reconstructed gas about its own centroid in each unit system. Each covariance component scales with D² = 0.25 m². The axis aspect sqrt(Cxx/Cyy) has unit scale. The initial solid disk of radius 0.25 m has Cxx = Cyy = R²/4 = 0.015625 m² and Cxy = 0. Exact disk fractions preserve the initial area while the straight interface reconstruction introduces a small second-moment discrepancy. A tilted ellipse test separately exercises a nonzero cross term.

At 0.1 s (dimensionless time 0.14), the largest covariance conversion discrepancy over four paired runs is 3.83 × 10⁻¹⁷ m² or less. Compare the computed speed with each group's finest available FEATFLOW time history, using linear interpolation between bracketing samples. All three groups supply circularity and height. TP2D and FreeLIFE supply area. The MooNMD tables fill the area column with zeros for every time sample, so its area and signed area discrepancy are archived as null. The published terminal outlines describe a later instant and provide no direct early-time covariance measurement.

| Case | Cells/diameter | Initial horizontal variance error (m²) | Speed minus TP2D (mm/s) | Minus FreeLIFE (mm/s) | Minus MooNMD (mm/s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | +2.8383 × 10⁻⁷ | −1.848 | −1.187 | −1.933 |
| 1 | 16 | +4.3957 × 10⁻⁸ | −0.384 | +0.276 | −0.470 |
| 2 | 8 | +2.8383 × 10⁻⁷ | −1.261 | +0.007 | −0.869 |
| 2 | 16 | +4.3957 × 10⁻⁸ | −0.224 | +1.044 | +0.168 |

[Paired solver outputs and maximum field conversion errors](artifacts/leg_hysing/early_shape_unit_pairs.json) · [Per-group input hashes, SI reference values and signed differences](artifacts/leg_hysing/early_shape_unit_references.json) · [Published data](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

```sh
git clone https://github.com/rmuenste/ff-angular.git reference-ff
git -C reference-ff checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_units.py --duration .1 --vof-scheme plic --exact-disc --material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex > /tmp/shape-units.json
python scripts/compare_hysing_shape_units.py /tmp/shape-units.json reference-ff/src/assets/files/bubble2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/early_shape_unit_references.json
python -m pytest -q tests/test_plic_phase_covariance.py tests/test_hysing_gate.py -k 'covariance or dimensionless_bubble_observables'
```

## Half-second SI and bubble-unit regressions with both pressure links

Start from the same disk and material sets as above. Advance to 0.5 s (0.7 bubble time units) with height-parabola curvature. Compare arithmetic density (base) and a strip one cell wide (full). For each accepted step compare the SI solution with its converted counterpart. Record the first crossing of 1e−8 in liquid fraction, 1e−7 m/s in each face velocity, and 1e−3 Pa in pressure. The additional mean-free diagnostic removes the uniform pressure offset before comparing fields. Locations identify cell centres or staggered face centres in SI. Null means the field stayed below threshold through the last accepted step. The pressure gauge diagnostic does not affect acceptance.

| Case | Cells/diameter | Link | Last time (s) | Unit gate | Max fraction difference | Max velocity difference (m/s) | Max pressure difference (Pa) | Speed minus TP2D / FreeLIFE / MooNMD (mm/s) |
|---:|---:|---|---:|---|---:|---:|---:|---|
| 1 | 8 | base | 0.5000 | true | 2.99e-13 | 5.22e-13 | 9.88e-10 | +0.428 / +0.485 / +0.344 |
| 1 | 16 | base | 0.5000 | false | 2.82e-07 | 6.42e-07 | 1.65e-03 | +1.467 / +1.524 / +1.383 |
| 2 | 8 | base | 0.5000 | true | 1.43e-14 | 8.27e-13 | 4.79e-10 | +2.049 / +2.847 / +3.780 |
| 2 | 16 | base | 0.5000 | true | 6.38e-09 | 2.34e-08 | 1.39e-04 | +2.827 / +3.625 / +4.558 |
| 1 | 8 | full | 0.5000 | true | 2.30e-13 | 1.34e-12 | 1.61e-09 | +2.256 / +2.314 / +2.173 |
| 1 | 16 | full | 0.5000 | true | 6.97e-11 | 1.99e-10 | 1.78e-07 | +1.608 / +1.665 / +1.525 |
| 2 | 8 | full | 0.5000 | true | 4.98e-14 | 3.34e-12 | 3.52e-09 | +4.745 / +5.543 / +6.476 |
| 2 | 16 | full | 0.5000 | true | 6.84e-09 | 9.27e-09 | 8.27e-05 | +2.780 / +3.578 / +4.511 |

All eight pairs reach 0.5 s. The 16-cell Case 1 arithmetic pair first exceeds the fraction threshold on step 47 at 0.330880 s, followed by both velocity components on step 56 at 0.394239 s. Both raw and mean-free pressure first exceed 0.001 Pa on step 58 at 0.408319 s, at (0.765625, 0.484375) m. Removing a spatially uniform offset leaves that discrepancy. The four full-width pairs pass this half-second unit gate.

The final column uses the three independent speed histories at the last accepted time for each row. The field columns compare two representations of the same numerical scheme. Input checksums and all observable comparisons are included in the reference files.

[base field audit](artifacts/leg_hysing/half_second_units_base.json) · [base external references](artifacts/leg_hysing/half_second_reference_base.json)

[full field audit](artifacts/leg_hysing/half_second_units_full.json) · [full external references](artifacts/leg_hysing/half_second_reference_full.json)

Use the pinned reference checkout above and run from the repository root. The units command returns 1 when its numerical gate fails and still writes the complete audit.

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for mode in base full; do
  set --
  if [ "$mode" = full ]; then set -- --pressure-link-width 1; fi
  folder=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
  python scripts/verify_hysing_units.py --duration .5 --vof-scheme plic --exact-disc --material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex --audit-fields "$@" --check-against "$folder/half_second_units_$mode.json" > "/tmp/hysing-half-$mode.json"
  python scripts/compare_hysing_shape_units.py "/tmp/hysing-half-$mode.json" reference-ff/src/assets/files/bubble2 --include-failed --check-against "$folder/half_second_reference_$mode.json" || exit 1
done
```

## Replay from a common step-start state

For the Case 1 half-second experiment above, evolve independent SI and bubble-unit histories. At each accepted step, start a second bubble-unit solve from the converted SI liquid fraction, MAC face velocities and pressure. Rebuild material fields and use the same physical time step. A fourth, SI-to-SI replay reproduces every measured stage exactly. The projection uses a cold pressure solve. The saved maximum-norm differences cover phase transport, capillary force density, material momentum increment, provisional and projected face velocities, and pressure. The independent reference for the continuous trajectory remains the three FEATFLOW speed histories compared above.

| Cells/diameter | Pressure link | Steps | Continuous max face velocity difference (m/s) | Common-state max (m/s) | Continuous max pressure difference (Pa) | Common-state max (Pa) |
|---:|---|---:|---:|---:|---:|---:|
| 8 | arithmetic | 26 | 5.2173e-13 | 4.7823e-14 | 9.8828e-10 | 8.5265e-12 |
| 16 | arithmetic | 72 | 6.4167e-07 | 8.2113e-15 | 1.6523e-03 | 1.0914e-11 |
| 8 | full width | 26 | 1.3363e-12 | 2.3555e-14 | 1.6101e-09 | 5.7980e-12 |
| 16 | full width | 72 | 1.9942e-10 | 8.7789e-15 | 1.7780e-07 | 1.0346e-11 |

For the 16-cell arithmetic pair, independent trajectories have their largest pressure and corrected velocity discrepancies at step 58. Converting the same step-start state yields pressure and velocity discrepancies of 2.84e-13 Pa and 1.04e-16 m/s on that step. This localizes the large discrepancy to the evolution of differences already present in the incoming states. Several coupled stages respond to those differences, so the stage maxima alone cannot assign the amplification to a single operator.

[Peak errors and per-run artifact names](artifacts/leg_hysing/unit_replay_peaks.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
folder=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for n in 8 16; do
  python scripts/verify_hysing_unit_replay.py --cpd "$n" --check-against "$folder/unit_replay_base_$n.json" > /dev/null || exit 1
  python scripts/verify_hysing_unit_replay.py --cpd "$n" --pressure-link-width 1 --check-against "$folder/unit_replay_full_$n.json" > /dev/null || exit 1
done
```

## Unit consistency through the three-second benchmark

Repeat the same material-momentum, pressure-link and independent-reference comparisons with a requested horizon of 3 s (4.2 bubble times). Advance the SI and bubble-unit solutions together only while their converted stable time steps agree to relative tolerance 1e−7. At a mismatch the last accepted time is the end of the paired evidence. All maximum field differences below span the accepted portion of the trajectory. External speed errors are evaluated at the stated time.

| Link | Case | Cells/diameter | Completed steps | Last time (s) | Unit gate | Maximum velocity difference (m/s) | Maximum pressure difference (Pa) | Speed minus TP2D / FreeLIFE / MooNMD (mm/s) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| base | 1 | 8 | 151 | 3.000000 | False | 7.7002e-05 | 1.3414e-01 | -2.732 / -3.038 / -2.738 |
| base | 1 | 16 | 427 | 3.000000 | False | 3.7183e-05 | 2.2123e-02 | +2.253 / +1.948 / +2.248 |
| base | 2 | 8 | 766 | 3.000000 | True | 8.6293e-09 | 1.0957e-05 | -16.785 / -5.326 / -13.143 |
| base | 2 | 16 | 2997 | 3.000000 | True | 3.8619e-08 | 1.3896e-04 | -6.291 / +5.168 / -2.649 |
| full | 1 | 8 | 151 | 3.000000 | False | 2.1653e-02 | 5.1427e+01 | -0.893 / -1.198 / -0.898 |
| full | 1 | 16 | 427 | 3.000000 | False | 1.8621e-06 | 3.8371e-04 | +1.922 / +1.616 / +1.916 |
| full | 2 | 8 | 605 | 2.371405 | False | 1.0917e-03 | 9.8467e+00 | -30.387 / -22.351 / -26.907 |
| full | 2 | 16 | 820 | 0.835290 | False | 5.3347e-07 | 1.1070e-03 | -4.328 / -3.002 / -2.003 |

The arithmetic link passes both Case 2 grids over the full horizon. All four full-width pairs passed at 0.5 s, but none pass the three-second gate. On the two Case 2 grids the full-width pair stops at 2.371405 and 0.835290 s respectively when the stable time steps disagree. In every Case 2 row the SI time, area, centroid height, circularity and rise speed match the corresponding accepted sample of the independently executed three-second SI trajectory exactly. Case 1 reaches three seconds on both grids in both settings and exceeds the conversion error limits. These checks retain the production arithmetic default and keep the Case 1 scaling discrepancy open.

[base paired field audit and stop events](artifacts/leg_hysing/three_second_units_base.json) · [base reference offsets at the last accepted time](artifacts/leg_hysing/three_second_unit_reference_base.json)

[full paired field audit and stop events](artifacts/leg_hysing/three_second_units_full.json) · [full reference offsets at the last accepted time](artifacts/leg_hysing/three_second_unit_reference_full.json)

Repeat the half-second reproduction commands with `--duration 3`, omit `--audit-fields`, and use `three_second_units_$mode.json` and `three_second_unit_reference_$mode.json` as the respective regression archives. Both full reports return exit code 1 because at least one numerical gate fails. The reference comparison with `--include-failed` checks the accepted SI endpoints.

[Material velocity fit conditioning and analytic moving-contact errors](HYSING-MATERIAL-FIT-CONDITIONING.md)

[Three-second Case 1 time-step refinement and signed speed discrepancies](HYSING-TIME-REFINEMENT-UNITS.md)

[Half-tank symmetry, mirrored whole-bubble observables and independent speed comparisons](HYSING-SYMMETRY-DOMAIN.md)


## Isolated length-scale checks for interface normals

Use an 8 × 8 grid with spacings 2L and L and the planar fraction field α(i,j) = c(2i + 3j)/64. The outgoing normal is (−1,−3)/√10 and the curvature is zero, including cells using one-sided differences. A constant field has a zero normal. An independent curved-field check uses α(i,j) = (4i²+j²)/256. Evaluate the centred divergence of its analytic unit radial normal at column 3, row 4 and compare Lκ. This separates floating-point norm errors from the truncation error of the divergence stencil.

Sweep L over 10⁻²⁴, 10⁻³, 1, 10³ and 10²⁴ and c over 1 and 10⁻¹⁶ in float32 and float64. These length factors and contrasts exercise underflow and overflow in the square of a representable gradient. Use the original sum of squares where it is normal and finite, a scaled hypotenuse otherwise, and zero normal in constant cells. The divergence and height functions use the same normal convention.

At L = 10²⁴ and c = 1, the maximum float32 component error drops from 46,874 to 5.96×10⁻⁸. At the same L with c = 10⁻¹⁶ the float32 gradient itself is subnormal and the remaining component error is 1.63×10⁻⁵. The maximum float64 component error across all ten settings is 3.89×10⁻¹⁶. The solver's standard Hysing unit comparisons use double precision. This benchmark measures the local operator in both precisions.

[Current operator results](artifacts/leg_hysing/interface_normal_unit_scales.json) · [Pre-change results](artifacts/leg_hysing/interface_normal_unit_scales_before.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_interface_normal_units.py --check-against "$d/interface_normal_unit_scales.json"
git worktree add --detach /tmp/tensorfvm-normal-baseline c5dd718dadf4895c5f0a52b61fb0ae2a6ff34764
PYTHONPATH=/tmp/tensorfvm-normal-baseline/src python scripts/verify_interface_normal_units.py --check-against "$d/interface_normal_unit_scales_before.json"
```


## Exact power-of-two base units at 0.1 s

Independently advance the full tank in SI and in computational units with base values L = 0.5 m, U = 0.5 m/s and ρ = 1024 kg/m³. The time unit is 1 s, the pressure unit is 256 Pa, and multiplication by these scale factors is exact for normal binary floating-point values in range. The exact initial disk, material momentum, conservative stress, harmonic vertex viscosity and nearest-frame height-parabola curvature are common to both runs. Physical Re is 35 and Eo is 10 (Case 1) or 125 (Case 2) regardless of the chosen bases. The trajectory API accepts times in seconds and returns positions and velocities in SI for explicitly scaled solvers.

| Case | Cells/diameter | Steps | Peak α difference | Peak velocity difference (m/s) | Peak pressure difference (Pa) | SI rise speed − TP2D (mm/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 6 | 0 | 0 | 0 | -1.8475 |
| 1 | 16 | 15 | 0 | 0 | 0 | -0.3844 |
| 2 | 8 | 22 | 0 | 0 | 0 | -1.261 |
| 2 | 16 | 91 | 0 | 0 | 0 | -0.22434 |

The field differences are maxima over all accepted steps. The independent comparison interpolates each group's published time series at 0.1 s. These observations cover the initial rise only. [Paired fields and observables](artifacts/leg_hysing/dyadic_initial_unit_pairs.json) · [TP2D, FreeLIFE and MooNMD errors and input digests](artifacts/leg_hysing/dyadic_initial_references.json).

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_units.py --unit-scales .5 .5 1024 --duration .1 --vof-scheme plic --exact-disc --material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex --continue-on-step-mismatch --audit-fields --check-against "$d/dyadic_initial_unit_pairs.json" > /tmp/dyadic-initial.json
git clone https://github.com/rmuenste/ff-angular.git reference-ff
git -C reference-ff checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/compare_hysing_shape_units.py /tmp/dyadic-initial.json reference-ff/src/assets/files/bubble2 --check-against "$d/dyadic_initial_references.json"
```


## Three-second power-of-two control

Repeat the initial-rise experiment from rest to 3 seconds. Also read the archived full-tank nearest-frame run in the conventional bubble units (0.5 m, 0.7 m/s and 1000 kg/m³). For each pair, use its native SI trajectory and compare to reference at the terminal time. Each error column for unit conversion reports a maximum over all accepted steps.

| Case | Cells/diameter | Steps with power-of-two bases | Unit gate | Peak velocity difference (m/s), power of two | Peak velocity difference (m/s), conventional | SI speed − TP2D (mm/s), power-of-two pair |
|---:|---:|---:|---|---:|---:|---:|
| 1 | 8 | 151 | True | 0 | 7.7002e-05 | -2.7324 |
| 1 | 16 | 427 | True | 0 | 3.7183e-05 | +2.253 |
| 2 | 8 | 766 | True | 0 | 8.6293e-09 | -16.785 |
| 2 | 16 | 2997 | True | 0 | 3.8619e-08 | -6.2912 |

[Three-second power-of-two audit](artifacts/leg_hysing/dyadic_terminal_unit_pairs.json) · [Independent reference errors](artifacts/leg_hysing/dyadic_terminal_references.json) · [Conventional unit control](artifacts/leg_hysing/full_tank_nearest_frame_units.json).

Use the initial-rise reproduction commands above with `--duration 3` and the `dyadic_terminal_unit_pairs.json` archive. Use `--include-failed` with the independent reference script and check against `dyadic_terminal_references.json`. The two types of comparison measure different properties: the former tests dimensional consistency, the latter quantifies physical trajectory error.


## One base unit at a time over three seconds

Repeat the 8- and 16-cell full-tank material cases from rest. Change only length to 0.5 m, only velocity to 0.5 m/s, or only density to 1024 kg/m³. All other base values equal one in SI. The matching terminal computational times are 6, 1.5 and 3, respectively. All twelve runs completed their 3 s physical interval; the largest restored phase, pressure and velocity differences were zero throughout. The native endpoint values, accepted step counts and the three independently recomputed external comparisons match the combined power-of-two audit above. This controlled experiment uses exactly representable binary base changes.

[Twelve unit controls](artifacts/leg_hysing/single_dyadic_unit_summary.json) · [Length](artifacts/leg_hysing/single_dyadic_length_units.json) · [Velocity](artifacts/leg_hysing/single_dyadic_velocity_units.json) · [Density](artifacts/leg_hysing/single_dyadic_density_units.json) · [Physical reference errors at the shared SI endpoints](artifacts/leg_hysing/dyadic_terminal_references.json)

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for setup in 'length .5 1 1' 'velocity 1 .5 1' 'density 1 1 1024'; do
  read -r component length speed density <<< "$setup"
  python scripts/verify_hysing_units.py --unit-scales "$length" "$speed" "$density" --duration 3 --vof-scheme plic --exact-disc --material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex --continue-on-step-mismatch --audit-fields --check-against "$d/single_dyadic_${component}_units.json" >/dev/null || exit 1
done
```
