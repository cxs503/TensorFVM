# Disk area and first moments in Hysing Case 2

Use disk/cell intersections to initialize the gas area in the one-by-two metre Hysing box. The radius is 0.25 m. A second control also integrates both first moments of the disk in each cut cell. These controls change different parts of the initial data. The phase transport branches share the height/facet curvature and material momentum treatment. [Reference histories, units and observation definitions](HYSING-HEIGHT-PHASE-TRANSPORT.md)

## Initial area

At 16 cells per diameter the four-by-four subcell rule gives 0.197021484375 m². The integrated disk gives 0.1963495408493621 m², within roundoff of π/16 m². The L1 change across all initial cell fractions integrates to 13.94 cm². Warm up independently from rest to 2 s with the selected initialization, then branch into native PLIC and moment transports and run to 3 s. Each geometry uses its own adaptive time grid. [Initial fields and quantitative endpoint and trajectory comparisons](artifacts/leg_hysing/initial_disk_phase_comparison.json)

| Initial area | Transport | TP2D full L1 (cm²) | FreeLIFE full L1 (cm²) | MooNMD full L1 (cm²) | Left satellite area (% TP2D) | Left Δy (mm) | Rise-speed RMS outside reference range (mm/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Subcell | Native PLIC | 237.88 | 271.18 | 184.49 | 233.81 | +49.22 | 5.47 |
| Integrated | Native PLIC | 204.01 | 237.71 | 166.47 | 185.26 | +32.62 | 6.21 |
| Subcell | Phase moments | 253.97 | 286.34 | 221.78 | 123.10 | +37.73 | 5.12 |
| Integrated | Phase moments | 248.13 | 274.98 | 206.87 | 125.66 | +38.27 | 5.75 |

The measured area RMS outside the published area range over 2–3 s falls from 6.7320 to 0.01484 cm² on both branches. The exact mathematical initial area and the rounded published area measurements differ slightly. The integrated initialization reduces all three terminal full-field errors. Satellite size and height improve on the native branch and increase slightly on the moment branch.

## Initial centred moments

The installed `tensorfvm.vof_verification.geometry.circle_cell_moments` returns the existing intersection fractions and both centred moments in unit-cell coordinates. To integrate x relative to the disk centre, use the divergence theorem with the primitive −(R²−x²−y²)/2. The circular arc contributes zero. Integrate the polynomial on the parts of the two vertical cell faces inside the circle. Apply the corresponding formula on horizontal faces for y, then translate the moments to the cell centre. Tests cover the analytic quarter disk, rectangular cells, an off-centre disk, global first moments and an independent 8,192-edge polygon integration.

For this control, both runs start the two phase transport branches at rest with identical exact area fractions. The moment branch uses either PLIC-reconstructed moments or the integrated moments. PLIC itself ignores this initial moment choice but shares its adaptive steps with the moment branch, so its outputs can differ indirectly. The first shared published trajectory time is 0.004336477 s. Terminal polygon comparisons remain at 3 s. [Eight cells per diameter, both initial moment choices](artifacts/leg_hysing/initial_moments_phase_comparison.json)

At eight cells per diameter, integrated moments lower the moment branch's TP2D full L1 from 704.72 to 656.51 cm². Its left satellite's vertical offset changes from +67.75 to +68.72 mm and its rise-speed RMS outside the reference range grows from 14.54 to 17.46 mm/s.

At 16 cells per diameter, integrated moments lower the terminal full-field L1 on the moment branch from 386.74 to 361.13 cm² against TP2D, from 392.81 to 369.93 cm² against FreeLIFE and from 370.07 to 325.22 cm² against MooNMD. The vertical offset of the left satellite grows from +27.94 to +38.23 mm and the rise-speed RMS outside the published range grows from 4.08 to 4.87 mm/s. [Sixteen cells per diameter, both initial moment choices](artifacts/leg_hysing/initial_moments_phase_16.json)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2 --paired-phase --material-momentum > sampled.json
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2 --paired-phase --material-momentum --exact-disc > integrated.json
python scripts/compare_hysing_initialization.py sampled.json integrated.json --phase-references "$FEATFLOW"
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 8 --start 0 --paired-phase --material-momentum --exact-disc > reconstructed.json
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 8 --start 0 --paired-phase --material-momentum --exact-disc --exact-start-moments > exact-moments.json
python scripts/compare_hysing_initialization.py reconstructed.json exact-moments.json --phase-references "$FEATFLOW"
```

## Restarting a benchmark

Pass `--checkpoint-dir DIRECTORY` to the feedback driver to retain numeric fields, sweep parity, pressure warm start, transported moments, accepted-step histories and force diagnostics. Compatible experiments can share the warmup to the branch time. The driver saves coupled branches together every eight accepted steps and at the endpoint. Writes replace the previous checkpoint atomically. A process interrupted during a step resumes at the preceding saved common time. Use the same solver code and runtime to reproduce a trajectory. A local interruption test on the 8-cell exact-disk case stopped first during warmup and again after a coupled checkpoint. Its complete resumed JSON matched an uninterrupted calculation on all 22 steps and 23 observations.

The drop-oscillation driver accepts the same option and saves at its 24 observation times. The checkpoint includes the previous quadrupole, interpolated crossings, shape samples and energy samples.

At 32 cells per diameter the integrated disk reduces area RMS outside the published range from 3.68028 to 0.01484 cm² on both phase branches. With native PLIC the TP2D full-field error increases from 80.26 to 87.36 cm², and the rise-speed RMS outside the range increases from 1.780 to 2.198 mm/s. With transported moments the corresponding changes are 166.80 to 169.27 cm² and 0.040 to 0.958 mm/s. The area correction is reproducible on both grids. Its impact on final shape changes with resolution. [Paired initialization controls and independent reference errors](artifacts/leg_hysing/initial_disk_phase_comparison_32.json)

## Does the pre-breakup warm start affect the terminal comparison?

At 32 cells per diameter, switch to the paired height/facet and material-momentum models either at rest or after the standard 2 s warm-up. Both runs use an integrated initial disk and PLIC-reconstructed initial moments when the moment branch starts. Integrate both rise-speed errors over exactly 2–3 s, interpolating the earlier run at the start of that interval. The two simulations may take different adaptive steps.

| Branch start (s) | Transport | TP2D area L1 (cm²) | FreeLIFE | MooNMD | Speed RMS outside envelope (mm/s) |
|---:|---|---:|---:|---:|---:|
| 0 | PLIC | 114.64 | 202.52 | 103.02 | 2.860 |
| 2 | PLIC | 87.36 | 181.17 | 94.90 | 2.198 |
| 0 | Moments | 247.06 | 330.03 | 236.65 | 5.469 |
| 2 | Moments | 169.27 | 224.04 | 141.80 | 0.958 |

The error increases for both transports when the experimental branches evolve from rest. The longer run also changes the forces and momentum used before 2 s. The comparison measures the effect of that complete early evolution. [Endpoint errors, common-interval trajectories and native hashes](artifacts/leg_hysing/start_time_height_phase_32.json)

```sh
for start in 0 2; do
    PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 32 --paired-phase --material-momentum --exact-disc --start "$start" --trajectory-start 2
done
```

## Centroid displacement and integrated speed from 2 to 3 s

For a material gas volume in a closed incompressible system, its vertical centroid displacement equals the time integral of its gas-averaged vertical velocity. For each recorded trajectory, subtract the trapezoidal integral of speed from the observed height change and retain that residual. Use each group's original time grid, with interpolated endpoints. The three contributions below add to the terminal height error relative to TP2D. All columns are in mm.

| Coupling begins (s) | Transport | Height error at 2 s | Integrated speed difference | Difference of closure residuals | Height error at 3 s |
|---:|---|---:|---:|---:|---:|
| 0 | PLIC | +2.685 | +1.684 | +3.486 | +7.855 |
| 2 | PLIC | +0.321 | +0.915 | +3.503 | +4.739 |
| 0 | Phase moments | +2.584 | +5.089 | +2.895 | +10.568 |
| 2 | Phase moments | +0.321 | −1.630 | +2.949 | +1.640 |

For moment transport from rest, its own displacement residual is −0.494 mm. On the same interval the published residuals are −3.389 mm for TP2D, −4.197 mm for FreeLIFE and +0.332 mm for MooNMD. Thus the closure contribution depends on both recorded trajectories. The larger TP2D height error for moment transport coupled from rest arises chiefly from the integrated speed difference. Recompute with `scripts/compare_hysing_momentum_history.py RUN.json --reference-directory "$FEATFLOW" --trajectory-start 2`. [All three groups, absolute balances, SI units and source digests](artifacts/leg_hysing/centroid_rise_balance_32.json)
