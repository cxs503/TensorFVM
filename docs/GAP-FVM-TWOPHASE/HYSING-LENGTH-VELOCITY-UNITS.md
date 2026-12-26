# Diameter and gravity-velocity units in Hysing Case 2

Use the 1 × 2 m tank, 0.5 m initial bubble diameter D, gravity 0.98 m/s² and liquid density 1000 kg/m³. The natural length and speed units are D and √(gD) = 0.7 m/s. The time unit is L/U and the pressure unit is ρU². Restore each clock, face velocity and pressure to SI before comparing. One shared-step pair and two independently stepped trajectories start from the same exact initial disc on 8 cells per diameter. Use the relative material momentum, specific viscous and capillary work and normalized adaptive controller throughout. All four systems and both stepping protocols were repeated from rest.

Keep density units at 1000 kg/m³ while varying the length and speed units. The binary 0.5 m, 0.5 m/s case distinguishes scale changes representable as powers of two. In the shared-step runs, the following errors are peaks on all accepted steps. Each output also includes terminal centroid, circularity and gas velocity against the original TP2D, FreeLIFE and MooNMD archives with their hashes.

| L (m) | U (m/s) | Fraction | Velocity (m/s) | Pressure (Pa) | Shared-step gate |
|---:|---:|---:|---:|---:|---|
| 0.5 | 1 | 0 | 0 | 0 | True |
| 1 | 0.7 | 7.6965e-09 | 8.5311e-08 | 3.9856e-05 | True |
| 0.5 | 0.7 | 7.6965e-09 | 8.5311e-08 | 3.9856e-05 | True |
| 0.5 | 0.5 | 0 | 0 | 0 | True |

For independent stepping, clip only the final step of each simulation to land at three physical seconds. Compare the last fields at this common endpoint. Equal-index skew compares the physical times of matching step indices.

| L (m) | U (m/s) | SI / converted steps | Peak clock skew (s) | Final fraction | Final velocity (m/s) | Final pressure (Pa) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 1 | 766 / 766 | 0 | 0 | 0 | 0 |
| 1 | 0.7 | 766 / 766 | 3.643e-11 | 5.7665e-09 | 2.2263e-09 | 4.7764e-07 |
| 0.5 | 0.7 | 766 / 766 | 3.643e-11 | 5.7665e-09 | 2.2263e-09 | 4.7764e-07 |
| 0.5 | 0.5 | 766 / 766 | 0 | 0 | 0 | 0 |

[Shared-step physical references](artifacts/leg_hysing/rt0_length_velocity_shared.json) · [Independent clocks](artifacts/leg_hysing/rt0_length_velocity_clocks.json) · [Density-only study and skirt polygons](HYSING-RT0-DENSITY-UNIT-CLOCKS.md)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_moving_pressure.py "$ref" --cells 8 --duration 3 --model rt0_specific_clock --relative-momentum --density-unit 1000 --length-unit 0.5 --velocity-unit 0.7 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_length_velocity_shared.json
python scripts/verify_rt0_independent_clocks.py --cells 8 --duration 3 --model rt0_specific_clock --density-unit 1000 --length-unit 0.5 --velocity-unit 0.7 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_length_velocity_clocks.json
```

## Run the installed solver

The public factory `tensorfvm.twophase_gap.hysing_rt0.make_hysing_rt0_solver` constructs the archived coupled configuration. The module command uses the repository reference file and the installed solver package, reports the reference hash and returns SI centroid and velocity samples bracketed by accepted steps.

```bash
python -m tensorfvm.twophase_gap.hysing_rt0 docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/featflow_trajectory_reference.json --case 2 --cpd 8 --length-unit 0.5 --velocity-unit 0.7 --density-unit 1000
```

[Installed solver output](artifacts/leg_hysing/rt0_physical_unit_samples.json)

At the diameter and gravity-speed scales, the full shared-step trajectory has peak fraction and velocity differences of 7.6965e-09 and 8.5311e-08 m/s. With independent clocks the final speed difference is 2.2263e-09 m/s. All observable comparisons in the installed command are in SI.
