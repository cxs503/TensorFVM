# Impulsive buoyancy in the closed Hysing box

For the Case 2 densities the initial gas acceleration in the standard closed rectangle is approximately **0.638668 m/s²**. The unbounded 2-D circle gives **0.978042 m/s²**. The walls account for about 35% of the unbounded value. A finite-volume calculation at 64 cells per diameter gives a −0.0212% discrepancy against the box reference. The corresponding Case 1 discrepancy is −0.658%.

## Independent two-fluid reference

At release the velocity is zero, so the initial viscous and inertial transport terms vanish. The interface is circular with constant curvature. The control sets surface tension to zero to remove curvature reconstruction errors. The accelerations in the two fluids are gradients of harmonic potentials. At each wall the outer potential has zero normal derivative. On the circle, normal acceleration and pressure are continuous. With length scaled by radius, potential scaled by radius times gravity, and q = ρgas / ρliquid, the circle conditions are

```text
∂r φout = ∂r φin
φout − q φin = −(1 − q) sin θ + constant.
```

The reference uses regular Fourier harmonics inside the circle and exterior multipoles reflected evenly in the four walls. The constant potential is immaterial. Midplane symmetry permits sine harmonics of odd order and cosine harmonics of even order. Normal matching determines the interior coefficients from the exterior normal derivative. Enforcing pressure continuity in each Fourier mode then fixes the exterior solution. By the mean-value property of harmonic functions, the mean vertical acceleration inside the disk equals its value at the centre. Only the first sine coefficient contributes there. In free space the interior dipole and the decaying exterior dipole give the closed form g(1−q)/(1+q).

The reported box references use 16 angular modes and 32 layers of wall images. Doubling the image layers from 16 to 32 changes the Case 2 standard-box acceleration by 0.00000456 m/s². The maximum sampled wall-normal residual at 32 layers is 0.00000391 in units of gravity. The artifact reports separate angular and image refinement and transmission residuals between angular collocation points. A remote-wall limit checks the analytic free-space acceleration for rising and sinking circles. Equal densities give zero acceleration. [Harmonic reference implementation](../../scripts/hysing_initial_potential.py) · [All residuals, references and finite-volume measurements](artifacts/leg_hysing/initial_buoyancy.json)

## Finite-volume projection

Each circle has diameter 0.5 m. The standard rectangle is 1 × 2 m with the centre at (0.5, 0.5) m. Wider boxes scale all centre-to-wall distances while holding the disk and cell size fixed. Each run initializes the exact disk–cell intersection areas. The sealed MAC solver takes one phase-first momentum step from rest. The transported fraction is unchanged on this first step. The acceleration is the resulting gas-averaged velocity divided by Δt = 0.001 s. A regression repeats the impulse at half the time step in reduced pressure variables. The table uses the original cell-centre velocity measurement.

| Density ratio, liquid/gas | Box width in diameters | Box reference (m/s²) | Relative error, 8 cells | 16 cells | 32 cells | 64 cells |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 2 | 0.540441 | −7.91% | −3.27% | −1.43% | −0.658% |
| 10 | 4 | 0.728354 | −7.30% | −3.02% | −1.32% | −0.610% |
| 10 | 8 | 0.782866 | −7.22% | −2.99% | −1.31% | −0.603% |
| 1000 | 2 | 0.638668 | −3.73% | −0.878% | −0.180% | −0.0212% |
| 1000 | 4 | 0.880453 | −3.50% | −0.821% | −0.167% | −0.0189% |
| 1000 | 8 | 0.952697 | −3.48% | −0.817% | −0.167% | −0.0187% |

These measurements isolate the initial buoyancy and pressure response. Viscous layers, capillarity, transport and changes in shape enter later in the rise. The Case 2 discrepancy at about 0.5 s needs a comparison over that evolving interval. [Independent Hysing trajectory and timing controls](HYSING-SUBCELL-OBSERVABLES.md)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_initial_buoyancy.py
python -m pytest -q tests/test_hysing_gate.py -k 'two_fluid_box or initial_buoyancy'
```

## Bilinear gas velocity on the released disk

Use the same standard box, initial conditions, 1 ms impulse and independent harmonic reference. Both subcell observations integrate the exact disk first moments. A bilinear interpolant between horizontal-face endpoint speeds also contains a term proportional to the product of the two centred cell coordinates. Its coefficient is the top face’s transverse velocity jump minus the bottom face’s jump. Multiply this coefficient by the gas mixed moment in unit-cell coordinates and normalize the summed integral by total gas area. Velocity has units m/s and its change divided by the impulse duration gives m/s².

For a unit cell containing the upper-right quarter of the unit disk, the gas mean of v = xy is 1/(2π). This follows by polar integration of xy over the quadrant (integral 1/8) and division by the gas area π/4. Tests verify this mean and independently integrate mixed moments in each cut cell of a displaced disk on a rectangular mesh.

| Case | Cells/diameter | Box reference (m/s²) | Cell-centre | Affine, disk | Bilinear, disk | Bilinear error (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0.540441 | 0.497698 | 0.507323 | 0.507181 | -6.1542 |
| 1 | 16 | 0.540441 | 0.522784 | 0.527224 | 0.527089 | -2.4706 |
| 1 | 32 | 0.540441 | 0.532719 | 0.534747 | 0.534731 | -1.0565 |
| 1 | 64 | 0.540441 | 0.536885 | 0.537882 | 0.537862 | -0.4773 |
| 2 | 8 | 0.638668 | 0.614822 | 0.618060 | 0.617396 | -3.3306 |
| 2 | 16 | 0.638668 | 0.633062 | 0.633658 | 0.633452 | -0.8166 |
| 2 | 32 | 0.638668 | 0.637516 | 0.637568 | 0.637465 | -0.1884 |
| 2 | 64 | 0.638668 | 0.638532 | 0.638513 | 0.638480 | -0.0294 |

The mixed moment reproduces the bilinear velocity interpolation on the known initial disk. At 64 cells per diameter, the closed-box acceleration error decreases relative to the cell-centre observation for Case 1 and increases for Case 2. All measurements share their respective projected face field. [Inputs, wall residuals, signed errors and controls](artifacts/leg_hysing/bilinear_disk_release.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_initial_buoyancy.py --width 2 --cpd 8 16 32 64 --bilinear > release.json
python scripts/check_hysing_bilinear_release.py release.json
python -m pytest -q tests/test_bilinear_gas_observation.py
```

## Spatially resolved gas acceleration at release

Use the published densities, viscosities and tensions, height/parabolic curvature, material momentum, harmonic vertex viscosity and the sealed AMG projection. Repeat each release with capillarity disabled before solver construction. The circular interface has constant continuum curvature, so the same two-fluid potential solution provides the bulk acceleration for both runs. The gas is initially at rest and the volume fractions remain fixed over the first accepted step. Divide both staggered velocity components by the step duration. Bilinearly interpolate from their respective MAC faces. Integrate the squared vector discrepancy in two radial bands, normalising each by its own area. The inner band extends to 0.75R and the outer band from 0.75R to R. Face interpolation near the rim can use samples from both phases.

Differentiate the regular gas harmonics analytically, using 16 potential modes and 32 image layers. Compare with 12 modes and 16 layers. The harmonic mean-value property gives the same mean vertical acceleration in both concentric bands as in the disk. The reference refinement changes the field RMS by at most 5.15e-06 m/s². An affine staggered-field test checks face offsets, and analytic polynomial gradients check both acceleration components.

| Case | Cells/diameter | Core RMS error (m/s²) | Rim RMS error (m/s²) | Rim signed vertical bias (m/s²) | Rim RMS change on enabling capillarity (m/s²) |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0.14894 | 0.46171 | -0.27394 | 0.029167 |
| 1 | 16 | 0.07579 | 0.36744 | -0.14172 | 0.004115 |
| 1 | 32 | 0.03764 | 0.26873 | -0.06817 | 0.001668 |
| 1 | 64 | 0.01879 | 0.19483 | -0.03327 | 0.000486 |
| 2 | 8 | 0.42975 | 0.86836 | -0.50726 | 0.003010 |
| 2 | 16 | 0.20290 | 0.68542 | -0.26701 | 0.000444 |
| 2 | 32 | 0.10204 | 0.52983 | -0.13173 | 0.000494 |
| 2 | 64 | 0.04484 | 0.35748 | -0.05768 | 0.000109 |

The table uses a 10 µs step, 48 Gaussian nodes in squared radius per band and 512 uniform angles. Doubling the quadrature from 24 × 256 changes the tabulated diagnostics by at most 0.000403 m/s². Halving the step on the finer quadrature changes them by at most 0 m/s². All eight cases have opposite signed mean vertical errors in the core and rim. Their partial cancellation in an integrated velocity conceals larger local errors. The forced excursion at release and the later bubble breakup require separate measurements.

[Two-component errors, averaged biases, quadrature and time-step controls](artifacts/leg_hysing/initial_acceleration_field.json)

```sh
python -m pip install -e '.[benchmark,amg]' pytest
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_impulse_field.py --radial 48 --angular 512 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/initial_acceleration_field.json
python -m pytest -q tests/test_hysing_impulse_field.py tests/test_hysing_gate.py -k "impulse_field or two_fluid_box or initial_buoyancy"
```

## Observation error from sampling across the interface

Compute independent gas and liquid accelerations from the same harmonic potential reference. For a mode k with gas potential coefficient I, pressure matching determines the outer trace V = qI − (1−q)δₖ₁. Outside the circle, continue the local potential by A rᵏ + B r⁻ᵏ with the original angular function. Then A+B=V and A−B=I. This local expansion is used only on MAC faces near the disk, where the validation points are also checked against the reflected exterior multipole derivatives.

Compare two representations of the continuum field on MAC faces. One samples at each face centre, using the interior trace at the circle. The other integrates the normal acceleration along each face, splitting at geometric circle intersections. Bilinearly interpolate either representation onto the same gas quadrature points as the gravity-only numerical run. Let o be the sampled analytic field minus the gas reference, and d the numerical field minus the sampled analytic field. The squared total error equals ⟨|o|²⟩ + ⟨|d|²⟩ + 2⟨o·d⟩. Report the signed cross term separately.

| Case | Cells/diameter | Rim total RMS | Face-average sampling RMS | Numerical minus sampled RMS | Cross term |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0.46080 | 0.23205 | 0.26203 | +0.089825 |
| 1 | 16 | 0.36741 | 0.16832 | 0.22905 | +0.054197 |
| 1 | 32 | 0.26873 | 0.12308 | 0.16409 | +0.030142 |
| 1 | 64 | 0.19483 | 0.08757 | 0.12212 | +0.015377 |
| 2 | 8 | 0.86835 | 0.27438 | 0.65138 | +0.254450 |
| 2 | 16 | 0.68542 | 0.19898 | 0.53914 | +0.139532 |
| 2 | 32 | 0.52983 | 0.14548 | 0.42344 | +0.080252 |
| 2 | 64 | 0.35748 | 0.10349 | 0.28187 | +0.037631 |

The RMS columns have units m/s² and the cross term has units m²/s⁴. The table uses 16 Gauss points on each smooth face segment. The maximum absolute change on doubling the order from eight is below 1e-14 in the respective output units. At 64 cells the Case 2 rim discrepancy between the computed and reference face-average observations is 0.282 m/s², larger than the 0.104 m/s² sampling discrepancy. Both plus their positive covariance contribute to the total. This is a diagnostic of the released, gravity-only bubble; later deformation requires a time-dependent reference.

[All face representations, inner and outer regions, and the squared-error budgets](artifacts/leg_hysing/initial_acceleration_face_controls.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_face_impulse_control.py --face-order 16 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/initial_acceleration_face_controls.json
python -m pytest -q tests/test_hysing_face_impulse_control.py
```

## Interface-resolved density on pressure links

Isolate the first gravity-only projection in the closed rectangular tank. On each centre-to-centre segment use β = 1/[ρg + (ρl−ρg) f], where f is the length fraction in liquid. Compare the conventional two-cell arithmetic fraction to a PLIC estimate assembled from both half-segments and an independent analytic circular chord. All three closures use the same sealed conservative divergence and face pressure gradient. Use a sparse direct solve with a pinned gauge and one flux-residual correction. Compare the baseline face accelerations with the production MAC step before evaluating the alternative closures against the finite-box two-fluid potential.

| Case | Cells/diameter | Arithmetic rim RMS | PLIC rim RMS | Circle rim RMS | PLIC core RMS |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0.46080 | 0.31318 | 0.31459 | 0.06532 |
| 1 | 16 | 0.36741 | 0.21179 | 0.21156 | 0.01733 |
| 1 | 32 | 0.26873 | 0.17247 | 0.17289 | 0.01272 |
| 1 | 64 | 0.19483 | 0.12028 | 0.11981 | 0.00584 |
| 2 | 8 | 0.86835 | 0.41826 | 0.41841 | 0.11216 |
| 2 | 16 | 0.68542 | 0.27292 | 0.27289 | 0.02819 |
| 2 | 32 | 0.52983 | 0.23039 | 0.23038 | 0.02132 |
| 2 | 64 | 0.35748 | 0.17926 | 0.17922 | 0.01255 |

Errors are acceleration vector RMS in m/s². At every tested mesh the PLIC segment density decreases both core and rim errors in both cases. At 64 cells in Case 2 the rim error falls from 0.35748 to 0.17926 m/s². The exact circle gives 0.17922 m/s². This study measures an instantaneous pressure operator on a stationary interface. Applicability to coupled moving interfaces requires independent transport, capillary-balance and time-history checks.

[Per-grid core and rim errors, production cross-checks and acceleration divergence](artifacts/leg_hysing/initial_cut_link_projection.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_cut_link_projection.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/initial_cut_link_projection.json
python -m pytest -q tests/test_hysing_cut_link_projection.py
```

## Coupled PLIC pressure links over the first 0.1 s

The sealed MAC projection accepts an optional transverse strip width in cells. Omit `pressure_link_width` for the original arithmetic density. Width zero uses centre-to-centre line fractions, one averages over a complete staggered dual volume, and intermediate widths average a centred strip. Integrate its two half-cell rectangles against the local PLIC cuts, weighting by the phase densities. The pressure predictor, capillary force, Poisson matrix and velocity correction use the same pressure density. Viscous forces and transported momentum retain their volume-based inertia. Discrete hydrostatic initialization uses the corresponding vertical pressure density. The cached geometry follows phase updates and is restored on failed momentum steps.

For both Hysing materials start from exact disk fractions. Pair the SI and dimensionless runs as in the early shape study. Keep signed speed discrepancies against the independent trajectories and the maximum field conversion errors over the entire window.

| Case | Cells/diameter | Width | Steps | TP2D speed error (mm/s) | FreeLIFE (mm/s) | MooNMD (mm/s) | Paired units |
|---:|---:|---|---:|---:|---:|---:|---|
| 1 | 8 | arithmetic | 6 | -1.8475 | -1.1870 | -1.9326 | pass |
| 1 | 16 | arithmetic | 15 | -0.3844 | +0.2761 | -0.4695 | pass |
| 2 | 8 | arithmetic | 22 | -1.2610 | +0.0073 | -0.8689 | pass |
| 2 | 16 | arithmetic | 91 | -0.2243 | +1.0440 | +0.1677 | pass |
| 1 | 8 | 0.0 | 6 | -1.6805 | -1.0200 | -1.7656 | pass |
| 1 | 16 | 0.0 | 15 | -0.6120 | +0.0485 | -0.6971 | pass |
| 2 | 8 | 0.0 | 22 | -1.9603 | -0.6920 | -1.5683 | fail |
| 2 | 16 | 0.0 | 91 | -0.2037 | +1.0646 | +0.1884 | pass |
| 1 | 8 | 0.5 | 6 | -1.6660 | -1.0055 | -1.7511 | pass |
| 1 | 16 | 0.5 | 15 | -0.5118 | +0.1487 | -0.5969 | pass |
| 2 | 8 | 0.5 | 22 | -1.4055 | -0.1372 | -1.0135 | pass |
| 2 | 16 | 0.5 | 91 | -0.2273 | +1.0410 | +0.1647 | pass |
| 1 | 8 | 1.0 | 6 | -1.4704 | -0.8099 | -1.5554 | pass |
| 1 | 16 | 1.0 | 15 | -0.3208 | +0.3397 | -0.4058 | pass |
| 2 | 8 | 1.0 | 22 | -0.8879 | +0.3804 | -0.4958 | pass |
| 2 | 16 | 1.0 | 91 | -0.1396 | +1.1287 | +0.2525 | pass |

The zero-width Case 2 eight-cell run reaches 0.1 s but exceeds the paired unit thresholds: maximum velocity discrepancy 3.01 × 10⁻⁶ m/s and fraction discrepancy 4.84 × 10⁻⁸. Both finite widths pass all four paired runs. The full-width Case 2 sixteen-cell TP2D error is about −0.140 mm/s; disagreement with FreeLIFE remains positive. This window measures early motion. Later topology and breakup accuracy are separate tests.

[All methods, archived signed errors and source hashes](artifacts/leg_hysing/coupled_pressure_link_widths.json) · [Source tables and initial condition](HYSING-OBSERVABLE-UNITS.md)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for w in 0 .5 1; do
  python scripts/verify_hysing_units.py --duration .1 --vof-scheme plic --exact-disc --material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex --pressure-link-width "$w" > "/tmp/link-$w.json"
  status=$?  # Zero-width control reproduces the archived failed gate.
  if [ "$w" = 0 ]; then test "$status" = 1 || exit 1; else test "$status" = 0 || exit 1; fi
done
python scripts/compare_hysing_pressure_link_widths.py reference-ff/src/assets/files/bubble2 docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/early_shape_unit_pairs.json /tmp/link-0.json /tmp/link-.5.json /tmp/link-1.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_pressure_link_widths.json
python -m pytest -q tests/test_plic_link_pressure.py
```

## First second of coupled motion with full-width pressure strips

Use the initial disk, materials and transport settings from the preceding section. Advance every run from rest to 1 s without a restart. Compare the conventional density and a full-cell-wide strip. For each of the three published time histories, integrate the piecewise linear discrepancy from 0.01 to 1 s. The common lower limit avoids extrapolation through missing early source samples. Cross-check all available RMS discrepancies with two-point Gauss quadrature on the union of accepted times and original reference knots. MooNMD supplies speed, height and circularity; its zero-filled area column is excluded.

| Case | Cells/diameter | Pressure density | Steps | Speed RMS vs TP2D (mm/s) | FreeLIFE (mm/s) | MooNMD (mm/s) |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 8 | arithmetic | 51 | 1.718 | 1.392 | 1.789 |
| 1 | 8 | full strip | 51 | 2.051 | 1.805 | 2.087 |
| 1 | 16 | arithmetic | 143 | 1.372 | 1.229 | 1.387 |
| 1 | 16 | full strip | 143 | 1.391 | 1.274 | 1.400 |
| 2 | 8 | arithmetic | 252 | 6.928 | 6.350 | 6.036 |
| 2 | 8 | full strip | 250 | 5.088 | 4.891 | 4.803 |
| 2 | 16 | arithmetic | 989 | 2.976 | 2.875 | 2.806 |
| 2 | 16 | full strip | 988 | 2.902 | 2.864 | 2.817 |

Full-width strips reduce speed RMS against every group on the coarse Case 2 mesh. The finer Case 2 grid gives mixed changes and Case 1 speed RMS increases on both meshes. An improved initial pressure response does not ensure improved transient motion for both materials.

[Whole-window discrepancies and kinematic balances](artifacts/leg_hysing/one_second_strip_pressure_errors.json) · [Every accepted observation and independent input hashes](artifacts/leg_hysing/one_second_strip_pressure_histories.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for c in 1 2; do for n in 8 16; do
  for setting in arithmetic full; do
    set --
    if [ "$setting" = full ]; then set -- --pressure-link-width 1; fi
    python scripts/verify_hysing_pressure_link_history.py reference-ff/src/assets/files/bubble2 --case "$c" --cpd "$n" "$@" --end 1 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/one_second_strip_pressure_histories.json > "/tmp/hysing-$c-$n-$setting.json" || exit 1
  done
done; done
```

## Case 2 pressure links from release to 3 seconds

A 1 × 2 m tank starts from rest with a gas disk of radius 0.25 m centred at (0.5, 0.5) m. Liquid/gas densities are 1000/1 kg/m³ and dynamic viscosities are 10/0.1 Pa·s. Gravity is 0.98 m/s² downward and surface tension is 1.96 N/m. The runs use geometric PLIC transport, material momentum, height-parabola curvature and conservative viscous stress with harmonic vertex viscosity. The arithmetic and full-width pressure links start from identical initial data.

Speed RMS integrates the squared piecewise-linear discrepancy over 0.01–3 s. At 3 s the intersection and union of the reconstructed gas region and each original polygon give the Jaccard index. The skirt covers y < 0.8125 m. The regional reference areas were independently checked by integrating x dy along the original segments below the cut. Whole-domain implied gas areas match the terminal history to within 1e-12 m². Separate runs with shape analysis disabled reproduced every accepted observation exactly.

| Cells/diameter | Pressure link | Reference | Speed RMS (mm/s) | Full Jaccard | Skirt Jaccard | Missed skirt (cm²) | Excess skirt (cm²) |
|---:|---|---|---:|---:|---:|---:|---:|
| 8 | arithmetic | TP2D | 23.437 | 0.7279 | 0.00007 | 22.03 | 235.46 |
| 8 | arithmetic | FreeLIFE | 19.837 | 0.7102 | 0.06836 | 33.52 | 217.09 |
| 8 | arithmetic | MooNMD | 21.239 | 0.7450 | 0.07449 | 4.18 | 217.63 |
| 8 | full width | TP2D | 16.851 | 0.6907 | 0.13133 | 0.00 | 145.87 |
| 8 | full width | FreeLIFE | 13.577 | 0.6623 | 0.13217 | 26.24 | 142.26 |
| 8 | full width | MooNMD | 15.284 | 0.6810 | 0.00607 | 20.88 | 166.77 |
| 16 | arithmetic | TP2D | 5.784 | 0.8937 | 0.20970 | 9.88 | 35.98 |
| 16 | arithmetic | FreeLIFE | 4.922 | 0.8475 | 0.01526 | 50.40 | 46.64 |
| 16 | arithmetic | MooNMD | 4.211 | 0.8894 | 0.00000 | 22.03 | 48.14 |
| 16 | full width | TP2D | 4.716 | 0.9115 | 0.10635 | 16.54 | 29.74 |
| 16 | full width | FreeLIFE | 5.531 | 0.8658 | 0.00000 | 51.91 | 35.25 |
| 16 | full width | MooNMD | 3.387 | 0.9165 | 0.00000 | 22.03 | 35.25 |

At 8 cells per diameter the full-width link improves the velocity RMS against TP2D, while its skirt overlap with MooNMD decreases. The coarse circularity estimate exceeds unity for both links. These diagnostic runs leave terminal shape accuracy open. MooNMD trajectory areas are unavailable. Its terminal polygon provides an independent area at 3 s.

[Accepted histories, file hashes and polygon comparisons](artifacts/leg_hysing/three_second_strip_case2_histories.json) · [Errors and regional areas](artifacts/leg_hysing/three_second_strip_case2_errors.json) · [Original FEATFLOW data](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

Repeat the preceding reproduction loop with case 2, both grids and both pressure settings. Use `--end 3 --terminal-shape` and select `docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/three_second_strip_case2_histories.json` for `--check-against`.

## Three-grid pressure-link comparison in Case 2

Refine the previous two trajectories to 32 cells per initial diameter. Use the same 3 s benchmark, original FEATFLOW time series, geometric overlap measure and horizontal skirt cut as above. Independently running the histories with shape analysis disabled gives identical accepted times and observations. The comparison below includes every pressure link and reference before interpreting refinement trends.

| Cells/diameter | Link | Reference | Integrated rise-speed RMS (mm/s) | Whole contour Jaccard | Skirt Jaccard |
|---:|---|---|---:|---:|---:|
| 8 | arithmetic | TP2D | 23.4373 | 0.727915 | 0.000074 |
| 8 | arithmetic | FreeLIFE | 19.8368 | 0.710193 | 0.068361 |
| 8 | arithmetic | MooNMD | 21.2388 | 0.745001 | 0.074489 |
| 8 | full width | TP2D | 16.8512 | 0.690714 | 0.131327 |
| 8 | full width | FreeLIFE | 13.5774 | 0.662268 | 0.132175 |
| 8 | full width | MooNMD | 15.2844 | 0.680984 | 0.006073 |
| 16 | arithmetic | TP2D | 5.7841 | 0.893710 | 0.209702 |
| 16 | arithmetic | FreeLIFE | 4.9223 | 0.847529 | 0.015265 |
| 16 | arithmetic | MooNMD | 4.2113 | 0.889389 | 0.000000 |
| 16 | full width | TP2D | 4.7155 | 0.911483 | 0.106351 |
| 16 | full width | FreeLIFE | 5.5310 | 0.865803 | 0.000000 |
| 16 | full width | MooNMD | 3.3867 | 0.916527 | 0.000000 |
| 32 | arithmetic | TP2D | 1.9353 | 0.939946 | 0.000000 |
| 32 | arithmetic | FreeLIFE | 5.8568 | 0.897556 | 0.031366 |
| 32 | arithmetic | MooNMD | 3.2276 | 0.942251 | 0.017356 |
| 32 | full width | TP2D | 4.4049 | 0.942334 | 0.011860 |
| 32 | full width | FreeLIFE | 4.4630 | 0.922458 | 0.008827 |
| 32 | full width | MooNMD | 1.9852 | 0.933835 | 0.010572 |

[32-cell raw observations, input digests and overlap areas](artifacts/leg_hysing/three_second_strip_case2_32_histories.json) · [Three-grid errors broken down by reference and region](artifacts/leg_hysing/three_second_strip_case2_grid_study.json)

Use the pinned FEATFLOW checkout above. Reproduce both 32-cell runs with the matching archived pressure setting.

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for mode in base full; do
  set --
  if [ "$mode" = full ]; then set -- --pressure-link-width 1; fi
  python scripts/verify_hysing_pressure_link_history.py reference-ff/src/assets/files/bubble2 --case 2 --cpd 32 "$@" --end 3 --terminal-shape --check-against "$d/three_second_strip_case2_32_histories.json" > /dev/null || exit 1
done
```

## Smooth Case 1 on the same three grids

Use the same 1 × 2 m tank, 0.5 m diameter at rest and both pressure-density choices. Case 1 has liquid/gas densities 1000/100 kg/m³, viscosities 10/1 Pa·s, surface tension 24.5 N/m and gravity 0.98 m/s². Run to 3 s with the full stable time step. The two independent executions at each setting produce identical accepted histories, including group reference hashes. Compare integrated speed RMS on 0.01–3 s and geometric Jaccard of the full 3 s polygon. All three original Case 1 polygons lie entirely above the Case 2 skirt cut (y = 0.8125 m). Report the computed gas area below it directly. A skirt Jaccard score at a zero-area reference is unsuitable for ranking Case 1.

| Cells/diameter | Pressure link | Group | Speed RMS (mm/s) | Full Jaccard | Computed gas below cut (cm²) |
|---:|---|---|---:|---:|---:|
| 8 | arithmetic | TP2D | 4.7593 | 0.919298 | 7.250e+00 |
| 8 | arithmetic | FreeLIFE | 4.7923 | 0.914609 | 7.250e+00 |
| 8 | arithmetic | MooNMD | 4.7529 | 0.919004 | 7.250e+00 |
| 8 | full width | TP2D | 3.2393 | 0.924272 | 6.572e+00 |
| 8 | full width | FreeLIFE | 3.2305 | 0.917349 | 6.572e+00 |
| 8 | full width | MooNMD | 3.2318 | 0.925024 | 6.572e+00 |
| 16 | arithmetic | TP2D | 1.9503 | 0.951735 | 1.038e-11 |
| 16 | arithmetic | FreeLIFE | 1.5869 | 0.944162 | 1.038e-11 |
| 16 | arithmetic | MooNMD | 1.9525 | 0.953762 | 1.038e-11 |
| 16 | full width | TP2D | 1.8383 | 0.951541 | 1.073e-11 |
| 16 | full width | FreeLIFE | 1.4810 | 0.943951 | 1.073e-11 |
| 16 | full width | MooNMD | 1.8392 | 0.953573 | 1.073e-11 |
| 32 | arithmetic | TP2D | 0.8330 | 0.976806 | 1.972e-11 |
| 32 | arithmetic | FreeLIFE | 0.5974 | 0.969142 | 1.972e-11 |
| 32 | arithmetic | MooNMD | 0.8281 | 0.978865 | 1.972e-11 |
| 32 | full width | TP2D | 0.6133 | 0.980584 | 1.977e-11 |
| 32 | full width | FreeLIFE | 0.3990 | 0.973125 | 1.977e-11 |
| 32 | full width | MooNMD | 0.6096 | 0.982372 | 1.977e-11 |

[All six accepted trajectories and terminal shape intersections](artifacts/leg_hysing/case1_three_grid_plic_pressure_histories.json) · [Eighteen group comparisons](artifacts/leg_hysing/case1_three_grid_plic_pressure_errors.json)

Use the three-grid reproduction loop above with `--case 1`, each of 8, 16 and 32 cells per diameter, and `--check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_three_grid_plic_pressure_histories.json`.


## Local half-tank transport and Case 2 terminal outlines

Start the same arithmetic-pressure Case 2 at rest using a left half tank, the local reflected Youngs stencil at both x walls, even sidewall capillarity and the right-plane material mirror. Reflect accepted fields about x = 0.5 m for whole-bubble observations. Land on 3 s and integrate the rise-speed history against each reference over 0.01–3 s. Only the final time is a prescribed landing time in these integrations. For each grid, intersect the reflected PLIC reconstruction with each original reference polygon over the whole tank and below y = 0.8125 m. The full-tank speed column uses the archived arithmetic-pressure baseline above with its original wall configuration. The symmetry constraint suppresses antisymmetric motion.

| Cells/diameter | Reference | Accepted steps | Half-tank speed RMS (mm/s) | Full-tank speed RMS (mm/s) | Whole outline Jaccard | Skirt Jaccard |
|---:|---|---:|---:|---:|---:|---:|
| 8 | TP2D | 751 | 23.4075 | 23.4373 | 0.7275709 | 7.282008e-05 |
| 8 | FreeLIFE | 751 | 19.8190 | 19.8368 | 0.7098677 | 0.06837569 |
| 8 | MooNMD | 751 | 21.2110 | 21.2388 | 0.7445694 | 0.07460862 |
| 16 | TP2D | 2962 | 5.7899 | 5.7841 | 0.8932698 | 0.2101325 |
| 16 | FreeLIFE | 2962 | 4.9197 | 4.9223 | 0.8472673 | 0.0147902 |
| 16 | MooNMD | 2962 | 4.2175 | 4.2113 | 0.8887928 | 3.59179e-16 |
| 32 | TP2D | 11791 | 1.9356 | 1.9353 | 0.9399377 | 1.50262e-15 |
| 32 | FreeLIFE | 11791 | 5.8574 | 5.8568 | 0.8975648 | 0.03171198 |
| 32 | MooNMD | 11791 | 3.2283 | 3.2276 | 0.9423376 | 0.01979901 |

For Case 2 below the cut, let S denote simulated area, R reference area and C their intersection. The symmetric difference decomposes exactly into an area mismatch |S−R| and a placement term 2(min(S,R)−C). Simulated skirt area inferred separately from all three original polygons agrees within 1e-12 m² on each mesh. At 32 cells per diameter the TP2D area and placement terms are 10.5932 and 22.9186 cm².

[All accepted observations, hashes and exact polygon overlaps](artifacts/leg_hysing/half_tank_three_grid_case2.json) · [Nine reference and mesh comparisons](artifacts/leg_hysing/half_tank_three_grid_case2_comparison.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for n in 8 16 32; do
  python scripts/verify_hysing_pressure_link_history.py reference-ff/src/assets/files/bubble2 --case 2 --cpd "$n" --mirrored-half --end 3 --terminal-shape --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/half_tank_three_grid_case2.json > /dev/null || exit 1
done
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/compare_hysing_half_skirts.py "$d/half_tank_three_grid_case2.json" "$d/three_second_strip_case2_grid_study.json" --check-against "$d/half_tank_three_grid_case2_comparison.json"
```
