# Hysing half-domain and full-tank comparison

The optional `symmetry_half_domain=True` on `make_hysing_solver` advances the left half of a 1 × 2 m tank. The initial 0.5 m diameter disk is centred at (0.5, 0.5) m on the symmetry boundary. Use the published Case 1 and 2 material sets, exact initial fractions, geometric PLIC, harmonic vertex viscosity, conservative stress, material momentum, arithmetic pressure links and height-parabola curvature. Both runs request the even phase extension for capillary forces at vertical walls. The half tank has the same cell size, half the horizontal cells and a free-slip wall at the centreline. Odd reflection of horizontal face velocity preserves a single central face of zero normal velocity. Liquid fraction, vertical face velocity and pressure have even parity. Reflect the fields before measuring bubble area, covariances, circularity and centroid. The public trajectory comparison automatically reconstructs full-domain observables.

The benchmark advances each mesh independently to 0.5, 1, 2 and 3 s, clipping the final step to each observation. The reflected solution is symmetric by construction and suppresses antisymmetric flow and breakup modes. The full-domain solution can develop them. The runs also differ in discrete stencils adjacent to the centreline. Agreement in rise speed alone does not establish equivalence for breakup. Coarse reconstructed circularity can exceed unity.

| Case | Cells/diameter | Full / half accepted steps | Full / half rise speed (m/s) | Full / half speed minus TP2D (mm/s) | Full max mirror fraction difference |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 154 / 154 | 0.1915668 / 0.1946882 | -2.226 / +0.895 | 3.185e-05 |
| 1 | 16 | 430 / 430 | 0.1960631 / 0.1961397 | +2.270 / +2.347 | 1.829e-08 |
| 2 | 8 | 767 / 758 | 0.2005228 / 0.1774668 | -16.292 / -39.348 | 1.495e-09 |
| 2 | 16 | 2999 / 2972 | 0.2104885 / 0.2070263 | -6.326 / -9.789 | 3.832e-02 |

[Summary and signed speed differences against all three groups](artifacts/leg_hysing/symmetry_domain_summary.json) · [Case 1: 8 cells](artifacts/leg_hysing/symmetry_domain_case1_8.json) · [Case 1: 16 cells](artifacts/leg_hysing/symmetry_domain_case1_16.json) · [Case 2: 8 cells](artifacts/leg_hysing/symmetry_domain_case2_8.json) · [Case 2: 16 cells](artifacts/leg_hysing/symmetry_domain_case2_16.json)

## Paired unit systems on the half tank

Compare native SI and nondimensional runs on the same half tank. The paired unit audit lands only on its requested endpoint; the trajectory table above deliberately lands on intermediate sample times as well. The maximum field errors are over the half domain. Terminal shape and rise observables are for the reflected whole bubble. Compare external SI speeds at the last accepted paired time.

| Requested time (s) | Case | Cells/diameter | Last time (s) | Unit gate | Maximum velocity discrepancy (m/s) |
|---:|---:|---:|---:|---|---:|
| 0.5 | 1 | 8 | 0.5000000 | True | 2.2185e-15 |
| 0.5 | 1 | 16 | 0.5000000 | False | 7.1696e-07 |
| 0.5 | 2 | 8 | 0.5000000 | True | 5.7593e-14 |
| 0.5 | 2 | 16 | 0.5000000 | True | 3.0759e-09 |
| 3 | 1 | 8 | 3.0000000 | False | 5.3352e-04 |
| 3 | 1 | 16 | 3.0000000 | False | 7.1696e-07 |
| 3 | 2 | 8 | 3.0000000 | False | 1.1080e-08 |
| 3 | 2 | 16 | 3.0000000 | False | 2.5920e-08 |

[Half-second unit pairs](artifacts/leg_hysing/symmetry_half_second_units.json) · [Half-second external comparisons](artifacts/leg_hysing/symmetry_half_second_references.json) · [Three-second unit pairs](artifacts/leg_hysing/symmetry_three_second_units.json) · [Three-second external comparisons](artifacts/leg_hysing/symmetry_three_second_references.json) · [Independent time histories](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for c in 1 2; do for n in 8 16; do
  python scripts/verify_hysing_symmetry_domain.py reference-ff/src/assets/files/bubble2 --case "$c" --cpd "$n" --check-against "$d/symmetry_domain_case${c}_${n}.json" > /dev/null || exit 1
done; done
python scripts/verify_hysing_units.py --duration 3 --vof-scheme plic --exact-disc --material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex --right-angle-sidewalls --symmetry-half-domain --audit-fields --check-against "$d/symmetry_three_second_units.json" > /tmp/symmetry-units.json
python scripts/compare_hysing_shape_units.py /tmp/symmetry-units.json reference-ff/src/assets/files/bubble2 --include-failed --check-against "$d/symmetry_three_second_references.json"
```

The unit driver writes the report and returns 1 when a numerical threshold is exceeded. The reference check uses the actual accepted time.


## Isolating the half-tank transport stencils

Keep the mesh, SI materials, adaptive step policy and observation times above. Independently enable reflection for two operations in the half-domain integration. The phase control reconstructs a full scratch tank for each PLIC update and restricts the resulting fractions and face fluxes to the left half. The momentum control evaluates the material momentum update on even fractions and tangential velocity and odd normal velocity and horizontal gas/liquid flux. The combined control applies both. Pressure, capillarity and the remaining updates still use the half tank. The diagnostic doubles the width for each selected operation.

Each entry is the terminal half-minus-full rise speed in mm/s. The interaction equals combined minus phase minus momentum plus native. Each full-domain comparison reproduced the original full-tank observation history.

| Case | Cells/diameter | Native | Phase only | Momentum only | Combined | Interaction |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | +3.12142 | +2.28991 | -0.531751 | -0.000329533 | +1.36293 |
| 1 | 16 | +0.076663 | +0.0172037 | +0.0605541 | -3.41067e-08 | -0.00109494 |
| 2 | 8 | -23.056 | +1.12381 | -21.7308 | +0.0670541 | -2.38201 |
| 2 | 16 | -3.46216 | -0.106506 | -3.53382 | +0.15021 | +0.328372 |

The coarse Case 2 velocity discrepancy is sensitive to how PLIC supplies the phase and face fluxes. To assess physical accuracy, compare each run separately against the TP2D, FreeLIFE and MooNMD velocities at the sampled times. Their individual time ranges and file hashes accompany the histories. Full-tank agreement measures consistency between domain representations. It does not measure skirt accuracy.

[All sixteen histories, independent reference comparisons and file hashes](artifacts/leg_hysing/symmetry_transport_controls.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for c in 1 2; do for n in 8 16; do for mode in native phase momentum combined; do
  python scripts/verify_hysing_transport_symmetry.py reference-ff/src/assets/files/bubble2 --case "$c" --cpd "$n" --control "$mode" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/symmetry_transport_controls.json > /dev/null || exit 1
done; done; done
```


## Local reflected Youngs sidewalls

Set `plic_reflect_x_walls=True` on the Hysing factory or two-phase configuration to reconstruct with even liquid-fraction ghosts at both impermeable x walls. The horizontal Youngs stencil reads the adjacent interior column at the wall. The original periodic stencil and zero wall-normal velocity remain the defaults. An open normal face or an incompatible reconstruction is rejected. The local method advances a single half tank with its original bounds repair and reductions. The scratch-tank phase control above carries the corresponding reductions out on a doubled mesh.

Full-tank and external-reference velocities use the same three-second observation as above. The mirror column compares against the phase-only scratch control. All errors are signed and in mm/s.

| Case | Cells/diameter | Steps | Local speed (m/s) | Local − mirror | Local − full tank | Local − TP2D |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 154 | 0.19385737 | +0.000698252 | +2.29061 | +0.0643696 |
| 1 | 16 | 430 | 0.19608028 | -7.21678e-08 | +0.0172036 | +2.28728 |
| 2 | 8 | 752 | 0.20164663 | -5.57409e-08 | +1.12381 | -15.1684 |
| 2 | 16 | 2964 | 0.21038200 | -4.04643e-08 | -0.106506 | -6.433 |

Paired SI and bubble-unit integrations passed all field thresholds for 4/4 at 0.5 s and 0/4 at 3 s. These audits have their own adaptive step sequence. Field maxima, first crossings, actual accepted times and physical observable errors are archived alongside the trajectories.

[Grid and reference comparisons](artifacts/leg_hysing/local_wall_comparison.json) · [0.5 s unit audit](artifacts/leg_hysing/local_wall_units_0p5.json) · [0.5 s external references](artifacts/leg_hysing/local_wall_refs_0p5.json) · [3 s unit audit](artifacts/leg_hysing/local_wall_units_3.json) · [3 s external references](artifacts/leg_hysing/local_wall_refs_3.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for c in 1 2; do for n in 8 16; do
  python scripts/verify_hysing_symmetry_domain.py reference-ff/src/assets/files/bubble2 --case "$c" --cpd "$n" --reflect-x-walls --check-against "$d/local_wall_case${c}_${n}.json" > /dev/null || exit 1
done; done
python scripts/verify_hysing_units.py --duration 3 --vof-scheme plic --exact-disc --material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex --right-angle-sidewalls --symmetry-half-domain --plic-reflect-x-walls --audit-fields --check-against "$d/local_wall_units_3.json" > /tmp/local-wall-units.json
python scripts/compare_hysing_shape_units.py /tmp/local-wall-units.json reference-ff/src/assets/files/bubble2 --include-failed --check-against "$d/local_wall_refs_3.json"
```


## Local material momentum at the symmetry plane

Use `material_right_symmetry=True` with `symmetry_half_domain=True` and material momentum. In this benchmark the interface reconstruction also uses local reflected sidewalls. Four ghost columns (or the whole half-width on a smaller mesh) supply the material fit, throughflow update and bounded correction on the staggered grid. Horizontal velocity and horizontal flux change sign across the centreline. Vertical velocity, vertical flux and cell fractions reflect with the same sign. For the fitted horizontal phase velocities the global upper and lower bounds are ±max|u|, including both signs of each half-domain velocity. A normal flux across the plane is rejected. The experiment uses non-directional phase fluxes.

Full-tank and external-reference velocities use the same three-second observation as above. The mirror column compares against the combined scratch control. All errors are signed and in mm/s.

| Case | Cells/diameter | Steps | Local speed (m/s) | Local − mirror | Local − full tank | Local − TP2D |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 154 | 0.19156643 | +1.75637e-10 | -0.000329533 | -2.22657 |
| 1 | 16 | 430 | 0.19606307 | -1.61668e-08 | -5.02736e-08 | +2.27007 |
| 2 | 8 | 752 | 0.20058987 | -1.11604e-08 | +0.0670541 | -16.2251 |
| 2 | 16 | 2963 | 0.21063871 | +9.51517e-10 | +0.15021 | -6.17629 |

Paired SI and bubble-unit integrations passed all field thresholds for 4/4 at 0.5 s and 1/4 at 3 s. These audits have their own adaptive step sequence. Field maxima, first crossings, actual accepted times and physical observable errors are archived alongside the trajectories.

The strict unit replay stops when the proposed stable steps differ beyond the relative tolerance of 1e-7. The independent physical trajectory has separate landing times and runs to 3 s. At the 16-cell Case 2 stopping point compare the paired observations against the references at 2.4532855 s.

| Case | Cells/diameter | Last accepted time (s) | Passed | First crossing step | First components |
|---:|---:|---:|---|---:|---|
| 1 | 8 | 3.0000000 | False | 48 | mean_free_p_Pa, p_Pa, u_m_s, v_m_s |
| 1 | 16 | 3.0000000 | False | 219 | u_m_s, v_m_s |
| 2 | 8 | 3.0000000 | True | — | none |
| 2 | 16 | 2.4532855 | False | 1476 | mean_free_p_Pa, p_Pa, u_m_s, v_m_s |

[Grid and reference comparisons](artifacts/leg_hysing/material_symmetry_comparison.json) · [0.5 s unit audit](artifacts/leg_hysing/material_symmetry_units_0p5.json) · [0.5 s external references](artifacts/leg_hysing/material_symmetry_refs_0p5.json) · [3 s unit audit](artifacts/leg_hysing/material_symmetry_units_3.json) · [3 s external references](artifacts/leg_hysing/material_symmetry_refs_3.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for c in 1 2; do for n in 8 16; do
  python scripts/verify_hysing_symmetry_domain.py reference-ff/src/assets/files/bubble2 --case "$c" --cpd "$n" --reflect-x-walls --material-right-symmetry --check-against "$d/material_symmetry_case${c}_${n}.json" > /dev/null || exit 1
done; done
python scripts/verify_hysing_units.py --duration 3 --vof-scheme plic --exact-disc --material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex --right-angle-sidewalls --symmetry-half-domain --plic-reflect-x-walls --material-right-symmetry --audit-fields --check-against "$d/material_symmetry_units_3.json" > /tmp/local-wall-units.json
python scripts/compare_hysing_shape_units.py /tmp/local-wall-units.json reference-ff/src/assets/files/bubble2 --include-failed --check-against "$d/material_symmetry_refs_3.json"
```


## Pressure stopping tolerance and the paired physical clock

For Case 1 use the local phase and material mirrors as above. Integrate SI and bubble units to 3 s with each pressure PCG relative tolerance. Keep the default Jacobi preconditioner and residual floor. The field columns report the maximum absolute discrepancy after converting the scaled solution to SI, over all accepted steps. The last column compares the SI terminal velocity against an independently interpolated TP2D value.

| Cells/diameter | PCG relative tolerance | First field crossing step | Liquid fraction | Velocity (m/s) | Pressure (Pa) | SI speed − TP2D (mm/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1e-8 | 28 | 2.555e-05 | 0.0001412 | 0.138 | +0.74778 |
| 8 | 1e-10 | 48 | 3.742e-06 | 2.21e-05 | 0.02787 | +0.74782 |
| 8 | 1e-12 | 48 | 2.474e-05 | 0.0001421 | 0.1395 | +0.74778 |
| 16 | 1e-8 | 222 | 1.595e-07 | 4.231e-07 | 0.0003367 | +2.253 |
| 16 | 1e-10 | 219 | 4.669e-08 | 2.572e-07 | 0.0001856 | +2.253 |
| 16 | 1e-12 | 131 | 2.112e-07 | 1.098e-06 | 0.003005 | +2.253 |

All six paired runs exceed a field threshold. Tightening the tolerance from 1e-10 to 1e-12 increases the maximum velocity discrepancy on both meshes. The field threshold measures consistency under change of units and the reference speed measures physical trajectory error.

For Case 2 at 16 cells per diameter the strict run records its first step mismatch at 2.453285507 s. The optional continuation preserves that first mismatch and failed status. From that point both solvers use the smaller stable step in physical units, clipped at the observation time. The continuation reaches 3.0 s after 2962 steps and records maximum discrepancies of 1.0372e-07 in liquid fraction, 2.7087e-07 m/s and 0.0014157 Pa. Its external references are evaluated at 3 s. The strict run uses the earlier stopping time for its references.

[Eight paired runs with independent reference values, source hashes and first crossings](artifacts/leg_hysing/symmetry_pressure_clock.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/symmetry_pressure_clock.json
for n in 8 16; do for tol in 1e-8 1e-10 1e-12; do
  python scripts/verify_hysing_pressure_clock.py reference-ff/src/assets/files/bubble2 --case 1 --cpd "$n" --pressure-rtol "$tol" --check-against "$d" > /dev/null || exit 1
done; done
python scripts/verify_hysing_pressure_clock.py reference-ff/src/assets/files/bubble2 --case 2 --cpd 16 --continue-on-step-mismatch --check-against "$d"
```


## Using a common phase velocity in selected transport components

Keep the Case 1 setup and both local mirror operations. In selected MAC components, use the pre-transport mixture velocity for both phases when computing transported momentum. Compare the native fit and replacements in horizontal, vertical and both components. This is a diagnostic change to the transport model. Compare paired unit systems over three seconds and evaluate the terminal SI speed against each independent group.

| Cells/diameter | Common velocity components | All unit gates passed | Peak field velocity discrepancy (m/s) | Terminal speed − TP2D (mm/s) |
|---:|---|---|---:|---:|
| 8 | none | False | 2.21e-05 | +0.74782 |
| 8 | u | False | 0.00082837 | -4.9251 |
| 8 | v | True | 3.4784e-09 | -0.77048 |
| 8 | uv | True | 1.1709e-09 | -0.75695 |
| 16 | none | False | 2.5717e-07 | +2.253 |
| 16 | u | True | 3.2878e-09 | +1.8196 |
| 16 | v | True | 1.2439e-08 | +3.2326 |
| 16 | uv | True | 4.2524e-08 | +2.702 |

In the independent 16-cell periodic opposed-shear contact, the two prescribed phase velocities are +0.75 and −0.25 m/s at a density ratio of 1000. The geometric reference transports the initial band through the known shear. Across both shear axes and velocity components, the maximum periodic velocity error is 3.636e-15 m/s with the local fit and 0.82809 m/s with the common velocity. An improved paired-unit score can coincide with a substantial error for this exact material contact.

[All Hysing and manufactured contact records](artifacts/leg_hysing/symmetry_slip_components.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/symmetry_slip_components.json
for n in 8 16; do for m in none u v uv; do
  python scripts/verify_hysing_slip_components.py reference-ff/src/assets/files/bubble2 --cpd "$n" --components "$m" --check-against "$d" >/dev/null || exit 1
done; done
python scripts/verify_hysing_slip_components.py reference-ff/src/assets/files/bubble2 --contact --check-against "$d"
```
