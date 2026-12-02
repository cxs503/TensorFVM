# Gravitational potential at reconstructed PLIC facets

The sealed transient PLIC solver can evaluate the gravitational pressure jump at its own reconstructed interface. On each interior MAC face it adds g(Y−y)Δρ/Δs to the force per unit volume before projection. Here y is the face elevation and Y is the average elevation of the adjacent mixed-cell segment midpoints. A jump between two pure cells lies on their shared face. Initial hydrostatic pressure integrates the same discrete vertical weight. An off-grid horizontal layer remains at rest under both total and reduced pressure. [Known-graph derivation and controls](HYSING-SIDEWALL-POTENTIAL.md)

## Interfacial waves

The 1 m sealed square uses the density contrast and capillary coefficient of Hysing Case 2, an inverted interface and reflected right-angle walls. For mode 8 the inviscid linear solution gives an initial rate of −6.50346 s⁻² and an amplitude ratio of 0.927724 at 0.15 s. Both configurations below use five-column height curvature. The rate uses the change in transported interface height. [Mode definition](HYSING-INTERFACIAL-MODES.md) · [Raw impulses and histories](artifacts/leg_hysing/plic_gravity_controls.json)

| Cells across box | Initial rate, standard / facet (s⁻²) | Final amplitude ratio, standard / facet |
|---:|---:|---:|
| 32 | −9.401 / −6.317 | 0.89715 / 0.92201 |
| 64 | −7.469 / −6.430 | 0.91800 / 0.92796 |
| 128 | −6.729 / −6.453 | 0.92599 / 0.92864 |

The unstable mode 6 has analytical amplitude ratio 1.06047. Facet gravity gives 1.05233, 1.05805 and 1.05952 on the same grids. At matched density ratio 2 and known curvature, the mode 8 release rates are −6.407, −6.320 and −6.312 s⁻². The density-ratio-1000 improvement does not establish convergence across contrasts.

## Circular release and unit conversion

Cell-centred mean gas acceleration is compared with the independently refined finite-box potential solution at release. The entries are signed percentage errors. [Finite-box reference](HYSING-INITIAL-BUOYANCY.md) · [Facet gravity results](artifacts/leg_hysing/plic_gravity_controls.json)

| Cells across initial bubble | Case 1 standard / facet | Case 2 standard / facet |
|---:|---:|---:|
| 8 | −7.91 / −6.25 | −3.73 / −2.37 |
| 16 | −3.27 / −2.68 | −0.878 / −0.642 |
| 32 | −1.43 / −1.16 | −0.180 / −0.120 |
| 64 | −0.658 / −0.581 | −0.0212 / −0.0632 |

Four paired SI and bubble-unit runs at 8 and 16 cells per initial diameter pass the existing conversion tolerances through 0.1 s. Maximum relative gas-area drift is 6.0 × 10⁻¹⁵.

## Case 2 at 3 seconds

Both columns use the sampled initial disk, Youngs reconstruction, mass-consistent momentum, harmonic vertex viscosity, divergence curvature and AMG projection. The skirt scores measure intersection area divided by union area against three published contours. A score of one would indicate perfect overlap. [Facet runs, terminal geometry and drainage budgets](artifacts/leg_hysing/coupled_plic_gravity.json) · [Standard runs](HYSING-HALF-FACE-TRANSPORT.md)

| Cells across bubble | Gravity | Centroid (m) | Rise speed (m/s) | Detached contours | TP2D | FreeLIFE | MooNMD |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | standard | 1.147396 | 0.221566 | 4 | < 1e-12 | 0.00262 | 0.05799 |
| 16 | facet | 1.149332 | 0.221996 | 4 | < 1e-12 | 0.00089 | 0.04422 |

The 16-cell run has four detached contours with either gravity treatment. Facet gravity reduces FreeLIFE and MooNMD skirt overlap on this mesh. The complete rising-bubble results therefore warrant retaining the new force as an opt-in control.

## Reproduce

Run from the repository root using the benchmark Python dependencies. The terminal comparison reads the independent contours from a Lethe checkout.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for ratio in 2 1000; do
  python scripts/verify_hysing_interfacial_mode.py --modes 6 8 --right-angle-sidewalls --matched-density-ratio "$ratio" --plic-gravity-potential
done
python scripts/verify_interfacial_mode_history.py --right-angle-sidewalls --plic-gravity-potential
python scripts/verify_hysing_initial_buoyancy.py --width 2 --plic-gravity-potential
python scripts/verify_hysing_units.py --duration .1 --vof-scheme plic --mass-momentum --conservative-stress --harmonic-vertex --pressure-preconditioner amg --plic-gravity-potential
python scripts/verify_hysing_late_drainage.py "$LETHE_CHECKOUT" --cpd 16 32 --pressure-preconditioner amg --geometric-overlap --plic-gravity-potential
```
