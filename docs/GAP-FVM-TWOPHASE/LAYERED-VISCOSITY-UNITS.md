# Two-layer Couette viscosity under unit changes

Two Newtonian layers occupy fractions α and 1−α of a unit gap between plates. For steady planar shear without a pressure gradient, both layers carry the same traction. Integrating their velocity gradients gives ΔU = τ H [α/μₗ + (1−α)/μg]. For unit slip and gap, the traction equals the effective viscosity. Compute this independent reference in 80-digit decimal arithmetic. The two pure phases, α = 1/8, 1/2 and 7/8, and both orderings of viscosities 10 and 0.125 Pa·s give 100 observations over ten precision/unit combinations. The native material routine receives each viscosity divided by a common power-of-two unit, then its output is converted back to Pa·s.

| Precision | Unit exponents | Old combinations with a nonfinite result | Largest finite old relative error | Largest corrected relative error |
|---|---|---:|---:|---:|
| torch.float32 | -95, -60, 0, 60, 95 | 2 / 10 | 1 | 5.4389e-08 |
| torch.float64 | -600, -110, 0, 110, 600 | 2 / 10 | 1 | 2.2204e-16 |

At small viscosity values the old fixed denominator floor could dominate the mixture. At extreme common scales the product could underflow or overflow even when both input viscosities and the harmonic mean remained representable. The production routine uses an unmodified positive denominator within the normal product range and scales by the less viscous phase outside it.

## Coupled Hysing check

Keep length and velocity in SI; set the density base to 2¹¹⁰ kg/m³. Run the two standard Hysing cases with exact disk, material PLIC transport, harmonic vertex viscosity, conservative stress and height-parabola curvature to 0.02 s. This also scales the numerical viscosity. Compare every step and interpolate each published independent reference at the terminal time.

| Case | Cells/diameter | Old maximum velocity difference (m/s) | New maximum velocity difference (m/s) | New SI terminal speed − TP2D (mm/s) |
|---:|---:|---:|---:|---:|
| 1 | 8 | 4.4646e-06 | 0 | -0.47706 |
| 1 | 16 | 0.0014918 | 0 | -0.072932 |
| 2 | 8 | 0.0051184 | 0 | -0.43551 |
| 2 | 16 | 0.012481 | 0 | -0.12146 |

[Analytical sweep](artifacts/leg_hysing/layered_viscosity_after.json) · [Old sweep](artifacts/leg_hysing/layered_viscosity_before.json) · [Hysing pairs](artifacts/leg_hysing/density_base_2p110_unit_pairs.json) · [Pre-change pairs](artifacts/leg_hysing/density_base_2p110_prior_pairs.json) · [Three independent references](artifacts/leg_hysing/density_base_2p110_references.json).

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_layered_viscosity_units.py --check-against "$d/layered_viscosity_after.json"
python scripts/verify_hysing_units.py --unit-scales 1 1 1298074214633706907132624082305024 --duration .02 --vof-scheme plic --exact-disc --material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex --continue-on-step-mismatch --audit-fields --check-against "$d/density_base_2p110_unit_pairs.json" >/tmp/viscosity-pairs.json
python scripts/compare_hysing_shape_units.py /tmp/viscosity-pairs.json reference-ff/src/assets/files/bubble2 --include-failed --check-against "$d/density_base_2p110_references.json"
```

Use the [pinned reference checkout](HYSING-OBSERVABLE-UNITS.md) for the last command.
