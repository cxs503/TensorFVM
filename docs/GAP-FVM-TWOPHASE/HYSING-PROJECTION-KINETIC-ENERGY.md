# Kinetic energy before and after a sealed pressure projection

Freeze the exact initial disk of Hysing Cases 1 and 2 on the full square-cell MAC tank. In the face ordering (interior horizontal, interior vertical), assemble the signed incidence matrix D independently with SciPy. For pressure-face mass matrix H, project using P = I − H⁻¹ Dᵀ (D H⁻¹ Dᵀ)⁻¹ D, removing one redundant conservation equation. The common cell area cancels from energy ratios. Given the dual-volume mass B from adjacent cell densities, the largest possible ratio of output to input kinetic energy equals the square of the largest singular value of B¹ᐟ² P B⁻¹ᐟ². Independently apply TensorFVM's PCG and velocity correction to the maximizing input velocity. The projection has maximum ratio one when measured in H.

A four-cell square admits one independent circulation. For its four positive bulk masses (1,2,3,4) and pressure masses (4,1,5,2), the exact energy ratio is (ΣB)(ΣH²/B)/(ΣH)² = 775/432. The separate arbitrary-field maximum for the Hysing disk tests one frozen operator. The gravity column measures the particular input with uniform downward interior face velocity and zero wall-normal velocities.

| Case | Cells/diameter | Pressure mass | Largest bulk-energy ratio | Native solver witness ratio | Downward input ratio |
|---:|---:|---|---:|---:|---:|
| 1 | 8 | arithmetic | 1.000000 | 1.000000 | 0.050969 |
| 1 | 8 | series | 1.141381 | 1.141381 | 0.052538 |
| 1 | 8 | parallel | 1.119806 | 1.119806 | 0.054016 |
| 1 | 16 | arithmetic | 1.000000 | 1.000000 | 0.052604 |
| 1 | 16 | series | 1.192698 | 1.192698 | 0.053141 |
| 1 | 16 | parallel | 1.150014 | 1.150014 | 0.053734 |
| 1 | 32 | arithmetic | 1.000000 | 1.000000 | 0.053141 |
| 1 | 32 | series | 1.213522 | 1.213522 | 0.053368 |
| 1 | 32 | parallel | 1.149788 | 1.149788 | 0.053665 |
| 2 | 8 | arithmetic | 1.000000 | 1.000000 | 0.070670 |
| 2 | 8 | series | 8.060490 | 8.060490 | 0.074486 |
| 2 | 8 | parallel | 21.068070 | 21.068070 | 0.099064 |
| 2 | 16 | arithmetic | 1.000000 | 1.000000 | 0.071483 |
| 2 | 16 | series | 2.434124 | 2.434124 | 0.072604 |
| 2 | 16 | parallel | 24.387015 | 24.387015 | 0.081691 |
| 2 | 32 | arithmetic | 1.000000 | 1.000000 | 0.071357 |
| 2 | 32 | series | 10.464855 | 10.464855 | 0.071752 |
| 2 | 32 | parallel | 23.511298 | 23.511298 | 0.082662 |

## Actual predictor velocities

Advance Case 2 independently in SI with geometric material momentum, harmonic vertex viscosity, conservative stress and height-parabola curvature. At each projection through 0.5 s keep phase and face masses fixed and measure the energy of the actual predictor and corrected velocities. Count a growth step when the ratio exceeds 1 + 10⁻⁹. Sum signed projection work over the accepted steps in joules per metre of out-of-plane thickness. Surface tension, transport and gravity act before this measurement.

| Cells/diameter | Pressure mass | Steps | Bulk growth steps | Largest observed bulk ratio | Largest observed H ratio | Net bulk projection work (J/m) |
|---:|---|---:|---:|---:|---:|---:|
| 8 | arithmetic | 121 | 0 | 0.99999998 | 0.99999998 | -0.0181314 |
| 8 | series | 120 | 11 | 1.00023068 | 0.99999997 | -0.29679 |
| 8 | parallel | 123 | 49 | 1.00582036 | 0.99999989 | -0.375944 |
| 16 | arithmetic | 486 | 0 | 1.00000000 | 1.00000000 | -0.00112304 |
| 16 | series | 485 | 0 | 0.99999766 | 1.00000000 | -0.0995747 |
| 16 | parallel | 487 | 98 | 1.00063374 | 1.00000000 | -0.135089 |

The projected energy depends on the mass convention. A large attainable gain identifies an input direction to investigate and need not occur during bubble rise. Compare the measured work to the independently archived velocity and skirt errors.

[Flow references and unit gates](HYSING-PARALLEL-PRESSURE-EVOLUTION.md) · [Frozen operator and rational reference](artifacts/leg_hysing/projection_energy_norms.json)

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_projection_energy.py --check-against "$d/projection_energy_norms.json"
for n in 8 16; do for rule in arithmetic series parallel; do
  python scripts/verify_hysing_projection_work.py --cpd "$n" --rule "$rule" --check-against "$d/projection_work_${n}_${rule}.json" || exit 1
done; done
```

[Energy bound, exact layer mobility and the three-second bubble](HYSING-PRESSURE-LINK-ENERGY-BOUND.md)
