# Sealed pressure operator assembled from face jumps

Set pressure_face_flux_matvec=True in TwoPhaseConfig for a sealed two-phase tank. The matrix-vector product first evaluates the pressure difference across each open interior face, multiplies by its existing conductance and adds equal and opposite contributions to the two cells. The solver adds its usual rank-one pressure gauge after this flux calculation. The preconditioner and correction use the existing face mobilities.

## Exact stencil reference

Use a 9 × 6 rectangular grid with closed boundaries. In each cell sum the four signed conductance-weighted differences using rational arithmetic on the actual binary64 input values and round once at the end. Add a spatially uniform offset to the manufactured pressure before each matrix product. The table measures the largest absolute error in the ungauged cell balance. The rational reference has the same balance for all three common offsets.

| Density ratio | Common pressure | Expanded stencil | Face jumps |
|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 |
| 1 | 16777216 | 0 | 0 |
| 1 | 281474976710656 | 0.125 | 0 |
| 10 | 0 | 4.4409e-16 | 2.2204e-16 |
| 10 | 16777216 | 2.9775e-09 | 2.2204e-16 |
| 10 | 281474976710656 | 0.10231 | 2.2204e-16 |
| 1000 | 0 | 6.9389e-18 | 3.4694e-18 |
| 1000 | 16777216 | 8.2218e-11 | 3.4694e-18 |
| 1000 | 281474976710656 | 0.0013212 | 3.4694e-18 |

## Evolving bubble

Use the [full-tank Case 2 density-neighbour control](HYSING-DENSITY-NEIGHBORS.md) with 8 cells per diameter through 0.5 s. Repeat the four computations with the face-jump product and compare each field to a separately advanced SI trajectory using the same pressure algorithm. Columns contain maximum absolute differences over all accepted steps.

| Density unit (kg/m³) | Original phase error | Face-jump phase error | Original velocity error (m/s) | Face-jump velocity error (m/s) |
|---:|---:|---:|---:|---:|
| 1023.9999999999999 | 7.2253e-06 | 0.0028767 | 8.0801e-05 | 0.035897 |
| 1024.0 | 0 | 0 | 0 | 0 |
| 1024.0000000000002 | 0.0028756 | 0.0028772 | 0.035903 | 0.035884 |
| 1000.0 | 6.3317e-06 | 0.0028771 | 7.0829e-05 | 0.035884 |

The 1000 kg/m³ conversion gives a larger evolving error with the face-jump product. The optional formulation is verified for the discrete pressure balance. The full-tank density-unit gate remains open.

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_sealed_pressure_flux_sum.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/sealed_pressure_flux_sum.json
python scripts/verify_hysing_density_neighbors.py --pressure-face-flux-matvec --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_face_flux_density_neighbors.json
```
