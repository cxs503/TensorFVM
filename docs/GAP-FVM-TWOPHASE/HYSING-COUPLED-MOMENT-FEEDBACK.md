# Coupled phase-moment transport at the end of Case 2

Start all three branches at the same 2.95 s solver checkpoint, initialized with the standard Case 2 material properties, component-facet curvature from 1.5 s and a PLIC/FCT history. Each branch advances its own velocity, viscosity, surface force, pressure and phase until 3 s. At every step all three take the smallest of their stable time steps. Compare with the original TP2D, FreeLIFE and MooNMD contours. The independent reference includes trajectory errors accumulated before the common checkpoint. [SI reference and checksums, absolute errors and conservation measurements](artifacts/leg_hysing/coupled_moment_feedback.json)

The baseline uses the original split PLIC and flux-corrected momentum transport. The donor control keeps split PLIC and uses unsplit first-order donor momentum. The third branch uses the same donor momentum scheme and transports phase area and both first moments, with the conservative repair. The two donor branches pass their actual limited gas transfers to the momentum update. Each face's liquid transfer is the total volume transfer minus its gas transfer. Adjacent mass transfers are averaged onto the staggered velocity control volumes. The velocity increment sums incoming mass multiplied by the donor velocity difference and divides by the updated dual-cell density. A cell-by-cell regression checks the result against an independent conservative momentum balance. The solver then applies viscous, pressure, gravity and surface forces with the updated material fields.

| Cells per diameter | Steps | Reference | Baseline area L1 (cm²) | Donor control (cm²) | Moments (cm²) | Baseline moment L1 (m³) | Donor control (m³) | Moments (m³) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | 3 | TP2D | 231.76 | 231.70 | 233.33 | 0.0002231 | 0.000223 | 0.0002242 |
| 16 | 3 | FreeLIFE | 257.86 | 257.71 | 260.77 | 0.0002954 | 0.0002954 | 0.0002882 |
| 16 | 3 | MooNMD | 183.88 | 184.04 | 188.50 | 0.000209 | 0.0002089 | 0.0002107 |

At 16 cells per diameter the coupled moment branch increases the terminal area error against all three reference contours relative to the matched donor control. Only FreeLIFE has a lower moment error on this mesh. The measured projected velocities differ between the three branches. The diagnostic remains experimental.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2.95
```
