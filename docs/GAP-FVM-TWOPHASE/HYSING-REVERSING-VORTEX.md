# Return of a disk under Hysing phase transport

The Hysing transported-moment and Youngs-reconstructed-moment updates are
applied to a prescribed single vortex on a 1 m square. A directionally
split Youngs PLIC transport with alternating sweep order, bounded fluxes
and split compression provides a third comparison. Gravity, pressure,
surface tension and momentum feedback are absent from this transport test.

The initial disk has centre (0.5, 0.75) m and radius 0.15 m. The
cell fractions and centred first moments are initialized by integrating the
circle in each cell. The speed scale is 1 m/s. In normalized coordinates,

    u = −sin²(πx) sin(2πy) cos(πt/T)
    v =  sin(2πx) sin²(πy) cos(πt/T)

T = 8 s. The time integral of the modulation vanishes at T, and particles
retraverse the same streamlines. The exact terminal fractions thus equal
the original circle fractions cell by cell. Face velocities use differences
of a common vertex stream function and the exact mean time modulation over
each step. The 16² and 32² meshes take 512 and 1024 steps respectively.

The shape error is the integral of the absolute difference between final
and initial cell fractions. Dividing it by the initial disk area gives the
relative return error. Equal amounts of misplaced gas contribute on both
sides, allowing relative shape errors above 100%. The drift column uses
the absolute value of the domain integral before taking the time maximum.
Intermediate distances to the initial disk are recorded as deformation
observations. The independent return-shape reference applies at 8 s.

| Cells per side | Gas transport | Return error (m²) | Return error / disk area | Peak area drift (m²) |
|---:|---|---:|---:|---:|
| 16 | Carried moments | 0.1154838 | 163.376% | 1.648e-17 |
| 16 | Reconstructed moments | 0.1074663 | 152.034% | 5.551e-17 |
| 16 | Directionally split PLIC | 0.1032395 | 146.054% | 2.288e-15 |
| 32 | Carried moments | 0.0639451 | 90.464% | 1.431e-17 |
| 32 | Reconstructed moments | 0.0621424 | 87.914% | 8.240e-17 |
| 32 | Directionally split PLIC | 0.0691945 | 97.890% | 3.013e-15 |

All six runs pass the 10⁻¹² m² area-drift check. The substantial return
errors quantify an unresolved shape-transport gap on these two grids.
They are reported separately from conservation and from the coupled
Hysing terminal contours.

From the repository root run

```sh
PYTHONPATH=src:scripts OMP_NUM_THREADS=1 python scripts/verify_hysing_reversing_vortex.py --cells 16 32
PYTHONPATH=.:src:scripts python -m pytest -q tests/test_hysing_reversing_vortex.py
```

[Inputs and all observations](artifacts/leg_hysing/reversing_vortex.json) ·
[Prescribed vortex and face sampling](../../src/tensorfvm/vof_verification/cases.py) ·
[Coupled Hysing measurements](HYSING-CONSERVATIVE-MOMENT-REPAIR.md)
