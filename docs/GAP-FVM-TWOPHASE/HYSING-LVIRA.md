# Iterative least-squares PLIC reconstruction

The optional `lvira` reconstruction starts from the existing ELVIRA normal. It varies the normal angle to reduce the squared volume-fraction residual on a 3 × 3 stencil. Every candidate line reproduces the centre cell fraction using the analytical plane constant. Four damped Gauss–Newton iterations use centred angle differences; a step of up to 0.4 radians, a half-step and the current normal compete on the same objective. This is a local implementation of the least-squares volume-of-fluid reconstruction described by Pilliod and Puckett. [Method reference](https://doi.org/10.1016/j.jcp.2003.12.023)

## Independent circular geometry

An analytically integrated disk supplies the cell averages. In each mixed cell, a separate Gauss–Legendre integration compares the true circle chord with the line half-plane at 384 x positions. The table gives the area of their symmetric difference divided by disk area. Both disks have centre (0.487, 0.513) m. The smaller radius corresponds to one TP2D satellite. The archive includes a 96-point quadrature comparison and the stencil residual for every reconstruction. A lower stencil residual can coexist with a larger error against the disk itself. [Numerical controls and histories](artifacts/leg_hysing/lvira_geometry_transport.json)

| Cells per metre | Radius (m) | Youngs | ELVIRA | LVIRA |
|---:|---:|---:|---:|---:|
| 32 | 0.250000 | 0.140% | 0.134% | 0.144% |
| 32 | 0.018233 | 18.333% | 29.871% | 26.119% |
| 64 | 0.250000 | 0.052% | 0.031% | 0.035% |
| 64 | 0.018233 | 4.002% | 4.560% | 5.610% |
| 128 | 0.250000 | 0.024% | 0.008% | 0.009% |
| 128 | 0.018233 | 1.405% | 1.907% | 1.998% |

## Transport of digitized fragments

Translate each reference gas distribution 0.125 m in x and y and then reverse the velocity. Exact translation returns the original cell averages. Use the same split PLIC sweeps at Courant number 0.25 for every reconstruction. The table reports the returned gas-fraction L1 error below y = 0.8125 m divided by the reference skirt area.

| Cells per bubble diameter | Reference | Youngs | ELVIRA | LVIRA |
|---:|---|---:|---:|---:|
| 16 | TP2D | 41.24% | 32.95% | 25.14% |
| 16 | FreeLIFE | 75.94% | 81.54% | 82.36% |
| 16 | MooNMD | 101.05% | 113.81% | 110.89% |
| 32 | TP2D | 28.03% | 25.46% | 24.21% |
| 32 | FreeLIFE | 74.81% | 73.80% | 70.63% |
| 32 | MooNMD | 101.94% | 116.65% | 106.72% |
| 64 | TP2D | 21.40% | 22.37% | 19.70% |
| 64 | FreeLIFE | 38.75% | 44.23% | 43.42% |
| 64 | MooNMD | 74.34% | 73.21% | 73.00% |

## Coupled terminal shape

Starting from the same Youngs donor solution at 2.5 s, replace only the phase reconstruction for the final 0.5 s. The columns give skirt Jaccard at 3 s against three independent contours. The separate dimensional and nondimensional runs through 0.1 s pass the existing unit checks for both Hysing cases at 8 and 16 cells per diameter. [Earlier ELVIRA controls](HYSING-TRANSPORT-REFINEMENT.md)

| Cells per diameter | Late reconstruction | Detached contours | TP2D | FreeLIFE | MooNMD |
|---:|---|---:|---:|---:|---:|
| 16 | ELVIRA | 4 | 0.00000 | 0.01937 | 0.09141 |
| 16 | LVIRA | 6 | 0.00000 | 0.04833 | 0.07997 |
| 32 | ELVIRA | 2 | 0.00018 | 0.02999 | 0.14801 |
| 32 | LVIRA | 4 | 0.00000 | 0.02534 | 0.10276 |
| 64 | ELVIRA | 0 | 0.00000 | 0.00000 | 0.00047 |
| 64 | LVIRA | 0 | 0.00000 | 0.00098 | 0.00000 |

## Reconstruction and momentum interaction

The four trajectories share the same Youngs donor history through 2.5 s. The table gives the intersection area divided by the union area below y = 0.8125 m at 3 s. A larger value indicates better overlap with the named reference.

| Cells per diameter | Phase reconstruction | Momentum flux | TP2D | FreeLIFE | MooNMD |
|---:|---|---|---:|---:|---:|
| 16 | Youngs | donor | 0.00000 | 0.00262 | 0.05799 |
| 16 | Youngs | FCT | 0.00000 | 0.03556 | 0.19433 |
| 16 | LVIRA | donor | 0.00000 | 0.04833 | 0.07997 |
| 16 | LVIRA | FCT | 0.00000 | 0.03850 | 0.19897 |
| 32 | Youngs | donor | 0.00000 | 0.01961 | 0.13734 |
| 32 | Youngs | FCT | 0.00000 | 0.02314 | 0.14448 |
| 32 | LVIRA | donor | 0.00000 | 0.02534 | 0.10276 |
| 32 | LVIRA | FCT | 0.00000 | 0.01999 | 0.12136 |

## Reproduce

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_plic_disk_geometry.py --quadrature 384
python scripts/verify_hysing_fragment_translation.py "$LETHE" --cpd 16 32 64 --reconstruction youngs elvira lvira
python scripts/verify_hysing_units.py --duration .1 --vof-scheme plic --mass-momentum --conservative-stress --harmonic-vertex --pressure-preconditioner amg --reconstruction lvira
python scripts/verify_hysing_late_drainage.py "$LETHE" --cpd 16 32 64 --late-reconstruction lvira --pressure-preconditioner amg --geometric-overlap
python scripts/verify_hysing_late_drainage.py "$LETHE" --cpd 16 32 --late-reconstruction lvira --pressure-preconditioner amg --geometric-overlap --flux-corrected-momentum --momentum-start 2.5
python -m pytest -q tests/test_vof_elvira.py tests/test_vof_plic_interface.py
```
