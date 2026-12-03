# Separating phase slip from an affine background velocity

Test the local material velocity reconstruction used by PLIC momentum transport on a 23 × 21 staggered-face patch with Cartesian coordinates from −1 to 1. Prescribe liquid velocity `b = 0.15 + 0.28 x − 0.19 y` m/s and gas velocity `b + s`, for s = 0 or 0.12 m/s. The measured mixture velocity is exactly `b + s f`, where f denotes the gas **mass** fraction. Use a smooth fraction field and a band with piecewise-constant fractions. Change the velocity unit from 1 to 0.7 m/s and the fit floor from 0 to 0.03.

The independent check fits the eight differences of mixture velocity to the three columns (horizontal offset, vertical offset, mass-fraction difference) by least squares. Where these columns have rank three, the third coefficient recovers the prescribed slip. Score the larger of the two absolute phase velocity errors on each interior face where both target velocities fall within the solver's velocity envelope and the reference fit has full rank. Record the excluded counts and the mass-weighted mixture closure separately.

| Pattern | Prescribed slip (m/s) | Fit floor | Identifiable faces | RMS phase error (m/s) | Maximum phase error (m/s) | Maximum independent slip error (m/s) |
|---|---:|---:|---:|---:|---:|---:|
| smooth | 0.0 | 0.0 | 399 | 0.213194 | 0.584727 | 1.286e-14 |
| smooth | 0.0 | 0.03 | 399 | 0.190264 | 0.510303 | 1.286e-14 |
| smooth | 0.12 | 0.0 | 387 | 0.210735 | 0.486106 | 1.867e-14 |
| smooth | 0.12 | 0.03 | 387 | 0.192836 | 0.460651 | 1.867e-14 |
| piecewise | 0.0 | 0.0 | 309 | 0.0607046 | 0.0763636 | 7.195e-16 |
| piecewise | 0.0 | 0.03 | 309 | 0.0591807 | 0.0744234 | 7.195e-16 |
| piecewise | 0.12 | 0.0 | 308 | 0.0606929 | 0.0763636 | 8.743e-16 |
| piecewise | 0.12 | 0.03 | 308 | 0.0600758 | 0.0768607 | 8.743e-16 |

With zero prescribed slip and a smooth mass fraction, the default reconstruction reports 0.21319 m/s RMS phase velocity error across 399 identifiable faces. A fit against mass fraction alone attributes some of the common spatial velocity gradient to slip. Mixture momentum still closes within 1.11e-16 m/s on every tested patch. The independent three-column fit measures identifiability on these manufactured fields; its accuracy in a coupled flow requires separate tests.

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_material_background_patch.py --check-against "$d/material_affine_background_patch.json"
```

[16 patch measurements](artifacts/leg_hysing/material_affine_background_patch.json) · [Moving-contact and Hysing conditioning studies](HYSING-MATERIAL-FIT-CONDITIONING.md)
