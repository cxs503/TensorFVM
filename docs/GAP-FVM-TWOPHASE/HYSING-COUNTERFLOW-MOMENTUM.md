# Momentum carried by opposing phase fluxes

With the optional `TwoPhaseConfig.directional_plic_momentum`, the half-face PLIC sweeps retain the positive gas and liquid volume separately. The predictor weights each by its density, then averages these forward masses onto its staggered dual faces. Subtracting the forward mass from the signed total gives the backward mass. Each direction takes its donor velocity from the corresponding side. The signed mass divergence in the velocity update still uses the same net mass as the fraction update. This option requires half-face phase transport and the PLIC mass momentum scheme.

## Analytical momentum pulse

Two parallel streams travel at +1 and −1 m/s, carrying an initially square tangential velocity pulse of 1 m/s. Each stream occupies half the width of the observed dual cell. For pulse samples q and Courant number C = 0.25, exact translation of the two streams gives

    q_new[j] = q[j] + C (ρ₊ (q[j−1]−q[j]) + ρ₋ (q[j+1]−q[j])) / (ρ₊+ρ₋).

The first configuration puts opposing streams inside each face in uniform material. The second places a forward pure-liquid column and a backward pure-gas column on the two sides of a dual cell. The comparison measures the transported tangential velocity after one split momentum update. At equal densities net mass transfer cancels and the net-donor method misses 0.125 m/s at the pulse edge. With liquid-to-gas density ratios of 10 and 1000 the adjacent-column net-donor errors are 0.0227273 and 0.00024975 m/s. Directional donors reproduce the pulse to within 1e-14 m/s, preserve total pulse momentum to relative error below 1e-14, and retain the [0,1] m/s bounds. Each test is exercised in both coordinate directions. [Analytical pulse data](artifacts/leg_hysing/directional_counterflow.json)

## Coupled Hysing Case 2

Both variants use linearly reconstructed half-face velocities, a sampled disk, Youngs PLIC, AMG, harmonic vertex viscosity and full viscous stress. Only the momentum donors change. The three skirt columns give geometric Jaccard at 3 s.

| Cells per diameter | Donors | Centroid height (m) | Rise speed (m/s) | Detached contours | TP2D | FreeLIFE | MooNMD |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | Net | 1.147327 | 0.220119 | 2 | 0.00013 | 0.01381 | 0.10109 |
| 16 | Directional | 1.147213 | 0.219383 | 2 | 0.00009 | 0.02121 | 0.15667 |
| 32 | Net | 1.145863 | 0.220924 | 0 | < 1e-12 | 0.02784 | 0.02711 |
| 32 | Directional | 1.145894 | 0.220873 | 2 | < 1e-12 | 0.03449 | 0.00750 |
| 64 | Net | 1.142101 | 0.218905 | 0 | < 1e-12 | 0.00001 | 0.00004 |
| 64 | Directional | 1.142101 | 0.218902 | 0 | < 1e-12 | < 1e-12 | 0.00010 |

The 32-cell directional run gives two detached contours at y = 0.60170 m, each enclosing 0.00002215 m². Their areas are 2.64–2.66% of the matched-grid TP2D satellite areas. Their horizontal centroids are approximately 0.038 m closer to the centreline, and their geometric intersection with the TP2D skirt is negligible. The largest absolute donor-band budget residual in the 16- and 32-cell directional runs is below 1.4e-17 m². The four SI versus bubble-unit controls for both benchmark cases through 0.1 s pass with maximum relative gas-area drift 5.56e-15. [Directional shape, flux and trajectory data](artifacts/leg_hysing/coupled_directional_momentum.json) · [Matched net controls](artifacts/leg_hysing/coupled_linear_half_faces.json) · [Units](artifacts/leg_hysing/directional_momentum_units.json)

## Reproduce

Set LETHE to a checkout containing revision `156cc051038a296fb16897f1a942c54d6b3b44ba`.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_plic_counterflow_momentum.py
python scripts/verify_hysing_late_drainage.py "$LETHE" --cpd 16 32 64 --half-face-velocities --directional-momentum --pressure-preconditioner amg --geometric-overlap
python scripts/verify_hysing_units.py --duration .1 --vof-scheme plic --mass-momentum --conservative-stress --harmonic-vertex --pressure-preconditioner amg --half-face-velocities --directional-momentum
```
