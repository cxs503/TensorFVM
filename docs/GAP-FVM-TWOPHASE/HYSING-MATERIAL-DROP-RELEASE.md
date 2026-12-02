# Initial capillary response of a slightly elliptical inviscid drop

The gas drop has radius R = 0.125 m, surface tension σ = 1 N/m and density 1 kg/m³ in both phases. The semi-axes are R exp(ε) and R exp(−ε). The drop is initially at rest in a closed square. For the unbounded linear mode-two perturbation ω² = 6σ/[(ρᵢ+ρₒ)R³]. With Q = (Ixx−Iyy)/(Ixx+Iyy) the independently predicted initial acceleration is −ω²Q(0). The finite box and nonzero deformation change the physical problem, so both are varied. [Reference derivation and prior complete-period observations](CAPILLARY-DROP-OSCILLATION.md)

After the first inviscid projection, divide the MAC velocity by the step duration. Integrate this acceleration over the original analytic ellipse to differentiate Q by material boundary motion. The boundary weight is x²−y²−Q(x²+y²), measured from the drop centre, and the outward normal line element is (b cos θ, a sin θ) dθ. Repeat at 4,096 and 8,192 integration points and archive the difference. A manufactured area-preserving linear strain recovers the exact Q acceleration independently of the capillary solver. [Measurements, shape samples and reference errors](artifacts/leg_hysing/material_drop_release.json)

## Cut-face pressure jump

The optional `csf_balance="sharp_facet"` applies a capillary pressure jump between neighbouring cell centres on opposite sides of the half-fraction interface. It interpolates fitted curvature to the linear half-fraction crossing and splits a jump when a centre lies exactly on the interface. A prescribed-curvature control locates each centre-to-centre crossing of the analytic ellipse exactly. A separate diffuse control uses analytic curvature at the nearest ellipse point to each face centre.

The table reports signed acceleration error divided by the magnitude of the analytical reference. Positive values mean weaker restoring acceleration. All entries are percentages. The aligned and compact controls use 5 × 5 and 3 × 3 curvature fits, respectively.

| Cells per diameter | Box (diameters) | ε | Analytic diffuse | Analytic sharp | Aligned | Compact | Matched work | Sharp aligned | Height/facet | Direct stress |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4 | 0.02 | +20.86 | +17.92 | +39.85 | +27.96 | +50.80 | +37.58 | +16.52 | -568.58 |
| 8 | 4 | 0.04 | +20.99 | +17.88 | +39.93 | +27.54 | +22.53 | +38.02 | +22.05 | -231.83 |
| 8 | 6 | 0.02 | +20.67 | +17.74 | +39.70 | +27.79 | +50.70 | +37.43 | +16.32 | -568.67 |
| 8 | 6 | 0.04 | +20.81 | +17.70 | +39.79 | +27.37 | +22.32 | +37.88 | +21.86 | -232.04 |
| 16 | 4 | 0.02 | +10.89 | +8.15 | +16.76 | +12.71 | +12.12 | +14.82 | +10.76 | -493.01 |
| 16 | 4 | 0.04 | +11.21 | +8.40 | +16.95 | +12.86 | +12.03 | +14.96 | +10.74 | -87.43 |
| 16 | 6 | 0.02 | +10.70 | +7.97 | +16.59 | +12.52 | +11.93 | +14.65 | +10.58 | -493.19 |
| 16 | 6 | 0.04 | +11.02 | +8.22 | +16.77 | +12.68 | +11.84 | +14.79 | +10.55 | -87.62 |
| 32 | 4 | 0.02 | +5.69 | +4.46 | +7.21 | +6.14 | +3.73 | +6.16 | +5.58 | -223.00 |
| 32 | 4 | 0.04 | +6.14 | +4.82 | +7.62 | +6.59 | +5.66 | +6.50 | +5.96 | +358.20 |
| 32 | 6 | 0.02 | +5.51 | +4.28 | +7.03 | +5.96 | +3.53 | +5.98 | +5.40 | -223.19 |
| 32 | 6 | 0.04 | +5.96 | +4.64 | +7.43 | +6.40 | +5.48 | +6.32 | +5.77 | +358.01 |

## Stationary circle with Case 2 properties

Start at the analytic pressure jump. The sharp branch represents this initial pressure at cell centres by the phase indicator. The diffuse branch uses gas volume fraction. In both cases the table measures bulk pressure on cells above 99% and below 1% gas, after one stable step. A sharp analytic-curvature control checks discrete cancellation.

| Cells per side | Aligned bulk jump error (%) | Sharp bulk jump error (%) | Aligned peak speed (m/s) | Sharp peak speed (m/s) | Analytic sharp peak speed (m/s) |
|---:|---:|---:|---:|---:|---:|
| 32 | 0.0752 | 0.0809 | 1.7e-05 | 2e-05 | 0 |
| 64 | 0.0157 | 0.0193 | 6.07e-06 | 8.2e-06 | 0 |
| 128 | 0.0026 | 0.0052 | 1.77e-06 | 2.15e-06 | 0 |

## Matched Hysing Case 2 release

Both moment branches start at 2.95 s and take identical steps to 3 s with the same donor momentum scheme and aligned facet directions. Area and skirt columns are L1 errors against the original independent contours in cm².

| Cells per diameter | Group | Diffuse area | Sharp area | Diffuse skirt | Sharp skirt |
|---:|---|---:|---:|---:|---:|
| 16 | TP2D | 233.3582 | 233.2299 | 71.5916 | 71.5988 |
| 16 | FreeLIFE | 260.7383 | 260.5484 | 58.6941 | 58.7238 |
| 16 | MooNMD | 188.5882 | 188.6460 | 58.3914 | 58.4959 |
| 32 | TP2D | 86.0899 | 86.0775 | 38.2787 | 38.2828 |
| 32 | FreeLIFE | 179.8490 | 179.9106 | 64.3276 | 64.3499 |
| 32 | MooNMD | 90.2161 | 90.1810 | 34.1437 | 34.1447 |
| 64 | TP2D | 52.1623 | 52.0560 | 29.1183 | 29.1185 |
| 64 | FreeLIFE | 158.6176 | 158.5444 | 58.6954 | 58.6846 |
| 64 | MooNMD | 99.1608 | 99.1350 | 28.7514 | 28.7502 |

## Full-cycle response

Start from the same ellipse in a four-diameter box at ε = 0.04, evolve each selected numerical model through one theoretical period, and compare the normalized gas quadrupole against cos(ωt) at 24 times. The reported period is twice the interval between zero crossings when there are exactly two crossings. Each branch takes its stable steps and lands on identical sample times.

| Cells per diameter | Model | Steps | Crossings | Period error (%) | Waveform RMS |
|---:|---|---:|---:|---:|---:|
| 8 | aligned | 168 | 2 | +0.80 | 0.7304 |
| 8 | compact | 168 | 1 | — | 3.2712 |
| 8 | sharp | 168 | 1 | — | 1.0217 |
| 8 | matched | 168 | 2 | -53.74 | 4.4180 |
| 8 | height_facet | 168 | 2 | +27.44 | 0.4205 |
| 16 | aligned | 432 | 1 | — | 3.5435 |
| 16 | compact | 432 | 1 | — | 2.0545 |
| 16 | sharp | 432 | 1 | — | 3.0380 |
| 16 | matched | 432 | 2 | +13.82 | 1.7840 |
| 16 | height_facet | 432 | 2 | -24.44 | 0.5144 |

```sh
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_moment_drop_release.py
python scripts/verify_moment_drop_release.py --full-cycle --cpd 8 --box 4 --deformation .04 --models aligned compact sharp matched height_facet
python scripts/verify_facet_moment_curvature.py --pressure-step --sharp-jump --vertices 4096
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --aligned-moment-curvature --sharp-jump --paired-forces
```
