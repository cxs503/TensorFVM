# PLIC facet curvature at the Hysing satellite scale

With `csf_curvature="facet_normal"`, the balanced surface force uses the variation of signed physical unit normals across a local 5 × 5 cell patch. Each mixed cell contributes its ELVIRA line midpoint and segment length. On an exact circle, the normal difference between any two interface points is their displacement times the signed inverse radius. A length-weighted least-squares slope estimates that inverse radius without prescribing the centre, radius, fragment count or external benchmark data. A patch without sufficient interfacial extent uses smoothed divergence.

## Static pressure and parasitic speed

The radius of the test circle is 0.0182335 m, obtained from the independently digitized TP2D satellite area. The 2D Young–Laplace reference is 107.495 Pa. Each test starts from the integrated circle and runs for one capillary time. Offsets displace the centre along both mesh axes.

| Satellite diameter in cells | Pressure error, centred | Pressure error, quarter-cell offset | Peak speed, centred (m/s) | Peak speed, offset (m/s) |
|---:|---:|---:|---:|---:|
| 1.17 | +12.84% | +10.34% | <1e-16 | <1e-12 |
| 2.33 | −2.81% | +2.14% | 0.0000991 | 0.0000392 |
| 4.67 | +0.54% | −0.61% | 0.000315 | 0.01084 |

The quarter-cell offset divergence pressure errors were −17.21%, +20.10% and +7.49% on the same grids. At diameter 4.67 cells the facet pressure error is small, but the offset circle still experiences a 1.17% integrated absolute change in gas fraction relative to its initial area. On the smooth sinusoidal graph at zero phase, the facet RMS curvature error falls from 0.197 to 0.0367 m⁻¹ between 16 and 128 cells. The adaptive height function reaches 0.000411 m⁻¹ on the finest graph. Both results support keeping the facet estimator optional. [Static reference and other estimators](HYSING-FRAGMENT-CAPILLARITY.md)

## Coupled rising bubble

At 16 cells per initial bubble diameter the gas remaining below y = 0.8125 m at 3 s changes from 0.007486 m² with divergence to 0.004732 m² with facet curvature. The independent areas are 0.002086, 0.005311 and 0.002735 m² for TP2D, FreeLIFE and MooNMD respectively. The maximum centroid deviation against TP2D grows from 0.00939 to 0.01333 m, while the maximum speed deviation changes from 0.00774 to 0.00695 m/s. The contour detector measures two satellite pairs on this coarse grid. The four paired runs in SI and bubble units (both cases, 8 and 16 cells per diameter) reach 3 s with maximum liquid-fraction difference below 2.4e-12 and maximum converted pressure difference below 1.4e-7 Pa. [Measurements and independent trajectory source](artifacts/leg_hysing/facet_normal_verification.json)

At 32 cells per parent bubble diameter, the two detached facet-curvature contours enclose 0.0002481 m² each. Sampling the independent TP2D contour onto the identical grid gives 0.000839 and 0.000833 m². The computed satellites recover about 30% of those areas, up from 0.04% with divergence. The total skirt area rises from 0.001365 to 0.001641 m², still 21% below TP2D. The centroid and rise-speed maxima against TP2D increase from 0.00743 to 0.01043 m and 0.00347 to 0.00455 m/s respectively. Shape and trajectory therefore give different rankings. [Matched-grid satellite reference](HYSING-SAMPLED-CONTOURS.md)

Reproduce each measurement from the repository root.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_fragment_equilibrium.py --curvature facet_normal
python scripts/verify_capillary_wave_geometry.py
python scripts/verify_hysing_units.py --duration 3 --vof-scheme plic --mass-momentum --conservative-stress --harmonic-vertex --curvature facet_normal
python scripts/compare_hysing_trajectory.py --cpd 8 16 32 --cases 2 --shape --mass-momentum --conservative-stress --harmonic-vertex --curvature facet_normal
```

An oscillating liquid drop exposes extra zero crossings with the pure facet estimator. [Independent mode-two period, graph fallback and sensitivity controls](CAPILLARY-DROP-OSCILLATION.md)
