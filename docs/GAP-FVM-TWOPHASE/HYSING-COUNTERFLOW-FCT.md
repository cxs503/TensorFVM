# Flux-corrected momentum with opposed phase transfers

A MAC dual face can carry mass in both directions over one time step. The directional donor update transports momentum from both upstream velocities. The flux-corrected scheme limits its shared antidiffusive flux using the net mass flux. It keeps the correction within the local velocity range both before and after adding the equal opposed exchange. This prevents the limiter from removing physical mixing at a velocity jump. [Face transport and phase geometry](HYSING-AFFINE-FACE-TRANSPORT.md)

## Exact one-step controls

For a rectangular pulse of tangential velocity the exact update follows from the fraction of each stream entering or leaving each cell. With equal forward and backward streams, net mass transfer vanishes. The missed velocity increment for net transport is 0.125 m/s with two constant half-faces and 0.0625 m/s with a linear profile across the face. For two adjacent streams of density ratio 10 the missed increment is 0.02273 m/s. Across the two axes, two profiles, two stream arrangements and three density ratios, the directional update recovers the rectangular pulse to 2.8 × 10⁻¹⁷ m/s. [Pulse and sine-wave results](artifacts/leg_hysing/counterflow_flux_correction.json)

The smooth control advances a cell-averaged sine wave by the same frozen stream velocities. For equal and opposite affine streams, integration over the face gives an amplitude ratio sin(kΔt)/(kΔt) for unit endpoint speed. For piecewise constant streams the exact result is a mass-weighted sum of the two translated waves. RMS velocity errors use cells at least two cells inside the boundary. This is a single-step control with Courant number 0.25.

| Cells | Equal affine streams, net FCT (m/s) | Equal affine streams, directional FCT (m/s) | Adjacent streams at density ratio 1000, directional donor (m/s) | Adjacent streams at density ratio 1000, directional FCT (m/s) |
|---:|---:|---:|---:|---:|
| 16 | 0.0004979 | 0.0024529 | 0.0044466 | 0.0031628 |
| 32 | 0.0001205 | 0.0006003 | 0.0010829 | 0.0005418 |
| 64 | 0.0000293 | 0.0001463 | 0.0002636 | 0.0000933 |
| 128 | 0.0000072 | 0.0000360 | 0.0000649 | 0.0000162 |

Where the net mass transfer vanishes, the correction leaves the directional donor exchange unchanged. This smears the smooth wave even though it transports the discontinuous pulse accurately.

## Reconstructed opposed momentum

An additional option uses monotonized central slopes of the dual-cell velocity to reconstruct both donors of the opposed mass. The peak normal Courant number of the two contributing primal faces limits the distance of extrapolation. A second conservative limiter applies the shared correction within the neighbouring velocity range. Flat regions next to a jump have zero reconstruction slope.

For equal-density affine streams on the 64-cell sine control, the one-step RMS error changes from 0.00014633 to 0.00002225 m/s. At 128 cells it changes from 0.00003605 to 0.00000462 m/s. The discontinuous pulse retains maximum error below 3 × 10⁻¹⁷ m/s. At density ratio 1000 with opposite streams in adjacent columns, the 64-cell errors are 0.00009333 and 0.00009338 m/s. The archived unit check runs both Hysing cases at 8 and 16 cells to 0.1 s in SI and bubble units.

## Hysing Case 2

Both arms use affine faces, component curvature, corrected PLIC momentum and implicit viscosity, switching the face profile and curvature at 1.5 s. The directional arm also enables opposed transfer at the switch. The reconstructed arm additionally reconstructs the two donor velocities. [Reference shape and units](HYSING-FEATFLOW.md)

| Cells per diameter | Momentum | Terminal contours | TP2D skirt Jaccard | FreeLIFE skirt Jaccard | MooNMD skirt Jaccard |
|---:|---|---:|---:|---:|---:|
| 16 | net | 3 | 0.05259 | 0.27677 | 0.06948 |
| 16 | directional | 3 | 0.08232 | 0.32518 | 0.06466 |
| 16 | reconstructed | 3 | 0.09961 | 0.35402 | 0.05703 |
| 32 | net | 1 | 0.00000 | 0.00201 | 0.00180 |
| 32 | directional | 1 | 0.00000 | 0.01456 | 0.00000 |
| 32 | reconstructed | 1 | 0.00000 | 0.01201 | 0.00000 |
| 64 | net | 3 | 0.00000 | 0.00000 | 0.00000 |
| 64 | directional | 5 | 0.00000 | 0.00000 | 0.00000 |
| 64 | reconstructed | 3 | 0.00000 | 0.00000 | 0.00095 |

## Reproduction

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_plic_counterflow_momentum.py --flux-corrected
python scripts/verify_plic_counterflow_momentum.py --flux-corrected --linear-face-flux
python scripts/verify_plic_counterflow_momentum.py --linear-face-flux --smooth --cells 16 32 64 128
python scripts/verify_plic_counterflow_momentum.py --flux-corrected --linear-face-flux --smooth --cells 16 32 64 128
python scripts/verify_plic_counterflow_momentum.py --flux-corrected --linear-face-flux --smooth --cells 16 32 64 128 --reconstruct-counterflow
python scripts/verify_hysing_featflow.py "$FEATFLOW" --breakup-history --terminal-shape --cpd 16 32 64 --implicit-viscosity --flux-corrected-momentum --breakup-curvature component_facet --linear-face-flux --directional-momentum --reconstruct-counterflow
```
