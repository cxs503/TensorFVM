# Gas supplying the Case 2 return flow

The dominant return faces lie 0.125–0.25 m from the nearer sidewall. Two mirror-image rectangular control volumes cover those faces immediately above y = 0.8125 m. Each is 0.125 m tall and 0.125 m wide. The diagnostic integrates signed PLIC gas transfers at every face and separates incoming and outgoing components before spatial or temporal summation. A positive centre-side transfer enters the boxes from the central column of flow. The rectangular volumes and their boundaries coincide physically on both grids.

The downward gas leaving the lower face equals the sum of five contributions after allowing for cellwise compression and bounds corrections. These are upward gas entering through that same face, net supply through the upper face, net supply through the wall-facing side, net supply through the centre-facing side and gas drawn from storage. A negative storage contribution means the boxes accumulated gas over the window. The accounting includes gas that enters a box and subsequently recrosses the same face. It measures exchanges between regions without tracing the history of individual parcels.

## Nominal refinement, 1–2.5 s

| Contribution to returned gas (m²) | 16 cells | 32 cells | Fine minus coarse |
|---|---:|---:|---:|
| Upward entry through the lower face | +0.026727 | +0.031351 | +0.004624 |
| Net entry through the upper face | +0.002148 | −0.000700 | −0.002848 |
| Net entry from the wall side | 0.000000 | 0.000000 | 0.000000 |
| Net entry from the centre side | −0.004758 | −0.005981 | −0.001223 |
| Drawdown of stored gas | −0.009408 | −0.014168 | −0.004760 |
| Downward gas through the lower face | 0.014710 | 0.010502 | −0.004208 |

The finer boxes receive more rising gas through the lower face. Most of that extra entry is offset by greater accumulation at 2.5 s. The upper boundary changes from net supply to net export, and the centre-side boundary exports more gas. At 2 s the two inventories differ by only 0.000544 m². By 2.5 s that gap reaches 0.004760 m². The storage divergence during 2–2.5 s identifies when to compare skirt drainage and the motion of the interface through these boxes. Every half-second budget closes within 10⁻¹⁵ m². The published independent final contours constrain the endpoint but contain no local gas-exchange histories. [Per-window areas and signed contributions](artifacts/leg_hysing/donor_band_budget.json) · [Measurements at the cut](HYSING-RETURN-FLOW.md)

From 2 to 2.5 s the finer boxes receive 0.004690 m² more upward gas through the lower face and accumulate an extra 0.004216 m². In the following half second they lose this excess: their inventory falls to 0.000104 m², compared with 0.002452 m² on the coarse mesh. Fine-minus-coarse net export through the upper face in that last half second is +0.004665 m² and through the centre side is +0.001876 m². The next fragment-formation comparison should resolve the interface as it crosses the upper and centre boundaries during this drainage interval. [Raw directional transfers through all four faces](artifacts/leg_hysing/donor_band_budget.json)

The independent final contours also constrain storage inside these two boxes. They contain 0.0001510 m² (TP2D), 0.0025304 m² (FreeLIFE) and 0.0014465 m² (MooNMD). Exact integration at 8, 16, 32 and 64 cells per diameter agrees to within 2e-15 m² for each group. The nominal 32-cell inventory is closest to TP2D (−31.2%), while the 16-cell inventory is closest to FreeLIFE (−3.1%). This local spatial disagreement matters when ranking the same two implementations by their final skirts. [Pinned reference geometry and separate left/right integrals](artifacts/leg_hysing/donor_band_budget.json)

## Reproduction

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_return_flow.py --cpd 16 --factors 1 --donor-band > donor16.json
python scripts/verify_hysing_return_flow.py --cpd 32 --factors 1 --donor-band > donor32.json
python scripts/summarize_hysing_return_flow.py donor16.json donor32.json
python scripts/verify_hysing_reference_grid.py /path/to/lethe
```

The follow-up resolves the late exports by time and face position and compares individual satellite centroids against the three independent endpoint outlines. [Late drainage and satellite locations](HYSING-LATE-DRAINAGE.md)
