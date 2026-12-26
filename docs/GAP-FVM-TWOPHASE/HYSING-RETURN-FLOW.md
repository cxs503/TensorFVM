# Returning gas in the Hysing Case 2 skirt

At y = 0.8125 m the diagnostic integrates three downward transfers on each face over exact half-second windows after 1 s. The first is mixture area V from the signed normal velocity. The second is a donor estimate D obtained by multiplying V at each step by the upstream cell's mean gas fraction at the start of the vertical sweep. The third is the reconstructed PLIC gas area G crossing the face. All three are areas in m² per unit depth. The donor changes during a preceding horizontal sweep. An analytic regression translates a straight oblique interface in both sweep orders and checks the three transfers against integrals over the corresponding swept strips.

## Surface-tension perturbation from a shared flow state

Each 16-cell branch starts from the identical nominal flow at 1 s and changes only surface tension, retaining the solver's adaptive timestep. These are sensitivity experiments except for the nominal branch. The physical Hysing coefficient is 1.96 N/m.

| Multiplier after 1 s | Gas returned during 1–2.5 s (m²) | Gas remaining below the cut at 3 s (m²) |
|---:|---:|---:|
| 0.5 | 0.017116 | 0.008807 |
| 1.0 | 0.016707 | 0.007486 |
| 1.5 | 0.016207 | 0.006165 |

Stronger capillarity reduces the final skirt inventory at this resolution. Across the entire multiplier range the 1–2.5 s decrease in returned gas is 0.000909 m². The nominal branch returns 88% of its gas in the band 0.125–0.25 m from the nearer sidewall. The band closest to either wall carries 0.14536 m² of descending mixture and no reconstructed gas. The three independent final reference inventories are 0.002086, 0.005311 and 0.002735 m². All three 16-cell branches exceed them. Internal directional transfers have no published time history in those reference datasets. [Independent final shape measurements](artifacts/leg_hysing/hysing_shape_reference.json)

## Nominal 16-to-32 refinement

From 1 to 2.5 s downward gas transport falls by 0.005215 m², including 0.004208 m² (80.7%) within 0.125–0.25 m of the nearer wall. A further 0.001007 m² comes from 0.25–0.375 m. The nearest band transports no gas, and the centre band has no descending flow. The accumulated budget residual in each half-second window, including compression and bounds repair, is below 2e-15 m². The 32-cell final inventory is 0.001365 m².

For the entire cut, write G = V × [D/V + (G − D)/V]. The exact symmetric difference uses the mean gas fraction times the difference in V and mean V times the difference in each concentration. It allocates −0.000484 m² to carrier amount, −0.003531 m² to the upstream fraction and −0.001200 m² to geometric strip sampling relative to that fraction. In the dominant 0.125–0.25 m band the corresponding terms are −0.001239, −0.002177 and −0.000792 m². Whole-cut and band decompositions use different flux-weighted concentrations. These are accounting terms in coupled flow. The largest contribution within the dominant band comes from the gas already present in the upstream cells. Its evolution before arrival at the cut is a specific target for further transport verification. [Raw per-face ledgers and decomposition](artifacts/leg_hysing/return_flow.json)

## Reproduction

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_return_flow.py --cpd 16 --factors .5 1 1.5 > return16.json
python scripts/verify_hysing_return_flow.py --cpd 32 --factors 1 > return32.json
python scripts/summarize_hysing_return_flow.py return16.json return32.json
```

The next control volumes measure all gas entering and leaving the supplying strips above this band. [Upstream inventory and four-boundary exchange](HYSING-DONOR-BAND.md)
