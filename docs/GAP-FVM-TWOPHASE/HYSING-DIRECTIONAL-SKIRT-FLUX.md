# Directional transport of gas through the skirt cut

Every time step contributes integrated mixture volume and reconstructed gas volume to separate upward and downward sums at y = 0.8125 m. The two mixture volumes agree because the rectangular box is sealed and the projected flow is solenoidal. The upward and downward streams generally carry different concentrations of gas. The phase-first solver uses the face speed from the start of the step for both phase and mixture. Negative fluxes appear in the downward columns as positive magnitudes. All areas are per unit depth and the table spans 0 to 3 s.

| Case 2 configuration | Cells per diameter | Upward mixture (m²) | Upward gas (m²) | Downward gas (m²) | Final gas below cut (m²) |
|---|---:|---:|---:|---:|---:|
| Youngs, harmonic full stress | 16 | 0.349398 | 0.206658 | 0.017122 | 0.007486 |
| Youngs, harmonic full stress | 32 | 0.338524 | 0.207086 | 0.011735 | 0.001365 |
| ELVIRA, centreline plus vertex area | 16 | 0.348719 | 0.208224 | 0.019794 | 0.008592 |
| ELVIRA, centreline plus planar shear | 16 | 0.350427 | 0.209226 | 0.021255 | 0.009050 |

For the ELVIRA stress pair, changing from the vertex-area to the planar shear viscosity increases upward gas transport by 0.001002 m² and downward gas transport by 0.001460 m². Their difference leaves 0.000458 m² more gas below the cut. The two calculations use the same reconstruction revision and initial condition. The differing rates include feedback between interface geometry and velocity.

For two runs, write each directional gas transfer as Vc, where V is integrated mixture transfer and c is its flux-weighted gas fraction. The exact symmetric difference splits into mean(c) × ΔV and mean(V) × Δc. For the 16-to-32 Youngs refinement, the respective upward contributions are -0.006542 and +0.006971 m². The downward contributions are -0.000455 and -0.004932 m². The initial gas area differs slightly between meshes under the 4 × 4 subcell initializer. The budget archive retains that difference and the measured compression and bounds corrections. The decomposition measures contributions to the observed flux difference. It does not assign independent causes to the two coupled fields. [Per-step-count transitions, sampled budgets and paired differences](artifacts/leg_hysing/directional_skirt_transport.json)

In the Youngs refinement, upward gas differs by only +0.000429 m² but downward gas changes by −0.005386 m². The flux-weighted gas fraction of the descending stream falls from 4.90% to 3.47%. About 97% of the difference in returned gas accumulates between 1.0 and 2.5 s, using linear interpolation of the cumulative transfers at the quarter-second observations. The 32-cell case retains a single gas contour above one cell area through the entire run. Resolving when the descending stream loses gas in this interval is the next transport target. The digitized references supply final shapes and do not contain this internal flux history. [Static satellite comparison](HYSING-FRAGMENT-CAPILLARITY.md) · [Prescribed deformation controls](HYSING-FRAGMENT-TRANSPORT.md)

The follow-up measures upstream gas and reconstructed strips at each face in exact time windows, including surface-tension branches from a shared state. [Return flow by wall distance](HYSING-RETURN-FLOW.md)
