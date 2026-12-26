# Momentum carried through a moving density discontinuity

A compact rectangle translates across a unit square for 0.13 time units at prescribed unit speed. A velocity marker equals one in the rectangle and zero outside it. The target on each MAC placement is the exact light-material momentum divided by the total dual mass. The imposed advection velocity is held fixed to isolate transport of the marker from the pressure solve.

Intersect the moving rectangle with each primal cell to obtain its density and momentum. For the reference flux, intersect each face with the translating rectangle over the step. Between rectangle-edge crossings the length of the intersection is affine in time, so trapezoidal integration on each segment gives the time-integrated gas flux. The worst discrepancy between that flux balance and the independently integrated cell areas was 1.23e−14 across 36 grid, density, placement and angle combinations. [Reference flux and momentum measurements](artifacts/leg_hysing/moving_contact_momentum.json)

## Bounded donor transport

A timestep satisfying the volume Courant limit can transport more *mass* through a dual cell than the cell initially contains. Direct donor transport then gives a negative weight to its initial velocity. Flux-corrected transport limits the high-order correction relative to this donor state, so it can inherit the undershoot.

Select `momentum_advection_scheme="plic_bounded_fct"` in a sealed PLIC run, or `bound_throughflow=True` in the Hysing factory. For integrated incoming mass I and final mass M, the mass that must pass through is T = max(I − M, 0). Supply that portion of the outgoing mass with the incoming mass-weighted velocity. The remainder leaves at the initial velocity. Neighbouring donors iterate to a shared export velocity. Face fluxes are conservative and the local retained mass has nonnegative weights. The usual two-direction limiter acts on this low-order state. Boundary inflow uses the prescribed velocity. Inconsistent input mass balances or failure of the donor iteration raise an error before the solver accepts the step.

## Contact errors

The table gives relative L1 momentum error on the x-face grid at density ratio 1000. At zero degrees, both schemes give the same result. Across all 36 runs the minimum transported marker changed from −0.03741 with unsplit FCT to −2.26e−17 with the through-flow treatment. Neither scheme exceeded one. The largest relative change in total marker momentum with the new treatment was 6.85e−8 over this finite open test domain.

| Cells per side | Angle | Unsplit FCT | Bounded FCT |
|---:|---:|---:|---:|
| 24 | 31° | 125.49% | 90.63% |
| 48 | 31° | 71.08% | 69.65% |
| 96 | 31° | 126.57% | 47.76% |
| 24 | −42° | 222.91% | 93.15% |
| 48 | −42° | 127.76% | 65.18% |
| 96 | −42° | 115.24% | 46.51% |

There is still substantial spreading of the tangential momentum jump. Uniform-density and axially aligned cases provide controls where the overdraw correction is inactive or small. Hysing cases 1 and 2 on 8 and 16 cells per diameter passed the SI versus bubble-unit comparison through 0.1 s. [Unit conversion measurements](artifacts/leg_hysing/throughflow_unit_scaling.json)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_dual_moving_contact.py
python scripts/verify_hysing_units.py --vof-scheme plic --bound-throughflow --conservative-stress --harmonic-vertex --implicit-viscosity --duration .1
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2 --aligned-moment-curvature --match-work --paired-momentum --throughflow-momentum > paired.json
python scripts/compare_hysing_momentum_history.py paired.json
```

## Coupled Hysing Case 2

The bounded and original unsplit branches ran from 2 to 3 s on 58 common steps with matched capillary work, aligned curvature and 16 cells per bubble diameter. The left satellite's half-fraction vertical offset changed from +39.81 to +39.77 mm. The difference between gas fields stayed below one cell area. At the endpoint their pressure difference had a gauge-independent RMS of 0.541 Pa and their peak face-velocity difference was 0.0228 m/s. The correction removed the manufactured-contact undershoot, while the terminal Hysing shape errors on this mesh slightly increased. [Paired histories, digests and three independent terminal references](artifacts/leg_hysing/throughflow_momentum_history_16.json)

| Branch | Full TP2D L1 (cm²) | TP2D skirt L1 (cm²) | Full FreeLIFE L1 (cm²) | Full MooNMD L1 (cm²) |
|---|---:|---:|---:|---:|
| Unsplit FCT | 238.15 | 69.60 | 284.71 | 202.55 |
| Bounded FCT | 238.30 | 69.57 | 285.95 | 202.74 |

Repeating the coupled comparison at 32 cells per diameter gives zero difference in gas-field L1, gauge-independent pressure RMS and maximum face velocity at every one of the 119 observations (118 common steps). Both terminal TP2D full-field errors are 128.89 cm² and the skirt L1 is 29.37 cm². Bounding throughflow changed the 16-cell solution slightly and produced identical observed states on this finer mesh. [Refined paired histories and reference digests](artifacts/leg_hysing/throughflow_momentum_history_32.json)
