# FVM-STOKES-OSCILLATING-WALL — Stokes' second problem (oscillating wall)

**Benchmark case · TensorBench contract `tensorfvm.stokes_second.oscillating_wall` v1.0.0**
**Round 1 · mission 30885 · verdict: PASS** (independent audit m30912: PASS, no tampering)

## Problem
1-D unsteady Stokes layer driven by an oscillating lower wall (Stokes' second
problem, 1851): the wall is the *driver* — motion enters through the wall flux
of the implicit `tensorfvm.channel_periodic.PeriodicChannelSolver` (moving-wall
`step`), not through a body force.  Upper wall at rest, streamwise periodic, no
wall-normal motion.  This exercises a different code path from the
body-force-driven Womersley channel: the whole flow is a boundary-generated
shear wave.

Closed form (finite channel, both BCs built in):

    u(y,t) = Re{ U0 sinh(k(H−y)) / sinh(kH) · e^{iωt} },   k = (1+i)/δ,  δ = √(2ν/ω)

## Parameter table (working point)
| quantity | value |
|---|---|
| ν | 0.01 m²/s (μ = 0.01 Pa·s, ρ = 1 kg/m³) |
| H | 1.0 m |
| U0 | 1.0 m/s |
| W = H/δ | 5 (δ = 0.2 m) |
| ny | 64 (nx = 4) |
| dt / T | 1/200 (T = 2π/ω) |
| phases | 10 (last settled period) |

## Reference values (pre-declared, independently re-derived)
| quantity | ref | source |
|---|---|---|
| wall_shear_amplitude | 0.0707 0529 Pa | closed-form `\|μ U0 k coth(kH)\|`, W=5 (Stokes 1851; Lamb, *Hydrodynamics* §345; Batchelor 1967 §4.6) |
| wall_shear_phase_lead | 45.0 deg | semi-infinite Stokes layer, plate-convention lead (Stokes 1851) |

## Tolerance
`rel_tol = 0.03` on `velocity_profile_l2_error`; all three relative errors
(`velocity_profile_l2_error`, `wall_shear_amplitude_rel_error`,
`wall_shear_phase_lead_rel_error`) must be `<= 0.03` for PASS
(see `spec.json` → `acceptance.criteria`).

## Ref vs got (measured, 3-point wall-shear estimator)
| quantity | ref | got | rel_error | gate (≤ 0.03) |
|---|---|---|---|---|
| velocity_profile_l2_error | 0 (exact) | 6.8215e-03 | 0.68 % | PASS |
| wall_shear_amplitude | 0.07070529 Pa | 0.07257 Pa | 2.64 % | PASS |
| wall_shear_phase_lead | 45.0 deg | 45.796 deg | 1.77 % | PASS |

Full 19-criterion sweep (A1–A6, B1–B9, C1): **19/19 PASS**.

## Reproduce
    PYTHONPATH=src python benchmarks/FVM-STOKES-OSCILLATING-WALL/run.py

Writes `results.json` (raw numbers, zero hand-copy), `result.json`
(TensorBench `benchmark-result.schema.json` v1.0.0 conformant record),
`verdict.json` and `fig_stokes_second.png`.

## Runtime & artifacts
- **Runtime**: ~63 s single-threaded CPU (ny=64, 10 phases, 3–7 periods,
  W=2/5/10 sweep; measured `runtime_s` in `results.json`).
- **Figure**: `fig_stokes_second.png` — profile / wall-shear / convergence
  panels (189 KB).
- **Criteria ledger**: `docs/verification-stokes-second/criteria.md` (19/19),
  `docs/verification-stokes-second/summary.json`.

## Limitations
- The wall-shear amplitude is estimated with a 3-point quadratic estimator on
  the cell-centred velocity field; the scheme-flux estimator (not graded) shows
  a smaller error (4.55e-05) but is not the graded quantity.
- `velocity_profile_l2_error` is a *relative* error against the exact solution
  (ref = 0), so its gate is the raw value against `rel_tol`, not a
  `|got−ref|/|ref|` ratio.
- The 45-deg phase lead is the semi-infinite (δ ≪ H) textbook value; at the
  working point W=5 the finite-channel plate-convention phase is 45.003 deg,
  so the 1.77 % phase error is dominated by the 3-point estimator, not by the
  finite-channel correction.
- Single working point (W=5, ny=64, dt/T=1/200); convergence orders (B8
  temporal ~1.02, B9 wall-normal ~0.66) are reported but not part of the
  acceptance gate.
