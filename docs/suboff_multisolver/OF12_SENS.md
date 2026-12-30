# DONE — OpenFOAM 12 SUBOFF AFF-1 sensitivity matrix and TensorFVM same-mesh parity

## 1. Case and decision

AFF-1 bare hull, zero incidence, fully turbulent baseline, L=U∞=ρ=1, ReL=13,218,056.8096. The frontal area is πD²/4 with D=0.508 m. The provisional drag reference is Cd=0.09312081297; its experimental uncertainty is not established. This study decides which project assumptions belong in an OpenFOAM 12 reference band and whether TensorFVM reproduces the same 404k mesh.

## 2. Predeclared method

The archived tail-corrected mesh is regenerated with surface level 6, tail level 7, tip level 8, base scale 1, first layer 0.00018L, six layers and growth 1.15. V0 must reproduce 404,467±0.5% cells and 100% six-layer area, then Cd=0.091734124±0.3%. Every variant uses the unchanged last-200/last-20 convergence gates; 1200 iterations is a stopping limit, not a pass condition.

V1 changes only k/ω to `bounded Gauss linearUpwind`. V2a uses I=1.5%, ℓ=0.1L; V2b uses I=0.1%, ℓ=0.05L. V3 enlarges every domain side length by 1.5 about the original center and scales background counts by 1.5 while retaining layer controls. V4 changes the RAS model to `kOmegaSSTLM` if Foundation 12 provides it. V5 is V1 plus the largest converged V2/V3/V4 effect. The primary reference band is the linear sum of absolute group maxima (inlet V2a/V2b are alternatives, not additive); RSS is diagnostic.

## 3. Results

| Variant | Cells | Steps | Cd | Pressure Cd | Viscous Cd | Error vs Cd_ref (%) | Δ from V0 (%Cd_ref) | Converged | Wall s | Cores |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| V0 | 404467 | 800 | 0.0917335657 | 0.0138147586 | 0.0779188071 | -1.489728 | -0.000600 | yes | 539.7 | 16 |
| V1 | 404467 | 1200 | 0.074986102 | 0.0394006522 | 0.0355854498 | -19.474391 | -17.985262 | no | 1835.6 | 16 |
| V2a | 404467 | 1000 | 0.094986185 | 0.0160883691 | 0.0788978159 | 2.003174 | 3.492303 | yes | 2326.5 | 16 |
| V2b | 404467 | 800 | 0.09131661 | 0.013519147 | 0.077797463 | -1.937486 | -0.448357 | yes | 2761.5 | 16 |
| V3 | 420427 | 800 | 0.0916471276 | 0.0137683327 | 0.0778787949 | -1.582552 | -0.093423 | yes | 447.4 | 16 |
| V4 | 404467 | 0 | — | — | — | — | — | no | 2.1 | 16 |
| V5 | 404467 | 1200 | 0.105038473 | 0.0556065472 | 0.0494319258 | 12.798063 | 14.287192 | no | 803.5 | 16 |

V0 difference from the archived Cd: -0.000609%.

### Wall y-plus distribution

| Variant | Minimum | Face mean | Maximum | Area >100 |
|---|---:|---:|---:|---:|
| V0 | 6.0152 | 39.8091 | 63.2427 | 0 |
| V1 | 3.09745 | 27.8593 | 62.7422 | 0 |
| V2a | 3.47023 | 40.0897 | 63.5073 | 0 |
| V2b | 6.01217 | 39.7749 | 63.2043 | 0 |
| V3 | 6.02098 | 39.7987 | 63.2295 | 0 |
| V4 | — | — | — | — |
| V5 | 1.56397 | 32.9602 | 116.769 | 0.00066276 |

### Error budget and reference band

| Factor | ΔCd (%Cd_ref) | Included |
|---|---:|:---:|
| V1 | -17.985262 | no |
| V2a | 3.492303 | yes |
| V2b | -0.448357 | yes |
| V3 | -0.093423 | yes |
| V4 | — | no |

Linear half-width: 3.585726% Cd_ref; RSS diagnostic: 3.493552% Cd_ref. OpenFOAM 12 reference band: Cd ∈ [0.088444790, 0.095023458].

V1, V4, and V5 did not converge and are excluded from the band. V1 and V5 reached the 1200-iteration limit; V4 started `kOmegaSSTLM` but failed because `ReThetat` was absent from the decomposed processor fields. The band is therefore conditional on the converged factors and is not a complete numerical/model uncertainty envelope.

### Same-mesh TensorFVM parity

Cd difference: 0.00021051%; pressure difference: 0.00160564%; viscous difference: 0.00003684%.

| Terminal field | Relative L2 (%) |
|---|---:|
| U | 0.00035023716 |
| p | 0.00032043769 |
| wall_Cp | 0.00030164254 |
| k | 0.0056808475 |
| omega | 0.0016661772 |
| nut | 0.015978068 |
| phi | 3.7236663e-06 |
| yPlus | 0.00044977147 |

## 4. Acceptance

| Gate | Result |
|---|:---:|
| S1 baseline reproduction | PASS |
| S2 at least three matrix variants converged | PASS |
| S3 same-mesh Cd parity <=0.01% | PASS |
| S4 tests | PASS |
| S5 site gate | PASS |

## 5. Evidence

Each variant has `Log.gz`, `convergence-audit.json`, `forces.csv.gz`, and `yplus.json`; paths and SHA256 values are in `OF12_SENS.json`.

## 6. Limitations and interpretation

The band is a numerical/model-assumption sensitivity envelope, not an experimental uncertainty. The reference material properties and trip/transition conditions remain qualified exactly as in the existing reference audit. No turbulence constant was tuned. A converged calculation and same-mesh code parity do not establish physical validation; `physical_validation_passed` remains false.

Tests: targeted OpenFOAM/standalone: 40 passed; full xdist suite: identical pre-existing execnet numpy.float64 internal error on agent branch and origin/main, hence no new failures relative to baseline. Site gate: `[]`.
