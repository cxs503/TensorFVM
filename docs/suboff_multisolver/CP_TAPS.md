# DONE — SUBOFF AFF-1 Cp at the 19 experimental taps (Re=1.2e7, trip): OpenFOAM 12 vs TensorFVM standalone, reference qualification disclosed

## Decision and reference qualification

The decision supported by this study is whether the 19-tap Cp comparison is numerically reproducible across OpenFOAM 12 and the TensorFVM standalone solver. It is **not** a physical-validation pass.

The candidate CSV was verified against `zenodo-CHECKSUMS.sha256` with SHA256 `bf1b0f43331a5483f334da27e6c43148e22e2145c62f0b3bd2fc87ce730a63a5`. The CSV is absent from this sparse checkout, so it was retrieved from Zenodo into the cluster work directory; the downloaded table was not modified or redistributed. The derived `cp_taps/taps.csv` preserves the listed `Cp_corrected` values and source line numbers (SHA256 `d9263b3f3fd805c6517b831b825d37232f313694b1fb5aee28771bfd500afc79`).

The reference remains a secondary candidate: the complete primary table has not been audited. Three rows do not satisfy the declared correction equation:

| tap | x/L | measured − correction − corrected |
|---:|---:|---:|
| 4 | 0.181 | +2e-05 |
| 14 | 0.857 | -3e-06 |
| 18 | 0.956 | -0.00036 |

For the 19 listed values, `||Cp_ref||₂ = 0.546488`. An absolute 0.015 uncertainty per tap gives the conservative bound `0.015*sqrt(19)/0.546488 = 11.9643%`. Covariance is unknown. Consequently the 3% criterion is **not determinable** for physical accuracy; every deviation below is nominal.

## Case, mesh, and methods

AFF-1 bare hull at zero incidence; `L=U=rho=1`, `nu=8.3333333333333338e-08`, `Re_L=12000000`. The trip band is split from the mother STL at `x/D=0.425`, diameter `0.00125D` (`x/L=0.049563820`, diameter/L=0.000145776`).

The corrected-404k snappy parameters were retained: surface level 6, tail level 7, tip level 8, base scale 1, first layer 0.00018L, six hull layers, growth 1.15. The mother STL was split into hull/trip regions at the exact band limits. Because the open band is sub-cell, snappy emitted an empty trip region; a deterministic `createPatch` faceSet of whole hull faces intersecting those limits was therefore used, preserving the watertight mesh and its six layers. The generated mesh has 404,467 cells; hull/trip faces are 22624/60; the trip patch spans x/L=0.048659831–0.049715699.

Mother-profile geometry check: `L/B=8.574803`, `B/L=0.116621`, `Cb=0.791905`. This verifies the implemented mother profile, not an independent certification against the original offset table.

| patch | faces | area-weighted layers | area fraction with six layers |
|---|---:|---:|---:|
| hull | 22624 | 6.0000 | 100.0000% |
| trip | 60 | 6.0000 | 100.0000% |

OpenFOAM uses Foundation 12 `foamRun/incompressibleFluid`. T0 is fully turbulent with ordinary wall functions on both hull and trip labels. T1 keeps the hull unchanged and fixes `nut`, `k`, and `omega` on the trip patch. The equivalent values are predeclared mixing-length/isotropic estimates, not fitted to the experimental taps:

| quantity | value | basis |
|---|---:|---|
| `u_tau` | 0.0455209434 | `sqrt(Cf/2)`, `Cf=0.0592/Re_x^0.2`, `Re_x=594766` |
| trip `nut` | 6.63585837e-06 | `u_tau*d_trip`; m²/s, nondimensional L·U=1 |
| trip `k` | 0.00310823443 | `1.5*u_tau²`; m²/s², nondimensional U²=1 |
| trip `omega` | 24865.8754 | `u_tau²/nu`; 1/s, nondimensional U/L=1; avoids the fixed-nut/omega-wall-function cast conflict |

T2 status: **converged** — kOmegaSSTLM with trip gammaInt fixedValue 1 and the required ReThetat field. T3 was optional and was not run.

Each OpenFOAM run uses the unchanged project convergence audit: 200-step force range/drift limits, 20-step initial-residual limits, and local/global continuity limits. A run that does not meet them is marked unconverged.

## Nominal Cp results

| variant | converged | relative L2 | absolute RMSE | max abs ΔCp | max projection distance/L |
|---|---:|---:|---:|---:|---:|
| T0 | True | 0.158387 | 0.019857 | 0.050937 | 2.9e-05 |
| T1 | True | 0.154893 | 0.019419 | 0.050169 | 2.9e-05 |
| T2 | True | 0.158379 | 0.019856 | 0.050984 | 2.9e-05 |
| TensorFVM standalone | True | 0.158386 | 0.019857 | 0.050937 | 2.9e-05 |

Per-point relative error is suppressed where `|Cp_ref| < 0.01`; absolute differences and all norm/RMSE terms are retained.

| tap | x/L | Cp_ref | T0 Cp | T1 Cp | T2 Cp | standalone Cp | T0 Δ | T1 Δ | T2 Δ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.035 | -0.141740 | -0.176389 | -0.173124 | -0.176329 | -0.176389 | -0.034649 | -0.031384 | -0.034589 |
| 2 | 0.070 | -0.097140 | -0.148077 | -0.147309 | -0.148124 | -0.148077 | -0.050937 | -0.050169 | -0.050984 |
| 3 | 0.105 | -0.080570 | -0.093973 | -0.094015 | -0.093993 | -0.093973 | -0.013403 | -0.013445 | -0.013423 |
| 4 | 0.181 | -0.121320 | -0.127533 | -0.127451 | -0.127529 | -0.127533 | -0.006213 | -0.006131 | -0.006209 |
| 5 | 0.239 | -0.066840 | -0.062307 | -0.062330 | -0.062308 | -0.062307 | 0.004533 | 0.004510 | 0.004532 |
| 6 | 0.402 | -0.038770 | -0.021588 | -0.021593 | -0.021588 | -0.021588 | 0.017182 | 0.017177 | 0.017182 |
| 7 | 0.501 | -0.034470 | -0.020514 | -0.020518 | -0.020515 | -0.020514 | 0.013956 | 0.013952 | 0.013955 |
| 8 | 0.601 | -0.041210 | -0.027508 | -0.027510 | -0.027509 | -0.027509 | 0.013702 | 0.013700 | 0.013701 |
| 9 | 0.700 | -0.061120 | -0.060847 | -0.060851 | -0.060847 | -0.060847 | 0.000273 | 0.000269 | 0.000273 |
| 10 | 0.741 | -0.119510 | -0.112048 | -0.112002 | -0.112045 | -0.112048 | 0.007462 | 0.007508 | 0.007465 |
| 11 | 0.781 | -0.240020 | -0.232793 | -0.232467 | -0.232778 | -0.232793 | 0.007227 | 0.007553 | 0.007242 |
| 12 | 0.805 | -0.222250 | -0.202576 | -0.202288 | -0.202560 | -0.202577 | 0.019674 | 0.019962 | 0.019690 |
| 13 | 0.840 | -0.062970 | -0.055907 | -0.055781 | -0.055900 | -0.055908 | 0.007063 | 0.007189 | 0.007070 |
| 14 | 0.857 | -0.013540 | 0.015022 | 0.015041 | 0.015022 | 0.015021 | 0.028562 | 0.028581 | 0.028562 |
| 15 | 0.875 | 0.078660 | 0.090226 | 0.090097 | 0.090218 | 0.090225 | 0.011566 | 0.011437 | 0.011558 |
| 16 | 0.904 | 0.154580 | 0.168957 | 0.168655 | 0.168939 | 0.168957 | 0.014377 | 0.014075 | 0.014359 |
| 17 | 0.927 | 0.178620 | 0.199551 | 0.199141 | 0.199528 | 0.199552 | 0.020931 | 0.020521 | 0.020908 |
| 18 | 0.956 | 0.175740 | 0.199749 | 0.199308 | 0.199725 | 0.199751 | 0.024009 | 0.023568 | 0.023985 |
| 19 | 0.978 | 0.130430 | 0.138468 | 0.138248 | 0.138474 | 0.138467 | 0.008038 | 0.007818 | 0.008044 |

## OpenFOAM trip sensitivity and standalone parity

OpenFOAM T1−T0 at the 19 taps: relative L2 `0.005991`, absolute RMSE `0.000794`, maximum absolute difference `0.003266`.

OpenFOAM T2−T0 at the 19 taps: relative L2 `0.000158`, absolute RMSE `0.000021`, maximum absolute difference `0.000060`.

TensorFVM standalone minus OpenFOAM T0 at the same taps: relative L2 `0.000005`, absolute RMSE `0.000001`, maximum absolute difference `0.000001`.

The standalone solver has no transition model. Its single wall patch is obtained by merging the OpenFOAM hull and trip labels without changing geometry or face order. Because the existing standalone entry point pins the drag-case Reynolds number, the driver uses a scoped bootstrap that sets `RE=12e6` and forces the audit to the same value; solver source and convergence criteria are unchanged. The existing `--reference` gate pins the drag-case Reynolds number and original mesh, so it is not used for this Re=12e6 trip-patch mesh; parity is computed independently from the exported wall data.

## Evidence and limitations

Environment: x86-64 CPU cluster node; Foundation 12 build 12-86e126a7bc4d; Open MPI 4.1.6 Ubuntu 24.04 packages, extracted to user directory; OpenFOAM package SHA256 `b3dcd9a636a5a827bf43ffcf0156922ba6db492123f035eae1046ee759602dd1`. OpenFOAM runs are serial; the standalone solver uses 16 threads. The driver command and iteration cap are recorded in `CP_TAPS.json`.

| variant | file | bytes | SHA256 |
|---|---|---:|---|
| T0 | `docs/suboff_multisolver/evidence/cp_taps/T0/Log.gz` | 146974 | `0e65f7b685adae31bd11ec6fed08265ec5153e01b7b3dcb4ab59a8360f359b51` |
| T0 | `docs/suboff_multisolver/evidence/cp_taps/T0/convergence-audit.json` | 1257 | `1eee53c46cdacbdda41663715b1827b616fd45ec8e8f6d79158c5e79d004f39b` |
| T0 | `docs/suboff_multisolver/evidence/cp_taps/T0/hull_wall.csv.gz` | 1926998 | `ac91acea0650435d1ce995689868194be4a44d39805dff5bcb8763cd91ddaacd` |
| T0 | `docs/suboff_multisolver/evidence/cp_taps/T0/yplus.json` | 2869 | `2ac107daea2a7d6f4bf9e55dc1f1bb6174ad25a0ac865708925556bfc28cec0b` |
| T1 | `docs/suboff_multisolver/evidence/cp_taps/T1/Log.gz` | 146663 | `b363c32f3550c3ad9469630cdbef29d38f1a04c14676b1095c6a8d9a9954672f` |
| T1 | `docs/suboff_multisolver/evidence/cp_taps/T1/convergence-audit.json` | 1257 | `ccb0895b6c8ed23265ed945c9436e7d2bd25c4ae6f3cd1f8c54f2ed2a576c746` |
| T1 | `docs/suboff_multisolver/evidence/cp_taps/T1/hull_wall.csv.gz` | 1926942 | `1d9d847a3d611a3c238ecaf65544942b2d7fcd3b959c6582c9884e69ff4351ab` |
| T1 | `docs/suboff_multisolver/evidence/cp_taps/T1/yplus.json` | 2869 | `aa2a1170222c1ec23c93ee1a3cb92d8c21c4311c7618216f3ad7f14b71ca93f4` |
| T2 | `docs/suboff_multisolver/evidence/cp_taps/T2/Log.gz` | 182471 | `0cb5670b2b2ce1e12354a8cf8133e2afff212fce3e8df9da93b199370853ec5c` |
| T2 | `docs/suboff_multisolver/evidence/cp_taps/T2/convergence-audit.json` | 1260 | `a086452258231f37fcf949bded7be804cbec69a3372a2942c16e067f7eac107b` |
| T2 | `docs/suboff_multisolver/evidence/cp_taps/T2/hull_wall.csv.gz` | 1927073 | `cd64d0e8e3ab039f171af33d55cb9aa28a36635b3e6d06a5a877a1f9ee9e0ad4` |
| T2 | `docs/suboff_multisolver/evidence/cp_taps/T2/yplus.json` | 2870 | `942aa61d642fa71877f0c9cbf4b08ce762de216f3f67b326b869bf5b8e73ecf9` |
| standalone | `docs/suboff_multisolver/evidence/cp_taps/standalone/Log.gz` | 818 | `3376fbe0b9ef9b24001f441010e418c82473951cb98ea5a5e80b42f91c0a1163` |
| standalone | `docs/suboff_multisolver/evidence/cp_taps/standalone/convergence-audit.json` | 1538 | `54bdfb258e40948db2ad6a3f199e2378865a0b9d6ef38ac7e0778c5df7c7727c` |
| standalone | `docs/suboff_multisolver/evidence/cp_taps/standalone/hull_wall.csv.gz` | 2049248 | `a25f486f55958d792b0131f74986b19e0d8810022f52d745b514682e81934c75` |
| standalone | `docs/suboff_multisolver/evidence/cp_taps/standalone/yplus.json` | 444 | `bbaa0eecbadc6e8d8b5ab4ffe074c1d2442fdc2036f2587eaf9eca759dd9941f` |

No experimental value was used to tune turbulence constants, boundary values, mesh, or tap positions. The pressure reference is the freestream/outlet zero and no Cp offset is fitted. The 19 upper-meridian taps exclude the nose and are not an entire-surface norm. Mesh, domain, inlet-turbulence, transition-model, and reference-qualification uncertainties remain.

## Error decision

- Nominal relative L2 values are reported above; the strict numerical comparison threshold is 0.03.
- The conservative experimental norm uncertainty bound is 11.9643%.
- **Is physical error <3%? Not determinable from this reference.** `physical_validation_passed=false`; no validation pass is claimed.
