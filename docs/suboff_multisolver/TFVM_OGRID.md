HONEST-FAIL — TensorFVM standalone SUBOFF AFF-1 O-grid refinement to 459k and 737k cells: pressure-drag grid convergence and extrapolated drag

## 1. Case, decision, and acceptance status

The decision was whether the standalone TensorFVM pressure drag had reached a repeatable grid trend on the autonomous full-360° O-grid family, or whether the trend remained non-monotonic or numerically unconverged. The competing alternatives were: (A) both new grids satisfy the unchanged numerical gate and all three drag components are monotone, permitting an accepted Richardson/GCI diagnostic; (B) at least one new grid satisfies the gate but a component is non-monotonic, so no extrapolation is claimed for that component; (C) fewer than one new grid satisfies the gate, which is an honest failure of this refinement campaign rather than a physical-validation result. Alternative C occurred: the 458,752-cell run was continued to 4,000 steps and the 737,280-cell run to 2,000 steps, but both remained above the pressure-residual limit. The force histories are stationary and the six-grid sequence is monotone, so a formal extrapolation is reported below as diagnostic-only, not as an accepted grid-converged result.

Geometry and operating point are AFF-1 bare hull, zero incidence, L=4.356 m, D=0.508 m, U=3.046 m/s, rho=998.2 kg/m³, Re_L=13,218,056.809580836, and frontal area pi D²/4. The reference force is 87.40 N (Cd=0.09312081297064881). Experimental uncertainty is not established; physical_validation_passed remains false.

## 2. Method, controls, and reproducibility

The standalone C++17 kernel was compiled with g++ -O2 -fopenmp on an x86-64 CPU cluster node. The solver uses the existing native SIMPLEC, k-omega SST, Spalding wall treatment, analytic O-grid generator, and NumPy force re-integration. No model constant or convergence threshold was changed. The cluster image did not provide a complete C++ toolchain, so the driver downloaded matching user-space compiler packages, compiled with -O2, recorded package/source/binary hashes and ldd output, and removed the toolchain after copying the required runtime libraries. No system installation was performed. The executable was checked not to link Python, Torch, OpenFOAM, or an external linear-algebra library.

Each campaign started from a uniform initial field, ran 200-step checkpointed segments, and continued from the preceding complete state.bin; no inter-grid field mapping was used. The existing resume protocol was reproduced in the driver because the repository runner hardcodes -O3 -march=native while this task requires -O2. The 458,752-cell run was resumed three times after its initial 2,000-step campaign, reaching 4,000 steps. The 737,280-cell run stopped at its predeclared 2,000-step limit.

The predeclared stopping rule was the existing audit: last-200 relative range <=0.2% and half-window drift <=0.1% for total, pressure, and viscous drag; last-20 U/p/k/omega residuals <=1e-5; local continuity <=1e-7; global continuity <=1e-9; and independent force re-integration difference <=1e-9. A campaign also stopped at its step or node-side time budget. Segments, wall times, core counts, compiler flags, source hashes, binary hash, ldd output, and evidence hashes are recorded in run.json and TFVM_OGRID.json.

Confounders are the non-self-similar refinement of axial, circumferential, and wall-normal resolution together; fixed first-layer thickness; outer boundary at 3L; one turbulence model; compiler/runtime differences from the archived runs; and the fact that the two new grids did not pass the residual gate. The study therefore supports a grid-trend diagnostic, not an asymptotic physical-accuracy claim.

## 3. Six-grid results

| Label | Shape | Cells | Steps | Cd | Cp_drag | Cv_drag | y+ range | F (N) | vs 87.40 N | Wall (s) | Cores | Converged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| coarse | archive | 64,512 | 700 | 0.093804546 | 0.010440026 | 0.083364520 | 3.050-61.300 | 88.042 | +0.734% | not recorded | not recorded | True |
| medium | archive | 94,208 | 700 | 0.092497194 | 0.009090886 | 0.083406308 | 4.529-61.607 | 86.815 | -0.670% | not recorded | not recorded | True |
| fine | archive | 153,600 | 1100 | 0.092246501 | 0.008604742 | 0.083641759 | 2.240-62.083 | 86.579 | -0.939% | not recorded | not recorded | True |
| extra-fine | archive | 192,000 | 940 | 0.091907830 | 0.008259746 | 0.083648084 | 2.898-62.185 | 86.262 | -1.303% | not recorded | not recorded | True |
| a459k | 256x28x64 | 458,752 | 4000 | 0.091494558 | 0.007538749 | 0.083955809 | 2.444-62.751 | 85.874 | -1.746% | 5065.7 | 32 | False |
| b737k | 320x32x72 | 737,280 | 2000 | 0.091324131 | 0.007276479 | 0.084047652 | 1.767-62.979 | 85.714 | -1.929% | 4293.6 | 32 | False |

Adjacent changes use the preceding grid as denominator.

| Transition | Total Cd | Pressure Cd | Viscous Cd |
|---|---:|---:|---:|
| coarse -> medium | -1.3937% | -12.9228% | +0.0501% |
| medium -> fine | -0.2710% | -5.3476% | +0.2823% |
| fine -> extra-fine | -0.3671% | -4.0094% | +0.0076% |
| extra-fine -> a459k | -0.4497% | -8.7290% | +0.3679% |
| a459k -> b737k | -0.1863% | -3.4790% | +0.1094% |

### Archived new-grid figures

![458,752-cell drag and residual history](evidence/tfvm_ogrid/a459k/history.png)

![458,752-cell wall fields](evidence/tfvm_ogrid/a459k/wall.png)

![737,280-cell drag and residual history](evidence/tfvm_ogrid/b737k/history.png)

![737,280-cell wall fields](evidence/tfvm_ogrid/b737k/wall.png)

### Convergence-gate detail

| New grid | Last-20 p residual | Limit | Last-200 total range | Limit | Force re-integration max abs difference |
|---|---:|---:|---:|---:|---:|
| a459k | 2.804e-05 | 1e-5 | 1.511e-07 | 2e-3 | 2.914e-16 |
| b737k | 1.422e-04 | 1e-5 | 5.800e-07 | 2e-3 | 2.220e-16 |

Both new grids pass the force-stationarity, continuity, and re-integration checks but fail the pressure-residual check. The 458,752-cell pressure residual decreased from 3.03e-5 at step 2,000 to 1.27e-5 at step 3,000, then rose to 2.80e-5 at step 4,000; it did not satisfy the unchanged 1e-5 gate. The 737,280-cell pressure residual was 1.42e-4 at step 2,000.

## 4. Monotonicity, Richardson extrapolation, and GCI

The six-grid total and pressure coefficients decrease monotonically, while the viscous coefficient increases monotonically. The formal diagnostic uses the three finest grids, h proportional to N^(-1/3), an observed order solved from successive differences, safety factor 1.05, and f_ext = f_fine + (f_fine-f_medium)/(r^p-1). Because the two finest grids are not numerically converged, every value in this section is diagnostic-only.

| Component | Six-grid direction | p | Extrapolated coefficient | Extrapolated F (N) | Fine GCI | Status |
|---|---|---:|---:|---:|---:|---|
| Total Cd | decreasing | 1.2246 | 0.090526634 | 84.965 | 0.9169% | diagnostic-only |
| Pressure Cd | decreasing | 1.7663 | 0.006462654 | 6.066 | 11.7435% | diagnostic-only |
| Viscous Cd | increasing | 2.6085 | 0.084227509 | 79.053 | 0.2247% | diagnostic-only |

The accepted-grid analysis in TFVM_OGRID.json uses only the four archived converged grids and is kept separate from the six-grid diagnostic. No extrapolated value is promoted to a validated drag prediction.

## 5. OpenFOAM 12 side-by-side comparison

| OpenFOAM 12 grid | Cells | Steps | Cd | Cp_drag | Cv_drag |
|---|---:|---:|---:|---:|---:|
| 原网格 | 382,279 | 800 | 0.091811496 | 0.013889513 | 0.077921983 |
| 尾端修正粗网格 | 404,467 | 600 | 0.091734124 | 0.013815218 | 0.077918906 |
| 中网格 | 835,814 | 1000 | 0.091320777 | 0.011392361 | 0.079928417 |
| 细网格 | 1,379,617 | 1000 | 0.091206551 | 0.010317542 | 0.080889009 |

OpenFOAM 12 decreases total Cd from 0.091811496 to 0.091206551 and pressure Cd from 0.013889513 to 0.010317542, while viscous Cd increases from 0.077921983 to 0.080889009. The standalone finest value is total Cd 0.091324131, pressure Cd 0.007276479, and viscous Cd 0.084047652. Relative to the OpenFOAM finest band value, the standalone total is +0.129%, pressure is -29.475%, and viscous drag is +3.905%. Both solvers show decreasing pressure drag and increasing viscous drag with refinement, but the mesh families, discretizations, and near-wall resolutions differ; this is not same-grid code verification.

## 6. Coarse replay reproduction

The 96x16x42 campaign began with a 200-step cold start, checkpointed through step 600, and resumed to step 700. The replayed steps 501-700 mean Cd was 0.093804517581; the archived audit mean was 0.093804524552; relative difference was 7.431e-08. Final Cd differed by 1.882e-08. Both are below the 1e-6 reproduction threshold. The archive stores audit statistics but not per-step history, so the comparison uses the matching steps 501-700 window statistics rather than a pointwise CSV join.

## 7. Error judgment, limitations, and hand-off

All six total-drag values are within 3% of the 87.40 N reference; the signed deviations are listed in the table. This numerical comparison is not physical validation because experimental uncertainty is not established and the two new grids failed the residual gate. Pressure-drag grid changes are judged by the adjacent-change table and monotonicity gate, not by total-drag cancellation.

Limitations: the O-grid family is not a uniform three-dimensional scaling; first-layer thickness is fixed; the outer boundary and analytic hull approximation are unchanged; only one steady RANS model is used; no inter-grid initial-field mapping is used; the two new grids are not converged; and the OpenFOAM band is a different mesh/discretization family. Formal Richardson/GCI values are diagnostics of the observed sequence, not certified asymptotic errors.

Evidence files and SHA-256 hashes are listed in TFVM_OGRID.json. Site-specific absolute job/toolchain paths in run.json were replaced with relative, <build>, or <runtime> placeholders; each run.json retains the raw pre-sanitization SHA-256. The raw wall file was below 5 MB for both new grids, so no face sampling was applied. The required audit.json, history.csv.gz, history.png, wall.png, and run.json are archived for each new grid.

**Acceptance summary:** G1 passed; G2 not met (0/2 new grids converged); G3 delivered with diagnostic-only extrapolation; G4 passed: 22/22 targeted tests passed and the full suite had no new attributable failures versus origin/main (152 failed/8635 passed/15 errors versus 154 failed/8621 passed/15 errors); G5 site_gate scan is empty.
