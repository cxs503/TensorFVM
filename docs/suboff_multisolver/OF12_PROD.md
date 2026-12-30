# OpenFOAM 12 SUBOFF AFF-1 production reference

Status: **DONE** — numerical convergence only; `physical_benchmark_passed=false`.

## 1. Case and mesh

- Cells: 4,092,594; wall faces: 229,793.
- Standard `checkMesh`: True; maximum non-orthogonality: 58.9216 deg; maximum skewness: 1.45532.
- Area with six layers: 100.000000%; zero-layer faces: 0 (0.00000000% area).
- Zero-layer centre range: None to None; mean None.
- Surface level 7, tail level 8, tip level 9, six requested layers; mesh controls: {'maxGlobalCells': 6000000, 'maxLocalCells': 6000000, 'nCellsBetweenLevels': 1, 'compact_refinement_boxes': {'tailBox': {'min': [0.87, -0.032, -0.032], 'max': [1.0, 0.032, 0.032]}, 'tipBox': {'min': [0.99, -0.008, -0.008], 'max': [1.005, 0.008, 0.008]}}}.

## 2. Method

Foundation 12 `foamRun/incompressibleFluid`, SST k-omega, `SIMPLE { consistent yes; }`. U uses `bounded Gauss linearUpwindV grad(U)`; k and omega use second-order `bounded Gauss limitedLinear 1` for both k and omega. Initial fields were mapped with `mapFields -consistent -mapMethod interpolate` from the independently converged 404k case. The archived convergence gates were not weakened.

## 3. Converged drag and grid trend

| Grid | Cells | Iteration | Total Cd | Pressure Cd | Viscous Cd | Deviation from Cd_ref |
|---|---:|---:|---:|---:|---:|---:|
| original-382k | 382,279 | 800 | 0.091811496 | 0.013889513 | 0.077921983 | 1.4060% |
| corrected-404k | 404,467 | 600 | 0.091734124 | 0.013815218 | 0.077918906 | 1.4890% |
| medium-836k | 835,814 | 1000 | 0.091320777 | 0.011392361 | 0.079928417 | 1.9330% |
| fine-1380k | 1,379,617 | 1000 | 0.091206551 | 0.010317542 | 0.080889009 | 2.0560% |
| OF12-production | 4,092,594 | 1200 | 0.095054785 | 0.012219209 | 0.082835576 | 2.0768% |

Monotonicity: `{"cd": false, "cd_pressure": false, "cd_viscous": false}`. Richardson/GCI: unavailable: engineering refinement family is non-uniform and the production scheme changed to second order; no formal observed order or GCI is claimed.

## 4. Wall resolution

y+ min/area-mean/max = 1.48153 / 24.6778 / 34.2274; area y+>100 = 0.00000000%; max on zero-layer faces = None; max on six-layer faces = 34.2274252564.

## 5. Reference field dataset

Four gzip CSV files plus `README.md` are in `ref_fields/`; total compressed CSV bytes 8,941,855 < 15 MiB. See `ref_fields/README.md` for coordinates, nondimensionalization, sampling error and SHA-256 values.

## 6. Limitations and error decision

Total Cd differs from the provisional Cd_ref by 2.0768%, which is <3%. The experimental uncertainty is not established and the Cp reference is not工况-matched; therefore this is not a physical-validation pass. The mother-profile STL is shared with the archived grid study and is not independently certified against the original SUBOFF offset table. Cf source is `solver_wallShearStress_field`; centreplane and wake values retain the sampling error stated in the dataset README.
