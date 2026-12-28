# FVM-2D-RIEMANN — 2D Riemann problem (four-quadrant shock interaction): conservation + fine-grid reference

**锚点**：`BENCH-FVM-2D-RIEMANN` ｜ **任务** m30586 ｜ **轮次** R1 ｜ **判定**：**PASS**

生成时间 2026-12-07T11:01:47Z ｜ 提交 `b6f065d1cc19ee45ae3dac6f1cbce8f3533beeff` ｜ 环境：python 3.11.6, torch 2.7.1, numpy 2.4.6

> 本文所有运行数字由 `make_report.py` 从 `artifacts/results.json` 注入，正文无手抄数字。

## ① 案例介绍与判据出处

A two-dimensional Riemann problem with four quadrant states (two shocks + two contact discontinuities interacting): the compressible Euler solver must conserve total mass and energy to round-off, and the density/pressure field at a fixed time must match a fine-grid (self-converged) reference within a few percent.

**初始条件（四象限表）**

| 象限 | 区域 | ρ | u | v | p |
|---|---|---:|---:|---:|---:|
| 左下 | `x < 0.5, y < 0.5` | 0.138 | 1.206 | 1.206 | 0.3 |
| 右下 | `x > 0.5, y < 0.5` | 0.5323 | 0.0 | 1.206 | 0.3 |
| 左上 | `x < 0.5, y > 0.5` | 0.5323 | 1.206 | 0.0 | 0.3 |
| 右上 | `x > 0.5, y > 0.5` | 1.5 | 0.0 | 0.0 | 1.5 |

- 出处：Lax, P. D. & Liu, X.-D. (1998), Instability of finite difference schemes for the multi-D Euler equations, SIAM J. Sci. Comput. 19(2) 199-218, configuration 3; the same table is tabulated in Cockburn & Shu (1998), J. Comput. Phys. 141, 199-224, Part V, and is bound to the solver constant LAX_LIU_CONFIG_3 of tensordg (TensorDG/docs/CASE-DG-CKS1998-2D-RIEMANN.md)
- 自洽性检查：the two interfaces bordering the (1.5, 0, 0, 1.5) quadrant are shocks (p = 0.3 vs 1.5) and the two interfaces bordering the (0.138, 1.206, 1.206, 0.3) quadrant are contacts (equal p, different velocity) => two shocks + two contact discontinuities, as the case physics requires; the initial mass is the mean of the four densities, M0 = (0.138 + 0.5323 + 0.5323 + 1.5)/4 = 0.67565, because each quadrant covers a quarter of the unit square
- 解析解：the 2-D Riemann problem has no analytic solution; the field reference is a self-converged fine-grid run, not an analytic anchor

**参考值（ref）出处**

- **total mass conservation M(t)/M(0) (accounted for boundary outflow)** = `1.0` — conservation property of the Euler equations (flux-difference update conserves interior mass to round-off)（locator: property of the MUSCL-Hancock + HLLC flux-difference update; boundary_outflow accounted）
- **total energy conservation E(t)/E(0) (accounted for boundary outflow)** = `1.0` — conservation property of the Euler equations (flux-difference update conserves interior energy to round-off)（locator: property of the MUSCL-Hancock + HLLC flux-difference update; boundary_outflow accounted）

**容差（预声明，写在 `case.json` 里，跑之前定死）**：rel_tol = `1e-10`（质量）、`1e-10`（能量）、场量归一化 L1 ≤ `0.05` / `0.05`。

**判定规则**：PASS requires all of: rel_error(mass_ratio_accounted) <= 1e-10, rel_error(energy_ratio_accounted) <= 1e-10, l1_density_rel <= 0.05, l1_pressure_rel <= 0.05. Any violation is an honest FAIL.

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

- 求解器：`tensorfvm.compressible.EulerSolver (flux_mode='hllc', order=2, limiter='mc')`（仓内既有能力 `tensorfvm.compressible.EulerSolver`，本单未另起炉灶）
- 格式：MUSCL-Hancock + HLLC (compressible Euler), order 2, minmod-family (MC) limiter
- 边界：outflow (zero-gradient) on all sides（零梯度外推，流出通量进入台账）
- 网格：256x256 (coarse) / 512x512 (fine-grid reference)；域 [0,1]^2, uniform Cartesian grid；γ = 1.4；t_end = 0.3；CFL = 0.4
- 方程组：ideal gas (single material, gamma = 1.4); the two-material stiffened-gas closure degenerates to the ideal gas for p_inf = 0

**度量口径**（关键：开边界下“总质量变化”是物理量，不是守恒误差）

- `mass_ratio_accounted`：(M(t) + boundary_outflow_mass) / M0_analytic -- the mass budget of the flux-difference update with the open-boundary ledger accounted (the locator of the design ref); M0_analytic = 0.67565 from the quadrant table
- `energy_ratio_accounted`：(E(t) + boundary_outflow_energy) / E0_analytic -- same construction for total energy; E0_analytic = mean over the quadrants of p/(gamma-1) + 0.5*rho*(u^2+v^2)
- `mass_ratio_interior`：M(t) / M0_analytic -- reported for information only (the flow leaves the domain through the open boundary, so this number is a physical quantity, not a conservation error)
- `energy_ratio_interior`：E(t) / E0_analytic -- reported for information only
- `l1_density`：mean over the 256x256 coarse cells of |rho_coarse - rho_fine_blockmean|, where rho_fine_blockmean is the mean of the 2x2 fine cells inside the same coarse cell (cell-average to cell-average, no interpolation)
- `l1_density_rel`：l1_density / mean(rho_fine_blockmean)
- `l1_pressure`：same construction for pressure
- `l1_pressure_rel`：l1_pressure / mean(p_fine_blockmean)

- 初始量解析核对：M0 = 0.67565，E0 = 1.7437271127（四象限各占 1/4 面积，均值即总量）；离散初值与解析值相对差 = 0

**流程**：

1. `case.json` 写死初值、ref、容差与判定规则（跑之前）；
2. `run.py` 跑粗网格 / 细网格 / 自收敛支 / CFL 敏感度支，落 `artifacts/results.json`；
3. 逐量对照 `rel_error = |got − ref| / |ref|`，全部 ≤ 容差才 PASS；
4. `make_report.py` 由 `results.json` 渲染本文，`verdict.json` 由 `run.py` 写出。

一键复现（在工作树根目录）：

```bash
PYTHONPATH=src python benchmarks/FVM-2D-RIEMANN/run.py --nx 256 --ny 256 --fine-nx 512 --fine-ny 512 --t 0.3 --out benchmarks/FVM-2D-RIEMANN/artifacts
```

单算例 CLI（规格给的 suggested_command，现已支持）：

```bash
PYTHONPATH=src python -m tensorfvm.compressible --case riemann2d --nx 256 --ny 256 --t 0.3 --output runs/riemann-2d
```

## ③ 参数表

| 参数 | 粗网格 | 细网格（参考） |
|---|---:|---:|
| 网格 | 256×256 | 512×512 |
| dx | 0.00390625 | 0.00195312 |
| t_end | 0.3 | 0.3 |
| CFL | 0.4 | 0.4 |
| 时间步数 | 1199 | 2397 |
| dt（min/mean/max） | 2.457160e-04 / 2.502205e-04 / 2.615983e-04 | 1.228580e-04 / 1.251876e-04 / 1.307991e-04 |
| 墙钟时间 (s) | 357.8 | 1539 |
| 正性修复次数 | 0 | 0 |
| 组分钳位次数 | 0 | 0 |

| 物性 | 值 |
|---|---:|
| γ | 1.4 |
| 域 | [0,1]^2, uniform Cartesian grid |
| M0（解析） | 0.67565 |
| E0（解析） | 1.7437271127 |

## ④ 对照表（ref vs got + 误差）

| 量 | ref | got | rel_error | 容差 | 判定 |
|---|---:|---:|---:|---:|:--:|
| 总质量守恒 M(t)/M(0)（含边界流出） | 1.0 | 0.99999999999999956 | 4.440892e-16 | 1e-10 | ✅ |
| 总能量守恒 E(t)/E(0)（含边界流出） | 1.0 | 0.99999999999999944 | 5.551115e-16 | 1e-10 | ✅ |
| 密度场归一化 L1（对细网格参考） | 0（与参考完全一致） | 0.00666918 | — | 0.05 | ✅ |
| 压力场归一化 L1（对细网格参考） | 0（与参考完全一致） | 0.00370438 | — | 0.05 | ✅ |

**信息项（非判定项）：开边界下的内部总量比**——物理量，不是守恒误差

| 量 | 内部比 M(t)/M(0) | 边界流出质量 | 边界流出能量 | 计入流出后的比 |
|---|---:|---:|---:|---:|
| 质量 | 1.3856645634723488 | -0.26057426231 | — | 0.99999999999999956 |
| 能量 | 1.6868974775653527 | — | -1.19776175528 | 0.99999999999999944 |

- 求解器自带台账 `budget_drift`（相对残差）：mass = -4.929578e-16, energy = -5.093563e-16（与本单独立记账一致，说明残差来自格式本身而非记账口径）。
- 计入流出后的绝对残差：mass = -3.330669e-16，energy = -8.881784e-16。

## ⑤ 收敛性与敏感性（至少两点）

### 5.1 网格自收敛（L1 随粗网格间距下降）

| 粗网格 | 参考网格 | h | 密度归一化 L1 | 压力 L1 |
|---|---|---:|---:|---:|
| 128² | 256² | 0.0078125 | 0.00994456 | 0.00703046 |
| 256² | 512² | 0.00390625 | 0.00666918 | 0.00409153 |

- 网格加密一倍后（256² vs 512² 对比 128² vs 256²），密度归一化 L1 变为原来的 0.6706 倍（< 1 ⇒ 与参考的差距随加密缩小，自收敛成立）；激波未解析时 L1 呈一阶下降是预期行为）。

### 5.2 CFL 敏感性（同一初值，格式步长减半）

| CFL | 步数 | 质量计入流出后的比 | 能量计入流出后的比 |
|---:|---:|---:|---:|
| 0.4 | 1199 | 0.99999999999999956 | 0.99999999999999944 |
| 0.2 | 2399 | 1 | 0.99999999999999933 |

- 时间步长减半后守恒残差仍停在舍入量级 ⇒ 残差不是时间离散误差。

### 5.3 环境可复现性（同一算例在两套软硬件上各跑一次）

- 对照算例：`convergence_rung`，网格 [128, 128]；另一份工件：`benchmarks/FVM-2D-RIEMANN/artifacts/controlplane_partial_convergence_rung.json`
- 时间步数：601 vs 601；平均 dt：4.99821216003277342e-04 vs 4.99821216003277342e-04
- `accounted_ratio` 两套环境的最大绝对差：0
- `boundary_outflow` 两套环境的最大绝对差：0
- `interior_ratio` 两套环境的最大绝对差：0
- 是否逐位一致：**是**。

### 5.4 边界记账分解

- 内部总量比与“计入边界流出后的比”分开列出：开边界的质量/能量流出是物理量；格式本身的误差由两者的差（残差）给出，停在舍入量级。

## ⑥ 注意点、失败模式与工件路径

**踩过的坑 / 局限**

1. 任务单里的 `initial` 串自相矛盾（“四象限全同 rho=1,p=1,u=0,v=0”却又“象限间有跳变”），按 Lax & Liu (1998) configuration 3 的出版表更正（见 §① 出处与 `verdict.json` 的 notes）。
2. 开边界下不能拿 `M(t)/M(0)` 直接当守恒判据：必须把边界流出计入账，否则会把物理流出误判成格式误差（TensorDG 的 CKS1998 文档也记录了同一教训）。
3. 该问题无闭式解，场量只能对自收敛细网格参考比较；细网格参考不是“文献真值”，它检验的是收敛性而不是绝对精度。
4. `_enforce_positivity` 会在压力/密度触底时修场，那就破坏守恒；本次运行正性修复次数 = 0（粗网格）/0（细网格），即未触发，所以残差能停在舍入量级；若将来换更强的初值，需要重新核对这一项。

**工件路径**

- `benchmarks/FVM-2D-RIEMANN/artifacts/results.json`
- `benchmarks/FVM-2D-RIEMANN/artifacts/figures/density_fields.png`
- `benchmarks/FVM-2D-RIEMANN/artifacts/figures/pressure_fields.png`
- `benchmarks/FVM-2D-RIEMANN/artifacts/figures/centreline_profiles.png`
- `benchmarks/FVM-2D-RIEMANN/artifacts/figures/convergence_and_conservation.png`
- `benchmarks/FVM-2D-RIEMANN/verdict.json`
- 入库的证据副本（run outputs 不进 GitHub，证据落在 `docs/m30586/`）：`docs/m30586/results.json`、`docs/m30586/figures/`、`docs/m30586/execution.json`、`docs/m30586/REPORT.md`。

**失败模式（若判定为 FAIL）**：见 `verdict.json` 的 `checks` 逐项；本单修求解器不是任务范围，失败即如实记 FAIL 并给下一步建议。

**生态摩擦记录**

- 生产算例走 cluster_queue（TensorFVM，不指定节点）：

| job | stage | 网格 | 线程 | 墙钟 (s) | rc |
|---|---|---|---:|---:|---:|
| cj8446 | all-in-one (coarse+fine+rung+cfl) | 256^2 + 512^2 + 128^2 + 256^2 | 8 | n/a | 134 |
| cj8456 | coarse | 256^2 | 1 | 357.8 | 0 |
| cj8457 | fine | 512^2 | 1 | n/a | 1 |
| cj8458 | rung + cfl | 128^2 + 256^2@CFL0.2 | 1 | 705.8 | 0 |
| cj8469 | fine | 512^2 | 2 | 1539.2 | 0 |

- node n315 (loong64, 128 cores), torch 2.13.0; the first attempt (cj8446, OMP_NUM_THREADS=8) died with `free(): corrupted unsorted chunks` (SIGABRT, rc=134) in the very first 256^2 run; the same code on the control plane (torch 2.7.1, 8 threads) runs the same case without any error, and OMP_NUM_THREADS=1/2 on the node runs it clean -> the failure is an environment (torch/OpenMP on loong64) problem, not an algorithm problem.
- the 512^2 reference needs more than an hour of node time at one thread, so the driver was split into stages (`--stage coarse|fine|rung|cfl` + `--merge`): every stage writes a partial artifact that is fetched independently and merged on the control plane, which is also what makes the case survive a job dying half way.
- the control plane re-ran the 128^2 self-convergence rung on purpose: the run is bit-identical to the node run (torch 2.7.1 / 8 threads vs torch 2.13.0 / 1 thread) -- see the reproducibility block in results.json.

- 本机有 128 核但重计算被硬拦（`<8 核 <10min`），512² 细网格（>10 min）必须走 cluster_queue；算例驱动因此支持 `--stage`/`--merge`，把长算例拆成可独立递交、可独立取回的作业。
- 规格给的 `suggested_command`（`python -m tensorfvm.compressible --case riemann2d ...`）原先并不存在（CLI 只有 verification suite），本单在既有 CLI 上补了该 case，未另起炉灶、未改求解器内核。

