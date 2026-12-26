# FVM-NACA0012-VISC R3 — NACA0012 粘性翼型 (Re=6e6, α=10°) 求解器修正（接力 m35181）

**任务**: BENCH-FVM-NACA0012-VISC · mission 35243 · round 3（接力分支 agent/m35181，fast-forward 合入）
**结论**: **FAIL**（honest-FAIL；本轮修掉了内层线性求解鲁棒性这一层，但外层 segregated SIMPLE 在壁面分辨拉伸网格上仍不收敛，详见 §6）

---

## ① 案例介绍（问题 + ref 出处）

二维粘性不可压流绕 NACA0012 翼型，Re = 6×10⁶，攻角 α = 10°，检验高雷诺数边界层分辨
（SA RANS 闭式）与气动力提取。参考值沿用 R2 已核实的权威值（R2 已证明设计值
"A2FD (Adams et al. 2007)" 不可溯源、设计 Cd=0.0065 是 α=0° 量级）：

| 量 | 参考值 | 出处 |
|---|---|---|
| Cl | 1.0909 | NASA TMR 2D NACA0012 验证案例（SA，Re=6e6，M=0.15，α=10°，897×257 网格）；七代码 1.0891–1.1000 |
| Cd | 0.01231 | 同上；七代码 0.01225–0.01245 |

容差：Cl、Cd 相对误差 ≤ 5%（RANS 场收敛后末 50% 时间平均）。
几何/参数：NACA0012（t/c=12%），c=1.0，C 型网格，域 20×16，翼型于 (6,8)，
ρ=1.225，U∞=1.0，ν=2.0417×10⁻⁷，SA（freestream ratio 3.0）。

## ② 方法与实现

- 求解器：TensorFVM `BodyFittedSolver` 家族（collocated FVM + SIMPLE + Rhie–Chow），
  `mesh_type="c-grid"`，SA 模型，torch float64 CPU。
- **本轮修正（求解器核心，最小改动）**：c-grid 后端的求解器工厂由矩阵自由
  `BodyFittedSolver`（对角预条件 BiCGSTAB）改为 `SparseBodyFittedSolver`
  （装配稀疏 CSR + 重启 GMRES + 行 LU/粗网格预条件，且每次装配后与矩阵自由算子做
  2e-12 级一致性校验）。改动仅 `src/tensorfvm/backend_registry.py` 一行工厂引用。
- 回归测试：`tests/test_cgrid_sparse_pressure.py`（拉伸 NACA0012 C 网格上，经公共入口
  `SimpleSolver` 走一步，断言压力修正求解达到目标残差）。**修前失败**（c-grid 走矩阵自由
  后端，无 `linear_history`，AttributeError；且该网格外层发散），**修后通过**（已双向验证）。
- 兼容性：全部既有 c-grid 测试通过（test_body_fitted 27 passed/1 skipped；
  test_benchmark_airfoil + backend_registry 30 passed）。无 c-grid 测试依赖 autograd
  （sparse 后端拒梯度，已确认无影响）。

## ③ 参数表

| 参数 | 值 |
|---|---|
| 网格（本轮诊断/复现） | 64×32=2048、128×64=8192 格，法向指数拉伸 5（稳定）/12（发散） |
| Re / α | 6×10⁶ / 10° |
| 湍流模型 | Spalart–Allmaras（sa_freestream_ratio=3.0）；层流对照同参数 |
| 松弛 | 速度 0.5 / 压力 0.3 / 湍流 0.5；伪时间 0.1 |
| 收敛容差 | 1×10⁻⁶（连续/动量/不平衡/SA 残差最大值） |
| 内层线性求解 | 修前：对角预条件 BiCGSTAB（floor 1e-10）；修后：装配 CSR + 重启 GMRES + 行/粗网格预条件 |

## ④ 计算结果（对照表）

本轮**未获得收敛解**，故无有效 Cl/Cd 可对标；下表记录非收敛迭代值仅作留痕
（数字来自本机 128×64、拉伸 5、SA、30 次 SIMPLE 迭代，动量残差 0.7→1.74 未收敛）：

| 量 | 计算值（未收敛） | 参考值 | 相对误差 | <5%? |
|---|---|---|---|---|
| Cl | 10.495（无效） | 1.0909 | 857% | **否** |
| Cd | 4.098（无效） | 0.01231 | 32320% | **否** |

**未达标，honest-FAIL。** 内层求解修正本身已验证有效（§5 点 1），但外层不收敛使
气动力无意义。

## ⑤ 收敛性/敏感性（≥2 点）

1. **内层线性求解（本轮修复点，证据链完整）**：在 128×64 拉伸 12 网格上捕获真实
   压力修正算子（‖rhs‖=0.158，对角比 7.4×10²）：矩阵自由 BiCGSTAB 残差
   8e-2→1.3e-3 后**失稳回升至 3.2e-3**（相对残差 ~2×10⁻²，远高于 1e-10 目标）；
   同一算子上 sparse 后端 GMRES 10–14 次迭代达 **~1e-12**。即 R2 集群作业
   cj15601 的 "linear solve did not converge: residual 7.73e-08" 根因=拉伸网格上
   对角预条件 BiCGSTAB 停滞，本轮已修。
2. **外层 SIMPLE（未修复，本轮新证据）**：sparse 后端（内层已精确到 1e-12）下，
   拉伸 12 仍发散（动量残差 11→28→649→1.8×10⁴，4 次迭代）；拉伸 5 稳定但**停滞**
   （11→0.7，30 次迭代后回升 1.48–1.74）。层流/SA、α=10°/0°、block/标量动量求解
   均复现同一停滞 → 与湍流模型、攻角、内层精度无关，是 segregated SIMPLE 在
   高拉伸比网格上的外层不稳定性（R2 已证与松弛/伪时间无关，本轮补上"内层精确"
   这一排除项）。
3. **网格分辨率**：拉伸 5 下首格 y⁺ 48–342（128×64）/77–809（64×32），远未达
   规格 y⁺≤1；C 网格生成器沿 6–14 弦长射线做全域指数拉伸，无法逐射线控制首格
   高度（R2 diag_d 已证，本轮未改生成器）。

## ⑥ 失败模式、所需条件与工件

**失败模式（证据链）**：
1. 内层线性求解在拉伸网格停滞（R2 遗留）→ **本轮已修**（sparse 后端，回归测试覆盖）。
2. 外层 segregated SIMPLE 在 y⁺≤1 级拉伸网格上发散/停滞 → **未修**（本轮排除内层
   因素后确认是外层算法问题）。
3. C 网格生成器无法全域 y⁺≤1 → **未修**（需逐射线首格高度控制）。
4. 生态摩擦：本轮 4 个集群作业（cj15712/15715/15719/15720）全部因 stage_dir 路径
   语义失败（stage 解包到 `~/jobs/<jid>/repo`，命令里写本地工作树绝对路径 →
   Permission denied；写 `repo` → 作业工作目录不在 job 根 → No such file）。
   回传包亦未生成（donau 收单回传未落 fetch 目录），集群侧建议：stage_dir 作业
   回执注明解包路径与作业工作目录。

**下轮建议（按性价比排序）**：
(a) 外层改耦合/稳健化：压力-速度耦合求解（或 SIMPLEC/分数步），消除拉伸网格外层
    不稳定性——这是达标的关键路径；
(b) C 网格生成器加逐射线首格高度控制（按局部 u_tau 估计定 h1，使 y⁺≤1）；
(c) 远场 Dirichlet 加环量/势流修正（R2 已证域尺寸敏感性 Cl 0.50–0.92）。

**工件**：
- `src/tensorfvm/backend_registry.py`（c-grid → SparseBodyFittedSolver，一行）
- `tests/test_cgrid_sparse_pressure.py`（回归测试，修前失败/修后通过，已双向验证）
- `benchmarks/FVM-NACA0012-VISC/verdict.json`（FAIL，含 fix_this_round 与 failure_reason）
- 复现：`PYTHONPATH=$PWD/src python benchmarks/FVM-NACA0012-VISC/run.py --Re 6e6
  --alpha 10 --nx 128 --ny 64 --max-iterations 30 --body-fitted-stretching 5`
