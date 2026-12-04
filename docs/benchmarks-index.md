## 最新：CASE-LAX 算例池注册（Lax 1954 激波管进标准验证腿）

[CASE-LAX/report.md](CASE-LAX/report.md)：Lax 激波管此前只有独立脚本（`docs/lax-shock-tube`），
`python -m tensorfvm.compressible --legs` 不认识它 = 算例存在但不在池里。本单把它注册为
`verification.leg_lax` + `figures.fig_lax`，与 sod/interface/rm/bubble/vortex/forward_step
同驱动、同工件格式、同 verdict 契约，CLI 可直接 `--legs lax`；`tests/test_compressible_lax_leg.py`
（quick 200/400，~35 s）把「<2% 验收 + 参考自证 + 波面序」钉进 CI。判定网格 nx=200/400/800 全绿：
L1ρ 1.943%→1.015%→0.631%，平台 p*/u*/ρ*_L/ρ*_R 误差 ≤0.001%，三波面位置误差 ≤0.082%；
参考由两套互不共享代码的精确解互证（9.0e-16）+ 右激波 Rankine–Hugoniot 残差 1.4e-16 审计。
跨入口复现：与独立脚本的 L1 逐位一致（Δ=0），即注册未改变数值、只改变了可达性。

# TensorFVM benchmark 总览

## 最新：开源 FVM 技术盘点波（30 仓注册表 + 8 条 GAP-FVM 锚点 + Sod 外部锚实测）

[盘点报告](oss-inventory-fvm/README.md)：第 1 轮功能点全扫。30 个开源 FVM 项目分三档（T1 可即采 8 /
T2 参考 17 / T3 语境 5），元数据（stars/licence/最近 push）21 仓由 GitHub API 实测、9 仓主仓不在 GitHub
则明示留空；8 条缺口锚点（AMR / 隐式推进 / 低马赫预条件 / MRF-AMI / 并行域分解 / AMG-Krylov /
组分燃烧 / 辐射）每条都附本仓 grep 反证与机器可裁判据。同场用独立 NumPy 精确 Riemann 解（先自检复现
Sod 1978 星状态值 <0.01%）实测可压基线：nx=400 二阶 HLLC 的 p*/u*/ρ*_L/ρ*_R 误差 0.004/0.009/0.009/0.002%，
四道波位置误差 ≤1.16 单元，观测阶 0.96/0.87。`pytest tests/test_oss_inventory_fvm.py` 13 项门禁防
「手抄数字/缺证据路径/外部锚自证」。

## 最新：热对流验证面（Rayleigh-Benard 起振 + Nu(Ra) 标度律，FVM 首个热验证闭环）

[热对流验证面](thermal-convection/README.md)：给 FVM 补上"零热验证"空白，两条主线分开证——
**起振**用导热态的线性稳定性（法向模 `exp(ikx+σt)` → 铅笔 `L q = σ M q`，`A²` 由完整二阶差分算子相乘，
刚壁涡量进入双调和模板）机器判定：刚性板 `Ra_c = 1704.61`（对 1707.762 偏 0.18%）、自由板
`Ra_c = 657.27`（对闭式解 27π⁴/4 偏 0.037%），网格族 32/48/64 二阶收敛；**输运**用
`thermal_walls="plates"` 的 MAC 求解器跑 `Ra = 1e4…1e7`，`Nu = 2.412/4.474/7.794/14.36`（与前人 2D 值同量级），
稳态能量守恒（两板热流独立测量）残差 `8.3e-11`（判据 1e-8），网格加密 `Ra=1e5` 48→64 单元仅 0.54%
（判据 2%）。诚实 FAIL：`Nu ∝ Ra^(1/3)` 的字面判据不达标——总热流指数 `0.257`（偏 23%），
而经典 Malkus/Howard 律所属的**对流超额** `Nu-1` 指数为 `0.322`（偏 3.4%），两个数都进台账不隐藏；
结论是 `Ra ≤ 1e7`、`Pr = 0.71` 的二维盒里总热流指数达不到 1/3，判据应改写为 `Nu-1` 或改用 GL 型预测。
另修一处平台缺陷：`tensorfvm.internal_flow.mac` 新增 `thermal_walls`（默认 `sides` 不变），
让上下板 Dirichlet 温度可取，de Vahl Davis 既有验证面回归测试钉住未受影响。

## 最新：几何 VOF 界面追踪三基准（Zalesak / 单涡拉伸-回转 / 对角阶跃收敛阶）

[索引](vof-interface-tracking/README.md)：为 PLIC 几何 VOF 补三件此前缺的验证面——
**形状**（`α=0.5` 等值面积，而不是通量形式下恒等的体积）、**不可逆损伤**（拉伸-回转）、
**多维收敛阶**（方向分裂主导的对角阶跃）。三项判据机器裁定全绿：
等值面积漂移 0.02 %（n=128，判据 2 %）、单涡 2T 质量漂移 6.2e-15（判据 0.1 %）、
单步质量残差 1.0e-15（判据 1e-12）、对角 L1 阶 1.14（门限 0.95）；同场同边界的一阶
donor cell 基线分别为 47 %/4.5e-3/0.45 阶。同时发现既有 `vof_rotation.zalesak_disk`
切的是整条竖带（面积少 26 %），本模块改用经典开槽几何并用回归测试钉住差异（旧函数未改）。
单涡回转后相对 L1 仍为 22.9 % 且衰减缓慢，如实登记为能力上限。

## 最新：壁律对外主张的 HEAD 复算 + 「冻结生产者源码」门禁

[陈旧性审计的后续落地](verification-archived-source-staleness/README.md)：在 HEAD 上离线重跑
`verification-wall-law-reference` 的生产者，对数区 50≤y+≤200 的 550 个参考点两项判据逐位复现
（L2 1.938664%、L∞ 2.530206%，均 <3%，归档 `report.md` 逐字节相同，详见该案例 `REFRESH.md`），
随后把 HEAD 生产者冻结进 `source-snapshot/`；该对外主张案例从陈旧清单退役（stale 19→18、
对外主张 16→15）。同单把「归档必须冻结生产者源码」升级为机器门禁：19 个案例/253 条生产者绑定
以 `known_unfrozen_cases` 显式接受，新增违规红、已修好仍挂账亦红（棘轮双向）。

## Hysing 工况二的参考解、单位与复现

入口覆盖独立速度与轮廓参考、网格和压力单位换算，以及守恒初值敏感性。 [Hysing 工况二案例与数据](GAP-FVM-TWOPHASE/README.md#hysing-工况二的参考解单位与复现)

## 最新：二维单气泡上升（两相 VOF/PLIC 第二刀）

[气泡上升基准](bubble-rise-2d/report.md)：把 D10 的几何 PLIC 界面输运接进两相求解器，
并在 Eo = 1.23 / M = 2.63e-11（水-空气 3 mm 对应点）上做三网格（12/16/20 单元每直径）
终端速度 / 形状带 / 守恒 / 收敛基准。为使基准有物理意义，本单先修两处求解器缺陷：
投影预测步缺对流项（等价于积分 Stokes 平衡），以及增量投影在 `pressure_form="total"`
下无法承载静水头（均匀液池自由落体，测试可复现）。结果：体积守恒最坏单步 ~1e-14、
形状带与几何验证通过；终端速度仍低于 Fan–Tsuchiya 关联式（约 -50%），
控制实验把缺口归因于轻相寄生电流与二维侧向约束，按诚实纪律记 FAIL。

## 最新：归档证据的源码陈旧性审计

[审计与门禁](verification-archived-source-staleness/README.md)：把“归档证据绑定的生产者源码
是否仍是当前工作树”变成可复算判据。53 个含源码绑定的案例、1378 条 SHA-256 绑定中
**1275 fresh / 102 changed / 1 missing**，19 个案例陈旧（其中 16 个被本页引用）。
陈旧集中在**未冻结源码快照的遗留验证套件**（`verification-benchmarks`/`-dfg`/`-engineering`/
`-gpu`/`-extended`/`-sa-*`/`-cylinder3900-*`）与共享模块 `solver.py`；
采用 `source_snapshot_root` 的近期案例全部 fresh。唯一 missing 为
`verification-gmsh-controls` 记录的 `scale-1.msh` 未入库。新陈旧案例会红（棘轮），
11 例新测试 + 27 例相关回归通过。**本审计不重算流场**，对“当前 HEAD 上这些数字是否仍成立”
无结论；16 个对外主张案例的复算/补快照列为下一步。

## 最新：薄层/四面体接口黏性算子的耗散性包络

[薄层耗散性审计](verification-thin-layer-viscous-passivity/README.md)：偿还
`verification-native-solver-audit` 中「优先检查三角化薄层/四面体接口」一项。
四族网格（Kuhn 四面体、棱柱四边形面、棱柱三角面、六面体三角面）× 长宽比 1–50 ×
横向剪切 0–0.8 共 140 个确定性网格上，默认 `over-relaxed` 修正 **140/140 无源**；
`none` 与 `minimum` 在高长宽比界面制造能量（最差分别为 44.6% 与 25.9%，
最差配置 `λ_min=-2.07769`），且 `minimum` **不存在**可修复的阻尼值；`over-relaxed`
安全阻尼下界 `η*≈0.1015`，而阻尼对仿射牵引精确性无代价（≤5.7e−14）。
真实 9,068 单元 SUBOFF 网格的 `−0.2458` 见证未复现（本 checkout 不含 `.msh` 且无 `gmsh`），
该项仍为 `WITHHELD`。21 项测试通过。

## 最新：四项后续求解器问题

[四项问题、修复与原始证据](verification-native-solver-audit/README.md)：
确认混合网格黏性算子存在离散增能方向（未修复）；修正速度松弛系数改变稳态解、
中断后的壁面牵引滞后、失败线性候选覆盖状态三项问题。48 项相关测试通过。
SUBOFF 新启动试验仍未通过压力线性残差门槛，0 个接受步，**没有物理精度资格**。
下面的 Cp/Cd 数字属于先前版本的历史失败场。

## 前一轮：确认并修正 SIMPLE 压力响应不一致

[修复前后回归及 SUBOFF 复测](verification-simple-pressure-response/README.md)：
冻结系数并关闭压力松弛后，旧压力修正与单元速度重构不匹配；修正后两个回归
重构散度降至约 1e−15，32 项测试通过。SUBOFF 同设置仍在第 2 步触发保护，
最大速度反而升至 29.35U；**不能宣称已解决失稳或达到 3% 精度**。

## 前一轮：SIMPLE + SST + 壁面函数

[实现、验证与 SUBOFF 实际诊断](verification-suboff-simple-sst-wall/README.md)：
独立 SIMPLE 分离式求解已接入 SST-2003 和 Spalding 壁面函数，42 项测试通过；
小通道原方程收敛通过。9,068 单元 SUBOFF 已走完一次 SST 更新，随后仍触发速度保护。
主诊断 Cp 偏差 1,485.52%、Cd 偏差 6,154.57%，均为未收敛场偏差，**未达标**。
报告含网格、原始流场、实验曲线、y+ 与力分解。以下全耦合结果为上一轮历史对照。

## SUBOFF 主验收目标：表面 Cp 与总阻力 Cd

以匹配实验工况的 **Cp 测点曲线相对 L2 <3%**、**总 Cd 相对误差 <3%** 为主目标。
已完成[匹配物理工况的诊断与参考对照](verification-suboff-physical-baseline/README.md)：
9,068 单元，两个二阶工况均在第 2 个动量步触发速度保护，尚未完成 SST 外迭代。
保留的失败场 Cp 曲线偏差 **3,422.59%**、总 Cd 偏差 **13,947.08%**；
这些是未收敛场的诊断偏差，**不是收敛解精度，也未达到 3%**。
报告已有真实网格、压力/速度场、测点曲线、力分解及残差。50 项针对性测试通过，
另生成同壁面几何的 15,419 单元、20 层近壁对照网格；该网格尚无流场资格。
下述制造解的全域/壁邻/尾区压力误差不能作为 Cp 或 Cd 误差。
制造解继续用于数值诊断；[当前开发口径](fvm-accuracy-development/README.md#primary-suboff-acceptance-surface-cp-and-total-cd)
与[实验验收定义](../benchmarks/suboff_aff1_validation.json)明确区分各项资格。

## 最新 SUBOFF 同网格黏性重构试验：局部精度失败

[完整对照报告](verification-native-suboff-mms/cubic-viscosity-report.md)：9,068 单元上
三次黏性重构降低了局部截断残差，但完整压力误差恶化：全域 0.7465% → 0.8617%，
壁邻 11.51% → 20.66%，固定尾区 27.87% → 102.04%。15 步收敛、原 19/19 项
审核通过不能授予局部资格，三次选项仅作实验，不作为推荐配置。
新增四个固定区域各自严格低于 3% 的自动验收，原二次和新三次均失败。
61 项针对性检查通过；报告含统一色标原场、真实网格、压力曲线、能量诊断和失败证据。
不增加物理合格案例计数；下一步检查混合网格上的压力耦合与误差放大。

## 最新 SUBOFF 单域网格对照

[尾部过渡与完整流场报告](verification-native-suboff-mms/tail-transition-report.md)：
固定艇体表面和结构化层，6,085 → 9,068 单元。新流场 15 步收敛、独立审核
19/19 通过；近艇压力 L2 33.49% → 4.94%，壁邻 21.88% → 11.51%。
全域压力 L2 0.7465%，局部相对误差仍未全面低于 3%；不构成真实湍流 SUBOFF 合格案例。
另有 26,570 单元几何对照、失败初值/排序记录、网格和实际场图，未提高正式物理合格计数。

## Overset 与后续 FVM–LBM 耦合

新增 [开发接口约定](overset-development/README.md)：贴体局部网格与笛卡尔背景，
分别保留 ACTIVE / HOLE / FRINGE。三维球壳连接使用真实控制体定位及
实体外安全 donor；SUBOFF 的实体切孔尚需单独适配。

[非匹配共同平面通量验证](verification-overset-flux/report.md) 的三级
通量密度误差为 1.1891% / 0.3189% / 0.0806%，积分平衡在舍入量级。
该算子尚未接入 overset 压力求解，不能据此认定完整 NS 耦合守恒。
[三维球壳 overset 验证](verification-overset3d/publication-report.md) 最细双向插值误差
为 0.1012% / 0.0807%，三级误差下降，包含真实网格图和独立原场审核。
SI 宏观量、LBM 单位/压力参考及时间插值已有接口，真实联合流动尚未执行。


## 新增三维贴体 Re3900 开发案例

[匹配参考域报告](verification-cylinder3900-body-fitted-primary/report.md)
使用真正三维贴体控制体、周期展向和 WALE。6,144 控制体、300 步
通过短时守恒/稳定性检查；最大 y+=16.24、记录仅 0.6D/U，
尚未通过壁面分辨率、长期统计及 3% 物理门，不增加正式合格计数。
提供真实网格、压力/速度云图、Cp、力历史、DNS 标量对照及 PDF。
原先不同远场设置的[启动案例](verification-cylinder3900-body-fitted/report.md)
单独保留，不能混作同一工况的网格收敛数据。

[贴壁加密和实际成本报告](verification-cylinder3900-wall-refinement/report.md)
新增八个真实网格预检（最大589,824控制体，未构建压力矩阵），以及
6,144/24,576控制体同时间步的50步启动计算。两档守恒审计通过，
壁面分辨率与长期统计仍未达标；记录LU内存、时间步约束与谱分辨率修复。

## 三段翼官方实验对照：仍未达标

[HLPW4 原始实验与实际计算对照](verification-30p30n-hlpw4-diagnostic/hlpw-report.md)
包括三段几何、三组表面 Cp、实际压力/速度云图、逐测点 CSV 及 PDF。
Re9M、8.1°，53,490 控制体、70 个完成迭代：Cl=2.47063，
实验 Cl=3.1354，差21.20%；残差未收敛，14 个压力测点不能无歧义配准。
这是一阶启动诊断，尚未达到完整二阶格式，不能作为3%达标结果。
官方 STEP 真曲线替换采样直连几何正在独立推进，旧生产证据保留。

[真实 CAD 几何对照](verification-30p30n-cad-geometry/CAD-MESH-SCOPE.txt)
已生成15,004个三角单元，壁节点独立核验贴合官方STEP曲线；
它没有边界层或流动精度资格。CAD hybrid 在真实凹槽处的失败另有审计，
没有将此几何对照替代成已达标的 Re9M 流场。

## 已发布的正式解析验证

| 物理问题 | 正式计算矩阵 | 已验证内容 | 报告 |
|---|---|---|---|
| Poiseuille 层流通道 | 36×12、72×24、144×48 | 速度、压力梯度/曲线、壁面剪切、质量/力平衡 | [原始共性报告](verification-benchmarks/report.md) |
| Taylor–Green 涡衰减 | 空间32²/48²/64²；固定32²的3档时间步；z=4 | 速度、压力、空间/时间约二阶、逐步质量/动量/能量；3组BGK对照 | [原始共性报告](verification-benchmarks/report.md) |
| **三维 ABC/Beltrami 涡衰减** | **24³、32³、48³** | 真正三维的非线性压力平衡、速度/压力误差、空间约二阶、逐步守恒 | [新增报告](verification-extended/report.md) |
| **带平均流的对流剪切波** | **16²/24²/32²，z=4** | 输运相位与衰减、非零平均动量、零压力动态尺度误差；32²/64² BGK对照 | [新增报告](verification-extended/report.md) |

新增 [贴体环形管](verification-engineering/report.md)：16,384 / 65,536 / 262,144 个完整矩阵未知量，速度二阶收敛，全部严格 <3%。该问题为三维充分发展流的二维截面约化。

新增 [完整贴体曲壁 SIMPLE](verification-simple-gpu/report.md)：32×16、64×32、128×64、256×128，实际求解两个速度分量与压力；最细32,768控制体/98,304主要未知量，速度L2 0.037391%、压力L2 0.029793%，四级误差全部严格小于3%，独立原场验收通过。含非正交曲壁及连续 NS 体力制造解，不能外推无体力弯管工程验证。

以上共22个正式 FVM 运行、5个实际 TensorLBM BGK 物理对照。
各正式配置全部声明物理误差严格 <3%，另有独立逐步 NumPy 原场审计。
ABC最细速度/压力 L2 误差为0.001427%/0.424980%。
剪切波32²的单独输运分量误差为FVM 0.225186%、BGK 0.332209%。
新增详细数据和同网格比较：[结果表 PDF](verification-extended/results-tables.pdf)。

## 已保留的失败与诊断

- 单次 SIMPLE 迭代的通道、16² Taylor–Green 压力、16³ ABC 压力负控制：均明确拒绝。
- 128² Taylor–Green 非线性候选失败：[完整复现证据](verification-benchmarks-failed-n128/README.md)。
- DFG Re20 圆柱64×24：SIMPLE残差收敛，但阻力误差约13.36%，未获3%物理资格。
  [圆柱原场与诊断报告](verification-dfg/report.md)；增加升力/前后压力差门及真实压力/黏性牵引和质量面通量证据。
  已提供三网格共性入口，尚未完成该入口的全部细化计算，不能称圆柱已网格收敛。

## 专项数值验证与工程范围

相容压力投影、周期MAC动量/能量、变黏度应力制造解已有专项归档，
它们的资格不能自动赋予其他几何/边界案例。
NACA0012、DFG其他网格、SA平板、Re3900 URANS和30P30N仍按各自历史审查状态处理。
当前尚未发布达标的SUBOFF、自由液面、移动体或上浮破冰流体benchmark。

复现入口与模块约定：[共性工作流](benchmark-workflow.md)。

## GPU、壁面函数与湍流推进

[实际 CPU/CUDA 重复计时和场一致性](verification-gpu/report.md)：RTX 3090，10 项，完整预热后三次计时；最大环形网格约 7.29 倍，小网格存在减速。
[壁面公开关联曲线](verification-wall-law-reference/report.md)在指定对数区通过；完整壁面函数 RANS 尚未认证。
[SA 1800 次迭代严格诊断](verification-sa-diagnostic/report.md)摩阻误差 7.22%，未收敛。
[完整推进路线与复现](engineering-gpu-roadmap.md)。

## 完整 SIMPLE 与案例优先验证

[共性入口、算法范围与复现](full-simple-gpu-workflow.md)；[完整曲壁/稳态 SA 报告](verification-simple-gpu/report.md)。新可选稀疏后端实际 CPU/CUDA 一致性通过，包括原 128×112 五步失败配置的 [独立复核](verification-sparse-sa-consistency/report.md)。复核是单次正确性检查，不是重复性能资格。原默认后端与原失败记录保留。

SA64×56现在78步达到稳态，但经验平均Cf误差6.61%，仍不合格；[网格加密报告（两级CPU、最细级CUDA）](verification-sa-refinement/report.md)另行检查分辨率与物理误差。首层贴壁 SA、完整壁面函数 RANS 与匹配公开湍流数据是不同验收范围。GPU作为兼顾验证；主任务是物理误差、网格收敛和边界/方程残差。

SA三网格（64×56 CPU、128×112 CPU、256×224 CUDA）全部达到稳态门，但经验摩阻误差分别6.614%/5.894%/5.059%，均未达到3%，不增加正式合格计数。最细网格57,344控制体/229,376未知量，最大首层y+=0.736；Cf相邻网格变化没有持续减小，不能宣称渐近网格收敛或直接归因于模型误差。

## 圆柱与翼型三网格实际验证

新增统一入口 `tensorfvm.verification.external_flow`，通过共性 Metric/evaluate/save_run 保存真实流场、面质量通量、压力/黏性牵引和全部线性残差。CPU 可选稀疏直接解，CUDA保留Torch Krylov；离散方程相同。回归测试比较两个CPU后端实际五步场。

- [DFG Re20 三网格报告](verification-external-cylinder/report.md)：64×24、128×48、256×96，逐项检查 Cd、Cl、前后压力差。
- [NACA0012 Re1000、4°三网格报告](verification-external-naca/report.md)：64×26、128×52、256×104，分别检查 Cl、Cd，展示原场压力、速度与 Cp。
- [旧翼型通过结论撤回](airfoil-benchmark/REVIEW.md)：原报告的0.205/0.120参考已替换为原论文矢量曲线读取事实及 ±0.0001 保守区间；旧档案保持可追溯。

本节诊断计算不增加22个正式合格运行的计数。数值收敛、物理误差和渐近网格收敛分别审查，具体状态以实际报告为准。

圆柱三网格已通过独立NumPy完整层流方程及物理Rhie–Chow固定点复核，但最细Cd误差4.040%、Cl误差33.297%、Δp误差4.410%，仍不合格。[完整入口与推进次序](external-flow-benchmark-workflow.md)解释求解后端、逐项验收、历史撤回和后续二阶输运/网格误差分解。

NACA三网格（64×26、128×52、256×104）全部达到稳态并通过独立完整方程/物理通量复核；最细546步，Cd=0.14480160、Cl=0.23290890，保守参考区间误差15.928%/15.954%，仍不合格。最细采用当前矩阵GMRES+缓存LU预条件及既有Anderson混合，前两级复用实际CPU直接解并保留各自生产源快照。新增六个诊断网格不增加22个正式合格运行计数。


## Gmsh贴体圆柱与匹配域翼型：新增细网格验收

本轮接入Gmsh生成的真实贴体三角形网格，采用共性Mesh2D、Metric/evaluate/save_run、原场审计和论文报告工具。加入实际面位置的线性迎风及守恒Gauss压力积分，保留全部失败结果。

|案例|实际控制体|稳态迭代|逐项物理误差|细网格验收|报告|
|---|---:|---:|---|---|---|
|DFG Re20圆柱|32,274|35|Cd 0.3681%；Cl 2.2000%；Δp 0.8813%|通过|[PDF](verification-gmsh-cylinder-wall/report.pdf)|
|NACA0012 Re1000、4°|18,712|2635|Cd 2.3991%；Cl 2.4934%（读取区间最坏端点）|通过|[PDF](verification-gmsh-naca-matched/report.pdf)|

两档细网格结果均通过独立完整方程、物理Rhie–Chow固定点、网格闭合与贴体几何复核。粗网格仍失败，整组三网格验收及渐近收敛资格仍为False。

圆柱采用不可压缩静止无滑移壁面的法向切向速度梯度；这是同一真实生产场的壁面牵引复核，速度、压力、面通量、压力力和历史保持逐项一致，不另计一次流动求解。附独立圆形旋流壁面剪切重构检查，细档误差1.342%、约一阶。旧通用梯度积分结果见 [原三角网格报告](verification-gmsh-cylinder/report.md)，同网格离散分解见 [对照报告](verification-gmsh-controls/report.md)。

翼型修正为原论文图3的36C×16C域、四分之一弦点(12C,8C)，几何旋转4°、入口沿x，采用压力开放边界与自由来流回流对流。论文未公开开放边界完整FVM公式，因此只声明域尺寸和边界类型匹配。细网格最初2500步残差未达门槛；[初始记录](verification-gmsh-naca-matched-initial/report.md)完整保留，随后从保存场实际续算135步达到稳态。全部2635步历史及两阶段源版本可核验。

旧20C×16C、前缘距入口6C、上下给定速度的径向和三角形结果属于非完全匹配诊断，[域和边界审查](naca-reference-domain-review.json)记录原图读取事实。原先22个解析/制造解运行统计保留，本节另外列出两个通过系数门槛的工程结果，不把后处理或续算重复计成新运行。新非结构路径未测GPU性能，也没有匹配TensorLBM计算，不能据此排名。


## 混合网格与静态重叠网格

- [Gmsh四边形壁面层＋外部三角形](verification-gmsh-naca-hybrid/report.md)：三档1,908/6,359/23,640控制体。全部达到稳态、通过独立网格与方程复核。中档Cd/Cl误差0.6046%/2.7867%通过，细档1.9598%/7.3430%未通过；整组及渐近网格收敛仍未认证。[尾缘和近壁细节](verification-gmsh-naca-hybrid/hybrid-mesh-detail.png)。
- [贴体环网＋笛卡尔背景静态重叠网格](verification-overset-poisson/report.md)：真实双网格有限体积Poisson/扩散，三档背景32²/64²/128²。两组件最大L2误差1.8683%/0.3346%/0.0741%，唯一物理域全局扩散通量误差0.2648%/0.0522%/0.0122%，均通过该标量验证门槛。附挖洞/active/fringe分类、双向供体图、标量场、误差场、剖面、原始连接和独立方程复核。

重叠网格当前为点值连接，尚未实现严格局部通量守恒、不可压缩N-S耦合、移动网格GCL、湍流或GPU连接层。标量通过状态不计入工业流动案例的合格统计。下一阶段为守恒通量转移和压力速度耦合，再验证真实圆柱绕流。


### NACA0012 静态重叠网格实测

[三档报告](verification-overset-naca/report.md)和[PDF](verification-overset-naca/report.pdf)：NACA0012贴体混合组件＋笛卡尔背景，组件几何旋转4°。实际输入单元4,214/15,253/58,473；最大组件标量L2误差0.6664%/0.1328%/0.0290%，唯一物理域全局扩散通量误差0.4885%/0.0977%/0.0217%，均通过该标量3%门槛。所有供体存在，仿射重构误差<9e-16；独立重放完整非正交扩散方程、供体约束及密采样翼型几何。

[首轮失败记录](verification-overset-naca-connectivity-failed/failure.json)保留：粗组件外缘目标尺寸1.6C导致33个孤儿接收单元，求解前即拒绝。新增可选outer_size_limit，将组件外缘限制为0.06C×scale后连接通过。17项相关测试通过。当前为制造解标量扩散，未验证完整绕流、升阻力或Cp，也未完成严格局部通量守恒。

### 30P30N 三段翼实测

[静态overset报告](verification-overset-30p30n/report.md)：三个独立实体轮廓，单个Gmsh贴体组件＋笛卡尔背景，保留翼段间流体缝隙。三档输入单元13,388/34,322/110,192；最大组件标量L2误差1.3373%/0.2720%/0.0627%，全域扩散通量误差0.3981%/0.0815%/0.0188%，三档均通过制造解3%门槛。严格局部通量守恒、overset压力速度与湍流仍未实现；不是三套独立移动翼段网格。

[首轮失败](verification-overset-30p30n-failed/failure.json)：0.003C壁面层在细网格发生Gmsh边恢复失败，保留前两档实际场与失败几何。修订为厚度0.00025C×scale后完成三档。

[实际流动重跑](verification-30p30n-flow-retry/report.md)：19,023控制体，Re=5,000,000、0°、SIMPLE＋SA。120秒内完成2步，动量残差仍为12.718，未通过数值收敛或物理精度验收。超时的部分迭代场不作为有效压力/速度或升阻力结果发布。下一步需要优先处理压力线性求解成本及流动稳定性。

三段翼图件现直接展示于[几何与实际压力/速度云图](verification-30p30n-flow-preview/visual-report.md)，附原始逐单元场和[三页PDF](verification-30p30n-flow-preview/flow-report.pdf)。实际场为两个完整SIMPLE/SA迭代步的未收敛诊断，已标注状态，不计入物理验收。

三段翼现有[分翼段上下表面Cp曲线与逐面数据](verification-30p30n-flow-preview/cp-report.md)，共962个壁面面元。采用相邻单元压力近似，当前实际流动未收敛，实验Cp参考缺失，参考误差为空，精度验收为False。

### 三维贴体 Re3900：压力耦合复核

[压力耦合修正报告](verification-cylinder3900-pressure-coupling/report.md)与[PDF](verification-cylinder3900-pressure-coupling/report.pdf)保留原始失败场，展示相同色标的新旧压力/速度云图、实际网格、Cp诊断和完整时间步减半复算。原每步重建面通量导致近Nyquist压力模式；拉伸网格上的算术面压力插值也不满足线性精确性。现已加入面通量历史增量推进和守恒偏斜面压力重构。

24,576单元、同一启动时刻tU/D=0.0005，压力高频能量占比从93.23%降至0.00733%；时间步减半的压力L2差异为0.06268%。但两网格壁面Cp相对L2差异仍为41.89%，最大法向cell/face差异仍为0.239U，长期耦合及空间收敛未通过；数值/物理资格均为False，不增加合格案例计数。旧连续性/动量审计通过不再被用作压力耦合通过证据。

### SUBOFF并行开发：几何、通用三维接口及初始化诊断

[整合开发报告](verification-suboff-development/report.md)：复用TensorLBM裸艇母型，生成6,810/13,977单元的真实Gmsh贴体四面体网格；接入通用静态3D原生面接口，并在两网格实际执行混合边界投影。附真实网格截面、速度势/速度云图、输入网格、字段、源快照和失败项。速度势不是物理压力，本阶段没有SUBOFF粘性时间推进、阻力或Cp精度认证。

圆柱[非零Neumann与受限初始化修复](verification-transient-pressure-compatibility/report.md)将中网cell/face法向差从23.90%降低至1.428%，细网1.018%；但中细网Cp差仍14.76%，六组数值验收均失败。SUBOFF中网最大cell/face差13.47%，不能因面散度约1.9e-12而认为耦合已达标。整合62项回归通过；所有流动物理资格仍False，不新增合格benchmark计数。下一步为通用3D守恒粘性动量及相容压力耦合，然后推进低Re裸艇实际绕流。

### SUBOFF 近壁结构化与外部非结构化混合网格

[混合网格报告](verification-suboff-hybrid-mesh/report.md)：近壁保持六面体、艏艉棱柱封口，外部真实 Gmsh 四面体。两档总单元数 11,648 / 24,284，共形交界三角面 1,488 / 3,008；支持显式分片三角面积分的翘曲面。65 项集成检查通过，包含实际混合网格上的解析标量投影。附原生网格、真实截面、原始几何、分区质量与源码校验清单。艏艉弦差及薄层壁面非正交性仍待优化，没有黏性流动、Cp/阻力或 y+ 验证；仍不增加合格流动 benchmark 计数。

### 三维完整动量、SST 耦合及 SUBOFF 全指标验证

[全指标开发报告](verification-suboff-validation/report.md)：总阻力、19点表面 Cp、独立三维制造解同时开发。固定解析参数的非线性 ABC 三档 27/216/1,728 单元均数值收敛，误差严格随细化下降；最细速度向量 0.0240%、三分量 0.0287%/0.0235%/0.0195%、去均值压力 **2.9124%**，通过最细网格制造解空间验证。粗/中压力 24.7230%/9.0798%失败记录完整保留。

[三维 NS/SST 非零通道](verification-native-rans3d/report.md)在伪时间步0.1/1/10下均通过原始非线性门限，计算场最大相对差约9.62e-8；仅耦合数值验证。[SUBOFF 11,648单元完整 NS 制造解](verification-native-suboff-mms/coarse/report.md)55步收敛，速度0.1979%、压力 **5.4999%**，未通过3%。[重构审计](verification-native-suboff-mms/reconstruction-audit/report.md)及[线性求解失败/修复证据](verification-native-suboff-linear/report.md)均保留。

[自适应贴体几何](verification-suboff-adaptive-mesh/report.md)与[实验参考审查](verification-suboff-reference/README.md)提供实际面内弦差及数据溯源。当前 **没有新增合格 SUBOFF 物理流动案例**；制造解通过不替代阻力/Cp验证。新原生三维路径尚未验证GPU。完整回归282项通过、45子测试。

### 独立 FVM 优先：三维二次重构完整方程验证

[三网格正式报告](verification-native-abc3d-quadratic-warmstart/quadratic-report/report.md)使用独立连续解析体力、实际共享三角面及真实非线性动量/连续方程。显式采用从零求解收敛的原 FVM 数值场初始化，并记录残差下降回退；27/216/1,728 单元均收敛，压力误差 **1.5013% / 0.5598% / 0.1432%**，速度向量及三分量均小于 3%，全部误差随细化下降，报告 84/84 门限通过。

[原零初值失败报告](verification-native-abc3d-quadratic/quadratic-report/report.md)保留粗网格失败，不宣称零初值普遍收敛。[开发顺序与独立方程复放](fvm-accuracy-development/README.md)：先完成单独 FVM，再做 FVM–LBM。321 项回归及 45 子测试通过。当前结果为制造解验证；SUBOFF 实际阻力/Cp、混合出口二次重构、湍流物理验证及纯 FVM overset 流动仍未达标。

补充细化：[6/12/24 零初值报告](verification-native-abc3d-quadratic-refinement/quadratic-report/report.md)57/57 门限通过，最细 13,824 单元压力 **0.0375142%**、速度向量 **0.0000610359%**。保留运行时实际固定松弛源码，不把后续回退修复归功于该结果。

[SUBOFF 二次方程失败证据](verification-native-suboff-mms/quadratic-coarse-attempt-01/failure-explanation.md)：首次 GMRES 1,800 内迭代失败，未完成任何非线性更新，保存场等于原数值初值，压力仍 5.49992%。下一步修复真实混合网格上的二次算子预条件，未增加合格 SUBOFF 案例。

### 已完成的渐变贴体网格与笛卡尔背景 overset 几何

[三档正式网格与连接报告](verification-overset3d-graded-circumscribed/report.md)、[真实重叠网格及近壁放大图](verification-overset3d-graded-circumscribed/wall-layer-plots/report.md)：首层高度可控，外包球面保证薄层在解析实体之外；近壁层完整、无贴体 HOLE。最细 **17,920 贴体 + 10,648 笛卡尔单元**，14 径向层，球面最大径向近似误差 **0.4549%**；双向规定非线性场插值误差 **0.03749% / 0.07951%**，三级均递减。

[失败布局与开发顺序](overset-development/body-fitted-cartesian.md)保留原重叠区孤立接收点，以及内接球薄层被挖掉、插值不单调的两次试验。13 项针对性回归通过。此次验收仅针对静态几何与点值连接，未求解 overset 流动、未验证通量守恒，也未运行 FVM–LBM 耦合。

### 当前重点：先完成非 overset 的 SUBOFF 贴体 FVM

[单域验证报告](verification-native-suboff-mms/single-domain-report.md)：完整共形混合域上，
新增完整二次稀疏耦合算子。原 **11,648 单元**网格采用已有数值初值，15 步收敛，
速度向量误差 **0.0112074%**、三个分量均低于 **0.015405%**、压力 **0.524758%**；
独立冻结源码重放 **19/19 门限通过**。附真实网格、计算场、同单元中心/同色标解析对照、
误差图和表面制造压力，明确展示四面体中心采样带来的图像色块。

另开发了保留结构化四边形面的共面合并与 polygon 积分；6,085 单元采用已有数值初值重试，
16 步收敛，速度 **0.0158491%**、压力 **0.772845%**。其零初值尝试失败记录完整保留，
两档面策略不同，尚不构成正式网格收敛序列。375 项整库回归及 45 子测试通过。
逐单元对照仍发现尾部真实压力误差热点，**全域 L2 通过不代表局部压力/Cp 达标**，
后续首先补齐分区验收并修复该问题。
当前只新增实际 SUBOFF 几何上的制造解验证，**不新增合格 SUBOFF 物理绕流案例**。
下一步依次为同配置网格收敛、求解鲁棒性、真实无滑移阻力/Cp 与湍流，再转入 overset。

最新：[SUBOFF 加密验证报告](verification-native-suboff-mms/mesh-refinement-report.md)已建立
**6,085 / 11,648 / 24,284 单元**相同三角面策略的收敛制造解对照。全域压力 L2
依次为 **0.759395% / 0.524758% / 0.400184%**；24,284 单元独立复核 **19/19 通过**。
其最大压力误差 / `rho U²` 为 **2.54578%**，但壁邻压力 L2 **8.36176%**、固定近艇
区域 **4.06459%**，仍不宣称整体局部精度或物理 SUBOFF 达标。

新建 **61,282 / 172,768 单元**贴体混合网格，通过几何及二次重构检查，尚无完整流场。
报告包含五档网格参数、真实切面、数值/解析压力与速度、尾部放大图、三网格误差曲线、
七项原始门限收敛曲线和逐项原始数据。24,284 单元采样峰值 RSS **17.465 GiB**，
下一步优先改进求解扩展能力和尾部四面体过渡，再推进 61,282 单元完整流场。

## CASE-CHANNEL-PERIODIC (TensorFVM)
Streamwise-periodic plane channel driven by a body force (no inlet/outlet): the exact
parabola is the reference, bulk velocity and wall shear are outputs. Kernel
`src/tensorfvm/channel_periodic.py`, driver `src/tensorfvm/benchmark_channel_periodic.py`,
artifacts `docs/case-channel-periodic/` (benchmark.json, metrics.csv, profiles.csv,
figures/, manifest.json, REPORT.md). Verdict: PASS, tolerance 2 %, reproduced by
`PYTHONPATH=src python -m tensorfvm.benchmark_channel_periodic --out docs/case-channel-periodic`.

## McWhorter–Sunada 多孔介质毛细反向吸渗

[案例与复现命令](verification-mcwhorter/README.rst)：新增 PyTorch 守恒有限体积饱和度求解器和独立半解析积分参考。
2 m、3,000,000 s、100/200/400 单元的 L1 误差为 0.051424% / 0.021681% / 0.012618%；
400 单元时间步减半的场差为 0.0033282%，两相质量账分别通过。
[紧凑历史证据](../benchmarks/mcwhorter/README.md)保存配置、源码 hash、四组最终场和门限。
属于不可压缩、水平、均质、零总通量特例的方程/离散验证，不计作可压缩水气土柱实验验证，
也不修改本页既有流动 benchmark 的历史计数。

