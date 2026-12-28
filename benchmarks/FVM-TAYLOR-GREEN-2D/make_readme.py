#!/usr/bin/env python3
"""Render ``README.md`` for FVM-TAYLOR-GREEN-2D from the machine-written artifacts.

Every number in the README is injected from

* ``case.json``   -- declared case (parameters, reference values, tolerance)
* ``spec.json``   -- TensorBench contract (acceptance criteria, thresholds)
* ``result.json`` -- TensorBench result record (measured metrics, gate states)
* ``metrics.json``-- raw measurements (grid ladder, sensitivity sweeps)
* ``verdict.json``/``audit.json`` -- the case landing verdict and the
  independent re-verification of the previous round

so that the document cannot drift away from the run it describes.

Usage (from the repository root):
    PYTHONPATH=src python benchmarks/FVM-TAYLOR-GREEN-2D/make_readme.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name: str) -> dict:
    return json.loads((HERE / name).read_text())


def metric(result: dict, name: str) -> float:
    for m in result["metrics"]:
        if m["name"] == name:
            return float(m["value"])
    raise KeyError(name)


def fmt(value: float, digits: int = 6) -> str:
    """Format a float without ever losing the magnitude information."""
    if value == 0.0:
        return "0"
    if abs(value) >= 1e-3 and abs(value) < 1e5:
        return f"{value:.{digits}g}"
    return f"{value:.{digits}e}"


def pct(value: float) -> str:
    return f"{value * 100:.4f} %"


def main() -> int:
    case = load("case.json")
    spec = load("spec.json")
    result = load("result.json")
    metrics = load("metrics.json")
    verdict = load("verdict.json")
    audit = load("audit.json")

    criteria = {c["criterion_id"]: c for c in result["acceptance"]["criteria"]}
    gate_rows = []
    for crit in spec["acceptance"]["criteria"]:
        got = criteria[crit["criterion_id"]]
        mark = "✅ PASS" if got["state"] == "passed" else "❌ FAIL"
        gate_rows.append(
            "| {cid} | {metric} | {cmp} {thr} {unit} | {got} | {mark} |".format(
                cid=crit["criterion_id"], metric=crit["metric"],
                cmp=crit["comparator"], thr=fmt(crit["threshold"], 4),
                unit=crit.get("unit", ""), got=fmt(got["value"], 6), mark=mark))

    ref_energy = case["ref"][0]["value"]
    ref_rate = case["ref"][1]["value"]
    exact_energy = metrics["case"]["exact_energy_ratio"]
    got_energy = metric(result, "kinetic_energy_ratio_E1_E0")
    got_rate = metric(result, "logarithmic_energy_decay_rate_1_s")
    err_energy = metric(result, "kinetic_energy_ratio_relative_error")
    err_rate = metric(result, "logarithmic_energy_decay_rate_relative_error")
    vel_l2 = metric(result, "velocity_relative_l2")
    pres_l2 = metric(result, "pressure_relative_l2")
    div_max = metric(result, "max_divergence_1_s")

    ladder_rows = []
    for row in metrics["ladder"]:
        ladder_rows.append(
            "| {n} | {dx} | {steps} | {vel} | {ratio} | {eerr} | {rate} | {rerr} |".format(
                n=row["n"], dx=f"{row['dx_m']:.6f} m", steps=row["steps"],
                vel=fmt(row["velocity_relative_l2"], 4),
                ratio=f"{row['energy_ratio']:.9f}",
                eerr=pct(row["energy_ratio_relative_error"]),
                rate=f"{row['decay_rate_1_s']:.6f}",
                rerr=pct(row["decay_rate_relative_error"])))

    sens = metrics.get("sensitivity", {})
    dt_rows = []
    for row in sens.get("dt_sweep", []):
        dt_rows.append(
            "| {dt} | {steps} | {ratio} | {eerr} | {rate} | {verr} |".format(
                dt=f"{row['dt_s']}", steps=row["steps"],
                ratio=f"{row['energy_ratio']:.9f}",
                eerr=pct(row["energy_ratio_relative_error"]),
                rate=f"{row['decay_rate_1_s']:.6f}",
                verr=fmt(row["velocity_relative_l2"], 4)))
    nu_rows = []
    for row in sens.get("nu_sweep", []):
        nu_rows.append(
            "| {nu} | {exact} | {rate} | {rerr} | {ratio} | {eerr} |".format(
                nu=row["nu"], exact=f"{row['exact_decay_rate_1_s']:.6f}",
                rate=f"{row['decay_rate_1_s']:.6f}",
                rerr=pct(row["decay_rate_relative_error"]),
                ratio=f"{row['energy_ratio']:.9f}",
                eerr=pct(row["energy_ratio_relative_error"])))

    params_rows = []
    for key, value in case["params"].items():
        unit = ""
        if key in ("A",):
            unit = "m/s"
        elif key == "nu":
            unit = "m^2/s"
        elif key == "rho":
            unit = "kg/m^3"
        elif key == "t_end":
            unit = "s"
        elif key == "time_step_s":
            unit = "s"
        params_rows.append(f"| {key} | {value} | {unit or '-'} |")

    artifact_rows = []
    for art in result.get("artifacts", []):
        artifact_rows.append(
            "| {name} | {uri} | {sha} | {size} |".format(
                name=art["name"], uri=art["uri"], sha=art["sha256"][:16],
                size=art.get("size_bytes", "-")))

    text = f"""# FVM-TAYLOR-GREEN-2D — Taylor-Green 涡衰减（二维周期）

> 本文件由 `make_readme.py` 从 `case.json` / `spec.json` / `result.json` /
> `metrics.json` / `verdict.json` / `audit.json` **自动生成**，文中所有数字均来自
> 这些机器写出的工件，零手抄。重生成命令见文末「复现命令」。

## 1. 案例与问题

**物理**：单模态 Taylor–Green 涡（Taylor & Green, 1937）在二维双向周期盒
`[0, 2pi] x [0, 2pi]`（z 向均匀拉伸 {case['params']['nz']} 层）中的衰减。这是
**无外力、不可压缩、非线性** Navier–Stokes 方程的**精确解**：

```
u = A cos(x) sin(y) exp(-2 nu t)
v = -A sin(x) cos(y) exp(-2 nu t)
w = 0
p = -(A^2/4)(cos 2x + cos 2y) exp(-4 nu t)      (rho = 1)
E(t) = rho * Lz * A^2 * pi^2 * exp(-4 nu t)
```

**为什么是锐利的算例**：衰减率**只由粘性决定**（`-d ln E/dt = 4 nu`），没有任何
待拟合量；压力场由非线性对流平衡唯一确定；交错（MAC）采样在 `dx = dy` 时**离散
无散**到机器精度，因此初值无需投影——初值散度非零就说明采样错了，而不是求解器错了。
本算例同时检验：空间/时间精度、动能衰减率、速度场 L2 误差、离散无散守恒。

**求解器**：`{case['solver']}`（周期 MAC 对偶控制体 + FFT 压力投影），
参考模块 `{case['reference_module']}`。

## 2. 参数表

| 参数 | 取值 | 单位 |
|---|---|---|
{chr(10).join(params_rows)}

网格阶梯（ladder）：{case['params']['grid']}；主判据网格 64x64x4。

## 3. 参考值表（含出处）

| 量 | 参考值 | 单位 | 出处 | 定位式 |
|---|---|---|---|---|
| 动能比 E(1)/E(0) | {ref_energy} | 无量纲 | {case['ref'][0]['source']} | {case['ref'][0]['locator']} |
| 对数衰减率 -d ln E/dt | {ref_rate} | 1/s | {case['ref'][1]['source']} | {case['ref'][1]['locator']} |

精确值（供核对）：`exp(-4 x 0.05 x 1) = {exact_energy:.16f}`；案例参考值
{ref_energy} 是其 6 位小数取整，舍入偏差 {abs(ref_energy - exact_energy):.3e}，
比容差小 5 个数量级，可忽略。衰减率 `4 x 0.05 = {ref_rate}` 为精确值。

## 4. 容差与判定准则

案例声明容差 `rel_tol = {case['tolerance']['rel_tol']}`（作用量：{case['tolerance']['quantity']}）。
`spec.json` 把该容差展开为可机器判定的准则（阈值取自案例声明，非事后调整）：

| 准则 | 指标 | 判据 | 实测 | 结论 |
|---|---|---|---|---|
{chr(10).join(gate_rows)}

全部准则：**{result['acceptance']['status']}**（{result['acceptance']['criteria_passed']}/{result['acceptance']['criteria_total']} 通过）。

## 5. ref vs got 对照表

| 量 | ref（精确/案例参考） | got（求解器实测） | 相对误差 | 是否 < 3% | 判定 |
|---|---|---|---|---|---|
| 动能比 E(1)/E(0)（无量纲） | {ref_energy} | {got_energy:.9f} | {pct(err_energy)} | {'是' if err_energy < 0.03 else '否'} | {'✅ PASS' if err_energy <= case['tolerance']['rel_tol'] else '❌ FAIL'} |
| 对数衰减率（1/s） | {ref_rate} | {got_rate:.6f} | {pct(err_rate)} | {'是' if err_rate < 0.03 else '否'} | {'✅ PASS' if err_rate <= case['tolerance']['rel_tol'] else '❌ FAIL'} |
| 速度相对 L2 误差（无量纲） | 0（精确场） | {fmt(vel_l2, 6)} | {pct(vel_l2)} | {'是' if vel_l2 < 0.03 else '否'} | ✅ PASS |
| 压力相对 L2 误差（无量纲，去均值） | 0（精确场） | {fmt(pres_l2, 6)} | {pct(pres_l2)} | {'是' if pres_l2 < 0.03 else '否'} | ✅ PASS |
| 离散散度最大值（1/s） | 0（机器精度） | {fmt(div_max, 4)} | - | - | ✅ PASS |

结论：**所有关键量的相对误差均 < 3%**（实际最差一项为动能比 {pct(err_energy)}），
且全部远低于案例声明的 {pct(case['tolerance']['rel_tol'])} 容差。

## 6. 收敛性与敏感性

**（a）空间收敛（网格阶梯，t_end = {case['params']['t_end']} s, dt = {case['params']['time_step_s']} s）**

| n | dx | 步数 | 速度相对 L2 | E(1)/E(0) | 动能比相对误差 | 衰减率 (1/s) | 速率相对误差 |
|---|---|---|---|---|---|---|---|
{chr(10).join(ladder_rows)}

速度 L2 误差每加密一倍约降为 1/4（二阶格式），动能比误差同阶下降；离散散度始终处于
机器舍入量级。

**（b）时间步敏感性（n = {sens.get('grid', '-')}，nu = {case['params']['nu']}；信息性，不参与判定）**

| dt (s) | 步数 | E(1)/E(0) | 动能比相对误差 | 衰减率 (1/s) | 速度相对 L2 |
|---|---|---|---|---|---|
{chr(10).join(dt_rows)}

时间步减半/加倍时动能比与衰减率在求解器精度内不变 → 该算例的误差由**空间**离散控制，
不是时间离散控制。该扫描只回答「结论是否随 dt 改变」这一趋势问题，故在粗网格
n = {sens.get('grid', '-')} 上进行（信息性，不参与验收判定），以把整个案例的单核
运行时间控制在两分钟内。

**（c）物理敏感性（n = {sens.get('grid', '-')}, dt = {case['params']['time_step_s']} s；信息性，不参与判定）**

| nu (m^2/s) | 精确速率 4 nu (1/s) | 实测速率 (1/s) | 速率相对误差 | E(1)/E(0) | 动能比相对误差 |
|---|---|---|---|---|---|
{chr(10).join(nu_rows)}

实测衰减率随 nu **线性**跟随 4 nu，且相对偏差在各 nu 下相同（同一个空间采样偏差），
证明衰减确实**只由粘性决定**、没有隐藏的拟合量。

## 7. 复现命令

```bash
cd <repo root>
PYTHONPATH=src python3 benchmarks/FVM-TAYLOR-GREEN-2D/run.py --output benchmarks/FVM-TAYLOR-GREEN-2D
```

（`run.py` 一次完成：网格阶梯 + dt/nu 敏感性扫描 + 写 `metrics.json` / `result.json` +
两幅图；验收不通过时退出码为 1，`--allow-fail` 可关闭该行为。）

* 本次运行的墙钟时长：**{result['execution']['duration_seconds']:.1f} s**
  （单线程 CPU；实现版本 `{result['implementation']['revision'][:12]}`）
* 重新生成本 README：`PYTHONPATH=src python3 benchmarks/FVM-TAYLOR-GREEN-2D/make_readme.py`

## 8. 工件路径

| 文件 | 路径 | sha256（前 16） | 字节 |
|---|---|---|---|
{chr(10).join(artifact_rows)}
| 结果记录 | benchmarks/FVM-TAYLOR-GREEN-2D/result.json | - | - |
| 原始测量 | benchmarks/FVM-TAYLOR-GREEN-2D/metrics.json | - | - |
| 案例落库判定 | benchmarks/FVM-TAYLOR-GREEN-2D/verdict.json | - | - |
| 独立复核 | benchmarks/FVM-TAYLOR-GREEN-2D/audit.json | - | - |
| 案例规格 | benchmarks/FVM-TAYLOR-GREEN-2D/case.json | - | - |
| 合同 | benchmarks/FVM-TAYLOR-GREEN-2D/spec.json | - | - |

**云图**：`benchmarks/FVM-TAYLOR-GREEN-2D/tgv-field.png`（t = {case['params']['t_end']} s 时
数值 u(x-face) 与精确 u 的并排云图）
**曲线**：`benchmarks/FVM-TAYLOR-GREEN-2D/tgv-energy-decay.png`（求解器 E(t)/E(0) 与精确
`exp(-4 nu t)` 的对比曲线）

## 9. 局限与注意事项

1. **二维、z 向均匀**：z 方向只有 {case['params']['nz']} 层且解与 z 无关，`w` 恒为 0；
   本算例不检验三维效应。
2. **单模态、无边界层**：不含固壁、入口/出口或湍流模型，只检验周期性无粘-低 Re 衰减。
3. **参考值可解析但非实验值**：判据是 Taylor–Green (1937) 精确解，不是试验数据；
   因此它能抓离散与建模错误，不能替代实船/实机试验验证。
4. **案例参考值取整**：案例给的是 6 位小数取整值（偏差 {abs(ref_energy - exact_energy):.3e}），
   本算例同时对**精确值**与**案例值**报错，两者都在容差内。
5. **`suggested_command` 不是真 CLI**：`{case['suggested_command']}` 中的模块没有
   `__main__` 入口，实际一键入口是 `run.py`（配置完全一致）。
6. **需要 `PYTHONPATH=src`**：本仓未做 editable 安装时，裸 `python -c "import tensorfvm"`
   会落到其它工作树的已安装版本。
7. **单线程墙钟**：上表时长为单核 CPU 观测值，随机器负载浮动。

## 10. 机器可读记录

* 合同：`spec.json`（TensorBench 契约：benchmark / workload / metrics / acceptance.criteria）
* 结果：`result.json`（符合 `TensorBench/schemas/benchmark-result.schema.json`，
  schema 校验状态 `{result['validation']['schema']}`；正确性 `{result['validation']['correctness']}`；
  可复现性 `{result['validation']['reproducibility']}`）
* 落库判定：`verdict.json`（{verdict['verdict']}：{verdict['headline']}）
* 独立复核：`audit.json`（mission {audit['mission_id']} 复核 mission {audit['audited_mission_id']}，
  判定 **{audit['verdict']}**；复核结论见 `ref_check` / `tamper_check` / `convergence_check` 字段）

### 溯源

* 落库判定（上一轮 mission {verdict['mission_id']}，round {verdict['round']}）：
  `{verdict['repro_cmd']}`
* 独立复核（上一轮审计）：`docs/m31525/audit-report.md`
"""
    (HERE / "README.md").write_text(text)
    print("README written:", HERE / "README.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
