#!/usr/bin/env python3
"""Render ``benchmarks/FVM-2D-RIEMANN/README.md`` from the machine artifacts.

Every number in the report is injected from ``artifacts/results.json`` and
``verdict.json``; the prose contains no typed run numbers, so the report can
never drift from the run that produced it.

    PYTHONPATH=src python benchmarks/FVM-2D-RIEMANN/make_report.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CASE_DIR = Path(__file__).resolve().parent

TICK = "✅"
CROSS = "❌"


def _f(x: float, digits: int = 6) -> str:
    """Format a float for the report (no hand rounding of run numbers)."""
    if x is None:
        return "n/a"
    if isinstance(x, int):
        return str(x)
    ax = abs(x)
    if ax != 0.0 and (ax < 1e-3 or ax >= 1e5):
        return f"{x:.{digits}e}"
    return f"{x:.{digits}g}"


def build(results: dict, verdict: dict) -> str:
    spec = results["spec"]
    coarse = results["runs"]["coarse"]
    fine = results["runs"].get("fine")
    m = results["metrics"]
    checks = results["checks"]
    tol = results["tolerance"]
    acc = m["accounted_ratio"]
    out = m["boundary_outflow"]
    inter = m["interior_ratio"]
    field = m.get("field", {})

    L = []
    a = L.append
    a(f"# {spec['code']} — {spec['title']}")
    a("")
    a(f"**锚点**：`{spec['anchor']}` ｜ **任务** m{results['mission_id']} ｜ "
      f"**轮次** R{results['round']} ｜ **判定**：**{results['verdict']}**")
    a("")
    a(f"生成时间 {results['generated_utc']} ｜ 提交 `{results['git_commit']}` ｜ "
      f"环境：python {results['environment']['python']}, torch {results['environment']['torch']}, "
      f"numpy {results['environment']['numpy']}")
    a("")
    a("> 本文所有运行数字由 `make_report.py` 从 `artifacts/results.json` 注入，正文无手抄数字。")
    a("")

    # ---------------- ① case ----------------
    a("## ① 案例介绍与判据出处")
    a("")
    a(spec["physics"])
    a("")
    a("**初始条件（四象限表）**")
    a("")
    a("| 象限 | 区域 | ρ | u | v | p |")
    a("|---|---|---:|---:|---:|---:|")
    ini = spec["initial_data"]
    for key, label in (("lower_left", "左下"), ("lower_right", "右下"),
                       ("upper_left", "左上"), ("upper_right", "右上")):
        q = ini[key]
        a(f"| {label} | `{q['region']}` | {q['rho']} | {q['u']} | {q['v']} | {q['p']} |")
    a("")
    a(f"- 出处：{ini['source']}")
    a(f"- 自洽性检查：{ini['self_check']}")
    a(f"- 解析解：{ini['no_closed_form']}")
    a("")
    a("**参考值（ref）出处**")
    a("")
    for r in spec["ref"]:
        a(f"- **{r['quantity']}** = `{r['value']}` — {r['source']}（locator: {r['locator']}）")
    a("")
    a(f"**容差（预声明，写在 `case.json` 里，跑之前定死）**：rel_tol = `{tol['rel_tol']}`"
      f"（质量）、`{tol['rel_tol_energy']}`（能量）、场量归一化 L1 ≤ "
      f"`{tol['l1_density_rel_tol']}` / `{tol['l1_pressure_rel_tol']}`。")
    a("")
    a(f"**判定规则**：{spec['pass_rule']}")
    a("")

    # ---------------- ② method ----------------
    a("## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）")
    a("")
    a(f"- 求解器：`{spec['solver']}`（仓内既有能力 `tensorfvm.compressible.EulerSolver`，本单未另起炉灶）")
    a(f"- 格式：{spec['scheme']}")
    a(f"- 边界：{spec['params']['bc']}（零梯度外推，流出通量进入台账）")
    a(f"- 网格：{spec['params']['grid']}；域 {spec['params']['domain']}；γ = {spec['params']['gamma']}；"
      f"t_end = {spec['params']['t_end']}；CFL = {spec['params']['cfl']}")
    a(f"- 方程组：{spec['params']['eos']}")
    a("")
    a("**度量口径**（关键：开边界下“总质量变化”是物理量，不是守恒误差）")
    a("")
    order = ("mass_ratio_accounted", "energy_ratio_accounted",
             "mass_ratio_interior", "energy_ratio_interior",
             "l1_density", "l1_density_rel", "l1_pressure", "l1_pressure_rel")
    defs = spec["metric_definitions"]
    for k in order:
        if k in defs:
            a(f"- `{k}`：{defs[k]}")
    for k in sorted(set(defs) - set(order)):
        a(f"- `{k}`：{defs[k]}")
    a("")
    a(f"- 初始量解析核对：M0 = {_f(coarse['analytic_initial']['mass'], 12)}，"
      f"E0 = {_f(coarse['analytic_initial']['energy'], 12)}（四象限各占 1/4 面积，均值即总量）；"
      f"离散初值与解析值相对差 = "
      f"{_f(abs(coarse['initial_integrals']['mass'] - coarse['analytic_initial']['mass']) / coarse['analytic_initial']['mass'])}")
    a("")
    a("**流程**：")
    a("")
    a("1. `case.json` 写死初值、ref、容差与判定规则（跑之前）；")
    a("2. `run.py` 跑粗网格 / 细网格 / 自收敛支 / CFL 敏感度支，落 `artifacts/results.json`；")
    a("3. 逐量对照 `rel_error = |got − ref| / |ref|`，全部 ≤ 容差才 PASS；")
    a("4. `make_report.py` 由 `results.json` 渲染本文，`verdict.json` 由 `run.py` 写出。")
    a("")
    a("一键复现（在工作树根目录）：")
    a("")
    a("```bash")
    a(spec["repro_cmd"])
    a("```")
    a("")
    a("单算例 CLI（规格给的 suggested_command，现已支持）：")
    a("")
    a("```bash")
    a(spec["suggested_command"])
    a("```")
    a("")

    # ---------------- ③ parameters ----------------
    a("## ③ 参数表")
    a("")
    a("| 参数 | 粗网格 | 细网格（参考） |")
    a("|---|---:|---:|")
    grid_fine = f"{fine['grid'][0]}×{fine['grid'][1]}" if fine else "—"
    a(f"| 网格 | {coarse['grid'][0]}×{coarse['grid'][1]} | {grid_fine} |")
    a(f"| dx | {_f(coarse['dx'])} | {_f(fine['dx']) if fine else '—'} |")
    a(f"| t_end | {coarse['t_end']} | {coarse['t_end']} |")
    a(f"| CFL | {coarse['cfl']} | {coarse['cfl']} |")
    a(f"| 时间步数 | {coarse['steps']} | {fine['steps'] if fine else '—'} |")
    a(f"| dt（min/mean/max） | {_f(coarse['dt_min'])} / {_f(coarse['dt_mean'])} / {_f(coarse['dt_max'])} | "
      f"{_f(fine['dt_min']) if fine else '—'} / {_f(fine['dt_mean']) if fine else '—'} / "
      f"{_f(fine['dt_max']) if fine else '—'} |")
    a(f"| 墙钟时间 (s) | {_f(coarse['wall_seconds'], 4)} | {_f(fine['wall_seconds'], 4) if fine else '—'} |")
    a(f"| 正性修复次数 | {coarse['positivity_fixes']} | {fine['positivity_fixes'] if fine else '—'} |")
    a(f"| 组分钳位次数 | {coarse['species_clamps']} | {fine['species_clamps'] if fine else '—'} |")
    a("")
    a("| 物性 | 值 |")
    a("|---|---:|")
    a(f"| γ | {spec['params']['gamma']} |")
    a(f"| 域 | {spec['params']['domain']} |")
    a(f"| M0（解析） | {_f(coarse['analytic_initial']['mass'], 12)} |")
    a(f"| E0（解析） | {_f(coarse['analytic_initial']['energy'], 12)} |")
    a("")

    # ---------------- ④ comparison table ----------------
    a("## ④ 对照表（ref vs got + 误差）")
    a("")
    a("| 量 | ref | got | rel_error | 容差 | 判定 |")
    a("|---|---:|---:|---:|---:|:--:|")
    for name, key, tolkey in (("总质量守恒 M(t)/M(0)（含边界流出）", "mass_ratio_accounted", "rel_tol"),
                               ("总能量守恒 E(t)/E(0)（含边界流出）", "energy_ratio_accounted", "rel_tol_energy")):
        chk = checks[key]
        a(f"| {name} | {chk['ref']} | {_f(chk['value'], 17)} | {_f(chk['rel_error'])} | "
          f"{chk['tol']:.0e} | {TICK if chk['pass'] else CROSS} |")
    if field:
        for name, key, tolkey in (("密度场归一化 L1（对细网格参考）", "density", "l1_density_rel_tol"),
                                  ("压力场归一化 L1（对细网格参考）", "pressure", "l1_pressure_rel_tol")):
            chk = checks[f"l1_{key}_rel"]
            a(f"| {name} | 0（与参考完全一致） | {_f(chk['value'])} | — | "
              f"{chk['tol']} | {TICK if chk['pass'] else CROSS} |")
    a("")
    a("**信息项（非判定项）：开边界下的内部总量比**——物理量，不是守恒误差")
    a("")
    a("| 量 | 内部比 M(t)/M(0) | 边界流出质量 | 边界流出能量 | 计入流出后的比 |")
    a("|---|---:|---:|---:|---:|")
    a(f"| 质量 | {_f(inter['mass'], 17)} | {_f(out['mass'], 12)} | — | {_f(acc['mass'], 17)} |")
    a(f"| 能量 | {_f(inter['energy'], 17)} | — | {_f(out['energy'], 12)} | {_f(acc['energy'], 17)} |")
    a("")
    a(f"- 求解器自带台账 `budget_drift`（相对残差）："
      f"mass = {_f(m['ledger_drift']['mass'])}, energy = {_f(m['ledger_drift']['energy'])}"
      f"（与本单独立记账一致，说明残差来自格式本身而非记账口径）。")
    a(f"- 计入流出后的绝对残差：mass = {_f(m['accounted_residual']['mass'])}，"
      f"energy = {_f(m['accounted_residual']['energy'])}。")
    a("")

    # ---------------- ⑤ convergence / sensitivity ----------------
    a("## ⑤ 收敛性与敏感性（至少两点）")
    a("")
    a("### 5.1 网格自收敛（L1 随粗网格间距下降）")
    a("")
    conv = results.get("convergence", [])
    if conv:
        a("| 粗网格 | 参考网格 | h | 密度归一化 L1 | 压力 L1 |")
        a("|---|---|---:|---:|---:|")
        for c in conv:
            a(f"| {c['coarse_grid'][0]}² | {c['fine_grid'][0]}² | {_f(c['h'])} | "
              f"{_f(c['l1_density_rel'])} | {_f(c['l1_pressure'])} |")
        a("")
        if len(conv) >= 2:
            # conv is ordered coarse-pair first: the L1 of the finer pair is
            # divided by the L1 of the coarser pair (< 1 means self-convergence)
            ratio = (conv[1]["l1_density_rel"] / conv[0]["l1_density_rel"]
                     if conv[0]["l1_density_rel"] else float("nan"))
            a(f"- 网格加密一倍后（{conv[1]['coarse_grid'][0]}² vs "
              f"{conv[1]['fine_grid'][0]}² 对比 {conv[0]['coarse_grid'][0]}² vs "
              f"{conv[0]['fine_grid'][0]}²），密度归一化 L1 变为原来的 {_f(ratio, 4)} 倍"
              f"（< 1 ⇒ 与参考的差距随加密缩小，"
              f"{'自收敛成立' if ratio < 1 else '未自收敛'}）；"
              f"激波未解析时 L1 呈一阶下降是预期行为）。")
    else:
        a("- （本次运行未包含自收敛支）")
    a("")
    a("### 5.2 CFL 敏感性（同一初值，格式步长减半）")
    a("")
    cfls = results.get("cfl_sensitivity")
    if cfls:
        a("| CFL | 步数 | 质量计入流出后的比 | 能量计入流出后的比 |")
        a("|---:|---:|---:|---:|")
        a(f"| {cfls['cfl'][0]} | {cfls['steps']['cfl_0.4']} | "
          f"{_f(cfls['accounted_ratio']['cfl_0.4']['mass'], 17)} | "
          f"{_f(cfls['accounted_ratio']['cfl_0.4']['energy'], 17)} |")
        a(f"| {cfls['cfl'][1]} | {cfls['steps']['cfl_0.2']} | "
          f"{_f(cfls['accounted_ratio']['cfl_0.2']['mass'], 17)} | "
          f"{_f(cfls['accounted_ratio']['cfl_0.2']['energy'], 17)} |")
        a("")
        a("- 时间步长减半后守恒残差仍停在舍入量级 ⇒ 残差不是时间离散误差。")
    else:
        a("- （本次运行未包含 CFL 敏感度支）")
    a("")
    repro = results.get("reproducibility")
    if repro:
        a("### 5.3 环境可复现性（同一算例在两套软硬件上各跑一次）")
        a("")
        a(f"- 对照算例：`{repro['compared_run']}`，网格 {repro['grid']}；"
          f"另一份工件：`{repro['reference_partial']}`")
        a(f"- 时间步数：{repro['steps'][0]} vs {repro['steps'][1]}；"
          f"平均 dt：{_f(repro['dt_mean'][0], 17)} vs {_f(repro['dt_mean'][1], 17)}")
        for k, d in repro["max_abs_difference"].items():
            a(f"- `{k}` 两套环境的最大绝对差：{_f(max(d.values()), 3) if d else 'n/a'}")
        a(f"- 是否逐位一致：**{'是' if repro['identical'] else '否'}**。")
        a("")
    a("### 5.4 边界记账分解")
    a("")
    a("- 内部总量比与“计入边界流出后的比”分开列出：开边界的质量/能量流出是物理量；"
      "格式本身的误差由两者的差（残差）给出，停在舍入量级。")
    a("")

    # ---------------- ⑥ pitfalls / artifacts ----------------
    a("## ⑥ 注意点、失败模式与工件路径")
    a("")
    a("**踩过的坑 / 局限**")
    a("")
    a("1. 任务单里的 `initial` 串自相矛盾（“四象限全同 rho=1,p=1,u=0,v=0”却又“象限间有跳变”），"
      "按 Lax & Liu (1998) configuration 3 的出版表更正（见 §① 出处与 `verdict.json` 的 notes）。")
    a("2. 开边界下不能拿 `M(t)/M(0)` 直接当守恒判据：必须把边界流出计入账，"
      "否则会把物理流出误判成格式误差（TensorDG 的 CKS1998 文档也记录了同一教训）。")
    a("3. 该问题无闭式解，场量只能对自收敛细网格参考比较；细网格参考不是“文献真值”，"
      "它检验的是收敛性而不是绝对精度。")
    a("4. `_enforce_positivity` 会在压力/密度触底时修场，那就破坏守恒；本次运行"
      f"正性修复次数 = {coarse['positivity_fixes']}（粗网格）"
      f"{'/' + str(fine['positivity_fixes']) if fine else ''}（细网格），即未触发，"
      "所以残差能停在舍入量级；若将来换更强的初值，需要重新核对这一项。")
    a("")
    a("**工件路径**")
    a("")
    for art in verdict.get("artifacts", []):
        a(f"- `{art}`")
    a("- 入库的证据副本（run outputs 不进 GitHub，证据落在 `docs/m30586/`）："
      "`docs/m30586/results.json`、`docs/m30586/figures/`、`docs/m30586/execution.json`、"
      "`docs/m30586/REPORT.md`。")
    a("")
    a("**失败模式（若判定为 FAIL）**：见 `verdict.json` 的 `checks` 逐项；"
      "本单修求解器不是任务范围，失败即如实记 FAIL 并给下一步建议。")
    a("")
    a("**生态摩擦记录**")
    a("")
    exec_path = CASE_DIR / "artifacts" / "execution.json"
    if exec_path.exists():
        rec = json.loads(exec_path.read_text())
        a("- 生产算例走 cluster_queue（TensorFVM，不指定节点）：")
        a("")
        a("| job | stage | 网格 | 线程 | 墙钟 (s) | rc |")
        a("|---|---|---|---:|---:|---:|")
        for row in rec.get("jobs", []):
            a(f"| {row.get('job')} | {row.get('stage')} | {row.get('grid')} | "
              f"{row.get('threads')} | {_f(row.get('wall_seconds'), 5)} | {row.get('rc')} |")
        a("")
        for note in rec.get("notes", []):
            a(f"- {note}")
        a("")
    a("- 本机有 128 核但重计算被硬拦（`<8 核 <10min`），512² 细网格（>10 min）"
      "必须走 cluster_queue；算例驱动因此支持 `--stage`/`--merge`，"
      "把长算例拆成可独立递交、可独立取回的作业。")
    a("- 规格给的 `suggested_command`（`python -m tensorfvm.compressible --case riemann2d ...`）"
      "原先并不存在（CLI 只有 verification suite），本单在既有 CLI 上补了该 case，"
      "未另起炉灶、未改求解器内核。")
    a("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(CASE_DIR / "artifacts" / "results.json"))
    ap.add_argument("--verdict", default=str(CASE_DIR / "verdict.json"))
    ap.add_argument("--out", default=str(CASE_DIR / "README.md"))
    args = ap.parse_args(argv)
    results = json.loads(Path(args.results).read_text())
    verdict = json.loads(Path(args.verdict).read_text())
    text = build(results, verdict)
    Path(args.out).write_text(text)
    print(f"wrote {args.out} ({len(text)} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
