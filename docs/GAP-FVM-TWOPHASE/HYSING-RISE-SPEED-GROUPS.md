# 用实测上升速度还原 Hysing 工况一、二的瞬时相似数

初始直径 D=0.5 m，重力 g=0.98 m/s²，槽宽 1 m、高 2 m。液体密度 ρ=1000 kg/m³、黏度 μ=10 Pa·s。工况一和二的表面张力 σ 分别为 24.5 和 1.96 N/m；气相密度分别为 100 和 1 kg/m³，黏度分别为 1 和 0.1 Pa·s。每直径 8 格，Youngs 输运、RT0 毛细压力、从静止起算。材料与三组公开速度历史分别取自[原文](https://doi.org/10.1002/fld.1934)和[参考轨迹](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)。

比较时刻为 0.05、0.10、0.15 s，速度按相邻接受步插值。令 u 为该时刻气相平均竖直速度的绝对值，采用 Re=ρuD/μ、We=ρu²D/σ、Ca=μu/σ、Fr=u/√(gD)。JSON 另存带符号的速度。重力尺度的参考 Re=35 描述工况输入，本表的 Re 随实际速度变化。

| 0.15 s | Youngs 速度 (m/s) | Youngs Re | 三组参考 Re 范围 | Youngs We | 三组参考 We 范围 |
|---|---:|---:|---:|---:|---:|
| 工况一 | 0.07269906 | 3.634953 | 3.596978–3.630372 | 0.107860 | 0.105618–0.107589 |
| 工况二 | 0.08962629 | 4.481314 | 4.343570–4.410130 | 2.049202 | 1.925163–1.984617 |

工况二的 We 比三组参考高 0.064585 至 0.124038。独立用 SI 量代入四个公式，六次运行中的最大相对换算误差为 4.45×10⁻¹⁶ 以内。两次全套运行的输出逐字节相同。这项独立检验覆盖短窗、粗网格上的单位和参考量。换算误差与相对公开速度历史的物理偏差应分别读取。

## 复算

从仓库根目录运行，六组组合涵盖两种工况以及三套基准单位。长度、速度、密度基值分别为 (1,1,1)、(0.5,0.7,1000)、(0.37,0.43,823)，均以 SI 表示。公开 CLI 的可选参数 `--rise-speed-groups` 在速度取样行返回参考与各测量方法的四个相似数。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_rise_groups.py "$d/featflow_trajectory_reference.json" > /tmp/rise-groups.json
diff -u "$d/rise_speed_groups.json" /tmp/rise-groups.json
python -m pytest -q tests/test_hysing_unit_scales.py
```

[完整计算记录](artifacts/leg_hysing/rise_speed_groups.json)
