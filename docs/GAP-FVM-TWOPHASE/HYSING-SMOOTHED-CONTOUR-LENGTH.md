# 气泡周长在哪一步缩短？

在 Hysing 第二工况的 1 × 2 m 槽内，直径 0.5 m 的气泡由静止上升。轻重两相密度为 1 和 1000 kg/m³。取互补分裂通量解在 3 s 的液相体积分数和 TP2D、FreeLIFE、MooNMD 的独立终态轮廓，检验圆度观测经过平滑后损失多少周长。每条独立轮廓先按单元交叠面积投影到目标网格。

```text
气相单元分数 → 四邻单元等权平均 → 四邻中心值平均到角点
  原始中心轮廓     平滑中心轮廓          平滑角点轮廓
```

各阶段用同一 0.5 水平追踪闭合线，累计所有闭合线的长度 P；孔洞从闭合面积中扣除。角点周长由独立的 ContourPy 提取器测量，再用原气相总面积 V 重构生产版圆度 2√(πV)/P。四个求解器终态和十二个同网格参考场均与原生产版行进方格计算吻合，相对差小于 2×10⁻¹²。

| 每直径格数 | 原始中心 P (m) | 平滑中心 P (m) | 平滑角点 P (m) | 三阶段气相闭合轮廓数 | 角点闭合面积圆度 | 轨迹圆度 |
|---:|---:|---:|---:|---|---:|---:|
| 8 | 2.076698 | 1.545858 | 1.527029 | 3 → 1 → 1 | 0.923088 | 1.028661 |
| 16 | 1.982501 | 1.770166 | 1.757254 | 3 → 1 → 1 | 0.873403 | 0.893892 |
| 24 | 2.083031 | 1.733744 | 1.723132 | 7 → 1 → 1 | 0.895688 | 0.911594 |
| 32 | 1.913976 | 1.846472 | 1.839398 | 3 → 1 → 1 | 0.849610 | 0.853973 |

在 32 格上，三组独立轮廓的原始中心周长到平滑角点周长分别变化如下。百分数以各自原始中心周长为分母。

- TP2D 从 2.108717 m 变为 1.836344 m，变化 -12.92%。
- FreeLIFE 从 2.785987 m 变为 1.953466 m，变化 -29.88%。
- MooNMD 从 2.122731 m 变为 1.845572 m，变化 -13.06%。

## 复算练习

把每个长度单位放大 100 倍，周长读数乘 100，面积读数乘 10000。圆度中的两个因子相消。再用首行数据比较两次处理各自的周长变化，结合闭合轮廓数解释为何较粗网格对卫星气泡敏感。

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_terminal_area_basis.py --trace-perimeter-stages ff-angular/src/assets/files/bubble2 "$d"/case2_complementary_split_{8,16,24,32}_history.json > /tmp/stages.json
diff -u "$d/case2_complementary_perimeter_stages.json" /tmp/stages.json
python -m pytest -q tests/test_hysing_terminal_area_basis.py
```

[完整轮廓读数](artifacts/leg_hysing/case2_complementary_perimeter_stages.json) · [气相总面积与闭合面积](HYSING-TERMINAL-AREA-BASIS.md)
