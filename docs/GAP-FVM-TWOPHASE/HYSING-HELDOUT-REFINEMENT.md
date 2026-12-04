# 用前三个网格预测 Hysing 的第四个网格

Hysing 工况二的 1 × 2 m 封闭水槽内，直径 0.5 m 的气泡由静止上升。液气密度分别为 1000、1 kg/m³，动力黏度分别为 10、0.1 Pa·s，重力加速度为 0.98 m/s²，表面张力为 1.96 N/m。固定 Youngs 输运、RT0 毛细项、曲率计算和整槽边界，读取每初始气泡直径 16、24、32、48 格的原始轨迹。

在两个半程窗口及它们的并集上，分段线性积分平均上升速度、质心高度与圆度。只用前三个网格的观测值拟合 Q(n)=L+B/nᵖ，n 为每直径格数，p>0。首先检验相邻差值的符号；令 a=ln(24/16)、b=ln(32/24)，正阶模型要求差值比 (Q₁₆−Q₂₄)/(Q₂₄−Q₃₂) 大于 a/b。通过后按真实网格比求根。计分时将预测值与实际 48 格计算比较，另保留直接沿用 32 格的误差和独立参考均值。不同网格各自选取时间步，所得阶数只描述这些完整计算。

| 时间窗 (s) | 可拟合量 | 表观阶数 | 预测值减 48 格实测 | 32 格减 48 格实测 |
|---|---|---:|---:|---:|
| 0.0125–1.5 | 圆度 | 2.161 | +0.0000445 | +0.0007546 |
| 1.5–3 | 质心高度 | 0.504 | +0.502 mm | +2.208 mm |
| 0.0125–3 | 质心高度 | 0.363 | +0.194 mm | +1.316 mm |

九组窗口与观测量组合中仅三组存在正阶解，三组预测均比直接沿用 32 格更接近 48 格。三个速度窗口都无法拟合。后半程的平均圆度在 16、24、32 格依次为 0.8430、0.8238、0.8002，差值增大；48 格实测为 0.7881，外部三组平均圆度为 0.6080–0.6787。后半程应保留实测网格差和外部差异，继续检查几何测量与界面输运。全程与半程窗口共享数据，这九组不构成九次独立试验。

[全部数值、参考均值及输入摘要](artifacts/leg_hysing/case2_heldout_refinement.json) · [各组外部参考的细化幅度](HYSING-PUBLISHED-REFINEMENT.md) · [圆度观测误差分解](HYSING-TRANSPORT-CIRCULARITY-BIAS.md)

## 复算

两次后处理输出逐字节相同。用已知 0.1、1、2、5 阶的序列检验非等比网格上的求根和预测，同时检验变号、正阶解不存在和零阶边界。

```sh
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_heldout_refinement.py ff-angular/src/assets/files/bubble2 "$d" > /tmp/refinement.json
diff -u "$d/case2_heldout_refinement.json" /tmp/refinement.json
python -m pytest -q tests/test_hysing_heldout_refinement.py tests/test_hysing_peak_sampling.py
```
