# 一个邻格的体积分数有偏差时，如何选择界面法向？

在 5 × 5 个单位正方形上放置一条已知直线，考察中心格的 3 × 3 邻域。外法向与 x 轴成 15°、30°、45°、60° 或 75°；每种方向取三种截距。若 X、Y 在单位格内均匀分布，液体面积分数等于 P(nx X + ny Y ≤ c)，用两个均匀变量卷积的解析分段二次公式求出。由此可直接用给定角度检查法向误差。

扰动幅值取 0.05 或 0.20。每次只改变中心格周围八格之一的面积分数，分别尝试正负号，保留落在 [0,1] 的样本。ELVIRA 从同样的方向候选中选择平面，两种规则分别累计九格残差的平方或绝对值。两者都依据中心格体积分数确定截距。

从表中比较均方根与最大角误差。0.05 扰动时绝对残差降低总体 RMS，最差样本却由 1.397° 升至 1.584°。0.20 扰动时两项指标均降低。这组结果描述单次界面拟合，三秒气泡轨迹另用外部速度和轮廓检验。

练习：对 0.20 扰动计算两种规则的 RMS 相对变化，并检查无扰动行能否在双精度舍入范围内恢复原方向。要在求解器中试用，可设置 TwoPhaseConfig 的 plic_reconstruction 为 elvira_l1。

| 单邻格分数改变量的绝对值 | 样本数 | ELVIRA RMS (°) | 绝对残差 RMS (°) | ELVIRA 最大 (°) | 绝对残差最大 (°) |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 15 | 4.63217e-15 | 4.63217e-15 | 7.10543e-15 | 7.10543e-15 |
| 0.05 | 154 | 0.779185 | 0.579297 | 1.39718 | 1.58357 |
| 0.2 | 138 | 2.98354 | 1.89971 | 6.52962 | 5.95324 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_plic_single_neighbour_error.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/elvira_single_neighbour_residuals.json
python -m pytest -q tests/test_vof_plic_interface.py
```

[完整误差和样本数](artifacts/leg_hysing/elvira_single_neighbour_residuals.json) · [ELVIRA 候选构造的原始研究](https://doi.org/10.1016/j.jcp.2003.12.023)
