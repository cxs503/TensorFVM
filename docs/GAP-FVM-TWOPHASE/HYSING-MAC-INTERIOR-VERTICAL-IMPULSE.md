# 固定端面的半格质量如何影响气泡的竖向动量核算？

Hysing 工况二的完整封闭水槽，直径 0.5 m，水槽 1 × 2 m，液气密度分别为 1000 和 1 kg/m³，动力黏度为 10 和 0.1 Pa·s，重力加速度为 0.98 m/s²，表面张力为 1.96 N/m。采用 RT0 毛细力、已解析曲率供体、Youngs 输运和互补通量，在每直径 8、16、32 格下分别用 SI 和换算单位复算。每个接受步均使用实际物理时间步长的右端载荷，在 0.025、0.05、0.1 s 精确停步。

原对照积分的是封闭槽的外部压力与全体流体的重力。新对照在速度可变化的内面上核算竖向压力差和重力。每个内面取相邻单元各一半质量；因此全槽质量与内面质量相差顶底两排各半格。竖向压力差沿列相加后，只留下底排与顶排的单元压力。这一对照独立于 RT0 界面跳跃和密度加权的速度修正，不能把其中的压差项直接解释为 RT0 对气泡所作的功。

| 每直径格数 | 全槽剩余项 | 压力冲量变化 | 重力冲量变化 | 内面剩余项 |
|---:|---:|---:|---:|---:|
| 8 | -0.00024688321 | -6.1259025 | 6.125 | 0.00065559316 |
| 16 | -0.01148947 | -3.062642 | 3.0625 | -0.011347426 |
| 32 | -0.012948715 | -1.5312671 | 1.53125 | -0.012931609 |

表中均为 0.1 s 的累计量，单位 N·s/m。变化取内面减全槽，剩余项为观测到的动量变化减两种冲量。独立的分层静水压力场在每个内部面精确抵消对应重力；三网格实际轨迹将全槽的全部原始观测逐项重现。

## 独立对照与复算

每步检查内面压差之和与首末排压力差，检查内面重力与扣除顶底半格后的全槽重力。与已归档全槽记录逐项比对，两次完整计算输出相同。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_vertical_impulse.py --interior-faces > /tmp/interior.json
diff -u docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_mac_interior_vertical_impulse.json /tmp/interior.json
python -m pytest -q tests/test_tank_pressure_load.py
```

[六组完整记录](artifacts/leg_hysing/case2_mac_interior_vertical_impulse.json) · [原全槽冲量对照](HYSING-TANK-VERTICAL-IMPULSE.md)
