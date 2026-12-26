# 从 Hysing 压力场复算水槽壁面的净压力载荷

计算二维水槽中流体对四面槽壁的压力合力和关于槽中心的力矩。合力按单位出平面深度计，单位为 N/m；相应力矩单位为 N。由离壁最近的两层单元均值线性外推到墙面，按右壁减左壁、顶壁减底壁积分。求力矩时，在每个边界段内计入沿壁压力斜率的一阶矩。这样给全部压力加上同一常数时，合力和力矩都保持不变。载荷只包括压力贡献。

Hysing 工况二使用 1 × 2 m 封闭槽，初始气泡直径 0.5 m，液气密度为 1000、1 kg/m³，动力黏度为 10、0.1 Pa·s，重力为 0.98 m/s²，表面张力为 1.96 N/m。采用 Youngs 输运、互补分裂通量、RT0 毛细项和由已解析供体提供的曲率。各轨迹从静止起步到 0.025 s。分别用 SI 与长度 0.5 m、速度 0.7 m/s、密度 1000 kg/m³ 的换算单位独立推进，再将压力恢复为 Pa。

| 每直径格数 | SI 竖向压力合力 (N/m) | SI 减换算的竖向力 (N/m) | SI 减换算的中心力矩 (N) | 去均值最大压差 (Pa) |
|---:|---:|---:|---:|---:|
| 8 | -1646.2849 | -1.446e-12 | 5.8023e-14 | 2.4959e-12 |
| 16 | -1646.1312 | 2.5882e-12 | -2.679e-13 | 2.286e-11 |
| 32 | -1646.3827 | 5.1517e-11 | 3.0298e-12 | 3.1821e-10 |

短窗检验单位转换与壁面积分。向下的净压力合力记为负值。不同轨迹的局部压差与整壁积分有不同量纲；计算会另外检验先对压力作差再积分，与积分后对载荷作差的结果相符。3 s 气泡形状和速度需要独立长窗验证。

## 独立解析参考和回归

令槽中心为坐标原点，宽 W、高 H，压力取 p=C+ax+by+cxy。散度定理给出单位深度净力 WH(a,b)，中心力矩为 cWH(W²−H²)/12。单元中心的取值恰等于该双线性场的单元均值。用三张长宽比不同的网格、两种压力基准核对数值积分，另对静水柱及常压场做回归。每个动态工况的两次计算逐字节一致。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for n in 8 16 32; do
  python scripts/verify_rt0_independent_clocks.py --case 2 --cells "$n" --duration .025 --model rt0_capillary --face-curvature height_circular_resolved_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --pressure-regions --wall-load --complementary-split-flux --check-against "$d/hysing_wall_pressure_startup.json"
done
python -m pytest -q tests/test_tank_pressure_load.py
```

[完整压力、载荷与单位回归](artifacts/leg_hysing/hysing_wall_pressure_startup.json) · [32 格工况的 3 s 对照](HYSING-COMPLEMENTARY-SPLIT-32.md)

[在自然时间步之间比较压力轨迹](HYSING-PRESSURE-SAMPLING.md)

[在轨迹参考时刻读取压力载荷](HYSING-OBSERVED-WALL-LOADS.md)
