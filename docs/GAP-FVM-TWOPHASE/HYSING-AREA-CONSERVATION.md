# Hysing 气泡的绝对面积与输运漂移

两个工况均在 1 × 2 m 的封闭二维槽中从半径 0.25 m 的圆盘出发。在不可压、无质量交换的模型下，气体面积应保持 π/16 m²。分别核对每直径 48 格的两条 TensorFVM 全槽轨迹、22 张公开时间序列表和 17 个公开末态轮廓。材料、初始条件、所用求解轨迹及参考发布级别见[工况与速度回归](HYSING-PUBLISHED-REFINEMENT.md)。

以首个可用样本为输运漂移的基线，以解析圆盘为绝对面积基线。在每条记录的原始时间节点和插值得到的终点取最大绝对漂移。主比较终点为 3 s，未覆盖全程的记录只使用自己的时间范围。末态轮廓由闭合线段的鞋带公式和水平分段积分分别求面积。下列有符号偏差均为测量减去解析面积，单位为 cm²。

| 工况 | 轨迹或最细参考 | 首样本偏差 | 3 s 表值偏差 | 相对首样本的峰值漂移 | 末态轮廓偏差 |
|---|---|---:|---:|---:|---:|
| 一 | TensorFVM / ELVIRA | 0 | +7.33×10⁻¹¹ | 7.36×10⁻¹¹ | — |
| 一 | TP2D | −0.13541 | −0.04541 | 0.41000 | −0.05161 |
| 一 | FreeLIFE | −0.22361 | −0.18511 | 0.06800 | −0.18508 |
| 一 | MooNMD | — | — | — | −1.10128 |
| 二 | TensorFVM / Youngs | 0 | +2.27×10⁻¹⁰ | 2.27×10⁻¹⁰ | — |
| 二 | TP2D | −0.01541 | −0.01541 | 0 | −0.01284 |
| 二 | FreeLIFE | −0.19191 | +0.04369 | 0.33260 | +0.04367 |
| 二 | MooNMD | — | — | — | −1.67085 |

MooNMD 的七张时间序列表在面积列均填零，仅从可用末态轮廓计算面积。TP2D 工况二的各级表值在发布精度下均保持常数，但与解析面积的偏差随级别而变。工况一 TP2D 的 4 级轮廓面积比 3 s 表值小 4.48956 cm²，7 级只小 0.00620 cm²。两种面积观测应保留各自来源。

TensorFVM 守恒的是总气体面积。工况二在 48 格上仍有明显的裙部位置差异，见[同一末态的轮廓对照](HYSING-PUBLISHED-SHAPE-LEVELS.md)。上述结果来自对已有完整轨迹的两次独立后处理，输出逐字节相同。

## 复算

```sh
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_area_conservation.py ff-angular/src/assets/files/bubble2 "$d" > /tmp/hysing-area.json
diff -u "$d/area_conservation.json" /tmp/hysing-area.json
python -m pytest -q tests/test_hysing_area_conservation.py tests/test_hysing_polygon_consensus.py
```

[完整面积及输入摘要](artifacts/leg_hysing/area_conservation.json) · [外部数据](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)
