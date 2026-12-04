# 加密到 48 格以后，气泡上升速度的额外误差出现在哪个时段？

采用完整 Hysing 工况二，每直径选 32 和 48 格，各自用 Youngs 或 ELVIRA 输运，从静止推进至 3 s。在模拟的原始时间步及 TP2D、FreeLIFE、MooNMD 三组参考的全部采样时刻上线性插值，并加入 0.75、1.5、2.25 s 三个分界点。

在每段上精确积分分段线性速度差的平方。表中 RMS 以三组参考速度的逐时平均值为参照。将各窗口 RMS 的平方乘以时长后相加，应恢复整个 0.01–3 s 的误差积分。同样核对参考组自身离散程度以及每组误差的合并 RMS。归档也保留了相同窗口上的质心高度和圆度结果。

分别在 0.01–1.5 s 与 1.5–3 s 取原始轨迹上的最高速度，再直接比较各组独立参考。三组参考第二峰的范围为 239.3332–244.0192 mm/s。窗口 RMS 描述一整段运动，峰值只描述该窗口内的一个时刻。

窗口和全程 RMS 的单位为 mm/s。

| 格数 | 输运 | 0.01–0.75 s | 0.75–1.5 s | 1.5–2.25 s | 2.25–3 s | 全程 RMS | 第二峰值及时间 |
|---:|---|---:|---:|---:|---:|---:|---|
| 32 | youngs | 1.1380 | 1.6778 | 3.0875 | 2.7548 | 2.3068 | 237.0183 mm/s，1.98240 s |
| 48 | youngs | 0.6201 | 2.5543 | 3.8929 | 1.9000 | 2.5375 | 236.7415 mm/s，2.03508 s |
| 32 | elvira | 1.1386 | 1.4323 | 2.9316 | 3.2538 | 2.3763 | 236.6081 mm/s，1.98000 s |
| 48 | elvira | 0.6093 | 2.3627 | 3.7627 | 2.0581 | 2.4710 | 236.0461 mm/s，2.03303 s |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
files=("$d"/case2_transport_{youngs,elvira}_history_{32,48}.json)
python scripts/verify_hysing_trajectory_spread.py "$ref" "${files[@]}" --split-at .75 1.5 2.25 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_time_error_windows_32_48.json
python scripts/compare_hysing_peak_sampling.py "$ref" "${files[@]}" --identify-reconstruction --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_speed_extrema_32_48.json
```

[分窗误差](artifacts/leg_hysing/case2_time_error_windows_32_48.json) · [两次峰值与独立参考](artifacts/leg_hysing/case2_speed_extrema_32_48.json) · [输运与末态轮廓](HYSING-CASE2-TRANSPORT-48.md)
