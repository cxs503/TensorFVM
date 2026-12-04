# 沿上升速度积分，能否恢复 32 和 48 格的气泡质心位移？

取 Hysing 工况二的完整水槽，沿用 Youngs 和 ELVIRA 两个输运法向以及相同的 RT0 压力、曲率和材料。连续不可压两相流中，封闭气泡的质心位移等于其平均垂直速度对时间的积分。截取所有独立数据集都有记录的 0.01–3 s，用同一关系分别检查每一条原始时间序列。

在四个物理窗口的边界线性插值质心与速度。质心位移取终值减初值，速度积分对每一段线性插值用梯形精确积分。表中记录前者减后者，正值代表质心的上移超过速度积分。四段位移之和与直接对整段计算的位移相核对。

对 TP2D、FreeLIFE 和 MooNMD 直接使用各组发布的质心及速度，不把任何一组的差值事先置零。由于原始采样、离散观测量和物理场均可能影响这个诊断，残差变小只能说明本轨迹的两种观测量更一致；速度曲线与独立参考的偏差见分窗 RMS 对照。

位移、积分和残差均以 mm 计；四个分窗列展示残差。

| 轨迹 | 0.01–0.75 s | 0.75–1.5 s | 1.5–2.25 s | 2.25–3 s | 全程质心位移 | 全程速度积分 | 全程残差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TP2D | -1.04004 | -1.33327 | -2.30518 | -2.43993 | 638.00160 | 645.12002 | -7.11842 |
| FreeLIFE | -1.84525 | -2.09816 | -3.39898 | -2.96768 | 624.85985 | 635.16993 | -10.31008 |
| MooNMD | -0.04970 | -0.02636 | 0.03880 | 0.30516 | 637.66775 | 637.39983 | 0.26791 |
| 32 格 youngs | -0.03480 | 0.01943 | 0.55575 | 0.38853 | 639.54297 | 638.61406 | 0.92891 |
| 48 格 youngs | -0.01090 | 0.00777 | 0.24556 | 0.17756 | 636.48916 | 636.06917 | 0.41999 |
| 32 格 elvira | -0.03360 | 0.01071 | 0.58318 | 0.23557 | 640.27366 | 639.47780 | 0.79586 |
| 48 格 elvira | -0.00827 | 0.00292 | 0.23772 | 0.11508 | 636.83680 | 636.48935 | 0.34745 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
files=("$d"/case2_transport_{youngs,elvira}_history_{32,48}.json)
python scripts/verify_hysing_centroid_speed_windows.py "$ref" "${files[@]}" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_centroid_speed_windows_32_48.json
```

[逐窗位移及三组参考原始摘要](artifacts/leg_hysing/case2_centroid_speed_windows_32_48.json) · [独立速度 RMS 与峰值](HYSING-SPEED-WINDOWS-32-48.md)
