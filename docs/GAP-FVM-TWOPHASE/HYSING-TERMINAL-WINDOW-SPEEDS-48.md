# 如何用两种观测量核对气泡末段的平均上升速度？

使用 Hysing 工况二每直径 48 格的完整水槽轨迹。分别选取 2.25–3 s 和 2.625–3 s，使两种输运方法与 TP2D、FreeLIFE、MooNMD 共享同一物理时段。

第一种方法将质心的高度变化除以时长。第二种方法按原始时间采样间隔，用梯形公式积分气相平均速度，再除以时长。窗口端点采用相邻样本线性插值。缩短窗口后，以相同方法重新计算三组参考和两组求解结果。

练习：取同一行的求解速度减去对应参考速度，再分别比较两种窗口的误差符号。不同组的质心与速度来自各自发布的记录，因此两种观测量分别与各自的参考列比较。

表内速度和误差均为 mm/s。

| 方法 | 窗长 (s) | 参考组 | 求解质心速度 | 参考质心速度 | 有符号误差 | 求解气相速度 | 参考气相速度 | 有符号误差 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| youngs | 0.75 | TP2D | 218.0478 | 216.6840 | 1.3638 | 217.8111 | 219.9372 | -2.1262 |
| youngs | 0.75 | FreeLIFE | 218.0478 | 207.1783 | 10.8695 | 217.8111 | 211.1352 | 6.6759 |
| youngs | 0.75 | MooNMD | 218.0478 | 217.6661 | 0.3817 | 217.8111 | 217.2592 | 0.5519 |
| youngs | 0.375 | TP2D | 215.2179 | 214.5867 | 0.6312 | 215.0665 | 216.7071 | -1.6405 |
| youngs | 0.375 | FreeLIFE | 215.2179 | 203.3441 | 11.8738 | 215.0665 | 207.1257 | 7.9408 |
| youngs | 0.375 | MooNMD | 215.2179 | 214.5917 | 0.6261 | 215.0665 | 214.1399 | 0.9266 |
| elvira | 0.75 | TP2D | 218.1581 | 216.6840 | 1.4741 | 218.0047 | 219.9372 | -1.9325 |
| elvira | 0.75 | FreeLIFE | 218.1581 | 207.1783 | 10.9799 | 218.0047 | 211.1352 | 6.8695 |
| elvira | 0.75 | MooNMD | 218.1581 | 217.6661 | 0.4920 | 218.0047 | 217.2592 | 0.7455 |
| elvira | 0.375 | TP2D | 215.2695 | 214.5867 | 0.6828 | 215.2227 | 216.7071 | -1.4843 |
| elvira | 0.375 | FreeLIFE | 215.2695 | 203.3441 | 11.9254 | 215.2227 | 207.1257 | 8.0970 |
| elvira | 0.375 | MooNMD | 215.2695 | 214.5917 | 0.6778 | 215.2227 | 214.1399 | 1.0829 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/compare_hysing_late_windows.py "$ref" "$d"/case2_transport_{youngs,elvira}_history_48.json --identify-reconstruction --check-against "$d"/case2_terminal_window_speeds_48.json
```

[可复算的逐组误差](artifacts/leg_hysing/case2_terminal_window_speeds_48.json) · [完整工况和轨迹](HYSING-CASE2-TRANSPORT-48.md)
