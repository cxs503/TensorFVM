# Hysing 工况二的左右卫星气泡离计算界面有多远？

TP2D 的三秒末态有两条分离的小气泡轮廓。沿每条参考轮廓取点，计算到最近一条计算界面线段的欧氏距离，再按弧长求平均。取这些距离的最大值，得到从参考到计算界面的有向 Hausdorff 距离。计算界面取单元中心液相分数 0.5 的等值线，包含所有连通分支。

参考线段按最长 0.02 mm 细分，用子段中点积分。点到目标折线的距离每移动 1 mm 至多改变 1 mm，因此有向最大距离的不确定区间宽度至多约 0.01 mm，弧长平均的采样误差至多约 0.005 mm。解析平行线与分离线段分别检验平均距离和极值区间。

先将 TP2D 轮廓积分为相同网格上的体积分数，再提取 0.5 等值线，得到观察网格本身带来的距离。接着读出两条 LVIRA 轨迹：一条使用原步长，另一条仅将 2–3 s 的步长减半。用完全相同的观察方法分别量测左右两侧。

练习：比较 32 格的左右平均距离，以及直接采用 TP2D、FreeLIFE、MooNMD 原始轮廓时的参考差异。若 0.5 等值线消失，仍可有低于半格占比的气相；此处距离只评价可见的等值线。

距离积分包含公开多边形从末点回到首点的闭合边，计算等值线沿其实际输出的线段积分。

| 每直径格数 | 场 | 等值线条数 | 左平均 (mm) | 右平均 (mm) | 左有向最大值区间 (mm) |
|---:|---|---:|---:|---:|---|
| 24 | 同网格 TP2D | 3 | 5.1280 | 5.0960 | 13.0182 – 13.0282 |
| 24 | 原时间步 | 3 | 9.7873 | 9.7714 | 21.4616 – 21.4716 |
| 24 | 末秒半步长 | 3 | 12.6315 | 11.6011 | 26.5760 – 26.5860 |
| 32 | 同网格 TP2D | 3 | 1.7640 | 1.7599 | 5.1857 – 5.1957 |
| 32 | 原时间步 | 1 | 334.5008 | 334.5571 | 354.9888 – 354.9988 |
| 32 | 末秒半步长 | 2 | 334.4273 | 38.9190 | 354.9151 – 354.9251 |

| 目标参考轮廓 | 左平均距离 (mm) | 右平均距离 (mm) |
|---|---:|---:|
| TP2D | 0.0000 | 0.0000 |
| FreeLIFE | 9.8886 | 9.8675 |
| MooNMD | 43.2228 | 43.2486 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/verify_hysing_satellite_contour_distance.py ff-angular/src/assets/files/bubble2 docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_satellite_contour_distance.json
python -m pytest -q tests/test_hysing_satellite_contour_distance.py
```

[逐侧数值、摘要与采样误差界](artifacts/leg_hysing/case2_satellite_contour_distance.json) · [原始轨迹](HYSING-LVIRA-LAST-SECOND-STEP.md)
