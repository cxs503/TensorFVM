# 矩形单元里，怎样从物理法向得到 PLIC 切面的侧面占比？

PLIC 切面使用单位方格内的坐标 ξ=x/Δx、η=y/Δy。物理法向 (nₓ,nᵧ) 必须先逐分量乘以 Δx、Δy，再归一化，才能用来切割单位方格。Youngs 的 Sobel 梯度可直接在单位方格上计算，得到同一结果。若需要物理单位法向，再把单位方格法向逐分量除以网格间距并归一化。

在 12×12 网格放置 ξ+η=s 的直线及其纵向镜像，取两种亚格偏移、三种长宽比。利用三角形面积给出每个单元的精确液相分数；液相在右侧面的占比为 clamp(s−1,0,1)。排除外边界的填充模板，逐个混合单元核对侧面占比和物理法向夹角。

用同一次重构的体积分数解平面常数时，采用错误法向也可能完全恢复单元面积。右侧面占比和物理夹角能单独检出这个问题。该案例验证给定的平面与网格比例；随气泡运动的整体误差仍由相应的动态案例衡量。

| Δx/Δy | 方法 | 最差物理夹角误差 (°) | 最差右侧面占比误差 |
|---:|---|---:|---:|
| 1 | 直接使用物理法向的对照 | 0 | 1.11022e-16 |
| 1 | Youngs（修正） | 0 | 1.11022e-16 |
| 1 | ELVIRA | 6.36111e-15 | 1.38778e-16 |
| 1 | LVIRA | 6.36111e-15 | 1.38778e-16 |
| 3 | 直接使用物理法向的对照 | 12.0948 | 0.313333 |
| 3 | Youngs（修正） | 2.13358e-15 | 1.11022e-16 |
| 3 | ELVIRA | 6.40074e-15 | 1.38778e-16 |
| 3 | LVIRA | 6.40074e-15 | 1.38778e-16 |
| 0.3333 | 直接使用物理法向的对照 | 12.0948 | 0.256218 |
| 0.3333 | Youngs（修正） | 2.13358e-15 | 1.11022e-16 |
| 0.3333 | ELVIRA | 2.13358e-15 | 1.38778e-16 |
| 0.3333 | LVIRA | 6.40074e-15 | 1.38778e-16 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_vof_plic_interface.py tests/test_two_phase_plic_vof.py
python scripts/verify_plic_rectangular_plane.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/plic_rectangular_plane.json
```

[12 组正反斜率、偏移和网格比例的逐项结果](artifacts/leg_hysing/plic_rectangular_plane.json)
