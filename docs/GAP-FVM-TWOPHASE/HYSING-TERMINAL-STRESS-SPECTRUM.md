# 气泡上升并变形后，黏性项的稳定步长还和初始圆泡一样吗？

取 Hysing 工况二的完整水槽，每直径 32 和 48 格。液相和气相密度为 1000 和 1 kg/m³，动力黏度为 10 和 0.1 Pa·s。两种输运重构分别为 Youngs 和 ELVIRA。对照时保持网格、壁面条件和应力算子相同，只将初始圆盘的液体体积分数替换为 3 s 归档场。

分别在初态和末态依据独立的离散应变能和面质量计算最大特征值 λ。将对应特征向量代入求解器应力散度核对残差。冻结该体积分数场时，2/λ 给出显式 Euler 法应用于单独黏性算子的上限。另以求解器使用的行和界计算其黏性候选步长。

练习：先用同一网格两行的黏性上限比较末态形状的影响，再用末态候选步长除以末态上限，计算保守程度。完整气泡轨迹每步还涉及对流、毛细作用与结束时间截断，因此表中候选值只描述黏性约束。每条轨迹的 SHA-256 随结果归档。

| 每直径格数 | 输运 | 初态上限 (ms) | 初态候选 (ms) | 末态上限 (ms) | 末态候选 (ms) | 上限变化 (%) | 末态模态相对残差 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 32 | youngs | 0.306123 | 0.2808656 | 0.3064024 | 0.252436 | +0.09128 | 7.73e-12 |
| 32 | elvira | 0.306123 | 0.2808656 | 0.3064033 | 0.2516003 | +0.09155 | 8.07e-12 |
| 48 | youngs | 0.135815 | 0.1244535 | 0.1358651 | 0.1135472 | +0.03686 | 7.27e-12 |
| 48 | elvira | 0.135815 | 0.1244535 | 0.1358649 | 0.1147633 | +0.03673 | 7.32e-12 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
files=(); for n in 32 48; do for m in youngs elvira; do files+=("$d/case2_transport_${m}_history_${n}.json"); done; done
python scripts/verify_hysing_terminal_stress_spectrum.py "${files[@]}" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_terminal_stress_spectrum.json
```

[初态与末态黏性谱及输入文件摘要](artifacts/leg_hysing/hysing_terminal_stress_spectrum.json) · [初始频谱与壁面处理](HYSING-INITIAL-STRESS-SPECTRUM.md) · [归档轨迹与参考对照](HYSING-CASE2-TRANSPORT-48.md)
