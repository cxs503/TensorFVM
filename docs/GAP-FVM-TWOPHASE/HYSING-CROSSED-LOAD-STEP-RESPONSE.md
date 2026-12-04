# 同一对相场换用四个步长，毛细面力对压力差的贡献会改变多少？

取 Hysing 工况二每气泡直径 24 格的两份三秒相场。一份直接用 SI 计算，另一份来自独立推进后换回 SI 的气泡单位计算。四组单步预测都用同一份 SI 初始速度、重力和初始扫掠次序。各时间步分别从这对场重新起算。

对每个步长先保存两个相场在输运之后生成的毛细面力，再在相同接收相场上互换面力，得到四份压力。设 Pij 为接收相场 i 使用面力 j 的压力。取 [(P01−P00)+(P11−P10)]/2 为面力来源项，另将 [(P10−P00)+(P11−P01)]/2 归入接收相场项。程序逐格核对两项之和等于 P11−P00。

压力差先去除空间均值，再算 RMS。协方差份额是各分项与总场的协方差除以总场方差，允许一项超过 100% 而另一项为负。Δt 乘总压力差 RMS 给出这一步的压力冲量差 RMS，量纲为 Pa·s。

练习：从 0.05 ms 到 0.4 ms 分别计算总压差 RMS 和冲量 RMS 的比值，再找出接收相场协方差改变符号的区间。这个试验测量已知末态上的单步响应，使用的四个步长均在两份输入场的稳定步长内。

| 步长 (ms) | 面力项 RMS (Pa) | 接收相场项 RMS (Pa) | 总 RMS (Pa) | 压力冲量 RMS (Pa·s) | 面力协方差占比 (%) |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.6224832 | 0.07831575 | 0.6137039 | 3.06852e-05 | 100.6265 |
| 0.1 | 0.6079777 | 0.07865616 | 0.5997613 | 5.997613e-05 | 100.5194 |
| 0.2 | 0.578966 | 0.07928806 | 0.5720433 | 0.0001144087 | 100.2569 |
| 0.4 | 0.5208237 | 0.08070441 | 0.5172611 | 0.0002069044 | 99.47396 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_load_step_response.py "$d/case2_24_paired_physical_state.npz" "$d/case2_crossed_face_loads.json" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_crossed_load_step_response.json
```

[四个稳定步长的重新投影结果](artifacts/leg_hysing/case2_crossed_load_step_response.json) · [0.1 ms 独立对照](HYSING-CROSSED-FACE-LOADS.md) · [原始相场与速度](artifacts/leg_hysing/case2_24_paired_physical_state.npz)
