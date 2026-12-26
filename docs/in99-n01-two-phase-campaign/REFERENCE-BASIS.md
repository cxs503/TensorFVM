# Eo=10 气泡的工况、速度单位与测量窗口

IN99-N01 中每直径 16 格、槽宽四个直径的算例给出 0.434805 个重力速度单位。它是最后四分之一时段内逐接受步取样的形心差分速度算术均值。按同一归一化，三维无界关联式给出 √(2.14/10 + 0.505) = 0.847939，相对偏差为 −48.7221%。这个偏差包含物理工况和离散化的影响，现有数据不能定量拆分两者。

| 工况 | Eo（以液体密度计算） | Morton 数 | 重力 Reynolds 数 | 液气密度比 | 液气黏度比 | 槽宽 / 初始直径 |
|---|---:|---:|---:|---:|---:|---:|
| IN99-N01 | 10 | 0.00100000 | 30.80070 | 10 | 55 | 4 |
| Hysing 工况一 | 10 | 0.0005997501 | 35 | 10 | 10 | 2 |

Hysing 工况一的初始直径 D=0.5 m，重力 g=0.98 m/s²。两相密度为 1000、100 kg/m³，动力黏度为 10、1 Pa·s，表面张力为 24.5 N/m。重力速度 U=√(gD)=0.7 m/s，时间单位 D/U=5/7 s。两组 Reynolds 数采用 ρₗUD/μₗ。Morton 数采用 gμₗ⁴(ρₗ−ρᵍ)/(ρₗ²σ³)。[Hysing 等，Table I](https://doi.org/10.1002/fld.1934)

## 独立参考

将无量纲窗口 [1.875, 2.5] 映射到 Hysing 时间，得到 [1.339285714, 1.785714286] s。对各组自己的非均匀时间节点，在线性插值补齐两个端点后按时间积分气相平均速度。独立地用两个端点之间的形心高度差除以时长。下表最后一列量化这两种读数之差。各组的形心和相速度均来自该组公开数据。这里有统一的时间窗，材料、几何和取样定义仍有差异。

| 参考 | 窗内气相均速 (m/s) | 均速 / U | 形心割线速度 (m/s) | 气相均速减割线速度 (mm/s) |
|---|---:|---:|---:|---:|
| TP2D | 0.21565145 | 0.30807350 | 0.21550255 | 0.14890 |
| FreeLIFE | 0.21626905 | 0.30895578 | 0.21515726 | 1.11179 |
| MooNMD | 0.21568066 | 0.30811523 | 0.21567737 | 0.00329 |

## 当前求解器重放

CPU、PyTorch 2.7.1、单线程，从静止推进 254 步到 t*=2.5。末窗速度为 0.43297610，较历史记录低 0.42066%，相对三维关联式的偏差为 −48.93781%。两次独立重放的末态相分数哈希一致；与历史场逐格比较，最大绝对差为 0.510991，绝对差面积积分为 0.218720 D²。历史与当前计算的末窗速度接近，界面未逐格重现。最大单步相对体积漂移为 9.43×10⁻¹⁵。该对比没有定位差异产生的版本或运行环境因素。

## 复现

从仓库根目录运行。脚本读取历史求解记录，独立重算关联式和三组轨迹的窗口统计，再逐格比较重放后的末态气相分数。原始输入哈希与全精度结果见[归档 JSON](reference_basis.json)。

```sh
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m tensorfvm.verification.two_phase_campaign --leg bubble --level 1 --cells 16 --threads 1 --output /tmp/eo10
python scripts/verify_campaign_reference_basis.py ff-angular/src/assets/files/bubble2 --rerun-legs /tmp/eo10/legs > /tmp/reference.json
diff -u docs/in99-n01-two-phase-campaign/reference_basis.json /tmp/reference.json
python -m pytest -q tests/test_two_phase_campaign.py
```

## 同一台 CPU 重放归档时的求解器

从归档提交和当前提交各自运行两遍同一工况，只使用一个 PyTorch 计算线程。每个提交的两遍结果逐格一致。将原始历史记录作为第三组，分别比较最后四分之一时段的速度和末态相分数。

| 来源 | 速度 / √(gD) | 步数 |
|---|---:|---:|
| 原始历史数据 | 0.43480517 | 254 |
| 归档源码重放 | 0.43511636 | 254 |
| 当前源码重放 | 0.43297610 | 254 |

| 对比（后者减前者） | 速度差 / √(gD) | 逐格最大绝对差 | 绝对差面积积分 (D²) |
|---|---:|---:|---:|
| 历史数据 → 归档源码重放 | 0.0003111905 | 0.45833015 | 0.21605818 |
| 归档源码重放 → 当前源码重放 | -0.0021402616 | 0.43892027 | 0.21712915 |
| 历史数据 → 当前源码重放 | -0.0018290711 | 0.51099067 | 0.21871968 |

复算时，两份源码分别在各自的仓库根目录运行下面的命令，避免已安装的其他版本影响导入。保留两个不同的输出目录。输出的 legs 目录中有速度 JSON 和末态相分数 NPY。

```sh
git worktree add --detach /tmp/eo10-old-src cbc41d0846dc794306badcc244b59b28bf233e0d
git worktree add --detach /tmp/eo10-new-src ad0d6baf7c61851ada813df57c5c5736fe43161f
for version in old new; do
  (cd /tmp/eo10-$version-src && PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tensorfvm.verification.two_phase_campaign --leg bubble --level 1 --cells 16 --threads 1 --output /tmp/eo10-$version-data)
done
```

练习：分别相加两段带符号的速度差，再相加两段场差的最大绝对值。前者应恢复首尾速度差；后者给出首尾最大差的上界，取最大值的格点可能不同。
