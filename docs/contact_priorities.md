# 固定接触下的外力裕量与质心优先级

四个控制器均接收 `DynamicsState` 和 `CoMReference`，交给同一个
[`TorqueControlLoop`](execution.md#动力学数据与力矩执行) 检查和下发力矩。
先选择任务需要的取舍，再指定外力范围和允许的关节偏移。

| 对照名 | 控制器 | 适用场景 |
| --- | --- | --- |
| `weighted` | `ContactWBC` | 同时权衡质心、姿态、力矩和双脚载荷，沿用原有默认值 |
| `robust` | `RobustContactWBC` | 继续使用加权目标，根据已知的广义外力范围逐行计算约束裕量 |
| `priority` | `PriorityContactWBC` | 先最小化名义质心加速度误差，再优化姿态、力矩和载荷。精度优先时关节可能移动更多 |
| `tube` | `TubeContactWBC` | 给定质心各轴容差，在局部模型的误差带内优化加权目标。容差太小或与其他硬约束冲突时会无解 |

需要处理传感器噪声或降低重规划开销时，参见[编码器融合、延迟补偿与按误差重规划](contact_feedback.md)。

## 运行 H1 对照

从仓库根目录运行，默认使用 [H1 测试模型](../tests/data/h1/robot.urdf)，无需网格文件。
每种控制器单独初始化。仿真端只接收力矩，用自己的接触锚点和外力计算加速度与实际足底反力。

```bash
uv run --extra urdf python scripts/compare_contact_wbc.py
uv run --extra urdf python scripts/compare_contact_wbc.py --reference mpc
uv run --extra urdf python scripts/compare_contact_wbc.py --amplitude .05 --push 0 5 0
uv run --extra urdf python scripts/compare_contact_wbc.py --amplitude .05 --push 0 5 0 --backend priority --posture-radius .5
uv run --extra urdf python scripts/compare_contact_wbc.py --amplitude .05 --push 0 5 0 --backend tube --com-radius .004 --posture-radius .35
uv run --extra urdf python scripts/compare_contact_wbc.py --push .5 -4 2 --budget 1 5 3
uv run --extra urdf python scripts/compare_contact_wbc.py --amplitude .05 --push 0 5 0 --posture-radius .5 --html /tmp/h1-contact.html
```

脚本每个控制器输出一行 JSON。默认每 5 ms 更新一次，8 s 内完成左右各一次侧移。
`--amplitude` 为单侧峰值，单位 m。骨盆默认从 2.0 s 至 2.2 s 承受
`--push` 指定的世界坐标系力，单位 N。`--budget` 是三个方向的绝对值上限，
默认取 `0 5 0`，控制器在整个试验中只知道范围。加权基线有推力时沿用原示例的
`contact_reserve=0.5`，其余三个控制器用外力范围计算裕量。
可用 `--push-start` 指定每个 8 s 周期内推力的起始时刻，默认持续时间下可取 0 到 7.8 s 的 5 ms 整数倍。
解析参考提供目标位置、速度和加速度。`--reference mpc` 使用现有质心预览 MPC。
`com_rms_mm` 和 `com_peak_mm` 对照积分后相同时刻的原始解析位置，统计三维差的范数。
`reference_axis_peak_mm` 则按本周期的 WBC 参考位置、速度和加速度外推一步，
分别统计各轴的最大绝对误差。启用 MPC 后两条参考会有差别。

最后一条命令还会生成离线回放。用浏览器直接打开 HTML，点击表格中的方案，在相同时刻
比较姿态和足底法向力。选择“力矩”“力矩变化”或“关节偏移”后，曲线下方会标注该时刻绝对值最大的关节。
点击“定位峰值”跳到该控制器在当前指标下的极值时刻。侧移曲线以初始质心位置为零点。
若控制器提前停止，曲线在最后一个成功周期结束，姿态停在最后一帧。

![50 mm 侧移，定位到质心优先控制在 1.665 s 时的左膝力矩峰值](assets/contact-replay.png)

回放按实测状态做正向运动学，前臂、传感器和外壳使用简化几何。
超过 3200 步时按固定步数间隔抽样，并保留首尾及各指标峰值帧。汇总统计仍覆盖每个成功周期。

下表为本地解析参考下的结果，峰值关节偏移指任一驱动关节相对初始角度的最大绝对变化。

| 侧移 / 推力 | 控制器 | 质心 RMS (mm) | 峰值力矩 (N·m) | 峰值关节偏移 (rad) |
| --- | --- | ---: | ---: | ---: |
| 35 mm / +3 N | 加权 | 4.186 | 29.99 | 0.218 |
| 同上 | 外力鲁棒 | 4.186 | 30.00 | 0.218 |
| 同上 | 质心优先 | 0.025 | 28.48 | 0.587 |
| 同上 | 质心优先，偏移上限 0.35 rad | 0.026 | 30.42 | 0.350 |
| 同上 | 质心误差带 4 mm，偏移上限 0.35 rad | 3.060 | 30.40 | 0.276 |
| 50 mm / +5 N | 加权 | 第 400 步后停止 | — | — |
| 同上 | 外力鲁棒 | 6.819 | 34.27 | 0.355 |
| 同上 | 质心优先 | 0.041 | 32.86 | 1.002 |
| 同上 | 质心优先，偏移上限 0.5 rad | 0.043 | 36.61 | 0.500 |
| 同上 | 质心误差带 4 mm，偏移上限 0.35 rad | 3.454 | 37.71 | 0.350 |

50 mm / +5 N 的加权基线在外力首次施加时，正向动力学算出的足底反力超出物理接触边界。
脚本保留 `status="stopped"`、原因和已完成的步数。此时统计量只覆盖成功的前缀。
切换为质心 MPC 后，同一工况下原加权、外力鲁棒和质心优先均完成了 1600 步，
未额外限制姿态时的质心 RMS 依次为 9.959、9.960、0.075 mm。
这些结果取决于参考、模型和推力方向。

## 给控制器指定外力

给定 `robot` 和初始状态 `initial`，下例允许任一时刻有沿世界 Y 轴的 ±5 N 骨盆推力。
浮动基座的广义力前三维使用局部坐标，因而每次从实测姿态转换方向。

```python
import numpy as np
from scipy.spatial.transform import Rotation
from wholebodyx import PriorityContactWBC

def force_basis(state):
    B = np.zeros((robot.nv, 1))
    rotation = Rotation.from_quat(state.q[3:7])
    B[:3, 0] = rotation.inv().apply([0., 5., 0.])
    return B

controller = PriorityContactWBC(robot, initial, force_basis=force_basis, posture_radius=.5)
```

`force_basis` 可直接传入形状为 `(nv, k)` 的常量矩阵，也可用上面的回调。
每列是一个广义力方向及其幅度。各列独立乘以范围在 [−1, 1] 内的系数并相加，
相互关联的分量应放入同一列。默认 `None` 只收紧制动界限。
`posture_radius` 取非负标量或按模型顺序排列的驱动关节向量，与模型位置限制取交集。
向量中可用正无穷保留某个关节的原有范围。调用 `reset()` 会清空求解历史并保留初始姿态和接触锚点。

## 给关节速度测量误差留出余量

`RobustContactWBC`、`PriorityContactWBC` 和 `TubeContactWBC` 支持
`joint_velocity_error`。默认值为 `None`，也可以给出非负有限标量，或按驱动关节顺序
给出长度为 `robot.na` 的向量。每项是速度测量误差的绝对上界，单位为 rad/s。

设测量速度为 v，误差上界为 ε。对固定加速度，控制器用 v + ε 检查关节运动上界，
用 v − ε 检查下界。这样会同时收紧下一步的速度、位置、制动距离和可选的姿态收敛约束。
例如，测得速度 1.99 rad/s，上限 2 rad/s，周期 5 ms，ε 为 0.015 rad/s 时，
允许的最大加速度从 2 降为 −1 rad/s²。外力范围的收紧仍在这些约束之上生效。
如果上下界冲突，求解会报告无解。

动力学、接触反力和质心反馈仍使用测量状态。这一选项没有覆盖位置误差、动力学偏差、
传感器延迟或超出给定范围的速度误差。高斯噪声没有有限的绝对上界，示例的参数只用于仿真对照。

```bash
uv run --extra urdf python scripts/compare_contact_noise.py --case 2
```

脚本对 H1 的 19 个驱动关节注入速度观测噪声，标准差 0.003 rad/s，相邻步相关系数 0.95。
每个场景共用相同的外力和噪声样本，分别关闭补偿或设置滤波系数 0.02、0.1，
每种配置再对比关闭速度余量和设置 0.015 rad/s。正向仿真和偏移统计使用真实状态。
用 `--all` 逐个运行 96 个场景，或用 `--case` 选择 0 到 95 之间的编号。

读取 JSON 行时，先看 `status` 和 `completed_steps`，再比较
`peak_noise_rad_s`、`joint_velocity_error_rad_s` 和 `posture_excess_rad`。
最后一项是已完成步中关节偏移超过 0.5 rad 的最大值，首步失败时不提供。
场景 2 在关闭速度余量时，三种补偿配置都完成了 1600 步，但最大关节偏移达到
0.50000488 rad。启用余量后这三次的最大偏移为 0.49638 rad。

## 降低接近关节上限时的力矩突变

可选的 `posture_rate` 会在接近位置边界前进一步限制加速度。它沿用质心误差带的离散收敛公式，
将位置和滤波后的位置约束在每个关节自己的上下界之间。它与原有的制动、力矩及外力约束同时生效。
单位为每秒，要求与控制周期的乘积不超过 2。默认关闭。

```bash
uv run --extra urdf python scripts/compare_contact_wbc.py --amplitude .05 --push 0 5 0 --posture-radius .5 --posture-rate 16 --html /tmp/h1-damped.html
```

保持 50 mm 解析侧移、5 N 侧推和 0.5 rad 关节偏移上限。每次下发新命令时，
逐关节与上一条力矩命令相减，取最大绝对值。脚本报告这组数的峰值 `max_torque_change_Nm`
和均方根 `rms_torque_change_Nm`。仅有一个成功周期时没有可作比较的命令对。

| 控制器 | 未启用时的最大单步变化 (N·m) | 16 s⁻¹ 时的最大单步变化 (N·m) | 两次质心 RMS (mm) |
| --- | ---: | ---: | ---: |
| 外力鲁棒 | 1.389 | 0.058 | 6.819 → 6.820 |
| 质心优先 | 15.031 | 1.348 | 0.0433 → 0.0432 |
| 4 mm 质心误差带 | 5.871 | 0.532 | 3.440 → 3.439 |

这个选项没有直接限制力矩差，效果随模型和参考变化。越小的值通常要求越早减速，
会缩小可行范围。例如保持同样的 4 mm 误差带和侧推，取 0.35 rad 上限与 8 s⁻¹ 时，
控制器仅完成 325 步即报告无解。

### 分关节设置姿态收敛率

`posture_rate` 也接受长度为 `robot.na` 的向量，按模型驱动关节顺序排列。每项须为正有限数，
并且乘以控制周期后不超过 2。较小的值通常让关节更早减速。可以只调整双膝，
给其他关节保留纠正质心误差的空间。

```python
import numpy as np
from wholebodyx import PriorityContactWBC

rates = np.full(robot.na, 8.)
for name in ("left_knee_joint", "right_knee_joint"):
    joint = robot.model.joints[robot.model.getJointId(name)]
    rates[joint.idx_v - 6] = 3.
controller = PriorityContactWBC(robot, initial, force_basis=force_basis,
                                posture_radius=.5, posture_rate=rates,
                                torque_step_limit=.5, torque_step_weight=.1)
```

脚本中 `--posture-rate` 设置通用值，重复使用 `--joint-rate 关节名 数值` 覆盖指定关节。
向量会与 `joint_names` 一起写入 JSON。下面的命令连续运行 12 个 8 s 周期，期间保留控制器历史。
`cycle_com_rms_mm` 逐个列出完整周期的质心误差，末尾不足一周期的样本只计入总体指标。

```bash
uv run --extra urdf python scripts/compare_contact_wbc.py --backend priority --reference mpc \
  --amplitude .05 --push 0 -5 0 --push-start .635 --posture-radius .5 --posture-rate 8 \
  --joint-rate left_knee_joint 3 --joint-rate right_knee_joint 3 --periodic-feedback .1 \
  --torque-step-limit .5 --torque-step-weight .1 --steps 19200 --html /tmp/h1-knees.html
```

### 复现同一扰动下的四组参数

```bash
uv run --extra urdf python scripts/compare_contact_rates.py --case 0 --html /tmp/h1-rates.html
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --extra urdf python scripts/compare_contact_rates.py --all > /tmp/h1-rates.jsonl
```

第一条命令只运行一个场景，编号 0 至 95。第二条串行运行全部 384 次，每次 1600 步。
脚本固定随机种子 824118。96 个场景中，48 个使用 50 mm 侧移，另外 48 个在 30–50 mm 间采样。
骨盆受力范围为世界坐标各轴 ±1、±5、±3 N。32 次使用范围的八个角点，其余在内部采样。
每个场景复用同一侧移幅度、推力和起始时刻，四次独立初始化。

使用质心优先 WBC、MPC 周期反馈 0.1、关节偏移上限 0.5 rad 和力矩变化权重 0.1。
下表先对每次完整运行计算 RMS，再在场景间取算术平均。提前停止时只计完成数，
避免把部分轨迹与完整轨迹的误差作比较。

| 姿态收敛率 (s⁻¹) | 单步力矩差上限 (N·m) | 完成数 | 平均质心 RMS (mm) | 平均单步变化 RMS (N·m) |
| --- | ---: | ---: | ---: | ---: |
| 统一 5 | 0.50 | 96/96 | 0.12033 | 0.14593 |
| 统一 8 | 0.50 | 49/96 | — | — |
| 双膝 3，其余 8 | 0.50 | 96/96 | 0.04146 | 0.09266 |
| 双膝 3，其余 8 | 0.25 | 96/96 | 0.04147 | 0.08950 |

同为 0.5 N·m 上限，双膝提前减速相较统一 5 s⁻¹ 在 93 个场景中的质心 RMS 更低。
代价是关节偏移更接近上限，观测到的最大值由 0.4934 rad 增至 0.4990 rad。
统一 8 s⁻¹ 的 47 个停止点，固定当时的状态和其余约束，独立用线性规划最小化
$\|\tau-\tau_{\mathrm{prev}}\|_\infty$，最小所需变化在 0.5154 至 0.7675 N·m 之间。
这个结果只解释当前一步的约束冲突。示例参数针对该 H1 模型和动作，均未设为库默认值。

## 直接约束相邻命令的力矩差

`RobustContactWBC`、`PriorityContactWBC` 和 `TubeContactWBC` 支持下面三个可选参数。
默认不限制相邻力矩，也不为变化量添加代价。`weighted` 基线保持原有目标和约束。

- `torque_step_limit` 给出单次命令变化上限，单位 N·m。可传非负标量或按模型顺序排列的逐关节向量。
  正无穷表示不限制该关节，零表示沿用上次力矩。若已知每秒变化率上限，先乘以控制周期再传入。
- `torque_step_weight` 为非负有限标量或逐关节向量。控制器向加权目标增加
  $\tfrac12\sum_i w_i(\tau_i-\tau_{i,\mathrm{prev}})^2$，质心优先控制器只在第二级加入此项。
- `initial_torque` 是初始的驱动关节力矩向量。未提供时首次求解只用原有目标和约束。
  后续以上次成功求解返回的命令为准。`formulate()`、失败的求解均不推进历史。
  `reset()` 恢复构造时的初值。若执行器拒收或修改了命令，须先核对实际力矩并重新初始化。

上限与模型力矩区间取交集，所有层级在同一个可行域内求解。求解失败时保留停止行为，
没有事后裁剪。权重可单独用于平滑，但不能保证峰值上限。上限过小可能导致后续周期无解。

```bash
uv run --extra urdf python scripts/compare_contact_wbc.py --reference mpc --amplitude .05 --push 0 5 0 --posture-radius .5 --posture-rate 16 --torque-step-limit 1 --torque-step-weight 1 --html /tmp/h1-step.html
```

下表比较同一条 8 s 轨迹在关闭和开启这两个选项时的结果。硬上限降低了三个控制器的峰值，
但质心优先的变化量均方根反而略有增加。只把该控制器的上限改为 0.5 N·m 时，第 330 步后停止。

| 控制器 | 单步变化峰值 (N·m) | 单步变化 RMS (N·m) | 质心 RMS (mm) |
| --- | ---: | ---: | ---: |
| 外力鲁棒 | 5.583 → 1.000 | 0.708 → 0.166 | 9.960 → 9.946 |
| 4 mm 质心误差带 | 5.119 → 1.000 | 0.544 → 0.202 | 5.662 → 5.665 |
| 质心优先 | 1.337 → 1.000 | 0.266 → 0.289 | 0.0757 → 0.0757 |

## 减小 MPC 周期刷新时的参考跳变

在定时重规划时，如果把测得的位置和速度作为新参考的起点，WBC 看到的跟踪误差就会
瞬间清零。默认重规划间隔为 0.1 s，即 20 个控制周期，误差可能再次累积。
可用 `--replan-period` 按秒调整计划刷新间隔，WBC 仍每 5 ms 更新。
可通过 [`CoMReferenceManager` 的周期反馈比例](execution.md#质心预览的周期反馈)
保留部分跟踪误差，让 WBC 继续纠偏。该选项只影响 MPC 平面参考，WBC 和仿真仍使用完整状态。

```bash
uv run --extra urdf python scripts/compare_contact_wbc.py --reference mpc --amplitude .05 --push 0 5 0 --push-start .1 --posture-radius .5 --posture-rate 16 --torque-step-limit 1 --torque-step-weight 1 --periodic-feedback .1 --html /tmp/h1-feedback.html
```

下面固定 0.1 s 开始侧推，对照 `--periodic-feedback 1` 和 `--periodic-feedback .1`。
速度跳变按每次刷新时新旧参考在**同一时刻**的差计算，取两个水平轴和所有刷新中的最大绝对值。
JSON 中的 `max_replan_position_jump_mm` 和 `max_replan_velocity_jump_mm_s` 分别报告位置和速度跳变。
`continuity_fallbacks` 统计延续求解失败后回到测量状态重试的次数。

| 控制器 | 参考速度跳变 (mm/s) | 质心 RMS (mm) | 单步力矩变化峰值 (N·m) |
| --- | ---: | ---: | ---: |
| 外力鲁棒 | 26.846 → 1.542 | 9.966 → 7.113 | 1.000 → 0.266 |
| 4 mm 质心误差带 | 10.483 → 0.713 | 5.681 → 3.619 | 1.000 → 0.493 |
| 质心优先 | 1.252 → 0.124 | 0.0918 → 0.0502 | 1.000 → 1.000 |

这组仿真中，质心优先控制仍触及力矩变化上限。降低反馈比例会让规划起点与实际状态产生偏差，
应同时检查跟踪误差、重试与停止情况。上述取值仅用于这组固定接触试验。

### 从上一步速度估计未建模加速度

`com_bias_limit` 默认关闭。启用时，对每个世界轴给出非负有限的补偿上限，单位 m/s²。
可用标量或三维向量。设 $h$ 是上一条命令的控制周期，$a_{k-1}$ 为上一周期求解的名义广义加速度。
用收到的速度估计各轴质心加速度偏差，更新带限幅的一阶滤波器

$$
d_k=J_{\mathrm{com}}(q_k)\left((v_k-v_{k-1})/h-a_{k-1}\right),\qquad
b_k=\operatorname{clip}((1-\alpha)b_{k-1}+\alpha d_k,-b_{\max},b_{\max}).
$$

名义质心跟踪目标减去 $b_k$，包括质心优先控制器的一级目标。姿态、接触、力矩、
外力裕量和质心误差带的硬约束保持不变。首周期、复位和采样时刻不连续时使用零偏差。
只有成功求解会更新历史。该估计假设执行器在整个上一周期施加了给定的力矩。

`com_bias_alpha` 取值在 (0, 1]，默认 1 直接采用最新样本。速度差分会放大测量噪声。
减小该值能够抑制突变，同时会延缓对外力变化的响应。`--contact-reserve` 可额外收紧规划使用的
接触锥，允许范围为 0 到 0.75。它不能保证在任意测量误差下足底反力都满足物理约束。

下例从第一个周期起持续侧推 8 s。去掉最后两个补偿参数，即可对照相同接触裕量下的原始控制器。
`--push-duration` 和 `--push-start` 都按 5 ms 的控制周期对齐，推力必须完整落在同一段 8 s 运动内。

```bash
uv run --extra urdf python scripts/compare_contact_wbc.py --backend priority --reference mpc \
  --amplitude .05 --push 0 5 0 --push-start 0 --push-duration 8 --posture-radius .5 --posture-rate 8 \
  --joint-rate left_knee_joint 3 --joint-rate right_knee_joint 3 --periodic-feedback .1 \
  --torque-step-limit .25 --torque-step-weight .1 --contact-reserve .02 \
  --com-bias-limit .2 --com-bias-alpha .1
```

在这条无测量噪声的仿真轨迹上，启用补偿后质心 RMS 由 0.4780 mm 降至 0.0200 mm。
两组都完成 1,600 步，单步力矩变化峰值均为 0.25 N·m，最大关节偏移均接近 0.5 rad。
这项对照没有给测量误差预留可证明的安全裕量。

### 用质心位置修正速度和加速度偏差

在 `RobustContactWBC`、`PriorityContactWBC` 或 `TubeContactWBC` 上同时指定
`com_observer_gain` 和 `com_bias_limit` 可改用 α–β–γ 观测器。此时保持
`com_bias_alpha=1`，不叠加上一节的速度差分。省略 `com_observer_gain` 即保留原行为。

设 $p,v,b$ 为上次校正后的世界系质心位置、速度和加速度偏差。用上次求解的广义加速度
$a$ 和当时的运动学项预测下一采样点

$$
A=J_{\rm com}a+\dot J_{\rm com}\dot q+b,\qquad
p^-=p+hv+\tfrac12 h^2 A,\qquad v^-=v+hA.
$$

令 $k$ 为增益，$0<k\le 1$，位置残差 $e=p_{\rm meas}-p^-$。按轴校正

$$
p=p^-+[1-(1-k)^3]e,\qquad v=v^-+\tfrac32 k^2(2-k)e/h,\qquad
b=\operatorname{clip}(b+k^3e/h^2,-b_{\max},b_{\max}).
$$

在等间隔、常偏差、未限幅的线性模型下，三个误差极点均为 $1-k$。
从原质心加速度目标中减去 $\operatorname{clip}(b+16(v-v_{\rm meas}),-b_{\max},b_{\max})$。
偏差和总修正量分别限幅，增益 16 s⁻¹ 与原速度反馈一致。预测只在成功求解后更新。
首帧、复位或时间戳不连续时从当前测量的位置、速度和零偏差重新开始。
固定接触、采样同步和完整执行上一条命令的假设仍然适用。

该修正只改变跟踪任务。硬约束和 MPC 仍接收测量状态。可另设
`periodic_velocity_feedback=0`，让 MPC 在正常周期刷新时沿用旧计划的水平速度，
同时保留部分位置反馈。偏差超限检查和必要的重规划仍使用测量值。

```bash
uv run --extra urdf python scripts/compare_contact_observer.py --case 2 --position-sigma 1e-6
for sigma in 0 1e-6 1e-5; do
  uv run --extra urdf python scripts/compare_contact_observer.py --all --position-sigma "$sigma" > "observer-$sigma.jsonl"
done
```

每组 96 个 H1 场景，每个场景的五种策略共享相同的推力、运动指令和传感器噪声。
关节速度噪声为标准差 0.003 rad/s、相关系数 0.95 的一阶自回归过程。
关节位置叠加独立高斯噪声，浮动基座未加噪。以仿真真值对原始运动目标计算质心误差。
采用膝关节 3 s⁻¹、其余关节 8 s⁻¹、姿态半径 0.5 rad、速度误差裕量 0.015 rad/s、
接触裕量 0.25、力矩步长上限 0.5 N·m、步长权重 0.1 和补偿上限 0.2 m/s²。
周期位置反馈均为 0.1。下表每格依次为各场景质心 RMS 均值（mm）和
每步最大关节力矩变化的 RMS 均值（N·m）。

| 补偿方式 | 周期速度反馈 | 0 µrad | 1 µrad | 10 µrad |
| --- | ---: | ---: | ---: | ---: |
| 速度差分，α=0.1 | 0.1 | 0.04523 / 0.14079 | 0.04523 / 0.14079 | 0.04523 / 0.14083 |
| 速度差分，α=0.1 | 0 | 0.04683 / 0.14081 | 0.04683 / 0.14082 | 0.04683 / 0.14090 |
| 位置观测，k=0.4 | 0.1 | 0.01989 / 0.14121 | 0.01988 / 0.14166 | 0.01989 / 0.18651 |
| 位置观测，k=0.4 | 0 | 0.01891 / 0.14118 | 0.01891 / 0.14159 | 0.01891 / 0.18652 |
| 位置观测，k=0.25 | 0 | 0.02832 / 0.14106 | 0.02832 / 0.14109 | 0.02832 / 0.14406 |

全部 1,440 次仿真均完成 1,600 步。1 µrad 时，k=0.4 配合零周期速度反馈，
相对第一行的质心 RMS 均值下降约 58%，力矩变化 RMS 均值上升约 0.6%。
单独把周期速度反馈降至零反而增大了误差。由于偏差校正包含 $e/h^2$，
位置噪声为 10 µrad 时，同一组合的力矩变化 RMS 均值比第一行高约 32%。
降至 k=0.25 后增幅约 2.3%，代价是跟踪误差回升。
这些结果限于给定模型、扰动和采样周期。高斯噪声没有确定上界，设置的速度裕量
不构成对测量误差或实机约束的保证。

### 同时调整 MPC 加加速度目标和 WBC 跟踪速度

`com_tracking_rate` 控制名义质心任务的反馈增益，单位 s⁻¹。与姿态边界的
`posture_rate` 和误差带的 `com_rate` 分开设置。省略时沿用 $K_p=60$、$K_d=16$。
指定正数 $r$ 时，令 $h$ 为**当前**控制周期，要求 $rh\le2$。每步使用

$$
B=1+rh/2,\qquad K_p=(r/B)^2,\qquad K_d=(r/B)(1+1/B).
$$

对于无约束、区间内相对加速度恒定且能精确执行指令的离散双积分器，
两个闭环极点均为 $(1-rh/2)/(1+rh/2)$。这也给出了参数的直观含义。
位置观测器总修正量中的速度系数随之从 16 变为 $K_d$。反馈增益不改变物理约束，
也不保证接触切换、饱和或测量异常时能达到名义响应。

`--jerk-preview` 让 MPC 跟踪目标轨迹每个区间的平均加加速度。
它由相邻目标加速度之差除以 MPC 步长得到，详见[预览接口](execution.md#跟踪区间加加速度)。
以下示例使用 100 ms 规划步长和 5 ms 控制周期。

```bash
uv run --extra urdf python scripts/compare_contact_wbc.py --backend priority --reference mpc \
  --amplitude .05 --posture-radius .5 --posture-rate 8 --joint-rate left_knee_joint 3 \
  --joint-rate right_knee_joint 3 --contact-reserve .25 --budget 1 5 3 --joint-velocity-error .015 \
  --torque-step-limit .5 --torque-step-weight 8 --periodic-feedback .1 --periodic-velocity-feedback 0 \
  --com-bias-limit .2 --com-observer-gain .4 --com-tracking-rate 32 --jerk-preview

for sigma in 1e-6 1e-5; do
  uv run --extra urdf python scripts/compare_contact_observer.py --all --preview --position-sigma "$sigma" > "preview-$sigma.jsonl"
done
```

第二条命令为每档噪声重放另外 96 个场景，采用上一节的噪声模型、速度裕量和约束。
同一场景内七组输入共用推力和测量噪声。每格仍为质心 RMS 均值（mm）和
力矩变化 RMS 均值（N·m）。`difference` 为速度差分和 0.1 周期速度反馈，
其他组均用位置观测器和零周期速度反馈。

| 方案 | 观测增益 | 前馈 | 响应率 s⁻¹ | 力矩变化权重 | 1 µrad | 10 µrad |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| difference | — | 否 | 默认 | 0.1 | 0.04671 / 0.13841 | 0.04672 / 0.13840 |
| combined | 0.4 | 否 | 默认 | 0.1 | 0.01919 / 0.13987 | 0.01922 / 0.18493 |
| jerk_only | 0.4 | 是 | 默认 | 0.1 | 0.01615 / 0.14003 | 0.01619 / 0.18498 |
| rate_only | 0.4 | 否 | 32 | 0.1 | 0.01521 / 0.14325 | 0.01525 / 0.29159 |
| jerk_rate | 0.4 | 是 | 32 | 0.1 | 0.00771 / 0.14358 | 0.00778 / 0.29157 |
| smooth | 0.4 | 是 | 32 | 8 | 0.00773 / 0.13675 | 0.00777 / 0.22273 |
| quiet | 0.22 | 是 | 32 | 16 | 0.01034 / 0.13500 | 0.01035 / 0.14196 |

这 1,344 次仿真均完成 1,600 步。比较 `combined`、`jerk_only`、`rate_only` 和
`jerk_rate` 可分别观察前馈、反馈和两者组合的效果。在 1 µrad 下，
`smooth` 相对 `difference` 的误差均值下降 83.5%，力矩变化均值下降 1.2%。
在 10 µrad 下，`smooth` 仍保持较小的质心误差，但力矩变化均值上升约 61%。
`quiet` 把增幅降至 2.6%，此时误差均值仍下降约 77.8%。
两组同时改变了观测增益与平滑权重，无法将二者的差异归因于单一参数。

选取单个场景时，加上 `--html` 可以逐帧查看仿真姿态、足底法向力、质心误差和各关节力矩变化。

```bash
uv run --extra urdf python scripts/compare_contact_observer.py --preview --case 2 --position-sigma 1e-5 --html build/observer.html
```

### 用稳态卡尔曼增益控制噪声放大

在上述三种 WBC 上，`com_kalman_alpha` 可替代 `com_observer_gain`，直接指定位置修正
比例 $0<\alpha<1$。二者互斥。仍需指定 `com_bias_limit` 并保持 `com_bias_alpha=1`。
预测、限幅、时间戳检查、复位和硬约束处理完全相同。只有位置残差的分配方式发生变化。
令 $s=\sqrt{1-\alpha}$，$d=\alpha/(1+s)$，则位置、速度和偏差更新分别加上

$$
\alpha e,\qquad 2d^2 e/h,\qquad \frac{2d^3}{1+s} e/h^2.
$$

这些是等间隔、未限幅模型的稳态增益。用 $[p,hv,h^2 b]$ 表示单轴状态，位置测量有白噪声，
偏差按随机游走变化，过程噪声只加在第三个状态。归一化后，过程噪声方差与位置噪声方差之比为
$[2d^3/(s(1+s))]^2$。测试通过独立求解离散 Riccati 方程核对了这三个增益。
运行时只在构造控制器时计算一次系数，无需在线更新协方差。改变采样间隔、偏差限幅、
有色噪声或编码器量化都会影响这种模型的适用性。

```bash
uv run --extra urdf python scripts/compare_contact_observer.py --kalman --case 2 --position-sigma 1e-5 --html build/kalman.html
for sigma in 1e-6 1e-5; do
  uv run --extra urdf python scripts/compare_contact_observer.py --all --kalman --position-sigma "$sigma" > "kalman-$sigma.jsonl"
done
```

此组使用另外 96 个场景，包含三组重新运行的对照。四组卡尔曼方案均启用加加速度前馈、
32 s⁻¹ 质心响应率、0.1 周期位置反馈和零周期速度反馈。每格依次为质心 RMS 均值（mm）
和力矩变化 RMS 均值（N·m）。

| 方案 | 观测参数 | 力矩变化权重 | 1 µrad | 10 µrad |
| --- | --- | ---: | ---: | ---: |
| difference | 速度差分 α=0.1 | 0.1 | 0.04612 / 0.13981 | 0.04612 / 0.13984 |
| smooth | 重复极点 k=0.4 | 8 | 0.00724 / 0.13701 | 0.00729 / 0.22261 |
| quiet | 重复极点 k=0.22 | 16 | 0.00987 / 0.13513 | 0.00989 / 0.14195 |
| kalman34 | 卡尔曼 α=0.34 | 16 | 0.01011 / 0.13577 | 0.01013 / 0.13896 |
| kalman41 | 卡尔曼 α=0.41 | 16 | 0.00857 / 0.13573 | 0.00860 / 0.14197 |
| kalman50 | 卡尔曼 α=0.5 | 16 | 0.00754 / 0.13588 | 0.00759 / 0.15220 |
| kalman55 | 卡尔曼 α=0.55 | 8 | 0.00725 / 0.13716 | 0.00730 / 0.17126 |

两档各 672 条轨迹均完成。位置噪声为 10 µrad 时，`kalman41` 相对速度差分基线
的质心 RMS 均值降低 81.35%，力矩变化 RMS 均值上升 1.52%。96 个场景的质心误差
均降低，只有 22 个场景的力矩变化 RMS 同时降低。相同权重下，与 `quiet` 相比，
`kalman41` 将质心 RMS 均值从 0.00989 mm 降至 0.00860 mm，力矩变化 RMS 均值接近。
在这组测量模型下继续增大位置增益能改善跟踪，同时也会放大力矩波动。

这里的 5 ms 是模型的采样周期。Python 仿真未验证实时调度、传感器延迟和硬件执行时间。

## 如何设置质心误差带

`TubeContactWBC` 的 `com_radius` 单位为 m，可以是标量，也可以是三个世界坐标轴的独立半径。
下例只限制水平跟踪。误差带按轴设置，三维误差的范数可以大于单轴半径。

```python
from wholebodyx import TubeContactWBC

controller = TubeContactWBC(robot, initial, force_basis=force_basis,
                            com_radius=[.004, .004, np.inf], com_rate=8.,
                            posture_radius=.35)
```

令位置差为 $e$，滤波误差为 $z=e+\dot e/\omega$，其中 $\omega$ 是
`com_rate`，单位为每秒。控制周期为 $h$，要求 $0<h\omega\le 2$。
设 $b=1+h\omega/2$ 和 $\rho=(2-b)/b$。控制器限制相对加速度，使得本周期内
相对加速度恒定时，各轴满足

$$
z_{k+1}=\rho z_k+(1-\rho)w_k,\quad |w_k|\le r,
\qquad
e_{k+1}=\rho e_k+(1-\rho)\frac{z_k+z_{k+1}}2 .
$$

因此当 $e$ 和 $z$ 都在半径 $r$ 内时，下一步的局部预测也在范围内。
若初始值在范围外，这两式限制了误差的收敛过程。所有外力组合都计入约束。
实际质心加速度会随姿态改变，MPC 也可能更改参考，每次使用新测量重算。

50 mm 侧移和 5 N 推力下取解析参考，关节偏移限制在 0.35 rad。
每轴允许 4 mm 时，测得最大单轴误差 3.872 mm。收紧为 2 mm 时只完成 334 步，
原因是该时刻的运动状态无法同时满足所有约束。此时控制器会报告失败，
不会放宽接触、关节或跟踪限制。

## 独立调节滤波误差的收缩速度

原来的两式使用同一速率。现在可以固定定义 $z$ 的 $\omega$，单独指定
`com_decay_rate` 为 $s$。关节限位同理，`posture_decay_rate` 与
`posture_rate` 配合使用。两个新增参数都是正标量，满足 $hs\le 2$。
省略时保留原计算，关节各自使用对应的限位速率。

记 $b_u=1+hu/2$，$\rho_u=(2-b_u)/b_u$。相对加速度取
$k_p(w-e)-k_d\dot e$，其中

$$
k_p=\frac{\omega s}{b_\omega b_s},\qquad
k_d=\frac{\omega+s/b_s}{b_\omega}.
$$

代入梯形位置更新，$z$ 的更新只使用 $\rho_s$，$e$ 的更新仍使用 $\rho_\omega$。
两步都是凸组合。固定半径和 $\omega$ 时，增大 $s$ 允许本步在带内移动更远，
也改变了允许的加速度区间。它不改变位置和滤波速度的边界。
这不能保证后续每步都有可行解，力矩变化限制和参考重规划仍可能引起停止。
`com_tracking_rate` 单独设置加权任务的参考响应，和这两个硬约束参数各自独立。

## 约束与求解

1. 对每个关节，按当前速度和下一速度的平均值计算本周期位移，
   再为下一速度以 20 rad/s² 逐步制动到零预留距离。上下限分别计算。
2. 给定当前质量矩阵 $M$ 和接触雅可比 $J$，保持力矩与接触加速度不变，
   逐列求解 $M\Delta a-J^T\Delta f=B$ 与 $J\Delta a=0$。
   对每个不等式行 $A_i$，外力引起的最大绝对变化为
   $\lVert A_i [\Delta a;0;\Delta f]\rVert_1$。下界加上该值，上界减去该值。
   动力学等式由外力直接改变右端。启用非零外力范围时要求接触反力唯一。
   所有方向共用一次 LU 分解，沿用正向动力学的逆矩阵误差和条件数检查。
   每行残差还须满足各方向绝对值之和不超过 $10^{-8}$。直接求解未通过时，
   回退到基于奇异值的最小二乘解，复核秩及相同的残差上限。
3. 质心优先控制器先尝试直接满足期望加速度。不可达时，在相同硬约束下求欧氏距离最近的
   名义加速度，锁定得到的三维输出，再求解原加权目标。
   `formulate_levels()` 返回原单位的二级 QP 封装和已减去漂移项的一级任务右端。
   `formulate()` 只返回前者。两者均不更新求解历史。

连续控制时，若缩放后的目标函数线性项变化较小，会用上周期的解和紧约束初始化。
求解器重新计算当前等式的自由方向，检查候选点是否可行，每个层级都可以释放先前的紧约束。
若初值引发求解失败，会清除本次尝试的影响并重新求解。目标大幅反向或 `reset()` 后直接从头开始。
`projected_steps` 统计走过投影求解流程的周期数，包含最终能精确满足质心加速度的情况。

外力裕量针对当前采样点的固定接触线性方程。后续周期还要重新检查可行性。
制动距离假设未来可以施加给定减速度，足底不滑动、不离地，模型和关节测量准确。
这里没有验证接触切换、跌倒恢复、实机或硬实时能力。

### 投影求解的初值

三个接触控制器均可指定 `projection_start="crossed"`。该选项只影响工作集直接求解
未通过且允许热启动时的备用投影。默认 `"active"` 继续使用上一时刻的活动约束。

`"crossed"` 在当前等式约束的自由空间内，先比较上一决策与零向量的最大约束违反量。
从较优点开始，将当前越界的面加入候选集，以最小二乘修正上一决策，最多执行六轮。
如果候选面互相冲突，保留目前违反量最小的初值。候选点仍须经过原可行性判断、
任务求解和物理约束检查。热启动失败后仍会从冷启动重试。

```bash
uv run --extra urdf python scripts/compare_contact_observer.py --case 1 --kalman --position-sigma 1e-5 --projection-start crossed
```

对同一输入去掉最后的 `--projection-start crossed` 即可比较默认初值。
使用相同设备和线程设置比较结果，重点关注慢调用和实际迭代次数。常规工作集直接求解
成功时不会运行该初始化过程，收益取决于约束切换频率。

### 可选的 C++ 投影内核

用 `bash scripts/build.sh --python` 构建扩展，并确保当前 Python 能导入新版
`wholebodyx_native`。给上述三个控制器传入 `projection_solver="native"`，
或在对照脚本中使用 `--projection-solver native`。默认值 `python` 无需编译。
显式选择了缺失或过旧的扩展时，会在构造控制器时报错。

仅在工作集直接求解未通过时调用此内核。可行性恢复、质心投影和次级任务共用
同一受约束最小二乘接口。独立活动面用 QR 确定零空间，单行任务直接计算最小范数步。
高矩阵和方阵在能确认最小奇异值超过截断阈值时采用 QR，其余情况使用 SVD。
返回前检查约束、活动面的紧性、乘子和驻点残差。无法确认结果时，该子问题
交回 Python 重算。控制器继续在原物理单位下检查最终解。

不同浮点求解路径可能改变临界约束的切换时刻。评估时应配对比较完成步数、
任务误差和约束残差，同时分别统计常规步和投影步耗时。

## 固定接触测速修正与紧误差带对照

双脚相对地面静止且基座速度可靠时，可以利用接触雅可比修正关节测速。
设 $J=[J_b,J_q]$，$v$ 为测量速度。下式只修正后面的关节分量。

$$
\min_{\delta}\ \lVert Jv+J_q\delta\rVert_2^2+\lambda^2\lVert\delta\rVert_2^2.
$$

```python
from wholebodyx import estimate_fixed_contact_velocity

estimate = estimate_fixed_contact_velocity(robot, measured, damping=.003)
command = controller.step(estimate, reference, dt)
```

正的 `damping` 对应 $\lambda$。使用增广最小二乘，平移和旋转速度以 SI 数值等权，
相当于每弧度取一米。位姿、时间戳、基座速度和关节零空间中的测量值保留。
修正结果用于控制器和参考管理器，仿真端仍独立计算力矩响应和足底力。
接触移动、打滑或基座速度有偏时，静止假设会给估计引入误差。
此方法不能保证关节速度误差小于任何指定界。
`joint_velocity_error` 仍只用于关节运动约束。命令行可用
`--contact-velocity-damping .003` 单独开启。

```bash
uv run --extra urdf python scripts/compare_contact_tube.py --case 2 --html /tmp/tube.html
uv run --extra urdf python scripts/compare_contact_tube.py --all
uv run --extra urdf python scripts/compare_contact_tube.py --all --clean
uv run --extra urdf python scripts/compare_contact_tube.py --all --validation
uv run --extra urdf python scripts/compare_contact_tube.py --validation --case 2 --cycles 12
```

以上命令使用 Python。安装新版扩展后可加 `--projection-solver native`。
每个场景共享参考运动、外力、测速噪声和位置噪声。关节偏移上限 0.35 rad，
双膝速率为 3 s⁻¹，其他关节和质心速率为 8 s⁻¹。每轴质心半径为 4 mm，
除首步外的力矩变化上限为 0.5 N·m。使用带加加速度前馈的 MPC，
位置和速度的周期反馈分别为 0.1 和 0，跟踪速率为 32 s⁻¹，
卡尔曼位置增益为 0.41。噪声组使用标准差为 10 µrad 的独立关节位置噪声，
标准差为 0.003 rad/s、相关系数为 0.95 的关节速度噪声，关节运动约束按
0.015 rad/s 测速误差收紧。重复周期沿用同一推力，每个周期重新采样传感器噪声。

| 方案 | 质心 / 关节收缩率 s⁻¹ | 测速修正 | 接触裕量 | 完成数 |
| --- | --- | --- | --- | --- |
| `coupled` | 同各自速率 | 关 | 2% | 33/96 |
| `coupled_fit` | 同各自速率 | 开 | 2% | 39/96 |
| `split` | 24 / 32 | 关 | 2% | 80/96 |
| `split_fit` | 24 / 32 | 开 | 2% | 96/96 |
| `split_margin` | 24 / 32 | 关 | 5% | 79/96 |
| `split_fast` | 32 / 32 | 开 | 2% | 96/96 |

表中是原生内核的单周期仿真结果。每次 1,600 步。两种完成全部试验的方案中，
`split_fit` 的各场景质心 RMS 均值为 2.154 mm，最大单轴局部位置误差为 3.9643 mm
以内，最大关节偏移低于 0.3483 rad。两种方案在第 2、14、22、50 号场景的
实际滤波误差均略高于 4 mm。完成数仅表示没有触发停止。

`reference_axis_peak_mm` 与 `filtered_reference_axis_peak_mm` 分别统计仿真真实
位置差和 $z$ 的分轴绝对峰值，均相对于当前步使用恒定加速度推进的参考。
`com_rms_mm` 与 `com_peak_mm` 则相对于原始三维运动目标。
`--validation` 使用另一组力和噪声样本，增加 `buffered`，仅把 `split_fast`
的内部半径收紧到 3.98 mm。它用于实测 20 µm 余量的效果，不提供跨周期保证。

独立验证的 96 个场景中，`coupled_fit` 完成 41 次，另三种配置各完成 96 次。
`split_fast` 和 `buffered` 的实际滤波误差峰值分别为 4.0051 mm 以内和 3.9851 mm 以内。
内缩后最大单轴位置误差低于 3.9581 mm。这里以外层 4 mm 为评价边界。
测速修正后的最大关节速度误差约为 0.01509 rad/s，超过设定的 0.015 rad/s，
因此不能据此宣称测量误差假设始终成立。

## 跟踪速率与重规划周期

```bash
uv run --extra urdf python scripts/compare_contact_tube.py --tracking --case 2 --html /tmp/tracking.html
uv run --extra urdf python scripts/compare_contact_tube.py --tracking --all --projection-solver native
uv run --extra urdf python scripts/compare_contact_tube.py --sensors 50 --case 2 --html /tmp/sensors.html
```

第二条命令依赖新版扩展。跟踪组另取 96 个场景，统一使用 3.98 mm 内部半径、
2% 接触裕量、32 s⁻¹ 质心与关节收缩率。除 `buffered` 外，将关节速度误差
预算提高到 0.018 rad/s。重规划间隔从 100 ms 变为 50 ms 时，将每次位置反馈
从 0.1 改为 $1-\sqrt{0.9}$，使固定误差在 100 ms 后的剩余比例相同。
这只匹配固定误差下的累计修正比例，规划器和执行器的实际状态仍在变化。

| 方案 | 跟踪速率 s⁻¹ | 重规划间隔 ms | 完成数 | 质心 RMS mm | 力矩变化 RMS N·m |
| --- | --- | --- | --- | --- | --- |
| `buffered` | 32 | 100 | 96/96 | 2.171 | 0.1105 |
| `track32` | 32 | 100 | 96/96 | 2.173 | 0.1101 |
| `track36` | 36 | 100 | 96/96 | 2.036 | 0.1168 |
| `track44` | 44 | 100 | 96/96 | 1.821 | 0.1246 |
| `track48` | 48 | 100 | 86/96 | 1.679 | 0.1360 |
| `half36` | 36 | 50 | 96/96 | 2.048 | 0.1076 |
| `half48` | 48 | 50 | 96/96 | 1.738 | 0.1273 |

RMS 为各方案完成场景的均值，`track48` 少了十个约束冲突的场景。
`half36` 的力矩变化更小，`half48` 的跟踪误差更低。两者都需要每周期规划 160 次。
上述数字来自固定接触仿真，未计入传感器延迟。

### 用已知足底位姿校正关节编码器

`--sensors` 的参数为位置噪声标准差，单位 µrad。它复用跟踪组的标准化噪声与推力。
`pose36`、`pose48` 分别在 `half36`、`half48` 的速度修正之前加一次位置修正。
每只脚以当前足底坐标系表示位姿误差 $\log(T^{-1}T_{anchor})$，
用关节对应的接触雅可比做一次阻尼最小二乘更新。然后在新位姿重新计算速度修正。
基座位姿、基座速度和时间戳保持不变。

```python
from wholebodyx import estimate_fixed_contact_position, estimate_fixed_contact_velocity

aligned = estimate_fixed_contact_position(robot, measured, controller.anchors, damping=.01)
estimate = estimate_fixed_contact_velocity(robot, aligned, damping=.003)
command = controller.step(estimate, reference, dt)
```

这是针对小测量误差的局部修正。锚点必须与模型中的接触顺序相同，且基座位姿和锚点都可靠。
真实滑移、接触切换、错误锚点或基座漂移可能被错误地归入关节误差。
单独对照可在 `compare_contact_wbc.py` 使用 `--contact-position-damping .01`。

## 复核投影求解耗时

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=build/native uv run --extra urdf python scripts/benchmark_contact_projection.py --all
PYTHONPATH=build/native uv run --extra urdf python scripts/benchmark_contact_projection.py --all --projection-start crossed
```

每种初值各比较差分、卡尔曼和平滑三种质心优先方案，每个方案运行 96 对闭环轨迹。
交替运行两个内核，逐步比较关节力矩。计时覆盖 WBC 的 `step`，使用单线程 CPU 时间，
不含 MPC、传感器、仿真和调度等待。以下为一次本地结果，每行每个内核各计 460,800 步。

| 初值 | Python P99 ms | 原生 P99 ms | Python P99.9 ms | 原生 P99.9 ms | 最大单步力矩差 N·m |
| --- | --- | --- | --- | --- | --- |
| `active` | 3.381 | 1.677 | 6.163 | 2.281 | 8.10 × 10⁻⁸ 以内 |
| `crossed` | 3.015 | 1.659 | 5.137 | 2.214 | 3.84 × 10⁻⁸ 以内 |

质心投影锁定正乘子的绝对阈值取 $10^{-11}$，与释放活动面的绝对容差一致，
相对阈值仍为最大乘子绝对值的 $10^{-9}$。这可避免漏掉小正乘子，
使次级优化免受理论上已锁定方向的舍入残差干扰。速度级任务的阈值保持原值。
性能随硬件和活动集变化，以上计时不能作为实时保证。

### 高噪声复核与独立裕量对照

```bash
uv run --extra urdf python scripts/compare_contact_tube.py --sensors 100 --all
uv run --extra urdf python scripts/compare_contact_tube.py --margins --all
```

在 100 µrad 的 96 个场景中，`half36`、`half48` 分别完成 64 和 62 个。
启用足底位姿修正后，`pose36`、`pose48` 均完成 95 个。两者在第 26 号场景
仍触发了独立仿真端的足底反力检查。保持同样输入，接触裕量从 2% 提到 2.5%
使该场景恢复可行。较大裕量会收紧每步可用的接触力范围，可能产生新的约束冲突。

为避免仅围绕该场景调参，`--margins` 固定 100 µrad 噪声和 50 ms 重规划周期，
单独比较 2% 与 2.5% 两组配置，均使用位置与速度修正。选择器
`--case 0..95` 映射到独立的 192..287 号场景，报告中的 `case` 为映射后的编号。
对照中的 `wide36` 和 `wide48` 使用 2.5% 裕量。所有可选修正都不改变默认控制器。
