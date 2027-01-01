# Unitree H1：MPC + WBC 可运行示例

新增：[Pinocchio 浮动基座动力学 WBC](h1_dynamics.md)，支持力矩驱动的站立与重心转移。
本页原有动作仍为运动学演示。

## 弯腰拾取并恢复

```bash
.venv/bin/python examples/python/h1_mpc_wbc.py --motion pickup --viewer --port 8081
```

打开 `http://127.0.0.1:8081`，默认自动运行并循环播放。可使用 0.25–1.5 倍播放速度、单步观察、
重新开始。速度只改变播放节奏，不改变控制 dt。蓝点标记虚拟抓取位置，物体拾起后变绿。
机器人保持初始姿态半秒，然后通过
髋、膝、踝协调前俯约 43°，右前臂末端接近台面上的橙色方块。3–4 秒之间，
手端距离物体小于 1.5 cm 时才执行虚拟附着；4 秒起回正，最终持物抬高约 34 cm。
0.5–2.5 秒平滑前俯，2.5–4 秒对准并保持，4–6 秒平滑回正，6–8 秒持物展示。
使用三次平滑曲线，阶段交界目标速度为零；单独 WBC 使用解析速度前馈。
每 8 秒复位机器人与物体并重复播放；取消“循环播放”可在本轮结束后停止。
`--no-autoplay` 启动时暂停，`--no-loop` 只播放一轮。仅演示弯腰可使用 `--motion bow`。

```bash
.venv/bin/python examples/python/h1_mpc_wbc.py --motion pickup --csv /tmp/h1-pickup.csv
.venv/bin/python examples/python/h1_mpc_wbc.py --motion pickup --backend native
```

该 H1 的 torso_joint 只有 yaw，没有腰部 pitch。弯腰通过双侧髋 pitch=-1.0、
膝=0.4375、踝=-0.1875 rad 的目标协调实现；MPC/WBC 与速度/加速度限制生成过渡。
求解器仍是固定基座关节模型，腿部任务跟踪计划位姿。显示与诊断时，以左脚初始位姿
为锚点，根据当前关节 FK 重建骨盆的世界位姿，并检查右脚偏移；并非求解了浮动基座
动力学或双脚硬接触约束。默认幅度 1.25 的 MPC 模式两脚最大位置偏移约 0.18 mm。持续变化的目标会触发 MPC 提前重规划，
本例 8 秒共约 241 次，不能再按静态目标的 80 次计数理解。

物体放在按可达姿态计算的小台面上，不是地面。URDF 没有手指，本例在右前臂
末端 `right_elbow_link` 局部 `(0.27, 0, 0)` 处定义虚拟抓取点。附着时保存相对
位置和朝向，避免物体跳变；附着后刚性随手移动。没有求解摩擦、接触力、负载、
碰撞或抓手闭合，不能据此判断真实 H1 能稳定拾取。

CSV 新增 pelvis_pitch_rad、object_attached、grasp_distance_m、object_lift_m 和
物体坐标；这些坐标使用脚部锚定坐标系，不含浏览器为地面显示额外添加的高度。
JSON 的 solver_fixed_base 始终为 true；base_model 说明展示采用 fixed 或
support_foot_kinematic 或 floor_aligned_kinematic，fixed_pelvis 仅描述最终展示的骨盆是否固定。

Python/native、MPC/WBC 四种组合均通过 400 步拾取回正测试；另覆盖远离物体
不附着、附着瞬间位置连续和 reset 恢复物体。

入口：`examples/python/h1_mpc_wbc.py`。默认读取相邻仓库
`../HumanoidAssets/UnitreeH1/robot.urdf`，也可通过 `--urdf` 指定路径。
无界面测试另有[保留关节和惯量的 URDF](../tests/data/h1/README.md)，其中没有可视化或碰撞网格。

## 动作幅度与原地踏步

`--amplitude` 控制弯腰、拾取和踏步幅度，默认 1.25，支持 0.5–1.4。
例如 `--motion pickup --amplitude 1.4 --viewer` 前俯目标约 48°；
物体与台面位置随目标姿态重新计算。幅度不改变关节速度和加速度限制。

```bash
.venv/bin/python examples/python/h1_mpc_wbc.py --motion march --viewer --port 8081
.venv/bin/python examples/python/h1_mpc_wbc.py --motion march --csv /tmp/h1-march.csv
```

全身迈步每轮 8 秒，运动阶段约每秒交替一步，最后收步回正。
双腿同时前后配合，包含支撑腿屈膝、踝姿态补偿、髋侧摆、躯干转动、对侧摆臂和屈肘。
默认 MPC 实测抬脚约 11 cm，双脚最大前后间距约 53 cm；这不是实际向前行走的步长。
骨盆显示高度根据较低脚位对齐地面，侧向位置随双脚几何位置调整。
没有前进位移、重心规划、接触力或动态平衡，地面对齐不代表满足物理接触条件。
循环默认开启，仍可暂停、调播放速度或单步观察。

踏步模式速度上限为 URDF 值与 4 rad/s 的较小值，加速度上限为 24 rad/s²，
仅为运动学演示参数。其他动作仍为 0.6 rad/s 和 2 rad/s²。
默认 MPC 使用关节积分模型追踪即时目标。快速周期运动存在明显滞后。
可用 `--mode wbc` 对比直接带前馈跟踪，也可在已知动作时开启未来轨迹预览。

CSV 的 left_foot_lift_m/right_foot_lift_m 表示双脚相对初始位置的高度；
left_foot_x_m/right_foot_x_m 和 pelvis_y_m/pelvis_z_m 用于观察迈步和骨盆配合。
该模式 foot_error_m 是相对运动目标（含目标骨盆变换）的位置跟踪误差，
其他模式则是相对初始脚位的偏移。

### 预览已知的 8 秒动作

```bash
uv run --extra urdf python examples/python/h1_mpc_wbc.py --motion march
uv run --extra urdf python examples/python/h1_mpc_wbc.py --motion march --preview
uv run --extra urdf python examples/python/h1_mpc_wbc.py --motion pickup --preview --backend hierarchical
```

`--preview` 默认使用 `feedforward`，可用 `--mpc-backend` 切换到 `smooth`、`blocked`、`stopping`、
`peak`、`native-peak`、`cem`、`mppi` 或本示例注册的 `frames`。
预测步长与控制周期均为 20 ms，预测 15 段，通常每 100 ms 重规划一次。踏步在第 8 秒后保持结束姿态，
浏览器开始下一轮时重置。若选 `hierarchical`，双脚任务同级优先，随后是双臂任务，最后是关节姿态。
其余控制器保留各任务权重。

在同一 H1 URDF 上，幅度 1.25、400 步、Python WBC 的一次踏步对照结果如下。

| 参考方式 | 最大脚位跟踪误差 | 重规划次数 |
| --- | ---: | ---: |
| 即时目标，默认 Python MPC | 145.5 mm | 345 |
| 已知未来轨迹，前馈 MPC | 12.4 mm | 80 |
| 已知未来轨迹，峰值关节误差 MPC（`peak`、`native-peak`） | 29.9 mm | 80 |

第一组与后两组同时改变了可用的目标信息、预测网格和代价项。预览允许提前响应动作，不能代表未知目标的在线表现。
峰值误差规划器优化逐关节误差并要求末速为零，示例中仅使用名义轨迹。脚位 RMS 为 9.72 mm，
需要指定到位时刻和扰动反馈的场景见[双臂示例](timed_waypoints.md)。
`--preview` 只适用于 `--mode mpc`。更多用法见[策略对照](control_strategies.md)。

### 跟踪手臂工具点和双脚相对位置

```bash
uv run --extra urdf python examples/python/h1_mpc_wbc.py --urdf tests/data/h1/robot.urdf --motion march --mpc-backend frames --preview
uv run --extra urdf python examples/python/h1_mpc_wbc.py --urdf tests/data/h1/robot.urdf --motion pickup --mpc-backend frames --preview
```

对比只使用当前目标的结果时去掉 `--preview`。启动图形界面时去掉 `--urdf tests/data/h1/robot.urdf`，
换用含网格的模型并加上 `--viewer`。`frames` 由 H1 会话在本地注册，使用当前会话的机器人模型。

每侧手臂跟踪肘部和沿局部 x 轴前伸 27 cm 的点，两个权重均为 1。
脚部跟踪脚踝局部 x 轴前后 15 cm 的两个点，两个权重均为 5。
每只脚还以另一只脚为观测坐标系跟踪脚踝原点，权重为 100。
这对弯腰很重要。即使两脚在固定基座中各自的位置误差很小，一只脚的朝向偏差也会影响
按支撑脚对齐后的另一只脚的位置。相对目标是软代价，不保证刚性接触。

`frames` 预测 15 段，每段 20 ms，姿态权重 0.05，速度权重 0.0001，最多迭代 3 轮。
下表为默认幅度 1.25、Python WBC、400 步的结果。每步取两脚位置误差中的较大值，
关节 RMS 则在 19 个关节和所有时间步上一起统计。

| 动作 | 参考 | 脚位峰值，mm | 脚位 RMS，mm | 关节 RMS，mrad | 重规划次数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 踏步 | 即时 | 57.65 | 26.86 | 47.86 | 345 |
| 踏步 | 已知未来轨迹 | 6.50 | 0.80 | 1.45 | 80 |
| 拾取 | 即时 | 1.224 | 0.545 | 38.27 | 241 |
| 拾取 | 已知未来轨迹 | 0.135 | 0.048 | 24.29 | 80 |

上述两次拾取均触发虚拟附着，物体抬高约 0.335 m。对同一段已知踏步轨迹，
默认关节前馈规划的脚位 RMS 约 1.65 mm，关节 RMS 约 1.06 mrad。
空间规划偏向减小脚部误差，允许关节更偏离参考。它也需要反复求正运动学，
对几何模型和代价权重较敏感。此处比较的是两组给定配置。

### 分开比较预测信息、速度前馈和网格

```bash
uv run --extra urdf python scripts/compare_h1_preview.py
```

脚本固定控制周期 20 ms、预测时长 300 ms、周期重规划间隔 100 ms、幅度 1.25 和 Python WBC。
每组执行 400 步，沿用跟踪偏差超过 0.03 rad 时提前重规划的规则。每个时刻取两脚位置误差中的较大值，
再统计峰值和均方根。脚位来自运动学地面高度对齐后的坐标，未计算接触力或平衡。

`hold` 在规划时域内保持当前参考姿态。`linear` 仅用当前参考位置和解析速度作线性外推。
`kernel` 只观察截至当前时刻的关节参考位置，用最近 16 个样本拟合[高斯核预测器](control_strategies.md#只有过去的参考位置时)。
`preview` 可以采样完整的未来参考。各组均逐步独立规划速度。系数 `feedforward_gain` 为 0 时
惩罚规划速度，为 1 时惩罚规划速度与参考差分速度之间的偏差，0.5 时两个代价各占一半。
下表是同一个 H1 URDF 上的一次运行结果。

| 预测步长 | 预测方式 | 前馈系数 | 峰值，mm | RMS，mm | 重规划次数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 20 ms | 保持 | 0 | 159.60 | 94.65 | 80 |
| 20 ms | 线性外推 | 0 | 93.88 | 31.43 | 80 |
| 20 ms | 线性外推 | 0.5 | 105.84 | 33.17 | 80 |
| 20 ms | 线性外推 | 1 | 120.07 | 35.67 | 80 |
| 20 ms | 核回归 | 0 | 72.85 | 43.45 | 80 |
| 20 ms | 核回归 | 0.5 | 54.98 | 32.09 | 80 |
| 20 ms | 核回归 | 1 | 39.45 | 22.85 | 80 |
| 20 ms | 完整预览 | 0 | 38.63 | 16.72 | 80 |
| 20 ms | 完整预览 | 0.5 | 20.09 | 8.57 | 80 |
| 20 ms | 完整预览 | 1 | 12.44 | 1.65 | 80 |
| 100 ms | 保持 | 0 | 152.97 | 93.66 | 90 |
| 100 ms | 线性外推 | 0 | 109.83 | 30.67 | 162 |
| 100 ms | 线性外推 | 0.5 | 114.44 | 31.61 | 164 |
| 100 ms | 线性外推 | 1 | 119.09 | 33.04 | 171 |
| 100 ms | 核回归 | 0 | 69.74 | 44.03 | 111 |
| 100 ms | 核回归 | 0.5 | 66.76 | 33.38 | 121 |
| 100 ms | 核回归 | 1 | 99.95 | 27.66 | 125 |
| 100 ms | 完整预览 | 0 | 43.44 | 17.70 | 85 |
| 100 ms | 完整预览 | 0.5 | 38.39 | 11.18 | 94 |
| 100 ms | 完整预览 | 1 | 69.56 | 12.62 | 111 |

在 20 ms 网格上，准确预览与速度前馈一起降低了两项误差。线性外推在转向时容易预测过头，
加入速度前馈后两项误差均增大。100 ms 网格的完整预览中，系数 0.5 在三组里峰值和 RMS 均最低。
同样用全量前馈时，核回归在 20 ms 网格上把脚位 RMS 从保持参考的 94.65 mm 降至 22.85 mm，
仍高于已知完整预览的 1.65 mm。若上游明确提供未来轨迹，可直接用完整预览。
脚本支持 `--urdf`、`--amplitude` 和 `--backend`，输出包含 URDF 文件摘要、偏差触发的重规划次数，
以及各关节相邻指令之差的均方根 `delta_v_rms_rad_s`。

可在同一脚本中给关节参考位置加入独立高斯噪声，评估差分放大噪声的影响。

```bash
uv run --extra urdf python scripts/compare_h1_preview.py --noise-std .005 --seed 0
```

噪声标准差的单位为 rad，默认 0。各方法在同一控制时刻读取相同的噪声，重叠预测窗口也会读到
同一个样本。线性外推仍使用解析参考速度。被控状态和用于评估的理想脚位都不加噪声。
这条命令在 20 ms 完整预览下，前馈系数为 0、0.5、1 时，脚位 RMS 分别为 17.03、9.58、5.01 mm，
相邻速度指令变化的 RMS 分别为 0.067、0.272、0.350 rad/s。增大系数可以提高这里的脚位精度，
代价是更剧烈的指令变化。系数的选择还取决于动作幅度。将幅度调为 0.75、关闭噪声后，
100 ms 完整预览的三组峰值分别为 25.9、18.1、9.6 mm，这时全量前馈的峰值最低。

全量前馈也可以配合 `--slew-weight .4`，在优化中惩罚速度指令的变化。用上述噪声和种子，
20 ms 完整预览的峰值从 13.53 降至 10.51 mm，RMS 从 5.01 降至 2.94 mm，
指令变化的 RMS 从 0.350 降至 0.093 rad/s。权重应随网格与噪声调整。
下表使用幅度 0.75、1、1.25、1.4 和种子 0、321、775，每个组合执行一次 400 步回放，
参考位置噪声标准差均为 0.005 rad。表中各项为 12 次回放指标的算术平均。

| 完整预览步长 | 平滑权重 | 峰值，mm | RMS，mm | 指令变化 RMS，rad/s |
| --- | ---: | ---: | ---: | ---: |
| 20 ms | 0 | 15.53 | 5.09 | 0.349 |
| 20 ms | 0.4 | 11.46 | 3.11 | 0.086 |
| 100 ms | 0 | 38.02 | 10.02 | 0.117 |
| 100 ms | 0.4 | 41.70 | 15.78 | 0.087 |

在 100 ms 网格上，同一权重降低了指令变化，但跟踪误差增大。默认 `slew_weight=0`。

后续可用 MuJoCo 替换关节积分仿真，逐步加入浮动基座状态、地面接触、
力矩控制与平衡约束，再验证真正的行走与带负载拾取；当前没有接入 MuJoCo。

## 浏览器运行

在 WholeBodyX 根目录、安装 `urdf` 和 `viz` 可选依赖后运行：

```bash
.venv/bin/python examples/python/h1_mpc_wbc.py --viewer --port 8081
```

打开 `http://127.0.0.1:8081`，默认自动运行并循环播放。使用 URDF 中的原始 GLB 网格，
0–2 秒第一组上肢目标，2–4 秒第二组目标，4 秒后回到零位。
每 8 秒自动重复，可关闭“循环播放”。取消勾选可暂停，Ctrl+C 关闭服务。
远程主机可使用 SSH 转发：`ssh -L 8081:127.0.0.1:8081 user@host`。

## 无界面及后端对比

```bash
# Python MPC → WBC，8 秒，保存全部 19 关节状态
.venv/bin/python examples/python/h1_mpc_wbc.py --csv /tmp/h1-mpc.csv

# WBC 直接跟踪目标
.venv/bin/python examples/python/h1_mpc_wbc.py --mode wbc --csv /tmp/h1-wbc.csv

# 已安装 native 扩展时使用 C++ 后端，也可分别指定 WBC/MPC
.venv/bin/python examples/python/h1_mpc_wbc.py --backend native
.venv/bin/python examples/python/h1_mpc_wbc.py --backend python --mpc-backend native
```

`--steps` 和 `--csv` 仅用于无界面运行；`--mode mpc` 表示 MPC + WBC。
CSV 包含仿真时间、关节误差、脚部位置误差、WBC 求解耗时、重规划原因、
约束违反以及所有关节的 q/v。自定义 URDF 路径需指向具有相同命名的 19 关节 H1。

## 控制链路与适用范围

- 固定基座 Pinocchio 求解模型；弯腰/拾取额外重建展示用骨盆位姿；19 个关节按 URDF 模型顺序排列。
- MPC：19 关节积分模型、15 步预测、0.1 秒步长，参考管理器按 10 Hz 重规划。
- WBC：50 Hz 速度级加权 QP；关节参考、两臂 elbow_link 位姿及脚部 ankle_link 位姿任务。
  MPC 模式将计划速度经 Jacobian 转为末端速度前馈。
- 保留 URDF 位置限位；速度上限取 URDF 值与 0.6 rad/s 的较小值，
  加速度采用示例设定 2 rad/s²；march 使用上述单独限制，均非厂家提供参数。
- arms 模式腿部和躯干目标为零，运动发生在双臂。脚部是软位姿任务；不是接触约束。
  显示时整体抬高骨盆以便观看，地面是视觉辅助。

这是运动学示例，不含浮动基座平衡、接触力、力矩输出、碰撞约束或行走。
它没有连接硬件。不要将此处速度积分仿真视为 H1 真实动力学验证。

本机 400 步验证：Python MPC + WBC 最终最大关节误差约 `9.3e-14 rad`，
WBC 约 `3.5e-7 rad`；脚部位置偏移为零。Python/native MPC 均完成 80 次重规划，
最大约束违反低于 `1e-6`。外部资产不存在时相关测试自动跳过。
