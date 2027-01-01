# 如何选择 MPC 和速度级 WBC

现有的 `python`、`native`、`sparse`、`native-sparse` 保留原有行为。以下策略使用 Python 核心依赖，
可以在同一个控制循环里分别选择规划器和控制器。`native-peak` 是 `peak` 的可选 C++ 实现。
下面先用双臂积分模型对照各自的目标。浮动基座的力矩控制另见
[固定接触 WBC 对照](contact_priorities.md)，可分别试验加权、外力鲁棒、质心优先和质心误差带控制。

```bash
uv run python examples/python/control_strategies.py
uv run wholebodyx run disturbance_recovery --backend hierarchical --mpc-backend blocked
uv run wholebodyx run coordination --backend minimax
uv run python examples/python/control_strategies.py --backend huber
uv run wholebodyx run coordination --backend task-scaling
uv run wholebodyx run mpc_retargeting --mpc-backend reach
uv run python examples/python/timed_waypoints.py
uv run wholebodyx doctor --require smooth blocked stopping feedforward reach peak cem mppi hierarchical minimax huber task-scaling constrained barrier
```

## 选择 MPC

| 需要解决的问题 | 注册名 | Python 类型 | 取舍 |
| --- | --- | --- | --- |
| 减少指令突变 | `smooth` | `SmoothJointMPC` | 加大 `slew_weight` 会更重视平滑，也可能增加滞后 |
| 用较少的决策变量覆盖预测时域 | `blocked` | `MoveBlockingMPC` | 同一块的速度保持不变，可能失去逐步调速才能得到的可行解 |
| 执行到预测末端时可以静止 | `stopping` | `StoppingJointMPC` | 末段速度固定为零，制动距离或步数不足时可能无解 |
| 已知随时间变化的参考位置 | `feedforward` | `FeedforwardJointMPC` | 同时跟踪位置与各段平均参考速度，依赖未来目标的质量 |
| 多个关节尽早在固定目标处停住 | `reach` | `ReachabilityJointMPC` | 优先减小停车位置误差，再最小化共同停车步数。只能用于固定目标 |
| 给定一个或多个空间目标 | 需传入机器人模型 | [`FrameTrackingMPC`](#直接预览空间位置) | 直接优化末端位置误差，使用有限次局部迭代 |
| 每个控制间隔都可能产生有界位置偏移 | 需使用配套反馈 | [`TubeJointMPC`](#每个周期都有位置扰动时) | 给扰动和 WBC 调整留出余量，降低可用速度或加速度 |
| 限制指定时刻误差并减小全程最坏误差 | `peak`、`native-peak` | [`MinimaxJointMPC`](timed_waypoints.md) | 逐关节计算位置窗口和反馈可行区间，末速度为零。遇到无法满足的硬上限会报告无解 |
| 有不可微代价或多个绕行方向 | `cem` | [`CrossEntropyMPC`](sampled_navigation.md) | 用低代价样本更新均值和方差，可能过早集中到一侧 |
| 希望用所有合格样本更新搜索方向 | `mppi` | [`PathIntegralMPC`](sampled_navigation.md) | 按代价和采样密度加权，温度要和代价尺度匹配 |

以上规划器都接受 `solve(state, goal)`。`reach` 的用法见下文。

### 预览未来轨迹

除仅接受固定目标的 `reach`，表中的规划器都支持预览。使用固定目标时，`feedforward` 的参考速度为零，
和位置跟踪基线的目标函数一致。需要提前跟踪运动时，向 `solve_trajectory` 传入
`JointTrajectory`，或者传形状为 `(horizon, joints)` 的数组。数组第 1 行对应
`state.stamp + dt`，末行对应 `state.stamp + horizon * dt`。
也可以在第一行之前提供当前目标，数组形状为 `(horizon + 1, joints)`。
前馈规划器用它计算第一段参考速度，其余规划器只使用未来位置。

```python
import numpy as np
from wholebodyx import BackendRegistry, JointLimits, JointTrajectory, MPCReferenceManager, RobotState

limits = JointLimits([-1.], [1.], [1.], [3.])
state = RobotState([0.], [0.], stamp=0.)
registry = BackendRegistry()
planner = registry.create_planner("feedforward", limits, dt=.02, horizon=20)
path = JointTrajectory(lambda t: [.2 * (1. - np.cos(2. * t))])
manager = MPCReferenceManager(planner, limits, replan_period=.1)
reference = manager.update(state, path, control_dt=.02)
if not reference.success:
    raise RuntimeError(reference.solver.detail)
print(reference.position, reference.velocity)
```

在同步调度器或 `VelocitySession.step(path)` 中反复传入同一个 `path`，只有重规划时才调用采样函数。
采样时钟与 `RobotState.stamp` 一致，每次返回一维关节位置。改变轨迹时传入新的
`JointTrajectory` 实例，或主动调用 `invalidate()`。如果参考只定义在一段时间内，采样器需要明确
终点后的行为，例如保持最后的姿态。[独立进程示例](execution.md#独立进程关节-mpc) 可以通过 `--preview` 使用时间函数。
主进程在预测的未来起点采样，子进程只接收数值数据。

前四种规划器假设每个速度指令保持一个间隔，按 `q[k+1] = q[k] + dt * v[k]` 积分。
代价包括每个预测位置的平方误差和速度平方项，末位置用 `terminal_weight` 代替
`tracking_weight`。所有策略都检查位置、速度以及已配置的速度变化上限，首个速度变化以实测速度为基准。

- `smooth` 另加相邻指令变化的平方代价，首段同样从实测速度算起。默认 `slew_weight=1`。
- `blocked` 默认前三步独立，之后每三步一块，末块可以更短。可传入总和等于预测步数的正整数序列
  `block_lengths`。跟踪代价保留所有位置采样点。块切换只允许用一个 `dt` 改变速度。
- `stopping` 将最后一段指令约束为零。终端残差不超过 `1e-6` 时先归零，再按全部指令重新积分并验收。
  静止延拓只针对这条离散计划，实际状态偏移后仍需重新检查。
- `feedforward` 接受 `feedforward_gain`，范围为 0 到 1，默认 1。记系数为 g，
  参考速度为 u，每段速度代价为 `control_weight * ((1-g) * ||v||² + g * ||v-u||²)`。
  改变 g 只改变 QP 的线性项。g 为 0 时跳过当前时刻采样，直接惩罚速度。
  时间函数可以提供当前参考位置。仅有未来位置数组时，第一段沿用第一个可计算的差分，
  单点数组按零参考速度处理。还能用 `slew_weight` 叠加与 `smooth` 相同的指令变化代价，默认 0。
  见 [H1 上的网格与噪声对照](h1_example.md#分开比较预测信息速度前馈和网格)。

`formulate` 和 `formulate_trajectory` 提供稀疏速度模型。显式传入的求解器直接接收该模型。
默认配置按决策块数量、关节数、加速度约束和代价尺度，在 OSQP 与带状内点法之间选择。
内点法以每块末端的累计位移除以 `dt` 为变量，用相邻端点之差恢复速度。每个关节的线性系统
只有主对角线和两对相邻对角线。无需触碰约束的关节可以直接求解。对其余关节，
预测步和校正步共享一次 Cholesky 分解。输出前用原始速度模型逐关节验证边界、驻点条件与互补性。
制动距离接近剩余行程时，位置和速度变化上限可能同时生效。仅对未收敛或未通过验收的关节，
增大初始松弛量，按目标梯度调整乘子初值并逐约束调整对偶正则项，最多重试一次。
大乘子可能放大累计位移转回速度时的舍入误差。若未通过原始模型检验，
可在速度坐标中用带列主元的 QR 分解校正紧约束，并再次验收。两轮使用相同的最终验收阈值。
内点法失败时可用 OSQP 复核，反向亦然。最后对完整时间序列重新积分并检查关节限制。
`QPResult.iterations` 累计各次尝试的迭代次数，内点法每轮统计最晚收敛的关节所需的步数。

`QPResult.x` 按时间、关节排列，每块一个向量。下游参考使用完整的 `JointPlan`，即 N 段速度与 N+1 个位置。
关节重排只改变轨迹的关节列，保留求解器的决策顺序。

### 每个周期都有位置扰动时

`TubeJointMPC` 给名义轨迹加上随时间变化的关节误差范围，适用于有界的加性位置偏移。
它使用与 `feedforward` 相同的预览接口，前馈和平滑代价默认都为 0。
执行时每个计划间隔恰好发一次速度命令，测量位置并保留上一条命令的速度。
因为需要显式传入每步扰动上界并配合反馈执行，这个规划器通过 Python 接口直接使用。

```python
from wholebodyx import TubeJointMPC, JointLimits, RobotState
from wholebodyx.simulation import JointIntegrator

limits = JointLimits([-1.], [1.], [1.], [4.])
plant = JointIntegrator(limits, RobotState([.85], [0.]), control_dt=.02)
planner = TubeJointMPC(limits, horizon=25, dt=.02, disturbance=.0005, feedback=.25)
result = planner.solve(plant.read(), [1.])
if result.plan is None:
    raise RuntimeError(result.solver.detail)
for _ in range(planner.horizon):
    plant.write(planner.command(plant.read()))
    plant.inject_configuration_offset([.0005])
```

记名义位置和速度为 z 和 u，实测误差 e = q − z，反馈比例为 α，要求 0 < α ≤ 1。
实际命令为 `v = u - α*e/dt + η`。其中 η 是 WBC 的额外调整，逐关节满足
`|η| ≤ velocity_reserve`。每次积分后允许叠加 `|w| ≤ disturbance` 的位置变化。
两个上界可以是标量或每个关节一个数。误差按 `e[k+1] = (1-α)*e[k] + dt*η[k] + w[k]` 递推。

- 写 h = `velocity_reserve`，D = `disturbance + dt*h`，K = α/dt。
  误差半径从 r[0] = 0 开始，`r[k+1] = (1-α)*r[k] + D`，可读取 `planner.radii`。
- 对第 k 条命令，名义速度上限减去 `K*r[k] + h`。第一条命令相对实测速度的变化上限减去 h。
  第 k 条到下一条的速度变化上限减去 `K*(α*r[k] + D) + 2*h`。这保留了相邻误差之间的相关性。
- 每个未来位置的上下界向内收缩对应半径。末端按持续保持的半径 `D/α` 收缩，
  并要求下一条名义速度能切换到零。反馈和额外调整在此时仍可非零。
  若持续保持所需的位置、速度或加速度余量超过物理限制，构造时报告错误。
  有空间时再留最多 `1e-8` 的位置舍入余量。解算后重新检查收紧的全部边界，
  最大残差超过 `1e-8` 时拒绝导出计划。

`planner.command(state)` 取 η = 0。要跟踪额外软任务，可用
`controller.step(state, tasks, planner.dt, constraints=[planner.velocity_constraint(state)])`，
其中 controller 为 `ConstrainedWBC`，也可使用 `step_levels`。
更换跟踪律、改变控制周期或使用异步预测起点都可能破坏误差界。
时钟不在计划采样点、误差超出范围或计划过期时，反馈接口会报错。
每次求解都会使上次反馈失效，包括新计划求解失败时。
保持条件用于检查末端可行性，不会自动延长指令有效期，也不保证以新测量为中心重规划总能成功。

[双臂扰动示例](../examples/python/tube_tracking.py) 让双侧肘关节分别接近 −2.8 和 2.8 rad，
每次积分后给六个关节同向加 0.5 mrad，持续 160 步。时间步为 20 ms，每 10 步重规划，
预测 25 步，α = 0.25。四组都使用相同的名义保持条件。镜像任务要求两臂对应关节的角度之和为零。

| 配置 | 完成步数 | 镜像误差 RMS，mrad | 最大计划偏差，mrad | 全部关节首次进入目标 ±10 mrad 的时间，s |
| --- | ---: | ---: | ---: | ---: |
| 未预留扰动余量，沿用同一反馈律 | 31 | — | — | — |
| 预留扰动余量 | 160 | 3.52 | 1.89 | 0.72 |
| 另给 WBC 预留 0.01 rad/s，未用 | 160 | 3.23 | 1.89 | 0.90 |
| 使用这部分速度跟踪镜像任务 | 160 | 1.87 | 2.45 | 0.88 |

第一组在第 32 步找不到同时满足速度变化和离散制动要求的指令。
预留速度后，镜像任务能减小双侧角度之和，靠近目标的过程也更慢。
结果取决于初始姿态、目标与限位的距离和扰动模式。这里的位置偏移不模拟外力、传感器延迟或速度扰动。

```bash
uv run python examples/python/tube_tracking.py
uv run python scripts/compare_tube_tracking.py --mode random --seed 7019
uv run python scripts/compare_tube_tracking.py
```

[对照脚本](../scripts/compare_tube_tracking.py) 默认以 938748 为种子，逐行输出 JSON。
每个 `case` 下四种策略使用同一份逐步偏移。默认覆盖 9 种扰动模式、2 个幅度、
4 个反馈比例和 3 种重规划间隔，共 864 组。未完成的运行记录停止阶段和完成步数，
不与完成全程的误差混算。

### 只有过去的参考位置时

如果上游只在当前控制周期给出关节参考位置，`KernelJointPredictor` 可以用一小段历史估计近期目标。
它只读取传给 `observe` 的时间和位置。示例中 `state`、`manager` 沿用前文，
`position` 来自上游的参考信号。

```python
from wholebodyx import KernelJointPredictor

predictor = KernelJointPredictor(history_size=16, length_scale=.2, regularization=5e-4)

def track(state, position, *, new_target=False):
    if new_target:
        predictor.reset()
    path = predictor.observe(state.stamp, position)
    return manager.update(state, path, control_dt=.02)

reference = track(state, [.1])
```

同一段轨迹的时间戳必须严格递增，单位为秒。每次观测都会复制位置并返回同一个
`JointTrajectory` 实例，下一次重规划时才重新拟合。可在最近一次观测时刻或未来采样。
`reset()` 会清除历史。下一次观测返回新的轨迹实例，调度器会按换目标处理。
旧实例保留原片段的历史，不能用来继续读取新片段。

预测器以最后一次观测为常量基线。对历史时间用高斯核
`K[i,j] = exp(-0.5 * ((t[i]-t[j])/length_scale)²)`，将去掉基线的位置矩阵作为右端项，
用 `K + regularization * I` 的一次 Cholesky 分解求解所有关节的系数。
预测时将该时刻的核向量乘以系数再加回基线。只有一个样本时保持位置不变。
正则项允许拟合值与最新观测有偏差，可减小对采样噪声的敏感性。
超过有效历史的远期预测趋向基线，不适合长期外推。

已知目标切换时调用 `reset()`，避免将位置跳变延续成较大的预测速度。
预测器不检查关节范围，规划和执行仍分别验收。历史长度为 M 时，核矩阵有 M² 个元素，
分解耗时随 M³ 增长。使用单一控制线程维护预测器，异步规划只向工作进程传递数值快照。

### 按可达范围规划停车

`ReachabilityJointMPC(limits, horizon=15, dt=.1)` 接受固定关节目标。可指定步长与步数，
没有代价权重。目标函数按以下顺序取舍。

1. 在最后一段速度必须为零的条件下，把关节目标投影到各轴可达的停车区间。无法在时域内停住时返回
   `infeasible`，目标过远时则给出最接近目标的可达停车点。
2. 找到所有轴能在上述位置停住的最早间隔 K。第 K 段及其后的速度为零。
3. 固定终点和 K，最小化速度平方和。这有助于把较短的行程分配到可用的时间段中。

先用离散制动边界限制第一段，再按每段允许的速度变化向前推算。与从第 K 段零速向后推算的范围取交集，
得到每段的速度上下界。若实测位置已越界，第一段结束时必须回到关节范围内。
把各段下界和上界分别求和并乘以步长，得到可达位移的两个端点，还要与关节位置范围取交集。
因为停车后可追加零速指令，所以能用二分搜索找最早停车间隔。

对于给定终点，每轴最小速度范数解等于将一个常数裁剪到各段的速度范围内。沿时间相邻的上下界
变化不超过单段允许的速度变化，所以裁剪后的速度也满足此限制。若初速与所需方向相反，
计划会先按最大允许减速度制动，随后单调走向停车点。求解器按速度界的断点排序，求出位移总和匹配
终点的常数。它不构造稠密预测矩阵，每次调用独立求解，`QPResult.x` 直接给出全部速度。

运行 `uv run python examples/python/control_strategies.py` 查看 `rest_target`。两个关节从静止出发，
目标为 0.32 和 0.10 rad，步长 0.1 s，共 6 段。速度上限分别为 1 和 2 rad/s，加速度上限为 4 和 10 rad/s²。

| MPC | 最后位置，rad | 末段速度，rad/s |
| --- | --- | --- |
| `python` | 0.31655，0.09981 | 0.10345，0.00576 |
| `stopping` | 0.31286，0.09961 | 0，0 |
| `reach` | 0.32000，0.10000 | 0，0 |

`reach` 的首个关节依次执行 0.4、0.8、0.8、0.8、0.4、0 rad/s，另一个关节在前五段保持 0.2 rad/s。
最早停车针对关节独立、分段恒速的预测模型。WBC 限幅、额外任务、跟踪误差和控制网格都会改变实际到达时间。

### 直接预览空间位置

`FrameTrackingMPC` 使用固定基座模型和指定的末端。可以直接给出目标点，不需要先求出一条关节轨迹。
`solve_positions` 接受形状为 `(末端数, 3)` 的固定目标，或者形状为 `(预测步数, 末端数, 3)` 的未来目标序列。
坐标以米计，按 `frames` 的顺序排列。帧名表示固定世界坐标系中的帧原点。可用 `posture` 提供一个固定关节参考，默认使用本次实测位置。

```python
import numpy as np
from wholebodyx import FrameTrackingMPC, RobotState
from wholebodyx.model import PlanarDualArm

model = PlanarDualArm()
state = RobotState(np.zeros(6), np.zeros(6))
planner = FrameTrackingMPC(model, ("left_ee", "right_ee"), horizon=20, dt=.05)
outcome = planner.solve_positions(state, [[.65, .4, 0.], [.63, -.4, 0.]])
if outcome.plan is None:
    raise RuntimeError(outcome.solver.detail)
print(outcome.plan.velocities[0], planner.last_costs)
```

用 `FramePoint` 把工具偏移和观测坐标系一起传入。下例跟踪左手原点、右手延伸 8 cm 的工具点，
以及左手坐标系中的右手原点。这时 `solve_positions` 的第三个目标也要用左手坐标表示。

```python
from wholebodyx import FramePoint

tool = FramePoint("right_ee", offset=(.08, 0., 0.))
relative = FramePoint("right_ee", relative_to="left_ee")
points = ("left_ee", tool, relative)
planner = FrameTrackingMPC(model, points, frame_weights=[1., 1., 10.])
position, jacobian = relative.kinematics(model, state.q)
```

局部工具点随所属帧的旋转而移动。相对目标使用观测帧的逆变换，雅可比同时计入观测帧的平移和角速度。
`FramePoint.kinematics` 返回三维位置及对应速度雅可比，也可以用于构造速度任务。
在同一帧上跟踪多个点能让代价反映朝向变化。两个点仍允许绕连线旋转。
[H1 示例](h1_example.md#跟踪手臂工具点和双脚相对位置) 演示了如何在一个局部注册表中绑定模型与测量点。

在线跟踪空间轨迹时，给 `solve_positions` 或同步的 `MPCReferenceManager`、`VelocitySession`
传入 `FrameTrajectory`。它在将来 N 个时间点采样，每次返回按目标点顺序排列的
`(点数, 3)` 数组。调度器复用同一实例，替换轨迹会立即刷新。

```python
from wholebodyx import FrameTrajectory, MPCReferenceManager

def targets(t):
    shift = .03 * np.sin(t)
    return [[.65, .4 + shift, 0.], [.72, -.4 + shift, 0.], [0., -.8, 0.]]

path = FrameTrajectory(targets)
manager = MPCReferenceManager(planner, planner.limits)
reference = manager.update(state, path, .05)
if not reference.success:
    raise RuntimeError(reference.solver.detail)
```

改用关节目标时，`solve` 和 `solve_trajectory` 用正运动学将关节目标转换为末端位置，关节参考同时参与姿态代价。
规划器需要模型实例，不能只由关节范围构造，未注册为通用进程后端。
一个实例及其模型由同一线程使用。

每个预测时刻的跟踪项为各末端位置误差平方和乘以各自的 `frame_weights`，再加
`posture_weight * ||q - q_ref||²`。该项整体乘以跟踪权重，最后一个时刻改用终端权重。
各段另加 `control_weight * ||v||²`。报告的代价为上述各项之和的一半。

从制动、上一条计划的剩余速度和朝向参考姿态的匀速运动中选择代价较低的可行起点。
手臂伸直时，沿臂向内的目标可能让一阶梯度为零。此时尝试沿雅可比零空间逐渐加速，
只保留满足关节边界且能降低实际代价的方向。运行 `examples/python/control_strategies.py`，
查看 `retract`。初始双手分别离目标 25 和 27 cm，单步末端任务给出零速。
每 50 ms 重新规划并交给 WBC 执行首段速度，3 秒后两手的目标距离均小于 0.01 mm。

每轮高斯–牛顿迭代线性化所有预测时刻的正运动学，用带状 QP 保留同一时刻的关节耦合。
先检查无约束解，必要时再引入位置、速度和速度变化约束的内点迭代。
显式传入 `solver` 时，子问题为稀疏 QP，变量是各步相对于实测关节位置的位移除以 `dt`。
返回的 `QPResult.x` 是按时间展开的完整速度，`iterations` 累计所有子问题的内部迭代次数。
每轮回溯都重新计算实际位置和代价。`last_costs` 保留最近一次成功规划的起始代价与逐轮下降记录。

这是有限次局部优化，默认最多 4 轮。成功表示得到了预测窗口内关节约束通过验收的计划。
目标可能不可达，窗口外也可能需要额外制动。该模型不包含碰撞、接触力或浮动基座平衡约束。

## 选择 WBC

当任务冲突时，先决定希望保留什么。以下例子对同一个关节分别要求 +1 与 −1 rad/s，
两行的权重分别为 4 和 1，速度范围为 ±1 rad/s。

| 策略 | 注册名 | 结果 rad/s | 如何处理冲突 |
| --- | --- | ---: | --- |
| 加权最小二乘 `KinematicWBC` | `python` | 约 0.60 | 加权平方和加正则项 |
| 分层 `HierarchicalWBC` | `hierarchical` | 1.00 | 先最小化第一层误差，再保持已达到的输出求下一层 |
| 最小化最坏误差 `MinimaxWBC` | `minimax` | 约 0.33 | 最小化所有行中最大的 `sqrt(weight) * abs(J v - target)` |
| Huber 损失 `HuberWBC` | `huber` | 约 0.94 | 误差超过 `delta` 后，各行对目标函数的斜率保持不变 |
| 统一任务缩放 `TaskScalingWBC` | `task-scaling` | 0.60 | 先按权重消解冲突，再尽量按统一的比例完成任务变化 |
| 线性速度约束 `ConstrainedWBC` | `constrained` | 0.60 | 本例没有额外硬约束，两个软任务同级 |
| [制动约束 `BrakingBarrierWBC`](sampled_navigation.md) | `barrier` | 0.60 | 同级任务按平方误差求解，命令还需保留一条可按比例减速的直线路径 |

如果未来几步有指定位置窗口，可直接构造 [`CorridorWBC(corridor)`](timed_waypoints.md)。
它把本周期的可选速度收紧到仍能满足后续窗口的区间，再按任务优先级求解。
无需规划器时可手写窗口，或使用 `peak` 算出的 `planner.corridor`。窗口带有具体的初始时间和预测长度。

`hierarchical.step(state, tasks, dt)` 按列表顺序逐项降低优先级。要让多个任务同级，
用 `step_levels` 显式分组。同层的权重决定平方误差的相对重要性。高优先级任务即使因饱和未达到目标，
下一层也会保留它已经达到的输出。把完整的关节姿态任务放在第一层通常会耗尽所有自由度。

```python
from wholebodyx import HierarchicalWBC, JointLimits, LinearTask, RobotState

limits = JointLimits([-2., -2.], [2., 2.], [1., 1.])
controller = HierarchicalWBC(limits)
state = RobotState([0., 0.], [0., 0.])
a = LinearTask([[1., 0.]], [1.], weight=3.)
b = LinearTask([[1., 0.]], [-1.])
c = LinearTask([[1., 1.]], [.4])
result = controller.step_levels(state, [[a, b], [c]], .1)
if result.command is None:
    raise RuntimeError(result.solver.detail)
print(result.command.velocity)  # [0.5, -0.1]
```

`minimax` 在保持最优最大误差的前提下继续减小加权平方误差，避免单个不可达任务掩盖其他目标。
分层和最坏误差控制器在剩余自由度中求最小速度范数。所有策略都跳过零权重行。关节速度可行区间沿用
`JointLimits.velocity_bounds` 的离散制动检查，区间矛盾时不输出命令。

分层和最坏误差控制器在每个控制周期独立求解。雅可比行接近线性相关时，任务误差很接近的解
可能对应差别很大的关节速度。需要连续指令时应同时检查关节速度、加速度和真实任务误差。
平移、转动和姿态的单位不同，比较行误差前要选择符合任务目的的权重。

### 允许输出落在区间内

当目标允许一定公差时，`IntervalTask(J, lower, upper, weight)` 只对超出区间的部分计算加权平方误差。
可与 `LinearTask` 放在同一级，也可按优先级分组。`HierarchicalWBC`、`ConstrainedWBC`、
`BrakingBarrierWBC` 和 `CorridorWBC` 均支持这种任务。上下界相等表示精确目标，
负无穷下界或正无穷上界表示单侧要求。

```python
from wholebodyx import HierarchicalWBC, IntervalTask, JointLimits, LinearTask, RobotState

limits = JointLimits([-2., -2.], [2., 2.], [1., 1.])
state = RobotState([0., 0.], [0., 0.])
band = IntervalTask([[1., 0.]], .2, .8)
total = LinearTask([[1., 1.]], [1.])
demand = LinearTask([[1., 0.]], [1.])
result = HierarchicalWBC(limits).step_levels(state, [[band], [total], [demand]], .02)
print(result.command.velocity)  # [0.8, 0.2]
```

前两级允许任意满足 `0.2 <= v[0] <= 0.8` 且 `v[0] + v[1] = 1` 的速度。
第三级取区间上端。去掉第三级则最小速度范数给出 `[0.5, 0.5]`。
实现为区间内每一行引入可变目标 `y`，最小化 `J v - y` 的加权平方和。
后续层保持已达到的残差，所以误差为零时仍能在区间内移动。最后只最小化关节速度。

区间任务相互矛盾时，控制器会按权重和优先级折中。任何情况下都必须满足的速度要求
应使用 [`VelocityConstraint`](#限制多个关节或末端的组合速度)。需要对将来的位置设置容差时，
见[双臂经过点与镜像任务](timed_waypoints.md#双臂对照)。

### 降低异常任务目标的影响

`HuberWBC(limits, delta=.25, regularization=1e-6)` 最小化各行 Huber 损失的加权和，
另加 `regularization * ||v||² / 2`。当行误差绝对值不超过 `delta` 时，损失是误差平方的一半。
更大时，损失为 `delta * (abs(error) - delta / 2)`。权重乘在损失外，阈值沿用每行原始速度单位。
混合平移、旋转等任务时，应先统一各行的误差尺度。

同一个关节的三个任务分别要求 0.1、0.1 和 10 rad/s，权重相同，速度上限为 1 rad/s。
加权最小二乘和最坏误差控制器都达到上限。分层控制器服从第一个任务，输出 0.1 rad/s。
默认 Huber 控制器输出约 0.225 rad/s。若把第三个目标改成 1000 rad/s，该输出保持不变。
高权重或较大的雅可比系数仍会放大异常行的影响。需要保证任务优先级时应显式分层。

实现用重加权拟合估计较大问题的初值，随后在关节边界和误差阈值之间求解分段二次问题。
每次跨过阈值都更新线性区与二次区。验收时使用对偶下界检查目标差距。
数值失败或无法通过验收时不会输出命令。

### 在关节饱和时保持任务方向

`TaskScalingWBC` 适合需要保持多个速度分量之比的任务，例如手部沿给定方向运动。
在三关节示例中，第一项任务取前两轴的速度之和，第二项取第三轴速度，目标为 `[2, 1]`。
三轴速度上限为 `[0.2, 1, 0.8]` rad/s。第一项最多达到 1.2，因而统一比例至多为 60%。

| 方法 | 关节速度，rad/s | 实际任务输出 |
| --- | --- | --- |
| 加权最小二乘 | 0.2，1，0.8 | 1.2，0.8 |
| 将最小范数解 `[1, 1, 1]` 直接缩小到可行范围 | 0.2，0.2，0.2 | 0.4，0.2 |
| `task-scaling` 利用冗余关节重分配 | 0.2，1，0.6 | 1.2，0.6 |

```python
from wholebodyx import JointLimits, LinearTask, RobotState, TaskScalingWBC

limits = JointLimits([-1.] * 3, [1.] * 3, [.2, 1., .8])
controller = TaskScalingWBC(limits)
task = LinearTask([[1., 1., 0.], [0., 0., 1.]], [2., 1.])
result = controller.step(RobotState([0.] * 3, [0.] * 3), [task], .02)
if result.command is None:
    raise RuntimeError(result.solver.detail)
print(result.command.velocity, controller.last_scale)
```

每个周期先计算满足限位和制动条件、离零最近的关节速度 `v0`。可调关节的目标增量来自
`target - J @ v0` 的加权最小二乘拟合。用奇异值分解消除任务冲突，默认忽略不超过最大奇异值
`1e-8` 倍的方向，可用 `rcond` 修改相对阈值。得到最小范数增量 `d` 和保留任务的零空间基 `Z`。
在关节范围内选择 `v = v0 + alpha * d + Z @ z`，先将 `alpha` 在 0 到 1 之间最大化，
再最小化关节速度范数。末尾重新检查关节边界与保留的方向。

`last_scale` 表示本次完成了多少**投影后的任务变化**。若任务冲突、某轴被锁定或矩阵接近奇异，
比例为 1 也可能存在原始任务误差。当没有保留的变化量时比例按 1 计，复位或失败后为 `None`。
若需要制动，缩放从 `v0` 对应的输出开始。直接跟踪关节速度时，规划器和控制器对同一制动边界的
计算可能相差几个浮点数间距。选择比例时会按各关节的速度范围容许舍入误差，最终命令仍严格裁剪到边界内。
某个分量确实无法按要求前进时，其他分量也可能暂停推进。若需要独立追踪其他目标，应考虑分层或加权最小二乘。

### 限制多个关节或末端的组合速度

`ConstrainedWBC` 接受 `VelocityConstraint(J, lower, upper)`，要求每一行满足
`lower <= J @ v <= upper`。边界可为标量或每行一个数，允许用 `-np.inf` 省略下界，
用 `np.inf` 省略上界。两侧相等就规定了一个速度。所有层都要满足这些约束。
`step` 把软任务放在同一层，`step_levels` 按组从高到低优化，最后保留最小速度范数的解。

```python
import numpy as np
from wholebodyx import ConstrainedWBC, JointLimits, LinearTask, RobotState, VelocityConstraint

limits = JointLimits([-2., -2.], [2., 2.], [1., 1.])
state = RobotState([0., 0.], [0., 0.])
difference = VelocityConstraint([[1., -1.]], .2, .2)
total = VelocityConstraint([[1., 1.]], -np.inf, .6)
controller = ConstrainedWBC(limits, constraints=[difference])
primary = LinearTask([[1., 0.]], [1.])
secondary = LinearTask([[0., 1.]], [-1.])
result = controller.step_levels(state, [[primary], [secondary]], .02, constraints=[total])
if result.command is None:
    raise RuntimeError(result.solver.detail)
print(result.command.velocity)  # [0.4, 0.2]
```

构造时可以用 `constraints(state, dt)` 回调按当前状态计算硬约束，也可以传入固定序列。
每次调用时的 `constraints=` 只在当前周期追加。用 `ReorderedController` 包装时，
本次追加的雅可比按模型关节顺序填写，构造控制器时的固定约束和回调使用后端关节顺序。
没有额外约束时，控制器仍保留关节位置、速度和离散制动边界。

求解器以 2 的整数次幂缩放各行，从最接近零的关节可行速度出发。
如有违反硬约束的行，先给各行引入同一非负松弛量，将其最小化并检查可行性。
若无法满足约束，返回 `infeasible` 并且不生成命令。软任务优化阶段不再有松弛变量。
每轮在当前生效的边界上做最小二乘拟合，必要时加入或释放边界。
恢复到关节速度区间后，再检查所有原始约束。归一化残差超过 `1e-8` 或原始残差超过
`1e-6` 时拒绝命令。遇到数值失败也不会沿用旧速度。

```bash
uv run python examples/python/relative_velocity.py
```

[双臂协作示例](../examples/python/relative_velocity.py) 同时跟踪双手中点、
右手在左手坐标系中的位置和一个会使双手分开的关节姿态偏好。
把相对位置误差乘以每秒 6 得到修正速度。三组使用相同软任务，控制周期为 20 ms，运行 4 秒。

| 相对速度要求 | 最大相对位置误差，mm | 最大中点误差，mm |
| --- | ---: | ---: |
| 仅软任务 | 13.892 | 3.835 |
| 每轴与修正速度相差不超过 3 mm/s | 0.717 | 4.074 |
| 每轴等于修正速度 | 0.012 | 4.084 |

速度约束作用于当前雅可比。即使速度满足等式，关节积分一步后的非线性相对位置仍可能有偏差。
此例没有建模刚性抓取、接触力或碰撞。

## 可复现实验

[双臂对照示例](../examples/python/control_strategies.py) 让六个关节在 4 秒内往返。
所有方法使用相同的未来目标、20 个预测间隔、20 ms 积分步长、100 ms 重规划周期和 Python WBC。
下表为一次运行结果。`full` 使用全为 1 的分块长度，提供逐步独立的位置跟踪基线。

| MPC | 决策数 | 关节误差 RMS，rad | 速度变化 RMS，rad/s | 各次规划末段速度绝对值的最大值，rad/s |
| --- | ---: | ---: | ---: | ---: |
| full | 120 | 0.00887 | 0.02153 | 0.216 |
| smooth | 120 | 0.00940 | 0.02043 | 0.316 |
| blocked | 54 | 0.00919 | 0.02465 | 0.267 |
| stopping | 120 | 0.00898 | 0.02126 | 0 |
| feedforward | 120 | 约 4.2×10⁻⁸ | 0.02362 | 0.565 |

该轨迹的逐段参考速度满足运动学约束，因而前馈方案能非常接近采样点。预测失准、速度饱和或模型偏差
都会改变结果。决策数只反映问题规模，不能据此推断耗时。更大模型可运行 [H1 预览示例](h1_example.md)。
以上实验没有覆盖真实驱动、碰撞、接触力、浮动基座平衡或硬实时调度。
