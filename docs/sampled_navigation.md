# 双轴滑台绕行

目标在障碍物正后方时，沿目标方向走再减速，会正好停在障碍物前。
[示例](../examples/python/sampled_navigation.py) 让两种采样 MPC 尝试提前向侧方运动，
再交给同一个速度级 WBC 跟踪。可用以下命令运行，生成的 HTML 能在本地浏览器直接打开。

```bash
uv run python examples/python/sampled_navigation.py --html /tmp/center.html
uv run python examples/python/sampled_navigation.py --scene slalom --html /tmp/slalom.html
uv run python examples/python/sampled_navigation.py --scene offset --html /tmp/offset.html
```

![正中场景在 0.7 秒时的离线回放，MPPI 从上方绕行，CEM 从下方绕行](assets/sampled-navigation.png)

点选不同方案，拖动时间轴比较当时的位置、速度指令和下一段的最小间隙。
实线为已走过的路径，虚线随重规划更新，空心方块为从当前指令开始按比例制动的终点。
到达时间是首次进入目标 1 cm 内并保持到仿真结束的时刻。间隙量到障碍物表面，包含预留的 30 mm。

| 场景 | 制动 WBC | CEM + WBC | MPPI + WBC |
| --- | ---: | ---: | ---: |
| 正中 `center` | 未到达，30.0 mm | 1.6 s，84.6 mm | 1.6 s，84.9 mm |
| 双障碍 `slalom` | 2.1 s，32.0 mm | 1.7 s，72.6 mm | 1.7 s，86.5 mm |
| 偏置 `offset` | 2.2 s，33.4 mm | 1.7 s，64.8 mm | 1.8 s，64.8 mm |

以上是 `--seed 0` 的一次运动学仿真。两轴从 (−0.7, 0) 移至 (0.7, 0) m，
每轴限速 1.1 m/s，加速度上限 3 m/s²，控制周期 100 ms，总时长 3.2 s。
每 400 ms 重规划 28 个控制周期。直接跟踪时，WBC 的目标速度是位置误差乘以 5 s⁻¹。
有 MPC 时，改用计划速度加上对计划位置的同增益反馈。
表中的时间是模拟运动时间，不包含计算开销。随机种子和参数都会影响结果。

## 接入规划器和控制器

```python
import numpy as np
from wholebodyx import BackendRegistry, BallObstacle, ClearanceCost, JointLimits, LinearTask, RobotState

limits = JointLimits([-1., -.72], [1., .72], [1.1, 1.1], [3., 3.])
state = RobotState([-.7, 0.], [0., 0.])
goal = [.7, 0.]
balls = [BallObstacle([0., 0.], .23, padding=.03)]
cost = ClearanceCost(balls, buffer=.04, weight=400., goal=goal)
registry = BackendRegistry()
mpc = registry.create_planner(
    "cem", limits, horizon=28, dt=.1, samples=128, iterations=4, knots=7,
    noise=.55, seed=0, tracking_weight=5., control_weight=.05,
    terminal_weight=45., rollout_cost=cost,
)
wbc = registry.create_controller("barrier", limits, obstacles=balls)
prediction = mpc.solve(state, goal)
if prediction.plan is None:
    raise RuntimeError(prediction.solver.detail)
task = LinearTask(np.eye(2), prediction.plan.velocities[0])
result = wbc.step(state, [task], mpc.dt)
if result.command is None:
    raise RuntimeError(result.solver.detail)
print(result.command.velocity, wbc.last_stop_steps)
```

换成 `"mppi"` 可复用同一份配置。两个规划器也接受
[`solve_trajectory`](control_strategies.md#预览未来轨迹)。在命令行或工厂中只选后端名时，没有预设障碍物。

### 采样和筛选

- 从驶向第一个目标的可达停车计划出发，加入之后各参考区间的平均速度。
  候选还包括零速度、未过期的上次计划后段，以及有额外代价和加速度限位时的等比例制动。
- 在 `knots` 个时刻按关节生成高斯扰动，线性插值得到各步速度修正。`noise` 以每个关节限速为单位。
  每轮用 `samples` 个随机样本，按 `batch_size` 分批向前积分。
  每步施加速度、加速度和离散制动边界，还要为末段零速保留足够的步数。
- `CrossEntropyMPC` 用代价最低的一组有效样本更新均值和逐分量标准差。
  `elite_fraction` 指相对全部样本的比例，有足够样本时至少取两条。
  `PathIntegralMPC` 保持方差不变，根据代价和高斯分布的似然比更新均值。
  似然比在施加关节约束之前的扰动空间计算。`temperature` 越低，越强调低代价样本。
- 每轮都对均值对应的路径重新评分，绕到两侧的可行路径取平均也可能穿过障碍。
  固定目标时，额外尝试从最佳路径的不同位置切换到朝目标减速，候选数量至多为 `samples`。
  只接受通过整段检查且代价更低的路径。返回的是实际评估过的最佳合格样本。

`last_costs` 给出初始候选和每轮结束时的最优代价，末项包含末段调整。
`last_evaluations` 统计全部评分次数。调用 `reset()` 会清空上次计划并重置随机序列。
若所有候选都被拒绝，返回 `iteration_limit` 和空计划。有限次搜索可能漏掉可行路径。

### 轨迹代价和可用空间

基本代价为每步位置误差和速度的加权平方和，最后一个位置使用 `terminal_weight`
替代 `tracking_weight`。自定义 `rollout_cost(times, positions, velocities)` 可以附加代价。
三个输入为只读数组，形状依次为 `(N+1,)`、`(B,N+1,J)`、`(B,N,J)`。
时间为绝对秒，第一帧是当前状态。返回形状为 `(B,)` 的实数数组，用正无穷拒绝某条路径。
各项应只依赖自身路径，避免结果受分批方式影响。
[独立规划进程](execution.md) 可以使用内置的 `ClearanceCost`，自定义回调需在进程内使用。

`BallObstacle` 排除满足 `||B q − center|| < radius + padding` 的位置。
默认 B 为单位阵，也可用固定的 `projection` 选择部分坐标或计算两个滑台的位置差。
`segment_clearance` 计算每个直线段到球心的最近距离，再减去半径和 `padding`。
`ClearanceCost` 拒绝任一段间隙为负的路径，对低于 `buffer` 的部分额外按差值平方计分。
传入 `goal` 时，各障碍物的软缓冲上限分别取目标处可用的非负间隙，硬边界保持不变。
目标改变时，应按新目标重建这份代价配置。

```bash
uv run python scripts/compare_sampled_navigation.py --seed 29947 --cases 108
```

[对照脚本](../scripts/compare_sampled_navigation.py) 逐行输出 JSON。
在目标处硬边界外仅剩 3–65 mm 时，固定 40 mm 软缓冲会持续惩罚一些目标位置。
108 组几何条件乘两种 MPC，固定软缓冲在 3.6 s 内有 95/216 次到达，
按目标处间隙调整后有 216/216 次到达。两组最小实际间隙分别为 42.6 和 34.4 mm。

## 制动 WBC 的约束

`BrakingBarrierWBC` 沿用 [分层任务和线性速度约束](control_strategies.md#限制多个关节或末端的组合速度)。
它要求本步速度 v 后面还能执行 `(1 − 1/m) v, …, v/m, 0`。
整条制动轨迹位于当前位置 q 和终点 `q + D v` 间，`D = dt (m+1)/2`。
终点须在关节限位内，并与当前位置位于每个扩张球的同一个支撑半空间。
以从球心指向当前位置的单位向量 n 和当前间隙 g 表示，约束为 `nᵀ B v ≥ −g/D`。

对给定命令，较短的可行减速时间对应更短的线段。
在速度变化率限位下，最少减速步数与上一步相比最多相差一步，因此至多比较三组线性约束。
没有加速度限位时取 m = 1。`last_stop_steps` 是选中的 m，失败后为 `None`。
额外的 `VelocityConstraint` 仅作用在本步。若状态已经进入禁区或没有可行的直线制动方案，控制器不返回命令。

上述检查以静态几何、固定线性映射和分段恒速积分为前提。
随姿态变化的机械臂雅可比不能直接充当这个投影。
实际驱动延迟、扰动、整机网格碰撞和接触动力学都超出了这个示例的范围。
