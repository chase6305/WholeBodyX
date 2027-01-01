# 指定时刻的关节跟踪与反馈

双臂经过三个镜像姿态，要求在 0.4、1.0 和 1.6 秒分别到位，最后一条指令为零。
控制周期为 20 ms。每次积分后，每个关节都可能出现最多 0.5 mrad 的未知位置偏移。
下一周期能读到实际位置和上一条速度指令。可以分别指定经过点的误差容限和其余时间的跟踪目标。

```bash
uv run python examples/python/timed_waypoints.py
uv run python examples/python/timed_waypoints.py --seed 0 --cases 128 > /tmp/waypoints.jsonl
uv run python examples/python/timed_waypoints.py --tolerance .0009
```

默认示例使用相位不同的周期扰动，`--seed` 改用逐步独立的随机正负号。`--cases` 按连续种子输出
JSON Lines。同一组内各策略经历相同的偏移。指定容差的单位为 rad。

## 选择接口

| 已知条件 | 用法 |
| --- | --- |
| 指定几个时刻的位置范围，其他时间由 WBC 自由协调 | `JointCorridor` 直接给出各步位置上下界，交给 `CorridorWBC` |
| 要求尽量减小全程最大误差 | `MinimaxJointMPC.solve_trajectory` 中传入完整参考轨迹 |
| 指定时刻有严格的误差上限 | `error_limit` 给出各时刻的绝对误差上限，`np.inf` 表示该处没有额外限制 |
| 各时刻的跟踪重要性不同 | `error_profile` 给出正的相对误差尺度，越小要求越紧，可和绝对上限同时使用 |
| 在已有位置保证下协调其他任务 | 将 `planner.corridor` 交给 `CorridorWBC`，每个周期重新求解任务速度 |

### 先规划，再按实际位置执行

```python
import numpy as np
from wholebodyx import BackendRegistry, CorridorWBC, JointLimits, LinearTask, RobotState

limits = JointLimits([-1.], [1.], [1.], [4.])
state = RobotState([0.], [0.], stamp=3.)
goal = np.array([0., 0., .19, .19, .19, .19])[:, None]
cap = np.full(len(goal), np.inf)
cap[2] = .01
planner = BackendRegistry().create_planner(
    "peak", limits, horizon=len(goal), dt=.1, disturbance=.001, error_limit=cap
)
result = planner.solve_trajectory(state, goal)
if result.plan is None:
    raise RuntimeError(result.solver.detail)
print(planner.error_bounds, planner.corridor.lower[:, 0])
wbc = CorridorWBC(planner.corridor)
for k in range(len(goal)):
    posture = LinearTask([[1.]], planner.command(state).velocity)
    control = wbc.step(state, [posture], planner.dt)
    if control.command is None:
        raise RuntimeError(control.solver.detail)
    v = control.command.velocity
    offset = .001 * (-1)**k
    state = RobotState(state.q + planner.dt*v + offset, v, state.stamp + planner.dt)
    assert abs(state.q[0]-goal[k, 0]) <= min(cap[k], planner.error_bounds[0]) + 1e-9
```

第三步要求到达 `[0.18, 0.20]` rad，最小全程误差上界为 0.08325 rad。去掉 `error_limit`，
上界为 0.0538 rad，但第三步可以偏得更远。只需单关节反馈时，可以直接执行 `planner.command(state)`。
若只想约束第三步，直接定义窗口即可。

```python
from wholebodyx import JointCorridor

lower, upper = np.full((6, 1), -1.), np.full((6, 1), 1.)
lower[2, 0], upper[2, 0] = .18, .20
window = JointCorridor(limits, lower, upper, .1, stamp=3., disturbance=.001)
lo, hi = window.velocity_bounds(RobotState([0.], [0.], stamp=3.))
print(lo, hi)
```

单独使用 `JointCorridor` 时，上下界的形状均为 `(N, J)`，第 1 行对应起点后一个周期。
窗口与关节限位取交集。`velocity_bounds(state)` 返回当前关节速度下界和上界。
如有任一分量下界高于上界，则实测状态没有可行的后续控制。`CorridorWBC.step` 此时返回
`infeasible` 且没有指令。`step_levels` 支持任务分层，也可传入本周期的硬约束
`constraints=[VelocityConstraint(...)]`。未来各步若再加入耦合硬约束，可能不再有解。

### 计算含义和适用条件

每个关节独立建模。位置按 `q[k+1] = q[k] + dt * v[k] + w[k]` 演化，`abs(w[k]) <= disturbance`。
扰动在选好指令之后发生，下一步可以据实调整。`disturbance` 是每周期位置偏移的上界，
可传标量或每关节一项。速度、相邻指令变化量和位置均要满足 `JointLimits`。最后一步速度为零，
最后一次扰动仍然存在。因此示例中即使倒数第二步结束前已对准目标，最后两个偏移仍可能同向叠加。
末次到位容差低于 1 mrad 时，使用硬容差的方案均报告无解。

在具备上述反馈能力的所有策略中，规划器对每个关节独立求最小半径 `r`，使每个未来时刻都满足

```text
abs(q[k+1] - target[k]) <= min(error_limit[k], r * error_profile[k])
```

`error_profile` 默认全为 1，`error_limit` 默认不限制。两者支持 `(N,)`、`(N, 1)` 或 `(N, J)`。
成功后 `error_bounds` 为长度 J 的半径向量。`solve(state, goal)` 使用固定目标，
`solve_trajectory` 接受 [未来位置数组或时间函数](control_strategies.md#预览未来轨迹)。
`reset()` 和失败的求解会清除规划器的反馈状态。已经取得的窗口快照保留原来的时间范围。

算法从最后一个位置窗口开始反向投影。令 `x = dt * v`，每步保留允许的位移区间，以及
`q + k*x` 的上下界。向前一时刻投影时，先给每侧留出本步扰动量，再结合可用的速度变化量更新
不同斜率的直线。只有上下界能同时满足的位移才会留下。每条直线都可从一个未来窗口的单位斜率
截距恢复，因此存储量随预测长度和关节数的乘积线性增长。

误差半径越大，允许的位置范围越宽。先用可达距离和剩余制动步数求下界，再对尚未达到下界的
关节搜索可行半径。通常使用 `1e-9` 的半径分辨率，数值范围很大时随浮点精度调整。
Python 每轮可批量测试多个半径，C++ 逐关节二分，迭代计数不可直接比较。
求解器在每个可行速度区间内优先靠近下一目标，固定目标还会考虑制动距离。

`JointPlan` 保存零扰动时的轨迹。实际执行要在同一个时间网格上每周期读一次状态并调用反馈。
跳过采样点、超出位置扰动上界、在间隔内重新插值或晚到的计划都可能使后续约束失效。
检查范围截止到最后一个采样点，未覆盖下一次重规划、持续保持、力矩、碰撞或连续时间接触。

## 双臂对照

两臂各三个关节。镜像任务使同一对关节的位置之和接近零，姿态任务使用逐关节参考。
下表单位为 mrad，记录默认周期扰动下三个经过点的最坏误差、全程最大绝对误差和均方根误差。

| 方案 | 经过点最大误差 | 全程最大误差 | 跟踪 RMS | 镜像 RMS |
| --- | ---: | ---: | ---: | ---: |
| 逐步跟踪与镜像 `reactive` | 4.65 | 44.05 | 10.00 | 0.46 |
| 只限制三个经过点 `waypoints` | 1.00 | 49.33 | 11.39 | 0.48 |
| 全程统一尺度 `uniform` | 6.33 | 6.33 | 1.42 | 0.84 |
| 经过点相对尺度 0.04 `focused` | 1.00 | 24.00 | 4.04 | 2.38 |
| 相对尺度加镜像优先 `focused_coordinated` | 1.00 | 25.00 | 4.99 | 0.61 |
| 经过点硬上限 `deadline` | 1.00 | 23.97 | 4.00 | 2.34 |
| 硬上限加镜像优先 `deadline_coordinated` | 1.00 | 24.97 | 4.94 | 0.62 |
| 硬上限加镜像容差 `deadline_band` | 1.00 | 24.97 | 4.82 | 0.73 |

相对尺度方案恰好满足本例的容差。改动参考、扰动量或 `--waypoint-scale` 后，需要重新检查
`waypoint_bound_mrad`。硬上限方案不需要调这个比例，每侧三个关节的全程误差上界分别为
4.38、1.11 和 24.97 mrad。除 `reactive` 末速为 0.0412 rad/s 外，其他方案末速均为零。

种子 0 至 127 的随机偏移对照中，两组加镜像优先的峰值误差规划都在 128 次运行中满足
三个经过点的 1 mrad 要求。各次跟踪 RMS 的平均值分别为 6.78 和 5.22 mrad。
镜像 RMS 的平均值分别为 0.79 和 0.79 mrad。全程统一尺度的平均跟踪 RMS 为 1.06 mrad，
但每次都有经过点超过 1 mrad。

`deadline_band` 使用 [`IntervalTask`](control_strategies.md#允许输出落在区间内)。
设 `P` 为逐对求和的矩阵，镜像任务只惩罚预测的 `P @ (q + dt*v)` 在 ±1 mrad 之外的部分。
可通过 `--mirror-tolerance` 设置半宽，单位为 rad。扰动发生在这个预测之后，
所以该软任务不会限制偏移后的实际镜像误差。相同的 128 组扰动中，三个经过点全部达标，
各次跟踪 RMS 的平均值降至 3.78 mrad，镜像 RMS 的平均值为 0.84 mrad。

## C++、独立进程与验证

C++ 接口位于 [minimax_mpc.hpp](../include/wholebodyx/minimax_mpc.hpp)，`MinimaxJointMPC`
实现 `Planner`。C++ 的扰动向量为 J 项，误差尺度和绝对误差上限均为 N 行 J 列，传空矩阵使用默认值。
绑定需要与源码匹配的本地扩展。构建方式见 [README](../README.md)。

```bash
PYTHONPATH=build/native uv run wholebodyx doctor --require peak native-peak
PYTHONPATH=build/native uv run python examples/python/timed_waypoints.py --backend native
uv run python examples/python/process_mpc_wbc.py --preview --backend peak --wbc-backend huber
uv run pytest -q tests/python/test_corridor.py
```

进程内也可使用 `wholebodyx.native.NativeJointCorridor` 和 `NativeMinimaxJointMPC`。
独立进程返回的 `PlanningReply` 带有 `error_bounds` 和 `corridor`。主进程可用窗口进行反馈，
[参考调度器](execution.md#独立进程关节-mpc) 本身仅使用名义轨迹。
单元测试用小规模场景树线性规划独立核对最优半径，所有历史相同的分支共用已经作出的速度决策。
另有初始不可行、末速、扰动端点、混合静止与移动目标、双后端一致性和过期窗口检查。
