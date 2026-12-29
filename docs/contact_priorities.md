# 固定接触下的外力裕量与质心优先级

三个控制器均接收 `DynamicsState` 和 `CoMReference`，交给同一个
[`TorqueControlLoop`](execution.md#动力学数据与力矩执行) 检查和下发力矩。
先选择任务需要的取舍，再指定外力范围和允许的关节偏移。

| 对照名 | 控制器 | 适用场景 |
| --- | --- | --- |
| `weighted` | `ContactWBC` | 同时权衡质心、姿态、力矩和双脚载荷，沿用原有默认值 |
| `robust` | `RobustContactWBC` | 继续使用加权目标，根据已知的广义外力范围逐行计算约束裕量 |
| `priority` | `PriorityContactWBC` | 先最小化名义质心加速度误差，再优化姿态、力矩和载荷。精度优先时关节可能移动更多 |

## 运行 H1 对照

从仓库根目录运行，默认使用 [H1 测试模型](../tests/data/h1/robot.urdf)，无需网格文件。
每种控制器单独初始化。仿真端只接收力矩，用自己的接触锚点和外力计算加速度与实际足底反力。

```bash
uv run --extra urdf python scripts/compare_contact_wbc.py
uv run --extra urdf python scripts/compare_contact_wbc.py --reference mpc
uv run --extra urdf python scripts/compare_contact_wbc.py --amplitude .05 --push 0 5 0
uv run --extra urdf python scripts/compare_contact_wbc.py --amplitude .05 --push 0 5 0 --backend priority --posture-radius .5
uv run --extra urdf python scripts/compare_contact_wbc.py --push .5 -4 2 --budget 1 5 3
```

脚本每个控制器输出一行 JSON。默认每 5 ms 更新一次，8 s 内完成左右各一次侧移。
`--amplitude` 为单侧峰值，单位 m。骨盆从 2.0 s 至 2.2 s 承受
`--push` 指定的世界坐标系力，单位 N。`--budget` 是三个方向的绝对值上限，
默认取 `0 5 0`，控制器在整个试验中只知道范围。加权基线有推力时沿用原示例的
`contact_reserve=0.5`，其余两个控制器用外力范围计算裕量。
解析参考提供目标位置、速度和加速度。`--reference mpc` 使用现有质心预览 MPC。
误差均对照积分后对应时刻的原始解析位置，统计三维差的范数。

下表为本地解析参考下的结果，峰值关节偏移指任一驱动关节相对初始角度的最大绝对变化。

| 侧移 / 推力 | 控制器 | 质心 RMS (mm) | 峰值力矩 (N·m) | 峰值关节偏移 (rad) |
| --- | --- | ---: | ---: | ---: |
| 35 mm / +3 N | 加权 | 4.186 | 29.99 | 0.218 |
| 同上 | 外力鲁棒 | 4.186 | 30.00 | 0.218 |
| 同上 | 质心优先 | 0.025 | 28.48 | 0.587 |
| 同上 | 质心优先，偏移上限 0.35 rad | 0.026 | 30.42 | 0.350 |
| 50 mm / +5 N | 加权 | 第 400 步后停止 | — | — |
| 同上 | 外力鲁棒 | 6.819 | 34.27 | 0.355 |
| 同上 | 质心优先 | 0.041 | 32.86 | 1.002 |
| 同上 | 质心优先，偏移上限 0.5 rad | 0.043 | 36.61 | 0.500 |

50 mm / +5 N 的加权基线在外力首次施加时，正向动力学算出的足底反力超出物理接触边界。
脚本保留 `status="stopped"`、原因和已完成的步数。此时统计量只覆盖成功的前缀。
切换为质心 MPC 后，同一工况下三个控制器都完成了 1600 步，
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

## 约束与求解

1. 对每个关节，按当前速度和下一速度的平均值计算本周期位移，
   再为下一速度以 20 rad/s² 逐步制动到零预留距离。上下限分别计算。
2. 给定当前质量矩阵 $M$ 和接触雅可比 $J$，保持力矩与接触加速度不变，
   逐列求解 $M\Delta a-J^T\Delta f=B$ 与 $J\Delta a=0$。
   对每个不等式行 $A_i$，外力引起的最大绝对变化为
   $\lVert A_i [\Delta a;0;\Delta f]\rVert_1$。下界加上该值，上界减去该值。
   动力学等式由外力直接改变右端。启用非零外力范围时要求接触反力唯一。
3. 质心优先控制器先尝试直接满足期望加速度。不可达时，在相同硬约束下求欧氏距离最近的
   名义加速度，锁定得到的三维输出，再求解原加权目标。
   `formulate_levels()` 返回原单位的二级 QP 封装和已减去漂移项的一级任务右端。
   `formulate()` 只返回前者。两者均不更新求解历史。

外力裕量针对当前采样点的固定接触线性方程。后续周期还要重新检查可行性。
制动距离假设未来可以施加给定减速度，足底不滑动、不离地，模型和关节测量准确。
这里没有验证接触切换、跌倒恢复、实机或硬实时能力。
