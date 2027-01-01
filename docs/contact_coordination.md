# H1 乱序角度反馈与质心参考平滑

详见[连续 800 ms 角度断流时的接触跟踪和增益调节](contact_recovery.md)。

**需要减少规划调用时**，可以改为按跟踪偏差的变化量触发，并用有限步平滑分摊参考跳变。
**需要减少力矩快速反转时**，可以在 WBC 的软目标里加二阶差分代价。
**角度包乱序到达时**，可以在原始采样时刻校正角度，再用后续测速更新到当前时刻。
三项功能可独立使用。默认仍立即使用当前参考、按原有时序规划，二阶差分权重为零。

## 先复现一个场景

在项目根目录运行。使用 Python 控制器即可，构建原生接触投影扩展后可加
`--projection-solver native`。以下成组试验使用原生投影。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --extra urdf python scripts/compare_contact_tube.py --window --case 2 --html build/window.html
uv run --extra urdf python scripts/compare_contact_tube.py --jitter --case 86 --html build/reorder.html
uv run --extra urdf python scripts/compare_contact_tube.py --coordinated lag --case 2 --cycles 12
```

回放可查看质心误差、力矩与二阶差分，定位到峰值对应的关节和控制步。
批量试验去掉 `--html`，以 `--all` 替换 `--case`，也可仅选择需要的配置。

```bash
uv run --extra urdf python scripts/compare_contact_tube.py --window --all --profile absolute --profile window6 > window.jsonl
uv run --extra urdf python scripts/summarize_contact_tube.py absolute window6 window.jsonl
```

## 触发条件与 WBC 软位置

设 $e(t)$ 为当前测得水平质心位置减去当前计划的采样位置，$t_0$ 为接受计划的时刻。
`CoMReferenceManager` 配置 `early_replan_mode="drift"` 后，用
$\|e(t)-e(t_0)\|_\infty$ 决定是否提前更新。保存的是新计划接受后的**带符号**残差。
部分反馈会留下非零偏差，稳定残差不会持续触发刷新，误差反向时能检测到变化。
最短和最长周期、按经过时间调整的反馈增益沿用[提前刷新规则](contact_feedback.md)。
绝对误差超过跟踪容差时仍立即重规划，报告中的 `tracking_error` 仍是绝对误差。

```python
from math import sqrt
from wholebodyx import CoMReferenceManager, TubeContactWBC

manager = CoMReferenceManager(
    planner, replan_period=.05, min_replan_period=.01,
    early_replan_mode="drift", early_replan_error=.0001,
    periodic_feedback=1.-sqrt(.9), periodic_velocity_feedback=0.,
)
controller = TubeContactWBC(
    robot, initial, com_radius=.00398, com_rate=8., com_decay_rate=32.,
    com_reference_kernel=[1./6.]*6, torque_step_limit=.5, torque_step_weight=1.,
)
```

上例只展示关键接口。完整试验还设置外力范围、姿态约束、接触裕量和估计器，
详见 [compare_contact_tube.py](../scripts/compare_contact_tube.py)。

`com_reference_kernel` 是至少两个非负权重，总和为 1，按当前步至未来各步排列。
启用它时 `com_reference_alpha` 须保留为 1。给定当前原始参考位置 $p_k$，
从上一原始参考的位置、速度、加速度按恒加速度外推得到 $\hat p_k$。
仅把 $p_k-\hat p_k$ 这部分修正按权重分摊，正常的外推运动不需要等待。
例如 6 个等权重对一次 60 µm 跳变每步施加 10 µm。相邻跳变的修正叠加。
对当前步已到达的修正，算法只需保留尚未施加的偏移量，无需预知未来跳变。

- 仅改变质心加速度任务的软位置项。速度、加速度前馈、载荷分配和硬误差带沿用原参考。
- 时间不连续、单次跳变或累计软位置偏移在任一轴超过半径时，重新跟随原参考。
- 只有成功求解后才推进历史。调用 `reset()` 清空所有待施加修正。按步数指定的平滑时长依赖控制频率。

## 力矩二阶差分

可在 `RobustContactWBC`、`PriorityContactWBC` 和 `TubeContactWBC` 中设置
`torque_curvature_weight`，支持非负标量和按执行器排列的向量。
令 $\Delta\tau_k=\tau_k-\tau_{k-1}$，$\Delta^2\tau_k=\Delta\tau_k-\Delta\tau_{k-1}$。
对每个执行器增加 $w_i(\Delta^2\tau_{k,i})^2/2$，相当于把上一力矩增量线性外推后追踪。
该项为软代价，在分层控制器中属于第二层。原有单步变化硬上限继续生效。

有两条历史力矩时才启用，`initial_torque` 算第一条。
单独构造 QP 和失败的求解均不提交历史。使用固定周期，断流或指令未执行时应重置。
本指标按步计算，单位 N·m，没有除以时间间隔的平方。

## 角度包乱序、丢失与尖峰

```python
from math import log
from wholebodyx import BufferedJointEncoderFilter

encoder = BufferedJointEncoderFilter(
    max_delay_steps=10, position_sigma=.0001, velocity_sigma=.003,
    correlation_time=-.005/log(.95), innovation_limit=4.,
)
first = encoder.update(synchronized)
second = encoder.update(rate_only, position_available=False)
current = encoder.update(
    measured, position_available=True,
    delayed_positions=[(rate_only.stamp, late_joint_angles)],
)
```

首帧必须同步。每次仍提供当前基座、原始关节速度和递增时间戳，缺角度时用有限占位值。
迟到包只带关节角，时间戳须精确匹配过去 `max_delay_steps` 步内尚未接收角度的采样点。
同一批可乱序，按最早受影响的状态开始重放，只返回当前估计。
过期、重复、未知时间戳及形状错误会拒绝整批输入，包含本次当前帧，可去掉错误包后重试。
按历史重算限幅次数，不重复累计被替代的更新。测速流中断后应重置。
存储量与重放开销随缓存步数和关节数增加。估计之后再做固定足底位姿与速度校正。

## 仿真对照

采用 [H1 固定接触试验](contact_feedback.md) 的原始横移目标、三轴外力、200 Hz 力矩闭环和
运动与力矩判据。默认每条 8 s，共 1,600 步。每个方案在同编号上使用相同输入。
力矩指标每步先按执行器计算有符号差分，再取最大绝对值，最后按时间求 RMS。
均值先按轨迹计算再在共同完成的子集上平均。关节测速预算 0.018 rad/s 另行检查。

| 模式 | 编号 | 对照内容 |
| --- | --- | --- |
| `--curvature` | 1152–1247 | 延迟 50 ms，二阶权重 0、0.25、0.5、1 |
| `--jitter` | 1248–1343 | 是否回填及是否对角度残差限幅 |
| `--drift` | 1344–1439 | 绝对偏差 500 µm 与偏差变化 50、100、250 µm |
| `--coordinated sync/lag/jitter` | 1440–1535 | 相同外力与基础噪声，三种采样时序，交叉比较触发条件和软位置平滑 |
| `--window` | 1536–1631 | 独立乱序输入，比较指数平滑与有限步平滑 |
| `--loss-block 0/20/80/160` | 1536–1631 | 复用有限步场景，固定丢包总数 |
| `--outage screen/validation` | 1536–1631 / 1632–1727 | 连续丢失 800 ms，接触裕量筛选与独立复核 |

### 单项对照

- `--curvature` 四组均 96/96 达标。相对 `step45`，`curve50` 的二阶差分 RMS
  从 0.06959 降至 0.06216 N·m，一阶差分 RMS 从 0.10842 增至 0.11026 N·m。
  另一次 12 场景筛选采用接触裕量 3.5% 的 `step1`，权重为 4 时全部提前停止，权重过大可能损害闭环表现。
- `--drift` 四组均 96/96 达标。从 `early500` 到 `drift100`，平均规划次数
  从 344.5 降至 196.1，但二阶差分 RMS 增加 62%。因此以下交叉对照同时检查软位置平滑。
- `--jitter` 中，角度延迟为 0–10 步均匀抽样，另有 10% 独立丢包，每秒随机注入
  一次 ±3 mrad 单关节尖峰。首帧同步。基座与测速始终及时。同一控制步的到包按时间排序。

| 乱序处理 | 角度残差限幅 | 运动与力矩达标 | 完成轨迹中测速超预算 |
| --- | --- | ---: | ---: |
| `discard` 丢弃比之前已接收位置更旧的包 | 无 | 95/96 | 51/95 |
| `replay` 回填 | 无 | 95/96 | 53/95 |
| `discard4` 丢弃 | 4σ | 96/96 | 0/96 |
| `replay4` 回填 | 4σ | 96/96 | 0/96 |

不限幅的两组都在 1334 号第 287 步后触发足底反力检查。限幅条件下，回填将角度 RMS
从 62.09 降至 58.38 µrad，测速 RMS 从 1.671 降至 1.650 mrad/s。
回填本身不能抵消尖峰对推断速度的影响。

### 联合对照与有限步平滑

`--coordinated` 使用 4.5% 接触裕量、一阶力矩权重 1、二阶权重 0。
`absolute` 和 `incremental` 分别按 0.5 mm 绝对偏差和 0.1 mm 偏差变化触发。
`softAbsolute` 和 `softDrift` 分别为两者加入系数 0.4 的指数平滑。
固定延迟组将滤波器角度标准差设为实际值的两倍，乱序组使用回填与 4σ 限幅。
跨采样模式的差异同时反映了这些配置的变化。下表在各自模式内比较，每格均为 96 条轨迹的均值。
每种采样模式的四组均 96/96 达标，测速也未超预算。

| 输入 | 方案 | 规划次数 | 质心 RMS (mm) | Δτ RMS (N·m) | Δ²τ RMS (N·m) |
| --- | --- | ---: | ---: | ---: | ---: |
| 同步 | absolute | 346.7 | 1.7249 | 0.10534 | 0.06981 |
| 同步 | incremental | 196.1 | 1.7242 | 0.12326 | 0.11038 |
| 同步 | softAbsolute | 346.3 | 1.7223 | 0.10063 | 0.04312 |
| 同步 | softDrift | 195.9 | 1.7217 | 0.10579 | 0.05468 |
| 固定延迟 50 ms | absolute | 346.8 | 1.7249 | 0.11014 | 0.07087 |
| 固定延迟 50 ms | softDrift | 195.9 | 1.7217 | 0.11064 | 0.05527 |
| 乱序 | absolute | 346.7 | 1.7249 | 0.11160 | 0.07326 |
| 乱序 | softDrift | 195.9 | 1.7217 | 0.11214 | 0.05866 |

如果优先降低力矩差分，同步组的 `softAbsolute` 两项差分均最低，但仍频繁规划。
若希望同时减少规划次数和两项力矩差分，可在偏差变化触发下尝试有限步平滑。
在另外 96 个乱序场景中，`--window` 的四组均 96/96 达标，均未超测速预算。

| 方案 | 规划次数 | 质心 RMS (mm) | Δτ RMS (N·m) | Δ²τ RMS (N·m) |
| --- | ---: | ---: | ---: | ---: |
| absolute | 344.8 | 1.6885 | 0.11049 | 0.07199 |
| softDrift | 194.6 | 1.6854 | 0.11116 | 0.05801 |
| window4 | 194.6 | 1.6854 | 0.11083 | 0.05399 |
| window6 | 194.5 | 1.6838 | 0.10863 | 0.05011 |

`window6` 相比 `absolute` 平均规划次数减少 43.6%，一阶差分降低 1.7%，二阶差分降低
30.4%。只比较触发方式相同的 `softDrift` 和 `window6`，二阶差分降低 13.6%。
`window4` 和 `window6` 都使用等权重，修正从发生跳变的当前步开始。

### 长时复核

取 2、14、26、38、50、62、74、86、11、35、59、83 号局部场景。
前八个覆盖外力盒的八个角点。使用 `--cycles 12` 重复外力，每周期换新噪声，
控制状态连续，每条共 96 s、19,200 步。该子集与短试验有重合。

同步、固定延迟和乱序三组交叉对照各 4 种配置，每种均有 12/12 条达标且测速未超预算。
以下列出绝对偏差触发和偏差变化触发加指数平滑的对照。

| 输入 | 方案 | 规划次数 | 质心 RMS (mm) | Δτ RMS (N·m) | Δ²τ RMS (N·m) |
| --- | --- | ---: | ---: | ---: | ---: |
| 同步 | absolute | 4283.3 | 1.9410 | 0.11357 | 0.07409 |
| 同步 | softDrift | 2449.3 | 1.9377 | 0.11393 | 0.05801 |
| 固定延迟 50 ms | absolute | 4283.3 | 1.9410 | 0.11861 | 0.07517 |
| 固定延迟 50 ms | softDrift | 2449.6 | 1.9377 | 0.11915 | 0.05844 |
| 乱序 | absolute | 4282.6 | 1.9410 | 0.11953 | 0.07720 |
| 乱序 | softDrift | 2449.2 | 1.9377 | 0.11996 | 0.06143 |

独立乱序组 `--window --cycles 12` 的四种配置也均 12/12 达标，无测速超预算。
从 `absolute` 到 `window6`，平均规划次数从 4174.8 降至 2395.5（−42.6%），
质心 RMS 从 1.7978 降至 1.7933 mm，一阶和二阶差分 RMS 分别从 0.11489 和
0.07330 降至 0.11313 和 0.05188 N·m（−1.5% 和 −29.2%）。
以上 192 条长轨迹均未触发规划连续性回退。

### 角度包连续丢失

为区分丢包总数与连续时长，复用上面 12 个 `--window` 场景，每条 1,600 步恰好丢 160 个
角度样本。首帧同步，其余角度延迟抽样、测速、角度噪声和尖峰保持相同。
`--loss-block 0` 不放回地分散抽取，其他值在每段长度为 10 倍连续丢包步数的区间内
随机选一个起点。下表统计 `window6`，角度 RMS 只取完成的轨迹。

| 连续丢包 | 执行完成 | 实测达标 | 关节角度 RMS (µrad) |
| --- | ---: | ---: | ---: |
| 分散抽取 | 12/12 | 12/12 | 58.34 |
| 20 步，100 ms | 12/12 | 12/12 | 68.31 |
| 80 步，400 ms | 12/12 | 12/12 | 125.23 |
| 160 步，800 ms | 11/12 | 10/12 | 169.87 |

`absolute` 与 `window6` 在 800 ms 组出现相同的两种问题。1610 号完成 336 步后，
仿真接触反力越界。1595 号跑完全程，但滤波姿态峰值约 0.353 rad，超过 0.35 rad。
只检查是否跑完或测速误差，会漏掉后者。

### 按最新角度的采样时间调整接触裕量

```bash
uv run --extra urdf python scripts/compare_contact_tube.py --loss-block 160 --case 59
uv run --extra urdf python scripts/compare_contact_tube.py --outage screen --case 74 --html build/outage.html
uv run --extra urdf python scripts/compare_contact_tube.py --outage validation --all > outage.jsonl
uv run --extra urdf python scripts/summarize_contact_tube.py window6 ramp20 outage.jsonl
```

`--outage` 每条 8 s 轨迹固定丢失一段 800 ms 的角度样本。四种方案都用 6 步平滑。
接触裕量只收紧规划用的接触锥。仿真器始终使用原物理接触锥。

- `window6` 固定 4.5% 裕量，`fixed60` 固定 6%。
- `ramp20` 从 4.5% 开始。每步读入角度包后，计算当前步与最新可用角度采样步的差。
  前 10 步维持基准裕量，之后每步增加 0.075 个百分点，最多到 6%。
  新数据到达后每步最多回落 0.075 个百分点。迟到的旧包不会使最新时间戳倒退。
  回放的两条曲线显示各条已执行指令所用的角度样本时龄和接触裕量。
- `inner` 在 `ramp20` 上把规划姿态半径收紧至 0.346 rad，实测判据仍为 0.35 rad。

`screen` 复用上述 12 个场景。6% 裕量与 20 步渐变均在看到 1610 号故障后选取。
该场景下固定 5% 和 5.5% 裕量仍触发反力越界，8% 和 10% 出现约束冲突。
`fixed60` 与 `ramp20` 均完成 12 条，仍有 1595 号姿态超限。`inner` 仅 4 条完成。

独立的 `validation` 使用 1632–1727 号场景及新的外力、噪声、尖峰与丢包起点。
`window6`、`fixed60` 和 `ramp20` 的结果相同，均为 94/96 完成、90/96 达标。
1682、1727 号接触反力越界，1679、1684、1701、1713 号滤波姿态超限。
`inner` 有 47/96 达标，48 条约束冲突，另有 1 条接触反力越界。
所有方案的完成轨迹均未超测速预算。独立复核没有显示调整裕量提高达标率，
不应据此依赖长达 800 ms 的纯测速传播。控制器默认配置保持不变。

回放仅记录已执行指令。`age_reserve_ticks` 与 `peak_contact_reserve` 统计请求并尝试求解的步，
提前停止时可能包含最后一次未执行的请求。

### 耗时与适用范围

在共享的 Ryzen 9 9950X 上限制 BLAS 为单线程。19 个关节每次更新间隔在 4–6 ms
间均匀抽样，同一输入交替执行两个版本。每种模式预热 128 步后计 8,192 对更新，
共 24,576 对的关节位置、速度和限幅计数逐项一致。

| 到包方式 | 中间步构造全身状态的 P99 (µs) | 仅重算关节后验的 P99 (µs) |
| --- | ---: | ---: |
| 按序 | 31.36 | 26.94 |
| 乱序 | 180.41 | 89.94 |
| 每 11 步集中到达 | 266.70 | 123.01 |

另取长时复核的 12 个场景，各跑 8 s，按场景轮换方案顺序。对 `TorqueControlLoop.step`
计时，包括反馈估计、MPC、WBC、指令校验及仿真推进。每种方案 19,200 步。
以下数据来自 `--window`，每个方案均使用优化后的回填。规划调用减少并未带来稳定的整步加速。

| 方案 | 线程 CPU 均值 (ms) | CPU P99 (ms) | 实际经过时间 P99 (ms) | 实际超过 5 ms |
| --- | ---: | ---: | ---: | ---: |
| absolute | 1.283 | 2.207 | 2.211 | 0 |
| softDrift | 1.298 | 2.216 | 2.219 | 0 |
| window4 | 1.195 | 2.146 | 2.145 | 0 |
| window6 | 1.303 | 2.185 | 2.186 | 0 |

在同步组的另一次计时中，`softDrift` 有 1 步实际用时超过 5 ms。
这些数据受调度与负载影响，不能保证硬实时。仿真假定固定接触、基座与测速及时，
并提供上一步仿真加速度用于连续性回退。未验证基座漂移、接触切换或真机执行。
