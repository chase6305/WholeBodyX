# 控制与规划性能

性能测量应覆盖实际使用的完整调用路径，并与数值验收分开报告。共享 Linux 主机上的
分位数和最大观测值不能代替最坏执行时间；当前实现不提供 5 ms 硬实时保证。

## 测量范围

- `KinematicWBC.step()` 包含问题构造、求解、速度边界校验和命令构造；任务线性化通常在计时外。
- MPC 的初始化、首次求解、重复更新、冷重试和诊断矩阵展开分别计量。
- `control_ms` 计控制器调用，`cycle_ms` 计包含读取、任务、门控和下发的完整执行周期。
- H1 动力学示例分别报告 MPC、WBC 和正向动力学开销；墙钟与线程 CPU 时间用于区分计算和等待。
- `fixed_matrix_bytes` 只计规划器固定 H/A 的数值和索引，不包括求解器分解、动态向量及进程 RSS。

比较版本时使用相同依赖、输入、预热次数和 BLAS 线程数，交替运行顺序；记录 CPU affinity、
源码哈希及实际加载的扩展。同时报告 P50、P95、最大观测值、失败和重试次数。
数值结果需独立检查物理约束，不能只比较耗时或求解器状态。

## 结构与取舍

固定 QP 模板保存经过校验的不可写 H/A，动态梯度和边界每次验证。变化的 Hessian
重新校验凸性；普通公开数组被修改后会重新检查，不依赖可逆的只读标志。
稠密上三角矩阵打包可复用非零索引，变化稀疏结构仍重新构建。

求解前的 QP 缓冲区已由构造器转换为 NumPy 数组或 SciPy 稀疏矩阵。复数存储检查
直接读取 `dtype.kind`，减少进入通用类型分派的开销；有限性与维度继续独立校验。

求解器对 bytes 支撑的 H/A 快照共享不可写数据，各自保留矩阵与数组元数据；
普通公开数组仍复制数值，以检测后续写入。缩放后的求解器矩阵独立保存，物理残差继续
使用原始坐标的约束矩阵。该优化减少 Python 快照存储，不代表 OSQP 分解或进程 RSS 同比下降。

[SciPy 稀疏校验](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csc_matrix.check_format.html)
可能重新分配索引存储。适配器在实际校验后重算矩阵存储凭据；转换后可写的缓冲区保存
独立快照，后续修改仍会触发重新校验。CSC/CSR 的格式本身也参与矩阵比较。

固定 CSC 通过浅复制矩阵封装并为 data/indices/indptr 建立独立数组视图，避免每个周期
重复运行 SciPy 的构造检查；校验凭据仍覆盖实际缓冲区和视图元数据。动态稠密 Hessian
只在非零结构保持不变时复用空 CSC 封装及不可写索引，每次重新提取数值，不保留旧数值。

C++ 速度边界在关节远离位置限位时，先用保守停止距离排除无需收紧的制动边界。
接近限位及速度差下溢时仍使用离散制动公式；停止距离以扩展精度计算，避免快捷判断溢出。

关节 MPC 的积分直接写入输出缓冲区，速度差分包含测量速度与首条命令之间的变化，
无需先拼接历史数组。C++ 计划验收使用列视图归约，避免逐预测步分配临时向量；
公开计划仍需检查积分一致性，计算溢出不能作为一致性证据。

同步参考管理器在一次复用更新中共用跟踪误差的采样结果；成功重规划后重新采样新轨迹。
C++ 返回速度边界、周期状态和求解结果时移动已拥有的缓冲区；门控与规划接收边界的
独立快照继续保留，避免诊断结果或调用方后续修改影响内部状态。
同步 C++ 参考管理器会验收规划器返回的完整轨迹，并接管该结果的缓冲区。复用时只插值
当前区间，开销随关节数增长。公开的 `JointPlan::sample()` 仍会验证完整轨迹。

Linux/GCC 12 的 x86_64 profile 仅为 OSQP 设置 `-falign-functions=64:16:16`，
并把该选项计入 Conan 包标识。该选项优先按 64 字节对齐，最多填充 15 字节，
否则回退到 16 字节对齐，语义见 [GCC 12 说明](https://gcc.gnu.org/onlinedocs/gcc-12.3.0/gcc/Optimize-Options.html)。
在本次构建中，QDLDL 代码字节保持不变，代码节对齐提高，消除了 C++ 重构引起的大 MPC
布局回退；其他平台和工具链仍需分别测量。

Python 与 native 消元 MPC 在默认求解中复用压缩固定模型。调用 `formulate()` 会按需展开
稠密诊断问题；使用自定义 Python 求解器也保留稠密接口。比较内存时应明确是否已创建诊断缓存。
Python 消元 MPC 用重叠预测区间的权重尾和构造时间 Hessian，省去初始化时的稠密矩阵乘法。
`sparse` / `native-sparse` 使用局部耦合的状态和控制变量；固定矩阵存储随关节数和预测长度
线性增长，但额外决策变量和收敛行为可能使小问题或切换负载更慢。
默认稀疏规划器会平移远离零点的窄关节区间，避免绝对位置抬高 OSQP 的相对收敛阈值。
返回的决策量、诊断问题及约束残差使用原关节坐标。平移结果须通过原 QP 的物理残差复核，
构造的轨迹仍独立验收位置、速度和速度差。
预测步长不超过 20 ms、范围至少 30 步且有紧速度差约束时，默认稀疏求解器内部为速度差增加
独立变量。公开问题及解列顺序保持为位置和速度。扩展问题的结果须通过原问题约束复核，
固定矩阵存储仍随关节数和预测长度线性增长。
扩展问题的热启动达到迭代上限或精度不足时，先对同一问题冷启动一次。必要时再用原稀疏问题重试。
相同条件下，默认消元规划器也可调用该稀疏模型。它提取速度决策并按消元 QP 复核原始约束，
诊断接口仍返回速度问题。首次使用后，固定矩阵统计计入稀疏模型。
Python 默认消元求解在未尝试稀疏模型且达到迭代上限时，也会用已保存的同一目标尝试一次稀疏求解。
结果按原消元约束复核，迭代次数计入两次求解。

Python 和 C++ 的 `JointMPC` 默认预计算单关节对目标偏差的无约束速度响应，缓存占
`8*N` 字节。各关节使用各自的实测位置和目标缩放该响应。只有候选值满足原 QP 各行精确
上下界且通过重建轨迹验收时，才返回零迭代的求解结果。位置约束按预测步累加位移，
速度和速度差逐步比较，候选约束检查随关节数和步数线性增长。约束截断候选值时交由 OSQP 求解。
Python 可用 `unconstrained_fast_path=False` 关闭此路径。注入求解器或覆盖问题构造仍使用各自接口。
Python 在直接求解后返回 OSQP 时，可复用同一工作区的原始和对偶迭代量。复用要求当前测量时间
仍处于上次 OSQP 求解的第一个预测区间，并且新梯度更接近该工作区的梯度。

`cache_task_hessian=True` 适用于稳定的大 Jacobian 和权重；默认关闭。缓存逐值核对输入，
只保留最近一批，不缓存目标速度。动态 Jacobian 可能因额外比较与复制增加开销。
任务缓存与 QP 模板共享已验证的 Hessian 字节存储，分别持有数组元数据；Jacobian 和权重
仍保存独立快照。共享只减少这部分矩阵副本，不代表整个控制进程的内存减半。

`ProcessMPCWorker` 把规划放到独立进程，控制线程只提交、取回和使用有效参考。
它改变控制周期中的等待分布，不减少规划问题本身的计算量；启动、IPC、参考接续和停机
都需要单独测量。队列有界与非阻塞锁不构成 Python 或操作系统调度的硬实时保证。
新请求会通知空闲的 relay 线程立即发送。提交端在原有 mailbox 锁内发出通知，
空闲检查进程状态的周期不再决定请求发送时间。

异步接续基准使用真实子进程，先等待回复进入完成槽，再从控制线程调用
`AsyncMPCReferenceManager.update()`，记录接收和采用合计耗时。以 `41d6b3a` 为基线，
单逻辑核、单线程 BLAS，每组交替运行五轮，每轮 240 次接续，取各轮分位数的中位数。

| 规划后端与规模 | 接续线程 CPU P50（µs） | P95（µs） | P99（µs） |
| --- | ---: | ---: | ---: |
| Python 消元，3 关节 × 20 步 | 58.90 → 26.84 | 62.11 → 28.02 | 67.67 → 29.89 |
| native 消元，6 × 30 | 60.75 → 26.50 | 64.97 → 27.90 | 68.00 → 30.65 |
| Python 稀疏，30 × 60 | 76.31 → 32.11 | 85.53 → 39.87 | 108.69 → 60.89 |
| native 稀疏，30 × 60 | 77.67 → 31.00 | 92.62 → 39.50 | 114.11 → 59.27 |
| native 稀疏，60 × 100 | 103.94 → 36.50 | 138.70 → 63.47 | 183.24 → 87.42 |
| native 稀疏，96 × 200 | 202.49 → 59.93 | 281.67 → 80.90 | 307.73 → 95.16 |

六组对照的轨迹、求解器决策和接续采样逐位一致，独立检查的物理违反量为零。
同一 native 稀疏 30 × 60 成功结果的管道载荷从 58,411 字节降至 43,850 字节。
连续的决策数组达到 256 KiB 时，子进程序列化只读视图，relay 验证后可复用 bytes 支撑的
数据。96 × 200 用例每份回复省去 307,200 字节的决策副本。单独对照此项改动，四轮各
160 份真实回复的 relay 接收与验收线程 CPU P99 中位数从 682.46 µs 降至 610.30 µs。
relay 发布完成结果后释放传输缓冲区及其局部引用。96 × 200 用例中，调用方取回并
丢弃回复后，基线的空闲 relay 仍持有 1,230,336 字节的计划和决策数组缓冲区，本次降至零。
完整计划验收的起点比较直接应用 `1e-6` 绝对容差，积分校验直接比较相邻预测节点，
速度差取绝对值时复用差分缓冲区。30 × 60 同输入完整复制与验收的线程 CPU 中位耗时
约从 30.89 µs 降至 21.99 µs。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONPATH=python:build/native .venv/bin/python scripts/benchmark_async_reference.py \
  --backend native-sparse --joints 60 --horizon 100 --samples 240 \
  --output /tmp/wbx-async-adoption.json
```

将 `PYTHONPATH` 的 Python 包目录指向基线工作区，可用同一入口测量基线。
报告记录实际加载的子进程源码、解的哈希、物理违反量和控制线程分位数。

`CoMPreviewMPC` 默认先尝试固定代价的无约束极小值。一次缓存 Cholesky 分解后，
每次只求解动态梯度对应的线性系统；候选值按原 QP 上下界逐值比较，不增加可行性松弛，
并对返回轨迹独立检查 Bernstein 区间约束与终端捕获点。候选不可行时继续使用 OSQP。
替换求解器、修改其求解方法或改变固定模型时，继续调用原求解接口。
可设置 `unconstrained_fast_path=False` 关闭此路径；活动约束频繁时需测量额外尝试的成本。
缓存分解占 `(2*N)^2*8` 字节，N=100 时约 313 KiB；这部分须与固定 H/A 分别报告。

## Python WBC 与双臂场景

当求解工作区的原始约束矩阵为单位阵时，直接在物理坐标中用解向量检查上下界。
变化的 Hessian 若仍填满整个上三角，只提取已有 CSC 位置的数值。有元素变为零时重新打包。
WBC 只在解超出精确速度区间时做边界修正。

对照基线 `41d6b3a`，在 Ryzen 9 9950X 上固定一个逻辑核，使用 Python 3.11.15、
NumPy 2.3.5、SciPy 1.17.1 和 OSQP 1.1.3。交替运行 6 轮，每组预热 150 步并采样
3,000 次完整的 `KinematicWBC.step()`。下表是各轮 P50 和 P95 的中位数，单位为微秒。
六组速度命令序列均逐位一致。

| 关节数 | Jacobian | P50 基线 → 改动后 | P95 基线 → 改动后 |
| --- | --- | ---: | ---: |
| 6 | 固定 | 53.28 → 46.43 | 55.86 → 48.77 |
| 6 | 变化 | 82.57 → 68.37 | 86.85 → 71.76 |
| 19 | 固定 | 60.34 → 52.97 | 63.05 → 55.29 |
| 19 | 变化 | 97.05 → 82.08 | 101.49 → 85.72 |
| 30 | 固定 | 68.78 → 60.92 | 71.71 → 63.54 |
| 30 | 变化 | 116.32 → 100.62 | 121.02 → 104.34 |

双臂运行器使用控制步骤已计算的末端目标。任务线性化和运行器诊断各自批量计算两只机械臂的姿态误差。
同机交替运行 6 轮，覆盖静态跟踪的两种控制模式、圆轨迹、双臂协作、在线换目标和扰动恢复。
使用各场景的默认步数，无 CSV 导出时总耗时中位数降低 28%–35%，导出时降低 26%–33%。
汇总与 CSV 的非计时字段在各轮完全一致。复现 WBC 对照可使用下方的
[`compare_python_wbc.py`](../scripts/compare_python_wbc.py)。

H1 运动学示例用一次 Pinocchio 关节正运动学查询多个末端位姿，批量线性化姿态误差，
并复用实测足位计算骨盆变换、抬脚高度、脚位误差与前后距离。对照 `22c3430`，用同一 H1 模型交替运行
5 轮完整的 400 步轨迹。抬臂、弯腰、拾取和踏步的两种控制模式，单步 P50 降低
约 20%–28%。单独计算浏览器所需的 21 个网格位姿时，P50 从 192 µs 降至 157 µs。
各模式的非计时轨迹和网格位姿均逐位一致。

## 小系数约束与精度

绝对约束残差不能直接作为决策变量误差的上界。一个活动约束的系数若只有 `8e-5`，
约 `3e-9` 的约束残差仍可能对应约 `3.5e-5` 的决策偏差。变量缩放和 OSQP 内部均衡
不会消除所有这类情况；单独收紧求解容差也可能先触发迭代上限。

对有此精度要求的问题，可选择 `OSQPSolver(normalize_constraints=True)`，按原始
A 每行最大绝对系数归一化 A 和两侧边界。全零行使用尺度 1；正行缩放保持可行集不变。
适配器保存原始 A，返回结果继续按原始 A/边界复核绝对物理残差，公开 QP 无需改写。
该选项与 `variable_scaling` 可同时使用，先归一化行，再变换变量坐标。
归一化后的矩阵和行除数只在 A 改变时更新；动态边界每次缩放，增加的开销需要按实际负载测量。

`scripts/soak_scaled_qp.py --solver-normalize-rows` 覆盖适配器内归一化，
`--normalize-rows` 保留调用方手动归一化对照，两者不能同时指定。
确定性 KKT 用例见 `tests/data/scaled_qp_small_row.json`。选项默认关闭，
适配器仍要求 `1e-6` 的绝对物理残差，不额外承诺问题无关的决策距离界限；
默认缩放长测的严格决策偏差断言保持不变。行归一化可能改变迭代次数及不可行性判据的
数值表现；大系数行也可能因原始物理残差超限被拒绝。按行相除发生有限值溢出或把非零值
下溢为零时，会在更新工作区前抛出 `ValueError`。近相关的活动约束仍可能在配置的迭代
预算内无法达到严格收敛状态，调用方需按已有失败处理路径拒绝这些结果。

## H1 固定接触耗时

将基线 `41d6b3a` 与工作集复用和直接正向动力学的实现 `d3d6087` 交替运行，每组各五轮。
使用同一 H1 模型、单逻辑核和单线程 BLAS，完整控制步包括 WBC、正向动力学、
积分及 MPC 场景中的规划。测试机使用 Ryzen 9 9950X、Python 3.11.15、NumPy 2.3.5、
SciPy 1.17.1、OSQP 1.1.3 和 Pinocchio 3.9.0。平均耗时和 P99 取各轮统计的中位数。

| 场景 | 每轮步数 | 平均耗时（ms） | P99（ms） | 五轮合计超过 5 ms |
| --- | ---: | ---: | ---: | ---: |
| WBC 站立 | 4,800 | 0.63 → 0.37 | 0.64 → 0.39 | 0 → 0 |
| WBC，4.7 cm 幅值，4 N 周期扰动 | 4,800 | 1.30 → 0.38 | 2.23 → 0.43 | 0 → 0 |
| MPC，3.5 cm 幅值 | 4,800 | 0.97 → 0.43 | 2.13 → 0.85 | 0 → 0 |
| MPC，5 cm 幅值，3 N 周期扰动 | 6,400 | 1.86 → 0.51 | 11.56 → 2.69 | 1,273 → 50 |

四组最大力矩差为 `1.69e-3 Nm`，配置分量最大差为 `1.23e-9`，
改进后最大 QP 违反量为 `5.51e-6`，所有轮次均完成。仅加入正向动力学的
满秩路径时，站立完整步平均耗时从约 0.43 ms 降到 0.37 ms。
带扰动的 MPC 组中，最大观测耗时由 21.25 ms 降至 15.96 ms。

继续复用 Pinocchio 质心计算已有的运动学，并省去演示每步的重复目标计算和无扰动时的旋转。
在站立、WBC 扰动和 MPC 扰动三组中，完整控制步的平均线程 CPU 耗时分别再降约 6.5%、6.5%
和 5.3%。每组交替运行五轮，每轮 4,800 步，配置及 WBC 决策轨迹逐位一致。

将一次工作集求解的尝试上限由五次增至八次后，5 cm 幅值的 MPC 分别在 3 N 和 5 N 下
对照 16,000 步。两组单步线程 CPU 的 P99 都由约 2.62 ms 降至 1.10 ms，
超过 5 ms 的步数分别由 18 降至 6、由 31 降至 5。
两组仍有超过 10 ms 的个别步。

在 `d3d6087` 工作区用同一模型和依赖复现表中的 MPC 扰动组：

```bash
git show 41d6b3a:python/wholebodyx/dynamics.py > /tmp/h1-baseline-dynamics.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv/bin/python scripts/benchmark_h1_dynamics.py --controller mpc --amplitude .05 \
  --push-force 3 --steps 6400 --repeats 5 --reference /tmp/h1-baseline-dynamics.py \
  --output /tmp/h1-dynamics-benchmark.json
```

`620d0f5` 在同机串行完成两组固定接触长测，各运行 3,600 秒仿真、720,000 步。
两组实际接触力约束违反量均为零，无求解器恢复或 MPC 连续性回退，源码校验通过。
两组的常驻内存在预热后分别约 120 和 119 MiB，最长 WBC 观测值分别为 18.20 和 2.25 ms。

| 长测条件 | 墙钟时间（s） | 最大 QP 违反量 | 最大足底漂移（µm） |
| --- | ---: | ---: | ---: |
| MPC，5 cm 幅值，5 N 周期扰动 | 356.6 | `8.49e-6` | 0.925 |
| WBC，4.7 cm 幅值，4 N 周期扰动 | 260.9 | `3.04e-12` | 1.195 |

纯 WBC 的 5 cm、5 N 用例在第 401 步触发实际接触力约束，新旧版本都保留当前状态。
将外力降为 3 N 后，两者可从该状态重试并继续运行。长测可用
`scripts/soak_h1_dynamics.py --seconds 3600 --cpu-timing` 和表中参数复现。

## 复现入口

输出默认写入 `/tmp`；长期记录、截图和阶段报告保存在仓库外或忽略的 `dist/` 中。
固定 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`，native 测量另设置 `PYTHONPATH=build/native`。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=build/native \
  .venv/bin/python scripts/benchmark_mpc.py --backend all --cases 6x15 30x60 \
  --rounds 4 --iterations 100 --output /tmp/wbx-mpc.json

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
  scripts/compare_python_wbc.py --baseline-python /path/to/baseline/python \
  --rounds 4 --iterations 6000 --output /tmp/wbx-wbc-comparison.json

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
  scripts/compare_python_mpc.py --baseline-python /path/to/baseline/python \
  --output /tmp/wbx-mpc-comparison.json

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
  scripts/compare_scaled_qp.py --baseline-python /path/to/baseline/python \
  --output /tmp/wbx-scaled-comparison.json

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=build/native \
  .venv/bin/python scripts/soak_h1_dynamics.py --controller mpc --seconds 120 \
  --cpu-timing --output /tmp/wbx-h1-timing.json
```

`benchmark_process_mpc.py` 比较同步规划周期与进程父周期；`benchmark_wbc_hessian_cache.py`
对照固定和变化任务的可选缓存。具体参数以各入口 `--help` 为准。
`process_round_trip` 计从提交到父进程取回结果的时间。该值包含 `--interval` 指定的轮询等待，
`child_solve` 单独报告子进程的求解时间。
`benchmark_qp_row_normalization.py` 串行比较调用方每次归一化、调用方缓存固定 A、
以及适配器内归一化的完整 QP 构造/求解路径；报告墙钟与线程 CPU 分位数及独立数值验收。
调用方缓存模式只在固定 A 的负载中预处理矩阵，变化 A 仍在计时内重新归一化。
`compare_com_preview.py --baseline-python /path/to/baseline/python` 比较质心预览的
无活动约束、活动约束与交替负载，单独报告初始化、首次规划、墙钟/线程 CPU 分位数、
直接求解命中和拒绝次数；数值复核在计时外进行。`--disable-fast-path` 可对照关闭快捷路径，
`factor_bytes` 计分解缓存，`fixed_qp_bytes` 只计固定 H/A。仅比较成功率一致的负载耗时。
`benchmark_native_validation.py --acceleration 4` 测量启用速度差与制动边界的完整 native WBC；
加 `--near-limits` 覆盖靠近位置限位的负载。默认不设置加速度限制，适合检查普通路径是否回退。
通过 `PYTHONPATH` 选择基线或候选扩展，使用 `--trace` 保存输出并独立比较数值。
版本对照中，`compare_python_mpc.py --backend sparse` 与
`compare_native_mpc.py --backend native-sparse` 分别选择稀疏实现；默认仍为消元 MPC。
两者在计时外独立复核导出计划的位置、速度和速度差约束。
两个对照入口都可用 `--workload near` 测量接近目标的周期，或用 `--workload alternating`
交替测量接近目标和目标跳变。报告中的 `zero_iteration_solves` 记录直接求解次数。
耐久与故障恢复的验收方法见 [验证说明](validation.md)，运行边界见 [执行接口](execution.md)。
