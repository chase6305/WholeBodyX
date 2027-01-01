# H1 关节限位余量、测速修正与三次 MPC 增益

后续实验见[分轴观测与八字轨迹](contact_response.md)。

[上一轮](contact_pairs.md)的 `shoulder337` 解决了 #3914 右肩侧摆越界，但在新种子长测中
质心误差 RMS 比 `prop30` 高 1.85%，#3947 的速度测量误差超过 0.018 rad/s。
本轮以 **shoulder337** 为基准。三种主要方案都使用 100 ms 的角度恢复等待、30 ms 的
外推阈值、左右髋侧摆 −0.5 的力矩变化耦合以及相同的速度误差预算。库的默认配置保持不变。

## 规划边界

H1 的右肩侧摆物理区间为 [−3.11, 0.34] rad，初始角为零。
仅靠缩小姿态半径来保留 3 mrad 余量，会同时压缩远离物理限位的一端。
新增可选的 `joint_limit_margin`，让 Robust、Priority、Tube WBC 在离散制动和姿态反馈前
对每个关节取下面两个区间的交集。

```
[模型下限 + 余量, 模型上限 − 余量] ∩ [初始角 − 姿态半径, 初始角 + 姿态半径]
```

未设置姿态半径时只使用第一个区间。余量可为标量或按执行器顺序排列的向量，
必须有限、非负，内缩后的区间应包含初始姿态。模型、仿真器和外部验收条件保持原值。

| 方案 | 右肩侧摆规划区间 rad | 速度偏差修正上限 rad/s | MPC 曲线 | 满增益距离 mm |
| --- | --- | ---: | --- | ---: |
| shoulder337 | [−0.337, 0.337] | 0.009 | 二次 | 2.60 |
| edge3 | [−0.347, 0.337] | 0.009 | 二次 | 2.60 |
| bias60 | [−0.347, 0.337] | 0.006 | 二次 | 2.60 |
| s340 / s380 / s420 | [−0.347, 0.337] | 0.006 | 三次平滑 | 3.40 / 3.80 / 4.20 |

左肩对应区间左右镜像。新方案只对双肩侧摆设置 3 mrad 物理限位余量。
余量存在于控制器的规划区间内，真实轨迹还受估计误差影响。脚本对每个已执行步的
真实关节位置计算其距两侧物理限位的最小距离，记录 `min_joint_clearance_rad`、
`closest_joint` 和 `peak_steps.clearance`。停止的轨迹只统计已接受的前缀，汇总最小
余量时排除整条未完成轨迹。回放的“关节限位余量”保留抽帧间的极小值。

## 反馈与测速

令 `u = min(1, max(|dx|, |dy|) / r)`，r 为满增益距离。二次曲线的增益比例为 u²，
新增的 `position_feedback_curve="smoothstep"` 使用 u²(3−2u)，在 0 和 1 处斜率为零。
例如 u 为 0.25 时，两者比例分别为 0.0625 和 0.15625。满增益仍为 2(1−√0.9)。
提前重规划时再按经过的时间换算，速度反馈和发散恢复逻辑保持不变。
本轮 s380 与 bias60 同时改变曲线及满增益距离，无法单独归因于曲线形状。

`bias_limit` 约束编码器滤波器估计的速度偏差。真实测速误差仍使用仿真状态独立计算。
在 #3947 上，保持 3 mrad 内缩，速度偏差修正上限从 9 降到 7.5、6、4.5 mrad/s 时，
实际测速误差峰值从 19.082 降到 17.630、16.205、14.780 mrad/s。单独把角度新息上限
从 0.6 降至 0.3 mrad 时，峰值仍为 19.082 mrad/s。

## 试验设计

H1 固定双足接触，200 Hz。每 8 秒连续丢失 160 个角度样本，每秒一个 3 mrad 单关节尖峰，
恢复采样所在秒将尖峰放在首个恢复样本上。速度连续、基座可信。短测每条 8 秒，
长测每条 96 秒。固定相位从每周期第 240 或 960 步开始断流。变相位每个周期随机安排。
同一输入的三种方案共用外力、传输时序、尖峰和传感器噪声。

| 组别 | --recovery | 编号偏移 | 输入 |
| --- | --- | ---: | --- |
| history | pair_holdout | 3840 | #3842、#3899、#3914，参数筛选 |
| sensor | pair_validation | 3936 | #3947，测速修正筛选 |
| short | limit_random | 4032 | 96 条随机相位短测 |
| paired | limit_check | 4128 | 12 条固定相位长测 |
| validation | limit_validation | 4224 | 12 条独立变相位长测 |

新种子长测使用组内序号 2、14、26、38、50、62、74、86、11、35、59、83。
外部达标要求完成全程，原始及滤波的质心各轴偏差不超过 4 mm，原始及滤波的关节偏差
不超过 0.35 rad，单步力矩变化不超过 0.5 N·m。兼顾测速一列还要求峰值测速误差
不超过 0.018 rad/s。百分比比较共同完成输入的 RMS 均值。峰值 Δτ 和 Δ²τ 每步
先取绝对变化最大的关节，全身 Δτ 则对关节和时间一起求 RMS。

| 输入 | 方案 | 外部达标 | 兼顾测速 | 共同完成 | 质心 RMS | 峰值 Δτ | 全身 Δτ | 峰值 Δ²τ | 质心改善条数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| history | bias60 | 3 → 3 | 3 → 3 | 3 | -1.28% | -0.46% | -0.65% | -0.31% | 3 |
| history | s380 | 3 → 3 | 3 → 3 | 3 | -1.57% | +1.27% | +1.39% | +2.22% | 3 |
| sensor | bias60 | 1 → 1 | 0 → 1 | 1 | -1.08% | -0.13% | -0.36% | +3.85% | 1 |
| sensor | s380 | 1 → 1 | 0 → 1 | 1 | -1.26% | -0.00% | -0.25% | +3.33% | 1 |
| short | bias60 | 96 → 96 | 96 → 96 | 96 | -1.25% | -0.65% | -0.96% | -2.02% | 96 |
| short | s380 | 96 → 96 | 96 → 96 | 96 | -1.51% | +1.09% | +1.25% | -0.88% | 96 |
| paired | bias60 | 12 → 12 | 12 → 12 | 12 | -1.19% | -0.55% | -0.96% | -1.85% | 12 |
| paired | s380 | 12 → 12 | 12 → 12 | 12 | -1.58% | +1.27% | +1.49% | -0.24% | 12 |
| validation | bias60 | 12 → 12 | 12 → 12 | 12 | -1.26% | -0.89% | -1.31% | -1.39% | 12 |
| validation | s380 | 12 → 12 | 12 → 12 | 12 | -1.55% | +1.66% | +2.00% | +1.23% | 12 |

## 如何选用

- 需要兼顾质心误差和力矩平滑时，优先评估 `bias60`。在 120 条新输入上，它的质心误差
  RMS 均低于 `shoulder337`。变相位长测的均值从 1.91613 降至 1.89199 mm，
  最小实测关节余量为 4.455 mrad，出现在 #4259 的左肩侧摆。
- `s380` 在三组新输入中进一步降低质心误差，但变相位长测的全身 Δτ RMS 增加 2.00%，
  峰值 Δ²τ RMS 增加 1.23%。两种配置的达标数相同。
- 选参时在 #3914 单独将物理限位内缩量改为 0.5 或 1 mrad，分别在完成 8421 或
  8435 步后触发驱动关节限位。3 mrad 方案完成 19200 步。即使设置 3 mrad，
  `bias60` 在此例的右肩最小实测余量也只有 1.6245 mrad。
- 这些数据仅覆盖给定噪声、时延和固定接触仿真。未验证实机、接触切换或硬实时性能。

## 复现

环境需包含项目的 Python 仿真依赖。批量数据采用原生投影扩展。
依次运行下面命令可生成 #3914 的独立回放以及变相位长测的配对汇总。

```bash
export PYTHONPATH="$PWD/python:$PWD/scripts:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p build
python scripts/compare_contact_tube.py --projection-solver native --recovery pair_holdout \
  --case 74 --cycles 12 --profile shoulder337 --profile bias60 --profile s380 \
  --html build/shoulder-3914.html
for i in 2 14 26 38 50 62 74 86 11 35 59 83; do
  python scripts/compare_contact_tube.py --projection-solver native --recovery limit_validation \
    --case "$i" --cycles 12 --profile shoulder337 --profile bias60 --profile s380
done > build/limit-validation.jsonl
python scripts/summarize_contact_tube.py shoulder337 bias60 build/limit-validation.jsonl
```

也可按名称设置关节余量。以下是独立接口示例，使用默认的 Python 投影。

```bash
python scripts/compare_contact_wbc.py --backend tube --steps 200 --reference mpc \
  --position-feedback-curve smoothstep --position-feedback-ramp 0.0038 \
  --joint-limit-margin left_shoulder_roll_joint 0.003 \
  --joint-limit-margin right_shoulder_roll_joint 0.003
```
