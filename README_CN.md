# SO-ARM101 × π₀.₅ · 指定孔位试管插入

[English](README.md)

桌上横放一根试管，架上四个孔全空。只改指令中的孔位词，SO-ARM101 能否抓起试管、翻转并插入指定孔？

第一轮曾成功插入指定孔，也出现过抓歪、管尖偏离和提前松爪。第二轮更换夹爪后补采了 40 条示范，与第一轮 56 条示范联合微调同一个四孔策略。

| 训练集 | 验证集 | 最低验证损失 | 训练设备 |
| --- | --- | --- | --- |
| 84 条 · 60,958 帧 | 12 条 · 7,605 帧 | 0.007017 | L40S 48 GB |

[训练结果](experiments/round02/results.json) · [轨迹划分](experiments/round02/split.csv) · [复现步骤](experiments/round02/README.md)

![SO-ARM101、橙色试管架与蓝盖离心管](assets/setup.jpg)

*照片展示实验设备。正式采集时桌面只保留一根横放的试管，试管架四孔全空。*

<!-- 留给已核实的真机试次视频。请标注目标孔、K 和结果。 -->

## 从两路画面到机械臂动作

LeRobot 和 OpenPI 各用一个 Python 环境。控制进程负责读写设备，推理进程常驻 GPU，二者通过进程间通信（IPC）交换观测和动作。

```mermaid
flowchart TD
  W["Workspace RGB · 640 × 480"] --> C["LeRobot · Python 3.12"]
  R["Wrist RGB · 480 × 640"] --> C
  S["SO-ARM101"] -->|6D state| C
  C -->|IPC| P["OpenPI · JAX · Python 3.11"]
  L["Slot instruction"] --> P
  P -->|"50 × 6 targets"| K["Execute first K steps"]
  K --> S
```

一次推理预测 50 步，每步包含 5 个关节目标角度和 1 个夹爪开度。同步控制器只执行前 K 步，随后读取新观测，再等待下一次预测。

### 为什么动作会一段一段地停？

按 30 Hz 的目标频率，K = 15 对应 0.50 秒动作。若下一次推理用时 0.40 秒，这轮约需 0.90 秒，平均每秒发出约 16.7 个目标。这个估算忽略了采集和通信开销。增大 K 可以减少等待次数，也会让机械臂更晚看到新的抓取偏差。

| 本地测量 | 结果 |
| --- | --- |
| 首次离线推理，含编译 | 19.97 s |
| 同进程第 2、3 次离线推理 | 381 ms · 417 ms |
| 真机观测预览，18 轮，未写电机 | `age` 354–426 ms |

首次加载时，JAX 恢复参数遇到显存不足。本机改用以下配置后完成加载和推理。表中的预览观测年龄与单次模型耗时口径不同，均不代表机械臂实际控制频率。

```bash
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

## 真机观察与下一轮对照

| 观察 | 下一步如何验证 |
| --- | --- |
| 抓起时试管倾斜，搬运后管尖偏离孔口 | 固定权重和试管初始位置，对比刚性爪与柔性爪，分别记录抓取高度和倾角 |
| 移近试管架后，机械臂伸到了架后 | 用训练画面叠加复位，再按已知距离移动架子，记录管尖偏差 |
| 有时在孔口上方提前松爪 | 区分管尖入孔后释放与悬空释放，补录完整插入示范 |
| 动作块切换时停顿 | 固定 K 和指令，比较同步执行与 RTC 的块间等待和插入结果 |

这些是观察和待验证的假设。下一轮把抓取、首次对准的孔位、松爪时管尖是否已入孔、最终落位分开记分，避免把“掉进孔里”与受控插入混在一起。

## 微调与验证

两轮均从 OpenPI 的 π₀.₅ 基座开始。冻结视觉编码器，语言主干和动作专家分别采用 rank 16 和 32 的 LoRA。每次更新采样 4 个观测起点，每个起点监督未来 50 步动作。

| 指标 | [Round 01](experiments/round01/results.json) | [Round 02](experiments/round02/results.json) |
| --- | ---: | ---: |
| 训练 / 验证轨迹 | 48 / 8 | 84 / 12 |
| 预热步数 | 250 | 1,000 |
| 计划步数 | 5,000 | 20,000 |
| 最后记录步数 | 5,000 | 17,650 |
| 最佳验证步数 | 5,000 | **14,000** |
| 最低验证损失 | 0.008149 | **0.007017** |

![第二轮验证损失](reports/round_02/validation_loss.svg)

### 各孔位验证损失

每个孔位保留两条旧夹爪示范和一条新夹爪示范。每条取 16 个窗口，先按夹爪和孔位分组，再对 8 组等权平均。新夹爪组以左后孔的损失最高，旧夹爪组以左前孔最高。

![分组验证结果](reports/round_02/gripper_comparison.svg)

[训练损失、梯度范数和学习率](reports/round_02/training_metrics.svg) · [清洗与数据划分](reports/round_02/data_cleaning.md)

## 离线复现

[第二轮实验目录](experiments/round02/README.md)包含训练、验证与绘图脚本。仅复现图表需要 Python 和仓库内的记录。重新训练还需要原始数据、第一轮划分数据和模型权重。

## 采集方式

操作者抓起试管，翻转至竖直，将管尖探入指定孔后松开夹爪。试管架和黑垫位置固定。每个目标孔采用相同的五个抓取区域，每个区域改变试管位置和朝向，采集三次。四孔全部留空，避免唯一的空孔泄露目标位置。

| 任务坐标 | 左侧 | 右侧 |
| --- | --- | --- |
| 上排 | 左后 | 右后 |
| 下排 | **左前** | 右前 |

四条指令只改变目标孔位词。孔位沿用采集时的任务坐标，画面方向请参考下方分组拼图。

| 目标孔位 | Language instruction |
| --- | --- |
| 左前 | Pick up the test tube and insert it into the **front left** slot of the rack. |
| 右前 | Pick up the test tube and insert it into the **front right** slot of the rack. |
| 左后 | Pick up the test tube and insert it into the **back left** slot of the rack. |
| 右后 | Pick up the test tube and insert it into the **back right** slot of the rack. |

## 第一轮数据采集与清洗

使用 LeLab 进行双机械臂遥操作采集，以 30 Hz 录制，数据格式为 LeRobot v3.0。

| 数据 | 记录格式 |
| --- | --- |
| 全局与手眼 RGB | 640 × 480 和 480 × 640（宽 × 高） |
| 状态与动作 | 六维实测位置和六维目标位置，均包含夹爪 |

### 数据统计

| 目标孔位 | 原始示范 | 有效示范 | 原始帧数 | 清洗后帧数 |
| --- | ---: | ---: | ---: | ---: |
| 左前 | 15 | 15 | 8,970 | 7,854 |
| 右前 | 15 | 14 | 11,539 | 7,410 |
| 左后 | 16 | 14 | 11,219 | 6,433 |
| 右后 | 15 | 13 | 13,099 | 6,755 |
| **Total** | **61** | **56** | **44,827** | **28,452** |

清洗后共 948.4 秒，平均每条 16.94 秒。总帧数减少 36.53%。

![Frames per episode](assets/round_01/frame_distribution.png)

### 静止帧检测

录制首尾常有准备和等待时间。分别计算相邻帧六维关节状态和动作指令的最大绝对变化量。

$$
\Delta s_t=\max_i |s_{t+1}^{(i)}-s_t^{(i)}|,\qquad
\Delta a_t=\max_i |a_{t+1}^{(i)}-a_t^{(i)}|
$$

两者同时小于 0.2（原始记录单位）且持续至少 1 秒时，标记为静止候选区间。仅裁剪首尾冗余等待，通常保留 0.5 秒余量。保留抓取、对孔和释放过程中的停顿，遇到关节抖动时结合录像调整边界。

![Front left, episode 0](assets/round_01/cleaning_comparison.png)

### 示范筛选

| 原始数据组 | Episode ID | 排除原因 |
| --- | ---: | --- |
| back left | 1 | 全程静止 |
| back left | 14 | 抓取成功，插入失败 |
| back right | 5 | 试管掉落至试管架外 |
| back right | 7 | 录制开始时已夹持试管，缺少抓取过程 |
| front right | 10 | 试管留在桌面 |

管尖进入目标孔后，松爪靠重力完成落位的示范也计入有效数据。原始轨迹全部保留，排除的 5 条不参与第一轮微调。

### 清洗结果

![Final frames grouped by target slot](assets/round_01/endpoints.jpg)

四组数据合并为一个多任务数据集，保留原始英文指令，重建索引、时间戳和统计信息。图中数字为新编号。

- [x] 双相机视频帧数与时间戳校验
- [x] 关节状态与动作指令逐帧比对
- [x] 原始轨迹与新编号映射
- [x] 四种指令的 LeRobot 加载测试

[清洗报告](reports/round_01/data_cleaning.md) · [逐条记录](reports/round_01/review.csv) · [统计数据](reports/round_01/statistics.json)

### 初步观察

遥操作中，成功抓起试管后仍可能插入失败。试管在夹爪中的高度和角度可能影响后续对孔。虽然失败在插入阶段才显现，关键动作可能发生在抓取阶段。后续将结合价值估计与失败轨迹分析检验这一假设。

## 检查本地数据

使用 Python 3.11，在仓库根目录运行以下命令，参数指向包含 data 和 meta 的数据集目录。

```bash
python -m pip install -r requirements.txt
python scripts/inspect_dataset.py /path/to/dataset
```

脚本读取元数据和第一个 Parquet 分片，检查第 0 条示范。若所有状态和指令通道的相邻帧变化量都小于 0.2（原始记录单位），且持续至少 30 个间隔，就标记为静止候选区间。首条示范开头有 9.67 秒、末尾有 2.60 秒满足条件。是否裁剪需结合视频复核，脚本保留全部原始帧。

## 清洗双相机示范

适用于本项目 30 Hz、六维状态和指令的 LeRobot v3.0 数据。生成清单沿用上面的依赖，导出使用带 PyAV 和 H.264 编码器的 LeLab 环境（LeRobot 0.7.0）。在该环境运行以下命令，替换 RAW 路径。

```bash
RAW=/path/to/dataset
mkdir -p outputs
python scripts/clean_dataset.py "$RAW" outputs/review.json
# 对照两路视频逐条编辑清单，再执行导出
python scripts/clean_dataset.py "$RAW" outputs/review.json --export outputs/clean
```

- 清单覆盖全部分片。idle 记录静止的帧间隔 [a,b)，对应原始帧 a 到 b。只有首尾静止段建议裁剪，各留 15 个间隔。中途停顿和整条静止均保留供复核。慢速移动也可能触发阈值。
- start 和 stop 是每条示范内从零开始的保留帧范围 [start,stop)。检查抓取、对孔、释放和最终落位，按需修改边界。将每条 decision 从 review 改为 keep 或 exclude，在 note 中记录原因。失败示范可排除，原始数据保留。
- 试导出可追加 `--preview`，包含待复核条目。正式导出要求全部决定完成。每次指定新目录，程序重新编码双路视频（有损 H.264），重建索引和统计量，回读检查时间戳、视频帧数、任务、状态和指令。输出 review.json 记录原始编号和新编号的对应关系。

### 复现第一轮清洗

[四组清洗脚本](scripts/clean_four.py) 仅适用于本轮已复核的原始数据。指定四个录制目录的父目录和一个不存在的输出目录。脚本校验数据和元数据指纹。原始录像与 Parquet 文件未上传。

    mkdir -p outputs
    python scripts/clean_four.py outputs/round_01 --base /path/to/recordings

## 第二阶段 · 经验学习与视觉记忆

[实验扩展](https://github.com/linx29853/so101-pi05-tube-insertion/tree/main/extensions/so101_ext/) 提供人工接管标注、多步优势估计和岭回归价值模型。优势提示和历史图像可独立开启。历史工作区图像复用空闲的第三摄像头输入。学习式记忆压缩和视觉语言价值模型仍在计划中。

7 项单测通过，抽查覆盖 8 条验证轨迹。数据试跑使用真实观测和模拟条件标签。尚未验证 GPU 后训练、自主执行与 RTC。集成运行依赖扩展说明中列出的本地训练包。

```mermaid
flowchart TD
 A[Baseline] --> B[Robot trials]
 B --> C[Autonomous experience]
 B --> D[Human corrections]
 C --> E[Value estimation]
 E --> F[Advantage labels]
 D --> F
 F --> G[LoRA post-training]
 H[Historical workspace image] --> G
 G --> I[Policy evaluation]
```

### 参考与致谢

[RECAP](https://github.com/Destiny000621/RECAP) · [NativeMEM](https://github.com/OpenDriveLab/NativeMEM) · [OpenPI](https://github.com/Physical-Intelligence/openpi) · [π*₀.₆](https://arxiv.org/abs/2511.14759) · [π₁](https://www.pi.website/download/pi1.pdf)

## 后续实验计划

先用同步推理建立真机基线，分别记录抓取成功率、目标孔选择准确率和指定孔插入成功率。

### 1. VLA 中的语言指令何时影响动作？

固定模型权重、双相机观测、关节状态和采样噪声，只替换指令中的孔位词。在接近、抓取、搬运和对准阶段分别回放观测，比较四条指令下预测动作序列的差异。加入省略孔位的指令，检查策略是否偏向某个固定孔。

真机评测时，尽量复原相同的试管初始位置和朝向，随机打乱四条指令的执行顺序。以指令孔位为行、首次对准的孔位为列，单列未对准的试次。另记最终是否插入，区分选错孔、抓空和选对孔后插入失败。

### 2. RTC 能否减少动作块切换时的停顿？

固定权重、控制频率和每次执行的步数，对比同步推理、普通异步推理和 [Real-Time Chunking](https://huggingface.co/docs/lerobot/rtc)。记录动作队列耗尽时长、块边界关节指令跳变量、任务耗时和指定孔插入成功率，重点检查精细对准阶段。

### 3. RECAP 能否利用失败与纠正轨迹？

保留自主执行的成功与失败轨迹，记录人工接管区间和首次可见失误。参考 [π*₀.₆ 的 RECAP](https://arxiv.org/abs/2511.14759)，训练价值模型，估计多步优势并生成动作片段的正负标签。比较仅用成功示范、按整条轨迹成败标注和按局部优势标注三种训练方式。

重点复盘抓取后能顺利抬升、到插架时才失败的轨迹，检查价值估计能否在抓取阶段识别高度或角度偏差。

### 4. π₁ 的局部复现实验

参考 [π₁ 论文第 3.4 节](https://www.pi.website/download/pi1.pdf)，先验证状态价值 V 和动作价值 Q 能否在留出的轨迹上区分不同抓取动作的后续表现。若估计可靠，再比较 RECAP 二值条件与连续分位数条件对选孔、插入成功率和任务耗时的影响。范围限于优势条件化。


## 后续里程碑

- [ ] 在固定场景下评测第二轮 14,000 步模型，分孔位统计成功率
- [ ] 对比同步推理与 RTC，测量块间等待和任务表现
- [ ] 接入 ROS 2，分别验证 Isaac Sim 仿真与 Jetson 端侧推理
