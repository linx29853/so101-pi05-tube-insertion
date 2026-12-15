# SO-ARM101 × π₀.₅ · 指定孔位试管插入

[English](README.md) · [数据检查脚本](scripts/inspect_dataset.py)

同一根试管放在相同位置，只改变语言指令，机械臂能否把它插入四个不同的孔？目前已完成左前孔的 **15 条遥操作示范**，尚未评测模型自主执行效果。

![SO-ARM101、橙色试管架与蓝盖离心管](assets/setup.jpg)

*照片展示实验设备。正式采集时桌面只保留一根横放的试管，试管架四孔全空。*

## 采集方式

> Pick up the test tube and insert it into the front left slot of the rack.

操作者抓起试管，翻转至竖直，将管尖探入指定孔后松开夹爪。试管架和黑垫位置固定。每个目标孔采用相同的五个抓取区域，每个区域改变试管位置和朝向，采集三次。四孔全部留空，避免唯一的空孔泄露目标位置。

| 全局相机画面 | 左侧 | 右侧 |
| --- | --- | --- |
| 上排 | 左后 | 右后 |
| 下排 | **左前** | 右前 |

## 首批数据

LeLab 以 30 Hz 录制，数据格式为 LeRobot v3.0。15 条示范共 **8,970 帧**，合计 299 秒。平均每条 19.93 秒，最短 16.50 秒，最长 28.57 秒。

| 数据 | 记录格式 |
| --- | --- |
| 全局与手眼 RGB | 640 × 480 和 480 × 640（宽 × 高） |
| 状态与动作 | 六维实测位置和六维目标位置，均包含夹爪 |

## 检查本地数据

使用 Python 3.11，在仓库根目录运行以下命令，参数指向包含 data 和 meta 的数据集目录。

```bash
python -m pip install -r requirements.txt
python scripts/inspect_dataset.py /path/to/dataset
```

脚本读取元数据和第一个 Parquet 分片，检查第 0 条示范。若所有状态和指令通道的相邻帧变化量都小于 0.2（原始记录单位），且持续至少 30 个间隔，就标记为静止候选区间。首条示范开头有 9.67 秒、末尾有 2.60 秒满足条件。是否裁剪需结合视频复核，脚本保留全部原始帧。

下一步是完成四孔采集，使用 [OpenPI](https://github.com/Physical-Intelligence/openpi) 进行 π₀.₅ JAX LoRA 微调和真机评测。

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
