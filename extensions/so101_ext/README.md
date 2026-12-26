# SO-101 π₀.₅ 离线后训练扩展

本包依赖本机原项目。没有打包权重、训练数据或上游代码。run.sh 中 READY 指向原 pi05_ready（pipeline.py、trainer.py、datasets、assets），OPENPI 指向带 .venv 的 OpenPI，CKPT 指向 round01/5000，OPENPI_DATA_HOME 指向模型缓存。可以用同名环境变量覆盖。请先设置这些变量并进入 extensions/so101_ext 运行。仓库未附带本地 pi05_ready 训练工程，缺少该工程时只能独立运行 recap.py、memory.py 和单元测试。

## 只读检查
```bash
bash run.sh test_ext.py
JAX_PLATFORMS=cpu bash run.sh verify.py
JAX_PLATFORMS=cpu bash run.sh posttrain.py --lag 15
# 仅在 GPU 环境尝试基线数值推理，不连接机械臂
bash run.sh verify.py --infer
```
verify.py 的数值入口仅验证原始基线。不要用它评估带历史或条件的策略。历史使用 15 个数据帧，清洗后不保证等于 0.5 秒。memory.History.push 在逐帧传入经 LiberoInputs 转换的样本时使用，遇到跳帧、换轨迹清空。训练集通过 adapter.Extended 直接按索引取过去帧。开启历史会改变空摄像头的语义，必须单独微调和评测。

## RECAP 数据约定
episodes.json 是按 LeRobot episode_index 排序的数组。每条轨迹形如
```json
{"intervention":[0,0,1],"features":[[0.1,0.2],[0.2,0.4],[0.3,0.5]],"success":1}
```
每帧一个标志，示范或人工纠正为 1。features 需自行提供当前帧可见的等长数值特征，如关节状态、目标孔位编码和冻结视觉特征。禁止放入未来动作、最终结果、剩余时间。success 表示终局是否成功。热身只要求 intervention。完整打标至少三条轨迹、两种结局且自主优势有变化。仅用训练集拟合与选阈值。小样本分数不可靠。

```bash
bash run.sh recap.py episodes.json --warmup > warmup.json
bash run.sh recap.py episodes.json --n 50 > labels.json
bash run.sh posttrain.py --repo local/so101_mixed --labels labels.json --lag 15
```
local/so101_mixed 是未来混合数据集的示例名，需先准备与原训练集同相机键、动作单位、任务和目录格式的 LeRobot 数据集。动作字段应为实际执行动作。标签以二维数组按 episode 和 frame 对齐，保持从零连续且不要重新排序。没有标签时省略 --labels，关闭记忆则省略 --lag。训练加入 30% 条件丢弃。验证有标签时固定 positive。热身阶段 none 保持原提示。回报仅末帧成功记 1，折扣 0.99，按轨迹留一拟合岭回归，阈值取自主样本 70 分位，平局可能超过 30%。每帧标签作用于从该帧起的整个动作块，尚未屏蔽块内接管边界。

## 正式训练入口（未在 GPU 验证）
在 posttrain.py 命令后显式添加 --train-to /新建输出路径 --steps 100 才会启动。仅支持单 GPU，从 CKPT/params 初始化，重置优化器和步数，沿用原学习率计划，100 步仅为冒烟测试。只在最终评估后保存一次，不能断点续训。原验证集和统计量固定。先分别评测记忆与条件，再组合。脚本不发送硬件指令。

## 参考及差异
- https://github.com/Destiny000621/RECAP 的 scripts/label_advantage_from_vlm.py 和 src/openpi/models/tokenizer.py 提供优势分位数、接管优先及条件丢弃思路。这里使用提示词追加和轻量岭回归，未训练 VLM critic。
- https://github.com/OpenDriveLab/NativeMEM 的 src/openpi/models/nativemem.py 提供历史视觉信息设计参考。本实现复用空图像槽，没有学习式记忆压缩或修改 Attention。
- https://github.com/Physical-Intelligence/openpi 提供模型和数据接口。训练桥接本机 pi05_ready 的 Stream、score、manager、record。

## 本机测试记录
7 项单测通过。验证集 8 个 episode 各抽第 15 帧与原数据管线比较，并检查首帧掩码及历史图像。71 个参数形状匹配，JAX 抽象输出 (1,50,32)。第 0 条第 15 帧的六轴 50 步真值往返转换通过 atol=0.002。训练 24780 帧、验证 3672 帧，分别读取一批，历史单独和历史加模拟 positive 标签两种 dry run 均通过。未运行 GPU 数值推理、训练、真机或真实自主数据上的收益评测。
