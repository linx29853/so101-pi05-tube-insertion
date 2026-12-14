# SO-ARM101 × π₀.₅ · Tube insertion

[简体中文](README_CN.md) · [Dataset inspector](scripts/inspect_dataset.py)

Can the arm place the same tube into four different slots when only the instruction changes? The first batch contains **15 teleoperated demonstrations** for the front-left slot. Autonomous performance has yet to be measured.

![SO-ARM101, orange rack and capped tubes](assets/setup.jpg)

*Equipment overview. Each demonstration starts with one horizontal tube and an empty rack.*

## Collection protocol

> Pick up the test tube and insert it into the front left slot of the rack.

The operator grasps the tube, turns it upright and guides its tip into the requested slot before releasing it. The rack and mat stay fixed. Each target uses the same five starting regions with three variations in position and orientation per region. All four slots start empty so a single vacancy cannot reveal the target.

| Workspace camera | Left | Right |
| --- | --- | --- |
| Upper row | back left | back right |
| Lower row | **front left** | front right |

## First batch

LeLab recorded **8,970 frames** at 30 Hz in LeRobot v3.0 format. The 15 episodes span 299 seconds, averaging 19.93 seconds each (16.50–28.57 s).

| Stream | Format |
| --- | --- |
| Workspace and wrist RGB | 640 × 480 and 480 × 640 (width × height) |
| State and action | Six measured and six commanded positions, including the gripper |

## Inspect a local recording

Run with Python 3.11 and a local dataset in the same layout.

```bash
python -m pip install -r requirements.txt
python scripts/inspect_dataset.py /path/to/dataset
```

The script reads metadata and the first Parquet shard, then checks episode 0. It flags runs of at least 30 consecutive intervals where every state and command channel changes by less than 0.2 per step in recorded units. It flagged 9.67 s at the start and 2.60 s at the end. These intervals need video review. The script preserves all frames.

Next, complete the four-slot collection and fine-tune π₀.₅ with JAX LoRA in [OpenPI](https://github.com/Physical-Intelligence/openpi) for evaluation on the arm.
