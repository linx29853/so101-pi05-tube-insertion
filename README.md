# SO-ARM101 × π₀.₅ · Tube insertion into a specified slot

[简体中文](README_CN.md) · [Dataset inspector](scripts/inspect_dataset.py)

With the tube in the same starting position, can the arm insert it into any of the four slots by following a different instruction for each one?

**Status:** The first round of demonstrations covers all four slots. Data cleaning and review of both camera views are underway. Retained counts per slot and autonomous results are pending.

![SO-ARM101, orange rack and capped tubes](assets/setup.jpg)

*Equipment overview. Each demonstration starts with one horizontal tube and an empty rack.*

## Collection protocol

> Pick up the test tube and insert it into the front left slot of the rack.

The operator grasps the tube, turns it upright and guides its tip into the requested slot before releasing it. The rack and mat stay fixed. Each target uses the same five starting regions with three variations in position and orientation per region. All four slots start empty so a single vacancy cannot reveal the target.

| Workspace camera | Left | Right |
| --- | --- | --- |
| Upper row | back left | back right |
| Lower row | **front left** | front right |

## First batch · front-left slot only

LeLab recorded **8,970 frames** at 30 Hz in LeRobot v3.0 format. The 15 episodes span 299 seconds, averaging 19.93 seconds each (16.50–28.57 s).

| Stream | Format |
| --- | --- |
| Workspace and wrist RGB | 640 × 480 and 480 × 640 (width × height) |
| State and action | Six measured and six commanded positions, including the gripper |

## Inspect a local recording

Run the following commands from the repository root with Python 3.11. Point the script to the dataset directory containing `data/` and `meta/`.

```bash
python -m pip install -r requirements.txt
python scripts/inspect_dataset.py /path/to/dataset
```

The script reads metadata and the first Parquet shard, then checks episode 0. It flags runs of at least 30 consecutive intervals where every state and command channel changes by less than 0.2 per step in recorded units. It flagged 9.67 s at the start and 2.60 s at the end. These intervals need video review. The script preserves all frames.

## Clean dual-camera demonstrations

For this project's 30 Hz LeRobot v3.0 recordings with six state and action channels, use the inspection dependencies for planning and a LeLab environment with LeRobot 0.7.0, PyAV and H.264 encoding for export. In that environment, set `RAW` to your dataset path and run the following commands.

```bash
RAW=/path/to/dataset
mkdir -p outputs
python scripts/clean_dataset.py "$RAW" outputs/review.json
# Review both views and edit the manifest before exporting.
python scripts/clean_dataset.py "$RAW" outputs/review.json --export outputs/clean
```

- The manifest covers all shards. Each `idle` interval `[a, b)` spans the transitions from frame a through frame b. The script proposes trimming only leading and trailing pauses, leaving a margin of 15 intervals at each end. It retains internal pauses and fully static episodes for review. Slow movements can also fall below the threshold.
- For each episode, `[start, stop)` specifies the frames to keep, counting from zero and excluding `stop`. Check the grasp, alignment, release and final tube position before adjusting the boundaries. Change each `decision` from `review` to `keep` or `exclude` and record the reason in `note`. You can exclude failed demonstrations without deleting the source data.
- Add `--preview` to include pending entries in a trial export. Final export requires a decision for every episode. Use a new output directory each time. The exporter re-encodes both views using lossy H.264, rebuilds indexes and statistics, then reads the output back to verify timestamps, decoded frame counts, tasks, states and actions. The exported `review.json` maps original episode IDs to new IDs.

## Planned experiments

After review, split the data by episode and report retained counts and exclusion reasons per slot. Fine-tune one π₀.₅ policy for all four targets with JAX and LoRA in [OpenPI](https://github.com/Physical-Intelligence/openpi). Establish a synchronous baseline on the arm and score grasp success, slot selection and successful insertion into the requested slot separately.

### 1. When do language instructions influence a VLA’s actions?

Replay observations from approach, grasp, transport and alignment. Hold the checkpoint, both images, joint state and sampling noise fixed. Change only the slot words and compare predicted action chunks across the four prompts. Omit the slot in a control prompt to check for a preferred target.

On the arm, reset the tube to matched starting poses and randomize prompt order. Tabulate requested slot against the first slot the tube aligns with, including a separate column for no alignment. Record the final outcome to distinguish missed grasps, wrong targets and failed insertions after correct alignment.

### 2. Can RTC reduce pauses between chunks?

Compare synchronous inference, naive asynchronous inference and [Real-Time Chunking](https://huggingface.co/docs/lerobot/rtc) with the same checkpoint, control rate and execution horizon. Measure time with an empty action queue, joint command jumps at chunk boundaries, completion time and target-slot insertion success. Inspect final alignment separately.

### 3. Can RECAP learn from failures and corrections?

Keep successful and failed rollouts, marking human interventions and the first visible error. Following [RECAP from π*₀.₆](https://arxiv.org/abs/2511.14759), train a value model and use multi-step advantages to label action chunks. Compare training on successful demonstrations alone, conditioning on episode outcomes and conditioning on local advantages.

For trials where the tube lifts cleanly but insertion fails later, check whether predicted values flag grasp height or angle errors during the grasp.

### 4. A focused π₁ reproduction

Following [Section 3.4 of π₁](https://www.pi.website/download/pi1.pdf), first check whether state and action value estimates (V and Q) distinguish grasp outcomes on held-out episodes. If reliable, compare binary RECAP conditioning with continuous quantile conditioning on slot selection, insertion success and completion time. This experiment focuses solely on advantage conditioning.
