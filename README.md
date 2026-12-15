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

## ACT-style CLI

Run from the repository root using the LeLab interpreter with LeRobot 0.7.0 and PyAV. Edit [the JSON config](configs/pi05_so101.json) to select the raw dataset and a separate output directory per batch. Relative paths use the working directory.

```bash
export PYTHON="$HOME/soarm101/lelab-tools/lelab/bin/python"
make help
make check
make test
make run
make status
# Example only, after reviewing both camera views
make review ARGS="--episode 0 --decision keep --start 275 --stop 794"
make run
```

Run creates or resumes review.json and exits successfully while any decisions are pending. Use keep, exclude or review to reset a decision. Optional bounds and notes retain their previous values when omitted. Use one reviewer at a time. Once reviewed, run exports clean/ or verifies an existing export. Use a fresh output directory for revised exports. The source fingerprint covers data and meta only.

Individual commands include `make plan`, `make preview`, `make verify ARGS="--preview"`, `make export` and `make verify`. Override CONFIG or PYTHON as in the ACT project. With pip available, `make setup` installs the base dependencies and the `soarm101-pi05` command. Export still requires the recording environment. The equivalent module command is `PYTHONPATH=src "$PYTHON" -m soarm101_pi05.cli run --config configs/pi05_so101.json`. This CLI handles offline data only.

## Clean dual-camera demonstrations

For this project's 30 Hz LeRobot v3.0 recordings with six state and action channels, use the inspection dependencies for planning and a LeLab environment with LeRobot 0.7.0, PyAV and H.264 encoding for export.

```bash
RAW=/path/to/dataset
mkdir -p outputs
python scripts/clean_dataset.py "$RAW" outputs/review.json
# Review both views and edit the manifest before exporting.
python scripts/clean_dataset.py "$RAW" outputs/review.json --export outputs/clean
```

The manifest covers all shards. Each idle range [a,b) describes transitions connecting frames a through b. Only leading and trailing pauses are trimmed, with a 15-interval margin. Internal pauses and fully static episodes remain intact. Check for slow motion and adjust the retained episode-local frame range [start,stop) as needed.

Change each decision from review to keep or exclude and record reasons in note. Add `--preview` to include pending entries in a trial export. Always choose a fresh destination. The exporter preserves the source, re-encodes both views as lossy H.264, rebuilds indexes and statistics, and verifies timestamps, decoded frame counts, tasks, states and actions. The exported review.json maps source episodes to output IDs.
