# SO-ARM101 × π₀.₅ · Tube insertion into a specified slot

[简体中文](README_CN.md) · [Dataset inspector](scripts/inspect_dataset.py)

With the tube in the same starting position, can the arm insert it into any of the four slots by following a different instruction for each one?

**Status**　Round 1 collection and cleaning are complete. **56 demonstrations and 28,452 frames** remain. OpenPI LoRA fine-tuning reached step 5,000. Robot evaluation is pending.

![SO-ARM101, orange rack and capped tubes](assets/setup.jpg)

*Equipment overview. Each demonstration starts with one horizontal tube and an empty rack.*

## Collection protocol

The operator grasps the tube, turns it upright and guides its tip into the requested slot before releasing it. The rack and mat stay fixed. Each target uses the same five starting regions with three variations in position and orientation per region. All four slots start empty so a single vacancy cannot reveal the target.

| Task coordinates | Left | Right |
| --- | --- | --- |
| Upper row | back left | back right |
| Lower row | **front left** | front right |

Only the slot name changes. Labels follow the task coordinates used during recording. See the grouped frames below for the camera view.

| Slot | Language instruction |
| --- | --- |
| front left | Pick up the test tube and insert it into the **front left** slot of the rack. |
| front right | Pick up the test tube and insert it into the **front right** slot of the rack. |
| back left | Pick up the test tube and insert it into the **back left** slot of the rack. |
| back right | Pick up the test tube and insert it into the **back right** slot of the rack. |

## Round 1 collection and cleaning

LeLab recorded leader–follower demonstrations at 30 Hz in LeRobot v3.0 format.

| Stream | Format |
| --- | --- |
| Workspace and wrist RGB | 640 × 480 and 480 × 640 (width × height) |
| State and action | Six measured and six commanded positions, including the gripper |

### Dataset statistics

| Slot | Recorded | Kept | Raw frames | Clean frames |
| --- | ---: | ---: | ---: | ---: |
| front left | 15 | 15 | 8,970 | 7,854 |
| front right | 15 | 14 | 11,539 | 7,410 |
| back left | 16 | 14 | 11,219 | 6,433 |
| back right | 15 | 13 | 13,099 | 6,755 |
| **Total** | **61** | **56** | **44,827** | **28,452** |

Cleaning removed 36.53% of frames. The remaining 948.4 seconds average 16.94 seconds per episode.

![Frames per episode](assets/round_01/frame_distribution.png)

### Detecting idle periods

Recording often starts before motion and continues after release. For each step, compute the largest absolute change across the six measured positions and across the six commands.

$$
\Delta s_t=\max_i |s_{t+1}^{(i)}-s_t^{(i)}|,\qquad
\Delta a_t=\max_i |a_{t+1}^{(i)}-a_t^{(i)}|
$$

Flag a pause when both values stay below 0.2 in recorded units for at least one second. Trim only leading and trailing waits, usually with a 0.5-second margin. Keep pauses during grasping, alignment and release. Review video to adjust boundaries affected by joint jitter.

![Front left, episode 0](assets/round_01/cleaning_comparison.png)

### Demonstration review

| Source group | Episode ID | Reason for exclusion |
| --- | ---: | --- |
| back left | 1 | No movement |
| back left | 14 | Successful grasp, failed insertion |
| back right | 5 | Tube fell outside the rack |
| back right | 7 | Recording began after the grasp |
| front right | 10 | Tube remained on the table |

A tube that settled under gravity after its tip entered the target slot counted as a valid insertion. All recordings remain available locally. The five excluded episodes will stay out of the first fine-tuning run.

### Clean dataset

![Final frames grouped by target slot](assets/round_01/endpoints.jpg)

The merged dataset preserves all four instructions and rebuilds indices, timestamps and statistics. Numbers in the montage are output episode IDs.

- [x] Check decoded frame counts and timestamps for both cameras
- [x] Compare measured and commanded positions frame by frame
- [x] Map source episodes to output IDs
- [x] Load a sample for each instruction with LeRobot

[Cleaning report (Chinese)](reports/round_01/data_cleaning.md) · [Episode decisions](reports/round_01/review.csv) · [Statistics](reports/round_01/statistics.json)

### Initial observation

During teleoperation, some successful grasps still ended in failed insertions. The height and angle of the tube in the gripper may affect later alignment. We plan to use value estimates and failed trajectories to test whether actions at grasp time help explain failures seen at insertion.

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

### Reproduce round 1

The [four-slot script](scripts/clean_four.py) applies only to the reviewed recordings. Supply their parent directory and a new output path. It checks data and metadata fingerprints. Videos and Parquet files remain local.

    mkdir -p outputs
    python scripts/clean_four.py outputs/round_01 --base /path/to/recordings

## Phase 2 — Learning from experience and temporal memory

The four-slot baseline used 48 training and 8 validation episodes. Step 5,000 achieved the lowest recorded validation loss (0.008149). Robot success rates remain unknown.

The [experimental extension](extensions/so101_ext/) adds intervention-aware N-step labels, a ridge value estimator and independently switchable prompt conditioning and visual history. A past workspace frame occupies the unused third camera slot. Learned memory compression and a VLM critic remain future work.

Seven unit tests passed. Data checks sampled all eight validation episodes. Training dry runs used real observations and synthetic conditions. GPU updates, autonomous rollouts and RTC evaluation are pending. The integration requires the separate local training package described in the extension README.

```mermaid
flowchart TD
 A[Baseline] --> B[Planned robot trials]
 B --> C[Autonomous experience]
 B --> D[Human corrections]
 C --> E[Value estimation]
 E --> F[Advantage labels]
 D --> F
 F --> G[LoRA post-training]
 H[Historical workspace image] --> G
 G --> I[Policy evaluation]
```

### References and acknowledgements

[RECAP](https://github.com/Destiny000621/RECAP) · [NativeMEM](https://github.com/OpenDriveLab/NativeMEM) · [OpenPI](https://github.com/Physical-Intelligence/openpi) · [π*₀.₆](https://arxiv.org/abs/2511.14759) · [π₁](https://www.pi.website/download/pi1.pdf)

## Planned experiments

Establish a synchronous baseline on the arm and score grasp success, slot selection and successful insertion into the requested slot separately.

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
