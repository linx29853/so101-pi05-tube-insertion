# SO-ARM101 × π₀.₅ · Language-guided tube insertion

[简体中文](README_CN.md)

One tube lies on the table. All four slots are empty. Can the SO-ARM101 pick up the tube, turn it upright and insert it into the requested slot when only the slot words change?

**The first round produced a successful insertion on hardware.** One policy serves all four slots. Tilted grasps often led to missed alignments, and the gripper sometimes opened before the tip entered the rack. Per-slot success rates and the effect of language remain unmeasured.

| Training episodes | Validation episodes | LoRA | Local inference |
| --- | --- | --- | --- |
| 48 · 24,780 frames | 8 · 3,672 frames | 5,000 steps | RTX 5070 Laptop · 8 GB |

![SO-ARM101, orange rack and capped tubes](assets/setup.jpg)

*Equipment overview. Each demonstration starts with one horizontal tube and an empty rack.*

<!-- Insert a verified robot clip here with the requested slot, K and outcome. -->

## From two camera views to robot motion

LeRobot and OpenPI run in separate Python environments. The controller owns device access. A persistent inference process keeps the model on the GPU and exchanges observations and actions with the controller over IPC.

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

Each prediction contains 50 steps. Each step specifies five joint angles and a gripper opening. The synchronous controller executes the first K steps, reads a fresh observation and waits for the next prediction.

### Why does the arm pause between chunks?

At a target of 30 Hz, K = 15 schedules 0.50 s of motion. Adding 0.40 s of inference gives roughly 0.90 s per cycle, or 16.7 targets/s before acquisition and communication overhead. Larger K reduces the number of waits but delays the next opportunity to correct a tilted grasp.

| Local measurement | Result |
| --- | --- |
| First offline prediction including compilation | 19.97 s |
| Offline calls 2 and 3 in the same process | 381 ms · 417 ms |
| Live observation preview, 18 cycles, no motor writes | `age` 354–426 ms |

JAX initially ran out of memory while restoring parameters. The following settings allowed this laptop to load the checkpoint and run inference. Preview observation age and model latency measure different intervals. Neither measures the motor command rate.

```bash
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

## Hardware observations and follow-up tests

| Observation | Next test |
| --- | --- |
| A tilted grasp left the tip off-center at the rack | Match starting poses and weights across rigid and flexible fingers. Record grasp height and angle. |
| The arm reached behind the rack after it moved closer | Restore alignment with a training-frame overlay, then measure tip error at known offsets. |
| The gripper sometimes opened above the rack | Label whether the tip entered before release. Collect demonstrations with deeper insertion. |
| Motion paused at chunk boundaries | Compare synchronous control and RTC at matched K and prompts. Measure waits and insertion outcomes. |

These observations motivate tests. The next evaluation will score grasp, first aligned slot, tip entry before release and final placement separately so a lucky drop can be distinguished from controlled insertion.

## Fine-tuning and validation

One NVIDIA L40S ran [OpenPI](https://github.com/Physical-Intelligence/openpi) π₀.₅ fine-tuning. The split keeps entire episodes together. All slots share the same weights. With the vision encoder frozen, 52.15 M of 3.403 B parameters were trainable (1.53%).

| Setting | Round 01 |
| --- | --- |
| LoRA rank / α | PaliGemma 16 / 16 · Action expert 32 / 32 |
| Batch · seed | 4 · 42 |
| Learning rate | 5e-5 → 5e-6 · 250 warmup steps |
| Validation interval | 500 steps |

Overall loss fell slightly between the last two validations while front-left and back-right loss rose. Step 5,000 had the lowest recorded overall loss. These offline numbers cannot rank physical insertion success.

| Step | Overall | Back left | Back right | Front right | Front left |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,500 | 0.008178 | 0.008268 | 0.007413 | 0.007924 | 0.009108 |
| 5,000 | **0.008149** | 0.007961 | 0.007808 | 0.007449 | 0.009377 |

Local experiment files · Validation history `experiments/round01_rigid/results.json` · Episode split `experiments/round01_rigid/split.csv` · Training guide `docs/TRAINING.md`

## Offline reproduction

> These commands and test results refer to the unpublished local refactor. The data inspection and cleaning tools below are available on `main`.

From the refactored repository root, configure both interpreters using the environment guide `docs/ENVIRONMENT.md`. Supply the checkpoint, dataset and recorded observation separately. Start with mock replay, then check the local model output.

```bash
source scripts/env.sh
./scripts/deploy/dry_run.sh --cycles 4 --k 3
./scripts/deploy/offline.sh
```

The local regression run passed 95 main tests and 6 analysis tests. A separate candidate-only checkout simulation passed all 101 using existing dependencies. Hardware execution after migration still needs a lab retest. See the deployment guide `docs/DEPLOYMENT.md` for hardware entry points.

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

The [experimental extension](https://github.com/linx29853/so101-pi05-tube-insertion/tree/main/extensions/so101_ext/) adds intervention-aware N-step labels, a ridge value estimator and independently switchable prompt conditioning and visual history. A past workspace frame occupies the unused third camera slot. Learned memory compression and a VLM critic remain future work.

Seven unit tests passed. Data checks sampled all eight validation episodes. Training dry runs used real observations and synthetic conditions. GPU updates, autonomous rollouts and RTC evaluation are pending. The integration requires the separate local training package described in the extension README.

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


## Roadmap

- [ ] Compare flexible fingers, collect new episodes and evaluate a separate 10,000-step Round 02 run
- [ ] Benchmark synchronous inference against RTC on wait time and task outcomes
- [ ] Integrate ROS 2 and evaluate Isaac Sim and Jetson inference separately
