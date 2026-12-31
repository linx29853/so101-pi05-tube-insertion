# Round 02 · SO-101 tube insertion

Run commands from this directory. The run used one L40S and started from π₀.₅ base weights. The selected validation checkpoint is 14,000.

## Reproduce plots without the robot

```bash
python3 plot.py
```

The standard-library script reads [validation history](results.json) and [logged updates](metrics.jsonl). The learning-rate trace is computed from the configured schedule. Loss and gradient norms are batch values. The eight validation groups receive equal weight.

## Rebuild the reviewed dataset

This is a replay of the recorded selection. Supply the original recording parent and a prepared Round 01 directory containing `local/so101_train`, `local/so101_val` and the original `split.csv`. Raw recordings, weights and video are excluded. Use Python 3.12 with NumPy, pandas, PyArrow and PyAV with libx264. Run with assertions enabled.

```bash
PLAN_ONLY=1 python prepare.py "$RAW_PARENT" "$ROUND01_DATASETS"
python prepare.py "$RAW_PARENT" "$ROUND01_DATASETS"
python audit.py
```

The script checks [source intervals](selection.csv), copies the earlier dataset into a fresh datasets directory, appends 40 clips and checks [the split](split.csv). The audit checks stream lengths, dimensions, rate, indices, labels and numeric values. Expected totals are 84 episodes / 60,958 frames and 12 episodes / 7,605 frames.

## OpenPI training

Use an existing [OpenPI](https://github.com/Physical-Intelligence/openpi) JAX environment with Python 3.11, tokenizer cache and base weights. The local checkout used for verification was `215abfb217dbac7d5f1273282331b9b1866c0479`. Set OPENPI_ROOT to the checkout, OPENPI_DATA_HOME to the cache containing openpi-assets/checkpoints/pi05_base/params, and CKPT_DIR to a separate writable checkpoint root. Reserve 40 GiB. PYTHON defaults to the checkout's .venv interpreter.

```bash
set -euo pipefail
bash run.sh stats
find datasets assets -type f -print0 | sort -z | xargs -0 sha256sum > files.sha256
bash run.sh verify
bash run.sh check
```

Verification samples the first, middle and final frames of each episode and checks action windows and normalization round trips. The shape check does not run an optimizer update.

Start a fresh GPU run only after these checks pass.

```bash
bash run.sh train
```

For an interrupted run with its matching manifest, settings and complete checkpoints, use `bash run.sh resume`. The trainer retains the best, latest and every 5,000th checkpoint. The recorded settings and validation history here document the previous run. A fresh run writes under CKPT_DIR/pi05_so101_lora/round02. Re-encoding can change file hashes.
