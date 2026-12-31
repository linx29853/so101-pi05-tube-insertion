"""Single GPU OpenPI runner with deterministic batches and held-out scoring."""

from types import SimpleNamespace
import csv, functools, json, math, os, shutil, fcntl, hashlib
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from flax import nnx
import train
from openpi.training import checkpoints as cp, data_loader as dl
from openpi.models.model import Observation

ROOT = Path(__file__).resolve().parent


class Stream:
    def __init__(self, c):
        self.d = c.data.create(c.assets_dirs, c.model)
        raw = dl.create_torch_dataset(self.d, c.model.action_horizon, c.model)
        self.ds = dl.transform_dataset(raw, self.d)
        self.size = c.batch_size
        self.seed = c.seed
        self.epoch = -1

    def data_config(self):
        return self.d

    def batch(self, indices):
        x = jax.device_put(dl._collate_fn([self.ds[int(i)] for i in indices]))
        return Observation.from_dict(x), x["actions"]

    def indices(self, step):
        epoch, i = divmod(step, len(self.ds) // self.size)
        if epoch != self.epoch:
            self.order = np.random.default_rng(self.seed + epoch).permutation(
                len(self.ds)
            )
            self.epoch = epoch
        return self.order[i * self.size : (i + 1) * self.size]


def windows():
    with (ROOT / "datasets/split.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val"]
    assert len(rows) == 12
    offset = 0
    for i, r in enumerate(rows):
        n = int(r["frames"])
        assert int(r["episode"]) == i and n >= 66
        yield (
            ("old/" if int(r["clean_id"]) < 56 else "new/")
            + r["task"].split("into the ")[1].split(" slot")[0],
            offset + np.linspace(0, n - 50, 16, dtype=int),
        )
        offset += n
    assert offset == 7605


def loss(state, key, batch):
    model = nnx.merge(state.model_def, state.params)
    model.eval()
    return jnp.mean(model.compute_loss(key, *batch, train=False))


def score(state, val, fn, seed):
    slots = {}
    count = 0
    for slot, ids in windows():
        for i in range(0, len(ids), val.size):
            key = jax.random.fold_in(jax.random.key(seed + 10000), count)
            value = float(fn(state, key, val.batch(ids[i : i + val.size])))
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite validation loss")
            slots.setdefault(slot, []).append(value)
            count += 1
    assert len(slots) == 8 and all(
        len(v) * val.size == (32 if k.startswith("old/") else 16)
        for k, v in slots.items()
    )
    return {k: float(np.mean(v)) for k, v in slots.items()}


def manager(path):
    return ocp.CheckpointManager(
        path,
        item_handlers={
            "assets": cp.CallbackHandler(),
            "train_state": ocp.PyTreeCheckpointHandler(),
            "params": ocp.PyTreeCheckpointHandler(),
        },
        options=ocp.CheckpointManagerOptions(
            max_to_keep=None,
            best_fn=lambda m: m["val_loss"],
            best_mode="min",
            create=False,
            enable_async_checkpointing=False,
        ),
    )


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def record(root, mgr, state, stream, scores, history):
    step = int(state.step)
    value = float(np.mean(list(scores.values())))
    if not math.isfinite(value):
        raise FloatingPointError("Nonfinite validation loss")
    if step in mgr.all_steps():
        raise RuntimeError("Refusing to overwrite checkpoint")
    writer = SimpleNamespace(
        save=functools.partial(mgr.save, metrics=dict(val_loss=value, slots=scores))
    )
    cp.save_state(writer, state, stream, step)
    mgr.wait_until_finished()
    if step not in mgr.all_steps():
        raise RuntimeError("Checkpoint incomplete")
    history = history + [dict(step=step, val_loss=value, slots=scores)]
    best = min(history, key=lambda x: x["val_loss"])["step"]
    atomic(root / "results.json", dict(best=best, latest=step, history=history))
    for r in history:
        old = r["step"]
        if old not in (best, step) and old % 5000 != 0 and old in mgr.all_steps():
            mgr.delete(old)
    return history


def recover(root, mgr, template, stream):
    result = json.loads((root / "results.json").read_text())
    if not {result["latest"], result["best"]} <= set(mgr.all_steps()):
        raise RuntimeError("Missing tracked checkpoint")
    if max(mgr.all_steps()) != result["latest"]:
        raise RuntimeError(
            "Unindexed checkpoint. Inspect results.json before resuming."
        )
    state = cp.restore_state(mgr, template, stream, step=result["latest"])
    if int(state.step) != result["latest"]:
        raise RuntimeError("Step mismatch")
    return state, result["history"]


def run(c, vc):
    if jax.device_count() != 1:
        raise RuntimeError("Select one GPU with CUDA_VISIBLE_DEVICES")
    root = c.checkpoint_dir
    root.mkdir(parents=True, exist_ok=c.resume)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = dict(
            seed=c.seed,
            batch=c.batch_size,
            steps=c.num_train_steps,
            period=c.save_interval,
            manifest=hashlib.sha256((ROOT / "files.sha256").read_bytes()).hexdigest(),
        )
        if c.resume:
            if json.loads((root / "settings.json").read_text()) != settings:
                raise ValueError("Run configuration changed")
        else:
            atomic(root / "settings.json", settings)
        tr, val = Stream(c), Stream(vc)
        assert len(tr.ds) == 60958 and len(val.ds) == 7605
        mesh = train.sharding.make_mesh(1)
        train_key, init_key = jax.random.split(jax.random.key(c.seed))
        update = jax.jit(functools.partial(train.train_step, c), donate_argnums=(1,))
        evaluate = jax.jit(loss)
        with (
            manager(root) as mgr,
            (root / "metrics.jsonl").open("a", buffering=1) as log,
        ):
            state, _ = train.init_train_state(c, init_key, mesh, resume=c.resume)
            history = []
            if c.resume:
                state, history = recover(root, mgr, state, tr)
            start = int(state.step)
            print("Starting from step", start)
            with train.sharding.set_mesh(mesh):
                for i in range(start, c.num_train_steps):
                    state, info = update(train_key, state, tr.batch(tr.indices(i)))
                    step = i + 1
                    metrics = {k: float(v) for k, v in info.items()}
                    if not all(map(math.isfinite, metrics.values())):
                        raise FloatingPointError(
                            f"Nonfinite training metrics at {step}"
                        )
                    if step == 1 or step % 50 == 0:
                        line = json.dumps(dict(step=step, **metrics))
                        print(line)
                        print(line, file=log)
                    if step % c.save_interval == 0 or step == c.num_train_steps:
                        scores = score(state, val, evaluate, c.seed)
                        if shutil.disk_usage(root).free < 10 * 1024**3:
                            raise RuntimeError("Insufficient checkpoint space")
                        history = record(root, mgr, state, tr, scores, history)
                        print("Validation", history[-1])
