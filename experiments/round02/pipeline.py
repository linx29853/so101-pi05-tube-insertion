from flax import nnx
from openpi.shared.nnx_utils import PathRegex
from pathlib import Path
import dataclasses, os
import numpy as np
from openpi.training import config as C, data_loader as dl, weight_loaders, optimizer
from openpi.models.pi0_config import Pi0Config
from openpi import transforms as T
from openpi.policies.libero_policy import LiberoInputs
from openpi.shared import normalize

ROOT = Path(__file__).resolve().parent
TRAIN = "local/so101_train"
MODEL = Pi0Config(
    pi05=True,
    action_horizon=50,
    paligemma_variant="gemma_2b_lora",
    action_expert_variant="gemma_300m_lora",
)
MASK = T.make_bool_mask(5, -1)
BASE = (
    Path(os.environ["OPENPI_DATA_HOME"]) / "openpi-assets/checkpoints/pi05_base/params"
)


@dataclasses.dataclass(frozen=True)
class SO101Outputs:
    def __call__(self, data):
        return {"actions": np.asarray(data["actions"])[..., :6]}


@dataclasses.dataclass(frozen=True)
class SO101Data(C.DataConfigFactory):
    def create(self, assets_dirs, model_config):
        mapping = {
            "observation/image": "observation.images.workspace_cam",
            "observation/wrist_image": "observation.images.arm_cam",
            "observation/state": "observation.state",
            "actions": "action",
            "prompt": "prompt",
        }
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            action_sequence_keys=("action",),
            prompt_from_task=True,
            repack_transforms=T.Group(inputs=[T.RepackTransform(mapping)]),
            data_transforms=T.Group(
                inputs=[
                    LiberoInputs(model_type=model_config.model_type),
                    T.DeltaActions(MASK),
                ],
                outputs=[T.AbsoluteActions(MASK), SO101Outputs()],
            ),
            model_transforms=C.ModelTransformFactory()(model_config),
        )


def config(split="train", resume=False):
    return C.TrainConfig(
        name="pi05_so101_lora",
        exp_name="round02",
        model=MODEL,
        data=SO101Data(
            repo_id="local/so101_" + split, assets=C.AssetsConfig(asset_id=TRAIN)
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(BASE)),
        freeze_filter=nnx.Any(MODEL.get_freeze_filter(), PathRegex("PaliGemma/img/.*")),
        ema_decay=None,
        seed=42,
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=1000, peak_lr=5e-5, decay_steps=20000, decay_lr=5e-6
        ),
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
        num_workers=0,
        batch_size=4,
        num_train_steps=20000,
        save_interval=1000,
        keep_period=None,
        assets_base_dir=str(ROOT / "assets"),
        checkpoint_base_dir=os.getenv("CKPT_DIR", str(ROOT / "checkpoints")),
        wandb_enabled=False,
        resume=resume,
    )


def stats():
    import pyarrow.parquet as pq

    states = []
    chunks = []
    for path in sorted((ROOT / "datasets" / TRAIN / "data").glob("*/*.parquet")):
        d = pq.read_table(path)
        s = np.stack(d["observation.state"].to_pylist()).astype(np.float32)
        a = np.stack(d["action"].to_pylist()).astype(np.float32)
        ids = np.minimum(
            np.arange(len(s))[:, None] + np.arange(MODEL.action_horizon), len(s) - 1
        )
        acts = a[ids]
        acts[:, :, :5] -= s[:, None, :5]
        states.append(s)
        chunks.append(acts)
    assert len(states) == 84 and sum(map(len, states)) == 60958
    result = {}
    for name, seq in [("state", states), ("actions", chunks)]:
        x = np.concatenate(seq).reshape(-1, 6).astype(np.float64)
        lo, hi = np.quantile(x, [0.01, 0.99], axis=0)
        assert np.isfinite(x).all() and (hi > lo).all()
        result[name] = normalize.NormStats(mean=x.mean(0), std=x.std(0), q01=lo, q99=hi)
        print(name, x.shape, lo, hi)
    normalize.save(config().assets_dirs / TRAIN, result)


def check():
    import jax, train
    from flax.traverse_util import flatten_dict
    import json

    for split in ["val", "train"]:
        c = config(split)
        d = c.data.create(c.assets_dirs, MODEL)
        assert d.norm_stats and d.use_quantile_norm
        batch = next(iter(dl.create_data_loader(c, shuffle=True, num_batches=1)))
        obs, act = batch
        print(split, obs.state.shape, act.shape, obs.tokenized_prompt.shape)
        assert act.shape == (4, 50, 32) and obs.state.shape == (4, 32)
        assert np.isfinite(np.asarray(act)).all() and not np.any(
            obs.image_masks["right_wrist_0_rgb"]
        )
        assert all(v.shape == (4, 224, 224, 3) for v in obs.images.values())
    mesh = train.sharding.make_mesh(1)
    rng = jax.random.key(42)
    state, _ = train.init_train_state(c, rng, mesh, resume=True)
    params = flatten_dict(state.params.to_pure_dict(), sep="/")
    trainable = flatten_dict(
        state.params.filter(c.trainable_filter).to_pure_dict(), sep="/"
    )
    print("trainable leaves", len(trainable))
    assert not any("/img/" in k for k in trainable)
    assert any("lora" in k and "_1" in k for k in trainable)
    assert any("lora" in k and "_1" not in k for k in trainable)
    meta = {
        r["path"]: tuple(r["shape"])
        for r in json.loads((ROOT / "parameter-tree.json").read_text())
    }
    assert meta == read_checkpoint()
    for k, v in params.items():
        if "lora" not in k:
            assert k in meta and v.shape == meta[k], (k, v.shape, meta.get(k))
    print("checkpoint shape match", len(meta))
    _, metrics = jax.eval_shape(
        lambda s, b: train.train_step(c, rng, s, b), state, batch
    )
    print("abstract step", metrics)
    import trainer

    print("validation step", jax.eval_shape(trainer.loss, state, rng, batch))
    print(
        json.dumps(
            dict(
                total=sum(int(np.prod(v.shape)) for v in params.values()),
                trainable=sum(int(np.prod(v.shape)) for v in trainable.values()),
            )
        )
    )


def read_checkpoint():
    import orbax.checkpoint as ocp
    from flax.traverse_util import flatten_dict
    import jax

    with ocp.PyTreeCheckpointer() as ck:
        meta = ck.metadata(BASE)["params"]
        item = {
            "params": {"action_out_proj": {"bias": meta["action_out_proj"]["bias"]}}
        }
        loaded = ck.restore(
            BASE,
            args=ocp.args.PyTreeRestore(
                item=item,
                transforms={},
                restore_args=jax.tree.map(
                    lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray), item
                ),
            ),
        )
        bias = loaded["params"]["action_out_proj"]["bias"]
        assert bias.shape == (32,) and np.isfinite(bias).all()
        print("Orbax restored action_out_proj/bias", bias.shape)
        return {k: tuple(v.shape) for k, v in flatten_dict(meta, sep="/").items()}


def local_loop():
    # Periodic wakeups for isolated Linux environments where asyncio cannot signal its selector.
    import asyncio

    class Policy(asyncio.DefaultEventLoopPolicy):
        def new_event_loop(self):
            loop = super().new_event_loop()

            def tick():
                loop.call_later(0.05, tick)

            tick()
            return loop

    asyncio.set_event_loop_policy(Policy())


def main():
    import argparse, shutil

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        nargs="?",
        default="check",
        choices=["check", "stats", "verify", "train", "resume"],
    )
    mode = parser.parse_args().mode
    if mode == "stats":
        stats()
        return
    if mode == "verify":
        from validate_data import verify

        verify()
        return
    if mode == "check":
        local_loop()
        check()
        return
    import jax, train

    if jax.default_backend() != "gpu":
        raise SystemExit("GPU not visible to JAX. Training did not start.")
    c = config(resume=mode == "resume")
    if not BASE.is_dir() or not (c.assets_dirs / TRAIN / "norm_stats.json").is_file():
        raise SystemExit("Missing base weights or training statistics")
    if c.resume and not any(p.name.isdigit() for p in c.checkpoint_dir.glob("*")):
        raise SystemExit("No saved step for resume")
    root = Path(c.checkpoint_base_dir)
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < (10 if c.resume else 40) * 1024**3:
        raise SystemExit(
            "Choose CKPT_DIR with 40 GiB free initially or 10 GiB for resume"
        )
    from trainer import run

    run(c, config("val"))


if __name__ == "__main__":
    main()
