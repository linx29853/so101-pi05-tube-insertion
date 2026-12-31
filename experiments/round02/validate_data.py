"""Check every trajectory through the actual OpenPI input and output transforms."""

import csv
import pyarrow.parquet as pq
from pipeline import ROOT, config, MODEL, dl, T, np


def verify():
    rows = list(csv.DictReader((ROOT / "datasets/split.csv").open()))
    assert sorted(int(r["clean_id"]) for r in rows) == list(range(96))
    worst = 0.0
    for split in ["train", "val"]:
        c = config(split)
        d = c.data.create(c.assets_dirs, MODEL)
        ds = dl.create_torch_dataset(d, 50, MODEL)
        apply = T.compose(
            [
                *d.repack_transforms.inputs,
                *d.data_transforms.inputs,
                T.Normalize(d.norm_stats, use_quantiles=True),
                *d.model_transforms.inputs,
            ]
        )
        invert = T.compose(
            [
                T.Unnormalize(d.norm_stats, use_quantiles=True),
                *d.data_transforms.outputs,
            ]
        )
        offset = 0
        prompts = set()
        for r in rows:
            if r["split"] != split:
                continue
            n = int(r["frames"])
            table = pq.read_table(
                ROOT
                / "datasets"
                / d.repo_id
                / f"data/chunk-000/episode_{int(r['episode']):06d}.parquet"
            )
            a = np.array(table["action"].to_pylist())
            for i in [0, n // 2, n - 1]:
                item = ds[offset + i]
                assert item["prompt"] == r["task"]
                target = a[np.minimum(i + np.arange(50), n - 1)]
                np.testing.assert_array_equal(item["action"], target)
                x = apply(item)
                assert (
                    x["actions"].shape == (50, 32) and np.isfinite(x["actions"]).all()
                )
                assert x["tokenized_prompt_mask"].any()
                if not prompts:
                    for text in sorted({t["task"] for t in rows}):
                        alt = ds[offset + i]
                        alt["prompt"] = text
                        prompts.add(tuple(apply(alt)["tokenized_prompt"]))
                    assert len(prompts) == 4
                result = invert(
                    {"actions": x["actions"].copy(), "state": x["state"].copy()}
                )["actions"]
                worst = max(worst, float(abs(result - target).max()))
            offset += n
        assert offset == len(ds)
        print(split, len(ds), "verified")
    print("maximum roundtrip error", worst)
    assert worst < 1e-4


if __name__ == "__main__":
    verify()
