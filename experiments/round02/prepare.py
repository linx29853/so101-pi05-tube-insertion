"""Append the reviewed Round 02 clips to a fresh copy of the Round 01 split."""

from pathlib import Path
import shutil, sys, json
import numpy as np
import pandas as pd
from trimming import images, window, detect_static_segments
import av, pyarrow.parquet as pq, pyarrow as pa, concurrent.futures as cf

if not __debug__:
    raise RuntimeError("Run without -O so that data checks are enabled")
if len(sys.argv) != 3:
    raise SystemExit("Usage: python prepare.py RAW_PARENT ROUND01_DATASETS")
base, previous = map(Path, sys.argv[1:])
D = Path("datasets")
if D.exists():
    raise FileExistsError("Provide a fresh working directory")
jobs = []
manifest = pd.read_csv("selection.csv")
reference = pd.read_csv("split.csv")
assert pd.read_csv(previous / "split.csv").equals(
    reference[reference.clean_id < 56].reset_index(drop=True)
)
for rec in (
    manifest.merge(reference, on=["split", "episode"], validate="one_to_one")
    .sort_values("clean_id")
    .itertuples()
):
    r = base / rec.source
    info = json.loads((r / "meta/info.json").read_text())
    row = (
        pd.read_parquet(r / "meta/episodes")
        .set_index("episode_index")
        .loc[rec.original]
    )
    task = pd.read_parquet(r / "meta/tasks.parquet").index[0]
    assert task == rec.task and info["fps"] == 30
    f = info["data_path"].format(
        chunk_index=int(row["data/chunk_index"]), file_index=int(row["data/file_index"])
    )
    ep = pd.read_parquet(r / f)
    ep = ep[ep.episode_index == rec.original]
    assert (
        len(ep) == row.length
        and np.array_equal(ep.frame_index, np.arange(len(ep)))
        and np.allclose(ep.timestamp, ep.frame_index / 30)
    )
    a, b = window(len(ep), detect_static_segments(ep, 30), 30)
    assert (a, b) == (rec.start, rec.stop) and b - a == rec.frames
    jobs.append((r, info, row, ep.iloc[a:b], task, a, b))
assert len(jobs) == 40
if __import__("os").getenv("PLAN_ONLY") == "1":
    print("40 clips verified")
    sys.exit()
shutil.copytree(previous, D)


def process(job):
    r, info, row, ep, task, a, b, path = job
    st = {}
    for k, v in info["features"].items():
        if v["dtype"] != "video":
            continue
        dest = path.parent.parent.parent / "videos/chunk-000" / k / (path.stem + ".mp4")
        dest.parent.mkdir(exist_ok=True, parents=True)
        samples = []
        with av.open(str(dest), "w") as o:
            s = o.add_stream("libx264", rate=30)
            s.height, s.width = v["shape"][:2]
            s.pix_fmt = "yuv420p"
            s.thread_count = 2
            s.options = {"preset": "veryfast", "crf": "16", "g": "15", "bf": "0"}
            for j, x in enumerate(images(r, info, row, k, a, b)):
                assert list(x.shape) == v["shape"]
                samples.append(x[::16, ::16].reshape(-1, 3))
                for pkt in s.encode(av.VideoFrame.from_ndarray(x, format="rgb24")):
                    o.mux(pkt)
            for pkt in s.encode():
                o.mux(pkt)
        with av.open(str(dest)) as f:
            assert f.streams.video[0].frames == b - a
        X = np.concatenate(samples) / 255
        st[k] = {
            q: getattr(X, q)(0).reshape(3, 1, 1).tolist()
            for q in ["min", "max", "mean", "std"]
        }
        st[k]["count"] = [len(ep)]
    return st


work = []
mapping = pd.read_csv(D / "split.csv")
audit = []
for split in ["train", "val"]:
    root = D / "local" / ("so101_" + split)
    meta = root / "meta"
    cfg = json.loads((meta / "info.json").read_text())
    idx = cfg["total_frames"]
    new = cfg["total_episodes"]
    labels = {
        j["task"]: j["task_index"]
        for j in map(json.loads, (meta / "tasks.jsonl").read_text().splitlines())
    }
    schema = pq.read_schema(root / "data/chunk-000/episode_000000.parquet")
    for id, job in enumerate(jobs):
        if (id % 10 == 2) != (split == "val"):
            continue
        r, info, row, ep, task, a, b = job
        n = len(ep)
        assert n >= 66
        path = root / f"data/chunk-000/episode_{new:06d}.parquet"
        assert not path.exists()
        ep = ep.assign(
            timestamp=np.arange(n) / 30,
            frame_index=np.arange(n),
            episode_index=new,
            index=np.arange(idx, idx + n),
            task_index=labels[task],
        )
        pq.write_table(
            pa.Table.from_pandas(
                ep, schema=schema, preserve_index=False
            ).replace_schema_metadata(None),
            path,
        )
        mapping.loc[len(mapping)] = [split, new, 56 + id, task, n]
        audit.append([split, new, r.name, int(row.name), a, b])
        work.append((job + (path,), new, ep, meta, task))
        idx += n
        new += 1
    cfg.update(
        total_episodes=new,
        total_frames=idx,
        total_videos=2 * new,
        splits={"train": f"0:{new}"},
    )
    (meta / "info.json").write_text(json.dumps(cfg, indent=2))
    print(split, new, idx, flush=True)
mapping.to_csv(D / "split.csv", index=False)
assert mapping.equals(reference)
with cf.ThreadPoolExecutor(4) as pool:
    for st, (_, i, ep, meta, t) in zip(pool.map(process, [w[0] for w in work]), work):
        for k in ep:
            x = np.stack(ep[k]).reshape(len(ep), -1)
            assert np.isfinite(x).all()
            st[k] = {
                q: getattr(x, q)(0).tolist() for q in ["min", "max", "mean", "std"]
            }
            st[k]["count"] = [len(ep)]
        for file, obj in [
            ("episodes", dict(length=len(ep), tasks=[t])),
            ("episodes_stats", dict(stats=st)),
        ]:
            with (meta / (file + ".jsonl")).open("a") as f:
                print(json.dumps(dict(episode_index=i, **obj)), file=f)
        print("done", i, flush=True)
