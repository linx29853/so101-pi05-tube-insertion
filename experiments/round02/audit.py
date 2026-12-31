import json, csv, av, numpy as np, pyarrow.parquet as pq
from pathlib import Path

for split in ["train", "val"]:
    root = Path("datasets/local/so101_" + split)
    info = json.loads((root / "meta/info.json").read_text())
    read = lambda f: list(map(json.loads, (root / "meta" / f).read_text().splitlines()))
    rows = read("episodes.jsonl")
    stats = read("episodes_stats.jsonl")
    tasks = read("tasks.jsonl")
    assert len(rows) == len(stats) == info["total_episodes"]
    idx = 0
    for i, (r, z) in enumerate(zip(rows, stats)):
        n = r["length"]
        assert i == r["episode_index"] == z["episode_index"]
        t = pq.read_table(
            root / info["data_path"].format(episode_chunk=0, episode_index=i)
        )
        assert (
            len(t) == n
            and np.array_equal(t["index"], np.arange(idx, idx + n))
            and np.array_equal(t["frame_index"], np.arange(n))
        )
        assert np.all(np.asarray(t["episode_index"]) == i) and np.allclose(
            t["timestamp"], np.arange(n) / 30
        )
        assert {tasks[j]["task"] for j in t["task_index"].to_pylist()} == set(
            r["tasks"]
        )
        for k, v in info["features"].items():
            if v["dtype"] == "video":
                with av.open(
                    str(
                        root
                        / info["video_path"].format(
                            episode_chunk=0, episode_index=i, video_key=k
                        )
                    )
                ) as f:
                    s = f.streams.video[0]
                    assert (
                        s.frames == n
                        and s.average_rate == 30
                        and [s.height, s.width, 3] == v["shape"]
                    )
            else:
                assert np.isfinite(t[k].to_pylist()).all()
        idx += n
    assert idx == info["total_frames"]
    print(split, len(rows), idx)
