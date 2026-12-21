"""Review and export SO101 LeRobot v3 recordings. Never modify the source."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def detect_static_segments(
    episode, fps, state_threshold=0.2, action_threshold=0.2, min_static_duration=1.0
):
    states = np.stack(episode["observation.state"])
    actions = np.stack(episode["action"])
    # 计算相邻帧状态差分
    delta_state = states[1:] - states[:-1]
    # 计算相邻帧指令差分
    delta_action = actions[1:] - actions[:-1]
    # 计算每个时间间隔的最大关节运动量
    state_motion = np.max(np.abs(delta_state), axis=1)
    # 计算每个时间间隔的最大指令变化量
    action_motion = np.max(np.abs(delta_action), axis=1)

    # 设置最小静止持续时间
    min_static_frames = int(fps * min_static_duration)

    # 联合判断状态和指令是否静止
    state_static = state_motion < state_threshold
    action_static = action_motion < action_threshold
    is_static = state_static & action_static

    # 初始化静止区间
    static_segments = []
    start = None

    for i, flag in enumerate(is_static):
        # 进入静止区间
        if flag and start is None:
            start = i

        # 离开静止区间
        elif not flag and start is not None:
            if i - start >= min_static_frames:
                static_segments.append((start, i))

            start = None

    # 处理一直静止到数组末尾的情况
    if start is not None:
        end = len(is_static)

        if end - start >= min_static_frames:
            static_segments.append((start, end))

    return static_segments


def window(n, segments, fps):
    # Interval i connects samples i and i+1. Retain both boundary samples.
    pad = round(fps * 0.5)
    lo, hi = 0, n
    for a, b in segments:
        if a == 0 and b == n - 1:
            return 0, n
        if a == 0:
            lo = max(0, b - pad)
        if b == n - 1:
            hi = min(n, a + pad + 1)
    return lo, hi


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(root):
    info = json.loads((root / "meta/info.json").read_text())
    data = pd.read_parquet(root / "data").sort_values("index")
    meta = pd.read_parquet(root / "meta/episodes").set_index("episode_index")
    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    labels = dict(zip(tasks.task_index, tasks.index))
    check(
        info["codebase_version"] == "v3.0" and info["fps"] == 30, "Expected 30 Hz v3.0"
    )
    check(
        len(data) == info["total_frames"]
        and np.array_equal(data["index"], np.arange(len(data))),
        "Global index",
    )
    check(
        len(meta) == info["total_episodes"] == data.episode_index.nunique(),
        "Episode count",
    )
    groups = {}
    for i, ep in data.groupby("episode_index"):
        n = len(ep)
        row = meta.loc[i]
        check(
            n == row.length and n >= 2 and np.array_equal(ep.frame_index, np.arange(n)),
            f"Frames {i}",
        )
        check(
            np.array_equal(
                ep["index"], np.arange(row.dataset_from_index, row.dataset_to_index)
            ),
            f"Bounds {i}",
        )
        check(
            np.allclose(ep.timestamp, np.arange(n) / 30, atol=1e-4, rtol=0),
            f"Timestamps {i}",
        )
        check(
            ep.task_index.nunique() == 1 and not ep.task_index.isna().any(), f"Task {i}"
        )
        for key in ("action", "observation.state"):
            x = np.stack(ep[key])
            check(x.shape == (n, 6) and np.isfinite(x).all(), f"{key} {i}")
        groups[int(i)] = (ep, row, labels[ep.task_index.iloc[0]])
    return info, groups


def plan(groups):
    rows = []
    for i, (ep, _, task) in groups.items():
        segments = detect_static_segments(ep, 30)
        n = len(ep)
        lo, hi = window(n, segments, 30)
        rows.append(
            {
                "episode": i,
                "task": task,
                "frames": n,
                "idle": segments,
                "start": lo,
                "stop": hi,
                "decision": "review",
                "note": "all static" if segments == [(0, n - 1)] else "",
            }
        )
    return rows


def validate(rows, groups, preview, *, allow_empty=False):
    check(
        [r["episode"] for r in rows] == list(groups), "Episode order or count changed"
    )
    for r in rows:
        ep, _, task = groups[r["episode"]]
        check(r["frames"] == len(ep) and r["task"] == task, "Source mismatch")
        check(
            r["decision"]
            in (["keep", "exclude", "review"] if preview else ["keep", "exclude"]),
            "Review every episode first",
        )
        a, b = r["start"], r["stop"]
        check(
            type(a) is int and type(b) is int and 0 <= a < b <= len(ep) and b - a >= 2,
            "Invalid frame bounds",
        )
    check(allow_empty or any(r["decision"] != "exclude" for r in rows), "Empty export")


def images(root, info, row, key, start, stop):
    import av

    def get(field):
        return row[f"videos/{key}/{field}"]

    path = info["video_path"].format(
        video_key=key,
        chunk_index=int(get("chunk_index")),
        file_index=int(get("file_index")),
    )
    offset = round(get("from_timestamp") * 30)
    check(
        round(get("to_timestamp") * 30) - offset == row.length,
        "Video metadata mismatch",
    )
    with av.open(str(root / path)) as container:
        stream = container.streams.video[0]
        first = offset + start
        container.seek(int(first / 30 / stream.time_base), stream=stream)
        for f in container.decode(stream):
            j = round(f.time * 30)
            if j < first:
                continue
            check(
                j == first and abs(f.time * 30 - j) < 0.01,
                f"Video timestamp gap {path} at {first}",
            )
            yield f.to_ndarray(format="rgb24")
            first += 1
            if first == offset + stop:
                return
    raise ValueError(f"Short video {path}")


def export(src, dst, info, groups, rows):
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    cams = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    check(len(cams) == 2, "Expected two cameras")
    features = {
        k: {"dtype": v["dtype"], "shape": tuple(v["shape"]), "names": v["names"]}
        for k, v in info["features"].items()
        if k in cams + ["action", "observation.state"]
    }
    writer = LeRobotDataset.create(
        "local/so101_clean",
        root=dst,
        fps=30,
        features=features,
        robot_type=info["robot_type"],
        streaming_encoding=True,
        encoder_threads=2,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=15, preset="veryfast", g=15),
    )
    kept = [r for r in rows if r["decision"] != "exclude"]
    for new_id, r in enumerate(kept):
        ep, row, task = groups[r["episode"]]
        a, b = r["start"], r["stop"]
        streams = {
            k: images(
                src[r["episode"]] if isinstance(src, dict) else src, info, row, k, a, b
            )
            for k in cams
        }
        for action, state in zip(
            ep.action.iloc[a:b], ep["observation.state"].iloc[a:b]
        ):
            frame = {k: next(v) for k, v in streams.items()}
            writer.add_frame(
                dict(frame, action=action, task=task, **{"observation.state": state})
            )
        for stream in streams.values():
            stream.close()
        writer.save_episode()
        print("Saved", new_id, flush=True)
        r["output_episode"] = new_id
    writer.finalize()
    verify(dst, groups, kept, cams)


def verify(dst, groups, kept, cams):
    out, result = read(dst)
    check(len(result) == len(kept), "Incomplete export")
    for i, r in enumerate(kept):
        ep, row, task = result[i]
        ref = groups[r["episode"]][0].iloc[r["start"] : r["stop"]]
        check(task == r["task"], "Label changed")
        for k in ("action", "observation.state"):
            np.testing.assert_array_equal(np.stack(ep[k]), np.stack(ref[k]))
        for k in cams:
            check(
                sum(1 for _ in images(dst, out, row, k, 0, len(ep))) == len(ep),
                "Video length",
            )
    print(
        "Verified", len(result), "episodes,", out["total_frames"], "frames per camera"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("--export", type=Path)
    p.add_argument(
        "--preview",
        action="store_true",
        help="Allow unreviewed episodes in trial export",
    )
    args = p.parse_args()
    src = args.source.resolve()
    for path in [args.manifest, args.export]:
        if path:
            check(
                not path.resolve().is_relative_to(src),
                "Choose a destination outside source",
            )
    info, groups = read(src)
    signature = fingerprint(src)
    process(args, src, info, groups, signature)


def fingerprint(src):
    digest = hashlib.sha256()
    for folder in ("data", "meta"):
        for path in sorted((src / folder).rglob("*")):
            if path.is_file():
                digest.update(path.read_bytes())
    return digest.hexdigest()


def process(args, src, info, groups, signature):
    if not args.export:
        with args.manifest.open("x", encoding="utf8") as f:
            json.dump(
                {"source_sha256": signature, "episodes": plan(groups)},
                f,
                indent=2,
                ensure_ascii=False,
            )
        return
    doc = json.loads(args.manifest.read_text())
    check(doc["source_sha256"] == signature, "Data or metadata changed")
    validate(doc["episodes"], groups, args.preview)
    dst = args.export.resolve()
    check(not dst.exists(), "Destination already exists")
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        stage = Path(tmp) / "dataset"
        export(src, stage, info, groups, doc["episodes"])
        doc["preview"] = args.preview
        (stage / "review.json").write_text(
            json.dumps(doc, indent=2, ensure_ascii=False)
        )
        stage.rename(dst)


if __name__ == "__main__":
    main()
