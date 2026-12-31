"""Review and export SO101 LeRobot v3 recordings. Never modify the source."""

import numpy as np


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
