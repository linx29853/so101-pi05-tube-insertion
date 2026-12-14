"""只读检查 LeLab 数据。请传入数据集根目录。"""
import argparse
import json
from pathlib import Path
import numpy as np

import pandas as pd



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    dataset_dir = parser.parse_args().dataset.expanduser()
    info_path = dataset_dir / "meta" / "info.json"
    for path in (info_path, dataset_dir / "meta" / "tasks.parquet"):
        if not path.is_file():
            raise SystemExit(f"找不到文件 {path}，请检查数据集目录。")

    with info_path.open(encoding="utf-8") as f:
        info = json.load(f)
    print("已读取", info_path)

    # 打印 codebase_version、robot_type、fps、total_episodes、
    # total_frames 和 total_tasks。先试着照下面的例子读其他字段。
    print("Codebase Version:", info["codebase_version"])
    print("Robot Type:", info["robot_type"])
    print("FPS:", info["fps"])
    print("Total Episodes:", info["total_episodes"])
    print("Total Frames:", info["total_frames"])
    print("Total Tasks:", info["total_tasks"])

    # 用总帧数、帧率和示范条数计算平均时长，保留两位小数。
    avg_duration = info["total_frames"] / info["fps"] / info["total_episodes"]
    print(f"Average Duration: {avg_duration:.2f} seconds")

    # 遍历 info["features"].items()，打印名称、dtype 和 shape。
    for name, feature in info["features"].items():
        dtype = feature["dtype"]
        shape = feature["shape"]
        print(f"{name:<40} {dtype:<12} {shape}")

    # 从 dataset_dir 拼出 meta/tasks.parquet 的路径，
    # 用 pd.read_parquet 读取，再用 print(tasks.to_string()) 核对指令。
    tasks_path = dataset_dir / "meta" / "tasks.parquet"
    tasks = pd.read_parquet(tasks_path)
    print(tasks.to_string())

    data_path = dataset_dir / "data" / "chunk-000" / "file-000.parquet"
    data = pd.read_parquet(data_path)

    print("======== Frame Data ========")
    print("Data Shape:", data.shape)
    print("Columns:", data.columns.tolist())
    print("First 5 frames:", data.head())
    print("First Observation State:", data.iloc[0]["observation.state"])
    print("First Action:", data.iloc[0]["action"])
    print("Last Observation State:", data.iloc[-1]["observation.state"])
    print("Last Action:", data.iloc[-1]["action"])

    episode = data[data["episode_index"] == 0]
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

    print("======== Motion Data ========")
    print("states:", states.shape)
    print("actions:", actions.shape)
    print("delta_state:", delta_state.shape)
    print("delta_action:", delta_action.shape)
    print("Max State Motion:", state_motion[:20])
    print("Max Action Motion:", action_motion[:20])

    # 设置运动量阈值
    state_threshold = 0.2
    action_threshold = 0.2

    # 设置最小静止持续时间
    fps = info["fps"]
    min_static_duration = 1.0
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

    # 输出静止区间统计
    print("\n========== Static Segments ==========")

    total_static_frames = 0

    for start, end in static_segments:
        duration = (end - start) / fps
        total_static_frames += end - start

        print(
            f"Start: {start:<6} "
            f"End: {end:<6} "
            f"Duration: {duration:.2f}s"
        )

    total_static_duration = total_static_frames / fps
    static_ratio = total_static_frames / len(is_static)

    print(f"Total Static Duration: {total_static_duration:.2f}s")
    print(f"Static Ratio: {static_ratio:.2%}")


if __name__ == "__main__":
    main()
