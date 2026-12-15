"""SO-ARM101 × π₀.₅ | LeRobot v3 data workflow."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    for name, description in {
        "check": "检查环境、两路相机和全部数据分片",
        "plan": "生成裁剪清单，不覆盖已有决定",
        "status": "列出每条轨迹的裁剪范围和复核进度",
        "review": "按原始 episode 编号记录复核决定",
        "preview": "试导出并校验，允许待复核条目",
        "export": "正式导出并校验，仅包含确认保留的条目",
        "verify": "重新验证导出结果及其来源",
        "run": "自动生成或继续清单，复核完成后导出或校验",
    }.items():
        q = commands.add_parser(name, help=description, description=description)
        q.add_argument("--config", type=Path, default=Path("configs/pi05_so101.json"))
        q.add_argument("--dataset", type=Path)
        q.add_argument("--output-dir", type=Path)
        if name == "review":
            q.add_argument("--episode", type=int, required=True)
            q.add_argument(
                "--decision", choices=["keep", "exclude", "review"], required=True
            )
            q.add_argument("--start", type=int)
            q.add_argument("--stop", type=int)
            q.add_argument("--note")
        if name == "verify":
            q.add_argument("--preview", action="store_true")
    return p


def update(path, doc, args, groups):
    from .cleaning import validate

    row = next((r for r in doc["episodes"] if r["episode"] == args.episode), None)
    if row is None:
        raise ValueError("Unknown episode")
    for field in ("decision", "start", "stop", "note"):
        value = getattr(args, field)
        if value is not None:
            row[field] = value
    validate(doc["episodes"], groups, True, allow_empty=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf8"
    ) as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    os.replace(f.name, path)


def execute(args):
    from . import cleaning as c

    cfg = json.loads(args.config.read_text())
    c.check(cfg["version"] == 1, "Expected config version 1")
    src = Path(args.dataset or cfg["dataset"]["root"]).expanduser().resolve()
    work = Path(args.output_dir or cfg["output_dir"]).expanduser().resolve()
    c.check(not work.is_relative_to(src), "Choose output outside the raw dataset")
    info, groups = c.read(src)
    cams = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    c.check(
        len(cams) == 2
        and set(cams) == {"observation.images." + k for k in cfg["dataset"]["cameras"]},
        "Unexpected camera keys",
    )
    for _, row, _ in groups.values():
        for key in cams:
            path = info["video_path"].format(
                video_key=key,
                chunk_index=int(row[f"videos/{key}/chunk_index"]),
                file_index=int(row[f"videos/{key}/file_index"]),
            )
            c.check((src / path).is_file(), f"Missing {path}")
    print(f"{src}: {len(groups)} episodes, {info['total_frames']} frames, {cams}")
    cmd = args.command
    if cmd == "check":
        from importlib.metadata import version

        import av

        av.codec.Codec("libx264", "w")
        print(
            "Python",
            sys.version.split()[0],
            "LeRobot",
            version("lerobot"),
            "PyAV",
            av.__version__,
        )
        return
    path = work / "review.json"
    c.check(not path.is_symlink(), "Manifest must not be a symlink")
    sig = c.fingerprint(src)
    args.manifest = path
    args.export = None
    args.preview = cmd == "preview" or getattr(args, "preview", False)
    dst = work / ("preview" if args.preview else "clean")
    c.check(not dst.is_symlink(), "Output must not be a symlink")
    if cmd in ("plan", "run") and not path.exists():
        work.mkdir(parents=True, exist_ok=True)
        c.process(args, src, info, groups, sig)
    doc = json.loads(path.read_text())
    c.check(
        doc["source_sha256"] == sig, "Source changed; select a new output directory"
    )
    rows = doc["episodes"]
    c.validate(rows, groups, True, allow_empty=True)
    if cmd == "review":
        update(path, doc, args, groups)
    if cmd in ("plan", "run", "status", "review"):
        print(path)
        for r in rows:
            print(
                f"{r['episode']:3} [{r['start']:4},{r['stop']:4}) / {r['frames']:4}  {r['decision']:8} {r['note']}"
            )
        pending = sum(r["decision"] == "review" for r in rows)
        print(f"Pending: {pending}/{len(rows)}")
        if cmd != "run" or pending:
            return
    if cmd == "verify" or (cmd == "run" and dst.exists()):
        saved = json.loads((dst / "review.json").read_text())
        c.validate(rows, groups, args.preview)
        kept = [r for r in rows if r["decision"] != "exclude"]
        for i, row in enumerate(kept):
            row["output_episode"] = i
        c.check(
            saved == dict(doc, preview=args.preview),
            "Export differs from current review; choose a new output directory",
        )
        c.verify(dst, groups, kept, cams)
    else:
        args.export = dst
        c.process(args, src, info, groups, sig)
    print(dst)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        execute(args)
    except (
        OSError,
        ValueError,
        KeyError,
        ImportError,
        AssertionError,
        TypeError,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
