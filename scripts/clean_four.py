"""Run with the LeRobot 0.7 environment. Decisions apply only to the reviewed recordings."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from soarm101_pi05.cleaning import read, plan, validate, export, fingerprint, check

names = [
    "fixed_rack_random_tube_back_left_20261217_142805_20261217_142813",
    "fixed_rack_random_tube_back_right_20261217_151515_20261217_151518",
    "fixed_rack_random_tube_front_right_20261217_144959_20261217_145002",
    "trial_15_leftfront_rack_not_move_20261214_143640",
]
reject = {
    (0, 1): "全程静止",
    (0, 14): "插入失败，试管掉回桌面",
    (1, 5): "试管掉到架外",
    (1, 7): "开录时已夹持试管，缺少抓取过程",
    (2, 10): "试管留在桌面",
}
expected = [
    "ec3eed9a959deac363a4d1f350128ddb0bcc501bb71d0730cf012d990d61bd40",
    "36987dc90bebacf54a80924181689a23809600c05a2466241b6360b53c9ff130",
    "e152252295e62503bf5054fba4a63d74a62bb2290290592215868068c5a793e0",
    "434ddac3c538cd98a0cdf4261247144d6e5bea1f3e79e34e7f9e502cad7f4ace",
]


def run(base, dst):
    check(not dst.exists(), "Output already exists")
    sources, groups, rows, hashes = {}, {}, [], {}
    for z, name in enumerate(names):
        root = base / ("so101_tube_e2_" + name)
        check(not dst.is_relative_to(root.resolve()), "Output inside source")
        info, g = read(root)
        check(
            info["total_frames"] == [11219, 13099, 11539, 8970][z],
            "Unexpected recording",
        )
        hashes[root.name] = fingerprint(root)
        check(
            hashes[root.name] == expected[z], "Source changed. Review before exporting."
        )
        for r in plan(g):
            i = r["episode"]
            reason = reject.get((z, i))
            if not reason:
                for a, b in r["idle"]:
                    if a <= 18:
                        r["start"] = b - 15
                    if b >= r["frames"] - 16:
                        r["stop"] = a + 16
                # Reviewed long waits with brief servo jitter.
                if (z, i) == (0, 5):
                    r["stop"] = 748
                if (z, i) == (0, 2):
                    r["start"] = 65
                if (z, i) == (1, 9):
                    r["start"] = 149
                if (z, i) == (3, 9):
                    r["stop"] = 494
            j = len(rows)
            r.update(
                source=root.name,
                source_episode=i,
                episode=j,
                decision="exclude" if reason else "keep",
                note=reason or "",
            )
            rows.append(r)
            sources[j] = root
            groups[j] = g[i]
    validate(rows, groups, False)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        stage = Path(tmp) / "dataset"
        export(sources, stage, info, groups, rows)
        (stage / "review.json").write_text(
            json.dumps(
                dict(data_meta_sha256=hashes, episodes=rows),
                indent=2,
                ensure_ascii=False,
            )
        )
        stage.rename(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--base", type=Path, default=Path.home() / ".cache/huggingface/lerobot/local")
    args = parser.parse_args()
    run(args.base.resolve(), args.destination.resolve())
