"""Rebuild the three GitHub figures directly from the recorded history."""

from pathlib import Path
import json, math

root = Path(__file__).resolve().parent
out = root.parents[1] / "reports/round_02"
out.mkdir(parents=True, exist_ok=True)
r = json.loads((root / "results.json").read_text())
h = r["history"]
best = min(h, key=lambda d: d["val_loss"])
m = [json.loads(l) for l in (root / "metrics.jsonl").read_text().splitlines()]
assert best["step"] == r["best"] == 14000 and len(h) == 17 and m[-1]["step"] == 17650
ink, teal, blue = "#172e42", "#007d70", "#627b99"


def label(x, y, t, size=14, color=ink, anchor="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{t}</text>'


def box(x, y, w, height, c):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{height}" fill="{c}" rx="2"/>'


def save(name, title, body, height):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 {height}" width="840" height="{height}" font-family="Arial,sans-serif"><title>{title}</title>'
        + box(0, 0, 840, height, "#f7fafb")
        + label(24, 32, title, 20)
        + body
        + "</svg>"
    )
    (out / (name + ".svg")).write_text(svg)


def line(pts, c):
    return (
        '<polyline fill="none" stroke="'
        + c
        + '" stroke-width="2.6" stroke-linejoin="round" points="'
        + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        + '"/>'
    )


X = lambda t: 84 + t / 18000 * 715
Y = lambda v: 258 - (v - 0.007) * 29000
b = label(810, 31, "ROUND 02   /   17 evaluations", 13, blue, "end")
for i in range(7, 14):
    y = Y(i / 1000)
    b += box(84, y, 715, 1, "#d7e1e7") + label(
        72, y + 5, f"{i / 1000:.3f}", 13, blue, "end"
    )
for i in range(0, 19, 3):
    b += label(X(i * 1000), 288, str(i) + "k" if i else "0", 13, blue, "middle")
pts = [(X(a["step"]), Y(a["val_loss"])) for a in h]
b += line(pts, teal)
for x, y in pts:
    b += f'<circle cx="{x}" cy="{y}" r="4" fill="{teal}"/>'
x, y = pts[13]
b += (
    line([(x, y), (x, 135)], teal)
    + label(x, 107, "14,000 steps", 16, teal, "middle")
    + label(x, 126, "0.007017", 15, teal, "middle")
    + label(442, 310, "Optimizer steps", 13, blue, "middle")
)
save("validation_loss", "Validation loss  /  eight-group mean", b, 322)
b = label(510, 32, "Original gripper", 14, blue) + label(
    660, 32, "Replacement gripper", 14, teal
)
for i, slot in enumerate(["front left", "front right", "back left", "back right"]):
    y = 67 + 64 * i
    b += label(24, y + 19, slot.title(), 16)
    for j, (grp, c) in enumerate([("old", blue), ("new", teal)]):
        v = best["slots"][grp + "/" + slot]
        w = v * 50000
        b += box(150, y + 21 * j, w, 15, c) + label(
            160 + w, y + 13 + 21 * j, f"{v:.6f}", 13, c
        )
b += label(
    24,
    340,
    "Validation episodes per slot   /   Original  2     Replacement  1",
    14,
    blue,
)
save("gripper_comparison", "Step 14,000  /  validation loss by slot", b, 362)
b = ""
for i, (k, caption) in enumerate(
    [("loss", "Batch loss"), ("grad_norm", "Gradient norm"), ("lr", "Scheduled LR")]
):
    vals = [
        d[k]
        if i < 2
        else (
            5e-5 * (t + 1) / 1001
            if t < 1000
            else 5e-6 + 2.25e-5 * (1 + math.cos(math.pi * (t - 1000) / 19000))
        )
        for d in m
        for t in [d["step"] - 1]
    ]
    top = 58 + i * 113
    hi = max(vals)
    b += (
        label(24, top + 15, caption)
        + label(24, top + 37, "Max %.3g" % hi, 13, blue)
        + box(160, top + 84, 640, 1, "#cedbe1")
    )
    b += line(
        [
            (160 + d["step"] / 17650 * 640, top + 84 - v / hi * 84)
            for d, v in zip(m, vals)
        ],
        teal,
    )
for i in [0, 5000, 10000, 15000, 17650]:
    b += label(160 + i / 17650 * 640, 394, f"{i:,}", 13, blue, "middle")
save(
    "training_metrics",
    "Training  /  logged updates and configured learning rate",
    b,
    412,
)
