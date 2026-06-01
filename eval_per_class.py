"""Per-class evaluation on the clean held-out test set, with 95% CI.

CPU inference (does not contend with the running training job).
Wilson score interval is used because per-class supports are small (~30-50).
"""
import math
import sys
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO

MODEL = sys.argv[1] if len(sys.argv) > 1 else "/tmp/best_preview.pt"
TEST = Path("/mnt/c/Users/PC/PROJECTS/Yolo/Hoang/dataset_clean2/test")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


model = YOLO(MODEL)
names = model.names                       # idx -> class name
classes = sorted(p.name for p in TEST.iterdir() if p.is_dir())

per = {c: [0, 0] for c in classes}        # class -> [correct, total]
conf = defaultdict(int)                    # (true, pred) -> count

for c in classes:
    imgs = [p for p in (TEST / c).iterdir() if p.suffix.lower() in EXTS]
    for i in range(0, len(imgs), 64):
        batch = [str(p) for p in imgs[i:i + 64]]
        for r in model.predict(batch, device="cpu", imgsz=384,
                                verbose=False):
            pred = names[int(r.probs.top1)]
            per[c][1] += 1
            per[c][0] += (pred == c)
            conf[(c, pred)] += 1

tot_k = sum(v[0] for v in per.values())
tot_n = sum(v[1] for v in per.values())
macro = sum(v[0] / v[1] for v in per.values() if v[1]) / len(classes)

print(f"\nMODEL: {MODEL}")
print(f"{'class':16s} {'n':>4s} {'acc':>7s}  {'95% CI (Wilson)':>18s}")
print("-" * 52)
for c in classes:
    k, n = per[c]
    lo, hi = wilson(k, n)
    tag = "  <-- low confidence" if n < 60 else ""
    print(f"{c:16s} {n:4d} {k/n:7.3f}  [{lo:.3f}, {hi:.3f}]{tag}")
print("-" * 52)
lo, hi = wilson(tot_k, tot_n)
print(f"{'OVERALL (micro)':16s} {tot_n:4d} {tot_k/tot_n:7.3f}  [{lo:.3f}, {hi:.3f}]")
print(f"{'MACRO avg':16s} {'':4s} {macro:7.3f}")

print("\nMisclassifications (true -> pred : count):")
for (t, p), n in sorted(conf.items(), key=lambda x: -x[1]):
    if t != p:
        print(f"  {t:16s} -> {p:16s} : {n}")
