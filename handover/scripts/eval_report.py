"""Final evaluation on the clean held-out test set + report figures.

CPU inference. Produces, under report_assets/:
  - test_metrics.txt            per-class accuracy + Wilson 95% CI
  - per_class_accuracy.png      bar chart with CI error bars
  - test_confusion_matrix.png   confusion matrix on the clean TEST set
"""
import argparse, math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

ap = argparse.ArgumentParser(
    description="Đánh giá model trên tập test sạch (CPU) + sinh hình metric.")
ap.add_argument("--model", default="model/best.pt",
                help="Đường dẫn model .pt (mặc định: ./model/best.pt)")
ap.add_argument("--data", default="dataset_clean2",
                help="Thư mục split sạch chứa test/ (mặc định: ./dataset_clean2)")
ap.add_argument("--out", default="report_assets",
                help="Thư mục xuất hình/metric (mặc định: ./report_assets)")
ap.add_argument("--imgsz", type=int, default=384)
_a = ap.parse_args()
MODEL = str(Path(_a.model).resolve())
TEST = Path(_a.data).resolve() / "test"
OUT = Path(_a.out).resolve()
OUT.mkdir(parents=True, exist_ok=True)
IMGSZ = _a.imgsz
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
print(f"[eval] model={MODEL}\n[eval] test={TEST}\n[eval] out={OUT}")


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


model = YOLO(MODEL)
names = model.names
classes = sorted(p.name for p in TEST.iterdir() if p.is_dir())
idx = {c: i for i, c in enumerate(classes)}

per = {c: [0, 0] for c in classes}
M = np.zeros((len(classes), len(classes)), dtype=int)

for c in classes:
    imgs = [p for p in (TEST / c).iterdir() if p.suffix.lower() in EXTS]
    for i in range(0, len(imgs), 64):
        batch = [str(p) for p in imgs[i:i + 64]]
        for r in model.predict(batch, device="cpu", imgsz=IMGSZ, verbose=False):
            pred = names[int(r.probs.top1)]
            per[c][1] += 1
            per[c][0] += (pred == c)
            M[idx[c], idx[pred]] += 1

tot_k = sum(v[0] for v in per.values())
tot_n = sum(v[1] for v in per.values())
macro = sum(v[0] / v[1] for v in per.values()) / len(classes)
o_lo, o_hi = wilson(tot_k, tot_n)

lines = ["Clean held-out TEST evaluation (model: best.pt, split: dataset_clean2)",
         "=" * 66,
         f"{'class':16s} {'n':>4s} {'acc':>7s}   95% CI (Wilson)"]
for c in classes:
    k, n = per[c]
    lo, hi = wilson(k, n)
    lines.append(f"{c:16s} {n:4d} {k/n:7.3f}   [{lo:.3f}, {hi:.3f}]")
lines += ["-" * 66,
          f"{'OVERALL (micro)':16s} {tot_n:4d} {tot_k/tot_n:7.3f}   [{o_lo:.3f}, {o_hi:.3f}]",
          f"{'MACRO average':16s} {'':4s} {macro:7.3f}"]
txt = "\n".join(lines)
(OUT / "test_metrics.txt").write_text(txt + "\n")
print(txt)

# --- per-class accuracy bar chart with Wilson CI ---
accs = [per[c][0] / per[c][1] for c in classes]
los = [wilson(*per[c][::-1] if False else (per[c][0], per[c][1]))[0] for c in classes]
his = [wilson(per[c][0], per[c][1])[1] for c in classes]
err_lo = [max(0.0, a - l) for a, l in zip(accs, los)]
err_hi = [max(0.0, h - a) for a, h in zip(accs, his)]
fig, ax = plt.subplots(figsize=(11, 5))
x = np.arange(len(classes))
ax.bar(x, accs, color="#4C9BE8")
ax.errorbar(x, accs, yerr=[err_lo, err_hi], fmt="none", ecolor="black",
            capsize=4, lw=1.2)
for i, c in enumerate(classes):
    ax.text(i, accs[i] + 0.005, f"{accs[i]*100:.1f}%\n(n={per[c][1]})",
            ha="center", va="bottom", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(classes, rotation=30, ha="right")
ax.set_ylim(0.6, 1.05); ax.set_ylabel("Accuracy")
ax.set_title("Per-class accuracy on clean held-out test (95% Wilson CI)")
ax.axhline(tot_k / tot_n, color="red", ls="--", lw=1,
           label=f"overall {tot_k/tot_n*100:.1f}%")
ax.legend(); fig.tight_layout()
fig.savefig(OUT / "per_class_accuracy.png", dpi=130); plt.close(fig)

# --- confusion matrix on clean test ---
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(M, cmap="Blues")
ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(classes, fontsize=8)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title("Confusion matrix - clean held-out test")
for i in range(len(classes)):
    for j in range(len(classes)):
        if M[i, j]:
            ax.text(j, i, M[i, j], ha="center", va="center",
                    color="white" if M[i, j] > M.max() / 2 else "black",
                    fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "test_confusion_matrix.png", dpi=130); plt.close(fig)
print(f"\nSaved figures to {OUT}")
