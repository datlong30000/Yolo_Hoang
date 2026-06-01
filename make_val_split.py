import random, shutil
from pathlib import Path

ROOT = Path("/mnt/c/Users/PC/PROJECTS/Yolo/Hoang/dataset")
TRAIN, VAL = ROOT / "train", ROOT / "val"
VAL_FRAC, SEED = 0.15, 42
random.seed(SEED)

exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
moved_total = 0
for cls_dir in sorted(p for p in TRAIN.iterdir() if p.is_dir()):
    imgs = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in exts)
    random.shuffle(imgs)
    n_val = round(len(imgs) * VAL_FRAC)
    dst = VAL / cls_dir.name
    dst.mkdir(parents=True, exist_ok=True)
    for p in imgs[:n_val]:
        shutil.move(str(p), str(dst / p.name))
    moved_total += n_val
    print(f"{cls_dir.name}: train={len(imgs)-n_val} val={n_val}")

print(f"\nTotal moved to val: {moved_total}")
