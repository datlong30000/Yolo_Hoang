"""Group-aware re-split: no source image leaks across train/val/test.

- source identity = filename with leading augmentation prefixes stripped
- train: ALL images (original + augmented) of train-sources
- val/test: ONLY original images of held-out sources (no augmentation)
- 70/15/15 split of UNIQUE SOURCES per class, stratified, seed=42
- reads from dataset/{train,val,test}; writes to dataset_clean/ (dataset/ untouched)
- emits manifest.csv for independent audit
"""
import csv, random, re, shutil, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("/mnt/c/Users/PC/PROJECTS/Yolo/Hoang")
SRC = ROOT / "dataset"
DST = ROOT / "dataset_clean"
SPLITS_IN = ["train", "val", "test"]
RATIO = (0.70, 0.15, 0.15)
SEED = 42
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

AUG = re.compile(
    r'^(rotated_by_\d+_|saltandpepper_|translation_|vertical_flip_|'
    r'horizontal_flip_|blurred_|sharpened_|noise_|bright_|dark_)+',
    re.IGNORECASE,
)

def source_key(name: str) -> str:
    return AUG.sub("", name)

def is_aug(name: str) -> bool:
    return AUG.match(name) is not None

# 1) pool every physical image: class -> {filename: full_path}, dedupe by (class, filename)
pool = defaultdict(dict)
dups = []
for sp in SPLITS_IN:
    base = SRC / sp
    if not base.exists():
        continue
    for cls_dir in base.iterdir():
        if not cls_dir.is_dir():
            continue
        for f in cls_dir.iterdir():
            if f.suffix.lower() not in EXTS:
                continue
            d = pool[cls_dir.name]
            if f.name in d:
                dups.append((cls_dir.name, f.name, str(d[f.name]), str(f)))
            else:
                d[f.name] = f

if dups:
    print(f"WARNING: {len(dups)} duplicate filenames across input splits (kept first):")
    for c, n, a, b in dups[:10]:
        print(f"  {c}/{n}: {a} | {b}")

classes = sorted(pool)
rng = random.Random(SEED)

if DST.exists():
    print(f"Removing existing {DST} ...")
    shutil.rmtree(DST)

manifest = []
summary = []
for cls in classes:
    files = pool[cls]                       # filename -> path
    src_to_files = defaultdict(list)
    for fn, fp in files.items():
        src_to_files[source_key(fn)].append((fn, fp))

    sources = sorted(src_to_files)          # deterministic before shuffle
    rng.shuffle(sources)
    n = len(sources)
    n_tr = round(n * RATIO[0])
    n_va = round(n * RATIO[1])
    tr_src = set(sources[:n_tr])
    va_src = set(sources[n_tr:n_tr + n_va])
    te_src = set(sources[n_tr + n_va:])

    cnt = {"train": 0, "val": 0, "test": 0}
    for s in sources:
        if s in tr_src:
            split, only_original = "train", False
        elif s in va_src:
            split, only_original = "val", True
        else:
            split, only_original = "test", True
        out_dir = DST / split / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        for fn, fp in src_to_files[s]:
            aug = is_aug(fn)
            if only_original and aug:
                continue                    # val/test: originals only
            shutil.copy2(fp, out_dir / fn)
            cnt[split] += 1
            manifest.append([split, cls, fn, s, int(aug)])
    summary.append((cls, n, len(tr_src), len(va_src), len(te_src),
                     cnt["train"], cnt["val"], cnt["test"]))

with open(ROOT / "manifest.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["split", "class", "filename", "source_key", "is_aug"])
    w.writerows(manifest)

print("\n%-15s %7s %7s %6s %6s | %7s %6s %6s" %
      ("class", "nSrc", "trSrc", "vaSrc", "teSrc", "trImg", "vaImg", "teImg"))
for r in summary:
    print("%-15s %7d %7d %6d %6d | %7d %6d %6d" % r)
ts = sum(r[5] for r in summary); vs = sum(r[6] for r in summary); es = sum(r[7] for r in summary)
print(f"\nTOTAL images  train={ts}  val={vs}  test={es}  (manifest.csv written)")
