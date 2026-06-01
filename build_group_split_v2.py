"""Leak-proof group-aware re-split (v2).

A "group" = connected component over THREE edge types within a class:
  1. same source_key  (filename with ALL augmentation prefixes stripped,
     incl. the previously-missed `aug_<n>_` family used by unripe classes)
  2. identical file bytes (md5)            -> exact duplicates
  3. perceptual near-duplicate (dHash, Hamming <= THRESH) -> burst frames /
     un-enumerated augmentations
Every group is assigned ENTIRELY to one split (70/15/15 of groups per class).
train: all images of its groups (orig+aug). val/test: ONLY non-augmented
originals of their groups. All images written as RGB. dataset/ untouched.
Self-verifies with hard asserts; writes manifest2.csv.
"""
import argparse, csv, hashlib, random, re, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser(
    description="Tạo split sạch chống rò rỉ (group-aware) từ dataset gốc.")
ap.add_argument("--src", default="dataset",
                help="Dataset GỐC chứa train/ val/ test/ (mặc định: ./dataset)")
ap.add_argument("--dst", default="dataset_clean2",
                help="Thư mục xuất split SẠCH (mặc định: ./dataset_clean2)")
ap.add_argument("--manifest", default="manifest2.csv",
                help="File manifest xuất ra (mặc định: ./manifest2.csv)")
_a = ap.parse_args()
SRC = Path(_a.src).resolve()
DST = Path(_a.dst).resolve()
MANIFEST = Path(_a.manifest).resolve()
print(f"[build] src={SRC}\n[build] dst={DST}\n[build] manifest={MANIFEST}")
SPLITS_IN = ["train", "val", "test"]
RATIO = (0.70, 0.15, 0.15)
SEED = 42
THRESH = 5                      # max dHash Hamming distance for "near-duplicate"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

AUG = re.compile(
    r'^(rotated_by_\d+_|saltandpepper_|translation_|vertical_flip_|'
    r'horizontal_flip_|blurred_|sharpened_|noise_|bright_|dark_|aug_\d+_)+',
    re.IGNORECASE,
)
source_key = lambda n: AUG.sub("", n)
is_aug = lambda n: AUG.match(n) is not None


def dhash64(path: Path) -> int:
    with Image.open(path) as im:
        g = im.convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class UF:
    def __init__(self): self.p = {}
    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb: self.p[ra] = rb


# 1) pool unique physical files per class
pool = defaultdict(dict)
for sp in SPLITS_IN:
    base = SRC / sp
    if not base.exists():
        continue
    for cls in base.iterdir():
        if cls.is_dir():
            for f in cls.iterdir():
                if f.suffix.lower() in EXTS:
                    pool[cls.name].setdefault(f.name, f)

classes = sorted(pool)
print(f"classes={len(classes)}  total_files={sum(len(v) for v in pool.values())}")

rng = random.Random(SEED)
if DST.exists():
    import shutil
    print(f"removing {DST}"); shutil.rmtree(DST)

manifest, summary = [], []
for cls in classes:
    items = list(pool[cls].items())                       # [(fname, path)]
    names = [n for n, _ in items]
    paths = [p for _, p in items]

    with ThreadPoolExecutor(max_workers=16) as ex:
        hashes = list(ex.map(dhash64, paths))
        md5s = list(ex.map(md5, paths))

    uf = UF()
    for n in names:
        uf.find(n)
    # edge: same source_key
    by_src = defaultdict(list)
    for n in names:
        by_src[source_key(n)].append(n)
    for g in by_src.values():
        for x in g[1:]:
            uf.union(g[0], x)
    # edge: identical bytes
    by_md5 = defaultdict(list)
    for n, m in zip(names, md5s):
        by_md5[m].append(n)
    for g in by_md5.values():
        for x in g[1:]:
            uf.union(g[0], x)
    # edge: perceptual near-duplicate (block-wise Hamming on dHash)
    H = np.array(hashes, dtype=np.uint64)
    B = H.view(np.uint8).reshape(len(H), 8)
    nn = len(H)
    for i0 in range(0, nn, 256):
        i1 = min(i0 + 256, nn)
        xor = np.bitwise_xor(B[i0:i1, None, :], B[None, :, :])      # (blk,nn,8)
        dist = np.unpackbits(xor, axis=2).sum(axis=2)               # (blk,nn)
        for bi in range(i1 - i0):
            for j in np.where(dist[bi] <= THRESH)[0]:
                if j > i0 + bi:
                    uf.union(names[i0 + bi], names[int(j)])

    comp = defaultdict(list)
    for n in names:
        comp[uf.find(n)].append(n)
    groups = list(comp.values())
    rng.shuffle(groups)
    ng = len(groups)
    # greedy balance by IMAGE count (not group count): assign each group
    # (largest first) to the split currently furthest below its target share.
    total_imgs = sum(len(g) for g in groups)
    target = {"train": RATIO[0] * total_imgs,
              "val": RATIO[1] * total_imgs,
              "test": RATIO[2] * total_imgs}
    cur = {"train": 0, "val": 0, "test": 0}
    assign = {}
    for g in sorted(groups, key=len, reverse=True):
        s = max(("train", "val", "test"),
                key=lambda k: (target[k] - cur[k]) / max(target[k], 1))
        cur[s] += len(g)
        for n in g:
            assign[n] = s

    pmap = dict(items); hmap = dict(zip(names, hashes)); mmap = dict(zip(names, md5s))
    cnt = {"train": 0, "val": 0, "test": 0}
    seen_md5 = set()
    for n in names:
        sp = assign[n]
        aug = is_aug(n)
        if sp in ("val", "test") and aug:
            continue                                  # held-out: originals only
        if mmap[n] in seen_md5:
            continue                                  # drop exact dup copies
        seen_md5.add(mmap[n])
        out = DST / sp / cls
        out.mkdir(parents=True, exist_ok=True)
        src = pmap[n]
        with Image.open(src) as im:
            if im.mode != "RGB":
                im.convert("RGB").save(out / n)
            else:
                import shutil
                shutil.copy2(src, out / n)
        cnt[sp] += 1
        manifest.append([sp, cls, n, source_key(n), int(aug),
                         mmap[n], format(hmap[n], "016x"), uf.find(n)])
    summary.append((cls, ng, cnt["train"], cnt["val"], cnt["test"]))

with open(MANIFEST, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["split", "class", "filename", "source_key", "is_aug",
                "md5", "dhash", "group"])
    w.writerows(manifest)

print("\n%-15s %7s | %7s %6s %6s" % ("class", "groups", "train", "val", "test"))
for r in summary:
    print("%-15s %7d | %7d %6d %6d" % r)
TR = sum(r[2] for r in summary); VA = sum(r[3] for r in summary); TE = sum(r[4] for r in summary)
print(f"\nTOTAL  train={TR}  val={VA}  test={TE}")

# ---- hard self-verification -------------------------------------------------
print("\n=== SELF-VERIFY ===")
rows = manifest
g_split = defaultdict(set); m_split = defaultdict(set)
va_te_aug = 0
for sp, cls, n, sk, aug, m, dh, gid in rows:
    g_split[(cls, gid)].add(sp)
    m_split[(cls, m)].add(sp)
    if sp in ("val", "test") and aug:
        va_te_aug += 1
bad_g = {k: v for k, v in g_split.items() if len(v) > 1}
bad_m = {k: v for k, v in m_split.items() if len(v) > 1}
print(f"groups spanning >1 split : {len(bad_g)}  (must be 0)")
print(f"md5 spanning >1 split    : {len(bad_m)}  (must be 0)")
print(f"augmented imgs in val/test: {va_te_aug}  (must be 0)")
assert not bad_g and not bad_m and va_te_aug == 0, "SELF-VERIFY FAILED"
print("SELF-VERIFY PASSED  (manifest2.csv written)")
