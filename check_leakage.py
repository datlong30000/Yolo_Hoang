import argparse, re, collections
from pathlib import Path

ap = argparse.ArgumentParser(
    description="Đo rò rỉ source-image giữa train/val/test của 1 thư mục dataset.")
ap.add_argument("--data", default="dataset",
                help="Thư mục dataset chứa train/ val/ test/ (mặc định: ./dataset)")
ROOT = Path(ap.parse_args().data).resolve()
SPLITS = ["train", "val", "test"]
print(f"[check_leakage] data = {ROOT}")

# strip stacked augmentation prefixes to recover the source-image identity
AUG = re.compile(
    r'^(rotated_by_\d+_|saltandpepper_|translation_|vertical_flip_|'
    r'horizontal_flip_|blurred_|sharpened_|noise_|bright_|dark_)+',
    re.IGNORECASE,
)

# 1) enumerate every distinct prefix actually present
prefixes = collections.Counter()
for sp in SPLITS:
    for cls in (ROOT / sp).iterdir():
        if not cls.is_dir():
            continue
        for f in cls.iterdir():
            m = AUG.match(f.name)
            prefixes[m.group(0) if m else "<original/none>"] += 1
print("=== prefixes found (count) ===")
for p, c in prefixes.most_common():
    print(f"  {p!r}: {c}")

def source_key(name: str) -> str:
    return AUG.sub("", name)

# 2) per-class source-identity sets per split
src = {sp: collections.defaultdict(set) for sp in SPLITS}
for sp in SPLITS:
    for cls in sorted((ROOT / sp).iterdir()):
        if not cls.is_dir():
            continue
        for f in cls.iterdir():
            src[sp][cls.name].add(source_key(f.name))

classes = sorted(src["train"].keys())
print("\n=== leakage: shared SOURCE images across splits (per class) ===")
tot_tv = tot_tt = tot_vt = 0
for c in classes:
    tr, va, te = src["train"][c], src["val"][c], src["test"][c]
    tv, tt, vt = len(tr & va), len(tr & te), len(va & te)
    tot_tv += tv; tot_tt += tt; tot_vt += vt
    print(f"  {c:16s} | uniq tr/va/te = {len(tr)}/{len(va)}/{len(te)} "
          f"| train∩val={tv}  train∩test={tt}  val∩test={vt}")
print(f"\nTOTAL  train∩val={tot_tv}  train∩test={tot_tt}  val∩test={tot_vt}")
