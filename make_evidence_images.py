"""Sinh 2 ảnh bằng chứng rò rỉ của dataset gốc — phong cách SẠCH, ít chữ.
Giải thích nằm ở report.md (Hình 1, Hình 2); ảnh chỉ giữ nhãn tối thiểu."""
import argparse, re
from pathlib import Path
from collections import defaultdict

from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser(description="Sinh 2 ảnh bằng chứng rò rỉ dataset gốc.")
ap.add_argument("--src", default="dataset",
                help="Dataset GỐC chứa train/ test/ (mặc định: ./dataset)")
ap.add_argument("--out", default="handover/evidence/01_before_preprocessing",
                help="Thư mục xuất ảnh bằng chứng")
_a = ap.parse_args()
SRC = Path(_a.src).resolve()
OUT = Path(_a.out).resolve()
OUT.mkdir(parents=True, exist_ok=True)
print(f"[evidence] src={SRC}\n[evidence] out={OUT}")

AUG = re.compile(r'^(rotated_by_\d+_|saltandpepper_|translation_|'
                 r'vertical_flip_)+', re.I)
src_key = lambda n: AUG.sub("", n)


def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def tile(path, label, sz=340, lab_h=46):
    """Ảnh vuông sz + 1 dải nhãn ngắn, chữ to, ở dưới."""
    im = Image.open(path).convert("RGB")
    im.thumbnail((sz, sz))
    c = Image.new("RGB", (sz, sz + lab_h), "white")
    c.paste(im, ((sz - im.width) // 2, (sz - im.height) // 2))
    d = ImageDraw.Draw(c)
    d.rectangle([0, sz, sz, sz + lab_h], fill=(245, 245, 245))
    f = font(22)
    w = d.textlength(label, font=f)
    d.text(((sz - w) / 2, sz + (lab_h - 24) / 2), label, fill="black", font=f)
    return c


CLS = "freshapples"
tr = defaultdict(list)
for f in (SRC / "train" / CLS).iterdir():
    tr[src_key(f.name)].append(f)
te = defaultdict(list)
for f in (SRC / "test" / CLS).iterdir():
    te[src_key(f.name)].append(f)

key = sorted(set(tr) & set(te))[0]
tr_file = sorted(tr[key])[len(tr[key]) // 2]
te_file = sorted(te[key])[len(te[key]) // 2]

# Hình 1: chỉ 2 ảnh + nhãn TRAIN / TEST (không banner, không chữ thừa)
a = tile(tr_file, "TRAIN")
b = tile(te_file, "TEST")
g = 24
img = Image.new("RGB", (a.width + b.width + g * 3, a.height + g * 2), "white")
img.paste(a, (g, g))
img.paste(b, (a.width + g * 2, g))
img.save(OUT / "proof_leakage_same_source_train_test.png")
print("saved proof_leakage_same_source_train_test.png")

# Hình 2: lưới 3x3 ảnh gốc + 8 augment. Quét CẢ train/val/test để gom đủ
# 9 bản của cùng source (figure minh hoạ "1 ảnh -> 9 bản").
fam_files = list(tr[key]) + list(te[key])
va_dir = SRC / "val" / CLS
if va_dir.is_dir():
    fam_files += [f for f in va_dir.iterdir() if src_key(f.name) == key]
fam = {}
for f in fam_files:
    m = AUG.match(f.name)
    fam[m.group(0)[:-1] if m else "original"] = f
order = ["original", "rotated_by_15", "rotated_by_30", "rotated_by_45",
         "rotated_by_60", "rotated_by_75", "saltandpepper",
         "translation", "vertical_flip"]
items = [(k.replace("rotated_by_", "rot "), fam[k]) for k in order if k in fam]
cols, tw = 3, 300
rows = (len(items) + cols - 1) // cols
grid = Image.new("RGB", (cols * tw + (cols + 1) * g,
                         rows * (tw + 46) + (rows + 1) * g), "white")
for i, (lab, f) in enumerate(items):
    t = tile(f, lab, sz=tw)
    x = g + (i % cols) * (tw + g)
    y = g + (i // cols) * (tw + 46 + g)
    grid.paste(t, (x, y))
grid.save(OUT / "proof_augmentation_x8_family.png")
print("saved proof_augmentation_x8_family.png ->", len(items), "ô")
