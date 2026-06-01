"""Re-prove the clean split is leak-free, from manifest2.csv + filesystem.
Writes a human-readable evidence file."""
import argparse, csv, hashlib
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser(
    description="Chứng minh lại split sạch không rò rỉ (từ manifest + filesystem).")
ap.add_argument("--data", default="dataset_clean2",
                help="Thư mục split sạch (mặc định: ./dataset_clean2)")
ap.add_argument("--manifest", default="manifest2.csv",
                help="Manifest của split sạch (mặc định: ./manifest2.csv)")
ap.add_argument("--out", default="clean_split_verification.txt",
                help="File bằng chứng xuất ra (mặc định: ./clean_split_verification.txt)")
_a = ap.parse_args()
CLEAN = Path(_a.data).resolve()
OUT = Path(_a.out).resolve()
OUT.parent.mkdir(parents=True, exist_ok=True)
print(f"[verify] data={CLEAN}\n[verify] manifest={_a.manifest}\n[verify] out={OUT}")

rows = list(csv.DictReader(open(Path(_a.manifest).resolve())))
g_split = defaultdict(set)      # (class,group) -> {splits}
m_split = defaultdict(set)      # (class,md5)   -> {splits}
va_te_aug = 0
cnt = defaultdict(lambda: defaultdict(int))
for r in rows:
    g_split[(r["class"], r["group"])].add(r["split"])
    m_split[(r["class"], r["md5"])].add(r["split"])
    if r["split"] in ("val", "test") and r["is_aug"] == "1":
        va_te_aug += 1
    cnt[r["class"]][r["split"]] += 1

bad_g = sum(len(v) > 1 for v in g_split.values())
bad_m = sum(len(v) > 1 for v in m_split.values())

# reconcile manifest <-> filesystem (every row -> existing file; counts match).
# NOTE: manifest md5 = hash of the ORIGINAL source bytes (used for grouping).
# The build intentionally re-encodes non-RGB images to RGB, so on-disk bytes
# may differ from manifest md5 by design -> we do NOT re-hash disk files here.
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
missing = 0
for r in rows:
    if not (CLEAN / r["split"] / r["class"] / r["filename"]).exists():
        missing += 1
on_disk = sum(1 for p in CLEAN.rglob("*")
              if p.is_file() and p.suffix.lower() in IMG_EXT)
mism = abs(on_disk - len(rows)) + missing

L = []
L.append("KIEM CHUNG SPLIT SACH — dataset_clean2 (sau tien xu ly)")
L.append("Tinh lai tu manifest2.csv + doc lai file tren dia")
L.append("=" * 60)
L.append(f"Tong so anh trong manifest:            {len(rows)}")
L.append(f"So 'nhom anh' (group) tong cong:       {len(g_split)}")
L.append("")
L.append("--- 3 BAT BIEN PHAI THOA (chong ro ri) ---")
L.append(f"[1] Nhom (group) nam o >1 split:        {bad_g}   (phai = 0)")
L.append(f"[2] md5 (anh trung byte) o >1 split:    {bad_m}   (phai = 0)")
L.append(f"[3] Anh augment lot vao val/test:       {va_te_aug}   (phai = 0)")
L.append(f"[4] Manifest <-> file tren dia lech:    {mism}   (phai = 0)")
L.append("    (md5 manifest = md5 anh GOC dung de gom nhom; build co y")
L.append("     re-encode anh non-RGB sang RGB nen khong so byte tren dia)")
ok = (bad_g == 0 and bad_m == 0 and va_te_aug == 0 and mism == 0)
L.append("")
L.append("KET LUAN: " + ("PASS — KHONG RO RI" if ok else "FAIL"))
L.append("")
L.append("--- So anh moi lop / split ---")
L.append(f"{'class':16s} {'train':>7s} {'val':>5s} {'test':>5s}")
tot = defaultdict(int)
for c in sorted(cnt):
    s = cnt[c]
    L.append(f"{c:16s} {s['train']:7d} {s['val']:5d} {s['test']:5d}")
    for k in s:
        tot[k] += s[k]
L.append(f"{'TONG':16s} {tot['train']:7d} {tot['val']:5d} {tot['test']:5d}")
OUT.write_text("\n".join(L) + "\n")
print("\n".join(L))
