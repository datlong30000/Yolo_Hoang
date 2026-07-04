"""Chuẩn hoá dataset detection + kiểm tra rò rỉ (leakage) + sinh data.yaml.

Dataset Roboflow đã ở YOLO format (train/valid/test + labels). Việc cần:
  1. Kiểm leakage: README ghi mỗi ảnh gốc bị augment 3 bản (xoay/sáng) ->
     phải chắc bản augment của train KHÔNG lọt sang valid/test. Dùng md5
     (trùng byte) + perceptual hash dHash (gần-trùng, Hamming<=THRESH).
  2. Sinh detection/data.yaml với đường dẫn TUYỆT ĐỐI (yolo đọc chắc chắn).

Dùng:
    python prepare_data.py --src object_detection_data --out detection/data.yaml
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
THRESH = 5   # Hamming <= 5 -> coi là gần-trùng (giống pipeline classification)


def imgs_in(d):
    d = Path(d)
    return [p for p in d.rglob("*") if p.suffix.lower() in IMG_EXT] if d.exists() else []


def dhash64(path):
    try:
        with Image.open(path) as im:
            g = im.convert("L").resize((9, 8), Image.BILINEAR)
        a = np.asarray(g, dtype=np.int16)
        bits = (a[:, 1:] > a[:, :-1]).flatten()
        v = 0
        for b in bits:
            v = (v << 1) | int(b)
        return v
    except Exception:
        return None


def hamming_leak(train_hashes, other_hashes, thresh=THRESH):
    """Đếm số ảnh 'other' có 1 ảnh train trong khoảng Hamming <= thresh."""
    tr = np.array([h for h in train_hashes if h is not None], dtype=np.uint64)
    ot = np.array([h for h in other_hashes if h is not None], dtype=np.uint64)
    if len(tr) == 0 or len(ot) == 0:
        return 0
    TB = tr.view(np.uint8).reshape(len(tr), 8)
    OB = ot.view(np.uint8).reshape(len(ot), 8)
    leak = 0
    for i0 in range(0, len(ot), 128):
        blk = OB[i0:i0 + 128]
        xor = np.bitwise_xor(blk[:, None, :], TB[None, :, :])   # (blk, ntr, 8)
        dist = np.unpackbits(xor, axis=2).sum(axis=2)           # (blk, ntr)
        leak += int((dist.min(axis=1) <= thresh).sum())
    return leak


def main():
    ap = argparse.ArgumentParser(description="Chuẩn hoá + verify leak + sinh data.yaml.")
    ap.add_argument("--src", default="object_detection_data",
                    help="Thư mục dataset gốc (train/ valid/ test/)")
    ap.add_argument("--out", default="detection/data.yaml",
                    help="File data.yaml xuất ra")
    ap.add_argument("--skip-leak", action="store_true",
                    help="Bỏ qua kiểm leakage (nhanh)")
    a = ap.parse_args()
    SRC = Path(a.src).resolve()
    OUT = Path(a.out).resolve()
    OUT.parent.mkdir(parents=True, exist_ok=True)

    # đọc names từ data.yaml gốc
    import yaml
    raw = yaml.safe_load((SRC / "data.yaml").read_text(encoding="utf-8"))
    names = raw["names"]
    print(f"[prepare] src={SRC}\n[prepare] {len(names)} lớp")

    tr_dir = SRC / "train" / "images"
    va_dir = SRC / "valid" / "images"
    te_dir = SRC / "test" / "images"
    tr, va, te = imgs_in(tr_dir), imgs_in(va_dir), imgs_in(te_dir)
    print(f"[prepare] ảnh: train={len(tr)} valid={len(va)} test={len(te)}")

    if not a.skip_leak:
        print("\n=== KIỂM LEAKAGE (train vs valid/test) ===")
        with ThreadPoolExecutor(max_workers=16) as ex:
            h_tr = list(ex.map(dhash64, tr))
            h_va = list(ex.map(dhash64, va))
            h_te = list(ex.map(dhash64, te))
        # md5 trùng byte
        import hashlib
        def md5set(paths):
            s = {}
            for p in paths:
                s.setdefault(hashlib.md5(p.read_bytes()).hexdigest(), p)
            return s
        m_tr = set(md5set(tr))
        md5_va = len(m_tr & set(md5set(va)))
        md5_te = len(m_tr & set(md5set(te)))
        near_va = hamming_leak(h_tr, h_va)
        near_te = hamming_leak(h_tr, h_te)
        print(f"  md5 trùng train∩valid : {md5_va}  (nên = 0)")
        print(f"  md5 trùng train∩test  : {md5_te}  (nên = 0)")
        print(f"  gần-trùng (Hamming<={THRESH}) train~valid: {near_va}/{len(va)}")
        print(f"  gần-trùng (Hamming<={THRESH}) train~test : {near_te}/{len(te)}")
        if near_te > len(te) * 0.05 or md5_te > 0:
            print("  ⚠️ CẢNH BÁO: có dấu hiệu rò rỉ đáng kể sang test — cân nhắc "
                  "chia lại (group theo ảnh gốc) trước khi tin mAP.")
        else:
            print("  ✅ Không thấy rò rỉ đáng kể sang test.")

    # sinh data.yaml đường dẫn tuyệt đối
    lines = [
        f"# Sinh tự động bởi prepare_data.py từ {SRC.name}",
        f"path: {SRC.as_posix()}",
        "train: train/images",
        "val: valid/images",
        "test: test/images",
        f"nc: {len(names)}",
        f"names: {names}",
        "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[prepare] Đã ghi {OUT}")
    print("[prepare] Bước tiếp: python detection/scripts/train.py")


if __name__ == "__main__":
    main()
