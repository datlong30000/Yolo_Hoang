"""Khảo sát dataset object-detection sau khi giải nén.

Tự nhận diện format (YOLO txt / COCO json / Pascal VOC xml), liệt kê số ảnh,
số lớp, TÊN LỚP chính xác, phân bố box theo lớp, và các split có sẵn.
KHÔNG sửa gì — chỉ đọc & in báo cáo để chốt cấu hình.

Dùng:
    python inspect_dataset.py --data detection/data
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_files(root, exts):
    return [p for p in root.rglob("*") if p.suffix.lower() in exts]


def read_yaml_names(p):
    """Đọc trường names trong data.yaml mà không cần pyyaml (parse thô)."""
    names = {}
    try:
        import yaml  # ultralytics kéo theo pyyaml
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        n = d.get("names")
        if isinstance(n, dict):
            names = {int(k): v for k, v in n.items()}
        elif isinstance(n, list):
            names = {i: v for i, v in enumerate(n)}
        return names, d
    except Exception:
        return names, None


def main():
    ap = argparse.ArgumentParser(description="Khảo sát dataset object detection.")
    ap.add_argument("--data", default="detection/data",
                    help="Thư mục gốc dataset (mặc định: detection/data)")
    root = Path(ap.parse_args().data).resolve()
    print(f"[inspect] root = {root}\n")
    if not root.exists() or not any(root.iterdir()):
        print("!! Thư mục trống hoặc không tồn tại. Hãy giải nén dataset Kaggle "
              "vào đây rồi chạy lại.")
        return

    # --- 1) cây thư mục cấp 1-2 ---
    print("=== Cây thư mục (2 cấp đầu) ===")
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if len(rel.parts) <= 2 and p.is_dir():
            print(f"  {rel}/")
    print()

    # --- 2) đếm ảnh + annotation ---
    imgs = find_files(root, IMG_EXT)
    txts = [p for p in root.rglob("*.txt") if p.name.lower() != "classes.txt"]
    jsons = find_files(root, {".json"})
    xmls = find_files(root, {".xml"})
    yamls = list(root.rglob("*.yaml")) + list(root.rglob("*.yml"))
    print("=== Thống kê file ===")
    print(f"  Ảnh:        {len(imgs)}")
    print(f"  .txt:       {len(txts)}   (nghi YOLO nếu nhiều)")
    print(f"  .json:      {len(jsons)}  (nghi COCO)")
    print(f"  .xml:       {len(xmls)}   (nghi Pascal VOC)")
    print(f"  .yaml/.yml: {len(yamls)}")
    print()

    # --- 3) đoán format ---
    fmt = "UNKNOWN"
    if yamls and txts:
        fmt = "YOLO (có data.yaml)"
    elif txts and len(txts) > len(jsons) + len(xmls):
        fmt = "YOLO (txt, có thể thiếu data.yaml)"
    elif jsons:
        fmt = "COCO (json)"
    elif xmls:
        fmt = "Pascal VOC (xml)"
    print(f"=== Format đoán: {fmt} ===\n")

    # --- 4) tên lớp + phân bố ---
    class_names = {}
    box_per_class = Counter()

    # 4a) từ data.yaml
    for y in yamls:
        names, raw = read_yaml_names(y)
        if names:
            class_names = names
            print(f"=== names từ {y.relative_to(root)} ===")
            for i, nm in sorted(class_names.items()):
                print(f"  {i}: {nm}")
            if raw:
                for k in ("train", "val", "test", "path", "nc"):
                    if k in raw:
                        print(f"  ({k}: {raw[k]})")
            print()
            break

    # 4b) từ classes.txt nếu có
    if not class_names:
        for ct in root.rglob("classes.txt"):
            lines = [l.strip() for l in ct.read_text().splitlines() if l.strip()]
            class_names = {i: n for i, n in enumerate(lines)}
            print(f"=== names từ {ct.relative_to(root)} ===")
            for i, nm in class_names.items():
                print(f"  {i}: {nm}")
            print()
            break

    # 4c) phân bố class id từ nhãn YOLO txt
    if txts:
        for t in txts:
            for line in t.read_text(errors="ignore").splitlines():
                parts = line.split()
                if parts and parts[0].lstrip("-").isdigit():
                    box_per_class[int(parts[0])] += 1
        if box_per_class:
            print("=== Phân bố box theo class id (từ nhãn YOLO) ===")
            for cid in sorted(box_per_class):
                nm = class_names.get(cid, "?")
                print(f"  id {cid:2d} ({nm}): {box_per_class[cid]} box")
            print(f"  Tổng box: {sum(box_per_class.values())}")
            print(f"  Số lớp xuất hiện: {len(box_per_class)}")
            print()

    # 4d) COCO json → categories
    if fmt.startswith("COCO") and jsons:
        for j in jsons[:3]:
            try:
                d = json.loads(j.read_text())
                if "categories" in d:
                    print(f"=== categories từ {j.relative_to(root)} ===")
                    for c in d["categories"]:
                        print(f"  {c.get('id')}: {c.get('name')}")
                    print(f"  #images: {len(d.get('images', []))}, "
                          f"#annotations: {len(d.get('annotations', []))}")
                    print()
            except Exception as e:
                print(f"  (không đọc được {j.name}: {e})")

    # --- 5) phát hiện split ---
    print("=== Split phát hiện qua tên thư mục ===")
    split_hits = defaultdict(int)
    for p in imgs:
        low = str(p.relative_to(root)).lower()
        for s in ("train", "valid", "val", "test"):
            if f"/{s}/" in low.replace("\\", "/") or low.startswith(s + "/"):
                split_hits[s] += 1
    if split_hits:
        for s, n in sorted(split_hits.items()):
            print(f"  {s}: {n} ảnh")
    else:
        print("  (không thấy train/val/test rõ ràng — sẽ cần tự tách)")
    print()

    print("=== GỢI Ý BƯỚC TIẾP ===")
    print("  1. Xem tên lớp ở trên → chốt map (loại quả + tình trạng) cho UI.")
    print("  2. Chạy prepare_data.py để chuẩn hoá + sinh detection/data.yaml.")


if __name__ == "__main__":
    main()
