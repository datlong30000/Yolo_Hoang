"""Đánh giá model detection trên test set: mAP + per-class + hình.

Sinh mAP50, mAP50-95, precision, recall (tổng + per-class), confusion matrix,
PR curve (do ultralytics tự vẽ) và vài ảnh dự đoán mẫu.

LƯU Ý: test set của dataset gốc bị RÒ RỈ ~54% (bản augment của train lọt
sang test) — mAP đo được BỊ THỔI PHỒNG. Xem README mục Hạn chế.

Dùng:
    python detection/scripts/eval.py --model detection/runs/fruit_det/weights/best.pt
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description="Đánh giá detection: mAP + hình.")
    ap.add_argument("--model", default="detection/runs/fruit_det/weights/best.pt")
    ap.add_argument("--data", default="detection/data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--project", default="detection/runs")
    ap.add_argument("--name", default="eval_test")
    ap.add_argument("--device", default=None, help="cpu / 0 / None(auto)")
    a = ap.parse_args()

    model = YOLO(str(Path(a.model).resolve()))
    m = model.val(
        data=str(Path(a.data).resolve()),
        split="test",
        imgsz=a.imgsz,
        project=a.project,
        name=a.name,
        exist_ok=True,
        device=a.device,
        plots=True,
    )

    print("\n=== KẾT QUẢ TỔNG (test) ===")
    print(f"  mAP50-95 : {m.box.map:.4f}")
    print(f"  mAP50    : {m.box.map50:.4f}")
    print(f"  mAP75    : {m.box.map75:.4f}")
    print(f"  precision: {m.box.mp:.4f}")
    print(f"  recall   : {m.box.mr:.4f}")

    names = model.names
    print("\n=== mAP50-95 PER-CLASS ===")
    # m.box.maps: mAP50-95 mỗi lớp theo index lớp
    try:
        for i, ap50_95 in enumerate(m.box.maps):
            print(f"  {i:2d} {names.get(i, i):18s}: {ap50_95:.4f}")
    except Exception as e:
        print(f"  (không lấy được per-class: {e})")

    print(f"\n[eval] Hình lưu tại {a.project}/{a.name}/ "
          "(confusion_matrix.png, *_curve.png, val_batch*_pred.jpg)")
    print("[eval] LƯU Ý: test bị rò rỉ ~54% -> mAP bị thổi phồng (xem README).")


if __name__ == "__main__":
    main()
