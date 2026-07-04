"""Train YOLO26 object detection cho fruit ripeness (32 lớp).

Mặc định yolo26m. Chạy sanity (--sanity) 3 epoch để xác nhận pipeline trước,
rồi train full. RTX 3060 12GB: imgsz=640, batch=16 vừa; hạ nếu OOM.

Dùng:
    python detection/scripts/train.py --sanity          # thử 3 epoch
    python detection/scripts/train.py                    # train full
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description="Train YOLO26 detection fruit ripeness.")
    ap.add_argument("--data", default="detection/data.yaml")
    ap.add_argument("--model", default="yolo26m.pt",
                    help="Trọng số khởi đầu (detection, KHÔNG -cls)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--project", default="detection/runs")
    ap.add_argument("--name", default="fruit_det")
    ap.add_argument("--sanity", action="store_true",
                    help="Chạy nhanh 3 epoch để kiểm pipeline")
    a = ap.parse_args()

    data = Path(a.data).resolve()
    epochs = 3 if a.sanity else a.epochs
    name = a.name + ("_sanity" if a.sanity else "")
    print(f"[train] data={data} model={a.model} epochs={epochs} "
          f"imgsz={a.imgsz} batch={a.batch}")

    model = YOLO(a.model)
    model.train(
        data=str(data),
        epochs=epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        workers=a.workers,
        patience=a.patience,
        cos_lr=True,
        cache=False,
        save_period=10,
        project=a.project,
        name=name,
        exist_ok=True,
    )
    print(f"[train] xong. best.pt tại {a.project}/{name}/weights/best.pt")


if __name__ == "__main__":
    main()
