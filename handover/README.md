# README — Bắt đầu nhanh

Dự án **phân loại độ tươi trái cây** (9 lớp: {táo,chuối,cam} × {tươi,hỏng,
chưa chín}) bằng **YOLO26-cls**.

File này chỉ để **bắt đầu nhanh**. Mọi giải thích chi tiết (vấn đề dữ liệu,
tham số, kết quả, hạn chế) nằm trong **`report.md`** — đọc file đó để hiểu
đầy đủ.

> ⚠️ Một câu cần biết trước: con số **99.4%** là thật và đã kiểm chứng
> không rò rỉ, NHƯNG dataset gốc rất hẹp nên chỉ đúng trong phân phối của
> chính nó — đủ để nộp bài, chưa đủ để triển khai thực tế. Chi tiết:
> `report.md` Mục 1 & 9.

---

## 1. Cài đặt (Windows, ~5 phút)

Cần **Python 3.10–3.12** (cài từ python.org, tích "Add Python to PATH").
Mở **PowerShell/CMD**, vào thư mục dự án:

```bat
python -m venv venv
venv\Scripts\activate            :: PowerShell: venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -U ultralytics
yolo checks
```

## 2. Dùng model ngay (chỉ cần CPU)

**Dự đoán 1 ảnh** (chỉ cần `model/best.pt`):
```bat
yolo classify predict model=model\best.pt source=anh.jpg device=cpu
```
```python
from ultralytics import YOLO
m = YOLO("model/best.pt")
r = m("anh.jpg", device="cpu")[0]
print(r.names[r.probs.top1], float(r.probs.top1conf))   # nhãn + độ tin
```

**Đánh giá trên test/val** (cần thư mục `dataset_clean2/` — không kèm trong
gói; tạo lại theo `report.md` Mục 7):
```bat
yolo classify val model=model\best.pt data=dataset_clean2 split=test device=cpu imgsz=384
```
Bảng accuracy per-class + khoảng tin cậy + confusion matrix:
```bat
python scripts\eval_report.py --model model\best.pt --data dataset_clean2 --out report_assets
```

> Train lại CẦN GPU NVIDIA (CPU quá chậm). Hướng dẫn train: `report.md` Mục 7.

---

## 3. Có gì trong gói này

```
handover/
├── README.md     ← file này (bắt đầu nhanh)
├── report.md     ← TÀI LIỆU CHÍNH: đọc để hiểu đầy đủ
├── model/best.pt ← model đã train
├── manifest2.csv ← sổ gốc mọi ảnh split sạch
├── scripts/      ← 5 script tái lập (mỗi script có --help)
└── evidence/
    ├── 01_before_preprocessing/  bằng chứng dataset gốc BỊ LỖI (rò rỉ)
    ├── 02_after_preprocessing/   bằng chứng đã làm SẠCH (kiểm chứng PASS)
    └── 03_metrics/               số + hình kết quả
```

## 4. Đọc theo thứ tự

1. **`report.md`** — bài toán, vấn đề dữ liệu (có ví dụ dễ hiểu), tham số,
   kết quả thật, cách chạy lại, hạn chế. *Đây là tài liệu chính.*
2. **`evidence/`** — file bằng chứng đi kèm; `report.md` đã trích dẫn và
   giải thích từng cái, mở khi muốn xem chi tiết.
3. **`scripts/`** — mã nguồn; chạy `python scripts\<tên>.py --help` để xem
   tham số.

*Tóm lại: cài đặt (Mục 1) → chạy thử model (Mục 2) → đọc `report.md` để
hiểu sâu.*
