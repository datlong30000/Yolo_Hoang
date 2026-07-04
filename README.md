# Fruit Ripeness — Object Detection (YOLO)

Nhận diện **8 loại quả** (Táo, Chuối, Nho, Xoài, Dưa, Cam, Đào, Lê) kèm
**4 trạng thái độ chín** (Chưa chín / Chín / Chín quá / Hỏng) bằng YOLO object
detection — khoanh khung từng quả trong ảnh + cho % độ tin.

Model đã train sẵn (`detection/weights/best.pt`), chạy được ngay chỉ với CPU.

## 👉 Hướng dẫn chạy

Xem **[`detection/README.md`](detection/README.md)** — quick-start Windows
5 phút: cài Python → cài thư viện → chạy web UI.

Tóm tắt:
```bat
git clone https://github.com/datlong30000/Yolo_Hoang.git
cd Yolo_Hoang
git lfs pull
python -m venv venv && venv\Scripts\activate
pip install ultralytics "gradio>=5,<6"
python detection\app\app.py --model detection\weights\best.pt
```
Rồi mở **http://127.0.0.1:7860**.

## Nội dung repo

| | |
|---|---|
| `detection/weights/best.pt` | Model đã train (Git LFS) |
| `detection/app/app.py` | Web UI (Gradio) |
| `detection/scripts/` | Train / eval / chuẩn bị dữ liệu |
| `detection/data.yaml` | Cấu hình dataset 32 lớp |
| `detection/README.md` | Hướng dẫn chi tiết |

Dataset ảnh không kèm trong repo (quá lớn) — tải từ Kaggle "Fruit Ripeness
Object Detection Dataset", giải nén thành `object_detection_data/`. Chi tiết
trong `detection/README.md`.
