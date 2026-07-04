# Nhận diện loại quả & độ chín (Object Detection)

Model YOLO nhận diện **8 loại quả** (Táo, Chuối, Nho, Xoài, Dưa, Cam, Đào, Lê)
kèm **4 trạng thái** (Chưa chín / Chín / Chín quá / Hỏng), khoanh khung từng quả
trong ảnh và cho **% độ tin**.

> Model đã train sẵn ở `detection/weights/best.pt` — **không cần train lại**,
> chạy được ngay chỉ với CPU.

---

## A. Chạy nhanh (Windows, ~5 phút)

### Bước 1 — Cài Python
Tải **Python 3.10, 3.11 hoặc 3.12** tại https://www.python.org/downloads/
(khi cài **tích ô "Add Python to PATH"**). Kiểm tra:
```bat
python --version
```

### Bước 2 — Tải code về
```bat
git clone https://github.com/datlong30000/Yolo_Hoang.git
cd Yolo_Hoang
```
> File model `best.pt` (~125MB) tải qua **Git LFS**. Nếu `git clone` không tự
> tải model (file best.pt chỉ vài KB), cài Git LFS 1 lần rồi kéo lại:
> ```bat
> git lfs install
> git lfs pull
> ```
> (Tải Git LFS: https://git-lfs.com)

### Bước 3 — Cài thư viện
```bat
python -m venv venv
venv\Scripts\activate
python -m pip install -U pip
pip install ultralytics "gradio>=5,<6"
```

### Bước 4 — Chạy giao diện web
```bat
python detection\app\app.py --model detection\weights\best.pt
```
Đợi tới khi thấy dòng:
```
* Running on local URL:  http://127.0.0.1:7860
```
Mở trình duyệt vào **http://127.0.0.1:7860**
(⚠️ gõ đúng `127.0.0.1`, KHÔNG gõ `localhost`).

→ Tải ảnh trái cây lên → xem ảnh có khung + bảng: **Loại quả | Tình trạng | Độ tin**.
Giữ cửa sổ terminal mở trong lúc dùng. Bấm `Ctrl + C` để tắt.

---

## B. Dự đoán bằng dòng lệnh (không cần web)

Một ảnh:
```bat
yolo detect predict model=detection\weights\best.pt source=anh.jpg device=cpu
```
Ảnh kết quả (có khung) lưu trong thư mục `runs\detect\predict\`.

Bằng Python:
```python
from ultralytics import YOLO
m = YOLO("detection/weights/best.pt")
r = m("anh.jpg", device="cpu")[0]
for b in r.boxes:
    print(m.names[int(b.cls[0])], f"{float(b.conf[0])*100:.1f}%")
```

---

## C. Máy có GPU NVIDIA (tuỳ chọn, chạy nhanh hơn)
Cài bản PyTorch CUDA **trước** khi cài ultralytics:
```bat
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install ultralytics "gradio>=5,<6"
```
Kiểm GPU nhận chưa: `python -c "import torch;print(torch.cuda.is_available())"`
(ra `True` là dùng được GPU). Không có GPU vẫn chạy CPU bình thường, chỉ chậm hơn.

---

## D. Các loại quả model nhận TỐT (nên dùng để demo)
Đã kiểm bằng ảnh thật ngoài internet:
- ✅ **Táo** — rất tốt (đỏ→Chín, xanh→Chưa chín), kể cả nhiều quả trong rổ
- ✅ **Dưa (dưa lưới)** — rất tốt, nhận cả quả nguyên lẫn miếng cắt
- ⚠️ Cam, Chuối — tốt với ảnh nền đơn giản
- ❌ Tránh demo: **Đào, Lê, Nho** — hay sai/nhầm với ảnh lạ

---

## E. File trong `detection/`
| Đường dẫn | Vai trò |
|---|---|
| `weights/best.pt` | **Model đã train** (dùng cái này) |
| `app/app.py` | Giao diện web |
| `scripts/train.py` | Train lại (chỉ khi cần, cần GPU) |
| `scripts/eval.py` | Chấm điểm model trên tập test |
| `scripts/inspect_dataset.py` | Xem thông tin dataset |
| `scripts/prepare_data.py` | Chuẩn hoá dataset + sinh `data.yaml` |
| `data.yaml` | Cấu hình dataset (32 lớp) |

> **Dữ liệu ảnh train KHÔNG kèm trong repo** (quá lớn). Muốn train lại: tải
> dataset "Fruit Ripeness Object Detection" trên Kaggle, giải nén thành
> `object_detection_data/`, rồi chạy `scripts\prepare_data.py` → `scripts\train.py`.

---

## Lưu ý trung thực (cho báo cáo)
- Thước đo detection là **mAP** (không phải accuracy). Model đạt **mAP50 ≈ 82%**
  trên tập test.
- Dataset gốc bị **rò rỉ dữ liệu** (ảnh train và test gần trùng nhau do augment
  sẵn) nên con số mAP **cao hơn năng lực thật**. Với ảnh lạ ngoài đời, model có
  thể sai — nhất là các loại quả ít dữ liệu (Đào/Lê/Nho). Đây là hạn chế của
  dataset, không phải lỗi cách làm.
