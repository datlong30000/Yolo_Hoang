# Design Spec — Tài liệu vấn đáp YOLO (`VAN_DAP.md`)

**Ngày:** 2026-06-03
**Tác giả:** Claude (cùng Hoàng)
**Mục tiêu:** Thiết kế nội dung file `VAN_DAP.md` đặt tại repo root — tài liệu chuẩn bị vấn đáp với trưởng khoa cho phần YOLO classification của project "Phân loại độ tươi trái cây".

---

## 1. Bối cảnh

Project tổng có 3 mảng: **YOLO classification**, **Server**, **Blockchain**. Tài liệu này CHỈ phục vụ phần YOLO. Blockchain (phần được đánh giá "nguy hiểm nhất") và Server có tài liệu riêng do Huỳnh Long phụ trách.

Repo hiện đã có `handover/report.md` (1.7MB, đa số là ảnh base64 nhúng) tổng hợp đầy đủ pipeline. Tài liệu mới `VAN_DAP.md` không thay thế `report.md` mà **bổ sung**:
- Rõ ràng hơn về lý thuyết nền (CNN, YOLO, loss, optimizer)
- Ngân hàng Q&A phản biện xen kẽ ngay sau mỗi mục lý thuyết (phương án A đã chốt)
- Cheat sheet 30 giây + 15 câu "tử thần" để ôn nhanh

## 2. Quyết định về scope & format (đã chốt với user)

| Hạng mục | Quyết định |
|---|---|
| Scope | Chỉ phần YOLO classification trong repo này |
| Mục đích | Tài liệu vấn đáp (lý thuyết + Q&A phản biện) |
| Ngôn ngữ | Tiếng Việt là chính. Thuật ngữ chuyên ngành kèm EN trong ngoặc lần xuất hiện đầu, KHÔNG viết song ngữ song song |
| Độ dài | Không giới hạn cứng — ưu tiên rõ |
| Cấu trúc | Phương án A: lý thuyết + Q&A xen kẽ trong mỗi chương |
| Format Q&A | Câu hỏi + trả lời chi tiết (1 đoạn 4-8 câu, không bullet) |
| Đánh dấu độ khó | 🟢 cơ bản · 🟡 trung · 🔴 hóc |
| Loại Q&A cần cover | 4 nhóm: bảo vệ quy trình/kết quả · lý thuyết DL/YOLO · biện minh hyperparameter · tổng quát hóa & hạn chế |

## 3. Tên file đầu ra

- Spec này: `docs/superpowers/specs/2026-06-03-yolo-defense-prep-design.md`
- Tài liệu cuối: `VAN_DAP.md` ở repo root (`C:/Users/PC/PROJECTS/Yolo/Hoang/VAN_DAP.md`)

## 4. Cấu trúc tổng 10 chương

| # | Tên chương | Trọng tâm Q&A |
|---|---|---|
| 1 | Bài toán & phát biểu | Định nghĩa task, vì sao classification chứ không detect |
| 2 | Dữ liệu & vấn đề leakage | Bảo vệ quy trình sạch hóa |
| 3 | CNN & image classification (lý thuyết nền) | Lý thuyết DL cơ bản |
| 4 | YOLO & họ YOLO26-cls | Lý thuyết YOLO, vì sao YOLO classify được |
| 5 | Vì sao chọn `yolo26l-cls` | Biện minh model size |
| 6 | Pipeline train: hyperparameter & lý do | Biện minh từng tham số |
| 7 | Loss, optimizer, learning rate | Lý thuyết training |
| 8 | Đánh giá & metrics (accuracy, CI, confusion) | Bảo vệ con số 99.4% |
| 9 | Hạn chế & tổng quát hóa | Sample bias, deploy thực tế |
| 10 | Phụ lục: thuật ngữ + 15 câu tử thần + cheat sheet + kịch bản mở đầu | Ôn nhanh trước buổi vấn đáp |

---

## 5. Nội dung chi tiết từng chương

### Chương 1 — Bài toán & phát biểu

**Lý thuyết cần viết:**
- Đầu vào (ảnh RGB) → đầu ra (1 trong 9 nhãn). Đây là *single-label multi-class image classification*
- Phân biệt với detection (xác định + định vị nhiều vật) và segmentation (gán nhãn từng pixel)
- 9 lớp = {táo, chuối, cam} × {tươi (fresh), hỏng (rotten), chưa chín (unripe)}
- Ứng dụng thực tế: phân loại nông sản, giảm lãng phí, kiểm soát kho

**Q&A (3-4 câu) — chi tiết, mỗi câu 4-8 câu trả lời:**
- 🟢 Phân loại ảnh (image classification) khác phát hiện vật thể (object detection) thế nào? Sao bài này không dùng detection?
- 🟡 Vì sao gộp thành 9 lớp phẳng mà không tách 2 nhánh "loại quả" và "tình trạng"?
- 🟡 Nếu một ảnh có nhiều quả khác trạng thái thì model xử lý ra sao?
- 🔴 Trong bài có nhãn ordinal "fresh < unripe < rotten" không? Sao không dùng ordinal regression?

---

### Chương 2 — Dữ liệu & vấn đề leakage (CHƯƠNG DÀI NHẤT)

**Lý thuyết cần viết:**
- 2.1. Dataset gốc 9 lớp, ~15k ảnh, đã chia sẵn train/test ngẫu nhiên
- 2.2. *Rò rỉ dữ liệu (data leakage)*: 1 ảnh gốc bị augment ~9 bản (xoay, lật, nhiễu) RỒI mới chia → bản xoay nằm train, bản lật của cùng quả nằm test. Ví dụ trực quan: như cho học sinh xem trước đề thi
- 2.3. Hậu quả: 99.7% ban đầu là giả
- 2.4. Cách phát hiện:
  - *Băm cảm tri (perceptual hash, dHash)* — số nhị phân 64-bit biểu diễn "ảnh trông như thế nào"
  - *Khoảng cách Hamming* — đếm bit khác nhau; ≤ 5 → coi là cùng nhóm
  - md5 (trùng byte hoàn toàn)
  - Tiền tố `aug_` trong tên file (lớp `unripe` đánh dấu sẵn)
- 2.5. Cách sửa: gom mọi ảnh "giống nhau" trong cùng lớp thành 1 nhóm (*union-find*), cả nhóm chỉ vào 1 split. val/test CHỈ giữ ảnh gốc (loại augment) để đo trên ảnh "thật"
- 2.6. Số liệu sau sạch hóa: train 14.211 / val 348 / test 342 (~70/15/15 theo số ảnh, seed cố định)
- 2.7. Kiểm chứng độc lập (independent audit): đọc trực tiếp pixel — không tin script/manifest. 2 file verdict ở `evidence/02_after_preprocessing/`

**Q&A (6-7 câu):**
- 🟢 Rò rỉ dữ liệu là gì? Vì sao đo trên test có rò rỉ thì kết quả vô nghĩa?
- 🟡 Sao biết dataset gốc bị rò rỉ? Bằng chứng cụ thể?
- 🟡 dHash là gì? Vì sao chọn ngưỡng Hamming ≤ 5 mà không ≤ 3 hay ≤ 10?
- 🔴 Một ảnh không có tiền tố `aug_` nhưng vẫn là biến thể thì sao? Có sót không?
- 🔴 Sao không dùng SSIM hay SIFT thay dHash? Tradeoff gì?
- 🔴 Audit "độc lập" nghĩa là gì? Ai làm? Làm sao biết audit không sai?
- 🔴 Tỉ lệ 70/15/15 chọn dựa trên gì? Sao không 80/10/10?

---

### Chương 3 — CNN & image classification

**Lý thuyết cần viết:**
- *Convolution*: kernel quét ảnh, chia sẻ trọng số. Vì sao phù hợp ảnh (*translation invariance*, hierarchy đặc trưng)
- *Pooling*, *feature map*, *receptive field*, *downsampling*
- So sánh CNN vs MLP: MLP không kham nổi ảnh lớn (số tham số bùng nổ), CNN tận dụng cấu trúc không gian
- Cấu trúc tổng: *backbone → neck → head*. Với classification: head = Conv 1×1 + GAP (Global Average Pooling) + Linear → softmax
- ImageNet, pretrained, transfer learning, fine-tuning

**Q&A (4-5 câu):**
- 🟢 CNN khác MLP chỗ nào? Vì sao xử lý ảnh phải CNN?
- 🟢 Convolution là phép gì? Kernel 3×3 nghĩa là gì?
- 🟡 Head của classification YOLO26 cụ thể có gì? (Conv → GAP → Linear → softmax)
- 🟡 Receptive field cuối model bao nhiêu? Ảnh hưởng quyết định imgsz=384 không?
- 🔴 Sao không dùng ViT (Vision Transformer)? Tradeoff với CNN ở dataset 15k ảnh?

---

### Chương 4 — YOLO & họ YOLO26-cls

**Lý thuyết cần viết:**
- YOLO ("You Only Look Once") vốn là kiến trúc detection. Họ Ultralytics tách phiên bản `-cls` (classification) — cùng backbone, thay head
- Backbone YOLO26: *C3k2 blocks* (khối tích chập có nhánh nối, biến thể CSP), *C2PSA* (cơ chế attention nhỏ trong khối tích chập)
- Pretrained ImageNet 1000 lớp → fine-tune 9 lớp
- Cấu trúc model `l`: 176 layers, 12.8M tham số, 49.8 GFLOPs (đã xác nhận trong sanity log)
- Top-1 ImageNet của các size: n=71.4% · s=76.0% · m=78.1% · l=79.0% · x=79.9%

**Q&A (4-5 câu):**
- 🟢 YOLO là detection mà sao classify được? Bản `-cls` khác `-det` chỗ nào?
- 🟡 C3k2 và C2PSA là gì? (giải thích bình dân)
- 🟡 Pretrained ImageNet rồi fine-tune trái cây — có rủi ro "domain gap" không?
- 🔴 Sao chọn YOLO26 mà không ResNet, EfficientNet, ConvNeXt? Đã so sánh chưa?
- 🔴 12.8M tham số / 14k ảnh train ≈ 1000 tham số mỗi ảnh — có dư không? Sao không overfit nặng?

---

### Chương 5 — Vì sao chọn `yolo26l-cls`

**Lý thuyết cần viết:**
- Bảng so sánh n/s/m/l/x:

| Model | Top-1 ImageNet | Params | Lưu ý |
|---|---|---|---|
| yolo26n-cls | 71.4% | 2.8M | Quá nhỏ, rủi ro underfit chi tiết thâm/đốm |
| yolo26s-cls | 76.0% | 6.7M | Cân bằng nhẹ |
| yolo26m-cls | 78.1% | 11.6M | Sát `l`, chưa thử |
| **yolo26l-cls** | **79.0%** | **12.8M** | Đã chọn |
| yolo26x-cls | 79.9% | 29.6M | Dư thừa, chậm, không đáng |

- Căn cứ chọn `l`:
  - Dung lượng đủ học chi tiết tinh tế trên vỏ quả
  - VRAM 12GB của RTX 3060 chạy được `imgsz=384, batch=64` (đã đo 9.81GB trong sanity)
  - Tốc độ ~2 phút/epoch — chấp nhận được
  - Sanity run 2 epoch: top1 94.7% sau 1 epoch → xác nhận model học rất nhanh
- **Thừa nhận điểm yếu:** chưa benchmark đối chứng với m/x trên cùng dataset sạch → không thể nói tuyệt đối "l là tối ưu"

**Q&A (5-6 câu):**
- 🟢 Vì sao chọn `l` chứ không `n` (nhỏ, nhanh hơn)?
- 🟢 Vì sao không chọn `x` (lớn nhất, accuracy ImageNet cao nhất)?
- 🟡 Đã thử các size khác chưa? Nếu chưa thì căn cứ gì để khẳng định `l` tối ưu?
- 🟡 12.8M params với 14k ảnh có thừa sức gây overfit không?
- 🔴 Bài toán 9 lớp tương đối đơn giản — sao không thử `n` chứng minh "đủ"?
- 🔴 Deploy lên edge/mobile thì `l` có quá nặng? Roadmap nén model?

---

### Chương 6 — Pipeline train: biện minh từng hyperparameter

**Lý thuyết cần viết:**
- Lệnh train đã chạy (trích nguyên văn):
```
yolo classify train data=dataset_clean2 model=yolo26l-cls.pt \
  epochs=120 imgsz=384 batch=64 workers=8 cache=False \
  patience=25 cos_lr=True save_period=10 project=runs name=fruit_cls_v2
```
- Mỗi tham số giải thích **"là gì + tại sao giá trị này + nếu đổi thì sao"**:
  - `epochs=120`: đặt dư, dừng sớm nhờ patience. Best đạt epoch 23, early-stop epoch 48
  - `imgsz=384`: mặc định cls là 224; tăng để giữ chi tiết vết thâm/đốm trên vỏ quả
  - `batch=64`: vừa VRAM 12GB RTX 3060 ở imgsz 384
  - `workers=8`: số tiến trình nạp dữ liệu song song
  - `cache=False`: không nạp toàn bộ ảnh vào RAM (tiết kiệm)
  - `patience=25`: 25 epoch không cải thiện → tự dừng
  - `cos_lr=True`: lr giảm theo cosine
  - `save_period=10`: 10 epoch lưu 1 checkpoint
  - `optimizer=auto`: YOLO chọn AdamW + lr0=7.69e-4 (xác nhận trong sanity log)
- *Augmentation* mặc định Ultralytics:
  - RandomResizedCrop (cảnh báo: có thể cắt mất phần thâm/đốm)
  - fliplr=0.5 (lật ngang)
  - hsv (h=0.015, s=0.7, v=0.4)
  - erasing=0.4 (random erasing)
  - randaugment
- Vì sao **không** dùng mixup/cutmix/perspective: dataset đã ít, trộn nhãn dễ gây nhiễu trên bài 9 lớp tinh tế

**Q&A (6-7 câu):**
- 🟢 *Epoch* là gì? 120 epoch có quá nhiều không?
- 🟢 *Batch size* là gì? Sao chọn 64 mà không 32 hay 128?
- 🟡 Sao `imgsz=384` chứ không 224 hay 640?
- 🟡 *Patience=25* — sao 25? Nếu chọn 10 hay 50 thì sao?
- 🟡 *Cosine LR* khác *step LR*, *constant LR* ở đâu? Sao chọn cosine?
- 🔴 *RandomResizedCrop* có thể cắt mất phần thâm — sao vẫn dùng? Cân nhắc Resize không?
- 🔴 Vì sao tắt mixup/cutmix?

---

### Chương 7 — Loss, optimizer, learning rate

**Lý thuyết cần viết:**
- **Cross-entropy loss**: `L = -∑ y_i log(p_i)`. Ý nghĩa "phạt khi model ít tự tin vào nhãn đúng". Vì sao dùng cross-entropy không phải MSE cho classification (gradient vanishing với MSE + softmax, không đo được xác suất)
- **Softmax**: chuẩn hóa logits thành phân phối xác suất ∑=1
- Liên hệ với *maximum likelihood estimation*
- **AdamW** (YOLO auto-chọn): Adam + weight decay tách rời. Adam = momentum + adaptive lr per-parameter. So với SGD: hội tụ nhanh, ít cần tune lr; nhược điểm: generalize có thể kém hơn SGD trên dataset rất lớn (không phải vấn đề ở 14k ảnh)
- **Learning rate**: YOLO tự chọn `lr0=7.69e-4` cho AdamW
- **Warmup 3 epoch**: lr tăng dần từ 0 → tránh gradient nổ
- **Cosine decay**: lr giảm theo nửa chu kỳ cos sau warmup
- **AMP (Automatic Mixed Precision)**: dùng fp16 cho tính toán, fp32 cho weight master → nhanh hơn, ít VRAM, accuracy không giảm

**Q&A (6-7 câu):**
- 🟢 *Cross-entropy loss* là gì? Sao không dùng MSE cho classification?
- 🟢 *Softmax* làm gì? Sao output 9 số gọi là "xác suất"?
- 🟡 AdamW khác Adam, SGD chỗ nào? Sao chọn AdamW cho bài này?
- 🟡 *Learning rate* quá lớn / quá nhỏ thì sao? Sao 7.69e-4 hợp?
- 🟡 *Warmup* để làm gì? Bỏ warmup có sao không?
- 🔴 *AMP* (fp16) có làm mất chính xác không? Trên ảnh trái cây có rủi ro?
- 🔴 Khái niệm *gradient descent* — diễn giải bằng đồ thị/ngọn đồi.

---

### Chương 8 — Đánh giá & metrics (BẢO VỆ CON SỐ 99.4%)

**Lý thuyết cần viết:**
- **Top-1 vs Top-5 accuracy**: với 9 lớp, top-5 gần như chắc chắn 100%, không có ý nghĩa
- **Confusion matrix**: ma trận thực tế × dự đoán. Lỗi nhầm: chỉ 2/342 ảnh (1 freshapples→rottenapples, 1 unripe orange→freshoranges)
- **Micro accuracy**: tổng đúng / tổng ảnh = 99.4% (340/342). **Macro**: trung bình per-class accuracy. Vì sao micro/macro chênh khi class imbalance — số liệu cụ thể sẽ tính trong tài liệu cuối
- **Wilson confidence interval 95%**: vì sao dùng Wilson chứ không Wald
  - Wald: `p ± 1.96·√(p(1-p)/n)` → sai khi p gần 1.0 hoặc n nhỏ (có thể vượt 100%)
  - Wilson: ổn định ở mọi p và n vừa
  - Ý nghĩa CI: "95% CI [97.9%, 99.8%]" = nếu lặp lại thí nghiệm vô số lần, ~95% khoảng được dựng theo cùng cách sẽ chứa tỷ lệ thật. KHÔNG phải "95% chắc accuracy thật ở trong khoảng này"
- **Per-class accuracy + CI**: lớp `unripe orange` (n=39) CI rộng nhất [86.8%, 99.5%] — n nhỏ → vạch sai số dài
- **Quy trình đo cuối cùng**:
  - Model: `model/best.pt` (epoch 23, val top1 98.85%)
  - Data: `dataset_clean2/test` (sạch, audit độc lập)
  - Script: `eval_report.py`

**Số liệu per-class (trích từ `report.md` Mục 4):**

| Lớp | n | Accuracy | 95% Wilson CI |
|---|---|---|---|
| freshapples | 31 | 96.8% | [83.8%, 99.4%] |
| freshbanana | 33 | 100% | [89.6%, 100%] |
| freshoranges | 31 | 100% | [89.0%, 100%] |
| rottenapples | 32 | 100% | [89.3%, 100%] |
| rottenbanana | 46 | 100% | [92.3%, 100%] |
| rottenoranges | 34 | 100% | [89.8%, 100%] |
| unripe apple | 48 | 100% | [92.6%, 100%] |
| unripe banana | 48 | 100% | [92.6%, 100%] |
| unripe orange | 39 | 97.4% | [86.8%, 99.5%] |
| **TỔNG (micro)** | **342** | **99.4%** | **[97.9%, 99.8%]** |

**Q&A (6-7 câu):**
- 🟢 99.4% nghĩa là gì cụ thể? Trên bao nhiêu ảnh?
- 🟢 Tin được không? Sao tin được?
- 🟡 *Wilson CI* là gì? Sao không dùng khoảng tin cậy thông thường?
- 🟡 Sao macro/micro chênh? Cái nào "đúng" hơn?
- 🟡 Chỉ 2 lỗi/342 — phân tích: model "nhìn" gì để nhầm?
- 🔴 99.4% trên test sạch vẫn có thể là *artifact* của dataset hẹp — chứng minh ngược?
- 🔴 Trộn 100 ảnh internet bất kỳ thì accuracy còn bao nhiêu? (đã thử 2 ảnh thật ở `04_realworld_test/`)

---

### Chương 9 — Hạn chế & tổng quát hóa

**Lý thuyết cần viết:**
- *Sample bias / phân phối hẹp*: dataset gốc từ rất ít buổi chụp, bối cảnh studio, ánh sáng đồng đều → 99.4% chỉ đúng trong phân phối này
- *In-distribution* (ID) vs *out-of-distribution* (OOD): ảnh ngoài đời (ánh sáng tự nhiên, bóng, nhiều quả lẫn, vỏ bẩn) — accuracy có thể giảm đáng kể
- Bằng chứng sống: 2 ảnh táo thối internet đã test, kết quả ở `evidence/04_realworld_test/result.txt`
- **Không thể deploy sản xuất ngay**:
  - Thiếu coverage giống/đa dạng (chỉ vài giống táo, chuối, cam)
  - Thiếu lớp "không phải trái cây" (no-fruit / unknown)
  - Thiếu lớp "ảnh mờ / ảnh lỗi"
- **Roadmap mở rộng (3-6 tháng)**:
  - Thu thập ảnh thực tế đa nguồn (chợ, siêu thị, kho)
  - Bổ sung lớp negative/unknown
  - Test *open-set recognition* (vd: max-softmax-probability threshold)
  - Đo *calibration* (ECE, reliability diagram) — model nói "99% chắc" có thật 99% không
  - Export ONNX/TensorRT nếu deploy edge

**Q&A (6-7 câu):**
- 🟢 Mang model ra chợ chụp 100 ảnh thì có còn 99.4% không?
- 🟢 Hạn chế lớn nhất của bài là gì?
- 🟡 Ảnh không phải trái cây thì model làm gì? (vẫn ép vào 9 lớp — fail mode)
- 🟡 *In-distribution* vs *out-of-distribution* — định nghĩa và ví dụ
- 🔴 Sao không dùng *open-set recognition* để bắt OOD?
- 🔴 Nếu deploy production, lộ trình tiếp theo? (timeline 3-6 tháng cụ thể)
- 🔴 *Model calibration* — model nói "99% chắc fresh" có thật 99%? Cách đo?

---

### Chương 10 — Phụ lục

**10.1 Bảng thuật ngữ EN ↔ VI (~40-50 cặp)** — đã có draft trong `handover/report.md` Mục 10, sẽ rút gọn:
- data leakage = rò rỉ dữ liệu
- transfer learning = học chuyển giao
- fine-tuning = tinh chỉnh
- backbone / neck / head = xương sống / cổ / đầu (kiến trúc model)
- cross-entropy loss = mất mát chéo entropy
- softmax, logits
- AdamW, AMP, warmup, cosine decay
- patience, early stopping
- perceptual hash (dHash), Hamming distance
- union-find
- Wilson CI, micro/macro accuracy
- confusion matrix
- overfitting, regularization, augmentation
- top-1 / top-5 accuracy, ImageNet
- in-distribution / out-of-distribution
- sample bias, calibration, ECE, reliability diagram

**10.2 Cheat sheet 30 giây** — 1 trang in, 8-10 câu chốt cần thuộc làu:
- Bài toán + 9 lớp
- Lý do chính chọn YOLO26-cls size `l`
- 3 cấu phần phát hiện leakage (dHash, md5, prefix aug_)
- Số 99.4% kèm 95% CI [97.9%, 99.8%]
- Hạn chế chính: sample bias + chưa OOD
- 1-2 câu thừa nhận đúng mực

**10.3 Danh sách 15 câu hỏi "tử thần" 🔴** — gom từ 9 chương, kèm câu trả lời mẫu đầy đủ. Đây là phần ôn lần cuối trước buổi vấn đáp.

**10.4 Kịch bản mở đầu (3 câu, 60 giây)** — khi trưởng khoa nói "em trình bày đi", nói 3 câu nào để vào việc nhanh nhất. Mình sẽ viết sẵn.

---

## 6. Liên hệ chéo với tài liệu hiện có

| Mục VAN_DAP | Trích/đối chiếu với |
|---|---|
| Số liệu split (14211/348/342) | `handover/report.md` §2.2 |
| Số liệu per-class accuracy | `handover/report.md` §4 |
| Lệnh train + bảng tham số | `handover/report.md` §3 + `runs/classify/runs/fruit_cls_v2/args.yaml` |
| Sanity check (sao biết model học) | `sanity_train.log` + `runs/classify/runs/sanity/results.csv` |
| Bằng chứng leakage | `handover/evidence/01_before_preprocessing/` |
| Bằng chứng audit sạch | `handover/evidence/02_after_preprocessing/` |
| Real-world test | `handover/evidence/04_realworld_test/` |
| Tổng quan kiến trúc model | `sanity_train.log` (176 layers, 12.8M params, 49.8 GFLOPs) |

## 7. Tiêu chí "hoàn thành"

Tài liệu `VAN_DAP.md` được coi là xong khi:
1. 10 chương đầy đủ, mỗi chương có đoạn lý thuyết + 3-7 Q&A theo định nghĩa
2. Mọi số liệu khớp với `handover/report.md` và sanity log
3. Mọi thuật ngữ EN xuất hiện lần đầu đều có chú giải VI
4. Phụ lục 10 có: bảng thuật ngữ ≥ 40 cặp, cheat sheet 30s, 15 câu tử thần với trả lời mẫu, kịch bản mở đầu
5. Không có placeholder (TBD, TODO, "sẽ điền sau")
6. Tổng độ dài chấp nhận được để in ~25-40 trang A4

## 8. Việc KHÔNG làm

- Không viết phần Server và Blockchain (Long phụ trách)
- Không động vào `handover/report.md` hiện có
- Không sửa code training, không train lại
- Không viết song ngữ song song (chỉ chú thích EN trong ngoặc cho thuật ngữ)
- Không tạo ảnh mới (dùng chéo ảnh `evidence/` nếu cần)
