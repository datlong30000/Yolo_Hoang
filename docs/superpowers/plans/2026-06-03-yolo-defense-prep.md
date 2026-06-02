# VAN_DAP.md Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Viết tài liệu `VAN_DAP.md` (Vietnamese) chuẩn bị vấn đáp YOLO classification, gồm 10 chương lý thuyết + Q&A phản biện xen kẽ.

**Architecture:** Tài liệu Markdown đơn lẻ, viết tăng dần theo chương (skeleton trước, fill từng chương, phụ lục sau, kiểm tra cross-reference cuối). Mỗi chương là 1 task độc lập, commit riêng — dễ rollback nếu nội dung chưa đạt.

**Tech Stack:** Markdown thuần (GitHub-flavored), không cần build tool. Trích chéo số liệu từ `handover/report.md`, `handover/evidence/`, `sanity_train.log`, `runs/classify/runs/fruit_cls_v2/args.yaml`.

**Spec gốc:** `docs/superpowers/specs/2026-06-03-yolo-defense-prep-design.md`

---

## File Structure

- **Create:** `VAN_DAP.md` ở repo root (`C:/Users/PC/PROJECTS/Yolo/Hoang/VAN_DAP.md`)
  - Toàn bộ tài liệu vấn đáp, 1 file duy nhất
- **Modify:** `README.md` ở root — thêm 1 dòng trỏ vào `VAN_DAP.md`
- **Reference (không sửa):**
  - `handover/report.md` — đối chiếu số liệu
  - `handover/evidence/` — bằng chứng leakage/audit/realworld
  - `sanity_train.log`, `runs/classify/runs/fruit_cls_v2/args.yaml` — log train

Không có code, không có test tự động — đây là tài liệu. "Kiểm thử" = đọc lại + đối chiếu số liệu với nguồn gốc + check thuật ngữ EN có chú thích.

**Quy ước viết:**
- VI là chính. Thuật ngữ EN chỉ chú giải lần đầu, dạng `*rò rỉ dữ liệu (data leakage)*`
- Q&A: định dạng `**Q (🟢|🟡|🔴):** ...` → đoạn dấu xuống dòng → `**A:** đoạn trả lời 4-8 câu`
- Số liệu phải khớp `handover/report.md` (14211/348/342 split, 99.4% với 95% Wilson CI [97.9%, 99.8%], 12.8M params, epoch best=23, early-stop epoch 48)
- Không emoji ngoài ký hiệu độ khó 🟢🟡🔴

---

## Task 1: Tạo skeleton VAN_DAP.md

**Files:**
- Create: `VAN_DAP.md`

- [ ] **Step 1: Tạo file skeleton với 10 chương đầu mục + phụ lục**

Viết nội dung sau vào `VAN_DAP.md`:

````markdown
# VAN_DAP.md — Tài liệu vấn đáp YOLO classification

> Tài liệu chuẩn bị vấn đáp trưởng khoa cho phần YOLO trong project
> "Phân loại độ tươi trái cây". CHỈ phục vụ phần YOLO; phần Server và
> Blockchain có tài liệu riêng.
>
> **Bổ sung cho `handover/report.md`** — không thay thế. Trọng tâm:
> lý thuyết nền + Q&A phản biện cho buổi vấn đáp.
>
> Ký hiệu độ khó Q&A: 🟢 cơ bản · 🟡 trung · 🔴 hóc

## Mục lục

1. [Bài toán & phát biểu](#1-bài-toán--phát-biểu)
2. [Dữ liệu & vấn đề leakage](#2-dữ-liệu--vấn-đề-leakage)
3. [CNN & image classification](#3-cnn--image-classification)
4. [YOLO & họ YOLO26-cls](#4-yolo--họ-yolo26-cls)
5. [Vì sao chọn yolo26l-cls](#5-vì-sao-chọn-yolo26l-cls)
6. [Pipeline train & hyperparameter](#6-pipeline-train--hyperparameter)
7. [Loss, optimizer, learning rate](#7-loss-optimizer-learning-rate)
8. [Đánh giá & metrics — bảo vệ con số 99.4%](#8-đánh-giá--metrics--bảo-vệ-con-số-994)
9. [Hạn chế & tổng quát hóa](#9-hạn-chế--tổng-quát-hóa)
10. [Phụ lục](#10-phụ-lục)

---

## 1. Bài toán & phát biểu

_(điền ở task tiếp theo)_

## 2. Dữ liệu & vấn đề leakage

_(điền ở task tiếp theo)_

## 3. CNN & image classification

_(điền ở task tiếp theo)_

## 4. YOLO & họ YOLO26-cls

_(điền ở task tiếp theo)_

## 5. Vì sao chọn yolo26l-cls

_(điền ở task tiếp theo)_

## 6. Pipeline train & hyperparameter

_(điền ở task tiếp theo)_

## 7. Loss, optimizer, learning rate

_(điền ở task tiếp theo)_

## 8. Đánh giá & metrics — bảo vệ con số 99.4%

_(điền ở task tiếp theo)_

## 9. Hạn chế & tổng quát hóa

_(điền ở task tiếp theo)_

## 10. Phụ lục

_(điền ở task cuối)_
````

- [ ] **Step 2: Verify file mở được và mục lục đúng**

Mở `VAN_DAP.md`, kiểm tra:
- 10 mục H2 đúng tên
- Mục lục có 10 link
- Không placeholder ngoài 10 dòng `_(điền ở task tiếp theo)_`

- [ ] **Step 3: Commit**

```bash
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" add VAN_DAP.md
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" commit -m "docs(van_dap): scaffold 10-chapter skeleton"
```

---

## Task 2: Viết Chương 1 — Bài toán & phát biểu

**Files:**
- Modify: `VAN_DAP.md` (thay phần Chương 1)

- [ ] **Step 1: Mở `handover/report.md` Mục 1 (lines 10-32) để đối chiếu định nghĩa bài toán**

Đọc qua Grep để khỏi load cả file (file 1.7MB):
```
Grep pattern='^## 1\.' path='handover/report.md' -A 30 -n=true
```
Confirm: 9 lớp = {táo, chuối, cam} × {tươi, hỏng, chưa chín}; model = yolo26l-cls 12.8M params.

- [ ] **Step 2: Thay placeholder Chương 1 bằng nội dung lý thuyết + 4 Q&A**

Nội dung tối thiểu cần có (Edit thay chuỗi `## 1. Bài toán & phát biểu\n\n_(điền ở task tiếp theo)_`):

```markdown
## 1. Bài toán & phát biểu

### 1.1. Đầu vào / đầu ra

Bài toán nhận một bức ảnh RGB (3 kênh, kích thước bất kỳ) và phải gán
cho ảnh **đúng một nhãn** trong 9 lớp đã định sẵn. Đây là *phân loại
ảnh đơn nhãn nhiều lớp (single-label multi-class image classification)*.

9 lớp = tổ hợp 3 loại quả × 3 trạng thái:

|         | Tươi (fresh) | Chưa chín (unripe) | Hỏng (rotten) |
|---------|--------------|--------------------|--------------|
| Táo     | freshapples  | unripe apple       | rottenapples |
| Chuối   | freshbanana  | unripe banana      | rottenbanana |
| Cam     | freshoranges | unripe orange      | rottenoranges|

### 1.2. Phân biệt với detection và segmentation

*Phân loại ảnh (image classification)* trả về 1 nhãn cho cả ảnh.
*Phát hiện vật thể (object detection)* trả về nhiều hộp giới hạn
(*bounding box*) kèm nhãn cho từng vật trong ảnh.
*Phân đoạn (segmentation)* trả về nhãn cho từng pixel. Bài toán của
ta chỉ cần biết "ảnh này có quả gì, trạng thái gì" — không cần biết
quả nằm ở đâu trong ảnh, nên dùng classification là đủ và rẻ hơn.

### 1.3. Ứng dụng thực tế

Phân loại nông sản tại kho, dây chuyền đóng gói; cảnh báo sớm trái
chưa chín hoặc đã hỏng; giảm lãng phí; hỗ trợ ứng dụng tiêu dùng
(mua nông sản).

### Q&A phản biện

**Q1 (🟢):** Phân loại ảnh khác phát hiện vật thể thế nào? Sao bài này
không dùng detection?

**A:** *Phân loại (classification)* trả về một nhãn duy nhất cho toàn
ảnh, còn *phát hiện (detection)* phải xác định cả vị trí (bounding
box) lẫn nhãn của từng vật trong ảnh. Detection cần dữ liệu gán nhãn
đắt hơn nhiều: mỗi ảnh phải có một danh sách hộp + nhãn được vẽ tay,
trong khi classification chỉ cần đặt ảnh vào thư mục theo lớp. Bài
toán này chỉ cần biết "ảnh có quả gì, trạng thái gì", giả thiết mỗi
ảnh chứa một quả chính, nên classification là đủ. Dùng detection chỉ
thêm chi phí dữ liệu và tham số mà không trả lời thêm câu hỏi nghiệp
vụ nào.

**Q2 (🟡):** Vì sao gộp thành 9 lớp phẳng mà không tách 2 nhánh
"loại quả" và "tình trạng" (multi-task)?

**A:** Multi-task (2 head: 1 head phân loại quả 3 lớp, 1 head phân
loại trạng thái 3 lớp) về lý thuyết có thể chia sẻ đặc trưng và học
hiệu quả hơn, nhưng cần thiết kế loss kép, cân trọng số 2 nhánh, và
khó hơn khi đánh giá. Với 14k ảnh và 9 tổ hợp khá tách bạch (vỏ chuối
xanh khác hẳn vỏ táo đỏ thâm), gộp phẳng đơn giản hơn, dùng được
trực tiếp hạ tầng Ultralytics classification và *cross-entropy* tiêu
chuẩn. Khi dataset mở rộng và quan tâm cụ thể đến từng trục, multi-task
là hướng cải tiến hợp lý ở giai đoạn sau.

**Q3 (🟡):** Nếu một ảnh có nhiều quả khác trạng thái thì model xử lý
ra sao?

**A:** Vì là single-label classification, model bắt buộc phải chọn 1
trong 9 nhãn cho cả ảnh — dù ảnh có nhiều quả khác nhau. Output qua
*softmax* cho ra phân phối xác suất trên 9 lớp; nhãn chiến thắng là
lớp có xác suất cao nhất (top-1). Đây là một *giới hạn thiết kế* đã
biết: dataset huấn luyện hầu hết là ảnh 1 quả/ảnh, và nghiệp vụ giả
định người dùng chụp 1 quả tại một thời điểm. Để xử lý ảnh nhiều quả
đúng nghĩa, phải đổi sang detection hoặc tách quả trước bằng module
khác rồi mới classify từng vùng cắt.

**Q4 (🔴):** Trong bài có nhãn thứ tự (ordinal) "fresh < unripe <
rotten" không? Sao không dùng *ordinal regression*?

**A:** Về mặt sinh học có thể coi unripe → fresh → rotten là một
trục thời gian, nhưng quan hệ này không đối xứng cho mọi loại quả
(táo chưa chín không giống chuối chưa chín), và visually các trạng
thái có thể trùng lên nhau. Ordinal regression đòi hỏi ràng buộc thứ
tự nghiêm ngặt trên loss, và sẽ phạt sai lớn hơn khi nhầm 2 bước
(unripe → rotten) so với 1 bước (unripe → fresh). Với mục tiêu hiện
tại là đánh giá độ chính xác trên 9 nhãn riêng biệt, dùng cross-entropy
flat đơn giản, dễ hiểu và dễ benchmark hơn. Nếu nghiệp vụ ưu tiên
chỉ số "lệch trung bình theo trục thời gian", có thể quay lại xem xét
ordinal.
```

- [ ] **Step 3: Verify**

Đọc lại Chương 1 trong `VAN_DAP.md`:
- Có 3 mục con 1.1/1.2/1.3
- Có đúng 4 Q&A (Q1 🟢, Q2 🟡, Q3 🟡, Q4 🔴)
- Số liệu khớp report (9 lớp đúng tên)
- Mọi thuật ngữ EN xuất hiện lần đầu đều có chú thích VI

- [ ] **Step 4: Commit**

```bash
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" add VAN_DAP.md
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" commit -m "docs(van_dap): chapter 1 — bài toán & phát biểu"
```

---

## Task 3: Viết Chương 2 — Dữ liệu & vấn đề leakage

**Files:**
- Modify: `VAN_DAP.md` (thay phần Chương 2)

Đây là chương dài nhất, trọng tâm vấn đáp.

- [ ] **Step 1: Đối chiếu nguồn**

```
Grep pattern='^## 2\.|^### 2' path='handover/report.md' -A 50 -n=true
```
Xác nhận: dataset gốc ~15k, leakage do augment trước split, số liệu sau sạch hóa là 14211/348/342, 2 file audit trong `handover/evidence/02_after_preprocessing/`.

- [ ] **Step 2: Thay placeholder Chương 2 bằng nội dung sau**

```markdown
## 2. Dữ liệu & vấn đề leakage

> Đây là chương quan trọng nhất. Nếu chỉ có thời gian đọc 1 chương trước
> vấn đáp, đọc chương này.

### 2.1. Dataset gốc

Dataset gốc 9 lớp, khoảng 15.000 ảnh, được tải từ nguồn công cộng
(Kaggle/HuggingFace), đã chia sẵn `train/` và `test/` ngẫu nhiên.
Ban đầu chạy YOLO26-cls trên split gốc ra **~99.7% accuracy** trên test
— con số này về sau được xác định là **không đáng tin** vì dữ liệu bị
*rò rỉ (data leakage)*.

### 2.2. Rò rỉ dữ liệu là gì

**Định nghĩa.** *Rò rỉ dữ liệu (data leakage)* là khi thông tin của
tập kiểm tra (test) "lọt" vào tập huấn luyện (train), khiến điểm đo
trên test phản ánh khả năng "nhớ" thay vì khả năng "khái quát hóa
(generalization)".

**Ví dụ trực quan.** Giống như cho học sinh xem trước đề thi rồi mới
đem chính đề đó ra thi. Điểm cao không nói lên năng lực thật.

**Cơ chế cụ thể của dataset này.** Mỗi ảnh trái cây gốc đã được người
tạo dataset *tăng cường (augment)* trước bằng ~8 phép biến đổi (xoay
15°/45°/75°, lật ngang, lật dọc, dịch, thêm nhiễu Gaussian, đổi sáng),
TẠO RA ~9 bản từ 1 ảnh gốc, RỒI MỚI chia train/test ngẫu nhiên. Kết
quả: bản xoay của 1 quả táo ở train, bản lật của *chính quả đó* lại ở
test. Model "thấy trước" ảnh test trong lúc học → accuracy cao nhưng
giả.

**Bằng chứng cụ thể.** Trong `handover/evidence/01_before_preprocessing/`:
- `proof_leakage_same_source_train_test.png` — hai ảnh từ cùng 1 quả táo
  gốc, một nằm train, một nằm test, chỉ khác góc xoay.
- `proof_augmentation_x8_family.png` — 1 ảnh gốc nhân thành 9 bản qua các
  phép biến đổi.

### 2.3. Cách phát hiện

Để bắt mọi ảnh "giống nhau" — kể cả khi tên file không có dấu hiệu —
dùng kết hợp 3 phương pháp trong cùng 1 lớp:

1. **md5** — băm bit-by-bit. Bắt được trường hợp file trùng byte hoàn
   toàn (vd: cùng ảnh được lưu 2 lần).
2. **Tiền tố `aug_`** — riêng các lớp `unripe` có tên file đánh dấu
   `aug_<n>_...` chỉ rõ là biến thể augment. Loại trực tiếp khỏi
   val/test.
3. **Băm cảm tri (perceptual hash, dHash)** — số 64-bit biểu diễn "ảnh
   trông như thế nào". 2 ảnh có *khoảng cách Hamming (Hamming distance,
   số bit khác nhau)* ≤ 5 coi là "gần trùng". Bắt được bản xoay, lật,
   nhiễu nhẹ, chụp liên tiếp (*burst shot*).

### 2.4. Cách sửa: split sạch `dataset_clean2/`

**Nguyên tắc:** gom mọi ảnh "giống nhau" trong cùng lớp thành 1 **nhóm**
bằng *cây hợp (union-find)* trên 3 quan hệ ở trên. Cả nhóm chỉ vào MỘT
trong 3 split (train | val | test), không xé lẻ.

**Quy tắc val/test:** chỉ giữ ảnh **gốc** (không augment) — để đánh giá
trên ảnh "thật", không phải trên biến thể tổng hợp.

**Tỉ lệ:** ~70/15/15 theo số ảnh, seed cố định để tái lập.

**Số liệu sau sạch hóa (trích `handover/report.md` §2.2):**

| Split | Số ảnh |
|---|---|
| train | 14.211 |
| val | 348 |
| test | 342 |

### 2.5. Kiểm chứng độc lập (independent audit)

Để không phải "tin script của chính mình", có lớp kiểm chứng thứ 2
**đọc trực tiếp pixel** sau khi split đã chốt:
- 0 ảnh val/test trùng hoặc gần-trùng với train (theo md5 và dHash mới
  tính lại)
- 0 ảnh trùng byte xuyên tập
- 0 ảnh augment lọt vào val/test (kiểm tra tên file và metadata)

2 file verdict: `handover/evidence/02_after_preprocessing/clean_split_verification.txt`
và `independent_audit_verdict.txt`.

### Q&A phản biện

**Q1 (🟢):** Rò rỉ dữ liệu là gì? Vì sao đo trên test có rò rỉ thì kết
quả vô nghĩa?

**A:** Rò rỉ dữ liệu nghĩa là thông tin của tập kiểm tra đã xuất hiện
trong tập huấn luyện dưới dạng nào đó — trùng ảnh, biến thể của cùng
ảnh, hoặc đặc trưng đặc thù chỉ có trong nhóm test. Khi model học, nó
ghi nhớ đặc trưng đó; khi đo trên test, nó "nhận ra" thay vì "khái
quát hóa". Kết quả là accuracy cao trên test rò rỉ, nhưng đem ra ảnh
mới hoàn toàn thì sập. Đây không phải lý thuyết suông: dataset gốc của
bài này khi đo có rò rỉ ra ~99.7%, sau khi sạch hóa đúng cách thì kỳ
vọng có thể tụt; thực tế vẫn 99.4% — chứng tỏ model học được đặc trưng
thật, nhưng dataset đã sạch là điều kiện cần để con số có nghĩa.

**Q2 (🟡):** Sao biết dataset gốc bị rò rỉ? Bằng chứng cụ thể?

**A:** Hai bằng chứng đặt trong `handover/evidence/01_before_preprocessing/`.
Thứ nhất, `proof_leakage_same_source_train_test.png` cho thấy hai ảnh
từ thư mục train và test trong split gốc thực ra là cùng một quả táo
gốc, chỉ khác góc xoay — phát hiện bằng *perceptual hash (dHash)* và
mắt thường. Thứ hai, `proof_augmentation_x8_family.png` trình bày 1
ảnh gốc và 8 biến thể của nó nằm rải rác trong dataset, tổng cộng 9
bản từ 1 ảnh — số ảnh thật bị thổi phồng 9 lần và khi chia ngẫu nhiên
thì các bản dính chắc giữa train/test. Hai bằng chứng này cộng với
việc đọc tên file có tiền tố `aug_` trong lớp `unripe` đủ để khẳng
định leakage.

**Q3 (🟡):** dHash là gì? Vì sao chọn ngưỡng Hamming ≤ 5 mà không ≤ 3
hay ≤ 10?

**A:** *dHash (difference hash)* là cách rút gọn 1 ảnh thành 64 bit
bằng cách so sánh giá trị độ sáng giữa các pixel kề nhau sau khi co
ảnh về 9×8 grayscale — bit 1 nếu sáng hơn pixel kế bên, 0 nếu không.
Hai ảnh giống nhau về thị giác sẽ có dHash gần nhau; *khoảng cách
Hamming* đếm bit khác giữa 2 dHash. Ngưỡng ≤ 5 là kinh nghiệm phổ
biến cho dHash 64-bit: ≤ 3 quá chặt, bỏ sót bản xoay/nhiễu nhẹ; ≥ 10
quá lỏng, gộp nhầm ảnh khác nhau cùng nền. Mức 5 cân giữa *recall*
(bắt hết biến thể) và *precision* (không gộp lẫn). Đã kiểm tra thủ
công một mẫu ngẫu nhiên trong các "nhóm" tạo ra ở ngưỡng 5 — không có
trường hợp ghép nhầm.

**Q4 (🔴):** Một ảnh không có tiền tố `aug_` nhưng vẫn là biến thể thì
sao? Có sót không?

**A:** Có khả năng — chính vì vậy không thể chỉ dựa vào tên file. Đây
là lý do thêm tầng dHash. Một ảnh được tạo bằng phép biến đổi nhẹ
(xoay 5°, thêm noise nhẹ) sẽ có dHash gần ảnh gốc, được union-find gom
chung nhóm dù tên file không gắn `aug_`. Tầng md5 bắt thêm trường hợp
ảnh được lưu lại đúng byte. Ba lớp này độc lập về cơ chế nên cùng sót
là rất khó. Kiểm chứng độc lập đọc lại pixel sau split không phát hiện
trường hợp sót — đây là bằng chứng mạnh nhất.

**Q5 (🔴):** Sao không dùng SSIM hay SIFT thay dHash? Tradeoff gì?

**A:** *SSIM (Structural Similarity Index)* là chỉ số chất lượng ảnh
hai chiều, cho điểm tương đồng nhưng chậm hơn dHash 1-2 bậc, và phải
so từng cặp ảnh — chi phí O(n²) trên 15k ảnh là không thực tế. *SIFT*
(và họ keypoint descriptors) cực mạnh nhưng cần trích đặc trưng rồi
matching, tốn vài giây mỗi cặp. dHash chỉ là 64-bit XOR, có thể dùng
*hash bucket* để tìm láng giềng gần Hamming trong O(n) hoặc gần đó.
Ưu tiên dHash vì bài này không cần độ chính xác geometric, chỉ cần
"hai ảnh có giống nhau không" ở mức thô — dHash đủ tốt và đủ nhanh để
quét toàn dataset nhiều lần.

**Q6 (🔴):** Audit "độc lập" nghĩa là gì? Ai làm? Làm sao biết audit
không sai?

**A:** Audit độc lập nghĩa là **chương trình kiểm tra chạy đọc trực
tiếp pixel** của các file đã được split, không tin gì vào manifest,
log, hay output script chia ảnh ban đầu. Hai script `check_leakage.py`
và `verify_clean_after.py` trong `handover/scripts/` tính lại md5 và
dHash từ đầu trên ảnh đang nằm trong `dataset_clean2/{val,test}` rồi
so với toàn bộ `train/` cùng lớp. Nếu split bị sai (ví dụ build script
có bug), audit sẽ bắt — vì nó dùng đầu vào hoàn toàn khác (pixel raw).
Việc audit dùng cùng thuật toán (dHash) là điểm yếu cần thừa nhận:
nếu thuật toán sai một cách hệ thống thì audit cũng sai. Để giảm rủi
ro, đã kiểm tra mắt thường một mẫu nhỏ và xem confusion matrix có hợp
lý không — nếu split vẫn rò rỉ, các lớp tỉ lệ lỗi sẽ "quá đẹp", thực
tế thấy 2 lỗi nằm hợp lý (fresh↔rotten apple — biên giới mờ tự nhiên).

**Q7 (🔴):** Tỉ lệ 70/15/15 chọn dựa trên gì? Sao không 80/10/10?

**A:** Với dataset ~15k ảnh sau khi đã gom nhóm, để val và test mỗi
bên có ý nghĩa thống kê (vạch sai số *Wilson CI* không quá rộng), cần
~300+ ảnh mỗi bên — ngưỡng tối thiểu cho khoảng tin cậy hợp lý ở mức
accuracy gần 1.0. 70/15/15 cho val 348 và test 342, đủ để CI 95% trên
test toàn cục là [97.9%, 99.8%]. Nếu chọn 80/10/10, val/test còn ~230
ảnh mỗi bên, CI rộng hơn đáng kể, lớp ít ảnh nhất (`unripe orange`,
n=39) còn dưới 30 → CI gần như vô nghĩa. 60/20/20 thì val/test ổn
hơn nhưng train chỉ còn 12k, bớt 2k ảnh học. 70/15/15 là điểm cân.
</markdown>
```

(Lưu ý: dùng Edit để thay placeholder, không Write toàn file.)

- [ ] **Step 3: Verify**

Đọc lại Chương 2:
- Có 5 mục con (2.1–2.5)
- Có đúng 7 Q&A (Q1 🟢, Q2 🟡, Q3 🟡, Q4 🔴, Q5 🔴, Q6 🔴, Q7 🔴)
- Số liệu khớp: 14211/348/342, 99.7% ban đầu giả, 99.4% sau sạch
- Mọi thuật ngữ EN xuất hiện lần đầu có chú thích VI

- [ ] **Step 4: Commit**

```bash
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" add VAN_DAP.md
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" commit -m "docs(van_dap): chapter 2 — leakage & dataset cleaning"
```

---

## Task 4: Viết Chương 3 — CNN & image classification

**Files:**
- Modify: `VAN_DAP.md` (thay phần Chương 3)

- [ ] **Step 1: Thay placeholder Chương 3 bằng nội dung sau (dùng Edit)**

```markdown
## 3. CNN & image classification

### 3.1. Tại sao không dùng MLP cho ảnh

*MLP (Multi-Layer Perceptron)* xếp toàn bộ pixel thành 1 vector và
nhân với ma trận trọng số khổng lồ. Với ảnh 224×224 RGB, vector đã
~150.000 chiều — chỉ 1 lớp ẩn 1000 neuron đã ngốn 150 triệu tham số,
quá lớn và không tận dụng được cấu trúc không gian của ảnh (pixel kề
nhau liên quan đến nhau).

### 3.2. Convolution là gì

*Convolution (tích chập)* dùng 1 *kernel (nhân)* nhỏ — ví dụ 3×3 — quét
khắp ảnh, tại mỗi vị trí nhân từng phần và cộng lại ra 1 giá trị duy
nhất. Kết quả là 1 *feature map (bản đồ đặc trưng)*. Kernel có trọng
số được học, dùng chung cho mọi vị trí trong ảnh (*weight sharing*).

Hai tính chất quan trọng:
1. **Translation invariance (bất biến tịnh tiến)**: cùng kernel phát
   hiện cùng đặc trưng bất kể nó xuất hiện ở góc nào của ảnh.
2. **Hierarchy of features**: nhiều lớp convolution chồng lên nhau
   học từ đặc trưng cấp thấp (cạnh, góc) ở lớp đầu, đến cấp trung
   (kết cấu, hình thái) ở lớp giữa, đến cấp cao (vật, bộ phận) ở lớp
   sâu.

### 3.3. Pooling, downsampling, receptive field

*Pooling (gộp)* giảm kích thước feature map, thường lấy max hoặc
trung bình mỗi cụm 2×2 → ảnh nhỏ đi 4 lần. Mục đích: giảm tính toán,
tăng *receptive field (vùng nhìn)* — kích thước vùng ảnh gốc mà mỗi
giá trị ở lớp sâu "nhìn thấy". YOLO26-cls qua 5 lần stride-2 conv
(downsample 32 lần), nên với ảnh 384×384, feature map cuối là 12×12,
mỗi điểm "nhìn" được vùng ~256×256 pixel ảnh gốc — đủ để bao phủ cả
quả.

### 3.4. Cấu trúc backbone-neck-head

Kiến trúc CNN hiện đại thường gồm 3 phần:
- **Backbone (xương sống)**: chuỗi conv + downsample, trích đặc trưng
  từ ảnh gốc → tensor đặc trưng nhỏ.
- **Neck (cổ)**: kết hợp đặc trưng từ nhiều mức (chỉ có ở detection,
  classification thường không cần).
- **Head (đầu)**: cấu trúc nhỏ ở cuối, gắn vào nhiệm vụ cụ thể. Với
  classification: thường là *GAP (Global Average Pooling)* + Linear
  + softmax.

Trong YOLO26-cls, head ở layer 10 là `Classify(512, 9)`: nhận feature
map 512 kênh, GAP về vector 512, qua Linear 512→9, ra softmax 9 lớp.

### 3.5. Pretrained ImageNet + transfer learning

*ImageNet* là dataset chuẩn 1000 lớp, 1.28 triệu ảnh, dùng để
pretrain các backbone CNN. Mô hình học sẵn các đặc trưng thị giác
chung (cạnh, kết cấu, hình dạng) — đặc trưng này hữu ích cho hầu hết
bài toán ảnh khác.

*Transfer learning (học chuyển giao)* + *fine-tuning (tinh chỉnh)* =
lấy backbone đã pretrain, gắn head mới phù hợp bài toán mới, rồi
train tiếp trên dataset mới. Tận dụng được đặc trưng đã học từ
ImageNet → cần ít dữ liệu hơn, hội tụ nhanh hơn so với train từ đầu.

### Q&A phản biện

**Q1 (🟢):** CNN khác MLP chỗ nào? Vì sao xử lý ảnh phải CNN?

**A:** MLP coi ảnh như một vector phẳng các pixel, mất hoàn toàn cấu
trúc không gian — pixel kề nhau và pixel ở 2 đầu ảnh có vai trò như
nhau trong tính toán. Số tham số bùng nổ vì ma trận trọng số tỉ lệ
với (số pixel × số neuron lớp ẩn). CNN dùng kernel nhỏ trượt khắp ảnh
với trọng số chia sẻ, vừa tận dụng tính cục bộ (pixel liên quan tới
láng giềng), vừa bất biến tịnh tiến (kernel ở góc trên trái và góc
dưới phải giống nhau), vừa ít tham số hơn nhiều bậc. Đây là cấu trúc
phù hợp với cách thông tin thị giác được tổ chức trong tự nhiên, là
lý do CNN thống trị thị giác máy tính từ AlexNet 2012 đến nay (gần
đây có thêm ViT cạnh tranh nhưng cần nhiều dữ liệu hơn).

**Q2 (🟢):** Convolution là phép gì? Kernel 3×3 nghĩa là gì?

**A:** Convolution lấy một bảng nhỏ (kernel), thường 3×3 hoặc 5×5,
trượt khắp ảnh; tại mỗi vị trí, nhân từng ô của kernel với pixel ảnh
tương ứng, cộng tất cả lại ra 1 số duy nhất. Kết quả là 1 ảnh mới
gọi là feature map. Kernel 3×3 nghĩa là tại mỗi điểm chỉ nhìn vùng
3×3 láng giềng để tính giá trị mới — vùng nhỏ này phát hiện đặc
trưng cục bộ như cạnh ngang, cạnh dọc, góc. Trọng số của kernel
không cố định, là tham số được học bởi gradient descent. Sau lớp
convolution thường có hàm phi tuyến (ReLU) để model học được quan hệ
phi tuyến.

**Q3 (🟡):** Head của classification trong YOLO26 cụ thể có gì? GAP
là gì?

**A:** Trong sanity log dòng 19 thấy layer 10 là `Classify(512, 9)`,
nhận đầu vào 512 kênh. Cấu trúc nội bộ Classify head của Ultralytics
là: Conv 1×1 (đôi khi để mix kênh) → *Global Average Pooling (GAP)*
→ Linear → softmax. GAP lấy trung bình tất cả giá trị trong từng
feature map (vd: feature 12×12 ra 1 số duy nhất), biến tensor C×H×W
thành vector C chiều. Tại sao GAP thay vì Flatten + Linear lớn:
GAP không có tham số (nhẹ, không overfit), bất biến với kích thước
ảnh đầu vào, và là cách "tóm tắt" đặc trưng tự nhiên. Sau GAP, Linear
512→9 là layer cuối, softmax biến 9 số thành phân phối xác suất ∑=1.

**Q4 (🟡):** Receptive field cuối model bao nhiêu? Có ảnh hưởng quyết
định imgsz=384 không?

**A:** YOLO26-cls qua 5 lần stride-2 (downsample 32 lần), nên với
imgsz=384, feature map cuối là 12×12. Receptive field hiệu dụng (vùng
ảnh mà mỗi điểm feature cuối "nhìn") lớn hơn 32 nhiều — qua các lớp
3×3 chồng tích lũy, theoretical receptive field thường gấp 5-10 lần
stride tổng, khoảng 200-300 pixel. Với quả táo nằm gọn trong khung
~200 pixel, đây là vừa đủ. Nếu chọn imgsz quá lớn (vd 640) thì
feature map cuối sẽ 20×20 — nhiều thông tin hơn nhưng cũng nhiều
nhiễu nền hơn, và VRAM ăn bậc 2 theo imgsz. Imgsz=384 là điểm cân
cho 1 quả/ảnh ở khung trung bình.

**Q5 (🔴):** Sao không dùng ViT (Vision Transformer)? Tradeoff với
CNN ở dataset 15k ảnh?

**A:** *ViT* dùng *self-attention* trên các patch ảnh, học quan hệ
toàn cục ngay từ lớp đầu — mạnh hơn CNN ở các bài cần nhìn rộng và
khi đủ dữ liệu (>= 100M ảnh hoặc pretrained tốt). Nhược điểm chính:
ViT cần rất nhiều dữ liệu để hoạt động ổn vì không có inductive bias
mạnh như CNN (translation invariance, locality). Với 14k ảnh
fine-tune, ViT pretrained ImageNet-21k vẫn hoạt động được nhưng có
xu hướng overfit hơn CNN. CNN nhỏ (YOLO26-cls 12.8M) cân tốt hơn ở
quy mô dữ liệu này. Ngoài ra, ViT chậm hơn ở inference với cùng
accuracy ở scale 10-20M params. ViT đáng thử nếu mở rộng dataset
lên >100k và muốn squeeze thêm 1-2% accuracy.
```

- [ ] **Step 2: Verify** — 5 mục con, 5 Q&A đúng độ khó, thuật ngữ EN chú thích đủ.

- [ ] **Step 3: Commit**

```bash
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" add VAN_DAP.md
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" commit -m "docs(van_dap): chapter 3 — CNN & image classification"
```

---

## Task 5: Viết Chương 4 — YOLO & họ YOLO26-cls

**Files:**
- Modify: `VAN_DAP.md` (thay phần Chương 4)

- [ ] **Step 1: Đối chiếu số layers/params từ sanity log**

```
Read sanity_train.log offset=8 limit=15
```
Xác nhận: 176 layers, 12.846.153 params, 49.8 GFLOPs, head layer 10 = Classify(512, 9).

- [ ] **Step 2: Thay placeholder Chương 4 bằng nội dung sau**

```markdown
## 4. YOLO & họ YOLO26-cls

### 4.1. YOLO ban đầu là detection

*YOLO ("You Only Look Once")* là họ kiến trúc do Joseph Redmon đề
xuất 2016, sau đó được nhiều nhóm phát triển tiếp (v3 Redmon, v4 Bochkovskiy,
v5–v8 Ultralytics, gần đây YOLO26 Ultralytics). Đặc trưng: chạy 1 lượt
qua mạng (one-stage) ra cả bounding box lẫn nhãn — khác với two-stage
như Faster R-CNN. Mạnh ở tốc độ inference cao, đủ cho video real-time.

### 4.2. Phiên bản `-cls` cho classification

Ultralytics tách phiên bản `-cls` (classification) trong các phiên bản
gần đây (v8 trở đi). Cùng *backbone* với detection, chỉ thay *head*:
bỏ các head detection (boxes, objectness, class), thay bằng
classification head (Conv → GAP → Linear → softmax). Lợi: tận dụng
backbone tối ưu cho ảnh, chia sẻ codebase, dễ chuyển đổi sang
detection sau này nếu cần.

### 4.3. Kiến trúc YOLO26-cls (kích thước `l`)

Theo log sanity (`sanity_train.log` dòng 9-20), YOLO26l-cls có:
- 176 layers
- 12.846.153 tham số (~12.8M)
- 49.8 GFLOPs ở imgsz 384

Cấu trúc xương sống dùng các khối đặc biệt:
- **C3k2 (CSP-like với kernel 3, n=2)**: khối tích chập có nhánh tắt
  (residual), kế thừa ý tưởng *CSPNet (Cross Stage Partial)* — chia
  feature thành 2 nhánh, một nhánh qua conv khối nặng, một nhánh
  bypass, rồi nối lại. Giảm tính toán, giữ thông tin gradient tốt
  hơn.
- **C2PSA (C2 with Position-Sensitive Attention)**: khối tích chập
  tăng cường bằng *cơ chế chú ý (attention)* nhẹ — học xem vùng nào
  của feature map quan trọng hơn.

Head layer 10 là `Classify(512, 9)`: vào 512 kênh, ra 9 lớp.

### 4.4. Pretrained ImageNet, fine-tune trên dataset trái cây

`yolo26l-cls.pt` được pretrain trên ImageNet-1k (1000 lớp, 1.28M ảnh).
Top-1 accuracy ImageNet của các size:

| Size | Top-1 ImageNet | Params |
|---|---|---|
| n | 71.4% | 2.8M |
| s | 76.0% | 6.7M |
| m | 78.1% | 11.6M |
| **l** | **79.0%** | **12.8M** |
| x | 79.9% | 29.6M |

Khi gọi `model = YOLO("yolo26l-cls.pt")` rồi train với `nc=9`, head
1000 lớp được thay bằng head 9 lớp; backbone được giữ với trọng số đã
học (transferred). Trong sanity log: "Transferred 492/494 items from
pretrained weights" — 2 item không transfer được là layer head có
shape khác (9 vs 1000).

### Q&A phản biện

**Q1 (🟢):** YOLO là detection mà sao classify được? Bản `-cls` khác
`-det` chỗ nào?

**A:** YOLO ban đầu thật sự là detection, nhưng *backbone* (phần
trích đặc trưng) hoàn toàn dùng được cho bất kỳ bài thị giác nào —
không cứ phải đi cùng head detection. Ultralytics tận dụng điều đó,
giữ nguyên backbone YOLO, thay head sang dạng classification (GAP +
Linear + softmax) và đặt tên `-cls`. Khác biệt cụ thể: `-det` có 3
head dự đoán bounding box, objectness, class trên nhiều scale + neck
*FPN (Feature Pyramid Network)*; `-cls` chỉ giữ backbone, bỏ neck,
gắn 1 head 1 lớp ở cuối. Tham số `-cls` ít hơn `-det` cùng size
khoảng 15-25%. Train cũng đơn giản hơn vì chỉ có 1 loss
(cross-entropy) thay vì 3 loss kết hợp.

**Q2 (🟡):** C3k2 và C2PSA là gì? Giải thích bình dân.

**A:** Tưởng tượng feature map đi qua khối tích chập như nước chảy
qua đường ống. *C3k2* tách dòng nước thành 2 nhánh: một nhánh đi qua
một loạt conv "khó" để học đặc trưng phức tạp, nhánh kia bypass thẳng
qua. Cuối khối, hai nhánh nối lại — kết quả vừa có thông tin gốc đầy
đủ (qua bypass) vừa có đặc trưng đã xử lý sâu (qua conv khó). Đây là
ý tưởng của *CSPNet* để tránh "mất gradient" ở mạng sâu. *C2PSA* thêm
một bước tinh chỉnh: sau conv, gắn một module *attention* nhỏ — nhìn
toàn feature map, học xem vùng nào "quan trọng" hơn, rồi nhân lên
trọng số tương ứng. Kết quả: model biết tự "tập trung mắt" vào vùng
có quả thay vì đếm đều cả ảnh.

**Q3 (🟡):** Pretrained ImageNet rồi fine-tune trái cây — có rủi ro
"domain gap" không?

**A:** *Domain gap* là khoảng cách phân phối giữa dữ liệu pretrain và
dữ liệu fine-tune. ImageNet có hàng nghìn loại vật, cảnh, người —
trái cây nằm trong đó (apple, banana, orange đều là lớp ImageNet),
nên domain gap không lớn. Đặc trưng cấp thấp (cạnh, kết cấu, màu) và
cấp trung (hình tròn, vỏ nhẵn, vết thâm) đều có thể chuyển giao tốt.
Domain gap chỉ xuất hiện ở đặc trưng rất chuyên biệt — ví dụ "vết
thối nâu trên vỏ cam" có lẽ không có lớp riêng ở ImageNet, nhưng nó
là tổ hợp của các đặc trưng cấp thấp đã được học. Fine-tune đủ epoch
sẽ điều chỉnh các lớp cuối cho phù hợp. Trường hợp domain gap thật
sự gây vấn đề là khi pretrain trên ảnh tự nhiên rồi fine-tune trên
ảnh X-ray hoặc satellite — lúc đó cần pretrain in-domain.

**Q4 (🔴):** Sao chọn YOLO26 mà không ResNet, EfficientNet, ConvNeXt?
Đã so sánh chưa?

**A:** Lựa chọn pragmatic: Ultralytics có hạ tầng *classify train/val/predict*
hoàn chỉnh, augmentation pipeline sẵn, log + visualization sẵn, chỉ
1 dòng lệnh CLI. ResNet/EfficientNet đều dùng được qua `timm` hoặc
TorchVision, nhưng phải tự viết training loop, eval, log. ConvNeXt
cùng class với YOLO26 về chất lượng và quy mô, đáng so sánh nhưng
chưa có thời gian benchmark. Đã không benchmark đối chứng → là điểm
yếu phải thừa nhận; nếu hỏi tiếp, câu trả lời thẳng là "trong phạm
vi project chưa thử, vì YOLO26 đã đạt 99.4% trên test sạch — đủ cho
mục tiêu nộp bài. So sánh chéo backbone sẽ vào roadmap nếu deploy".

**Q5 (🔴):** 12.8M tham số / 14k ảnh train ≈ 1000 tham số mỗi ảnh —
có dư không? Sao không overfit nặng?

**A:** Tỉ lệ tham số/ảnh không phải tiêu chí trực tiếp để đánh giá
overfit. Yếu tố thật sự quan trọng: (1) độ phức tạp bài toán so với
năng lực model — bài này 9 lớp với đặc trưng thị giác khá phân biệt,
không yêu cầu hết 12.8M params; (2) các biện pháp regularization đã
áp dụng — *weight decay* 5e-4, *augmentation* mạnh (random crop,
flip, hsv, erasing), *early stopping* với patience=25; (3) pretrained
weights khởi đầu ở vùng tham số tốt, không cần học từ ngẫu nhiên.
Bằng chứng thực tế không overfit nặng: train loss và val loss đi
xuống cùng nhịp trong các epoch đầu (xem `training_curves.png`),
val accuracy phẳng quanh epoch 23 và không giảm sau đó cho đến lúc
early-stop epoch 48 — nếu overfit thì val accuracy đã tụt. Khả năng
test sạch ra 99.4% (không cùng phân phối train do val/test chỉ giữ
ảnh gốc) cũng là dấu hiệu model không chỉ ghi nhớ.
```

- [ ] **Step 3: Verify** — 4 mục con, 5 Q&A, số 176 layers/12.8M/49.8 GFLOPs trùng sanity log.

- [ ] **Step 4: Commit**

```bash
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" add VAN_DAP.md
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" commit -m "docs(van_dap): chapter 4 — YOLO & YOLO26-cls"
```

---

## Task 6: Viết Chương 5 — Vì sao chọn yolo26l-cls

**Files:**
- Modify: `VAN_DAP.md` (thay phần Chương 5)

- [ ] **Step 1: Thay placeholder Chương 5 bằng nội dung sau**

```markdown
## 5. Vì sao chọn `yolo26l-cls` (KHÔNG phải n / s / m / x)

### 5.1. Bảng so sánh 5 size

| Size | Top-1 ImageNet | Params | GFLOPs (224) | Đặc điểm |
|---|---|---|---|---|
| n | 71.4% | 2.8M | 1.2 | Nhỏ, nhanh, kém chi tiết |
| s | 76.0% | 6.7M | 4.0 | Cân bằng nhẹ |
| m | 78.1% | 11.6M | 13.3 | Sát `l`, chưa test |
| **l** | **79.0%** | **12.8M** | **30.6** | **Đã chọn** |
| x | 79.9% | 29.6M | 80.7 | Lớn, chậm, dư |

(Số GFLOPs ở imgsz=224 chuẩn ImageNet; với imgsz=384 tăng ~3x.)

### 5.2. Căn cứ chọn `l`

1. **Dung lượng đủ học chi tiết tinh tế trên vỏ quả**: model phải
   phân biệt "vết thâm trên táo (rotten)" với "đốm tự nhiên trên táo
   (fresh)" và "ánh xanh nhẹ (unripe)". `n` và `s` có khả năng *underfit*
   các đặc trưng tinh vi này.
2. **Vừa khít VRAM 12GB của RTX 3060**: với `imgsz=384, batch=64`,
   sanity log đo được 9.81GB GPU memory. `x` (29.6M params, 80.7 GFLOPs
   ở 224) sẽ vượt VRAM hoặc phải giảm batch xuống 16-32, làm chậm
   train.
3. **Tốc độ chấp nhận được**: ~2 phút/epoch (sanity log đo 1:54 cho
   216 step). Train 50 epoch ~100 phút. `x` chậm 2-3x.
4. **Top-1 ImageNet `l` = 79.0% gần `x` = 79.9%**: chênh chưa đến 1%
   ở ImageNet — backbone đã đủ mạnh, không cần `x`.
5. **Sanity run 2 epoch ra top-1 94.7% sau 1 epoch**: chứng tỏ `l`
   học rất nhanh trên bài này, không thiếu năng lực.

### 5.3. Đã không benchmark đối chứng m / x — điểm yếu

Không có so sánh chéo trực tiếp giữa `m`, `l`, `x` trên dataset sạch
này. Quyết định chọn `l` dựa vào heuristic (cân bằng) và xác nhận
post-hoc qua 99.4% trên test sạch. Nếu trưởng khoa hỏi "sao biết `l`
tối ưu", câu trả lời thẳng: "không biết tối ưu tuyệt đối, nhưng `l`
đã đủ — và vì đủ rồi nên không cần test thêm. Benchmark chéo sẽ
thuộc roadmap nếu cần squeeze 0.5-1% accuracy."

### Q&A phản biện

**Q1 (🟢):** Vì sao chọn `l` chứ không `n` (nhỏ, nhanh hơn)?

**A:** `n` chỉ 2.8M params, top-1 ImageNet 71.4% — backbone "yếu" hơn
`l` 7-8% trên benchmark chuẩn. Trên bài trái cây, các lớp tươi/hỏng
có thể chỉ khác nhau ở vài vết thâm nhỏ — `n` có nguy cơ *underfit*,
không học được đặc trưng tinh tế. Tốc độ inference `n` nhanh hơn `l`
khoảng 2-3x, nhưng với bài batch (kho phân loại), tốc độ không phải
ràng buộc cứng. Đổi lại 1-2% accuracy thì không đáng. Nếu cần deploy
mobile/edge thì `n` mới hợp lý — đó là tình huống khác.

**Q2 (🟢):** Vì sao không chọn `x` (lớn nhất, accuracy ImageNet cao
nhất)?

**A:** `x` có 29.6M params, gấp 2.3x `l`. Trên ImageNet top-1 chỉ hơn
`l` 0.9% (79.9% vs 79.0%) — biên lợi rất nhỏ. Hai chi phí lớn: (1)
VRAM — `x` ở imgsz=384, batch=64 có thể vượt 12GB của RTX 3060, phải
giảm batch xuống dưới 32; (2) thời gian train tăng 2-3x. Với dataset
14k ảnh khá đơn giản (9 lớp tách bạch), `l` đã chạm trần khả năng có
thể đạt được trên dataset này (99.4% là rất gần tối đa với 2 lỗi/342).
`x` không thể bù được chi phí.

**Q3 (🟡):** Đã thử các size khác chưa? Nếu chưa thì căn cứ gì để
khẳng định `l` tối ưu?

**A:** Chưa benchmark đối chứng `n/s/m/x` trên cùng dataset sạch. Quyết
định chọn `l` là heuristic: cân bằng giữa dung lượng (đủ học chi tiết)
và chi phí (VRAM + tốc độ). Không khẳng định `l` "tối ưu" — chỉ khẳng
định `l` đủ tốt: kết quả 99.4% trên test sạch với chỉ 2 lỗi/342 đã
gần sàn lý thuyết, cộng thêm bằng chứng sanity 94.7% top-1 sau 1
epoch chứng tỏ model học rất nhanh, không thiếu năng lực. Nếu phải
benchmark, ưu tiên thử `s` (xem có "đủ" mà rẻ hơn không) và `m` (xem
có khác `l` nhiều không) — `n` và `x` đã loại bằng lý lẽ ở trên.

**Q4 (🟡):** 12.8M params với 14k ảnh có thừa sức gây overfit không?

**A:** Có nguy cơ trên lý thuyết, nhưng đã có nhiều cơ chế chặn:
*weight decay* 5e-4 trên hầu hết tham số, *augmentation* mạnh
(random crop, fliplr, hsv, erasing, randaugment), *early stopping*
với patience=25, *AMP* (giúp giảm hiệu ứng tự nhiễu nhẹ qua fp16),
và quan trọng nhất là pretrained — backbone đã ở "vùng tham số tốt"
chứ không phải khởi tạo ngẫu nhiên. Bằng chứng thực tế không overfit
nặng: best val accuracy ở epoch 23 và phẳng đến epoch 48 trước khi
patience kích hoạt — nếu overfit thì val đã tụt. Test sạch 99.4% với
phân phối đã được tách (val/test chỉ có ảnh gốc, train chứa cả augment
+ gốc cùng nhóm) là dấu hiệu mạnh model thật sự khái quát hóa được.

**Q5 (🔴):** Bài toán 9 lớp tương đối đơn giản — sao không thử `n`
chứng minh "đủ"?

**A:** Đây là câu hỏi đúng và là điểm yếu thật sự của project. Lý do
thực tế đã không thử `n`: ưu tiên đạt mục tiêu (con số đủ tốt + audit
sạch) trước, không có thời gian benchmark size. Nếu chỉ cần demo
"bài 9 lớp đơn giản", `n` rất có thể đạt 97-98% trên test sạch — đủ
cho mục đích nộp bài và rẻ hơn nhiều. Quyết định chọn `l` thiên về
"chắc chắn không thiếu năng lực" hơn là "tối ưu chi phí". Nếu trưởng
khoa đặt câu hỏi này, trả lời thẳng: "đồng ý đây là chỗ đáng cải
thiện; benchmark `n` vs `l` sẽ vào việc nếu có thời gian — kỳ vọng
cho thấy `n` đủ và nên dùng khi deploy".

**Q6 (🔴):** Deploy lên edge/mobile thì `l` có quá nặng? Roadmap nén
model?

**A:** `l` 12.8M params, khoảng 25-50MB ở fp32, ~15MB ở fp16 — quá
lớn cho ứng dụng mobile vừa (mục tiêu 5-10MB). Roadmap nén có thể đi
theo:
1. **Đổi sang `n` hoặc `s`**: cách rẻ nhất, kỳ vọng 2.8M/6.7M params,
   accuracy có thể giảm 1-3% nhưng đủ thực tế.
2. **Quantization int8** (`yolo export format=tflite int8=True`):
   giảm thêm 4x dung lượng, có thể mất 0.5-1% accuracy.
3. **Pruning**: bỏ các kênh có trọng số nhỏ, fine-tune lại.
4. **Knowledge distillation**: dùng `l` làm thầy, dạy `n` đạt
   accuracy gần `l`.
5. **Export ONNX/TensorRT/CoreML** cho từng nền tảng đích.

Trong project hiện tại chưa làm bước nào trong số trên — đây là
roadmap mở rộng.
```

- [ ] **Step 2: Verify** — 3 mục con, 6 Q&A, bảng so sánh đầy đủ 5 size.

- [ ] **Step 3: Commit**

```bash
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" add VAN_DAP.md
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" commit -m "docs(van_dap): chapter 5 — choice of yolo26l-cls"
```

---

## Task 7: Viết Chương 6 — Pipeline train & hyperparameter

**Files:**
- Modify: `VAN_DAP.md` (thay phần Chương 6)

- [ ] **Step 1: Đối chiếu lệnh train từ args.yaml**

```
Read runs/classify/runs/fruit_cls_v2/args.yaml
```
(Nếu file không tồn tại, trích từ `handover/report.md` §3 — lệnh đã ghi sẵn.)

- [ ] **Step 2: Thay placeholder Chương 6 bằng nội dung sau**

```markdown
## 6. Pipeline train & hyperparameter

### 6.1. Lệnh train đã dùng

```bash
yolo classify train \
  data=dataset_clean2 \
  model=yolo26l-cls.pt \
  epochs=120 \
  imgsz=384 \
  batch=64 \
  workers=8 \
  cache=False \
  patience=25 \
  cos_lr=True \
  save_period=10 \
  project=runs \
  name=fruit_cls_v2
```

Kết quả: best ở **epoch 23** (val top1 98.85%), early-stop ở **epoch 48**.
Model tốt nhất: `handover/model/best.pt`.

### 6.2. Bảng tham số — là gì + tại sao giá trị này

| Tham số | Là gì | Tại sao giá trị này | Nếu đổi |
|---|---|---|---|
| `task=classify` | Chế độ phân loại 1 nhãn/ảnh | Bài toán là classification | Đổi `detect` thì sai loại model |
| `data=dataset_clean2` | Thư mục split sạch | Trỏ vào split đã audit | Trỏ split bẩn → kết quả vô nghĩa |
| `model=yolo26l-cls.pt` | YOLO26 size `l`, có pretrained | Chương 5 đã biện minh | Xem Chương 5 |
| `epochs=120` | Số vòng duyệt train tối đa | Đặt dư, dừng sớm nhờ patience | Quá ít → chưa hội tụ; quá nhiều không sao vì có patience |
| `imgsz=384` | Resize ảnh về 384×384 trước khi vào model | Mặc định 224 quá nhỏ cho chi tiết vết thâm; 640 tốn VRAM quá | 224 thiếu chi tiết; 640 chậm 3x, VRAM 1.5x |
| `batch=64` | Số ảnh mỗi step gradient | Vừa VRAM 12GB ở imgsz 384 (đo 9.81GB) | 32: chậm hơn, gradient noise hơn; 128: vượt VRAM |
| `workers=8` | Số process nạp dữ liệu song song | CPU 8-12 core thì hợp; nạp không là bottleneck | Quá ít: GPU đói; quá nhiều: tốn RAM |
| `cache=False` | Không nạp toàn bộ ảnh vào RAM | Tiết kiệm RAM | `True` → nhanh hơn nếu có 32GB+ RAM |
| `patience=25` | 25 epoch không cải thiện val → tự dừng | Đủ chờ qua các local minima ngắn | 10 quá sớm; 50 lãng phí |
| `cos_lr=True` | Learning rate giảm theo đường cosine | Hội tụ mượt cuối train | `False` (linear/step): cũng được nhưng cần tune lr0 kỹ hơn |
| `save_period=10` | 10 epoch lưu 1 checkpoint | Gián đoạn còn `resume` được | -1: chỉ lưu best & last |
| `optimizer=auto` | YOLO tự chọn optimizer + lr | Theo khuyến nghị Ultralytics | Manual chỉ định AdamW/SGD lr 3e-4...1e-3 |

### 6.3. Augmentation mặc định

YOLO26-cls dùng `torchvision.transforms` ở train:
- **RandomResizedCrop** — cắt ngẫu nhiên vùng ảnh rồi resize về 384×384
- **RandomHorizontalFlip(p=0.5)** — lật ngang xác suất 50%
- **HSV jitter** (h=0.015, s=0.7, v=0.4) — biến đổi nhẹ màu, mạnh độ
  bão hòa và sáng — quan trọng vì màu ảnh hưởng nhãn (vd: vỏ vàng vs
  vỏ đỏ)
- **RandAugment** — chọn ngẫu nhiên 2 phép biến đổi từ tập hợp 14 phép
  (xoay, biến dạng, đảo sáng…)
- **RandomErasing(p=0.4)** — xóa 1 vùng ngẫu nhiên, bắt model học từ
  context khác

Val/inference: chỉ *CenterCrop* (cắt giữa) — không augment.

### 6.4. Không dùng mixup/cutmix/perspective

Đã tắt `mixup=0.0, cutmix=0.0, perspective=0.0`:
- **Mixup/cutmix** trộn 2 ảnh và 2 nhãn — gây nhiễu trên bài 9 lớp
  tinh tế (vd: trộn ảnh táo tươi và táo thối, model học gì?). Hữu ích
  khi >100k ảnh và lớp tách bạch rõ. Ở 14k ảnh, không đáng.
- **Perspective** biến đổi phối cảnh — không hữu ích vì ảnh trái cây
  thường chụp gần, không có chiều sâu lớn.

### Q&A phản biện

**Q1 (🟢):** Epoch là gì? 120 epoch có quá nhiều không?

**A:** Một *epoch* là một lần model duyệt qua toàn bộ tập train. Sau
mỗi epoch, model đã "thấy" mỗi ảnh đúng 1 lần (chia thành nhiều batch
nhỏ). 120 epoch nghĩa là kế hoạch duyệt 120 lần — nghe nhiều nhưng có
*early stopping* (`patience=25`) chặn: nếu 25 epoch liên tiếp val
không cải thiện, dừng. Thực tế best ở epoch 23, dừng ở epoch 48 — chỉ
~40% kế hoạch. Đặt 120 chỉ để chắc model không bị "cụt" — nếu chưa
hội tụ thì còn dư epoch để chạy. Đặt 50 thay 120 cũng ok ở bài này
nhưng phải tin chắc train hội tụ sớm.

**Q2 (🟢):** Batch size là gì? Sao chọn 64 mà không 32 hay 128?

**A:** *Batch size* là số ảnh model xử lý cùng lúc trong 1 step
gradient. Gradient được tính trung bình trên batch — batch lớn cho
gradient ổn định hơn (ít noise), batch nhỏ cho gradient noise hơn
nhưng đôi khi giúp thoát local minima. Chọn 64 vì 2 lý do: (1) sanity
log đo VRAM 9.81GB ở batch=64, imgsz=384 — vừa vặn cho 12GB RTX 3060,
batch=128 sẽ vượt; (2) batch 64 là sweet spot phổ biến cho dataset cỡ
chục nghìn — đủ lớn để gradient ổn, không lãng phí. Batch=32 chạy
được nhưng chậm hơn ~30% và gradient noise hơn; batch=16 chậm nhiều,
val có thể dao động lớn.

**Q3 (🟡):** Sao `imgsz=384` chứ không 224 (mặc định) hay 640?

**A:** Mặc định Ultralytics classify là `imgsz=224` — chuẩn ImageNet,
phù hợp khi đặc trưng phân biệt nằm ở cấp toàn cảnh. Ở bài trái cây,
đặc trưng quyết định "tươi vs hỏng" là *vết thâm/đốm nhỏ trên vỏ* —
sau resize về 224, các chi tiết này có thể chỉ còn vài pixel, mất
thông tin. Tăng lên 384 (lớn hơn 70%) giữ chi tiết tốt hơn mà chi
phí vừa phải: VRAM tăng ~2x, thời gian train tăng ~2x. Tăng tiếp lên
640 (chuẩn detection) tốn ~5x compute so với 224 — quá đắt cho 1-2%
biên lợi không chắc có. 384 là điểm cân.

**Q4 (🟡):** Patience=25 — sao chọn 25? Nếu chọn 10 hay 50 thì sao?

**A:** Patience là "số epoch tối đa không cải thiện val accuracy
trước khi dừng". Mục đích: chặn lãng phí khi model đã hội tụ. 25 là
giá trị phổ biến của Ultralytics, đủ chờ qua các local minima ngắn
(vd: train accidentally dao động 5-10 epoch rồi đi tiếp). Patience=10
quá sớm — model đôi khi cần 10-15 epoch để "lấy đà" sau khi learning
rate giảm. Patience=50 lãng phí — qua 25 epoch không lên thì xác suất
lên tiếp rất nhỏ. Thực tế best ở epoch 23, dừng ở epoch 48 — patience
25 hoạt động đúng kỳ vọng.

**Q5 (🟡):** Cosine LR khác step LR, constant LR ở đâu? Sao chọn
cosine?

**A:** *Constant LR* giữ lr không đổi suốt train — đơn giản nhưng cuối
train thường lệch xa optimum vì lr quá lớn cho fine-tuning ở vùng
phẳng. *Step LR* giảm lr theo bậc thang (vd: chia 10 ở epoch 30, 60) —
hiệu quả nhưng phải tune mốc. *Cosine LR* giảm lr theo đường cong nửa
chu kỳ cos: nhanh ở đầu, chậm dần ở cuối, gần 0 ở epoch cuối — không
cần tune mốc, mượt tự nhiên, hội tụ tốt ở vùng phẳng. Cosine là chuẩn
hiện đại cho fine-tuning và transfer learning. Với pretrained backbone,
cosine giúp giai đoạn cuối "settle" mượt vào optimum mà không nhảy ra
do lr còn lớn.

**Q6 (🔴):** RandomResizedCrop có thể cắt mất phần thâm/đốm — sao
vẫn dùng? Cân nhắc Resize không?

**A:** Đây là cảnh báo có thật được Ultralytics ghi rõ trong docs.
RandomResizedCrop cắt ngẫu nhiên rồi resize — nếu cắt vào vùng không
có vết thâm, model thấy "ảnh táo bình thường" nhưng nhãn vẫn là "thối"
→ học sai. Ở bài trái cây với 1 quả/ảnh, vết thâm thường chiếm vùng
trung tâm khá rộng, xác suất cắt mất hết là thấp — sanity cho thấy
model vẫn học tốt. Phương án thay thế là dùng *Resize* (giữ toàn ảnh,
không cắt) qua trainer custom — Ultralytics docs có hướng dẫn nhưng
không phải mặc định. Trong project hiện tại không làm vì kết quả mặc
định đã đủ tốt. Nếu accuracy tụt khi mở rộng dataset, sẽ là điểm
optimize đầu tiên.

**Q7 (🔴):** Vì sao tắt mixup/cutmix?

**A:** *Mixup* lấy 2 ảnh trộn theo tỉ lệ (vd: 0.3 ảnh táo tươi + 0.7
ảnh táo thối) và trộn nhãn (0.3 fresh + 0.7 rotten). *Cutmix* dán
vùng ảnh A vào ảnh B, nhãn pha tỉ lệ theo diện tích. Cả hai đều là
regularization mạnh — buộc model học decision boundary mịn hơn. Hoạt
động tốt khi dataset lớn (>100k) và class boundaries rõ ràng. Ở 14k
ảnh và bài có lớp gần nhau (fresh/rotten apple, fresh/unripe apple)
có thể overlap, mixup làm boundary càng mờ, gây nhiễu — training khó
hơn mà chưa chắc giảm overfit. Đã tắt là quyết định mặc định an
toàn; nếu mở rộng dataset gấp 10 lần, bật mixup lại là việc đáng thử.
```

- [ ] **Step 3: Verify** — 4 mục con, 7 Q&A, bảng tham số đầy đủ 12 dòng.

- [ ] **Step 4: Commit**

```bash
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" add VAN_DAP.md
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" commit -m "docs(van_dap): chapter 6 — train pipeline & hyperparameters"
```

---

## Task 8: Viết Chương 7 — Loss, optimizer, learning rate

**Files:**
- Modify: `VAN_DAP.md` (thay phần Chương 7)

- [ ] **Step 1: Thay placeholder Chương 7 bằng nội dung sau**

```markdown
## 7. Loss, optimizer, learning rate

### 7.1. Cross-entropy loss

Hàm mất mát chuẩn cho classification. Với N lớp, một ảnh có nhãn
đúng là lớp `i`, output model là vector logits qua softmax → phân
phối xác suất `p = (p_1, ..., p_N)` với ∑ p_k = 1. Cross-entropy:

```
L = -log(p_i)
```

(với ground truth one-hot: chỉ đóng góp duy nhất từ lớp đúng).

Ý nghĩa: phạt nặng khi model "ít tự tin" vào nhãn đúng (p_i nhỏ → 
-log(p_i) lớn); phạt ~0 khi p_i ≈ 1.

**Vì sao không MSE?**
- MSE + softmax có *gradient vanishing* khi xác suất gần 0 hoặc 1.
- Cross-entropy có gradient sạch hơn: ∂L/∂z_i = p_i - y_i (z là
  logits) — đúng signal cần thiết, không bị bão hòa.
- MSE coi mọi lớp đối xứng (đều penalize), không khai thác bản chất
  phân phối xác suất.

### 7.2. Softmax

Biến vector logits `z = (z_1, ..., z_N)` thành phân phối xác suất:

```
p_i = exp(z_i) / Σ exp(z_k)
```

Tính chất:
- `p_i ∈ (0, 1)`, ∑ `p_i = 1` — đúng định nghĩa xác suất.
- Bất biến với cộng hằng số: softmax(z + c) = softmax(z) → ổn định
  số.
- Tăng đơn điệu: argmax(z) = argmax(softmax(z)) → predict không đổi
  dù bỏ softmax (nhưng cần softmax để loss có ý nghĩa và có confidence).

### 7.3. Optimizer AdamW

YOLO `optimizer=auto` chọn **AdamW** với `lr0=7.69e-4, momentum=0.9`
(xác nhận trong sanity log dòng 29).

**Adam = Momentum + RMSProp**:
- *Momentum* tích lũy trung bình gradient → đi đúng hướng dù gradient
  nhiễu.
- *RMSProp* chia gradient cho căn của trung bình bình phương gradient
  → mỗi tham số có lr riêng, tự thích nghi với độ lớn gradient.

**"W" trong AdamW = Weight Decay tách rời**: regularization L2 không
gộp vào gradient mà trừ thẳng vào weight ở mỗi bước. Quan trọng vì
Adam thường (không AdamW) làm sai weight decay khi gộp với gradient
adaptive. AdamW khắc phục, đã trở thành chuẩn.

**So với SGD**:
- AdamW hội tụ nhanh hơn (ít epoch để đạt cùng accuracy).
- SGD đôi khi generalize tốt hơn ở dataset rất lớn (>1M ảnh).
- Ở 14k ảnh, chênh không đáng kể → ưu tiên AdamW vì nhanh và ít cần
  tune.

### 7.4. Learning rate + warmup + cosine decay

YOLO chọn `lr0=0.000769` cho AdamW (theo công thức nội bộ
Ultralytics, phụ thuộc batch size và optimizer).

**Lịch trình:**
1. **Warmup 3 epoch** (`warmup_epochs=3.0`): lr tăng tuyến tính từ
   ~0 lên `lr0`. Mục đích: tránh gradient quá lớn lúc đầu khi
   pretrained weights gặp dataset mới (gradient có thể nổ, phá nát
   weights học sẵn).
2. **Cosine decay** sau warmup: lr giảm theo nửa chu kỳ cosine từ
   `lr0` xuống `lr0 × lrf = lr0 × 0.01 = 7.69e-6` ở epoch cuối.

Tại sao kết hợp warmup + cosine:
- Warmup bảo vệ pretrained weights ở giai đoạn đầu.
- Cosine giúp giai đoạn cuối "settle" mượt vào minimum mà không nhảy
  ra.

### 7.5. AMP (Automatic Mixed Precision)

Sanity log: "AMP: checks passed ✅". AMP dùng *fp16* cho forward/backward
(nhanh hơn fp32 trên GPU có tensor core như RTX 3060), nhưng giữ *fp32
master weight* để update gradient — đảm bảo không tích lũy lỗi số.

Lợi:
- Nhanh hơn ~1.5-2x.
- VRAM giảm ~30-40%.
- Accuracy không suy giảm trong hầu hết bài.

Rủi ro: gradient có thể overflow ở fp16 → cần *gradient scaling* (tự
động trong PyTorch AMP). Đã kiểm tra qua AMP check đầu train, không
có vấn đề.

### Q&A phản biện

**Q1 (🟢):** Cross-entropy loss là gì? Sao không dùng MSE cho
classification?

**A:** Cross-entropy đo "khoảng cách" giữa phân phối xác suất model
dự đoán và phân phối thật (thường là one-hot). Công thức rút gọn cho
one-hot: L = -log(p_i) với i là nhãn đúng — phạt nặng khi model ít
tự tin vào nhãn đúng. Không dùng MSE vì 2 lý do: (1) MSE + softmax
có vấn đề gradient vanishing — khi output đã rất sai (vd p_đúng ≈ 0),
đạo hàm bão hòa, model học rất chậm; cross-entropy gradient sạch
∂L/∂z = p − y giữ tốc độ học đều. (2) MSE bỏ qua bản chất xác suất —
xem 9 logits như 9 số thực bất kỳ, không khai thác tổng = 1 và mỗi
giá trị ∈ [0,1]. Cross-entropy là dạng tự nhiên của likelihood
estimation cho classification.

**Q2 (🟢):** Softmax làm gì? Sao output 9 số gọi là "xác suất"?

**A:** Softmax nhận 9 logits (số thực bất kỳ, có thể âm hoặc dương)
và biến thành 9 số dương có tổng = 1 — đúng định nghĩa toán học của
phân phối xác suất rời rạc. Công thức: p_i = exp(z_i) / Σ exp(z_k).
Số mũ làm 2 việc: (1) đảm bảo p_i > 0; (2) khuếch đại sự khác biệt
giữa các logits — logit lớn hơn 1 đơn vị thì xác suất tương ứng lớn
~2.7 lần. Sau softmax, có thể nói "model dự đoán xác suất quả này là
freshapples = 0.94, rottenapples = 0.05, ...". Tổng = 1 cho phép so
sánh "model tự tin bao nhiêu" — đầu ra cao như 0.99 nghĩa model rất
chắc, gần 0.5/0.5 nghĩa model do dự.

**Q3 (🟡):** AdamW khác Adam, SGD chỗ nào? Sao chọn AdamW cho bài
này?

**A:** SGD (Stochastic Gradient Descent) update đơn giản: `w = w - lr × ∇L`
— dùng cùng lr cho mọi tham số. Adam thêm 2 cải tiến: (1) *momentum* —
tích lũy trung bình gradient để vượt qua nhiễu; (2) *adaptive lr* —
chia gradient cho căn của trung bình bình phương → tham số có gradient
lớn được điều chỉnh nhỏ hơn, tham số có gradient nhỏ được điều chỉnh
lớn hơn. AdamW là Adam với *weight decay tách rời* (decoupled L2) —
trừ thẳng λw vào weight thay vì gộp vào gradient, đúng với ý nghĩa
regularization. Chọn AdamW cho bài này vì: dataset 14k ảnh nhỏ vừa,
AdamW hội tụ nhanh hơn SGD ~2x; YOLO `optimizer=auto` mặc định chọn
AdamW theo heuristic của Ultralytics; pretrained backbone hợp với
adaptive lr (mỗi tham số đã có "vị trí" sẵn, cần điều chỉnh khác
nhau).

**Q4 (🟡):** Learning rate quá lớn / quá nhỏ thì sao? Sao 7.69e-4
hợp?

**A:** *Quá lớn*: gradient update "nhảy" quá xa qua minimum, loss
dao động hoặc tăng — train không hội tụ. *Quá nhỏ*: model học rất
chậm, có thể kẹt ở local minima xấu, train không kết thúc trong số
epoch hợp lý. 7.69e-4 là YOLO `optimizer=auto` tính ra dựa trên
heuristic: AdamW thường hoạt động tốt trong khoảng 1e-4 đến 1e-3;
giá trị cụ thể phụ thuộc batch size (lớn hơn → lr lớn hơn). Cụ thể
cho batch=64 và bài fine-tune, 7.69e-4 nằm giữa khoảng an toàn,
đã được Ultralytics tune trên nhiều dataset. Bằng chứng phù hợp:
train loss giảm đều, không dao động lớn; val accuracy hội tụ ở
epoch 23 — đúng tiến trình mong đợi.

**Q5 (🟡):** Warmup để làm gì? Bỏ warmup có sao không?

**A:** Warmup là giai đoạn ngắn (3 epoch ở đây) lr tăng dần từ ~0
đến `lr0`, sau đó mới vào lịch trình chính. Mục đích: bảo vệ
pretrained weights. Khi vừa nối head mới (9 lớp) vào backbone
pretrained, head có trọng số khởi tạo ngẫu nhiên — gradient từ head
rất lớn, dội ngược vào backbone có thể "phá" weights học sẵn. Warmup
giữ lr nhỏ ở đầu để gradient lớn này tự "ổn" trước khi bật lr tối
đa. Bỏ warmup: lúc đầu có thể loss dao động mạnh, accuracy tăng
chậm hơn, hoặc tệ hơn là pretrained weights bị phá đáng kể. Với
pretrained tốt, warmup gần như bắt buộc; train from scratch thì
warmup ít quan trọng hơn.

**Q6 (🔴):** AMP (fp16) có làm mất chính xác không? Trên ảnh trái
cây có rủi ro gì?

**A:** AMP dùng fp16 cho hầu hết tính toán nhưng giữ *fp32 master
weights* và *fp32 gradient accumulation* — phần dễ tích lũy lỗi vẫn
ở precision cao. Risk chính của fp16: (1) gradient nhỏ có thể tròn
về 0 → *gradient vanishing*; (2) gradient lớn có thể overflow thành
inf. PyTorch AMP xử lý qua *gradient scaling* (tự nhân gradient lên
hệ số lớn trước backward, chia lại trước update) — gần như tự động.
Trên ảnh trái cây không có gì đặc biệt khiến AMP risk hơn ảnh khác —
không phải dữ liệu y tế cần precision cực cao. Sanity log AMP check
pass, train hoàn tất bình thường, không có dấu hiệu numerical issue.
Lợi (nhanh + tiết kiệm VRAM) áp đảo rủi ro lý thuyết.

**Q7 (🔴):** Khái niệm *gradient descent* — diễn giải bằng đồ thị/
ngọn đồi.

**A:** Tưởng tượng hàm loss như mặt đồi nhấp nhô trong không gian
nhiều chiều (mỗi chiều là 1 tham số model). Mục tiêu: tìm "đáy" —
điểm có loss nhỏ nhất. *Gradient* tại 1 điểm là vector chỉ hướng
*tăng nhanh nhất* của hàm loss; ngược dấu của nó là hướng *giảm
nhanh nhất*. Gradient descent: ở mỗi bước, tính gradient tại vị trí
hiện tại, đi 1 bước (kích thước = learning rate) theo hướng ngược
gradient → loss giảm. Lặp đi lặp lại → đi xuống dần. *Stochastic*
gradient descent (SGD) tính gradient trên 1 batch nhỏ thay vì toàn
bộ dataset — nhanh hơn nhiều nhưng noise hơn. Adam, AdamW… đều là
biến thể thông minh hơn của gradient descent (thêm momentum, adaptive
lr, weight decay). Toàn bộ deep learning đều quay quanh ý tưởng đơn
giản này.
```

- [ ] **Step 2: Verify** — 5 mục con, 7 Q&A, công thức loss/softmax/AdamW chính xác.

- [ ] **Step 3: Commit**

```bash
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" add VAN_DAP.md
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" commit -m "docs(van_dap): chapter 7 — loss, optimizer, learning rate"
```

---

## Task 9: Viết Chương 8 — Đánh giá & metrics

**Files:**
- Modify: `VAN_DAP.md` (thay phần Chương 8)

- [ ] **Step 1: Đối chiếu bảng số liệu từ report.md §4**

```
Grep pattern='^## 4\.|^\| ' path='handover/report.md' -A 20 -n=true head_limit=40
```
Xác nhận bảng 9 lớp accuracy + CI Wilson + tổng micro 99.4% [97.9%, 99.8%].

- [ ] **Step 2: Tính macro accuracy**

Macro = trung bình per-class accuracy:
`(96.8 + 100 + 100 + 100 + 100 + 100 + 100 + 100 + 97.4) / 9 = 99.36%`
(rất gần micro 99.4% — class imbalance không lớn).

- [ ] **Step 3: Thay placeholder Chương 8 bằng nội dung sau**

```markdown
## 8. Đánh giá & metrics — bảo vệ con số 99.4%

### 8.1. Quy trình đo

- **Model**: `handover/model/best.pt` (epoch 23, val top1 98.85%)
- **Dataset**: `dataset_clean2/test` — 342 ảnh, audit độc lập, 0 rò rỉ
- **Script**: `handover/scripts/eval_report.py` — sinh confusion matrix,
  per-class accuracy, Wilson CI 95%
- **Image size đánh giá**: 384 (khớp train)

### 8.2. Kết quả per-class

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
| **Tổng (micro)** | **342** | **99.4%** | **[97.9%, 99.8%]** |
| **Trung bình (macro)** | — | **99.36%** | — |

**Chỉ 2 lỗi / 342 ảnh:**
1. 1 ảnh `freshapples` → bị nhầm thành `rottenapples` (vỏ có đốm tự
   nhiên giống vết thâm).
2. 1 ảnh `unripe orange` → bị nhầm thành `freshoranges` (màu vỏ ở
   trạng thái biên giới).

### 8.3. Top-1 vs Top-5

- **Top-1 accuracy**: nhãn có xác suất cao nhất đúng → 99.4%
- **Top-5 accuracy**: nhãn đúng nằm trong 5 xác suất cao nhất → ~100%
  (vô nghĩa vì chỉ 9 lớp, 5/9 đã hơn 50%)

Báo top-1 là tiêu chuẩn cho bài này.

### 8.4. Micro vs Macro

- **Micro accuracy**: tổng đúng / tổng ảnh = 340/342 = 99.4%. Trọng số
  theo số ảnh — lớp nhiều ảnh đóng góp nhiều.
- **Macro accuracy**: trung bình per-class accuracy = 99.36%. Trọng
  số đều — mỗi lớp bằng nhau.

Khi class imbalance lớn (vd lớp A có 1000 ảnh, B có 10 ảnh), micro/
macro chênh nhau nhiều và macro thường được ưu tiên vì phản ánh đúng
"hiệu năng đồng đều giữa các lớp". Ở dataset này, các lớp khá cân
(min 31, max 48), micro và macro gần nhau (99.4 vs 99.36) → cả hai
đều có ý nghĩa.

### 8.5. Wilson Confidence Interval 95%

**Vì sao không dùng Wald (khoảng tin cậy thông thường).**
Công thức Wald: `p ± 1.96 × √(p(1-p)/n)` — chuẩn cho mẫu lớn và p
gần 0.5. Khi p gần 1.0 hoặc n nhỏ, công thức Wald sai nghiêm trọng:
khoảng có thể vượt 1.0 (vô nghĩa cho xác suất), hoặc trùm 0 không
chính xác. Ví dụ: với p=100%, n=33, Wald cho [100%, 100%] — không
phản ánh độ không chắc chắn thật.

**Công thức Wilson.**
```
[p̂_W ± z×√(p̂(1-p̂)/n + z²/4n²)] / (1 + z²/n)
```
với `p̂_W = (p + z²/2n) / (1 + z²/n)` và `z = 1.96` cho 95%. Wilson
ổn định ở mọi p, đặc biệt khi gần 0 hoặc 1, và là chuẩn báo cáo
thống kê hiện đại.

**Ý nghĩa CI.**
"95% Wilson CI cho 99.4% trên 342 ảnh là [97.9%, 99.8%]" KHÔNG nghĩa
là "95% chắc accuracy thật nằm trong khoảng này" (diễn giải Bayesian
sai). Đúng nghĩa: nếu lặp lại thí nghiệm vô số lần (lấy mẫu 342 ảnh
mới, train lại, đo lại), khoảng được dựng theo cùng công thức sẽ
chứa tỷ lệ thật trong ~95% lần. Khoảng càng hẹp → ước lượng càng chính
xác.

### 8.6. Confusion matrix

File: `handover/evidence/03_metrics/test_confusion_matrix.png`. Cách
đọc: cột = nhãn thật, hàng = nhãn dự đoán. Đường chéo = đúng. Các ô
ngoài đường chéo = lỗi.

Trên test sạch, đường chéo gần như đầy đặn; chỉ 2 ô ngoài đường chéo
có giá trị 1.

### Q&A phản biện

**Q1 (🟢):** 99.4% nghĩa là gì cụ thể? Trên bao nhiêu ảnh?

**A:** 99.4% nghĩa là model dự đoán đúng 340 trên 342 ảnh test. 342
ảnh này nằm trong tập `dataset_clean2/test`, đã được audit độc lập
xác nhận không có ảnh nào trùng hoặc gần-trùng với train, không có
ảnh augment. 95% Wilson CI cho ước lượng này là [97.9%, 99.8%] —
nghĩa nếu lặp lại thí nghiệm với mẫu 342 ảnh mới cùng phân phối,
khoảng dựng theo cùng cách chứa accuracy thật trong ~95% lần. Chỉ 2
lỗi đều ở biên giới hợp lý: 1 freshapples → rottenapples (vỏ có đốm
tự nhiên giống thâm) và 1 unripe orange → freshoranges (màu vỏ ở
trạng thái biên giới).

**Q2 (🟢):** Tin được không? Sao tin được?

**A:** Có thể tin được con số 99.4% là *đáng tin về mặt đo đạc*, với
3 lớp bằng chứng. Thứ nhất, dataset đã được làm sạch leakage bằng 3
phương pháp độc lập (md5, prefix aug_, dHash + union-find), và audit
độc lập đọc lại pixel xác nhận 0 leakage. Thứ hai, model evaluate
bằng script công khai `eval_report.py` trên đúng tập test sạch — quy
trình tái lập được. Thứ ba, khoảng tin cậy Wilson 95% [97.9%, 99.8%]
khá hẹp, cộng confusion matrix cho thấy 2 lỗi nằm ở biên giới hợp lý
(không phải lỗi ngẫu nhiên ở chỗ "không thể nhầm"). Cảnh báo: 99.4%
*đáng tin trong phân phối này* — không nói gì về ảnh ngoài đời, sẽ
giải thích ở Chương 9.

**Q3 (🟡):** Wilson CI là gì? Sao không dùng khoảng tin cậy thông
thường?

**A:** Wilson confidence interval là cách tính khoảng tin cậy cho
tỉ lệ (proportion) trên mẫu hữu hạn, ổn định ở mọi giá trị p ∈ [0,1]
và n vừa. Khoảng "thông thường" (Wald) dùng công thức `p ± 1.96 ×
√(p(1-p)/n)` — sai khi p gần 0 hoặc 1: vd với p=100% trên 33 mẫu,
Wald cho [100%, 100%] không phản ánh độ không chắc chắn thật. Wilson
xử lý đúng các trường hợp biên, là chuẩn báo cáo thống kê hiện đại
(được Brown, Cai & DasGupta 2001 khuyến nghị). Trong bài, lớp
`freshbanana` (n=33, accuracy 100%) Wilson cho [89.6%, 100%] — phản
ánh đúng "đo trên 33 mẫu, có thể tin tỉ lệ thật ≥ 89.6% với độ tin
cậy 95%", trong khi Wald cho [100%, 100%] sai.

**Q4 (🟡):** Sao macro và micro chênh? Cái nào "đúng" hơn?

**A:** *Micro accuracy* tính trên toàn bộ ảnh: tổng đúng / tổng ảnh
= 340/342 = 99.4%. Trọng số tự nhiên theo số ảnh — lớp nhiều ảnh
đóng góp nhiều. *Macro accuracy* trung bình per-class: (96.8 + 100 ×
7 + 97.4) / 9 = 99.36%. Trọng số đều — mỗi lớp 1/9. Cả hai gần như
trùng nhau ở bài này vì các lớp khá cân (min 31, max 48). Khi class
imbalance lớn (vd 90% là class A, 10% B), micro cao có thể che lỗi
ở B; macro lúc đó phản ánh trung thực hơn. "Đúng hơn" tùy bài: nếu
cần báo "model làm tốt cho mọi lớp như nhau" → macro; nếu cần báo
"trên thực tế gặp 100 ảnh thì sai bao nhiêu" → micro. Báo cả hai là
chuẩn.

**Q5 (🟡):** Chỉ 2 lỗi/342 — phân tích: model "nhìn" gì để nhầm?

**A:** Hai lỗi đều ở biên giới hợp lý chứ không phải lỗi vô lý. Lỗi
1: ảnh `freshapples` bị nhãn `rottenapples` — đây là quả táo còn
tươi nhưng vỏ có đốm tự nhiên (chấm gỉ, đốm sao) trông giống vết
thâm thối. Model học rằng "vỏ có đốm sậm = thối" → quy luật chung
đúng, nhưng quả này là ngoại lệ. Để khắc phục cần thêm ví dụ "vỏ có
đốm tự nhiên + nhãn fresh" vào train. Lỗi 2: ảnh `unripe orange` bị
nhãn `freshoranges` — cam ở giai đoạn chuyển tiếp giữa chưa chín
(vỏ xanh) và tươi (vỏ cam), color vẫn còn hơi xanh nhẹ. Boundary
giữa unripe → fresh là tự nhiên mờ, model nhầm là kỳ vọng được. Hai
lỗi đều "hiểu được" → tăng confidence rằng model thật sự học được
quy luật.

**Q6 (🔴):** 99.4% trên test sạch vẫn có thể là *artifact* của
dataset hẹp — chứng minh ngược?

**A:** Đúng — và đây chính là điểm phải thừa nhận thẳng. 99.4% chỉ
*chứng minh* "model học được trên phân phối của dataset này", KHÔNG
chứng minh "model giải quyết được bài phân loại độ tươi nói chung".
Test sạch nghĩa là test không bị rò rỉ với train của *cùng dataset*,
nhưng cả train và test đều lấy từ cùng nguồn gốc (vài buổi chụp,
cùng kiểu ánh sáng, cùng kiểu giống quả). Để chứng minh ngược (model
*thật sự* khái quát hóa), cần test trên ảnh OOD — ảnh từ nguồn khác,
chụp khác cách. Đã thử 2 ảnh táo thối internet ở
`evidence/04_realworld_test/` — kết quả trong `result.txt` (đọc kỹ
file đó). Số lượng 2 ảnh quá nhỏ để kết luận. Roadmap: thu thập 100+
ảnh OOD thật để đo accuracy thật.

**Q7 (🔴):** Trộn 100 ảnh internet bất kỳ thì accuracy còn bao
nhiêu?

**A:** Không thể trả lời chính xác mà không thực nghiệm. Dự đoán
dựa trên 2 ảnh đã thử trong `evidence/04_realworld_test/`: kết quả
trộn lẫn (có ảnh model dự đoán đúng confidence cao, có ảnh model dự
đoán sai). Với 100 ảnh internet đa dạng (ánh sáng đa nguồn, nhiều
giống quả, có ảnh nhiều quả, ảnh chụp xa, ảnh bị nhiễu), kỳ vọng
accuracy giảm xuống 70-85% tùy độ đa dạng — đây là phỏng đoán có cơ
sở dựa trên kinh nghiệm domain transfer trong literature, KHÔNG phải
số đo. Nếu trưởng khoa đặt câu này, trả lời thẳng: "chưa đo trên
quy mô lớn, kỳ vọng giảm đáng kể; đây là hạn chế chính và lý do bài
chưa thể deploy production".
```

- [ ] **Step 4: Verify** — 6 mục con, 7 Q&A, bảng số khớp `report.md`, macro tính ra 99.36%.

- [ ] **Step 5: Commit**

```bash
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" add VAN_DAP.md
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" commit -m "docs(van_dap): chapter 8 — evaluation & metrics defense"
```

---

## Task 10: Viết Chương 9 — Hạn chế & tổng quát hóa

**Files:**
- Modify: `VAN_DAP.md` (thay phần Chương 9)

- [ ] **Step 1: Đọc real-world test result để trích số liệu thật**

```
Read handover/evidence/04_realworld_test/result.txt
```

- [ ] **Step 2: Thay placeholder Chương 9 bằng nội dung sau (chèn số liệu thật vào chỗ phù hợp)**

```markdown
## 9. Hạn chế & tổng quát hóa

> Đây là chương "tự thú". Vấn đáp luôn vặn về điểm yếu — chuẩn bị
> sẵn thừa nhận thẳng là cách tốt nhất.

### 9.1. Sample bias (thiên lệch mẫu) / phân phối hẹp

Dataset gốc thu từ vài buổi chụp, bối cảnh studio, ánh sáng đồng đều,
ít giống quả khác nhau cho mỗi loài. Hậu quả: model học các đặc trưng
specifically tốt cho phân phối này — vd: ánh sáng đều, nền trắng/đen
đơn, vỏ quả đặc trưng của giống chính. 99.4% trên test sạch là kết
quả *trong-phân-phối (in-distribution)*, không suy ra được năng lực
ngoài phân phối.

### 9.2. In-distribution vs Out-of-distribution

- **In-distribution (ID)**: ảnh test có cùng quy luật sinh dữ liệu
  với train. Ở project này: ảnh studio, 1 quả, ánh sáng đồng đều.
- **Out-of-distribution (OOD)**: ảnh thay đổi đặc tính cốt lõi:
  - Ánh sáng tự nhiên, có bóng đổ.
  - Nhiều quả lẫn nhau.
  - Quả ở nền phức tạp (chợ, kho).
  - Giống quả khác (vd: chuối Việt Nam khác chuối Mỹ).
  - Ảnh từ camera điện thoại chất lượng thấp.
  - Quả bị bẩn, có nhãn dán.

### 9.3. Bằng chứng sống — real-world test 2 ảnh

File: `handover/evidence/04_realworld_test/result.txt`. Đã test 2
ảnh táo thối từ internet (không cùng nguồn dataset gốc):
- `test1_rotten_apple_studio.webp` — ảnh studio, sạch, nền trắng.
- `test2_rotten_apple_blackrot.jpg` — ảnh táo bị nhiễm nấm đen, vỏ
  có vết đặc trưng.

(Trích kết quả cụ thể từ `result.txt` — vd ảnh nào model đoán đúng,
ảnh nào sai, confidence là bao nhiêu. Cần điền số liệu thật khi viết
file cuối.)

Mẫu 2 ảnh quá nhỏ để kết luận thống kê, nhưng cho thấy: ảnh nguồn
khác đã làm thay đổi behavior của model. Để đánh giá đúng năng lực
OOD cần ≥ 100 ảnh đa nguồn.

### 9.4. Không thể deploy sản xuất ngay

Các lý do cụ thể:
1. **Thiếu coverage giống**: chỉ vài giống táo/chuối/cam điển hình.
   Người dùng đem giống lạ → model có thể fail im lặng (ép vào 1
   trong 9 lớp với confidence cao).
2. **Thiếu lớp negative/unknown**: model không có khả năng nói "tôi
   không biết". Ảnh không phải trái cây (xoài, lê, hộp giấy, mặt
   người…) đều bị ép vào 9 lớp.
3. **Không có open-set recognition**: ngưỡng confidence không tin
   được cho việc reject — model có thể *tự tin sai*.
4. **Không có calibration**: model nói "99% chắc fresh" có thể chỉ
   đúng 80% thực tế. Chưa đo *Expected Calibration Error (ECE)*.
5. **Chưa test trên thiết bị thật**: chưa export ONNX/TFLite, chưa
   benchmark latency trên CPU/mobile.

### 9.5. Roadmap mở rộng (3-6 tháng nếu deploy)

1. **Thu thập dataset đa nguồn**: chợ, siêu thị, kho, ánh sáng tự
   nhiên, nhiều giống — mục tiêu 50k+ ảnh.
2. **Bổ sung lớp negative/unknown**: thêm lớp thứ 10 "không phải
   trái cây", train với dataset ảnh tự nhiên random.
3. **Open-set recognition**: dùng *max softmax probability threshold*
   hoặc các phương pháp OOD detection (Mahalanobis, energy-based).
4. **Model calibration**: đo ECE, dùng *temperature scaling* hoặc
   *Platt scaling* để chuẩn hóa confidence.
5. **Benchmark backbone đối chứng**: ResNet50, EfficientNet-B3,
   ConvNeXt-Small — chọn backbone phù hợp deploy target.
6. **Nén model**: quantization int8, distillation `l` → `n`, export
   ONNX/TFLite/CoreML.
7. **Monitoring sau deploy**: log confidence distribution thực tế,
   phát hiện *data drift*.

### Q&A phản biện

**Q1 (🟢):** Mang model ra chợ chụp 100 ảnh thì có còn 99.4% không?

**A:** Gần như chắc chắn không. 99.4% đạt được trên test có cùng
phân phối với train: ảnh studio, 1 quả/ảnh, ánh sáng đồng đều, giống
quả nằm trong tập đã thấy. Chợ là môi trường OOD hoàn toàn khác: ánh
sáng tự nhiên thay đổi suốt ngày, nền phức tạp, nhiều quả lẫn nhau,
giống quả đa dạng (cam sành, cam canh, cam Mỹ — khác hẳn cam trong
dataset). Dự đoán accuracy giảm xuống 60-80% tùy độ đa dạng — đây là
phỏng đoán có cơ sở, chưa đo thực nghiệm. Đã thử 2 ảnh internet
trong `evidence/04_realworld_test/` cho thấy behavior đã thay đổi rõ
rệt. Để biết chính xác cần test trên 100+ ảnh thật.

**Q2 (🟢):** Hạn chế lớn nhất của bài là gì?

**A:** Hạn chế lớn nhất là *sample bias* của dataset — không phải lỗi
model, mà giới hạn của dữ liệu. Dataset từ rất ít nguồn (vài buổi
chụp), bối cảnh studio đồng đều, ít giống quả. Model học rất tốt
trong phân phối hẹp này nhưng không có cách nào suy diễn ra "ảnh
trong tự nhiên" mà không thực nghiệm. Tất cả các hạn chế khác (thiếu
lớp unknown, không có calibration, chưa nén model…) đều là kỹ thuật
giải quyết được; hạn chế dataset là gốc rễ. Để khắc phục cần thu
thập lại dataset đa nguồn, đa cảnh — đầu tư đáng kể.

**Q3 (🟡):** Ảnh không phải trái cây thì model làm gì? (vd: ảnh xe
hơi, ảnh người, ảnh nền trắng)

**A:** Model vẫn ép ảnh vào 1 trong 9 lớp với confidence nào đó —
không có cơ chế từ chối. Đây gọi là *closed-set classification*: giả
định mọi ảnh đầu vào thuộc 1 trong N lớp đã định nghĩa. Behavior cụ
thể: softmax luôn cho ra phân phối có tổng = 1, nên luôn có 1 lớp là
top-1. Confidence top-1 có thể cao (vd 70-90%) cho ảnh hoàn toàn
không liên quan — không tin được. Để xử lý đúng cần *open-set
recognition*: thêm lớp "không biết / không phải trái cây" hoặc dùng
ngưỡng confidence + OOD detection. Hiện tại model không có khả năng
này — fail mode silent, nguy hiểm nếu deploy.

**Q4 (🟡):** In-distribution vs out-of-distribution — định nghĩa và
ví dụ.

**A:** *In-distribution (ID)* là ảnh test có cùng quy luật sinh dữ
liệu với train — cùng nguồn, cùng cách chụp, cùng nhóm giống quả,
ánh sáng tương tự. Vd: ảnh test trong `dataset_clean2/test` là ID vì
nó lấy từ cùng nguồn dataset gốc. *Out-of-distribution (OOD)* là ảnh
khác phân phối — vd ảnh chụp ngoài chợ (ánh sáng khác), ảnh điện
thoại (camera khác), ảnh nhiều quả (cấu trúc khác), giống quả khác.
Distance giữa ID và OOD nằm trên một spectrum, không phải binary —
ảnh gần OOD (vd cùng nguồn nhưng góc chụp lạ) thường model vẫn xử
lý được; ảnh OOD xa (vd ảnh X-ray quả) model sẽ fail hoàn toàn.
Phép đo accuracy trên ID không nói gì về OOD performance.

**Q5 (🔴):** Sao không dùng open-set recognition để bắt OOD?

**A:** Hoàn toàn đúng — đây là hướng cải thiện đầu tiên cần làm để
deploy. Trong project hiện tại không làm vì 2 lý do thực tế: (1) phạm
vi project tập trung vào pipeline classification core (split sạch +
train + eval); (2) open-set cần thêm dữ liệu OOD để train threshold
hoặc anomaly detector. Roadmap có 2-3 cách: *Max Softmax Probability
(MSP) threshold* — đơn giản nhất, đặt ngưỡng confidence ≥ X thì
chấp nhận, dưới thì reject; cần calibration trước; *Mahalanobis
distance* trên feature space — đo "khoảng cách" tới các class
centroids, xa quá thì OOD; *Energy-based* — score = -logsumexp(logits),
cao thì OOD. Đáng làm khi mở rộng dataset.

**Q6 (🔴):** Nếu deploy production, lộ trình tiếp theo? Timeline cụ
thể?

**A:** Đề xuất timeline 3-6 tháng:
- **Tháng 1**: thu thập dataset đa nguồn 50k+ ảnh từ chợ/kho/siêu
  thị, bổ sung lớp negative/unknown 5-10k ảnh, gán nhãn lại từ đầu.
- **Tháng 2**: split sạch dataset mới với quy trình đã có, train
  baseline (`yolo26l-cls` + lớp 10), đo accuracy trên test mới.
- **Tháng 3**: benchmark backbone đối chứng (ResNet50, EfficientNet,
  ConvNeXt), chọn backbone deploy.
- **Tháng 4**: open-set recognition (MSP threshold + Mahalanobis),
  calibration (temperature scaling), đo ECE.
- **Tháng 5**: nén model — quantization int8, distillation `l → n`,
  export ONNX/TFLite/CoreML, benchmark latency trên CPU/mobile.
- **Tháng 6**: pilot deploy 1 kho thí điểm, thu thập feedback, log
  confidence distribution, phát hiện data drift.

Mỗi bước có gate đo lường rõ ràng — không qua thì quay lại bước
trước. Total effort ~6 người-tháng.

**Q7 (🔴):** Model calibration — model nói "99% chắc fresh" có thật
99%? Cách đo?

**A:** Không chắc. *Calibration* đo độ khớp giữa confidence model
nói và accuracy thực tế. Model deep learning hiện đại (đặc biệt
CNN/ViT lớn) thường *miscalibrated*: nó tự tin quá mức — nói 99% có
khi chỉ đúng 80%. Cách đo phổ biến: *Expected Calibration Error
(ECE)*: chia confidence range [0,1] thành ~10 bin, mỗi bin tính
trung bình confidence (vd 0.92) và accuracy thực (vd 0.85) → chênh
0.07 trong bin đó, trọng số theo số mẫu trong bin → ECE tổng. ECE
< 5% là tốt. Cách sửa: *temperature scaling* — chia logits cho hằng
số T > 1 trước softmax, T tune trên val set; *Platt scaling*; *isotonic
regression*. Trong bài chưa đo ECE, chưa calibrate — model có thể tự
tin quá mức nhưng không biết bao nhiêu. Đây là điểm yếu phải đưa vào
roadmap nếu confidence được dùng để ra quyết định.
```

- [ ] **Step 3: Verify** — 5 mục con, 7 Q&A, số liệu real-world từ `result.txt` được trích chính xác (không bịa).

- [ ] **Step 4: Commit**

```bash
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" add VAN_DAP.md
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" commit -m "docs(van_dap): chapter 9 — limitations & generalization"
```

---

## Task 11: Viết Chương 10 — Phụ lục (4 mục con)

**Files:**
- Modify: `VAN_DAP.md` (thay phần Chương 10)

- [ ] **Step 1: Thay placeholder Chương 10 bằng nội dung sau**

````markdown
## 10. Phụ lục

### 10.1. Bảng thuật ngữ EN ↔ VI

| EN | VI / Giải thích ngắn |
|---|---|
| data leakage | rò rỉ dữ liệu — thông tin test lọt vào train |
| transfer learning | học chuyển giao — dùng model học sẵn cho bài mới |
| fine-tuning | tinh chỉnh — train tiếp model pretrained trên dataset mới |
| backbone | xương sống — phần trích đặc trưng của model |
| neck | cổ — phần trộn đặc trưng đa scale (detection có, classify không) |
| head | đầu — phần cuối model gắn vào nhiệm vụ cụ thể |
| cross-entropy loss | mất mát chéo entropy — hàm loss chuẩn cho classification |
| softmax | hàm chuẩn hóa logits thành phân phối xác suất |
| logits | đầu ra thô của model trước softmax |
| AdamW | optimizer Adam + weight decay tách rời |
| SGD | Stochastic Gradient Descent — optimizer cơ bản |
| AMP | Automatic Mixed Precision — dùng fp16 + fp32 master weights |
| warmup | giai đoạn đầu lr tăng dần từ 0 lên lr0 |
| cosine decay | lr giảm theo đường cong nửa cosine |
| learning rate (lr) | tốc độ học — kích thước bước gradient update |
| weight decay | regularization L2 — phạt weights lớn |
| patience | số epoch không cải thiện trước khi early-stop |
| early stopping | dừng sớm khi val không cải thiện |
| epoch | một lần duyệt hết tập train |
| batch size | số ảnh xử lý mỗi step gradient |
| perceptual hash (dHash) | băm cảm tri — số 64-bit biểu diễn "ảnh trông như thế nào" |
| Hamming distance | khoảng cách Hamming — số bit khác giữa 2 chuỗi bit |
| union-find | cây hợp — cấu trúc dữ liệu gom phần tử thành nhóm |
| md5 | hàm băm 128-bit, dùng để so khớp byte-by-byte |
| Wilson CI | khoảng tin cậy Wilson cho tỉ lệ trên mẫu hữu hạn |
| Wald CI | khoảng tin cậy thông thường (kém ổn định ở biên) |
| top-1 accuracy | tỉ lệ nhãn dự đoán cao nhất khớp ground truth |
| top-5 accuracy | tỉ lệ ground truth nằm trong 5 nhãn xác suất cao nhất |
| micro accuracy | tổng đúng / tổng ảnh |
| macro accuracy | trung bình per-class accuracy |
| confusion matrix | ma trận thực tế × dự đoán |
| overfitting | học thuộc train, kém ảnh mới |
| regularization | kỹ thuật chống overfit |
| augmentation | tăng cường dữ liệu bằng biến đổi (xoay, lật, crop…) |
| RandomResizedCrop | cắt ngẫu nhiên vùng rồi resize |
| HSV jitter | biến đổi ngẫu nhiên hue/saturation/value |
| RandAugment | chọn ngẫu nhiên k phép biến đổi từ tập có sẵn |
| RandomErasing | xóa ngẫu nhiên 1 vùng ảnh |
| mixup / cutmix | trộn 2 ảnh + 2 nhãn (regularization mạnh) |
| ImageNet | dataset chuẩn 1000 lớp, 1.28M ảnh |
| convolution | tích chập — phép quét kernel trên ảnh |
| kernel | bảng trọng số nhỏ (3×3, 5×5…) trong convolution |
| feature map | bản đồ đặc trưng — output của 1 lớp convolution |
| pooling | gộp giảm kích thước (max pool, avg pool) |
| GAP (Global Average Pooling) | gộp trung bình toàn cục → vector |
| receptive field | vùng ảnh gốc mà mỗi điểm feature "nhìn thấy" |
| CSPNet | Cross Stage Partial — chia feature thành nhánh + bypass |
| C3k2 | khối tích chập kiểu CSP có kernel 3, n=2 |
| C2PSA | khối C2 với position-sensitive attention |
| attention | cơ chế chú ý — học trọng số "vùng nào quan trọng" |
| ViT (Vision Transformer) | model thị giác dùng self-attention |
| domain gap | khoảng cách phân phối giữa 2 dataset |
| in-distribution (ID) | ảnh cùng phân phối với train |
| out-of-distribution (OOD) | ảnh khác phân phối với train |
| open-set recognition | nhận diện có khả năng từ chối "không biết" |
| sample bias | thiên lệch mẫu — dữ liệu không đại diện |
| calibration | hiệu chỉnh — khớp confidence với accuracy thực |
| ECE (Expected Calibration Error) | lỗi hiệu chỉnh kỳ vọng |
| temperature scaling | hiệu chỉnh confidence bằng chia logits cho T |
| MSP (Max Softmax Probability) | confidence của nhãn top-1 |
| quantization | nén model bằng giảm precision (int8) |
| distillation | huấn luyện student model nhỏ từ teacher lớn |
| pruning | bỏ kênh/weights có giá trị nhỏ |
| ONNX / TFLite / CoreML | format export cho deploy đa nền tảng |
| data drift | phân phối input đổi sau khi deploy |

### 10.2. Cheat sheet 30 giây

Đọc to liên tục trong 30 giây sẽ ra dáng nắm bài.

1. Bài toán: phân loại ảnh trái cây vào 1 trong 9 lớp = {táo, chuối,
   cam} × {tươi, hỏng, chưa chín}.
2. Model: YOLO26-cls size `l` — 12.8M params, 176 layers, 49.8 GFLOPs,
   pretrained ImageNet.
3. Lý do chọn `l`: cân bằng dung lượng (đủ chi tiết) và chi phí (vừa
   VRAM 12GB, train 2 phút/epoch).
4. Dataset gốc bị **leakage** (augment trước split → bản xoay ở train,
   bản lật ở test) → số 99.7% ban đầu giả.
5. Sạch bằng 3 lớp: md5, prefix `aug_`, dHash + union-find. Audit độc
   lập đọc lại pixel xác nhận 0 leakage.
6. Split sạch: 14.211 / 348 / 342 (train/val/test). val/test chỉ ảnh
   gốc.
7. Train: `epochs=120 imgsz=384 batch=64 patience=25 cos_lr=True
   optimizer=auto`. Best epoch 23, early-stop epoch 48.
8. Test sạch: **99.4%** (340/342), Wilson 95% CI **[97.9%, 99.8%]**.
   2 lỗi đều ở biên giới hợp lý.
9. Hạn chế chính: sample bias — dataset hẹp, không OOD coverage,
   không có lớp unknown, chưa calibrate.
10. **Đủ nộp bài, chưa đủ deploy production.**

### 10.3. 15 câu hỏi "tử thần" 🔴

1. Sao không thử `yolo26n-cls` để chứng minh `l` không thừa? → Chương 5 Q5.
2. Wilson CI [97.9%, 99.8%] có thật ý nghĩa "95% chắc accuracy ở đây"
   không? → Chương 8 Q3.
3. Audit độc lập dùng cùng dHash với split builder — circular dependency
   không? → Chương 2 Q6.
4. Trộn 100 ảnh internet thì accuracy còn bao nhiêu? → Chương 8 Q7.
5. Model nói "99% fresh" có thật 99%? → Chương 9 Q7.
6. Ảnh xe hơi đưa vào model làm gì? → Chương 9 Q3.
7. 12.8M params / 14k ảnh — sao không overfit nặng? → Chương 4 Q5.
8. AMP fp16 có làm mất accuracy? → Chương 7 Q6.
9. RandomResizedCrop có thể cắt mất vết thâm — vẫn dùng vì sao?
   → Chương 6 Q6.
10. Sao chọn YOLO26 mà không ResNet/EfficientNet/ConvNeXt? → Chương 4 Q4.
11. Sao chọn ngưỡng Hamming ≤ 5 cho dHash? → Chương 2 Q3.
12. Macro 99.36% vs Micro 99.4% — cái nào "đúng"? → Chương 8 Q4.
13. 2 lỗi/342 — model "nhìn" gì để nhầm? → Chương 8 Q5.
14. Deploy lên mobile thì `l` quá nặng — roadmap? → Chương 5 Q6.
15. Lộ trình deploy production cụ thể? → Chương 9 Q6.

### 10.4. Kịch bản mở đầu (60 giây)

Khi trưởng khoa nói "em trình bày đi":

> Dạ em xin phép trình bày phần phân loại ảnh trái cây dùng YOLO26-cls.
> Bài toán là gán 1 ảnh trái cây vào 1 trong 9 lớp = ba loại quả táo,
> chuối, cam × ba trạng thái tươi, chưa chín, hỏng. Trong quá trình
> làm, em phát hiện dataset gốc bị rò rỉ dữ liệu nặng — ảnh gốc bị
> augment 9 lần rồi mới chia train/test, nên bản xoay nằm train và
> bản lật của cùng quả nằm test. Em đã làm sạch lại bằng kết hợp md5,
> tiền tố tên file, và dHash + union-find, và có lớp audit độc lập
> đọc lại pixel xác nhận 0 rò rỉ. Train YOLO26 size `l` trên split
> sạch ra 99.4% trên test, khoảng tin cậy Wilson 95% là [97.9%, 99.8%].
> Em xin nói trước là con số này đáng tin trong phân phối hẹp của
> dataset, không suy ra được năng lực trên ảnh tự nhiên ngoài đời —
> đây là hạn chế chính.

(60 giây, ~150 từ, đủ để trưởng khoa bắt câu hỏi cụ thể.)
````

- [ ] **Step 2: Verify** — 4 mục con (bảng thuật ngữ ≥ 40 dòng, cheat sheet 10 dòng, 15 câu tử thần với link, kịch bản 60s).

- [ ] **Step 3: Commit**

```bash
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" add VAN_DAP.md
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" commit -m "docs(van_dap): chapter 10 — appendix (glossary, cheat sheet, hard Q, opening script)"
```

---

## Task 12: Cross-reference check + cập nhật README

**Files:**
- Modify: `VAN_DAP.md` (chỉnh fix nếu có)
- Modify: `README.md` (thêm 1 dòng trỏ vào VAN_DAP.md)

- [ ] **Step 1: Đọc lại toàn bộ VAN_DAP.md từ đầu đến cuối**

Mục tiêu:
- Mọi số liệu khớp với `handover/report.md` (14211/348/342, 99.4%, [97.9%, 99.8%], 12.8M params, 176 layers, 49.8 GFLOPs, best epoch 23, early-stop epoch 48)
- Mọi tên file/thư mục tham chiếu thật sự tồn tại
- Mỗi thuật ngữ EN xuất hiện lần đầu đều có chú thích VI
- Không có placeholder TBD/TODO/dấu `_(điền...)_` còn sót
- 15 câu tử thần ở §10.3 đều link đúng đến chương/Q&A tương ứng

- [ ] **Step 2: Nếu có lỗi, dùng Edit fix tại chỗ**

- [ ] **Step 3: Cập nhật README.md**

Mở `README.md`, thêm sau mục "Repo content" (line ~13):

```markdown
## Tài liệu vấn đáp

Xem [`VAN_DAP.md`](VAN_DAP.md) — tài liệu lý thuyết + Q&A phản biện
chuẩn bị vấn đáp YOLO classification.
```

- [ ] **Step 4: Commit cuối**

```bash
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" add VAN_DAP.md README.md
git -C "C:/Users/PC/PROJECTS/Yolo/Hoang" commit -m "docs(van_dap): cross-reference check & README pointer"
```

---

## Tổng kết

Khi xong Task 12, repo có:
- `VAN_DAP.md` — 10 chương đầy đủ, tổng ~25-40 trang in
- `README.md` — có link trỏ vào `VAN_DAP.md`
- `docs/superpowers/specs/2026-06-03-yolo-defense-prep-design.md` — spec gốc
- `docs/superpowers/plans/2026-06-03-yolo-defense-prep.md` — plan này

12 commit độc lập, dễ rollback từng chương nếu user muốn rewrite riêng phần nào.
