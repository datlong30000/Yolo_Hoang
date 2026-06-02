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
