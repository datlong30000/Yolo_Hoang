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
