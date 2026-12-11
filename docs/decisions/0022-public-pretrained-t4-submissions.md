# ADR0022 — T4x2 chỉ inference pretrained trên public CSV và xuất ZIP từng phương pháp

- Ngày: 2026-12-11
- Trạng thái: Code/notebook đã chuẩn bị; chưa chạy test mới/GPU; source hiện chưa commit sạch.

## Bối cảnh

Người dùng yêu cầu tìm pipeline tiềm năng trên public Codabench, không train/fine-tune,
model gốc và tổng neural≤4B. Thay notebook residual-training làm điểm vào ưu tiên T4
bằng ba notebook public riêng. RTX offline và kết quả cũ được giữ để đối chiếu.

## Quyết định

Đọc đúng `data/cirr-public-data.zip`, SHA256
`02c82c2a1987563af45570bd9077e92f2fbdb24cfe86dc8c267d6bac81558795`.
Outer ZIP có train-data.zip/public-inputs.zip; chỉ nhúng **public-inputs.zip** (queries.csv,
images.csv, không ảnh/nhãn). Không mở train-data trong luồng inference. Dùng ảnh từ Input
cirr-dataset người dùng đã upload; kiểm hash từng ảnh gallery theo manifest trước neural.
Giữ input_id/image_id public nguyên văn, không suy ID bằng cách đổi prefix từ prediction cũ.

Mỗi notebook chạy full4181query/2297ảnh, FP16, raw instruction, α0,68 cố định,
Top50/Top100 theo arm, output50. Không DAG/head/gate/clone penalty, optimizer,
teacher, prompt sửa theo query hoặc proprietary inference. Encoder pin như suite cũ;
SigLIP2 là weighted normalized image/text composition, không giả đây là model CIR đã train.
RRF k60; minmax prior tính riêng theo từng pool, nên delta gồm tác động normalization.

| Notebook/profile | Thành phần shared job | Tổng tham số khai báo, kiểm exact lại |
| --- | --- | ---: |
| bge | BGE + Qwen | 2.555.148.545 |
| clipstral | BGE + Clipstral + Qwen | 3.796.768.770 |
| siglip2 | BGE + SigLIP2 + Qwen | 3.691.704.243 |

Tuyệt đối không gộp cả ba backbone + Qwen thành một job/pipeline (sẽ vượt4B).
Model/revision/license giữ theo suite/ADR0013. SigLIP2 pin
`ceea1cba8130d8271436da4828633198c176a775`, Apache-2.0 và hỗ trợ image-text retrieval
theo [model card](https://huggingface.co/google/siglip2-so400m-patch16-512/blob/ceea1cba8130d8271436da4828633198c176a775/README.md).
Không coi số tham số trong tên model là audit; runtime kiểm exact PyTorch trước export.

Encode backbone tuần tự, unload rồi Qwen chia query trên hai T4. Dedup cặp trong các arm
của cùng notebook, warmup/calibration tách inference. Các notebook độc lập vẫn có thể
tính lại BGE/Qwen; đổi lại ngân sách/provenance rõ ràng, không dùng cache khác method.
Không cam kết parity FP16/BF16 hoặc tốc độ T4 trước khi đo.

## Submission và nguồn điểm

Tạo mới từng ZIP từ public inference đầy đủ, không chuyển cờ artifact validation cũ.
Mỗi export kiểm exact audit≤4B, đủ query, đúng order CSV, 50ID unique thuộc gallery,
không reference, roundtrip ZIP chỉ submission.csv. Intermediate rawscore không phải bài nộp.
`codabench_score:null` cho tới khi nhóm trưởng upload và báo điểm thật; không có auto-upload.
Local CIRR val metrics chỉ đọc sau khi rankings/export đã cố định và kiểm caption/reference
khớp phase; ghi riêng, không gọi là điểm Codabench và không dùng chọn alpha/seed trong run.

Source receipt ghi Git commit/dirty, SHA toàn source/config và public CSV. Notebook tạo
từ source chưa commit sạch chỉ là **preview**, dừng trước network/GPU. Người dùng chạy
test, commit source đã review, rồi regenerate notebook vào **outputs/** ignored từ checkout
sạch: tránh vòng lặp commit do notebook nhúng commit của chính nó. Không tự commit.
Actual ZIP còn cần bước prepare-submission/preflight cuối và đúng phase đang mở trước upload.

## Hệ quả

Notebook cũ và ZIP GPU cũ giữ nguyên/lưu lịch sử; không promote checkpoint. Không có
thực nghiệm pretrained/GPU mới trong lượt chuẩn bị này. Test/commit/GPU/upload do người
dùng chạy theo AGENTS. Config và script mới là điểm vào public hiện hành cho T4.
