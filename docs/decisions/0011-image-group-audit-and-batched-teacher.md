# ADR0011 — Audit độc lập theo thành phần ảnh và batch teacher

- **Ngày:** 10/12/2026
- **Trạng thái:** Chấp nhận chuẩn bị audit; hiệu năng32B batch cần đo trên Kaggle

## Bối cảnh

Người dùng yêu cầu tập kiểm chứng độc lập sau các lượt chỉnh prompt trên32 query, đồng thời tận dụng VRAM còn dư trên RTX6000 96GB. Tăng độ phân giải hoặc đổi model sẽ làm đổi phương pháp đang đánh giá.

## Quyết định

Khóa manifest512 thành phần train/1024 cặp, loại mọi thành phần liên thông có ảnh development có log. Nối reference, group và mọi target; gộp ảnh byte-identical. Lưu nguồn log/hash, metadata corpus, graph, danh sách ảnh/query reserve và method/prompt/hash cố định. Giới hạn chứng nhận ở lịch sử có log, không near-duplicate semantic hoặc pretraining model.

Chọn1 query mỗi thành phần và1 positive/1 negative protocol; không chọn theo dự đoán teacher. Score vẫn protocol agreement, không phải semantic accuracy. Teacher, seed, pixel budget, max token và no-retry được khóa trước audit. Không dùng audit mới để dò tiếp prompt rồi báo chất lượng trên chính tập đó.

Tự chọn batch2/4/8/16 chỉ bằng GPU-memory calibration trên cặp development đã thấy. Peak allocated mục tiêu86GiB, free-after-batch ít nhất6GiB; OOM audit chỉ chia đôi batch, không thay phương pháp. Báo đủ chi phí, batch latency/throughput và peak VRAM. Prompt/model pipeline cuối4B giữ nguyên, không dùng PinPoint hoặc sinh output nộp.

## Hệ quả

Chỉ upload code/manifest nhỏ; dùng lại CIRR/weights/deps. Có notebook riêng cho audit để tránh vô tình lấy32 query cũ. Hash/context validation thêm chi phí I/O nhưng tách khỏi inference. Local8GB chỉ kiểm batch implementation bằng development, không chạy hoặc xem prediction của audit. Chưa khẳng định VRAM/thông lượng trên96GB cho bản batch.
