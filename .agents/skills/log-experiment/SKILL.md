---
name: log-experiment
description: Ghi kết quả một lần chạy train, retrieval, đánh giá hoặc ablation CS419 vào docs/experiments. Dùng sau khi chạy thí nghiệm hoặc khi người dùng yêu cầu lưu lại một kết quả cũ.
argument-hint: "[short-slug]"
---

# Ghi log thí nghiệm CS419

1. Dùng `docs/experiments/_template.md` để tạo `docs/experiments/YYYY-MM-DD-slug.md`. Dùng ngày của lần chạy và slug người dùng chỉ định, hoặc chọn slug ngắn theo tên thí nghiệm. Cập nhật file đã có nếu đang mô tả cùng lần chạy.
2. Dùng bằng chứng từ đúng lần chạy để điền commit và trạng thái cây Git lúc chạy, config và các giá trị ghi đè, lệnh thực tế, dataset, split hoặc shard và phần cứng. Ưu tiên `run_config`, `stage1_meta.json` và log lệnh có sẵn. Khi tự chạy, ghi lại những thông tin này lúc bắt đầu.
3. Lấy metric, số tham số, `model_mode` và profiling từ artifact thật, ví dụ `pipeline_diagnostics.json`, log train hoặc `index_metadata.json`. Ghi rõ kết quả đo hay ước tính. Giữ chi phí indexing offline riêng. Nếu `valid_for_submission: false`, ghi lý do thực tế như fallback hoặc export tập con. Có thể báo cáo số đo trên tập con dùng model thật khi ghi rõ split và cỡ mẫu. Kết quả fallback chỉ dùng để minh họa hoặc kiểm tra kỹ thuật. Áp dụng quy ước trong `docs/experiments/README.md` khi trích số liệu vào báo cáo.
4. Để `TODO` cho thông tin còn thiếu và báo rõ khi bàn giao. Thêm hoặc cập nhật một dòng liên kết trong bảng chỉ mục `docs/experiments/README.md`.
