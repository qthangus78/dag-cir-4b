---
name: prepare-submission
description: Kiểm tra ZIP CS419 trước khi nhóm trưởng nộp Codabench, hoặc ghi lại lần upload đã được xác nhận vào docs/submissions/log.md.
---

# Chuẩn bị nộp Codabench

Đọc `AGENTS.md` và `.agents/rules/submission.md`. Nếu nhiệm vụ là ghi nhận lần nộp đã diễn ra, đi thẳng đến mục Ghi nhận upload.

1. Xác định ZIP, phase/split và thư mục output từ yêu cầu. Nếu người dùng không chỉ định thư mục, dùng output mới nhất khớp phase/split khi có thể xác định rõ.
2. Chạy `python -m unittest discover -s tests -v`. Giao `compliance-auditor` rà phần code, config và artifact liên quan. Cung cấp kết quả test đã chạy để tránh chạy lặp. Nếu thiếu công cụ subagent, áp dụng `.agents/agents/compliance-auditor.md` trực tiếp.
3. Kiểm tra `git status --porcelain` và `run_config` trong `pipeline_diagnostics.json`, kèm `stage1_run_config` nếu có. Xác nhận cây Git sạch, output được sinh từ commit sạch, truy vết được commit và hash config, và phương pháp khớp báo cáo (CR-06).
4. Chuẩn bị danh sách ID truy vấn độc lập từ split đích và index của đúng gallery. Chạy trình kiểm tra ZIP theo ví dụ trong `README.md` §3 với các đường dẫn thực tế.

   ```powershell
   python scripts/check_retrieval_export.py --zip $zipPath --query-ids $queryIdsJson --index-dir $galleryIndexDir
   ```

   Kiểm tra đủ truy vấn, mỗi truy vấn có 1–50 ID duy nhất thuộc gallery, cờ hợp lệ, audit `exact_pytorch` và giới hạn 4B. Dừng khi một bước kiểm tra bắt buộc thất bại, nêu cụ thể bằng chứng và bước cần xử lý.

5. Đối chiếu bố cục ZIP với quy cách phase trên Codabench và Q1 trong `docs/requirements.md`. Khi Q1 chưa được xác nhận, báo kết quả kiểm tra cục bộ và phần cần xác nhận. Khi đủ điều kiện, bàn giao đường dẫn ZIP để nhóm trưởng upload (SR-04).

## Ghi nhận upload

Sau khi có xác nhận đã upload, thêm hoặc cập nhật dòng tương ứng trong `docs/submissions/log.md` với ngày, commit, config, thư mục output, phase/split và ghi chú. Điền điểm khi Codabench trả kết quả. Giữ nhật ký chuẩn bị ZIP ở kết quả kiểm tra và dùng `$log-experiment` nếu cần ghi lần chạy đã sinh ZIP đó.
