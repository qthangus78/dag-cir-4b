---
name: prepare-submission
description: Kiểm tra ZIP CS419 trước khi nhóm trưởng nộp Codabench, hoặc ghi lại lần upload đã được xác nhận vào docs/submissions/log.md.
argument-hint: "[output-dir]"
disable-model-invocation: true
---

# Chuẩn bị nộp Codabench

Đọc `AGENTS.md` và `.agents/rules/submission.md`. Nếu nhiệm vụ là ghi nhận lần nộp đã diễn ra, đi thẳng đến mục Ghi nhận upload.

Dừng khi một bước kiểm tra thất bại và báo lý do. Chỉ nhóm trưởng thực hiện upload.

1. Xác định ZIP, phase/split và thư mục output từ yêu cầu. Nếu người dùng không chỉ định thư mục, dùng output mới nhất khớp phase/split khi có thể xác định rõ.
2. Chạy `python -m unittest discover -s tests -v`. Giao `compliance-auditor` rà phần code, config và artifact liên quan. Cung cấp kết quả test đã chạy để tránh chạy lặp. Nếu thiếu công cụ subagent, áp dụng `.agents/agents/compliance-auditor.md` trực tiếp.
3. Chuẩn bị danh sách ID truy vấn độc lập từ split đích và index của đúng gallery. Chạy trình kiểm tra ZIP theo ví dụ trong `README.md` §3 với các đường dẫn thực tế.

   ```powershell
   python scripts/check_retrieval_export.py --zip $zipPath --queries-csv $queriesCsv --index-dir $galleryIndexDir
   ```

   Khi kiểm tra cục bộ, có thể thay `--queries-csv $queriesCsv` bằng `--query-ids $queryIdsJson`. Kiểm tra đủ truy vấn, ID duy nhất thuộc gallery theo quy cách phase, `model_mode.valid_for_submission: true`, tên ZIP không có `DO_NOT_SUBMIT`, audit từng thành phần bằng `exact_pytorch` và giới hạn 4B.

4. Truy vết theo [ADR 0018](../../../docs/decisions/0018-yaml-submission-trace.md). Đọc `run_config` trong `pipeline_diagnostics.json`, đối chiếu YAML, SHA-256 và checkpoint thực dùng với báo cáo. Pipeline đầy đủ đã train hoặc fine-tune hợp lệ được nộp kể cả khi Git có thay đổi hoặc thiếu commit. Không yêu cầu bản chụp mã. Giữ nguyên cờ cấm nộp của bản xuất cũ.

5. Đối chiếu bố cục ZIP với quy cách phase trên Codabench và Q1 trong `docs/requirements.md`. Training – Public Test yêu cầu `submission.csv` ở thư mục gốc. Kiểm tra ID theo Q4. Nếu chưa có hướng dẫn đóng gói Private Test, chỉ báo kết quả kiểm tra cục bộ cho phase đó. Khi đủ điều kiện, bàn giao đường dẫn ZIP để nhóm trưởng upload (SR-04).

## Ghi nhận upload

Sau khi có xác nhận đã upload, ghi ngày, commit nếu có, đường dẫn YAML và SHA-256, thư mục output, phase/split và ghi chú vào `docs/submissions/log.md`. Điền điểm khi Codabench trả kết quả. Dùng `log-experiment` nếu cần ghi lần chạy đã sinh ZIP đó.
