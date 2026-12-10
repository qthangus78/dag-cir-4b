# ADR 0009 — Khớp protocol CIRR và prompt teacher có phiên bản

- **Ngày:** 10/12/2026
- **Trạng thái:** Chấp nhận sửa công cụ/diễn giải; prompt v2 đang thử nghiệm
- **Liên quan:** ADR 0008; không đổi model, weights, ngân sách inference hoặc metric retrieval

## Bối cảnh

ZIP Kaggle `rtx6000_32b_bf16_20261209_201041_results.zip` xác nhận Qwen3-VL-32B BF16 chạy thật nhưng chỉ khớp 48/64 nhãn protocol, thấp hơn 53/64 của 8B NF4 trên cùng cặp. Negative trong benchmark do loader suy từ `img_set` sau khi loại reference/target/soft ≥0,5, không phải nhãn con người xác nhận mọi ảnh còn lại đều sai về ngữ nghĩa. Vì vậy các số đã báo không được coi là precision của nhãn mới ngoài gallery hoặc bằng chứng model lớn chắc chắn kém hơn.

Log có cảnh báo API pixel cũ; prompt v1 ép tối đa ba check dù instruction có nhiều điều kiện. Một số phán đoán tự mâu thuẫn hoặc thêm điều kiện ngoài câu sửa. Không có lỗi runtime hoặc dấu hiệu cần thay weights/dependencies.

## Quyết định

Giữ nguyên `configs/offline_teacher_benchmark.yaml`, prompt v1 và cách chọn cặp/số liệu protocol để tái lập. Thêm nguồn nhãn và mô tả ý nghĩa metric; không biến distractor thành negative train mới. Không sửa tay nhãn sau khi xem ảnh hoặc output teacher.

Thêm `configs/offline_teacher_benchmark_v2.yaml`: cùng model, seed và pixel budget, nhưng prompt v2 yêu cầu kiểm mọi điều kiện, giữ chủ thể/category phù hợp và không ép các thuộc tính không được yêu cầu; tăng trần output lên512 token để chứa nhiều check. Validator chưa xác minh coverage/ngữ nghĩa thực. V2 chỉ là giả thuyết trên tập phát triển đã xem, không phải kết quả đã được xác nhận hoặc threshold để chạy full. Notebook chọn config tường minh và chuyển nó vào cả preflight lẫn worker. Notebook/CLI mặc định vẫn v1, v2 chỉ opt-in.

Chuyển processor sang `size`, kiểm tensor đầu vào bằng hệt API cũ trên mẫu thật. Lưu kích thước processor thực, token/grid ảnh, chạm trần token, hash prompt, thời gian chuẩn bị dataset và kiểm snapshot riêng. Các trường provenance mới không làm đổi selection digest cũ.

## Hệ quả

Chỉ cần cập nhật code/notebook, không upload lại CIRR, weights 67 GB hoặc wheelhouse. Chạy v2 cùng 32 query để kiểm đường chạy và so với v1; không dùng lại 32 query này như audit độc lập sau chỉnh prompt. Muốn kết luận chất lượng hoặc tạo nhãn full cần bộ kiểm chứng riêng theo nhóm ảnh, đánh giá semantic và ảnh hưởng lên student trên CIRR val. Không dùng PinPoint. Pipeline cuối/auditor 4B giữ nguyên.
