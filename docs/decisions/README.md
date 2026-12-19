# Architecture Decision Records (ADR)

Mỗi quyết định quan trọng ghi thành một file Markdown, theo định dạng ADR của Michael Nygard (Bối cảnh → Quyết định → Hệ quả).
ADR chỉ được thêm, không sửa nội dung cũ. Muốn đổi một quyết định thì viết ADR mới thay thế nó, và đặt trạng thái của ADR cũ thành `Bị thay thế bởi NNNN`.

Đặt tên file `NNNN-tieu-de-kebab.md` và copy từ [0000-template.md](0000-template.md).

| # | Tiêu đề | Trạng thái |
| :--- | :--- | :--- |
| [0001](0001-two-stage-model-stack.md) | Bộ model hai tầng dưới ngân sách 4B | Đã chấp nhận. Số đo thực tế ở [ADR 0003](0003-model-integration-and-training-fixes.md#quyết-định) |
| [0002](0002-strict-mode-and-eval-guard.md) | Chế độ nghiêm ngặt cho model fallback và guard PinPoint 3 lớp | Đã chấp nhận |
| [0003](0003-model-integration-and-training-fixes.md) | Tích hợp model đúng API chính thức và train head nhất quán với inference | Đã chấp nhận |
| [0004](0004-codabench-public-test-format-and-scoring.md) | Định dạng nộp public test và cách tính điểm Codabench | Đã chấp nhận |
| [0005](0005-cirr-s1-offline-review.md) | Mining ứng viên CIRR train bằng BGE-VL-MLLM-S1 | Đã chọn cho đợt mining offline |
| [0006](0006-cirr-on-demand-judge-graphs.md) | Sinh graph bổ sung bằng Qwen3-VL 32B đã nạp | Bị thay thế bởi [0007](0007-cirr-source-id-top8-direct.md) |
| [0007](0007-cirr-source-id-top8-direct.md) | Source-ID Top 8 với một lượt chấm trực tiếp | Đã chọn cho đợt gán nhãn offline |
| [0008](0008-shared-qwen-retrieval-verifier.md) | Truy hồi và verifier Qwen dùng chung trọng số | Đã [benchmark trên CIRR val và đối chiếu index](../experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md). |
| [0009](0009-shared-qwen-default.md) | Dùng Shared Qwen làm mặc định cho truy hồi và demo | Đã chấp nhận |
| [0010](0010-offline-label-distillation.md) | Dùng toàn bộ nhãn dương cuối của Qwen 32B cho distillation ngoại tuyến | Đã chấp nhận cho nghiên cứu |
| [0012](0012-clause-condition-splitter.md) | Bộ tách điều kiện theo mệnh đề cho verifier per-condition | Đã quyết định giữ holistic: per-condition thua trên [CIRR val](../experiments/2026-12-15-cirr-condition-compare.md) (ΔmAP@10 −0,27, CI 95% [−0,47; −0,08]). |
| [0015](0015-offline-labeling-approval.md) | Cho phép dùng mô hình lớn để gán nhãn train ngoại tuyến | TA đã xác nhận phạm vi gán nhãn của Q5 và Q7 |
| [0016](0016-pinpoint-evaluation.md) | Tách chấm điểm PinPoint khỏi kiểm tra kết quả nộp | Đã chấp nhận |
