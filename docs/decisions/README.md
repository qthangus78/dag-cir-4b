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
