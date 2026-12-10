# Architecture Decision Records (ADR)

Mỗi quyết định quan trọng ghi thành một file Markdown, theo định dạng ADR của Michael Nygard (Bối cảnh → Quyết định → Hệ quả).
ADR chỉ được thêm, không sửa nội dung cũ. Muốn đổi một quyết định thì viết ADR mới thay thế nó, và đặt trạng thái của ADR cũ thành `Bị thay thế bởi NNNN`.

Đặt tên file `NNNN-tieu-de-kebab.md` và copy từ [0000-template.md](0000-template.md).

| # | Tiêu đề | Trạng thái |
| :--- | :--- | :--- |
| [0001](0001-two-stage-model-stack.md) | Bộ model hai tầng dưới ngân sách 4B | Đã chấp nhận |
| [0002](0002-strict-mode-and-eval-guard.md) | Chế độ nghiêm ngặt cho model fallback và guard PinPoint 3 lớp | Đã chấp nhận |
| [0003](0003-model-integration-and-training-fixes.md) | Tích hợp model đúng API chính thức và train head nhất quán với inference | Đã chấp nhận |
| [0004](0004-codabench-public-test-format-and-scoring.md) | Định dạng nộp public test và cách tính điểm Codabench | Đã chấp nhận |
| [0005](0005-cirr-offline-pseudo-labels.md) | Chuẩn bị nhãn CIRR train bằng teacher offline | Thay thế phần teacher bởi 0007 |
| [0006](0006-independent-kaggle-components.md) | Tách Dataset CIRR, runtime và code trên Kaggle | Đã chấp nhận |
| [0007](0007-unrestricted-offline-teachers.md) | Teacher không giới hạn tham số cho xử lý dữ liệu offline | Chấp nhận phạm vi; model đang đề xuất |
| [0008](0008-pinned-generative-teacher-benchmark.md) | Benchmark teacher Qwen3-VL theo GPU | Chấp nhận benchmark; chưa chốt full |
| [0009](0009-teacher-protocol-agreement-and-versioned-prompts.md) | Khớp protocol CIRR và version prompt teacher | Chấp nhận công cụ; v2 đang thử nghiệm |
| [0010](0010-bounded-teacher-schema-retry.md) | Retry giới hạn cho output teacher lỗi | Opt-in; chưa đo neural retry |
| [0011](0011-image-group-audit-and-batched-teacher.md) | Audit thành phần ảnh và teacher batch | Đã chuẩn bị; cần đo batch96GB |
| [0012](0012-paired-teacher-student-validation.md) | So cặp student với positive teacher trên CIRR val | Đã đo3 seed; CI còn chứa0, không promote checkpoint |

- [0013 — Bộ so sánh retrieval local](0013-local-retrieval-pipeline-lab.md).
