# Architecture Decision Records (ADR)

Mỗi quyết định quan trọng ghi thành một file Markdown, theo định dạng ADR của Michael Nygard (Bối cảnh → Quyết định → Hệ quả).
ADR chỉ được thêm, không sửa nội dung cũ. Muốn đổi một quyết định thì viết ADR mới thay thế nó, và đặt trạng thái của ADR cũ thành `Bị thay thế bởi NNNN`.

Đặt tên file `NNNN-tieu-de-kebab.md` và copy từ [0000-template.md](0000-template.md).

| # | Tiêu đề | Trạng thái |
| :--- | :--- | :--- |
| [0024](0024-public-bge100-rtx6000-offline-submission.md) | Public BGE100+Qwen BF16 RTX offline, probe96GB, export từ commit sạch | Đã chạy public; ZIP preflightPASS, batch256; chưa có điểm Codabench |
| [0023](0023-bge100-public-experiment.md) | Public T4 chỉ BGE100+Qwen; experiment không cần commit, submission giữ strict | Đã chuẩn bị; chờ test/GPU |
| [0022](0022-public-pretrained-t4-submissions.md) | T4 pretrained≤4B trên public CSV, ba notebook và ZIP từng phương pháp | Chuẩn bị code; chờ test/commit sạch/GPU |
| [0021](0021-next-depth-and-residual-rerank.md) | RTX BGE50/100 fullval; T4 regularized residual + Qwen HF với shared scores | RTX đã đo fullval, CI chứa0; nhánh T4 residual giữ lịch sử |
| [0020](0020-shared-candidate-pool-ablation.md) | Pool50/100 và fusion CPU replay dùng chung HF scores, không thêm model | Đã đo pilot128 GPU; xem experiments11/12 |
| [0019](0019-t4-native-preserving-dag.md) | T4x2 chạy residual DAG đối chứng native, thay ensemble trùng RTX6000 | Đã đo3seed GPU; CI chứa0, không promote |
| [0018](0018-separated-kaggle-ensemble-notebooks.md) | Tách RTX6000 offline/T4x2 online, ensemble có đối chứng cùng pool50 | Đã triển khai; chờ kiểm GPU |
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
- [0014 — BGE + Qwen full CIRR val trên Kaggle](0014-full-val-bge-qwen-kaggle.md).
- [0015 — Dependency offline và batching RTX6000](0015-rtx6000-throughput-and-retrieval-deps.md).
- [0016 — Cho phép vLLM local, phân biệt SDK và API](0016-local-vllm-and-sdk-policy.md).
- [0017 — Pilot Qwen reranker local bằng vLLM](0017-vllm-reranker-pilot.md).
