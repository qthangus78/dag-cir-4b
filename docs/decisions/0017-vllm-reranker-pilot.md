# ADR0017 — Pilot Qwen reranker local bằng vLLM

- Ngày:10/12/2026.
- Trạng thái: đã triển khai adapter/notebook/test; chưa chạy engineGPUvLLM thực.

Theo yêu cầu người dùng, thêm backendvLLM0.23.0 cho Qwen3-VL-Reranker-2B bằng poolingclassify và conversionno/yes. BGE giữ HF để không thay nativecomposition; teacher/student giữ workflow hiện có. Không đưa engine mới vào production hoặc rerunfullval tự động.

Pilot32query/cùng1600candidatepairs, BGEcache dùng chung, HF→vLLM ở process riêng. Khóa model revisions, pixel/prompt/order/fusion; local vLLM in-process không APIserver hoặc dịch vụAIđộcquyền. SDKtransitive theo ADR0016 được phép. VenvLinux riêng và cài packagesInternetON; inferencelocal/offlineweights và telemetryoff, không ảnh hưởng notebookHFoffline.

vLLM scheduler0,88memoryutilization/maxseq128/32768batchedtokens/4096context, requestchunk512, imagecache256; logngaytrongcell và workerVRAM. So score/ranking/metric trướcfullval; không hứa tăng tốc. API/ABI/kernel/OOM lỗi thì dừng, không fallback.

Ngân sách originalcheckpoint427.616.513+2.127.532.032=2.555.148.545 giữ dưới4B. Đếm lại params trong vLLMworker bằng PyTorch, cộng BGE đã unload và kiểm lạicap. Nếu conversionhead thayparams thì ghi mode exact_pytorch và nguồnworker riêng, không giả sốđếmHF là vLLM. Giữ oldresults/config để đối chứng.

Phạm viđãkiểm hiện tại: unitcontracts/mocks, notebookAST, codepackage, không phải neuralinferencevLLM. Chi tiếtInputs/profiling/giới hạn ở [runbook](../kaggle-vllm.md).

## Cập nhật giới hạn tài khoản Kaggle

Người dùng xác nhận RTX PRO6000 96GB bắt buộc Internet OFF; T4 x2 có thể Internet ON. Quyết định cài online ở pilot ban đầu không áp dụng được trên RTX6000 của tài khoản này. Bootstrap hiện chưa hỗ trợ wheelhouse offline nên notebook chưa sẵn sàng chạy trên RTX6000; cần chuẩn bị dependency Dataset riêng trước.
