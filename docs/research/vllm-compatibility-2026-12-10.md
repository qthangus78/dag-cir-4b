# Khả năng dùng vLLM cho Qwen3-VL-Reranker-2B

Ngày10/12/2026. Đây là rà soát khả năng tích hợp, chưa cài hoặc chạy vLLM, chưa có số đo so với HuggingFace. Không thay backend đã đo mAP@10=0,64888 trên fullval.

## Khả năng kỹ thuật

[vLLM scoring docs0.22](https://docs.vllm.ai/en/v0.22.0/models/pooling_models/scoring/) có Qwen3VLForSequenceClassification và yêu cầu overrides `classifier_from_token: [no, yes]`, `is_original_qwen3_reranker: true`. Model/weights vẫn là Qwen Reranker2B, không phải thêm một neuralmodel. Tài liệu cũng lưu ý preprocessing có thể tạo khác biệt với HF/qwen_vl_utils; không mặc nhiên coi score/ranking giống nhau.

Không dùng recipeAscend để khẳng định đã chạy Blackwell: [recipe](https://recipes.vllm.ai/Qwen/Qwen3-VL-Reranker-2B) ghi rõ hardwareAscend, phạm vimultimodal/CUDA khác chưaverified. Với retrieval pooling/scoring một lần, lợi ích PagedAttention/KVcache của bài toán sinh dài không tự động chuyển thành tăng tốc CIR. Cần đo parsing/preprocess/H2D/model và overhead scheduler.

## Dependency thực tế và quyết định hiện tại

Metadata [PyPI vllm0.23.0](https://pypi.org/pypi/vllm/0.23.0/json) đã kiểm: torch==2.11.0, torchvision==0.26.0 khớp versionKaggle hiện có; nhưng dependencies bắt buộc gồm `openai>=2.0.0`, `anthropic>=0.71.0`, `openai-harmony>=0.0.3`. Gói0.34/0.35 yêu cầu torch2.14 và giới hạn Transformers khác stack5.26 hiện tại.

vLLM là engine open-source và suy luận local không tự nó là API AI độc quyền. Ban đầu ruleproject chặn cả SDKdependency và auditor chặn importmodule; đó là lý do chưa cài trong lượt nghiên cứu trước. **Người dùng đã làm rõ policy tại [ADR0016](../decisions/0016-local-vllm-and-sdk-policy.md): cho phép SDK được cài/import và vLLMlocal, cấm gọi AIAPIđộcquyền thực tế.** Auditor hiện phân biệt SDK hiện diện với endpointinference, không cần dùng pip--no-deps hoặc tắt kiểm tra.

Dependency SDK không còn là blockerpolicy. **Đã triển khai adapter và notebookpilot theo [ADR0017](../decisions/0017-vllm-reranker-pilot.md), [runbook](../kaggle-vllm.md)**; chưa cài/chạy vLLM thật trên máyWindows hoặc Kaggle trong lượt code. Pilot dùng môi trườngLinux/GPU tách biệt, giữ baseline và không cloudfallback; compatibility/score/throughput phải kiểm trước thayengine. Không kết luận vLLM bản thân là proprietary hoặc bị môn học cấm.

## Điều kiện trước khi chấp nhận backend mới

1. Chốt versionvLLM/torch/CUDA/Transformers và dependencyclosure/license. Cho phép SDKimport; không gọiAIAPIđộcquyền. HTTPclient phải endpointloopback đãvalidate, không redirect/proxy/cloudfallback; giữ cap4B và guardPinPoint.
2. Môi trường riêng, không phá wheelhouse/torch của notebook đã chạy; preflightimport và forward thật, log trực tiếp/heartbeat/model-load stages.
3. So input/resize/token/prompt, scoređiểm/ranking/mAP trên cùng candidate CIRRval. Ghi độ lệch numerical, không tự coi classifierprob là cùng yes/no score nếu chưa kiểm.
4. So throughput trên cùng input, warmup/memorybudget, peakallocated/reserved và GPUdevicewide; memoryparentprocess không đại diện workerGPU của vLLM.
5. Benchmarkpilot trướcfullval, config/ADR/version riêng. Không hứa tăng tốc, không dùng PinPoint để chọnbackend và không tự động thay engine cũ nếupilot thất bại.

Yêu cầu user về tiến độ đã được triển khai độc lập với vLLM: tee log qua mọi subprocess, gallery/query/pair counters, calibrationSTART/SELECTED/OOM, rate/ETA và VRAM trực tiếp; có testregression. Việc chưa bậtvLLM không ngăn sửa vấn đề quan sát tiến độ.
