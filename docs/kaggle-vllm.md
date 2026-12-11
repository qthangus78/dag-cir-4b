# Notebook vLLM local cho Qwen Reranker trên RTX6000

> Workflow l?ch s?: t?o notebook theo l?nh generator trong t?i li?u n?y khi c?n; file sinh ra ? `outputs/legacy_notebooks/`. Hai notebook hi?n h?nh xem [b? c?c workspace](workspace-layout.md).

Notebook mới: `outputs/legacy_notebooks/cirr_qwen_vllm_pilot_rtx6000.ipynb`. Backend mới ở `src/models/vllm_reranker.py`, có API score_pairs/score_candidates dùng lại cho notebook sau. **Chưa được chạy vLLM thật trên máy Windows hoặc Kaggle trong lượt triển khai**, không hứa tăng tốc hoặc parityscore. Đây là pilot trước fullval, giữ nguyên backend HF và kết quả fullval đã đo.

## Phạm vi model và phương pháp

- BGE-VL dùng HF hiện tại: wrapper CLIP tùy biến và nativecomposition không chuyển sang vLLM một cách tương đương. Giữ prefetch và indexexactcosine, không thay backbone.
- Qwen3-VL-Reranker-2B thêm vLLM local **pooling/classification**, overrides originalreranker no/yes, không sinh câu trả lời hoặc APIserver.
- Teacher32B vẫn ở workflowHF riêng; notebook này không tải/nạp teacher. Chưa tích hợp vLLM cho teacher hoặc trainstudent.
- Cùng32query CIRRval seed419, toàn2297ảnh; chuẩn bị BGEcache một lần, rồi chấm cùng50candidate/query bằng HF và vLLM. Mỗi backend1600pair, model không ởGPU đồng thời. Không train hoặc PinPoint.
- Cùng instruction/pixel4096..262144, prompt rendering từ HFprocessor và imageorder reference→candidate. vLLM nhận ảnh đã resize bằngqwen_vl_utils và `do_resize:false`, nhưng internalprocessor/kernel vẫn có thể khác. So scoreMAE/maxdelta, raw/fusedtop1agreement và metric đầy đủ; không tự promote hoặc gọi là bit-identical.
- Fusion giữalpha0,68. Tối đa2ảnh/prompt trong configpilot (CIRR1reference+1candidate). Input vượt giới hạn bị từ chối, không bỏ reference.

## Chạy trên Kaggle

1. Cập nhật Dataset `cirr-code` bằng `outputs/kaggle_vllm_pilot_v1/cirr_code.zip`.
2. **Tạm chưa chạy pilot hiện tại trên RTX6000.** Tài khoản bắt buộc Internet OFF, trong khi bootstrap vẫn cần tải package. Cần bổ sung wheelhouse offline đầy đủ trước khi dùng. T4 x2 được phép Internet ON để chuẩn bị dependencies; chưa có pilot T4 được kiểm chứng.
3. Gắn **3 Dataset**: cirr-code mới, cirr-dataset, cirr-runtime cũ. Không cần teacher-deps, student-backbone hoặc teacher32B. Không upload lại ảnh/weights.
4. Giữ `configs/bge_qwen_vllm_pilot.yaml` và Run All.
5. Tải ZIP ở cell cuối, kể cả khi lỗi; gửi lại để review trước khi chạy fullval.

vLLM/torch/Transformers cài vào venv riêng trong `/tmp/cirr_vllm_env/<lockhash>`, không systemsitepackages, không thay kernel hoặc teacher overlay. Bootstrap ban đầu cần tải nhiềuGB dependencyCUDA/torch và đủ disktemp; dùng pip--no-cache-dir. Pin vLLM0.23.0/torch2.11.0/torchvision0.26.0/Transformers5.26.0. Đây là pin top-level; pipreport và pipfreeze giữ đầy đủ version/hash dependency thực, chưa phải lockwheelhouse toànclosure. **RTX6000 bắt buộc Internet OFF; bootstrap hiện chưa hỗ trợ offline nên chưa sẵn sàng cho tài khoản này.** Cần chuẩn bị dependency Dataset riêng; không chỉ addvLLM vào teacher-deps cũ.

Sau install/pipcheck, chạy import/CUDA/BF16preflight, HFreference rồi engineinit và một forwardmultimodalvLLM thật trước pilot dài. `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` bật lúc inference; weights đọc từ runtime đã kiểmchecksum/revision. VLLMusage stats tắt, không tạo OpenAI/Anthropicclient, không cloudfallback. SDKdependencies được phép theo ADR0016; việc cài package không phải gọiAPIinference. ClientHTTP không được dùng nên không có endpointinference cần đăng ký.

Nếu ABI/kernel/Blackwell/classifyAPI/score-shape không tương thích, dừng và tải log; không giả HFfallback là vLLM. NếuvLLMworker chết/OOM, chưa có recovery giữengine nên pilot dừng, không đổi model/pixel/dtype. Xử lý bằng cấu hình pilot mới sau review, không âm thầm retry engine khác.

## Hiệu năng và log

HF có calibration128/256/512 theo policy86GiB/free6GiB. vLLM dùng schedulernative: GPUmemoryutilization0,88, maxseqs128, maxbatchedtokens32768, context4096. Cỡ requestchunk512 cho phép scheduler gom query nhưng giới hạnRAM, đây không phải lời hứa512forward đồng thời. Cache256ảnh đãresize, bounded; không sửa nội dungảnh để tối ưu.

Cell hiển thị load/checksum/warmup/enginecompile, query/gallery/pairs/imageoccurrences, schedulerprogressbar, elapsed/ETA và memoryworker sau chunk. Heartbeat15giây qua subprocess trong install/init/scoring. Logparent/worker được tee và lưu. vLLM CUDAmemory lấy bằng `LLM.apply_model` trong worker, không in torchstats của parent như thể là VRAMmodel.

Parameter auditworker đếm `model.parameters()` thực, TP1, cộng BGE đã unload, mode `exact_pytorch` và countsource `vllm_worker/apply_model` riêng. Đồng thời kiểm ngân sách originalcheckpoint2.555.148.545 trước engineinit; conversionhead có thể làm sốparams thực khác và report ghi rõ. Không cộng HF/vLLM như ensemble vì đây là hai pipeline đối chứng chạy riêng.

Memoryworker peak có **gồm init/warmup**; sampled free/reserved không phải utilizationtimeline hoặc free tối thiểu toànrun. VLLMwall gồm preprocessing/RPC/log, không engineinit/warmup; HFlà measuredinferencewall có logging/calibration tách riêng. Thứ tựHF→vLLM/cache/nhiệt có thể ảnh hưởng tốcđộ. Không dùng peakGPUparent, CUDAallocatorreserved hoặc memoryutilization config để kết luận compute bão hòa. Chưa đo online latencyserial; chỉ offline throughputpilot.

## Artifact và tái lập

Giữ selection/config/source snapshot/provenance, BGEretrieval, `bge.result.json` của HF, `vllm.result.json`, `backend_comparison.json`, partial và mọi log, pipreport/freeze. Metrics chỉ CIRRval, cả hai `valid_for_submission:false`. Chưa exportCodabench hoặc thayproduction.

```powershell
python kaggle/build_vllm_notebook.py
python scripts/package_kaggle_components.py --component code --output-dir outputs/kaggle_vllm_pilot_v1
```

Nguồn API đã đối chiếu: [vLLM scoring0.23](https://docs.vllm.ai/en/v0.23.0/models/pooling_models/scoring/), [offlinevisionreranker example](https://github.com/vllm-project/vllm/blob/v0.23.0/examples/pooling/score/vision_reranker_offline.py), [classify/apply_model API source](https://github.com/vllm-project/vllm/tree/v0.23.0/vllm/entrypoints). Tài liệu không thay được lượt kiểmGPUKaggle thực tế.
