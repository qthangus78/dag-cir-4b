# 2026-12-10 — Kiểm kết quả teacher 32B BF16 trên Kaggle

- **Người chạy:** Bảo trên Kaggle; Codex kiểm ZIP và ghi log theo `log-experiment`.
- **Thời điểm:** RUN_ID `rtx6000_32b_bf16_20261209_201041` dùng UTC (09/12 20:10:41), tương ứng 10/12 03:10:41 giờ Việt Nam.
- **Artifact gốc:** `kaggle_results/rtx6000_32b_bf16_20261209_201041_results.zip`, 25.674 byte, SHA-256 `0ed44b6716354af36911105c7c3ab5363f89f3537e8d4935d71ad2fa8ebe3670`. Giữ nguyên ZIP.
- **Commit:** `null` trong artifact vì source ZIP không có Git; không gán HEAD local cho lượt Kaggle. Source worker SHA-256 `6cefd3a65b9187d14e44c328910daa22b211cebd87dc2e6073a78a221dbf932f`, khớp `runner_source.py` và workspace trước sửa.
- **Config:** `configs/offline_teacher_benchmark.yaml`, profile `rtx6000_32b_bf16`, query override 32, seed419, prompt `cir-condition-judge-v1`, max_new_tokens256, min/max pixels16.384/200.704, batch1, greedy.
- **Model:** `Qwen/Qwen3-VL-32B-Instruct` @ `0cfaf48183f594c314753d30a4c4974bc75f3ccb`, Apache-2.0, BF16; metadata33.357.390.064 tham số, không phải audit `exact_pytorch` cho pipeline cuối.
- **Dữ liệu:** CIRR train, 32 query / 64 cặp cân bằng target_hard và group distractor theo protocol. Không phải 32 ảnh unjudged được con người xác nhận negative.
- **Selection SHA:** `a432270d1bcf3d1ee7daab1648e0e133e96a3712ddd12947bcdf4ac1b9b3800f`; đã đối chiếu đủ query/candidate/instruction/nhãn, trùng lượt local 8B NF4.
- **Phần cứng:** NVIDIA RTX PRO 6000 Blackwell Server Edition, 94,9705 GiB VRAM, một GPU, CUDA kernel preflight PASS.
- **Môi trường thực:** Python3.13.16 Linux, torch2.11.0+cu130, torchvision0.26.0+cu130, Transformers5.26.0, Accelerate1.16.0, Pillow11.3.0, huggingface-hub2.6.0, NumPy2.2.6, không bitsandbytes.
- **Chế độ:** `valid_for_submission:false`, `fallback_mode:false`, vì benchmark teacher offline; không phải kết quả retrieval hay artifact nộp. Không train hoặc dùng PinPoint.

## Lệnh trong artifact

```text
scripts/benchmark_cirr_teacher.py --profile rtx6000_32b_bf16
  --data-dir /kaggle/input/datasets/bonguynvnl/cirr-dataset/CIRR
  --model-path /kaggle/input/datasets/bonguynvnl/cirr-teacher-qwen3vl32b/model
  --limit-queries 32 --output-dir /kaggle/working/rtx6000_32b_bf16_20261209_201041
```

## Kết quả đo: mức khớp protocol, không phải semantic ground truth

| Chỉ số | 8B NF4 local | 32B BF16 Kaggle |
| --- | ---: | ---: |
| Khớp / toàn bộ cặp | 53/64 (82,8125%) | 48/64 (75%) |
| Khớp / cặp có kết luận | 53/61 | 48/62 |
| Positive precision theo protocol | 26/30 (86,667%) | 26/35 (74,286%) |
| Positive recall, kể cả abstention | 26/32 (81,25%) | 26/32 (81,25%) |
| Target gốc bị đánh giá negative | 4 | 5 |
| Group distractor được đánh giá positive | 4 | 9 |
| Unknown | 3 | 2 |
| Lỗi schema/consistency | 2 | 1 |
| Mean / P95 mỗi cặp (s) | 3,927 / 5,424 | 5,034 / 6,504 |
| Peak PyTorch allocated / reserved (GiB) | 5,365 / 5,492 | 62,419 / 62,658 |

32B nạp model/processor7,388s, warmup10,426s, model storage62,133GiB, số Linear quantized0. Không có indexing. Worker quét SHA toàn67GB trước nạp; artifact cũ chưa đo riêng thời gian checksum nên không gộp thành latency inference hoặc bịa số chính xác. RAM chỉ có các mẫu RSS heartbeat (khoảng2,3GiB khi inference), không có đo peak liên tục.

Đã tính lại toàn bộ metric từ64 dòng JSONL: khớp report. Max output132token, không có bằng chứng bị cắt ở trần256. Paired comparison:44 cặp cả hai khớp,7 cả hai không khớp,4 chỉ32B khớp và9 chỉ8B khớp. Mẫu nhỏ, cùng tập phát triển; không suy model nhỏ tốt hơn tổng quát hoặc gán chênh lệch cho riêng số tham số/quantization/hardware.

## Phát hiện và giới hạn

Không thấy lỗi nạp GPU, thiếu weights hoặc đảo thứ tự ảnh ở formatter. Cảnh báo `min_pixels/max_pixels` deprecated đã được sửa sang `size`; kiểm một cặp thật với processor32B trên CPU cho input_ids, pixel_values, mask và grid bằng hệt API cũ. Selection digest giữ nguyên sau khi thêm provenance. Không có cơ sở nói pixel budget cũ đã bị bỏ qua hoặc đây là nguyên nhân accuracy thấp.

Query33776: evidence của teacher ghi3 người thành5 người nhưng status lại nói không đúng thêm2, cho thấy lỗi lập luận. Query1225 có positive cùng một check uncertain nên validator chuyển unknown, đúng thiết kế bảo thủ. Không tự sửa kết luận dựa trên nhãn gốc.

Query2228 cũng cho thấy giới hạn protocol: ảnh group distractor vẫn có thể hợp lý với câu “Turn the pack of paper towels at an angle”. Target gốc dùng brand khác. Quan sát này không đủ để kết luận nhãn dataset sai hoặc thay nhãn; chỉ nhấn mạnh “false positive theo protocol” chưa đồng nghĩa negative ngữ nghĩa chắc chắn. `target_soft` không liệt kê candidate đó; không có nhãn nonmatch riêng trong record. Giữ metric CIRR hiện hành nguyên vẹn, không tạo negative train từ suy diễn này.

## Thay đổi sau review

Xem [ADR0009](../decisions/0009-teacher-protocol-agreement-and-versioned-prompts.md). Giữ config/promptv1; thêm provenance nguồn nhãn, metadata processor/grid/token, thời gian snapshot riêng và promptv2/config riêng. V2 không ép tối đa ba check, không tự thêm ràng buộc, vẫn giữ context chủ thể. Notebook chuyển config thực vào worker, không chỉ ghi tên phiên bản.

Không tuyên bố v2 cải thiện accuracy. Tập32 query đã được xem là development; cần audit khác theo nhóm ảnh trước full labeling. Không tăng batch hoặc đổi model/dependencies chỉ để dùng hết VRAM.

File phân tích local: `outputs/kaggle_32b_review.json`, `outputs/kaggle_32b_disagreements.csv`, `outputs/teacher_result_processor_validation.json`. Không execute `runner_source.py` từ ZIP; chỉ đọc/hash/đối chiếu. Chỉ tìm thấy kết quả RTX32B, chưa có kết quả T4 x2.

## Kiểm đường chạy v2 local sau sửa

Máy RTX5060 8GB, môi trường CUDA local như log8B trước đó (Python3.13.17, torch2.11.0+cu128, Transformers5.26.0, bitsandbytes0.50.2), batch1/NF4, Git `9e03a43` bẩn. Không nạp model32B trên8GB. Hai lượt chỉ kiểm vận hành/schema, không phải phép so chất lượng có kiểm soát; limit query khác nên selection cũng khác. Không cộng mẫu hoặc dùng precision trên vài cặp để kết luận cải thiện.

```powershell
.\artifacts\cuda_env\Scripts\python.exe -B -u scripts/benchmark_cirr_teacher.py --config configs/offline_teacher_benchmark_v2.yaml --profile local_8b_nf4 --data-dir data/CIRR --limit-queries 4 --output-dir outputs/teacher_v2_local_smoke4
.\artifacts\cuda_env\Scripts\python.exe -B -u scripts/benchmark_cirr_teacher.py --config configs/offline_teacher_benchmark_v2.yaml --profile local_8b_nf4 --data-dir data/CIRR --limit-queries 2 --output-dir outputs/teacher_v2_local_final_smoke2
```

| Lượt | Nháp v2,4 query /8 cặp | V2 cuối,2 query /4 cặp |
| --- | ---: | ---: |
| Khớp protocol | 6/8 | 2/4 |
| Schema/consistency errors | 0 | 0 |
| Chạm trần token | 0 | 0 |
| Mean latency/cặp (s) | 7,726 | 7,803 |
| Peak allocated/reserved (GiB) | 5,390/5,498 | 5,394/5,424 |

Sau nháp, bổ sung câu giữ chủ thể/category phù hợp để tránh hiểu việc không ép brand/identity thành bỏ luôn context reference; đây là chỉnh rõ nhiệm vụ, không chọn theo nhãn output. Source nháp `d26d7a3b0e5d045df7d132a17ee034910b2f97b20832bd453cb9fa86e1234168`, prompt SHA `2887f89810cf76bd6385556057bf5f226cf4dc0667b22b856ce1ef3c9571d74c`. Source v2 cuối `57dee1fb31c198d3c74b17f39d4814d7707f0c41b7da62a6eab1d8959260b9a9`, prompt SHA `ae322cebde7a5db919e46430c4b90b5988fe430ff0c4dfd4741f6aa3f31b5ca0`. Mỗi artifact giữ `runner_source.py` đúng hash, toàn config/model revision và raw JSONL.

Không có bằng chứng v2 tăng quality; notebook/CLI tiếp tục mặc định v1, chỉ cho phép chọn v2 để kiểm development. Validator chưa xác nhận coverage/ngữ nghĩa. Hai run đều `valid_for_submission:false`, `fallback_mode:false`, không tạo dữ liệu train. Thời gian dataset/hash weights được ghi riêng trong report mới; không có indexing. Chưa đo RAM đỉnh process.

Kiểm tra cuối:84 unit test PASS (`outputs/teacher_review_unit_tests_final.log`), compliance audit PASS, `git diff --check` sạch. V1 template được đối chiếu bằng AST/literal và bằng byte với source gốc trong ZIP, không execute source tải về. ZIP code cập nhật ở `outputs/kaggle_teacher_review_v3/cirr_code.zip`; data, weights và teacher-deps không thay đổi.
