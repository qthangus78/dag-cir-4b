# 2026-12-09 — Teacher Qwen3-VL-8B NF4 trên RTX 5060

> Làm rõ sau review10/12: “negative” ở đây là group distractor theo protocol CIRR, không phải mọi ảnh đều có nhãn semanticnonmatch riêng. Giữ số liệu lịch sử; xem [ADR0009](../decisions/0009-teacher-protocol-agreement-and-versioned-prompts.md) và [so sánh RTX32B](2026-12-10-qwen32b-kaggle-result-review.md).

- **Người chạy:** Codex, theo yêu cầu Bảo.
- **Câu hỏi:** RTX 5060 8 GB có chạy được teacher sinh phán đoán JSON và kiểm bằng nhãn CIRR gốc không?
- **Commit:** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây Git bẩn; `run_config.json` giữ status, config thực và SHA source. `runner_source.py` giữ đúng source lúc chạy.
- **Config:** `configs/offline_teacher_benchmark.yaml`, profile `local_8b_nf4`, seed 419, batch 1, min/max pixels 16.384/200.704, tối đa 256 token mới, greedy.
- **Model:** `Qwen/Qwen3-VL-8B-Instruct`, revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, Apache-2.0. Metadata safetensors: 8.767.123.696 tham số, không phải số phần tử tensor đóng gói NF4.
- **Dữ liệu:** CIRR train; mỗi query lấy một positive và một explicit hard negative từ qrels. Không lấy ảnh unjudged làm negative, không dùng PinPoint. Teacher không nhận ID/nhãn/group.
- **Phần cứng:** NVIDIA GeForce RTX 5060 Laptop GPU, tổng VRAM khoảng 8 GB, Windows/WDDM; RAM máy khoảng 16 GB, chưa đo RAM đỉnh của process.
- **Môi trường:** Python 3.13; torch `2.11.0+cu128`, Transformers `5.26.0`, Accelerate `1.16.0`, bitsandbytes `0.50.2`, Pillow `13.0.0`, huggingface-hub `2.6.0`.
- **Chế độ:** `valid_for_submission: false`, `fallback_mode: false`. Đây là benchmark teacher offline, không phải retrieval hay output nộp. Không fine-tune, không export pseudo-label train.

## Lệnh và artifact

Chuẩn bị snapshot trên máy có Internet, sau đó checksum và benchmark offline:

```powershell
.\artifacts\cuda_env\Scripts\python.exe -B scripts/verify_teacher_snapshot.py --profile local_8b_nf4
.\artifacts\cuda_env\Scripts\python.exe -B -u scripts/benchmark_cirr_teacher.py --profile local_8b_nf4 --data-dir data/CIRR --output-dir outputs/teacher_local_8b_nf4_v4
.\artifacts\cuda_env\Scripts\python.exe -B -u scripts/benchmark_cirr_teacher.py --profile local_8b_nf4 --data-dir data/CIRR --limit-queries 32 --output-dir outputs/teacher_local_8b_nf4_pilot32
```

Artifact mỗi run: `run_config.json`, `runner_source.py`, `judgments.jsonl`, `quality_report.json`; console tương ứng ở `outputs/<tên-run>.console.log`. Snapshot có `teacher_snapshot.json` bao phủ và kiểm SHA-256 toàn file.

## Smoke hoàn tất: 8 query / 16 cặp

Hash lựa chọn/ảnh: `d08f20717967fe2e7a27fa7600ec9c77be5cc2246c3b2da5cbc5b5ce71b54a0d`. Source: `6e50e10e15a3bdcb8db094bbe9b8e21246eaf2449b57b78d03c5705ee0a52401`.

| Độ đo nhãn | Giá trị đo |
| --- | ---: |
| Phán đoán đúng | 14/16 (87,5%) |
| Positive đúng / positive gốc | 6/8 |
| Negative đúng / negative gốc | 8/8 |
| Positive precision | 6/6; mẫu rất nhỏ |
| Coverage | 16/16 |
| Lỗi schema | 0 |
| Thời gian nạp model | 20,79 s |
| Warmup riêng, không tính vào latency | 8,56 s |
| Latency trung bình / P95 mỗi cặp | 4,668 / 7,040 s |
| Peak PyTorch allocated / reserved, inference | 5,364 / 5,465 GiB |
| Peak allocated / reserved khi nạp | 5,128 / 5,150 GiB |
| Linear NF4 thực tế | 369 |

8 query là smoke, không đủ chứng minh chất lượng dữ liệu full. Có 2 false negative; chưa có false positive trong 8 negative được chọn, không đồng nghĩa precision gallery là 100%. Đây là cặp cân bằng có nhãn, không phải precision tự nhiên của gallery hay điểm retrieval.

Run này dùng `skip_quantization_modules: [visual]`, nhưng matcher Transformers kiểm prefix đầy đủ nên không bỏ qua các Linear `model.visual.*`; thực tế cả nhánh ảnh bị quantize. Profile sau đó đổi thành `[]` để mô tả rõ hành vi thực; run 32 query dùng cấu hình cuối này. Không diễn giải smoke thành kết quả giữ vision BF16.

## Pilot hoàn tất: 32 query / 64 cặp

Artifact: `outputs/teacher_local_8b_nf4_pilot32`. Hash lựa chọn/ảnh: `a432270d1bcf3d1ee7daab1648e0e133e96a3712ddd12947bcdf4ac1b9b3800f`. Source SHA giống run smoke; config đã đổi thành danh sách skip rỗng, vẫn 369 Linear NF4, gồm nhánh ảnh. Không cộng hai run thành 80 cặp độc lập: chúng có query chồng nhau.

| Độ đo | Giá trị đo |
| --- | ---: |
| Đúng / toàn bộ, kể cả abstention | 53/64 (82,8125%) |
| Đúng / cặp có kết luận | 53/61 (86,885%) |
| Positive precision | 26/30 (86,667%) |
| Positive recall, kể cả abstention | 26/32 (81,25%) |
| Negative đúng | 27/32 |
| False positive / false negative | 4 / 4 |
| Unknown / coverage | 3 / 95,3125% |
| Phán đoán không đạt schema/consistency | 2 |
| Mean / P95 latency theo cặp | 3,927 / 5,424 s |
| Peak allocated / reserved, inference | 5,365 / 5,492 GiB |
| Nạp model / warmup riêng | 20,84 / 8,10 s |

Hai phán đoán lỗi đều có JSON hợp lệ nhưng kết luận positive cùng điều kiện `violated`; validator chuyển thành unknown (query `2810`, `36176`). Một unknown khác do teacher không xác định được vật liệu vỏ gối từ ảnh (`1225`). Không có output bị cắt ở giới hạn token trong ba trường hợp này.

Đây là baseline kỹ thuật chạy thật, không đủ cơ sở dùng nhãn 8B NF4 không kiểm tra cho full train. Precision 26/30 còn thấp nếu mục tiêu dữ liệu sạch là 95% hoặc cao hơn; ngay cả đạt ngưỡng trên mẫu nhỏ cũng chưa chứng minh gallery. Không tinh chỉnh threshold/prompt theo kết quả pilot này. Chưa biết FP16 8B hoặc BF16 32B có cải thiện bao nhiêu.

## Nhận xét

Ví dụ query `4422`, yêu cầu tăng ánh sáng phòng: model ghi candidate sáng hơn nhưng lại đánh dấu điều kiện này `violated`. JSON hợp lệ không bảo đảm nhận xét đúng hoặc nhất quán về nghĩa. Query `4522` bị loại target gốc vì nhận định sai/khác về bề mặt gỗ và màu thảm. Chưa sửa tay nhãn hoặc prompt theo hai ví dụ.

Mức sử dụng toàn GPU quan sát bằng `nvidia-smi` khoảng 7 GB có cả desktop; đó không phải peak PyTorch và không dùng thay số đo allocated/reserved. Không có bước indexing trong benchmark này. Không đo tốc độ hay chất lượng bản 32B, hai T4 hoặc RTX 6000 từ local.

## Sửa tương thích trong quá trình kiểm

- Lần đầu cache offline đòi `.gitattributes`; đồng bộ allowlist file chuẩn bị/nạp để không đòi file ngoài phạm vi cần thiết.
- Transformers tự tải Hub kernels rồi lỗi thiếu Triton trên Windows; tắt Hub kernels, ép offline và dùng native SDPA.
- Phiên bản này không còn `hf_device_map` trên model đã nạp; kiểm device thật của tham số và chặn CPU/meta thay thế.

Log thất bại `teacher_local_8b_nf4`, `_v2`, `_v3` được giữ; không tính các lượt lỗi là benchmark chất lượng. Chỉ thêm bitsandbytes vào môi trường CUDA local, không sửa package của pipeline cuối hoặc `requirements.txt`.

## Bước tiếp theo

Chạy cùng 32 query/seed bằng 8B FP16 trên T4 x2 và 32B BF16 trên RTX 6000 để đối chiếu. Chưa chọn threshold, chưa train student hoặc chạy PinPoint. Cần pilot rộng hơn và audit độc lập trước full auto-label; dùng reviewer khác họ cho lỗi khó là đề xuất, chưa được kiểm chứng.

Kiểm tra cuối: 78 unit test PASS (`outputs/teacher_benchmark_tests_final78.log`), audit compliance PASS, `git diff --check` sạch. Không commit hoặc push.
