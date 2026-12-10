# Thử teacher theo GPU

Bộ chạy này kiểm nhãn bằng model thật trên CIRR **train**. Chưa sinh nhãn bổ sung để train, chưa phải notebook full auto-label. Không dùng PinPoint. Xem [ADR 0008](decisions/0008-pinned-generative-teacher-benchmark.md).

| Phần cứng | Profile | Model và dạng số | Trạng thái |
| --- | --- | --- | --- |
| RTX 5060 8 GB | `local_8b_nf4` | Qwen3-VL-8B-Instruct, NF4/BF16 | Đã chạy, xem [nhật ký thực nghiệm](experiments/2026-12-09-generative-teacher-8b-nf4-local.md) |
| T4 x2 | `t4_8b_fp16` | Qwen3-VL-8B-Instruct, FP16, chia layer qua hai GPU | Chưa đo trên Kaggle |
| RTX PRO 6000 96 GB | `rtx6000_32b_bf16` | Qwen3-VL-32B-Instruct, BF16 | V1 đã chạy: khớp48/64 protocol, xem [review](experiments/2026-12-10-qwen32b-kaggle-result-review.md) |

Model lớn hơn cần được kiểm bằng cùng tập cặp trước khi chốt full run. Profile local quantize các Linear đủ điều kiện ở cả nhánh vision; phép tính dùng BF16. NF4 không thay đổi số tham số kiến trúc và không đảm bảo chất lượng bằng BF16. Hai T4 không tự gộp VRAM; profile dùng `device_map=auto` với ngân sách 12 GiB/GPU để chừa bộ nhớ activations. Cần đo thực tế cả khả năng vừa bộ nhớ lẫn tốc độ.

## Chuẩn bị và chạy local

Môi trường CUDA hiện có: `artifacts/cuda_env`. Chỉ cài thêm bitsandbytes vào môi trường này, không đổi requirements inference:

```powershell
.\artifacts\cuda_env\Scripts\python.exe -m pip install --no-deps bitsandbytes==0.50.2
.\artifacts\cuda_env\Scripts\python.exe -B scripts/verify_teacher_snapshot.py --profile local_8b_nf4
.\artifacts\cuda_env\Scripts\python.exe -B -u scripts/benchmark_cirr_teacher.py --profile local_8b_nf4 --data-dir data/CIRR --output-dir outputs/teacher_local_8b_nf4
```

`verify_teacher_snapshot.py` tải snapshot chính thức đã khóa revision và tạo manifest checksum trong snapshot. Bước này cần Internet; 8B BF16 nguồn khoảng 17,5 GB trước quantization khi nạp. `--local-dir` dùng khi muốn một thư mục độc lập để upload, tránh phải đóng gói cấu trúc symlink của HF cache. Không chép lại weights chỉ để sửa code.

Benchmark chỉ nạp offline và bắt buộc manifest đúng. Tắt Hub kernels tự tải (cần Triton ở stack local) và dùng SDPA PyTorch. Nếu không dùng HF cache, truyền `--model-path /path/to/snapshot`. Nó kiểm checksum toàn weights nên bước xác minh có thể mất thời gian. Dùng `--limit-queries N` để đổi cỡ pilot và **thư mục output mới** để tránh lẫn run. Một query cho hai cặp positive/negative.

## Kaggle

Đã có hai notebook và gói upload tách riêng. Làm theo [hướng dẫn RTX 6000 offline / T4 x2 online](kaggle-teacher-runbook.md). Phần dưới là CLI tương đương khi không dùng notebook.

Notebook và CLI giữ configv1 mặc định để tái lập baseline. Muốn thử v2, đổi `CONFIG_NAME = 'configs/offline_teacher_benchmark_v2.yaml'`: promptv2 thử nghiệm, trần512 output token, cùng model/seed/pixel budget. V2 chưa chứng minh cải thiện chất lượng; đừng chạy full hoặc coi32 query đã xem là audit độc lập. Group distractor là negative theo protocol, không phải nhãn semanticnonmatch được xác minh riêng. Validator chỉ kiểm cấu trúc và label/status, chưa chứng minh đủ điều kiện ngữ nghĩa. Xem ADR0009.

Giữ Dataset CIRR hiện tại. Cập nhật source ZIP bằng công cụ đóng gói code, rồi giải nén vào thư mục riêng và chạy từ thư mục code. Manifest source ghi entrypoint benchmark, không tuyên bố có runner auto-label full.

T4 có Internet: cài stack tương thích nếu thiếu, chạy bước prepare với `--profile t4_8b_fp16`, sau đó benchmark cùng profile. T4 dùng FP16, không yêu cầu BF16. Không cần bitsandbytes cho hai profile không quantize.

RTX 6000 không Internet: chuẩn bị snapshot 32B bằng `verify_teacher_snapshot.py --profile rtx6000_32b_bf16 --local-dir <thu-muc-model>` trên máy có Internet rồi upload riêng cả thư mục, gồm `teacher_snapshot.json`. Snapshot nguồn khoảng 67 GB, chưa tính activation/KV cache. Kiểm quota Dataset/input và đọc trực tiếp mount read-only; tránh chép weights vào output. Cung cấp wheel Linux đúng Python cho thư viện thiếu, không upload wheel Windows.

```python
# Chạy tại thư mục source đã giải nén; sửa hai đường dẫn theo mount thực.
import subprocess, sys
subprocess.run([
    sys.executable, '-B', '-u', 'scripts/benchmark_cirr_teacher.py',
    '--profile', 'rtx6000_32b_bf16',
    '--data-dir', '/kaggle/input/<cirr-dataset>/CIRR',
    '--model-path', '/kaggle/input/<teacher-model>',
    '--output-dir', '/kaggle/working/teacher_32b_pilot',
], check=True)
```

Code dùng PyTorch CUDA, Transformers có `Qwen3VLForConditionalGeneration`, Accelerate, Pillow, NumPy, PyYAML và huggingface-hub. Phiên bản thực ghi trong `run_config.json`. RTX32B v1/v2/retry và group audit v2/batch16 đã chạy trên Kaggle; chưa đo T4.

## Đọc kết quả

V2 đã chạy trên Kaggle: khớp49/64, xem [review v2](experiments/2026-12-10-qwen32b-v2-kaggle-review.md). Config opt-in `configs/offline_teacher_benchmark_v2_retry.yaml` cũng [đã đo](experiments/2026-12-10-qwen32b-retry-kaggle-review.md): một lần retry vẫn lỗi JSON, khôi phục0, giữ49/64. Code hoạt động đúng nhưng chưa thấy lợi ích trong pilot. Giữ mặc định không retry; không tăng budget hoặc nới parser dựa trên một lỗi. Không cần upload code mới sau review retry.

`run_config.json` lưu model/revision/license, config, package, seed, hash ảnh/cặp mẫu/source/prompt và pixel budget thực. `judgments.jsonl` lưu raw output, nhãn protocol/nguồn nhãn, phán đoán, lỗi JSON, input token/grid ảnh và chạm trần output. `quality_report.json` lưu confusion, precision, recall, coverage, thời gian chuẩn bị dataset/kiểm snapshot/nạp/warmup riêng, mean/P95 theo cặp và peak allocated/reserved PyTorch từng GPU. Peak này không phải toàn bộ VRAM hệ thống do `nvidia-smi` báo. Không đo indexing trong benchmark này.

[Audit512 nhóm độc lập với development có log](experiments/2026-12-10-qwen32b-group-audit-review.md) đã hoàn tất:801/1024 khớp protocol, positive precision379/449,47 unknown gồm43 lỗi. Batch16 đạt1,133 cặp/s và peak allocated67,073GiB,0 OOM. Xem [hướng dẫn group audit](teacher-group-audit.md); không cần upload lại code sau review. Giữ nguyên method/manifest; tập audit hiện đã được xem.

Mẫu cân bằng có nhãn không đại diện gallery tự nhiên; unknown tính vào mẫu số accuracy/recall toàn bộ. Không lấy confidence tự khai làm xác suất. Chưa có nhãn semantic độc lập để kiểm chất lượng trên gallery mới, chưa chứng minh teacher lớn hơn cải thiện student hoặc điểm PinPoint. Mọi artifact ghi `valid_for_submission: false` vì đây là benchmark teacher offline, không phải fallback hoặc output retrieval.
