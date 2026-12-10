# 2026-12-10 — Chuẩn bị và smoke notebook teacher/student

- **Người chạy:** Codex trên máy Bảo; Kaggle full chưa chạy.
- **Câu hỏi:** notebook có tách đúng dữ liệu, chạy BGE thật, tạo candidate mới và nối được teacher output với student không? Không dùng smoke để kết luận chất lượng.
- **Commit:** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây Git bẩn có thay đổi cũ và workflow mới; không commit/push. Source snapshot/hash từng file có trong protocol.
- **Config production:** `configs/student_teacher_ablation.yaml`, `configs/student_teacher_labeling.yaml`. Teacher32B BF16,3 seed,8 epoch; chưa chạy full trên96GB.
- **Dữ liệu:** chỉ CIRR train và val. Giữ ngoài train/gallery mọi component audit reserve và component train trùng byte với val. Không dùng PinPoint hoặc kết quả1024 cặp audit để train.
- **Phần cứng:** NVIDIA GeForce RTX5060 Laptop GPU8GB, Windows, Python3.13.17, torch2.11.0+cu128, Transformers5.26.0, NumPy2.5.4, Pillow13.0.0. Kaggle overlay vẫn giữ các phiên bản đã khóa riêng, không đổi wheelhouse.
- **Model mode:** `valid_for_submission:false`, `fallback_mode:false`: preparation/smoke, không phải retrieval submission hoặc bằng chứng teacher giúp student.

## Full prepare local

```text
artifacts/cuda_env/Scripts/python.exe -B -u scripts/run_student_ablation.py --phase prepare
  --data-dir data/CIRR --backbone-path outputs/kaggle_student_assets/student_backbone/model
  --output-dir outputs/student_ablation_prepare_verified
```

Artifact `outputs/student_ablation_prepare_verified/protocol.json`, log `outputs/student_ablation_prepare_verified.log`.

| Kiểm tra / số đo | Kết quả |
| --- | ---: |
| Train còn lại sau tách | 3416 ảnh /5432 query |
| Audit reserve giữ ngoài train | 5115 ảnh /7833 query |
| Component train chia sẻ byte với val bị loại | 14 |
| Val đầy đủ | 2297 ảnh /4181 query |
| Component val cho bootstrap | 67 |
| Train query được mine / candidate mới | 1024 /3072 |
| Encode train / val | 45,249 /30,746s |
| BGE parameter audit | 427616513, exact_pytorch, compliant |

Thời gian encode không gồm hash/checksum/model load hoặc teacher. Đây không phải latency inference mỗi truy vấn, không có indexing/profiling online. BGE dùng revision `40fb48217f521df22a2a5bf15edd52ed1146ef05`, snapshot thật. Checkpoint restoration của wrapper sửa2 tensor CLIP do remote code tái khởi tạo trên Transformers5; cache được kiểm finite. Source14 file khớp workspace và source snapshot. Metadata/ảnh val nằm trong partition hash để phát hiện thay đổi giữa prepare/train.

Đã chạy một prepare đầu trước fix provenance, giữ ở `outputs/student_ablation_local_prepare`; không dùng nó làm artifact final. Prepare cuối ở đường dẫn `...prepare_verified` mới là bằng chứng sau fix.

## Smoke teacher và student

Smoke local dùng **Qwen3-VL-8B-Instruct NF4** revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` đã dùng trước đây cho laptop, không đổi production32B. Tái dùng cache BGE thật đã xác minh;18 candidate train mới,1 seed/1 epoch, không phải ablation production. Các cấu hình smoke nằm riêng trong `outputs/student_ablation_smoke*.yaml`, không đóng gói làm mặc định Kaggle.

Lượt teacher đầu dừng đúng memory policy: allocated5,535GiB, reserved5,672GiB, free-after0,960GiB nhỏ hơn ngưỡng local1GiB. Không OOM và chưa sinh nhãn đo. Giữ log `outputs/student_ablation_teacher_smoke.log`. Retry chỉ hạ ngưỡng free-after **local** xuống0,5GiB, giữ model/prompt/pixel/dtype; policy production vẫn chừa6GiB.

Retry hoàn tất18 cặp trong71,916s inference, batch2, không OOM, peak allocated/reserved5,548/5,672GiB. Output gồm7 positive,10 negative và1 unknown do lỗi schema; không tính accuracy vì các cặp đều unjudged. Bộ lọc chỉ nhận7 positive cho3 query, không dùng10 negative và1 unknown làm nhãn mới. Model giữ nguyên8B NF4; không dùng output smoke để quảng bá chất lượng teacher32B.

Sau đó cả hai student chạy xong1 epoch/seed42, mỗi nhánh22 bước, cùng hash khởi tạo `b15f8fd1dcef75d0008bf883cdae42a20833d0a92328bd61fd180d2bb6ba623c`. Cả hai đánh giá đủ4181 query val, checkpoint có tensor finite và hai bộ trọng số sau train có thay đổi. Tổng student438046465 tham số exact (BGE427616513 + DAG10429952), auditor PASS. Peak allocated khoảng0,477GiB vì chỉ train head trên cache. Thời gian6,180s của nhánh đầu và0,194s của nhánh sau chịu cold/warm kernel overhead; không diễn giải thành lợi ích tốc độ của teacher.

Đã recompute metric từ các mảng per-query, khớp report sau làm tròn; kiểm init/hash/source,22 bước, dữ liệu teacher được nhận và checkpoint đều PASS. Bằng chứng ở `outputs/student_ablation_smoke_validation.json`, `outputs/student_ablation_gpu_smoke`, log `outputs/student_ablation_teacher_smoke_retry.log` và `outputs/student_ablation_train_smoke.log`. Cache được tái dùng nguyên vẹn từ prepare đã xác minh, provenance có hash protocol nguồn. Đây chỉ18 cặp/1seed/1epoch, không báo chênh lệch điểm như bằng chứng cải thiện; kết quả production32B/3seed vẫn cần Kaggle.

## Kiểm thử và gói upload

- Full unittest **99 PASS** (`outputs/student_ablation_unit_tests.log`), gồm test loss tính tay/gradient, teacher raw consistency, candidate/alias/reserve/PinPoint guard, bootstrap nhóm, notebook và strict local backbone.
- Compliance subagent **PASS**, không còn finding mở. Đã sửa source snapshot và khóa val sau review.
- Notebook cell/source syntax và liên kết hướng dẫn PASS.
- Code ZIP `outputs/kaggle_student_ablation_v1/cirr_code.zip`:1285076byte,96 file, SHA256 `827efc91fcd7607426691c8810e3a4eebaa5771d405acbeef24c59f1e98a1fef`. CRC và hash từng source khớp workspace.
- BGE ZIP `outputs/kaggle_student_assets/student_backbone.zip`:859098643byte,10 file gồm manifest snapshot, SHA256 `5b3b0d81757521e72df119bd0c22d74f751ae50c95aa2ddb3a0557e9b7ecb918`. CRC/hash khớp snapshot cũ, không đóng lại CIRR/teacher/wheels.

## Bước tiếp theo

Chạy [notebook và hướng dẫn](../student-teacher-ablation.md) trên RTX6000 offline, tải ZIP cuối để đối chiếu actual3 seed và CI. Chưa có kết luận teacher cải thiện student hoặc điểm PinPoint. Không lặp chọn epoch/seed/config theo kết quả thuận lợi.
