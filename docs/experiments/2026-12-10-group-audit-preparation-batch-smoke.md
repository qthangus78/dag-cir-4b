# 2026-12-10 — Chuẩn bị audit nhóm ảnh và kiểm batch local

- **Người chạy:** Codex theo yêu cầu Bảo.
- **Commit:** `9e03a43`, cây Git bẩn; không commit/push. Các run giữ config, source snapshot và hash thực.
- **Mục tiêu:** tạo audit không giao nhóm ảnh với development có log, kiểm chạy batch để dùng thêm VRAM. Không chạy teacher hoặc xem prediction trên audit.
- **Dữ liệu:** CIRR train. Không dùng PinPoint hoặc thêm dataset ngoài. Hai guard train được loader gọi.
- **Config audit:** `configs/teacher_group_audit.yaml`, v2/no-retry, cùng32B BF16/pixel16384..200704/max512token. Method và policybatch được khóa trong manifest trước đánh giá.

## Chuẩn bị tập

```powershell
python scripts/prepare_teacher_group_audit.py --data-dir data/CIRR --groups 512
```

Kết quả `outputs/teacher_group_audit_preparation.json`:16939 ảnh train,765 thành phần sau nối reference/group/target_hard/soft và duplicatebyte;207ID dư do trùng byte.16 nguồn JSONL/ZIP development cung cấp302ID ảnh; loại28 thành phần chứa chúng. Chọn512 thành phần, mỗi thành phần1query/2cặp, tổng1024cặp. Reserve5115 ảnh và7833query trong toàn thành phần được chọn. Seed20261210, không dựa vào dự đoán model.

Manifest3.358.408byte tại `configs/audits/cirr_train_group_audit_v1.json`, SHA256 `88239cf079846e34fd8a30ddfceb3eab45c8255e39a701e90df2003def9f85c4`. Tái dựng graph, kiểm method/metadata và14398hash ảnh context trên local PASS (`outputs/teacher_group_manifest_validate.log`).16 calibrationpair của notebook đều thuộc development bị loại, không thuộc audit.36 queryrecord trong score-only history cũng đã nằm trong excluded components.

Giới hạn: chỉ các đầu vào development có log được preparer thu thập; không chứng nhận run thiếu log, toàn bộ lịch sử unsupervised gallery indexing/pretraining hay semanticnear-duplicate khác byte. Score vẫn là agreement với protocol, không phải semanticnonmatch labels đã xác minh. Audit512 nhóm chưa được chạy trên bất kỳ teacher nào trong lần chuẩn bị này.

## Neural smoke trên development cũ, không phải audit

```powershell
.\artifacts\cuda_env\Scripts\python.exe -B -u scripts/benchmark_cirr_teacher.py --config outputs/teacher_batch_local_smoke.yaml --profile local_8b_nf4 --data-dir data/CIRR --limit-queries 4 --output-dir outputs/teacher_batch_local_smoke4
.\artifacts\cuda_env\Scripts\python.exe -B -u scripts/benchmark_cirr_teacher.py --config outputs/teacher_batch_local_smoke.yaml --profile local_8b_nf4 --data-dir data/CIRR --limit-queries 2 --output-dir outputs/teacher_batch_local_final2
```

Máy RTX5060 Laptop8GB, Python3.13.17 Windows, torch2.11.0+cu128, Transformers5.26.0, Accelerate1.16.0, bitsandbytes0.50.2, Pillow13.0.0, HFhub2.6.0. Model8B revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, NF4/BF16, batch calibration1/2, allocatedtarget6,4GiB/minfree0,2GiB. Profile local được kê rõ, không áp dụng số đo này cho32B/96GB.

Lượt đầu8cặp chọn batch2,4 batch thành công; wall36,552s, throughput0,219cặp/s, peakallocated5,543GiB/reserved5,676GiB, không OOM. Trong review sửa metadata warmup count (artifact đầu ghi1 nhưng thực2) và công thức tính chi phí cleanup OOM; không sửa artifact cũ. Thay API padding sang `processor_kwargs` để bỏ cảnh báo.

Lượt cuối4cặp chọn batch2,2batch mất7,341s và9,168s, inferencewall16,510s, throughput0,242cặp/s; peakallocated5,541GiB/reserved5,688GiB. Warmupcount2 đúng thực tế. Không OOM, không schemaerror. Khớp protocol2/4 chỉ được ghi để đầy đủ, không phải bằng chứng chất lượng hoặc tốc độ tăng. SourceSHA `143c0be68b6aa5a844ffa185773b6ee9e4dfe1386be6f52a24f7f8f340ee75e5` khớp benchmark cuối; selectionSHA `94a33732861267cb7166cdccd70125ab7d1bf7140801a23045b6fbd087bc37e7` là development2query đã thấy, không phải manifest audit. Mọi ref/candidate của smoke được kiểm nằm trong excluded components. `valid_for_submission:false`, `fallback_mode:false`, không tạo nhãn train.

Warmup/calibration, hashweights và nạp model tách khỏi inference. Latency row là batchcompletiontime, không chia hoặc cộng lặp để tính throughput. Không có indexing; chưa đo RAM đỉnh liên tục.

## Kiểm triển khai

- CPU dùng processor32B trên2query khác độ dài: padding API mới/cũ tạo input_ids, pixelvalues, mask/grid bằng hệt, leftpadding đúng,4grid khớp4ảnh. Bằng chứng ở `outputs/teacher_batch_processor_validation.json`.
- Unit test bao phủ target nằm ngoài group, ảnh duplicatebyte nối component, phát hiện đổi ảnh/method/hash, chọn một balancedquery/group, EOS/paddinglength, OOMsplit giữ thứ tự và chi phí cleanup, notebook không subsetmanifest.
- Full91test PASS; notebook test riêng7PASS sau thêm tên run audit; `git diff --check` sạch. Audit compliance đã yêu cầu sửa hai điểm profiling và cả hai đã sửa trước run cuối.

Chưa xác nhận batch2/4/8/16 hoặc throughput trên RTX6000. Notebook tự đo bằng development trước audit, không dùng label mới để chọn batch. Không hứa dùng hết96GB. Xem [hướng dẫn](../teacher-group-audit.md) và [ADR0011](../decisions/0011-image-group-audit-and-batched-teacher.md).
