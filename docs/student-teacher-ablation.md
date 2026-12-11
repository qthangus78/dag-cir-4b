# Teacher có giúp student trên CIRR val?

> Workflow l?ch s?: t?o notebook theo l?nh generator trong t?i li?u n?y khi c?n; file sinh ra ? `outputs/legacy_notebooks/`. Hai notebook hi?n h?nh xem [b? c?c workspace](workspace-layout.md).

Notebook: `outputs/legacy_notebooks/cirr_student_teacher_ablation_rtx6000.ipynb`. Dùng RTX PRO6000 96GB, Internet OFF. Đây là pilot retrieval **stage1, một reference**, chưa chạy reranker, chưa sinh submission và chưa đo khả năng nhiều reference/PinPoint.

## Kết quả đã kiểm ngày10/12

[Lượt Kaggle đủ3 seed/8 epoch](experiments/2026-12-10-student-teacher-kaggle-review.md) đã hoàn tất. Mean Overall: BGE native0,60033; student original0,57996; student + teacher0,58168. Teacher tăng nhẹ ở cả3 seed, nhưng delta primary +0,001718 có CI95%[-0,000276; +0,003752], còn chứa0. **Chưa chứng minh cải thiện nhất quán; cả hai student cũng chưa vượt backbone native. Không promote checkpoint của lượt này.**

Teacher nhận1111 positive mới trên564 query. Đã kiểm dữ liệu, source, raw output,6 checkpoint và tính lại metric/bootstrap, đều khớp; không phát hiện bug cần sửa. **Không cần upload code hoặc chạy lại cùng notebook.** Các bước bên dưới phục vụ tái lập protocol; nếu thay phương pháp sau review phải khai báo val đã xem, không chọn lại epoch/seed thuận lợi.

## So sánh được khóa trước khi chạy

| Nhánh | Dữ liệu / model |
| --- | --- |
| Backbone-only | BGE-VL native composition, không train |
| Original | BGE frozen + DAG head, target CIRR gốc |
| Teacher | Cùng BGE/head và target gốc, thêm positive do Qwen32B xác nhận |

Hai nhánh train dùng **cùng tập query, khởi tạo, thứ tự batch, dropout RNG, optimizer/schedule,8 epoch và số bước**, so cặp3 seed42/43/44. Primary là checkpoint **epoch cuối cố định**, không chọn epoch có điểm tốt nhất riêng cho mỗi nhánh. Giữ nhãn target gốc weight1; mỗi positive bổ sung weight0.25, chuẩn hóa trọng số theo query. Full-gallery soft-target contrastive objective giống nhau giữa hai nhánh; không dùng loss hard-negative/margin của trainer cũ trong pilot này.

Đây là contrastive learning: các ảnh còn lại trong gallery vẫn nằm trong mẫu số. Điều đó không xác nhận chúng là semantic negative. Bỏ reference/ảnh trùng byte reference và target_soft chưa chắc chắn khỏi mẫu số; target gốc được giữ. Teacher-positive được gộp vào phân phối positive, không vừa kéo gần vừa dùng làm negative của chính query. Không đưa các kết luận negative/unknown của teacher hoặc distractor protocol thành nhãn negative mới. Không lấy confidence tự khai làm xác suất.

## Dữ liệu tách riêng

- **Không train bằng ZIP audit** đã xem. Giữ ngoài cả train/gallery/mining toàn bộ5115 ảnh và7833 query thuộc các nhóm audit reserve, không chỉ1024 cặp đã chấm.
- Dựng lại đồ thị reference/group/hard/soft targets và ảnh trùng byte theo manifest đã khóa. Quét hash mọi ảnh train. Tiếp tục loại toàn bộ thành phần train chứa ảnh có byte trùng CIRR val, để giảm rò rỉ khi đo student.
- Kiểm trên checkout hiện tại còn **3416 ảnh /5432 query train**;14 thành phần chia sẻ byte với val được loại. Đây là pilot trên phần train còn lại, không phải train toàn bộ28225 query. Cả hai nhánh dùng cùng phần còn lại nên phép so sánh teacher vẫn có đối chứng.
- Val giữ đầy đủ **2297 ảnh /4181 query**, không đưa vào gradient. Chỉ dùng hash val để chống trùng split, và nhãn val khi đánh giá. Không gửi ảnh/query/nhãn val vào VLM teacher. Không đọc PinPoint.
- Không chứng nhận ảnh near-duplicate khác byte hoặc dữ liệu pretrained của model.

Notebook tự chọn1024 query train bằng seed cố định, lấy3 candidate/query có điểm BGE cao. Candidate nằm ngoài reference, target gốc, cả nhóm CIRR đã có nhãn và mọi target_soft; bỏ ảnh trùng byte và candidate trùng byte với nhau. Như vậy tối đa3072 cặp là **unjudged mới**, không tái đóng gói target gốc rồi gọi là nhãn mới.

Qwen3-VL-32B BF16 dùng prompt v2, greedy, trần512 token và pixel16384/200704 như audit. Chỉ nhận output positive có JSON và label/status nhất quán; giữ raw/error của tất cả output. Không repair theo target, không retry và không chọn nhãn theo điểm val. Nếu không có positive mới, notebook ghi `no_new_teacher_positives` và bỏ train hai nhánh thay vì giả vờ có thêm supervision.

## Upload và chạy

1. Cập nhật Dataset **cirr-code** bằng `outputs/kaggle_student_ablation_v1/cirr_code.zip`.
2. Upload **một Dataset riêng mới**, ví dụ `cirr-student-backbone`, bằng `outputs/kaggle_student_assets/student_backbone.zip` (khoảng859MB). Đây chỉ là snapshot BGE đã có, không tải model mới; không gồm reranker/wheels/teacher32B. Không cần `cirr-runtime` cũ.
3. Giữ nguyên3 Dataset lớn đang có: **cirr-dataset** (train và val), **teacher-deps**, **weights Qwen32B**. Tổng cộng5 Input: code, CIRR, deps, teacher, student-backbone. **Không upload lại CIRR, teacher hoặc wheelhouse; không cần upload ZIP kết quả audit.**
4. Import notebook ở đầu tài liệu, chọn RTX PRO6000 96GB, Internet OFF, session mới và Run All. Không sửa config để chọn kết quả thuận lợi. Mỗi lượt tạo thư mục timestamp mới; không chạy nhiều bản song song.
5. Chạy xong tải `student_ablation_<timestamp>_results.zip` ở cell cuối. Nếu lỗi, tải log/thư mục output trước khi dừng session. Notebook dùng subprocess có heartbeat và kết thúc từng model trước bước tiếp theo: BGE cache → teacher → student, không giữ32B trong VRAM lúc train student.

Batch teacher thử4/8/16/32/48 trên train, chọn batch lớn nhất thử được với allocated≤86GiB và free-after≥6GiB. Khi OOM chỉ chia nhỏ, không đổi pixel/dtype/prompt. Lượt Kaggle đã chọn48, chạy đủ3072 cặp trong1601,831s inference (1,918 cặp/s), không OOM; peak allocated/reserved77,004/91,385GiB. Đây là chi phí sinh nhãn offline, không phải latency retrieval online; hash/checksum/cache/calibration/warmup tách riêng trong review. Không tăng batch hoặc token budget sau khi xem kết quả để chạy lại cùng protocol.

## Đọc kết quả

`comparison.json` chứa backbone-only, mọi seed/arm, delta teacher−original và kết luận theo `Overall_Score`. Đồng thời có mAP@K và Recall@K với K=1/5/10/25/50, Rsubset@1/2/3 và diagnostic theo shared evaluator. Số đo ở thang0..1; tăng0.01 nghĩa là1 điểm phần trăm.

`group_bootstrap_95pct` resample các nhóm val liên thông (gộp ảnh trùng byte), sau khi lấy trung bình metric theo query qua các seed. Không coi4181 query là các mẫu độc lập hoàn toàn. Seed variation báo riêng qua `per_seed_deltas`; khoảng này không bao phủ mọi bất định do seed. Primary delta là hiệu Overall từ metric đã trung bình seed; từng Overall seed và trung bình Overall seed cũng được ghi để tránh lẫn hai cách gộp.

Chỉ ghi `consistent_positive_on_CIRR_val` nếu cả3 seed tăng và cận dưới CI>0. Trường hợp còn lại ghi chưa chứng minh cải thiện nhất quán, **không tự đổi hyperparameter hoặc chạy seed đến khi thắng**. Val vẫn là validation; chưa chứng minh cải thiện trên test ẩn hoặc trên pipeline reranker cuối. Không suy điểm PinPoint từ kết quả này.

ZIP gồm checkpoint6 head, report từng arm, metric từng query, raw teacher, accepted positives, candidate manifest, source snapshot và provenance. Không có ảnh/weights BGE/teacher; bỏ feature arrays khỏi ZIP để giảm download, nhưng giữ hash để tái lập. `protocol.json` khóa config, source, val/train metadata, ảnh, cache và candidate đầu vào. Source/metadata khác giữa prepare và train thì dừng. Trạng thái artifact `valid_for_submission:false`, `fallback_mode:false`: chỉ experiment, không phải thiếu weights.

## CLI và tái tạo gói

```powershell
python scripts/prepare_student_backbone.py
python kaggle/build_student_notebook.py
python scripts/package_kaggle_components.py --component code --output-dir outputs/kaggle_student_ablation_v1

python scripts/run_student_ablation.py --phase prepare --data-dir data/CIRR --backbone-path outputs/kaggle_student_assets/student_backbone/model --output-dir outputs/student_ablation_run
```

Lệnh teacher có thêm `--candidate-manifest`, SHA256 và reservation/hash; xem cell teacher trong notebook để dùng đúng đường dẫn. Sau khi teacher xong:

```powershell
python scripts/run_student_ablation.py --phase train --data-dir data/CIRR --output-dir outputs/student_ablation_run --teacher-output outputs/student_ablation_run/teacher_training_labels
```

Config ở `configs/student_teacher_ablation.yaml` và `configs/student_teacher_labeling.yaml`. CLI nghiêm ngặt, chỉ CUDA và snapshot thật; không fallback. Không chạy CLI32B trên laptop8GB. BGE dùng snapshot cục bộ qua `retriever.model_path` của factory, giữ tên model chuẩn để kiểm identity; đường load mặc định hiện tại không đổi. Khi dựng lại các gói, dùng thư mục output mới nếu gói đã tồn tại.
