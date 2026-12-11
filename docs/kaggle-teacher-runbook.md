# Chạy CIRR teacher trên Kaggle: RTX 6000 offline và T4 x2 online

> Workflow l?ch s?: t?o notebook theo l?nh generator trong t?i li?u n?y khi c?n; file sinh ra ? `outputs/legacy_notebooks/`. Hai notebook hi?n h?nh xem [b? c?c workspace](workspace-layout.md).

Hai notebook chạy **benchmark teacher** trên32 query CIRR train (64 cặp theo protocol) để so với pilot local. Chưa auto-label full, fine-tune hoặc sinh dữ liệu multi-reference. Không dùng PinPoint. Tập32 query đã được xem khi chỉnh prompt, nên chỉ là development; muốn đánh giá chất lượng cần audit độc lập theo nhóm ảnh, không tự tăng512 rồi coi là chứng minh nhãn sạch.

Notebook thứ ba dành cho [audit theo nhóm ảnh](teacher-group-audit.md) đã chạy xong512 nhóm/1024 cặp trên RTX6000: khớp protocol78,22%, batch16,1,133 cặp/s, peak allocated67,073GiB,0 OOM. [Review ngày10/12](experiments/2026-12-10-qwen32b-group-audit-review.md) xác nhận code/manifest/metrics khớp, không cần upload lại. Tập này hiện đã được xem; chưa dùng output làm nhãn semantic sạch hoặc chứng minh chất lượng student.

## Cập nhật sau kết quả RTX32B v1

V1 đã chạy thành công: khớp48/64 protocol, precision positive26/35, peak allocated62,419GiB. Đây không phải độ chính xác semantic độc lập vì negative được suy từ group distractor. Xem [review](experiments/2026-12-10-qwen32b-kaggle-result-review.md).

Chỉ cập nhật **Dataset code và notebook**, giữ nguyên CIRR, teacher-deps và weights đã upload. Notebook vẫn mặc định configv1. Để thử v2, đổi `CONFIG_NAME = 'configs/offline_teacher_benchmark_v2.yaml'` (prompt đang thử nghiệm, không giới hạn ba check, trần512 token; không tăng độ phân giải). Giữ `LIMIT_QUERIES=32` để so sánh dev. V2 chưa chứng minh tốt hơn; chưa dùng output làm nhãn train. Validator chưa xác nhận đủ điều kiện/ngữ nghĩa trong nhận xét của teacher.

## File dùng chung và Dataset đã có

Cập nhật sau retry: [lượt retry đã chạy](experiments/2026-12-10-qwen32b-retry-kaggle-review.md), một lần sinh thêm không sửa được JSON lỗi, vẫn49/64 và precision26/33. Code đúng chính sách, không sửa thêm và không cần upload lại code/data/weights/deps. Giữ config hiện có; nếu tiếp tục v2 thì ưu tiên `CONFIG_NAME = 'configs/offline_teacher_benchmark_v2.yaml'` không retry. Không chạy lại cùng32query chỉ để điều chỉnh parser/prompt. Bản code trước đó vẫn là `outputs/kaggle_teacher_v2_review_v4/cirr_code.zip`.

Giữ nguyên [CIRR Dataset](https://www.kaggle.com/datasets/bonguynvnl/cirr-dataset) đã upload. Không đóng lại hoặc upload lại ảnh.

Cập nhật [Dataset code](https://www.kaggle.com/datasets/bonguynvnl/cirr-code) bằng ZIP **mới của lần chuẩn bị này**, tạo New Version và thay ZIP cũ. Không gắn hai bản code khác nhau trong cùng một notebook. Source và hai notebook nằm trong code ZIP; không có weights, data, môi trường local hoặc secret.

`cirr-runtime` cũ chứa BGE/Qwen reranker 2B, không dùng cho hai notebook mới. Không cần gắn nó. Notebook mới tự dò mount/ZIP dựa trên manifest, không phụ thuộc slug hoặc việc Kaggle đặt input dưới `/kaggle/input/datasets/<owner>/<slug>`.

## Trường hợp 1 — RTX PRO 6000 96 GB, Internet OFF

Model: Qwen3-VL-32B-Instruct BF16, revision khóa trong config. Trọng số nguồn khoảng66,7GB; v1 đã chạy trên Kaggle, peak allocated62,419GiB. V2 chưa kiểm chứng chất lượng trên Kaggle. Notebook vẫn preflight và dừng khi thiếu tài nguyên, không tự đổi model.

Chuẩn bị **4 Input Datasets**:

| Input | Nội dung upload | Có cần upload mới? |
| --- | --- | --- |
| `cirr-dataset` | CIRR train/val/test1 đã có | Không |
| `cirr-code` | `outputs/kaggle_teacher_v2_review_v4/cirr_code.zip` | Chỉ cập nhật code version |
| Gợi ý tên `cirr-teacher-deps` | `outputs/kaggle_teacher_assets/teacher_deps.zip`, khoảng 175 MB | Tạo một lần |
| Gợi ý tên `cirr-teacher-qwen3vl32b` | Các file trong `outputs/kaggle_teacher_assets/qwen3vl32b/model/`, gồm `teacher_snapshot.json` | Tạo một lần, khoảng 67 GB |

Model Dataset cần đủ quota để chứa khoảng 67 GB. Upload file weights **đã giải nén**, không chỉ một ZIP lớn. Có thể upload thư mục `model/` hoặc tất cả file trực tiếp; notebook nhận cả hai. Không cần upload thư mục ẩn `.cache` của HF. Giữ `config.json`, tokenizer, template, generation config, mọi shard safetensors và `teacher_snapshot.json` cùng nhau. Không thêm file cá nhân vào bên trong snapshot đã checksum. Đọc trực tiếp weights từ Input, không copy hoặc giải nén 67 GB vào Working.

1. Tạo Notebook và Import `outputs/legacy_notebooks/cirr_teacher_rtx6000_offline.ipynb`.
2. Chọn accelerator **RTX PRO 6000 96 GB**, Internet **OFF**.
3. Add Input cả bốn Dataset trong bảng, chọn version code mới nhất vừa upload.
4. Giữ `LIMIT_QUERIES = 32`, `MODEL_PATH = None`. Nếu model mount có wrapper đặc biệt, đặt `MODEL_PATH` tới thư mục chứa `teacher_snapshot.json`.
5. Chạy các cell theo thứ tự hoặc Run All. Cell preflight kiểm Python, import model class, số GPU, VRAM và kernel BF16 thực.
6. Notebook kiểm SHA-256 từng shard rồi nạp model. Heartbeat 15 giây báo process còn chạy, kể cả lúc kiểm checksum/nạp weights chưa sinh phán đoán. Chờ qua bước này; nó có thể mất vài phút trên Input mount.
7. Tải ZIP kết quả ở cell cuối trước khi Stop Session.

Không cần qwen-vl-utils, bitsandbytes hay Triton cho nhánh này. Notebook giữ torch/torchvision CUDA của Kaggle và cài các thư viện còn lại vào overlay chỉ cho subprocess. Nếu preflight báo torch quá cũ, kernel GPU không chạy hoặc torch/torchvision không tương thích, dừng và gửi `preflight.json`; không cài wheel Windows hay thay model bằng fallback.

## Trường hợp 2 — GPU T4 x2, Internet ON

Model: Qwen3-VL-8B-Instruct FP16, chia layer qua **hai GPU**. Đây là bản không quantize để đối chiếu với 8B NF4 local; không phải teacher 32B. Hai T4 không tự gộp VRAM; config chừa bộ nhớ bằng ngân sách 12 GiB/GPU và bộ chạy xác nhận tham số thực có trên cả hai.

Chỉ cần **2 Input Datasets**:

| Input | Nội dung |
| --- | --- |
| `cirr-dataset` | Dataset CIRR đã có |
| `cirr-code` | Cập nhật `cirr_code.zip` mới như nhánh RTX |

1. Import `outputs/legacy_notebooks/cirr_teacher_t4x2_online.ipynb`.
2. Chọn accelerator **GPU T4 x2**, bật Internet **ON**.
3. Add Input hai Dataset trên. Không cần upload model 8B, teacher-deps hoặc cirr-runtime.
4. Giữ `LIMIT_QUERIES = 32`, chạy lần lượt các cell. Thư viện được tải theo cùng lock với nhánh offline, không thay torch CUDA.
5. Preflight xác nhận thấy **2 GPU** và kernel FP16 hoạt động trước khi tải model.
6. Notebook tải snapshot 8B khoảng 17,5 GB đã khóa revision vào temp; có thể cần vài phút hoặc lâu hơn tùy đường truyền. Cần tối thiểu 22 GiB trống ở temp để bắt đầu. Weights không đưa vào output ZIP.
7. Benchmark chạy offline sau khi tải/kiểm xong snapshot. Tải ZIP kết quả tại cell cuối.

Nếu không bật được Internet thì nhánh T4 online này sẽ dừng ở cài thư viện hoặc tải model. Nhánh offline dùng 32B không thể chuyển thẳng sang T4 chỉ bằng đổi tên GPU. Không gọi `Run All` nhiều lần song song; Interrupt cell sẽ dừng nhóm subprocess do notebook tạo.

## Kết quả và chạy lại

Mỗi run tạo thư mục riêng có timestamp để không trộn kết quả cũ. ZIP cuối chứa:

- `quality_report.json`: confusion, precision, recall, coverage, mean/P95 theo cặp và peak VRAM PyTorch từng GPU;
- `judgments.jsonl`: raw JSON, nhãn chuẩn, phán đoán, lỗi consistency và latency từng cặp;
- `run_config.json`, `runner_source.py`: cấu hình, model/revision, package, hash dữ liệu/source thực;
- `preflight.json`, `console.log`, heartbeat/status.

Không có weights hoặc ảnh trong ZIP kết quả. Gửi ZIP này để đối chiếu ba cấu hình local NF4 / T4 FP16 / RTX32B BF16. Cùng query limit/seed sẽ dùng cùng cặp đầu vào, nhưng model, dạng số và phần cứng khác nhau nên cần báo cả accuracy lẫn tốc độ.

Chỉ số trên cặp cân bằng có nhãn không phải precision trên gallery chưa gán nhãn và không phải điểm retrieval/PinPoint. Artifact ghi `valid_for_submission: false` vì là teacher offline. Chưa dùng nhãn mới vào training.

## Tái tạo các gói trên máy chuẩn bị có Internet

```powershell
python scripts/prepare_teacher_dependencies.py
python scripts/verify_teacher_snapshot.py --profile rtx6000_32b_bf16 --local-dir outputs/kaggle_teacher_assets/qwen3vl32b/model
python kaggle/build_teacher_notebooks.py
python scripts/package_kaggle_components.py --component code --output-dir outputs/kaggle_teacher_v2_review_v4
```

Dependencies đã hoàn tất hoặc code output đã tồn tại thì chọn thư mục output mới, không ghi đè artifact cũ. Tải model bị ngắt có thể chạy lại lệnh prepare cùng `--local-dir` để tiếp tục; chỉ upload khi có `teacher_snapshot.json` và log `[verified]`. Notebook code syntax/logic và wheel dependency closure được kiểm trên local; chưa tuyên bố đã kiểm GPU Kaggle hoặc thực thi wheel Linux trên Windows.
