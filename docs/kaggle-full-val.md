# BGE + Qwen Reranker trên toàn CIRR val bằng Kaggle

> Workflow l?ch s?: t?o notebook theo l?nh generator trong t?i li?u n?y khi c?n; file sinh ra ? `outputs/legacy_notebooks/`. Hai notebook hi?n h?nh xem [b? c?c workspace](workspace-layout.md).

Notebook: `outputs/legacy_notebooks/cirr_bge_qwen_full_val_rtx6000.ipynb`. Đây là đánh giá retrieval đầy đủ, không train và không dùng PinPoint.

## Phương pháp cố định

- Input: toàn4181 query và2297 ảnh CIRR val. Runner từ chối dữ liệu thiếu hoặc giới hạn query khi dùng config này.
- BGE-VL native composition trên text gốc, không QueryNormalizer, giống pipeline lab128query. Lấy Top50 bằng exact cosine NumPy, loại reference. Điểm tương đương FlatIP, nhưng latency implementation có thể khác FAISS.
- Qwen3-VL-Reranker-2B chấm đủ50, cùng instruction và min/max pixels4096/262144 của lab. Không DAG head, adaptive gate hoặc clone penalty.
- Fusion:0,32 minmax(stage1 score trên50candidate)+0,68 Pyes. Không chọn lại alpha sau khi xem điểm.
- Config hiện tại `configs/bge_qwen_full_val_lab.yaml`: BF16, imagebatch256. Reranker gom nhiều query và thử batch16/32/64/128/256/512, chọn throughput đo cao nhất với allocated≤86GiB/free≥6GiB. Batch khác local1/v1batch8; giữ model/prompt/pixel/fusion nhưng floating-point/output có thể khác. Policy đã đo trên96GB ởv2, chọn512; chưa chứng minh tối ưu toànGPU. Xem [ADR0015](decisions/0015-rtx6000-throughput-and-retrieval-deps.md).
- BGE @40fb48217f521df22a2a5bf15edd52ed1146ef05 + Qwen reranker @4bd860ac4f15ad1897a214615cccc700f8f71818. Tổng exact dự kiến2.555.148.545, auditor đếm thực và chặn vượt4B, kể cả backbone đã giải phóng GPU.
- `fallback_mode:false`, `valid_for_submission:false` vì experiment. Không tạo ZIP nộp hoặc truy cập Codabench.

## Input cần gắn

| Dataset | Nội dung |
| --- | --- |
| cirr-code | Cập nhật bằng `outputs/kaggle_full_val_v3/cirr_code.zip` để có log trực tiếp |
| cirr-dataset | Dataset CIRR đã có, cần phần val |
| cirr-teacher-deps | Dùng lại wheelhouse teacher-deps đã có |
| cirr-runtime | Dùng lại Dataset runtime cũ có BGE và Qwen Reranker2B |

Không cần Dataset teacher32B hoặc student-backbone. Không upload lại ảnh/CIRR hoặc deps. Runtime models có đúng revision; notebook dùng teacher-deps cho stack chính và chỉ lấy các wheel extras được pin từ runtime. Nếu chưa có Dataset cirr-runtime trên Kaggle, upload `outputs/kaggle_components/cirr_runtime.zip` khoảng5,43GB thành Dataset private rồi gắn vào. Nếu đã có thì chỉ Add Input.

Notebook nhận cả Input đã giải nén hoặc ZIP theo manifest. Weights đọc trực tiếp từ Input đã giải nén; nếu chỉ có ZIP thì giải nén vào Working. Không tạo cache weights thứ hai trên HuggingFace. Component và từng model kiểm SHA256 trước nạp; không chỉ tin tên thư mục. Preflight yêu cầu CUDA BF16, VRAM ít nhất16GiB và các class Transformers cần thiết. Bootstrap cài extras offline từ runtime theo `kaggle/retrieval-extra-requirements.txt`, rồi import thực `qwen_vl_utils`, `av`, `requests` trước khi chạy BGE. Chọn RTX PRO6000 96GB cho lượt này.

## Chạy

1. Import notebook vào session mới, chọn RTX PRO6000 96GB và Internet OFF.
2. Gắn đúng4 Dataset ở bảng, chỉ một version mỗi component để tránh ambiguity.
3. Giữ config mặc định và Run All. Không có `LIMIT_QUERIES`; command cố định `--queries 0 --pipelines bge`.
4. Notebook verify → cài overlay/extras không thay torch → preflight → encode gallery/query BGE → giải phóng process → warmup/calibration batch Qwen → rerank toàn val → metric và ZIP. OOM chỉ chia đôi batch, giữ thứ tự và mapping; batch1 vẫn OOM thì dừng. Đo/cộng thời gian thất bại và cleanup vào throughput.
5. Tải `bge_qwen_full_val_<timestamp>_results.zip`, gửi lại để review.

### Tiến độ trực tiếp từ v3

V2 đã in tiến độ trong worker nhưng parent redirect ra file nên notebook chỉ thấy heartbeat. Bảnv3 tee stdout qua parent, mỗi dòng xuất hiện trong cell đồng thời flush vào `bge.retrieve.log`/`bge.rerank.log` và outerconsolelog. Không cần mở file để theo dõi calibration nữa.

Cell hiển thị phase/load/warmup, mỗi batchcalibration thử và kết quảVRAM/throughput, batchđược chọn/lýdo, OOMsplit, số ảnh gallery duy nhất đãencode/tổng, query retrieval/tổng và rerankpairs/query/imageoccurrences đãxửlý/tổng. Có elapsed/ETA, allocated/reserved/free và batchsize thực theo từng batch. Journal vẫn giữ prediction/score để review; tiến độ không làm đổi prompt/fusion/model. ETA là ước lượng từ tốc độ đã chạy, không hứa thời gian hoàn tất.

Không cần chạy lại fullval chỉ để đo lại chất lượng khi chỉ cập nhật log. Nếu chạy thử bảnv3, updatecode và import notebook, giữ4Dataset cũ và InternetOFF. Backend vẫn HuggingFace; [ghi chú vLLM](research/vllm-compatibility-2026-12-10.md) giải thích hỗ trợmodel, dependency và điều kiện chưa đáp ứng.

**Đã có kết quả v2:** full4181query hoàn tất, mAP@10=0,64888/Recall@10=0,88615; batch512, peakallocated49,609GiB,27,642cặp/s,0OOM. Xem [review thực nghiệm](experiments/2026-12-10-bge-qwen-full-val-v2-kaggle-review.md).

Nếu lỗi, chạy cell download cuối để tải log và mọi row đã hoàn tất. Journal `bge.rerank_progress.jsonl` là chẩn đoán, không resume cache hoặc metric full. Run mới dùng thư mục timestamp mới. Chưa có cơ chế tiếp tục giữa hai session; không tuyên bố full nếu thiếu query. Pha rerank v2 thực đo khoảng2giờ6phút; không coi đây là dự báo cố định hoặc toàn thời gian notebook.

## Artifact và profiling

Giữ `selection.json`, `suite.yaml`, `provenance.json`, `source_snapshot/`, `status.json`, `bge.retrieval.json`, `bge.result.json`, `comparison.json`, journal và logs. Chạy ngoài Git thì commit đểnull, không giả commit; vẫn lưu source snapshot/hash và hash component code.

Metric stage1 và cuối dùng evaluator chung, K1/5/10/25/50 cùng Overall. Không dùng kết quả128query để giả fullval. Encode gallery offline ghi riêng, loại download/checksum/load. Calibration/warmup tách riêng, lưu `batch_calibration.json`; bảng batch/OOM và throughput theo wall-time thật, không cộng latency các row bị dùng chung batch. Latency rerank là span từ batch thành công đầu tiên chứa query đến batch hoàn tất query, không phải serial online latency hoặc queue latency; phần OOM vẫn có trong throughput tổng. Chưa đo end-to-end serving. RAM lấy mẫu giữa query; VRAM PyTorch allocated/reserved, không tổng VRAM hệ thống. Không cộng P95 từng pha thành P95 toàn pipeline.

Lượt Kaggle v1 ngày10/12 đã hoàn tất BGE nhưng rerank dừng ở warmup do thiếu `qwen_vl_utils`; chưa có metric cuối. Bản sửa chỉ cần code/notebook mới, dùng lại cả4Dataset, không upload lại deps/runtime. Xem [review lỗi](experiments/2026-12-10-full-val-kaggle-dependency-fix.md).

## Tái tạo từ repo

```powershell
python kaggle/build_full_val_notebook.py
python scripts/package_kaggle_components.py --component code --output-dir outputs/kaggle_full_val_v3
```

CLI tương đương sau khi runtime và CIRR có sẵn:

```powershell
python -B -u pipeline_lab/run.py --config configs/bge_qwen_full_val_lab.yaml --data-dir data/CIRR --runtime-dir outputs/kaggle_components/cirr_runtime --queries 0 --pipelines bge --output-dir outputs/full_val_new_run
```

Giữ cấu hình local128query và các artifact cũ để đối chứng. Không thay model/weights hoặc cập nhật gói đã chạy rồi coi là cùng protocol.
