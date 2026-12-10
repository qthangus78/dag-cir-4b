# So sánh pipeline retrieval trên máy local

Thư mục độc lập; không sửa pipeline nộp bài, không train, không đọc PinPoint hoặc tập teacher audit. Mọi output là thí nghiệm CIRR val, `valid_for_submission: false`, không tạo ZIP nộp Codabench.

## Các pipeline chạy được

| ID | Retriever | Reranker | Tổng tham số khai báo |
| --- | --- | --- | ---: |
| bge | BGE-VL-large native composition | Qwen3-VL-Reranker-2B | 2.555.148.545 |
| clipstral | Mistral Multimodal Embed 1B, normalized image/text weighted sum | Cùng reranker | 3.369.152.257 |
| siglip2 | SigLIP2 So400m patch16-512, cùng quy tắc weighted sum | Cùng reranker | 3.264.087.730 |
| bge_clipstral | RRF hợp hai Top-50 thành một Top-50 | Cùng reranker | 3.796.768.770 |

Chưa có DAG head được train cho các backbone mới. Đây là phép sàng lọc training-free; không kết luận giới hạn chất lượng sau fine-tune. Trọng số text/image, RRF, độ phân giải, batch và fusion nằm trong `suite.yaml`. Mọi model được pin revision; code remote của BGE/Clipstral chạy từ snapshot đó. Số tham số thực được đếm khi nạp, rồi cộng cả các backbone đã giải phóng GPU vào ngân sách rerank. Không fallback, không quantization.

Qwen Embedding 2B + reranker 2B vượt 4B, nên không có trong suite. Nhánh Qwen embedding độc lập và PE-Core chưa triển khai trong lượt này; không hiển thị như pipeline đã chạy.

## Chạy bằng PowerShell từ repo

Môi trường CUDA hiện có: `artifacts/cuda_env`, RTX5060 Laptop8GB. Giữ torch CUDA đang có; không cài lại `requirements.txt` vào môi trường này chỉ để chạy lab.

```powershell
.\artifacts\cuda_env\Scripts\python.exe -m pip install -r pipeline_lab/requirements-extra.txt
# Kiểm ngân sách, không tải weights:
.\artifacts\cuda_env\Scripts\python.exe -B pipeline_lab/run.py --plan --output-dir outputs/pipeline_lab/plan
# Pilot: cùng128 query, toàn bộ gallery CIRR val:
.\pipeline_lab\run_local.ps1
# Hoặc chạy ít trước để kiểm khả năng nạp model (vẫn toàn gallery):
.\pipeline_lab\run_local.ps1 -Smoke
# Đánh giá toàn bộ query val, tốn thời gian hơn:
.\pipeline_lab\run_local.ps1 -Queries 0
```

Cần Internet ở lần đầu để tải weights/code. Ngoài cache BGE/Qwen đang có, Clipstral và SigLIP2 thêm khoảng7GB tệp weights gốc (BF16/FP32). Không tải teacher32B. Các tiến trình chạy tuần tự, một model trên GPU mỗi lần; batch ảnh2, reranker1. Nếu OOM: tạo config mới giảm batch, ghi rõ cấu hình; không âm thầm giảm độ phân giải hoặc đổi model. Cần PowerShell execution policy cho phép script local; có thể gọi trực tiếp Python theo `--help` nếu bị chặn.

## Phương pháp và đọc kết quả

- Chọn query bằng hash(seed, query_id), cùng danh sách cho mọi pipeline, không chọn theo nhãn hoặc prediction. `--queries 0` lấy toàn val. Luôn giữ toàn gallery; loại reference khỏi ranking.
- Không dùng nhãn train hoặc pseudo-label. Không can thiệp tập512 nhóm teacher audit (CIRR train).
- Mỗi retriever encode lại reference và text khi đo query; gallery vectors được tính offline. Tìm kiếm exact cosine bằng NumPy, tương đương FlatIP về điểm; chưa tối ưu tốc độ FAISS.
- Rerank đủ50 candidate cho mọi pipeline, không gate, không clone penalty. Fusion cố định:0,32 minmax(stage1 score) +0,68 P(yes). Đây là phương pháp lab riêng, không mặc nhiên trùng P0/P1 production.
- Lưu điểm reranker, prediction và metric stage1/cuối, mọi K của metric chuẩn. `comparison.json` xếp theo mAP@10 đã chọn trước; chỉ ghi ứng viên đứng đầu khi mọi pipeline yêu cầu đều hoàn tất và không phải smoke. Tập nhỏ hoặc điểm hòa không chứng minh ưu thế; xác nhận trên toàn val trước khi chọn.
- Profiling stage1 và rerank đo riêng, có CUDA synchronize và warmup. Chi phí gallery encoding riêng trong `*.retrieval.json`, không gồm download/load. Latency ensemble end-to-end chưa đo: hai nhánh được tính ở tiến trình riêng; không suy tốc độ triển khai từ wall-time suite. RAM là RSS lấy mẫu giữa query, có thể bỏ lỡ peak ngắn. VRAM là PyTorch peak allocated, không phải tổng GPU.
- Không resume/cache dùng chung giữa hai run. Mỗi thư mục mới giữ config, revision, danh sách query, hash toàn ảnh/annotation, hash source, Git status, versions và hardware. Không sửa code/config khi suite đang chạy: worker kiểm hash đầu/cuối và dừng nếu khác. Lỗi có log riêng và status; không báo pipeline thiếu kết quả hoặc hòa điểm thành một pipeline thắng.

Gửi lại toàn bộ thư mục run trong `outputs/pipeline_lab/` (hoặc nén ZIP). Tối thiểu cần `comparison.json`, `selection.json`, `provenance.json`, `suite.yaml`, `status.json`, các `*.result.json`, `*.retrieval.json` và log lỗi nếu có.
