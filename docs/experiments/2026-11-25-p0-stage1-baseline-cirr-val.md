# 2026-11-25 — P0: baseline tầng 1 (BGE-VL-large gốc) trên CIRR val

- **Người chạy:** TODO
- **Câu hỏi / giả thuyết:** Mốc tầng 1 khi chưa train head và chưa rerank. Pool top-50 có đủ ảnh đúng để reranker đẩy lên không?
- **Commit:** `720b58b` (bẩn: còn thay đổi chưa commit, gồm `configs/p0_*.yaml` mới)
- **Config:** `configs/p0_stage1_only.yaml` (giống `default_4b_pipeline.yaml`, ngoại trừ `retriever.dag_head.enabled: false` và `reranker.enabled: false`). Phương pháp thực sự chạy: `QueryNormalizer` theo luật → truy vấn composed gốc của BGE-VL → FlatIP → bước fusion **vẫn áp dụng** phạt bản sao ảnh tham chiếu (`clone_penalty`), không có head và reranker.
- **Dữ liệu / split:** CIRR val (4.181 truy vấn, gallery 2.297 ảnh). Nguồn: mirror Kaggle `anhngzv/cirr-cir`; chú thích là repo chính thức của CIRR (MIT), ảnh từ NLVR2 (xem `docs/report/README.md`). Ảnh tham chiếu bị loại khỏi kết quả.
- **Phần cứng:** RTX 4050 Laptop 6 GB, AMD 16 luồng, Windows 11, Python 3.13.5, torch 2.14.1+cu126, transformers 5.24.1, bf16, batch index 128.
- **Chế độ model:** `valid_for_submission: true` (`fallback_mode: false`, `dag_head_enabled: false`)

## Lệnh đã chạy

```powershell
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe scripts/run_retrieval.py --phase all --config configs/p0_stage1_only.yaml `
  --dataset-type cirr --data-dir data/CIRR --split val --index-dir artifacts/cirr_val_index `
  --output-dir outputs/p0_cirr_val_stage1 --top-k 50
```

## Kết quả

| Độ đo | @1 | @5 | @10 | @25 | @50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| mAP | 0.4195 | 0.5371 | 0.5500 | 0.5557 | 0.5569 |
| Recall | 0.4195 | 0.7264 | 0.8225 | 0.9120 | 0.9515 |

Chẩn đoán (CIRR chỉ có một ảnh đúng; hard negative là các ảnh còn lại trong `img_set`):
- mAP@10 không tính hard negative: 0.5858 (ΔmAP 6,52%);
- NegRecall@10: 0.2600;
- composite score do script in ra: 0.6451. Đây là chỉ số tự định nghĩa của repo, **không phải** công thức tổng hợp chính thức của EV-05 (requirements §11 Q2 chưa có câu trả lời). Không trích như điểm chính thức.

| Hiệu năng | Giá trị |
| :--- | ---: |
| Tổng tham số | 427.616.513 (chỉ backbone; head và reranker tắt) |
| Độ trễ trung bình / truy vấn (ms) | 117,079 (trung vị 102,952) |
| Độ trễ P95 / truy vấn (ms) | 177,955 |
| RAM / VRAM đỉnh | 2.494 MB / 841,78 MB |
| Thời gian indexing offline | 31,42 s (2.297 ảnh, 73,1 ảnh/s) |

## Nhận xét

- R@50 = 95,15%: pool top-50 chứa ảnh đúng ở hơn 95% truy vấn, nên trần cho reranker cao. Khoảng cách giữa R@1 (41,95) và R@50 là chỗ reranker có thể khai thác.
- NegRecall@10 = 0,26: các ảnh cùng `img_set` (gần giống nhau) vẫn chiếm nhiều chỗ trong top-10. Đây là đúng loại lỗi mà reranker cross-encoder nhắm tới.
- Chưa tính R_subset@1 (giao thức phụ của CIRR).

## Bước tiếp theo

- Đo reranker (`configs/p0_native_rerank.yaml`). Rerank cả val ở 50 ứng viên mất khoảng 16 giờ trên RTX 4050 (khoảng 0,28 s/ứng viên, ADR 0003), nên cần chạy trên một phần truy vấn hoặc trên Kaggle.

## Baseline CIRR test1 cùng ngày

Cùng cấu hình tầng 1 chạy ở chế độ nghiêm ngặt trên 4.148 truy vấn, với index `artifacts/cirr_test1_index` gồm 2.315 ảnh. Độ trễ trung bình là 137,702 ms và P95 là 213,357 ms. Thứ hạng vẫn ở `outputs/p0_cirr_test1_stage1/results.jsonl`.

ZIP JSON cũ có SHA-256 `bfc432d1…8811`, diagnostics lúc chạy ghi `valid_for_submission: true`. Bản đó chưa upload và ZIP đã được dọn khỏi workspace. Theo Q1 và Q6 cập nhật sau thí nghiệm, phase Training – Public Test dùng CIRR `val`, ID của phase và ZIP có `submission.csv`. [Định dạng và đối chiếu dữ liệu phase](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)
