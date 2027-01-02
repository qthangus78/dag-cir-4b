# 0003. Tích hợp model đúng API chính thức và train head nhất quán với inference

- **Trạng thái:** Đã chấp nhận cho nhánh BGE.
- **Ngày:** 2026-11-25
- **Yêu cầu liên quan:** CR-03, CR-05, CR-06, DR-01, DR-02, EV-04, RR-05

## Bối cảnh

Nhánh BGE của [ADR 0001](0001-two-stage-model-stack.md) cần cho kết quả ổn định giữa các tiến trình, dùng cùng công thức khi train và suy luận, và chạy được trên GPU 6 GB. Rà soát phát hiện prompt Qwen khác định dạng chính thức, Transformers 5 nạp sai một phần trọng số BGE, và script train chưa tối ưu vector cuối dùng khi truy hồi.

## Quyết định

- **Qwen3-VL-Reranker-2B.** Dùng bố cục message chính thức, `process_vision_info(image_patch_size=16)` và padding trái khi chấm theo batch. Tính P(yes) bằng sigmoid của tích vô hướng giữa trạng thái cuối và hiệu trọng số đầu ra yes/no. Instruction cố định trong config áp dụng cho mọi truy vấn. [Mã reranker](../../src/models/reranker.py)
- **BGE-VL-large.** Gọi processor với giới hạn 77 token và dùng các projection head. Tạo vector composed theo công thức MMRet-CLIP cho từng ảnh tham chiếu rồi gộp theo trọng số attention. Trên Transformers 5, wrapper khởi tạo lại buffer `position_ids` và phục hồi trọng số từ checkpoint. Code từ xa từng khởi tạo ngẫu nhiên lại embedding token và embedding vị trí sau khi nạp, làm cosine tầng 1 lệch 0,05–0,34 giữa hai lần chạy cùng config. Sau khi sửa, tầng 1 và reranker cho kết quả giống hệt giữa các tiến trình của lượt kiểm chứng. [Mã backbone](../../src/models/backbones.py)
- **DAG-CIR head.** Train và suy luận cùng dùng câu đã chuẩn hóa, cùng `beta` theo truy vấn và vector cuối `normalize(w·native_agg + (1−w)·head)`, với `w = dag_head.native_blend_weight`. Train dùng ảnh tham chiếu thứ hai làm nhiễu để attention có tín hiệu học, dùng hard negative trong `img_set` và che các ảnh đích trùng trong batch. Chọn checkpoint trên CIRR `val` theo `(R@5 + R_subset@1)/2`. Epoch 0 đo riêng backbone. Khi đối chứng, `dag_head.enabled: false` dùng vector composed gốc. [Script train](../../scripts/train_dag_head.py)
- **Nhãn CIRR.** Positive chỉ gồm `target_hard`. Ảnh `target_soft=0.5` được bỏ qua khi xác định positive và hard negative. [Loader CIRR](../../src/data/cirr_dataset.py)

### Độ đo chẩn đoán PinPoint

- Mẫu số AP@K mặc định là `min(K, |positives|)`.
- NegRecall@10 của mỗi truy vấn chia cho `min(|neg|, 10)`. Truy vấn không có hard negative nhận 0 khi lấy trung bình. Khi tính mAP@10_no_hn, bỏ hard negative khỏi toàn bộ ranking rồi mới cắt top 10. ΔmAP% là `100 × (mAP@10_no_hn − mAP@10) / mAP@10`.
- Loader đọc `pinpoint_licensed.parquet` và `index_signatures.txt`, gom paraphrase theo cặp ảnh tham chiếu. [Mã tính điểm](../../src/evaluation/metrics.py) · [Loader PinPoint](../../src/data/pinpoint_dataset.py)

### Kiểm chứng trên GPU

Đo ngày 25/11/2026 trên RTX 4050 Laptop 6 GB với torch 2.14.1+cu126 và transformers 5.24.1.

| Thành phần | Tham số |
| --- | ---: |
| BAAI/BGE-VL-large, `exact_pytorch` | 427.616.513 |
| Qwen3-VL-Reranker-2B, `exact_pytorch` | 2.127.532.032 |
| DAG head chưa train, số khai báo | 10.429.952 |
| **Tổng** | **2.565.578.497** |

Độ trễ reranker trên ảnh 736 × 1104:

| Token tối đa/ảnh | Batch | ms/ứng viên | VRAM đỉnh |
| ---: | ---: | ---: | ---: |
| 1.800 | 1 | 819 | 4,29 GB |
| 1.800 | 4 | 5.772 | 5,23 GB |
| 512 | 1 | 513 | 4,17 GB |
| 256 | 1 / 4 | 282 / 278 | 4,07 / 4,37 GB |
| 128 | 4 | 161 | 4,16 GB |

Trên máy đo, Windows bắt đầu dùng bộ nhớ chia sẻ ở khoảng 4,5 GB VRAM, làm chấm chậm 5–7 lần. Nhánh BGE dùng `max_pixels: 262144` (256 token) và `batch_size: 4`. [Cấu hình BGE](../../configs/default_4b_pipeline.yaml)

### Chạy hai pha

- `stage1`, `rerank` và `fuse` dùng cùng gate và cách trộn điểm với lượt chạy một lệnh. So sánh trên model thật trong cùng tiến trình cho kết quả khớp. Đỉnh VRAM đo được là 0,85 GB ở `stage1`, 4,16 GB ở `rerank` và khoảng 5 GB khi chạy một lệnh.
- `fuse` kiểm tra cấu hình sinh cache, SHA-256 của `stage1.jsonl` gắn với điểm reranker và cờ fallback. Chỉ gate, cách trộn điểm và `top_k` có thể đổi khi dùng lại cache tương thích. Chế độ nghiêm ngặt chặn xuất khi dùng kết quả fallback. Diagnostics ghi `rerank_gate_reasons` để đối chiếu số lượt gate kích hoạt.
- Chọn cấu hình trên CIRR. Thời điểm và phạm vi chấm PinPoint theo [ADR 0018](0018-yaml-submission-trace.md#đánh-giá-pinpoint). Truy vết bản xuất mới theo [ADR 0018](0018-yaml-submission-trace.md).

## Hệ quả

Index tạo trước khi chuẩn hóa tên backbone cần dựng lại do chữ ký thay đổi. Checkpoint DAG-CIR train trước khi đồng bộ công thức train và suy luận cần huấn luyện lại. Khi nạp, pipeline đối chiếu `backbone_model` của checkpoint với backbone đang chạy.
