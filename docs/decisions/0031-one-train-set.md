# 0031. Một tập train chung và nguồn nhãn

Ngày 28/12/2026 · DR-02, DR-04, RR-10

## Quyết định

Mọi mã train đọc câu, nhãn và điểm 8B từ `data/cir/train/` qua [cir_train.py](../../src/data/cir_train.py). Mỗi truy vấn có một dòng. Phiên bản cần ít nhãn hơn lọc trên các dòng này. Hai tập cũ `train` và `train_embed` được lưu ở `outputs/data_backup_20261228/`. [Lịch sử gói V11](0028-reranker-lora-v11.md) ghi tác động của việc đọc hai tập riêng.

- Loại 344 câu có ảnh tham chiếu hoặc đích trùng val vào `excluded_queries.json`. Ghi các nhãn khác trùng ảnh val vào `held_out_ids`.
- Giữ đích phát hành là dương. Lưu riêng phản đối của người rà ở `review_rejected_target_ids` và của 32B ở `qwen32b_rejected_target_ids`.
- Giữ nguồn nhãn rà riêng với nguồn 32B. Hàm `undisputed` loại nhãn còn tranh chấp. [Bộ dựng V11-C](0028-reranker-lora-v11.md#v11-c) kiểm tra thêm các câu bị bác đích.

## Nhãn Qwen 32B

**Tập train chung dùng cả nhãn dương và âm do Qwen3-VL-32B-Instruct chấm ngoại tuyến.** [ADR 0007](0007-cirr-source-id-top8-direct.md) mô tả cách chấm. Quy tắc chỉ nhập dương của [ADR 0010](0010-offline-label-distillation.md) áp dụng cho bản distillation ngày 15/12. Ngưỡng lọc của [ADR 0025](0025-embed-train-data.md) thuộc thử nghiệm embedder cũ.

Đối chiếu theo `query_id` và ID ảnh trong `queries_train.json` của `outputs/data_backup_20261228/before_32b_merge/` và `data/cir/train/`. Cả hai bản có cùng 36.221 truy vấn.

| Nguồn | Dương mới | Âm mới | Dương đã có, gỡ tranh chấp | Âm đã có, gỡ tranh chấp |
| :--- | ---: | ---: | ---: | ---: |
| CIRR | 0 | 3.214 | 178 | 4 |
| FashionIQ | 0 | 204 | 644 | 251 |
| M-FashionIQ | 0 | 1.400 | 103 | 278 |
| MERIT | 0 | 0 | 0 | 3 |
| **Tổng** | **0** | **4.818** | **925** | **536** |

Trong bản hiện tại có **52.070 cặp dương và 153.564 cặp âm**. Trong đó 9.185 cặp có nguồn `qwen32b_positive`, gồm 7.289 cặp ngoài đích phát hành. Cả 9.185 đều thuộc `positive_ids`. Toàn bộ 14.716 cặp có nguồn `qwen32b_negative_ids` đều thuộc `hard_negative_ids`. Không có cặp vừa dương vừa âm. Các trường nguồn có thể trùng nhau nên không cộng thẳng số nhãn 32B với số nhãn đã rà.

Các trường hợp loại có chủ đích gồm 490 cặp âm FashionIQ chưa xác nhận câu tương đương, 99 ảnh có thể là bản sao của đích và 368 ảnh OACIRR do 32B bác 222/228 đích phát hành. Nguồn bổ sung còn có các lượt rà và đề xuất nhãn bằng công cụ AI cho LaSCo, CIRCO và OACIRR. Tập hiện tại giữ 220 câu OACIRR với 9 âm theo danh tính mỗi câu. Khi báo cáo V2-D và V12-D, khai báo cả 1.139 cặp âm của lượt rà bổ sung trong gói V11-C đã khóa.

**Qwen3-VL-Reranker-8B** cung cấp điểm xếp hạng. Lần gộp bổ sung 2.953 danh sách CIRR và 3.536 điểm lẻ, khôi phục `s1_ids` cho 162 câu FashionIQ. Tổng cộng 19.417 câu có điểm 8B. Xem `data/cir/train/source_summary.json`, mục `merge_32b` và `lists_filled`.

## Nguồn câu viết lại

| Phạm vi | Nguồn ghi nhận | Căn cứ |
| :--- | :--- | :--- |
| Luồng MERIT trước lô mở rộng | Qwen3.8-27B | [Quy trình MERIT](../research/external-cir-import.md#viết-lại-truy-vấn-merit) và `workflow.merit_rewrites` trong bản tổng hợp trước gộp |
| Lô 24/12 trong V11-C, gồm 1.851 câu MERIT và 887 câu FashionIQ | Chưa thống nhất | ADR 0025 tại commit `2c6b361` ghi Claude cho lô mở rộng. [Nhật ký V12-D](../experiments/2026-12-28-reranker-lora-v12d.md#v12-d) ghi Qwen3.8-27B theo xác nhận sau đó của nhóm. Việc khớp ID và nội dung chỉ xác định được câu đã dùng. |

Bản `before_32b_merge/summary.json` ghi Qwen3.8-27B cho cả hai nguồn ở cấp quy trình. Với lô 24/12, đối chiếu `query_id`, `rewrite` và `text` từ `data/external_cir/embed_v1/ready.json` với `manifest.json` trong `v11_train.bin` sau khi chuẩn hóa cách gọi ảnh bằng `train_text`. Khi khai báo checkpoint, dùng nguồn của từng lô.

[ADR 0015](0015-offline-labeling-approval.md) ghi phạm vi TA cho phép teacher lớn gán nhãn train ngoại tuyến. Nguồn câu viết lại và nhãn có công cụ AI hỗ trợ cần được khai báo và xác nhận riêng trước khi nộp. [Bảng khai báo công cụ](../report/README.md#công-cụ-ai-đã-dùng-rr-08)
