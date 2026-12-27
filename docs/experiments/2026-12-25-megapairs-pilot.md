# 2026-12-25 — Thử chất lượng MegaPairs trước khi train reranker V11

- **Người chạy:** Thắng (tài khoản Kaggle của Huy, `huytrnngl`).
- **Câu hỏi / giả thuyết:** Nhãn MegaPairs có đủ sạch để train reranker không, và LoRA V10 còn cách Qwen 8B bao xa trên ảnh web? Nếu còn xa thì chấm 6.000 câu rồi train V11.
- **Commit:** `6c6b052` (bẩn). SHA-256 nguồn `c2c7f57339df6b26be8af059e6226e69c7de0cc0b386745851c4c7e0ed9b9553`.
- **Cấu hình:** Dùng các tệp 0, 583 và 1167. Mỗi danh sách gồm ảnh đích và 19 ảnh lấy từ ba khoảng hạng 1–20 (10 ảnh), 21–60 (5 ảnh) và 61–100 (4 ảnh). Reranker 2B và V10 theo [shared_qwen_lora_v10.yaml](../../configs/shared_qwen_lora_v10.yaml).
- **Dữ liệu / split:** MegaPairs-Standard, tập train, 3 trong 1.751 tệp: 44.787 cặp, gallery 88.403 ảnh. Lấy 3.000 cặp để đo Stage 1, còn 1.479 cặp sau khi lọc. Chọn 500 câu, mỗi câu 20 ảnh.
- **Phần cứng:** 1 × RTX PRO 6000 Blackwell (95 GB). torch 2.11.0+cu130. Batch 32 khi mã hóa ảnh, 20 khi chấm. Bộ nhớ đỉnh không đo.
- **Chế độ model:** `fallback_mode: false` với teacher 8B. Code dừng ngay nếu reranker 2B phải dùng bản dự phòng.
- **Trạng thái xuất:** `valid_for_submission: false` vì đây là phép đo trên dữ liệu train, không xuất kết quả truy hồi. Teacher 8B chỉ chạy offline.
- **Phạm vi báo cáo:** Đủ 500 câu cho cả ba model. Khoảng tin cậy 95% dùng bootstrap theo câu, 2.000 lần trong `report.json` và 4.000 lần ở các số tính lại trên CPU. Mỗi câu chỉ có một ảnh đích được gán nhãn, nên MRR phạt cả những ảnh khác cũng đúng nghĩa.

## Notebook đã chạy

Sau lượt thử, nhóm đã gỡ mã nguồn, cấu hình và kiểm thử riêng của MegaPairs khỏi repo.

Notebook riêng tư: [cs419-megapairs-pilot](https://www.kaggle.com/code/huytrnngl/cs419-megapairs-pilot), phiên bản 2, tổng 61,4 phút: mã hóa ảnh 35,4, chấm 8B 13,6, chấm hai model 2B 12,0. Phiên bản 1 dừng sau khoảng 30 giây do trùng tên biến giữa hai cell, chưa chấm cặp nào.

Kết quả nằm trong `outputs/megapairs_pilot/output/`, không commit. SHA-256 của `queries.json` là `055d68d3…`, `scores_8b.jsonl` là `480a8c69…`, `scores_v10.jsonl` là `45b82b9b…`.

## Kết quả

Các ngưỡng đã ghi trong config trước khi chạy.

| Điều kiện | Kết quả | Ngưỡng | Đạt |
| :--- | :--- | ---: | :--- |
| Ảnh đích được 8B cho ít nhất 0,08 điểm | 87,8% [85,0; 90,6] | 87% | Có, sát ngưỡng |
| Câu có từ hai ảnh đạt 0,5 điểm trở lên | 4,4% [2,8; 6,4] | 21% (mức của MERIT) | **Không** |
| 8B xếp ảnh đích tốt hơn V10, chênh lệch MRR | +0,0385 [+0,0151; +0,0610] | Cận dưới > 0 | Có |
| KL từ V10 tới 8B | 0,1219 [0,1142; 0,1299] | > 0,13 | **Không** |

| Reranker | MRR | Ảnh đích đứng đầu | KL tới 8B |
| :--- | ---: | ---: | ---: |
| Qwen 8B | 0,7026 | 59,2% | — |
| Qwen 2B gốc | 0,6679 | 53,8% | 0,3523 |
| LoRA V10 | 0,6641 | 54,0% | 0,1219 |

V10 trừ 2B gốc: MRR −0,0038 [−0,0213; +0,0129].

| Stage 1, embedder gốc | @10 | @50 | @100 |
| :--- | ---: | ---: | ---: |
| Recall, 3.000 cặp | 0,8413 | 0,9493 | 0,9720 |
| Recall, 1.479 cặp sau khi lọc | 0,6978 | 0,8999 | 0,9432 |

49,6% số cặp bị loại vì riêng câu chữ đã tìm ra ảnh đích trong top 10.

## Nhận xét

- **V10 theo sát 8B trên ảnh web.** V10 chỉ còn 35% khoảng cách KL của bản gốc, trong khi trên câu giữ riêng của V10 là 42% (0,109 / 0,257).
- **Gần 8B hơn nhưng không xếp ảnh đích tốt hơn.** KL giảm 65% mà MRR không đổi so với bản gốc. Vì vậy lượt này không cho thấy học thêm cùng kiểu trên MegaPairs sẽ làm tăng điểm.
- **8B vẫn hơn V10 ở câu mà nó cho ảnh đích 0,2–0,5 điểm:** MRR +0,0698 [+0,0270; +0,1122] trên 208 câu. Nhóm được chia sau khi xem điểm nên chỉ là dấu hiệu.
- **Ít câu có nhiều ảnh đúng.** Mức 21% của MERIT đo trên danh sách ứng viên khác, nên phép so sánh chỉ gần đúng. Ở ngưỡng 0,3 thì tỷ lệ là 25,6%.
- **Xem bằng mắt 24 câu:** đa số cặp hợp lý, khoảng 5–6 câu mơ hồ. Ví dụ `00583:13228` đòi người "no facial hair" nhưng ảnh đích có râu. Teacher cũng có lúc sai: ở `00583:11351`, câu "Remove the high collar", 8B cho áo cổ cao 0,39 và ảnh đích 0,10.
- **Embedder gốc đã tìm được phần lớn ảnh đích của MegaPairs.** Kế hoạch ngày 25/12 đặt ngưỡng dừng LoRA truy vấn v2 ở Recall@100 ≥ 0,95 trên 3.000 câu giữ riêng. Kết quả đạt 0,9720 trên cả 3.000 câu và 0,9432 trên 1.479 câu còn lại sau lọc.

## Quyết định sau lượt thử

- Tối 25/12, nhóm dừng kế hoạch gói dữ liệu, chấm tiếp 6.000 câu, train V11 và LoRA truy vấn v2. Hướng tiếp theo là [thử WeMM ở Stage 1](../research/2026-12-25-wemm-embedding-trial.md).
- Chưa đối chiếu ảnh MegaPairs với các tập đánh giá (`eval_overlap_checked: false`). Phải làm việc này trước nếu sau này dùng để train.
