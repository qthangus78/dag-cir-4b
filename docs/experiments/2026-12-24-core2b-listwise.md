# 2026-12-24 — CORE 2B train tiếp với loss listwise

- **Người chạy:** Thắng (tài khoản Kaggle `thngtrnnhquc`).
- **Câu hỏi / giả thuyết:** Thay hinge KD bằng distillation cả danh sách từ Qwen 8B, train tiếp từ CORE epoch 2, có tăng Overall trên Visual 1.212 không?
- **Commit:** `79ea9b6` (bẩn). SHA-256 nguồn `a0725b81cf6e2309661cd81d7ea70bd54eab9704ac74c26aa2c01c96e071f8f1`.
- **Config:** `reranker_lora_core2b_listwise.yaml` chồng lên `reranker_lora_core2b_ap10.yaml`. Cả hai đã gỡ khỏi repo. Nhiệt độ 2,0, vi lô 8 cặp, hạng neo FashionIQ 10, khởi tạo từ adapter CORE epoch 2 (`0054a50e…`).
- **Dữ liệu / split:** Train theo lịch CORE, 23.340 lượt truy vấn, 257.473 cặp. Đánh giá trên Visual 1.212 với shortlist đã khóa `33596ba8…`.
- **Phần cứng:** 1 × RTX PRO 6000 Blackwell (95 GB), 46 CPU, RAM 177 GB, BF16, loss FP32. torch 2.11.0+cu130, transformers 5.24.1, peft 0.22.0.
- **Chế độ model:** `fallback_mode: false`.
- **Trạng thái xuất:** `valid_for_submission: false` vì đây là lượt chọn checkpoint trên validation.
- **Phạm vi báo cáo:** Đủ 1.212 truy vấn ở cả ba epoch. Số liệu đo trực tiếp, khoảng tin cậy tính bằng bootstrap theo cặp truy vấn.

## Lệnh đã chạy

```powershell
.\.venv\Scripts\python.exe kaggle/build_reranker_lora_core2b.py --listwise
```

Lệnh push lên Kaggle: TODO (không có trong artifact). [Notebook](https://www.kaggle.com/code/thngtrnnhquc/cir-reranker-lora-core2b-listwise)

## Kết quả

Bảng dưới là epoch 2, epoch tốt nhất của lượt này, sau fusion.

| Độ đo | @1 | @5 | @10 | @25 | @50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| mAP | 0,4975 | 0,4908 | 0,5138 | 0,5282 | 0,5311 |
| Recall | 0,3158 | 0,5850 | 0,6953 | 0,7929 | 0,8326 |

| Overall sau fusion | Cả 1.212 | CIRR (700) | i-CIR (152) | FashionIQ (120) | MERIT (110) | M-FashionIQ (30) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| CORE epoch 2 (điểm xuất phát) | **0,548959** | 0,509319 | 0,724797 | 0,539988 | 0,439383 | 0,577927 |
| Listwise epoch 1 | 0,546350 | 0,509339 | 0,726927 | 0,537352 | 0,415625 | 0,534092 |
| Listwise epoch 2 | 0,548533 | 0,512439 | 0,739582 | 0,533143 | 0,411168 | 0,525488 |
| Listwise epoch 3 | 0,546862 | 0,512290 | 0,735484 | 0,524919 | 0,403240 | 0,546511 |

| Listwise epoch 2 trừ CORE epoch 2 | Chênh lệch | Khoảng tin cậy 95% |
| :--- | ---: | :--- |
| Cả 1.212 | −0,0004 | [−0,0062; +0,0055] |
| i-CIR | +0,0148 | [−0,0001; +0,0318] |
| MERIT | −0,0282 | [−0,0591; +0,0022] |
| M-FashionIQ | −0,0524 | [−0,1276; −0,0007] |
| FashionIQ | −0,0068 | [−0,0216; +0,0065] |

| Hiệu năng | Giá trị |
| :--- | ---: |
| Tổng tham số | 3.571.807.232 |
| Độ trễ trung bình / truy vấn (ms), chia theo batch 4 | 910,92 |
| Độ trễ P95 / truy vấn (ms), chia theo batch 4 | 1.447,88 |
| RAM / VRAM đỉnh khi đánh giá | 33.381 MB / 9.415 MB |
| VRAM cấp phát đỉnh khi train | 94,9 GB, 4 lần hết bộ nhớ |
| Thời gian indexing offline | Không dựng lại index, dùng shortlist đã khóa |
| Thời gian train / toàn bộ | 13.484 s / 17.356 s |

## Nhận xét

- Kết quả hòa với CORE epoch 2. Notebook cũng khuyến nghị giữ adapter CORE epoch 2. Nhóm hai ảnh tham chiếu (MERIT) giảm ở cả ba epoch.
- Phần loss từ teacher chỉ chiếm 6,4%, 8,2% và 7,8% tổng loss ở ba epoch. Lượt chạy vì vậy vẫn chủ yếu học từ nhãn, chưa kiểm chứng được distillation thuần.
- Hai bước lọc đã làm teacher yếu đi. MERIT bị loại khỏi KD, và danh sách có điểm cao nhất dưới 0,3 bị bỏ.
- Ví dụ AP@10 tăng: CIRR `27809` ("Dog looks up from the bed.") +0,75. Ví dụ giảm: `merit:train:1955` (ghế có kiểu tựa lưng của ảnh 1 và màu của ảnh 2) −0,83.
- Mỗi cặp train phải chạy forward hai lần nên tốc độ chỉ đạt 19,2 cặp/giây.

## Bước tiếp theo

Giữ CORE epoch 2. V10 đổi sang distillation từ danh sách 8B đầy đủ trên Qwen reranker gốc theo [ADR 0023](../decisions/0023-reranker-lora-v10.md).
