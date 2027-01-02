# 12–13/12/2026 — Lọc ứng viên và rà nhãn trên 450 truy vấn CIRR val

Nhóm chọn ngẫu nhiên 450 nhóm ảnh (`img_set`), mỗi nhóm một truy vấn, với seed 419 trước khi truy hồi trên đủ 2.297 ảnh val. **Qwen32B đề xuất thêm 637 ảnh dương trên 201 truy vấn.** Các đề xuất còn chờ rà. Điểm truy hồi dưới đây dùng ảnh đích chính thức `target_hard`.

## Lọc ứng viên bằng S1 và Qwen8B

BGE-VL-MLLM-S1 dùng FAISS FlatIP, loại ảnh tham chiếu và lấy 20 ảnh mỗi truy vấn. Qwen3-VL-Reranker-8B chấm lại 9.000 cặp. Nhóm chọn sáu ảnh có điểm 8B cao nhất và hai ảnh còn lại đứng đầu trong top 10 của S1.

| Cách xếp hạng | Recall@1 | Recall@5 | Recall@8 | mAP@8 | Recall@10 | mAP@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | 45,78% | 77,11% | 83,78% | 58,80% | 86,67% | 59,11% |
| Qwen8B | 59,56% | 85,33% | 88,67% | 69,84% | 90,22% | 70,01% |
| Danh sách 6+2 | 59,56% | 85,33% | 88,89% | 69,87% | — | — |

Trong 450 ảnh đích, 413 nằm trong top 20 và 400 có mặt trong danh sách 6+2. Gộp sáu vị trí trùng pixel trong cùng truy vấn làm số cặp giảm từ 3.600 xuống 3.594. Sau khi tách 400 ảnh đích, còn **3.194 ứng viên bổ sung** để rà.

[Danh sách truy vấn](../../artifacts/kaggle/cirr-val-s1-rerank8b-450/roster.json) · [Điểm và checksum](../../artifacts/kaggle/cirr-val-s1-rerank8b-450/verified-results.json) · [CSV ứng viên](../../artifacts/kaggle/cirr-val-s1-rerank8b-450/review-candidates.csv)

## Rà nhãn bằng Qwen32B

Sáu lô, mỗi lô 75 truy vấn, xử lý 3.194 ứng viên và 450 ảnh đích đối chứng, tổng cộng **3.644 cặp**. Nhóm đưa vào đối chứng cả 50 ảnh đích nằm ngoài danh sách 6+2. Qwen3-VL-32B-Instruct chấm theo ID nguồn và dùng ba ví dụ khi chuyển sang chấm trực tiếp. Nếu mô hình chấm âm ảnh đích, nhóm kiểm từng điều kiện và thử lại tối đa hai lần, tăng kích thước ảnh từ 672 lên 896 px ở lần cuối.

| Phán quyết về ảnh đích | Ban đầu | Sau kiểm tra |
| --- | ---: | ---: |
| Dương | 218 | 317 |
| Âm | 232 | 62 |
| Chưa rõ | 0 | 71 |

Trong 232 ảnh đích bị chấm âm, 99 chuyển dương. Kết quả đối chứng này đo cách mô hình chấm ảnh đích. Độ chính xác của 637 đề xuất bổ sung cần được đánh giá riêng.

[Kết quả kiểm tra sáu lô](../../artifacts/kaggle/cirr-val-checklist-retry-32b-450/verified-results.json) · [Lô 300 truy vấn khó và gói 750 truy vấn](2026-12-13-cirr-val-hard-300.md#gói-dữ-liệu-github)

## Cấu hình và lệnh đã chạy

Hai bước chạy ngoại tuyến trên Kaggle với RTX PRO 6000 Blackwell, BF16, commit `08d46b9` và cây Git có thay đổi. S1 dùng batch 8, Qwen8B dùng batch 20. [Manifest](../../artifacts/kaggle/cirr-val-s1-rerank8b-450/output-v1/cirr-s1-mining-review.zip) ghi revision và số tham số đo bằng PyTorch. Bản xuất giữ `train_eligible: false` và `valid_for_submission: false`.

- Dựng index ngoại tuyến cho 2.297 ảnh mất 527,14 giây.
- Mã hóa 450 truy vấn mất 129,82 giây, tìm kiếm mất 0,42 giây và chấm lại 9.000 cặp mất 1.908,16 giây. VRAM cấp phát đỉnh của S1 và 8B lần lượt là 17,23 và 27,95 GiB.
- Trung vị thời gian nạp Qwen32B trên sáu lô là 545,59 giây.

Lệnh dựng lô thứ hai dùng mã lịch sử trong Git tại `2c6b361`. Xem [quy trình rà CIRR val](../research/cir-labeling-kaggle.md).

```powershell
python -B kaggle/build_cir_val_mining.py
python -B kaggle/build_cir_val_candidate_review.py
```
