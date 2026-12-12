# 2026-12-12 — Lọc ứng viên bổ sung trên 450 query CIRR val

- **Mục tiêu.** Chuẩn bị ứng viên để rà nhãn dương bổ sung, phục vụ đánh giá mở rộng trên CIRR val. Đo Recall và mAP theo `target_hard` chính thức để đối chiếu S1 với reranker trên cùng tập query.
- **Dữ liệu.** Lấy ngẫu nhiên 450 `img_set` và một query mỗi nhóm với seed 419, trước khi truy hồi. Mẫu chiếm 450/4.181 query val (10,76%). Gallery gồm đủ 2.297 ảnh val. [Roster và checksum notebook](../../artifacts/kaggle/cirr-val-s1-rerank8b-450/roster.json)
- **Cấu hình.** Commit `08d46b9c8dec3c8eaf74072e215f10d0e95eaa0a`, cây Git có thay đổi. S1 dùng BGE-VL-MLLM-S1 revision `455ac20c111813fbb263dd0f22d47d173a971582`, batch 8, FAISS FlatIP và Top 20 đã loại reference. Qwen3-VL-Reranker-8B revision `b212dc8c91a8164aef1ea2de9c1a867611e75c04` chấm batch 20. Shortlist lấy sáu ảnh theo 8B và hai ảnh còn lại tốt nhất trong Top 10 S1.
- **Môi trường.** Notebook private, Internet Off, BF16, timeout 10.800 giây. Manifest xác nhận NVIDIA RTX PRO 6000 Blackwell Server Edition.
- **Phạm vi.** Ứng viên và điểm rerank dùng cho hàng rà ngoại tuyến. `train_eligible: false` và `valid_for_submission: false`. Nhãn bổ sung cần được xác nhận trước khi đưa vào metric mở rộng. Bộ nhãn CIRR chính thức vẫn dùng để báo cáo metric chuẩn.

## Lệnh đã chạy

```powershell
python -B kaggle/build_cir_val_mining.py
kaggle -W kernels push -p artifacts/kaggle/cirr-val-s1-rerank8b-450/notebook --accelerator NvidiaRtxPro6000 --timeout 10800
kaggle -W kernels status thngtrnnhquc/cirr-val-s1-rerank-8b-450
```

## Kết quả

Kaggle nhận v1 lúc 17:55 ngày 12-12 (UTC+7). Tiến trình theo dõi ghi nhận `RUNNING` lúc 19:30 và `COMPLETE` lúc 20:20. Đã kiểm tra CRC, roster, revision, checksum mã nguồn và tái tạo shortlist từ bảng điểm của 9.000 cặp. [Kaggle v1](https://www.kaggle.com/code/thngtrnnhquc/cirr-val-s1-rerank-8b-450/versions/1/log) · [Kết quả kiểm tra](../../artifacts/kaggle/cirr-val-s1-rerank8b-450/verified-results.json)

| Xếp hạng | Recall@1 | Recall@5 | Recall@8 | mAP@8 |
| --- | ---: | ---: | ---: | ---: |
| S1 | 45,78% | 77,11% | 83,78% | 58,80% |
| Rerank 8B | 59,56% | 85,33% | 88,67% | 69,84% |
| 6 theo rerank + 2 theo S1 | 59,56% | 85,33% | 88,89% | 69,87% |

S1 và 8B cùng đưa được 413/450 target vào Top 20. Shortlist giữ 400 target trong 3.600 dòng. Sau khi gộp sáu vị trí trùng pixel trong cùng query, còn 3.594 dòng rà, gồm 3.194 ứng viên ngoài target chính thức. Các nhãn mới đang để trống. [CSV rà nhãn](../../artifacts/kaggle/cirr-val-s1-rerank8b-450/review-candidates.csv)

Indexing offline mất 527,14 giây cho 2.297 ảnh. Mã hóa 450 query mất 129,82 giây và tìm kiếm mất 0,42 giây. Chấm 9.000 cặp mất 1.908,16 giây. VRAM cấp phát đỉnh của hai pha S1 và 8B lần lượt là 17,23 và 27,95 GiB. Số tham số đo bằng PyTorch lần lượt là 7.566.264.320 và 8.767.123.696. [ZIP và manifest](../../artifacts/kaggle/cirr-val-s1-rerank8b-450/output-v1/cirr-s1-mining-review.zip)
