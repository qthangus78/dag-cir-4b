# 2026-12-20 — Qwen embedding gốc trên PinPoint

- Codex chạy [notebook CPU riêng tư phiên 2](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-qwen-embedding-score/versions/2) trên tài khoản Bảo. Notebook SHA-256 `a1386fbd226ad3a729781995e772992066cc27e5e1d732e11f4792ab5cbdf0f4`.
- Lượt chấm dùng checkout `f240809` có thay đổi. Ranking nguồn lấy từ [lượt V5 của Bảo](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-lora-v5-resume), commit `c85e9af` có thay đổi. SHA-256 của Stage 1 là `2a8e49142b169f4f5701653bacc055c69d4946b7d6c42f8c1e4c8d4bfdca4e6c`.
- Stage 1 theo [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml), Qwen3-VL-Embedding-2B revision `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda`, 2.127.532.032 tham số, BF16, 2.048 chiều, FAISS FlatIP, DAG head tắt. Chấm theo thứ tự `candidate_ids`, trước rerank và trộn điểm. Nguồn ghi `fallback_mode: false`.
- PinPoint `059d6e4`, đủ 7.635 truy vấn và 50 ứng viên duy nhất mỗi câu. Index nguồn có 109.598/109.600 ảnh do hai ảnh CDN lỗi HTTP 403.
- Điểm phục vụ đánh giá nghiên cứu, `valid_for_submission: false`. Notebook chỉ xuất bảng điểm. Bản đối chiếu trên CPU cục bộ cho cùng toàn bộ chỉ số.

## Lệnh đã chạy

```powershell
kaggle -W kernels push -p outputs/kaggle_pinpoint/cs419-pinpoint-qwen-embedding-score --timeout 900
kaggle -W kernels status bonguynvnl/cs419-pinpoint-qwen-embedding-score
kaggle -W kernels output bonguynvnl/cs419-pinpoint-qwen-embedding-score/2 -p outputs/kaggle_pinpoint/results/bao-qwen-embedding-score --page-size 50
```

## Kết quả

**Overall CS419 đạt 0.211514.** mAP có trọng số đạt 0.217126049 và Recall có trọng số đạt 0.206184732. [Bảng điểm JSON](../../outputs/kaggle_pinpoint/results/bao-qwen-embedding-score/pinpoint_qwen_embedding_metrics.json), SHA-256 `77c898b7283ff2da736e3096434e7119f944ae0f0c8152de327aa51cc6b0b71a`.

| Độ đo | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mAP | 0.283955 | 0.197934 | 0.177509 | 0.184482 | 0.194523 |
| Recall | 0.048227 | 0.160792 | 0.235216 | 0.337495 | 0.412605 |
| HitRate | 0.283960 | 0.497710 | 0.573670 | 0.668630 | 0.725740 |

mAP@10 sau khi bỏ ảnh âm khó đạt 0.18875, tăng tương đối 6.33%. NegRecall@10 đạt 0.08942. Ling. Sens. đạt 0.18609.

| Ảnh tham chiếu | Số truy vấn | Overall | mAP@10 | Recall@10 | Recall@50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 6629 | 0.234481 | 0.197748 | 0.261081 | 0.454152 |
| 2 | 1006 | 0.060002 | 0.044140 | 0.064781 | 0.138835 |

Lượt CPU dùng 103.419 giây để đọc, xác minh đầu vào và tính điểm. Lượt GPU nguồn lập chỉ mục ngoại tuyến trong 1.080,445 giây, mã hóa truy vấn trong 91,745 giây và tìm kiếm trong 208,069 giây. [Nhật ký lượt nguồn](2026-12-18-pinpoint-lora-v5.md)
