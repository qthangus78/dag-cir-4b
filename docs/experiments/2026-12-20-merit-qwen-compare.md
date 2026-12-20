# 20/12/2026 — Qwen gốc và BCE 20% trên MERIT holdout

Phúc yêu cầu, Codex chạy [Kaggle v1](https://www.kaggle.com/code/tnina2612/cs419-merit-qwen-vs-bce20) để kiểm tra liệu LoRA BCE đã train với 20% CIRR có cải thiện mAP@10 trên MERIT hay không.

- Git `ccec590`, cây bẩn do script mới. SHA-256 gói mã `ca7ae699b0f515e36cb87391d9d294e7468d6964ac0ed333bfca65b7518347cc`.
- Dùng [tập đã lọc](2026-12-20-merit-holdout-bce.md) gồm 78 câu, 283 ảnh gallery, hai tham chiếu mỗi câu. Cùng top 50 Stage 1 với SHA-256 `017d3bea2f1fc396ea89e957dca9dc06069dc677de383851dc66f65b569d81fd`. Không tính lại index. Chi phí offline lần trước 20,99 giây.
- Qwen3-VL-Reranker-2B gốc chạy mới. BCE 20% epoch 3 dùng lại xác suất thực đo trên RTX từ lượt trước. Đối chiếu SHA-256 và tái lập đúng toàn bộ thứ hạng BCE. Cả hai dùng `configs/shared_qwen_huy_phuc.yaml`, holistic, fusion α = 0,8, BF16, batch 25, NVIDIA RTX PRO 6000 Blackwell Server Edition.
- Cả hai có `fallback_mode=false` và `valid_for_submission=false` vì đánh giá trên tập con MERIT. Không dùng PinPoint.

## Lệnh đã chạy

Cần đầu ra lượt trước ở `outputs/merit_holdout/results/v1/holdout/clean` và các nguồn riêng của notebook trên Kaggle.

```powershell
py -3.14 -X utf8 kaggle/merit_qwen_compare.py
kaggle kernels push -p outputs/merit_holdout/cs419-merit-qwen-vs-bce20 --accelerator NvidiaRtxPro6000 --timeout 7200
kaggle kernels output tnina2612/cs419-merit-qwen-vs-bce20 -p outputs/merit_holdout/base/v1 -q
```

## Kết quả (%)

| Mô hình | Độ đo | @1 | @5 | @10 | @25 | @50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen gốc | mAP | 61,54 | 63,21 | 65,36 | 66,71 | 66,89 |
| BCE 20% | mAP | 50,00 | 49,27 | 53,24 | 54,50 | 54,84 |
| Qwen gốc | Recall | 42,16 | 73,92 | 83,03 | 93,16 | 96,15 |
| BCE 20% | Recall | 32,04 | 63,96 | 79,44 | 89,84 | 96,15 |

| Mô hình | Overall | NegRecall@10 ↓ | Tổng tham số | Verifier + fusion TB / P95 (ms) | VRAM đỉnh verifier (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen gốc | 0,680784 | 40,21% | 3.536.942.080 | 2549 / 2634 | 7,75 |
| BCE 20% | 0,581834 | 30,49% | 3.538.547.712 | 2599 / 2741 | 7,75 |

Hai lượt không đo RAM hệ thống. Đã kiểm lại fusion và metric tại máy, khớp `outputs/merit_holdout/base/v1/compare/metrics.json`. NegRecall là trung bình theo câu. Đếm trực tiếp số cặp truy vấn và âm khó lọt vào top 10 được 72 với Qwen gốc và 55 với BCE.

## Nhận xét và điểm dừng

Qwen gốc hơn 12,12 điểm phần trăm mAP@10, CI 95% từ +4,23 đến +19,76 theo bootstrap ghép cặp 10.000 lần, seed 0. Qwen gốc thắng 38 câu, hòa 30 và thua 10. AP@10 của câu 721 giảm từ 1 xuống 1/7 khi dùng BCE, còn câu 419 tăng từ 0 lên 1. HitRate@10 cùng đạt 87,18%.

Đây là đối chứng sau khi xem kết quả ba tỷ lệ trên cùng holdout, chỉ đo một seed train. [CIRR val](2026-12-20-bce-cirr-val.md) cho kết quả khác với [mốc Qwen gốc trên CIRR](2026-12-19-cirr-merit-compare.md). Dừng thử tỷ lệ CIRR và báo cáo riêng hai bộ dữ liệu. Không suy rộng sang PinPoint.
