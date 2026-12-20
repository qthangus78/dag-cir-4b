# 18/12/2026 — Kiểm tra dữ liệu MERIT cho LoRA

- **Người chạy** Codex theo yêu cầu của Phúc.
- **Câu hỏi** Có bao nhiêu truy vấn MERIT đủ điều kiện để học xếp cặp mà không dùng lại cùng tệp ảnh ở train và dev?
- **Commit** `e1a758c`, cây có thay đổi trên `phuc/verifier-lora`.
- **Cấu hình** [merit_pairwise_lora.yaml](../../configs/merit_pairwise_lora.yaml), seed 42, dev 10%, không ghi đè.
- **Dữ liệu** `data/CS419_CIR_train.zip` ngày 18/12, SHA-256 `930ef98017a1f0f28d40f7262ee266f03321d5f3859b9e6f6e91d4f32b8dd68f`. Đã đối chiếu 32.667 mục trong SHA256SUMS. Đọc manifest từ `data/cirr_distill/` trong ZIP.
- **Phần cứng** Windows, Intel Core i7-10610U, RAM 16 GB, Python 3.14.
- **Chế độ** Kiểm dữ liệu trên CPU, không nạp trọng số, không fallback. `valid_for_submission: false` vì đây là kiểm tra nội bộ.

## Lệnh đã chạy

```powershell
py -3.14 scripts/train_merit_lora.py --check-only --output outputs/merit_check_1218
```

## Kết quả đo

| Hạng mục | Số lượng |
| --- | ---: |
| Truy vấn MERIT hai tham chiếu | 1.847 |
| Bỏ qua do thiếu âm khó | 109 |
| Train | 1.564 |
| Dev nội bộ | 174 |
| Cặp dương và âm trên dev | 1.231 |
| Tệp ảnh theo ID đã xác minh SHA-256 | 10.057 |

Kết quả nằm trong `outputs/merit_check_1218/run.json` và `split.json`. Chạy lại bước kiểm từ mã nhúng trong notebook ở thư mục tạm cho ra `split.json` giống từng byte. Xem [ADR 0013](../decisions/0013-merit-pairwise-lora.md) về cách chia và chọn nhãn.

Chưa chạy huấn luyện trên GPU. Không có số đo chất lượng, độ trễ truy hồi, RAM/VRAM đỉnh hay chi phí indexing trong lần kiểm này. Test Qwen3-VL thu nhỏ chỉ kiểm tra kỹ thuật cập nhật và nạp lại LoRA.
