# 22/12/2026 — LoRA V9-C với tối đa sáu cặp U–U

Codex thực hiện theo yêu cầu của Thắng ở commit `79ea9b6` với cây Git có thay đổi. Tên V9-C ở đây chỉ biến thể pairwise mở rộng từ [V9-B](../research/2026-12-22-v9b-training-plan.md). Đối chứng listwise trong tài liệu nghiên cứu chưa chạy.

## Cấu hình

- YAML (`reranker_lora_v9c.yaml`, đã gỡ, còn trong notebook `run-v9c`) giữ mô hình, seed 42, batch 16, 1.461 bước và loss của V9-B, khởi tạo adapter mới. Bộ chọn cặp (`lora_v9c_sampling.py` trong cùng notebook) ưu tiên cặp chưa lấy ở epoch trước, giữ cặp đầu bảng khi có thể, rồi giảm số ảnh cần chấm. Mỗi lượt dùng tối đa 6 cặp U–U. Loss hinge lấy trung bình trong từng truy vấn, giữ ngưỡng p ≥ 0,30, chênh logit > 2, margin 0,5 và hệ số tối đa 0,10.
- Dùng V4 của Thắng cùng teacher 11.641 truy vấn. Đã đối chiếu lại SHA-256 snapshot, teacher, config và ba lịch với bản dùng cho V9-B. Kiểm tra nội dung toàn bộ ảnh khi khởi chạy. Visual 1.212 dùng để chọn epoch trên cùng shortlist top 50, fusion 0,8.
- Yêu cầu một RTX PRO 6000, BF16, loss FP32, 9 giờ, Internet tắt. Không cho phép fallback. Phiên nghiên cứu giữ `valid_for_submission: false`.

## Đo trên lịch trước khi push

| Chỉ số | V9-B | V9-C |
| --- | ---: | ---: |
| Lượt truy vấn có KD | 5.092 | 5.092 |
| Lượt cặp KD | 9.925 | 26.453 |
| Cặp phân biệt theo truy vấn và hai ID ảnh | 9.629 | 24.244 |
| Lượt ảnh U cần chấm | 16.369 | 27.129 |
| Tổng lượt chấm ảnh | 155.466 | 166.226 |

Có 3.704 lượt đủ sáu cặp. Ba epoch có 8.559, 9.072 và 8.822 lượt cặp. Nhóm lớn nhất có 18 ảnh, tối đa 12.320 token sau padding. Phần tăng 6,9% là số lượt chấm ảnh. Chưa đo thời gian GPU hay hiệu quả truy hồi. Bộ test đạt 205/206, chỉ lỗi test ngân sách Visual Comparison do thiếu `configs/reranker_comparison.yaml`.

## Lệnh

```powershell
.venv/Scripts/python.exe kaggle/pack_reranker_lora_v9c.py
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe scripts/run_demo_check.py
.venv/Scripts/python.exe kaggle/build_reranker_lora_v9c.py
python -c "from kaggle import api; api.kernels_push_cli('artifacts/kaggle/cir-reranker-lora/run-v9c','32400','NvidiaRtxPro6000')"
```

SHA-256 mã nguồn nhúng `033202a04f11cf19ed334d678f9f9c143107daeb1cacc977f93e8789f78ced86`. SHA-256 notebook `ba5b6cf443e057412baf2e890f3d124fc491cdf19aff2a8b1a613ffc89a9e0b8`.

Kaggle xác nhận [phiên 1](https://www.kaggle.com/code/thngtrnnhquc/cir-reranker-lora-v9c/versions/1). Demo cục bộ xuất ZIP thành công. Không theo dõi queue. TODO khi có output là bổ sung audit tham số, indexing, độ trễ, bộ nhớ và metric từng epoch.
