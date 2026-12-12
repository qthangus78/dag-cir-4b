# 2026-12-12 — Rà ứng viên CIRR val bằng Qwen 32B

- **Mục tiêu.** Đề xuất ảnh dương bổ sung để rà trước khi đo trên bộ nhãn mở rộng. Bộ nhãn chính thức dùng cho phép đo chuẩn.
- **Dữ liệu.** 450 query từ 450 `img_set`. Chấm 3.194 ứng viên 6+2 sau gộp ảnh trùng pixel và loại các nhóm ảnh trùng đích hoặc reference. Chấm thêm 450 `target_hard` để đối chứng, trong đó 50 ảnh nằm ngoài shortlist gốc. Tổng cộng 3.644 cặp. [Nguồn shortlist](2026-12-12-cirr-val-s1-rerank8b-450.md)
- **Cấu hình.** Commit `08d46b9c8dec3c8eaf74072e215f10d0e95eaa0a`, cây Git có thay đổi. Dùng Qwen3-VL-32B-Instruct BF16, Source-ID và Direct few-shot, rồi gọi checklist cho query có ảnh đích bị chấm âm. Mỗi ca checklist có một lượt đầu và tối đa hai retry. Giữ kích thước ảnh 672 px và tăng lên 896 px ở retry cuối. Đề xuất dương bổ sung vẫn chờ rà. [Roster, cấu hình và checksum sáu notebook](../../artifacts/kaggle/cirr-val-checklist-retry-32b-450/plan.json)
- **Môi trường.** Sáu notebook Kaggle private, Internet Off, yêu cầu RTX PRO 6000, timeout 16.200 giây mỗi notebook. Ba tài khoản Thắng, Phúc và Kim chạy hai notebook mỗi tài khoản. `train_eligible: false` và `valid_for_submission: false`.

## Lệnh đã chạy

```powershell
.\.venv\Scripts\python.exe -B kaggle/build_cir_val_candidate_review.py
kaggle -W kernels push -p "artifacts/kaggle/cirr-val-checklist-retry-32b-450/<shard>" --accelerator NvidiaRtxPro6000 --timeout 16200
```

## Trạng thái Kaggle

Ngày 12-12, Kaggle nhận phiên v1 của cả sáu notebook, 75 query mỗi notebook. Đã kiểm tra checksum, biên dịch mã trong payload và đối chiếu số cặp của từng shard. Toàn bộ 96 unit test đạt.

| Tài khoản | Notebook 01 | Cặp | Notebook 02 | Cặp |
| --- | --- | ---: | --- | ---: |
| Thắng | [v1](https://www.kaggle.com/code/thngtrnnhquc/cirr-val-checklist-retry-32b-thang-01/versions/1/log) | 609 | [v1](https://www.kaggle.com/code/thngtrnnhquc/cirr-val-checklist-retry-32b-thang-02/versions/1/log) | 607 |
| Phúc | [v1](https://www.kaggle.com/code/ducphuc16/cirr-val-checklist-retry-32b-phuc-01/versions/1/log) | 607 | [v1](https://www.kaggle.com/code/ducphuc16/cirr-val-checklist-retry-32b-phuc-02/versions/1/log) | 607 |
| Kim | [v1](https://www.kaggle.com/code/thienkimtranvan/cirr-val-checklist-retry-32b-kim-01/versions/1/log) | 607 | [v1](https://www.kaggle.com/code/thienkimtranvan/cirr-val-checklist-retry-32b-kim-02/versions/1/log) | 607 |

Tiến trình theo dõi tự tải ZIP và kiểm tra từng shard trước khi gộp đề xuất dương. TODO điền số đề xuất, kết quả đối chứng ảnh đích, elapsed và VRAM sau khi đủ ZIP. [Biên nhận đẩy](../../artifacts/kaggle/cirr-val-checklist-retry-32b-450/push-receipts/) · [Tiến độ](../../artifacts/kaggle/cirr-val-checklist-retry-32b-450/progress.log)
