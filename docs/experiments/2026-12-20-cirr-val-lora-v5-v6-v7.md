# 2026-12-20 — So sánh LoRA V5, V6 và V7 trên CIRR val

- **Người chạy:** Codex theo yêu cầu của nhóm, trên Kaggle của Bảo.
- **Câu hỏi:** Checkpoint nào đạt Overall CS419 cao nhất trên cùng 4.181 truy vấn CIRR val?
- **Commit:** `f240809`, cây Git có thay đổi. Gói mã nhúng có SHA-256 `d6970292e0470a7b8cb68af008d35a265c7cd88801c95717037ccd9a352afe21`.
- **Thiết lập:** [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml) với Qwen embedding gốc, 50 ứng viên cố định mỗi truy vấn, trọng số rerank 0,8. Snapshot Stage 1 có SHA-256 `08ef340d531b6b119ee0f5fcf36b1a8dd31282306544daad585dcce3fe13831c`. V5 bước 1.953, V6 bước 2.814, V7 bước 936.
- **Phần cứng:** Yêu cầu một RTX PRO 6000 BF16, tối đa 12.600 giây, nhóm 4 truy vấn, tối đa 32 cặp và 16.384 token mỗi lượt forward. Dùng lại Stage 1 cũ, không dựng index mới.
- **Dữ liệu:** Gắn lại gói CIRR, model nền và kết quả V7 sẵn trên Bảo. [Dataset bổ sung riêng tư](https://www.kaggle.com/datasets/bonguynvnl/cs419-cirr-val-lora-delta) tải 70.281.955 byte, gồm checkpoint V6 và các thứ hạng V5/V6 cần tái sử dụng.
- **Chế độ model:** Kiểm kê runtime yêu cầu 3.554.374.656 tham số và bật chế độ nghiêm ngặt. Lượt đánh giá nội bộ trên CIRR val đặt `valid_for_submission: false`.
- **Phạm vi báo cáo:** Chấm chung đủ 4.181 câu, báo thêm 3.620 câu ngoài mẫu chọn checkpoint. Dùng lại ranking đầy đủ của V5 và V7 cùng 1.069 ranking V6 (561 câu chọn checkpoint và 508 câu ngoài mẫu). Chỉ suy luận lại 3.112 câu V6 còn thiếu.

## Lệnh đã chạy

```powershell
python -B outputs/kaggle_cirr_val/build.py
kaggle -W datasets create -p (Resolve-Path 'outputs/kaggle_cirr_val/delta').Path --keep-tabular
kaggle -W kernels push -p (Resolve-Path 'outputs/kaggle_cirr_val/notebook').Path --accelerator NvidiaRtxPro6000 --timeout 12600
kaggle -W kernels status bonguynvnl/cs419-cirr-val-lora-v5-v6-v7
```

[Notebook phiên 1](https://www.kaggle.com/code/bonguynvnl/cs419-cirr-val-lora-v5-v6-v7/versions/1/log) dừng trước khi chấm do lỗi cú pháp trong worker được sinh ra. Kaggle đã nhận [notebook phiên 2](https://www.kaggle.com/code/bonguynvnl/cs419-cirr-val-lora-v5-v6-v7/versions/2/log) sau khi sửa cách giữ ký tự xuống dòng trong chuỗi mã và thêm bước biên dịch worker lúc tạo notebook. Phiên 2 dùng lại [manifest đầu vào](../../outputs/kaggle_cirr_val/plan.json).

## Kết quả

Phát lại ranking trong kiểm tra CPU cục bộ tái lập Overall sau trộn của V5 là 0,749137 và V7 là 0,738139 trên đủ 4.181 câu. Điểm của V6 và profiling GPU đang chờ phiên Kaggle hoàn tất.
