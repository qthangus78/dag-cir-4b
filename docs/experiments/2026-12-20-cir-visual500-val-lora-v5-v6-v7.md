# 2026-12-20 — LoRA V5, V6 và V7 trên CIR Visual500 val

- **Người chạy:** Codex theo yêu cầu của nhóm, trên Kaggle của Bảo.
- **Câu hỏi:** Trên cùng gallery và shortlist, checkpoint nào xếp hạng tốt nhất khi tính cả các ảnh đúng bổ sung?
- **Commit:** `f240809`, cây Git có thay đổi. Mã nhúng có SHA-256 `a0b1240c6ed291fdbbdc54653ec2d17a574929489e9ab851cc275450d7edafe4`.
- **Config:** [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml) với cùng top 50 Stage 1 và trọng số rerank 0,8. Dùng ba checkpoint đóng băng ở bước 1.953, 2.814 và 936.
- **Dữ liệu:** `data/cir_split_1060_val`, bản Visual500 có 1.060 truy vấn trên gallery 31.334 ảnh. Có 700 câu CIRR, trong đó 268 câu có nhiều ảnh đúng và 504 cặp dương được bổ sung. Tổng cộng có 491 câu nhiều ảnh đúng từ sáu nguồn. SHA-256 của manifest truy vấn là `4424aa53de8209db4d6529694510f783670bc1fb009fbecba4291c3bdda769bc`.
- **Phần cứng:** Yêu cầu một RTX PRO 6000, BF16, 4 câu mỗi nhóm, tối đa 32 cặp và 16.384 token mỗi lượt forward. Giới hạn phiên 21.600 giây. Notebook ghi riêng thời gian dựng index và thống kê rerank.
- **Trạng thái xuất:** Đánh giá nội bộ, đặt `valid_for_submission: false`. Khi chạy, notebook yêu cầu chế độ nghiêm ngặt và audit 3.554.374.656 tham số cho từng cấu hình có một adapter.
- **Phạm vi báo cáo:** Báo mAP, Recall và Overall trên toàn bộ tập, từng nguồn, nhóm nhiều ảnh đúng và riêng nhóm CIRR nhiều ảnh đúng. Ảnh đúng bổ sung là nhãn rà nội bộ. Mỗi checkpoint chấm lại đủ 1.060 câu trên cùng gallery mới.

## Lệnh đã chạy

```powershell
python -B kaggle/build_cir_visual500_comparison.py
kaggle -W datasets create -p (Resolve-Path 'outputs/kaggle_v3_visual500/delta').Path --keep-tabular
kaggle -W kernels push -p (Resolve-Path 'outputs/kaggle_v3_visual500/notebook').Path --accelerator NvidiaRtxPro6000 --timeout 21600
```

Lệnh Kaggle dùng profile của Bảo. Gói riêng tư tái sử dụng 31.160 ảnh từ dữ liệu có sẵn và thêm 600 ảnh, manifest mới cùng ba adapter. [Dataset đầu vào](https://www.kaggle.com/datasets/bonguynvnl/cs419-cir-visual500-val-inputs)

## Kết quả

Kaggle đã nhận phiên 1. Kiểm tra CPU đã xác minh hash của 31.760 ảnh, gồm gallery và ảnh chỉ dùng làm tham chiếu, cùng ba adapter. Với câu CIRR `37337` có ba ảnh đúng, xếp đủ ba ảnh đúng lên đầu cho Recall@1 bằng 0,333333 và Recall@5 bằng 1,0. TODO chờ điểm và profiling thực đo trong `cir_visual500/comparison.json`. [Log phiên 1 trên Kaggle](https://www.kaggle.com/code/bonguynvnl/cs419-cir-visual500-val-lora-v5-v6-v7/versions/1/log)
