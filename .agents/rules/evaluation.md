# Luật cho đánh giá và profiling

- Đo mAP@K và Recall@K với K ∈ {1, 5, 10, 25, 50} (EV-04). Dùng `NegRecall@10` và `Ling. Sens.` để chẩn đoán trong báo cáo.
- Giữ mẫu số mAP@K cấu hình được và giữ hành vi mặc định hiện tại khi Q3 trong `docs/requirements.md` còn mở.
- Khi sửa `SystemProfiler`, giữ độ trễ trung bình và P95 mỗi truy vấn, RAM/VRAM đỉnh, phần cứng và thiết lập đo. Ghi chi phí indexing offline riêng (RR-05, RR-06).
- Mọi thay đổi metric cần kiểm thử `unittest` với giá trị tính tay.
- Trong test có dùng registry, đặt `CS419_EVAL_REGISTRY` trỏ tới thư mục tạm theo `tests/test_pipeline_and_metrics.py`.
