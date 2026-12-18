# 2026-12-18 — Huy, ba bản CIRR val

- Trần Huy. Đo tác động khi thay A9 bằng ghép R5 trực tiếp hoặc thêm các bước kiểm chứng.
- Bản đóng gói dựa trên 4eb5401, có thay đổi chưa commit khi kiểm tra. Notebook ban đầu nằm ngoài Git. TODO xác định SHA từng lượt GPU nếu có.
- Xem [trọng số, bảng chi tiết và phiên bản adapter](../../kaggle/huy_retrieval/dec18/README.md). Qwen theo configs/shared_qwen_huy_phuc.yaml. RTX PRO 6000 cho A9 và R5, BGE trên T4. CPU replay chỉ tính lại thứ tự và metric từ tín hiệu model thật. TODO đo lại latency, peak VRAM, chi phí index và kiểm toán tham số toàn pipeline trên cùng thiết bị.
- CIRR validation 2.297 ảnh. Pilot 873 câu đã dùng để so sánh trọng số. Không xem như holdout chưa dùng. Không train hay đo trên PinPoint. Không có model_mode chuẩn trong log notebook. valid_for_submission: false vì đây là replay validation, không phải export theo phase.

## Kiểm tra CPU

Chạy run.py với a9, direct, fusion và a9 --full theo [README](../../kaggle/huy_retrieval/dec18/README.md). Khi kiểm tra tại máy dùng --artifacts và --labels trỏ đến gói cục bộ và bảng pairid, target_hard trích từ kết quả CIRR val. Không nạp nhãn trong bước xếp hạng.

| Bản | Số câu | R@1 | R@5 | mAP@10 | Overall |
|---|---:|---:|---:|---:|---:|
| A9 | 873 | 57,05% | 84,77% | 68,85% | 72,49% |
| A9 + R5 | 873 | 60,71% | 86,25% | 71,59% | 75,00% |
| Full Fusion | 873 | 61,51% | 86,48% | 72,21% | 75,57% |
| A9 | 4.181 | 55,25% | 84,31% | 67,50% | 71,26% |
