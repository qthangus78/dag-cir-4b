# ADR0018 — Hai notebook ensemble theo môi trường Kaggle

- Ngày: 10/12/2026.
- Trạng thái: triển khai chuẩn bị; chưa kiểm GPU thực, chưa thay pipeline chính.

## Bối cảnh

RTX PRO6000 của tài khoản bắt buộc Internet OFF, T4x2 có thể ON. Code hiện còn thay đổi
chưa commit, nên clone branch GitHub không đủ để tái lập code mới. Ensemble128query
theo ADR0013 có Recall@50 cao hơn nhưng mAP@10 thấp hơn BGE; cần đối chứng cùng ngân sách.

## Quyết định

Tạo hai điểm vào trong `kaggle/rtx6000_offline/` và `kaggle/t4x2_online/`, dùng chung
generator/bootstrap ở `kaggle/shared/`. Giữ đường dẫn notebook và artifact cũ làm lịch sử.
RTX6000 dùng code Dataset và runtime BGE/Qwen cũ, thêm component Clipstral/OpenCV Linux.
T4x2 nhúng source snapshot có SHA256 vào notebook, tải CIRR mirror đã dùng và pinned weights;
không upload code Dataset, không cần commit/push. Không có proprietary inference/API fallback.

Đối chứng BGE Top50 với RRF(BGE Top50, Clipstral Top50) cắt50. Cùng Qwen HF/prompt/pixel,
cùng50cặp/query, fusion0,32minmax(stage1)+0,68Pyes. RRF/cosine khác phân phối nên đây là phép
so toàn pipeline, không nhận là đã tách calibration khỏi chất lượng retriever.
Giữ model/license/revision ADR0013:2.555.148.545 và3.796.768.770param, tính cả indexing;
đếm lại thực trong worker. Không đổi cap4B hoặc dùng PinPoint.

RTX6000 BF16 fullval, tuần tự hai rerank worker. T4x2 FP16, pilot128query mặc định,
một worker/GPU; có thể đổi0query limit trước run mới để fullval. Hai bản sao reranker
phục vụ hai pipeline đối chứng độc lập, không gộp thành pipeline neural mới.
Giữ calibration theo throughput không dùng nhãn, log sống và kết quả từng phần;
calibration file riêng từng nhánh để tránh ghi đè khi chạy đồng thời.

## Hệ quả

Chỉ tạo validation experiment `valid_for_submission:false`, không xuất submission.
Không so128query với fullval hoặc FP16/BF16 như cùng thiết lập; không hứa parity hay speedup.
T4x2 concurrent wall không là latency phục vụ độc lập. Mỗi GPU giữ giới hạn VRAM riêng,
không coi T4x2 là một GPU32GB. Có test CPU cho orchestration/integrity; actual forward vẫn
phải được kiểm trong Kaggle trước kết luận model chạy ổn hoặc pipeline tốt hơn.
