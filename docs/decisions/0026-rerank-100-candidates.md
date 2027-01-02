# 0026. Cho V10 chấm 100 ứng viên thay vì 50

- **Trạng thái:** Đối chứng V10 ở độ sâu 50 và 100 ảnh. D100 đã đo đủ 7.635 câu. Cấu hình phát triển V2-D + V12-D chọn 80 ảnh theo [ADR 0038](0038-second-round-v12d.md).
- **Ngày:** 2026-12-25
- **Yêu cầu liên quan:** CR-03, DR-02, RR-05

## Bối cảnh

[Cấu hình Shared Qwen + V10 lúc thử nghiệm](0024-choose-lora-v10.md) lấy 50 ảnh từ Stage 1 rồi cho V10 chấm cả 50. Ảnh đúng nằm ngoài top 50 không có cơ hội được đưa lên.

### Độ sâu rerank trên Visual

Ngày 25/12, nhóm phân tích thứ hạng đã xuất từ notebook 1. Với embedder Qwen gốc và V10, khi tăng từ 50 lên 100 ứng viên, Overall trên Visual tăng từ 0,5493 lên 0,5576. Bảng dưới ghi chênh lệch theo từng tập.

| Tập | Số câu | Mức tăng | Khoảng tin cậy 95% |
| :--- | ---: | ---: | :--- |
| Visual 1.212 | 1.212 | +0,0083 | [+0,0049; +0,0122] |
| Ngoài CIRR | 512 | +0,0117 | [+0,0056; +0,0194] |
| i-CIR | 152 | +0,0059 | [+0,0022; +0,0108] |
| CIRCO | 60 | +0,0030 | [+0,0006; +0,0067] |

Không phải nguồn nào cũng tăng: M-FashionIQ (60 câu) giảm từ 0,5831 xuống 0,5781.

**Cấu hình cao nhất trên Visual không phải cấu hình này.** Embedder có LoRA truy vấn với 100 ảnh đạt 0,5762, còn embedder gốc với 100 ảnh đạt 0,5576. Nhóm chưa dùng LoRA truy vấn vì hai lý do không liên quan tới PinPoint:

- Gói train thử nghiệm có 2.846 câu viết lại trên 7.676 câu, TA chưa xác nhận nguồn câu ([ADR 0025](0025-embed-train-data.md)).
- `src/` chưa nạp được adapter cho embedder.

### Trọng số trộn điểm trên Visual

Ngày 25/12, nhóm cũng đo trên CPU khi tăng α từ 0,8 lên 0,9. Nhóm 252 câu thuộc các nguồn LoRA truy vấn chưa học gồm 152 câu i-CIR, 60 câu CIRCO và 40 câu LaSCo.

| Embedder | Δ Overall trên Visual 1.212 (KTC 95%) | Δ Overall trên 252 câu (KTC 95%) |
| :--- | :--- | :--- |
| Qwen gốc | +0,0033 [−0,0021; +0,0090] | +0,0107 [+0,0026; +0,0205] |
| Qwen với LoRA truy vấn | −0,0057 [−0,0106; −0,0008] | +0,0088 [+0,0038; +0,0142] |

Với Qwen gốc, khoảng tin cậy trên toàn bộ Visual còn chứa 0. Cấu hình chấm 100 ứng viên giữ α ở 0,8.

## Quyết định

- Dùng [shared_qwen_lora_v10_d100.yaml](../../configs/shared_qwen_lora_v10_d100.yaml). Chỉ đổi số ứng viên từ 50 lên 100. Model, adapter, α và phần phạt ảnh trùng giữ nguyên. Kết quả vẫn trả 50 ảnh.
- Chạy đủ 7.635 câu PinPoint một lần để báo cáo. **Không đổi độ sâu theo điểm của lượt này.**
- Khi chốt thử nghiệm, nhóm đã thấy điểm mẫu PinPoint 1.000 câu: chấm 100 ảnh tăng 0,0071 và LoRA truy vấn hơn embedder gốc 0,0013. Hai số này chỉ dùng để báo cáo theo [DR-02](../requirements.md#3-yêu-cầu-dữ-liệu-data-requirements).
- Luật nhận trong kế hoạch được viết sau khi đã có số của mức 100 ảnh, và yêu cầu 151 câu CIRCO trong khi hiện mới có 60. Vì vậy đây là kiểm tra lại, không phải phép thử độc lập.

## Hệ quả

- Tổng tham số không đổi: 3.571.807.232.
- Stage 2 chậm khoảng gấp đôi: trung bình 3,16 giây mỗi câu, P95 khoảng 4,56 giây, VRAM đỉnh 10.972 MB trên RTX PRO 6000. [Lượt đo đủ 7.635 câu](../experiments/2026-12-24-reranker-lora-v10.md#đánh-giá-trên-toàn-bộ-pinpoint)
- Khi trộn điểm, điểm Stage 1 được chuẩn hóa trên 100 ứng viên nên thứ tự trong top 50 cũ có thể đổi nhẹ.
- Bản gộp hai phần có thể mang cờ `valid_for_submission: true`. Cờ này chỉ xác nhận điều kiện kỹ thuật, không có nghĩa nhóm đã chọn cấu hình.
- D100 là cấu hình đối chứng cho [WeMM + V10](0027-wemm-v10.md) và có lệnh tái lập trong [nhật ký V10](../experiments/2026-12-24-reranker-lora-v10.md#tái-lập-và-kiểm-tra-bản-xuất).
