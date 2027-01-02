# 0037. Chọn WeMM Query V2-D và reranker V12-D

Ngày 28–29/12/2026 · CR-01 đến CR-03, DR-02, DR-04

**Nhóm chọn V2-D (`keep_1@0.5`) và V12-D cho pipeline Kaggle.** Hai adapter dùng chung [gói V11-C](0028-reranker-lora-v11.md#v11-c) và học hai nhiệm vụ khác nhau. [ADR 0038](0038-second-round-v12d.md) chốt một lượt truy hồi với 80 ứng viên.

## WeMM Query V2-D

LoRA truy vấn rank 32 học cách lấy ứng viên. Vector ảnh giữ nguyên. [V2-B](../experiments/2026-12-28-wemm-query-v2.md#v2-b) bổ sung BCE, với ngưỡng sigmoid ở trung điểm hai trung vị cosine của ảnh đúng và ảnh sai trên train. [V2-C](../experiments/2026-12-28-wemm-query-v2.md#v2-c) chuyển sang V11-C, dùng đúng câu 8B đã chấm và cách D cho câu nhiều ảnh. Chỉ dẫn nêu số ảnh và đặt `[REF1]`, `[REF2]` trước ảnh trong cả train lẫn truy hồi.

[V2-D](../../configs/wemm_lora_v2d.yaml) giữ loss `KL + 0,25 × BCE + 0,1 × InfoNCE` trên 10.493 câu có nhãn. Để hạn chế vector truy vấn lệch khỏi WeMM gốc, 4.000 câu CIRR train khác chỉ học `β × (1 − cosine(vector mới, vector gốc))`. Chọn bằng seed 42, không dùng nhãn hay điểm teacher, không trùng câu hoặc ảnh tham chiếu với tập có nhãn và 160 câu probe.

Train một epoch cho mỗi β bằng 1 và 4, cùng thứ tự câu. V10 so hai adapter ở độ mạnh 0,5 trên val, rồi thử bản tốt hơn ở 1,0. Chỉ tăng độ mạnh khi cận dưới 95% của phần tăng thêm lớn hơn 0. [Validation chọn β bằng 1, độ mạnh 0,5](../experiments/2026-12-28-wemm-query-v2.md#v2-d).

## Reranker V12-D

Reranker học cách xếp lại các ứng viên. [V11](0028-reranker-lora-v11.md#v11) có nhiều câu LaSCo chỉ có ảnh đúng. KL học thứ tự, còn BCE một phía đẩy `p_yes` lên. Trên val, `p_yes` trung bình của ảnh sai LaSCo tăng từ 0,419 ở V10 lên 0,890 ở V11. Thử hạ logit theo nguồn trên val đưa Overall từ 0,5407 lên 0,5445. Đây chỉ là chẩn đoán, không áp dụng khi suy luận.

[V12](../../configs/reranker_lora_v12.yaml) cân tổng trọng số BCE của hai phía trong từng câu bằng [hàm balance](../../kaggle/lora_v11_plan.py). Câu thiếu ảnh âm chỉ học KL. Phiên V12 trên V11-B đã hủy, không có điểm. [V12-D](../../configs/reranker_lora_v12d.yaml) áp dụng cách cân này trên V11-C, giữ Qwen reranker gốc và LoRA rank 32. Sau khi cân còn 331.239 cặp, trong đó 816 câu LaSCo chỉ học KL. Giới hạn train là 425 phút. Nếu thiếu giờ, ưu tiên chạy đủ val trước phần báo cáo PinPoint.

## Chọn cặp trên validation

Dùng cùng 1.403 câu và 62.434 ảnh. Khi so reranker, giữ cố định danh sách 100 ảnh của WeMM gốc và điểm V10 đã lưu. Khi so embedder, giữ cố định reranker. Chỉ thay thành phần khi cận dưới 95% của mức tăng Overall lớn hơn 0.

| Cấu hình chấm 100 ảnh | Overall | So với đối chứng | Khoảng 95% của mức tăng |
| :--- | ---: | :--- | :--- |
| [WeMM gốc + V10](0027-wemm-v10.md) | 0,547658 | Mốc | — |
| [V2-D + V10](../experiments/2026-12-28-wemm-query-v2.md#v2-d) | 0,555002 | +0,007344 so với mốc | +0,003553 đến +0,011269 |
| [WeMM gốc + V12-D](../experiments/2026-12-28-reranker-lora-v12d.md) | 0,558447 | +0,010789 so với mốc | +0,004915 đến +0,016722 |
| [V2-D + V12-D](../experiments/2026-12-29-wemm-v2d-v12d.md) | **0,566479** | +0,008032 so với WeMM gốc + V12-D | +0,004145 đến +0,012151 |

Phép đo cuối ghép hai checkpoint đã khóa, không train thêm. Đây là điểm trên tập dùng để chọn checkpoint. PinPoint chỉ dùng để báo cáo sau khi khóa. Bước kiểm tra trước train V12-D đăng ký ID ảnh PinPoint để chặn giao tập, không đọc nhãn.

## Hệ quả

- Theo [cách tính khi suy luận](0027-wemm-v10.md#ngân-sách-suy-luận), V12-D thay V10 với cùng số tham số. Thêm 31.260.672 tham số của một adapter truy vấn vào 3.956.665.152 cho tổng **3.987.925.824**, còn 12.074.176 so với trần 4B.
- Khai báo [nguồn nhãn và câu viết lại](0031-one-train-set.md#nguồn-câu-viết-lại) của gói đã dùng và xác nhận phạm vi với TA trước khi nộp. [Lệnh dựng notebook](../../README.md) và nhật ký từng lượt ở bảng trên.
