# 0025. Dữ liệu train cho embedder Stage 1

- **Trạng thái:** Đề xuất, chờ điểm 8B và lượt train đầu tiên
- **Ngày:** 2026-12-24
- **Yêu cầu liên quan:** CR-01, CR-02, DR-02, DR-04, RR-08, [Q7](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)

## Bối cảnh

`Qwen3-VL-Embedding-2B` ở Stage 1 chưa được train trên dữ liệu của nhóm. Nhóm muốn thêm câu MERIT và FashionIQ, đồng thời chọn lại ảnh sai khó cho các câu đã có.

TA mới xác nhận dùng model lớn để **gán nhãn** ngoại tuyến ([ADR 0015](0015-offline-labeling-approval.md)). Việc dùng LLM để **viết lại câu** vẫn là câu hỏi mở Q7, còn CR-01 chỉ cho dùng model mở.

## Quyết định

1. **Viết lại câu bằng luật cố định, không dùng model.** [query_rewrite.py](../../src/data/query_rewrite.py) phân tích câu gốc rồi ghép lại các điều kiện vào khung câu có sẵn. Câu nào không phân tích được trọn vẹn thì loại. Claude Code viết phần code này và được khai báo trong báo cáo.
2. **Thêm 2.000 câu MERIT và 1.000 câu FashionIQ** từ split train phát hành, chọn theo thứ tự băm cố định:
   - MERIT: có một ảnh đích, từ 3 ảnh sai khó, chỉ gồm thuộc tính nhìn thấy được trong ảnh, chia theo loại sản phẩm.
   - FashionIQ: có từ hai nhóm chi tiết, chia đều `dress`, `shirt`, `toptee`. Loại cặp có hai chú thích mâu thuẫn.
   - Cả hai: loại ảnh trùng ID hoặc trùng pixel với Visual 1.212, hai holdout MERIT và ảnh FashionIQ val đang có trên máy.
3. **Dùng lại câu cũ đã có điểm 8B.** Loại LaSCo, CIRCO và OACIRR vì có nhãn do Codex đề xuất. Loại CIRR val, FashionIQ val và 156 câu dùng chung ảnh tham chiếu hoặc ảnh đích với Visual 1.212.
4. **Chọn ảnh theo điểm `Qwen3-VL-Reranker-8B`.** Các ngưỡng nằm trong [embed_train.yaml](../../configs/embed_train.yaml):

| Loại ảnh | Luật | Trọng số |
| :--- | :--- | ---: |
| Ảnh đích phát hành | Luôn là ảnh đúng. Câu mới bị loại nếu 8B chấm ảnh đích dưới 0,08 | 1,0 |
| Ảnh đúng do Qwen 32B thêm | Giữ khi 8B chấm từ 0,5 | 1,0 |
| Ảnh sai phát hành (CIRR, MERIT) | Bỏ khi 8B chấm từ 0,5 | 1,0, hoặc 0,5 nếu 8B chưa chấm |
| Ảnh sai tìm thêm (FashionIQ, M-FashionIQ) | Trong top 20, 8B chấm dưới 0,03 | 0,3 |
| Ảnh còn lại có thể đúng | Đưa vào `ignore_ids`, không dùng làm ảnh sai | |

Mỗi câu giữ tối đa 5 ảnh sai có điểm 8B cao nhất trong nhóm an toàn.

**Căn cứ của các con số.** Ngưỡng 0,03 đến từ khoảng 120 cặp FashionIQ do Claude Code xem và đề xuất, chưa có thành viên nào kiểm lại. Ngưỡng 0,08 xấp xỉ phân vị 5% điểm ảnh đích của các câu train cũ. Các trọng số và ngưỡng 0,5 là lựa chọn ban đầu, chưa có thí nghiệm so sánh. Không con số nào được dò bằng nhãn PinPoint.

## Hệ quả

- Chạy lại cho ra cùng bộ câu, và không LLM nào sinh văn bản cho 3.000 câu mới.
- Các câu cũ giữ nguyên văn bản đang có. Một phần trong đó được viết lại ở các đợt trước, xem [Viết lại MERIT](../research/merit-query-paraphrases.md).
- Kiểu câu ít đa dạng hơn so với khi dùng LLM. Một số câu FashionIQ bỏ bớt chi tiết mà luật không phân tích được.
- MERIT không chia đều được vì chỉ có 7 câu về bàn và 40 câu về điện thoại qua được các luật.
- Chọn checkpoint embedder bằng Visual 1.212.
