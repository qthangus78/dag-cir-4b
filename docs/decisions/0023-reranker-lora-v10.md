# 0023. LoRA V10: học thứ tự từ danh sách top 20 của Qwen 8B

- **Trạng thái:** Đã chạy. V10 đạt Overall 0,548428, hòa với CORE epoch 2 (0,548959), nên lúc đó chưa thay CORE. Được chọn làm cấu hình cuối trong [ADR 0024](0024-choose-lora-v10.md). [Nhật ký](../experiments/2026-12-24-reranker-lora-v10.md)
- **Ngày:** 2026-12-24
- **Yêu cầu liên quan:** CR-03, CR-01, DR-02, DR-04

## Bối cảnh

- Trên các câu train ngoài CIRR, thứ tự của Qwen 8B tốt hơn Stage 1. AP trên ảnh đích gốc tăng 0,246 ở 1.670 câu mà teacher tự tin và 0,198 ở 421 câu còn lại. Bộ lọc theo độ tự tin vì vậy đã bỏ phí tín hiệu tốt.
- Lượt listwise trên CORE chỉ có 6–8% loss từ teacher và hòa với điểm xuất phát trên Visual 1.212. Ở V9-C, teacher chỉ chiếm 0,9% loss. [Nhật ký listwise](../experiments/2026-12-23-v9c-core2b.md#thử-nghiệm-listwise)
- Distillation bằng KL cho reranker cỡ 1,5B và 3B tổng quát hóa ngoài miền tốt hơn học từ nhãn 1,4 điểm trong [Xu và cộng sự](https://arxiv.org/html/2507.08336v3). Bài báo không báo cáo kiểm định thống kê. BCE thuần kém nhất trong sáu loss ở [một so sánh khác](https://arxiv.org/html/2603.03010v1). Nhóm chưa tìm thấy bài báo nào áp dụng cách này cho CIR, nên đây vẫn là giả thuyết.

## Quyết định

- **Student:** `Qwen/Qwen3-VL-Reranker-2B` gốc, revision `4bd860ac4f15ad1897a214615cccc700f8f71818`, adapter mới rank 32. Không train tiếp từ CORE hay V9-C.
- **Loss:** KL trên danh sách teacher (T = 1) cộng 0,25 × BCE trên nhãn. BCE chỉ giữ mức `p_yes` ổn định cho bước fusion. Không dùng loss theo cặp.
- **Teacher:** Danh sách BGE-VL-MLLM-S1 top 20 đã được Qwen3-VL-Reranker-8B chấm ngoại tuyến theo [ADR 0015](0015-offline-labeling-approval.md). Không chấm thêm. Dùng cả danh sách kém tự tin và cả MERIT. Ảnh trùng nội dung trong một danh sách chỉ tính một lần.
- **Nhãn âm mâu thuẫn:** Bỏ khỏi BCE các nhãn âm mà teacher xếp trên mọi ảnh đích đã chấm. Nếu teacher chưa chấm ảnh đích nào, bỏ nhãn âm có logit trên 0.
- **Dữ liệu:** Một epoch gồm 5.930 truy vấn, 136.136 lượt chấm ảnh, 371 bước. CIRR đóng góp 2.400 câu (40%), phần còn lại dùng toàn bộ câu ngoài CIRR có teacher. Giữ riêng 100 câu để đo KL. Các nguồn đã được khai báo trong [báo cáo](../report/README.md).
- **Tối ưu:** AdamW, lr 1e-4, warmup 20 bước rồi cosine, 16 truy vấn mỗi bước, dropout 0. Mỗi danh sách nằm trọn trong một forward.
- **Dừng sớm:** Dừng ở giữa epoch nếu KL trên 100 câu giữ riêng chưa giảm 10%.
- **Chọn model:** Overall sau fusion trên cả 1.212 câu của Visual 1.212, cùng shortlist đã khóa với CORE epoch 2 (0,548959). Báo cáo riêng nhóm ngoài CIRR để tham khảo. Không dùng ảnh, truy vấn hay nhãn PinPoint để train, chọn checkpoint hay chỉnh tham số.

Mọi con số nằm trong [reranker_lora_v10.yaml](../../configs/reranker_lora_v10.yaml).

## Hệ quả

- Tổng tham số 3.536.942.080 + 34.865.152 = 3.571.807.232, bằng các adapter rank 32 trước. Teacher 8B chỉ dùng ngoại tuyến để tạo tín hiệu train và không nằm trong pipeline.
- Chỉ có một checkpoint để chấm, nên tốn khoảng một phần ba GPU đánh giá so với các lượt ba epoch. Bù lại, không thể chọn epoch sớm hơn nếu adapter học quá mức.
- V10 thay đổi model gốc, loss và tỉ lệ dữ liệu cùng lúc. Kết quả không tách được đóng góp của từng yếu tố.
- Sáu trong 110 câu MERIT của Visual 1.212 có cùng ảnh tham chiếu và ảnh đích với một câu train, chỉ khác lời. CORE cũng train trên các câu này nên phép so vẫn cân, nhưng điểm tuyệt đối có thể cao hơn thực tế tối đa khoảng 0,005.
- Chênh lệch nhỏ hơn khoảng 0,006 Overall nằm trong độ nhiễu của tập 1.212 câu và chưa đủ để kết luận V10 tốt hơn.
