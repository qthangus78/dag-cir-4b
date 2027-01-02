# 0024. Chọn LoRA V10 chạy một lượt cho nhánh Shared Qwen

- **Trạng thái:** Mốc đối chứng cho Shared Qwen + V10 và WeMM + V10. Pipeline phát triển hiện dùng [WeMM V2-D + Reranker V12-D](0037-wemm-v2d-v12d.md).
- **Ngày:** 2026-12-24
- **Yêu cầu liên quan:** CR-03, DR-02, RR-05

## Bối cảnh

Điểm trên Visual 1.212, tập nhóm dùng để chọn model. Mọi cấu hình dùng chung danh sách ứng viên đã khóa. [Nhật ký V10](../experiments/2026-12-24-reranker-lora-v10.md)

| Cấu hình | Overall sau trộn | Tổng tham số | Số lượt rerank mỗi truy vấn |
| :--- | ---: | ---: | ---: |
| V10 + V9-C | 0,564861 | 3.606.672.384 | 2 |
| CORE epoch 2 | 0,548959 | 3.571.807.232 | 1 |
| **V10** | 0,548428 | 3.571.807.232 | 1 |
| V9-C epoch 2 | 0,547485 | 3.571.807.232 | 1 |

- Ba cấu hình chạy một lượt chênh nhau dưới 0,006, nằm trong độ nhiễu của tập này.
- Bản ghép cao hơn V10 0,0164, nhưng phải chấm mỗi cặp ảnh hai lần. Một lượt V10 với 50 ứng viên mất trung bình khoảng 1,5 giây mỗi truy vấn trên RTX PRO 6000.

## Quyết định

- Dùng một adapter V10 trên `Qwen/Qwen3-VL-Reranker-2B`, SHA-256 `6bec8e19383343c9a23123bcd14d9d51c497c9f251e45bce6002dfd0b5eddeea`. Stage 1 và công thức trộn giữ theo [shared_qwen_huy_phuc.yaml](../../configs/shared_qwen_huy_phuc.yaml).
- Không ghép V9-C. Nhóm đánh giá mức tăng không đáng với việc chạy reranker hai lượt.
- Chọn V10 thay CORE vì V10 cao hơn trên 512 câu ngoài CIRR của Visual 1.212 (0,6045 so với 0,5977). Nhiều câu CIRR trả lời được chỉ bằng phần chữ, không cần nhìn ảnh tham chiếu ([SEARLE, ICCV 2023](https://arxiv.org/abs/2303.15247)), nên nhóm ưu tiên các nguồn còn lại.
- **Lựa chọn này khác quy tắc đặt trước.** [ADR 0023](0023-reranker-lora-v10.md) lấy Overall cao nhất trên cả 1.212 câu, tức CORE, hơn V10 0,0005. Nhóm ngoài CIRR khi đó chỉ để tham khảo. Lý do trên được ghi sau khi đã có kết quả.
- Lúc quyết định, nhóm đã có điểm PinPoint trên mẫu 1.000 câu, trong đó V10 hơn CORE 0,0131. Điểm này chỉ dùng để báo cáo theo DR-02. [Notebook mẫu PinPoint](https://www.kaggle.com/code/thngtrnnhquc/cs419-pinpoint-v10-eval-1000/versions/1) · [Yêu cầu dữ liệu](../requirements.md#3-yêu-cầu-dữ-liệu-data-requirements)

### Số liệu của lý do chọn

Overall sau trộn trên Visual 1.212. Khoảng tin cậy 95% bằng bootstrap theo nhóm ảnh tham chiếu, 10.000 lần.

| Nhóm câu | Số câu | V10 | CORE | V10 trừ CORE | Khoảng tin cậy 95% |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Ngoài CIRR** | 512 | 0,6045 | 0,5977 | +0,0068 | [−0,0077; +0,0213] |
| CIRR | 700 | 0,5037 | 0,5093 | −0,0056 | [−0,0185; +0,0068] |
| i-CIR | 152 | 0,6891 | 0,7248 | −0,0356 | [−0,0671; −0,0059] |

- V10 cao hơn ở năm trong sáu nguồn ngoài CIRR. Tính chung, khoảng tin cậy vẫn chứa 0, nên chưa kết luận chắc V10 tốt hơn.
- **V10 kém CORE rõ ở i-CIR**, nguồn tìm đúng vật thể trong ảnh tham chiếu. Đây là điểm yếu cần nêu trong báo cáo.

## Hệ quả

- Tổng 3.571.807.232 tham số, còn 428.192.768 dưới trần 4B.
- V7, V8, V9-C và CORE không còn là ứng viên cho cấu hình cuối. Đã gỡ mã train của V7, V8, V9-C, CORE, YAML của V8, V9-C, CORE và trọng số V5, V6, V8, V9-C. Log, điểm và thứ hạng được giữ lại. [Nơi còn lưu mã](../experiments/README.md)
- Giữ adapter, YAML và file nộp của V7 làm phương án dự phòng cho tới khi có bản xuất đầy đủ của V10. Nếu phải nộp V7, đưa mã train từ notebook `run-v7-resume` trở lại repo để tái lập được.
- Train lại V10 vẫn cần đầu ra notebook Kaggle `cir-reranker-lora-core2b-ap10-resume`, nơi lưu shortlist Visual 1.212 đã khóa. Chấm mẫu PinPoint cần `cs419-pinpoint-v9c-sample-images`.
- **V10 chạy được bằng lệnh chính thức** với [shared_qwen_lora_v10.yaml](../../configs/shared_qwen_lora_v10.yaml). Pipeline kiểm tra SHA-256 của hai file adapter, đếm adapter vào tổng tham số và dừng nếu thiếu file. Điểm chấm lại khớp với notebook train trên ba truy vấn ([đối chiếu](../experiments/2026-12-24-reranker-lora-v10.md#đối-chiếu-đường-chạy-chính-thức)). YAML cũ vẫn là mặc định cho demo và các lượt đối chứng. [README](../../README.md#shared-qwen-with-lora-v10)
- **Chưa có lượt chạy đủ 7.635 câu với V10 tại thời điểm ghi ADR.** `kaggle/build_pinpoint_shared_qwen.py` đã sinh được notebook cho lượt này, nhưng chưa chạy trên Kaggle. [Lệnh dựng notebook](../../README.md#pinpoint-on-rtx-pro-6000)
- **Adapter công bố ngày 25/12/2026** ở [release `reranker-lora-v10`](https://github.com/qthangus78/dag-cir-4b/releases/tag/reranker-lora-v10). Hai file có đúng SHA-256 ghi trong YAML, để TA tải về và tái lập kết quả (RR-10).
- **Chưa chọn license cho adapter.** Bảng kiểm kê đang ghi Apache-2.0 theo model gốc, trong khi một phần dữ liệu train (CIRCO, OACIRR) chỉ cho phép dùng phi thương mại. Trang release tạm ghi adapter chỉ dùng cho nghiên cứu phi thương mại. Cần chốt license rồi ghi đúng vào YAML và trang release.
- **Chưa đo reranker gốc trên Visual 1.212**, nên chưa có số cho biết V10 hơn bản không train bao nhiêu trên tập này.
- Báo cáo còn trình bày V7. Cần cập nhật bằng số liệu V10.
