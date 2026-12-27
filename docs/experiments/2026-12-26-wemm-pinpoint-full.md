# 2026-12-26 — WeMM thay Stage 1 trên đủ 7.635 câu PinPoint

- **Người chạy:** Thắng (tài khoản Kaggle `huytrnngl`).
- **Câu hỏi / giả thuyết:** Mức tăng của WeMM trên [mẫu 1.000 câu](2026-12-26-wemm-pinpoint-1000.md) có giữ được trên toàn tập không, khi giữ nguyên reranker V10, 100 ứng viên và cách trộn điểm?
- **Phạm vi:** Chạy để báo cáo, vì [ADR 0016](../decisions/0016-pinpoint-evaluation.md) cấm chọn phương pháp theo điểm PinPoint. Lúc chạy, nhóm định quyết định bằng tập val. Ngày 26/12, sau khi có điểm, Thắng bỏ điều kiện đó và chọn WeMM theo số công bố ([quyết định](../research/2026-12-25-wemm-embedding-trial.md)). Cấu hình giữ y như lượt 1.000 câu.
- **Commit:** `6c6b052` (bẩn). SHA-256 nguồn `a2811eb5429b4c1b28a536c38d6e2b5a6a0bf5ad5b1b075410b9732482caae0a`.
- **Model:** `tencent/WeMM-Embedding-2B`, revision `bbd6cd4bf52cfc6716f752a2df80b2706720bd95`, câu chỉ dẫn `mmeb`. Reranker Qwen3-VL-Reranker-2B + LoRA V10. Cả hai đã cắt từ vựng, tổng **3.956.665.152** tham số.
- **Config:** [wemm_trial.yaml](../../configs/wemm_trial.yaml) cho WeMM, [shared_qwen_lora_v10_d100.yaml](../../configs/shared_qwen_lora_v10_d100.yaml) cho phần trộn điểm.
- **Dữ liệu / split:** 7.635 câu PinPoint (6.629 câu một ảnh, 1.006 câu hai ảnh), gallery 109.598 ảnh. Trên Kaggle không đọc nhãn, điểm được chấm trên máy cá nhân.
- **Phần cứng:** hai notebook song song, mỗi notebook một RTX PRO 6000, chạy 120,1 và 120,7 phút.

## Lệnh đã chạy

Hai notebook dùng chế độ chia đôi tập truy vấn đã được bỏ khỏi builder sau lượt đo. Chúng dùng lại vector ảnh của lượt 1.000 câu và 329.701 điểm V10 của [lượt đủ 7.635 câu](2026-12-26-pinpoint-v10-d100.md), rồi chấm thêm 376.937 cặp mới. Bản đẩy lên đầu tiên dừng vì phép kiểm tra cosine quá chặt, bản thứ hai chạy đủ. Phần so sánh chạy bằng script dùng một lần, không có trong repo.

## Kết quả

| Cách xếp hạng | Overall | mAP@10 | Recall@10 | Recall@50 | NegRecall@10 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen, Stage 1 | 0,211691 | 0,177567 | 0,235553 | 0,412853 | 0,0894 |
| WeMM, Stage 1 | 0,223543 | 0,188950 | 0,245666 | 0,433378 | 0,0718 |
| Qwen, chỉ reranker | 0,246426 | 0,219430 | 0,274316 | 0,441282 | 0,0791 |
| WeMM, chỉ reranker | 0,252433 | 0,223524 | 0,279145 | 0,460115 | 0,0773 |
| Qwen + V10, sau trộn | 0,248496 | 0,221865 | 0,279961 | 0,446194 | 0,0832 |
| **WeMM + V10, sau trộn** | **0,258488** | 0,231770 | 0,287589 | 0,464060 | 0,0767 |

Chênh lệch WeMM trừ Qwen, bootstrap theo 1.058 nhóm ảnh tham chiếu:

| Độ đo | Qwen | WeMM | Chênh lệch | Khoảng tin cậy 95% |
| :--- | ---: | ---: | ---: | :--- |
| Overall Stage 1 | 0,2117 | 0,2235 | +0,0119 | [+0,0045; +0,0189] |
| Recall của 100 ứng viên | 0,4857 | 0,5117 | +0,0260 | [+0,0167; +0,0345] |
| Overall sau trộn | 0,2485 | 0,2585 | +0,0100 | [+0,0052; +0,0147] |
| Overall sau trộn, một ảnh tham chiếu | 0,2743 | 0,2850 | +0,0106 | [+0,0051; +0,0158] |
| Overall sau trộn, hai ảnh tham chiếu | 0,0782 | 0,0839 | +0,0057 | [+0,0004; +0,0124] |

## Nhận xét

- Mức tăng của mẫu 1.000 câu (+0,0090) giữ được trên toàn tập (+0,0100), khoảng tin cậy hẹp hơn và nằm hẳn trên 0.
- Theo từng câu, sau trộn WeMM tốt hơn ở 3.104 câu, kém hơn ở 2.537 câu. Hai danh sách 100 ứng viên trùng nhau trung bình 43,4 ảnh.
- Câu hai ảnh tham chiếu vẫn rất thấp (0,0839). Đổi embedder không giải quyết được nhóm này.
- mAP@10 0,2318 vẫn thấp hơn baseline tốt nhất trên slide 4 (0,290).
- Ngưỡng ảnh trùng khớp lại cho WeMM (0,9667 và 0,9681, không dùng nhãn) cho Overall 0,258480, coi như không đổi.
- Phép chấm lại các cặp đã có điểm lệch lớn nhất 0,018 ở phần 1 và 0,025 ở phần 2.
- `gallery_missing` ghi hai ảnh không có trong gallery trên Kaggle.
- **Chưa nộp được bằng cấu hình này:** WeMM chưa có trong `src/`, chưa có ADR, và TA chưa trả lời cách đếm tham số sau khi cắt từ vựng ([Q5](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)).

## Tính thêm α 0,9

Thắng yêu cầu ngày 26/12, sau khi đã có kết quả ở α 0,8. Chỉ tính một giá trị 0,9, đã được nêu từ trước theo [kết quả trên Visual](../decisions/0026-rerank-100-candidates.md#trọng-số-trộn-điểm-trên-visual), không quét giá trị khác. **Chỉ để xem, không dùng để chọn α.** Tính lại trên CPU từ điểm đã lưu, không chấm lại ảnh. Bản tính lại ở α 0,8 khớp cả hai điểm Overall trong bảng trên.

| | α 0,8 | α 0,9 | Chênh lệch | Khoảng tin cậy 95% |
| :--- | ---: | ---: | ---: | :--- |
| Qwen + V10 | 0,248496 | 0,249957 | +0,0015 | [−0,0001; +0,0029] |
| WeMM + V10 | 0,258488 | 0,258598 | +0,0001 | [−0,0015; +0,0015] |
| WeMM trừ Qwen | +0,0100 | +0,0086 | | [+0,0046; +0,0127] ở α 0,9 |

Khoảng tin cậy ở bảng này gom theo ảnh tham chiếu đầu tiên (1.158 nhóm), khác cách gom 1.058 nhóm ở trên. Script tính dùng một lần, không có trong repo.

## File kết quả

- [Phần 1](../../outputs/kaggle_runs/wemm_pinpoint_full/part1/run.json), [phần 2](../../outputs/kaggle_runs/wemm_pinpoint_full/part2/run.json), [so sánh](../../outputs/kaggle_runs/wemm_pinpoint_full/compare.json).
- SHA-256 của `wemm_lists.npz`: phần 1 `318f4d5bffcc8526d3799e6ae316e4efbd0fc0f88be318d1d2d844f7dbe2698f`, phần 2 `16cd5eb39a6574e42a95f4c32ffc37aed85472012776391221b3a34f006a75bd`.
- [ZIP định dạng Codabench](../../outputs/kaggle_runs/wemm_pinpoint_full/export/codabench_submission.zip), SHA-256 `374ecffdbfaaf63736f88406120dfbad899de66b32e3d30c45070fd6df6f9b18`. Thắng yêu cầu bỏ nhãn cấm nộp khỏi tên file ngày 26/12. `pipeline_diagnostics.json` cạnh đó vẫn ghi `valid_for_submission: false`.

## Bước tiếp theo

- Hỏi TA về cách đếm tham số (Q5).
- Viết ADR đổi bộ model và đưa WeMM vào `src/`.
