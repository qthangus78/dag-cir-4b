# LoRA V8 với OACIRR và i-CIR

[Dữ liệu và ngân sách](../decisions/0019-reranker-lora-v8.md) · [Nhật ký và cấu hình](../experiments/2026-12-21-reranker-lora-v8.md)

## Chia train sau lọc

Bản ghép `data/cirr_distill_visual500_oacirr_query_aware_train` có 31.205 query. Đối chiếu gói nền và gói OACIRR trên Kaggle với bản ghép trước khi sinh nhãn. Đã loại 260 ID, xử lý 132 ảnh trùng GT, 76 ảnh trùng Qwen, 25 xung đột MERIT trên 20 query, đối chiếu 41 alias và bỏ 1.004 âm CIRR. Còn 7.000 dương Qwen trên 1.850 query. OACIRR giữ 220 đích gốc, 8 dương đã rà và 1.980 âm.

Lặp 4.399 query gồm 1.419 CIRR nhiều đích, 1.737 MERIT, 380 FashionIQ, 470 M-FashionIQ, 104 LaSCo, 69 CIRCO và 220 OACIRR. Xáo 26.806 CIRR một đích bằng seed 42, lấy ba lát rời nhau mỗi lát 3.000. Tổng 13.399 query phân biệt và 22.197 lượt. Mỗi epoch có 6.903 query có âm, hệ số a = 7.399/6.903. Batch cuối 7 query. AdamW và cosine liên tục với 42 bước warmup.

| Epoch | Lượt cặp | So sánh | Bước cuối |
| --- | ---: | ---: | ---: |
| 1 | 43.329 | 53.712 | 463 |
| 2 | 43.301 | 53.684 | 926 |
| 3 | 43.332 | 53.715 | 1.389 |

## Đánh giá và thời gian

Notebook riêng tư chạy offline, BF16 và loss FP32. Khôi phục gần nhất ở `last`, trạng thái epoch tách riêng. Ngừng nhận bước mới trước phút 415, giới hạn cứng train 420 phút tính từ đầu phiên. Chỉ chấm các epoch đã lưu đủ. Dùng cùng shortlist 50 trên CIRR val 561, chọn theo Overall sau trộn 0,8 rồi mAP@10, Recall@10, epoch sớm hơn. Lưu `eval/selection.json` trước khi chấm 3.620 query còn lại. Ghép lại đúng 4.181 query với kết quả tune đã có. Held-out tách theo query, có thể chung nhóm ảnh với tune.

Tiếp theo chấm MERIT proxy, Visual500 mở rộng 1.212 query gồm 152 i-CIR, rồi Visual500 1.060 trên gallery cũ để so sánh. Tách nguồn, số tham chiếu, số đích, độ phủ Top-50 và số đích mới vào Top-10. Chỉ tính Ling_Sens khi có nhóm paraphrase phù hợp. Chi phí dựng index tách khỏi rerank và fusion tính bình quân theo batch 4. Dừng đánh giá ở phút 530, giới hạn tiến trình 535 phút và phiên Kaggle 540 phút. Tập chấm dở không được dùng chọn checkpoint. Thời gian đủ để chấm hết còn phụ thuộc tốc độ GPU.

## Đối chiếu V7

Trong 6.903 query V8 có âm mỗi vòng, 4.417 CIRR và 1.634 MERIT đã dùng hệ số 1. M-FashionIQ có 470 query với âm lấy từ top 4 chưa xác minh nên giữ 0,2. LaSCo và CIRCO có 93 và 69 query dùng âm tạm thời nên giữ 0,3. Xem [nguồn nhãn V7](2026-12-19-reranker-lora-v7.md). OACIRR có 220 query dùng 0,5. Trung bình hệ số trên query có âm là 0,9132. Nếu đặt tất cả bằng 1, tổng hệ số tăng khoảng 9,5% nhưng riêng M-FashionIQ tăng gấp năm. Đây là so sánh hệ số trước khi nhân loss, không đo độ lớn gradient.

Từ các histogram hiệu chuẩn và đường cong trong `download-v7-resume/quick-save-cirr-merit/cir_reranker/eval`, tính trung bình điểm yes trừ tỷ lệ nhãn dương, có trọng số theo số cặp mỗi bin. Chênh lệch CIRR +0,10679, MERIT −0,09207. Chỉ 7,03% và 6,00% cặp trong shortlist có nhãn, nên không suy rộng cho toàn bộ ứng viên.

Replay ranking fusion trên cùng ID từ `outputs/kaggle_v3_visual500/download-v1/cir_visual500` cho kết quả dưới đây. Dùng lịch V7 dựng lại với load_v7 để xác định giao, không coi phần giao là tập kiểm tra độc lập.

| Nhóm | Overall V5 | Overall V7 |
| --- | ---: | ---: |
| 1.060 | 0,528119 | 0,525032 |
| 260 trùng V7 | 0,498116 | 0,511555 |
| 800 ngoài train V7 | 0,537571 | 0,528923 |

Trên 491 query nhiều đích, V5 đạt mAP@10 0,445630 và Recall@10 0,617864. V7 lần lượt đạt 0,444878 và 0,626288. Dữ liệu này chưa xác định tác động nhân quả của riêng trọng số âm.
