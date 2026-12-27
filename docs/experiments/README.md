# Thí nghiệm

Ghi mỗi lần chạy vào một file `YYYY-MM-DD-slug.md` theo [_template.md](_template.md). Khi gộp các log đã ghi theo cùng đợt, giữ một mục riêng cho mỗi lượt với cấu hình, lệnh, kết quả và nguồn artifact.

**Đọc lại sau đợt dọn 17/12.** Lệnh trong từng log mô tả phiên đã chạy. Một số pilot, script kiểm tra và bản sao cục bộ đã được dọn. Có thể tra các script được Git quản lý trước đợt dọn bằng `git show e1a758c:<đường-dẫn>`. Git không lưu các artifact riêng trên máy. Xem [cách dựng index BGE](../../README.md#optional-bge-experiment-on-small-gpus), [luồng S1 → 8B → 32B](../research/cir-labeling-kaggle.md) và [hướng dẫn xuất nhãn](../research/external-cir-import.md#bản-distillation-với-nhãn-qwen-32b) để chạy lại.

- **Nộp bài.** Dùng bản xuất có `model_mode.valid_for_submission: true` đã qua kiểm tra theo phase. Đối chiếu YAML đã nạp, phạm vi truy vấn và phương pháp trong báo cáo theo [ADR 0018](../decisions/0018-yaml-submission-trace.md).
- **Báo cáo:** Lượt chạy dùng model thật trên tập con có thể cung cấp số đo theo đúng split và cỡ mẫu dù bản xuất mang cờ `valid_for_submission: false`. Ghi lý do của cờ, phân biệt số đo với ước tính khi replay. Kết quả fallback chỉ dùng để minh họa hoặc kiểm tra kỹ thuật. Phạm vi sử dụng nhãn đề xuất ngoại tuyến được mô tả trong [ADR 0015](../decisions/0015-offline-labeling-approval.md).

Các bản YAML P0 và P1 nằm trong [configs/](../../configs/). Git lưu bốn cấu hình cũ `bge_qwen_full_top50.yaml`, `embed_lora_image.yaml`, `reranker_lora.yaml` và `reranker_lora_v7.yaml` tại commit `10e99aa`. Dùng `git show 10e99aa:configs/<tên>.yaml` để xem từng bản. [README](../../README.md) có lệnh khôi phục khi chạy lại đối chứng Top 50 hoặc LoRA ảnh.

Ba bản đã gỡ ngày 24/12 vẫn xem được trong Git. Với RRF và P1 fp16, dùng `git show 79ea9b6:configs/<tên>.yaml`. Với per-condition, dùng `git show 4fec7e9:configs/shared_qwen_per_condition.yaml` để khớp SHA-256 của lượt chạy. Nhật ký giữ số liệu và lệnh theo phiên chạy. Mã thử nghiệm màu MERIT và hai script theo dõi S1, anchor đã được gỡ. Xem [cách kiểm tra ZIP S1](../research/cir-labeling-kaggle.md) và [bảng dữ liệu hiện tại](../research/external-cir-import.md) trước khi dùng lại kết quả.

**Script đã gỡ ngày 24/12/2026.** Các log V7, V8, V9-C, CORE 2B, Huy A9 + V7 và so sánh hai ảnh ở hạng 10 và 11 còn ghi lệnh gọi script không còn trong `kaggle/`. Những script này chưa từng được commit. Mã train đã chạy của từng bản nằm trong notebook ở `artifacts/kaggle/cir-reranker-lora/run-v7/`, `run-v7-resume/`, `run-v8/`, `run-v9c/` và `run-core2b-ap10/`. Notebook CORE listwise chỉ có trên Kaggle. YAML của V8, V9-C và CORE AP@10 nằm trong chính các notebook đó. Trọng số V5, V6, V8, V9-C và hai head đối chiếu ảnh cũng đã gỡ, còn giữ điểm và thứ hạng. Mã chấm PinPoint V7 nằm trong `outputs/kaggle_pinpoint/cs419-pinpoint-lora-v7-part1/` và `part2/`. Hai lượt còn lại chỉ có bản trên Kaggle.

Xem [hướng đối chứng dự kiến](../team-masterplan.md#5-chiến-lược-chinh-phục-điểm-tối-đa-100--20-bonus).

| Ngày | Thí nghiệm | Split | mAP@10 | R@10 | Ghi chú |
| :--- | :--- | :--- | ---: | ---: | :--- |
| 2026-12-28 | [LoRA V11](2026-12-28-reranker-lora-v11.md) | Train 9.749 câu, val 1.403 câu | — | — | Đang chạy trên Kaggle, chưa có kết quả. |
| 2026-12-27 | [Reranker 2B có nhìn ảnh tham chiếu không](2026-12-27-reference-photo-probe.md) | Train giữ riêng, 120 câu, 6 ứng viên mỗi câu | — | — | V10 có dùng ảnh tham chiếu nhưng khó phân biệt vai trò hai ảnh. Đổi `[REF1]` sang cách gọi tự nhiên: MRR MERIT 0,711 và 0,729, 60 câu, khoảng tin cậy chứa 0. |
| 2026-12-27 | [Cache ảnh theo truy vấn MERIT](2026-12-27-merit-vision-cache.md) | MERIT train, 8 câu | — | — | Qwen 2B cục bộ, 128 cặp chậm hơn 10%, 200 cặp giảm 31% thời gian. Trùng top 1 ở 8/8 câu. Xem số đo 8B ở lượt Resume v2. |
| 2026-12-27 | [S1 top 50 Mixed và 8B](2026-12-27-s1-top50-mixed.md) | Train, 5.103 câu | — | — | Mixed v1 đủ 255.150 điểm. Sau khi thêm MERIT Resume v2, `artifacts/s1_top50/` đủ 8.529 câu và 426.450 điểm. |
| 2026-12-27 | [Chấm tiếp MERIT bằng 8B](2026-12-27-s1-merit-resume.md) | MERIT train, 1.321 câu còn lại | — | — | Resume v2 hoàn tất 61.800 cặp mới ở 2,64 cặp/giây. MERIT đủ 3.426 câu và 171.300 điểm. |
| 2026-12-26 | [S1 top 50 và 8B chấm bù](2026-12-26-s1-top50-train.md) | Train, 8.529 câu | — | — | MERIT v2 hoàn tất S1 cho 3.426 câu. Teacher dừng do hết giờ sau 2.105 câu, có 105.250 điểm. |
| 2026-12-26 | [S1 và 8B lọc LaSCo từ WeMM](2026-12-26-lasco-s1-rerank8b.md) | LaSCo train, 5.000 câu | — | — | 2.576 qua ngưỡng ảnh đúng, 1.703 đủ điểm top 50. Đã kiểm tra 96.834 cặp gồm cả bước lọc. |
| 2026-12-26 | [Tốc độ S1 và Reranker 8B](2026-12-26-s1-rerank8b-speed.md) | CIRR val, 450 query | — | — | Log một phần đến mốc 300. S1 nhanh hơn 1,38×, rerank 4.000 cặp đầu nhanh hơn 1,93×. |
| 2026-12-26 | [Vision Cache theo số ảnh tham chiếu](2026-12-26-wemm-v10-vision-cache.md) | PinPoint, 1.000 query | — | — | Log Thắng gửi xác nhận đủ 57.360 cặp. V10 tăng từ 28,28 lên 41,66 cặp/giây. Chưa đối chiếu thứ hạng. |
| 2026-12-26 | [WeMM thay Stage 1 trên đủ PinPoint](2026-12-26-wemm-pinpoint-full.md) | PinPoint, 7.635 query | 23,18% | 28,76% | Overall 0,258488, Qwen + V10 đạt 0,248496. Chạy để báo cáo. |
| 2026-12-26 | [WeMM thay Stage 1 trên 1.000 câu PinPoint](2026-12-26-wemm-pinpoint-1000.md) | PinPoint, 1.000 query | 23,93% | 29,56% | Overall 0,264458, Qwen + V10 cùng mẫu đạt 0,255437. Chạy để báo cáo. |
| 2026-12-26 | [LoRA V10 chấm 100 ứng viên trên PinPoint](2026-12-26-pinpoint-v10-d100.md) | PinPoint, 7.635 query | 22,19% | 28,00% | Overall 0,248496. Cùng lượt, 50 ứng viên đạt 0,242543. Chỉ để báo cáo, không dùng để chọn độ sâu. |
| 2026-12-25 | [Thử chất lượng MegaPairs trước khi train V11](2026-12-25-megapairs-pilot.md) | MegaPairs train, 500 câu × 20 ảnh | — | — | KL từ V10 tới Qwen 8B 0,1219, dưới ngưỡng 0,13. MRR V10 0,6641, bản gốc 0,6679, 8B 0,7026. Chỉ 4,4% câu có từ hai ảnh đúng. Không đạt điều kiện train V11. |
| 2026-12-24 | [LoRA V10 và bản ghép V10 + V9-C trên PinPoint](2026-12-24-pinpoint-v10-1000.md) | PinPoint, 1.000 query | 22,64% | 28,75% | Overall V10 sau trộn 0,248869, hơn V9-C 0,0126. Bản ghép V10 + V9-C 0,247182, không hơn V10. |
| 2026-12-24 | [LoRA V10 học thứ tự từ Qwen 8B](2026-12-24-reranker-lora-v10.md) | Visual 1.212 | 51,30% | 70,22% | Overall 0,548428, hòa với CORE epoch 2. Tính lại trên CPU, trung bình điểm V10 và V9-C đạt 0,564861 với 3.606.672.384 tham số. |
| 2026-12-24 | [CORE 2B train tiếp với loss listwise](2026-12-24-core2b-listwise.md) | Visual 1.212 | 51,38% | 69,53% | Overall epoch 2 là 0,548533, hòa với CORE epoch 2 (0,548959). MERIT giảm 0,028. Giữ CORE epoch 2. |
| 2026-12-24 | [Vì sao LoRA không tăng điểm PinPoint](2026-12-24-pinpoint-gap-diagnosis.md) | PinPoint 7.635, CIRR val, Visual 1.212 | — | — | Phân rã ranking đã khóa. Zero-shot 0,2360 cao hơn V5–V7. Stage 1 bỏ sót 60,5% ảnh đúng. KD chiếm 0,9% loss. |
| 2026-12-23 | [CORE 2B AP10 trên PinPoint](2026-12-23-pinpoint-core2b-ap10-1000.md) | PinPoint, 1.000 query | — | — | Kaggle nhận phiên 1, dùng mẫu và shortlist V9-C. |
| 2026-12-23 | [LoRA CORE 2B với AP@10](2026-12-23-core2b-ap10.md) | Visual 1.212 | 51,51% | 70,13% | Resume đủ 1.461 bước. Overall 0,548959. Đối chiếu 1.070 câu có positive trong top 50 với V9-C. |
| 2026-12-22 | [LoRA V9-C trên PinPoint](2026-12-22-pinpoint-v9c-1000.md) | PinPoint, 1.000 query | 20,49% | 26,70% | Overall V9-C sau trộn 0,236241. Đã đối chiếu 1.000 ranking. |
| 2026-12-22 | [LoRA V9-C](2026-12-22-reranker-lora-v9c.md) | Visual 1.212 | — | — | 26.453 lượt cặp KD, Kaggle đã nhận phiên 1. |
| 2026-12-22 | LoRA V9-B ([kế hoạch](../research/2026-12-22-v9b-training-plan.md)) | Visual 1.212 | — | — | Kaggle của Thắng đã nhận phiên 1. |
| 2026-12-21 | [Tiếp tục chấm teacher V8 trên Kaggle](2026-12-21-v8-teacher-resume.md) | Roster train V8, 9.601 query còn lại | — | — | Kaggle nhận phiên 2 của cả hai notebook ngày 22/12 sau khi chỉnh ảnh Docker. Tái sử dụng vector gallery và 1.960 top 20. |
| 2026-12-21 | [Đối chiếu điểm Qwen V8 và fusion](2026-12-21-v8-score-fusion-replay.md) | Visual 1.212 | 51,21% | 70,23% | i-CIR có 521 lượt âm top 10 đã xuất hiện từ điểm Qwen và 120 lượt xuất hiện thêm sau fusion. |
| 2026-12-21 | [LoRA V8 với OACIRR](2026-12-21-reranker-lora-v8.md) | Visual 1.212, gồm 152 truy vấn i-CIR | 51,21% | 70,23% | Overall 0,545551. Epoch 3 được chọn trên CIRR val 561. CIRR held đạt Overall 0,747779. |
| 2026-12-20 | [So sánh LoRA V5, V6 và V7 trên CIRR val](2026-12-20-cirr-val-lora-v5-v6-v7.md) | CIRR val (4.181) | Chờ V6 | Chờ V6 | Chấm thêm 3.112 câu V6 với cùng Stage 1. |
| 2026-12-20 | [Qwen embedding gốc trên PinPoint](2026-12-20-pinpoint-qwen-embedding.md) | PinPoint, 7.635 truy vấn | 17,75% | 23,52% | Overall 0.211514. Chấm Stage 1 trên CPU Kaggle của Bảo. |
| 2026-12-19 | [PinPoint với Huy A9 và LoRA V7](2026-12-19-pinpoint-huy-a9-lora-v7.md) | PinPoint, 7.635 câu | 17,46% | 23,19% | Overall 0,206184. Dùng lại 5.180 xếp hạng từ Quick Save và chấm đủ 2.455 câu còn lại. |
| 2026-12-19 | [LoRA V7 và phiên khôi phục](2026-12-19-reranker-lora-v7.md) | CIRR val (4.181) và ba tập chẩn đoán | 0,704617 | 0,916766 | Adapter bước 936. Overall sau trộn 0,738139 trên CIRR val và 0,731719 trên 110 câu MERIT proxy. |
| 2026-12-19 | [PinPoint LoRA V7 theo hai phần](2026-12-19-pinpoint-lora-v7.md) | PinPoint, 7.635 câu | 20,05% | 25,54% | Overall 0,229964 sau khi gộp hai phần, bước 936. Chỉ dùng cho nghiên cứu. |
| 2026-12-15 | [Mở rộng gallery MERIT theo nhãn](2026-12-15-merit-multi.md) | MERIT train, 1.891 truy vấn | — | — | Thêm 1.156 truy vấn. Gallery MERIT tăng từ 2.408 lên 7.578 ảnh, giữ riêng 110 truy vấn đánh giá. |
| 2026-12-15 | [Chạy lại PinPoint holistic ở HEAD](2026-12-15-pinpoint-holistic-head.md) | PinPoint, 7.635 query | 20,93% | 26,72% | Lần chấm duy nhất trước hạn, Overall 0,2360. Commit sạch `f996af0`, `complete=true`, top 50 trùng hoàn toàn với v1, P95 1,98 s. |
| 2026-12-15 | [So sánh verifier holistic và per-condition](2026-12-15-cirr-condition-compare.md) | CIRR val, 4.181 query | 64,77% | 89,50% | Số liệu của holistic/fused. Per-condition `geomean+h+s0.5/fused` đạt 64,49%, ΔAP@10 −0,27 [−0,47; −0,08], nên giữ holistic (ADR 0012). |
| 2026-12-15 | [Inference PinPoint với verifier per-condition](2026-12-15-pinpoint-per-condition-full.md) | PinPoint, 7.635 query | — | — | Ablation, chấm sau 23/12. `complete=true`, 1.094 query đi đường per-condition, Stage 2 P95 3,55 s. |
| 2026-12-14 | [Inference PinPoint đủ 7.635 query](2026-12-14-pinpoint-shared-qwen-full.md) | PinPoint, 7.635 query | — | — | Lượt kiểm tra 20 câu dựng index cho lượt chạy đủ. Lượt đủ đi đường holistic với Stage 2 trung bình 1,40 s/query, P95 1,98 s. |
| 2026-12-14 | [Checklist Retry v2 trên shortlist ngoài](2026-12-14-external-retry-32b.md) | FashionIQ, M-FashionIQ, MERIT | — | — | Đã xác minh cả 7 ZIP v2. GT dương tăng từ 356 lên 614/2.090 so với v1. Riêng lượt 896 px tăng ròng 5 GT dương và 1 dương giả trên âm khó. |
| 2026-12-14 | [Source-ID 32B trên shortlist ngoài](2026-12-14-external-source-32b.md) | 1.735 train và 260 val hoặc holdout | — | — | 7/7 ZIP đã kiểm tra. Xác nhận 356/2.090 GT, đề xuất thêm 1.072 dương và 151 âm khó. Chỉ nghiên cứu ngoại tuyến. |
| 2026-12-14 | [Shared Qwen Stage 1 trên gallery train + val](2026-12-14-cirr-merged-gallery.md) | CIRR val, 4.181 query | 41,00% | 64,43% | Overall giảm từ 65,33% xuống 45,56% khi tăng từ 2.297 lên 19.236 ảnh. Có 53 truy vấn có đích trùng pixel với train. |
| 2026-12-14 | [Gallery ngoài Qwen 2B, shortlist S1 + 8B và Qwen 32B](2026-12-14-external-cir.md) | 1.735 query train và 260 query đánh giá ngoài | — | — | 7/7 phiên Direct few-shot, đủ 16.887 cặp. Giữ dương 520/2.090 đích phát hành. Chưa dùng nhãn để train. |
| 2026-12-13 | [Chuẩn bị FashionIQ và MERIT](2026-12-13-external-cir-import.md) | 1.735 truy vấn train và 260 truy vấn đánh giá | — | — | 4.000 ảnh gallery FashionIQ, 1.901 ảnh MERIT gốc và 507 ảnh MERIT giày cho train. |
| 2026-12-13 | [Chọn và chấm 300 query khó trên CIRR val](2026-12-13-cirr-val-hard-300.md) | CIRR val, 300 query | 11,11% | 35,00% | Rerank 8B tăng R@8 từ 20,00% lên 28,67%. Qwen 32B đề xuất 502 ảnh dương. Gói thứ hạng và nhãn gộp 750 query. |
| 2026-12-12 | [Checklist Qwen 32B rà ứng viên CIRR val](2026-12-12-cirr-val-checklist-retry-450.md) | CIRR val, 450 query | — | — | Sáu notebook hoàn tất. Có 637 đề xuất dương bổ sung. Trung vị nạp Qwen 32B là 545,59 giây. |
| 2026-12-12 | [Lọc ứng viên với S1 và Qwen 8B trên CIRR val](2026-12-12-cirr-val-s1-rerank8b-450.md) | CIRR val, 450 query | 70,01% | 90,22% | Điểm rerank 8B. Shortlist 6+2 đạt Recall@8 88,89%. Có 3.194 ứng viên bổ sung để rà. |
| 2026-12-12 | [Benchmark CIRR với Qwen dùng chung](2026-12-12-cirr-shared-qwen-full-benchmark.md) | CIRR train và val, 4.181 query val | 64,79% | 89,40% | Kết quả sau trộn điểm. Đã tái tính từ ranking và đối chiếu index của Huy. |
| 2026-12-12 | [Direct few-shot và checklist retry trên 1.080 query](2026-12-12-cirr-few-shot-checklist-retry-1080.md) | CIRR train, 1.080 query | — | — | Sáu lô v1 hoàn tất, đủ 9.085 cặp. Retry chuyển dương 191/549 ảnh đích, chốt dương 722/1.080 ảnh đích. |
| 2026-12-12 | [Chấm lại ảnh đích CIRR bằng Qwen 32B](2026-12-12-cirr-anchor-rejudge.md) | CIRR train, 444 query chấm lại | — | — | Checklist xác minh 174/444 ảnh đích, Direct-first xác minh thêm 86 trong 270 ca còn lại. ZIP mining 33.600 cặp làm đầu vào cho đợt 1.080 query. |
| 2026-12-12 | [So trực tiếp Qwen8B và Qwen32B trên shortlist CIRR](2026-12-12-cirr-reranker-vs-judge.md) | CIRR train, 1.189 query | — | — | R@1 lần lượt 44,15%, 22,49% và 42,05% khi kết hợp. Đối chiếu thêm hard negatives nội nhóm. |
| 2026-12-11 | [Đối chiếu hạng 1 Qwen8B với nhãn Qwen32B](2026-12-11-cirr-reranker-judge-agreement.md) | CIRR train, 600 query | — | — | 272/595 ảnh hạng 1 có phán quyết được chấm dương. Rà query 30541 cho thấy hai ảnh trùng pixel nhận nhãn cuối khác nhau. |
| 2026-12-11 | [Ba ví dụ A/B/U trong direct](2026-12-11-cirr-direct-few-shot.md) | CIRR train, 928 cặp | — | — | Đủ 928 nhãn. 45/97 ảnh đích bị chấm âm trước quy tắc giữ nhãn. |
| 2026-12-11 | [Chấm tiếp 600 query CIRR Top 8](2026-12-11-cirr-top8-wave2.md) | CIRR train, 4.800 cặp | — | — | Ba lô hoàn tất. Có 3.840 nhãn Kim, phân tích nhãn âm theo ảnh đích và đối chiếu độ phủ toàn bộ cohort. |
| 2026-12-11 | [Tiếp tục Top 8 với prompt direct yêu cầu căn cứ](2026-12-11-cirr-direct-evidence-prompt.md) | CIRR train, Phúc 03, 960 cặp | — | — | 960/960 có nhãn, 44/99 ảnh đích bị chấm âm trước quy tắc giữ nhãn. |
| 2026-12-11 | [Chấm Top 8 bằng ID nguồn và một lượt trực tiếp](2026-12-11-cirr-candidate-judge-sources-top8-direct.md) | CIRR train, đã chạy 360/1.200 query | — | — | 1.187/2.880 cặp qua bộ kiểm lượt đầu. Có 2.870 nhãn cụ thể trong checkpoint. Lượt chấm lại ở trần 900 token đổi 1/245 phán quyết. |
| 2026-12-10 | [Rerank Qwen8B trên pool S1 v4](2026-12-10-cirr-s1-qwen8b-rerank.md) | CIRR train, 1.200 query đã khóa | — | 0,8475 | Recall@1 đạt 44,08% cho cả hai cách chọn. Recall@8 đạt 83,17% theo điểm Qwen và 82,25% cho shortlist 6+2. |
| 2026-12-10 | [Mining S1 v4](2026-12-10-cirr-s1-1200-mining.md) | CIRR train, 1.200 query đã khóa | — | 0,7825 | Recall@8 đạt 75,00% (900/1.200), Recall@25 đạt 88,50% (1.062/1.200). |
| 2026-11-25 và 12-03 | [Kiểm chứng P1 và đối chứng rerank đủ top-50](2026-11-25-p1-heldout-shard7.md) | CIRR val, shard 7/14 (299) | 0,6459 | 0,8696 | P1 chấm 21,56 ứng viên. mAP@10 của P0 lịch sử là 0,6543. Đối chứng cùng fusion và đủ top-50 đạt 0,6559. Log có pilot 16 câu và kiểm tra tích hợp RRF. |
| 2026-11-25 | [P0 baseline tầng 1, BGE-VL gốc](2026-11-25-p0-stage1-baseline-cirr-val.md) | CIRR val | 0.5500 | 0.8225 | R@1 0.4195, R@50 0.9515; 117 ms/truy vấn |
| 2026-11-25 | [P0 reranker Qwen3-VL-Reranker-2B + quét fusion/gate](2026-11-25-p0-rerank-cirr-val-subset.md) | CIRR val, tập con shard 0/14 (299) | 0.6813 | 0.8796 | R@1 0.5719 (tầng 1 cùng tập 0.4482); 15,5 s/truy vấn. Gate mặc định chỉ cắt 8,7%. α 0,8 + margin 0,015 + min_k 15: mAP@10 0.6936 với 20,7 ứng viên (in-sample) |

## Hướng đã dừng, log đã gỡ ngày 24/12/2026

Mỗi dòng giữ lại kết quả chính để dùng trong phần phân tích thất bại của báo cáo. Hai log ngày 15/12 và 20/12 còn trong Git, xem bằng `git show 79ea9b6:docs/experiments/<tên>.md`. Các log còn lại chưa từng được commit.

Head epoch 2 trên CORE được chọn trên Visual 1.212 trước khi chấm PinPoint. Hai dòng PinPoint chỉ báo cáo cấu hình đã khóa đó, không dùng để chọn phương pháp ([ADR 0016](../decisions/0016-pinpoint-evaluation.md)).

| Ngày | Thí nghiệm | Tập đo | Kết quả | Nguồn |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-23 | Head đối chiếu ảnh trên CORE 2B (49.858.306 tham số) | Visual 1.212 | Overall 0,550169 với head epoch 2, 0,548991 không head. Chênh +0,0012, khoảng tin cậy 95% [+0,00003; +0,0027], bootstrap 10.000 lần theo 998 nhóm ảnh tham chiếu. Epoch được chọn trên chính tập này nên mức tăng có thể lạc quan. | [Kaggle](https://www.kaggle.com/code/thngtrnnhquc/cir-core-2b-comparison-head/versions/1) · [output](../../artifacts/kaggle/cir-reranker-lora/core2b-comparison-v1/cir_core2b_head/summary.json) |
| 2026-12-23 | Head trên CORE 2B, Embed 60 rồi chấm 50 | PinPoint, 1.000 query | Overall sau trộn 0,234540 với head, 0,234449 không head. Khoảng tin cậy 95% của chênh lệch [−0,0002; +0,0006]. | [Kaggle](https://www.kaggle.com/code/thngtrnnhquc/cs419-pinpoint-core2b-head-60-50/versions/1) · [output](../../artifacts/kaggle/cir-reranker-lora/core2b-head-pinpoint-1000/results-v1) |
| 2026-12-23 | Head trên CORE 2B, chấm đủ top 60 | PinPoint, 1.000 query | Overall sau trộn 0,236509 với head, 0,236147 không head. | [Kaggle](https://www.kaggle.com/code/thngtrnnhquc/cs419-pinpoint-core2b-head-60-50-delta/versions/1) · [output](../../artifacts/kaggle/cir-reranker-lora/core2b-head-pinpoint-1000/delta-results-v1) |
| 2026-12-23 | Chạy thử Qwen Embed ghép CORE 2B | 2 truy vấn | Chỉ xác nhận luồng chạy, tổng 3.536.942.080 tham số. | [output](../../outputs/core2b_smoke/result.json) |
| 2026-12-21 | Head đối chiếu ảnh trên V8 | Visual 1.212 | Overall 0,545961 với head epoch 2, 0,546671 không head. Chênh −0,0007, khoảng tin cậy 95% [−0,0020; +0,0001]. AP@10 tăng ở 29 câu, giảm ở 34 câu. | [Kaggle](https://www.kaggle.com/code/bonguynvnl/cir-v8-comparison/versions/2/log) · [output](../../artifacts/kaggle/cir-reranker-lora/download-comparison) |
| 2026-12-21 | So sánh hai ảnh ở hạng 10 và 11 bằng V8 | Visual 1.212 | 0/1.212 câu đổi hạng. Cả 605 cặp đều chọn vị trí A khi đảo thứ tự, cho thấy thiên lệch vị trí. | [Kaggle](https://www.kaggle.com/code/bonguynvnl/cir-v8-boundary/versions/1) |
| 2026-12-20 | LoRA V5, V6 và V7 trên Visual500 val | 1.060 truy vấn | Chưa thu điểm từ Kaggle. | Git: `2026-12-20-cir-visual500-val-lora-v5-v6-v7` |
| 2026-12-15 | Quy tắc màu MERIT v3 và v4 trên CPU | 845 truy vấn, 940 GT | V3 xác nhận thêm 2 GT đã xem trước, 0 GT trên sáu phần mới. V4 thêm 1 GT so với V3. | Git: `2026-12-15-merit-color-cpu-v3-all` |

## Thí nghiệm lịch sử

- Kết quả cũ ghi `Composite_Score` dùng công thức khác với `Overall_Score` của Codabench. [Công thức hiện hành](../requirements.md#5-đánh-giá-evaluation)
- [Các pilot ABO, graph và judge CIRR](2026-12-06-cir-labeling-pilots.md) ghi nguồn artifact của shortlist và trích đoạn graph.
- Log trước khi gộp ở tháng 11 và đầu tháng 12 nằm trong [bản lưu cục bộ](../../outputs/artifact_archive/experiment-logs-originals.zip).

### Spike rewriter Qwen

Ngày 25/11, Qwen3.5-0.8B đạt P50 6,6–7,9 giây trên 20 truy vấn demo tổng hợp và thường chép placeholder hoặc ví dụ. Nhóm dừng thử nghiệm này.
