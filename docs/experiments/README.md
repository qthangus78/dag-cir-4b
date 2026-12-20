# Thí nghiệm

Ghi mỗi lần chạy vào một file `YYYY-MM-DD-slug.md` theo [_template.md](_template.md). Khi gộp các log đã ghi theo cùng đợt, giữ một mục riêng cho mỗi lượt với cấu hình, lệnh, kết quả và nguồn artifact.

**Đọc lại sau đợt dọn 17/12.** Lệnh trong từng log mô tả phiên đã chạy. Một số pilot, script kiểm tra và bản sao cục bộ đã được dọn. Có thể tra các script được Git quản lý trước đợt dọn bằng `git show e1a758c:<đường-dẫn>`. Git không lưu các artifact riêng trên máy. Xem [cách dựng index BGE](../../README.md#optional-bge-experiment-on-small-gpus), [luồng S1 → 8B → 32B](../research/cir-labeling-kaggle.md) và [hướng dẫn xuất nhãn](../research/external-cir-import.md#bản-distillation-với-nhãn-qwen-32b) để chạy lại.

- **Nộp bài.** Dùng bản xuất có `model_mode.valid_for_submission: true` đã qua kiểm tra theo phase. Đối chiếu YAML đã nạp, phạm vi truy vấn và phương pháp trong báo cáo theo [ADR 0018](../decisions/0018-yaml-submission-trace.md).
- **Báo cáo:** Lượt chạy dùng model thật trên tập con có thể cung cấp số đo theo đúng split và cỡ mẫu dù bản xuất mang cờ `valid_for_submission: false`. Ghi lý do của cờ, phân biệt số đo với ước tính khi replay. Kết quả fallback chỉ dùng để minh họa hoặc kiểm tra kỹ thuật. Nhãn đề xuất offline giữ trạng thái sử dụng riêng theo Q5 và Q7. [Q5 và Q7](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)

Các bản YAML P0, P1, Top 50 và RRF nằm trong [configs/](../../configs/). Nhật ký giữ số liệu và lệnh theo phiên chạy. Mã thử nghiệm màu MERIT và hai script theo dõi S1, anchor đã được gỡ. Xem [cách kiểm tra ZIP S1](../research/cir-labeling-kaggle.md) và [bảng dữ liệu hiện tại](../research/external-cir-import.md) trước khi dùng lại kết quả.

Xem [hướng đối chứng dự kiến](../team-masterplan.md#5-chiến-lược-chinh-phục-điểm-tối-đa-100--20-bonus).

| Ngày | Thí nghiệm | Split | mAP@10 | R@10 | Ghi chú |
| :--- | :--- | :--- | ---: | ---: | :--- |
| 2026-12-20 | [LoRA V5, V6 và V7 trên CIR Visual500 val](2026-12-20-cir-visual500-val-lora-v5-v6-v7.md) | Visual500 val (1.060) | Chờ Kaggle | Chờ Kaggle | 268 câu CIRR có nhiều ảnh đúng. Ba checkpoint dùng cùng gallery và top 50. |
| 2026-12-20 | [So sánh LoRA V5, V6 và V7 trên CIRR val](2026-12-20-cirr-val-lora-v5-v6-v7.md) | CIRR val (4.181) | Chờ V6 | Chờ V6 | Chấm thêm 3.112 câu V6 với cùng Stage 1. |
| 2026-12-20 | [Qwen embedding gốc trên PinPoint](2026-12-20-pinpoint-qwen-embedding.md) | PinPoint, 7.635 truy vấn | 17,75% | 23,52% | Overall 0.211514. Chấm Stage 1 trên CPU Kaggle của Bảo. |
| 2026-12-19 | [PinPoint với Huy A9 và LoRA V7](2026-12-19-pinpoint-huy-a9-lora-v7.md) | PinPoint, 7.635 câu | 17,46% | 23,19% | Overall 0,206184. Dùng lại 5.180 xếp hạng từ Quick Save và chấm đủ 2.455 câu còn lại. |
| 2026-12-19 | [LoRA V7 và phiên khôi phục](2026-12-19-reranker-lora-v7.md) | CIRR val (4.181) và ba tập chẩn đoán | 0,704617 | 0,916766 | Adapter bước 936. Overall sau trộn 0,738139 trên CIRR val và 0,731719 trên 110 câu MERIT proxy. |
| 2026-12-19 | [PinPoint LoRA V7 theo hai phần](2026-12-19-pinpoint-lora-v7.md) | PinPoint, 7.635 câu | 20,05% | 25,54% | Overall 0,229964 sau khi gộp hai phần, bước 936. Chỉ dùng cho nghiên cứu. |
| 2026-12-19 | [PinPoint LoRA V6](2026-12-19-pinpoint-lora-v6.md) | PinPoint, 7.635 câu | 19,45% | 24,78% | Overall 0,225613 sau trộn, bước 2.814. Chỉ dùng cho nghiên cứu. |
| 2026-12-18 | [LoRA V6, phiên 6](2026-12-18-reranker-lora-v6.md) | CIRR val, 561 câu chọn checkpoint | 72,17% | 91,62% | Overall 0,753561. Đã chấm riêng 508/3.620 câu còn lại. |
| 2026-12-18 | [PinPoint LoRA v5, toàn tập](2026-12-18-pinpoint-lora-v5.md#kết-quả-frozen-v5-trên-toàn-bộ-pinpoint) | PinPoint, 7.635 truy vấn | 19,72% | 25,13% | Overall 0,227240 theo log Frozen v5. Chỉ dùng cho nghiên cứu. |
| 2026-12-18 | [PinPoint LoRA v5, tập con đã lưu](2026-12-18-pinpoint-lora-v5.md) | PinPoint, 3.472/7.635 truy vấn | 22,93% | 28,81% | Overall 0,265178 trên 3.472 ID đầu tiên. Báo cáo nghiên cứu riêng. |
| 2026-12-18 | [Chạy tiếp LoRA trên Kaggle v5](2026-12-17-reranker-lora-7h.md#chạy-tiếp-trên-kaggle-ngày-18122026) | CIRR val, 4.181 truy vấn | 71,67% | 92,16% | Hoàn tất 1.953 bước. Trộn điểm LoRA tăng 6,88 điểm phần trăm mAP@10 so với bản gốc. Có 561 truy vấn dùng để chọn checkpoint. |
| 2026-12-17 | [LoRA reranker, tối đa bảy giờ GPU](2026-12-17-reranker-lora-7h.md) | CIRR val, 561 truy vấn tune | 71,10% | 90,91% | V3 lỗi sau khi ghi log bước 1.050. Điểm trộn tại bước 651, tăng 7,22 điểm phần trăm mAP@10 so với bản gốc cùng tập. Checkpoint mới nhất ở bước 1.000. |
| 2026-12-15 | [Mở rộng gallery MERIT theo nhãn](2026-12-15-merit-multi.md) | MERIT train, 1.891 truy vấn | — | — | Thêm 1.156 truy vấn. Gallery MERIT tăng từ 2.408 lên 7.578 ảnh, giữ riêng 110 truy vấn đánh giá. |
| 2026-12-15 | [Các lượt kiểm tra màu MERIT v3 và v4](2026-12-15-merit-color-cpu-v3-all.md) | 845 truy vấn train và val | — | — | V3 xác nhận thêm 2/940 GT ở phần 02 đã xem trước. V4 xác nhận thêm 1 GT trên toàn mẫu và giữ cùng kết quả trên val. |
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

## Thí nghiệm lịch sử

- Kết quả cũ ghi `Composite_Score` dùng công thức khác với `Overall_Score` của Codabench. [Công thức hiện hành](../requirements.md#5-đánh-giá-evaluation)
- [Các pilot ABO, graph và judge CIRR](2026-12-06-cir-labeling-pilots.md) ghi nguồn artifact của shortlist và trích đoạn graph.
- Log trước khi gộp ở tháng 11 và đầu tháng 12 nằm trong [bản lưu cục bộ](../../outputs/artifact_archive/experiment-logs-originals.zip).

### Spike rewriter Qwen

Ngày 25/11, Qwen3.5-0.8B đạt P50 6,6–7,9 giây trên 20 truy vấn demo tổng hợp và thường chép placeholder hoặc ví dụ. Nhóm dừng thử nghiệm này.
