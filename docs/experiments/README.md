# Thí nghiệm

Ghi mỗi lần chạy vào một file `YYYY-MM-DD-slug.md` theo [_template.md](_template.md). Khi gộp các log đã ghi theo cùng đợt, giữ một mục riêng cho mỗi lượt với cấu hình, lệnh, kết quả và nguồn artifact.

- **Nộp bài:** Chỉ dùng bản xuất có `model_mode.valid_for_submission: true` và đã qua kiểm tra theo phase. Xác minh commit sạch, phạm vi đủ truy vấn và phương pháp khớp với báo cáo. [Yêu cầu nộp bài](../requirements.md#6-nộp-bài-trên-codabench-submission-requirements)
- **Báo cáo:** Lượt chạy dùng model thật trên tập con có thể cung cấp số đo theo đúng split và cỡ mẫu dù bản xuất mang cờ `valid_for_submission: false`. Ghi lý do của cờ, phân biệt số đo với ước tính khi replay. Kết quả fallback chỉ dùng để minh họa hoặc kiểm tra kỹ thuật. Nhãn đề xuất offline giữ trạng thái sử dụng riêng theo Q5 và Q7. [Q5 và Q7](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)

Các bản YAML P0, P1, Top 50 và RRF nằm trong [configs/](../../configs/). Nhật ký giữ số liệu và lệnh theo phiên chạy. Mã thử nghiệm màu MERIT và hai script theo dõi S1, anchor đã được gỡ. Xem [cách kiểm tra ZIP S1](../research/cir-labeling-kaggle.md) và [bảng dữ liệu hiện tại](../research/external-cir-import.md) trước khi dùng lại kết quả.

Xem [hướng đối chứng dự kiến](../team-masterplan.md#5-chiến-lược-chinh-phục-điểm-tối-đa-100--20-bonus).

| Ngày | Thí nghiệm | Split | mAP@10 | R@10 | Ghi chú |
| :--- | :--- | :--- | ---: | ---: | :--- |
| 2026-12-20 | [Qwen gốc và BCE 20%](2026-12-20-merit-qwen-compare.md) | MERIT holdout, 78 câu | 65,36% | 83,03% | Qwen gốc hơn BCE 12,12 điểm mAP@10. BCE giảm NegRecall@10. |
| 2026-12-20 | [BCE 0/10/20% CIRR trên MERIT](2026-12-20-merit-holdout-bce.md) | MERIT holdout, 78 câu | 53,24% | 79,44% | BCE 20% dẫn đầu. Loại hai câu trùng pixel với train. |
| 2026-12-20 | [So sánh bốn tỷ lệ CIRR](2026-12-20-bce-cirr-val.md) | CIRR val, 4.181 câu | 69,46% | 91,37% | Mốc 0% dẫn Overall. Chưa thấy khác biệt mAP@10 rõ ràng. |
| 2026-12-19 | [BCE trộn CIRR train với MERIT](2026-12-19-bce-cirr-mix.md) | MERIT dev, 174 câu | — | — | Cố định 588 bước cập nhật, bốn tỷ lệ 0/5/10/20%. |
| 2026-12-19 | [Qwen gốc và 3 adapter MERIT](2026-12-19-cirr-merit-compare.md) | CIRR val, 4.181 câu | 69,44% | 91,41% | Hybrid E2. BCE E3 đạt Overall cao nhất. |
| 2026-12-19 | [BCE, Hybrid và Pairwise qua 3 epoch](2026-12-19-merit-three-losses.md) | MERIT dev, 174 câu | — | — | Pairwise epoch 3 đạt 75,22% đúng cặp. |
| 2026-12-19 | [LoRA xếp cặp trên RTX PRO 6000](2026-12-19-merit-pairwise-lora.md) | MERIT dev nội bộ, 174 câu | — | — | Tỷ lệ xếp đúng cặp 72,74% → 72,73%. |
| 2026-12-18 | [Kiểm tra GPU Kaggle cho LoRA](2026-12-18-merit-kaggle-gpu.md) | MERIT | — | — | Kiểm tra cấp RTX PRO 6000 trước khi train. |
| 2026-12-18 | [Kiểm tra dữ liệu LoRA](2026-12-18-merit-lora-preflight.md) | MERIT 1.564 train, 174 dev | — | — | Đã kiểm SHA-256 và bộ chia. Chưa train 2B. |
| 2026-12-15 | [Mở rộng gallery MERIT theo nhãn](2026-12-15-merit-multi.md) | MERIT train, 1.891 truy vấn | — | — | Thêm 1.156 truy vấn. Gallery MERIT tăng từ 2.408 lên 7.578 ảnh, giữ riêng 110 truy vấn đánh giá. |
| 2026-12-15 | [MERIT v4, màu CIELAB và bằng chứng v2](2026-12-15-merit-color-cpu-v4.md) | 940 GT và 450 âm khó | — | — | Bản đồng thuận thăm dò đạt 137 GT dương, tăng ròng 1 so với v3. Giữ 27 dương giả, thêm 1 âm khó chưa rõ. Val không tăng GT dương. |
| 2026-12-15 | [Kiểm tra màu MERIT v3 trên cả bảy phần](2026-12-15-merit-color-cpu-v3-all.md) | 845 truy vấn train và val | — | — | GT dương tăng từ 134 lên 136/940. Cả hai thuộc phần 02. Giữ nguyên 27/450 âm khó bị chấm dương. |
| 2026-12-15 | [Chạy lại PinPoint holistic ở HEAD](2026-12-15-pinpoint-holistic-head.md) | PinPoint, 7.635 query | 20,93% | 26,72% | Lần chấm duy nhất trước hạn, Overall 0,2360. Commit sạch `f996af0`, `complete=true`, top 50 trùng hoàn toàn với v1, P95 1,98 s. |
| 2026-12-15 | [So sánh verifier holistic và per-condition](2026-12-15-cirr-condition-compare.md) | CIRR val, 4.181 query | 64,77% | 89,50% | Số liệu của holistic/fused. Per-condition `geomean+h+s0.5/fused` đạt 64,49%, ΔAP@10 −0,27 [−0,47; −0,08], nên giữ holistic (ADR 0012). |
| 2026-12-15 | [Inference PinPoint với verifier per-condition](2026-12-15-pinpoint-per-condition-full.md) | PinPoint, 7.635 query | — | — | Ablation, chấm sau 23/12. `complete=true`, 1.094 query đi đường per-condition, Stage 2 P95 3,55 s. |
| 2026-12-14 | [Inference PinPoint đủ 7.635 query](2026-12-14-pinpoint-shared-qwen-full.md) | PinPoint, 7.635 query | — | — | Chưa chấm nhãn. Kết quả `complete=true`, commit sạch, verifier và trộn điểm trung bình 1,40 s/query, P95 1,98 s. Mọi query đi đường holistic. |
| 2026-12-14 | [Smoke PinPoint với Qwen dùng chung](2026-12-14-pinpoint-shared-qwen-smoke.md) | PinPoint, 20 query, gallery 109.598 ảnh | — | — | Không chấm nhãn. Index 1.090 s, Stage 2 1,3 s/query, audit 3,537B PASS. |
| 2026-12-14 | [Rà soát màu MERIT trên CPU v3](2026-12-14-merit-color-cpu-v3.md) | Phần 02, train và val | — | — | GT chấm dương tăng từ 14 lên 16/123. Giữ nguyên 5/57 âm khó bị chấm dương. Hai ví dụ đã được xem khi thiết kế quy tắc. |
| 2026-12-14 | [Checklist Retry v2 trên shortlist ngoài](2026-12-14-external-retry-32b.md) | FashionIQ, M-FashionIQ, MERIT | — | — | Đã xác minh cả 7 ZIP v2. GT dương tăng từ 356 lên 614/2.090 so với v1. Riêng lượt 896 px tăng ròng 5 GT dương và 1 dương giả trên âm khó. |
| 2026-12-14 | [Source-ID 32B trên shortlist ngoài](2026-12-14-external-source-32b.md) | 1.735 train và 260 val hoặc holdout | — | — | 7/7 ZIP đã kiểm tra. Xác nhận 356/2.090 GT, đề xuất thêm 1.072 dương và 151 âm khó. Chỉ nghiên cứu ngoại tuyến. |
| 2026-12-14 | [Checklist Qwen 32B trên 100 truy vấn ngoài](2026-12-14-external-checklist-rtx.md) | FashionIQ, M-FashionIQ và MERIT | — | — | Pilot 850 cặp, 119 đích phát hành và 46 ảnh âm khó. Đối chiếu với Direct, tối đa hai lần thử lại. |
| 2026-12-14 | [Shared Qwen Stage 1 trên gallery train + val](2026-12-14-cirr-merged-gallery.md) | CIRR val, 4.181 query | 41,00% | 64,43% | Overall giảm từ 65,33% xuống 45,56% khi tăng từ 2.297 lên 19.236 ảnh. Có 53 truy vấn có đích trùng pixel với train. |
| 2026-12-14 | [Gallery ngoài Qwen 2B, shortlist S1 + 8B và Qwen 32B](2026-12-14-external-cir.md) | 1.735 query train và 260 query đánh giá ngoài | — | — | 7/7 phiên Direct few-shot, đủ 16.887 cặp. Giữ dương 520/2.090 đích phát hành. Chưa dùng nhãn để train. |
| 2026-12-13 | [Chuẩn bị FashionIQ và MERIT](2026-12-13-external-cir-import.md) | 1.735 truy vấn train và 260 truy vấn đánh giá | — | — | 4.000 ảnh gallery FashionIQ, 1.901 ảnh MERIT gốc và 507 ảnh MERIT giày cho train. |
| 2026-12-13 | [Chọn và chấm 300 query khó trên CIRR val](2026-12-13-cirr-val-hard-300.md) | CIRR val, 300 query | 11,11% | 35,00% | Rerank 8B tăng R@8 từ 20,00% lên 28,67%. Qwen 32B đề xuất 502 ảnh dương. Gói thứ hạng và nhãn gộp 750 query. |
| 2026-12-12 | [Checklist Qwen 32B rà ứng viên CIRR val](2026-12-12-cirr-val-checklist-retry-450.md) | CIRR val, 450 query | — | — | Sáu notebook hoàn tất. Có 637 đề xuất dương bổ sung. Trung vị nạp Qwen 32B là 545,59 giây. |
| 2026-12-12 | [Lọc ứng viên với S1 và Qwen 8B trên CIRR val](2026-12-12-cirr-val-s1-rerank8b-450.md) | CIRR val, 450 query | 70,01% | 90,22% | Điểm rerank 8B. Shortlist 6+2 đạt Recall@8 88,89%. Có 3.194 ứng viên bổ sung để rà. |
| 2026-12-12 | [Benchmark CIRR với Qwen dùng chung](2026-12-12-cirr-shared-qwen-full-benchmark.md) | CIRR train và val, 4.181 query val | 64,79% | 89,40% | Kết quả sau trộn điểm. Đã tái tính từ ranking và đối chiếu index của Huy. |
| 2026-12-12 | [Direct few-shot và checklist retry trên 1.080 query](2026-12-12-cirr-few-shot-checklist-retry-1080.md) | CIRR train, 1.080 query | — | — | Sáu lô v1 hoàn tất, đủ 9.085 cặp. Retry chuyển dương 191/549 ảnh đích, chốt dương 722/1.080 ảnh đích. |
| 2026-12-12 | [Direct-first cho 270 query CIRR còn cần rà](2026-12-12-cirr-anchor-direct-first-kim.md) | CIRR train, 270 query | — | — | Hai notebook Kim hoàn tất. Direct-first xác minh thêm 86 ảnh đích, nâng tổng hai lượt lên 260/444. |
| 2026-12-12 | [Chấm lại ảnh đích CIRR bằng Qwen 32B](2026-12-12-cirr-anchor-rejudge.md) | CIRR train, 444 query chấm lại | — | — | 174 ảnh đích chấm dương sau checklist. ZIP mining đủ 33.600 cặp và làm đầu vào cho đợt chấm 1.080 query. |
| 2026-12-12 | [So trực tiếp Qwen8B và Qwen32B trên shortlist CIRR](2026-12-12-cirr-reranker-vs-judge.md) | CIRR train, 1.189 query | — | — | R@1 lần lượt 44,15%, 22,49% và 42,05% khi kết hợp. Đối chiếu thêm hard negatives nội nhóm. |
| 2026-12-11 | [Đối chiếu hạng 1 Qwen8B với nhãn Qwen32B](2026-12-11-cirr-reranker-judge-agreement.md) | CIRR train, 600 query | — | — | 272/595 ảnh hạng 1 có phán quyết được chấm dương. Có 130 ca dương khác pixel với ảnh đích chính thức. |
| 2026-12-11 | [Đối chiếu điểm truy hồi và Qwen cho query 30541](2026-12-11-cirr-score-probe-30541.md) | CIRR train, 8 cặp | — | — | Direct cho cùng 7 dương và 1 âm ở cả hai điều kiện, khớp lượt rà ảnh. |
| 2026-12-11 | [Ba ví dụ A/B/U trong direct](2026-12-11-cirr-direct-few-shot.md) | CIRR train, 928 cặp | — | — | Đủ 928 nhãn. 45/97 ảnh đích bị chấm âm trước quy tắc giữ nhãn. |
| 2026-12-11 | [Chấm tiếp 600 query CIRR Top 8](2026-12-11-cirr-top8-wave2.md) | CIRR train, 4.800 cặp | — | — | Ba lô hoàn tất. Có 3.840 nhãn Kim, phân tích nhãn âm theo ảnh đích và đối chiếu độ phủ toàn bộ cohort. |
| 2026-12-11 | [Đo token direct 8B và 32B trên query 5477](2026-12-11-cirr-direct-probe-5477.md) | CIRR train, cùng 8 cặp mỗi model | — | — | Phiên Kaggle đã dừng. Tám ảnh được rà trực tiếp. |
| 2026-12-11 | [Tiếp tục Top 8 với prompt direct yêu cầu căn cứ](2026-12-11-cirr-direct-evidence-prompt.md) | CIRR train, Phúc 03, 960 cặp | — | — | 960/960 có nhãn, 44/99 ảnh đích bị chấm âm trước quy tắc giữ nhãn. |
| 2026-12-11 | [Chấm lại 245 cặp direct](2026-12-11-cirr-direct-rejudge-245.md) | CIRR train, 245 cặp từng chạm trần 96 token | — | — | 245/245 có nhãn cụ thể, 1 cặp đổi âm sang dương, 0 cặp chạm trần 900. |
| 2026-12-11 | [Chấm Top 8 bằng ID nguồn và một lượt trực tiếp](2026-12-11-cirr-candidate-judge-sources-top8-direct.md) | CIRR train, đã chạy 360/1.200 query | — | — | 1.187/2.880 cặp qua bộ kiểm lượt đầu. Có 2.870 nhãn cụ thể trong checkpoint, còn thiếu 10 cặp. |
| 2026-12-10 | [Rerank Qwen8B trên pool S1 v4](2026-12-10-cirr-s1-qwen8b-rerank.md) | CIRR train, 1.200 query đã khóa | — | 0,8475 | Recall@1 đạt 44,08% cho cả hai cách chọn. Recall@8 đạt 83,17% theo điểm Qwen và 82,25% cho shortlist 6+2. |
| 2026-12-10 | [Mining S1 v4](2026-12-10-cirr-s1-1200-mining.md) | CIRR train, 1.200 query đã khóa | — | 0,7825 | Recall@8 đạt 75,00% (900/1.200), Recall@25 đạt 88,50% (1.062/1.200). |
| 2026-11-25 và 12-03 | [Kiểm chứng P1 và đối chứng rerank đủ top-50](2026-11-25-p1-heldout-shard7.md) | CIRR val, shard 7/14 (299) | 0,6459 | 0,8696 | P1 chấm 21,56 ứng viên. mAP@10 của P0 lịch sử là 0,6543. Đối chứng giữ cùng fusion và chấm đủ top-50 đạt 0,6559. |
| 2026-12-03 | [Pilot holdout theo cụm ảnh](2026-12-03-grouped-holdout-gate-pilot.md) | CIRR val, holdout (16) | 0,6323 / 0,6479 | 0,9375 / 1,0000 | Chấm 800 cặp bằng Qwen thật, khoảng 4,06 cặp/s. Log cũng ghi [smoke test tích hợp RRF](2026-12-03-grouped-holdout-gate-pilot.md#kiểm-tra-tích-hợp-rrf), chạy Stage 1 trên 4 truy vấn tổng hợp. |
| 2026-11-25 | [P0 baseline tầng 1, BGE-VL gốc](2026-11-25-p0-stage1-baseline-cirr-val.md) | CIRR val | 0.5500 | 0.8225 | R@1 0.4195, R@50 0.9515; 117 ms/truy vấn |
| 2026-11-25 | [P0 reranker Qwen3-VL-Reranker-2B + quét fusion/gate](2026-11-25-p0-rerank-cirr-val-subset.md) | CIRR val, tập con shard 0/14 (299) | 0.6813 | 0.8796 | R@1 0.5719 (tầng 1 cùng tập 0.4482); 15,5 s/truy vấn. Gate mặc định chỉ cắt 8,7%. α 0,8 + margin 0,015 + min_k 15: mAP@10 0.6936 với 20,7 ứng viên (in-sample) |

## Thí nghiệm lịch sử

- [Các pilot ABO, graph và judge CIRR](2026-12-06-cir-labeling-pilots.md) ghi nguồn artifact của shortlist và trích đoạn graph.
- Log trước khi gộp ở tháng 11 và đầu tháng 12 nằm trong [bản lưu cục bộ](../../outputs/artifact_archive/experiment-logs-originals.zip).

### Spike rewriter Qwen

Ngày 25/11, Qwen3.5-0.8B đạt P50 6,6–7,9 giây trên 20 truy vấn demo tổng hợp và thường chép placeholder hoặc ví dụ. Nhóm dừng thử nghiệm này.
