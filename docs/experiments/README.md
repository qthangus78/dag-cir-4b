# Thí nghiệm

> Các thí nghiệm gán nhãn 2B ngày 09/12 là kết quả lịch sử. Runner/notebook tương ứng đã bỏ theo [ADR 0007](../decisions/0007-unrestricted-offline-teachers.md). Benchmark teacher sinh nhãn mới theo ADR 0008; chưa chốt teacher full. Giữ output/bundle cũ để đối chiếu.

Mỗi lần chạy một file `YYYY-MM-DD-slug.md`, copy từ [_template.md](_template.md) (hoặc dùng `/log-experiment` trong Claude Code).
Kết quả retrieval dùng làm bằng chứng cho phương pháp nộp cần `model_mode.valid_for_submission: true` (model thật, không fallback). Benchmark teacher offline phải ghi rõ phạm vi xử lý dữ liệu và `valid_for_submission: false`; chỉ trích dẫn làm bằng chứng cho bước chuẩn bị dữ liệu, không làm điểm retrieval/submission.

Các ablation dự kiến: `team-masterplan.md` §5.

| Ngày | Thí nghiệm | Split | mAP@10 | R@10 | Ghi chú |
| :--- | :--- | :--- | ---: | ---: | :--- |
| 2026-12-11 | [Public BGE100+Qwen RTX, ZIP preflight](2026-12-11-public-bge100-rtx6000-submission-review.md) | Public CSV4181query/2297ảnh, local CIRR labels sau inference | 0,65708 | 0,89357 | Overall local0,69560; ZIP PASS/clean629404b; batch256/28,085cặp/s;1OOMprobe1024/0OOMinference; chưa có điểm Codabench. |
| 2026-12-11 | [BGE50/100 + Qwen HF fullval RTX](2026-12-11-bge-depth-fullval-kaggle-review.md) | CIRR val4181query/2297ảnh | 0,65125 /0,65721 | 0,88615 /0,89357 | Overall+0,006503 nhưng CI chứa0;418.100cặp,27,779cặp/s,0OOM; kiểm nhanh receipt/source/per-query, chưa tái chấm qrels độc lập. |
| 2026-12-11 | [Candidate pools RTX6000, shared HF](2026-12-11-candidate-pools-rtx6000-review.md) | CIRR val128query/2297ảnh | 0,61671 /0,61785 | 0,84375 /0,84375 | BGE50/BGE100 α0,68; ensemble tăng pool recall nhưng giảm Overall; 16replay verified, CI chứa0. |
| 2026-12-11 | [Native residual DAG T4x2,3seed](2026-12-11-native-residual-t4x2-review.md) | CIRR train5432 / full val4181 | 0,55758 /0,56101 | 0,83050 /0,83369 | λ0/λ1 mean3seed; native0,55498, λ1 Overall+0,006296 nhưng CI chứa0; 6checkpoint verified, không promote. |
| 2026-12-10 | [Log trực tiếp v3 và smoke](2026-12-10-live-progress-v3-smoke.md) | CIRR val2query/2297ảnh | — | — | Tee stdout/counters/VRAM PASS,118test; không chạy lại fullval, vLLM chưa cài. |
| 2026-12-10 | [BGE+Qwen fullval v2 Kaggle](2026-12-10-bge-qwen-full-val-v2-kaggle-review.md) | CIRR val4181query/2297ảnh | 0,64888 | 0,88615 | Batch512,27,642cặp/s,49,609GiBallocated,0OOM; fullresult verified. |
| 2026-12-10 | [Fullval Kaggle lỗi dependency và bản sửa96GB](2026-12-10-full-val-kaggle-dependency-fix.md) | BGEfullval4181; rerank0query | — | — | Thiếu qwen_vl_utils; sửa extrasoffline, mixed-querycalibration; chưa có điểm cuối. |
| 2026-12-10 | [Chuẩn bị BGE+Qwen fullval, smoke offline](2026-12-10-full-val-notebook-offline-smoke.md) | CIRR val2query/2297ảnh | — | — | Batch32/8 chạy GPU local,108test PASS; chưa chạy4181query trên Kaggle. |
| 2026-12-10 | [Student + teacher,3 seed Kaggle](2026-12-10-student-teacher-kaggle-review.md) | CIRR train5432 / full val4181 | 0,53291 /0,53474 | 0,81815 /0,81823 | Overall +0,00172 nhưng CI qua0; hai student vẫn thấp hơn BGE native0,60033; không promote checkpoint. |
| 2026-12-10 | [So4pipeline local128query](2026-12-10-local-pipeline-lab-128-review.md) | CIRR val128query/toàn2297ảnh | — | — | BGE+Qwen mAP@10=0,62886 tốt nhất lượt này; ensemble Recall@50=0,92969 nhưng mAP@10 thấp hơn. |
| 2026-12-10 | [Smoke pipeline lab local](2026-12-10-local-pipeline-lab-smoke.md) | CIRR val, 2 query/2297 ảnh | — | — | BGE+Qwen thật; chưa so4pipeline, không chọn winner. |
| 2026-12-10 | [Chuẩn bị notebook teacher/student](2026-12-10-student-ablation-preparation.md) | CIRR train còn5432 query; full val4181 | — | — | Cache BGE thật và3072 candidate;99 test PASS; chưa đo ablation32B/3seed trên Kaggle. |
| 2026-12-10 | [Audit teacher32B trên512 nhóm](2026-12-10-qwen32b-group-audit-review.md) | CIRR train,1024 cặp | — | — | Khớp801/1024; precision379/449;43 lỗi giữ unknown; batch16 đạt1,133 cặp/s,67,073GiB,0 OOM. |
| 2026-12-10 | [Chuẩn bị group audit + batch smoke](2026-12-10-group-audit-preparation-batch-smoke.md) | CIRR train, audit512 nhóm chưa chạy model | — | — | Manifest độc lập theo log; batch2local hoạt động trên dev, chưa đo32Bbatch96GB. |
| 2026-12-10 | [Review retry RTX32B](2026-12-10-qwen32b-retry-kaggle-review.md) | CIRR train, cùng64 cặp | — | — | 49/64 nhưv2; thêm1generation, khôi phục0; không đổi code thực thi. |
| 2026-12-10 | [Review v2 Kaggle](2026-12-10-qwen32b-v2-kaggle-review.md) | CIRR train, cùng64 cặp | — | — | 49/64 khớp; precision26/33; P95 11,181s; một JSON lỗi cú pháp. |
| 2026-12-10 | [Review teacher32B Kaggle](2026-12-10-qwen32b-kaggle-result-review.md) | CIRR train, cùng64 cặp local | — | — | Khớp48/64; precision theo protocol26/35; peak62,419GiB; không phải precision ngữ nghĩa hoặc điểm retrieval. |
| 2026-12-09 | [Teacher Qwen3-VL-8B NF4 local](2026-12-09-generative-teacher-8b-nf4-local.md) | CIRR train, 32 query / 64 cặp | — | — | 53/64 đúng; positive precision26/30; 5,365 GiB peak allocated; không phải điểm retrieval. |
| 2026-12-09 | [Pilot Kaggle RTX PRO 6000](2026-12-09-kaggle-rtx6000-autolabel-pilot.md) | CIRR train, 64 query / 16.939 ảnh | — | — | Mine/score/export hoàn tất; 25,68 cặp/s; calibration chưa đủ positive, chưa có pseudo-label mới. |
| 2026-12-09 | [Lazy lookup và chẩn đoán metadata CIRR](2026-12-09-cirr-metadata-lookup-diagnostics.md) | CIRR train, debug 4 query / 64 ảnh | — | — | Giảm lượt gọi resolver thừa, giữ nhãn; 80 cặp model thật, chưa benchmark Kaggle. |
| 2026-12-09 | [CIRR auto-label offline trên RTX 5060](2026-12-09-cirr-autolabel-offline-rtx5060.md) | CIRR train debug (8 query / 128 ảnh) | — | — | Model thật, 160 cặp; kiểm bộ chạy và bundle, không phải kết quả retrieval/submission. |
| 2026-12-09 | [ZIP public P0 trên RTX 5060](2026-12-09-public-p0-rtx5060.md) | Public inputs = CIRR val (4.181) | 0,54980 | 0,82157 | Overall local 0,59537; strict, GPU bf16; ZIP preflight PASS, chưa upload. |
| 2026-12-03 | [Gate P1 và rerank đủ top-50](2026-12-03-gate-full-top50-control.md) | CIRR val, shard 7/14 (299) | 0,6459 / 0,6559 | 0,8696 / 0,8829 | Cùng fusion. P1 chấm 21,56 thay vì 50 ứng viên. |
| 2026-12-03 | [Pilot holdout theo cụm ảnh](2026-12-03-grouped-holdout-gate-pilot.md) | CIRR val, holdout (16) | 0,6323 / 0,6479 | 0,9375 / 1,0000 | Chấm 800 cặp bằng Qwen thật, khoảng 4,06 cặp/s. |
| 2026-11-25 | [P0 baseline tầng 1, BGE-VL gốc](2026-11-25-p0-stage1-baseline-cirr-val.md) | CIRR val | 0.5500 | 0.8225 | R@1 0.4195, R@50 0.9515; 117 ms/truy vấn |
| 2026-11-25 | [Kiểm chứng P1 trên shard chưa dùng](2026-11-25-p1-heldout-shard7.md) | CIRR val, shard 7/14 (299) | 0.6459 | 0.8696 | P0 cùng shard 0.6543 / 0.8863; P1 − P0 = −0,0085 mAP@10 (CI chứa 0) với 21,6 thay vì 48 ứng viên: 5,7 s so với 12,4 s/truy vấn |
| 2026-11-25 | [P0 reranker Qwen3-VL-Reranker-2B + quét fusion/gate](2026-11-25-p0-rerank-cirr-val-subset.md) | CIRR val, tập con shard 0/14 (299) | 0.6813 | 0.8796 | R@1 0.5719 (tầng 1 cùng tập 0.4482); 15,5 s/truy vấn. Gate mặc định chỉ cắt 8,7%. α 0,8 + margin 0,015 + min_k 15: mAP@10 0.6936 với 20,7 ứng viên (in-sample) |
| 2026-11-25 | [Spike Qwen3.5-0.8B làm bộ viết lại](2026-11-25-spike-qwen35-rewriter.md) | demo_benchmark (tổng hợp) | — | — | Không đạt: P50 6,6–7,9 s/truy vấn, chép placeholder/ví dụ. Dừng P1 |
