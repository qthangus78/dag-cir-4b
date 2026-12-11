# Thí nghiệm

Mỗi lần chạy một file `YYYY-MM-DD-slug.md`, copy từ [_template.md](_template.md) (hoặc dùng `/log-experiment` trong Claude Code).
Chỉ những lần chạy có `model_mode.valid_for_submission: true` (model thật, không fallback) mới được trích dẫn trong báo cáo.

Các ablation dự kiến: `team-masterplan.md` §5.

| Ngày | Thí nghiệm | Split | mAP@10 | R@10 | Ghi chú |
| :--- | :--- | :--- | ---: | ---: | :--- |
| 2026-12-11 | [A0 + verifier holistic, CIRR tune 100 (Job 2)](2026-12-11-a0-holistic-cirr-tune100-rtx.md) | CIRR val, tune (100) | 0,67805 | 0,91 | Stage 1 cùng tập 0,57243 / 0,79; Δ +0,1056 [+0,0401; +0,1719]. bf16 RTX PRO 6000, 1,73 s/query cho 50 ứng viên |
| 2026-12-11 | [Đo tốc độ verifier trên RTX PRO 6000 (Job 1)](2026-12-11-verifier-timing-probe-rtx-pro-6000.md) | CIRR val, tune 4 query | (0,70833) | (1,0) | Lượt đo thử, không dùng làm số liệu. 24,71 cặp/s bf16, khoảng 2 s/query cho 50 ứng viên, nạp model khoảng 131 s |
| 2026-12-03 | [Gate P1 và rerank đủ top-50](2026-12-03-gate-full-top50-control.md) | CIRR val, shard 7/14 (299) | 0,6459 / 0,6559 | 0,8696 / 0,8829 | Cùng fusion. P1 chấm 21,56 thay vì 50 ứng viên. |
| 2026-12-03 | [Pilot holdout theo cụm ảnh](2026-12-03-grouped-holdout-gate-pilot.md) | CIRR val, holdout (16) | 0,6323 / 0,6479 | 0,9375 / 1,0000 | Chấm 800 cặp bằng Qwen thật, khoảng 4,06 cặp/s. |
| 2026-11-25 | [P0 baseline tầng 1, BGE-VL gốc](2026-11-25-p0-stage1-baseline-cirr-val.md) | CIRR val | 0.5500 | 0.8225 | R@1 0.4195, R@50 0.9515; 117 ms/truy vấn |
| 2026-11-25 | [Kiểm chứng P1 trên shard chưa dùng](2026-11-25-p1-heldout-shard7.md) | CIRR val, shard 7/14 (299) | 0.6459 | 0.8696 | P0 cùng shard 0.6543 / 0.8863; P1 − P0 = −0,0085 mAP@10 (CI chứa 0) với 21,6 thay vì 48 ứng viên: 5,7 s so với 12,4 s/truy vấn |
| 2026-11-25 | [P0 reranker Qwen3-VL-Reranker-2B + quét fusion/gate](2026-11-25-p0-rerank-cirr-val-subset.md) | CIRR val, tập con shard 0/14 (299) | 0.6813 | 0.8796 | R@1 0.5719 (tầng 1 cùng tập 0.4482); 15,5 s/truy vấn. Gate mặc định chỉ cắt 8,7%. α 0,8 + margin 0,015 + min_k 15: mAP@10 0.6936 với 20,7 ứng viên (in-sample) |
| 2026-11-25 | [Spike Qwen3.5-0.8B làm bộ viết lại](2026-11-25-spike-qwen35-rewriter.md) | demo_benchmark (tổng hợp) | — | — | Không đạt: P50 6,6–7,9 s/truy vấn, chép placeholder/ví dụ. Dừng P1 |
