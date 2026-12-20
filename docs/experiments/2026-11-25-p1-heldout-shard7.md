# 2026-11-25 — Kiểm chứng P1 (gate chỉ dùng margin) trên shard CIRR val chưa dùng khi tune

- **Người chạy:** TODO
- **Câu hỏi / giả thuyết:** P1 được chọn in-sample trên shard 0/14, xem [P0 rerank + sweep](2026-11-25-p0-rerank-cirr-val-subset.md), Pareto #5. Trên truy vấn mới, P1 có giữ được độ chính xác của P0 với khoảng nửa chi phí rerank không? In-sample, P1 hơn P0 0,012 mAP@10.
- **Commit:** `720b58b`, cây bẩn (code chưa commit, như log P0 rerank).
- **Config:**
  - `configs/p1_rerank_gate_margin.yaml` (mới): α 0,8; tail 0; margin 0,015; entropy `.inf`; min_k 15.
  - So với `configs/p0_native_rerank.yaml` và `configs/p0_stage1_only.yaml`.
  - Cả ba dùng chung cache tầng 1 và điểm reranker (fingerprint khớp). Compliance-auditor: PASS.
- **Dữ liệu / split:** CIRR val, `--shard 7/14` (299/4.181 truy vấn), không giao với shard 0/14 dùng để tune. Reranker chấm toàn bộ pool top-50.
- **Phần cứng:** RTX 4050 Laptop 6 GB, AMD 16 luồng, Windows 11, Python 3.13.5, bf16, reranker batch 4. Chạy với Chrome đã đóng, không có job nào khác trên GPU.
- **Chế độ model:** `fallback_mode: false` ở cả ba. `valid_for_submission: false` chỉ vì đây là export tập con (`SUBSET_DO_NOT_SUBMIT`). Model thật, nên số liệu dùng được cho báo cáo.

## Lệnh đã chạy

```powershell
$env:PYTHONIOENCODING = "utf-8"
$W = "outputs/p0_cirr_val_rerank/work"   # cache tầng 1 từ log P0 rerank
.\.venv\Scripts\python.exe scripts/run_retrieval.py --phase rerank --config configs/p1_rerank_gate_margin.yaml `
  --output-dir outputs/p0_cirr_val_rerank --shard 7/14 --score-full-pool
foreach ($c in "p0_stage1_only", "p0_native_rerank", "p1_rerank_gate_margin") {
  .\.venv\Scripts\python.exe scripts/run_retrieval.py --phase fuse --config "configs/$c.yaml" --dataset-type cirr `
    --data-dir data/CIRR --split val --work-dir $W --output-dir "outputs/heldout_shard7/$c" --shard 7/14 --top-k 50
}
```

Bootstrap ghép cặp (2.000 lần, seed 42) tính trên `results.json` của các lần fuse.

## Kết quả

| Cấu hình | Rerank TB (ứng viên) | R@1 | R@5 | R@10 | R@25 | R@50 | mAP@10 | mAP@50 | NegRecall@10 | ΔmAP % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chỉ tầng 1 | 0 | 0.4047 | 0.7458 | 0.8361 | 0.9164 | 0.9632 | 0.5467 | 0.5530 | 0.2692 | 6,12 |
| P0 | 48,01 | 0.5418 | 0.8127 | 0.8863 | 0.9264 | 0.9632 | 0.6543 | 0.6581 | 0.3018 | 5,37 |
| P1 | 21,56 | 0.5318 | 0.8094 | 0.8696 | 0.9231 | 0.9632 | 0.6459 | 0.6502 | 0.2851 | 5,84 |

| So sánh (ghép cặp) | ΔmAP@10 | 95% CI | R@1 được / mất |
| :--- | ---: | :--- | :--- |
| P0 − tầng 1 | +0,1076 | [+0,0720; +0,1423] | 56 / 15 |
| P1 − tầng 1 | +0,0991 | [+0,0630; +0,1351] | 58 / 20 |
| **P1 − P0** | **−0,0085** | **[−0,0237; +0,0054]** | 4 / 7 |

| Hiệu năng | P0 | P1 |
| :--- | ---: | ---: |
| Tổng tham số | 2.555.148.545 | 2.555.148.545 |
| Độ trễ TB / truy vấn (ms) | 12.408 | 5.686 |
| Độ trễ trung vị / truy vấn (ms) | 13.211 | 4.191 |
| Độ trễ P95 / truy vấn (ms) | 16.199 | 13.984 |
| RAM / VRAM đỉnh | 2.392 MB / 4.492 MB | 2.392 MB / 4.492 MB |
| Gate | đường nhanh 17, margin 208, entropy 52, phủ định 22 | đường nhanh 243, margin 34, phủ định 22 |
| Indexing offline | 31,42 s (2.297 ảnh) | như P0 |

Tầng 1 cùng shard: TB 157 ms, P95 236 ms. Độ trễ two-phase = thời gian tầng 1 + số ứng viên gate chọn × ms/ứng viên đo được.

## Nhận xét

- **Reranker được xác nhận trên truy vấn mới.** P0 hơn tầng 1 +0,108 mAP@10, R@1 tăng từ 40,5 lên 54,2. Kết quả này khớp shard 0/14 (+0,113).
- **Mức tăng độ chính xác in-sample của P1 không lặp lại.**
  - Trên shard 0/14, P1 hơn P0 +0,012 mAP@10. Trên shard 7/14, P1 kém P0 0,0085, CI [−0,024; +0,005] có chứa 0.
  - Vậy P1 **không chính xác hơn** P0. Nó chính xác ngang P0 trong mức nhiễu, có thể kém nhẹ khoảng 1 điểm.
  - Mức lạc quan khi chọn trên 8.064 điểm grid đúng cỡ 2-fold đã ước lượng (0,011).
- **Lợi ích thật của P1 là chi phí.** Số ứng viên rerank giảm từ 48,0 xuống 21,6 (−55%). Độ trễ trung bình giảm từ 12,4 s xuống 5,7 s (−54%), trung vị từ 13,2 s xuống 4,2 s.
  - P95 gần như không đổi (14,0 s so với 16,2 s), vì truy vấn khó vẫn rerank đủ 50.
  - 81% truy vấn (243/299) đi đường nhanh.
  - Thật ra P1 làm được đúng điều masterplan hứa cho gate ("giảm ~55% độ trễ"), còn gate của P0 thì không.
- **NegRecall@10** của P1 thấp hơn P0 (0,285 so với 0,302), nhưng đây không phải độ đo chính và chưa kiểm tra mức nhiễu.

## Kết luận

Chọn **P1 làm cấu hình reranker mặc định để nộp**: độ chính xác ngang P0 trong mức nhiễu (có thể kém khoảng 1 điểm mAP@10), độ trễ trung bình chỉ còn nửa. Hiệu năng là 60% điểm, gồm cả hiệu quả tính toán (RR-05). Trong báo cáo, phải mô tả P1 là **đánh đổi độ chính xác và độ trễ**, không phải cải thiện độ chính xác.

Hai lưu ý trước khi dùng cho PinPoint:
- Tham số được tune trên CIRR, nơi mỗi truy vấn chỉ có một ảnh đúng. PinPoint trung bình có 9,1 ảnh đúng và đo bằng mAP@25/50, nên `min_k` 15 có thể quá thấp.
- Cần kiểm tra lại trên CIRCO val trước khi chốt cho PinPoint.

## Bước tiếp theo

- Kiểm tra P1 so với P0 trên CIRCO val (nhiều ảnh đúng), đặc biệt `min_rerank_k` ∈ {15, 25, 50}.
- Gộp shard 0/14 và 7/14 (598 truy vấn) để thu hẹp CI khi viết báo cáo.
- Sửa chú thích "~55%" trong `configs/default_4b_pipeline.yaml`, vì gate mặc định thực tế chỉ cắt khoảng 9%.

## Đối chứng gate cùng fusion

*2026-12-03 — So gate P1 với rerank đủ top-50*

- **Người chạy:** Codex.
- **Câu hỏi:** Gate P1 đổi mAP và chi phí rerank bao nhiêu khi giữ nguyên công thức fusion?
- **Commit:** `720b58b`, cây làm việc có thay đổi chưa commit. Cả hai lượt dùng cùng cache tầng 1 và cache Qwen từ thí nghiệm trước.
- **Config:** `configs/bge_qwen_full_top50.yaml` và `configs/p1_rerank_gate_margin.yaml`. Cùng backbone, reranker, pool, $α = 0,8$ và `tail_prior_scale = 0`. Đối chứng đặt `adaptive_gate.enabled: false` để chấm toàn bộ pool.
- **Dữ liệu:** CIRR val shard `7/14`, 299 truy vấn. Đây là lượt đo lại trên cache cũ. Shard này dùng chung ảnh trong `img_set` với shard tune cũ, nên kết quả dùng để đánh giá sơ bộ.
- **Phần cứng và model:** Cache gốc đo trên RTX 4050 Laptop 6 GB, bf16. Hai model thật với **2.555.148.545** tham số. `valid_for_submission: false` vì chỉ xuất một tập con.

### Lệnh đã chạy

```powershell
$common = @('--phase','fuse','--dataset-type','cirr','--data-dir','data/CIRR','--split','val',
            '--work-dir','outputs/p0_cirr_val_rerank/work','--shard','7/14','--top-k','50')
foreach ($mode in @('bge_qwen_full_top50','p1_rerank_gate_margin')) {
    python scripts/run_retrieval.py @common --config "configs/$mode.yaml" `
        --output-dir "outputs/gate_control_replay_shard7/$mode"
}
```

### Kết quả

| Cấu hình | Recall@1 | Recall@5 | Recall@10 | Recall@50 | mAP@10 | mAP@50 | Ứng viên chấm TB | Độ trễ TB ước tính | P95 ước tính |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rerank đủ 50 | 0,5385 | 0,8261 | 0,8829 | 0,9632 | 0,6559 | 0,6602 | 50,00 | 12,95 s | 16,41 s |
| Gate P1 | 0,5318 | 0,8094 | 0,8696 | 0,9632 | 0,6459 | 0,6502 | 21,56 | 5,69 s | 13,98 s |

P1 giảm trung bình khoảng **57% lượt chấm** và giảm **0,0100 mAP@10** trên shard này. Độ trễ là ước tính từ số đo từng pha trong cache. Rerank giữ nguyên pool 50 ảnh nên Recall@50 bằng nhau. Lượt chạy trên holdout theo cụm ảnh cần xác nhận mức đánh đổi trước khi khóa gate.

## Pilot gate trên 16 truy vấn

Chạy ngày 03/12/2026.

- **Người chạy:** Codex.
- **Câu hỏi:** Kiểm tra luồng lọc theo manifest bằng model thật và đo tốc độ chấm trên GPU local.
- **Commit:** `720b58b`, cây làm việc có thay đổi chưa commit. Dùng lại `stage1.jsonl` và `stage1_meta.json` từ index CIRR val BGE-VL đã có. Chấm Qwen mới cho pilot.
- **Config:** `configs/bge_qwen_full_top50.yaml` và `configs/p1_rerank_gate_margin.yaml`, cùng pool và fusion. DAG head tắt.
- **Dữ liệu:** 16 truy vấn lấy từ 826 query holdout CIRR val với seed 42. Tập holdout tách các ảnh thuộc `img_set` khỏi tập tune mới và loại ID truy vấn ở các shard `0/14` và `7/14`. Tổng cộng **800 cặp** được chấm.
- **Phần cứng:** RTX 4050 Laptop 6 GB, Python 3.13.5, bf16, batch 4, `max_pixels = 262144`.
- **Chế độ model:** Không fallback. Tổng **2.555.148.545** tham số, `exact_pytorch`. ZIP xuất từ tập con và có `valid_for_submission: false`.

### Lệnh đã chạy

```powershell
$pilot = 'artifacts/cirr_grouped_gate_pilot'
$work = "$pilot/work"
python scripts/make_cirr_holdout.py --data-dir data/CIRR --output-dir $pilot --tune-count 16 --holdout-count 16
# Copy stage1.jsonl and stage1_meta.json from outputs/p0_cirr_val_rerank/work to $work.
python scripts/run_retrieval.py --phase rerank --config configs/bge_qwen_full_top50.yaml `
    --work-dir $work --query-ids "$pilot/holdout.json" --score-full-pool
foreach ($mode in @('bge_qwen_full_top50', 'p1_rerank_gate_margin')) {
    python scripts/run_retrieval.py --phase fuse --dataset-type cirr --data-dir data/CIRR --split val `
        --work-dir $work --query-ids "$pilot/holdout.json" --top-k 50 --config "configs/$mode.yaml" `
        --output-dir "outputs/cirr_grouped_gate_pilot/$mode"
}
```

### Kết quả

| Cấu hình | Recall@1 | Recall@5 | Recall@10 | Recall@50 | mAP@10 | Ứng viên chấm TB | Độ trễ TB ước tính | P95 ước tính |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rerank đủ 50 | 0,4375 | 1,0000 | 1,0000 | 1,0000 | 0,6479 | 50,00 | 12,48 s | 16,56 s |
| Gate P1 | 0,4375 | 0,9375 | 0,9375 | 1,0000 | 0,6323 | 21,56 | 5,65 s | 14,91 s |

Pha Qwen chấm đủ 50 mất **12,31 s/truy vấn thực đo**, tương đương khoảng **4,06 cặp/s** chưa tính nạp model. Pha này dùng đỉnh **4.475 MB VRAM** và **1.989 MB RAM tiến trình**. Số thời gian của P1 lấy từ replay, chưa đo trực tiếp khi chạy riêng gate trên GPU.

Pilot xác nhận CLI nhận đúng 16 ID từ manifest, ghi hash vào diagnostics và gắn cờ ZIP tập con. P1 bỏ lỡ top-10 ở một truy vấn so với chấm đủ pool. Mẫu 16 truy vấn đủ kiểm đường chạy và ước thời gian, còn quyết định chọn gate cần tập lớn hơn. Với tốc độ đã đo, chấm đủ 50 cho 128 truy vấn mất khoảng 26 phút ở pha Qwen trước thời gian nạp model và các pha khác.

### Kiểm tra tích hợp RRF

Chạy `--phase stage1` bằng BGE-VL thật ở strict mode trên 4 truy vấn và 22 ảnh demo tổng hợp. Dùng cùng index cho đối chứng và RRF, với pool 8 ảnh để phù hợp kích thước gallery. Ba truy vấn một ảnh giữ nguyên ID xếp hạng và điểm tầng 1. Truy vấn hai ảnh chạy qua nhánh RRF và cho cùng danh sách ID trên demo này. Kết quả xác nhận đường chạy, còn lợi ích truy hồi cần đo trên bộ dev nhiều ảnh.
