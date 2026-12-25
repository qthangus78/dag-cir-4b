# 2026-12-15 — Inference PinPoint đủ 7.635 query với verifier per-condition

- **Người chạy:** Phúc (Kaggle `tnina2612/cs419-pinpoint-per-condition` v1)
- **Câu hỏi / giả thuyết:** Sinh xếp hạng PinPoint cho phương án per-condition của [ADR 0012](../decisions/0012-clause-condition-splitter.md). Lượt này chạy song song với [so sánh trên CIRR val](2026-12-15-cirr-condition-compare.md), để sẵn kết quả nếu CIRR chọn per-condition.
- **Commit:** `4fec7e9` (sạch, `git_dirty: false`). Source SHA-256 `9ae67fe7…5d1e`.
- **Config:** `configs/shared_qwen_per_condition.yaml`. Chỉ ghi đè runtime: `image_loader_workers`, `reranker.batch_size 25`, `prefetch`.
- **Dữ liệu / split:** PinPoint, bản phát hành `059d6e4`: 7.635 query, trong đó 1.006 query có hai ảnh tham chiếu. Gallery có 109.598/109.600 ảnh, hai ảnh CDN trả 403 nằm trong `gallery_missing`. Không nạp nhãn (DR-02).
- **Phần cứng:** NVIDIA RTX PRO 6000 Blackwell, bf16, tắt Internet. Index gallery lại từ đầu, vì config và code xếp hạng khác lượt holistic.
- **Chế độ model:** `fallback_mode: false`. Audit chính xác 3.536.942.080 tham số. Không query nào có `fallback`.
- **Trạng thái xuất:** `complete: true`, `labels_scored: false`, `valid_for_submission: false`.
- **Phạm vi báo cáo:** Chỉ có xếp hạng, không có metric. CIRR val đã chọn holistic, nên lượt này chỉ là ablation và chỉ được chấm sau hạn 23/12.

## Lệnh đã chạy

```powershell
py -3.14 kaggle/build_pinpoint_shared_qwen.py --config configs/shared_qwen_per_condition.yaml --slug cs419-pinpoint-per-condition
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-pinpoint-per-condition" --accelerator NvidiaRtxPro6000 --timeout 32400
```

## Kết quả

| Route | Số query |
| :--- | ---: |
| `gate_disabled:holistic` | 6.541 |
| `gate_disabled:per_condition` | 1.094 (14,3%) |

Tỉ lệ tách trên PinPoint gần với CIRR val (17,2%). Theo ADR 0012, con số này chỉ để mô tả, không được dùng để sửa luật tách.

| Hiệu năng | Giá trị |
| :--- | ---: |
| Indexing offline | 1.087 s cho 109.598 ảnh (100,8 ảnh/s) |
| Encode query | 92 s (82,8 query/s, batch 32), VRAM đỉnh 9,8 GiB |
| Tìm kiếm Stage 1 | 203 s cho 7.635 query |
| Verifier và trộn điểm, trung bình / P50 / P95 | 1.690 / 1.343 / 3.547 ms mỗi query |
| VRAM đỉnh Stage 2 | 10.690 MB |
| Nạp model và audit | 768 s |
| Tổng thời gian notebook | 251,1 phút |

Output gồm `stage2.jsonl` (137 MB, mỗi dòng có `verifier_detail` chứa điểm thô), `predictions.jsonl`, `pinpoint_results_fused.json` và `run.json`. `stage2_sha256` là `ee847c64…0599`. Bản sao cục bộ nằm ở `outputs/kaggle_pinpoint/results/cs419-pinpoint-per-condition-v1/`.

Mình đã chạy `check_run` của `scripts/score_pinpoint.py` trên máy và lượt chạy đạt, không nạp nhãn. Máy hiện không có parquet PinPoint, nên hai mã băm dữ liệu được đối chiếu với lượt holistic v1 (cùng bản phát hành) thay vì băm lại file.

## Nhận xét

- P95 tăng từ 1,98 s (holistic v1) lên 3,55 s, vì các query per-condition cần thêm một lượt chấm cho mỗi mệnh đề.
- CIRR val đã chọn holistic, nên lượt này **không** được chấm trước hạn.

## Bước tiếp theo

- Sau 23/12: chấm như một ablation bằng `scripts/score_pinpoint.py --config configs/shared_qwen_per_condition.yaml`. Script sẽ replay mọi cách gộp điểm từ `verifier_detail`. YAML đã gỡ khỏi `configs/` ngày 24/12, nên chạy lệnh này trong worktree của commit `4fec7e9` ([cách làm](../handoff/pinpoint-kaggle-runbook.md#verifier-per-condition-adr-0012)).
