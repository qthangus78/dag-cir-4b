# 2026-12-15 — Chạy lại PinPoint holistic ở HEAD để chấm

- **Người chạy:** Phúc (Kaggle `tnina2612/cs419-pinpoint-holistic-head` v1)
- **Câu hỏi / giả thuyết:** [ADR 0012](../decisions/0012-clause-condition-splitter.md) đã chọn holistic. Runbook không cho chấm lượt [holistic v1](2026-12-14-pinpoint-shared-qwen-full.md) ở commit `33bf254`, vì code khóa ở commit đó chưa đọc lịch sử git. Vì vậy cần chạy lại cùng phương pháp ở commit mới để có lượt chấm được.
- **Commit:** `f996af0` (sạch, `git_dirty: false`). Source SHA-256 `21e44cdd…07a3`.
- **Config:** `configs/shared_qwen_huy_phuc.yaml`. Chỉ ghi đè runtime: `image_loader_workers`, `reranker.batch_size 25`, `prefetch`.
- **Dữ liệu / split:** PinPoint, bản phát hành `059d6e4`: 7.635 query. Gallery có 109.598/109.600 ảnh, hai ảnh CDN trả 403. Không nạp nhãn (DR-02).
- **Phần cứng:** NVIDIA RTX PRO 6000 Blackwell, bf16, tắt Internet. Index gallery lại từ đầu, vì code xếp hạng khác v1.
- **Chế độ model:** `fallback_mode: false`. Audit chính xác 3.536.942.080 tham số. Không query nào có `fallback`.
- **Trạng thái xuất:** `complete: true`, `labels_scored: false`, `valid_for_submission: false`.
- **Phạm vi báo cáo:** Đã chấm bằng `scripts/score_pinpoint.py --config configs/shared_qwen_huy_phuc.yaml` ngày 2026-12-15. Đây là lần chấm PinPoint duy nhất trước hạn: khóa `final_pinpoint_eval_lock.json` giữ phương pháp `cd1de76f590ff8b5` tới 23/12. Chỉ có bản trộn điểm. Stage 1, verifier-only và các ablation chấm sau hạn.

## Lệnh đã chạy

```powershell
py -3.14 kaggle/build_pinpoint_shared_qwen.py --config configs/shared_qwen_huy_phuc.yaml --slug cs419-pinpoint-holistic-head
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-pinpoint-holistic-head" --accelerator NvidiaRtxPro6000 --timeout 32400
```

## Kết quả

| Hiệu năng | Giá trị |
| :--- | ---: |
| Indexing offline | 1.090 s cho 109.598 ảnh |
| Encode query | 93 s (82,3 query/s, batch 32), VRAM đỉnh 9,8 GiB |
| Tìm kiếm Stage 1 | 203 s cho 7.635 query |
| Verifier và trộn điểm, trung bình / P50 / P95 | 1.396 / 1.334 / 1.981 ms mỗi query |
| VRAM đỉnh Stage 2 | 10.690 MB |
| Nạp model và audit | 673 s |
| Tổng thời gian notebook | 212,1 phút |

- Route của cả 7.635 query là `gate_disabled:holistic`. `stage2_sha256` là `90173ce9…`. Bản sao cục bộ nằm ở `outputs/kaggle_pinpoint/results/cs419-pinpoint-holistic-head-v1/`.
- `check_run` đạt trên máy, không nạp nhãn. Máy chưa có parquet PinPoint, nên hai mã băm dữ liệu được đối chiếu với lượt v1, thay vì băm lại file.
- **Tái lập:** top 50 của cả 7.635 query trùng hoàn toàn với lượt v1 ở `33bf254`. Phần code mới thêm (bộ tách mệnh đề, `verifier_detail`) không làm đổi kết quả của đường holistic.

## Metric PinPoint (bản trộn điểm, 7.635 query)

| Metric | @1 | @5 | @10 | @25 | @50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| mAP@K | 32,22 | 23,01 | **20,93** | 21,49 | 22,15 |
| Recall@K | 5,65 | 18,27 | 26,72 | 36,49 | 41,26 |
| HitRate@K | 32,22 | 53,60 | 61,40 | 68,77 | 72,57 |

- CS419 Overall Score: **0,2360**.
- mAP@10 khi bỏ hard negative: 0,2216 (ΔmAP↓ = 5,91%).
- NegRecall@10↓: 0,0919. Ling. Sens.↓: 0,1975.
- Không dùng con số này để chỉnh bất kỳ tham số nào (DR-02).

## Bước tiếp theo

- Sau 23/12: chấm các ablation (Stage 1, verifier-only, [per-condition](2026-12-15-pinpoint-per-condition-full.md)) cho báo cáo.
