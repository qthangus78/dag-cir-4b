# 2026-12-14 — Inference PinPoint đủ 7.635 query với Qwen dùng chung

- **Người chạy:** Phúc (Kaggle `tnina2612/cs419-pinpoint-shared-qwen` v1)
- **Câu hỏi / giả thuyết:** Sinh xếp hạng top 50 cho toàn bộ PinPoint bằng phương pháp của `configs/shared_qwen_huy_phuc.yaml`, từ commit sạch, để nhóm chấm được khi đã chốt phương pháp.
- **Commit:** `33bf254` (sạch, `git_dirty: false`). Source SHA-256 `9ce6bf19…7289`.
- **Config:** `configs/shared_qwen_huy_phuc.yaml`. Chỉ ghi đè runtime: `image_loader_workers`, `reranker.batch_size 25`, `prefetch`.
- **Dữ liệu / split:** PinPoint, bản phát hành `059d6e4`: 7.635 query, trong đó 1.006 query có hai ảnh tham chiếu. Gallery có 109.598/109.600 ảnh. Hai ảnh CDN trả 403 (`1269714d…`, `a5b5625b…`) và nằm trong `gallery_missing`. Không nạp nhãn (DR-02).
- **Phần cứng:** NVIDIA RTX PRO 6000 Blackwell, bf16, tắt Internet. Chạy tiếp từ smoke, dùng lại index gallery mà [lượt smoke](2026-12-14-pinpoint-shared-qwen-smoke.md) đã sinh.
- **Chế độ model:** `fallback_mode: false`. Audit chính xác 3.536.942.080 tham số. Không query nào có `fallback`.
- **Trạng thái xuất:** `complete: true`, `labels_scored: false`. `valid_for_submission: false` vì đây là xếp hạng phục vụ đánh giá cục bộ, không phải bản nộp Codabench.
- **Phạm vi báo cáo:** Mới có xếp hạng, chưa có metric. `scripts/score_pinpoint.py` chưa chạy, vì lần chấm đầu tiên sẽ khóa phương pháp cho cả nhóm tới 23/12.

## Lệnh đã chạy

```powershell
py -3.14 kaggle/build_pinpoint_shared_qwen.py --resume-from tnina2612/cs419-pinpoint-shared-qwen-smoke
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-pinpoint-shared-qwen" --accelerator NvidiaRtxPro6000 --timeout 32400
```

## Kết quả

| Hiệu năng | Giá trị |
| :--- | ---: |
| Tổng tham số | 3.536.942.080 (PASS ≤ 4B) |
| Encode query | 96 s (79 query/s, batch 32), VRAM đỉnh 9,8 GiB |
| Tìm kiếm Stage 1 | 176 s cho 7.635 query (FAISS FlatIP, khoảng 23 ms/query) |
| Verifier và trộn điểm, trung bình / P50 / P95 | 1.397 / 1.335 / 1.982 ms mỗi query |
| Indexing offline (từ smoke) | 1.090 s cho 109.598 ảnh |
| Nạp model và audit | 912 s |
| Tổng thời gian notebook | 197,9 phút |

Output: `stage2.jsonl` (112 MB), `predictions.jsonl`, `pinpoint_results_fused.json` (7.635 khóa dạng `00001`, mỗi khóa đúng 50 ID) và `run.json`. `stage2_sha256` = `62df69b4…f5d2`. `check_run` trong `scripts/score_pinpoint.py` chấp nhận lượt chạy này (đã kiểm trên máy, không nạp nhãn).

## Nhận xét

- **Verifier per-condition không kích hoạt trên PinPoint.** `route` của cả 7.635 query là `gate_disabled:holistic`. Bộ tách `explicit-image-roles-v1` chỉ tách điều kiện khi câu mô tả nêu đích danh từng ảnh. Cả 1.006 query hai ảnh đều bị xếp `ambiguous_clause_reference`, vì câu chữ PinPoint dùng "this look", "the image", ví dụ "Design a bedroom that matches this outfit's vibe". Kết luận này chỉ dựa trên câu mô tả, không dùng nhãn. Vì vậy phương pháp thực chạy trên PinPoint gồm Stage 1, verifier holistic và trộn điểm. Báo cáo phải mô tả đúng như vậy (CR-06).
- Có một số đoạn chậm hơn bình thường, khoảng 1,9–2,0 s/query trong khoảng query 5.000–5.800. Nhiều khả năng do ảnh lớn hoặc nghẽn I/O. Không ảnh hưởng kết quả.

## Bước tiếp theo

- Nhóm quyết định thời điểm chấm bằng `scripts/score_pinpoint.py`. Nên chấm sau khi chốt cấu hình ngày 16/12, vì lần chấm đầu tiên sẽ khóa phương pháp.
- Nếu muốn per-condition có tác dụng trên PinPoint, cần một bộ tách điều kiện khác, rồi kiểm trên CIRR hoặc dữ liệu không phải PinPoint, không dò bằng nhãn PinPoint. Thay đổi này đổi phương pháp, nên phải xong trước khi chấm.
